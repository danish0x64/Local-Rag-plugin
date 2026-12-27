"""
Local, filesystem-visible RAG server for LM Studio.
- MCP over stdio for use from mcp.json
- SQLite FTS5 lexical retrieval + FastEmbed dense retrieval (hybrid ranking)
- Originals and extracted text are stored under ./rag_data/
No cloud APIs are used. First run downloads the embedding model unless cached.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, sqlite3, sys, uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("LOCAL_RAG_DATA", ROOT / "rag_data")).expanduser().resolve()
ORIGINALS = DATA / "originals"
EXTRACTED = DATA / "extracted"
DB_PATH = DATA / "rag.sqlite3"
MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_CHARS = int(os.environ.get("RAG_CHUNK_CHARS", "1100"))
OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "160"))
TOP_K = int(os.environ.get("RAG_TOP_K", "5"))
MAX_FILE_MB = int(os.environ.get("RAG_MAX_FILE_MB", "100"))
_embedder = None
_vector_index = None
_vector_index_state = None
VECTOR_INDEX_PATH = DATA / "vectors_hnsw.bin"
VECTOR_STATE_PATH = DATA / "vectors_hnsw_state.json"
HNSW_M = int(os.environ.get("RAG_HNSW_M", "16"))
HNSW_EF_CONSTRUCTION = int(os.environ.get("RAG_HNSW_EF_CONSTRUCTION", "200"))
HNSW_EF_SEARCH = int(os.environ.get("RAG_HNSW_EF_SEARCH", "80"))

for p in (DATA, ORIGINALS, EXTRACTED):
    p.mkdir(parents=True, exist_ok=True)

def connect():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con

def init_db():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
          id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_path TEXT NOT NULL,
          extracted_path TEXT NOT NULL, sha256 TEXT NOT NULL UNIQUE,
          file_type TEXT, bytes INTEGER, chunks INTEGER DEFAULT 0,
          added_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks(
          id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL,
          ordinal INTEGER NOT NULL, content TEXT NOT NULL, embedding BLOB,
          FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
          content, doc_id UNINDEXED, chunk_id UNINDEXED, tokenize='unicode61'
        );
        """)
init_db()

def get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(model_name=MODEL)
    return _embedder

def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".rst", ".log", ".py", ".js", ".ts", ".jsx", ".tsx",
               ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".sh",
               ".ps1", ".bat", ".yaml", ".yml", ".toml", ".ini", ".conf", ".sql",
               ".json", ".xml", ".csv", ".tsv"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if ext in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        return BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser").get_text("\n")
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == ".docx":
        from docx import Document
        d = Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        return "\n".join(parts)
    if ext == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            out.append(f"## Sheet: {ws.title}")
            for row in ws.iter_rows(values_only=True):
                vals = [str(v) for v in row if v is not None]
                if vals: out.append(" | ".join(vals))
        wb.close()
        return "\n".join(out)
    if ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(str(path))
        out = []
        for i, slide in enumerate(prs.slides, 1):
            out.append(f"## Slide {i}")
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    out.append(shape.text)
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        out.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(out)
    raise ValueError(f"Unsupported file type: {ext or '(no extension)'}")

def chunk_text(text: str):
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text: return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):
            cut = max(text.rfind("\n", start + CHUNK_CHARS//2, end),
                      text.rfind(". ", start + CHUNK_CHARS//2, end))
            if cut > start: end = cut + 1
        piece = text[start:end].strip()
        if piece: chunks.append(piece)
        if end >= len(text): break
        start = max(start + 1, end - OVERLAP)
    return chunks

def embed(texts):
    import numpy as np
    vectors = list(get_embedder().embed(texts))
    return [np.asarray(v, dtype="float32") for v in vectors]

def ingest_file(source: str):
    src = Path(source).expanduser().resolve()
    if not src.is_file(): raise ValueError(f"File not found: {src}")
    if src.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds {MAX_FILE_MB} MB limit")
    hasher = hashlib.sha256()
    with src.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    raw_hash = hasher.hexdigest()
    with connect() as c:
        existing = c.execute("SELECT id,filename,chunks FROM documents WHERE sha256=?", (raw_hash,)).fetchone()
        if existing:
            return {"status":"already_indexed","document_id":existing["id"],"filename":existing["filename"],"chunks":existing["chunks"]}
    doc_id = str(uuid.uuid4())
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", src.name)[:140] or "file"
    stored = ORIGINALS / f"{doc_id}_{safe_name}"
    shutil.copy2(src, stored)
    try:
        text = extract_text(stored)
        extracted = EXTRACTED / f"{doc_id}.txt"
        extracted.write_text(text, encoding="utf-8")
        parts = chunk_text(text)
        if not parts: raise ValueError("No extractable text found. Scanned PDFs need OCR before ingestion.")
        with connect() as c:
            c.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?)",
                      (doc_id,src.name,str(stored),str(extracted),raw_hash,src.suffix.lower(),
                       src.stat().st_size,len(parts),datetime.now(timezone.utc).isoformat()))
        # Embed and commit bounded batches to avoid holding every vector in RAM.
        for start in range(0, len(parts), 64):
            batch = parts[start:start + 64]
            vectors = embed(batch)
            with connect() as c:
                for offset,(part,vec) in enumerate(zip(batch,vectors)):
                    ordinal = start + offset
                    cur = c.execute("INSERT INTO chunks(doc_id,ordinal,content,embedding) VALUES(?,?,?,?)",
                                    (doc_id,ordinal,part,vec.tobytes()))
                    c.execute("INSERT INTO chunks_fts(content,doc_id,chunk_id) VALUES(?,?,?)",
                              (part,doc_id,str(cur.lastrowid)))
        return {"status":"indexed","document_id":doc_id,"filename":src.name,"chunks":len(parts),
                "stored_original":str(stored),"extracted_text":str(extracted)}
    except Exception:
        stored.unlink(missing_ok=True)
        (EXTRACTED / f"{doc_id}.txt").unlink(missing_ok=True)
        raise

def ensure_vector_index():
    """Load or rebuild a persistent HNSW index when the chunk store changes."""
    global _vector_index, _vector_index_state
    import numpy as np
    import hnswlib

    with connect() as c:
        state = c.execute("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS max_id FROM chunks").fetchone()
        count, max_id = int(state["n"]), int(state["max_id"])
    if count == 0:
        _vector_index = None
        return None

    saved = None
    if VECTOR_STATE_PATH.exists() and VECTOR_INDEX_PATH.exists():
        try:
            saved = json.loads(VECTOR_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            saved = None
    if (_vector_index is not None and _vector_index_state == (count, max_id, MODEL)):
        return _vector_index
    if saved and saved.get("count") == count and saved.get("max_id") == max_id and saved.get("model") == MODEL:
        index = hnswlib.Index(space="cosine", dim=int(saved["dim"]))
        index.load_index(str(VECTOR_INDEX_PATH), max_elements=count)
        index.set_ef(max(HNSW_EF_SEARCH, 50))
        _vector_index = index
        _vector_index_state = (count, max_id, MODEL)
        return index

    # Rebuild in bounded batches. This happens only on first search after data changes.
    with connect() as c:
        first = c.execute("SELECT embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id LIMIT 1").fetchone()
        if not first:
            return None
        dim = len(np.frombuffer(first["embedding"], dtype="float32"))
        index = hnswlib.Index(space="cosine", dim=dim)
        index.init_index(max_elements=count, ef_construction=HNSW_EF_CONSTRUCTION, M=HNSW_M)
        index.set_ef(max(HNSW_EF_SEARCH, 50))
        cursor = c.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL ORDER BY id")
        while True:
            batch = cursor.fetchmany(2048)
            if not batch:
                break
            labels = np.asarray([int(r["id"]) for r in batch], dtype=np.int64)
            vectors = np.vstack([np.frombuffer(r["embedding"], dtype="float32") for r in batch])
            index.add_items(vectors, labels)
    index.save_index(str(VECTOR_INDEX_PATH))
    VECTOR_STATE_PATH.write_text(json.dumps({"count": count, "max_id": max_id, "dim": dim, "model": MODEL}), encoding="utf-8")
    _vector_index = index
    _vector_index_state = (count, max_id, MODEL)
    return index


def search_docs(query: str, top_k: int = TOP_K):
    import numpy as np
    if not query.strip():
        return {"results": []}
    top_k = max(1, min(int(top_k), 30))
    index = ensure_vector_index()
    if index is None:
        return {"results": [], "message": "Knowledge base is empty."}

    qv = embed([query])[0]
    candidate_k = min(max(top_k * 12, 50), index.get_current_count())
    labels, distances = index.knn_query(np.asarray([qv], dtype="float32"), k=candidate_k)
    dense_rank = {int(cid): rank for rank, cid in enumerate(labels[0], 1)}

    terms = re.findall(r"[\w]+", query)
    lexical_rank = {}
    if terms:
        fts_q = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:24])
        try:
            with connect() as c:
                hits = c.execute("""SELECT CAST(chunk_id AS INTEGER) AS cid
                    FROM chunks_fts WHERE chunks_fts MATCH ?
                    ORDER BY bm25(chunks_fts) LIMIT ?""", (fts_q, candidate_k)).fetchall()
            lexical_rank = {int(h["cid"]): rank for rank, h in enumerate(hits, 1)}
        except sqlite3.OperationalError:
            pass

    candidate_ids = set(dense_rank) | set(lexical_rank)
    scored = []
    for cid in candidate_ids:
        dr = dense_rank.get(cid)
        lr = lexical_rank.get(cid)
        score = (1 / (60 + dr) if dr else 0) + (1 / (60 + lr) if lr else 0)
        scored.append((score, cid))
    scored.sort(reverse=True)
    selected = [cid for _, cid in scored[:top_k]]
    if not selected:
        return {"query": query, "results": []}

    placeholders = ",".join("?" for _ in selected)
    with connect() as c:
        rows = c.execute(f"""SELECT ch.id,ch.doc_id,ch.ordinal,ch.content,
            d.filename,d.stored_path,d.extracted_path
            FROM chunks ch JOIN documents d ON d.id=ch.doc_id
            WHERE ch.id IN ({placeholders})""", selected).fetchall()
    by_id = {int(r["id"]): r for r in rows}
    results = []
    for score, cid in scored[:top_k]:
        r = by_id.get(cid)
        if r:
            results.append({"score": round(score, 6), "filename": r["filename"],
                "document_id": r["doc_id"], "chunk_id": r["id"],
                "chunk_index": r["ordinal"], "text": r["content"],
                "original_path": r["stored_path"], "extracted_text_path": r["extracted_path"]})
    return {"query": query, "results": results}


def _quote_ident(name: str) -> str:
    """Quote a SQLite identifier obtained from database metadata."""
    return '"' + name.replace('"', '""') + '"'


def inspect_sqlite_database(database_path: str):
    """Inspect a SQLite database without modifying it."""
    src = Path(database_path).expanduser().resolve()
    if not src.is_file():
        raise ValueError(f"SQLite database not found: {src}")
    uri = "file:" + __import__("urllib.parse", fromlist=["quote"]).quote(str(src), safe="/:\\") + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        tables = []
        rows = con.execute("""
            SELECT name FROM sqlite_master
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """).fetchall()
        for item in rows:
            table = item["name"]
            info = con.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
            tables.append({
                "table": table,
                "columns": [
                    {"name": col["name"], "type": col["type"], "primary_key": bool(col["pk"])}
                    for col in info
                ]
            })
        return {"database": str(src), "tables": tables, "table_count": len(tables)}
    finally:
        con.close()


def ingest_sqlite_database(database_path: str, tables: str = ""):
    """
    Read selected tables from an external SQLite database and index their
    row contents into this RAG server. The source database is opened read-only
    and is never copied, renamed, or modified.

    `tables` is an optional comma-separated list. Empty means all user tables.
    """
    src = Path(database_path).expanduser().resolve()
    if not src.is_file():
        raise ValueError(f"SQLite database not found: {src}")

    uri = "file:" + __import__("urllib.parse", fromlist=["quote"]).quote(str(src), safe="/:\\") + "?mode=ro"
    source = sqlite3.connect(uri, uri=True, timeout=30)
    source.row_factory = sqlite3.Row

    try:
        available = [
            r["name"] for r in source.execute("""
                SELECT name FROM sqlite_master
                WHERE type='table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name
            """).fetchall()
        ]
        requested = [x.strip() for x in tables.split(",") if x.strip()] if tables else available
        missing = [x for x in requested if x not in available]
        if missing:
            raise ValueError(f"Unknown table(s): {missing}. Available tables: {available}")
        if not requested:
            return {"status": "no_tables", "database": str(src), "tables": []}

        # Fingerprint the source file once. Hashing is streamed to avoid loading
        # a multi-GB database into memory.
        digest = hashlib.sha256()
        with src.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(block)
        source_hash = digest.hexdigest()

        summaries = []
        for table in requested:
            table_q = _quote_ident(table)
            columns = source.execute(f"PRAGMA table_info({table_q})").fetchall()
            column_names = [c["name"] for c in columns]
            if not column_names:
                summaries.append({"table": table, "status": "skipped", "reason": "No columns"})
                continue

            # Include all non-BLOB fields. This retains report text, commands,
            # code, titles, severity, dates and IDs when present.
            doc_hash = hashlib.sha256(
                (source_hash + "\0" + table).encode("utf-8")
            ).hexdigest()
            filename = f"{src.name}::{table}"

            with connect() as c:
                old = c.execute(
                    "SELECT id, chunks FROM documents WHERE sha256=?", (doc_hash,)
                ).fetchone()
                if old:
                    summaries.append({
                        "table": table, "status": "already_indexed",
                        "document_id": old["id"], "chunks": old["chunks"]
                    })
                    continue

            doc_id = str(uuid.uuid4())
            extracted = EXTRACTED / f"{doc_id}.txt"
            row_count = 0
            chunk_count = 0
            batch_texts = []

            try:
                with connect() as c:
                    c.execute(
                        "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?)",
                        (doc_id, filename, str(src), str(extracted), doc_hash,
                         ".sqlite-table", src.stat().st_size, 0,
                         datetime.now(timezone.utc).isoformat())
                    )

                cursor = source.execute(f"SELECT * FROM {table_q}")
                with extracted.open("w", encoding="utf-8", errors="replace") as out:
                    for row in cursor:
                        row_count += 1
                        fields = [f"Source database: {src.name}",
                                  f"Table: {table}",
                                  f"Record: {row_count}"]
                        for col in column_names:
                            value = row[col]
                            if value is None or isinstance(value, (bytes, bytearray, memoryview)):
                                continue
                            value_text = str(value)
                            if value_text:
                                fields.append(f"{col}: {value_text}")
                        record_text = "\n".join(fields)
                        out.write(record_text + "\n\n")

                        batch_texts.extend(chunk_text(record_text))
                        if len(batch_texts) >= 64:
                            _index_sqlite_chunk_batch(doc_id, batch_texts)
                            chunk_count += len(batch_texts)
                            batch_texts = []

                if batch_texts:
                    _index_sqlite_chunk_batch(doc_id, batch_texts)
                    chunk_count += len(batch_texts)

                with connect() as c:
                    c.execute("UPDATE documents SET chunks=? WHERE id=?",
                              (chunk_count, doc_id))

                summaries.append({
                    "table": table, "status": "indexed", "document_id": doc_id,
                    "rows": row_count, "chunks": chunk_count,
                    "extracted_text": str(extracted)
                })
            except Exception:
                with connect() as c:
                    c.execute("DELETE FROM chunks_fts WHERE doc_id=?", (doc_id,))
                    c.execute("DELETE FROM documents WHERE id=?", (doc_id,))
                extracted.unlink(missing_ok=True)
                raise

        return {
            "status": "completed",
            "database": str(src),
            "tables": summaries,
            "total_tables": len(summaries)
        }
    finally:
        source.close()


def _index_sqlite_chunk_batch(doc_id: str, texts: list[str]):
    vectors = embed(texts)
    with connect() as c:
        row = c.execute(
            "SELECT COALESCE(MAX(ordinal), -1) + 1 AS next_ordinal FROM chunks WHERE doc_id=?",
            (doc_id,)
        ).fetchone()
        next_ordinal = int(row["next_ordinal"])
        for offset, (text_value, vector) in enumerate(zip(texts, vectors)):
            cur = c.execute(
                "INSERT INTO chunks(doc_id,ordinal,content,embedding) VALUES(?,?,?,?)",
                (doc_id, next_ordinal + offset, text_value, vector.tobytes())
            )
            c.execute(
                "INSERT INTO chunks_fts(content,doc_id,chunk_id) VALUES(?,?,?)",
                (text_value, doc_id, str(cur.lastrowid))
            )

def list_docs():
    with connect() as c:
        rows=c.execute("SELECT id,filename,file_type,bytes,chunks,added_at,stored_path,extracted_path FROM documents ORDER BY added_at DESC").fetchall()
        return {"count":len(rows),"documents":[dict(r) for r in rows]}

def remove_doc(document_id: str):
    with connect() as c:
        row=c.execute("SELECT * FROM documents WHERE id=?",(document_id,)).fetchone()
        if not row: return {"status":"not_found","document_id":document_id}
        c.execute("DELETE FROM chunks_fts WHERE doc_id=?",(document_id,))
        c.execute("DELETE FROM documents WHERE id=?",(document_id,))
    # Only delete files owned by this RAG application. External source
    # databases (for example h1_kg.sqlite) must never be deleted.
    for candidate, owned_dir in (
        (row["stored_path"], ORIGINALS),
        (row["extracted_path"], EXTRACTED),
    ):
        try:
            candidate_path = Path(candidate).resolve()
            candidate_path.relative_to(owned_dir.resolve())
            candidate_path.unlink(missing_ok=True)
        except (ValueError, OSError):
            pass
    return {"status":"deleted","document_id":document_id}

def status():
    with connect() as c:
        docs=c.execute("SELECT COUNT(*) n FROM documents").fetchone()["n"]
        chunks=c.execute("SELECT COUNT(*) n FROM chunks").fetchone()["n"]
    return {"status":"ready","data_directory":str(DATA),"database":str(DB_PATH),
            "originals_directory":str(ORIGINALS),"extracted_text_directory":str(EXTRACTED),
            "documents":docs,"chunks":chunks,"embedding_model":MODEL,
            "chunk_chars":CHUNK_CHARS,"chunk_overlap":OVERLAP,
            "vector_index":str(VECTOR_INDEX_PATH),"vector_index_type":"HNSW (hnswlib)"}

def create_mcp():
    from mcp.server.fastmcp import FastMCP
    mcp=FastMCP("LocalFilesystemRAG")
    @mcp.tool()
    def rag_search(query: str, top_k: int=TOP_K) -> dict:
        """Search local indexed files. Returns grounded text chunks and source file paths."""
        return search_docs(query,top_k)
    @mcp.tool()
    def rag_ingest_file(file_path: str) -> dict:
        """Copy a local file into the visible RAG originals folder, extract and index it."""
        return ingest_file(file_path)
    @mcp.tool()
    def rag_ingest_folder(folder_path: str, recursive: bool=True) -> dict:
        """Index supported files in a folder. Skips unsupported files and reports errors."""
        folder=Path(folder_path).expanduser().resolve()
        if not folder.is_dir(): raise ValueError("Folder not found")
        supported={".txt",".md",".rst",".log",".py",".js",".ts",".jsx",".tsx",".java",".c",".cpp",".h",".hpp",".cs",".go",".rs",".sh",".ps1",".bat",".yaml",".yml",".toml",".ini",".conf",".sql",".json",".xml",".csv",".tsv",".html",".htm",".pdf",".docx",".xlsx",".pptx"}
        paths=folder.rglob("*") if recursive else folder.glob("*")
        ok=[]; errors=[]
        for p in paths:
            if p.is_file() and p.suffix.lower() in supported:
                try: ok.append(ingest_file(str(p)))
                except Exception as e: errors.append({"file":str(p),"error":str(e)})
        return {"indexed_or_existing":ok,"errors":errors,"total_processed":len(ok)+len(errors)}
    @mcp.tool()
    def rag_inspect_sqlite(database_path: str) -> dict:
        """List tables and columns in an external SQLite database without changing it."""
        return inspect_sqlite_database(database_path)

    @mcp.tool()
    def rag_ingest_sqlite(database_path: str, tables: str = "") -> dict:
        """Index rows from an external SQLite database. Use comma-separated table names, or leave blank for all tables."""
        return ingest_sqlite_database(database_path, tables)

    @mcp.tool()
    def rag_list_files() -> dict:
        """List indexed files and their visible stored paths."""
        return list_docs()
    @mcp.tool()
    def rag_remove_file(document_id: str) -> dict:
        """Remove a document, its chunks, original copy, and extracted text."""
        return remove_doc(document_id)
    @mcp.tool()
    def rag_status() -> dict:
        """Show database, storage paths, indexed counts, and embedding configuration."""
        return status()
    mcp.run(transport="stdio")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--ingest")
    parser.add_argument("--ingest-sqlite")
    parser.add_argument("--inspect-sqlite")
    parser.add_argument("--search")
    args=parser.parse_args()
    if args.status: print(json.dumps(status(),indent=2))
    elif args.inspect_sqlite: print(json.dumps(inspect_sqlite_database(args.inspect_sqlite),indent=2))
    elif args.ingest_sqlite: print(json.dumps(ingest_sqlite_database(args.ingest_sqlite),indent=2))
    elif args.ingest: print(json.dumps(ingest_file(args.ingest),indent=2))
    elif args.search: print(json.dumps(search_docs(args.search),indent=2))
    else: create_mcp()
