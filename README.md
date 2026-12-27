# LM Studio Local Filesystem RAG (MCP)

A local RAG service designed for small chat models. It does **not** require the chat model to load or remember your documents. Retrieval is performed separately by a small embedding model, SQLite FTS5, and cosine similarity.

## What it provides

- MCP server over **stdio**, suitable for LM Studio's `mcp.json`.
- Hybrid retrieval: dense embeddings + SQLite full-text search, combined with reciprocal-rank fusion.
- Visible storage: original copies, extracted text, and SQLite database.
- MCP tools: `rag_search`, `rag_ingest_file`, `rag_ingest_folder`, `rag_list_files`, `rag_remove_file`, `rag_status`.
- Supports TXT, Markdown, source code, JSON, XML, CSV, HTML, PDF, DOCX, XLSX, and PPTX.
- No hosted APIs. The embedding model is downloaded once by FastEmbed and then runs locally.

## Windows installation

1. Install 64-bit Python 3.10–3.12. Enable the Python launcher (`py`) during installation.
2. Extract this folder to a stable path, for example `D:\AI\lmstudio_rag`.
3. Double-click `install_windows.bat`. The first installation downloads dependencies and the embedding model may download on first indexing/search.
4. Run `test_install.bat`. It should show `status: ready` and the storage paths.
5. In LM Studio, open the MCP configuration file and merge the contents of `mcp.example.json`. Replace both example paths with your actual absolute path. Keep your existing MCP servers; do not overwrite the whole file.
6. Restart the MCP host / LM Studio and check that `local-filesystem-rag` is connected.

Example path if extracted to `D:\AI\lmstudio_rag`:
```json
{
  "mcpServers": {
    "local-filesystem-rag": {
      "command": "D:\\AI\\lmstudio_rag\\.venv\\Scripts\\python.exe",
      "args": ["D:\\AI\\lmstudio_rag\\rag_server.py"],
      "env": {
        "RAG_EMBED_MODEL": "BAAI/bge-small-en-v1.5",
        "RAG_TOP_K": "5"
      }
    }
  }
}
```

## Visible file system

All indexed content is kept in `rag_data` beside `rag_server.py`:

```text
lmstudio_rag/
  rag_server.py
  .venv/
  rag_data/
    rag.sqlite3             # document metadata, chunks, vectors, FTS index
    originals/              # byte-for-byte copies of indexed source files
    extracted/              # extracted UTF-8 text, one file per source
```

You can open, back up, or inspect these files using Explorer. Do not manually edit `rag.sqlite3` while the MCP server is running. Back up the whole `rag_data` directory.

## How to use it

Use the MCP tools exposed to the model:
- `rag_ingest_file(file_path)` to index one file.
- `rag_ingest_folder(folder_path, recursive=true)` to index a folder.
- `rag_search(query, top_k=5)` to retrieve relevant passages.
- `rag_list_files()` to see indexed files and paths.
- `rag_status()` to check health and storage paths.
- `rag_remove_file(document_id)` to remove a file from the index and storage.

Ask the model to search first, then answer **only from returned passages**, cite the filename and chunk index, and say when the knowledge base does not contain the answer. MCP tools are exposed to the model; the model must choose to call them. For best reliability, put this instruction in the model/system prompt:

> For questions about my local documents, call rag_search before answering. Use only retrieved passages for document-specific claims. State the source filename. If retrieval is weak or the answer is absent, say that the indexed files do not establish the answer. Never invent citations or pretend you searched when no tool result is present.

## Performance and limitations

- The default `BAAI/bge-small-en-v1.5` embedding model is relatively small and runs on CPU; it is separate from your LM Studio chat model and does not consume your M4000 VRAM by default.
- Retrieval loads indexed vectors into memory during search. For a few thousand chunks this is lightweight; for very large corpora, use a dedicated vector index.
- Scanned/image-only PDFs do not contain extractable text. OCR them first, then ingest the searchable PDF or extracted text.
- Password-protected or damaged files will return an ingestion error.
- It intentionally avoids file watchers: explicit ingestion is predictable and avoids silently indexing temporary files.
- The first run may need internet to download Python packages and the embedding model. After caching, runtime is local.
- Keep this service restricted to trusted local files. The MCP server can read any path the user explicitly passes to its ingestion tool; do not expose it to untrusted clients.

## Configuration

Environment variables:
- `LOCAL_RAG_DATA`: override storage directory.
- `RAG_EMBED_MODEL`: FastEmbed model name.
- `RAG_TOP_K`: default result count.
- `RAG_CHUNK_CHARS`: chunk size (default 1100).
- `RAG_CHUNK_OVERLAP`: overlap (default 160).
- `RAG_MAX_FILE_MB`: maximum source file size (default 100).

To run a quick test:
```powershell
.\.venv\Scripts\python.exe rag_server.py --status
.\.venv\Scripts\python.exe rag_server.py --ingest "C:\path\to\sample.pdf"
.\.venv\Scripts\python.exe rag_server.py --search "What does the policy say about access reviews?"
```
