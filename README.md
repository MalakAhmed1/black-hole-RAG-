# Black Hole RAG

A Retrieval-Augmented Generation (RAG) pipeline that answers questions about black holes by combining dense vector search, an optional keyword (BM25) search, and an LLM via Ollama. Source documents are PDFs stored in the `data/` folder.

## Project Structure

```
Black Hole RAG/
├── pyproject.toml
├── .python-version
├── data/                          # Source PDF documents
│   ├── black_holes_intro.pdf
│   ├── black_hole_field_guide_booklet.pdf
│   ├── brief_history_of_black_hole.pdf
│   └── space_exploration.pdf
├── chroma.db/                     # Persisted Chroma vector store (HNSW index + SQLite)
└── src/
    └── black_hole_rag/
        ├── __init__.py
        ├── main.py                # End-to-end pipeline entry point
        ├── loader.py              # PDF loading
        ├── chunker.py             # Chunking & chunk quality filtering
        ├── embed.py               # Embedding + Chroma vector store
        ├── search.py              # BM25 keyword search
        └── generator.py           # LLM answer generation (ChatOllama)
```

## What It Does

The pipeline in `main.py` runs the following steps in sequence:

1. **Load** — `loader.load_files` reads every `*.pdf` in `data/` using `PyPDFLoader`, returning one document per page and tallying per-file page counts.
2. **Chunk** — `chunker.chunking` splits the pages with a `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`).
3. **Filter** — `chunker.filter_chunks` drops low-quality chunks: any chunk whose text is empty, or where more than 30% of its non-empty lines are 2 characters or fewer, is discarded.
4. **Embed & Store** — `embed.data_embeddings` builds embeddings with the `mxbai-embed-large` Ollama model and upserts them into a **Chroma** vector store persisted under `chroma.db/`. If the directory already exists it opens the persisted store; otherwise it creates one from the chunks.
5. **Search** — A query is run through `embeds.similarity_search_with_score(query, k=3)`. `search.py` also provides a `keywoard_search` helper (BM25 via `rank_bm25`) over in-memory chunks, available as an alternate lightweight keyword search.
6. **Generate** — `generator.answer_question` sends the top chunks to `ChatOllama` (model `qwen3:4b`), building a prompt that instructs the model to answer only from the context and cite the filename and page.
7. **Relevance gate** — The top similarity score is checked: if the best score is `>= 0.7` it is treated as *irrelevant* and no answer is printed; otherwise the question is sent to the generator and the answer is displayed. (This threshold semantics is as currently coded.)

## Prerequisites

- **Python 3.14** (see `.python-version` / `requires-python`).
- **[Ollama](https://ollama.com)** running locally with the models pulled:
  - `mxbai-embed-large` (embedding model)
  - `qwen3:4b` (chat/LLM model)
- **PDF source documents** placed in `data/`.

## Setup

The project uses `uv` (build backend `uv_build`).

```bash
uv sync            # or: uv pip install -e .
```

Key dependencies: `langchain`, `langchain-chroma`, `langchain-community`, `langchain-ollama`, `pypdf`, `rank-bm25`, `pandas`.

## Usage

Run the full pipeline:

```bash
python -m black_hole_rag.main
```

or, with the installed entry point:

```bash
black-hole-rag
```

> Note: `main.py`