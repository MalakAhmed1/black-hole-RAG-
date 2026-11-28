# Black Hole RAG

A local Retrieval-Augmented Generation (RAG) agent for answering questions about black holes. It ingests PDF documents, builds embeddings with a local Ollama model, stores them in a Chroma vector store, and answers free-text questions using a small LLM — entirely on your machine.

## Project Layout

```
Black Hole RAG/
├── .python-version               # Pinned to Python 3.14
├── pyproject.toml                # Project metadata, dependencies, build config
├── README.md
├── data/                         # Source PDF documents
│   ├── black_holes_intro.pdf
│   ├── black_hole_field_guide_booklet.pdf
│   ├── brief_history_of_black_hole.pdf
│   └── space_exploration.pdf
├── chroma.db/                    # Persisted Chroma vector database (auto-generated)
└── src/
    └── local_cv_agent/
        ├── __init__.py
        ├── main.py               # End-to-end pipeline + sample query
        ├── loader.py             # Load all PDFs from data/
        ├── chunker.py            # Split PDFs into manageable chunks
        ├── embed.py              # Embed chunks and persist / load Chroma store
        ├── search.py             # BM25 keyword search helper
        └── generator.py          # LLM-generated answer from retrieved context
```

## Requirements

- Python `3.14` (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) for dependency management
- [Ollama](https://ollama.com/) running locally with the embedding/chat models pulled:
  - Embedding model: `mxbai-embed-large`
  - Chat model: `qwen3:4b`

## Setup

Install dependencies (using `uv`):

```shell
uv venv
uv sync
```

Make sure the required Ollama models are available locally:

```shell
ollama pull mxbai-embed-large
ollama pull qwen3:4b
```

## Usage

The full pipeline is driven from `src/local_cv_agent/main.py`. Run it to load the data, build (or reuse) the vector store, and answer a sample question:

```shell
python -m src.local_cv_agent.main
```

Or run it as the installed console script (declared in `pyproject.toml` as `local-cv-agent`):

```shell
local-cv-agent
```

## How It Works

The pipeline in `main.py` runs the following stages in order:

1. **Load** (`loader.py`)

   - Walks `data/` and reads every `*.pdf` with `PyPDFLoader`, producing one LangChain `Document` per page. Carries the file path as the `source` metadata.
2. **Inspect**

   - Counts total pages, empty pages, and counts chunks contributed by each source file (used for debugging; output is currently commented out).
3. **Chunk** (`chunker.py`)

   - `chunking()` splits the page documents with `RecursiveCharacterTextSplitter` at `chunk_size=1000` and `chunk_overlap=200`.
   - `filter_chunks()` removes empty chunks and any chunk where more than 30% of its non-empty lines are very short (≤ 2 characters), which catches noisy or low-value pages.
4. **Embed & Store** (`embed.py`)

   - `data_embeddings()` creates an `OllamaEmbeddings` encoder (`mxbai-embed-large`) and a persistent `Chroma` collection at `chroma.db/`.
   - If `chroma.db/` already exists, the existing store is **reused** (no re-embedding). Otherwise it is built from the cleaned chunks and persisted to disk.
5. **Search** (`search.py`)

   - Vector similarity search is done via `Chroma.similarity_search_with_score(query, k=3)` in `main.py`.
   - A BM25 keyword search helper (`keywoard_search`) is also available in `search.py` for lexical retrieval
