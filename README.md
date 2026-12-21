# RAG Against the Machine

A local Retrieval-Augmented Generation (RAG) pipeline for exploring and answering questions about the **vLLM codebase**.

The project combines repository ingestion, source-aware chunking, BM25 lexical retrieval, bounded context construction, and answer generation with **Qwen3-0.6B**. It also includes dataset-based retrieval evaluation using source-file and character-offset overlap.

> **Project context:** Developed as part of the 42 curriculum. This repository contains the RAG implementation, evaluation datasets and tooling, and a local copy of the vLLM 0.10.1 source used as the retrieval corpus.

## At a glance

| Component | Implementation |
|---|---|
| Language | Python |
| Retrieval | BM25 with `rank-bm25` |
| Generation | Qwen3-0.6B via Hugging Face Transformers |
| Data models | Pydantic |
| CLI | Python Fire |
| Dataset evaluation | Recall@k with source-interval overlap |
| Environment and dependencies | `uv` |

## Architecture

```mermaid
flowchart TD
    A["vLLM source repository"] --> B["File ingestion"]
    B --> C["Python / Markdown chunking"]
    C --> D["BM25 indexing"]
    D --> E["Persisted index"]
    Q["User question"] --> F["Top-k retrieval"]
    E --> F
    F --> G["Bounded context builder"]
    G --> H["Prompt builder"]
    H --> I["Qwen3-0.6B"]
    I --> J["Generated answer"]
    F --> K["Retrieved source metadata"]
    K --> L["Recall@k evaluation"]
```

The implementation is split into focused modules:

| Module | Responsibility |
|---|---|
| `src/ingestion.py` | Reads Python and Markdown files from a repository |
| `src/chunking.py` | Splits source files into bounded chunks |
| `src/indexing.py` | Tokenizes chunks, builds BM25, and persists the index |
| `src/retrieval.py` | Validates queries and retrieves top-k chunks |
| `src/generation.py` | Builds context and prompts, then runs Qwen inference |
| `src/evaluation.py` | Computes Recall@k from expected and retrieved source intervals |
| `src/datasets.py` | Loads and writes Pydantic dataset models |
| `src/models.py` | Defines chunks, sources, questions, and result schemas |
| `src/cli.py` | Exposes indexing, search, answer, and evaluation workflows |

## Retrieval pipeline

### 1. Repository ingestion

`RepositoryLoader` recursively scans the configured repository and reads files with `.py` and `.md` extensions. File content is read as UTF-8, with decoding errors ignored.

The default corpus path is:

```text
data/raw/vllm-0.10.1
```

### 2. Source-aware chunking

Two chunkers apply different boundary rules:

- **PythonChunker** prefers a newline boundary to avoid splitting a line of code.
- **TextChunker** prefers a newline, then a space, and otherwise uses the maximum boundary.

The default maximum chunk size is **2,000 characters**. Each chunk stores its source path and its start/end character offsets, allowing retrieved passages to be traced back to the original file.

### 3. BM25 indexing and retrieval

The project uses the lexical BM25 algorithm through `rank-bm25`.

Before indexing, text is normalized by:
- splitting common camel-case boundaries;
- replacing underscores with spaces;
- lowercasing and extracting alphanumeric tokens.

The indexed text includes both the file path and chunk content. The resulting index is persisted under `data/index`, so search commands can reuse it without re-ingesting the repository.

At query time, the same tokenizer is applied to the question and BM25 ranks the indexed chunks. The requested top-k chunks are returned in descending score order.

### 4. Context construction and generation

For answer generation, retrieved chunks are assembled with source paths and character ranges. The context builder enforces a maximum character budget (8,000 characters by default).

The prompt instructs the model to:
- answer using only the supplied context;
- avoid relying on external knowledge;
- acknowledge when the retrieved sources are insufficient;
- refer to source file names when useful.

The default language model is `Qwen/Qwen3-0.6B`, loaded with Hugging Face Transformers. Generation uses deterministic decoding (`do_sample=False`) with a maximum of 80 new tokens.

## Evaluation

The project includes datasets for code and documentation questions, with expected answers and source intervals.

`RecallEvaluator` compares the expected source intervals with the retrieved intervals. A source is counted as found when:
- the file paths match; and
- the overlap covers at least **5% of the expected source interval**.

Recall@k is then calculated over the evaluated questions for the selected values of k.

The repository documents the original evaluation targets:

| Dataset | Required Recall@5 |
|---|---:|
| Documentation | 80% |
| Code | 50% |

**Measured results are not published in this README.** The previous README contained placeholder values rather than measured results. No performance numbers are claimed here.

## Getting started

### Requirements

- Python **3.10 or newer**
- `uv`
- The dependencies declared in `pyproject.toml`
- Sufficient memory and compute resources to load the Qwen model for generation

### Install dependencies

```bash
uv sync
```

Or use the Makefile shortcut:

```bash
make install
```

### Build the retrieval index

Run this from the repository root:

```bash
uv run python -m src index --max_chunk_size 2000
```

The command reads the default vLLM corpus at `data/raw/vllm-0.10.1` and saves the index under `data/index`.

### Search the indexed repository

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 10
```

The retrieved chunks and structured source metadata are written under `data/output/`.

### Generate an answer

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 10
```

This retrieves relevant chunks, builds a bounded context, creates a prompt, loads Qwen3-0.6B, and saves the generated answer and intermediate artifacts under `data/output/`.

### Search a question dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results
```

### Generate answers from saved search results

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answers \
  --limit 3
```

### Evaluate retrieval results

```bash
uv run python -m src evaluate \
  --answer_path data/output/search_results/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5
```

### Run code-quality checks

```bash
make lint
```

## Design decisions and trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| BM25 instead of vector embeddings | Lightweight lexical baseline with straightforward CPU-based indexing and retrieval | Less effective when a query uses different wording from the source |
| Separate Python and text chunkers | Uses boundaries appropriate to source code and prose | Does not perform syntax-tree-aware code chunking |
| Character offsets in every chunk | Makes retrieval traceable and supports interval-based evaluation | Offsets depend on the exact source corpus version |
| Persisted BM25 index | Avoids rebuilding the index for each search | The index must be rebuilt if the source corpus or chunking configuration changes |
| Bounded retrieved context | Controls the amount of text sent to the language model | Relevant information may be truncated when the context budget is reached |
| Context-grounded prompt | Encourages answers to stay within retrieved material | Prompt instructions alone cannot guarantee factual correctness |

## Repository layout

```text
.
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── indexing.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── evaluation.py
│   ├── datasets.py
│   ├── models.py
│   ├── cli.py
│   └── __main__.py
├── tests/
├── data/
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   └── raw/
│       └── vllm-0.10.1/
├── exam_files/
├── moulinette/
├── pyproject.toml
├── uv.lock
├── Makefile
└── README.md
```

The repository also contains course/evaluation material and packaged copies of some resources. These are retained in the current repository; their necessity and redistribution terms should be reviewed separately before any repository cleanup.

## Current limitations

- Retrieval is lexical BM25; there is no embedding-based or hybrid retrieval path in the current implementation.
- Chunking uses character boundaries and does not parse Python syntax trees.
- The context budget is measured in characters rather than model tokens.
- The generation prompt asks the model to ground its answer in retrieved context, but this is not a formal guarantee against hallucinations.
- The repository does not currently publish measured Recall@k, indexing-time, or throughput results.
- The existing retrieval test file references module paths that do not match the current `src/` layout. Test-suite health should be verified and the stale test updated separately.
- A clean installation, full indexing run, model inference run, and end-to-end evaluation have not been independently validated as part of this documentation change.

## Author

**Aurore Rakotoarivony**  
42 curriculum project
