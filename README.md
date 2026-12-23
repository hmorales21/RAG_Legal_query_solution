# RAG Legal Query Solution: Mexican Public Works Laws

A RAG (Retrieval-Augmented Generation) system that answers questions about Mexican public works laws,
at the federal level and for the State of Veracruz. It is based on an earlier notebook about Indian laws,
adapted to a new dataset and to run fully locally (no API keys).

## Contents

| File | What it is |
|---|---|
| `Mexican_Laws_Ingest.ipynb` | Ingest pipeline. Downloads the laws, selects the public works ones, splits them into chunks, embeds them and saves everything in a SQLite database. |
| `Mexican_Laws_Retrieval.ipynb` | Retrieval module. Answers questions over the database with a LangGraph pipeline, and includes a demo and an evaluation. |
| `eval_results_summary_mx.csv` | Per-question results of the evaluation in the retrieval notebook. |

Both notebooks are saved with their outputs, so they can be read without running them.

## How it works

**Ingest**
- Source: the [legalize-mx](https://huggingface.co/datasets/elimoralsmendox/legalize-mx) dataset (Mexican laws in Markdown).
- Selection: laws whose title matches a keyword list (obras públicas, desarrollo urbano, protección civil, etc.), federal and Veracruz only, in force only. Result: 26 laws.
- Chunking: follows the structure of the law. Each article is a parent; long articles are split into children at fracciones and incisos. Each child gets a header with the law, chapter and article.
- Embeddings: `qwen3-embedding:4b` with Ollama.
- Storage: SQLite with [sqlite-vec](https://github.com/asg017/sqlite-vec) for vector search and FTS5 for BM25 keyword search.

**Retrieval**
- Hybrid search (vectors + BM25) combined with RRF, then MMR for variety.
- Filter by jurisdiction when the question mentions Veracruz or federal.
- Reranking with `BAAI/bge-reranker-v2-m3`.
- Answer generation with `qwen3.5:4b` (Ollama). The answer cites the law and article, and is in the language of the question.
- If the reranker confidence is low, the model still answers but warns that the evidence is weak.
- Conversation memory in SQLite, so follow-up questions work.

## Why the database is not in the repo

The ingest notebook creates `mx_public_works_laws.db`, which is about 77 MB. It's not included because:

- It's a generated file. It can be rebuilt from the public dataset by running the ingest notebook, so storing it adds nothing that the code doesn't already give.
- It's too big for a normal git repo. GitHub warns above 50 MB and rejects files above 100 MB, and every new version of a binary file adds its full size to the history.
- It depends on the dataset version and the embedding model. If either changes, the database has to be rebuilt anyway.

Building it takes about 9 minutes on a laptop GPU (RTX 5050, 8 GB). The conversation memory file
(`mx_laws_rag_memory.db`) is also not included; the retrieval notebook creates it on first use.

## How to run

Requirements:
- Python 3.10+ with Jupyter
- [Ollama](https://ollama.com) running locally, with the two models:
  ```
  ollama pull qwen3-embedding:4b
  ollama pull qwen3.5:4b
  ```
- An NVIDIA GPU is recommended (the reranker also works on CPU, but slower)

Steps:
1. Run `Mexican_Laws_Ingest.ipynb`. It downloads the dataset (~480 MB, cached by Hugging Face) and creates `mx_public_works_laws.db`.
2. Run `Mexican_Laws_Retrieval.ipynb`. It downloads the reranker (~2.2 GB) the first time.

Each notebook installs its packages in its first cell.

Windows note: with Anaconda, numpy and the CUDA version of torch can crash the kernel because both
load OpenMP. The retrieval notebook sets `MKL_THREADING_LAYER=SEQUENTIAL` before importing numpy to avoid it.

## Results

Evaluated on 20 questions written for this project, each checked against the article text:

| Metric | Result |
|---|---|
| Retrieval recall@6 | 0.95 (19 of 20) |
| Retrieval MRR | 0.88 |
| Citation Correctness (DeepEval, 10 questions) | 10/10 passed |
| Answer Relevancy (DeepEval, 10 questions) | 10/10 passed |
| Faithfulness (DeepEval, 10 questions) | 8/10 passed |

The DeepEval scores use the same local 4B model as judge, so they are only a rough signal. The retrieval
metrics don't depend on an LLM and are more reliable.

## Known limitations

- The NOMs (Normas Oficiales Mexicanas) in the keyword list are not in the dataset, so they are not covered.
- "Ley 825" in Veracruz is the labor conciliation law, not a public works law. The state public works law is Ley Número 233, which is included.
- The IFE (federal electoral institute) regulation on public works is included by the keyword filter and sometimes ranks above the main federal law (LOPSRM). It can be removed with `DENY_IDS` in the ingest notebook.
- No municipal regulation of Veracruz matched the keywords in the current dataset version.
