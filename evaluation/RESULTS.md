# SweepWise evaluation results

All numbers below are copied from the versioned files in [`results/`](results/).
Labels are **draft** (`reference_matches_only`): the 100 cases were written by the
author from the knowledge base, not taken from real user logs, and have not yet
been through independent human relevance review. Treat these as development
diagnostics, not production accuracy.

## Dataset

[`datasets/bilingual_v2_100`](datasets/bilingual_v2_100/README.md): 100 cases,
50 Chinese and 50 English (50 translation pairs that share a split).
80 are answerable from the knowledge base and 20 are unanswerable controls; 16 need
two pieces of evidence. Each language is routed to its own index
(Chinese: 326 chunks, English: 325 chunks).

## 1. Retrieval (2026-10-25)

Single run, top-12 candidates, BGE reranker on CPU, no chat model called.
Recall/MRR/HitRate are averaged over the 80 answerable queries.

| Strategy | Recall@3 | MRR@3 | HitRate@3 | nDCG@3 | P50 latency | P95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 58.1% | 0.475 | 62.5% | 0.489 | 15 ms | 45 ms |
| Dense (DashScope `text-embedding-v4`) | 65.6% | 0.554 | 70.0% | 0.559 | 1.35 s | 3.13 s |
| Hybrid (weighted RRF) | 79.4% | 0.685 | 83.8% | 0.693 | 1.36 s | 3.14 s |
| Hybrid + BGE rerank | **87.5%** | **0.825** | **92.5%** | **0.814** | 5.74 s | 7.78 s |

Source: [`results/retrieval-100-20261025/summary.json`](results/retrieval-100-20261025/summary.json)
(per-language rows in `summary.csv`, run environment and code hashes in `environment.json`).

What this shows and what it does not:

- Reranking adds about 8 points of Recall@3 over hybrid fusion, but costs about 4.4 s
  of P50 latency on CPU. That is the main open trade-off.
- Latency is serial retrieval only (no generation, HTTP or SSE). Dense latency is
  dominated by the embedding API call.
- Recall@3 is evidence retrieval, not answer accuracy. Unanswerable queries are
  excluded from ranking metrics; the retriever still returns passages for them.
- Ten reranked cases still miss some or all reference passages (listed in
  `report.md`); some may be label gaps rather than retrieval errors.

## 2. Answer quality with DeepEval (2026-10-26)

The rerank top-3 contexts from the run above were frozen, answers were generated with
the production RAG prompt, and an LLM judge scored them. Generator and judge are both
`qwen-plus` (temperature 0 for the judge, threshold 0.7). This evaluates the RAG
component only, not full Agent replies or tool selection.

| Metric | Scored cases | Mean | Pass rate (≥ 0.7) |
| --- | ---: | ---: | ---: |
| Answer relevancy | 100 | 0.953 | 93.0% |
| Faithfulness | 100 | 0.931 | 86.0% |
| Contextual precision | 80 | 0.904 | 85.0% |
| Contextual recall | 79 (+1 judge error) | 0.949 | 91.3% |

Source: [`results/deepeval-100-20261026/report.md`](results/deepeval-100-20261026/report.md);
per-case scores and judge reasons are in `per-query.csv`.

- Contextual metrics are skipped for the 20 unanswerable cases. Correct refusal is not measured.
- One judge call (`warped_wood_zh`, contextual recall) failed schema validation and is reported as an error, not dropped.
- Usage reported by the provider: 72,715 tokens for 100 generations; 769,417 tokens for 1,019 judge calls. Cost was not estimated.
- Same model as generator and judge can bias scores upward; a different judge model has not been tried yet.

## Failure found by the evaluation

The first answer-generation run used the app's configured `qwen3-max` and all
generations failed. DashScope returned `HTTP 404 InvalidParameter: Model not exist`,
but LangChain's Tongyi error handling raised `KeyError: 'request'` instead, hiding the
real cause. The evaluation CLI now takes `--model` for a per-process override; the app
default still needs to be checked for the account's region. Details:
[`archive/DEEPEVAL_RESULTS.md`](archive/DEEPEVAL_RESULTS.md).

## Reproduce

Offline tests (no keys, no network, no model weights):

```powershell
.\.venv\Scripts\python.exe -m pytest                                  # application, 69 tests
.\.venv-eval\Scripts\python.exe -m pytest -c pytest-eval.ini          # dataset, metrics, Ragas
.\.venv-deepeval\Scripts\python.exe -m pytest -c pytest-deepeval.ini  # DeepEval adapters
```

Live retrieval run (needs a DashScope key, built indexes and the local reranker):

```powershell
.\.venv\Scripts\python.exe -m evaluation.retrieval prepare --snapshot evaluation/artifacts/bilingual-100
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/bilingual-100 --out evaluation/runs/bilingual-100 --split all --repeats 1
```

Answer generation and judging: see [DEEPEVAL.md](DEEPEVAL.md). Ragas ID-recall
cross-check: see [RAGAS.md](RAGAS.md). Generated `runs/` and `artifacts/` are not
versioned because they contain every ranked chunk (the 100-case `run.json` is 32 MB).
