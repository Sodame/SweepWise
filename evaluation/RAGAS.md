# Ragas integration: reproducible retrieval evaluation

## Scope

Phase one adds offline ID-based Recall@K scoring with Ragas **0.4.3**, checked
against SweepWise's binary-relevance metrics. MRR, nDCG, Precision and HitRate
remain in `metrics.py`. This does not yet evaluate generated answers, tool
selection, faithfulness, or refusal accuracy.

The evaluator does not load `.env`, initialize application models, open Chroma,
or invoke an LLM. Ragas analytics are disabled before importing Ragas.
Retrieval collection is a separate operation: dense/hybrid/rerank experiments
use the application's embedding service and local reranker.

## Environment

Use a separate evaluation environment. Do not install the evaluation lock file
over the application's environment: it intentionally has its own dependency set.
The tested platform is Windows x64 / CPython 3.12.12. Other platforms need their
own compatibility check. The application environment remains unchanged.

```powershell
# New machine: create with a working Python 3.12 interpreter.
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/Scripts/python.exe -r requirements-eval.lock.txt

# Run the offline evaluation tests; no API keys are required.
$env:RAGAS_DO_NOT_TRACK = 'true'
.\.venv-eval\Scripts\python.exe -m pytest -c pytest-eval.ini
```

`requirements-eval.txt` declares direct dependencies; `requirements-eval.lock.txt`
pins all installed evaluation packages. Ragas 0.4.3 imports the legacy VertexAI
module, so `langchain-community==0.4.1` is explicitly pinned: 0.4.2 fails to import.
The documented ID recall class remains a legacy API in this release. Its expected
deprecation warning is not a scoring failure. All such imports live in
`ragas_adapter.py`; upgrade deliberately and rerun the compatibility tests.

The original missing application Python launcher has now been repaired. Both
`.venv` and `.venv-eval` use Python 3.12.12 under `.venv-eval-runtime/`; retain
that runtime directory. Existing application dependencies were preserved.
Fresh bilingual collection and scoring have completed: see
[archive/BILINGUAL_100_RESULTS.md](archive/BILINGUAL_100_RESULTS.md) for results, review files and backup details.

## Re-score the existing historical run (no network or model calls)

From the project root, where the local historical files are available:

```powershell
.\.venv-eval\Scripts\python.exe -m evaluation.score_ragas --run evaluation/runs/starter-v1/run.json --qrels evaluation/artifacts/starter-v1/qrels.draft.json --out evaluation/runs/ragas-starter-check --allow-draft
```

Choose a new output directory each time. Existing reports are never overwritten.
Historical files are ignored by Git and are not available in a fresh clone.
Without them, run the synthetic offline tests or collect a new experiment.
The `--allow-draft` switch is required because old labels are incomplete draft
reference matches. These scores are diagnostic, not reviewed benchmark results.
Historical English questions target Chinese documents; they are reported as
`en -> zh` instead of being relabeled as English-corpus retrieval.

## Create a new bilingual experiment

The default dataset is now `evaluation/datasets/bilingual_v2_100/cases.json`:
100 cases (50 Chinese and 50 English), 80 answerable and 20 unanswerable,
with 40 dev and 60 test cases. The original 16-case dataset remains unchanged.
Use the [100-case workflow](datasets/bilingual_v2_100/README.md) and new output
directories for this version; the historical directory names below are examples.
New snapshots require explicit `corpus_language`. Chinese and English documents
are read from their respective existing indexes. Source/text/page/language
determine the frozen document ID; changing the corpus requires new labels.

```powershell
# Collection uses the application environment, not the scoring environment.
.\.venv\Scripts\python.exe -m evaluation.retrieval prepare --snapshot evaluation/artifacts/bilingual-v1
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/bilingual-v1 --out evaluation/runs/bilingual-pool-v1 --split all --repeats 1
```

Default modes: bm25, dense, hybrid, rerank; candidate limit: 12; K: 1, 3, 5, 10.
`--modes bm25` avoids embedding requests. Warmup is excluded from recorded query
latency. Each language is warmed up separately. Mid-run index changes are rejected.
Reranker errors are recorded as failed queries, not silently counted as successful
hybrid fallback. The run stores complete retrieved passage text, not UI previews.

## Review labels, then score

1. Open `review.pool.csv` (or `review.all.csv`) in the new run directory.
2. Inspect each query/passage pair and explicitly enter `grade` 0 or 1.
3. Check equivalent passages outside the pool before calling labels exhaustive.
4. Keep translations/paraphrases in the same dev/test split. Do not tune on test.

```powershell
.\.venv-eval\Scripts\python.exe -m evaluation.retrieval freeze --snapshot evaluation/artifacts/bilingual-v1 --review evaluation/runs/bilingual-pool-v1/review.pool.csv --reviewer YOUR_NAME --scope pooled --output evaluation/artifacts/bilingual-v1/qrels.reviewed.json
.\.venv-eval\Scripts\python.exe -m evaluation.score_ragas --run evaluation/runs/bilingual-pool-v1/run.json --qrels evaluation/artifacts/bilingual-v1/qrels.reviewed.json --out evaluation/runs/bilingual-ragas-v1
```

`freeze` and scoring are offline and can use `.venv-eval`. No labels are
automatically promoted to reviewed. A fresh all-split seed run is a development
exercise; use independently reviewed, held-out cases for final benchmark claims.
For exhaustive review, every query must judge every document in its target
language corpus. The exported `.tsv` is four-column TREC qrels, not BEIR TSV.

## Outputs and interpretation

- `ragas-report.json`: input fingerprints, exact Ragas version, per-case metrics,
  language/corpus/split summaries and full-context samples for later evaluation.
- `summary.csv`: macro metrics, query counts, error rates and original run latency.
- `per-query.csv`: individual scores and recorded errors.
- `report.md`: readable comparison with draft status clearly displayed.

Recall@K uses unique top-K document IDs and the full annotated relevant set.
Ragas ID recall and local recall must agree within absolute tolerance `1e-12`.
Answerable queries with retrieval errors or empty results score zero. Unanswerable
queries have null ranking metrics and are excluded from macro recall, not counted
as perfect successes. Repeats are averaged per query first. Missing or duplicate
query/mode/repeat rows, invalid IDs, mismatched hashes, wrong-language results,
non-finite latencies and altered captured contexts are rejected.

Saved-run scoring is deterministic; new cloud embedding queries and model-based
judgments are not guaranteed deterministic. P50/P95 refer to the original
retrieval run, not offline scoring or end-to-end conversation latency.

## Future answer/Agent evaluation

Capture the actual final answer and evidence provided during that same generation.
For knowledge answers this means full retrieved passages; weather/report answers
also require tool evidence. Do not reconstruct evidence from truncated UI sources
or re-retrieve after generating the answer. Configure a separate judge client,
verify structured output support, then adopt the collections API for Faithfulness
and correctness metrics with human calibration. This phase does not implement or
call a judge model.

## Backup and rollback

The local pre-change backup is `.refactor-backup/ragas-20261025-204115/source/`.
Its parent contains the initial Git status and a SHA-256 manifest. It includes
118 source/documentation/data/evaluation files, including uncommitted source.
It deliberately excludes secrets, virtual environments, runtime databases,
logs, node_modules and generated frontend output. It is a code backup, not a
whole-machine or database backup.

To roll back this integration, first save any later edits. Restore `.gitignore`,
`evaluation/retrieval.py` and `evaluation/README.md` from that backup. Remove only
the newly introduced evaluator files, dataset, test/config and requirement files
listed in the integration change list. Existing application source and dependency
files were not changed. Keep `.venv-eval*` until you no longer need these reports.
Do not restore the entire old source tree over unrelated subsequent changes.

## Official references

- [ID-based context recall](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/)
- [Evaluation schemas](https://docs.ragas.io/en/stable/references/evaluation_schema/)
- [Migration to collections](https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/)
- [Model adapters](https://docs.ragas.io/en/stable/howtos/llm-adapters/)
