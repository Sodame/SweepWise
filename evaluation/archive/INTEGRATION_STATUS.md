# Ragas integration verification — 2026-10-25

## DeepEval extension — 2026-10-26

Added a separate `.venv-deepeval` environment pinned to DeepEval 4.3.1.
`generate_answers` replays frozen retrieval contexts through the production RAG
prompt/model; `score_deepeval` evaluates saved answers with a configurable judge.
Default metrics are answer relevancy and faithfulness; contextual precision and
contextual recall are optional. This is component evaluation, not Agent tool
selection or end-to-end chat evaluation. See [DEEPEVAL.md](DEEPEVAL.md).

Offline verification: 31 DeepEval integration tests passed, including CLI previews
and invalid-score handling. The original 41 Ragas/dataset tests remain unchanged.
The Ragas dependency environment and retrieval outputs are unchanged.

Live verification: four bilingual cases completed using qwen-plus for both
generation and judging, with 36 judge requests and no scoring errors. Four
reference-based metric entries were explicitly skipped for unanswerable cases.
The original qwen3-max configuration returned HTTP 404 / Model not exist, so this
smoke run is not evidence of that configured model working. Its failed generation
artifact is retained. See [DEEPEVAL_RESULTS.md](DEEPEVAL_RESULTS.md) for scores,
sample sizes, limitations and exact paths. No full 100-case answer run was made.

## Latest update: 100-case bilingual evaluation completed

The default dataset now has 100 cases (50 per language), 80 answerable and 20 negative controls.
All 400 real retrieval rows completed and were cross-checked with Ragas; 41 offline evaluator tests pass.
See [BILINGUAL_100_RESULTS.md](BILINGUAL_100_RESULTS.md) for exact metrics and limitations.
Labels remain draft, and the previous 16-case dataset and reports are preserved.

## Previous update: 16-case live bilingual evaluation completed

See [BILINGUAL_RESULTS.md](BILINGUAL_RESULTS.md) for the fresh zh-to-zh and en-to-en results.
The application environment is restored. 68 application tests and 36 evaluator tests pass.
64 fresh retrieval rows over 651 indexed passages were scored with Ragas; no retrieval errors.
New results still use draft labels and are not an independently reviewed benchmark.

## Original integration verification

- Python 3.12.12 / Windows x64, Ragas 0.4.3, langchain-community 0.4.1.
- 36 offline evaluation tests passed (9 existing plus 27 new parametrized cases).
- Tests exercise the real Ragas metric, language routing with controlled stores,
  all four runner modes with controlled retrievers, CLI output, non-overwrite,
  duplicate/missing rows, language mismatch, hash mismatch, label scope, null
  scores, failures, repeat aggregation and external-network blocking.
- Re-scored 144 saved retrieval rows: 36 historical queries x 4 modes, K=1/3/5/10.
  All answerable Recall@K values agree with the existing implementation within
  absolute tolerance 1e-12. Unanswerable results remain null.
- Local diagnostic report: `runs/ragas-starter-v1-20261025/report.md`.

## Limits

- The historical run has draft reference-match labels and uses the older corpus.
  Re-scoring it is not a fresh live retrieval benchmark or an independently
  reviewed accuracy measurement.
- The new 16-case bilingual seed dataset is draft, with 12 answerable cases and
  4 negative controls. No human review is claimed.
- The original integration made no model calls. The follow-up now ran real query
  embeddings and local BGE scoring against both indexes. Answer/Agent quality is
  still outside this retrieval evaluation.
- The missing application Python launcher has now been restored, and the full
  68-test application suite passes with external network blocked.
- Ragas emits an expected IDBasedContextRecall legacy-import deprecation warning.
  The exact tested release is pinned; migration to 1.0 is not assumed compatible.

## Changed existing files

- `.gitignore`: allow evaluation source/data, retain generated-artifact exclusions.
- `evaluation/retrieval.py`: explicit language routing, v2 language-scoped IDs,
  per-language warmup/review, complete captured contexts, legacy scoring support.
- `evaluation/README.md`: point to the new workflow and distinguish legacy data.

## Added files

- `requirements-eval.txt`, `requirements-eval.lock.txt`, `pytest-eval.ini`
- `evaluation/schema.py`, `evaluation/ragas_adapter.py`, `evaluation/score_ragas.py`
- `evaluation/conftest.py`, `evaluation/test_ragas_integration.py`
- `evaluation/datasets/bilingual_v1/cases.json`, `evaluation/datasets/bilingual_v1/README.md`
- `evaluation/RAGAS.md`, `evaluation/INTEGRATION_STATUS.md`

Local-only additions: `.venv-eval/`, `.venv-eval-runtime/`, the ignored diagnostic
report directory and `.refactor-backup/ragas-20261025-204115/`. No Git commit/push
was performed. Main application source, runtime databases, `.env`, existing
README files at the project root and `requirements.txt` were not modified.
