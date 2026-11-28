# SweepWise bilingual retrieval dataset — 100 cases

This version extends `bilingual_v1` from 16 to **100** cases while preserving all
16 original cases unchanged. Each of 50 question families has a Chinese and an
English query, using the corresponding language's knowledge index.

| Property | Count |
| --- | ---: |
| Chinese / English queries | 50 / 50 |
| Answerable / corpus-unanswerable | 80 / 20 |
| Dev / test queries | 40 / 60 |
| Translation families | 50 |
| Multi-evidence queries | 16 |

Coverage includes cleaning performance, fault symptoms, consumable maintenance,
app settings, scenarios, buying parameters/comparisons, multiple pieces of
evidence, and questions requiring private or live information absent from the
knowledge corpus. The latter may be answerable by other tools; they are negative
controls specifically for **document retrieval**, not for the entire Agent.

Evidence comes from both language versions of five source types: vacuum/mop FAQ,
robot-vacuum FAQ, maintenance, troubleshooting and buying guidance. All evidence
is copied exactly from source text, with filenames retained. `provenance.json`
records source-file fingerprints, counts and the dataset fingerprint.

The test/development split keeps each translation family together. This is a
corpus-authored development set that includes previously inspected seed cases,
not real customer logs or an independently held-out benchmark. Similar topics
and source chunks can occur in both splits. Do not infer production accuracy or
statistical significance from these results. Product claims in the corpus are
not independently verified by the evaluation author.

Labels remain **draft**. Reference matching can miss equivalent answers from
other passages. A person must review pooled/all-document relevance judgments
before publishing reviewed benchmark scores. Multi-evidence queries contain
multiple reference items; some items can reside in the same indexed chunk.

## Collect and score

From the Agent-master root, with working application/evaluation environments:

```powershell
.\.venv\Scripts\python.exe -m evaluation.retrieval prepare --cases evaluation/datasets/bilingual_v2_100/cases.json --snapshot evaluation/artifacts/bilingual-100-v1
.\.venv\Scripts\python.exe -m evaluation.retrieval run --snapshot evaluation/artifacts/bilingual-100-v1 --out evaluation/runs/bilingual-100-v1 --repeats 1
.\.venv-eval\Scripts\python.exe -m evaluation.score_ragas --run evaluation/runs/bilingual-100-v1/run.json --qrels evaluation/artifacts/bilingual-100-v1/qrels.draft.json --out evaluation/runs/bilingual-100-ragas-v1 --allow-draft
```

Each output directory must be new. Four retrieval modes share one embedding
query per case; with language-specific warmup this is 102 logical embedding
queries for one run (provider retries may issue extra requests). BGE reranking
uses the local model. Chat generation is not part of this experiment.

To perform label review, use `review.pool.csv` or `review.all.csv` from the new
retrieval run and follow [the Ragas guide](../../RAGAS.md). Any new dataset edits
require a new snapshot and labels; do not reuse 16-case or older 36-case qrels.
