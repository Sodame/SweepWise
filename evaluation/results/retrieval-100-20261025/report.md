# Retrieval evaluation (draft, reference_matches_only)

| Mode | Recall@3 | HitRate@3 | MRR@3 | nDCG@3 | P50 ms | P95 ms | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.5813 | 0.6250 | 0.4750 | 0.4890 | 15.4485 | 44.7291 | 0.0000 |
| dense | 0.6562 | 0.7000 | 0.5542 | 0.5594 | 1348.5553 | 3130.5359 | 0.0000 |
| hybrid | 0.7937 | 0.8375 | 0.6854 | 0.6931 | 1363.0960 | 3139.0939 | 0.0000 |
| rerank | 0.8750 | 0.9250 | 0.8250 | 0.8136 | 5740.4770 | 7780.7210 | 0.0000 |

- Recall denominator is all annotated relevant passages for each query.
- Unjudged passages are nonrelevant; draft reference matches are incomplete judgments.
- Unanswerable cases are excluded from ranking metrics, not counted as perfect recall.
- Failed retrievals receive zero ranking scores for answerable queries; failed latency is excluded.
- Corpus routing follows explicit corpus_language; legacy v1 cases use the Chinese corpus.
- K>3 is an offline diagnostic; production currently supplies top 3 passages.
- Retrieval metrics do not measure answer correctness, hallucination, or Agent tool selection.
