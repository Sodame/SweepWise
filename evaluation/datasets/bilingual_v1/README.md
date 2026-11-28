# Bilingual retrieval seed dataset

16 draft cases: 8 Chinese and 8 English, comprising 12 answerable cases and 4
unanswerable controls. Eight paired families are kept together across dev/test.
The six answerable families cover grease, vacuum-only mode, water flow, mop
washing, carpet avoidance and warped wooden flooring. Two control families ask
for private order information or a household password absent from the corpus.

References are exact excerpts from `data/zh/扫拖一体机器人100问.txt` and
`data/en/vacuum_mop_robot_100_questions.txt`. They establish corpus evidence,
not independently verified product specifications or general cleaning advice.

`query_language` and `corpus_language` are explicit. Translation pairs stay in
the same split. This small seed set is for integration/development, not a
representative held-out business benchmark. Do not report its scores as
production accuracy. Prepared reference-match qrels remain **draft** until a
person reviews passage relevance, including equivalent evidence elsewhere.

Use the workflow in [the Ragas guide](../../RAGAS.md). The archived `evaluation/archive/cases.json`
and historical starter-v1 artifacts are preserved as the old cross-language dataset.
