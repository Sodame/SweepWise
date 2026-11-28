# DeepEval RAG answer evaluation

Label status: **draft**. Scope: `rag_component_frozen_context`.
Generator: `qwen-plus`. Judge: `qwen-plus`.
DeepEval: 4.3.1; threshold: 0.7.

| Language | Cases | Metric | Scored | Errors | Skipped | Mean (scored) | Mean (errors=0) | Pass rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | all | answer_relevancy | 100 | 0 | 0 | 0.9533 | 0.9533 | 0.9300 |
| all | all | faithfulness | 100 | 0 | 0 | 0.9306 | 0.9306 | 0.8600 |
| all | all | contextual_precision | 80 | 0 | 20 | 0.9038 | 0.9038 | 0.8500 |
| all | all | contextual_recall | 79 | 1 | 20 | 0.9494 | 0.9375 | 0.9125 |
| all | answerable | answer_relevancy | 80 | 0 | 0 | 0.9541 | 0.9541 | 0.9375 |
| all | answerable | faithfulness | 80 | 0 | 0 | 0.9195 | 0.9195 | 0.8375 |
| all | answerable | contextual_precision | 80 | 0 | 0 | 0.9038 | 0.9038 | 0.8500 |
| all | answerable | contextual_recall | 79 | 1 | 0 | 0.9494 | 0.9375 | 0.9125 |
| all | unanswerable | answer_relevancy | 20 | 0 | 0 | 0.9500 | 0.9500 | 0.9000 |
| all | unanswerable | faithfulness | 20 | 0 | 0 | 0.9750 | 0.9750 | 0.9500 |
| all | unanswerable | contextual_precision | 0 | 0 | 20 | N/A | N/A | N/A |
| all | unanswerable | contextual_recall | 0 | 0 | 20 | N/A | N/A | N/A |
| zh | all | answer_relevancy | 50 | 0 | 0 | 0.9439 | 0.9439 | 0.9200 |
| zh | all | faithfulness | 50 | 0 | 0 | 0.9212 | 0.9212 | 0.8400 |
| zh | all | contextual_precision | 40 | 0 | 10 | 0.9396 | 0.9396 | 0.9000 |
| zh | all | contextual_recall | 39 | 1 | 10 | 0.9615 | 0.9375 | 0.9250 |
| zh | answerable | answer_relevancy | 40 | 0 | 0 | 0.9549 | 0.9549 | 0.9500 |
| zh | answerable | faithfulness | 40 | 0 | 0 | 0.9015 | 0.9015 | 0.8000 |
| zh | answerable | contextual_precision | 40 | 0 | 0 | 0.9396 | 0.9396 | 0.9000 |
| zh | answerable | contextual_recall | 39 | 1 | 0 | 0.9615 | 0.9375 | 0.9250 |
| zh | unanswerable | answer_relevancy | 10 | 0 | 0 | 0.9000 | 0.9000 | 0.8000 |
| zh | unanswerable | faithfulness | 10 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| zh | unanswerable | contextual_precision | 0 | 0 | 10 | N/A | N/A | N/A |
| zh | unanswerable | contextual_recall | 0 | 0 | 10 | N/A | N/A | N/A |
| en | all | answer_relevancy | 50 | 0 | 0 | 0.9627 | 0.9627 | 0.9400 |
| en | all | faithfulness | 50 | 0 | 0 | 0.9399 | 0.9399 | 0.8800 |
| en | all | contextual_precision | 40 | 0 | 10 | 0.8681 | 0.8681 | 0.8000 |
| en | all | contextual_recall | 40 | 0 | 10 | 0.9375 | 0.9375 | 0.9000 |
| en | answerable | answer_relevancy | 40 | 0 | 0 | 0.9534 | 0.9534 | 0.9250 |
| en | answerable | faithfulness | 40 | 0 | 0 | 0.9374 | 0.9374 | 0.8750 |
| en | answerable | contextual_precision | 40 | 0 | 0 | 0.8681 | 0.8681 | 0.8000 |
| en | answerable | contextual_recall | 40 | 0 | 0 | 0.9375 | 0.9375 | 0.9000 |
| en | unanswerable | answer_relevancy | 10 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| en | unanswerable | faithfulness | 10 | 0 | 0 | 0.9500 | 0.9500 | 0.9000 |
| en | unanswerable | contextual_precision | 0 | 0 | 10 | N/A | N/A | N/A |
| en | unanswerable | contextual_recall | 0 | 0 | 10 | N/A | N/A | N/A |

## Interpretation

- RAG-component evaluation on frozen contexts; not final Agent replies or tool-selection evaluation.
- LLM-judge scores are estimates, not independently verified answer accuracy.
- Default threshold 0.7 is a starting convention, not a calibrated product acceptance target.
- Answer relevancy measures topical relevance; faithfulness alone does not establish completeness or correctness.
- Contextual recall is LLM-judged reference coverage, NOT passage-ID Recall@K from Ragas.
- Reference-based metrics are skipped for corpus-unanswerable cases; correct refusal is not measured.
- Mean scored-only excludes errors; errors-zero mean and pass rate include applicable failures.
- Metrics with no retrieval context are skipped except answer relevancy; coverage and skips are explicit.
- No Confident AI upload is requested. Questions, contexts and answers are sent to the configured judge.
- Usage counts are provider-reported; API cost is not estimated without a verified price table.
- Judge API calls can vary by metric; SDK retries may incur additional unreported usage.

Inspect `per-query.csv` for reasons and errors, `deepeval-report.json` for judge response/usage audit,
and the input `answers.json` for generated answers and exact source passages.
