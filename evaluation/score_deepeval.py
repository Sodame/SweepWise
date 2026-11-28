"""Judge saved RAG answers; requires model API access, unlike score_ragas."""
import argparse
import csv
import math
import time
from pathlib import Path
from statistics import mean

from evaluation.answer_artifacts import checkpoint, utc_now, validate_answers
from evaluation.retrieval import fingerprint, read_json

METRICS = ('answer_relevancy', 'faithfulness', 'contextual_precision', 'contextual_recall')


def summarize(rows):
    summaries = []
    for language in ('all', 'zh', 'en'):
        for answerability in ('all', 'answerable', 'unanswerable'):
            group = [row for row in rows if (language == 'all' or row['query_language'] == language)
                     and (answerability == 'all' or row['answerable'] == (answerability == 'answerable'))]
            for name in dict.fromkeys(row['metric'] for row in group):
                selected = [row for row in group if row['metric'] == name]
                applicable = [row for row in selected if row['status'] != 'skipped']
                scored = [row for row in applicable if row['status'] == 'ok']
                summaries.append({
                    'query_language': language, 'answerability': answerability, 'metric': name,
                    'sample_count': len(selected), 'scored_count': len(scored),
                    'error_count': len(applicable) - len(scored), 'skipped_count': len(selected) - len(applicable),
                    'mean_score_scored_only': mean(row['score'] for row in scored) if scored else None,
                    'mean_score_errors_zero': mean(row['score'] if row['status'] == 'ok' else 0 for row in applicable) if applicable else None,
                    'pass_rate_errors_fail': sum(row['passed'] is True for row in scored) / len(applicable) if applicable else None,
                    'scoring_coverage': len(scored) / len(applicable) if applicable else None,
                })
    return summaries


def score(answers, run, labels, judge, *, metrics=('answer_relevancy', 'faithfulness'),
          threshold=.7, allow_draft=False, output=None, metric_factory=None, case_factory=None):
    samples = validate_answers(answers, run, labels, allow_draft=allow_draft)
    if not metrics or len(set(metrics)) != len(metrics) or set(metrics) - set(METRICS):
        raise ValueError('Unknown or duplicate metrics')
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0, 1]')
    if metric_factory is None:
        from evaluation.deepeval_adapter import make_metric
        metric_factory = make_metric
    if case_factory is None:
        from deepeval.test_case import LLMTestCase
        case_factory = LLMTestCase
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
    report = {'version': 1, 'complete': False, 'created_at': utc_now(),
              'scope': answers['scope'], 'answers_sha256': fingerprint(answers),
              'run_sha256': fingerprint(run), 'qrels_sha256': fingerprint(labels),
              'label_status': labels['status'], 'diagnostic_only': labels['status'] != 'reviewed',
              'generator': answers['generator'], 'judge': judge.metadata,
              'selection': answers['selection'], 'metrics': list(metrics), 'threshold': threshold,
              'rows': [], 'judge_calls': [], 'summaries': [],
              'notes': [
                  'RAG-component evaluation on frozen contexts; not final Agent replies or tool-selection evaluation.',
                  'LLM-judge scores are estimates, not independently verified answer accuracy.',
                  'Default threshold 0.7 is a starting convention, not a calibrated product acceptance target.',
                  'Answer relevancy measures topical relevance; faithfulness alone does not establish completeness or correctness.',
                  'Contextual recall is LLM-judged reference coverage, NOT passage-ID Recall@K from Ragas.',
                  'Reference-based metrics are skipped for corpus-unanswerable cases; correct refusal is not measured.',
                  'Mean scored-only excludes errors; errors-zero mean and pass rate include applicable failures.',
                  'Metrics with no retrieval context are skipped except answer relevancy; coverage and skips are explicit.',
                  'No Confident AI upload is requested. Questions, contexts and answers are sent to the configured judge.',
                  'Usage counts are provider-reported; API cost is not estimated without a verified price table.',
                  'Judge API calls can vary by metric; SDK retries may incur additional unreported usage.',
              ]}
    def persist():
        report['judge_calls'] = list(judge.calls)
        report['summaries'] = summarize(report['rows'])
        if output is not None:
            checkpoint(output / 'deepeval-report.json', report)
    persist()
    for index, sample in enumerate(samples, 1):
        for name in metrics:
            row = {key: sample[key] for key in ('case_id', 'query_language', 'corpus_language', 'split', 'answerable')}
            row.update(metric=name, threshold=threshold, score=None, passed=None,
                       status='ok', reason=None, error=None, judge_latency_ms=0.0)
            if name.startswith('contextual_') and (not sample['answerable'] or not sample['expected_output'].strip()):
                row.update(status='skipped', reason='No applicable reference answer')
            elif sample['generation_error']:
                row.update(status='error', error='generation_failed', passed=False)
            elif name != 'answer_relevancy' and not sample['retrieval_context']:
                row.update(status='skipped', reason='No retrieval context')
            else:
                start = time.perf_counter()
                try:
                    test_case = case_factory(input=sample['input'], actual_output=sample['actual_output'],
                        expected_output=sample['expected_output'] or None, retrieval_context=sample['retrieval_context'])
                    metric = metric_factory(name, judge, threshold)
                    metric.measure(test_case, _show_indicator=False)
                    value = metric.score
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError('Judge score is not finite or outside [0, 1]')
                    row.update(score=float(value), passed=value >= threshold, reason=metric.reason)
                except Exception as exc:
                    row.update(status='error', passed=False, error=type(exc).__name__)
                row['judge_latency_ms'] = (time.perf_counter() - start) * 1000
            report['rows'].append(row)
            persist()
        print(f'Judged {index}/{len(samples)}: {sample["case_id"]}', flush=True)
    report.update(complete=True, completed_at=utc_now())
    persist()
    if output is not None:
        save_readable(report, output)
    return report


def save_readable(report, output):
    for name, rows in (('summary', report['summaries']), ('per-query', report['rows'])):
        with (output / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# DeepEval RAG answer evaluation', '',
             f'Label status: **{report["label_status"]}**. Scope: `{report["scope"]}`.',
             f'Generator: `{report["generator"]["model"]}`. Judge: `{report["judge"]["model"]}`.',
             f'DeepEval: {report["judge"]["deepeval_version"]}; threshold: {report["threshold"]}.', '',
             '| Language | Cases | Metric | Scored | Errors | Skipped | Mean (scored) | Mean (errors=0) | Pass rate |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in report['summaries']:
        numbers = ['N/A' if row[key] is None else f'{row[key]:.4f}' for key in
                   ('mean_score_scored_only', 'mean_score_errors_zero', 'pass_rate_errors_fail')]
        lines.append(f'| {row["query_language"]} | {row["answerability"]} | {row["metric"]} | '
                     f'{row["scored_count"]} | {row["error_count"]} | {row["skipped_count"]} | ' + ' | '.join(numbers) + ' |')
    lines.extend(['', '## Interpretation', '', *('- ' + note for note in report['notes']), '',
                  'Inspect `per-query.csv` for reasons and errors, `deepeval-report.json` for judge response/usage audit,',
                  'and the input `answers.json` for generated answers and exact source passages.'])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--answers', type=Path, required=True)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--qrels', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--env-file', type=Path, default=Path(__file__).resolve().parents[1] / '.env')
    cli.add_argument('--metrics', nargs='+', choices=METRICS, default=list(METRICS[:2]))
    cli.add_argument('--threshold', type=float, default=.7)
    cli.add_argument('--allow-draft', action='store_true')
    cli.add_argument('--dry-run', action='store_true')
    cli.add_argument('--fail-on-threshold', action='store_true', help='Exit 1 on a score below the threshold (errors always exit 1)')
    args = cli.parse_args()
    try:
        if args.out.exists():
            raise ValueError('Output already exists; choose a new directory')
        answers, run, labels = read_json(args.answers), read_json(args.run), read_json(args.qrels)
        samples = validate_answers(answers, run, labels, allow_draft=args.allow_draft)
        if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1 or len(set(args.metrics)) != len(args.metrics):
            raise ValueError('Invalid threshold or duplicate metrics')
        print(f'{len(samples)} samples x {len(args.metrics)} metrics; each metric can make multiple API calls.')
        if args.dry_run:
            return
        from evaluation.deepeval_adapter import CompatibleJudge, judge_config
        judge = CompatibleJudge(**judge_config(args.env_file))
        report = score(answers, run, labels, judge, metrics=args.metrics, threshold=args.threshold,
                       allow_draft=args.allow_draft, output=args.out)
    except (ValueError, KeyError, RuntimeError) as exc:
        cli.exit(2, f'Evaluation validation failed: {exc}\n')
    print(f'DeepEval report: {args.out / "report.md"}')
    if any(row['status'] == 'error' or (args.fail_on_threshold and row['passed'] is False) for row in report['rows']):
        cli.exit(1, 'Evaluation finished with errors or failed thresholds; inspect the report.\n')


if __name__ == '__main__':
    main()
