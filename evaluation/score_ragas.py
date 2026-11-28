"""Score a saved retrieval run without API keys, network, models, or a live index."""
import argparse
import asyncio
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluation.metrics import macro_average, percentile, query_metrics, unique
from evaluation.ragas_adapter import RagasRecall
from evaluation.retrieval import corpus_language, fingerprint, read_json, write_json
from evaluation.schema import validate_run


async def score(result, labels, *, allow_draft=False):
    cases, documents = validate_run(result, labels, allow_draft=allow_draft)
    scorer = RagasRecall()
    ks = result['settings']['ks']
    rows = []
    for original in result['rows']:
        case = cases[original['query_id']]
        judgments = labels['judgments'][case['id']]
        ranking = [] if original.get('error') else unique(original['ranking'])
        row = {key: value for key, value in original.items() if key != 'retrieved_contexts'}
        row.update(split=case['split'], query_language=case['language'],
                   corpus_language=corpus_language(case), category=case['category'],
                   answerable=case['answerable'], degraded=bool(original.get('degraded', False)))
        row.update(query_metrics(ranking, judgments, ks))
        for k in ks:
            value = await scorer.recall(ranking, [doc for doc, grade in judgments.items() if grade > 0], k)
            existing = row[f'Recall@{k}']
            if (value is None) != (existing is None) or (value is not None and not math.isclose(value, existing, abs_tol=1e-12, rel_tol=0)):
                raise RuntimeError(f'Recall disagreement for {case["id"]}, {original["mode"]}, K={k}')
            row[f'RagasRecall@{k}'] = value
        row['unjudged_topk'] = sum(doc not in judgments for doc in ranking[:max(ks)])
        rows.append(row)
    metric_names = [f'{name}@{k}' for k in ks for name in ('Recall', 'RagasRecall', 'Precision', 'HitRate', 'MRR', 'nDCG')]
    summaries = []
    for mode in result['settings']['modes']:
        for split in ('all', 'dev', 'test'):
            groups = [('all', 'all')] + sorted({(row['query_language'], row['corpus_language']) for row in rows})
            for query_lang, corpus_lang in groups:
                selected = [row for row in rows if row['mode'] == mode and (split == 'all' or row['split'] == split)
                            and (query_lang == 'all' or (row['query_language'], row['corpus_language']) == (query_lang, corpus_lang))]
                if not selected:
                    continue
                trials = defaultdict(list)
                for row in selected:
                    trials[row['query_id']].append({key: row[key] for key in metric_names})
                times = [row['latency_ms'] for row in selected if not row.get('error')]
                summaries.append({'mode': mode, 'split': split, 'query_language': query_lang, 'corpus_language': corpus_lang,
                    'query_count': len(trials), 'row_count': len(selected),
                    'answerable_count': len({row['query_id'] for row in selected if row['answerable']}),
                    'failure_count': sum(bool(row.get('error')) for row in selected),
                    'error_rate': mean(bool(row.get('error')) for row in selected),
                    'degraded_rate': mean(row['degraded'] for row in selected),
                    'unjudged_topk_mean': mean(row['unjudged_topk'] for row in selected),
                    'latency_p50_ms': percentile(times, 50), 'latency_p95_ms': percentile(times, 95),
                    **macro_average([macro_average(group) for group in trials.values()])})
    samples = []
    for row in result['rows']:
        case = cases[row['query_id']]
        ranking = [] if row.get('error') else unique(row['ranking'])
        samples.append({'case_id': case['id'], 'mode': row['mode'], 'repeat': row['repeat'],
            'query_language': case['language'], 'corpus_language': corpus_language(case),
            'user_input': case['query'], 'retrieved_context_ids': ranking,
            'retrieved_contexts': [documents[doc]['text'] for doc in ranking],
            'reference_context_ids': sorted(doc for doc, grade in labels['judgments'][case['id']].items() if grade > 0),
            'reference': case.get('reference_answer', ''), 'error': row.get('error')})
    return {'ragas_version': scorer.version, 'metric': 'IDBasedContextRecall',
            'label_status': labels['status'], 'judgment_scope': labels['scope'],
            'diagnostic_only': labels['status'] != 'reviewed',
            'dataset_sha256': result['dataset_sha256'], 'corpus_sha256': result['corpus_sha256'],
            'qrels_sha256': fingerprint(labels), 'run_sha256': fingerprint(result),
            'settings': result['settings'], 'recall_crosscheck_passed': True,
            'summaries': summaries, 'rows': rows, 'samples': samples,
            'notes': ['ID recall is evaluated on unique top-K passage IDs, not LLM-judged answer claims.',
                      'Unanswerable queries have null ranking scores; failed answerable queries score zero.',
                      'Unjudged passages are treated as nonrelevant; pooled labels may be incomplete.',
                      'Repeated trials are averaged per query before macro aggregation.',
                      'Times are the original run times, not offline scoring latency.',
                      'The retrieval runner records reranker exceptions as failures, without silently substituting hybrid rankings.',
                      'No answer correctness, faithfulness or refusal claim is made by this report.']}


def save_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'ragas-report.json', report)
    for name, rows in (('summary', report['summaries']), ('per-query', report['rows'])):
        with (output / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
    lines = [f'# Ragas retrieval evaluation — {report["label_status"]}', '',
             f'Ragas {report["ragas_version"]}; ID recall cross-check: PASS.',
             'Diagnostic only; not an independently reviewed benchmark.' if report['diagnostic_only'] else 'Uses reviewed relevance labels.', '',
             '| Mode | Query → corpus | Split | Queries | Recall@3 | MRR@3 | nDCG@3 | Errors |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in report['summaries']:
        values = [row.get(key) for key in ('RagasRecall@3', 'MRR@3', 'nDCG@3', 'error_rate')]
        numbers = ' | '.join('N/A' if value is None else f'{value:.4f}' for value in values)
        lines.append(f'| {row["mode"]} | {row["query_language"]} → {row["corpus_language"]} | {row["split"]} | {row["query_count"]} | {numbers} |')
    lines.extend(['', *('- ' + note for note in report['notes'])])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--qrels', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--allow-draft', action='store_true', help='Explicitly permit diagnostic-only draft labels')
    args = cli.parse_args()
    if args.out.exists():
        cli.error('Output already exists; choose a new run directory')
    try:
        report = asyncio.run(score(read_json(args.run), read_json(args.qrels), allow_draft=args.allow_draft))
        save_report(report, args.out)
    except (ValueError, KeyError, RuntimeError) as exc:
        cli.exit(2, f'Evaluation failed: {exc}\n')
    print(f'Ragas recall cross-check passed. Report: {args.out / "report.md"}')


if __name__ == '__main__':
    main()
