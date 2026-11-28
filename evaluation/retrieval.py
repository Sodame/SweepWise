"""Prepare, run, review and score a frozen retrieval benchmark.

No chat model is invoked. Live retrieval uses the project's existing index and
embedding/reranker configuration; it never imports or updates knowledge files.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import macro_average, percentile, query_metrics, unique


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def normalized(text):
    return re.sub(r'\s+', '', text)


def source_name(source):
    return str(source).replace('\\', '/').rsplit('/', 1)[-1]


def doc_record(text, metadata, language=None):
    record = {'source': source_name(metadata.get('source', '')), 'page': metadata.get('page'), 'text': text}
    if language is not None:
        record['language'] = language
    return {'id': fingerprint(record), **record}


def corpus_from_store(store, language=None):
    raw = store.get(include=['documents', 'metadatas'])
    records = {}
    for text, metadata in zip(raw.get('documents') or [], raw.get('metadatas') or []):
        if text and text.strip():
            record = doc_record(text, metadata or {}, language)
            records[record['id']] = record
    if not records:
        raise ValueError('Knowledge index is empty. Import documents before evaluation.')
    return sorted(records.values(), key=lambda record: record['id'])


def validate_cases(cases):
    ids, splits, queries = set(), {}, set()
    for case in cases:
        if case['id'] in ids or case['query'] in queries:
            raise ValueError('Duplicate query or case ID')
        ids.add(case['id'])
        queries.add(case['query'])
        if case['split'] not in ('dev', 'test') or not case['query'].strip():
            raise ValueError('Invalid split or empty query')
        if not isinstance(case['answerable'], bool) or bool(case['reference_passages']) != case['answerable']:
            raise ValueError('Answerability and evidence disagree')
        previous = splits.setdefault(case['group'], case['split'])
        if previous != case['split']:
            raise ValueError('A query family crosses dev/test boundaries')
        if 'corpus_language' in case:
            if case['corpus_language'] not in ('zh', 'en') or case.get('language') not in ('zh', 'en'):
                raise ValueError('Unsupported query/corpus language')
            if case.get('query_language', case['language']) != case['language']:
                raise ValueError('query_language and language disagree')


def open_store(root, language='zh'):
    sys.path.insert(0, str(root))
    from rag.vector_store import VectorStoreService
    return VectorStoreService(language=language).vector_store


def corpus_language(case):
    # Historical v1 cases used the Chinese corpus even for English questions.
    return case.get('corpus_language', 'zh')


def snapshot_corpus(stores, version):
    return sorted((doc for language, store in stores.items()
                   for doc in corpus_from_store(store, language if version >= 2 else None)),
                  key=lambda doc: doc['id'])


def eligible_documents(snapshot, case):
    return {doc['id'] for doc in snapshot['documents']
            if snapshot.get('version', 1) < 2 or doc['language'] == corpus_language(case)}


def prepare(args):
    dataset_path = args.cases or args.project_root / 'evaluation/datasets/bilingual_v2_100/cases.json'
    dataset = read_json(dataset_path)
    validate_cases(dataset['cases'])
    if not dataset['cases']:
        raise ValueError('Dataset must contain cases')
    if any('corpus_language' not in case for case in dataset['cases']):
        raise ValueError('New snapshots require explicit corpus_language; legacy snapshots remain scoreable')
    stores = {lang: open_store(args.project_root, lang)
              for lang in sorted({corpus_language(case) for case in dataset['cases']})}
    documents = snapshot_corpus(stores, 2)
    judgments = {}
    for case in dataset['cases']:
        relevant = {}
        for evidence in case['reference_passages']:
            matches = [doc for doc in documents if doc['language'] == corpus_language(case)
                       and doc['source'] == evidence['source'] and normalized(evidence['text']) in normalized(doc['text'])]
            if not matches:
                raise ValueError(f"No complete indexed evidence for {case['id']}: {evidence['source']}. Inspect the index/chunking; do not drop this query.")
            relevant.update({doc['id']: 1 for doc in matches})
        judgments[case['id']] = relevant
    snapshot = {'version': 2, 'created_at': datetime.now(timezone.utc).isoformat(),
                'dataset_sha256': fingerprint(dataset), 'corpus_sha256': fingerprint(documents),
                'dataset': dataset, 'documents': documents}
    labels = {'status': 'draft', 'scope': 'reference_matches_only',
              'dataset_sha256': snapshot['dataset_sha256'], 'corpus_sha256': snapshot['corpus_sha256'], 'judgments': judgments}
    args.snapshot.mkdir(parents=True, exist_ok=False)
    write_json(args.snapshot / 'snapshot.json', snapshot)
    write_json(args.snapshot / 'qrels.draft.json', labels)
    print(f"Prepared {len(dataset['cases'])} queries / {len(documents)} unique passages. Labels are DRAFT.", flush=True)


def load_snapshot(path):
    snapshot = read_json(Path(path) / 'snapshot.json')
    if fingerprint(snapshot['documents']) != snapshot['corpus_sha256'] or fingerprint(snapshot['dataset']) != snapshot['dataset_sha256']:
        raise ValueError('Snapshot was edited; prepare a new benchmark version.')
    return snapshot


def validate_labels(labels, snapshot):
    for key in ('dataset_sha256', 'corpus_sha256'):
        if labels[key] != snapshot[key]:
            raise ValueError('Qrels do not match the frozen dataset/corpus')
    documents = {doc['id'] for doc in snapshot['documents']}
    cases = {case['id']: case for case in snapshot['dataset']['cases']}
    if set(labels['judgments']) != set(cases):
        raise ValueError('Qrels must include every query, including unanswerable controls')
    for query_id, grades in labels['judgments'].items():
        if set(grades) - documents or any(type(grade) is not int or grade not in (0, 1) for grade in grades.values()):
            raise ValueError('Unknown document or invalid grade (use integer 0/1)')
        if any(grades.values()) != cases[query_id]['answerable']:
            raise ValueError(f'No positive evidence or inconsistent unanswerable label: {query_id}')
        if snapshot.get('version', 1) >= 2 and set(grades) - eligible_documents(snapshot, cases[query_id]):
            raise ValueError('Qrels reference a different corpus language')


def metadata(root):
    from utils.config_handler import chroma_conf
    from model.factory import embed_model
    packages = {}
    for name in ('langchain', 'langchain-chroma', 'chromadb', 'rank-bm25', 'sentence-transformers', 'torch', 'dashscope'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    hashes = {}
    for name in ('rag/hybrid_retriever.py', 'rag/reranker.py', 'rag/vector_store.py', 'evaluation/retrieval.py', 'evaluation/metrics.py'):
        file = root / name
        if file.exists():
            hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    import os
    from rag.reranker import resolve_model_path
    model_dir = resolve_model_path()
    model_config = model_dir / 'config.json' if model_dir else None
    return {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
            'packages': packages, 'code_sha256': hashes, 'chroma_config': chroma_conf,
            'embedding_model': embed_model.model, 'reranker_path': str(model_dir) if model_dir else None,
            'reranker_config_sha256': hashlib.sha256(model_config.read_bytes()).hexdigest() if model_config and model_config.exists() else None,
            'reranker_device': os.getenv('RERANKER_DEVICE', 'cpu'),
            'latency_scope': 'serial retrieval only; no LLM generation/HTTP/SSE; shared dense query measured once per query and added to hybrid/rerank elapsed time; model/index warmup excluded'}


class RetrievalRunner:
    def __init__(self, store, candidate_k, modes):
        from rag.hybrid_retriever import HybridRetriever
        self.store = store
        self.candidate_k = candidate_k
        self.modes = modes
        self.hybrid = HybridRetriever(store, candidate_k)
        self.hybrid._snapshot()
        from rag.reranker import reranker
        self.reranker = reranker

    def execute(self, query):
        from rag.hybrid_retriever import tokenize
        from unittest.mock import patch
        results, dense_docs, dense_ms, dense_error = {}, [], 0.0, None
        if any(mode != 'bm25' for mode in self.modes):
            start = time.perf_counter()
            try:
                dense_docs = self.store.similarity_search(query, k=self.candidate_k)
            except Exception as exc:
                dense_error = type(exc).__name__
            dense_ms = (time.perf_counter() - start) * 1000
            if 'dense' in self.modes:
                results['dense'] = (dense_docs, dense_ms, dense_error)
        if 'bm25' in self.modes:
            start = time.perf_counter()
            documents, bm25 = self.hybrid._snapshot()
            tokens = tokenize(query)
            scores = bm25.get_scores(tokens)
            matches = [i for i, doc in enumerate(documents) if set(tokens).intersection(tokenize(doc.page_content))]
            matches.sort(key=lambda i: float(scores[i]), reverse=True)
            results['bm25'] = ([documents[i] for i in matches[:self.candidate_k]], (time.perf_counter() - start) * 1000, None)
        if 'hybrid' in self.modes or 'rerank' in self.modes:
            start = time.perf_counter()
            hybrid_docs, hybrid_error = [], dense_error
            if not dense_error:
                try:
                    # Evaluate the production retriever using the same dense ranking;
                    # avoid repeated provider requests and changing candidates across baselines.
                    with patch.object(self.store, 'similarity_search', return_value=dense_docs):
                        hybrid_docs = self.hybrid.invoke(query)
                except Exception as exc:
                    hybrid_error = type(exc).__name__
            hybrid_ms = dense_ms + (time.perf_counter() - start) * 1000
            if 'hybrid' in self.modes:
                results['hybrid'] = (hybrid_docs, hybrid_ms, hybrid_error)
            if 'rerank' in self.modes:
                start = time.perf_counter()
                ranked, error = [], hybrid_error
                if not error:
                    try:
                        ranked = self.reranker.rerank(query, hybrid_docs, top_k=self.candidate_k)
                    except Exception as exc:
                        error = type(exc).__name__
                results['rerank'] = (ranked, hybrid_ms + (time.perf_counter() - start) * 1000, error)
        return results


def export_review(snapshot, labels, rows, path, all_documents=False):
    pooled = defaultdict(set)
    for row in rows:
        pooled[row['query_id']].update(row['ranking'])
    documents = {doc['id']: doc for doc in snapshot['documents']}
    fields = ['query_id', 'query', 'doc_id', 'grade', 'reference_match', 'source', 'page', 'passage']
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in snapshot['dataset']['cases']:
            ids = eligible_documents(snapshot, case) if all_documents else pooled[case['id']] | set(labels['judgments'][case['id']])
            for doc_id in sorted(ids):
                doc = documents[doc_id]
                writer.writerow({'query_id': case['id'], 'query': case['query'], 'doc_id': doc_id, 'grade': '',
                                 'reference_match': labels['judgments'][case['id']].get(doc_id, 0),
                                 'source': doc['source'], 'page': doc['page'], 'passage': doc['text']})


def run(args):
    snapshot = load_snapshot(args.snapshot)
    labels = read_json(args.qrels or args.snapshot / 'qrels.draft.json')
    validate_labels(labels, snapshot)
    if max(args.ks) > args.candidate_k or min(args.ks) < 1 or args.repeats < 1:
        raise ValueError('Require 1 <= K <= candidate-k and repeats >= 1')
    version = snapshot.get('version', 1)
    stores = {lang: open_store(args.project_root, lang)
              for lang in sorted({corpus_language(case) for case in snapshot['dataset']['cases']})}
    if fingerprint(snapshot_corpus(stores, version)) != snapshot['corpus_sha256']:
        raise ValueError('Live index differs from frozen corpus. Prepare a new version.')
    cases = [case for case in snapshot['dataset']['cases'] if args.split == 'all' or case['split'] == args.split]
    if not cases:
        raise ValueError('Selected split is empty')
    runner_start = time.perf_counter()
    runners = {}
    for lang in sorted({corpus_language(case) for case in cases}):
        runners[lang] = RetrievalRunner(stores[lang], args.candidate_k, args.modes)
        warmup = runners[lang].execute(next(case['query'] for case in cases if corpus_language(case) == lang))
        if any(value[2] for value in warmup.values()):
            raise RuntimeError('Warmup failed: ' + str({mode: value[2] for mode, value in warmup.items() if value[2]}))
    warmup_ms = (time.perf_counter() - runner_start) * 1000
    args.out.mkdir(parents=True, exist_ok=False)
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': snapshot['dataset_sha256'],
              'corpus_sha256': snapshot['corpus_sha256'], 'snapshot': snapshot, 'metadata': metadata(args.project_root),
              'settings': {'modes': args.modes, 'ks': args.ks, 'candidate_k': args.candidate_k, 'repeats': args.repeats,
                           'split': args.split, 'seed': args.seed, 'warmup_ms': warmup_ms}, 'rows': []}
    documents = {doc['id'] for doc in snapshot['documents']}
    for repeat in range(args.repeats):
        order = cases.copy()
        random.Random(args.seed + repeat).shuffle(order)
        for index, case in enumerate(order, 1):
            lang = corpus_language(case)
            for mode, (docs, elapsed, error) in runners[lang].execute(case['query']).items():
                ranking = unique(doc_record(doc.page_content, doc.metadata, lang if version >= 2 else None)['id'] for doc in docs)
                if set(ranking) - documents:
                    raise RuntimeError('A retrieved passage is outside the frozen corpus')
                result['rows'].append({'query_id': case['id'], 'repeat': repeat + 1, 'mode': mode,
                                       'ranking': ranking, 'latency_ms': elapsed, 'error': error,
                                       'query_language': case['language'], 'corpus_language': lang,
                                       'retrieved_contexts': [doc_record(doc.page_content, doc.metadata, lang if version >= 2 else None)
                                                              for doc in docs]})
            print(f"[{repeat + 1}/{args.repeats}] {index}/{len(order)} {case['id']}", flush=True)
            write_json(args.out / 'run.json', result)
    if fingerprint(snapshot_corpus(stores, version)) != snapshot['corpus_sha256']:
        raise RuntimeError('Index changed during evaluation; discard this run')
    result['complete'] = True
    write_json(args.out / 'run.json', result)
    export_review(snapshot, labels, result['rows'], args.out / 'review.pool.csv')
    export_review(snapshot, labels, result['rows'], args.out / 'review.all.csv', all_documents=True)
    score_result(result, labels, args.out)


def freeze(args):
    snapshot = load_snapshot(args.snapshot)
    documents = {doc['id'] for doc in snapshot['documents']}
    judgments = {case['id']: {} for case in snapshot['dataset']['cases']}
    with args.review.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            query_id, doc_id = row['query_id'], row['doc_id']
            if query_id not in judgments or doc_id not in documents or row['grade'] not in ('0', '1'):
                raise ValueError('Every review row must have a valid query/doc ID and explicit grade 0 or 1')
            if doc_id in judgments[query_id]:
                raise ValueError('Duplicate reviewed pair')
            judgments[query_id][doc_id] = int(row['grade'])
    if any(not grades for grades in judgments.values()):
        raise ValueError('Review every query; use an all-split run to construct the pool')
    if args.scope == 'exhaustive' and any(set(judgments[case['id']]) != eligible_documents(snapshot, case)
                                        for case in snapshot['dataset']['cases']):
        raise ValueError('Exhaustive review requires all query x corpus pairs')
    labels = {'status': 'reviewed', 'scope': args.scope, 'reviewer': args.reviewer,
              'reviewed_at': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': snapshot['dataset_sha256'],
              'corpus_sha256': snapshot['corpus_sha256'], 'judgments': judgments}
    validate_labels(labels, snapshot)
    if args.output.exists():
        raise FileExistsError('Choose a new qrels version; frozen labels must not be overwritten')
    write_json(args.output, labels)
    with args.output.with_suffix('.tsv').open('w', encoding='utf-8') as handle:
        for query_id, grades in judgments.items():
            for doc_id, grade in sorted(grades.items()):
                handle.write(f'{query_id} 0 {doc_id} {grade}\n')
    print('Frozen reviewed qrels:', args.output, flush=True)


def score_result(result, labels, output):
    snapshot = result['snapshot']
    validate_labels(labels, snapshot)
    if not result.get('complete'):
        raise ValueError('Incomplete run; do not score interrupted experiments')
    for key in ('dataset_sha256', 'corpus_sha256'):
        if result[key] != snapshot[key]:
            raise ValueError('Run fingerprint mismatch')
    cases = {case['id']: case for case in snapshot['dataset']['cases']}
    rows = []
    for row in result['rows']:
        case = cases[row['query_id']]
        judgments = labels['judgments'][case['id']]
        ranking = [] if row['error'] else row['ranking']
        unknown = [doc_id for doc_id in ranking[:max(result['settings']['ks'])] if doc_id not in judgments]
        rows.append({**row, 'split': case['split'], 'language': case['language'], 'category': case['category'],
                     'answerable': case['answerable'], 'unjudged_topk': len(unknown),
                     **query_metrics(ranking, judgments, result['settings']['ks'])})
    metrics_keys = [f'{name}@{k}' for k in result['settings']['ks'] for name in ('Recall', 'Precision', 'HitRate', 'MRR', 'nDCG')]
    summaries = []
    for mode in result['settings']['modes']:
        for split in ('all', 'dev', 'test'):
            for language in ('all', 'zh', 'en'):
                selected = [row for row in rows if row['mode'] == mode and (split == 'all' or row['split'] == split) and (language == 'all' or row['language'] == language)]
                if not selected:
                    continue
                per_query = defaultdict(list)
                for row in selected:
                    per_query[row['query_id']].append({key: row[key] for key in metrics_keys})
                values = macro_average([macro_average(trials) for trials in per_query.values()])
                successful_times = [row['latency_ms'] for row in selected if not row['error']]
                negatives = [row for row in selected if not row['answerable']]
                summaries.append({'mode': mode, 'split': split, 'language': language,
                    'query_count': len(per_query), 'answerable_count': len({row['query_id'] for row in selected if row['answerable']}),
                    **values, 'error_rate': mean(bool(row['error']) for row in selected),
                    'unjudged_topk_mean': mean(row['unjudged_topk'] for row in selected),
                    'latency_p50_ms': percentile(successful_times, 50), 'latency_p95_ms': percentile(successful_times, 95),
                    'unanswerable_nonempty_rate': mean(bool(row['ranking']) for row in negatives) if negatives else None})
    output.mkdir(parents=True, exist_ok=True)
    report = {'label_status': labels['status'], 'judgment_scope': labels['scope'], 'qrels_sha256': fingerprint(labels),
              'settings': result['settings'], 'summaries': summaries,
              'notes': ['Recall denominator is all annotated relevant passages for each query.',
                        'Unjudged passages are nonrelevant; draft reference matches are incomplete judgments.',
                        'Unanswerable cases are excluded from ranking metrics, not counted as perfect recall.',
                        'Failed retrievals receive zero ranking scores for answerable queries; failed latency is excluded.',
                        'Corpus routing follows explicit corpus_language; legacy v1 cases use the Chinese corpus.',
                        'K>3 is an offline diagnostic; production currently supplies top 3 passages.',
                        'Retrieval metrics do not measure answer correctness, hallucination, or Agent tool selection.']}
    write_json(output / 'summary.json', report)
    for filename, data in [('summary.csv', summaries), ('per_query.csv', rows)]:
        with (output / filename).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for mode in result['settings']['modes']:
        for repeat in range(1, result['settings']['repeats'] + 1):
            with (output / f'{mode}.r{repeat}.trec').open('w', encoding='utf-8') as handle:
                for row in result['rows']:
                    if row['mode'] != mode or row['repeat'] != repeat:
                        continue
                    for rank, doc_id in enumerate(row['ranking'], 1):
                        handle.write(f"{row['query_id']} Q0 {doc_id} {rank} {1 / rank:.10f} {mode}_r{repeat}\n")
    lines = [f"# Retrieval evaluation ({labels['status']}, {labels['scope']})", '',
             '| Mode | Recall@3 | HitRate@3 | MRR@3 | nDCG@3 | P50 ms | P95 ms | Errors |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for item in summaries:
        if item['split'] == 'all' and item['language'] == 'all':
            vals = [item.get(name) for name in ('Recall@3', 'HitRate@3', 'MRR@3', 'nDCG@3', 'latency_p50_ms', 'latency_p95_ms', 'error_rate')]
            lines.append('| ' + item['mode'] + ' | ' + ' | '.join('N/A' if value is None else f'{value:.4f}' for value in vals) + ' |')
    lines.extend(['', *['- ' + note for note in report['notes']]])
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines[:4 + len(result['settings']['modes'])]), flush=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    commands = cli.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--cases', type=Path)
    prep.add_argument('--snapshot', type=Path, required=True)
    execute = commands.add_parser('run')
    execute.add_argument('--snapshot', type=Path, required=True)
    execute.add_argument('--out', type=Path, required=True)
    execute.add_argument('--qrels', type=Path)
    execute.add_argument('--modes', nargs='+', choices=['bm25', 'dense', 'hybrid', 'rerank'], default=['bm25', 'dense', 'hybrid', 'rerank'])
    execute.add_argument('--ks', nargs='+', type=int, default=[1, 3, 5, 10])
    execute.add_argument('--candidate-k', type=int, default=12)
    execute.add_argument('--repeats', type=int, default=1)
    execute.add_argument('--seed', type=int, default=42)
    execute.add_argument('--split', choices=['all', 'dev', 'test'], default='all')
    review = commands.add_parser('freeze')
    review.add_argument('--snapshot', type=Path, required=True)
    review.add_argument('--review', type=Path, required=True)
    review.add_argument('--reviewer', required=True)
    review.add_argument('--scope', choices=['pooled', 'exhaustive'], default='pooled')
    review.add_argument('--output', type=Path, required=True)
    score = commands.add_parser('score')
    score.add_argument('--run', type=Path, required=True)
    score.add_argument('--qrels', type=Path, required=True)
    score.add_argument('--out', type=Path, required=True)
    return cli


def main():
    args = parser().parse_args()
    args.project_root = args.project_root.resolve()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'run':
        run(args)
    elif args.command == 'freeze':
        freeze(args)
    else:
        score_result(read_json(args.run), read_json(args.qrels), args.out)


if __name__ == '__main__':
    main()
