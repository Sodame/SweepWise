"""Strict, dependency-free validation of saved retrieval experiments."""
import math

from evaluation.retrieval import (
    corpus_language, eligible_documents, fingerprint, validate_cases, validate_labels,
)


def validate_run(result, labels, *, allow_draft=False):
    if labels.get('status') not in ('draft', 'reviewed'):
        raise ValueError('Unknown label status')
    if labels.get('scope') not in ('reference_matches_only', 'pooled', 'exhaustive'):
        raise ValueError('Unknown judgment scope')
    if labels['status'] != 'reviewed' and not allow_draft:
        raise ValueError('Draft labels: use --allow-draft for diagnostic results only')
    if labels['status'] == 'reviewed' and not str(labels.get('reviewer', '')).strip():
        raise ValueError('Reviewed labels require reviewer provenance')
    if result.get('complete') is not True:
        raise ValueError('Incomplete run')
    snapshot = result['snapshot']
    for field, value in (('dataset_sha256', snapshot['dataset']), ('corpus_sha256', snapshot['documents'])):
        if fingerprint(value) != snapshot[field] or result[field] != snapshot[field]:
            raise ValueError('Frozen snapshot/run hash mismatch')
    cases_list = snapshot['dataset']['cases']
    validate_cases(cases_list)
    cases = {case['id']: case for case in cases_list}
    documents = {doc['id']: doc for doc in snapshot['documents']}
    if not cases or not documents or len(documents) != len(snapshot['documents']):
        raise ValueError('Empty dataset/corpus or duplicate document IDs')
    if snapshot.get('version', 1) >= 2:
        if any('corpus_language' not in case for case in cases_list):
            raise ValueError('Version 2 requires explicit corpus_language')
        if any(doc.get('language') not in ('zh', 'en') for doc in documents.values()):
            raise ValueError('Version 2 documents require language')
    validate_labels(labels, snapshot)
    if labels['scope'] == 'exhaustive' and any(set(labels['judgments'][case['id']]) != eligible_documents(snapshot, case) for case in cases_list):
        raise ValueError('Exhaustive labels must judge every document in the target corpus')
    settings = result['settings']
    ks, modes, repeats = settings['ks'], settings['modes'], settings['repeats']
    if not ks or any(type(k) is not int or k <= 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError('K values must be unique positive integers')
    if not modes or len(set(modes)) != len(modes) or set(modes) - {'bm25', 'dense', 'hybrid', 'rerank'}:
        raise ValueError('Invalid modes')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('Invalid repeat count')
    if settings.get('candidate_k', max(ks)) < max(ks):
        raise ValueError('K exceeds candidate count')
    split = settings['split']
    if split not in ('all', 'dev', 'test'):
        raise ValueError('Invalid split')
    selected = {qid for qid, case in cases.items() if split == 'all' or case['split'] == split}
    if not selected:
        raise ValueError('Empty selected split')
    expected = {(qid, mode, repeat) for qid in selected for mode in modes for repeat in range(1, repeats + 1)}
    seen = set()
    for row in result['rows']:
        key = (row['query_id'], row['mode'], row['repeat'])
        if type(row['repeat']) is not int or key not in expected or key in seen:
            raise ValueError('Unexpected or duplicate query/mode/repeat row')
        seen.add(key)
        case = cases[row['query_id']]
        ranking = row['ranking']
        if not isinstance(ranking, list) or any(not isinstance(doc_id, str) for doc_id in ranking):
            raise ValueError('Ranking must be a list of document IDs')
        if set(ranking) - eligible_documents(snapshot, case):
            raise ValueError('Unknown or wrong-language ranked document')
        if row.get('corpus_language', corpus_language(case)) != corpus_language(case):
            raise ValueError('Row corpus language mismatch')
        if row.get('query_language', case['language']) != case['language']:
            raise ValueError('Row query language mismatch')
        elapsed = row['latency_ms']
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid latency')
        if row.get('error') is not None and not isinstance(row['error'], str):
            raise ValueError('Invalid error value')
        if 'retrieved_contexts' in row:
            contexts = row['retrieved_contexts']
            context_ids = list(dict.fromkeys(doc['id'] for doc in contexts))
            if context_ids != list(dict.fromkeys(ranking)) or any(doc != documents.get(doc['id']) for doc in contexts):
                raise ValueError('Captured contexts differ from frozen corpus/ranking')
    if seen != expected:
        raise ValueError('Missing query/mode/repeat rows; results must not silently drop failures')
    return cases, documents
