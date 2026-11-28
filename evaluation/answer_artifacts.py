"""Dependency-free bridge from frozen retrieval runs to answer evaluation."""
import math
from datetime import datetime, timezone
from pathlib import Path

from evaluation.metrics import unique
from evaluation.retrieval import corpus_language, fingerprint, write_json
from evaluation.schema import validate_run


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def checkpoint(path, value):
    """Replace only this run's checkpoint; a new directory is reserved by the CLI."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def select_samples(run, labels, *, mode='rerank', repeat=1, top_k=3,
                   split='all', limit=4, case_ids=None, allow_draft=False):
    cases, documents = validate_run(run, labels, allow_draft=allow_draft)
    if mode not in run['settings']['modes']:
        raise ValueError('Selected mode is absent from the retrieval run')
    if type(repeat) is not int or not 1 <= repeat <= run['settings']['repeats']:
        raise ValueError('Invalid repeat')
    if type(top_k) is not int or not 1 <= top_k <= run['settings']['candidate_k']:
        raise ValueError('Invalid top_k')
    if split not in ('all', 'dev', 'test') or type(limit) is not int or limit < 0:
        raise ValueError('Invalid split or limit')
    if case_ids and (len(set(case_ids)) != len(case_ids) or set(case_ids) - set(cases)):
        raise ValueError('Unknown or duplicate case IDs')
    indexed = {row['query_id']: row for row in run['rows']
               if row['mode'] == mode and row['repeat'] == repeat}
    selected = [case for case in cases.values() if case['id'] in indexed
                and (split == 'all' or case['split'] == split)
                and (not case_ids or case['id'] in case_ids)]
    if case_ids and {case['id'] for case in selected} != set(case_ids):
        raise ValueError('Requested case is unavailable in the selected split/run')
    # Dataset order keeps translation pairs adjacent; it is never sorted by scores.
    if limit:
        selected = selected[:limit]
    if not selected:
        raise ValueError('No cases selected')
    samples = []
    for case in selected:
        row = indexed[case['id']]
        ids = [] if row.get('error') else unique(row['ranking'])[:top_k]
        samples.append({
            'case_id': case['id'], 'mode': mode, 'repeat': repeat,
            'query_language': case['language'], 'corpus_language': corpus_language(case),
            'split': case['split'], 'category': case['category'], 'answerable': case['answerable'],
            'input': case['query'], 'expected_output': case.get('reference_answer', ''),
            'context_ids': ids, 'context_documents': [documents[doc] for doc in ids],
            'retrieval_context': [documents[doc]['text'] for doc in ids],
            'retrieval_latency_ms': row['latency_ms'],
            # Do not copy arbitrary provider exception messages (which may contain secrets).
            'retrieval_error': 'retrieval_failed' if row.get('error') else None,
        })
    return samples


def validate_answers(artifact, run, labels, *, allow_draft=False):
    if artifact.get('version') != 1 or artifact.get('complete') is not True:
        raise ValueError('Incomplete or unsupported answer artifact')
    if artifact.get('scope') != 'rag_component_frozen_context':
        raise ValueError('Unsupported evaluation scope')
    if artifact['run_sha256'] != fingerprint(run) or artifact['qrels_sha256'] != fingerprint(labels):
        raise ValueError('Answer artifact does not match retrieval run / qrels')
    selection = artifact['selection']
    expected = select_samples(run, labels, **selection, allow_draft=allow_draft)
    if len(expected) != len(artifact['samples']):
        raise ValueError('Missing or extra answer samples')
    for saved, source in zip(artifact['samples'], expected):
        if any(saved.get(key) != value for key, value in source.items()):
            raise ValueError('Answer input/context differs from frozen retrieval data')
        text, error = saved.get('actual_output'), saved.get('generation_error')
        if not isinstance(text, str) or (error is not None and not isinstance(error, str)):
            raise ValueError('Invalid generated output/error')
        if not error and not text.strip():
            raise ValueError('Empty answer must be recorded as a generation failure')
        if saved['retrieval_error'] and not error:
            raise ValueError('Retrieval failures must propagate to generation failures')
        elapsed = saved.get('generation_latency_ms')
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid generation latency')
    return artifact['samples']
