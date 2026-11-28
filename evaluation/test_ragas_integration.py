import asyncio
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evaluation.ragas_adapter import RagasRecall
from evaluation.retrieval import doc_record, fingerprint, open_store, run, validate_cases, write_json
from evaluation.schema import validate_run
from evaluation.score_ragas import save_report, score


def experiment():
    documents = [doc_record(text, {'source': f'{lang}.txt'}, lang)
                 for lang, text in [('zh', '中文答案'), ('zh', '补充答案'), ('en', 'English answer')]]
    cases = [{'id': lang, 'group': 'translated_pair', 'split': 'test', 'language': lang,
              'query_language': lang, 'corpus_language': lang, 'category': 'exact',
              'answerable': True, 'query': f'question {lang}', 'reference_passages': [{'source': f'{lang}.txt', 'text': documents[0 if lang == 'zh' else 2]['text']}]}
             for lang in ('zh', 'en')]
    dataset = {'cases': cases}
    snapshot = {'version': 2, 'dataset': dataset, 'documents': sorted(documents, key=lambda doc: doc['id']),
                'dataset_sha256': fingerprint(dataset), 'corpus_sha256': fingerprint(sorted(documents, key=lambda doc: doc['id']))}
    labels = {'status': 'reviewed', 'scope': 'exhaustive', 'reviewer': 'synthetic test fixture',
              'dataset_sha256': snapshot['dataset_sha256'], 'corpus_sha256': snapshot['corpus_sha256'],
              'judgments': {'zh': {documents[0]['id']: 1, documents[1]['id']: 1}, 'en': {documents[2]['id']: 1}}}
    result = {'complete': True, 'snapshot': snapshot, 'dataset_sha256': snapshot['dataset_sha256'],
              'corpus_sha256': snapshot['corpus_sha256'],
              'settings': {'ks': [1, 3], 'modes': ['bm25'], 'candidate_k': 3, 'split': 'all', 'repeats': 1},
              'rows': [{'query_id': lang, 'mode': 'bm25', 'repeat': 1, 'ranking': [documents[0 if lang == 'zh' else 2]['id']],
                        'latency_ms': 1.0, 'error': None} for lang in ('zh', 'en')]}
    return result, labels


@pytest.mark.parametrize('ranking,relevant,k,expected', [
    (['x', 'a', 'b'], ['a', 'b', 'c'], 3, 2/3),
    (['a', 'a', 'b'], ['a', 'b'], 2, 1),
    (['x', 'a'], ['a'], 1, 0),
    ([], ['a'], 3, 0), (['a'], [], 3, None),
])
def test_real_ragas_id_recall(ranking, relevant, k, expected):
    value = asyncio.run(RagasRecall().recall(ranking, relevant, k))
    assert value == pytest.approx(expected) if expected is not None else value is None


def test_score_is_deterministic_and_groups_languages():
    result, labels = experiment()
    first = asyncio.run(score(result, labels))
    assert first == asyncio.run(score(result, labels))
    aggregate = first['summaries'][0]
    assert aggregate['RagasRecall@3'] == .75
    assert aggregate['Recall@3'] == .75
    assert {row['corpus_language'] for row in first['summaries']} == {'all', 'zh', 'en'}
    assert first['samples'][0]['retrieved_contexts'] == ['中文答案']
    assert 'model.factory' not in sys.modules


def test_failed_query_is_not_dropped():
    result, labels = experiment()
    result['rows'][0]['error'] = 'TimeoutError'
    report = asyncio.run(score(result, labels))
    assert report['summaries'][0]['Recall@3'] == .5
    assert report['summaries'][0]['error_rate'] == .5
    assert report['samples'][0]['retrieved_contexts'] == []


def test_unanswerable_query_is_excluded_and_repeats_are_averaged():
    result, labels = experiment()
    case = result['snapshot']['dataset']['cases'][1]
    case['answerable'] = False
    case['reference_passages'] = []
    labels['judgments']['en'] = {doc: 0 for doc in labels['judgments']['en']}
    digest = fingerprint(result['snapshot']['dataset'])
    result['snapshot']['dataset_sha256'] = result['dataset_sha256'] = labels['dataset_sha256'] = digest
    result['settings']['repeats'] = 2
    trial = copy.deepcopy(result['rows'])
    for row in trial:
        row['repeat'] = 2
        row['ranking'] = []
    result['rows'].extend(trial)
    report = asyncio.run(score(result, labels))
    assert report['summaries'][0]['RagasRecall@3'] == .25
    assert report['summaries'][0]['answerable_count'] == 1
    assert next(row for row in report['rows'] if row['query_id'] == 'en')['RagasRecall@3'] is None


def test_exhaustive_labels_cannot_omit_judgments():
    result, labels = experiment()
    labels['judgments']['zh'].pop(next(iter(labels['judgments']['zh'])))
    with pytest.raises(ValueError, match='Exhaustive'):
        validate_run(result, labels)


def test_seed_dataset_is_explicit_bilingual_and_draft():
    dataset = json.loads((Path(__file__).parent / 'datasets/bilingual_v1/cases.json').read_text(encoding='utf-8'))
    validate_cases(dataset['cases'])
    assert dataset['status'] == 'draft'
    assert len(dataset['cases']) == 16
    assert all(case['query_language'] == case['corpus_language'] == case['language'] for case in dataset['cases'])
    assert sum(case['answerable'] for case in dataset['cases']) == 12


def test_network_guard_blocks_external_connections():
    import socket
    with socket.socket() as sock, pytest.raises(AssertionError, match='Network'):
        sock.connect(('203.0.113.1', 443))


@pytest.mark.parametrize('mutation', ['incomplete', 'missing', 'duplicate', 'hash', 'unknown', 'wrong_language', 'nan', 'ks', 'partial_labels', 'contexts'])
def test_corrupt_run_rejected(mutation):
    result, labels = experiment()
    if mutation == 'incomplete': result['complete'] = False
    elif mutation == 'missing': result['rows'].pop()
    elif mutation == 'duplicate': result['rows'].append(copy.deepcopy(result['rows'][0]))
    elif mutation == 'hash': result['snapshot']['documents'][0]['text'] = 'tampered'
    elif mutation == 'unknown': result['rows'][0]['ranking'].append('unknown')
    elif mutation == 'wrong_language': result['rows'][0]['ranking'] = result['rows'][1]['ranking']
    elif mutation == 'nan': result['rows'][0]['latency_ms'] = math.nan
    elif mutation == 'ks': result['settings']['ks'] = [0]
    elif mutation == 'partial_labels': del labels['judgments']['en']
    elif mutation == 'contexts': result['rows'][0]['retrieved_contexts'] = []
    with pytest.raises(ValueError): validate_run(result, labels)


def test_draft_requires_opt_in_and_stays_draft():
    result, labels = experiment()
    labels['status'] = 'draft'
    with pytest.raises(ValueError, match='Draft'): asyncio.run(score(result, labels))
    assert asyncio.run(score(result, labels, allow_draft=True))['diagnostic_only']


def test_translations_must_not_cross_split():
    result, _ = experiment()
    cases = result['snapshot']['dataset']['cases']
    cases[0]['split'] = 'dev'
    with pytest.raises(ValueError): validate_cases(cases)


def test_language_changes_document_identity():
    assert doc_record('same', {'source': 'same.txt'}, 'zh')['id'] != doc_record('same', {'source': 'same.txt'}, 'en')['id']


def test_open_store_passes_language_without_importing_live_index():
    from unittest.mock import Mock
    factory = Mock()
    with patch.dict(sys.modules, {'rag.vector_store': SimpleNamespace(VectorStoreService=factory)}):
        assert open_store(Path('.'), 'en') is factory.return_value.vector_store
    factory.assert_called_once_with(language='en')


def test_bilingual_runner_routes_and_captures_full_context(tmp_path):
    result, labels = experiment()
    snapshot = result['snapshot']
    write_json(tmp_path / 'snapshot.json', snapshot)
    write_json(tmp_path / 'qrels.draft.json', labels)
    calls = []
    stores = {lang: SimpleNamespace(language=lang) for lang in ('zh', 'en')}

    class Runner:
        def __init__(self, store, candidate_k, modes): self.lang, self.modes = store.language, modes
        def execute(self, query):
            assert query.endswith(self.lang)
            calls.append((query, self.lang))
            doc = next(doc for doc in snapshot['documents'] if doc['language'] == self.lang)
            docs = [SimpleNamespace(page_content=doc['text'], metadata={'source': doc['source']})]
            return {mode: (docs, 1.0, None) for mode in self.modes}

    args = SimpleNamespace(snapshot=tmp_path, qrels=None, ks=[1, 3], candidate_k=3, repeats=1, project_root=tmp_path,
                           split='all', modes=['bm25', 'dense', 'hybrid', 'rerank'], seed=42, out=tmp_path / 'run')
    with patch('evaluation.retrieval.open_store', side_effect=lambda root, lang: stores[lang]), \
         patch('evaluation.retrieval.snapshot_corpus', return_value=snapshot['documents']), \
         patch('evaluation.retrieval.RetrievalRunner', Runner), patch('evaluation.retrieval.metadata', return_value={}):
        run(args)
    saved = json.loads((args.out / 'run.json').read_text(encoding='utf-8'))
    validate_run(saved, labels)
    assert len(saved['rows']) == 8
    assert all(row['retrieved_contexts'][0]['text'] for row in saved['rows'])
    assert {language for _, language in calls} == {'zh', 'en'}
    assert asyncio.run(score(saved, labels))['recall_crosscheck_passed']


def test_cli_output_and_no_overwrite(tmp_path):
    result, labels = experiment()
    write_json(tmp_path / 'run.json', result)
    write_json(tmp_path / 'qrels.json', labels)
    args = [sys.executable, '-B', '-m', 'evaluation.score_ragas', '--run', str(tmp_path / 'run.json'),
            '--qrels', str(tmp_path / 'qrels.json'), '--out', str(tmp_path / 'report')]
    completed = subprocess.run(args, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / 'report' / 'per-query.csv').exists()
    saved = (tmp_path / 'report' / 'ragas-report.json').read_bytes()
    assert subprocess.run(args, capture_output=True).returncode != 0
    assert (tmp_path / 'report' / 'ragas-report.json').read_bytes() == saved
