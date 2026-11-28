"""Dataset contract checks; no network, index, model or API key is needed."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.retrieval import validate_cases, fingerprint

FOLDER = Path(__file__).parent / 'datasets/bilingual_v2_100'


def dataset():
    return json.loads((FOLDER / 'cases.json').read_text(encoding='utf-8'))


def test_expanded_dataset_counts_and_language_routing():
    data = dataset()
    validate_cases(data['cases'])
    assert data['status'] == 'draft'
    assert len(data['cases']) == 100
    assert Counter(c['language'] for c in data['cases']) == {'zh': 50, 'en': 50}
    assert Counter(c['split'] for c in data['cases']) == {'dev': 40, 'test': 60}
    assert Counter(c['answerable'] for c in data['cases']) == {True: 80, False: 20}
    assert all(c['query_language'] == c['corpus_language'] == c['language'] for c in data['cases'])


def test_translation_pairs_share_split_and_answerability():
    groups = defaultdict(list)
    for case in dataset()['cases']:
        groups[case['group']].append(case)
    assert len(groups) == 50
    for group in groups.values():
        assert len(group) == 2
        assert {c['language'] for c in group} == {'zh', 'en'}
        assert len({c['split'] for c in group}) == 1
        assert len({c['answerable'] for c in group}) == 1
        assert len({len(c['reference_passages']) for c in group}) == 1


def test_seed_cases_are_preserved_without_relabeling():
    old = json.loads((FOLDER.parent / 'bilingual_v1/cases.json').read_text(encoding='utf-8'))
    current = {c['id']: c for c in dataset()['cases']}
    assert all(current[c['id']] == c for c in old['cases'])


def test_evidence_shape_and_negative_controls():
    cases = dataset()['cases']
    assert sum(c['category'] == 'multi_evidence' for c in cases) == 16
    for case in cases:
        assert case['label_status'] == 'draft'
        refs = case['reference_passages']
        assert len(refs) == (2 if case['category'] == 'multi_evidence' else 1 if case['answerable'] else 0)
        assert case['reference_answer'] == '\n'.join(p['text'] for p in refs)
        assert all(p['source'].endswith('.txt') and p['text'].strip() for p in refs)
        assert len({(p['source'], p['text']) for p in refs}) == len(refs)


def test_dataset_provenance_matches_versioned_file():
    provenance = json.loads((FOLDER / 'provenance.json').read_text(encoding='utf-8'))
    assert fingerprint(dataset()) == provenance['dataset_sha256']
    alternate = json.dumps(dataset(), ensure_ascii=False, indent=4).replace('\n', '\r\n')
    assert fingerprint(json.loads(alternate)) == provenance['dataset_sha256']
    assert provenance['case_count'] == 100
    assert len(provenance['source_files']) == 10
