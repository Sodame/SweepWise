import asyncio
import copy
import json
import math
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.answer_artifacts import select_samples, validate_answers
from evaluation.generate_answers import generate
from evaluation.retrieval import doc_record, fingerprint
from evaluation.score_deepeval import score, summarize


def fixture():
    docs = [doc_record(text, {'source': f'{lang}.txt'}, lang)
            for lang, text in [('zh', '清理滚刷。'), ('en', 'Clean the brush.')]]
    cases = [{'id': lang, 'group': 'brush', 'split': 'dev', 'language': lang,
              'query_language': lang, 'corpus_language': lang, 'category': 'maintenance',
              'answerable': True, 'query': f'brush? {lang}',
              'reference_passages': [{'source': doc['source'], 'text': doc['text']}],
              'reference_answer': 'SECRET_REFERENCE_NEVER_SEND_TO_GENERATOR'}
             for lang, doc in zip(('zh', 'en'), docs)]
    dataset = {'cases': cases}
    snapshot = {'version': 2, 'dataset': dataset, 'documents': docs,
                'dataset_sha256': fingerprint(dataset), 'corpus_sha256': fingerprint(docs)}
    run = {'complete': True, 'snapshot': snapshot, 'dataset_sha256': snapshot['dataset_sha256'],
           'corpus_sha256': snapshot['corpus_sha256'],
           'settings': {'ks': [1, 3], 'modes': ['rerank'], 'candidate_k': 3, 'repeats': 1, 'split': 'all'},
           'rows': [{'query_id': lang, 'mode': 'rerank', 'repeat': 1, 'ranking': [doc['id']],
                     'latency_ms': 1, 'error': None} for lang, doc in zip(('zh', 'en'), docs)]}
    labels = {'status': 'draft', 'scope': 'reference_matches_only',
              'dataset_sha256': snapshot['dataset_sha256'], 'corpus_sha256': snapshot['corpus_sha256'],
              'judgments': {lang: {doc['id']: 1} for lang, doc in zip(('zh', 'en'), docs)}}
    return run, labels


class Generator:
    metadata = {'model': 'offline-fixture'}
    def generate(self, sample):
        return sample['retrieval_context'][0], {'total_tokens': 1}, 'test prompt'


def artifact(tmp_path):
    run, labels = fixture()
    answers = generate(run, labels, {'limit': 0}, Generator(), tmp_path / 'answers', allow_draft=True)
    return answers, run, labels


def fake_judge():
    return SimpleNamespace(metadata={'model': 'offline-fixture', 'deepeval_version': 'test'}, calls=[])


def fake_metric(name, judge, threshold):
    return SimpleNamespace(score=.8, reason='Fixture result only', measure=lambda *a, **k: None)


def test_language_routing_and_draft_protection():
    run, labels = fixture()
    with pytest.raises(ValueError, match='Draft'):
        select_samples(run, labels)
    samples = select_samples(run, labels, allow_draft=True)
    assert [s['corpus_language'] for s in samples] == ['zh', 'en']
    assert all(s['context_documents'][0]['language'] == s['corpus_language'] for s in samples)


@pytest.mark.parametrize('options', [{'top_k': 0}, {'top_k': 4}, {'repeat': 2}, {'limit': -1},
                                    {'mode': 'dense'}, {'case_ids': ['absent']},
                                    {'case_ids': ['en', 'en']}, {'split': 'test'}])
def test_invalid_selection_rejected(options):
    run, labels = fixture()
    with pytest.raises(ValueError):
        select_samples(run, labels, allow_draft=True, **options)


def test_generation_checkpoint_and_no_overwrite(tmp_path):
    answers, run, labels = artifact(tmp_path)
    assert len(validate_answers(answers, run, labels, allow_draft=True)) == 2
    assert json.loads((tmp_path / 'answers/answers.json').read_text(encoding='utf-8')) == answers
    with pytest.raises(FileExistsError):
        generate(run, labels, {'limit': 0}, Generator(), tmp_path / 'answers', allow_draft=True)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'context', 'language', 'run_hash', 'incomplete', 'empty', 'nan'])
def test_corrupted_answers_rejected(tmp_path, mutation):
    answers, run, labels = artifact(tmp_path)
    if mutation == 'missing': answers['samples'].pop()
    elif mutation == 'duplicate': answers['samples'][1] = copy.deepcopy(answers['samples'][0])
    elif mutation == 'context': answers['samples'][0]['retrieval_context'] = ['fabricated evidence']
    elif mutation == 'language': answers['samples'][0]['corpus_language'] = 'en'
    elif mutation == 'run_hash': answers['run_sha256'] = 'bad'
    elif mutation == 'incomplete': answers['complete'] = False
    elif mutation == 'empty': answers['samples'][0]['actual_output'] = ''
    elif mutation == 'nan': answers['samples'][0]['generation_latency_ms'] = math.nan
    with pytest.raises(ValueError):
        validate_answers(answers, run, labels, allow_draft=True)


def test_generation_errors_retained_and_redacted(tmp_path):
    run, labels = fixture()
    class Broken(Generator):
        def generate(self, sample):
            raise TimeoutError('SECRET_KEY should not enter reports')
    answers = generate(run, labels, {'limit': 0}, Broken(), tmp_path / 'answers', allow_draft=True)
    report = score(answers, run, labels, fake_judge(), allow_draft=True,
                   metric_factory=fake_metric, case_factory=SimpleNamespace)
    assert len(report['rows']) == 4
    assert all(row['status'] == 'error' for row in report['rows'])
    assert report['summaries'][0]['mean_score_errors_zero'] == 0
    assert 'SECRET_KEY' not in json.dumps(answers)


def test_scoring_failures_do_not_inflate_pass_rate(tmp_path):
    answers, run, labels = artifact(tmp_path)
    calls = []
    def factory(name, judge, threshold):
        calls.append(name)
        if len(calls) == 1:
            raise TimeoutError('SECRET')
        return fake_metric(name, judge, threshold)
    report = score(answers, run, labels, fake_judge(), allow_draft=True,
                   metric_factory=factory, case_factory=SimpleNamespace, output=tmp_path / 'report')
    summary = report['summaries'][0]
    assert summary['mean_score_scored_only'] == .8
    assert summary['mean_score_errors_zero'] == .4
    assert summary['pass_rate_errors_fail'] == .5
    assert 'SECRET' not in json.dumps(report)
    assert (tmp_path / 'report/report.md').exists()
    with pytest.raises(FileExistsError):
        score(answers, run, labels, fake_judge(), allow_draft=True,
              metric_factory=fake_metric, case_factory=SimpleNamespace, output=tmp_path / 'report')


def test_unanswerable_and_empty_context_are_explicit_skips(tmp_path):
    run, labels = fixture()
    case = run['snapshot']['dataset']['cases'][1]
    case.update(answerable=False, reference_passages=[], reference_answer='')
    digest = fingerprint(run['snapshot']['dataset'])
    run['dataset_sha256'] = run['snapshot']['dataset_sha256'] = labels['dataset_sha256'] = digest
    labels['judgments']['en'] = {doc_id: 0 for doc_id in labels['judgments']['en']}
    answers = generate(run, labels, {'limit': 0}, Generator(), tmp_path / 'answers', allow_draft=True)
    report = score(answers, run, labels, fake_judge(), metrics=['contextual_recall'],
                   allow_draft=True, metric_factory=fake_metric, case_factory=SimpleNamespace)
    assert report['rows'][1]['status'] == 'skipped'
    assert report['summaries'][0]['scored_count'] == 1
    assert report['summaries'][0]['skipped_count'] == 1


def test_cli_preview_does_not_call_model_or_create_output(tmp_path):
    answers, run, labels = artifact(tmp_path)
    for name, value in [('run', run), ('qrels', labels)]:
        (tmp_path / f'{name}.json').write_text(json.dumps(value), encoding='utf-8')
    common = ['--run', str(tmp_path / 'run.json'), '--qrels', str(tmp_path / 'qrels.json'),
              '--out', str(tmp_path / 'preview'), '--allow-draft', '--dry-run']
    generated = subprocess.run([sys.executable, '-B', '-m', 'evaluation.generate_answers', *common,
                                '--model', 'deliberately-invalid-model'], capture_output=True, text=True)
    assert generated.returncode == 0, generated.stderr
    judged = subprocess.run([sys.executable, '-B', '-m', 'evaluation.score_deepeval', *common,
                             '--answers', str(tmp_path / 'answers/answers.json')], capture_output=True, text=True)
    assert judged.returncode == 0, judged.stderr
    assert not (tmp_path / 'preview').exists()


@pytest.mark.parametrize('value', [math.nan, 1.1, None])
def test_invalid_metric_scores_are_errors(tmp_path, value):
    answers, run, labels = artifact(tmp_path)
    def factory(name, judge, threshold):
        return SimpleNamespace(score=value, reason='invalid', measure=lambda *a, **k: None)
    report = score(answers, run, labels, fake_judge(), allow_draft=True,
                   metric_factory=factory, case_factory=SimpleNamespace)
    assert all(row['status'] == 'error' and row['score'] is None for row in report['rows'])


def adapter():
    # Import skips only DeepEval-specific tests when running the separate Ragas env.
    pytest.importorskip('deepeval')
    from evaluation import deepeval_adapter
    return deepeval_adapter


def test_judge_schema_validation_usage_and_no_secret_metadata():
    module = adapter()
    from pydantic import BaseModel
    class Schema(BaseModel):
        reason: str
    create = Mock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{"reason":"valid"}'))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)))
    judge = module.CompatibleJudge(model='qwen-plus', api_key='SECRET', base_url=module.DEFAULT_BASE_URL,
                                    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert judge.generate('evaluate', Schema).reason == 'valid'
    assert asyncio.run(judge.a_generate('evaluate', Schema)).reason == 'valid'
    assert judge.calls[0]['usage']['total_tokens'] == 12
    assert 'SECRET' not in json.dumps(judge.metadata)
    create.return_value.choices[0].message.content = '{invalid'
    with pytest.raises(ValueError): judge.generate('evaluate', Schema)
    assert judge.calls[-1]['error']
    create.return_value.choices[0].finish_reason = 'length'
    with pytest.raises(ValueError): judge.generate('evaluate', Schema)


def test_custom_endpoint_does_not_receive_dashscope_key(tmp_path, monkeypatch):
    module = adapter()
    for key in ('DEEPEVAL_JUDGE_API_KEY', 'DEEPEVAL_JUDGE_BASE_URL', 'DEEPEVAL_JUDGE_MODEL'):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / '.env'
    env.write_text('DASHSCOPE_API_KEY=SECRET\nDEEPEVAL_JUDGE_BASE_URL=https://example.com/v1\n', encoding='utf-8')
    with pytest.raises(ValueError, match='DEEPEVAL_JUDGE_API_KEY'):
        module.judge_config(env)
    monkeypatch.setenv('DEEPEVAL_JUDGE_API_KEY', 'custom')
    assert module.judge_config(env)['api_key'] == 'custom'


@pytest.mark.parametrize('name', ['answer_relevancy', 'faithfulness', 'contextual_precision', 'contextual_recall'])
def test_real_deepeval_metrics_with_offline_schema_judge(name):
    module = adapter()
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase
    class Judge(DeepEvalBaseLLM):
        def load_model(self): return self
        def get_model_name(self): return 'offline-fixture'
        def generate(self, prompt, schema=None):
            field = next(iter(schema.model_fields))
            if field in ('truths', 'claims', 'statements'): value = ['Clean the brush.']
            elif field == 'verdicts': value = [{'verdict': 'yes', 'reason': 'Supported by fixture.'}]
            else: value = 'Fixture result only.'
            return schema.model_validate({field: value})
        async def a_generate(self, prompt, schema=None): return self.generate(prompt, schema)
    metric = module.make_metric(name, Judge(), .7)
    metric.measure(LLMTestCase(input='What should I clean?', actual_output='Clean the brush.',
                               expected_output='Clean the brush.', retrieval_context=['Clean the brush.']),
                   _show_indicator=False)
    assert metric.score == 1
