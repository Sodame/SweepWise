"""Generate RAG-component answers from a saved retrieval run in the app venv.

Uses the production RAG prompt, context formatter and model, without opening a
live index or running Agent tools. References are NEVER sent to the generator.
"""
import argparse
import os
import time
from pathlib import Path

from evaluation.answer_artifacts import checkpoint, select_samples, utc_now
from evaluation.retrieval import fingerprint, read_json


class ProductionRagGenerator:
    def __init__(self):
        # Import only for a real run. Offline tests and --dry-run never load the app.
        os.environ['LANGSMITH_TRACING'] = 'false'
        os.environ['LANGCHAIN_TRACING_V2'] = 'false'
        from model.factory import chat_model
        from rag.rag_service import RagSummarizeService
        from langchain_core.documents import Document
        from langchain_core.prompts import PromptTemplate
        from utils.prompt_loader import load_rag_prompts
        from utils.language import language_prompt

        self.model, self.Document = chat_model, Document
        self.context = RagSummarizeService.context
        self.templates = {lang: load_rag_prompts().replace('仅用中文回答', '使用指定的回复语言回答')
                          + language_prompt({'language': lang}) for lang in ('zh', 'en')}
        self.prompts = {lang: PromptTemplate.from_template(text) for lang, text in self.templates.items()}
        self.metadata = {'model': chat_model.model_name, 'prompt_templates': self.templates,
                         'streaming': chat_model.streaming,
                         'temperature': getattr(chat_model, 'temperature', None),
                         'top_p': getattr(chat_model, 'top_p', None)}

    def generate(self, sample):
        docs = [self.Document(page_content=doc['text'], metadata={'source': doc['source']})
                for doc in sample['context_documents']]
        if not docs:
            text = ('No matching knowledge documents. Please import the English corpus.'
                    if sample['corpus_language'] == 'en' else '知识库暂无相关资料，请先导入知识文档。')
            return text, {}, ''
        prompt = self.prompts[sample['corpus_language']].invoke({
            'input': sample['input'], 'context': self.context(docs, sample['corpus_language'])})
        message = self.model.invoke(prompt)
        text = message.content
        if not isinstance(text, str):
            text = ''.join(block.get('text', '') for block in text if isinstance(block, dict))
        usage = getattr(message, 'usage_metadata', None) or message.response_metadata.get('token_usage') or {}
        usage = {key: value for key, value in usage.items()
                 if key in ('input_tokens', 'output_tokens', 'total_tokens', 'prompt_tokens', 'completion_tokens')
                 and type(value) is int and value >= 0}
        return text, usage, prompt.to_string()


def generate(run, labels, selection, generator, output, *, allow_draft=False):
    samples = select_samples(run, labels, **selection, allow_draft=allow_draft)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    artifact = {'version': 1, 'scope': 'rag_component_frozen_context', 'complete': False,
                'created_at': utc_now(), 'run_sha256': fingerprint(run), 'qrels_sha256': fingerprint(labels),
                'dataset_sha256': run['dataset_sha256'], 'corpus_sha256': run['corpus_sha256'],
                'selection': selection, 'generator': generator.metadata,
                'label_status': labels['status'], 'samples': []}
    checkpoint(output / 'answers.json', artifact)
    for sample in samples:
        start = time.perf_counter()
        text, usage, prompt, error = '', {}, '', None
        if sample['retrieval_error']:
            error = 'retrieval_failed'
        else:
            try:
                text, usage, prompt = generator.generate(sample)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError('Empty model answer')
            except Exception as exc:
                text, error = '', type(exc).__name__
        artifact['samples'].append({**sample, 'actual_output': text, 'generation_error': error,
            'generation_latency_ms': (time.perf_counter() - start) * 1000,
            'generation_usage': usage, 'rendered_prompt': prompt})
        checkpoint(output / 'answers.json', artifact)
        print(f'Generated {len(artifact["samples"])}/{len(samples)}: {sample["case_id"]} '
              f'({error or "ok"})', flush=True)
    artifact.update(complete=True, completed_at=utc_now())
    checkpoint(output / 'answers.json', artifact)
    return artifact


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--qrels', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mode', choices=['bm25', 'dense', 'hybrid', 'rerank'], default='rerank')
    cli.add_argument('--repeat', type=int, default=1)
    cli.add_argument('--top-k', type=int, default=3)
    cli.add_argument('--split', choices=['all', 'dev', 'test'], default='all')
    cli.add_argument('--limit', type=int, default=4, help='Default 4; 0 means all selected cases')
    cli.add_argument('--case-ids', nargs='+')
    cli.add_argument('--model', help='Override CHAT_MODEL_NAME for this evaluation process only')
    cli.add_argument('--allow-draft', action='store_true')
    cli.add_argument('--dry-run', action='store_true', help='Validate/preview without model calls or writing files')
    args = cli.parse_args()
    selection = {key: getattr(args, key) for key in ('mode', 'repeat', 'top_k', 'split', 'limit', 'case_ids')}
    try:
        if args.out.exists():
            raise ValueError('Output already exists; choose a new directory')
        run, labels = read_json(args.run), read_json(args.qrels)
        samples = select_samples(run, labels, **selection, allow_draft=args.allow_draft)
        print(f'Selected {len(samples)} cases: ' + ', '.join(s['case_id'] for s in samples))
        if args.dry_run:
            return
        if args.model:
            os.environ['CHAT_MODEL_NAME'] = args.model
        print('Loading production RAG prompt and model...', flush=True)
        result = generate(run, labels, selection, ProductionRagGenerator(), args.out, allow_draft=args.allow_draft)
    except (ValueError, KeyError) as exc:
        cli.exit(2, f'Generation validation failed: {exc}\n')
    print(f'Answers saved: {args.out / "answers.json"}')
    if any(sample['generation_error'] for sample in result['samples']):
        cli.exit(1, 'Completed with generation failures; inspect answers.json\n')


if __name__ == '__main__':
    main()
