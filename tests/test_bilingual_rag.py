import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('DASHSCOPE_API_KEY','unit-test-placeholder')
from langchain_core.embeddings import DeterministicFakeEmbedding
from rag.vector_store import VectorStoreService
from rag.rag_service import RagSummarizeService
from agent.tools import agent_tools
from agent.tools import core as tool_core


class BilingualRagTests(unittest.TestCase):
    def test_dense_and_bm25_indexes_remain_separate_and_import_is_idempotent(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root=Path(tmp)
            texts={'zh':'厨房重油污：先清理杂物，再用专用清洁液多次拖扫。','en':'Heavy kitchen grease: clear debris, apply dedicated cleaning solution, then mop repeatedly.'}
            for language,text in texts.items():
                folder=root/'data'/language;folder.mkdir(parents=True)
                (folder/'faq.txt').write_text(text,encoding='utf-8')
            with patch('rag.vector_store.get_abs_path',side_effect=lambda name:str(root/name)), patch('rag.vector_store.embed_model',DeterministicFakeEmbedding(size=16)):
                stores={language:VectorStoreService(language) for language in texts}
                for language,store in stores.items():
                    self.assertEqual(store.load_document()['imported'],1)
                    docs=store.get_retriever().invoke('kitchen grease 厨房重油污')
                    self.assertEqual([d.page_content for d in docs],[texts[language]])
                    self.assertEqual(docs[0].metadata['language'],language)
                    self.assertEqual(docs[0].metadata['source'],f'data/{language}/faq.txt')
                    with patch.object(store.vector_store,'add_documents',side_effect=AssertionError('duplicate embedding')):
                        self.assertEqual(store.load_document()['skipped'],1)
                self.assertNotEqual(stores['zh'].config['persist_directory'],stores['en'].config['persist_directory'])
                for store in stores.values(): store.vector_store.delete_collection()

    def test_concurrent_service_cache_keys_include_language(self):
        with patch.object(tool_core,'_rag',{}), patch.object(tool_core,'RagSummarizeService',side_effect=lambda language:SimpleNamespace(language=language)) as factory:
            languages=['zh','en']*10
            with ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(agent_tools.get_rag,languages))
            self.assertEqual([r.language for r in results],languages)
            self.assertEqual(factory.call_count,2)
            self.assertIs(results[0],results[2]);self.assertIs(results[1],results[3])
            self.assertIsNot(results[0],results[1])
            with self.assertRaises(ValueError):agent_tools.get_rag('fr')

    def test_tool_uses_request_language_and_never_falls_back_to_other_corpus(self):
        from langchain_core.documents import Document
        services={}
        for language in ['zh','en']:
            service=Mock()
            service.retrieve.return_value=([Document(page_content=language,metadata={'source':f'data/{language}/faq.txt','language':language})],'')
            service.sources=RagSummarizeService.sources
            service.context=RagSummarizeService.context
            services[language]=service
        with patch.object(agent_tools,'get_rag',side_effect=lambda language:services[language]):
            for language in ['en','zh','en']:
                runtime=SimpleNamespace(context={'language':language,'sources':[],'warnings':[]})
                result=agent_tools.rag_summarize.func('query',runtime)
                self.assertIn(language,result)
                self.assertEqual(runtime.context['sources'][0]['language'],language)
            zh_calls=services['zh'].retrieve.call_count
            services['en'].retrieve.return_value=([],'')
            result=agent_tools.rag_summarize.func('query',SimpleNamespace(context={'language':'en','sources':[],'warnings':[]}))
            self.assertIn('English knowledge base',result)
            self.assertEqual(services['zh'].retrieve.call_count,zh_calls)
        self.assertNotIn('language',agent_tools.rag_summarize.tool_call_schema.model_fields)

    def test_english_corpus_bm25_keeps_kitchen_answer_with_question(self):
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from utils.config_handler import chroma_conf
        from rag.hybrid_retriever import HybridRetriever
        config={**chroma_conf,**chroma_conf['languages']['en']}
        path=next((Path(__file__).resolve().parents[1]/'data/en').glob('vacuum_mop_robot_100_questions*.txt'))
        splitter=RecursiveCharacterTextSplitter(chunk_size=config['chunk_size'],chunk_overlap=config['chunk_overlap'],separators=config['separators'])
        chunks=splitter.split_documents([Document(page_content=path.read_text(encoding='utf-8'))])
        store=Mock();store.get.return_value={'documents':[d.page_content for d in chunks],'metadatas':[{} for d in chunks]};store.similarity_search.return_value=[]
        docs=HybridRetriever(store).invoke('heavy kitchen grease mopping')
        self.assertTrue(any('highest water flow' in d.page_content and 'kitchen grease' in d.page_content for d in docs))
