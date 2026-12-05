import unittest
from unittest.mock import Mock
from langchain_core.documents import Document
from rag.hybrid_retriever import HybridRetriever, fuse_results, tokenize
from rag.reranker import BGEReranker


class RetrievalTests(unittest.TestCase):
    def test_chinese_tokens_and_weighted_fusion_deduplicate(self):
        self.assertIn('滚刷', tokenize('滚刷卡住了 E10'))
        self.assertIn('e10', tokenize('滚刷卡住了 E10'))
        a, b = Document(page_content='a'), Document(page_content='b')
        result = fuse_results([a, a, b], [b, a], weights=(0.1, 0.9))
        self.assertEqual([d.page_content for d in result], ['b', 'a'])

    def test_bm25_recovers_exact_term_dense_search_misses(self):
        store = Mock()
        texts = ['滚刷故障 E10 请清理毛发', '滤网清洗需要晾干', '充电座应靠墙摆放']
        store.get.return_value = {'documents': texts, 'metadatas': [{}, {}, {}]}
        store.similarity_search.return_value = [Document(page_content=texts[2])]
        retriever = HybridRetriever(store)
        result = retriever.invoke('E10')
        self.assertEqual(result[0].page_content, texts[0])
        retriever.invoke('滚刷')
        self.assertEqual(store.get.call_count, 1)
        retriever.invalidate()
        retriever.invoke('滚刷')
        self.assertEqual(store.get.call_count, 2)

    def test_empty_knowledge_base(self):
        store = Mock()
        store.get.return_value = {'documents': [], 'metadatas': []}
        self.assertEqual(HybridRetriever(store).invoke('hello'), [])
        store.similarity_search.assert_not_called()

    def test_crossencoder_query_pairs_descending_topk_preserves_metadata(self):
        reranker = BGEReranker()
        reranker._model = Mock()
        reranker._model.predict.return_value = [-2.0, 4.5, 0.1]
        docs = [Document(page_content=text, metadata={'source': text}) for text in ['a','b','c']]
        result = reranker.rerank('query', docs, top_k=2)
        self.assertEqual([d.page_content for d in result], ['b', 'c'])
        self.assertEqual(result[0].metadata['source'], 'b')
        self.assertEqual(result[0].metadata['rerank_score'], 4.5)
        self.assertEqual(reranker._model.predict.call_args.args[0], [('query','a'),('query','b'),('query','c')])

    def test_model_path_has_no_default_and_missing_weights_raise_before_loading(self):
        import os
        from unittest.mock import patch
        from rag.reranker import ROOT, resolve_model_path
        with patch.dict(os.environ, {'RERANKER_MODEL_PATH': ''}):
            self.assertIsNone(resolve_model_path())
            with self.assertRaisesRegex(RuntimeError, 'RERANKER_MODEL_PATH'):
                BGEReranker().rerank('query', [Document(page_content='a')])
        with patch.dict(os.environ, {'RERANKER_MODEL_PATH': 'models/missing-reranker'}):
            self.assertEqual(resolve_model_path(), ROOT / 'models/missing-reranker')
            with self.assertRaisesRegex(RuntimeError, 'config.json'):
                BGEReranker().rerank('query', [Document(page_content='a')])


if __name__ == '__main__':
    unittest.main()


class RerankerSwitchTests(unittest.TestCase):
    def retrieve(self, env, rerank):
        import os
        from contextlib import nullcontext
        from unittest.mock import patch
        from rag.rag_service import RagSummarizeService
        service = RagSummarizeService.__new__(RagSummarizeService)
        service.language = 'en'
        service.retriever = Mock()
        service.retriever.invoke.return_value = [Document(page_content=t) for t in 'abcde']
        with patch.dict(os.environ, env), patch('rag.knowledge_storage.lock', return_value=nullcontext()), \
                patch('rag.knowledge_storage.recover'), patch('rag.knowledge_storage.revision', return_value='r1'), \
                patch('rag.rag_service.reranker.rerank', side_effect=rerank) as reranker:
            return service.retrieve('q'), reranker

    def test_disabled_reranker_returns_fused_top_k_without_warning(self):
        for value in ('false', 'off', '0'):
            (docs, warning), reranker = self.retrieve({'RERANKER_ENABLED': value}, None)
            self.assertEqual([d.page_content for d in docs], ['a', 'b', 'c'])
            self.assertEqual(warning, '')
            reranker.assert_not_called()

    def test_enabled_reranker_failure_still_warns(self):
        (docs, warning), _ = self.retrieve({'RERANKER_ENABLED': 'true'}, RuntimeError('no model'))
        self.assertEqual(len(docs), 3)
        self.assertIn('BGE', warning)
