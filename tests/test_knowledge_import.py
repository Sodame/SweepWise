import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('DASHSCOPE_API_KEY', 'unit-test-placeholder')

from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.vector_store import VectorStoreService
from rag.hybrid_retriever import HybridRetriever


class KnowledgeImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.temp.name)
        (self.root / 'data').mkdir()
        self.file = self.root / 'data/faq.txt'
        self.file.write_text('26. **厨房重油污地面拖不干净怎么办？**\n- 先开启大吸力模式清理油污表面的杂物，用专用清洁液配合高档出水量、多次拖扫，顽固油污可手动预处理后再让机器人重拖。', encoding='utf-8')
        (self.root / 'md5.text').write_text(hashlib.md5(self.file.read_bytes()).hexdigest() + '\n', encoding='utf-8')
        self.service = VectorStoreService.__new__(VectorStoreService)
        from utils.config_handler import chroma_conf
        self.service.language = 'zh'
        self.service.config = {**chroma_conf, 'data_path': 'data', 'md5_hex_store': 'md5.text'}
        self.service.vector_store = Chroma(collection_name='regression', embedding_function=DeterministicFakeEmbedding(size=8), persist_directory=str(self.root / 'chroma'))
        self.service.spliter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        self.paths = patch('rag.vector_store.get_abs_path', side_effect=lambda name: str(self.root / name))
        self.paths.start()

    def tearDown(self):
        self.paths.stop()
        self.service.vector_store.delete_collection()
        self.temp.cleanup()

    def test_stale_md5_does_not_skip_empty_collection(self):
        result = self.service.load_document()
        self.assertEqual(result['imported'], 1)
        docs = self.service.get_retriever().invoke('厨房重油污地面拖不干净怎么办？')
        self.assertIn('专用清洁液配合高档出水量', docs[0].page_content)

    def test_repeated_import_skips_embedding_and_has_no_duplicates(self):
        self.service.load_document()
        before = self.service.vector_store.get()['ids']
        with patch.object(self.service.vector_store, 'add_documents', side_effect=AssertionError('unexpected embedding call')):
            result = self.service.load_document()
        self.assertEqual(result['skipped'], 1)
        self.assertEqual(result['failed'], [])
        self.assertEqual(self.service.vector_store.get()['ids'], before)

    def test_missing_chunk_repaired_even_when_source_and_md5_exist(self):
        self.file.write_text(self.file.read_text(encoding='utf-8') + '\n\n' + '滤网需要清洗后晾干。' * 25, encoding='utf-8')
        self.service.load_document()
        ids = self.service.vector_store.get()['ids']
        self.assertGreater(len(ids), 1)
        self.service.vector_store.delete(ids=[ids[0]])
        result = self.service.load_document()
        self.assertEqual(result['chunks_added'], 1)
        self.assertEqual(set(self.service.vector_store.get()['ids']), set(ids))

    def test_changed_file_replaces_old_chunks_after_success(self):
        self.service.load_document()
        self.file.write_text('新版建议：先清除杂物，再清洁地面。', encoding='utf-8')
        result = self.service.load_document()
        self.assertEqual(result['imported'], 1)
        self.assertEqual(self.service.vector_store.get()['documents'], ['新版建议：先清除杂物，再清洁地面。'])

    def test_failed_replacement_retains_old_documents_and_retry_recovers(self):
        self.service.load_document()
        before = self.service.vector_store.get()['documents']
        self.file.write_text('更新后的维护建议', encoding='utf-8')
        with patch.object(self.service.vector_store, 'add_documents', side_effect=RuntimeError('provider unavailable')):
            result = self.service.load_document()
        self.assertEqual(result['failed'], ['faq.txt'])
        self.assertEqual(self.service.vector_store.get()['documents'], before)
        self.assertEqual(self.service.load_document()['failed'], [])
        self.assertEqual(self.service.vector_store.get()['documents'], ['更新后的维护建议'])

    def test_real_faq_corpus_preserves_question_and_answer_in_bm25_candidates(self):
        from utils.config_handler import chroma_conf
        from langchain_core.documents import Document
        from unittest.mock import Mock
        path = Path(__file__).resolve().parents[1] / 'data/zh/扫拖一体机器人100问.txt'
        splitter = RecursiveCharacterTextSplitter(chunk_size=chroma_conf['chunk_size'], chunk_overlap=chroma_conf['chunk_overlap'], separators=chroma_conf['separators'])
        chunks = splitter.split_documents([Document(page_content=path.read_text(encoding='utf-8'))])
        store = Mock()
        store.get.return_value = {'documents': [d.page_content for d in chunks], 'metadatas': [d.metadata for d in chunks]}
        store.similarity_search.return_value = []
        docs = HybridRetriever(store).invoke('厨房重油污地面拖不干净怎么办？')
        self.assertIn('厨房重油污地面拖不干净', docs[0].page_content)
        self.assertIn('专用清洁液配合高档出水量', docs[0].page_content)
