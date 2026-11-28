import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('DASHSCOPE_API_KEY','unit-test-placeholder')
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from rag.vector_store import VectorStoreService
from rag.knowledge_storage import KnowledgeManager, KnowledgeError, pending_path
from backend.main import create_app


class KnowledgeManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root=Path(self.temp.name)
        self.services={}
        with patch('rag.vector_store.get_abs_path',side_effect=lambda p:str(self.root/p)),patch('rag.vector_store.embed_model',DeterministicFakeEmbedding(size=16)):
            for lang in ['zh','en']:
                vector=VectorStoreService(lang)
                self.services[lang]=SimpleNamespace(vector_store=vector,retriever=vector.get_retriever())
        self.manager=KnowledgeManager(self.root,self.services.__getitem__)

    def tearDown(self):
        for service in self.services.values():service.vector_store.vector_store.delete_collection()
        self.temp.cleanup()

    def upload(self,language='zh',name='guide.txt',text='旧版维护建议：清理滚刷。'):
        return self.manager.mutate(language,name,text.encode('utf-8'))

    def corpus(self,language='zh'):
        return self.services[language].vector_store.vector_store.get(include=['documents','metadatas'])

    def test_upload_edit_delete_updates_dense_and_bm25_immediately_and_keeps_other_language(self):
        original=self.upload()
        self.upload('en',text='English roller brush instructions.')
        retriever=self.services['zh'].retriever
        self.assertIn('旧版',retriever.invoke('滚刷')[0].page_content)
        updated=self.manager.mutate('zh','guide.txt','新版维护建议：清洗滤网。'.encode(),expected=original['revision'],action='edit')
        self.assertNotEqual(original['revision'],updated['revision'])
        self.assertEqual(self.corpus()['documents'],['新版维护建议：清洗滤网。'])
        self.assertIn('新版',retriever.invoke('滤网')[0].page_content)
        self.manager.mutate('zh','guide.txt',expected=updated['revision'],action='delete')
        self.assertEqual(retriever.invoke('滤网'),[])
        self.assertFalse((self.root/'data/zh/guide.txt').exists())
        self.assertEqual(len(self.corpus('en')['ids']),1)
        self.assertTrue(list((self.root/'storage/knowledge_backups').glob('*/guide.txt')))

    def test_revision_conflicts_and_duplicate_upload_do_not_overwrite(self):
        original=self.upload()
        for action,expected in [('upload',None),('edit','0'*64),('delete','0'*64)]:
            with self.assertRaises(KnowledgeError) as exc:self.manager.mutate('zh','guide.txt',b'new',expected=expected,action=action)
            self.assertEqual(exc.exception.status,409)
        self.assertEqual(self.manager.read('zh','guide.txt')['revision'],original['revision'])

    def test_windows_text_matches_cli_chunk_ids_without_reembedding(self):
        self.manager.mutate('zh','windows.txt',b'First paragraph.\r\n\r\nSecond paragraph.')
        vector=self.services['zh'].vector_store
        self.assertNotIn('\r',self.corpus()['documents'][0])
        with patch('rag.vector_store.get_abs_path',side_effect=lambda p:str(self.root/p)),patch.object(vector.vector_store,'add_documents',side_effect=AssertionError('Unnecessary reembedding')):
            self.assertEqual(vector.load_document()['skipped'],1)

    def test_another_retriever_detects_persisted_revision_immediately(self):
        from rag.rag_service import RagSummarizeService
        original=self.upload()
        reader=RagSummarizeService.__new__(RagSummarizeService)
        reader.language='zh';reader.vector_store=self.services['zh'].vector_store
        reader.retriever=reader.vector_store.get_retriever()
        with patch('rag.knowledge_storage.root_path',return_value=self.root),patch('rag.rag_service.reranker.rerank',side_effect=lambda query,docs,**kw:docs):
            self.assertIn('旧版',reader.retrieve('建议')[0][0].page_content)
            self.manager.mutate('zh','guide.txt','新版维护建议'.encode(),expected=original['revision'],action='edit')
            self.assertEqual(reader.retrieve('建议')[0][0].page_content,'新版维护建议')

    def test_concurrent_edits_reject_stale_writer(self):
        from concurrent.futures import ThreadPoolExecutor
        original=self.upload()
        def edit(text):
            try:
                self.manager.mutate('zh','guide.txt',text.encode(),expected=original['revision'],action='edit')
                return 200
            except KnowledgeError as exc:return exc.status
        with ThreadPoolExecutor(max_workers=2) as pool:outcomes=list(pool.map(edit,['First edit','Second edit']))
        self.assertEqual(sorted(outcomes),[200,409])

    def test_partial_embedding_failure_rolls_back_file_and_index(self):
        original=self.upload();vector=self.services['zh'].vector_store.vector_store
        add=vector.add_documents
        def broken(docs,**kwargs):
            add(docs,**kwargs)
            raise RuntimeError('embedding provider interrupted')
        with patch.object(vector,'add_documents',side_effect=broken),self.assertRaises(RuntimeError):
            self.manager.mutate('zh','guide.txt',b'New version',expected=original['revision'],action='edit')
        self.assertEqual(self.manager.read('zh','guide.txt')['revision'],original['revision'])
        self.assertEqual(self.corpus()['documents'],['旧版维护建议：清理滚刷。'])
        self.assertFalse(pending_path(self.root,'zh').exists())

    def test_interrupted_commit_is_recovered_on_next_read(self):
        original=self.upload()
        with patch('rag.knowledge_storage.changed',side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
            self.manager.mutate('zh','guide.txt',b'Interrupted version',expected=original['revision'],action='edit')
        self.assertTrue(pending_path(self.root,'zh').exists())
        self.assertEqual(self.manager.read('zh','guide.txt')['revision'],original['revision'])
        self.assertEqual(self.corpus()['documents'],['旧版维护建议：清理滚刷。'])
        self.assertFalse(pending_path(self.root,'zh').exists())

    def test_untrusted_paths_invalid_files_and_empty_content_are_rejected(self):
        for name in ['../x.txt','..\\x.txt','C:x.txt','.env','NUL.txt','guide.txt:other','x.exe','/x.txt']:
            with self.subTest(name=name),self.assertRaises(KnowledgeError):self.upload(name=name)
        for name,data in [('blank.txt',b'  '),('binary.txt',b'\xff\x00'),('bad.pdf',b'not a pdf'),('big.txt',b'x'*(10*1024*1024+1))]:
            with self.subTest(name=name),self.assertRaises(KnowledgeError):self.manager.mutate('zh',name,data)
        self.assertEqual(self.corpus()['ids'],[])

    def test_pdf_content_edit_converts_to_txt_and_removes_old_pdf_chunks(self):
        import io
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject,NameObject,DictionaryObject
        writer=PdfWriter();page=writer.add_blank_page(width=400,height=500)
        font=DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})
        page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):writer._add_object(font)})})
        stream=DecodedStreamObject();stream.set_data(b'BT /F1 12 Tf 20 400 Td (Original PDF maintenance.) Tj ET')
        page[NameObject('/Contents')]=writer._add_object(stream)
        data=io.BytesIO();writer.write(data)
        original=self.manager.mutate('en','manual.pdf',data.getvalue())
        self.assertIn('Original PDF',self.manager.read('en','manual.pdf')['content'])
        updated=self.manager.mutate('en','manual.pdf',b'Updated manual.',expected=original['revision'],action='edit')
        self.assertEqual(updated['name'],'manual.txt')
        self.assertFalse((self.root/'data/en/manual.pdf').exists())
        self.assertTrue(all(m['source']=='data/en/manual.txt' for m in self.corpus('en')['metadatas']))

    def test_api_admin_viewer_auth_validation_and_conflict(self):
        with patch.dict(os.environ,{'KNOWLEDGE_ADMIN_USERS':''}),TestClient(create_app(self.root/'users.db',knowledge_manager=self.manager)) as client:
            url='/api/knowledge/zh/documents'
            self.assertEqual(client.get(url).status_code,401)
            client.post('/api/auth/register',json={'username':'admin','password':'password123'})
            self.assertTrue(client.get(url).json()['can_manage'])
            uploaded=client.post(url,params={'name':'api.txt'},content=b'API instructions')
            self.assertEqual(uploaded.status_code,201)
            self.assertEqual(client.put('/api/knowledge/zh/document',params={'name':'api.txt'},json={'content':'stale','revision':'0'*64}).status_code,409)
            self.assertEqual(client.put('/api/knowledge/zh/document',params={'name':'api.txt'},headers={'Origin':'https://untrusted.invalid'},json={'content':'x','revision':uploaded.json()['revision']}).status_code,403)
            client.post('/api/auth/register',json={'username':'viewer','password':'password123'})
            self.assertFalse(client.get(url).json()['can_manage'])
            self.assertEqual(client.get('/api/knowledge/zh/document',params={'name':'api.txt'}).status_code,200)
            self.assertEqual(client.post(url,params={'name':'new.txt'},content=b'new').status_code,403)
            self.assertEqual(client.put('/api/knowledge/zh/document',params={'name':'api.txt'},json={'content':'new','revision':uploaded.json()['revision']}).status_code,403)
            self.assertEqual(client.delete('/api/knowledge/zh/document',params={'name':'api.txt','revision':uploaded.json()['revision']}).status_code,403)
