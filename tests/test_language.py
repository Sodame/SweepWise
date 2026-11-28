import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import create_app
from utils.report_dates import resolve_report_month, date_prompt
from utils.language import language_prompt, request_language


class LanguageTests(unittest.TestCase):
    def test_english_months_and_ambiguous_ranges(self):
        today = date(2026, 1, 20)
        for query, expected in {
            'October last year': '2025-10', 'last year October': '2025-10',
            'Report for Oct 2025': '2025-10', '2025 October': '2025-10',
            'last month': '2025-12', 'two months ago': '2025-11',
            'this month': '2026-01', 'next month': '2026-02',
            'October': None, 'October and November last year': None,
            'October last year and November last year': None,
            '去年十月': '2025-10', 'last month and this month': None,
        }.items():
            with self.subTest(query=query):
                self.assertEqual(resolve_report_month(query, today), expected)

    def test_language_headers_respect_quality_and_fallback(self):
        from types import SimpleNamespace
        for value, expected in [('en-AU,en;q=0.9', 'en'), ('en;q=0.2,zh;q=0.9', 'zh'), ('en;q=0', 'zh'), ('fr', 'zh')]:
            self.assertEqual(request_language(SimpleNamespace(headers={'accept-language': value})), expected)

    def test_api_language_changes_preserve_history_and_default(self):
        calls = []
        class Engine:
            def stream(self, messages, user):
                calls.append((messages, user))
                yield {'type': 'token', 'content': 'English answer' if user['language'] == 'en' else '中文回答'}
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'chat.db', Engine)) as client:
            self.assertEqual(client.get('/api/auth/me', headers={'Accept-Language': 'en'}).json()['detail'], 'Please sign in.')
            self.assertEqual(client.get('/api/auth/me').json()['detail'], '请先登录')
            client.post('/api/auth/register', json={'username':'tester','password':'password123'})
            cid = client.post('/api/conversations').json()['id']
            url = f'/api/conversations/{cid}/messages'
            for body, headers, expected in [({'language':'en'}, {}, 'en'), ({'language':'zh'}, {'Accept-Language':'en'}, 'zh'), ({}, {'Accept-Language':'en'}, 'en'), ({}, {}, 'zh')]:
                response = client.post(url, json={'content':'hello', **body}, headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(calls[-1][1]['language'], expected)
            history = client.get(f'/api/conversations/{cid}').json()['messages']
            self.assertEqual([m['content'] for m in history if m['role']=='assistant'], ['English answer','中文回答','English answer','中文回答'])
            response = client.post(url, json={'content':'x','language':'fr'}, headers={'Accept-Language':'en'})
            self.assertEqual(response.status_code,422)
            self.assertIn('Invalid input',response.json()['detail'])

    def test_english_stream_failure_does_not_leak_exception(self):
        class Engine:
            def stream(self, messages, user):
                raise RuntimeError('private secret')
                yield
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/'chat.db', Engine)) as client:
            client.post('/api/auth/register', json={'username':'tester','password':'password123'})
            cid = client.post('/api/conversations').json()['id']
            response=client.post(f'/api/conversations/{cid}/messages',json={'content':'hello','language':'en'})
            events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
            self.assertIn('Generation failed', events[-1]['message'])
            self.assertNotIn('private secret',response.text)

    def test_real_graph_receives_selected_language_in_report_and_chat(self):
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage, ToolMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from agent.react_agent import ReactAgent
        observed=[]
        class Model(BaseChatModel):
            @property
            def _llm_type(self): return 'language-test'
            def bind_tools(self, tools, **kwargs): return self
            def _generate(self, messages, **kwargs):
                observed.append(messages[0].content)
                if not any(isinstance(m,ToolMessage) for m in messages):
                    answer=AIMessage(content='',tool_calls=[{'name':'fill_context_for_report','args':{},'id':'report','type':'tool_call'}])
                else:
                    answer=AIMessage(content='Report' if 'Response language: English.' in messages[0].content else '报告')
                return ChatResult(generations=[ChatGeneration(message=answer)])
        with patch('agent.react_agent.chat_model', Model()):
            engine=ReactAgent()
            for language in ['en','zh']:
                observed.clear()
                events=list(engine.stream([{'role':'user','content':'October last year report'}],{'id':'test','username':'test','language':language}))
                self.assertGreaterEqual(len(observed),2)
                self.assertTrue(all(language_prompt({'language':language}) in p for p in observed))
                self.assertIn('records.csv',observed[-1])
                self.assertIn('Tool completed' if language=='en' else '工具执行完成',[e.get('message') for e in events])
        self.assertIn('2025-10',date_prompt({'reference_date':'2026-09-28','report_month':'2025-10','language':'en'}))
