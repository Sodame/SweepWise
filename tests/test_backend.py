import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import create_app


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.fail = False

    def stream(self, messages, user):
        self.calls.append((messages, user))
        yield {'type': 'token', 'content': '中文'}
        if self.fail:
            raise RuntimeError('private provider error')
        yield {'type': 'token', 'content': '回答'}
        yield {'type': 'sources', 'sources': [{'title': '维护指南', 'preview': '清洁滚刷'}]}


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.path = Path(self.temp.name) / 'test.sqlite3'
        self.app = create_app(self.path, lambda: self.engine)
        self.client = TestClient(self.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def register(self, name='alice'):
        response = self.client.post('/api/auth/register', json={'username': name, 'password': 'password123'})
        self.assertEqual(response.status_code, 201)
        return response.json()

    def conversation(self):
        return self.client.post('/api/conversations').json()['id']

    def send(self, cid, content='如何清洁？'):
        response = self.client.post(f'/api/conversations/{cid}/messages', json={'content': content})
        self.assertEqual(response.status_code, 200)
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]

    def test_auth_password_hash_and_revoked_cookie(self):
        self.assertEqual(self.client.get('/api/conversations').status_code, 401)
        user = self.register()
        token = self.client.cookies.get('agent_session')
        self.assertEqual(self.client.get('/api/auth/me').json(), user)
        with self.app.state.store.connect() as db:
            self.assertNotEqual(db.execute('SELECT password_hash FROM users').fetchone()[0], 'password123')
            self.assertNotEqual(db.execute('SELECT token_hash FROM logins').fetchone()[0], token)
        self.assertEqual(self.client.post('/api/auth/logout').status_code, 204)
        self.client.cookies.set('agent_session', token)
        self.assertEqual(self.client.get('/api/auth/me').status_code, 401)
        self.assertEqual(self.client.post('/api/auth/login', json={'username': 'alice', 'password': 'badpassword'}).status_code, 401)
        self.assertEqual(self.client.post('/api/auth/login', json={'username': 'alice', 'password': 'password123'}).status_code, 200)

    def test_duplicate_and_invalid_registration(self):
        self.register()
        self.assertEqual(self.client.post('/api/auth/register', json={'username': 'alice', 'password': 'password123'}).status_code, 409)
        self.assertEqual(self.client.post('/api/auth/register', json={'username': 'ab', 'password': 'short'}).status_code, 422)

    def test_owner_isolation_for_read_write_delete_and_list(self):
        self.register()
        cid = self.conversation()
        self.send(cid)
        self.register('bob')
        self.assertEqual(self.client.get('/api/conversations').json(), [])
        self.assertEqual(self.client.get(f'/api/conversations/{cid}').status_code, 404)
        self.assertEqual(self.client.post(f'/api/conversations/{cid}/messages', json={'content': 'hello'}).status_code, 404)
        self.assertEqual(self.client.delete(f'/api/conversations/{cid}').status_code, 404)

    def test_stream_persistence_and_multiturn_context(self):
        user = self.register()
        cid = self.conversation()
        events = self.send(cid)
        self.assertEqual(''.join(e['content'] for e in events if e['type'] == 'token'), '中文回答')
        self.assertEqual(events[-1]['type'], 'done')
        result = self.client.get(f'/api/conversations/{cid}').json()
        self.assertEqual(result['messages'][1]['content'], '中文回答')
        self.assertEqual(result['messages'][1]['status'], 'complete')
        self.assertEqual(result['messages'][1]['sources'][0]['title'], '维护指南')
        self.send(cid, '多久清理一次？')
        messages, context_user = self.engine.calls[-1]
        self.assertEqual([m['role'] for m in messages], ['user', 'assistant', 'user'])
        self.assertEqual(context_user['id'], user['id'])
        self.assertEqual(context_user['report_user_id'], '1001')
        with TestClient(create_app(self.path, lambda: self.engine)) as restarted:
            restarted.post('/api/auth/login', json={'username': 'alice', 'password': 'password123'})
            self.assertEqual(len(restarted.get(f'/api/conversations/{cid}').json()['messages']), 4)
            self.assertEqual(restarted.app.state.store.report_user_id(user['id']), '1001')

    def test_failed_generation_is_not_success_or_future_context(self):
        self.register()
        cid = self.conversation()
        self.engine.fail = True
        with self.assertLogs(level='ERROR'):
            events = self.send(cid)
        self.assertEqual(events[-1]['type'], 'error')
        self.assertNotIn('private provider error', str(events))
        result = self.client.get(f'/api/conversations/{cid}').json()
        self.assertEqual(result['messages'][1]['status'], 'error')
        self.assertEqual(result['messages'][1]['content'], '中文')
        self.engine.fail = False
        self.send(cid, '重试')
        self.assertEqual(len(self.engine.calls[-1][0]), 1)

    def test_concurrent_turn_guard_and_cascade_delete(self):
        user = self.register()
        cid = self.conversation()
        lease, answer = self.app.state.store.begin_turn(user['id'], cid, '正在处理')
        self.assertEqual(self.client.post(f'/api/conversations/{cid}/messages', json={'content': '第二条'}).status_code, 409)
        self.assertEqual(self.client.delete(f'/api/conversations/{cid}').status_code, 409)
        self.app.state.store.finish_turn(user['id'], cid, lease, answer, '', 'interrupted', [])
        self.assertEqual(self.client.delete(f'/api/conversations/{cid}').status_code, 204)
        with self.app.state.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM messages').fetchone()[0], 0)

    def test_stale_worker_cannot_overwrite_new_turn(self):
        user = self.register()
        cid = self.conversation()
        old_lease, old_answer = self.app.state.store.begin_turn(user['id'], cid, '旧请求')
        with self.app.state.store.connect() as db:
            db.execute('UPDATE conversations SET lease_until=0 WHERE id=?', (cid,))
        new_lease, new_answer = self.app.state.store.begin_turn(user['id'], cid, '新请求')
        self.app.state.store.finish_turn(user['id'], cid, old_lease, old_answer, '旧回复', 'complete', [])
        self.app.state.store.finish_turn(user['id'], cid, new_lease, new_answer, '新回复', 'complete', [])
        result = self.client.get(f'/api/conversations/{cid}').json()['messages']
        self.assertEqual(result[1]['status'], 'interrupted')
        self.assertEqual(result[3]['content'], '新回复')

    def test_origin_and_blank_input(self):
        self.assertEqual(self.client.post('/api/auth/register', json={'username': 'alice', 'password': 'password123'}, headers={'Origin': 'https://untrusted.example'}).status_code, 403)
        self.register()
        cid = self.conversation()
        self.assertEqual(self.client.post(f'/api/conversations/{cid}/messages', json={'content': '   '}).status_code, 422)

    def test_missing_model_config_preserves_conversation(self):
        self.register()
        cid = self.conversation()
        self.app.state.engine_factory = None
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': ''}):
            self.assertEqual(self.client.post(f'/api/conversations/{cid}/messages', json={'content': 'hello'}).status_code, 503)
        self.assertEqual(self.client.get(f'/api/conversations/{cid}').json()['messages'], [])

    def test_browser_location_is_validated_passed_and_not_carried_to_next_turn(self):
        import time
        self.register()
        cid = self.conversation()
        location = {'latitude': -33.8688, 'longitude': 151.2093, 'captured_at': time.time()}
        url = f'/api/conversations/{cid}/messages'
        response = self.client.post(url, json={'content': '这里天气如何', 'location': location})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.engine.calls[-1][1]['browser_location'], location)
        history = self.client.get(f'/api/conversations/{cid}').text
        self.assertNotIn('151.2093', history)
        self.send(cid)
        self.assertIsNone(self.engine.calls[-1][1]['browser_location'])
        for invalid in ({**location, 'latitude': 91}, {**location, 'longitude': -181}, {'latitude': 0}):
            self.assertEqual(self.client.post(url, json={'content': 'test', 'location': invalid}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
