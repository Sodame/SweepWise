import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from agent.tools.weather_tools import get_weather
from agent.tools.tool_status import tool_status
from backend.main import create_app
from tests.helpers import call, response, model_with_client


class ToolRetryTests(unittest.TestCase):
    def test_optional_id_normalized_before_schema_validation(self):
        schema = get_weather.tool_call_schema
        for value in ('None', 'null', '', '  NULL  ', None):
            with self.subTest(value=value):
                parsed = schema.model_validate({'city': None, 'country': None, 'location_id': value})
                self.assertEqual(parsed.model_dump(), {'city': '', 'country': '', 'location_id': None})
        self.assertEqual(schema.model_validate({'location_id': '123'}).location_id, 123)
        for value in ('abc', '1.5'):
            with self.assertRaises(ValueError):
                schema.model_validate({'location_id': value})
        self.assertNotIn('runtime', schema.model_fields)

    def test_tool_outcomes_include_framework_errors_provider_errors_and_ambiguity(self):
        cases = [('plain answer', 'success', 'success'), ('invalid args', 'error', 'error'),
                 ('{"error":"quota exceeded"}', 'success', 'error'),
                 ('{"needs_clarification":true}', 'success', 'needs_input'),
                 ('{"temperature_c":18}', 'success', 'success')]
        for content, status, expected in cases:
            self.assertEqual(tool_status(ToolMessage(content=content, status=status, tool_call_id='test')), expected)

    def test_real_graph_and_sse_hide_tool_preambles_and_persist_only_final_answer(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.react_agent import ReactAgent
        weather = {'source': 'WeatherAPI.com', 'location': {'name': 'Sydney', 'country': 'Australia'},
                   'weather': {'temperature_c': 18}}
        for first_id, expected_calls in [('None', 1), ('invalid-id', 2)]:
            with self.subTest(first_id=first_id):
                client = Mock()
                seen_tool_counts = []

                def provider(**kwargs):
                    tools = [m for m in kwargs['messages'] if m['role'] == 'tool']
                    seen_tool_counts.append(len(tools))
                    if not tools:
                        return iter([response(content='我先帮您查询。'),
                            response([call(0, json.dumps({'city': '', 'country': '', 'location_id': first_id}), 'get_weather', 'first')], finish='tool_calls')])
                    if len(tools) < expected_calls:
                        return iter([response(content='抱歉刚才的工具调用出现了参数格式问题。让我重新为您查询当前位置的天气。'),
                            response([call(0, '{}', 'get_weather', 'retry')], finish='tool_calls')])
                    self.assertEqual(json.loads(tools[-1]['content'])['weather']['temperature_c'], 18)
                    return iter([response(content='悉尼当前气温'), response(content='18℃，来源 WeatherAPI.com。', finish='stop')])

                client.call.side_effect = provider
                with tempfile.TemporaryDirectory() as folder, \
                        patch('agent.react_agent.chat_model', model_with_client(client)), \
                        patch('agent.tools.weather_tools.current_weather', return_value=weather) as upstream, \
                        patch('agent.tools.middleware.logger') as logger:
                    app = create_app(Path(folder) / 'chat.sqlite3', ReactAgent)
                    with TestClient(app) as http:
                        http.post('/api/auth/register', json={'username': 'weather_test', 'password': 'test-password'})
                        cid = http.post('/api/conversations').json()['id']
                        answer = http.post(f'/api/conversations/{cid}/messages', json={
                            'content': '这里天气如何', 'location': {'latitude': -33.87, 'longitude': 151.21, 'captured_at': time.time()}})
                        events = [json.loads(line[6:]) for line in answer.text.splitlines() if line.startswith('data: ')]
                        expected = '悉尼当前气温18℃，来源 WeatherAPI.com。'
                        self.assertEqual(''.join(e['content'] for e in events if e['type'] == 'token'), expected)
                        self.assertEqual(events[-1]['type'], 'done')
                        saved = http.get(f'/api/conversations/{cid}').json()['messages'][-1]
                        self.assertEqual(saved['content'], expected)
                        self.assertEqual(saved['status'], 'complete')
                    self.assertEqual(seen_tool_counts, list(range(expected_calls + 1)))
                    upstream.assert_called_once_with(-33.87, 151.21)
                    success_logs = [str(item) for item in logger.info.call_args_list if 'get_weather调用成功' in str(item)]
                    self.assertEqual(len(success_logs), 1)
                    self.assertEqual(logger.warning.call_count, expected_calls - 1)
                    errors = [e for e in events if e.get('message') == '查询失败，正在处理']
                    self.assertEqual(len(errors), expected_calls - 1)
