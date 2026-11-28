import json
import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import HumanMessage

from tests.helpers import call, response, model_with_client


class TongyiStreamTests(unittest.TestCase):
    def test_partial_names_and_sparse_parallel_indices_are_assembled(self):
        client = Mock()
        client.call.return_value = iter([
            response([call(0, '{"month":', 'fetch_external_data', 'call0')]),
            response([call(1, '{"city":', 'get_weather', 'call1')]),
            response([call(0, '"2025-'), call(1, '"上海')]),
            response([call(1, '"}')]),
            response([call(0, '12"}')], finish='tool_calls'),
        ])
        model = model_with_client(client)
        chunks = list(model.bind_tools([{'name': 'fetch_external_data', 'description': 'test', 'parameters': {'type': 'object', 'properties': {}}}]).stream([HumanMessage(content='报告')]))
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged += chunk
        self.assertEqual(merged.invalid_tool_calls, [])
        self.assertEqual([(c['name'], c['args'], c['id']) for c in merged.tool_calls], [
            ('fetch_external_data', {'month': '2025-12'}, 'call0'), ('get_weather', {'city': '上海'}, 'call1')])
        self.assertTrue(client.call.call_args.kwargs['incremental_output'])

    def test_text_blocks_and_repeated_fragments_preserved(self):
        client = Mock()
        client.call.return_value = iter([response(content=[{'text': '清理'}]), response(content=[{'text': '清理'}], finish='stop')])
        chunks = list(model_with_client(client).stream('hello'))
        self.assertEqual(''.join(c.content for c in chunks), '清理清理')

    def test_real_graph_streams_tools_and_reads_bound_report(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.react_agent import ReactAgent
        client = Mock()
        observations = []

        def provider(**kwargs):
            self.assertTrue(kwargs['incremental_output'])
            tools = [m for m in kwargs['messages'] if m['role'] == 'tool']
            if not tools:
                return iter([response([call(0, '{}', 'fill_context_for_report', 'switch')], finish='tool_calls')])
            if len(tools) == 1:
                self.assertIn('模拟数据报告', kwargs['messages'][0]['content'])
                return iter([response([call(0, '{', 'fetch_external_data', 'records')]),
                             response([call(0, '"month":')]), response([call(0, '""}')], finish='tool_calls')])
            data = json.loads(tools[-1]['content'])
            observations.append(data)
            return iter([response(content='模拟数据报告：'), response(content=data['demo_user_id'] + ' / ' + data['month'], finish='stop')])

        client.call.side_effect = provider
        with patch('agent.react_agent.chat_model', model_with_client(client)):
            events = list(ReactAgent().stream([{'role': 'user', 'content': '生成报告'}],
                {'id': 'login-uuid', 'username': 'alice', 'report_user_id': '1001'}))
        self.assertEqual(''.join(e['content'] for e in events if e['type'] == 'token'), '模拟数据报告：1001 / 2025-12')
        self.assertIn('records', observations[0])
        self.assertEqual(client.call.call_count, 3)
