import json
import os
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, patch

from utils.report_dates import resolve_report_month, date_prompt
from tests.helpers import call, response, model_with_client


class ReportDateTests(unittest.TestCase):
    def test_relative_years_chinese_months_and_explicit_dates(self):
        today = date(2026, 9, 13)
        cases = {'去年十月的使用报告': '2025-10', '去年10月份': '2025-10', '去年 10 月': '2025-10',
                 '前年十二月': '2024-12', '今年一月': '2026-01', '2023年10月': '2023-10',
                 '2025年十一月': '2025-11', '2025-10': '2025-10', '2025/10': '2025-10',
                 '本月报告': '2026-09', '上个月': '2026-08', '下个月': '2026-10',
                 '生成报告': None, '十月报告': None, '去年十月和十一月': None,
                 '去年十月到十二月': None, '2025年1月和2025年2月': None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(resolve_report_month(text, today), expected)

    def test_month_arithmetic_crosses_year_boundaries(self):
        self.assertEqual(resolve_report_month('上个月', date(2026, 1, 1)), '2025-12')
        self.assertEqual(resolve_report_month('上上个月', date(2026, 1, 1)), '2025-11')
        self.assertEqual(resolve_report_month('下月', date(2026, 12, 31)), '2027-01')
        self.assertEqual(resolve_report_month('去年十月', date(2027, 1, 1)), '2026-10')

    def test_report_tool_uses_resolved_month_and_no_data_does_not_change_year(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.tools.agent_tools import fetch_external_data, get_current_month
        runtime = SimpleNamespace(context={'report_user_id': '1001', 'report_month': '2025-10', 'reference_date': '2026-09-13'})
        result = json.loads(fetch_external_data.func(runtime, '2023-10'))
        self.assertEqual(result['month'], '2025-10')
        self.assertIn('records', result)
        self.assertEqual(get_current_month.func(runtime), '2026-09')
        runtime.context.update(report_month='2026-10', reference_date='2027-01-01')
        absent = json.loads(fetch_external_data.func(runtime, '2025-10'))
        self.assertEqual(absent['month'], '2026-10')
        self.assertIn('error', absent)
        self.assertNotIn('records', absent)

    def test_real_graph_corrects_model_year_after_switching_report_prompt(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.react_agent import ReactAgent
        client = Mock()
        captured = []

        def provider(**kwargs):
            prompt = kwargs['messages'][0]['content']
            self.assertIn('2026-09-13', prompt)
            self.assertIn('去年是2025年', prompt)
            self.assertIn('2025-10', prompt)
            tools = [m for m in kwargs['messages'] if m['role'] == 'tool']
            if not tools:
                return iter([response([call(0, '{}', 'fill_context_for_report', 'switch')], finish='tool_calls')])
            self.assertIn('模拟数据报告', prompt)
            if len(tools) == 1:
                return iter([response([call(0, '{"month":"2023-10"}', 'fetch_external_data', 'records')], finish='tool_calls')])
            record = json.loads(tools[-1]['content'])
            captured.append(record)
            return iter([response(content='模拟数据报告：' + record['month'], finish='stop')])

        client.call.side_effect = provider
        with patch('agent.react_agent.current_date', return_value=date(2026, 9, 13)), \
                patch('agent.react_agent.chat_model', model_with_client(client)), \
                patch('agent.tools.middleware.logger') as logger:
            events = list(ReactAgent().stream([
                {'role': 'user', 'content': '之前查过2023年10月'},
                {'role': 'assistant', 'content': '2023年10月暂无记录'},
                {'role': 'user', 'content': '我要去年十月的使用报告'}],
                {'id': 'account', 'username': 'test', 'report_user_id': '1001'}))
        self.assertEqual(captured[0]['month'], '2025-10')
        self.assertIn('records', captured[0])
        self.assertEqual(''.join(e['content'] for e in events if e['type'] == 'token'), '模拟数据报告：2025-10')
        self.assertTrue(any("'month': '2025-10'" in str(entry) for entry in logger.info.call_args_list))
        self.assertFalse(any("'month': '2023-10'" in str(entry) for entry in logger.info.call_args_list))

    def test_prompt_uses_snapshot_and_date_resets_each_request(self):
        self.assertIn('去年是2026年', date_prompt({'reference_date': '2027-01-01'}))
        self.assertIsNone(resolve_report_month('生成一份报告', date(2026, 9, 13)))
