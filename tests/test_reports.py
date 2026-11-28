import csv
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.store import Store
from utils.usage_records import load_usage_records

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/external/records.csv'


class ReportTests(unittest.TestCase):
    def test_existing_users_get_unique_ordered_persistent_assignments(self):
        records = load_usage_records(DATA)
        self.assertEqual(list(records), [str(x) for x in range(1001, 1011)])
        self.assertEqual(sum(map(len, records.values())), 120)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'accounts.sqlite3'
            legacy = Store(path)
            legacy.initialize()
            users = [legacy.register(f'user{i}', 'password123') for i in range(11)]
            with legacy.connect() as db:
                db.execute('DROP TABLE report_assignments')  # Actual pre-migration schema.
            migrated = Store(path, records)
            migrated.initialize()
            expected = list(records) + [None]
            self.assertEqual([migrated.report_user_id(u['id']) for u in users], expected)
            # CSV order changes and repeated startups must not reassign existing users.
            restarted = Store(path, reversed(records))
            restarted.initialize()
            self.assertEqual([restarted.report_user_id(u['id']) for u in users], expected)

    def test_concurrent_new_accounts_follow_database_insertion_order(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / 'accounts.sqlite3', ['1001', '1002', '1003'])
            store.initialize()
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(lambda i: store.register(f'user{i}', 'password123'), range(3)))
            with store.connect() as db:
                rows = db.execute('''SELECT demo_user_id FROM users JOIN report_assignments
                    ON users.id=report_assignments.user_id ORDER BY users.rowid''').fetchall()
            self.assertEqual([r[0] for r in rows], ['1001', '1002', '1003'])

    def test_csv_quotes_bom_commas_newlines_and_first_seen_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'records.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['用户ID', '特征', '清洁效率', '耗材', '对比', '时间'])
                writer.writerow(['1002', '客厅,卧室\n"高频"', '80%', '滤芯\\n更换', '持平', '2025-12'])
                writer.writerow(['1001', '客厅', '90%', '正常', '提高', '2025-01'])
            records = load_usage_records(path)
            self.assertEqual(list(records), ['1002', '1001'])
            self.assertEqual(records['1002']['2025-12']['特征'], '客厅,卧室\n"高频"')
            self.assertEqual(records['1002']['2025-12']['耗材'], '滤芯\n更换')

    def test_report_uses_binding_latest_month_and_preserves_explicit_month(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.tools.agent_tools import fetch_external_data
        context = SimpleNamespace(context={'user_id': 'login-uuid', 'report_user_id': '1002', 'report_records_path': str(DATA)})
        latest = json.loads(fetch_external_data.func(context))
        self.assertEqual(latest['demo_user_id'], '1002')
        self.assertTrue(latest['is_demo'])
        self.assertEqual(latest['month'], '2025-12')
        self.assertEqual(latest['records'], load_usage_records(DATA)['1002']['2025-12'])
        january = json.loads(fetch_external_data.func(context, '2025-01'))
        self.assertEqual(january['records'], load_usage_records(DATA)['1002']['2025-01'])
        absent = json.loads(fetch_external_data.func(context, '2026-09'))
        self.assertIn('error', absent)
        self.assertNotIn('records', absent)
        self.assertEqual(absent['month'], '2026-09')
        self.assertEqual(absent['available_months'], [f'2025-{month:02d}' for month in range(1, 13)])

    def test_missing_or_invalid_dataset_is_a_readable_tool_result(self):
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'unit-test-placeholder'}):
            from agent.tools.agent_tools import fetch_external_data
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'missing.csv'
            runtime = SimpleNamespace(context={'report_user_id': '1001', 'report_records_path': str(path)})
            with patch('agent.tools.agent_tools.logger'):
                self.assertIn('error', json.loads(fetch_external_data.func(runtime)))
                path.write_text('wrong,header\n', encoding='utf-8')
                self.assertIn('error', json.loads(fetch_external_data.func(runtime)))
