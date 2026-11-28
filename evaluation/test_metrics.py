import csv
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evaluation.metrics import macro_average, percentile, query_metrics
from evaluation.retrieval import fingerprint, freeze, load_snapshot, validate_cases, validate_labels, write_json


class MetricTests(unittest.TestCase):
    def test_recall_and_hit_rate_are_different(self):
        metrics = query_metrics(['bad', 'a', 'b'], {'a': 1, 'b': 1, 'c': 1}, [1, 3, 5])
        self.assertEqual(metrics['Recall@3'], 2 / 3)
        self.assertEqual(metrics['HitRate@3'], 1)
        self.assertEqual(metrics['Precision@5'], 2 / 5)
        self.assertEqual(metrics['MRR@3'], 0.5)
        self.assertEqual(metrics['Recall@1'], 0)
        self.assertAlmostEqual(metrics['nDCG@3'], (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3) + 0.5))

    def test_duplicate_passages_do_not_inflate_scores(self):
        self.assertEqual(query_metrics(['a', 'a', 'b'], {'a': 1, 'b': 1}, [3])['Recall@3'], 1)
        self.assertEqual(query_metrics(['a', 'a'], {'a': 1}, [3])['Precision@3'], 1 / 3)

    def test_unanswerable_is_undefined_not_perfect_or_zero_recall(self):
        none = query_metrics(['a'], {}, [3])
        self.assertTrue(all(value is None for value in none.values()))
        values = macro_average([none, query_metrics(['a'], {'a': 1}, [3])])
        self.assertEqual(values['Recall@3'], 1)

    def test_failed_retrieval_counts_as_miss(self):
        self.assertTrue(all(value == 0 for value in query_metrics([], {'a': 1}, [1, 3]).values()))

    def test_percentile_interpolation(self):
        self.assertEqual(percentile([0, 100], 95), 95)
        self.assertIsNone(percentile([], 95))

    def test_family_split_leakage_rejected(self):
        case = {'id': 'a', 'group': 'same', 'split': 'dev', 'query': 'question', 'answerable': True, 'reference_passages': ['evidence']}
        with self.assertRaises(ValueError):
            validate_cases([case, {**case, 'id': 'b', 'query': 'translation', 'split': 'test'}])

    def test_snapshot_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / 'snapshot.json', {'documents': [], 'dataset': {}, 'corpus_sha256': 'wrong', 'dataset_sha256': fingerprint({})})
            with self.assertRaises(ValueError):
                load_snapshot(root)

    def test_labels_cannot_silently_drop_queries_or_use_other_corpus(self):
        snapshot = {'dataset_sha256': 'dataset', 'corpus_sha256': 'corpus', 'documents': [{'id': 'd'}],
                    'dataset': {'cases': [{'id': 'q', 'answerable': True}]}}
        labels = {'dataset_sha256': 'dataset', 'corpus_sha256': 'corpus', 'judgments': {'q': {'d': 1}}}
        validate_labels(labels, snapshot)
        for changed in ({'corpus_sha256': 'other'}, {'judgments': {}}, {'judgments': {'q': {'d': 0}}}):
            with self.assertRaises(ValueError):
                validate_labels({**labels, **changed}, snapshot)

    def test_freeze_requires_explicit_human_grades(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = {'cases': [{'id': 'q', 'answerable': True}]}
            documents = [{'id': 'a'}, {'id': 'b'}]
            snapshot = {'dataset': dataset, 'documents': documents, 'dataset_sha256': fingerprint(dataset), 'corpus_sha256': fingerprint(documents)}
            write_json(root / 'snapshot.json', snapshot)
            review = root / 'review.csv'
            args = SimpleNamespace(snapshot=root, review=review, reviewer='reviewer', scope='exhaustive', output=root / 'reviewed.json')
            review.write_text('query_id,doc_id,grade\nq,a,1\nq,b,\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                freeze(args)
            review.write_text('query_id,doc_id,grade\nq,a,1\nq,b,0\n', encoding='utf-8')
            freeze(args)
            self.assertTrue(args.output.exists())
            self.assertEqual(args.output.with_suffix('.tsv').read_text(), 'q 0 a 1\nq 0 b 0\n')
            with self.assertRaises(FileExistsError):
                freeze(args)


if __name__ == '__main__':
    unittest.main()
