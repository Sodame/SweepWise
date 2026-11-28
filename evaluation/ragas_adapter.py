"""Ragas 0.4.3 ID recall bridge. No model, embedding, or index initialization."""
import importlib.metadata
import math
import os

PINNED_RAGAS_VERSION = '0.4.3'


class RagasRecall:
    def __init__(self):
        # Set before importing ragas: even offline scoring must not emit analytics.
        os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
        try:
            self.version = importlib.metadata.version('ragas')
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError('Install requirements-eval.lock.txt in the evaluation environment') from exc
        if self.version != PINNED_RAGAS_VERSION:
            raise RuntimeError(f'Expected ragas {PINNED_RAGAS_VERSION}; found {self.version}')
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import IDBasedContextRecall
        self.sample_type = SingleTurnSample
        self.metric = IDBasedContextRecall()

    async def recall(self, ranking, relevant_ids, k):
        if type(k) is not int or k < 1:
            raise ValueError('K must be a positive integer')
        relevant_ids = sorted(set(relevant_ids))
        if not relevant_ids:
            return None  # Undefined for unanswerable cases; never a perfect score.
        retrieved = list(dict.fromkeys(ranking))[:k]
        sample = self.sample_type(retrieved_context_ids=retrieved, reference_context_ids=relevant_ids)
        value = float(await self.metric.single_turn_ascore(sample))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError('Ragas returned an invalid recall score')
        return value
