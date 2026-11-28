"""Binary qrels metrics. Unjudged documents are nonrelevant, as reported explicitly."""
import math
from statistics import mean


def unique(items):
    return list(dict.fromkeys(items))


def query_metrics(ranking, judgments, ks):
    ranking = unique(ranking)
    relevant = {doc for doc, grade in judgments.items() if grade > 0}
    if not relevant:
        return {f'{name}@{k}': None for k in ks for name in ('Recall', 'Precision', 'HitRate', 'MRR', 'nDCG')}
    result = {}
    for k in ks:
        hits = [int(doc in relevant) for doc in ranking[:k]]
        result[f'Recall@{k}'] = sum(hits) / len(relevant)
        result[f'Precision@{k}'] = sum(hits) / k
        result[f'HitRate@{k}'] = float(any(hits))
        result[f'MRR@{k}'] = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0)
        dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        result[f'nDCG@{k}'] = dcg / ideal
    return result


def macro_average(rows):
    keys = sorted({key for row in rows for key in row})
    return {key: mean(values) if (values := [row[key] for row in rows if row.get(key) is not None]) else None for key in keys}


def percentile(values, percent):
    """Linear interpolation, equivalent to NumPy's default percentile method."""
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)
