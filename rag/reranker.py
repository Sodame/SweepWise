import os
import threading
from pathlib import Path
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[1]


def reranker_enabled():
    """RERANKER_ENABLED=false turns reranking off on purpose (e.g. a small server without the model).

    Then retrieval returns the fused hybrid ranking without a warning; an enabled reranker that
    fails still falls back with a warning.
    """
    return os.getenv('RERANKER_ENABLED', 'true').strip().lower() not in {'false', '0', 'no', 'off'}


def resolve_model_path():
    """Return the configured local reranker directory, or None when unset.

    Weights are not shipped with the repository; relative paths resolve from the repo root.
    """
    value = os.getenv('RERANKER_MODEL_PATH', '').strip()
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


class BGEReranker:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def rerank(self, query, documents, top_k=3):
        if not documents:
            return []
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                path = resolve_model_path()
                if path is None or not (path / 'config.json').is_file():
                    raise RuntimeError('RERANKER_MODEL_PATH must point to a local bge-reranker-v2-m3 directory containing config.json')
                self._model = CrossEncoder(str(path), max_length=512, device=os.getenv('RERANKER_DEVICE', 'cpu'), local_files_only=True)
            scores = self._model.predict([(query, doc.page_content) for doc in documents], batch_size=8, show_progress_bar=False)
        ranked = sorted(zip(documents, scores), key=lambda pair: float(pair[1]), reverse=True)
        return [Document(page_content=doc.page_content, metadata={**doc.metadata, 'rerank_score': float(score)}) for doc, score in ranked[:top_k]]


reranker = BGEReranker()
