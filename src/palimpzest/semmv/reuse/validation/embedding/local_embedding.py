"""In-process sentence-transformers embeddings for the embedding filter."""

from __future__ import annotations

import threading
from typing import Any


class LocalSentenceEmbedding:
    """Embedding function ``fn(model=..., input=text) -> {"data": [{"embedding": [...]}]}`` on a local model.

    The model is loaded on the first call; the ``model`` argument of a call is ignored.
    """

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        if not isinstance(model_name_or_path, str) or not model_name_or_path.strip():
            raise ValueError("model_name_or_path must be a non-empty string.")
        self.model_name_or_path = model_name_or_path
        self.device = device
        self._model: Any | None = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        """Load the model once (thread-safe) and return it."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:  # pragma: no cover
                        raise RuntimeError("sentence-transformers is required for local embeddings.") from exc
                    self._model = SentenceTransformer(self.model_name_or_path, device=self.device)
        return self._model

    def __call__(self, model: str | None = None, input: str | list[str] = "", **_: Any) -> dict[str, Any]:
        texts = [input] if isinstance(input, str) else list(input)
        vectors = self.load().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return {"data": [{"embedding": [float(x) for x in vector]} for vector in vectors]}
