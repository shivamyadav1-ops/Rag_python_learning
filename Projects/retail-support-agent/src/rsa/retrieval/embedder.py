"""Embeddings.

Default backend is `fastembed`: ONNX on CPU, no torch, model weights cached on
first use. That keeps the retrieval evaluation reproducible on any machine and
free to re-run, which matters more here than the last point of accuracy — the
comparison between retrieval approaches is the deliverable, and it is only
meaningful if a reviewer can reproduce it.

`ApiEmbedder` is the swap-in for a hosted embedding endpoint; the interface is
the same so nothing downstream changes.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from rsa.config import get_settings


class Embedder(Protocol):
    dim: int
    name: str

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


def _l2_normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed."""

    def __init__(self, model_name: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.name = model_name or get_settings().embed_model
        self._model = TextEmbedding(model_name=self.name)
        probe = np.array(list(self._model.embed(["dimension probe"])))
        self.dim = int(probe.shape[1])

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # BGE models are trained with an instruction prefix on the query side only.
        if is_query and "bge" in self.name.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}"
                     for t in texts]
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        return _l2_normalise(vectors)


class HashingEmbedder:
    """Deterministic, dependency-free fallback.

    Not competitive with a trained model — it exists so the pipeline still runs
    (and the tests still pass) on a machine that cannot download model weights.
    Any evaluation run on this backend is labelled as such in the results.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        import re

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                out[i, hash(tok) % self.dim] += 1.0
                if len(tok) > 4:  # a crude stem, so plurals collide usefully
                    out[i, hash(tok[:4]) % self.dim] += 0.5
        return _l2_normalise(out)


class ApiEmbedder:
    """Hosted embeddings through any OpenAI-compatible `/embeddings` endpoint."""

    def __init__(self, model: str, dim: int) -> None:
        from openai import OpenAI

        s = get_settings()
        self.name = model
        self.dim = dim
        self._client = OpenAI(base_url=s.llm_base_url, api_key=s.llm_api_key)

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self._client.embeddings.create(model=self.name, input=list(texts))
        return _l2_normalise(
            np.array([d.embedding for d in resp.data], dtype=np.float32))


_cache: dict[str, Embedder] = {}


def get_embedder(model_name: str | None = None) -> Embedder:
    """Build the configured embedder, falling back if weights cannot be loaded."""
    s = get_settings()
    key = model_name or s.embed_model
    if key in _cache:
        return _cache[key]
    try:
        emb: Embedder = FastEmbedEmbedder(key)
    except Exception as exc:  # no network, no onnxruntime, unknown model
        import warnings

        warnings.warn(
            f"falling back to HashingEmbedder: {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        emb = HashingEmbedder()
    _cache[key] = emb
    return emb
