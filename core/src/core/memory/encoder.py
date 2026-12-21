"""Fast, pluggable latent semantic encoder (Memorilla encode-once write/query encoder).

Provides:
- `HashLatentEncoder`: zero-dependency, sub-millisecond 256-dim L2-normalized float32
  signed random-projection encoder over stemmed word unigrams, bigrams, and character
  trigrams/4-grams. Works 100% offline with ~0 MB RAM overhead on CPU-only laptops.
- `HybridLatentEncoder`: uses Ollama `/api/embed` when an embedding model is configured
  and reachable (e.g. `nomic-embed-text`, `qwen3-embedding`), with automatic graceful
  fallback to `HashLatentEncoder` so offline queries never fail.
"""

from __future__ import annotations

import array
import hashlib
import logging
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.llm.ollama import OllamaClient

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class EncodedVector:
    """L2-normalized latent vector plus encoder provenance."""

    values: tuple[float, ...]
    encoder_id: str
    dim: int


def _normalize(vec: list[float]) -> list[float]:
    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 1e-12:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vec]


def pack_vector(values: list[float] | tuple[float, ...]) -> bytes:
    """Pack a float vector into compact little-endian float32 bytes for SQLite BLOB storage."""
    arr = array.array("f", values)
    return arr.tobytes()


def unpack_vector(blob: bytes) -> array.array[float]:
    """Unpack little-endian float32 bytes back into a float array."""
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def cosine_similarity(
    a: list[float] | tuple[float, ...] | array.array[float],
    b: list[float] | tuple[float, ...] | array.array[float],
) -> float:
    """Dot product of two L2-normalized latent vectors (clamped to [-1, 1])."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, float(dot)))


def _light_stem(token: str) -> str:
    """Fast deterministic suffix reducer so plurals/tenses map to the same latent subspace."""
    if len(token) <= 4:
        return token
    for suffix in ("ingly", "edly", "ation", "ments", "ment", "ness", "able", "ible", "ing", "ies"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    if token.endswith("es") and len(token) >= 5:
        return token[:-2]
    if token.endswith("ed") and len(token) >= 5:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) >= 4:
        return token[:-1]
    return token


class HashLatentEncoder:
    """Deterministic sub-millisecond 256-dim latent semantic encoder (zero external deps)."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim
        self._encoder_id = f"hash-latent-v1-{dim}"

    @property
    def encoder_id(self) -> str:
        return self._encoder_id

    @property
    def dim(self) -> int:
        return self._dim

    def _project_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        # Use 2 independent signed projections per feature to reduce hash collisions
        idx1 = int.from_bytes(digest[0:2], "little") % self._dim
        sign1 = 1.0 if (digest[2] & 1) else -1.0
        idx2 = int.from_bytes(digest[4:6], "little") % self._dim
        sign2 = 1.0 if (digest[6] & 1) else -1.0
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * (weight * 0.7)

    def encode_one(self, text: str) -> EncodedVector:
        vec = [0.0] * self._dim
        raw_words = _WORD_RE.findall(text.lower())
        if not raw_words:
            return EncodedVector(values=tuple(vec), encoder_id=self._encoder_id, dim=self._dim)

        stems: list[str] = []
        counts: dict[str, int] = {}
        for w in raw_words:
            if len(w) <= 1 or w in _STOPWORDS:
                continue
            s = _light_stem(w)
            stems.append(s)
            counts[s] = counts.get(s, 0) + 1

        if not stems:
            stems = raw_words[:32]
            for s in stems:
                counts[s] = counts.get(s, 0) + 1

        # 1. Sublinear TF-weighted unigrams + char 3-4 grams (morphological/fuzzy recall)
        for token, freq in counts.items():
            tf_weight = 1.0 + math.log1p(freq)
            self._project_feature(vec, f"w:{token}", tf_weight * 1.4)
            if len(token) >= 4:
                padded = f"<{token}>"
                for n in (3, 4):
                    step_w = (tf_weight * 0.35) / max(1, len(padded) - n)
                    for i in range(len(padded) - n + 1):
                        self._project_feature(vec, f"c{n}:{padded[i : i + n]}", step_w)

        # 2. Word bigrams for phrase & entity semantics (e.g. "design system", "springs weather")
        for i in range(len(stems) - 1):
            self._project_feature(vec, f"b:{stems[i]}_{stems[i + 1]}", 1.15)

        normed = _normalize(vec)
        return EncodedVector(values=tuple(normed), encoder_id=self._encoder_id, dim=self._dim)

    async def encode(self, texts: list[str]) -> list[EncodedVector]:
        return [self.encode_one(t) for t in texts]


class HybridLatentEncoder:
    """Uses Ollama `/api/embed` when configured and healthy; falls back to HashLatentEncoder."""

    def __init__(
        self,
        *,
        ollama: OllamaClient | None = None,
        embedding_model: str | None = None,
        fallback_dim: int = 256,
    ) -> None:
        self._ollama = ollama
        self._embedding_model = embedding_model.strip() if embedding_model else None
        self._fallback = HashLatentEncoder(dim=fallback_dim)
        self._ollama_failed = False
        self.encode_calls: int = 0
        self.texts_encoded: int = 0

    @property
    def active_encoder_id(self) -> str:
        if self._ollama is not None and self._embedding_model and not self._ollama_failed:
            return f"ollama:{self._embedding_model}"
        return self._fallback.encoder_id

    async def encode(self, texts: list[str]) -> list[EncodedVector]:
        if not texts:
            return []
        self.encode_calls += 1
        self.texts_encoded += len(texts)

        if self._ollama is not None and self._embedding_model and not self._ollama_failed:
            try:
                raw_vecs = await self._ollama.embed(self._embedding_model, texts)
                if len(raw_vecs) == len(texts) and raw_vecs[0]:
                    enc_id = f"ollama:{self._embedding_model}"
                    results: list[EncodedVector] = []
                    for raw in raw_vecs:
                        normed = _normalize(raw)
                        results.append(
                            EncodedVector(
                                values=tuple(normed),
                                encoder_id=enc_id,
                                dim=len(normed),
                            )
                        )
                    return results
            except Exception as exc:
                logger.warning(
                    "Ollama embedding model=%s unavailable (%s); falling back to %s",
                    self._embedding_model,
                    type(exc).__name__,
                    self._fallback.encoder_id,
                )
                self._ollama_failed = True

        return await self._fallback.encode(texts)

    async def encode_for_space(self, text: str, encoder_id: str) -> EncodedVector:
        """Encode a query specifically into the target vector space if compatible."""
        if encoder_id == self._fallback.encoder_id:
            return self._fallback.encode_one(text)
        vecs = await self.encode([text])
        return vecs[0]
