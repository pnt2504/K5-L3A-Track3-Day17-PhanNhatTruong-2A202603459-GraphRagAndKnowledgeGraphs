"""Part 2b — Retrieval: BM25 (always) + embeddings (optional) fused with RRF.

BM25 needs no API key and is strong on this corpus because questions name exact API
symbols (`GraphNexus.webGLSupport`, `selfLinks`). Embeddings help with paraphrases
("force canvas rendering"). Set EMBED_MODEL in .env to enable them; hybrid ranking then
uses Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

from . import config

STOP = set("""a an and are as at be by can do does for from how i if in into is it its of on or
that the their then there these this to was what when where which who why will with you your
my me we our not no yes""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Dotted API names also yield their parts and a camelCase split:
    'GraphNexus.webGLSupport()' -> ['graphnexus.webglsupport', 'graphnexus', 'webglsupport',
    'graph', 'nexus', 'web', 'gl', 'support']."""
    out = []
    for raw in re.findall(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", text):
        low = raw.lower()
        if low in STOP:
            continue
        out.append(low)
        parts = raw.split(".")
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
        for p in parts:
            camel = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
            if len(camel) > 1:
                out.extend(c.lower() for c in camel)
    return out


class BM25:
    """Okapi BM25 over pre-tokenized documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        # BM25+ style idf that never goes negative
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}


    def scores(self, query: list[str]) -> list[float]:
        """BM25 score of every document for the query tokens."""
        scores = []

        # Tránh chia cho 0 nếu corpus không có nội dung
        avgdl = self.avgdl if self.avgdl > 0 else 1.0

        for doc_idx, tf in enumerate(self.tf):
            score = 0.0
            doc_len = self.len[doc_idx]

            # Thành phần chuẩn hóa độ dài tài liệu
            norm = self.k1 * (
                1 - self.b + self.b * doc_len / avgdl
            )

            # Tính điểm cho từng từ khóa trong query
            for term in query:

                # IDF của từ khóa
                idf = self.idf.get(term, 0.0)

                # TF của từ khóa trong tài liệu
                freq = tf.get(term, 0)

                # Không có từ khóa thì bỏ qua
                if freq == 0 or idf == 0:
                    continue

                # Công thức BM25
                denominator = freq + norm

                score += (
                    idf
                    * freq
                    * (self.k1 + 1)
                    / denominator
                )

            scores.append(score)

        return scores


    def top(self, query: list[str], k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        ranked = sorted(range(len(s)), key=lambda i: -s[i])
        return [(i, s[i]) for i in ranked[:k] if s[i] > 0]



def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion of several ranked id lists."""

    scores = Counter()

    # Duyệt qua từng danh sách ranking
    for ranking in rankings:

        # Tránh tính trùng một document trong cùng ranking
        seen = set()

        # Rank bắt đầu từ 1
        for rank, doc_id in enumerate(ranking, start=1):

            if doc_id in seen:
                continue

            seen.add(doc_id)

            # Công thức Reciprocal Rank Fusion
            scores[doc_id] += 1.0 / (k + rank)

    # Sắp xếp theo điểm giảm dần
    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )



# ------------------------------------------------------------------ embeddings (optional)
def _embed(texts: list[str]):
    """OpenAI-compatible embeddings with an on-disk cache. Returns an (n, d) numpy array."""
    import numpy as np
    from openai import OpenAI

    key = hashlib.md5(json.dumps([config.EMBED_MODEL, texts]).encode()).hexdigest()[:16]
    path = config.CACHE_DIR / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    client = OpenAI(base_url=os.getenv("EMBED_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None,
                    api_key=os.getenv("EMBED_API_KEY") or os.getenv("OPENAI_API_KEY"))
    vecs = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=config.EMBED_MODEL, input=[t[:8000] for t in texts[i:i + 64]])
        vecs.extend(d.embedding for d in resp.data)
    arr = np.array(vecs, dtype="float32")
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    np.save(path, arr)
    return arr


class Retriever:
    """Search a list of chunk dicts (anything with a "text" field)."""

    def __init__(self, chunks: list[dict], use_embeddings: bool | None = None):
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c["text"]) for c in chunks])
        use = bool(config.EMBED_MODEL) if use_embeddings is None else use_embeddings
        self.vectors = _embed([c["text"] for c in chunks]) if use else None

    def search(self, query: str, k: int = 5) -> list[dict]:
        bm = [i for i, _ in self.bm25.top(tokenize(query), k * 4)]
        if self.vectors is not None:
            q = _embed([query])[0]
            dense = list((self.vectors @ q).argsort()[::-1][: k * 4])
            ranked = [i for i, _ in rrf([bm, [int(i) for i in dense]])]
        else:
            ranked = bm
        return [{**self.chunks[i], "rank": r + 1} for r, i in enumerate(ranked[:k])]


@lru_cache(maxsize=4)
def get_retriever(
    strategy: str = "heading", *, use_embeddings: bool | None = None
) -> Retriever:
    from .chunking import build_chunks
    return Retriever(build_chunks(strategy), use_embeddings=use_embeddings)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "How do I check WebGL support?"
    for strategy in ("fixed", "heading"):
        print(f"\n== {strategy}: {q}")
        for hit in get_retriever(strategy).search(q, 5):
            print(f"  {hit['rank']}. {hit['id']:55s} {hit['breadcrumb'][:60]}")
