import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    min_val = scores.min()
    max_val = scores.max()
    if max_val - min_val == 0:
        return np.zeros_like(scores, dtype=float)
    return (scores - min_val) / (max_val - min_val)


class HybridRetriever:
    def __init__(self, chunks: List[Dict], embed_model_name: str = "BAAI/bge-small-en-v1.5"):
        self.chunks = chunks
        self.embed_model = SentenceTransformer(embed_model_name, device="cpu")

        tokenized_corpus = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        texts = [c["text"] for c in chunks]
        self.embeddings = self.embed_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _filename_boost(self, query: str) -> np.ndarray:
        query_lower = query.lower()
        boosts = np.zeros(len(self.chunks), dtype=float)

        for i, chunk in enumerate(self.chunks):
            if chunk["doc_type"] != "policy":
                continue
            doc_tokens = [
                t for t in tokenize(chunk["doc"])
                if len(t) > 3 and t not in {"policy", "wording", "pdf"}
            ]
            matches = sum(1 for t in doc_tokens if t in query_lower)
            if matches > 0:
                boosts[i] = min(0.25 * matches, 0.5)

        return boosts

    def retrieve(self, query: str, top_k: int = 8, irdai_k: int = 2) -> List[Dict]:
        bm25_raw = np.array(self.bm25.get_scores(tokenize(query)), dtype=float)
        bm25_norm = normalize_scores(bm25_raw)

        query_vec = self.embed_model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense_raw = np.dot(self.embeddings, query_vec)
        dense_norm = normalize_scores(dense_raw)

        boost = self._filename_boost(query)
        combined = 0.55 * dense_norm + 0.45 * bm25_norm + boost

        policy_indices = [i for i, c in enumerate(self.chunks) if c["doc_type"] == "policy"]
        irdai_indices = [i for i, c in enumerate(self.chunks) if c["doc_type"] == "irdai"]

        policy_indices.sort(key=lambda i: combined[i], reverse=True)
        irdai_indices.sort(key=lambda i: combined[i], reverse=True)

        selected = policy_indices[: max(top_k - irdai_k, 1)] + irdai_indices[:irdai_k]
        selected.sort(key=lambda i: combined[i], reverse=True)

        results = []
        for idx in selected:
            chunk = self.chunks[idx]
            results.append({
                "doc": chunk["doc"],
                "page": chunk["page"],
                "doc_type": chunk["doc_type"],
                "edition": chunk["edition"],
                "uin_fy": chunk["uin_fy"],
                "text": chunk["text"],
                "score": round(float(combined[idx]), 4),
            })

        return results