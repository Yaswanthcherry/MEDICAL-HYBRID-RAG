"""
HyDE (Hypothetical Document Embeddings) Retriever for Medical Hybrid RAG.

Generates a short hypothetical clinical passage answering the query, embeds it
with the existing SentenceTransformer model in FAISSVectorStore, and retrieves
real matching document chunks. The hypothetical passage is NEVER passed into
the final answer-generation prompt—only actual retrieved document chunks are used.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .dense_retriever import DenseRetriever
from .hybrid_retriever import HybridRetriever
from .query_rewriter import _strip_reasoning_tags


class HyDERetriever:
    """Hypothetical Document Embeddings (HyDE) retriever."""

    HYDE_PROMPT = (
        "You are a clinical documentation assistant.\n"
        "Write a concise, factual-sounding hypothetical clinical note or medical guideline "
        "excerpt (3-4 sentences) that uses standard medical terminology to address the "
        "following question. This text will ONLY be used for semantic embedding search, "
        "not shown to the user.\n\n"
        "Question: {query}\n"
        "Hypothetical Clinical Excerpt:"
    )

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        llm=None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        rrf_k: int = 60,
    ):
        self.dense = dense_retriever
        self.llm = llm
        self.hybrid_retriever = hybrid_retriever
        self.rrf_k = rrf_k
        self.last_hypothetical_passage: str = ""

    def generate_hypothetical_passage(self, query: str) -> str:
        """Generate a short hypothetical clinical passage for *query*."""
        if not query or self.llm is None:
            self.last_hypothetical_passage = ""
            return ""
        try:
            raw = self.llm.generate(self.HYDE_PROMPT.format(query=query))
            passage = _strip_reasoning_tags(raw).strip()
            self.last_hypothetical_passage = passage
            return passage
        except Exception:
            self.last_hypothetical_passage = ""
            return ""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        combine_with_bm25: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve real document chunks using HyDE embedding similarity."""
        docs, _ = self.retrieve_with_details(
            query=query,
            top_k=top_k,
            combine_with_bm25=combine_with_bm25,
        )
        return docs

    def retrieve_with_details(
        self,
        query: str,
        top_k: int = 5,
        combine_with_bm25: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Return (real_retrieved_chunks, metadata) without ever including
        the hypothetical passage in the returned chunks.
        """
        if self.dense is None or self.dense.vector_store is None:
            return [], {"hypothetical_passage": ""}

        passage = self.generate_hypothetical_passage(query)
        text_to_embed = passage if passage else query

        vector_store = self.dense.vector_store
        query_vec = vector_store._embed([text_to_embed])

        fetch_k = top_k * 2 if combine_with_bm25 else top_k
        hyde_dense_docs = self.dense.retrieve_by_vector(query_vec, top_k=fetch_k)

        if not combine_with_bm25 or self.hybrid_retriever is None:
            results = []
            for rank, doc in enumerate(hyde_dense_docs[:top_k], 1):
                item = dict(doc)
                item["dense_rank"] = rank
                item["hyde_used"] = True
                results.append(item)
            return results, {"hypothetical_passage": passage}

        # Fuse HyDE dense results with BM25 lexical results on the query via RRF
        bm25_docs = (
            self.hybrid_retriever.bm25.retrieve(query, top_k=fetch_k)
            if self.hybrid_retriever.bm25
            else []
        )

        if not bm25_docs:
            results = [
                {**doc, "rrf_score": None, "rrf_rank": r + 1, "dense_rank": r + 1, "bm25_rank": None, "hyde_used": True}
                for r, doc in enumerate(hyde_dense_docs[:top_k])
            ]
            return results, {"hypothetical_passage": passage}

        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}

        for rank, doc in enumerate(hyde_dense_docs):
            key = doc.get("source", "") + "::" + doc.get("text", "")[:80]
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            doc_map[key] = doc
            dense_ranks[key] = rank + 1

        for rank, doc in enumerate(bm25_docs):
            key = doc.get("source", "") + "::" + doc.get("text", "")[:80]
            scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            doc_map[key] = doc
            bm25_ranks[key] = rank + 1

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for idx, (k, sc) in enumerate(ranked[:top_k], 1):
            item = dict(doc_map[k])
            item["rrf_score"] = round(sc, 5)
            item["rrf_rank"] = idx
            item["dense_rank"] = dense_ranks.get(k)
            item["bm25_rank"] = bm25_ranks.get(k)
            item["hyde_used"] = True
            results.append(item)

        return results, {"hypothetical_passage": passage}
