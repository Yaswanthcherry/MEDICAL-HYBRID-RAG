"""
Parent-Child Chunker for Medical Hybrid RAG.

Splits documents into:
  - Large Parent chunks (~1600 chars / ~400-1000 tokens) preserving full clinical context.
  - Small Child chunks (~350 chars with 60-char overlap) for high-precision dense & BM25 indexing.

Only Child chunks are embedded and indexed. During retrieval, matched Child chunks
are mapped back to deduplicated Parent chunks while preserving the best matching
child score so the LLM receives complete surrounding context.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .document_processor import DocumentProcessor, SUPPORTED_EXTENSIONS, extract_clinical_metadata


class ParentChildChunker:
    """Hierarchical parent-child document chunker and retriever-mapper."""

    def __init__(
        self,
        parent_chunk_size: int = 1600,
        parent_overlap: int = 160,
        child_chunk_size: int = 350,
        child_overlap: int = 60,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.parent_overlap = parent_overlap
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap
        self._loader = DocumentProcessor()

    def _split_into_spans(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
    ) -> List[Tuple[int, str]]:
        """Split *text* into overlapping (char_start, snippet) spans respecting line boundaries when possible."""
        if not text.strip():
            return []

        spans: List[Tuple[int, str]] = []
        n = len(text)
        start = 0
        step_min = max(50, chunk_size - overlap)

        while start < n:
            raw_end = min(start + chunk_size, n)
            end = raw_end
            # Snap to nearest newline or sentence boundary if not at EOF
            if raw_end < n:
                window_start = start + int(chunk_size * 0.65)
                nl_pos = text.rfind("\n", window_start, raw_end)
                if nl_pos != -1:
                    end = nl_pos + 1
                else:
                    sp_pos = text.rfind(" ", window_start, raw_end)
                    if sp_pos != -1:
                        end = sp_pos + 1

            snippet = text[start:end].strip()
            if snippet:
                spans.append((start, snippet))

            if end >= n:
                break

            next_start = max(start + step_min, end - overlap)
            if next_start <= start:
                next_start = start + step_min
            start = next_start

        return spans

    def chunk_text(
        self, text: str, source: str = ""
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Split *text* into parent chunks and child chunks.

        Returns:
            (child_chunks, parent_store_dict)
        """
        fname = os.path.basename(source) or "doc"
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", fname)

        parent_spans = self._split_into_spans(
            text, self.parent_chunk_size, self.parent_overlap
        )

        child_chunks: List[Dict[str, Any]] = []
        parent_store: Dict[str, Dict[str, Any]] = {}

        for p_idx, (p_start, p_text) in enumerate(parent_spans):
            parent_id = f"{safe_slug}::parent::{p_idx:04d}"
            p_meta = extract_clinical_metadata(
                p_text, source=source, prior_context=text[:p_start]
            )

            parent_record: Dict[str, Any] = {
                "parent_id": parent_id,
                "chunk_id": parent_id,
                "text": p_text,
                "original_text": p_text,
                "source": source,
                "char_start": p_start,
                "chunking_strategy": "parent_child",
                **p_meta,
            }
            parent_store[parent_id] = parent_record

            child_spans = self._split_into_spans(
                p_text, self.child_chunk_size, self.child_overlap
            )
            for c_idx, (c_rel_start, c_text) in enumerate(child_spans):
                child_id = f"{parent_id}::child::{c_idx:03d}"
                c_meta = extract_clinical_metadata(
                    c_text,
                    source=source,
                    prior_context=text[: p_start + c_rel_start],
                )
                # Inherit parent metadata when child slice lacks explicit heading/ID
                merged_meta = {
                    "patient_id": c_meta["patient_id"] or p_meta["patient_id"],
                    "document_id": c_meta["document_id"] or p_meta["document_id"],
                    "page_number": c_meta["page_number"] or p_meta["page_number"],
                    "section": c_meta["section"] or p_meta["section"],
                }
                child_chunks.append(
                    {
                        "child_id": child_id,
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "text": c_text,
                        "original_text": c_text,
                        "source": source,
                        "char_start": p_start + c_rel_start,
                        "chunking_strategy": "parent_child",
                        **merged_meta,
                    }
                )

        return child_chunks, parent_store

    def process_file(
        self, filepath: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Load and chunk a single file into (children, parent_store)."""
        raw = self._loader.load_file(filepath)
        return self.chunk_text(raw, source=filepath)

    def process_directory(
        self, directory: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Recursively process all supported files in *directory*."""
        all_children: List[Dict[str, Any]] = []
        all_parents: Dict[str, Dict[str, Any]] = {}
        for root, _, filenames in os.walk(directory):
            for fname in sorted(filenames):
                if os.path.splitext(fname)[-1].lower() in SUPPORTED_EXTENSIONS:
                    children, parents = self.process_file(os.path.join(root, fname))
                    all_children.extend(children)
                    all_parents.update(parents)
        return all_children, all_parents

    _SCORE_FIELDS = (
        "rrf_score",
        "rrf_norm_score",
        "rrf_rank",
        "weighted_score",
        "weighted_rank",
        "dense_score",
        "l2_distance",
        "dense_rank",
        "bm25_score",
        "bm25_norm_score",
        "bm25_rank",
        "rerank_score",
        "rerank_prob",
        "rerank_rank",
        "relevance_score",
        "relevance_scale",
    )

    @staticmethod
    def _rank_key(doc: Dict[str, Any]) -> Tuple[int, float]:
        """Higher key means stronger match when deduplicating multiple children of one parent."""
        if doc.get("rerank_score") is not None:
            return (2, float(doc["rerank_score"]))
        if doc.get("rrf_score") is not None:
            return (1, float(doc["rrf_score"]))
        return (0, 0.0)

    @classmethod
    def map_children_to_parents(
        cls,
        child_docs: List[Dict[str, Any]],
        parent_store: Dict[str, Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Map matched child chunks back to deduplicated parent chunks.

        Preserves the highest matching child score/ranks on each parent chunk.
        """
        if not child_docs or not parent_store:
            return child_docs[:top_k] if top_k else child_docs

        ordered_parents: List[str] = []
        parent_map: Dict[str, Dict[str, Any]] = {}

        for child in child_docs:
            pid = child.get("parent_id")
            if not pid or pid not in parent_store:
                fallback_id = child.get("chunk_id") or child.get("text", "")[:80]
                if fallback_id not in parent_map:
                    ordered_parents.append(fallback_id)
                    parent_map[fallback_id] = dict(child)
                continue

            if pid not in parent_map:
                parent_obj = dict(parent_store[pid])
                # Copy retrieval scoring metadata from best matching child
                for field in cls._SCORE_FIELDS:
                    if field in child:
                        parent_obj[field] = child[field]
                parent_obj["matched_child_ids"] = [child.get("child_id", "")]
                parent_obj["matched_child_preview"] = child.get("text", "")[:160]
                parent_obj["_best_key"] = cls._rank_key(child)
                ordered_parents.append(pid)
                parent_map[pid] = parent_obj
            else:
                existing = parent_map[pid]
                cid = child.get("child_id", "")
                if cid and cid not in existing["matched_child_ids"]:
                    existing["matched_child_ids"].append(cid)
                new_key = cls._rank_key(child)
                if new_key > existing.get("_best_key", (0, 0.0)):
                    existing["_best_key"] = new_key
                    existing["matched_child_preview"] = child.get("text", "")[:160]
                    for field in cls._SCORE_FIELDS:
                        if field in child:
                            existing[field] = child[field]

        results = []
        for pid in ordered_parents:
            item = parent_map[pid]
            item.pop("_best_key", None)
            results.append(item)

        if top_k is not None:
            results = results[:top_k]
        return results
