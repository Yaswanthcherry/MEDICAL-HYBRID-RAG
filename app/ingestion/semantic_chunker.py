"""
Semantic Chunker for Medical Hybrid RAG.

Detects topic and semantic shifts using the existing SentenceTransformer embedding
model while keeping clinical tables, lab panels, and numerical values together with
their units and reference intervals as atomic units.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .document_processor import DocumentProcessor, SUPPORTED_EXTENSIONS, extract_clinical_metadata

_LAB_OR_UNIT_PATTERN = re.compile(
    r"(\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|ng/L|U/L|g/dL|mL/min|mmHg|beats/min|breaths/min|kg/m²|%|°C|mg|mcg|hours?)\b|"
    r"\[Flag:|Reference:|Lab target:|\|\s*---\s*\|)",
    flags=re.IGNORECASE,
)


class SemanticChunker:
    """Embedding-driven semantic boundary splitter with clinical table & lab atomicity."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
        model_name: str = "all-MiniLM-L6-v2",
        min_chunk_size: int = 260,
        max_chunk_size: int = 1150,
        max_atomic_block_size: int = 2000,
        similarity_percentile: float = 25.0,
    ):
        self._embed_fn = embed_fn
        self.model_name = model_name
        self._model = None
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.max_atomic_block_size = max_atomic_block_size
        self.similarity_percentile = similarity_percentile
        self._loader = DocumentProcessor()

    def _embed(self, texts: List[str]) -> np.ndarray:
        if self._embed_fn is not None:
            return np.asarray(self._embed_fn(texts), dtype="float32")
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    @staticmethod
    def _cosine_similarities(vectors: np.ndarray) -> List[float]:
        if len(vectors) < 2:
            return []
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-9, norms)
        unit = vectors / norms
        sims = np.sum(unit[:-1] * unit[1:], axis=1)
        return [float(s) for s in sims]

    def _extract_atomic_units(self, text: str) -> List[Dict[str, Any]]:
        """Group lines into atomic clinical units so tables, lab panels, and
        headed sections stay intact and numerical values remain attached to labels/units.
        """
        lines = text.splitlines(keepends=True)
        units: List[Dict[str, Any]] = []

        buf: List[str] = []
        buf_start = 0
        cursor = 0
        in_table = False
        in_lab_list = False

        def flush_buf(is_atomic: bool = False):
            nonlocal buf
            joined = "".join(buf).strip()
            if joined:
                units.append(
                    {
                        "text": joined,
                        "char_start": buf_start,
                        "is_atomic": is_atomic,
                    }
                )
            buf = []

        for line in lines:
            stripped = line.strip()
            is_table_line = stripped.startswith("|") and "|" in stripped[1:]
            is_heading = bool(re.match(r"^#{1,4}\s+", stripped))
            is_hr = stripped in ("---", "***", "___")
            is_lab_bullet = bool(
                stripped.startswith("-")
                and _LAB_OR_UNIT_PATTERN.search(stripped)
            )

            # 1. Markdown tables must remain 100% atomic
            if is_table_line:
                if not in_table:
                    flush_buf(is_atomic=in_lab_list)
                    in_lab_list = False
                    in_table = True
                    buf_start = cursor
                buf.append(line)
                cursor += len(line)
                continue
            elif in_table:
                flush_buf(is_atomic=True)
                in_table = False

            # 2. Horizontal rules or top-level record headings force a clean boundary
            if is_hr or re.match(r"^#{1,2}\s+", stripped):
                flush_buf(is_atomic=in_lab_list)
                in_lab_list = False
                buf_start = cursor
                if not is_hr:
                    buf.append(line)
                cursor += len(line)
                continue

            # 3. Subheadings (### ...) attach forward to the next block
            if is_heading:
                flush_buf(is_atomic=in_lab_list)
                in_lab_list = False
                buf_start = cursor
                buf.append(line)
                cursor += len(line)
                continue

            # 4. Contiguous lab/vital bullet blocks remain grouped together
            if is_lab_bullet:
                if not in_lab_list and buf:
                    # Keep short heading attached if buffer is only a heading
                    only_heading = all(
                        re.match(r"^#{1,4}\s+", ln.strip()) or not ln.strip()
                        for ln in buf
                    )
                    if not only_heading:
                        flush_buf(is_atomic=False)
                        buf_start = cursor
                in_lab_list = True
                if not buf:
                    buf_start = cursor
                buf.append(line)
                cursor += len(line)
                continue

            # 5. Blank line separates paragraphs unless inside a single heading intro
            if not stripped:
                if buf:
                    only_heading = all(
                        re.match(r"^#{1,4}\s+", ln.strip()) or not ln.strip()
                        for ln in buf
                    )
                    if not only_heading:
                        flush_buf(is_atomic=in_lab_list)
                        in_lab_list = False
                cursor += len(line)
                continue

            # Regular prose line
            if in_lab_list:
                flush_buf(is_atomic=True)
                in_lab_list = False
                buf_start = cursor
            elif not buf:
                buf_start = cursor
            buf.append(line)
            cursor += len(line)

        flush_buf(is_atomic=in_table or in_lab_list)

        # Further split long non-atomic prose paragraphs into sentences so embedding
        # shift detection can locate fine-grained semantic boundaries.
        final_units: List[Dict[str, Any]] = []
        for u in units:
            u_text = u["text"]
            if u["is_atomic"] or len(u_text) <= 450:
                final_units.append(u)
            else:
                sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", u_text)
                offset = u["char_start"]
                for sent in sentences:
                    s = sent.strip()
                    if s:
                        final_units.append({"text": s, "char_start": offset, "is_atomic": False})
                    offset += len(sent) + 1

        return final_units

    def chunk_text(self, text: str, source: str = "") -> List[Dict[str, Any]]:
        """Split *text* along embedding-detected semantic boundaries while preserving tables."""
        units = self._extract_atomic_units(text)
        if not units:
            return []

        unit_texts = [u["text"] for u in units]
        vectors = self._embed(unit_texts)
        sims = self._cosine_similarities(vectors)

        if sims:
            threshold = float(np.percentile(sims, self.similarity_percentile))
        else:
            threshold = 0.0

        fname = os.path.basename(source) or "doc"
        chunks: List[Dict[str, Any]] = []

        current_parts: List[str] = [units[0]["text"]]
        current_start: int = units[0]["char_start"]
        current_len: int = len(units[0]["text"])
        boundary_reason = "start"

        for i in range(1, len(units)):
            next_unit = units[i]
            next_text = next_unit["text"]
            sim = sims[i - 1] if (i - 1) < len(sims) else 1.0

            is_record_boundary = bool(re.match(r"^#{1,2}\s+PATIENT RECORD", next_text))
            is_semantic_drop = sim < threshold and current_len >= self.min_chunk_size
            size_limit = (
                self.max_atomic_block_size
                if next_unit["is_atomic"] and current_len == 0
                else self.max_chunk_size
            )
            would_exceed = (current_len + len(next_text) + 2) > size_limit and current_len >= self.min_chunk_size

            if is_record_boundary or is_semantic_drop or would_exceed:
                joined = "\n\n".join(current_parts).strip()
                if joined:
                    meta = extract_clinical_metadata(
                        joined, source=source, prior_context=text[:current_start]
                    )
                    chunks.append(
                        {
                            "chunk_id": f"{fname}::semantic::{len(chunks)}",
                            "text": joined,
                            "original_text": joined,
                            "source": source,
                            "char_start": current_start,
                            "chunking_strategy": "semantic",
                            "semantic_boundary_reason": boundary_reason,
                            **meta,
                        }
                    )
                current_parts = [next_text]
                current_start = next_unit["char_start"]
                current_len = len(next_text)
                if is_record_boundary:
                    boundary_reason = "record_header"
                elif is_semantic_drop:
                    boundary_reason = f"semantic_shift (sim={sim:.2f} < {threshold:.2f})"
                else:
                    boundary_reason = "max_size"
            else:
                current_parts.append(next_text)
                current_len += len(next_text) + 2

        if current_parts:
            joined = "\n\n".join(current_parts).strip()
            if joined:
                meta = extract_clinical_metadata(
                    joined, source=source, prior_context=text[:current_start]
                )
                chunks.append(
                    {
                        "chunk_id": f"{fname}::semantic::{len(chunks)}",
                        "text": joined,
                        "original_text": joined,
                        "source": source,
                        "char_start": current_start,
                        "chunking_strategy": "semantic",
                        "semantic_boundary_reason": boundary_reason,
                        **meta,
                    }
                )

        return chunks

    def process_file(self, filepath: str) -> List[Dict[str, Any]]:
        raw = self._loader.load_file(filepath)
        return self.chunk_text(raw, source=filepath)

    def process_directory(self, directory: str) -> List[Dict[str, Any]]:
        all_chunks: List[Dict[str, Any]] = []
        for root, _, filenames in os.walk(directory):
            for fname in sorted(filenames):
                if os.path.splitext(fname)[-1].lower() in SUPPORTED_EXTENSIONS:
                    all_chunks.extend(self.process_file(os.path.join(root, fname)))
        return all_chunks
