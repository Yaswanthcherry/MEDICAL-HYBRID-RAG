"""
Concurrent Batch Document Processor for Medical Hybrid RAG (Day 7).

Processes multiple PDF, MD, TXT, and DOCX files concurrently via ThreadPoolExecutor,
applies the selected chunking strategy, embeds chunks in configurable batches
(default batch_size=32), skips corrupted files gracefully, and reports
throughput metrics (docs/sec, chunks/sec, parse_ms, embed_index_ms).
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from .document_processor import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class BatchDocumentProcessor:
    """High-throughput batch ingestion orchestrator."""

    def __init__(
        self,
        batch_size: int = 32,
        max_workers: int = 4,
    ):
        self.batch_size = max(1, int(batch_size))
        self.max_workers = max(1, int(max_workers))

    @staticmethod
    def collect_files(paths: List[str]) -> List[str]:
        """Expand directories and filter supported extensions."""
        collected: List[str] = []
        for p in paths:
            if not os.path.exists(p):
                continue
            if os.path.isdir(p):
                for root, _, filenames in os.walk(p):
                    for fn in sorted(filenames):
                        if os.path.splitext(fn)[-1].lower() in SUPPORTED_EXTENSIONS:
                            collected.append(os.path.join(root, fn))
            elif os.path.splitext(p)[-1].lower() in SUPPORTED_EXTENSIONS:
                collected.append(p)
        return collected

    def _chunk_single_file(
        self,
        pipeline,
        filepath: str,
        strategy: str,
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[str]]:
        try:
            chunks, parents = pipeline.chunk_path(filepath, chunking_strategy=strategy)
            return filepath, chunks, parents, None
        except Exception as e:
            return filepath, [], {}, str(e)

    def ingest_paths(
        self,
        pipeline,
        paths: List[str],
        chunking_strategy: Optional[str] = None,
        reset_index: bool = False,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Concurrently parse/chunk *paths* and batch-embed into *pipeline*."""
        t_total0 = time.perf_counter()
        strategy = (chunking_strategy or pipeline.chunking_strategy).lower()
        files = self.collect_files(paths)

        if not files:
            return {
                "chunking_strategy": strategy,
                "files_requested": len(paths),
                "files_processed": 0,
                "files_failed": [{"path": p, "error": "No supported files found"} for p in paths],
                "total_chunks": 0,
                "parent_chunks": 0,
                "parse_ms": 0.0,
                "embed_index_ms": 0.0,
                "total_ms": 0.0,
                "docs_per_sec": 0.0,
                "chunks_per_sec": 0.0,
            }

        t_parse0 = time.perf_counter()
        all_chunks: List[Dict[str, Any]] = []
        all_parents: Dict[str, Dict[str, Any]] = {}
        processed_files: List[str] = []
        failed_files: List[Dict[str, str]] = []

        # Contextual chunking shares LLM pacing; run single worker for contextual to avoid burst 429s
        workers = 1 if strategy == "contextual" else min(self.max_workers, len(files))

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self._chunk_single_file, pipeline, fp, strategy): fp
                for fp in files
            }
            for fut in as_completed(futures):
                fp, chunks, parents, err = fut.result()
                if err is not None:
                    logger.warning("Skipping corrupted/unreadable file %s: %s", fp, err)
                    failed_files.append({"path": fp, "error": err})
                    continue
                if chunks:
                    all_chunks.extend(chunks)
                    all_parents.update(parents)
                    processed_files.append(fp)
                else:
                    failed_files.append({"path": fp, "error": "No extractable text chunks"})

        parse_ms = round((time.perf_counter() - t_parse0) * 1000.0, 2)

        t_emb0 = time.perf_counter()
        ingest_stats: Dict[str, int] = {"chunks_submitted": len(all_chunks), "chunks_added": 0, "skipped_unchanged": 0}
        if all_chunks:
            pipeline.chunking_strategy = strategy
            added_chunks = pipeline.ingest_chunks(
                all_chunks,
                parent_store=all_parents,
                reset_index=reset_index,
                persist=persist,
                batch_size=self.batch_size,
            )
            stats_attr = getattr(pipeline, "last_ingest_stats", None)
            if isinstance(stats_attr, dict):
                ingest_stats = dict(stats_attr)
            else:
                ingest_stats = {
                    "chunks_submitted": len(all_chunks),
                    "chunks_added": len(added_chunks),
                    "skipped_unchanged": max(0, len(all_chunks) - len(added_chunks)),
                }
        embed_index_ms = round((time.perf_counter() - t_emb0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)

        total_sec = max(total_ms / 1000.0, 1e-6)
        return {
            "chunking_strategy": strategy,
            "batch_size": self.batch_size,
            "files_processed": len(processed_files),
            "processed_files": [os.path.basename(f) for f in processed_files],
            "files_failed": failed_files,
            "total_chunks": len(all_chunks),
            "chunks_added": ingest_stats["chunks_added"],
            "skipped_unchanged": ingest_stats["skipped_unchanged"],
            "parent_chunks": len(all_parents),
            "parse_ms": parse_ms,
            "embed_index_ms": embed_index_ms,
            "total_ms": total_ms,
            "docs_per_sec": round(len(processed_files) / total_sec, 2),
            "chunks_per_sec": round(len(all_chunks) / total_sec, 2),
        }
