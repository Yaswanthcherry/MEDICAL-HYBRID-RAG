"""
Bounded Async Background Ingestion Job Queue (Day 20).

Provides non-blocking `POST /ingest/async` job submission (`queued` -> `running` ->
`completed` | `failed` | `cancelled`), status polling (`GET /jobs/{job_id}`), bounded
worker concurrency, and clean task draining/cancellation during FastAPI shutdown.
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional


class BackgroundIngestionQueue:
    """In-process bounded async job queue for non-blocking batch ingestion."""

    def __init__(self, max_concurrency: int = 2, max_jobs: int = 100):
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_jobs = max(10, int(max_jobs))
        self._lock = threading.RLock()
        self._jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._tasks: Dict[str, asyncio.Task] = {}
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutting_down = False

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._loop = loop
        return self._semaphore

    def submit_ingest(
        self,
        *,
        pipeline: Any,
        batch_processor: Any,
        paths: List[str],
        chunking_strategy: str = "contextual",
        reset_index: bool = False,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Queue an async batch ingestion job and return initial job metadata."""
        if self._shutting_down:
            raise RuntimeError("Job queue is shutting down and cannot accept new jobs.")

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job_record: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "chunking_strategy": chunking_strategy,
            "reset_index": bool(reset_index),
            "paths_count": len(paths),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "started_at": None,
            "completed_at": None,
            "duration_ms": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job_record
            self._jobs.move_to_end(job_id)
            while len(self._jobs) > self.max_jobs:
                old_id, old_rec = self._jobs.popitem(last=False)
                if old_rec.get("status") in ("queued", "running"):
                    self._jobs[old_id] = old_rec
                    self._jobs.move_to_end(old_id)
                    break

        sem = self._get_semaphore()

        async def _runner() -> None:
            t0 = time.perf_counter()
            try:
                async with sem:
                    with self._lock:
                        job_record["status"] = "running"
                        job_record["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                    batch_processor.batch_size = int(batch_size)
                    report = await asyncio.to_thread(
                        batch_processor.ingest_paths,
                        pipeline,
                        paths,
                        chunking_strategy,
                        reset_index,
                        True,
                    )
                    if getattr(pipeline, "logger", None) is not None:
                        pipeline.logger.log_ingest_event(
                            chunking_strategy=report["chunking_strategy"],
                            files_processed=report["files_processed"],
                            files_failed=len(report["files_failed"]),
                            total_chunks=report["total_chunks"],
                            total_ms=report["total_ms"],
                            docs_per_sec=report["docs_per_sec"],
                            chunks_per_sec=report["chunks_per_sec"],
                        )
                    report["corpus_fingerprint"] = pipeline.get_corpus_fingerprint()
                    with self._lock:
                        job_record["status"] = "completed"
                        job_record["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        job_record["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                        job_record["result"] = report
            except asyncio.CancelledError:
                with self._lock:
                    job_record["status"] = "cancelled"
                    job_record["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    job_record["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    job_record["error"] = "Cancelled during shutdown."
                raise
            except Exception as exc:
                with self._lock:
                    job_record["status"] = "failed"
                    job_record["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    job_record["duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    job_record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lock:
                    self._tasks.pop(job_id, None)

        task = asyncio.create_task(_runner(), name=f"ingest_{job_id}")
        with self._lock:
            self._tasks[job_id] = task
        return dict(job_record)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec is not None else None

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())[-max(1, int(limit)) :]
            items.reverse()
            return [dict(item) for item in items]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if not t.done())

    async def shutdown(self, timeout_s: float = 5.0) -> Dict[str, int]:
        """Drain running background jobs up to *timeout_s*, cancelling stragglers."""
        self._shutting_down = True
        with self._lock:
            pending = [t for t in self._tasks.values() if not t.done()]
        if not pending:
            return {"drained": 0, "cancelled": 0}

        done, still_pending = await asyncio.wait(pending, timeout=max(0.1, float(timeout_s)))
        cancelled_count = 0
        for task in still_pending:
            task.cancel()
            cancelled_count += 1
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
        return {"drained": len(done), "cancelled": cancelled_count}
