"""
Bounded Async Background Ingestion Job Queue (Day 20).

Provides non-blocking `POST /ingest/async` job submission (`queued` -> `running` ->
`completed` | `failed` | `cancelled`), status polling (`GET /jobs/{job_id}`), bounded
worker concurrency, and clean task draining/cancellation during FastAPI shutdown.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional


class BackgroundIngestionQueue:
    """Bounded async job queue backed by SQLite for restart survival, idempotency & stale recovery."""

    def __init__(
        self,
        max_concurrency: int = 2,
        max_jobs: int = 100,
        persist_path: Optional[str] = None,
    ):
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_jobs = max(10, int(max_jobs))
        if persist_path is not None:
            self.persist_path = persist_path
        else:
            env_p = os.getenv("JOB_STORE_PATH", "").strip()
            if env_p:
                self.persist_path = env_p
            elif os.getenv("APP_ENV", "").strip().lower() in ("prod", "production"):
                logs_dir = os.getenv("LOGS_DIR", "").strip() or os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "../../logs")
                )
                self.persist_path = os.path.join(logs_dir, "ingest_jobs.db")
            else:
                self.persist_path = ":memory:"

        self._lock = threading.RLock()
        self._tasks: Dict[str, asyncio.Task] = {}
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutting_down = False
        self.stale_recovered_count = 0

        if self.persist_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.persist_path)), exist_ok=True)
        self._conn = sqlite3.connect(self.persist_path or ":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db_and_recover_stale()

    def _init_db_and_recover_stale(self) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    job_id TEXT PRIMARY KEY,
                    idempotency_key TEXT,
                    status TEXT NOT NULL,
                    chunking_strategy TEXT NOT NULL,
                    reset_index INTEGER NOT NULL,
                    paths_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    duration_ms REAL,
                    result_json TEXT,
                    error TEXT,
                    worker_pid INTEGER,
                    created_seq INTEGER
                )
                """
            )
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_ingest_jobs_idem
                ON ingest_jobs(idempotency_key)
                WHERE idempotency_key IS NOT NULL
                """
            )
            # Mark orphaned queued/running jobs from a prior crashed/restarted process as failed
            cur = self._conn.execute(
                """
                UPDATE ingest_jobs
                SET status = 'failed',
                    completed_at = COALESCE(completed_at, ?),
                    error = COALESCE(error, 'Recovered stale job after process restart.')
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            self.stale_recovered_count = max(0, int(cur.rowcount or 0))
            self._conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        res_raw = row["result_json"]
        parsed_res = None
        if res_raw:
            try:
                parsed_res = json.loads(res_raw)
            except Exception:
                parsed_res = None
        return {
            "job_id": row["job_id"],
            "idempotency_key": row["idempotency_key"],
            "status": row["status"],
            "chunking_strategy": row["chunking_strategy"],
            "reset_index": bool(row["reset_index"]),
            "paths_count": int(row["paths_count"]),
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "duration_ms": row["duration_ms"],
            "result": parsed_res,
            "error": row["error"],
        }

    def _prune_old_jobs(self) -> None:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM ingest_jobs")
            cnt = int(cur.fetchone()[0])
            if cnt > self.max_jobs:
                excess = cnt - self.max_jobs
                self._conn.execute(
                    """
                    DELETE FROM ingest_jobs
                    WHERE job_id IN (
                        SELECT job_id FROM ingest_jobs
                        WHERE status NOT IN ('queued', 'running')
                        ORDER BY created_seq ASC
                        LIMIT ?
                    )
                    """,
                    (excess,),
                )
                self._conn.commit()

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
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Queue an async batch ingestion job (with idempotency dedup) and return metadata."""
        if self._shutting_down:
            raise RuntimeError("Job queue is shutting down and cannot accept new jobs.")

        clean_idem = (idempotency_key or "").strip() or None
        if clean_idem is not None:
            with self._lock:
                existing = self._conn.execute(
                    "SELECT * FROM ingest_jobs WHERE idempotency_key = ? AND status IN ('queued', 'running', 'completed')",
                    (clean_idem,),
                ).fetchone()
                if existing is not None:
                    rec = self._row_to_dict(existing)
                    rec["deduplicated"] = True
                    return rec

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        seq = time.time_ns()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ingest_jobs (
                    job_id, idempotency_key, status, chunking_strategy, reset_index,
                    paths_count, created_at, started_at, completed_at, duration_ms,
                    result_json, error, worker_pid, created_seq
                ) VALUES (?, ?, 'queued', ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, ?, ?)
                """,
                (
                    job_id,
                    clean_idem,
                    chunking_strategy,
                    1 if reset_index else 0,
                    len(paths),
                    created_at,
                    os.getpid(),
                    seq,
                ),
            )
            self._conn.commit()
            self._prune_old_jobs()
            row = self._conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
            job_record = self._row_to_dict(row)
            job_record["deduplicated"] = False

        sem = self._get_semaphore()

        async def _runner() -> None:
            t0 = time.perf_counter()
            try:
                async with sem:
                    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    with self._lock:
                        self._conn.execute(
                            "UPDATE ingest_jobs SET status = 'running', started_at = ? WHERE job_id = ?",
                            (started_at, job_id),
                        )
                        self._conn.commit()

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
                    completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    dur = round((time.perf_counter() - t0) * 1000.0, 2)
                    with self._lock:
                        self._conn.execute(
                            """
                            UPDATE ingest_jobs
                            SET status = 'completed', completed_at = ?, duration_ms = ?, result_json = ?
                            WHERE job_id = ?
                            """,
                            (completed_at, dur, json.dumps(report, ensure_ascii=False, default=str), job_id),
                        )
                        self._conn.commit()
            except asyncio.CancelledError:
                completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                with self._lock:
                    self._conn.execute(
                        """
                        UPDATE ingest_jobs
                        SET status = 'cancelled', completed_at = ?, duration_ms = ?, error = 'Cancelled during shutdown.'
                        WHERE job_id = ?
                        """,
                        (completed_at, dur, job_id),
                    )
                    self._conn.commit()
                raise
            except Exception as exc:
                completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                with self._lock:
                    self._conn.execute(
                        """
                        UPDATE ingest_jobs
                        SET status = 'failed', completed_at = ?, duration_ms = ?, error = ?
                        WHERE job_id = ?
                        """,
                        (completed_at, dur, f"{type(exc).__name__}: {exc}", job_id),
                    )
                    self._conn.commit()
            finally:
                with self._lock:
                    self._tasks.pop(job_id, None)

        task = asyncio.create_task(_runner(), name=f"ingest_{job_id}")
        with self._lock:
            self._tasks[job_id] = task
        return job_record

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ingest_jobs ORDER BY created_seq DESC LIMIT ?",
                (lim,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if not t.done())

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    async def shutdown(self, timeout_s: float = 5.0) -> Dict[str, int]:
        """Drain running background jobs up to *timeout_s*, cancelling stragglers and closing DB."""
        self._shutting_down = True
        with self._lock:
            pending = [t for t in self._tasks.values() if not t.done()]
        if not pending:
            self.close()
            return {"drained": 0, "cancelled": 0}

        done, still_pending = await asyncio.wait(pending, timeout=max(0.1, float(timeout_s)))
        cancelled_count = 0
        for task in still_pending:
            task.cancel()
            cancelled_count += 1
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
        self.close()
        return {"drained": len(done), "cancelled": cancelled_count}
