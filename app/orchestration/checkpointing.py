"""
LangGraph Memory & Persistent SQLite Checkpointing Utilities (Days 12 & 28).
"""
from __future__ import annotations

import os
import sqlite3
import threading
from typing import Any, Dict, Optional

from langgraph.checkpoint.memory import MemorySaver

CHECKPOINT_NAMESPACE = "medical_hybrid_rag_v1"


class PersistentMemorySaver(MemorySaver):
    """MemorySaver backed by stdlib sqlite3 using LangGraph msgpack serde (restart-safe)."""

    def __init__(self, db_path: str, max_threads: Optional[int] = 200):
        super().__init__()
        self.db_path = db_path
        self.max_threads = max(1, int(max_threads)) if max_threads is not None else None
        self._thread_order: list[str] = []
        self._io_lock = threading.RLock()
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lg_checkpoint_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                serde_type TEXT NOT NULL,
                payload BLOB NOT NULL
            )
            """
        )
        self._conn.commit()
        self._load_snapshot()

    def _load_snapshot(self) -> None:
        with self._io_lock:
            row = self._conn.execute(
                "SELECT serde_type, payload FROM lg_checkpoint_snapshot WHERE id = 1"
            ).fetchone()
            if not row:
                return
            try:
                data = self.serde.loads_typed((row[0], row[1]))
                self.storage.clear()
                for tid, ns_map in (data.get("storage") or {}).items():
                    for ns, cid_map in ns_map.items():
                        for cid, val in cid_map.items():
                            self.storage[tid][ns][cid] = tuple(val)
                self.blobs.clear()
                for k_list, val in data.get("blobs") or []:
                    self.blobs[tuple(k_list)] = tuple(val)
                self.writes.clear()
                for k_list, inner_pairs in data.get("writes") or []:
                    inner_dict = self.writes[tuple(k_list)]
                    for wk_list, wv in inner_pairs:
                        inner_dict[tuple(wk_list)] = tuple(wv)
                saved_order = list(data.get("thread_order") or [])
                self._thread_order = [t for t in saved_order if t in self.storage]
                for tid in self.storage:
                    if tid not in self._thread_order:
                        self._thread_order.append(tid)
            except Exception:
                pass

    def _touch_thread(self, config: Any) -> None:
        tid = ""
        if isinstance(config, dict):
            tid = str((config.get("configurable") or {}).get("thread_id") or "")
        if not tid:
            return
        with self._io_lock:
            if tid in self._thread_order:
                self._thread_order.remove(tid)
            self._thread_order.append(tid)

    def prune_old_threads(self, max_threads: Optional[int] = None) -> int:
        """Evict oldest persisted checkpoint threads exceeding *max_threads*."""
        cap = max(1, int(max_threads)) if max_threads is not None else self.max_threads
        if cap is None:
            return 0
        pruned = 0
        with self._io_lock:
            while len(self._thread_order) > cap:
                old_tid = self._thread_order.pop(0)
                if old_tid in self.storage:
                    super().delete_thread(old_tid)
                    pruned += 1
            if pruned:
                self._persist_snapshot()
        return pruned

    def _persist_snapshot(self) -> None:
        with self._io_lock:
            if self.max_threads is not None:
                while len(self._thread_order) > self.max_threads:
                    old_tid = self._thread_order.pop(0)
                    if old_tid in self.storage:
                        super().delete_thread(old_tid)
            payload_obj = {
                "storage": {
                    tid: {
                        ns: {cid: list(val) for cid, val in cid_map.items()}
                        for ns, cid_map in ns_map.items()
                    }
                    for tid, ns_map in self.storage.items()
                },
                "blobs": [[list(k), list(v)] for k, v in self.blobs.items()],
                "writes": [
                    [list(k), [[list(wk), list(wv)] for wk, wv in inner.items()]]
                    for k, inner in self.writes.items()
                ],
                "thread_order": list(self._thread_order),
            }
            s_type, s_bytes = self.serde.dumps_typed(payload_obj)
            self._conn.execute(
                """
                INSERT INTO lg_checkpoint_snapshot (id, serde_type, payload)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET serde_type=excluded.serde_type, payload=excluded.payload
                """,
                (s_type, sqlite3.Binary(s_bytes)),
            )
            self._conn.commit()

    def put(self, config, checkpoint, metadata, new_versions):
        self._touch_thread(config)
        res = super().put(config, checkpoint, metadata, new_versions)
        self._persist_snapshot()
        return res

    def put_writes(self, config, writes, task_id, task_path=""):
        self._touch_thread(config)
        res = super().put_writes(config, writes, task_id, task_path=task_path)
        self._persist_snapshot()
        return res

    def delete_thread(self, thread_id: str) -> None:
        with self._io_lock:
            if thread_id in self._thread_order:
                self._thread_order.remove(thread_id)
        super().delete_thread(thread_id)
        self._persist_snapshot()

    def close(self) -> None:
        with self._io_lock:
            try:
                self._conn.close()
            except Exception:
                pass


def create_memory_checkpointer() -> MemorySaver:
    """Instantiate a LangGraph in-memory checkpoint saver for thread persistence."""
    return MemorySaver()


def create_persistent_checkpointer(
    db_path: Optional[str] = None,
    max_threads: Optional[int] = 200,
) -> PersistentMemorySaver:
    """Instantiate a restart-safe SQLite-backed LangGraph checkpointer."""
    resolved = (db_path or os.getenv("CHECKPOINT_DB_PATH", "")).strip()
    if not resolved:
        logs_dir = os.getenv("LOGS_DIR", "").strip() or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../logs")
        )
        resolved = os.path.join(logs_dir, "langgraph_checkpoints.db")
    return PersistentMemorySaver(resolved, max_threads=max_threads)


def compile_with_memory(
    graph,
    checkpointer: Optional[MemorySaver] = None,
):
    """Compile *graph* (`StateGraph`) attached to a LangGraph checkpointer."""
    if checkpointer is not None:
        saver = checkpointer
    elif os.getenv("CHECKPOINT_DB_PATH", "").strip():
        saver = create_persistent_checkpointer()
    else:
        saver = create_memory_checkpointer()
    return graph.compile(checkpointer=saver), saver


def build_thread_config(
    thread_id: str,
    checkpoint_ns: str = CHECKPOINT_NAMESPACE,
) -> Dict[str, Any]:
    """Return LangGraph runnable config scoped strictly to *thread_id*."""
    tid = (thread_id or "default").strip() or "default"
    # Note: Do not override LangGraph's internal `checkpoint_ns` (which is reserved
    # for subgraph paths); namespace isolation is carried via metadata + thread_id.
    return {
        "configurable": {
            "thread_id": tid,
        },
        "metadata": {
            "checkpoint_namespace": checkpoint_ns,
        },
    }


def inspect_thread_checkpoint(
    compiled_graph,
    thread_id: str,
    checkpoint_ns: str = CHECKPOINT_NAMESPACE,
) -> Dict[str, Any]:
    """Safely inspect persisted checkpoint snapshot & pending interrupts for *thread_id*."""
    cfg = build_thread_config(thread_id, checkpoint_ns=checkpoint_ns)
    try:
        snapshot = compiled_graph.get_state(cfg)
    except Exception as exc:
        return {
            "thread_id": thread_id,
            "has_checkpoint": False,
            "next_nodes": [],
            "interrupt_pending": False,
            "approval_status": "unknown",
            "message_count": 0,
            "error": str(exc),
        }

    values = dict(getattr(snapshot, "values", None) or {})
    next_nodes = list(getattr(snapshot, "next", ()) or ())
    tasks = list(getattr(snapshot, "tasks", ()) or ())
    interrupts = []
    for t in tasks:
        t_ints = getattr(t, "interrupts", None) or ()
        for intr in t_ints:
            interrupts.append(getattr(intr, "value", intr))

    return {
        "thread_id": cfg["configurable"]["thread_id"],
        "has_checkpoint": bool(values),
        "next_nodes": next_nodes,
        "interrupt_pending": bool(interrupts) or ("human_review" in next_nodes),
        "interrupts": interrupts,
        "approval_status": values.get("approval_status", "not_required"),
        "patient_id": values.get("patient_id", ""),
        "patient_ids": list(values.get("patient_ids", [])),
        "message_count": len(values.get("messages", [])),
        "reviewed_summary": values.get("reviewed_summary", ""),
        "steps_executed": values.get("steps_executed", 0),
    }
