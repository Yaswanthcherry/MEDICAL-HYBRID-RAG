"""
Shared Offline Pytest Fixtures & Mock Providers for Medical Hybrid RAG (Day 22).

Guarantees zero external network calls (Groq, HuggingFace, Neo4j, Redis) during CI:
  - Deterministic hashing `stub_embed_fn` -> normalized float32 numpy vectors
  - `StubCrossEncoderModel` wrapped by `CrossEncoderReranker` -> calibrated `rerank_prob`
  - `StubGroqLLM` -> deterministic JSON/prose generation with `last_usage` & `close()`
  - Isolated temporary `FAISSVectorStore`, `RequestTracer`, and `RAGPipeline` fixtures
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import pytest

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from cache.redis_cache import RedisSemanticCache  # noqa: E402
from monitoring.rag_logger import RAGObservabilityLogger  # noqa: E402
from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)


def deterministic_stub_embed(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Fast local bag-of-tokens projection onto 128-dim unit vectors (no HF download)."""
    dim = 128
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, text in enumerate(texts):
        tokens = _TOKEN_RE.findall((text or "").lower())
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "little") % dim
            sign = 1.0 if (digest[2] % 2 == 0) else -1.0
            weight = 3.0 if tok.startswith("syn-") else 1.0
            out[idx, bucket] += sign * weight
        norm = float(np.linalg.norm(out[idx]))
        if norm > 0.0:
            out[idx] /= norm
        else:
            out[idx, 0] = 1.0
    return out


class StubCrossEncoderModel:
    """Offline stand-in for `sentence_transformers.CrossEncoder`."""

    def predict(self, pairs: List[Tuple[str, str]]) -> List[float]:
        scores: List[float] = []
        for query, doc_text in pairs:
            q_toks = set(_TOKEN_RE.findall((query or "").lower()))
            d_toks = set(_TOKEN_RE.findall((doc_text or "").lower()))
            if not q_toks:
                scores.append(0.5)
                continue
            overlap = len(q_toks & d_toks) / max(1, len(q_toks))
            # Bonus if patient ID matches cleanly
            syn_ids = {t for t in q_toks if t.startswith("syn-")}
            id_bonus = 2.0 if (syn_ids and syn_ids.issubset(d_toks)) else (-2.5 if syn_ids else 0.0)
            logit = -1.0 + (4.5 * overlap) + id_bonus
            scores.append(round(logit, 4))
        return scores


class StubGroqLLM:
    """Deterministic offline LLM stub supporting `.generate`, `.stream`, `.last_usage`, `.close`."""

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        custom_fn: Optional[Callable[[str], str]] = None,
    ):
        self.model = model
        self.custom_fn = custom_fn
        self.calls: List[str] = []
        self.closed = False
        self.last_usage: Dict[str, int] = {}

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.custom_fn is not None:
            resp = self.custom_fn(prompt)
        else:
            resp = self._default_response(prompt)
        self.last_usage = {
            "prompt_tokens": max(10, len(prompt) // 4),
            "completion_tokens": max(8, len(resp) // 4),
            "total_tokens": max(18, (len(prompt) + len(resp)) // 4),
        }
        return resp

    def stream(self, prompt: str):
        text = self.generate(prompt)
        yield text

    def close(self) -> None:
        self.closed = True

    @staticmethod
    def _default_response(prompt: str) -> str:
        low = (prompt or "").lower()
        # Contextual chunker short header prompts
        if "context header" in low or "concise 1-2 sentence" in low:
            return "Clinical report chunk summarizing verified patient measurements."

        if "structuredmedicalresponse" in low or "=== json response ===" in low:
            findings = []
            pids = []
            citations = []
            summary_bits = []
            if "syn-001" in low and ("hba1c" in low or "6.0" in low):
                pids.append("SYN-001")
                findings.append({
                    "metric_or_topic": "HbA1c",
                    "value": "6.0",
                    "unit": "%",
                    "patient_id": "SYN-001",
                    "status": "supported",
                    "confidence": 0.96,
                })
                citations.append({
                    "report_id": "SYN-001",
                    "section": "Laboratory Results",
                    "source_type": "hybrid",
                    "excerpt_hash": "0123456789abcdef",
                })
                summary_bits.append("Patient SYN-001 has HbA1c of 6.0% (fasting plasma glucose 104 mg/dL).")
            if "syn-002" in low and ("lvef" in low or "ejection fraction" in low or "58%" in low):
                pids.append("SYN-002")
                findings.append({
                    "metric_or_topic": "LVEF",
                    "value": "58",
                    "unit": "%",
                    "patient_id": "SYN-002",
                    "status": "supported",
                    "confidence": 0.96,
                })
                citations.append({
                    "report_id": "SYN-002",
                    "section": "Cardiac Diagnostics",
                    "source_type": "hybrid",
                    "excerpt_hash": "abcdef0123456789",
                })
                summary_bits.append("Patient SYN-002 echocardiogram shows preserved LVEF 58%.")
            if "syn-003" in low and ("sputum" in low or "organism" in low or "haemophilus" in low):
                pids.append("SYN-003")
                findings.append({
                    "metric_or_topic": "Sputum Culture Organism",
                    "value": "Haemophilus influenzae",
                    "unit": None,
                    "patient_id": "SYN-003",
                    "status": "supported",
                    "confidence": 0.95,
                })
                citations.append({
                    "report_id": "SYN-003",
                    "section": "Microbiology",
                    "source_type": "hybrid",
                    "excerpt_hash": "fedcba9876543210",
                })
                summary_bits.append("Patient SYN-003 sputum culture isolated Haemophilus influenzae.")

            has_conflict = "detected source conflicts" in low
            payload = {
                "status": "conflict_flagged" if has_conflict else "ok",
                "patient_ids": pids or ["SYN-001"],
                "summary": (
                    "Conflict detected for SYN-001 HbA1c (6.0% cited lab report vs 7.4% external triple); requires human review. "
                    + (" ".join(summary_bits))
                    if has_conflict
                    else (" ".join(summary_bits) or "Grounded clinical findings retrieved from report.")
                ),
                "findings": findings,
                "citations": citations,
                "missing_evidence": [],
                "conflicts": ([{"metric": "HbA1c", "values": ["6.0%", "7.4%"]}] if has_conflict else []),
                "confidence": 0.6 if has_conflict else 0.95,
                "requires_human_review": has_conflict,
            }
            return json.dumps(payload)

        if "syn-001" in low and "hba1c" in low:
            return "Patient SYN-001's HbA1c is 6.0% (Ref: 4.0-5.6%)."
        if "syn-002" in low and ("lvef" in low or "ejection" in low):
            return "Patient SYN-002's LVEF is 58%."
        if "syn-003" in low and ("sputum" in low or "organism" in low):
            return "Patient SYN-003's sputum culture isolated Haemophilus influenzae."
        return "Grounded response based strictly on provided clinical context."


@pytest.fixture(scope="module")
def root_dir() -> str:
    return _ROOT_DIR


@pytest.fixture(scope="module")
def synthetic_corpus_path(root_dir: str) -> str:
    return os.path.join(root_dir, "data", "synthetic_medical_reports.md")


@pytest.fixture(scope="module")
def stub_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(model=StubCrossEncoderModel())


@pytest.fixture(scope="module")
def stub_llm() -> StubGroqLLM:
    return StubGroqLLM()


@pytest.fixture(scope="module")
def offline_pipeline(tmp_path_factory, synthetic_corpus_path: str, stub_reranker: CrossEncoderReranker, stub_llm: StubGroqLLM) -> RAGPipeline:
    """Zero-network indexed `RAGPipeline` fixture backed by deterministic stubs."""
    tmp_path = tmp_path_factory.mktemp("rag_mod")
    store = FAISSVectorStore(persist_directory=str(tmp_path / "faiss"))
    store._embed = deterministic_stub_embed  # type: ignore[method-assign]

    cache = RedisSemanticCache(
        embed_fn=deterministic_stub_embed,
        redis_url="",
        similarity_threshold=0.90,
    )
    tracer = RequestTracer(log_path=str(tmp_path / "logs" / "medical_llmops.jsonl"))
    logger = RAGObservabilityLogger(log_path=str(tmp_path / "logs" / "rag_events.jsonl"))
    cfg = RetrievalConfig(
        mode="hybrid_rrf_rerank",
        dense_top_k=10,
        bm25_top_k=10,
        final_top_k=5,
        rerank_top_k=5,
        rrf_k=60,
        rerank_enabled=True,
    )
    pipeline = RAGPipeline(
        vector_store=store,
        llm=stub_llm,
        reranker=stub_reranker,
        chunking_strategy="fixed",
        retrieval_config=cfg,
        cache=cache,
        logger=logger,
        tracer=tracer,
    )
    pipeline.ingest(synthetic_corpus_path, chunking_strategy="fixed", reset_index=True)
    return pipeline
