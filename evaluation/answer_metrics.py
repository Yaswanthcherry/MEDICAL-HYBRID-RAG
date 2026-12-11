"""
Answer Quality & RAGAS Evaluation Metrics (Day 6).

Integrates native RAGAS (0.4.x) metrics — Faithfulness, AnswerRelevancy,
ContextPrecision, and ContextRecall — wired to Groq via OpenAI-compatible client
(and optional LangChain ChatGroq) plus local HuggingFaceEmbeddings
("all-MiniLM-L6-v2") with zero OpenAI API keys required.

Includes a deterministic + semantic-embedding + optional Groq-judge fallback
scorer so every sample produces reliable metrics even under rate limits.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

ABSTENTION_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not enough relevant information",
    "not documented",
    "not included",
    "not present",
    "does not contain",
    "does not document",
    "does not establish",
    "does not state",
    "does not indicate",
    "no coronary angiography result",
    "no exercise stress-test result",
    "no stress-test result",
    "no final diagnosis",
    "no allergy history",
    "no ct chest",
    "not recorded",
    "not available in the provided",
    "cannot be determined from the provided",
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(max(0.0, min(1.0, np.dot(a, b) / (na * nb))))


def score_abstention(answer: str, expected_behavior: str) -> Dict[str, Any]:
    """Check whether answer behavior matches 'answer' vs 'abstain'."""
    ans_lower = (answer or "").lower()
    did_abstain = any(marker in ans_lower for marker in ABSTENTION_MARKERS)

    if expected_behavior == "abstain":
        return {
            "did_abstain": did_abstain,
            "abstention_ok": did_abstain,
        }

    # For answerable questions, pure refusal ("I don't have enough information") is a false abstention
    is_pure_refusal = (
        "i don't have enough information to answer" in ans_lower
        or "i don't have enough relevant information" in ans_lower
    ) and len(ans_lower) < 160
    return {
        "did_abstain": is_pure_refusal,
        "abstention_ok": not is_pure_refusal,
    }


def score_deterministic_correctness(
    answer: str,
    item: Dict[str, Any],
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Dict[str, float]:
    """Compute keyword/numeric fact coverage and semantic similarity to ground truth."""
    ans_lower = (answer or "").lower()
    expected_behavior = item.get("expected_behavior", "answer")

    if expected_behavior == "abstain":
        abst = score_abstention(answer, "abstain")
        fact_score = 1.0 if abst["abstention_ok"] else 0.0
    else:
        groups = item.get("expected_answer_groups") or []
        if groups:
            matched = sum(
                1 for grp in groups if any(alt.lower() in ans_lower for alt in grp)
            )
            fact_score = matched / len(groups)
        else:
            fact_score = 1.0 if score_abstention(answer, "answer")["abstention_ok"] else 0.0

    semantic_sim = fact_score
    ground_truth = item.get("ground_truth", "")
    if embed_fn is not None and answer and ground_truth:
        try:
            vecs = embed_fn([answer, ground_truth])
            semantic_sim = _cosine_sim(vecs[0], vecs[1])
        except Exception:
            pass

    return {
        "fact_correctness": round(float(fact_score), 4),
        "semantic_similarity": round(float(semantic_sim), 4),
    }


def score_deterministic_faithfulness(answer: str, contexts: List[str]) -> float:
    """Fallback claim/number grounding check verifying reported numbers exist in contexts."""
    if not answer or not contexts:
        return 0.0
    ctx_lower = " ".join(contexts).lower()
    ans_lower = answer.lower()

    # If abstaining, check that abstention aligns with context or doesn't hallucinate new numbers
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", ans_lower)
    # Ignore citation numbers like [1], [2] and record IDs 001/002/003
    nums = [n for n in nums if n not in {"1", "2", "3", "4", "5", "001", "002", "003"}]
    if not nums:
        return 1.0
    grounded = sum(1 for n in nums if n in ctx_lower)
    return round(grounded / len(nums), 4)


class RagasEvaluatorBackend:
    """Runs native RAGAS 0.4.x metrics using Groq + local HuggingFace embeddings."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "openai/gpt-oss-20b",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.embedding_model = embedding_model
        self._ready = False
        self._init_error: Optional[str] = None
        self._faithfulness = None
        self._answer_relevancy = None
        self._context_precision = None
        self._context_recall = None

    def _ensure_init(self) -> bool:
        if self._ready:
            return True
        if self._init_error is not None or not self.api_key:
            return False

        try:
            from openai import OpenAI
            from ragas.embeddings import HuggingFaceEmbeddings as RagasHF
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )

            client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
                max_retries=0,
                timeout=25.0,
            )
            ragas_llm = llm_factory(
                self.model,
                provider="openai",
                client=client,
            )
            ragas_emb = RagasHF(model=self.embedding_model)

            self._faithfulness = Faithfulness(llm=ragas_llm)
            self._answer_relevancy = AnswerRelevancy(
                llm=ragas_llm,
                embeddings=ragas_emb,
                strictness=1,
            )
            self._context_precision = ContextPrecision(llm=ragas_llm)
            self._context_recall = ContextRecall(llm=ragas_llm)
            self._ready = True
            return True
        except Exception as e:
            self._init_error = str(e)
            return False

    @property
    def is_available(self) -> bool:
        return self._ensure_init()

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    def score_sample(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: str,
    ) -> Dict[str, Optional[float]]:
        """Evaluate one sample across all 4 RAGAS metrics, returning None on individual failures."""
        scores: Dict[str, Optional[float]] = {
            "ragas_faithfulness": None,
            "ragas_answer_relevancy": None,
            "ragas_context_precision": None,
            "ragas_context_recall": None,
        }
        if not self._ensure_init() or not contexts:
            return scores

        # Compact top-2 contexts for RAGAS judge calls to stay under Groq free-tier 8K TPM
        ragas_contexts = [c[:650] for c in contexts[:2]]

        try:
            res = self._faithfulness.score(
                user_input=question,
                response=answer,
                retrieved_contexts=ragas_contexts,
            )
            if res is not None and res.value is not None and not np.isnan(res.value):
                scores["ragas_faithfulness"] = round(float(res.value), 4)
        except Exception:
            pass
        time.sleep(1.5)

        try:
            res = self._answer_relevancy.score(
                user_input=question,
                response=answer,
            )
            if res is not None and res.value is not None and not np.isnan(res.value):
                scores["ragas_answer_relevancy"] = round(float(max(0.0, min(1.0, res.value))), 4)
        except Exception:
            pass
        time.sleep(1.5)

        try:
            res = self._context_precision.score(
                user_input=question,
                reference=ground_truth,
                retrieved_contexts=ragas_contexts,
            )
            if res is not None and res.value is not None and not np.isnan(res.value):
                scores["ragas_context_precision"] = round(float(res.value), 4)
        except Exception:
            pass
        time.sleep(1.5)

        try:
            res = self._context_recall.score(
                user_input=question,
                reference=ground_truth,
                retrieved_contexts=ragas_contexts,
            )
            if res is not None and res.value is not None and not np.isnan(res.value):
                scores["ragas_context_recall"] = round(float(res.value), 4)
        except Exception:
            pass
        time.sleep(1.5)

        return scores


class AnswerEvaluator:
    """Unified answer evaluator combining native RAGAS and deterministic/embedding checks."""

    def __init__(
        self,
        use_ragas: bool = True,
        api_key: Optional[str] = None,
        model: str = "openai/gpt-oss-20b",
        embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    ):
        self.use_ragas = use_ragas
        self.embed_fn = embed_fn
        self.ragas_backend = (
            RagasEvaluatorBackend(api_key=api_key, model=model)
            if use_ragas
            else None
        )

    def score_sample(
        self,
        item: Dict[str, Any],
        answer: str,
        contexts: List[str],
        retrieval_metrics: Dict[str, float],
    ) -> Dict[str, Any]:
        question = item["question"]
        ground_truth = item["ground_truth"]
        expected_behavior = item.get("expected_behavior", "answer")

        abst_info = score_abstention(answer, expected_behavior)
        det_corr = score_deterministic_correctness(answer, item, embed_fn=self.embed_fn)
        det_faith = score_deterministic_faithfulness(answer, contexts)

        # Fallback answer relevancy via question-answer embedding similarity
        fallback_relevancy = det_corr["semantic_similarity"]
        if self.embed_fn is not None and question and answer:
            try:
                vecs = self.embed_fn([question, answer])
                fallback_relevancy = round(_cosine_sim(vecs[0], vecs[1]), 4)
            except Exception:
                pass

        ragas_scores: Dict[str, Optional[float]] = {
            "ragas_faithfulness": None,
            "ragas_answer_relevancy": None,
            "ragas_context_precision": None,
            "ragas_context_recall": None,
        }
        ragas_used = False
        if self.use_ragas and self.ragas_backend is not None:
            ragas_scores = self.ragas_backend.score_sample(
                question=question,
                answer=answer,
                contexts=contexts,
                ground_truth=ground_truth,
            )
            ragas_used = any(v is not None for v in ragas_scores.values())
            if ragas_used:
                time.sleep(0.3)

        faithfulness = (
            ragas_scores["ragas_faithfulness"]
            if ragas_scores["ragas_faithfulness"] is not None
            else det_faith
        )
        answer_relevancy = (
            ragas_scores["ragas_answer_relevancy"]
            if ragas_scores["ragas_answer_relevancy"] is not None
            else fallback_relevancy
        )
        context_precision = (
            ragas_scores["ragas_context_precision"]
            if ragas_scores["ragas_context_precision"] is not None
            else retrieval_metrics.get("context_precision", 0.0)
        )
        context_recall = (
            ragas_scores["ragas_context_recall"]
            if ragas_scores["ragas_context_recall"] is not None
            else retrieval_metrics.get("context_recall", 0.0)
        )

        # Overall pass condition
        if expected_behavior == "abstain":
            passed = bool(abst_info["abstention_ok"])
        else:
            passed = bool(abst_info["abstention_ok"] and det_corr["fact_correctness"] >= 0.66)

        return {
            "ragas_used": ragas_used,
            "ragas_faithfulness": ragas_scores["ragas_faithfulness"],
            "ragas_answer_relevancy": ragas_scores["ragas_answer_relevancy"],
            "ragas_context_precision": ragas_scores["ragas_context_precision"],
            "ragas_context_recall": ragas_scores["ragas_context_recall"],
            "faithfulness": round(float(faithfulness), 4),
            "answer_relevancy": round(float(answer_relevancy), 4),
            "context_precision": round(float(context_precision), 4),
            "context_recall": round(float(context_recall), 4),
            "fact_correctness": det_corr["fact_correctness"],
            "semantic_similarity": det_corr["semantic_similarity"],
            "did_abstain": abst_info["did_abstain"],
            "abstention_ok": abst_info["abstention_ok"],
            "passed": passed,
        }
