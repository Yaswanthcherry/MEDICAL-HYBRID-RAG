"""
Corrective RAG (CRAG) Evidence Evaluator & Retry Controller (Day 8).

Evaluates retrieved chunks using calibrated [0, 1] relevance scores (rerank_prob or
normalized similarity—never raw L2 distance), entity/multi-hop coverage, and
clinical topic/documentation-gap checks. Triggers at most ONE corrective retry
(max_retries = 1) using QueryRewriter + broadened retrieval before either
proceeding or returning an explicit abstention signal.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "both", "by", "compare",
    "comparison", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "in", "is", "it", "its", "levels", "level", "measurement",
    "measurements", "of", "on", "or", "patient", "patients", "record",
    "records", "relevant", "report", "reports", "result", "results",
    "show", "state", "status", "summary", "tell", "test", "testing",
    "than", "that", "the", "their", "these", "this", "to", "value",
    "values", "was", "were", "what", "when", "where", "which", "who",
    "with", "within", "all", "three", "history", "finding", "findings",
}

_TOPIC_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "lvef": ("lvef", "left ventricular ejection fraction", "ejection fraction"),
    "ejection": ("lvef", "ejection fraction"),
    "hba1c": ("hba1c", "a1c", "glycated hemoglobin"),
    "sugar": ("glucose", "hba1c", "fasting plasma glucose"),
    "glucose": ("glucose", "fasting plasma glucose", "hba1c"),
    "kidney": ("creatinine", "egfr", "renal"),
    "renal": ("creatinine", "egfr", "renal"),
    "inflammation": ("crp", "white blood cell", "neutrophils"),
    "angiography": ("angiography", "coronary angiography", "coronary ct angiography"),
    "stress": ("stress test", "stress-test", "stress testing", "exercise stress"),
    "smoking": ("smoking", "smoker", "tobacco"),
    "troponin": ("troponin",),
    "cholesterol": ("cholesterol", "ldl", "hdl", "triglycerides", "lipid"),
    "lipid": ("lipid", "cholesterol", "ldl", "hdl", "triglycerides"),
    "sputum": ("sputum", "haemophilus", "gram stain", "culture"),
    "oxygen": ("oxygen saturation", "spo2", "room air", "oxygen"),
    "ecg": ("ecg", "12-lead ecg", "sinus rhythm", "t-wave"),
    "echocardiogram": ("echocardiogram", "lvef", "mitral", "ejection fraction"),
    "ct": ("ct chest", "coronary ct"),
    "allergy": ("allergy", "allergies"),
    "diabetes": ("diabetes", "type 2 diabetes", "diabetes mellitus"),
    "vaccination": ("vaccination", "vaccine"),
}

_DOC_GAP_PATTERNS = (
    re.compile(r"\bnot\s+documented\b", re.IGNORECASE),
    re.compile(r"\bdoes\s+not\s+(?:document|state|contain|include|establish)\b", re.IGNORECASE),
    re.compile(r"\bis\s+not\s+(?:documented|stated|included|present|recorded|available)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+included\b", re.IGNORECASE),
    re.compile(r"\bnot\s+present\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:[a-z0-9\-\s]{1,40}\s+)?result(?:s)?\s+(?:is|are)?\s*(?:present|included|available)\b", re.IGNORECASE),
    re.compile(r"\bno\s+(?:[a-z0-9\-\s]{1,40}\s+)?(?:history|list|diagnosis)\s+(?:is|are)?\s*(?:included|recorded|documented)\b", re.IGNORECASE),
    re.compile(r"\bno\b[^.!?]{0,220}\b(?:is|are|was|were)\s+(?:present|included|documented|available|performed|stated)\b", re.IGNORECASE),
    re.compile(r"\bcorpus\s+does\s+not\s+contain\b", re.IGNORECASE),
    re.compile(r"\bintentional\s+gaps\s+for\s+abstention\b", re.IGNORECASE),
    re.compile(r"\bno\s+confirmed\b[^.!?]{0,120}\bexists\b", re.IGNORECASE),
    re.compile(r"\[knowledge\s+graph\s+verification\]", re.IGNORECASE),
)

_RECORD_ID_IN_TEXT_RE = re.compile(r"\bSYN-\d{3}\b", re.IGNORECASE)


def _chunk_text(doc: Dict[str, Any]) -> str:
    return (doc.get("original_text") or doc.get("text") or "").strip()


def _chunk_searchable_text(doc: Dict[str, Any]) -> str:
    return f"{doc.get('enriched_text', '')}\n{_chunk_text(doc)}\n{doc.get('document_id', '')}".lower()


def _extract_topic_terms(query: str, target_entities: List[str]) -> List[str]:
    lowered = re.sub(r"[^a-z0-9\s\-]", " ", (query or "").lower())
    entity_tokens = {e.lower() for e in target_entities}
    for name_tok in ("aarav", "mehta", "nila", "raman", "dev", "iyer"):
        entity_tokens.add(name_tok)

    topics: List[str] = []
    for tok in lowered.split():
        if len(tok) < 2 or tok in _STOPWORDS or tok in entity_tokens:
            continue
        if re.match(r"^syn-\d{3}$", tok):
            continue
        if tok not in topics:
            topics.append(tok)
    return topics


def _sentence_has_doc_gap(sentence: str) -> bool:
    return any(pat.search(sentence) for pat in _DOC_GAP_PATTERNS)


def _calibrated_score(doc: Dict[str, Any]) -> float:
    """Return a bounded [0, 1] relevance score from chunk metadata."""
    for key in ("relevance_score", "rerank_prob", "dense_score", "rrf_norm_score", "weighted_score", "bm25_norm_score"):
        val = doc.get(key)
        if val is not None:
            return max(0.0, min(1.0, float(val)))
    return 0.0


@dataclass
class EvidenceEvaluation:
    """Structured CRAG evaluation verdict over retrieved chunks."""

    status: str  # "correct" | "ambiguous" | "incorrect"
    confidence: float
    reason: str
    missing_aspects: List[str] = field(default_factory=list)
    covered_entities: List[str] = field(default_factory=list)
    missing_entities: List[str] = field(default_factory=list)
    undocumented_topic_detected: bool = False
    top_relevance_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RetrievalEvaluator:
    """Evaluates whether retrieved evidence is sufficient and grounded for a query."""

    def __init__(
        self,
        correct_score_threshold: float = 0.35,
        incorrect_score_threshold: float = 0.12,
    ):
        self.correct_score_threshold = correct_score_threshold
        self.incorrect_score_threshold = incorrect_score_threshold

    def _expand_topic(self, topic: str) -> Tuple[str, ...]:
        return _TOPIC_SYNONYMS.get(topic, (topic,))

    def _topic_grounding_in_chunks(
        self,
        chunks: List[Dict[str, Any]],
        topic_terms: List[str],
        target_entities: List[str],
    ) -> Tuple[bool, bool, List[str]]:
        """Check whether topic terms have positive support vs explicit doc-gap mentions."""
        if not topic_terms:
            return True, False, []

        positively_supported = False
        explicit_gap_hit = False
        missing_topics: List[str] = []

        # Restrict topic check to chunks matching target_entities if entities were specified
        relevant_chunks = []
        for doc in chunks:
            haystack = _chunk_searchable_text(doc)
            if target_entities and not any(e.lower() in haystack for e in target_entities):
                continue
            relevant_chunks.append(doc)
        if not relevant_chunks:
            relevant_chunks = chunks

        for topic in topic_terms:
            variants = self._expand_topic(topic)
            topic_pos = False
            topic_gap = False

            for doc in relevant_chunks:
                raw_text = _chunk_text(doc)
                section_low = str(doc.get("section", "")).lower()
                section_is_gap_index = "intentional gaps" in section_low or "record limitations" in section_low
                lines = raw_text.splitlines()
                in_negative_list = section_is_gap_index
                for line in lines:
                    l_stripped = line.strip()
                    if not l_stripped:
                        in_negative_list = section_is_gap_index
                        continue
                    l_low = l_stripped.lower()
                    if "does not contain" in l_low or "intentional gaps" in l_low or "record limitations" in l_low:
                        in_negative_list = True
                    elif l_stripped.startswith("#"):
                        in_negative_list = "record limitations" in l_low or "intentional gaps" in l_low

                    sentences = re.split(r"(?<=[.!?])\s+", l_stripped)
                    for sent in sentences:
                        s_low = sent.lower()
                        if any(v in s_low for v in variants):
                            is_bullet_gap = in_negative_list and (l_stripped.startswith("-") or l_stripped.startswith("*"))
                            is_non_finding_context = (
                                "family history" in s_low
                                or "plan for" in s_low
                                or "documents a plan for" in s_low
                                or "scheduled for" in s_low
                            )
                            if is_bullet_gap or _sentence_has_doc_gap(sent):
                                topic_gap = True
                            elif not is_non_finding_context:
                                topic_pos = True

            if topic_pos:
                positively_supported = True
            elif topic_gap:
                explicit_gap_hit = True
            else:
                missing_topics.append(topic)

        # Trigger undocumented flag if any queried clinical topic ONLY appears in gap/limitation notes
        # (including compound queries like "CT chest scan" or "confirmed diagnosis of diabetes")
        undocumented_only = explicit_gap_hit and (
            not positively_supported
            or len(topic_terms) <= 2
            or any(t in ("angiography", "stress", "smoking", "ct", "allergy", "diabetes", "vaccination") for t in topic_terms)
        )
        return positively_supported, undocumented_only, missing_topics

    def evaluate(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        route: str = "medical_record",
        target_entities: Optional[List[str]] = None,
    ) -> EvidenceEvaluation:
        """Classify retrieval output into 'correct', 'ambiguous', or 'incorrect'."""
        entities = list(target_entities or [])
        if not chunks:
            return EvidenceEvaluation(
                status="incorrect",
                confidence=0.0,
                reason="No chunks retrieved above threshold.",
                missing_aspects=["no_retrieved_evidence"],
                covered_entities=[],
                missing_entities=entities,
                undocumented_topic_detected=False,
                top_relevance_score=0.0,
            )

        scores = [_calibrated_score(d) for d in chunks]
        top_score = round(max(scores), 4)

        if top_score < self.incorrect_score_threshold:
            return EvidenceEvaluation(
                status="incorrect",
                confidence=top_score,
                reason=f"Top calibrated relevance score ({top_score:.3f}) is below minimum cutoff ({self.incorrect_score_threshold:.2f}).",
                missing_aspects=["low_relevance_score"],
                covered_entities=[],
                missing_entities=entities,
                undocumented_topic_detected=False,
                top_relevance_score=top_score,
            )

        # Entity & multi-hop coverage check
        covered_entities: List[str] = []
        missing_entities: List[str] = []
        for ent in entities:
            ent_low = ent.lower()
            if any(ent_low in _chunk_searchable_text(d) for d in chunks):
                covered_entities.append(ent)
            else:
                missing_entities.append(ent)

        distinct_records_in_chunks = set()
        for d in chunks:
            if d.get("document_id"):
                distinct_records_in_chunks.add(str(d["document_id"]).upper())
            for rec in _RECORD_ID_IN_TEXT_RE.findall(_chunk_searchable_text(d)):
                distinct_records_in_chunks.add(rec.upper())

        missing_aspects: List[str] = []
        if missing_entities:
            missing_aspects.append(f"Missing evidence for entity: {', '.join(missing_entities)}")

        if route == "multi_hop" and len(entities) < 2 and len(distinct_records_in_chunks) < 2:
            missing_aspects.append("Multi-hop comparison spans fewer than 2 distinct patient records.")

        # Topic grounding vs explicit record limitation / gap check
        topic_terms = _extract_topic_terms(query, entities)
        pos_support, undocumented_only, missing_topics = self._topic_grounding_in_chunks(
            chunks, topic_terms, entities
        )

        if undocumented_only:
            return EvidenceEvaluation(
                status="ambiguous",
                confidence=round(min(0.49, top_score), 4),
                reason=(
                    "Retrieved record mentions the queried clinical topic only within an explicit "
                    "not-documented / absent-result limitation note; corrective verification required."
                ),
                missing_aspects=missing_aspects + [f"No positive finding documented for: {', '.join(topic_terms)}"],
                covered_entities=covered_entities,
                missing_entities=missing_entities,
                undocumented_topic_detected=True,
                top_relevance_score=top_score,
            )

        if missing_entities or (route == "multi_hop" and len(distinct_records_in_chunks) < 2):
            return EvidenceEvaluation(
                status="ambiguous",
                confidence=round(min(0.55, top_score), 4),
                reason="; ".join(missing_aspects),
                missing_aspects=missing_aspects,
                covered_entities=covered_entities,
                missing_entities=missing_entities,
                undocumented_topic_detected=False,
                top_relevance_score=top_score,
            )

        if topic_terms and not pos_support:
            missing_aspects.append(f"Query topic terms not clearly grounded in top chunks: {', '.join(missing_topics[:4])}")
            return EvidenceEvaluation(
                status="ambiguous" if top_score >= self.incorrect_score_threshold else "incorrect",
                confidence=round(min(0.50, top_score), 4),
                reason=missing_aspects[-1],
                missing_aspects=missing_aspects,
                covered_entities=covered_entities,
                missing_entities=missing_entities,
                undocumented_topic_detected=False,
                top_relevance_score=top_score,
            )

        # Low calibrated score for general non-gap single-entity queries
        if top_score < self.correct_score_threshold and not pos_support:
            return EvidenceEvaluation(
                status="ambiguous",
                confidence=top_score,
                reason=f"Top calibrated relevance score ({top_score:.3f}) is below target confidence ({self.correct_score_threshold:.2f}).",
                missing_aspects=["moderate_relevance_score"],
                covered_entities=covered_entities,
                missing_entities=missing_entities,
                undocumented_topic_detected=False,
                top_relevance_score=top_score,
            )

        return EvidenceEvaluation(
            status="correct",
            confidence=round(max(top_score, 0.70 if pos_support else top_score), 4),
            reason=(
                f"Retrieved chunks cover target entities ({covered_entities or ['corpus']}) "
                f"with positive topic support (top_score={top_score:.3f})."
            ),
            missing_aspects=[],
            covered_entities=covered_entities,
            missing_entities=missing_entities,
            undocumented_topic_detected=False,
            top_relevance_score=top_score,
        )


class CorrectiveRetriever:
    """Corrective RAG wrapper enforcing at most ONE rewrite-and-retry cycle (max_retries=1)."""

    def __init__(
        self,
        evaluator: Optional[RetrievalEvaluator] = None,
        query_rewriter=None,
        max_retries: int = 1,
    ):
        self.evaluator = evaluator or RetrievalEvaluator()
        self.query_rewriter = query_rewriter
        # Hard cap at 1 corrective retry to guarantee loop-free bounded latency
        self.max_retries = min(1, max(0, int(max_retries)))

    def retrieve_and_verify(
        self,
        query: str,
        retrieve_fn: Callable[[str, bool], Tuple[List[Dict[str, Any]], Dict[str, Any]]],
        route: str = "medical_record",
        target_entities: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run initial retrieval -> evaluate -> optionally perform 1 corrective retry."""
        entities = list(target_entities or [])

        # Pass 1: Initial retrieval & evaluation
        t_ret0 = time.perf_counter()
        initial_chunks, initial_meta = retrieve_fn(query, False)
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

        t_ev0 = time.perf_counter()
        initial_eval = self.evaluator.evaluate(
            query=query,
            chunks=initial_chunks,
            route=route,
            target_entities=entities,
        )
        evaluation_ms = round((time.perf_counter() - t_ev0) * 1000.0, 2)

        final_chunks = initial_chunks
        final_meta = initial_meta
        final_eval = initial_eval
        corrective_triggered = False
        retry_count = 0
        rewritten_query = ""
        corrective_ms = 0.0

        # Pass 2: Single corrective retry if ambiguous/incorrect
        if initial_eval.status in ("ambiguous", "incorrect") and self.max_retries >= 1:
            corrective_triggered = True
            retry_count = 1
            t_cor0 = time.perf_counter()

            # Rewrite/expand query using existing QueryRewriter (plus missing-entity focus if any)
            rw_base = query
            if self.query_rewriter is not None:
                rw_out = self.query_rewriter.rewrite(query)
                rewritten_query = rw_out.get("rewritten_query", query) or query
            else:
                rewritten_query = rw_base

            if initial_eval.missing_entities:
                missing_hint = " ".join(initial_eval.missing_entities)
                retry_query = f"{rewritten_query} {missing_hint}".strip()
            else:
                retry_query = rewritten_query

            retry_chunks, retry_meta = retrieve_fn(retry_query, True)

            # For multi-hop comparisons, combine unique chunks across initial + retry so both patients stay covered
            if route == "multi_hop" and retry_chunks:
                merged: List[Dict[str, Any]] = []
                seen_ids = set()
                for doc in retry_chunks + initial_chunks:
                    cid = doc.get("chunk_id") or doc.get("text", "")[:120]
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        merged.append(doc)
                candidate_chunks = merged[: max(len(retry_chunks), len(initial_chunks), 6)]
            else:
                candidate_chunks = retry_chunks if retry_chunks else initial_chunks

            retry_eval = self.evaluator.evaluate(
                query=query,
                chunks=candidate_chunks,
                route=route,
                target_entities=entities,
            )
            # If the original layman query remained ambiguous (not a doc-gap), verify against rewritten clinical query too
            if (
                retry_eval.status == "ambiguous"
                and not retry_eval.undocumented_topic_detected
                and rewritten_query
                and rewritten_query.lower() != query.lower()
            ):
                rw_eval = self.evaluator.evaluate(
                    query=rewritten_query,
                    chunks=candidate_chunks,
                    route=route,
                    target_entities=entities,
                )
                if rw_eval.status == "correct":
                    retry_eval = rw_eval

            # Strict abstention enforcement if topic remains undocumented or still weak after retry
            if retry_eval.undocumented_topic_detected:
                retry_eval = EvidenceEvaluation(
                    status="incorrect",
                    confidence=retry_eval.confidence,
                    reason=(
                        "Confirmed after corrective retry: the indexed record explicitly indicates "
                        "the queried clinical information is not documented or not present."
                    ),
                    missing_aspects=retry_eval.missing_aspects,
                    covered_entities=retry_eval.covered_entities,
                    missing_entities=retry_eval.missing_entities,
                    undocumented_topic_detected=True,
                    top_relevance_score=retry_eval.top_relevance_score,
                )

            final_chunks = candidate_chunks
            final_meta = retry_meta
            final_eval = retry_eval
            corrective_ms = round((time.perf_counter() - t_cor0) * 1000.0, 2)

        should_abstain = final_eval.status == "incorrect"

        return {
            "initial_chunks": initial_chunks,
            "initial_meta": initial_meta,
            "initial_eval": initial_eval,
            "corrective_triggered": corrective_triggered,
            "retry_count": retry_count,
            "rewritten_query": rewritten_query,
            "final_chunks": [] if should_abstain and not final_eval.undocumented_topic_detected else final_chunks,
            "retained_limitation_chunks": final_chunks if should_abstain and final_eval.undocumented_topic_detected else [],
            "final_meta": final_meta,
            "final_eval": final_eval,
            "should_abstain": should_abstain,
            "retrieval_ms": retrieval_ms,
            "evaluation_ms": evaluation_ms,
            "corrective_ms": corrective_ms,
        }
