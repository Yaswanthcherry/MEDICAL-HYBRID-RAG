"""
Agent Decision Engine (Rule-Based Baseline + Resilient LLM Tool Caller) for Day 10.

Supports:
1. Deterministic `choose_tool(question, patient_id=None)` rule engine
2. Structured JSON LLM tool caller via `GroqLLM` validated strictly against
   `ToolRegistry` schemas, falling back seamlessly to `choose_tool` on any error.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from graph.graph_retriever import GraphRetriever
from retrieval.query_rewriter import _strip_reasoning_tags
from routing.query_router import QueryRouter

from .tool_registry import ToolRegistry, ToolValidationError

_EXACT_CODE_PATTERNS = (
    r"\bexact\b",
    r"\bverbatim\b",
    r"\bdocument\s+id\b",
    r"\bmg/dl\b",
    r"\bng/l\b",
    r"\bmmol/l\b",
    r"\bamoxicillin-clavulanate\b",
    r"\batorvastatin\b",
    r"\bv4.?v6\b",
)


@dataclass
class ToolDecision:
    """Validated tool choice + arguments returned by DecisionEngine."""

    tool_name: str
    arguments: Dict[str, Any]
    source: str  # "rule_engine" | "llm_tool_calling" | "rule_fallback"
    reason: str
    fallback_triggered: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def choose_tool(
    question: str,
    patient_id: Optional[str] = None,
    default_top_k: int = 5,
) -> ToolDecision:
    """Predictable deterministic baseline mapping a query to the best retrieval tool."""
    cleaned = (question or "").strip()
    router = QueryRouter(llm=None, use_llm_fallback=False)
    route_decision = router.route(cleaned)
    entities = route_decision.target_entities
    pid = patient_id.strip().upper() if isinstance(patient_id, str) and patient_id.strip() else None
    if not pid and len(entities) == 1:
        pid = entities[0]

    # 1. General non-clinical conceptual queries -> answer directly without retrieval
    if route_decision.route == "general":
        return ToolDecision(
            tool_name="direct_answer",
            arguments={"query": cleaned},
            source="rule_engine",
            reason="General non-medical concept detected; bypassing retrieval tools.",
        )

    # 2. Knowledge Graph traversal for cross-patient ranking, comparisons, organisms, or medications
    g_analyzer = GraphRetriever()
    g_intent = g_analyzer.analyze_query(cleaned)
    if (
        g_intent["is_ranking"]
        or g_intent["is_comparison"]
        or g_intent["is_organism"]
        or g_intent["is_medication"]
    ):
        args: Dict[str, Any] = {"query": cleaned}
        if pid and len(entities) <= 1 and not g_intent["is_ranking"]:
            args["patient_id"] = pid
        else:
            args["patient_id"] = None
        return ToolDecision(
            tool_name="graph_search",
            arguments=args,
            source="rule_engine",
            reason=(
                "Relationship, ranking, comparison, organism, or medication intent detected; "
                "selecting Knowledge Graph traversal."
            ),
        )

    # 3. Exact alphanumeric/dosage/code lookup -> sparse BM25 tool
    q_low = cleaned.lower()
    if any(re.search(pat, q_low) for pat in _EXACT_CODE_PATTERNS):
        return ToolDecision(
            tool_name="bm25_search",
            arguments={"query": cleaned, "top_k": default_top_k, "patient_id": pid},
            source="rule_engine",
            reason="Exact unit/code/drug lexical pattern detected; selecting BM25 sparse search.",
        )

    # 4. Default clinical record & missing-fact verification -> Hybrid Dense + BM25 + Reranker
    return ToolDecision(
        tool_name="hybrid_search",
        arguments={"query": cleaned, "top_k": default_top_k, "patient_id": pid},
        source="rule_engine",
        reason=(
            f"Clinical/record query (route={route_decision.route}, patient_id={pid}); "
            "selecting Hybrid Dense+BM25 search with reranking."
        ),
    )


class DecisionEngine:
    """Selects retrieval tools via deterministic rules or schema-validated GroqLLM calls."""

    TOOL_CALL_PROMPT = (
        "You are an intelligent Clinical RAG Tool-Selection Agent.\n"
        "Choose the SINGLE best tool for the user's question from the registered JSON tools below, "
        'or choose "direct_answer" ONLY if the question is purely about general AI/software concepts '
        "(such as 'What is RAG?') and asks NOTHING about medical facts or patient records.\n\n"
        "Registered Tools (JSON Schemas):\n{schemas_json}\n\n"
        "Selection Guidelines:\n"
        "1. Use `graph_search` for cross-patient rankings (highest/lowest), multi-patient comparisons "
        "(e.g., comparing SYN-001 and SYN-002), isolated organisms, or medication lists.\n"
        "2. Use `hybrid_search` for single-patient lab results, clinical values (HbA1c, LVEF, troponin), "
        "vague clinical terminology, or verifying undocumented clinical gaps.\n"
        "3. Use `bm25_search` for exact IDs, units, or verbatim code lookups.\n"
        "4. Use `vector_search` for purely conceptual symptom similarity queries.\n"
        "5. Use `direct_answer` ONLY for non-medical general concepts.\n"
        "6. Never invent arguments outside each tool's schema.\n\n"
        "Respond strictly with one JSON object:\n"
        '{{"tool_name": "<tool_name_or_direct_answer>", "arguments": {{"query": "...", ...}}, "reason": "..."}}\n\n'
        "Detected patient_id scope: {patient_id}\n"
        "Question: {question}\n"
        "JSON:"
    )

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm=None,
        default_top_k: int = 5,
    ):
        self.tool_registry = tool_registry
        self.llm = llm
        self.default_top_k = default_top_k
        self._safety_router = QueryRouter(llm=None, use_llm_fallback=False)

    def decide(
        self,
        question: str,
        mode: str = "rule",
        patient_id: Optional[str] = None,
    ) -> ToolDecision:
        """Select and validate a tool call under `rule` or `llm_tool_calling` mode."""
        norm_mode = (mode or "rule").strip().lower()
        baseline = choose_tool(question, patient_id=patient_id, default_top_k=self.default_top_k)

        if norm_mode != "llm_tool_calling" or self.llm is None:
            return baseline

        # Preserve single-patient entity context if extracted cleanly
        scope_pid = baseline.arguments.get("patient_id") or patient_id
        schemas_json = json.dumps(self.tool_registry.get_openai_schemas(), indent=2)
        prompt = self.TOOL_CALL_PROMPT.format(
            schemas_json=schemas_json,
            patient_id=scope_pid or "None",
            question=(question or "").strip(),
        )

        try:
            raw = self.llm.generate(prompt)
            cleaned = _strip_reasoning_tags(raw)
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not m:
                raise ValueError("No JSON object in LLM tool selection output.")

            payload = json.loads(m.group(0))
            tool_name = str(payload.get("tool_name", "")).strip()
            raw_args = payload.get("arguments") or {"query": (question or "").strip()}
            reason = str(payload.get("reason", "LLM structured tool call selection.")).strip()

            # Clinical safety gate: never let LLM bypass retrieval for any medical/patient question
            route_check = self._safety_router.route(question)
            if tool_name == "direct_answer":
                if route_check.route != "general":
                    return ToolDecision(
                        tool_name=baseline.tool_name,
                        arguments=baseline.arguments,
                        source="rule_fallback",
                        reason=f"Clinical safety override blocked direct_answer for route={route_check.route}.",
                        fallback_triggered=True,
                    )
                return ToolDecision(
                    tool_name="direct_answer",
                    arguments={"query": (question or "").strip()},
                    source="llm_tool_calling",
                    reason=reason,
                    fallback_triggered=False,
                )

            # Ensure patient_id is preserved if baseline found a unique target and LLM omitted it
            if scope_pid and "patient_id" not in raw_args and route_check.route != "multi_hop":
                raw_args["patient_id"] = scope_pid

            validated_args = self.tool_registry.validate_args(tool_name, raw_args)
            return ToolDecision(
                tool_name=tool_name,
                arguments=validated_args,
                source="llm_tool_calling",
                reason=reason,
                fallback_triggered=False,
            )

        except (ToolValidationError, ValueError, json.JSONDecodeError, Exception) as exc:
            return ToolDecision(
                tool_name=baseline.tool_name,
                arguments=baseline.arguments,
                source="rule_fallback",
                reason=f"LLM tool-calling fallback ({type(exc).__name__}): {baseline.reason}",
                fallback_triggered=True,
            )
