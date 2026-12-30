"""
Tool Registry & Argument Schema Validation for Day 10 Agentic RAG.

Exposes OpenAI-compatible JSON tool schemas, validates tool names and parameters
before execution, isolates tool execution failures, and records full call telemetry.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.reliability import RAGTimeoutError, run_with_timeout

_PATIENT_ID_RE = re.compile(r"^SYN-\d{3}$", re.IGNORECASE)


class ToolValidationError(ValueError):
    """Raised when a tool name or argument fails schema validation."""


@dataclass
class ToolSpec:
    """Registered tool definition with handler and OpenAI-style JSON schema."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]
    allowed_args: Tuple[str, ...]
    required_args: Tuple[str, ...] = ("query",)

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _default_schemas() -> Dict[str, Dict[str, Any]]:
    return {
        "vector_search": {
            "description": (
                "Dense semantic embedding search over clinical documents. Best for symptom "
                "paraphrases or conceptual phrasing where exact keywords may differ."
            ),
            "allowed_args": ("query", "top_k", "patient_id", "authorized_patient_ids"),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clinical search query."},
                    "top_k": {"type": ["integer"], "minimum": 1, "maximum": 20, "default": 5},
                    "patient_id": {"type": ["string", "null"], "description": "Optional patient ID like SYN-001."},
                    "authorized_patient_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
        "bm25_search": {
            "description": (
                "Sparse lexical Okapi BM25 search. Best for exact IDs, drug names, dosages, "
                "test codes, or verbatim alphanumeric codes."
            ),
            "allowed_args": ("query", "top_k", "patient_id", "authorized_patient_ids"),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Exact keyword/code clinical query."},
                    "top_k": {"type": ["integer"], "minimum": 1, "maximum": 20, "default": 5},
                    "patient_id": {"type": ["string", "null"], "description": "Optional patient ID like SYN-001."},
                    "authorized_patient_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
        "hybrid_search": {
            "description": (
                "Hybrid Dense + BM25 search fused with RRF and Cross-Encoder reranking. "
                "Default general-purpose high-accuracy tool for single-patient records, labs, and abstention verification."
            ),
            "allowed_args": ("query", "top_k", "patient_id", "authorized_patient_ids"),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clinical question or search phrase."},
                    "top_k": {"type": ["integer"], "minimum": 1, "maximum": 20, "default": 5},
                    "patient_id": {"type": ["string", "null"], "description": "Optional patient ID like SYN-001."},
                    "authorized_patient_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
        "graph_search": {
            "description": (
                "Structured Medical Knowledge Graph Cypher traversal over Patient->Report->"
                "Test/Finding/Organism/Medication relationships. Best for cross-patient rankings "
                "(highest/lowest), multi-patient comparisons, organisms, and medication lists."
            ),
            "allowed_args": ("query", "patient_id", "authorized_patient_ids"),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Graph relationship or comparison query."},
                    "patient_id": {"type": ["string", "null"], "description": "Optional single patient ID filter like SYN-002."},
                    "authorized_patient_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
    }


class ToolRegistry:
    """Validates schemas and executes registered Day 10 retrieval tools safely."""

    def __init__(self, handlers: Optional[Dict[str, Callable[..., Any]]] = None):
        self._tools: Dict[str, ToolSpec] = {}
        self.call_history: List[Dict[str, Any]] = []
        if handlers:
            self.register_default_tools(handlers)

    def register_tool(self, spec: ToolSpec):
        self._tools[spec.name] = spec

    def register_default_tools(self, handlers: Dict[str, Callable[..., Any]]):
        schemas = _default_schemas()
        for name, meta in schemas.items():
            if name not in handlers:
                continue
            self.register_tool(
                ToolSpec(
                    name=name,
                    description=meta["description"],
                    parameters=meta["parameters"],
                    handler=handlers[name],
                    allowed_args=meta["allowed_args"],
                )
            )

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_openai_schemas(self) -> List[Dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def validate_args(self, tool_name: str, raw_args: Any) -> Dict[str, Any]:
        """Validate tool name and sanitize arguments against schema constraints."""
        if tool_name not in self._tools:
            raise ToolValidationError(
                f"Unknown tool '{tool_name}'. Allowed tools: {self.list_tool_names()}"
            )
        if not isinstance(raw_args, dict):
            raise ToolValidationError(f"Tool arguments for '{tool_name}' must be a dict.")

        spec = self._tools[tool_name]
        cleaned: Dict[str, Any] = {}

        # Validate required query
        q_val = raw_args.get("query")
        if not isinstance(q_val, str) or not q_val.strip():
            raise ToolValidationError(f"Tool '{tool_name}' requires a non-empty string 'query'.")
        q_clean = q_val.strip()
        if len(q_clean) > 2000:
            raise ToolValidationError(f"Tool '{tool_name}' query exceeds 2000 chars.")
        cleaned["query"] = q_clean

        if "top_k" in spec.allowed_args and "top_k" in raw_args and raw_args["top_k"] is not None:
            tk = raw_args["top_k"]
            if isinstance(tk, bool) or not isinstance(tk, int) or not (1 <= tk <= 20):
                raise ToolValidationError(
                    f"Tool '{tool_name}' requires integer 'top_k' in [1, 20] (got {tk!r})."
                )
            cleaned["top_k"] = tk

        if "patient_id" in spec.allowed_args and "patient_id" in raw_args:
            pid = raw_args["patient_id"]
            if pid is not None and str(pid).strip() != "":
                pid_str = str(pid).strip().upper()
                if not _PATIENT_ID_RE.match(pid_str):
                    raise ToolValidationError(
                        f"Invalid 'patient_id' format '{pid}'. Expected format SYN-XXX."
                    )
                cleaned["patient_id"] = pid_str
            else:
                cleaned["patient_id"] = None

        if "authorized_patient_ids" in spec.allowed_args and "authorized_patient_ids" in raw_args:
            raw_acl = raw_args["authorized_patient_ids"]
            if raw_acl is not None:
                if not isinstance(raw_acl, list):
                    raise ToolValidationError("authorized_patient_ids must be a list or null.")
                norm_acl: List[str] = []
                for item in raw_acl:
                    s = str(item or "").strip().upper()
                    if not _PATIENT_ID_RE.match(s):
                        raise ToolValidationError(
                            f"Invalid ACL patient ID '{item}'. Expected format SYN-XXX."
                        )
                    if s not in norm_acl:
                        norm_acl.append(s)
                cleaned["authorized_patient_ids"] = norm_acl
            else:
                cleaned["authorized_patient_ids"] = None

        return cleaned

    def execute(self, tool_name: str, raw_args: Dict[str, Any], timeout_s: float = 15.0) -> Dict[str, Any]:
        """Validate arguments, invoke tool handler under timeout guard, and return execution record."""
        validated = self.validate_args(tool_name, raw_args)
        spec = self._tools[tool_name]

        t0 = time.perf_counter()
        status = "ok"
        error_msg = None
        documents: List[Dict[str, Any]] = []
        raw_result: Any = None

        try:
            raw_result = run_with_timeout(spec.handler, timeout_s, **validated)
            if tool_name == "graph_search" and isinstance(raw_result, dict):
                documents = list(raw_result.get("graph_documents", []))
            elif isinstance(raw_result, list):
                documents = list(raw_result)
        except PermissionError as exc:
            status = "access_denied"
            error_msg = f"PermissionError: {exc}"
        except RAGTimeoutError as exc:
            status = "timeout"
            error_msg = f"RAGTimeoutError: {exc}"
        except Exception as exc:
            status = "error"
            error_msg = f"{type(exc).__name__}: {exc}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record = {
            "tool_name": tool_name,
            "arguments": validated,
            "latency_ms": latency_ms,
            "result_count": len(documents),
            "status": status,
            "error": error_msg,
        }
        self.call_history.append(record)

        return {
            "record": record,
            "documents": documents,
            "raw_result": raw_result,
        }
