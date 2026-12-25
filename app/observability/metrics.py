"""
Production LLMOps Metrics Aggregator (Day 19).

Aggregates PHI-safe request traces & tool events from `RequestTracer` (and optional
JSONL backfill) into rolling P50/P95/P99 latencies, throughput (req/sec), error rate,
token usage & estimated cost, tool/MCP success rate, and Day 16 `parse_mode` mix.
"""
from __future__ import annotations

from typing import Any, Dict, List

from monitoring.rag_logger import _percentile

from .tracer import CANONICAL_SPANS, RequestTracer


class MetricsAggregator:
    """Computes live operational SLA and cost metrics over `RequestTracer` history."""

    def __init__(self, tracer: RequestTracer):
        self.tracer = tracer

    def summarize(self) -> Dict[str, Any]:
        traces = self.tracer.get_all_traces()
        tool_events = self.tracer.get_all_tool_events()

        total_requests = len(traces)
        latencies = [float(t.get("duration_ms", 0.0)) for t in traces]
        p50 = _percentile(latencies, 50.0)
        p95 = _percentile(latencies, 95.0)
        p99 = _percentile(latencies, 99.0)
        avg_ms = round(sum(latencies) / total_requests, 2) if total_requests else 0.0

        error_statuses = {"error", "failed", "degraded", "timeout"}
        error_count = sum(
            1 for t in traces if str(t.get("status", "")).lower() in error_statuses or bool(t.get("error_type"))
        )
        error_rate_pct = round(100.0 * error_count / total_requests, 2) if total_requests else 0.0

        # Throughput across observed request window (requests / wall span, floor >= sum duration)
        if total_requests >= 2:
            ts_list = [float(t.get("ts_epoch", 0.0)) for t in traces if t.get("ts_epoch")]
            wall_s = max((max(ts_list) - min(ts_list)) if len(ts_list) >= 2 else 0.0, sum(latencies) / 1000.0, 0.001)
            throughput_rps = round(total_requests / wall_s, 3)
        elif total_requests == 1:
            throughput_rps = round(1000.0 / max(1.0, latencies[0]), 3)
        else:
            throughput_rps = 0.0

        in_tokens = sum(int(t.get("input_tokens", 0) or 0) for t in traces)
        out_tokens = sum(int(t.get("output_tokens", 0) or 0) for t in traces)
        total_tokens = in_tokens + out_tokens
        total_cost = round(sum(float(t.get("estimated_cost_usd", 0.0) or 0.0) for t in traces), 6)
        avg_cost = round(total_cost / total_requests, 6) if total_requests else 0.0

        parse_mode_counts: Dict[str, int] = {
            "llm_structured": 0,
            "repaired_json": 0,
            "deterministic_fallback": 0,
            "short_circuit_abstention": 0,
            "unstructured": 0,
        }
        for t in traces:
            pm = t.get("parse_mode") or "unstructured"
            parse_mode_counts[pm] = parse_mode_counts.get(pm, 0) + 1

        span_totals: Dict[str, List[float]] = {s: [] for s in CANONICAL_SPANS}
        for t in traces:
            for sname, val in (t.get("span_timings_ms") or {}).items():
                span_totals.setdefault(sname, []).append(float(val))
        span_avg_ms = {
            k: round(sum(v) / len(v), 2) if v else 0.0
            for k, v in span_totals.items()
        }

        tool_total = len(tool_events)
        tool_ok = sum(1 for ev in tool_events if str(ev.get("status", "")).lower() in ("ok", "abstained"))
        tool_success_rate_pct = round(100.0 * tool_ok / tool_total, 2) if tool_total else 100.0

        cache_hits = sum(1 for t in traces if t.get("cache_hit"))
        cache_hit_rate_pct = round(100.0 * cache_hits / total_requests, 2) if total_requests else 0.0

        return {
            "total_requests": total_requests,
            "error_count": error_count,
            "error_rate_pct": error_rate_pct,
            "latency_ms": {
                "avg": avg_ms,
                "p50": p50,
                "p95": p95,
                "p99": p99,
            },
            "throughput_rps": throughput_rps,
            "tokens": {
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "total_tokens": total_tokens,
            },
            "estimated_cost_usd": {
                "total": total_cost,
                "avg_per_request": avg_cost,
            },
            "cache_hit_rate_pct": cache_hit_rate_pct,
            "parse_mode_distribution": parse_mode_counts,
            "span_avg_ms": span_avg_ms,
            "tool_mcp_calls": tool_total,
            "tool_mcp_success_rate_pct": tool_success_rate_pct,
            "prompt_version": self.tracer.prompt_version,
            "hooks": self.tracer.hooks_status(),
        }
