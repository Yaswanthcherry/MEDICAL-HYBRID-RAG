"""
Offline Day 27 Advanced LLM Engineering & Inference Optimization Tests:
1. InferenceConfig (temperature, top_p, max_tokens, seed, stop, tier) & KV system/user split
2. Transient 429/timeout fallback rotation + streaming TTFT/TPS capture on GroqLLM
3. Zero-retry ACL short-circuit in structured repair + bounded evidence_context + token sum
4. SSE POST /query/stream endpoint, streaming_metrics telemetry & ACL cache isolation
"""
from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_TESTS_DIR, ".."))
_APP_DIR = os.path.join(_ROOT_DIR, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from agents.analysis_agent import REPAIR_PROMPT_TEMPLATE  # noqa: E402
from llm.groq_llm import GroqLLM, inference_profile_for_tier  # noqa: E402
from orchestration.structured_output import parse_and_validate_clinical_output  # noqa: E402
from rag.prompt import SYSTEM_PROMPT, build_messages  # noqa: E402
from services.async_rag import create_app  # noqa: E402


class _FakeGroqCompletions:
    def __init__(self, fail_first_with: str = "", stream_chunks=None):
        self.fail_first_with = fail_first_with
        self.stream_chunks = stream_chunks or ["Patient ", "SYN-001 ", "HbA1c ", "is 6.0%."]
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_first_with and len(self.calls) == 1:
            raise RuntimeError(self.fail_first_with)
        if kwargs.get("stream"):
            def _iter():
                for ch in self.stream_chunks:
                    time.sleep(0.005)
                    yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=ch))])
            return _iter()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="SYN-001 HbA1c is 6.0%."))],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=11, total_tokens=53),
        )


def _make_fake_groq(fail_first_with: str = "") -> tuple[GroqLLM, _FakeGroqCompletions]:
    llm = GroqLLM(api_key="fake-key", model="qwen/qwen3.8-27b")
    comp = _FakeGroqCompletions(fail_first_with=fail_first_with)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    return llm, comp


def test_inference_config_kv_messages_and_transient_fallback() -> None:
    fast_cfg = inference_profile_for_tier("fast", seed=7, stop=["END"])
    assert fast_cfg.temperature == 0.0
    assert fast_cfg.max_tokens == 256
    assert fast_cfg.seed == 7
    assert fast_cfg.stop == ["END"]

    synth_cfg = inference_profile_for_tier("synthesis", system_prompt=SYSTEM_PROMPT)
    assert synth_cfg.temperature == 0.1

    sys_p, usr_p = build_messages(
        "What is SYN-001's HbA1c?",
        [{"document_id": "SYN-001", "section": "Labs", "text": "HbA1c: 6.0%"}],
    )
    assert sys_p == SYSTEM_PROMPT
    assert "HbA1c: 6.0%" in usr_p
    assert SYSTEM_PROMPT not in usr_p

    # Simulate transient 429 rate-limit on primary model -> fallback rotation without corrupting primary
    llm, comp = _make_fake_groq(fail_first_with="Error 429 rate limit exceeded")
    ans = llm.generate(usr_p, inference_config=inference_profile_for_tier("synthesis", system_prompt=sys_p, seed=42))
    assert "6.0%" in ans
    assert len(comp.calls) == 2
    assert comp.calls[0]["messages"][0]["role"] == "system"
    assert comp.calls[0]["messages"][1]["role"] == "user"
    assert comp.calls[0]["seed"] == 42
    assert llm.last_fallback_used is True
    assert llm.last_model_used != "qwen/qwen3.8-27b"
    assert llm.model == "qwen/qwen3.8-27b"

    # Streaming captures TTFT & TPS metrics
    llm_s, _ = _make_fake_groq()
    chunks = list(llm_s.stream(usr_p, inference_config=synth_cfg))
    assert "".join(chunks) == "Patient SYN-001 HbA1c is 6.0%."
    assert llm_s.last_stream_metrics["ttft_ms"] >= 0.0
    assert llm_s.last_stream_metrics["tokens_per_sec"] > 0.0
    assert llm_s.last_stream_metrics["chunk_count"] == 4


def test_acl_leak_skips_repair_calls_and_evidence_in_repair_template() -> None:
    assert "{evidence_context}" in REPAIR_PROMPT_TEMPLATE

    repair_calls = {"count": 0}

    def _counting_repair(_bad, _errs):
        repair_calls["count"] += 1
        return "{}"

    bad_acl_json = json.dumps({
        "status": "ok",
        "patient_ids": ["SYN-002"],
        "summary": "LVEF is 58%.",
        "findings": [],
        "citations": [],
        "missing_evidence": [],
        "conflicts": [],
        "confidence": 0.9,
        "requires_human_review": False,
    })
    res = parse_and_validate_clinical_output(
        bad_acl_json,
        expected_patient_ids=["SYN-001"],
        authorized_patient_ids=["SYN-001"],
        retrieved_documents=[{"document_id": "SYN-001", "section": "Labs", "text": "HbA1c: 6.0%."}],
        llm_repair_fn=_counting_repair,
        max_retries=2,
    )
    assert repair_calls["count"] == 0
    assert res["used_fallback"] is True
    assert "SYN-002" not in res["structured_output"]["patient_ids"]


def test_multi_call_token_summing_and_sse_streaming_endpoint(offline_pipeline) -> None:
    # Multi-call token accumulation across rewriter + generation
    res_rw = offline_pipeline.run_with_details(
        "What is SYN-001's HbA1c?",
        use_rewriter=True,
        use_cache=False,
        authorized_patient_ids=["SYN-001"],
        inference_tier="synthesis",
        temperature=0.05,
        seed=11,
    )
    assert res_rw["token_usage"]["total_tokens"] > 0
    assert res_rw["trace"]["model_tier"] == "synthesis"

    app = create_app(pipeline=offline_pipeline)
    with TestClient(app) as client:
        # 1. Valid SSE streaming request
        with client.stream(
            "POST",
            "/query/stream",
            json={
                "query": "What is SYN-001's HbA1c?",
                "authorized_patient_ids": ["SYN-001"],
                "inference_tier": "synthesis",
                "use_cache": False,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            raw_sse = resp.read().decode("utf-8")

        assert "event: metadata" in raw_sse
        assert "event: token" in raw_sse
        assert "event: done" in raw_sse
        assert "6.0%" in raw_sse

        # Parse done payload
        done_line = [ln for ln in raw_sse.splitlines() if ln.startswith("data:")][-1]
        done_payload = json.loads(done_line.replace("data:", "", 1).strip())
        assert done_payload["status"] == "ok"
        assert done_payload["ttft_ms"] >= 0.0
        assert done_payload["tokens_per_sec"] >= 0.0
        assert done_payload["model_tier"] == "synthesis"

        # 2. Cross-patient ACL blocked cleanly via /query/stream
        with client.stream(
            "POST",
            "/query/stream",
            json={
                "query": "What is SYN-002's LVEF?",
                "authorized_patient_ids": ["SYN-001"],
                "use_cache": False,
            },
        ) as resp_acl:
            assert resp_acl.status_code == 200
            acl_sse = resp_acl.read().decode("utf-8")
        assert "security_blocked" in acl_sse
        assert "58%" not in acl_sse

        # 3. Metrics endpoint exposes Day 27 streaming_metrics
        m_resp = client.get("/observability/metrics")
        assert m_resp.status_code == 200
        s_metrics = m_resp.json()["streaming_metrics"]
        assert s_metrics["streamed_requests"] >= 1
        assert s_metrics["avg_ttft_ms"] >= 0.0
