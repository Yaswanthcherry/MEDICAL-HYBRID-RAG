"""
Day 23 Cloud Readiness Verification Runner (`benchmark_day23_cloud_ready.py`).

Verifies Day 23 cloud-deployment configuration completely offline:
  - `VECTORSTORE_DIR` and `LOGS_DIR` environment overrides
  - `AUTO_INGEST_ON_EMPTY=true` readiness bootstrap (`/health/ready` 200)
  - Sanitized JSON HTTP `504` (`RAGTimeoutError`) & HTTP `500` handlers (`request_id`, 0 leaks)
  - `RemoteRAGClient` split UI->FastAPI bridge & `APP_ENV=production` checks
  - Blueprint/Compose config validation (`render.yaml`, `docker-compose.yml`, `.env.example`)

Saves summary to `scratch/benchmark_day23_cloud_ready.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from typing import Any, Dict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import httpx

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from observability.tracer import RequestTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from retrieval.reranker import CrossEncoderReranker  # noqa: E402
from retrieval.retrieval_config import RetrievalConfig  # noqa: E402
from services.async_rag import create_app, maybe_auto_ingest  # noqa: E402
from services.reliability import RAGTimeoutError  # noqa: E402
from services.ui_api_client import RemoteRAGClient  # noqa: E402
from vectorstore.faiss_store import FAISSVectorStore  # noqa: E402
from tests.conftest import StubCrossEncoderModel, StubGroqLLM, deterministic_stub_embed  # noqa: E402


async def verify_cloud_readiness() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        vs_dir = os.path.join(tmpdir, "vs")
        log_dir = os.path.join(tmpdir, "logs")
        os.environ["VECTORSTORE_DIR"] = vs_dir
        os.environ["LOGS_DIR"] = log_dir
        os.environ["APP_ENV"] = "production"
        os.environ["AUTO_INGEST_ON_EMPTY"] = "true"

        store = FAISSVectorStore()
        store._embed = deterministic_stub_embed  # type: ignore[method-assign]
        tracer = RequestTracer()
        pipeline = RAGPipeline(
            vector_store=store,
            llm=StubGroqLLM(),
            reranker=CrossEncoderReranker(model=StubCrossEncoderModel()),
            chunking_strategy="fixed",
            retrieval_config=RetrievalConfig(mode="hybrid_rrf_rerank", rerank_enabled=True),
            tracer=tracer,
        )
        bootstrapped = maybe_auto_ingest(
            pipeline,
            corpus_path=os.path.join(ROOT_DIR, "data", "synthetic_medical_reports.md"),
        )

        api = create_app(pipeline=pipeline, api_keys=["d23-cloud-key"], require_auth=True, rate_limit_rpm=60)

        @api.get("/_test/timeout")
        async def _timeout():
            raise RAGTimeoutError("timeout")

        @api.get("/_test/boom")
        async def _boom():
            raise RuntimeError("Traceback secret gsk_never_leak SYN-002")

        async with api.router.lifespan_context(api):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api, raise_app_exceptions=False),
                base_url="http://test",
            ) as client:
                live = await client.get("/health/live")
                ready = await client.get("/health/ready")
                t_err = await client.get("/_test/timeout", headers={"X-API-Key": "d23-cloud-key"})
                b_err = await client.get("/_test/boom", headers={"X-API-Key": "d23-cloud-key"})

        rc = RemoteRAGClient(
            base_url="https://api.example.com",
            api_key="d23-cloud-key",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"ready": True, "checks": {"vector_store": {"indexed_chunks": store.document_count}}})
                if req.url.path == "/health/ready"
                else httpx.Response(200, json={"answer": "SYN-001 HbA1c is 6.0%.", "citations": [], "trace_id": "t23"})
            ),
        )
        rc_ready = rc.check_ready()
        rc_query = rc.query(query="What is SYN-001's HbA1c?", authorized_patient_ids=["SYN-001"])

        return {
            "env_paths": {
                "vectorstore_dir_honored": store.persist_directory == vs_dir,
                "logs_dir_honored": os.path.dirname(tracer.log_path) == log_dir,
                "auto_ingest_on_empty": bootstrapped,
                "indexed_chunks": store.document_count,
            },
            "probes": {
                "health_live_status": live.status_code,
                "health_ready_status": ready.status_code,
                "app_env": ready.json().get("app_env"),
            },
            "sanitized_errors": {
                "timeout_status": t_err.status_code,
                "timeout_code": t_err.json().get("error"),
                "unhandled_status": b_err.status_code,
                "unhandled_code": b_err.json().get("error"),
                "has_request_id": str(b_err.json().get("request_id", "")).startswith("req-"),
                "secret_or_traceback_leaked": any(
                    m in b_err.text.lower() for m in ("gsk_never_leak", "traceback", "syn-002")
                ),
            },
            "remote_ui_bridge": {
                "ready_ok": rc_ready["ok"],
                "query_ok": "6.0%" in rc_query["answer"],
            },
            "deployment_artifacts_present": {
                "render_yaml": os.path.exists(os.path.join(ROOT_DIR, "render.yaml")),
                "docker_compose": os.path.exists(os.path.join(ROOT_DIR, "docker-compose.yml")),
                "dockerfile": os.path.exists(os.path.join(ROOT_DIR, "Dockerfile")),
                "env_example": os.path.exists(os.path.join(ROOT_DIR, ".env.example")),
            },
        }


def main() -> None:
    report = asyncio.run(verify_cloud_readiness())
    out_path = os.path.join(ROOT_DIR, "scratch", "benchmark_day23_cloud_ready.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
