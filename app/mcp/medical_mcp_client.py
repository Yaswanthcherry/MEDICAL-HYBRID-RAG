"""
MCP Client & Schema/Audit Wrapper for Medical Hybrid RAG (Day 15).

Connects to `app/mcp/medical_mcp_server.py` over `stdio` transport using the
official `mcp` SDK (`stdio_client` + `ClientSession`), validates discovered
tool schemas, enforces call timeouts, handles errors gracefully, and records
structured audit/trace entries for Developer Inspection and benchmarking.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

_MCP_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.abspath(os.path.join(_MCP_DIR, ".."))
_ROOT_DIR = os.path.abspath(os.path.join(_APP_DIR, ".."))
_norm_app = os.path.normcase(os.path.abspath(_APP_DIR))
_existing_mcp = sys.modules.get("mcp")
if _existing_mcp is not None and os.path.abspath(getattr(_existing_mcp, "__file__", "") or "").startswith(_MCP_DIR):
    for _k in [n for n in list(sys.modules) if n == "mcp" or n.startswith("mcp.")]:
        sys.modules.pop(_k, None)
sys.path[:] = [e for e in sys.path if not (e and os.path.normcase(os.path.abspath(e)) == _norm_app)]

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)

DEFAULT_SERVER_PATH = os.path.join(_MCP_DIR, "medical_mcp_server.py")

EXPECTED_MCP_TOOLS = {
    "search_medical_reports": ("query",),
    "get_report_details": ("report_id",),
    "get_report_test_results": ("report_id",),
}


def _extract_tool_payload(call_result: Any) -> Dict[str, Any]:
    """Decode JSON/structured content returned by MCP `ClientSession.call_tool`."""
    is_err = bool(getattr(call_result, "is_error", getattr(call_result, "isError", False)))
    structured = getattr(call_result, "structured_content", None)
    if structured is None:
        structured = getattr(call_result, "structuredContent", None)
    if isinstance(structured, dict):
        if list(structured.keys()) == ["result"] and isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    content_items = getattr(call_result, "content", None) or []
    texts: List[str] = []
    for item in content_items:
        txt = getattr(item, "text", None)
        if txt:
            texts.append(txt)
    joined = "\n".join(texts).strip()
    if not joined:
        return {"status": "empty", "isError": is_err}
    try:
        parsed = json.loads(joined)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        return {"raw_text": joined, "isError": is_err}


class _ConnectedMCPSession:
    """Active MCP ClientSession handle with schema validation and audit logging."""

    def __init__(self, session: ClientSession, audit_log: List[Dict[str, Any]]):
        self._session = session
        self.audit_log = audit_log
        self.discovered_tools: List[Dict[str, Any]] = []

    async def list_tools(self, timeout_seconds: float = 30.0) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        resp = await asyncio.wait_for(self._session.list_tools(), timeout=timeout_seconds)
        tools_out: List[Dict[str, Any]] = []
        for tool in getattr(resp, "tools", []) or []:
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
            props = list((schema.get("properties") or {}).keys())
            required = list(schema.get("required") or [])
            expected_req = list(EXPECTED_MCP_TOOLS.get(tool.name, ()))
            schema_valid = all(req in props for req in expected_req)
            tools_out.append({
                "name": tool.name,
                "description": getattr(tool, "description", ""),
                "properties": props,
                "required": required,
                "schema_valid": schema_valid,
                "input_schema": schema,
            })

        self.discovered_tools = tools_out
        self.audit_log.append({
            "event": "list_tools",
            "tool_count": len(tools_out),
            "tools": [t["name"] for t in tools_out],
            "all_schemas_valid": all(t["schema_valid"] for t in tools_out),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "status": "ok",
        })
        return tools_out

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 90.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        args = dict(arguments or {})
        if not self.discovered_tools:
            await self.list_tools()

        known = {t["name"]: t for t in self.discovered_tools}
        if tool_name not in known:
            err_payload = {
                "tool": tool_name,
                "status": "client_rejected",
                "error_code": "UNKNOWN_MCP_TOOL",
                "message": f"Tool '{tool_name}' is not advertised by the MCP server ({sorted(known.keys())}).",
            }
            self.audit_log.append({
                "event": "call_tool",
                "tool_name": tool_name,
                "arguments": args,
                "status": "client_rejected",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": err_payload["message"],
            })
            return err_payload

        try:
            res = await asyncio.wait_for(
                self._session.call_tool(tool_name, args),
                timeout=timeout_seconds,
            )
            payload = _extract_tool_payload(res)
            is_err = bool(getattr(res, "is_error", getattr(res, "isError", False)))
            status = payload.get("status") or ("error" if is_err else "ok")
        except asyncio.TimeoutError:
            payload = {
                "tool": tool_name,
                "status": "timeout",
                "error_code": "MCP_CALL_TIMEOUT",
                "message": f"MCP tool '{tool_name}' timed out after {timeout_seconds:.1f}s.",
            }
            status = "timeout"
        except Exception as exc:
            payload = {
                "tool": tool_name,
                "status": "client_error",
                "error_code": type(exc).__name__,
                "message": str(exc),
            }
            status = "client_error"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.audit_log.append({
            "event": "call_tool",
            "tool_name": tool_name,
            "arguments": {
                k: (v[:120] + "..." if isinstance(v, str) and len(v) > 120 else v)
                for k, v in args.items()
            },
            "status": status,
            "error_code": payload.get("error_code"),
            "latency_ms": latency_ms,
        })
        return payload


class MedicalMCPClient:
    """Async + sync stdio MCP client connecting to `medical_mcp_server.py`."""

    def __init__(
        self,
        python_executable: Optional[str] = None,
        server_path: str = DEFAULT_SERVER_PATH,
    ):
        self.python_executable = python_executable or sys.executable
        self.server_path = os.path.abspath(server_path)
        self.audit_log: List[Dict[str, Any]] = []

    def _server_params(self) -> StdioServerParameters:
        # Pass a minimal, safe environment without duplicating unused API credentials
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": os.environ.get("TEMP", ""),
            "TMP": os.environ.get("TMP", ""),
            "USERPROFILE": os.environ.get("USERPROFILE", ""),
            "HOME": os.environ.get("HOME", ""),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TQDM_DISABLE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        # Only forward non-empty Neo4j vars if user explicitly configured Neo4j;
        # raw credentials are never returned by MCP tools.
        for env_key in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "HF_HOME", "TORCH_HOME"):
            if os.environ.get(env_key):
                safe_env[env_key] = os.environ[env_key]

        return StdioServerParameters(
            command=self.python_executable,
            args=[self.server_path],
            env=safe_env,
        )

    @asynccontextmanager
    async def session(self, init_timeout: float = 20.0):
        """Open a single persistent `stdio` MCP subprocess session."""
        params = self._server_params()
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as mcp_session:
                await asyncio.wait_for(mcp_session.initialize(), timeout=init_timeout)
                yield _ConnectedMCPSession(mcp_session, self.audit_log)

    async def discover_tools(self, timeout_seconds: float = 30.0) -> List[Dict[str, Any]]:
        async with self.session() as conn:
            return await conn.list_tools(timeout_seconds=timeout_seconds)

    async def invoke_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 90.0,
    ) -> Dict[str, Any]:
        async with self.session() as conn:
            return await conn.call_tool(tool_name, arguments=arguments, timeout_seconds=timeout_seconds)

    def discover_tools_sync(self, timeout_seconds: float = 30.0) -> List[Dict[str, Any]]:
        return asyncio.run(self.discover_tools(timeout_seconds=timeout_seconds))

    def invoke_tool_sync(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 90.0,
    ) -> Dict[str, Any]:
        return asyncio.run(
            self.invoke_tool(tool_name, arguments=arguments, timeout_seconds=timeout_seconds)
        )
