"""Day 15 Model Context Protocol (MCP) Server & Client package for Medical Hybrid RAG."""
from __future__ import annotations

import os
import sys

_MCP_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_DIR = os.path.abspath(os.path.join(_MCP_PKG_DIR, ".."))
_ROOT_DIR = os.path.abspath(os.path.join(_APP_DIR, ".."))


def ensure_mcp_sdk_loaded() -> None:
    """
    Guarantee PyPI `mcp` SDK resolves ahead of local `app/mcp` when `app/` is on sys.path.
    """
    loaded = sys.modules.get("mcp")
    loaded_file = getattr(loaded, "__file__", "") or ""
    if loaded is not None and os.path.abspath(loaded_file).startswith(_MCP_PKG_DIR):
        for k in [name for name in list(sys.modules) if name == "mcp" or name.startswith("mcp.")]:
            sys.modules.pop(k, None)

    removed_app = False
    norm_app = os.path.normcase(os.path.abspath(_APP_DIR))
    new_path = []
    for entry in sys.path:
        if entry and os.path.normcase(os.path.abspath(entry)) == norm_app:
            removed_app = True
            continue
        new_path.append(entry)
    sys.path[:] = new_path

    import mcp  # noqa: F401
    import mcp.client.stdio  # noqa: F401
    import mcp.server  # noqa: F401
    import mcp.types  # noqa: F401

    if _ROOT_DIR not in sys.path:
        sys.path.insert(0, _ROOT_DIR)
    if removed_app or _APP_DIR not in sys.path:
        sys.path.append(_APP_DIR)


ensure_mcp_sdk_loaded()

from .medical_mcp_client import MedicalMCPClient  # noqa: E402
from .medical_mcp_server import (  # noqa: E402
    SERVER_NAME,
    create_medical_mcp_server,
    get_report_details,
    get_report_test_results,
    search_medical_reports,
)

__all__ = [
    "MedicalMCPClient",
    "SERVER_NAME",
    "create_medical_mcp_server",
    "ensure_mcp_sdk_loaded",
    "get_report_details",
    "get_report_test_results",
    "search_medical_reports",
]
