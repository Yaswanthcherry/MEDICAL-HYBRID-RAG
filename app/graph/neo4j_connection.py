"""
Neo4j Connection & Graceful Fallback Manager (Day 9).

Loads NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD from environment / .env
and exposes safe connectivity checks + parameterized Cypher execution that degrade
cleanly to local JSON snapshot mode when Neo4j is unconfigured or unreachable.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()


def _mask_uri(uri: str) -> str:
    if not uri:
        return ""
    try:
        parsed = urlparse(uri)
        host = parsed.hostname or ""
        if len(host) > 12:
            host = f"{host[:6]}...{host[-6:]}"
        return f"{parsed.scheme}://{host}" if parsed.scheme else host
    except Exception:
        return "configured"


class Neo4jConnection:
    """Thread-safe lazy Neo4j driver wrapper with graceful offline handling."""

    def __init__(
        self,
        uri: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        load_dotenv()
        self.uri = (uri if uri is not None else os.getenv("NEO4J_URI", "")).strip()
        self.username = (username if username is not None else os.getenv("NEO4J_USERNAME", "neo4j")).strip() or "neo4j"
        self.password = (password if password is not None else os.getenv("NEO4J_PASSWORD", "")).strip()
        self.database = (database if database is not None else os.getenv("NEO4J_DATABASE", "")).strip() or None
        self._driver = None
        self._last_error: Optional[str] = None

    def is_configured(self) -> bool:
        return bool(self.uri and self.password)

    def get_driver(self):
        """Return a cached Neo4j Driver if configured and driver package is available."""
        if not self.is_configured():
            self._last_error = "NEO4J_URI / NEO4J_PASSWORD not configured in environment."
            return None
        if self._driver is not None:
            return self._driver
        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                connection_timeout=5.0,
                max_connection_pool_size=20,
                connection_acquisition_timeout=5.0,
                max_transaction_retry_time=5.0,
            )
            self._last_error = None
            return self._driver
        except Exception as exc:
            self._last_error = str(exc)
            self._driver = None
            return None

    def test_connection(self) -> Dict[str, Any]:
        """Probe Neo4j connectivity safely without raising exceptions."""
        if not self.is_configured():
            return {
                "available": False,
                "configured": False,
                "mode": "snapshot_fallback",
                "uri_masked": "",
                "error": "Neo4j credentials not set (using local JSON graph snapshot fallback).",
            }

        driver = self.get_driver()
        if driver is None:
            return {
                "available": False,
                "configured": True,
                "mode": "snapshot_fallback",
                "uri_masked": _mask_uri(self.uri),
                "error": self._last_error or "Failed to initialize Neo4j driver.",
            }

        try:
            driver.verify_connectivity()
            kwargs = {"database": self.database} if self.database else {}
            with driver.session(**kwargs) as session:
                res = session.run("RETURN 1 AS ok").single()
                ok_val = bool(res and res.get("ok") == 1)
            return {
                "available": ok_val,
                "configured": True,
                "mode": "neo4j" if ok_val else "snapshot_fallback",
                "uri_masked": _mask_uri(self.uri),
                "error": None if ok_val else "Connectivity verification returned unexpected result.",
            }
        except Exception as exc:
            self._last_error = str(exc)
            return {
                "available": False,
                "configured": True,
                "mode": "snapshot_fallback",
                "uri_masked": _mask_uri(self.uri),
                "error": str(exc),
            }

    def is_available(self) -> bool:
        return bool(self.test_connection().get("available", False))

    def run_cypher(
        self,
        cypher: str,
        params: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
    ) -> List[Dict[str, Any]]:
        """Execute a parameterized Cypher query and return list of record dicts."""
        driver = self.get_driver()
        if driver is None:
            if raise_on_error:
                raise RuntimeError(self._last_error or "Neo4j driver unavailable.")
            return []
        try:
            kwargs = {"database": self.database} if self.database else {}
            with driver.session(**kwargs) as session:
                result = session.run(cypher, parameters=params or {})
                return [record.data() for record in result]
        except Exception as exc:
            self._last_error = str(exc)
            if raise_on_error:
                raise
            return []

    def close(self):
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
