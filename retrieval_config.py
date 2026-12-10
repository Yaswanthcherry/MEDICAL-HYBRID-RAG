"""
Root re-export of centralized retrieval configuration.
"""
from __future__ import annotations

import os
import sys

_APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from retrieval.retrieval_config import (  # noqa: E402
    MODE_ALIASES,
    RETRIEVAL_CONFIG,
    RetrievalConfig,
    RetrievalMode,
    VALID_RETRIEVAL_MODES,
    normalize_retrieval_mode,
)

__all__ = [
    "RetrievalConfig",
    "RetrievalMode",
    "RETRIEVAL_CONFIG",
    "VALID_RETRIEVAL_MODES",
    "MODE_ALIASES",
    "normalize_retrieval_mode",
]
