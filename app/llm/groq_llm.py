"""
Groq LLM wrapper for the Medical Hybrid RAG pipeline.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional


class GroqLLM:
    """Thin wrapper around the Groq Python SDK with model discovery & fallback."""

    DEFAULT_MODEL = "qwen/qwen3.8-27b"
    FALLBACK_MODELS = [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "mixtral-8x7b-32768",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_s: float = 30.0,
        max_connections: int = 20,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_connections = max(2, int(max_connections))
        self._http_client = None
        self._client = None
        self.last_usage: Dict[str, int] = {}

    @classmethod
    def get_available_chat_models(cls, api_key: Optional[str] = None) -> List[str]:
        """Fetch list of active chat completion models for this API key."""
        key = api_key or os.getenv("GROQ_API_KEY", "")
        if not key:
            return cls.FALLBACK_MODELS
        try:
            from groq import Groq
            client = Groq(api_key=key)
            models = client.models.list().data
            chat_candidates = []
            for m in models:
                mid = m.id.lower()
                # Exclude guard and whisper models
                if "whisper" in mid or "guard" in mid:
                    continue
                chat_candidates.append(m.id)
            if chat_candidates:
                # Put qwen or llama at front if available
                chat_candidates.sort(key=lambda x: (
                    0 if "qwen" in x.lower() else
                    1 if "gpt" in x.lower() else
                    2 if "llama" in x.lower() else 3
                ))
                return chat_candidates
        except Exception:
            pass
        return cls.FALLBACK_MODELS

    @property
    def client(self):
        if self._client is None:
            try:
                from groq import Groq
            except ImportError:
                raise ImportError(
                    "groq package not found. Install with: pip install groq"
                )
            try:
                import httpx

                if self._http_client is None or self._http_client.is_closed:
                    self._http_client = httpx.Client(
                        timeout=httpx.Timeout(
                            connect=5.0,
                            read=self.timeout_s,
                            write=10.0,
                            pool=5.0,
                        ),
                        limits=httpx.Limits(
                            max_connections=self.max_connections,
                            max_keepalive_connections=min(10, self.max_connections),
                            keepalive_expiry=30.0,
                        ),
                    )
                self._client = Groq(api_key=self.api_key, http_client=self._http_client)
            except ImportError:
                self._client = Groq(api_key=self.api_key)
        return self._client

    def close(self) -> None:
        """Close pooled HTTP transport cleanly on shutdown."""
        if self._client is not None:
            try:
                close_fn = getattr(self._client, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass
            self._client = None
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def generate(self, prompt: str) -> str:
        """Send *prompt* to Groq and return the assistant message content."""
        self.last_usage = {}
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            usage = getattr(completion, "usage", None)
            self.last_usage = {
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            return completion.choices[0].message.content or ""
        except Exception as e:
            # If model not found, try fallback models
            err_str = str(e)
            if "model_not_found" in err_str or "does not exist" in err_str:
                for fb in self.FALLBACK_MODELS:
                    if fb != self.model:
                        try:
                            completion = self.client.chat.completions.create(
                                model=fb,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=self.temperature,
                                max_tokens=self.max_tokens,
                            )
                            self.model = fb
                            usage = getattr(completion, "usage", None)
                            self.last_usage = {
                                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                            }
                            return completion.choices[0].message.content or ""
                        except Exception:
                            continue
            raise e

    def stream(self, prompt: str):
        """Yield streamed text chunks from Groq."""
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            err_str = str(e)
            if "model_not_found" in err_str or "does not exist" in err_str:
                for fb in self.FALLBACK_MODELS:
                    if fb != self.model:
                        try:
                            stream = self.client.chat.completions.create(
                                model=fb,
                                messages=[{"role": "user", "content": prompt}],
                                temperature=self.temperature,
                                max_tokens=self.max_tokens,
                                stream=True,
                            )
                            self.model = fb
                            for chunk in stream:
                                delta = chunk.choices[0].delta.content
                                if delta:
                                    yield delta
                            return
                        except Exception:
                            continue
            raise e
