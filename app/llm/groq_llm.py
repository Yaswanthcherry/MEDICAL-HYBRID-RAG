"""
Groq LLM wrapper for the Medical Hybrid RAG pipeline.
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional

InferenceTier = Literal["fast", "balanced", "synthesis"]

TIER_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "temperature": 0.0,
        "top_p": 0.9,
        "max_tokens": 256,
        "preferred_models": ["llama-3.1-8b-instant", "openai/gpt-oss-20b"],
    },
    "balanced": {
        "temperature": 0.2,
        "top_p": 1.0,
        "max_tokens": 1024,
        "preferred_models": [],
    },
    "synthesis": {
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 1024,
        "preferred_models": [],
    },
}

_TRANSIENT_OR_MISSING_MARKERS = (
    "model_not_found",
    "does not exist",
    "429",
    "rate limit",
    "ratelimit",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "502",
    "503",
    "504",
)


@dataclass
class InferenceConfig:
    """Explicit generation & KV-prefix configuration per clinical/helper task."""

    temperature: float = 0.2
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: Optional[int] = None
    stop: Optional[List[str]] = None
    tier: InferenceTier = "balanced"
    system_prompt: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def inference_profile_for_tier(tier: str = "balanced", **overrides: Any) -> InferenceConfig:
    """Build an `InferenceConfig` from a task tier ('fast'|'balanced'|'synthesis')."""
    norm_tier = (tier or "balanced").strip().lower()
    if norm_tier not in TIER_PRESETS:
        norm_tier = "balanced"
    preset = TIER_PRESETS[norm_tier]
    return InferenceConfig(
        temperature=float(overrides.get("temperature", preset["temperature"])),
        top_p=float(overrides.get("top_p", preset["top_p"])),
        max_tokens=int(overrides.get("max_tokens", preset["max_tokens"])),
        seed=overrides.get("seed"),
        stop=overrides.get("stop"),
        tier=norm_tier,  # type: ignore[arg-type]
        system_prompt=overrides.get("system_prompt"),
    )


class GroqLLM:
    """Thin wrapper around the Groq Python SDK with model discovery, tiers & fallback."""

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
        top_p: float = 1.0,
        seed: Optional[int] = None,
        stop: Optional[List[str]] = None,
        timeout_s: float = 30.0,
        max_connections: int = 20,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = float(top_p)
        self.seed = seed
        self.stop = list(stop) if stop else None
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_connections = max(2, int(max_connections))
        self._http_client = None
        self._client = None
        self.last_usage: Dict[str, int] = {}
        self.last_stream_metrics: Dict[str, Any] = {}
        self.last_model_used: str = model
        self.last_fallback_used: bool = False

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

    @staticmethod
    def _build_messages(prompt: str, system_prompt: Optional[str] = None) -> List[Dict[str, str]]:
        if system_prompt and system_prompt.strip():
            return [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": prompt},
            ]
        return [{"role": "user", "content": prompt}]

    def _resolve_config(
        self,
        inference_config: Optional[InferenceConfig] = None,
        **overrides: Any,
    ) -> InferenceConfig:
        if inference_config is not None:
            return InferenceConfig(
                temperature=float(overrides.get("temperature", inference_config.temperature)),
                top_p=float(overrides.get("top_p", inference_config.top_p)),
                max_tokens=int(overrides.get("max_tokens", inference_config.max_tokens)),
                seed=overrides.get("seed", inference_config.seed),
                stop=overrides.get("stop", inference_config.stop),
                tier=overrides.get("tier", inference_config.tier),
                system_prompt=overrides.get("system_prompt", inference_config.system_prompt),
            )
        if "tier" in overrides:
            return inference_profile_for_tier(
                str(overrides.get("tier")),
                temperature=overrides.get("temperature", self.temperature),
                top_p=overrides.get("top_p", self.top_p),
                max_tokens=overrides.get("max_tokens", self.max_tokens),
                seed=overrides.get("seed", self.seed),
                stop=overrides.get("stop", self.stop),
                system_prompt=overrides.get("system_prompt"),
            )
        return InferenceConfig(
            temperature=float(overrides.get("temperature", self.temperature)),
            top_p=float(overrides.get("top_p", self.top_p)),
            max_tokens=int(overrides.get("max_tokens", self.max_tokens)),
            seed=overrides.get("seed", self.seed),
            stop=overrides.get("stop", self.stop),
            tier="balanced",
            system_prompt=overrides.get("system_prompt"),
        )

    def _candidate_models(self, tier: str, route_by_tier: bool = False) -> List[str]:
        candidates: List[str] = []
        if route_by_tier:
            for m in TIER_PRESETS.get(tier, {}).get("preferred_models", []):
                if m not in candidates:
                    candidates.append(m)
        if self.model not in candidates:
            candidates.append(self.model)
        for fb in self.FALLBACK_MODELS:
            if fb not in candidates:
                candidates.append(fb)
        return candidates

    @staticmethod
    def _is_fallback_eligible(exc: Exception) -> bool:
        err_low = str(exc).lower()
        return any(m in err_low for m in _TRANSIENT_OR_MISSING_MARKERS)

    def _build_api_kwargs(
        self,
        model_id: str,
        messages: List[Dict[str, str]],
        cfg: InferenceConfig,
        stream: bool = False,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        if cfg.top_p != 1.0:
            kwargs["top_p"] = cfg.top_p
        if cfg.seed is not None:
            kwargs["seed"] = int(cfg.seed)
        if cfg.stop:
            kwargs["stop"] = list(cfg.stop)
        if stream:
            kwargs["stream"] = True
        return kwargs

    def generate(
        self,
        prompt: str,
        *,
        inference_config: Optional[InferenceConfig] = None,
        route_by_tier: bool = False,
        **overrides: Any,
    ) -> str:
        """Send *prompt* to Groq honoring `InferenceConfig`, KV-friendly messages, and fallback rotation."""
        self.last_usage = {}
        self.last_fallback_used = False
        cfg = self._resolve_config(inference_config, **overrides)
        messages = self._build_messages(prompt, system_prompt=cfg.system_prompt)
        candidates = self._candidate_models(cfg.tier, route_by_tier=route_by_tier)

        last_exc: Optional[Exception] = None
        for idx, cand_model in enumerate(candidates):
            try:
                api_kwargs = self._build_api_kwargs(cand_model, messages, cfg, stream=False)
                completion = self.client.chat.completions.create(**api_kwargs)
                usage = getattr(completion, "usage", None)
                self.last_usage = {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                }
                self.last_model_used = cand_model
                self.last_fallback_used = idx > 0 and cand_model != self.model
                err_model_missing = False
                if idx > 0 and last_exc is not None:
                    err_low = str(last_exc).lower()
                    err_model_missing = "model_not_found" in err_low or "does not exist" in err_low
                if err_model_missing:
                    self.model = cand_model
                return completion.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                if not self._is_fallback_eligible(exc) or idx == len(candidates) - 1:
                    raise exc
                continue
        if last_exc is not None:
            raise last_exc
        return ""

    def stream(
        self,
        prompt: str,
        *,
        inference_config: Optional[InferenceConfig] = None,
        route_by_tier: bool = False,
        **overrides: Any,
    ):
        """Yield streamed text chunks from Groq while capturing TTFT, TPS & fallback metrics."""
        self.last_stream_metrics = {}
        self.last_fallback_used = False
        cfg = self._resolve_config(inference_config, **overrides)
        messages = self._build_messages(prompt, system_prompt=cfg.system_prompt)
        candidates = self._candidate_models(cfg.tier, route_by_tier=route_by_tier)

        t_start = time.perf_counter()
        first_token_at: Optional[float] = None
        chunk_count = 0
        out_chars = 0
        last_exc: Optional[Exception] = None

        for idx, cand_model in enumerate(candidates):
            try:
                api_kwargs = self._build_api_kwargs(cand_model, messages, cfg, stream=True)
                stream = self.client.chat.completions.create(**api_kwargs)
                self.last_model_used = cand_model
                self.last_fallback_used = idx > 0 and cand_model != self.model
                if idx > 0 and last_exc is not None:
                    err_low = str(last_exc).lower()
                    if "model_not_found" in err_low or "does not exist" in err_low:
                        self.model = cand_model
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        chunk_count += 1
                        out_chars += len(delta)
                        yield delta
                total_s = max(1e-6, time.perf_counter() - t_start)
                est_tokens = max(chunk_count, out_chars // 4) if out_chars else 0
                ttft_ms = round(((first_token_at - t_start) * 1000.0) if first_token_at else (total_s * 1000.0), 2)
                self.last_stream_metrics = {
                    "ttft_ms": ttft_ms,
                    "total_ms": round(total_s * 1000.0, 2),
                    "tokens_per_sec": round(est_tokens / total_s, 2) if est_tokens else 0.0,
                    "completion_tokens": est_tokens,
                    "chunk_count": chunk_count,
                    "model_used": cand_model,
                    "fallback_used": self.last_fallback_used,
                    "tier": cfg.tier,
                }
                return
            except Exception as exc:
                last_exc = exc
                if first_token_at is not None or not self._is_fallback_eligible(exc) or idx == len(candidates) - 1:
                    raise exc
                continue
        if last_exc is not None:
            raise last_exc
