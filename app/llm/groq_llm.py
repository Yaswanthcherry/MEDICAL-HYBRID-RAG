"""
Groq LLM wrapper for the Medical Hybrid RAG pipeline.

Usage:
    Set GROQ_API_KEY in your .env file (or environment).
    Supported models: llama-3.3-70b-versatile, llama3-8b-8192, mixtral-8x7b-32768, etc.
"""
from __future__ import annotations

import os
from typing import Optional


class GroqLLM:
    """Thin wrapper around the Groq Python SDK."""

    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    @property
    def client(self):
        if self._client is None:
            try:
                from groq import Groq
            except ImportError:
                raise ImportError(
                    "groq package not found. Install with: pip install groq"
                )
            self._client = Groq(api_key=self.api_key)
        return self._client

    def generate(self, prompt: str) -> str:
        """Send *prompt* to Groq and return the assistant message content."""
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return completion.choices[0].message.content

    def stream(self, prompt: str):
        """Yield streamed text chunks from Groq."""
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
