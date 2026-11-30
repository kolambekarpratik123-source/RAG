"""LLM providers. Every provider has one async method: generate(system, user) -> str."""
from __future__ import annotations

import html
import re
from abc import ABC, abstractmethod
from urllib.parse import urlparse

from core.config import Settings

REFUSAL = "Insufficient evidence in the uploaded documents to answer this question"

_STOP = set(
    "a an and are as at be by did do does for from had has have how in is it its many much of on or that the "
    "their there this to was were what when where which who whom why will with".split()
)


def content_tokens(text: str) -> set[str]:
    """Lowercased content words, with a light plural strip."""
    out = set()
    for token in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()):
        if token not in _STOP:
            out.add(token[:-1] if len(token) > 3 and token.endswith("s") else token)
    return out


def split_sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", flat) if s]


class BaseLLMProvider(ABC):
    name = "base"
    is_local = False  # True only when prompts never leave this machine

    @abstractmethod
    async def generate(self, system: str, user: str) -> str: ...


class MockLLMProvider(BaseLLMProvider):
    """Deterministic, offline, extractive. Keeps every prompt in .calls so tests can spy on it."""

    name = "mock"
    is_local = True
    _CTX = re.compile(r'<retrieved_context doc="([^"]*)" page="(\d+)">\n(.*?)\n</retrieved_context>', re.S)

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    async def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.reply is not None:
            return self.reply
        question = user.rsplit("Question:", 1)[-1]
        want = content_tokens(question)
        best: tuple[float, str, str, str] | None = None
        for doc, page, body in self._CTX.findall(user):
            for sentence in split_sentences(html.unescape(body)):
                score = len(want & content_tokens(sentence)) / max(1, len(want))
                if best is None or score > best[0]:
                    best = (score, sentence, html.unescape(doc), page)
        if best is None or best[0] < 0.4:
            return REFUSAL
        return f"{best[1].rstrip('.!?')} [{best[2]}, p. {best[3]}]."


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model = model

    async def generate(self, system: str, user: str) -> str:
        from google.genai import types

        response = await self._client.aio.models.generate_content(
            model=self.model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        if not response.text:
            raise RuntimeError("Gemini returned no text.")
        return response.text.strip()


class OpenAICompatProvider(BaseLLMProvider):
    """OpenAI, OpenRouter, or a local server such as Ollama (http://localhost:11434/v1)."""

    name = "openai"

    def __init__(self, api_key: str, base_url: str, model: str):
        self.is_local = urlparse(base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        if not api_key and not self.is_local:
            raise ValueError("OPENAI_API_KEY is not set.")
        from openai import AsyncOpenAI

        # Built per call: each sync entry point runs its own event loop.
        self._make = lambda: AsyncOpenAI(api_key=api_key or "local", base_url=base_url)
        self.model = model

    async def generate(self, system: str, user: str) -> str:
        async with self._make() as client:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError("The LLM returned no text.")
        return text.strip()


def make_provider(settings: Settings, fast: bool = False) -> BaseLLMProvider:
    if settings.llm_provider == "gemini":
        return GeminiProvider(settings.gemini_api_key,
                              settings.gemini_fast_model if fast else settings.gemini_model)
    if settings.llm_provider == "openai":
        return OpenAICompatProvider(settings.openai_api_key, settings.openai_base_url, settings.openai_model)
    return MockLLMProvider()
