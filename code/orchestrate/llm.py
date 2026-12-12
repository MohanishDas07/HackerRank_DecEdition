"""Provider-agnostic cached LLM and multimodal vision client with exact token/cost accounting."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from orchestrate.media import ExtractedVisual


# Approximate published per-1M token USD pricing (overridable via env vars).
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "mock-deterministic": (0.0, 0.0),
}


@dataclass
class ModelUsageBucket:
    """Usage counters aggregated per (provider, model, role)."""

    provider: str
    model: str
    role: str
    total_calls: int = 0
    live_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    live_input_tokens: int = 0
    live_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    live_cost_usd: float = 0.0
    pricing_known: bool = True


@dataclass
class LLMCallResult:
    """Structured result returned by CachedLLMClient."""

    text: str
    parsed_json: dict[str, Any] | None
    input_tokens: int
    output_tokens: int
    cached: bool
    cache_key: str
    provider: str
    model: str


class UsageTracker:
    """Thread-safe usage tracker across agent, vision, and judge calls."""

    def __init__(self) -> None:
        self.buckets: dict[tuple[str, str, str], ModelUsageBucket] = {}
        self._lock = threading.Lock()

    def record(
        self,
        provider: str,
        model: str,
        role: str,
        input_tokens: int,
        output_tokens: int,
        cached: bool,
    ) -> None:
        with self._lock:
            key = (provider, model, role)
            bucket = self.buckets.get(key)
            if bucket is None:
                in_rate, out_rate, known = _resolve_model_rates(model)
                bucket = ModelUsageBucket(provider=provider, model=model, role=role, pricing_known=known)
                self.buckets[key] = bucket
            else:
                in_rate, out_rate, _ = _resolve_model_rates(model)

            cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
            bucket.total_calls += 1
            bucket.input_tokens += input_tokens
            bucket.output_tokens += output_tokens
            bucket.estimated_cost_usd += cost
            if cached:
                bucket.cache_hits += 1
            else:
                bucket.live_calls += 1
                bucket.live_input_tokens += input_tokens
                bucket.live_output_tokens += output_tokens
                bucket.live_cost_usd += cost

    def summarize(self, request_count: int) -> dict[str, Any]:
        """Compute per-model breakdown and overall totals for usage_report.md."""
        rows = []
        tot_calls = tot_live = tot_cache = tot_in = tot_out = 0
        tot_cost = tot_live_cost = 0.0
        for b in sorted(self.buckets.values(), key=lambda x: (x.provider, x.model, x.role)):
            tot_calls += b.total_calls
            tot_live += b.live_calls
            tot_cache += b.cache_hits
            tot_in += b.input_tokens
            tot_out += b.output_tokens
            tot_cost += b.estimated_cost_usd
            tot_live_cost += b.live_cost_usd
            rows.append(
                {
                    "provider": b.provider,
                    "model": b.model,
                    "role": b.role,
                    "total_calls": b.total_calls,
                    "live_calls": b.live_calls,
                    "cache_hits": b.cache_hits,
                    "input_tokens": b.input_tokens,
                    "output_tokens": b.output_tokens,
                    "total_tokens": b.input_tokens + b.output_tokens,
                    "estimated_cost_usd": round(b.estimated_cost_usd, 6),
                    "live_cost_usd": round(b.live_cost_usd, 6),
                    "pricing_known": b.pricing_known,
                }
            )
        denom = max(1, request_count)
        tot_tokens = tot_in + tot_out
        return {
            "request_count": request_count,
            "breakdown": rows,
            "totals": {
                "total_calls": tot_calls,
                "live_calls": tot_live,
                "cache_hits": tot_cache,
                "input_tokens": tot_in,
                "output_tokens": tot_out,
                "total_tokens": tot_tokens,
                "avg_tokens_per_request": round(tot_tokens / denom, 2),
                "estimated_total_cost_usd": round(tot_cost, 6),
                "estimated_cost_per_request_usd": round(tot_cost / denom, 6),
                "live_total_cost_usd": round(tot_live_cost, 6),
            },
        }


class CachedLLMClient:
    """Disk-cached multi-provider text + vision LLM client."""

    def __init__(
        self,
        provider: str,
        cache_dir: Path,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        usage_tracker: UsageTracker | None = None,
        mock_handler: Callable[[str, list[dict[str, Any]], list[ExtractedVisual], str], str] | None = None,
    ) -> None:
        self.provider = provider.lower().strip()
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = usage_tracker or UsageTracker()
        self.mock_handler = mock_handler
        self._clients: dict[str, Any] = {}

    def generate_json(
        self,
        model: str,
        role: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual] | None = None,
        bypass_cache: bool = False,
    ) -> LLMCallResult:
        """Call model (or deterministic disk cache) and parse JSON response."""
        vis_list = visuals or []
        cache_key = self._make_cache_key(model, system_prompt, messages, vis_list)
        cache_file = self.cache_dir / f"{cache_key}.json"

        if not bypass_cache and self.provider != "mock" and cache_file.is_file():
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            text = cached_data["text"]
            in_tok = int(cached_data.get("input_tokens", 0))
            out_tok = int(cached_data.get("output_tokens", 0))
            self.usage.record(self.provider, model, role, in_tok, out_tok, cached=True)
            return LLMCallResult(
                text=text,
                parsed_json=_extract_json_object(text),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached=True,
                cache_key=cache_key,
                provider=self.provider,
                model=model,
            )

        if self.provider == "unconfigured":
            raise RuntimeError(
                "No LLM provider API key configured. Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY "
                "(or pass --provider mock for offline deterministic tests)."
            )

        if self.provider == "mock":
            if self.mock_handler is None:
                raise RuntimeError("Mock provider requires a mock_handler callback.")
            text = self.mock_handler(system_prompt, messages, vis_list, role)
            in_tok = max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)
            out_tok = max(1, len(text) // 4)
            self.usage.record(self.provider, model, role, in_tok, out_tok, cached=False)
            return LLMCallResult(
                text=text,
                parsed_json=_extract_json_object(text),
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached=False,
                cache_key=cache_key,
                provider=self.provider,
                model=model,
            )

        text, in_tok, out_tok = self._call_live_provider(model, system_prompt, messages, vis_list)
        self.usage.record(self.provider, model, role, in_tok, out_tok, cached=False)
        cache_payload = {
            "provider": self.provider,
            "model": model,
            "role": role,
            "temperature": self.temperature,
            "text": text,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }
        tmp_file = cache_file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_file.write_text(json.dumps(cache_payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, cache_file)
        return LLMCallResult(
            text=text,
            parsed_json=_extract_json_object(text),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached=False,
            cache_key=cache_key,
            provider=self.provider,
            model=model,
        )

    def _make_cache_key(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual],
    ) -> str:
        vis_hashes = [
            {"label": v.label, "sha256": hashlib.sha256(v.image_bytes).hexdigest()}
            for v in visuals
        ]
        blob = json.dumps(
            {
                "provider": self.provider,
                "model": model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "system": system_prompt,
                "messages": messages,
                "visuals": vis_hashes,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1.5, min=2, max=30),
        retry=retry_if_exception(lambda exc: _is_transient_llm_error(exc)),
        reraise=True,
    )
    def _call_live_provider(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual],
    ) -> tuple[str, int, int]:
        if self.provider == "gemini":
            return self._call_gemini(model, system_prompt, messages, visuals)
        if self.provider == "openai":
            return self._call_openai(model, system_prompt, messages, visuals)
        if self.provider == "anthropic":
            return self._call_anthropic(model, system_prompt, messages, visuals)
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _call_gemini(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual],
    ) -> tuple[str, int, int]:
        from google import genai
        from google.genai import types

        client = self._clients.get("gemini")
        if client is None:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not set.")
            client = genai.Client(api_key=api_key)
            self._clients["gemini"] = client

        contents: list[Any] = []
        for idx, msg in enumerate(messages):
            role = "model" if msg["role"] == "assistant" else "user"
            parts: list[Any] = [types.Part.from_text(text=str(msg["content"]))]
            if idx == 0 and visuals and role == "user":
                for vis in visuals:
                    parts.append(types.Part.from_text(text=f"[Visual frame: {vis.label}]"))
                    parts.append(types.Part.from_bytes(data=vis.image_bytes, mime_type=vis.mime_type))
            contents.append(types.Content(role=role, parts=parts))

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json",
        )
        resp = client.models.generate_content(model=model, contents=contents, config=config)
        text = resp.text or "{}"
        meta = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        return text, in_tok, out_tok

    def _call_openai(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual],
    ) -> tuple[str, int, int]:
        from openai import OpenAI

        client = self._clients.get("openai")
        if client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set.")
            client = OpenAI(api_key=api_key)
            self._clients["openai"] = client

        formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for idx, msg in enumerate(messages):
            if idx == 0 and visuals and msg["role"] == "user":
                content_parts: list[dict[str, Any]] = [{"type": "text", "text": str(msg["content"])}]
                for vis in visuals:
                    content_parts.append({"type": "text", "text": f"[Visual frame: {vis.label}]"})
                    b64 = base64.b64encode(vis.image_bytes).decode("ascii")
                    content_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{vis.mime_type};base64,{b64}"}}
                    )
                formatted.append({"role": "user", "content": content_parts})
            else:
                formatted.append({"role": msg["role"], "content": str(msg["content"])})

        resp = client.chat.completions.create(
            model=model,
            messages=formatted,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content or "{}"
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return text, in_tok, out_tok

    def _call_anthropic(
        self,
        model: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        visuals: list[ExtractedVisual],
    ) -> tuple[str, int, int]:
        from anthropic import Anthropic

        client = self._clients.get("anthropic")
        if client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set.")
            client = Anthropic(api_key=api_key)
            self._clients["anthropic"] = client

        formatted: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if idx == 0 and visuals and msg["role"] == "user":
                content_parts: list[dict[str, Any]] = [{"type": "text", "text": str(msg["content"])}]
                for vis in visuals:
                    content_parts.append({"type": "text", "text": f"[Visual frame: {vis.label}]"})
                    b64 = base64.b64encode(vis.image_bytes).decode("ascii")
                    content_parts.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": vis.mime_type, "data": b64},
                        }
                    )
                formatted.append({"role": "user", "content": content_parts})
            else:
                formatted.append({"role": msg["role"], "content": str(msg["content"])})

        resp = client.messages.create(
            model=model,
            system=system_prompt + "\nRespond strictly with a single valid JSON object.",
            messages=formatted,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        text_chunks = [getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text"]
        text = "\n".join(text_chunks).strip() or "{}"
        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        return text, in_tok, out_tok


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Retry network timeouts, 429 rate limits, and 5xx transient provider errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("rate limit", "429", "resource exhausted", "503", "temporarily unavailable", "timed out"))


def _resolve_model_rates(model: str) -> tuple[float, float, bool]:
    """Return (input_per_1m_usd, output_per_1m_usd, pricing_known)."""
    env_in = os.environ.get("ORCHESTRATE_COST_PER_1M_INPUT_USD")
    env_out = os.environ.get("ORCHESTRATE_COST_PER_1M_OUTPUT_USD")
    if env_in is not None and env_out is not None:
        return float(env_in), float(env_out), True
    if model in MODEL_PRICING_PER_1M_USD:
        return *MODEL_PRICING_PER_1M_USD[model], True
    for key, rates in MODEL_PRICING_PER_1M_USD.items():
        if model.startswith(key):
            return *rates, True
    return 0.0, 0.0, False


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse JSON safely, stripping markdown fences if a provider wrapped output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None
