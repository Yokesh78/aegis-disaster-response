"""Gemini API wrapper with disk caching, Pydantic validation, retry, and offline fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from agents.security import sanitize_prompt_text
from config import GeminiConfig

T = TypeVar("T", bound=BaseModel)


class GeminiClient:
    """Structured Gemini client with SHA-256 caching and offline deterministic fallback."""

    def __init__(self, cfg: GeminiConfig) -> None:
        self.cfg = cfg
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls_attempted = 0
        self.calls_live = 0
        self.cache_hits = 0
        self.fallbacks_used = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        self._client = None

        if self.cfg.api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=self.cfg.api_key)
            except Exception:
                self._client = None

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def _cache_path(self, key_payload: str) -> Path:
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        return self.cfg.cache_dir / f"{digest}.json"

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        model_name: str | None = None,
        image_paths: list[Path] | None = None,
        fallback_obj: T | None = None,
    ) -> tuple[T, str]:
        """Call Gemini for structured JSON matching `schema`, with cache & offline fallback.

        Returns (validated_model, source_label) where source_label is 'gemini_live',
        'gemini_cache', or 'offline_fallback'.
        """
        self.calls_attempted += 1
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        chosen_model = model_name or self.cfg.orchestrator_model
        safe_prompt = sanitize_prompt_text(prompt, max_length=4000)

        img_hashes: list[str] = []
        for p in image_paths or []:
            if p.exists():
                img_hashes.append(hashlib.sha256(p.read_bytes()).hexdigest()[:16])

        cache_key = json.dumps(
            {
                "model": chosen_model,
                "schema": schema.__name__,
                "prompt": safe_prompt,
                "images": img_hashes,
            },
            sort_keys=True,
        )
        cache_file = self._cache_path(cache_key)
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                self.cache_hits += 1
                return schema.model_validate(cached), "gemini_cache"
            except (ValidationError, json.JSONDecodeError):
                pass

        if self._client is not None:
            from google.genai import types

            contents: list[object] = [safe_prompt]
            for p in image_paths or []:
                if p.exists():
                    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                    contents.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))

            models_to_try = [chosen_model]
            if chosen_model != "gemini-2.5-flash":
                models_to_try.append("gemini-2.5-flash")

            for candidate_model in models_to_try:
                for _attempt in range(2):  # 1 initial + 1 transient retry
                    try:
                        resp = self._client.models.generate_content(
                            model=candidate_model,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                temperature=self.cfg.temperature,
                                max_output_tokens=self.cfg.max_output_tokens,
                                response_mime_type="application/json",
                                response_schema=schema,
                            ),
                        )
                        raw_text = resp.text or ""
                        parsed = schema.model_validate_json(raw_text)
                        usage = getattr(resp, "usage_metadata", None)
                        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                        self.last_input_tokens = in_tok
                        self.last_output_tokens = out_tok
                        self.total_input_tokens += in_tok
                        self.total_output_tokens += out_tok
                        cache_file.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
                        self.calls_live += 1
                        return parsed, "gemini_live"
                    except Exception as exc:
                        err_msg = str(exc)
                        if "404" in err_msg or "NOT_FOUND" in err_msg:
                            break  # try next fallback model immediately without retrying 404
                        continue

        if fallback_obj is not None and self.cfg.offline_fallback:
            self.fallbacks_used += 1
            return fallback_obj, "offline_fallback"

        raise RuntimeError("Gemini call failed and offline fallback is disabled or unavailable.")

    def stats(self) -> dict[str, object]:
        hit_rate = (
            round(100.0 * self.cache_hits / self.calls_attempted, 1)
            if self.calls_attempted
            else 0.0
        )
        return {
            "calls_attempted": self.calls_attempted,
            "calls_live": self.calls_live,
            "cache_hits": self.cache_hits,
            "cache_hit_rate_pct": hit_rate,
            "fallbacks_used": self.fallbacks_used,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "model_configured": self.cfg.orchestrator_model,
        }
