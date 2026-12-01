"""Gemini API client (langchain-google-genai) with SHA-256 caching, tenacity retry, and offline fallback."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT_DIR / "outputs" / "llm_cache"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class TransientLLMError(RuntimeError):
    """Recoverable rate-limit or network error during Gemini invocation."""


class QuotaExhaustedError(RuntimeError):
    """Daily or hard quota exhaustion — skip retries and fall back immediately."""


def env_gemini_status() -> dict[str, Any]:
    """Load .env and report GEMINI_API_KEY availability without exposing the secret."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    is_configured = bool(key and key != "your_free_gemini_api_key_here" and len(key) >= 20)
    return {
        "env_file_exists": (ROOT_DIR / ".env").exists(),
        "gemini_key_configured": is_configured,
        "gemini_key_length": len(key) if is_configured else 0,
        "gemini_model": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        "llm_mode": os.getenv("LLM_MODE", "auto").lower(),
    }


class CachedGeminiClient:
    """Wrapper around langchain-google-genai with disk caching, retry backoff, and deterministic fallback."""

    def __init__(
        self,
        llm_mode: str | None = None,
        model_name: str | None = None,
        cache_dir: Path | None = None,
        invoker: Callable[[str, str], str] | None = None,
    ) -> None:
        status = env_gemini_status()
        self.llm_mode = (llm_mode or status["llm_mode"] or "auto").lower()
        self.model_name = model_name or status["gemini_model"] or DEFAULT_GEMINI_MODEL
        self.cache_dir = Path(cache_dir or os.getenv("LLM_CACHE_DIR") or DEFAULT_CACHE_DIR)
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.cache_dir = Path("/tmp/llm_cache")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._custom_invoker = invoker
        self._api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.key_configured = status["gemini_key_configured"]
        self._chat_models: dict[str, ChatGoogleGenerativeAI] = {}
        self._quota_exhausted = False
        self.last_error: str | None = None

    def _get_chat_model(self, model_name: str) -> ChatGoogleGenerativeAI:
        if model_name not in self._chat_models:
            self._chat_models[model_name] = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self._api_key,
                temperature=0.2,
                max_retries=0,
            )
        return self._chat_models[model_name]

    def _cache_path(self, system_prompt: str, user_prompt: str) -> Path:
        digest = hashlib.sha256(
            f"{self.model_name}||{system_prompt}||{user_prompt}".encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest}.json"

    @retry(
        retry=retry_if_exception_type(TransientLLMError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _call_with_retry(self, system_prompt: str, user_prompt: str) -> str:
        try:
            if self._custom_invoker is not None:
                return self._custom_invoker(system_prompt, user_prompt)

            try:
                model = self._get_chat_model(self.model_name)
                resp = model.invoke(
                    [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=user_prompt),
                    ]
                )
            except Exception as first_exc:
                # Auto-upgrade deprecated gemini-2.5-flash -> gemini-3.8-flash on 404 NotFound
                if "404" in str(first_exc) and self.model_name != DEFAULT_GEMINI_MODEL:
                    self.model_name = DEFAULT_GEMINI_MODEL
                    model = self._get_chat_model(self.model_name)
                    resp = model.invoke(
                        [
                            SystemMessage(content=system_prompt),
                            HumanMessage(content=user_prompt),
                        ]
                    )
                else:
                    raise

            content = resp.content
            if isinstance(content, list):
                text = " ".join(
                    str(part.get("text", part) if isinstance(part, dict) else part)
                    for part in content
                ).strip()
            else:
                text = str(content).strip()
            if not text:
                raise TransientLLMError("Empty response from Gemini")
            return text
        except (TransientLLMError, QuotaExhaustedError):
            raise
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if "perday" in low or "free_tier_requests" in low or "daily" in low:
                raise QuotaExhaustedError(msg) from exc
            transient_tokens = ("429", "rate", "quota", "resourceexhausted", "503", "timeout", "unavailable")
            if any(tok in low for tok in transient_tokens):
                raise TransientLLMError(msg) from exc
            raise

    def generate_rationale(
        self,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        fallback_text: str,
    ) -> tuple[str, str]:
        """Return (rationale_text, mode_used) using cache -> Gemini -> deterministic fallback."""
        if (
            self.llm_mode == "offline"
            or self._quota_exhausted
            or (self.llm_mode == "auto" and not self.key_configured and self._custom_invoker is None)
        ):
            return fallback_text, "offline_fallback"

        cache_file = self._cache_path(system_prompt, user_prompt)
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("text"):
                return str(cached["text"]), "gemini_cached"

        try:
            text = self._call_with_retry(system_prompt, user_prompt)
            cache_file.write_text(
                json.dumps(
                    {
                        "agent_name": agent_name,
                        "model": self.model_name,
                        "text": text,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return text, "gemini_live"
        except QuotaExhaustedError as exc:
            self._quota_exhausted = True
            self.last_error = str(exc)[:240]
            return fallback_text, "offline_fallback"
        except Exception as exc:
            self.last_error = str(exc)[:240]
            return fallback_text, "offline_fallback"
