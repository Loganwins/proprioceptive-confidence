"""Ask a model a question and get its answer with a confidence report.

Uses only the standard library. Talks to Ollama's native API or to any
OpenAI-compatible /v1/chat/completions endpoint that returns logprobs.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .core import DEFAULT_THRESHOLD, ConfidenceReport, from_ollama, from_openai

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
SHORT_ANSWER_WORDS = 8


class ConfidenceError(RuntimeError):
    """Raised when the model server can't be reached or returns no usable answer."""


@dataclass
class DoubleCheck:
    question: str
    first_answer: str
    second_answer: str
    agrees: bool
    report: ConfidenceReport

    def to_dict(self) -> dict:
        return {
            "second_answer": self.second_answer,
            "agrees": self.agrees,
            "second_report": self.report.to_dict(),
        }


@dataclass
class Answer:
    text: str
    report: ConfidenceReport
    model: str
    raw: Any = None
    double_check: Optional[DoubleCheck] = None

    @property
    def is_confident(self) -> bool:
        return self.report.is_confident

    def to_dict(self) -> dict:
        out = {"text": self.text, "model": self.model, "confidence": self.report.to_dict()}
        if self.double_check is not None:
            out["double_check"] = self.double_check.to_dict()
        return out


def _post(url: str, payload: dict, api_key: Optional[str], timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise ConfidenceError(f"{url} returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise ConfidenceError(f"could not reach {url}: {exc}") from exc


def _get(url: str, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError) as exc:
        raise ConfidenceError(f"could not reach {url}: {exc}") from exc


class ConfidenceClient:
    """A small client for local or hosted models that return token probabilities.

    api="ollama" uses Ollama's native /api/chat (Ollama 0.12 or later).
    api="openai" uses /v1/chat/completions on any OpenAI-compatible server.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api: Optional[str] = None,
        threshold: float = DEFAULT_THRESHOLD,
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        top_logprobs: int = 3,
        temperature: float = 0.0,
        think: Optional[bool] = None,
    ) -> None:
        self.api = (api or os.environ.get("PCONF_API") or "ollama").lower()
        if self.api not in ("ollama", "openai"):
            raise ValueError('api must be "ollama" or "openai"')
        default_url = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_URL) if self.api == "ollama" else "http://127.0.0.1:8000"
        self.base_url = (base_url or os.environ.get("PCONF_BASE_URL") or default_url).rstrip("/")
        if self.api == "ollama" and not self.base_url.startswith("http"):
            self.base_url = "http://" + self.base_url
        self.model = model or os.environ.get("PCONF_MODEL") or "llama3.2"
        self.threshold = threshold
        self.api_key = api_key if api_key is not None else os.environ.get("PCONF_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.top_logprobs = top_logprobs
        self.temperature = temperature
        self.think = think

    # -- requests -----------------------------------------------------------
    def _chat(self, messages: List[Dict[str, str]], model: str) -> tuple:
        if self.api == "ollama":
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
                "options": {"temperature": self.temperature},
            }
            if self.think is not None:
                payload["think"] = self.think
            data = _post(self.base_url + "/api/chat", payload, None, self.timeout)
            text = ((data.get("message") or {}).get("content") or "").strip()
            return text, from_ollama(data, threshold=self.threshold), data
        url = self.base_url + ("/chat/completions" if self.base_url.endswith("/v1") else "/v1/chat/completions")
        payload = {
            "model": model,
            "messages": messages,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "temperature": self.temperature,
        }
        data = _post(url, payload, self.api_key, self.timeout)
        choices = data.get("choices") or []
        if not choices:
            raise ConfidenceError("the server returned no choices")
        text = (((choices[0] or {}).get("message") or {}).get("content") or "").strip()
        return text, from_openai(data, threshold=self.threshold), data

    def ask(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        double_check: bool = False,
    ) -> Answer:
        """Ask a question; optionally re-ask shaky short answers in full."""
        model = model or self.model
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        text, report, raw = self._chat(messages, model)
        if not report.tokens:
            raise ConfidenceError(
                "the server returned no token probabilities; for Ollama use version 0.12 or later, "
                "for other servers make sure logprobs are supported"
            )
        answer = Answer(text=text, report=report, model=model, raw=raw)
        if double_check and not report.is_confident and len(text.split()) <= SHORT_ANSWER_WORDS:
            answer.double_check = self.recheck(prompt, text, model=model)
        return answer

    def recheck(self, question: str, first_answer: str, model: Optional[str] = None) -> DoubleCheck:
        """Re-ask the question asking for a full sentence, and see if the answer still holds."""
        model = model or self.model
        prompt = (
            "Answer the following question in one complete sentence, stating the answer explicitly.\n\n"
            f"Question: {question}"
        )
        text, report, _ = self._chat([{"role": "user", "content": prompt}], model)
        return DoubleCheck(
            question=question,
            first_answer=first_answer,
            second_answer=text,
            agrees=answers_agree(first_answer, text),
            report=report,
        )

    def list_models(self) -> List[str]:
        if self.api == "ollama":
            data = _get(self.base_url + "/api/tags", self.timeout)
            return [m.get("name") or m.get("model") for m in data.get("models", []) if m.get("name") or m.get("model")]
        url = self.base_url + ("/models" if self.base_url.endswith("/v1") else "/v1/models")
        data = _get(url, self.timeout)
        return [m.get("id") for m in data.get("data", []) if m.get("id")]


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    return re.sub(r"[^\w]+", " ", text).strip()


def answers_agree(short: str, full: str) -> bool:
    """True when the short answer's words all appear in the full answer."""
    s, f = _norm(short), _norm(full)
    if not s:
        return False
    if s in f:
        return True
    words = [w for w in s.split() if len(w) > 1 or w.isdigit()]
    fwords = set(f.split())
    return bool(words) and all(w in fwords for w in words)


def ask(prompt: str, model: Optional[str] = None, **kwargs: Any) -> Answer:
    """One-call helper: ConfidenceClient(**kwargs).ask(prompt, model)."""
    double_check = kwargs.pop("double_check", False)
    return ConfidenceClient(model=model, **kwargs).ask(prompt, double_check=double_check)
