"""Turn token log-probabilities into a plain confidence report.

Works with the shapes returned by OpenAI-compatible chat APIs (OpenAI, vLLM,
llama.cpp, LM Studio, Ollama's /v1 endpoint), Ollama's native /api/chat and
/api/generate, and plain lists of (token, logprob) pairs. No dependencies.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Tuple

DEFAULT_THRESHOLD = 0.8


@dataclass
class Token:
    """One generated token and how sure the model was about it."""

    text: str
    prob: float
    alternatives: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def is_content(self) -> bool:
        """False for tokens that are only whitespace or punctuation."""
        stripped = self.text.strip()
        if not stripped:
            return False
        return any(unicodedata.category(ch)[0] in "LN" for ch in stripped)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "prob": round(self.prob, 4),
            "alternatives": [{"text": t, "prob": round(p, 4)} for t, p in self.alternatives],
        }


@dataclass
class ConfidenceReport:
    """How sure the model was across an answer, and which words were shaky."""

    tokens: List[Token]
    threshold: float = DEFAULT_THRESHOLD
    content_only: bool = True

    @property
    def text(self) -> str:
        return "".join(t.text for t in self.tokens)

    def _scored(self) -> List[Token]:
        if not self.content_only:
            return list(self.tokens)
        scored = [t for t in self.tokens if t.is_content]
        return scored or list(self.tokens)

    @property
    def min_prob(self) -> float:
        scored = self._scored()
        return min((t.prob for t in scored), default=1.0)

    @property
    def mean_prob(self) -> float:
        scored = self._scored()
        if not scored:
            return 1.0
        return sum(t.prob for t in scored) / len(scored)

    @property
    def weakest(self) -> Optional[Token]:
        scored = self._scored()
        return min(scored, key=lambda t: t.prob) if scored else None

    @property
    def shaky(self) -> List[Token]:
        return [t for t in self._scored() if t.prob < self.threshold]

    @property
    def is_confident(self) -> bool:
        return not self.shaky

    def summary(self) -> str:
        if not self.tokens:
            return "no token probabilities returned"
        weak = self.weakest
        if self.is_confident:
            return f"confident: every word at or above {pct(self.threshold)} (lowest {quote(weak.text)} at {pct(weak.prob)})"
        parts = ", ".join(f"{quote(t.text)} at {pct(t.prob)}" for t in sorted(self.shaky, key=lambda t: t.prob)[:5])
        more = len(self.shaky) - 5
        tail = f" and {more} more" if more > 0 else ""
        return f"shaky: {len(self.shaky)} word(s) below {pct(self.threshold)}: {parts}{tail}"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "threshold": self.threshold,
            "is_confident": self.is_confident,
            "min_prob": round(self.min_prob, 4),
            "mean_prob": round(self.mean_prob, 4),
            "shaky": [t.to_dict() for t in self.shaky],
            "summary": self.summary(),
        }

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.summary()


def pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def quote(text: str) -> str:
    return '"' + text.strip() + '"'


def _to_prob(logprob: Any) -> float:
    try:
        lp = float(logprob)
    except (TypeError, ValueError):
        return 1.0
    if math.isnan(lp):
        return 1.0
    if lp > 0:  # some servers return probabilities, not logprobs
        return min(lp, 1.0)
    return math.exp(max(lp, -100.0))


def _as_dict(obj: Any) -> Any:
    """Accept dicts, pydantic models and plain objects."""
    if obj is None or isinstance(obj, (dict, list, str, int, float, bool)):
        return obj
    for attr in ("model_dump", "dict", "to_dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # pragma: no cover - defensive
                pass
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return obj


def _token_from_entry(entry: Any) -> Token:
    entry = _as_dict(entry) or {}
    alts = []
    for alt in entry.get("top_logprobs") or []:
        alt = _as_dict(alt) or {}
        if "token" in alt:
            alts.append((str(alt.get("token", "")), _to_prob(alt.get("logprob"))))
    return Token(text=str(entry.get("token", "")), prob=_to_prob(entry.get("logprob")), alternatives=alts)


def from_logprobs(pairs: Iterable[Sequence[Any]], threshold: float = DEFAULT_THRESHOLD) -> ConfidenceReport:
    """Build a report from (token, logprob) pairs."""
    tokens = [Token(text=str(tok), prob=_to_prob(lp)) for tok, lp in pairs]
    return ConfidenceReport(tokens=tokens, threshold=threshold)


def from_openai(response: Any, threshold: float = DEFAULT_THRESHOLD, choice: int = 0) -> ConfidenceReport:
    """Parse an OpenAI-compatible chat or completion response requested with logprobs."""
    data = _as_dict(response) or {}
    choices = data.get("choices") or []
    if not choices:
        return ConfidenceReport(tokens=[], threshold=threshold)
    ch = _as_dict(choices[min(choice, len(choices) - 1)]) or {}
    lp = _as_dict(ch.get("logprobs")) or {}
    content = lp.get("content") if isinstance(lp, dict) else None
    if content:
        return ConfidenceReport(tokens=[_token_from_entry(e) for e in content], threshold=threshold)
    # legacy completions shape
    if isinstance(lp, dict) and lp.get("tokens") and lp.get("token_logprobs"):
        return from_logprobs(zip(lp["tokens"], lp["token_logprobs"]), threshold=threshold)
    return ConfidenceReport(tokens=[], threshold=threshold)


def from_ollama(response: Any, threshold: float = DEFAULT_THRESHOLD) -> ConfidenceReport:
    """Parse an Ollama /api/chat or /api/generate response requested with "logprobs": true."""
    data = _as_dict(response) or {}
    entries = data.get("logprobs") or []
    return ConfidenceReport(tokens=[_token_from_entry(e) for e in entries], threshold=threshold)


def analyze(response: Any, threshold: float = DEFAULT_THRESHOLD) -> ConfidenceReport:
    """Detect the response shape and build a report."""
    if isinstance(response, ConfidenceReport):
        response.threshold = threshold
        return response
    if isinstance(response, (list, tuple)):
        return from_logprobs(response, threshold=threshold)
    data = _as_dict(response) or {}
    if isinstance(data, dict):
        if "choices" in data:
            return from_openai(data, threshold=threshold)
        if "logprobs" in data:
            return from_ollama(data, threshold=threshold)
    return ConfidenceReport(tokens=[], threshold=threshold)
