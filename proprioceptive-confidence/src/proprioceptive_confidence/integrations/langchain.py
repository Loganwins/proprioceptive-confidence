"""LangChain callback: a confidence report for every LLM call that returns logprobs.

    from langchain_openai import ChatOpenAI
    from proprioceptive_confidence.integrations.langchain import ConfidenceCallbackHandler

    conf = ConfidenceCallbackHandler(threshold=0.8)
    llm = ChatOpenAI(model="gpt-4o-mini", logprobs=True, callbacks=[conf])
    llm.invoke("In what year was Albert Einstein born?")
    print(conf.last_report.summary())

Requires langchain-core: pip install "proprioceptive-confidence[langchain]"
"""

from __future__ import annotations

from typing import Any, Callable, Optional

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as exc:  # pragma: no cover
    raise ImportError('install LangChain support with: pip install "proprioceptive-confidence[langchain]"') from exc

from ..core import DEFAULT_THRESHOLD, ConfidenceReport
from ._common import LowConfidenceError, _Collector, report_from_logprobs_field

__all__ = ["ConfidenceCallbackHandler", "LowConfidenceError"]


class ConfidenceCallbackHandler(BaseCallbackHandler, _Collector):
    """Collects a ConfidenceReport from each generation's logprobs."""

    raise_error = True  # let LowConfidenceError reach the caller in raise_on_low mode

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        on_report: Optional[Callable[[ConfidenceReport], None]] = None,
        raise_on_low: bool = False,
    ) -> None:
        BaseCallbackHandler.__init__(self)
        _Collector.__init__(self, threshold=threshold, on_report=on_report, raise_on_low=raise_on_low)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for gens in getattr(response, "generations", None) or []:
            for gen in gens:
                logprobs = None
                info = getattr(gen, "generation_info", None) or {}
                if isinstance(info, dict):
                    logprobs = info.get("logprobs")
                message = getattr(gen, "message", None)
                if logprobs is None and message is not None:
                    meta = getattr(message, "response_metadata", None) or {}
                    if isinstance(meta, dict):
                        logprobs = meta.get("logprobs")
                if logprobs is None:
                    continue
                self._record(report_from_logprobs_field(logprobs, self.threshold))
