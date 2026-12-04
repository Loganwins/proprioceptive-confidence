"""proprioceptive-confidence: see how sure a language model was about every word.

    from proprioceptive_confidence import ask
    ans = ask("In what year was Albert Einstein born? Answer with just the year.", model="llama3.2")
    print(ans.text, ans.report.summary())

From Proprioceptive AI (https://proprioceptiveai.com). For a full local app with live
confidence colouring, memory and internal-state readings: pip install proprioceptive-lens
"""

__version__ = "0.2.0"

from .core import (  # noqa: E402
    DEFAULT_THRESHOLD,
    ConfidenceReport,
    Token,
    analyze,
    from_logprobs,
    from_ollama,
    from_openai,
)
from .client import Answer, ConfidenceClient, ConfidenceError, DoubleCheck, answers_agree, ask  # noqa: E402

__all__ = [
    "__version__",
    "DEFAULT_THRESHOLD",
    "Answer",
    "ConfidenceClient",
    "ConfidenceError",
    "ConfidenceReport",
    "DoubleCheck",
    "Token",
    "analyze",
    "answers_agree",
    "ask",
    "from_logprobs",
    "from_ollama",
    "from_openai",
]
