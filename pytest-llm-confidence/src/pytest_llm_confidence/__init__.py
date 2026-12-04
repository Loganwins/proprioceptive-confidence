"""pytest-llm-confidence: fail a test when the model wasn't sure of its answer.

    def test_capital(llm_confidence):
        ans = llm_confidence.ask("What is the capital of Australia? One word.")
        llm_confidence.assert_confident(ans)

From Proprioceptive AI (https://proprioceptiveai.com).
"""

__version__ = "0.2.0"

from .plugin import LLMConfidence, ShakyAnswerError, assert_confident  # noqa: E402

__all__ = ["__version__", "LLMConfidence", "ShakyAnswerError", "assert_confident"]
