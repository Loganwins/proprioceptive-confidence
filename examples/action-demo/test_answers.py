"""Demo for Loganwins/llm-confidence-action: one confident answer, one the model is often unsure of."""

import pytest
from pytest_llm_confidence import ShakyAnswerError


def test_capital(llm_confidence):
    ans = llm_confidence.ask("What is the capital of France? Answer with one word.")
    assert "Paris" in ans.text
    llm_confidence.assert_confident(ans)


@pytest.mark.xfail(raises=ShakyAnswerError, reason="small models are often unsure of exact years; shows a shaky answer being caught")
def test_birth_year(llm_confidence):
    ans = llm_confidence.ask("In what year was Albert Einstein born? Answer with just the year.")
    llm_confidence.assert_confident(ans)
