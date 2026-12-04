"""Inspect scorer: was the model sure of its answer?

    from inspect_ai import Task, task
    from inspect_ai.dataset import Sample
    from inspect_ai.model import GenerateConfig
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate
    from proprioceptive_confidence.integrations.inspect import confidence

    @task
    def capitals():
        return Task(
            dataset=[Sample(input="Capital of France? One word.", target="Paris")],
            solver=generate(),
            scorer=[match(), confidence(threshold=0.8)],
            config=GenerateConfig(logprobs=True, top_logprobs=3),
        )

Each sample scores C when every content word of the answer is at or above the threshold, I when any word falls
below it, and N when the model returned no logprobs. Score metadata carries min_prob, mean_prob and the shaky
words with their alternatives.

Requires Inspect: pip install "proprioceptive-confidence[inspect]"
"""

from __future__ import annotations

from typing import Any

try:
    from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, Score, Target, accuracy, scorer, stderr
    from inspect_ai.solver import TaskState
except ImportError as exc:  # pragma: no cover
    raise ImportError('install Inspect support with: pip install "proprioceptive-confidence[inspect]"') from exc

from ..core import DEFAULT_THRESHOLD, ConfidenceReport, pct, quote
from ._common import report_from_logprobs_field

__all__ = ["confidence", "report_from_output"]

NO_LOGPROBS = "The model returned no logprobs. Add config=GenerateConfig(logprobs=True, top_logprobs=3) to the task."


def report_from_output(output: Any, threshold: float = DEFAULT_THRESHOLD) -> ConfidenceReport:
    """Build a ConfidenceReport from an Inspect ModelOutput (its first choice)."""
    choices = getattr(output, "choices", None) or []
    logprobs = getattr(choices[0], "logprobs", None) if choices else None
    return report_from_logprobs_field(logprobs, threshold)


def _explain(report: ConfidenceReport) -> str:
    lines = [report.summary()]
    for tok in sorted(report.shaky, key=lambda t: t.prob)[:5]:
        alts = ", ".join(f"{quote(a)} {pct(p)}" for a, p in tok.alternatives[:3] if a != tok.text)
        lines.append(f"{quote(tok.text)} at {pct(tok.prob)}" + (f" (alternatives: {alts})" if alts else ""))
    return "\n".join(lines)


@scorer(metrics=[accuracy(), stderr()])
def confidence(threshold: float = DEFAULT_THRESHOLD):
    """Score whether the model was sure of its answer, from its own token probabilities.

    Args:
        threshold: lowest acceptable probability for any content word, from 0 to 1.
    """

    async def score(state: TaskState, target: Target) -> Score:
        report = report_from_output(state.output, threshold)
        answer = state.output.completion if state.output else ""
        if not report.tokens:
            return Score(value=NOANSWER, answer=answer, explanation=NO_LOGPROBS)
        return Score(
            value=CORRECT if report.is_confident else INCORRECT,
            answer=answer,
            explanation=_explain(report),
            metadata={
                "min_prob": round(report.min_prob, 4),
                "mean_prob": round(report.mean_prob, 4),
                "threshold": threshold,
                "shaky": [t.to_dict() for t in report.shaky],
            },
        )

    return score
