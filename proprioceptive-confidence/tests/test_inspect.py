import math

import pytest

LN = math.log


def _output(model, text, entries):
    from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, Logprob, Logprobs, ModelOutput, TopLogprob

    content = [
        Logprob(token=tok, logprob=LN(p), top_logprobs=[TopLogprob(token=a, logprob=LN(ap)) for a, ap in alts])
        for tok, p, alts in entries
    ]
    choice = ChatCompletionChoice(message=ChatMessageAssistant(content=text, model=model), logprobs=Logprobs(content=content))
    return ModelOutput(model=model, choices=[choice])


def test_report_from_inspect_output():
    pytest.importorskip("inspect_ai")
    from proprioceptive_confidence.integrations.inspect import report_from_output

    out = _output("mockllm/model", "1904", [("190", 0.5, [("190", 0.5), ("187", 0.3)]), ("4", 0.9, [])])
    rep = report_from_output(out, threshold=0.8)
    assert rep.text == "1904" and not rep.is_confident
    assert rep.weakest.text == "190" and rep.weakest.alternatives[1] == ("187", pytest.approx(0.3))


def test_confidence_scorer_in_a_real_inspect_eval(tmp_path):
    pytest.importorskip("inspect_ai")
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import GenerateConfig, ModelOutput, get_model
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate

    from proprioceptive_confidence.integrations.inspect import confidence

    outputs = [
        _output("mockllm/model", "Paris", [("Paris", 0.99, [])]),
        _output("mockllm/model", "1904", [("190", 0.5, [("187", 0.3)]), ("4", 0.9, [])]),
        ModelOutput.from_content(model="mockllm/model", content="no logprobs here"),
    ]
    model = get_model("mockllm/model", custom_outputs=outputs)
    task = Task(
        dataset=[
            Sample(input="Capital of France? One word.", target="Paris"),
            Sample(input="Einstein's birth year?", target="1879"),
            Sample(input="Anything", target="x"),
        ],
        solver=generate(),
        scorer=[match(), confidence(threshold=0.8)],
        config=GenerateConfig(logprobs=True, top_logprobs=3),
    )
    (log,) = eval(task, model=model, log_dir=str(tmp_path), display="none")
    assert log.status == "success"
    values = [s.scores["confidence"].value for s in log.samples]
    assert values == ["C", "I", "N"]
    shaky = log.samples[1].scores["confidence"]
    assert shaky.metadata["min_prob"] == pytest.approx(0.5) and shaky.metadata["shaky"][0]["text"] == "190"
    assert '"190" at 50%' in shaky.explanation
    conf_metrics = [s for s in log.results.scores if s.name == "confidence"][0].metrics
    assert conf_metrics["accuracy"].value == pytest.approx(1 / 3)
