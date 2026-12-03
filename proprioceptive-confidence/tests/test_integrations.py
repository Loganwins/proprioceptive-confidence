import math

import pytest

LN = math.log


def test_langchain_handler_reads_generation_info_and_metadata():
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from proprioceptive_confidence.integrations.langchain import ConfidenceCallbackHandler, LowConfidenceError

    lp = {"content": [{"token": "190", "logprob": LN(0.66)}, {"token": "4", "logprob": LN(0.97)}]}
    gen1 = ChatGeneration(message=AIMessage(content="1904"), generation_info={"logprobs": lp})
    gen2 = ChatGeneration(message=AIMessage(content="Paris", response_metadata={"logprobs": {"content": [{"token": "Paris", "logprob": LN(0.99)}]}}))
    seen = []
    h = ConfidenceCallbackHandler(threshold=0.8, on_report=seen.append)
    h.on_llm_end(LLMResult(generations=[[gen1], [gen2]]))
    assert len(h.reports) == 2 and len(seen) == 2
    assert not h.reports[0].is_confident and h.last_report.is_confident

    strict = ConfidenceCallbackHandler(threshold=0.8, raise_on_low=True)
    with pytest.raises(LowConfidenceError):
        strict.on_llm_end(LLMResult(generations=[[gen1]]))


def test_langchain_handler_through_a_real_chat_model_run():
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: F401
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from proprioceptive_confidence.integrations.langchain import ConfidenceCallbackHandler

    class LogprobModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "logprob-fake"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            lp = {"content": [{"token": "Syd", "logprob": LN(0.41)}, {"token": "ney", "logprob": LN(0.99)}]}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Sydney"), generation_info={"logprobs": lp})])

    h = ConfidenceCallbackHandler(threshold=0.8)
    LogprobModel().invoke("Capital of Australia?", config={"callbacks": [h]})
    assert h.last_report is not None and not h.last_report.is_confident
    assert '"Syd" at 41%' in h.last_report.summary()


def test_litellm_logger_parses_model_response():
    litellm = pytest.importorskip("litellm")
    from proprioceptive_confidence.integrations.litellm import ConfidenceLogger

    resp = litellm.ModelResponse(
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": "1904"},
            "finish_reason": "stop",
            "logprobs": {"content": [
                {"token": "190", "logprob": LN(0.66), "bytes": None, "top_logprobs": []},
                {"token": "4", "logprob": LN(0.97), "bytes": None, "top_logprobs": []},
            ]},
        }]
    )
    seen = []
    log = ConfidenceLogger(threshold=0.8, on_report=seen.append)
    log.log_success_event({}, resp, None, None)
    assert seen and not seen[0].is_confident
    assert log.last_report.text == "1904"


def test_litellm_logger_async_and_missing_logprobs():
    litellm = pytest.importorskip("litellm")
    import asyncio

    from proprioceptive_confidence.integrations.litellm import ConfidenceLogger

    log = ConfidenceLogger()
    plain = litellm.ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}])
    asyncio.run(log.async_log_success_event({}, plain, None, None))
    assert log.reports == []
