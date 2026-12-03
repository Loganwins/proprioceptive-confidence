# Proprioceptive confidence tools

**See how sure a language model was about every word, in your tests, your agents and your code.**

Three small packages from [Proprioceptive AI](https://proprioceptiveai.com) that read a model's own token
probabilities. No judge model, no extra API cost, and nothing leaves your machine when you use a local model.

| Package | What it does | Install |
|---|---|---|
| [`pytest-llm-confidence`](pytest-llm-confidence) | Fail a test when the model wasn't sure of its answer. | `pip install pytest-llm-confidence` |
| [`proprioceptive-mcp`](proprioceptive-mcp) | Let Claude Code, Cursor and other agents ask your local model and see how sure it was. | `claude mcp add proprioceptive -- uvx proprioceptive-mcp` |
| [`proprioceptive-confidence`](proprioceptive-confidence) | The core: confidence reports from Ollama or any OpenAI-compatible server, plus LangChain and LiteLLM adapters and a `proprioconf` command. | `pip install proprioceptive-confidence` |

```python
def test_capital(llm_confidence):
    ans = llm_confidence.ask("What is the capital of Australia? Answer with one word.")
    llm_confidence.assert_confident(ans)   # fails if any word was below 80%
```

Works with Ollama 0.12+ and any OpenAI-compatible server that returns `logprobs` (OpenAI, vLLM, llama.cpp,
LM Studio).

**What these tools can't do:** a model can be wrong and certain. Token probabilities catch shaky answers, not
confident mistakes.

**Want the full picture?** [Proprioceptive Lens](https://pypi.org/project/proprioceptive-lens/) shows every word's
confidence live in a local app, with double-check, private memory and internal-state behaviour readings:
`pip install proprioceptive-lens`.

## Licence

The three packages in this repository are MIT licensed (see [LICENSE](LICENSE)). Other Proprioceptive AI products
have their own terms.
