# Proprioceptive confidence tools

**See how sure a language model was about every word, in your tests, your agents and your code.**

Three small packages from [Proprioceptive AI](https://proprioceptiveai.com) that read a model's own token
probabilities. No judge model, no extra API cost, and nothing leaves your machine when you use a local model.

| Package | What it does | Install |
|---|---|---|
| [`pytest-llm-confidence`](pytest-llm-confidence) | Fail a test when the model wasn't sure of its answer. | `pip install pytest-llm-confidence` |
| [`proprioceptive-mcp`](proprioceptive-mcp) | Let Claude Code, Cursor and other agents ask your local model and see how sure it was. | `claude mcp add proprioceptive -- uvx proprioceptive-mcp` |
| [`proprioceptive-confidence`](proprioceptive-confidence) | The core: confidence reports from Ollama or any OpenAI-compatible server, plus LangChain, LiteLLM and Inspect adapters and a `proprioconf` command. | `pip install proprioceptive-confidence` |

```python
def test_capital(llm_confidence):
    ans = llm_confidence.ask("What is the capital of Australia? Answer with one word.")
    llm_confidence.assert_confident(ans)   # fails if any word was below 80%
```

Also: an [Inspect](https://inspect.aisi.org.uk/) scorer (`pip install "proprioceptive-confidence[inspect]"`) and a
GitHub Action, [LLM Confidence Check](https://github.com/Loganwins/llm-confidence-action), that runs the pytest plugin
in CI against a local Ollama model.

Works with Ollama 0.12+ and any OpenAI-compatible server that returns `logprobs` (OpenAI, vLLM, llama.cpp,
LM Studio).

**What these tools can't do:** a model can be wrong and certain. Token probabilities catch shaky answers, not
confident mistakes.

## The Proprioceptive lineup

Sense it, steer it, prove it: one research core, four steps.

| Step | Product | What it does | Price |
|---|---|---|---|
| 1. Test | **These tools**, the [LLM Confidence Check](https://github.com/Loganwins/llm-confidence-action) GitHub Action | Catch shaky answers in tests, CI and agents | Free, MIT |
| 2. See | [Proprioceptive Lens](https://proprioceptiveai.com/products/try-free/) | See how sure your local model is on every word, double-check shaky answers and steer it | Free to use |
| 3. Verify | [Swarm](https://proprioceptiveai.com/products/swarm/) | Ask the swarm, get a receipt: consensus answers anyone can verify | Free during beta |
| 4. Control | [Proprioceptor](https://proprioceptiveai.com/proprioceptor/) | On-prem sensing, control and verification for the AI you run | [Book a call](https://proprioceptiveai.com/products.html#consulting) |

Behind all of it: [published research](https://proprioceptiveai.com/publications.html) and
[research models](https://huggingface.co/LoganResearch).

## Licence

The three packages in this repository are MIT licensed (see [LICENSE](LICENSE)). Other Proprioceptive AI products
have their own terms.
