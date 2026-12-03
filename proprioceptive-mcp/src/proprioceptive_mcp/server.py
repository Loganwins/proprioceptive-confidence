"""proprioceptive-mcp: an MCP server that lets agents ask your local model and see how sure it was.

Tools:
  ask_local_model    ask the local model a question; returns the answer, how sure the model was about
                     each word, the shaky words, and (for shaky short answers) a double-check
  list_local_models  list the models your local server can run

Configuration (environment variables or command-line flags):
  PCONF_MODEL      default model (llama3.2)
  PCONF_API        ollama (default) or openai
  PCONF_BASE_URL   server address (default $OLLAMA_HOST or http://127.0.0.1:11434)
  PCONF_THRESHOLD  probability below which a word counts as shaky (0.8)
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

from typing_extensions import NotRequired, TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from proprioceptive_confidence import DEFAULT_THRESHOLD, ConfidenceClient, ConfidenceError

from . import __version__

INSTRUCTIONS = (
    "This server connects you to the user's own local language model (usually through Ollama) and reports how "
    "sure that model was about every word of its answer, from its token probabilities. Use ask_local_model when "
    "the user wants a local or private second opinion, or wants to compare your answer with their local model. "
    "Read the result as follows: 'confident' means every word was above the threshold; 'shaky' lists the words the "
    "model hesitated on. A double-check that disagrees means the short answer did not hold up when re-asked in "
    "full. High confidence is not proof of correctness: models can be confidently wrong."
)

LENS_NOTE = "See this live in a local app, with memory and internal-state readings: pip install proprioceptive-lens"

ClientFactory = Callable[[], ConfidenceClient]


class Alternative(TypedDict):
    text: str
    prob: float


class ShakyWord(TypedDict):
    text: str
    prob: float
    alternatives: List[Alternative]


class DoubleCheckResult(TypedDict):
    second_answer: str
    agrees: bool
    second_summary: str


class AskResult(TypedDict):
    answer: str
    model: str
    verdict: str
    summary: str
    threshold: float
    min_prob: float
    mean_prob: float
    shaky_words: List[ShakyWord]
    note: str
    more: str
    double_check: NotRequired[DoubleCheckResult]


class ModelList(TypedDict):
    server: str
    api: str
    default_model: str
    models: List[str]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def default_client() -> ConfidenceClient:
    return ConfidenceClient(threshold=_env_float("PCONF_THRESHOLD", DEFAULT_THRESHOLD))


def build_server(client_factory: Optional[ClientFactory] = None) -> MCPServer:
    make_client = client_factory or default_client

    server = MCPServer(
        name="proprioceptive",
        title="Proprioceptive: local model confidence",
        description="Ask your local model and see how sure it was about every word.",
        instructions=INSTRUCTIONS,
        website_url="https://proprioceptiveai.com",
        version=__version__,
    )

    @server.tool(
        name="ask_local_model",
        title="Ask the local model",
        description=(
            "Ask the user's local language model a question. Returns its answer, how sure it was about each word, "
            "the words it hesitated on, and, for shaky short answers, whether the answer held up when re-asked in full."
        ),
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False, idempotent_hint=True),
    )
    def ask_local_model(
        prompt: str,
        model: Optional[str] = None,
        double_check: bool = True,
        threshold: Optional[float] = None,
    ) -> AskResult:
        """Ask the local model and report its confidence.

        Args:
            prompt: the question or instruction for the local model.
            model: model name, e.g. "llama3.2" or "qwen3:4b". Defaults to the server's configured model.
            double_check: re-ask shaky short answers in full and report whether they agree.
            threshold: probability (0 to 1) below which a word counts as shaky. Default 0.8.
        """
        client = make_client()
        if threshold is not None:
            if not 0.0 < threshold <= 1.0:
                raise ToolError("threshold must be between 0 and 1")
            client.threshold = threshold
        try:
            ans = client.ask(prompt, model=model, double_check=double_check)
        except ConfidenceError as exc:
            raise ToolError(
                f"{exc}. Is your local model server running? For Ollama: `ollama serve`, then `ollama pull {model or client.model}`."
            ) from exc
        rep = ans.report
        result: AskResult = {
            "answer": ans.text,
            "model": ans.model,
            "verdict": "confident" if rep.is_confident else "shaky",
            "summary": rep.summary(),
            "threshold": rep.threshold,
            "min_prob": round(rep.min_prob, 4),
            "mean_prob": round(rep.mean_prob, 4),
            "shaky_words": [
                {"text": t.text.strip(), "prob": round(t.prob, 4),
                 "alternatives": [{"text": a.strip(), "prob": round(p, 4)} for a, p in t.alternatives if a != t.text][:3]}
                for t in sorted(rep.shaky, key=lambda t: t.prob)[:10]
            ],
            "note": "Token probabilities catch shaky answers, not confident mistakes.",
            "more": LENS_NOTE,
        }
        if ans.double_check is not None:
            dc = ans.double_check
            result["double_check"] = {
                "second_answer": dc.second_answer,
                "agrees": dc.agrees,
                "second_summary": dc.report.summary(),
            }
        return result

    @server.tool(
        name="list_local_models",
        title="List local models",
        description="List the models the user's local model server can run.",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False, idempotent_hint=True),
    )
    def list_local_models() -> ModelList:
        """List models available on the local model server."""
        client = make_client()
        try:
            models = client.list_models()
        except ConfidenceError as exc:
            raise ToolError(f"{exc}. Is your local model server running? For Ollama: `ollama serve`.") from exc
        return {"server": client.base_url, "api": client.api, "default_model": client.model, "models": models}

    return server


def main(argv: Optional[list] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="proprioceptive-mcp", description="MCP server: ask your local model and see how sure it was.")
    ap.add_argument("--model", help="default model (env PCONF_MODEL, default llama3.2)")
    ap.add_argument("--api", choices=["ollama", "openai"], help="server type (env PCONF_API, default ollama)")
    ap.add_argument("--base-url", help="model server address (env PCONF_BASE_URL)")
    ap.add_argument("--threshold", type=float, help="shaky-word threshold (env PCONF_THRESHOLD, default 0.8)")
    ap.add_argument("--version", action="version", version=f"proprioceptive-mcp {__version__}")
    args = ap.parse_args(argv)
    for flag, env in (("model", "PCONF_MODEL"), ("api", "PCONF_API"), ("base_url", "PCONF_BASE_URL"), ("threshold", "PCONF_THRESHOLD")):
        val = getattr(args, flag)
        if val is not None:
            os.environ[env] = str(val)
    build_server().run("stdio")
    return 0
