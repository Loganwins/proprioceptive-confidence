"""Command line: ask a local model and see how sure it was about every word.

    proprioconf "In what year was Albert Einstein born? Answer with just the year."
    proprioconf --api openai --base-url http://127.0.0.1:8000/v1 --model my-model "..."
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .client import ConfidenceClient, ConfidenceError
from .core import DEFAULT_THRESHOLD, pct

LENS_LINE = "See this live in a full app, with memory and internal-state readings: pip install proprioceptive-lens"


def _color(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.9):
        return "\033[38;5;121m"   # green
    if prob >= threshold:
        return "\033[38;5;229m"   # yellow
    return "\033[38;5;215m\033[4m"  # orange, underlined


def render(report, threshold: float, use_color: bool) -> str:
    if not use_color:
        return report.text
    reset = "\033[0m"
    return "".join(_color(t.prob, threshold) + t.text + reset for t in report.tokens)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="proprioconf", description="Ask a model and see how sure it was about every word.")
    ap.add_argument("prompt", nargs="+", help="the question to ask")
    ap.add_argument("--model", "-m", default=None, help="model name (default: $PCONF_MODEL or llama3.2)")
    ap.add_argument("--api", choices=["ollama", "openai"], default=None, help="server type (default: ollama)")
    ap.add_argument("--base-url", default=None, help="server address (default: $OLLAMA_HOST or http://127.0.0.1:11434)")
    ap.add_argument("--threshold", "-t", type=float, default=DEFAULT_THRESHOLD, help="probability below which a word counts as shaky (default 0.8)")
    ap.add_argument("--double-check", "-d", action="store_true", help="re-ask shaky short answers in full")
    ap.add_argument("--json", action="store_true", help="print JSON instead of coloured text")
    ap.add_argument("--version", action="version", version=f"proprioconf {__version__}")
    args = ap.parse_args(argv)

    client = ConfidenceClient(model=args.model, base_url=args.base_url, api=args.api, threshold=args.threshold)
    try:
        ans = client.ask(" ".join(args.prompt), double_check=args.double_check)
    except ConfidenceError as exc:
        print(f"proprioconf: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2))
        return 0
    use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    print(render(ans.report, args.threshold, use_color))
    print()
    print(ans.report.summary())
    if ans.double_check is not None:
        dc = ans.double_check
        verdict = "answers agree" if dc.agrees else "answers disagree"
        print(f"double-check: {dc.second_answer!r} ({verdict})")
    print()
    print(LENS_LINE)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
