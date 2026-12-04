"""Command line: ask a local model and see how sure it was about every word.

    proprioconf "In what year was Albert Einstein born? Answer with just the year."
    proprioconf --api openai --base-url http://127.0.0.1:8000/v1 --model my-model "..."
    proprioconf calibrate --sample                 # how well does confidence predict right answers?
    proprioconf calibrate my_questions.jsonl --model qwen3:4b --json result.json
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


def calibrate_main(argv) -> int:
    from .calibration import DEFAULT_SYSTEM, calibrate, load_items, sample_items

    ap = argparse.ArgumentParser(
        prog="proprioconf calibrate",
        description="Measure how well a model's confidence predicts right answers on your own questions, "
        "and get a recommended threshold.",
        epilog="Questions file: .jsonl lines like {\"question\": \"...\", \"answer\": \"...\"} "
        "(several acceptable answers: \"answers\": [...]), a .json list, or a .csv with question,answer columns "
        "(several answers separated by |).",
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("file", nargs="?", help="questions file (.jsonl, .json or .csv)")
    src.add_argument("--sample", action="store_true", help="use the built-in 60 general-knowledge questions")
    ap.add_argument("--model", "-m", default=None, help="model name (default: $PCONF_MODEL or llama3.2)")
    ap.add_argument("--api", choices=["ollama", "openai"], default=None, help="server type (default: ollama)")
    ap.add_argument("--base-url", default=None, help="server address (default: $OLLAMA_HOST or http://127.0.0.1:11434)")
    ap.add_argument("--system", default=DEFAULT_SYSTEM, help='system prompt (default asks for short answers; "" for none)')
    ap.add_argument("--target-accuracy", type=float, default=None,
                    help="recommend the lowest threshold that keeps unflagged answers at least this accurate, e.g. 0.95")
    ap.add_argument("--limit", type=int, default=None, help="only ask the first N questions")
    ap.add_argument("--json", dest="json_out", default=None, help="write the full result, every answer included, to this JSON file")
    ap.add_argument("--quiet", "-q", action="store_true", help="no per-question progress")
    args = ap.parse_args(argv)

    try:
        items = sample_items() if args.sample else load_items(args.file)
    except (OSError, ValueError) as exc:
        print(f"proprioconf calibrate: {exc}", file=sys.stderr)
        return 2
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("proprioconf calibrate: no questions to ask", file=sys.stderr)
        return 2

    def progress(i, n, r):
        if args.quiet:
            return
        mark = "error" if r.error else ("right" if r.correct else "WRONG")
        print(f"[{i}/{n}] {mark:<5} lowest {pct(r.min_prob):>4}  {r.answer[:50]!r}", file=sys.stderr)

    client = ConfidenceClient(model=args.model, base_url=args.base_url, api=args.api)
    try:
        result = calibrate(items, client, model=args.model, system=args.system,
                           target_accuracy=args.target_accuracy, progress=progress)
    except ConfidenceError as exc:
        print(f"proprioconf calibrate: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(file=sys.stderr)
    print(result.summary_text())
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)
        print(f"\nwrote {args.json_out}")
    print()
    print(LENS_LINE)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "calibrate":
        return calibrate_main(argv[1:])
    ap = argparse.ArgumentParser(prog="proprioconf", description="Ask a model and see how sure it was about every word.",
                                 epilog="Also: proprioconf calibrate --help")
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
