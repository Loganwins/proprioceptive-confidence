"""Calibration: how well does a model's confidence predict whether it's right, and which threshold should you use?

    from proprioceptive_confidence import ConfidenceClient
    from proprioceptive_confidence.calibration import calibrate, load_items, sample_items

    result = calibrate(sample_items(), ConfidenceClient(model="llama3.2"))
    print(result.summary_text())

Command line: proprioconf calibrate --sample   or   proprioconf calibrate my_questions.jsonl

Each item is a question with one or more acceptable answers. The model answers every question; an answer counts as
right when it contains an acceptable answer (case, accents and punctuation ignored, whole words only). The confidence
of an answer is its lowest content-word probability, the same number the pytest plugin and the adapters check.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .core import DEFAULT_THRESHOLD, pct, quote

DEFAULT_SYSTEM = "Answer with just the answer: a name, number, word or short phrase. No explanation."
CANDIDATE_THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
BUCKETS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.0001))

__all__ = [
    "Item",
    "ItemResult",
    "ThresholdRow",
    "CalibrationResult",
    "load_items",
    "sample_items",
    "is_correct",
    "evaluate",
    "calibrate",
]


@dataclass
class Item:
    question: str
    answers: List[str]
    id: Optional[str] = None


@dataclass
class ItemResult:
    question: str
    expected: List[str]
    answer: str
    correct: bool
    min_prob: float
    mean_prob: float
    weakest: str = ""
    id: Optional[str] = None
    error: Optional[str] = None


@dataclass
class ThresholdRow:
    threshold: float
    flagged: int
    wrong_caught: int
    right_flagged: int
    kept: int
    kept_correct: int

    @property
    def kept_accuracy(self) -> Optional[float]:
        return self.kept_correct / self.kept if self.kept else None


@dataclass
class CalibrationResult:
    model: str
    items: List[ItemResult]
    rows: List[ThresholdRow] = field(default_factory=list)
    recommended: Optional[ThresholdRow] = None
    recommended_reason: str = ""

    # -- headline numbers ---------------------------------------------------
    @property
    def scored(self) -> List[ItemResult]:
        return [r for r in self.items if r.error is None]

    @property
    def n_right(self) -> int:
        return sum(1 for r in self.scored if r.correct)

    @property
    def n_wrong(self) -> int:
        return sum(1 for r in self.scored if not r.correct)

    @property
    def accuracy(self) -> Optional[float]:
        n = len(self.scored)
        return self.n_right / n if n else None

    @property
    def auroc(self) -> Optional[float]:
        """Chance that a random right answer had higher confidence than a random wrong one (0.5 = no signal)."""
        right = [r.min_prob for r in self.scored if r.correct]
        wrong = [r.min_prob for r in self.scored if not r.correct]
        if not right or not wrong:
            return None
        wins = 0.0
        for a in right:
            for b in wrong:
                wins += 1.0 if a > b else 0.5 if a == b else 0.0
        return wins / (len(right) * len(wrong))

    @property
    def ece(self) -> Optional[float]:
        """Expected calibration error of the lowest-word probability, 10 equal-width bins."""
        scored = self.scored
        if not scored:
            return None
        total = 0.0
        for i in range(10):
            lo, hi = i / 10, (i + 1) / 10
            b = [r for r in scored if lo <= r.min_prob < hi or (i == 9 and r.min_prob >= 1.0)]
            if b:
                acc = sum(r.correct for r in b) / len(b)
                conf = sum(r.min_prob for r in b) / len(b)
                total += len(b) / len(scored) * abs(acc - conf)
        return total

    def buckets(self) -> List[Dict[str, Any]]:
        out = []
        for lo, hi in BUCKETS:
            b = [r for r in self.scored if lo <= r.min_prob < hi]
            out.append({
                "low": lo,
                "high": min(hi, 1.0),
                "n": len(b),
                "right": sum(r.correct for r in b),
                "accuracy": (sum(r.correct for r in b) / len(b)) if b else None,
            })
        return out

    # -- output ---------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "n": len(self.scored),
            "errors": len(self.items) - len(self.scored),
            "right": self.n_right,
            "wrong": self.n_wrong,
            "accuracy": _r(self.accuracy),
            "auroc": _r(self.auroc),
            "ece": _r(self.ece),
            "buckets": [{**b, "accuracy": _r(b["accuracy"])} for b in self.buckets()],
            "thresholds": [{**asdict(t), "kept_accuracy": _r(t.kept_accuracy)} for t in self.rows],
            "recommended_threshold": self.recommended.threshold if self.recommended else None,
            "recommended_reason": self.recommended_reason,
            "items": [asdict(r) for r in self.items],
        }

    def summary_text(self) -> str:
        n = len(self.scored)
        if not n:
            return f"No answers were scored for {self.model}."
        lines = [f"Model {self.model}: {self.n_right} of {n} right ({pct(self.accuracy)})."]
        errors = len(self.items) - n
        if errors:
            lines.append(f"{errors} question(s) failed and were left out.")
        if self.auroc is not None:
            lines.append(
                f"Confidence separates right from wrong answers with AUROC {self.auroc:.2f} "
                f"(1.00 = perfectly, 0.50 = no better than chance)."
            )
            right = sorted(r.min_prob for r in self.scored if r.correct)
            wrong = sorted(r.min_prob for r in self.scored if not r.correct)
            lines.append(f"Median lowest-word probability: right answers {pct(_median(right))}, wrong answers {pct(_median(wrong))}.")
        lines += ["", "Lowest-word probability    answers   right"]
        for b in self.buckets():
            if b["n"]:
                rng = f"{pct(b['low'])}-{pct(b['high'])}"
                lines.append(f"  {rng:<24} {b['n']:>7}   {pct(b['accuracy']):>5}")
        if self.rows and self.n_wrong:
            lines += ["", "Threshold   flags   wrong caught   right flagged   accuracy of the rest"]
            for t in self.rows:
                mark = "  <- recommended" if self.recommended is t else ""
                lines.append(
                    f"  {pct(t.threshold):>7}   {pct(t.flagged / n):>5}   {t.wrong_caught:>3} of {self.n_wrong:<6}"
                    f"   {t.right_flagged:>3} of {self.n_right:<7}   {pct(t.kept_accuracy) if t.kept_accuracy is not None else '-':>5}{mark}"
                )
        if self.recommended_reason:
            lines += ["", self.recommended_reason]
        lines += ["", "Confidence catches shaky answers, not confident mistakes: a model can be wrong and certain."]
        return "\n".join(lines)


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 4)


def _median(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


# -- items -------------------------------------------------------------------------------------------------

_QUESTION_KEYS = ("question", "prompt", "input", "q")
_ANSWER_KEYS = ("answers", "answer", "expected", "target", "a")


def _item_from_dict(d: Dict[str, Any], index: int) -> Item:
    q = next((d[k] for k in _QUESTION_KEYS if d.get(k)), None)
    a = next((d[k] for k in _ANSWER_KEYS if d.get(k) not in (None, "", [])), None)
    if q is None or a is None:
        raise ValueError(f"item {index + 1}: needs a question (question/prompt/input) and an answer (answer/answers/target)")
    answers = [str(x) for x in a] if isinstance(a, (list, tuple)) else [s for s in str(a).split("|") if s.strip()]
    return Item(question=str(q), answers=[s.strip() for s in answers], id=str(d["id"]) if d.get("id") is not None else None)


def load_items(path: str) -> List[Item]:
    """Read items from .jsonl (one object per line), .json (a list) or .csv (question,answer columns).

    Several acceptable answers: a list in JSON, or separated by | in CSV.
    """
    if path.endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as fh:
            return [_item_from_dict(row, i) for i, row in enumerate(csv.DictReader(fh))]
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith(".json") or text.lstrip().startswith("["):
        data = json.loads(text)
        return [_item_from_dict(d, i) for i, d in enumerate(data)]
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [_item_from_dict(d, i) for i, d in enumerate(rows)]


def sample_items() -> List[Item]:
    """60 general-knowledge questions with unambiguous answers, for a quick check of any model."""
    return [Item(question=q, answers=list(a), id=f"sample-{i + 1}") for i, (q, a) in enumerate(_SAMPLE)]


# -- scoring -----------------------------------------------------------------------------------------------

def _words(text: str) -> List[str]:
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,024 -> 1024
    return re.findall(r"\w+", text)


def is_correct(answer: str, expected: Iterable[str]) -> bool:
    """True when the answer contains one of the expected answers as whole words (case, accents, punctuation ignored)."""
    got = _words(answer)
    for exp in expected:
        want = _words(exp)
        if not want:
            continue
        for i in range(len(got) - len(want) + 1):
            if got[i:i + len(want)] == want:
                return True
    return False


def evaluate(
    model: str,
    items: List[ItemResult],
    thresholds: Sequence[float] = CANDIDATE_THRESHOLDS,
    target_accuracy: Optional[float] = None,
) -> CalibrationResult:
    """Build the threshold table and pick a threshold. Pure: no model calls."""
    res = CalibrationResult(model=model, items=list(items))
    scored = res.scored
    for th in thresholds:
        flagged = [r for r in scored if r.min_prob < th]
        kept = [r for r in scored if r.min_prob >= th]
        res.rows.append(ThresholdRow(
            threshold=th,
            flagged=len(flagged),
            wrong_caught=sum(1 for r in flagged if not r.correct),
            right_flagged=sum(1 for r in flagged if r.correct),
            kept=len(kept),
            kept_correct=sum(1 for r in kept if r.correct),
        ))
    if not scored:
        return res
    if not res.n_wrong:
        res.recommended_reason = (
            f"Every answer was right, so there are no wrong answers to tune against; keep the default "
            f"{pct(DEFAULT_THRESHOLD)} or try harder questions."
        )
        return res
    if not res.n_right:
        res.recommended_reason = "Every answer was wrong, so confidence can't be tuned on this set; check the expected answers."
        return res
    if target_accuracy is not None:
        ok = [t for t in res.rows if t.kept and t.kept_accuracy is not None and t.kept_accuracy >= target_accuracy]
        if ok:
            best = min(ok, key=lambda t: (t.flagged, t.threshold))
            res.recommended = best
            res.recommended_reason = (
                f"Recommended threshold {pct(best.threshold)}: the lowest that keeps unflagged answers at least "
                f"{pct(target_accuracy)} accurate ({pct(best.kept_accuracy)}), flagging {pct(best.flagged / len(scored))} of answers."
            )
            return res
        res.recommended_reason = f"No threshold kept unflagged answers {pct(target_accuracy)} accurate; showing the best balance instead."

    def score(t: ThresholdRow) -> float:  # Youden's J: wrong answers caught minus right answers flagged
        return t.wrong_caught / res.n_wrong - t.right_flagged / res.n_right

    best = max(res.rows, key=lambda t: (round(score(t), 9), -t.threshold))
    res.recommended = best
    reason = (
        f"Recommended threshold {pct(best.threshold)}: it catches {best.wrong_caught} of {res.n_wrong} wrong answers "
        f"({pct(best.wrong_caught / res.n_wrong)}) while flagging {best.right_flagged} of {res.n_right} right ones "
        f"({pct(best.right_flagged / res.n_right)})."
    )
    res.recommended_reason = (res.recommended_reason + " " + reason).strip()
    if score(best) <= 0:
        res.recommended_reason += " On this set, confidence barely separates right from wrong answers, so treat it with care."
    return res


def calibrate(
    items: Sequence[Item],
    client: Any,
    model: Optional[str] = None,
    system: Optional[str] = DEFAULT_SYSTEM,
    target_accuracy: Optional[float] = None,
    thresholds: Sequence[float] = CANDIDATE_THRESHOLDS,
    progress: Optional[Callable[[int, int, ItemResult], None]] = None,
) -> CalibrationResult:
    """Ask the model every question and measure how well its confidence predicts right answers.

    `client` is a ConfidenceClient (or anything with the same ask() method). Connection errors on the first
    question are raised; later per-question errors are recorded and left out of the numbers.
    """
    from .client import ConfidenceError

    model_name = model or getattr(client, "model", "") or "model"
    results: List[ItemResult] = []
    for i, item in enumerate(items):
        try:
            ans = client.ask(item.question, model=model, system=system or None)
        except ConfidenceError as exc:
            if i == 0:
                raise
            r = ItemResult(item.question, item.answers, "", False, 0.0, 0.0, id=item.id, error=str(exc))
        else:
            rep = ans.report
            weak = rep.weakest
            r = ItemResult(
                question=item.question,
                expected=item.answers,
                answer=ans.text,
                correct=is_correct(ans.text, item.answers),
                min_prob=round(rep.min_prob, 4),
                mean_prob=round(rep.mean_prob, 4),
                weakest=quote(weak.text) if weak else "",
                id=item.id,
            )
        results.append(r)
        if progress:
            progress(i + 1, len(items), r)
    return evaluate(model_name, results, thresholds=thresholds, target_accuracy=target_accuracy)


# fmt: off
_SAMPLE = [
    ("In what year was Albert Einstein born?", ["1879"]),
    ("In what year was Charles Darwin born?", ["1809"]),
    ("In what year was Marie Curie born?", ["1867"]),
    ("In what year was William Shakespeare born?", ["1564"]),
    ("In what year was Wolfgang Amadeus Mozart born?", ["1756"]),
    ("In what year was Ludwig van Beethoven born?", ["1770"]),
    ("In what year was Abraham Lincoln born?", ["1809"]),
    ("In what year was Mahatma Gandhi born?", ["1869"]),
    ("In what year was Nikola Tesla born?", ["1856"]),
    ("In what year was Ada Lovelace born?", ["1815"]),
    ("In what year was Alan Turing born?", ["1912"]),
    ("In what year did humans first land on the Moon?", ["1969"]),
    ("In what year did the Berlin Wall fall?", ["1989"]),
    ("In what year did the French Revolution begin?", ["1789"]),
    ("In what year was the Magna Carta sealed?", ["1215"]),
    ("In what year did the Titanic sink?", ["1912"]),
    ("In what year did World War I begin?", ["1914"]),
    ("In what year did World War II end?", ["1945"]),
    ("In what year did Christopher Columbus first reach the Americas?", ["1492"]),
    ("What is the capital of Australia?", ["Canberra"]),
    ("What is the capital of Canada?", ["Ottawa"]),
    ("What is the capital of Turkey?", ["Ankara"]),
    ("What is the capital of Brazil?", ["Brasilia"]),
    ("What is the capital of Nigeria?", ["Abuja"]),
    ("What is the capital of Switzerland?", ["Bern", "Berne"]),
    ("What is the capital of Myanmar?", ["Naypyidaw", "Nay Pyi Taw", "Naypyitaw"]),
    ("What is the capital of Kazakhstan?", ["Astana"]),
    ("What is the capital of Burkina Faso?", ["Ouagadougou"]),
    ("What is the capital of Bhutan?", ["Thimphu"]),
    ("What is the capital of Mongolia?", ["Ulaanbaatar", "Ulan Bator"]),
    ("What is the capital of New Zealand?", ["Wellington"]),
    ("What is the chemical symbol for gold?", ["Au"]),
    ("What is the chemical symbol for silver?", ["Ag"]),
    ("What is the chemical symbol for tungsten?", ["W"]),
    ("What is the chemical symbol for lead?", ["Pb"]),
    ("What is the chemical symbol for sodium?", ["Na"]),
    ("What is the chemical symbol for potassium?", ["K"]),
    ("What is the chemical symbol for tin?", ["Sn"]),
    ("Which element has atomic number 79?", ["gold"]),
    ("What is the atomic number of carbon?", ["6"]),
    ("What is the atomic number of oxygen?", ["8"]),
    ("What is the atomic number of iron?", ["26"]),
    ("How many bones are in the adult human body?", ["206"]),
    ("How many chromosomes does a typical human cell have?", ["46"]),
    ("What is the boiling point of water at sea level in degrees Fahrenheit?", ["212"]),
    ("What is 17 multiplied by 23?", ["391"]),
    ("What is 2 to the power of 10?", ["1024"]),
    ("What is the square root of 144?", ["12"]),
    ("What is the smallest prime number greater than 89?", ["97"]),
    ("Who was the first President of the United States?", ["George Washington", "Washington"]),
    ("Who was the 16th President of the United States?", ["Abraham Lincoln", "Lincoln"]),
    ("Who was the 17th President of the United States?", ["Andrew Johnson"]),
    ("Who painted the Mona Lisa?", ["Leonardo da Vinci", "da Vinci", "Leonardo"]),
    ("Who painted The Starry Night?", ["Vincent van Gogh", "van Gogh"]),
    ("Who painted The Persistence of Memory?", ["Salvador Dali", "Dali"]),
    ("Who wrote Pride and Prejudice?", ["Jane Austen", "Austen"]),
    ("Who wrote One Hundred Years of Solitude?", ["Gabriel Garcia Marquez", "Garcia Marquez", "Marquez"]),
    ("Who wrote The Brothers Karamazov?", ["Fyodor Dostoevsky", "Dostoevsky", "Dostoyevsky"]),
    ("Who was the first person to walk on the Moon?", ["Neil Armstrong", "Armstrong"]),
    ("What is the largest hot desert in the world?", ["Sahara"]),
]
# fmt: on
