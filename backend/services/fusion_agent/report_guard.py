"""
Report guard — enforces the narrative EVIDENCE RULES on the LLM's output.

The prompt states the rules (narrative._build_main_prompt (b), (d), (h), (i),
(j)), but on real calls the model still wrote them: "buying signals" in a
client meeting, "lower vocal arousal" when the code had computed "similar",
an unclear face read as "a lack of consistent confidence", self-touch as
"possible discomfort". Each GuardRule (Strategy) rewrites or drops one
sentence; ReportGuard walks every text field of the parsed report.
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Optional

logger = logging.getLogger("nexus.fusion.report_guard")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# ", indicating …", "which suggests …", "revealing …" — an interpretation
# attached to an observation; runs to the end of the clause.
_INTERPRETATION = re.compile(
    r",?\s*(?:(?:which|that|this)\s+(?:may\s+|might\s+|could\s+)?)?"
    r"(?:suggest\w*|indicat\w*|impl(?:y|ies|ying)|reveal\w*|point(?:s|ing)?\s+to|"
    r"signal(?:led|ling|ing)|reflect\w*|hint\w*\s+at|show(?:s|ed|ing)?\s+signs\s+of)\b[^.;!?]*",
    re.IGNORECASE,
)


class GuardRule(ABC):
    """One evidence rule. apply() returns the rewritten sentence, or None to drop it."""

    name: str = "rule"

    @abstractmethod
    def apply(self, sentence: str) -> Optional[str]:
        ...


class TermRule(GuardRule):
    """Replace a term with the meeting type's wording (rule j)."""

    def __init__(self, name: str, pattern: str, replacement: str):
        self.name = name
        self._pattern = re.compile(pattern, re.IGNORECASE)
        self._replacement = replacement

    def apply(self, sentence: str) -> Optional[str]:
        def keep_case(m: re.Match) -> str:
            r = self._replacement
            if not m.group(0).lower().endswith("s") and r.endswith("s"):
                r = r[:-1]                          # singular stays singular
            return r[:1].upper() + r[1:] if m.group(0)[:1].isupper() else r
        return self._pattern.sub(keep_case, sentence)


class InterpretationRule(GuardRule):
    """
    Where a sentence mentions `trigger`, cut interpretations attached to it —
    all of them, or only those naming a `forbidden` reading. The observation
    stays ("touched their face several times").
    """

    def __init__(self, name: str, trigger: str, forbidden: Optional[str] = None):
        self.name = name
        self._trigger = re.compile(trigger, re.IGNORECASE)
        self._forbidden = re.compile(forbidden, re.IGNORECASE) if forbidden else None

    def apply(self, sentence: str) -> Optional[str]:
        if not self._trigger.search(sentence):
            return sentence

        def cut(m: re.Match) -> str:
            if self._forbidden is None or self._forbidden.search(m.group(0)):
                return ""
            return m.group(0)
        return _INTERPRETATION.sub(cut, sentence)


class DropRule(GuardRule):
    """Drop a sentence that makes a claim the data contradicts (rule d)."""

    def __init__(self, name: str, pattern: str):
        self.name = name
        self._pattern = re.compile(pattern, re.IGNORECASE)

    def apply(self, sentence: str) -> Optional[str]:
        return None if self._pattern.search(sentence) else sentence


def _tidy(sentence: str, original: str) -> str:
    s = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", sentence)).strip().rstrip(",;:")
    end = original.rstrip()[-1:] if original.rstrip()[-1:] in ".!?" else ""
    if end and not s.endswith((".", "!", "?")):
        s += end
    return s


class ReportGuard:
    """Applies the rules to every string in a report (except raw_response)."""

    # "text" holds transcript quotes (key_facts), which are never rewritten
    SKIP_KEYS = frozenset({"raw_response", "text", "timestamp", "time_description", "speaker", "assignee",
                           "role", "type", "status", "priority", "modalities", "signals_involved"})

    def __init__(self, rules: list[GuardRule]):
        self._rules = rules
        self.edits: Counter = Counter()

    def clean(self, report: dict) -> dict:
        return {k: (v if k in self.SKIP_KEYS else self._walk(v)) for k, v in report.items()}

    def _walk(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._clean_text(value)
        if isinstance(value, list):
            return [self._walk(v) for v in value]
        if isinstance(value, dict):
            return {k: (v if k in self.SKIP_KEYS else self._walk(v)) for k, v in value.items()}
        return value

    def _clean_text(self, text: str) -> str:
        out: list[str] = []
        for original in _SENTENCE_SPLIT.split(text):
            sentence: Optional[str] = original
            for rule in self._rules:
                before = sentence
                sentence = rule.apply(sentence)
                if sentence != before:
                    self.edits[rule.name] += 1
                if sentence is None:
                    break
            if sentence is not None:
                sentence = _tidy(sentence, original) if sentence != original else sentence
                if sentence:
                    out.append(sentence)
        return " ".join(out)


def build_report_guard(meeting_type_labels: tuple[str, str], arousal_similar: bool) -> ReportGuard:
    """
    meeting_type_labels: (buying-phrase label, objection label) for the meeting type.
    arousal_similar: True when the code found every speaker's vocal arousal similar.
    """
    buy_label, _ = meeting_type_labels
    rules: list[GuardRule] = [
        # (g) vocal arousal is not stress on its own; (h) a mismatch is not suppression
        TermRule("g_stress", r"\bstress\b", "vocal arousal"),
        TermRule("h_suppression", r"\bemotional\s+suppression\b", "voice/face mismatch"),
    ]
    if buy_label.lower() != "buying signals":
        rules.append(TermRule("j_buying_signals", r"\bbuying[\s-]signals?\b", buy_label))
    if arousal_similar:
        rules.append(DropRule(
            "d_arousal_comparison",
            r"\b(?:higher|lower|greater|more|less)\b[^.!?]{0,15}"
            r"\b(?:vocal\s+)?(?:arousal|stress(?:\s+levels?)?|tension)\b"
            r"|\bmore\s+(?:stressed|tense|aroused)\b|\bless\s+(?:stressed|tense)\b",
        ))
    rules += [
        # (b) an unclear face carries no reading
        InterpretationRule("b_unclear_face", r"\b(?:facial\s+expressions?|face|expressions?)\b[^.!?]*\bunclear\b"),
        # (i) self-touch / fidgeting / looking away are reported as behaviour only
        InterpretationRule(
            "i_self_touch",
            r"self[\s-]?touch\w*|touch(?:ed|es|ing)?\s+(?:their|his|her)\s+(?:face|neck|hair)|"
            r"fidget\w*|look(?:ed|ing|s)?\s+away|gaze\s+aversion|avert\w*\s+(?:their\s+)?gaze",
        ),
        # (h) a mismatch is a mismatch, not a hidden state
        InterpretationRule(
            "h_mismatch",
            r"incongruen\w*|mismatch\w*|did\s+not\s+align|not\s+(?:fully\s+)?aligned|discrepan\w*",
            forbidden=r"mask\w*|hid(?:e|den|ing)|conceal\w*|suppress\w*|decept\w*|underlying|"
                      r"true\s+feelings?|unspoken|uncertain\w*|doubt\w*",
        ),
    ]
    return ReportGuard(rules)
