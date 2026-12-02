# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The M5 judge: one LLM verdict on the model's output text, with a one-way number check.

The benchmark scores what the model recalled, so the judge reads the model's output text, not
the ASR of its speech (README Decisions §8, superseding the spoken rule of §7):

1. an empty reply is ``silent``, without a call;
2. otherwise the LLM gives one of ``JUDGE_VERDICTS`` (correct, partial, abstained, hallucinated);
3. a ``correct`` verdict becomes ``review`` when the reference states numbers and the reply states
   numbers, but no reference alternative has all of its numbers in the reply. The check never
   produces a verdict class of its own and never touches a verdict other than ``correct``.

``review`` counts as not correct when the judge is measured; its rate is reported.

Design: README "Decisions for M4 onwards" §8.
External dependencies: an LLM behind ``llm.CachedChat`` (through the caller's ``ChannelJudge``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from benchmarks.av_fd_longmem.annotate import JUDGE_VERDICTS
from benchmarks.av_fd_longmem.score import chinese_numerals_to_digits

#: (question, reference answer, reply) -> one of ``JUDGE_VERDICTS``.
ChannelJudge = Callable[[str, str, str], str]

_PARENTHETICAL = re.compile(r"[（(]([^）)]*)[）)]")
#: Streamed text splits numbers at delta boundaries ("95 0毫升", "1 93 8年").
_SPACE_IN_NUMBER = re.compile(r"(?<=\d)[  ]+(?=\d)")
#: X分之Y: 三分之一 -> 3分之1 (a third); 百分之八十五 -> 100分之85 (85%).
_CN_FRACTION = re.compile(r"(\d+)分之(\d+(?:\.\d+)?)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?")
_EN_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen \
seventeen eighteen nineteen".split()
_EN_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True))
_EN_NUMBER = re.compile(
    rf"\b(?:({'|'.join(_EN_TENS)})(?:[- ]({'|'.join(_EN_UNITS[1:10])}))?|({'|'.join(_EN_UNITS)}))\b", re.IGNORECASE
)


def _en_number(match: re.Match[str]) -> str:
    tens, unit, single = match.group(1), match.group(2), match.group(3)
    if single:
        return str(_EN_UNITS.index(single.lower()))
    return str(_EN_TENS[tens.lower()] + (_EN_UNITS.index(unit.lower()) if unit else 0))


def _cn_fraction(match: re.Match[str]) -> str:
    denominator, numerator = match.group(1), match.group(2)
    return numerator if denominator == "100" else f"{numerator}/{denominator}"


def numbers(text: str) -> set[Fraction]:
    """The numeric values ``text`` states, with Chinese and English number words read as digits.

    Percentages are read as their number (``85%`` and ``百分之八十五`` are both 85), fractions as their
    value (``1/3`` and ``三分之一`` are equal), and decimals exactly (``199.00`` equals ``199``).
    """
    text = _EN_NUMBER.sub(_en_number, text)
    text = _SPACE_IN_NUMBER.sub("", chinese_numerals_to_digits(text))
    text = _CN_FRACTION.sub(_cn_fraction, text)
    values = set()
    for token in _NUMBER.findall(text):
        whole, _, denominator = token.partition("/")
        value = Fraction(whole)
        values.add(value / int(denominator) if denominator and int(denominator) else value)
    return values


def numbers_consistent(reference: str, reply: str) -> bool | None:
    """Whether some reference alternative has all its numbers in the reply.

    A reference's alternatives are its main text and each parenthetical. ``None`` (no check) when the
    reply states no number, or when some alternative states none, since that alternative can be met
    without a number. Extra numbers in the reply are ignored (extra true detail is allowed).
    """
    stated = numbers(reply)
    alternatives = [numbers(_PARENTHETICAL.sub("", reference))] + [
        numbers(alias) for alias in _PARENTHETICAL.findall(reference)
    ]
    if not stated or not all(alternatives):
        return None
    return any(values <= stated for values in alternatives)


@dataclass(frozen=True)
class TextVerdict:
    verdict: str  # one of JUDGE_VERDICTS, "silent" or "review"
    llm_verdict: str | None  # None when silent
    numbers_consistent: bool | None


def text_verdict(judge: ChannelJudge, question: str, reference: str, reply: str) -> TextVerdict:
    """The judge's verdict on the model's output text, by the module's rule."""
    if not reply.strip():
        return TextVerdict("silent", None, None)
    llm_verdict = judge(question, reference, reply)
    if llm_verdict not in JUDGE_VERDICTS:
        raise ValueError(f"judge returned {llm_verdict!r}")
    consistent = numbers_consistent(reference, reply)
    verdict = "review" if llm_verdict == "correct" and consistent is False else llm_verdict
    return TextVerdict(verdict, llm_verdict, consistent)
