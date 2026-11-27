# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The M5 judge: an LLM verdict per answer channel, and the spoken verdict by a fixed rule.

Each channel (the model's text, the ASR of its audio) gets one ``annotate.judge_answer``
verdict: correct, partial, abstained or hallucinated. An empty reply is ``silent`` without a
call. The spoken verdict, which decides validity and the primary retention curve, follows
a fixed rule rather than a second judgement (decision 2026-11-27):

1. silent speech is ``silent``;
2. a correct ASR verdict is ``correct``;
3. a correct text verdict counts as ``correct`` only if the text-to-ASR CER is at most ``tau``
   (the speech says what the text says, misheard); otherwise the probe needs ``listen``ing;
4. otherwise the ASR verdict stands.

``tau`` is tuned on the dev labels and frozen with the prompt before the test labels are
scored. The LLM is the 4-bit Qwen3-30B at temperature 0, one call per reply (N=1).

Design: README "Decisions for M4 onwards" §6 and §7.
External dependencies: an LLM behind ``llm.CachedChat``; jiwer (via ``sources.omniinteract``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from benchmarks.av_fd_longmem.annotate import JUDGE_VERDICTS
from benchmarks.av_fd_longmem.score import chinese_numerals_to_digits
from benchmarks.av_fd_longmem.sources.omniinteract import question_cer

#: (question, reference answer, reply) -> one of ``JUDGE_VERDICTS``.
ChannelJudge = Callable[[str, str, str], str]


@dataclass(frozen=True)
class SpokenVerdict:
    verdict: str  # one of JUDGE_VERDICTS, "silent" or "listen"
    rule: str  # which step of the rule decided it
    text_asr_cer: float | None


def channel_verdict(judge: ChannelJudge, question: str, reference: str, reply: str) -> str:
    """``silent`` for an empty reply, else the judge's verdict."""
    if not reply.strip():
        return "silent"
    verdict = judge(question, reference, reply)
    if verdict not in JUDGE_VERDICTS:
        raise ValueError(f"judge returned {verdict!r}")
    return verdict


def text_asr_cer(text: str, asr: str) -> float:
    """CER of the ASR against the model's text, numerals as digits, ignoring spaces and punctuation."""
    return question_cer(chinese_numerals_to_digits(text), chinese_numerals_to_digits(asr))


def spoken_verdict(text: str, text_verdict: str, asr: str, asr_verdict: str, *, tau: float) -> SpokenVerdict:
    """The spoken verdict from both channel verdicts, by the module's fixed rule."""
    if asr_verdict == "silent":
        return SpokenVerdict("silent", "speech silent", None)
    if asr_verdict == "correct":
        return SpokenVerdict("correct", "ASR correct", None)
    if text_verdict == "correct":
        cer = text_asr_cer(text, asr)
        if cer <= tau:
            return SpokenVerdict("correct", "text correct, CER <= tau", cer)
        return SpokenVerdict("listen", "text correct, CER > tau", cer)
    return SpokenVerdict(asr_verdict, "ASR verdict", None)
