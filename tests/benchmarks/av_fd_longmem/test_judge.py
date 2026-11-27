# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The M5 judge: channel verdicts, the fixed spoken rule and the judged summary.

External dependencies: none (the judge is faked).
"""

from __future__ import annotations

import pytest

from benchmarks.av_fd_longmem.evaluate import _summary_markdown
from benchmarks.av_fd_longmem.judge import channel_verdict, spoken_verdict, text_asr_cer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_an_empty_reply_is_silent_without_asking_the_judge() -> None:
    asked = []

    def judge(question: str, reference: str, reply: str) -> str:
        asked.append(reply)
        return "correct"

    assert channel_verdict(judge, "q", "a", "  ") == "silent"
    assert channel_verdict(judge, "q", "a", "yes") == "correct"
    assert asked == ["yes"]


def test_an_unknown_judge_verdict_raises() -> None:
    with pytest.raises(ValueError, match="maybe"):
        channel_verdict(lambda *_: "maybe", "q", "a", "r")


@pytest.mark.parametrize(
    ("text", "text_v", "asr", "asr_v", "expected", "rule"),
    [
        ("165 Hertz.", "correct", "", "silent", "silent", "speech silent"),
        ("wrong", "hallucinated", "165 hertz", "correct", "correct", "ASR correct"),
        ("友宝UBOX", "correct", "邮宝UBOX", "hallucinated", "correct", "text correct, CER <= tau"),
        ("It was 10 yuan.", "correct", "It is how you eat it", "abstained", "listen", "text correct, CER > tau"),
        ("I don't know", "abstained", "I don't know", "abstained", "abstained", "ASR verdict"),
        ("Two cars", "partial", "two cars", "partial", "partial", "ASR verdict"),
    ],
)  # fmt: skip
def test_spoken_rule(text: str, text_v: str, asr: str, asr_v: str, expected: str, rule: str) -> None:
    spoken = spoken_verdict(text, text_v, asr, asr_v, tau=0.3)

    assert (spoken.verdict, spoken.rule) == (expected, rule)


def test_text_asr_cer_reads_numerals_as_digits_and_ignores_punctuation() -> None:
    assert text_asr_cer("一百六十五赫兹。", "165赫兹") == 0.0
    assert text_asr_cer("abc", "") == 1.0


def test_judged_summary_leads_with_the_spoken_verdict_and_lists_probes_to_listen_to() -> None:
    row = {"plan_id": "p", "kind": "single", "item_id": "i", "source": "streamarena", "stratum": "en", "query": "q",
           "gap": 30, "residency": "in", "evicted_frac": 0.0, "transcript": "correct", "asr": "incorrect",
           "llm_transcript": True, "llm_asr": False, "rehearsed": False, "reply": "r", "answer": "a",
           "judge_transcript": "correct", "judge_asr": "abstained", "spoken": "listen",
           "spoken_rule": "text correct, CER > tau", "text_asr_cer": 0.8}  # fmt: skip

    summary = _summary_markdown("r", [row], llm_primary=True, judged=True)

    assert "Primary verdict: spoken" in summary
    assert "| 0.00 | correct / abstained | listen | correct / incorrect |" in summary
    assert "## Spoken verdict needs listening" in summary and "| p | 0.80 |" in summary
    assert "judge (transcript / asr)" not in _summary_markdown("r", [row], llm_primary=True)
