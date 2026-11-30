# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The M5 judge: the text verdict and its one-way number check.

External dependencies: none (the judge is faked).
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from benchmarks.av_fd_longmem.judge import numbers, numbers_consistent, text_verdict

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_an_empty_reply_is_silent_without_asking_the_judge() -> None:
    asked = []

    def judge(question: str, reference: str, reply: str) -> str:
        asked.append(reply)
        return "correct"

    assert text_verdict(judge, "q", "a", "  ").verdict == "silent"
    assert text_verdict(judge, "q", "a", "yes").verdict == "correct"
    assert asked == ["yes"]


def test_an_unknown_judge_verdict_raises() -> None:
    with pytest.raises(ValueError, match="maybe"):
        text_verdict(lambda *_: "maybe", "q", "a", "r")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("四只", {4}),
        ("95 0毫升", {950}),
        ("1 93 8年夏天", {1938}),
        ("199.00元", {199}),
        ("19块9毛9", {Fraction("19.99")}),
        ("三分之一", {Fraction(1, 3)}),
        ("1/3的时间", {Fraction(1, 3)}),
        ("百分之八十五", {85}),
        ("Over 85%", {85}),
        ("Thirty yuan", {30}),
        ("twenty-five points", {25}),
        ("someone stone", set()),
    ],
)  # fmt: skip
def test_numbers_reads_digits_numerals_fractions_and_words(text: str, expected: set[Fraction]) -> None:
    assert numbers(text) == expected


@pytest.mark.parametrize(
    ("reference", "reply", "expected"),
    [
        ("199.00元", "之前看到的那口锅是199元。", True),
        ("199.00元", "价格是19块9毛9。", False),
        ("950ml", "净含量是1升，也就是1000毫升。", False),
        ("950ml", "净含量是95 0毫升。", True),
        ("1/3的时间", "他一生有三分之一的时间都在统计力学中。", True),
        ("Over 85%", "85 percent.", True),
        ("4号车13号门", "在4号车，13号门旁边，一共两个人", True),
        ("四只", "There were four of them.", True),
        ("30 yuan", "It was free.", None),  # no number in the reply: the LLM decides
        ("台式电脑", "是2台电脑", None),  # no number in the reference
        ("二十（20 points）", "20 points in total.", True),  # any alternative may satisfy it
        ("Used the phone sharing function (touching two phones together)", "the FindX6 Pro's transfer", None),
    ],
)  # fmt: skip
def test_numbers_consistent(reference: str, reply: str, expected: bool | None) -> None:
    assert numbers_consistent(reference, reply) is expected


def test_a_number_mismatch_turns_only_a_correct_verdict_into_review() -> None:
    lenient = text_verdict(lambda *_: "correct", "多少钱？", "199.00元", "19块9毛9。")
    wrong = text_verdict(lambda *_: "hallucinated", "多少钱？", "199.00元", "19块9毛9。")
    no_number = text_verdict(lambda *_: "correct", "多少钱？", "199.00元", "很便宜。")

    assert (lenient.verdict, lenient.llm_verdict, lenient.numbers_consistent) == ("review", "correct", False)
    assert wrong.verdict == "hallucinated"
    assert no_number.verdict == "correct"
