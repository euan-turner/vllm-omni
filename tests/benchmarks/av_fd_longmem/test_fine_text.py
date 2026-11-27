# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Item categories: the labelling sheet without results, reading its labels and the G=0 breakdown.

External dependencies: none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.av_fd_longmem.evaluate import _summary_markdown
from benchmarks.av_fd_longmem.fine_text import SHEET_FIELDS, g0_breakdown, read_categories, sheet_rows, write_sheet
from benchmarks.av_fd_longmem.schema import ClipRef, Item, ItemClips, QueryClip, write_jsonl

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _item(item_id: str, source: str, query: str, answer: str) -> Item:
    return Item(
        item_id=item_id,
        source=source,
        lang="zh",
        clips=ItemClips(
            evidence=[ClipRef(path=f"{source}/clips/evidence/{item_id}__e0.mp4", chunks=15)],
            query=QueryClip(path="q.mp4", chunks=35, query_onset_chunk=0, query_end_ms=4200, answer_chunks=30),
        ),
        query_text=query,
        query_text_original=query,
        answer=answer,
        modality_declared="visual",
        provenance={"stratum": "zh"},
    )


def _write_set(root: Path, source: str, items: list[Item], transcripts: dict[str, str]) -> None:
    set_root = root / source / "sets" / "m4"
    write_jsonl(set_root / "items.jsonl", items)
    rows = [{"item_id": k, "grounding": {"audio_transcript": v}} for k, v in transcripts.items()]
    (set_root / "candidates.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def test_sheet_lists_both_sources_sorted_with_chinese_translated_and_no_results(tmp_path: Path) -> None:
    _write_set(tmp_path, "streamarena", [_item("sa-b", "streamarena", "How many stars?", "1.3k")], {"sa-b": ""})
    _write_set(tmp_path, "omniinteract", [_item("oi-a", "omniinteract", "多少钱", "6.95元")], {"oi-a": "六块九五"})
    translated: list[str] = []

    def translate(text: str) -> str:
        translated.append(text)
        return f"EN({text})"

    rows = sheet_rows(tmp_path, "m4", translate)

    assert [r["item_id"] for r in rows] == ["oi-a", "sa-b"]
    assert list(rows[0]) == SHEET_FIELDS
    assert rows[0]["query_en"] == "EN(多少钱)" and rows[0]["evidence_transcript_en"] == "EN(六块九五)"
    assert rows[1]["query_en"] == rows[1]["answer_en"] == ""
    assert sorted(translated) == sorted(["多少钱", "6.95元", "六块九五"])
    assert rows[0]["evidence_clip"] == str(tmp_path / "omniinteract/clips/evidence/oi-a__e0.mp4")
    assert rows[0]["category"] == ""


def test_sheet_round_trips_labels_and_refuses_to_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    rows = [dict.fromkeys(SHEET_FIELDS, "") | {"item_id": i, "category": v} for i, v in
            [("a", "fine_text"), ("b", " small_detail "), ("c", ""), ("d", "invalid_question"), ("e", "none")]]  # fmt: skip
    write_sheet(path, rows)

    assert read_categories(path) == {"a": "fine_text", "b": "small_detail", "d": "invalid_question", "e": "none"}
    with pytest.raises(FileExistsError):
        write_sheet(path, rows)


def test_read_categories_rejects_an_unknown_category(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    write_sheet(path, [dict.fromkeys(SHEET_FIELDS, "") | {"item_id": "a", "category": "yes"}])

    with pytest.raises(ValueError, match="a: category 'yes'"):
        read_categories(path)


def _row(item_id: str, kind: str, llm: bool | None, key: str = "incorrect", stratum: str = "en") -> dict:
    return {"plan_id": f"{item_id}-{kind}", "kind": kind, "item_id": item_id, "source": "streamarena",
            "stratum": stratum, "query": "q", "gap": 0, "residency": "in", "evicted_frac": 0.0,
            "transcript": key, "asr": key, "llm_transcript": llm, "llm_asr": llm, "rehearsed": False,
            "reply": "r", "answer": "a"}  # fmt: skip


def test_g0_breakdown_counts_only_g0_controls_per_stratum_and_category() -> None:
    rows = [
        _row("a", "control_g0", True),
        _row("a", "control_blind", True),
        _row("b", "control_g0", False),
        _row("c", "control_g0", None, key="correct"),
        _row("d", "control_g0", True, stratum="zh"),
    ]

    empty = {
        "fine_text": [0, 0],
        "small_detail": [0, 0],
        "invalid_question": [0, 0],
        "none": [0, 0],
        "unlabelled": [0, 0],
    }
    assert g0_breakdown(rows, {"a": "fine_text", "b": "fine_text", "c": "none"}) == {
        "streamarena en": empty | {"fine_text": [1, 2], "none": [1, 1]},
        "streamarena zh": empty | {"unlabelled": [1, 1]},
    }


def test_summary_adds_the_category_breakdown_only_with_labels() -> None:
    rows = [_row("a", "control_g0", True), _row("b", "control_g0", False)]

    with_labels = _summary_markdown("r", rows, llm_primary=True, item_categories={"a": "small_detail"})
    assert "| stratum | fine text | small detail | invalid question | none | unlabelled |" in with_labels
    assert "| streamarena en | - | 1 / 1 | - | - | 0 / 1 |" in with_labels
    assert "item category" not in _summary_markdown("r", rows, llm_primary=True)
