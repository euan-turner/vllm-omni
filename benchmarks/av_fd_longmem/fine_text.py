# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hand item categories as a reported stratum: the labelling sheet, its labels and the G=0 breakdown.

Each item gets one category (``CATEGORIES``):

- ``fine_text``: the answer must be read from small or dense on-screen text (spreadsheet
  cells, document or code text, software UI, slide body text, small print, distant signs)
  and is not spoken in the evidence.
- ``small_detail``: the answer is shown, but too small or brief to make out, and is not
  text of that kind (flags in a thumbnail, a count of small objects, an object at the frame edge).
- ``invalid_question``: the question cannot be answered from memory of the evidence
  (outside knowledge, arithmetic, a subjective or degenerate question).
- ``none``: none of these.

The first two are specific to the 640 px stream render (``materialise.ENCODE_SETTINGS``):
a higher-resolution render may re-admit those items. The score summary reports G=0
accuracy per stratum and category and excludes nothing; ``invalid_question`` items are
to be left out of the retention grid. The text-only LLM tag (``annotate.fine_text``) is
recorded on candidates but not used, because it found 4 of the 24 hand-labelled M4
fine-text items (decisions 2026-11-27).

Design: README "Decisions for M4 onwards" §5.
External dependencies: none (translations come from the caller).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

from benchmarks.av_fd_longmem.schema import Item, read_jsonl

CATEGORIES = ("fine_text", "small_detail", "invalid_question", "none")

#: The sheet's columns, in order. ``category`` and ``note`` are left blank for the labeller.
SHEET_FIELDS = [
    "item_id",
    "source",
    "stratum",
    "evidence_clip",
    "query",
    "query_en",
    "answer",
    "answer_en",
    "evidence_transcript",
    "evidence_transcript_en",
    "category",
    "note",
]


def sheet_rows(dataset_root: Path, set_name: str, translate: Callable[[str], str]) -> list[dict[str, str]]:
    """One row per item of ``set_name`` (both sources), sorted by item id, with no run results.

    The evidence transcript is the one grounding heard (``candidates.jsonl``). ``translate`` gives the
    ``*_en`` columns; it is called only for text that contains Chinese, the others are left blank.
    """

    def english(text: str) -> str:
        return translate(text) if has_han(text) else ""

    rows = []
    for items_path in sorted(dataset_root.glob(f"*/sets/{set_name}/items.jsonl")):
        candidates = {
            record["item_id"]: record
            for record in (
                json.loads(line)
                for line in (items_path.parent / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
        for item in read_jsonl(items_path, Item):
            transcript = str(candidates[item.item_id]["grounding"]["audio_transcript"])
            rows.append(
                {
                    "item_id": item.item_id,
                    "source": item.source,
                    "stratum": str(item.provenance["stratum"]),
                    "evidence_clip": str(dataset_root / item.clips.evidence[0].path),
                    "query": item.query_text,
                    "query_en": english(item.query_text),
                    "answer": item.answer,
                    "answer_en": english(item.answer),
                    "evidence_transcript": transcript,
                    "evidence_transcript_en": english(transcript),
                    "category": "",
                    "note": "",
                }
            )
    return sorted(rows, key=lambda row: row["item_id"])


def has_han(text: str) -> bool:
    """Whether ``text`` contains a Chinese character."""
    return any("㐀" <= ch <= "鿿" for ch in text)


def write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    """Write the sheet as UTF-8 CSV (with BOM, so spreadsheet apps read the Chinese); refuse to overwrite."""
    if path.exists():
        raise FileExistsError(f"{path} exists; it may hold labels. Move it away to write a fresh sheet.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_categories(path: Path) -> dict[str, str]:
    """Item id -> category, from a filled sheet's ``item_id`` and ``category`` columns.

    Blank categories are left out; a value outside ``CATEGORIES`` raises.
    """
    categories = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            value = row["category"].strip()
            if not value:
                continue
            if value not in CATEGORIES:
                raise ValueError(f"{path}: {row['item_id']}: category {value!r} is not one of {CATEGORIES}")
            categories[row["item_id"]] = value
    return categories


def g0_breakdown(rows: list[dict[str, object]], categories: dict[str, str]) -> dict[str, dict[str, list[int]]]:
    """Stratum -> group -> G=0 controls ``[correct, total]``, for each category and ``unlabelled``.

    A control counts as correct on the LLM verdict on the transcript, or on the key-token verdict
    when no LLM verdict was run.
    """
    table: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        if row.get("kind") != "control_g0":
            continue
        group = categories.get(str(row["item_id"]), "unlabelled")
        llm = row["llm_transcript"]
        correct = llm if llm is not None else row["transcript"] == "correct"
        stratum = f"{row['source']} {row['stratum']}"
        counts = table.setdefault(stratum, {g: [0, 0] for g in (*CATEGORIES, "unlabelled")})
        counts[group][0] += bool(correct)
        counts[group][1] += 1
    return dict(sorted(table.items()))
