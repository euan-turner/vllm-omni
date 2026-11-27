# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fine on-screen text as a reported stratum: the hand-labelling sheet, its labels and the G=0 breakdown.

An item is fine text when its answer must be read from small or dense on-screen text
(spreadsheet cells, document or code text, software UI, slide body text, small print)
and is not spoken in the evidence. Large signs, shop price tags, brand names on packaging,
titles and captions are not. The property is specific to the 640 px stream render
(``materialise.ENCODE_SETTINGS``): a higher-resolution render may re-admit these items.

M4 excludes nothing: its items are labelled by hand, blind to their results, and the
score summary reports G=0 accuracy for fine-text vs other items per stratum. From M5 the
LLM tag (``annotate.fine_text``) skips flagged candidates at pick time; the M4 labels
calibrate that tag (decision 2026-11-27).

Design: README "Decisions for M4 onwards" §5.
External dependencies: none (translations come from the caller).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

from benchmarks.av_fd_longmem.schema import Item, read_jsonl

#: The sheet's columns, in order. ``fine_text`` and ``note`` are left blank for the labeller.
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
    "fine_text",
    "note",
]

_YES = {"y", "yes", "true", "1"}
_NO = {"n", "no", "false", "0"}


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
                    "fine_text": "",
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


def read_labels(path: Path) -> dict[str, bool]:
    """Item id -> fine text, from a filled sheet. Blank labels are left out; any other value raises."""
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            value = row["fine_text"].strip().lower()
            if not value:
                continue
            if value not in _YES | _NO:
                raise ValueError(f"{path}: {row['item_id']}: fine_text {row['fine_text']!r} is not yes/no")
            labels[row["item_id"]] = value in _YES
    return labels


def g0_breakdown(rows: list[dict[str, object]], labels: dict[str, bool]) -> list[dict[str, object]]:
    """Per stratum, G=0 controls correct out of total for fine-text, other and unlabelled items.

    A control counts as correct on the LLM verdict on the transcript, or on the key-token verdict
    when no LLM verdict was run.
    """
    table: dict[str, dict[str, list[int]]] = {}
    for row in rows:
        if row.get("kind") != "control_g0":
            continue
        group = "unlabelled" if row["item_id"] not in labels else "fine_text" if labels[row["item_id"]] else "other"
        llm = row["llm_transcript"]
        correct = llm if llm is not None else row["transcript"] == "correct"
        stratum = f"{row['source']} {row['stratum']}"
        counts = table.setdefault(stratum, {g: [0, 0] for g in ("fine_text", "other", "unlabelled")})
        counts[group][0] += bool(correct)
        counts[group][1] += 1
    return [{"stratum": stratum, **counts} for stratum, counts in sorted(table.items())]
