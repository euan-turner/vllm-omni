# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5 calibration: the item-level split, the blind labelling sheet, judge runs and judge metrics.

External dependencies: none (the judge is faked).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from benchmarks.av_fd_longmem.m5 import (
    clopper_pearson_upper,
    cohen_kappa,
    compare_judges,
    evaluate_judge,
    judge_runs,
    mcnemar_exact,
    out_of_window_correct,
    read_labels,
    read_probes,
    sheet_id,
    split_items,
    verdict_counts,
    write_sheet,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

GAPS = (0, 60, 120, 300, 900)


def _rows(items: dict[str, str]) -> list[dict[str, object]]:
    """One probe per item and lag; ``items`` maps item id to ``source/stratum``."""
    rows = []
    for item_id, stratum in items.items():
        source, lang = stratum.split("/")
        for gap in GAPS:
            rows.append(
                {"plan_id": f"m4-{item_id}-basic-g{gap}", "kind": "single", "item_id": item_id, "source": source,
                 "stratum": lang, "query": "之前看到的锅多少钱？", "gap": gap, "residency": "in" if gap < 120 else "out",
                 "reply": "199元" if gap < 120 else "19块9毛9", "answer": "199.00元",
                 "translations": {"query": "How much was the pot?"}}
            )  # fmt: skip
    return rows


ITEMS = {**{f"oi-{i}": "omniinteract/zh" for i in range(10)}, **{f"sa-{i}": "streamarena/en" for i in range(4)}}


def test_split_is_by_item_stratified_reproducible_and_honours_forced_dev() -> None:
    rows = _rows(ITEMS)

    split = split_items(rows, dev_fraction=0.4, seed=0, forced_dev=["oi-7", "oi-8", "oi-9", "oi-6", "oi-5"])

    assert set(split["dev"]) | set(split["test"]) == set(ITEMS) and not set(split["dev"]) & set(split["test"])
    assert {"oi-5", "oi-6", "oi-7", "oi-8", "oi-9"} <= set(split["dev"])
    assert split["strata"] == {"omniinteract/zh": {"dev": 5, "test": 5}, "streamarena/en": {"dev": 2, "test": 2}}
    assert split == split_items(rows, dev_fraction=0.4, seed=0, forced_dev=["oi-7", "oi-8", "oi-9", "oi-6", "oi-5"])


def test_split_rejects_a_forced_item_that_is_not_in_the_runs() -> None:
    with pytest.raises(ValueError, match="oi-99"):
        split_items(_rows(ITEMS), dev_fraction=0.4, seed=0, forced_dev=["oi-99"])


def test_sheet_hides_plan_ids_and_lags_and_writes_its_key_outside(tmp_path: Path) -> None:
    rows = _rows(ITEMS)
    split = split_items(rows, dev_fraction=0.4, seed=0, forced_dev=[])
    out, key = tmp_path / "sheet", tmp_path / "keys" / "dev.jsonl"

    count = write_sheet(rows, split, "dev", out, key)

    page = (out / "index.html").read_text(encoding="utf-8")
    assert count == len(split["dev"]) * len(GAPS)
    assert "basic-g" not in page and "m4-" not in page and "residency" not in page
    assert "How much was the pot?" in page and "19块9毛9" in page
    entries = [json.loads(line) for line in key.read_text().splitlines()]
    assert [e["sheet_id"] for e in entries] == sorted(e["sheet_id"] for e in entries)
    assert all(e["sheet_id"] == sheet_id(0, e["plan_id"]) and e["sheet_id"] in page for e in entries)
    with pytest.raises(FileExistsError):
        write_sheet(rows, split, "dev", out, key)


def test_judge_runs_reads_probes_and_writes_verdicts_with_provenance(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    rows = _rows({"oi-0": "omniinteract/zh"}) + [{"plan_id": "broken", "skipped": "failed"}]
    (run_dir / "probes.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    written = judge_runs(tmp_path, ["r1"], lambda *_: "correct", label="fake", provenance={"judge_model": "fake"})

    on_disk = [json.loads(line) for line in (run_dir / "judge" / "fake.jsonl").read_text().splitlines()]
    assert on_disk == written["r1"] and len(on_disk) == len(GAPS)
    assert [row["verdict"] for row in on_disk] == ["correct", "correct", "review", "review", "review"]
    assert all(row["judge_model"] == "fake" for row in on_disk)
    assert len(read_probes(tmp_path, ["r1"])) == len(GAPS)


def test_clopper_pearson_upper_matches_the_bounds_in_the_readme() -> None:
    assert clopper_pearson_upper(0, 90) == pytest.approx(1 - 0.05 ** (1 / 90), abs=1e-6)  # 3.3%
    assert clopper_pearson_upper(1, 90) == pytest.approx(0.0518, abs=5e-4)
    assert clopper_pearson_upper(3, 3) == 1.0


def test_cohen_kappa_and_exact_mcnemar() -> None:
    assert cohen_kappa([(True, True), (False, False)] * 5) == 1.0
    assert cohen_kappa([(True, True), (True, False), (False, True), (False, False)]) == 0.0
    assert math.isnan(cohen_kappa([(True, True)] * 3))
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_exact(5, 5) == 1.0


def _judged(verdicts: dict[str, tuple[str, str]]) -> dict[str, dict[str, object]]:
    return {plan_id: {"plan_id": plan_id, "residency": r, "verdict": v} for plan_id, (r, v) in verdicts.items()}


HUMAN = {"a": "correct", "b": "hallucinated", "c": "partial", "d": "correct", "e": "unclear", "f": "abstained"}


def test_evaluate_judge_collapses_review_to_not_correct_and_counts_out_of_window_false_positives() -> None:
    judged = _judged({"a": ("in", "correct"), "b": ("out", "correct"), "c": ("out", "hallucinated"),
                      "d": ("out", "review"), "e": ("out", "correct"), "f": ("in", "correct")})  # fmt: skip

    result = evaluate_judge(HUMAN, judged)

    assert (result["probes"], result["excluded"]) == (5, 1)
    assert (result["false_positives"], result["false_negatives"]) == (2, 1)
    assert result["out_of_window"] == 3 and result["out_of_window_false_positives"] == ["b"]
    assert result["review_rate"] == pytest.approx(1 / 5)
    assert result["confusion"][("correct", "review")] == 1


def test_evaluate_judge_requires_a_verdict_for_every_labelled_probe() -> None:
    with pytest.raises(ValueError, match="no verdict for 1"):
        evaluate_judge({"a": "correct", "z": "correct"}, _judged({"a": ("in", "correct")}))


def test_compare_judges_counts_probes_only_one_judge_gets_right() -> None:
    strict = _judged({p: ("out", "correct" if HUMAN[p] == "correct" else "abstained") for p in HUMAN})
    lenient = _judged({p: ("out", "correct") for p in HUMAN})

    assert compare_judges(HUMAN, strict, lenient) == {"only_first": 3, "only_second": 0, "p": 0.25}


def test_read_labels_maps_sheet_ids_to_plans_and_rejects_gaps(tmp_path: Path) -> None:
    key = tmp_path / "key.jsonl"
    key.write_text('{"sheet_id": "s1", "plan_id": "p1"}\n{"sheet_id": "s2", "plan_id": "p2"}\n')
    labels = tmp_path / "labels.csv"
    labels.write_text(
        '\ufeff"sheet_id","human_verdict","note"\n"s1","correct",""\n"s2","partial","x"', encoding="utf-8"
    )

    assert read_labels(labels, key) == {"p1": "correct", "p2": "partial"}

    labels.write_text("sheet_id,human_verdict,note\ns1,correct,\ns2,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="s2"):
        read_labels(labels, key)
    labels.write_text("sheet_id,human_verdict,note\ns1,correct,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different sheet ids"):
        read_labels(labels, key)


def test_verdict_counts_groups_by_probe_fields_and_flags_out_of_window_correct() -> None:
    rows = _rows({"oi-0": "omniinteract/zh", "sa-0": "streamarena/en"})
    judged = {str(row["plan_id"]): {"verdict": "correct" if row["gap"] in (0, 300) else "hallucinated"} for row in rows}

    by_lag = verdict_counts(rows, judged, ("source", "gap", "residency"))
    by_residency = verdict_counts(rows, judged, ("source", "residency"))

    assert list(by_lag)[:2] == [("omniinteract", 0, "in"), ("omniinteract", 60, "in")]
    assert by_lag[("streamarena", 300, "out")] == {"correct": 1}
    assert by_residency[("omniinteract", "out")] == {"hallucinated": 2, "correct": 1}
    assert out_of_window_correct(rows, judged) == ["m4-oi-0-basic-g300", "m4-sa-0-basic-g300"]


def test_verdict_counts_requires_a_verdict_for_every_probe() -> None:
    rows = _rows({"oi-0": "omniinteract/zh"})
    judged = {str(row["plan_id"]): {"verdict": "correct"} for row in rows[1:]}

    with pytest.raises(ValueError, match="no verdict for 1 probes"):
        verdict_counts(rows, judged, ("gap",))
    with pytest.raises(ValueError, match="no verdict for 1 probes"):
        out_of_window_correct(rows, judged)
