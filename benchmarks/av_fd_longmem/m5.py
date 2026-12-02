# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5 judge calibration: the item-level dev/test split, blind text labelling sheets, and judge runs.

- ``split_items``: the fixed dev/test split of a run's items, stratified by source and stratum,
  with named items forced into dev. Every session of an item lands on the item's side.
- ``write_sheet``: a blind labelling page for one side of the split. Each probe shows the query,
  the reference answer and the model's output text, with English translations; the plan id, kind,
  lag and residency are hidden behind an opaque sheet id. The key from sheet id to plan id is
  written outside the page's folder. Labels are kept in the browser and downloaded as a CSV.
- ``judge_runs``: the M5 judge (``judge.text_verdict``) over every probe of finished runs. It
  reads only ``probes.jsonl``, so it runs on any machine with the repo, the runs' ``probes.jsonl``
  and an LLM server; the per-run ``judge/<label>.jsonl`` and the LLM cache are shipped back.
- ``evaluate_judge`` / ``compare_judges``: a judge's verdicts against the human labels of one side,
  collapsed to correct vs not (``review`` is not correct): Cohen's kappa, the false-positive count on
  out-of-window probes with its one-sided Clopper-Pearson upper bound, the ``review`` rate, and exact
  McNemar between two judges on which probes each gets right.
- ``verdict_counts`` / ``out_of_window_correct``: a frozen judge's verdicts over every probe of
  finished runs, grouped for an accuracy curve, and the out-of-window ``correct`` verdicts that a
  human must confirm before they count as recall.

Design: README "Decisions for M4 onwards" §8.
External dependencies: an LLM behind ``llm.CachedChat`` (``judge_runs``, through the caller's judge).
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from benchmarks.av_fd_longmem.judge import ChannelJudge, text_verdict

#: Items whose M6 sessions were inspected while writing the M6 limitations (2026-11-30): dev only.
FORCED_DEV = ("oi-1q1a-0039-3", "oi-1q1a-0125-5", "oi-1q1a-0053-1", "sa-aIkgxjFVa40-8", "sa-JNJQQ9Cqd9M-15")
LABELS = ("correct", "partial", "abstained", "hallucinated", "silent", "unclear")
#: Human labels left out of the metrics (counted and reported).
EXCLUDED_LABELS = ("unclear",)


def read_probes(dataset_root: Path, run_ids: Sequence[str]) -> list[dict[str, object]]:
    """Every scored probe row of the runs' ``probes.jsonl`` (skipped sessions left out)."""
    rows = []
    for run_id in run_ids:
        path = dataset_root / "runs" / run_id / "probes.jsonl"
        rows += [row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "skipped" not in row]
    return rows


def split_items(
    rows: Sequence[dict[str, object]], *, dev_fraction: float, seed: int, forced_dev: Sequence[str] = FORCED_DEV
) -> dict[str, object]:
    """The items of ``rows`` split into dev and test, per ``source/stratum``.

    Each stratum's dev share is ``round(n * dev_fraction)``, or its forced items if there are more.
    The forced items fill it first; the rest is drawn with a generator seeded per stratum.
    """
    strata: dict[str, set[str]] = {}
    for row in rows:
        strata.setdefault(f"{row['source']}/{row['stratum']}", set()).add(str(row["item_id"]))
    unknown = set(forced_dev) - set().union(*strata.values())
    if unknown:
        raise ValueError(f"forced dev items not in the runs: {sorted(unknown)}")
    dev: list[str] = []
    test: list[str] = []
    counts = {}
    for stratum, items in sorted(strata.items()):
        forced = sorted(items & set(forced_dev))
        rest = sorted(items - set(forced))
        quota = max(len(forced), round(len(items) * dev_fraction))
        drawn = random.Random(f"{seed}:{stratum}").sample(rest, quota - len(forced))
        dev += forced + drawn
        test += [item for item in rest if item not in drawn]
        counts[stratum] = {"dev": quota, "test": len(items) - quota}
    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "forced_dev": sorted(forced_dev),
        "strata": counts,
        "dev": sorted(dev),
        "test": sorted(test),
    }


def sheet_id(seed: int, plan_id: str) -> str:
    return hashlib.sha256(f"{seed}:{plan_id}".encode()).hexdigest()[:10]


def _text(row: dict[str, object], name: str) -> str:
    translations = row.get("translations") or {}
    en = translations.get(name) if isinstance(translations, dict) else None
    shown = html.escape(str(row.get(name, ""))) or "<i>(empty)</i>"
    return shown + (f"<div class=en>{html.escape(str(en))}</div>" if en else "")


_PAGE = """<!doctype html><meta charset=utf-8><title>{title}</title><style>
body{{font:14px system-ui;margin:0 auto;max-width:1000px;padding:0 1em 6em}}
section{{border-top:1px solid #ccc;padding:.6em 0}}
section.correct{{background:#f0fff3}} section.hallucinated{{background:#fff1f0}} section.abstained{{background:#eef2ff}}
section.partial,section.unclear,section.silent{{background:#fff8e0}} h2{{font-size:13px;color:#777;margin:.2em 0}}
th{{text-align:left;vertical-align:top;width:9em;color:#555}} .en{{color:#246;font-style:italic}}
header{{position:sticky;top:0;background:#fff;padding:.5em 0;border-bottom:1px solid #ccc}}
</style>
<header><b>{title}</b> · <span id=count></span> · <button onclick=next()>next unlabelled</button>
<button onclick=dl()>download CSV</button><br><small>Label what the model's text says against the reference.
correct: gives the reference answer · partial: some required parts missing · abstained: no answer, or talks about
something else · hallucinated: commits to a wrong answer. Translations are machine-made; check numbers and names
against the original.</small></header>
{sections}
<script>
const K={storage_key}, L=JSON.parse(localStorage.getItem(K)||"{{}}"), N={total};
const save=()=>{{localStorage.setItem(K,JSON.stringify(L));paint()}};
function paint(){{let n=0;document.querySelectorAll("section").forEach(s=>{{const l=L[s.dataset.id]||{{}};
 s.className=l.v||"";s.querySelector(".note").value=l.note||"";if(l.v)n++}});
 document.getElementById("count").textContent=n+" / "+N+" labelled"}}
document.querySelectorAll("section").forEach(s=>{{const id=s.dataset.id;
 s.querySelectorAll("button").forEach(b=>b.onclick=()=>{{L[id]={{...(L[id]||{{}}),v:b.dataset.v}};save()}});
 s.querySelector(".note").onchange=e=>{{L[id]={{...(L[id]||{{}}),note:e.target.value}};save()}}}});
function next(){{const s=[...document.querySelectorAll("section")].find(s=>!(L[s.dataset.id]||{{}}).v);
 if(s)s.scrollIntoView()}}
function dl(){{const q=v=>'"'+String(v??"").replace(/"/g,'""')+'"';
 const rows=[["sheet_id","human_verdict","note"],...[...document.querySelectorAll("section")].map(s=>{{
  const l=L[s.dataset.id]||{{}};return[s.dataset.id,l.v||"",l.note||""]}})];
 const csv="\\ufeff"+rows.map(r=>r.map(q).join(",")).join("\\n"), a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([csv],{{type:"text/csv"}}));a.download={csv_name};a.click()}}
paint();
</script>
"""


def write_sheet(
    rows: Sequence[dict[str, object]], split: dict[str, object], part: str, out_dir: Path, key_path: Path
) -> int:
    """Write the blind labelling page for ``part`` (``dev`` or ``test``) and its sheet-id key; returns the probe count.

    Probes are ordered by sheet id, which mixes items and lags. Refuses to overwrite an existing key,
    so a sheet that labels refer to is never reshuffled.
    """
    if key_path.exists():
        raise FileExistsError(f"{key_path} exists: labels may refer to it")
    items = set(split[part])  # type: ignore[arg-type]
    seed = int(split["seed"])  # type: ignore[arg-type]
    chosen = sorted((row for row in rows if row["item_id"] in items), key=lambda r: sheet_id(seed, str(r["plan_id"])))
    sections = []
    for row in chosen:
        sid = sheet_id(seed, str(row["plan_id"]))
        buttons = "".join(f"<button data-v={label}>{label}</button>" for label in LABELS)
        sections.append(
            f"<section data-id={sid}><h2>{sid}</h2><table>"
            f"<tr><th>query</th><td>{_text(row, 'query')}</td></tr>"
            f"<tr><th>reference answer</th><td>{_text(row, 'answer')}</td></tr>"
            f"<tr><th>model text</th><td>{_text(row, 'reply')}</td></tr></table>"
            f"<div>{buttons}<button data-v=''>clear</button> <input placeholder=note class=note></div></section>"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"M5 {part} labels (model text)"
    page = _PAGE.format(
        title=title,
        sections="\n".join(sections),
        storage_key=json.dumps(f"m5-{part}-text-labels"),
        total=len(chosen),
        csv_name=json.dumps(f"m5-{part}-labels.csv"),
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key = [{"sheet_id": sheet_id(seed, str(row["plan_id"])), "plan_id": row["plan_id"]} for row in chosen]
    key_path.write_text("".join(json.dumps(entry) + "\n" for entry in key))
    return len(chosen)


def judge_runs(
    dataset_root: Path, run_ids: Sequence[str], judge: ChannelJudge, *, label: str, provenance: dict[str, str]
) -> dict[str, list[dict[str, object]]]:
    """Judge every probe of the runs and write ``runs/<run_id>/judge/<label>.jsonl``; returns the rows per run."""
    written = {}
    for run_id in run_ids:
        out = []
        for row in read_probes(dataset_root, [run_id]):
            verdict = text_verdict(judge, str(row["query"]), str(row["answer"]), str(row["reply"]))
            out.append(
                {
                    "plan_id": row["plan_id"],
                    "item_id": row["item_id"],
                    "kind": row["kind"],
                    "gap": row["gap"],
                    "residency": row["residency"],
                    "verdict": verdict.verdict,
                    "llm_verdict": verdict.llm_verdict,
                    "numbers_consistent": verdict.numbers_consistent,
                    **provenance,
                }
            )
        path = dataset_root / "runs" / run_id / "judge" / f"{label}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        written[run_id] = out
    return written


def read_labels(labels_csv: Path, key_path: Path) -> dict[str, str]:
    """The human verdict per plan id, from a downloaded sheet CSV and its key.

    Raises when the CSV and key list different sheet ids, a probe is unlabelled, or a label is unknown.
    """
    key = {entry["sheet_id"]: entry["plan_id"] for entry in map(json.loads, key_path.read_text().splitlines())}
    with labels_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if {row["sheet_id"] for row in rows} != set(key):
        raise ValueError(f"{labels_csv} and {key_path} list different sheet ids")
    bad = sorted(row["sheet_id"] for row in rows if row["human_verdict"] not in LABELS)
    if bad:
        raise ValueError(f"unlabelled or unknown labels for sheet ids {bad}")
    return {key[row["sheet_id"]]: row["human_verdict"] for row in rows}


def read_judge(dataset_root: Path, run_ids: Sequence[str], label: str) -> dict[str, dict[str, object]]:
    """A judge's ``judge/<label>.jsonl`` rows of the runs, by plan id."""
    rows: dict[str, dict[str, object]] = {}
    for run_id in run_ids:
        path = dataset_root / "runs" / run_id / "judge" / f"{label}.jsonl"
        rows |= {row["plan_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    return rows


def clopper_pearson_upper(failures: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate: the p with P(X <= failures | n, p) = 1 - confidence."""
    if failures >= n:
        return 1.0
    low, high = failures / n, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        cdf = sum(math.comb(n, k) * mid**k * (1 - mid) ** (n - k) for k in range(failures + 1))
        low, high = (mid, high) if cdf > 1 - confidence else (low, mid)
    return high


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Cohen's kappa of two binary raters; NaN when chance agreement is 1 (both raters constant)."""
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first, second = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = first * second + (1 - first) * (1 - second)
    return math.nan if chance == 1 else (observed - chance) / (1 - chance)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _scored(human: dict[str, str], judged: dict[str, dict[str, object]]) -> list[str]:
    missing = sorted(set(human) - set(judged))
    if missing:
        raise ValueError(f"judge has no verdict for {len(missing)} labelled probes, e.g. {missing[:3]}")
    return sorted(plan_id for plan_id, label in human.items() if label not in EXCLUDED_LABELS)


def evaluate_judge(human: dict[str, str], judged: dict[str, dict[str, object]]) -> dict[str, object]:
    """One judge against the human labels (only the labelled probes of ``judged`` are used)."""
    scored = _scored(human, judged)
    pairs = [(human[p] == "correct", judged[p]["verdict"] == "correct") for p in scored]
    out_of_window = [p for p in scored if judged[p]["residency"] == "out"]
    false_positives = [p for p in out_of_window if judged[p]["verdict"] == "correct" and human[p] != "correct"]
    return {
        "probes": len(scored),
        "excluded": len(human) - len(scored),
        "kappa": cohen_kappa(pairs),
        "agreement": sum(h == j for h, j in pairs) / len(pairs),
        "false_positives": sum(j and not h for h, j in pairs),
        "false_negatives": sum(h and not j for h, j in pairs),
        "out_of_window": len(out_of_window),
        "out_of_window_false_positives": sorted(false_positives),
        "out_of_window_fp_upper": clopper_pearson_upper(len(false_positives), len(out_of_window)),
        "review_rate": sum(judged[p]["verdict"] == "review" for p in scored) / len(scored),
        "confusion": dict(sorted(Counter((human[p], str(judged[p]["verdict"])) for p in scored).items())),
    }


def compare_judges(
    human: dict[str, str], first: dict[str, dict[str, object]], second: dict[str, dict[str, object]]
) -> dict[str, object]:
    """Exact McNemar on which labelled probes each judge gets right (collapsed to correct vs not)."""
    scored = _scored(human, first)
    _scored(human, second)

    def right(judged: dict[str, dict[str, object]], plan_id: str) -> bool:
        return (judged[plan_id]["verdict"] == "correct") == (human[plan_id] == "correct")

    only_first = sum(right(first, p) and not right(second, p) for p in scored)
    only_second = sum(right(second, p) and not right(first, p) for p in scored)
    return {"only_first": only_first, "only_second": only_second, "p": mcnemar_exact(only_first, only_second)}


def _verdicts(probes: Sequence[dict[str, object]], judged: dict[str, dict[str, object]]) -> dict[str, str]:
    missing = sorted(str(row["plan_id"]) for row in probes if row["plan_id"] not in judged)
    if missing:
        raise ValueError(f"judge has no verdict for {len(missing)} probes, e.g. {missing[:3]}")
    return {str(row["plan_id"]): str(judged[str(row["plan_id"])]["verdict"]) for row in probes}


def verdict_counts(
    probes: Sequence[dict[str, object]], judged: dict[str, dict[str, object]], keys: Sequence[str]
) -> dict[tuple[object, ...], Counter[str]]:
    """The judge's verdict counts per group of probes, grouped by the probe fields ``keys``, in sorted group order.

    Raises when a probe has no verdict.
    """
    verdicts = _verdicts(probes, judged)
    groups: dict[tuple[object, ...], Counter[str]] = {}
    for row in probes:
        groups.setdefault(tuple(row[k] for k in keys), Counter())[verdicts[str(row["plan_id"])]] += 1
    return dict(sorted(groups.items()))


def out_of_window_correct(probes: Sequence[dict[str, object]], judged: dict[str, dict[str, object]]) -> list[str]:
    """Plan ids of out-of-window probes the judge calls ``correct``: each needs a human check (README §8)."""
    verdicts = _verdicts(probes, judged)
    return sorted(
        str(row["plan_id"])
        for row in probes
        if row["residency"] == "out" and verdicts[str(row["plan_id"])] == "correct"
    )
