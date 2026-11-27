# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Label and score every session of a run, and write a per-probe summary.

For each session of ``runs/<run_id>``: evidence residency at query onset from
the copied tick trace (``labels.jsonl``), and a key-token verdict on two answer
channels (``verdicts.jsonl``): the model's output text (``wav_transcript.json``)
and ASR of ``output.wav`` over each answer window (Paraformer-zh for zh items,
Whisper-large-v3 for en items). ``summary.md``
lists one row per probe, with the plan kind. Sessions with an epoch change or a
rejected trace are reported and skipped. A session whose plan file changed since it ran
(``plan_sha256`` in ``session.json``) is an error. A plan in ``plans/<set>/`` is scored against
the pilot items and that set's items only, since another set may define the same id
differently.

With an ``llm_match`` callable, each non-silent reply also gets an LLM verdict
(``annotate.answers_match``). From M4 that verdict is the primary one and the
key-token verdict is secondary (decision 2026-11-26): ``summary.md`` lists the
LLM verdict first and every channel where the two disagree, for review by ear.
It is still uncalibrated (one call, no abstained/hallucinated split); the plan's
judge (M5) replaces it before the M6 benchmark runs. Without ``llm_match`` (the
pilot) the key-token verdict is the primary one. Key-token matching is never the
benchmark's final score; from M6 it is only a column that flags judge disagreements.

Each summary row shows the spoken query. With a ``translate`` callable, every
query, reply and answer that contains Chinese also gets an English translation
under it (display only; no verdict reads it). With a ``judge`` (``judge.py``), each
probe also gets the M5 judge's verdict per channel and the spoken verdict, which then
leads the summary; probes the spoken rule cannot settle are listed for listening.
``probes.jsonl`` holds every summary row. With hand ``item_categories``
(``fine_text.read_categories``), the summary adds G=0 accuracy per stratum and
category; nothing is excluded.

External dependencies: funasr and transformers Whisper (ASR channel); zhconv.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from benchmarks.av_fd_longmem.asr import SAMPLE_RATE, BilingualTranscriber, read_audio_f32
from benchmarks.av_fd_longmem.fine_text import CATEGORIES, g0_breakdown, has_han
from benchmarks.av_fd_longmem.judge import ChannelJudge, channel_verdict, spoken_verdict
from benchmarks.av_fd_longmem.residency import TraceRejectedError, load_session_trace, probe_residency
from benchmarks.av_fd_longmem.schema import Item, SessionPlan, read_json, read_jsonl
from benchmarks.av_fd_longmem.score import TimedText, judge_probe, transcript_chunks, verdict_rows


def _plan_path(session: dict[str, object], dataset_root: Path) -> Path:
    """The session's plan file, ``plans/<set>/<plan_id>.json``."""
    recorded = session.get("plan_path")
    if isinstance(recorded, str) and Path(recorded).exists():
        return Path(recorded)
    matches = sorted((dataset_root / "plans").glob(f"*/{session['plan_id']}.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"plan {session['plan_id']} not found under {dataset_root / 'plans'}")
    return matches[0]


def _check_plan_unchanged(session: dict[str, object], plan_path: Path) -> None:
    """Raise if the plan file differs from the one the session ran; sessions from before pinning carry no hash."""
    recorded = session.get("plan_sha256")
    if recorded is not None and hashlib.sha256(plan_path.read_bytes()).hexdigest() != recorded:
        raise ValueError(f"{session['plan_id']}: {plan_path} changed since the session ran")


def _items(dataset_root: Path, set_name: str) -> dict[str, Item]:
    """The items a plan of ``set_name`` can probe: the pilot items and that set's items, across both sources.

    Different sets may reuse an item id with a different definition; within this scope an id defined
    twice is an error.
    """
    items: dict[str, Item] = {}
    for path in sorted([*dataset_root.glob("*/items.jsonl"), *dataset_root.glob(f"*/sets/{set_name}/items.jsonl")]):
        for item in read_jsonl(path, Item):
            if item.item_id in items:
                raise ValueError(f"item {item.item_id} is defined twice (again in {path})")
            items[item.item_id] = item
    return items


#: (item, reply text) -> whether the reply gives the item's answer.
LlmMatch = Callable[[Item, str], bool]

#: Chinese text -> its English translation ("" when the translation failed).
Translate = Callable[[str], str]


def _translations(texts: dict[str, str], translate: Translate | None) -> dict[str, str]:
    """English translations of the texts that contain Chinese characters, keyed like ``texts``."""
    if translate is None:
        return {}
    return {name: translate(text) for name, text in texts.items() if has_han(text)}


def evaluate_run(
    dataset_root: Path,
    run_id: str,
    *,
    asr: BilingualTranscriber,
    llm_match: LlmMatch | None = None,
    translate: Translate | None = None,
    item_categories: dict[str, str] | None = None,
    judge: ChannelJudge | None = None,
    judge_tau: float | None = None,
) -> list[dict[str, object]]:
    if judge is not None and judge_tau is None:
        raise ValueError("the judge needs judge_tau (the text-to-ASR CER bound of the spoken rule)")
    run_dir = dataset_root / "runs" / run_id
    items_by_set: dict[str, dict[str, Item]] = {}
    labels: list[dict[str, object]] = []
    verdicts: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for session_path in sorted(run_dir.glob("sessions/*/session.json")):
        session = json.loads(session_path.read_text(encoding="utf-8"))
        session_dir = session_path.parent
        if not session["success"] or session["epoch_changed"]:
            rows.append(
                {"plan_id": session["plan_id"], "skipped": "failed" if not session["success"] else "epoch_changed"}
            )
            continue
        plan_path = _plan_path(session, dataset_root)
        _check_plan_unchanged(session, plan_path)
        plan = read_json(plan_path, SessionPlan)
        set_name = plan_path.parent.name
        if set_name not in items_by_set:
            items_by_set[set_name] = _items(dataset_root, set_name)
        items = items_by_set[set_name]
        try:
            records = load_session_trace(run_dir / "trace", str(session["session_id"]))
        except TraceRejectedError as exc:
            rows.append({"plan_id": plan.plan_id, "skipped": f"trace rejected: {exc}"})
            continue
        text_chunks = transcript_chunks(json.loads((session_dir / "wav_transcript.json").read_text(encoding="utf-8")))
        output_audio = read_audio_f32(session_dir / "output.wav")
        for probe in plan.probes:
            item = items[probe.item_id]
            residency = probe_residency(probe, records)
            if plan.kind == "control_blind":  # its evidence span plays filler: residency does not apply
                residency = replace(residency, label="n/a")
            window = (probe.query_onset_chunk, probe.answer_window_chunks[1] + 1)
            heard = asr(item.lang, output_audio[window[0] * SAMPLE_RATE : window[1] * SAMPLE_RATE])
            asr_chunks = [TimedText(float(window[0]), float(window[1]), heard)] if heard else []
            by_text = judge_probe(item, probe, text_chunks, channel="transcript")
            by_audio = judge_probe(item, probe, asr_chunks, channel="asr")
            label = {"run_id": run_id, "plan_id": plan.plan_id, "gap_chunks": probe.gap_chunks, **residency.__dict__}
            labels.append(label)
            llm = {
                verdict.channel: (llm_match(item, verdict.reply) if llm_match and verdict.reply.strip() else None)
                for verdict in (by_text, by_audio)
            }
            judged: dict[str, object] = {}
            if judge is not None and judge_tau is not None:
                by_channel = {
                    v.channel: channel_verdict(judge, item.query_text, item.answer, v.reply)
                    for v in (by_text, by_audio)
                }
                spoken = spoken_verdict(
                    by_text.reply, by_channel["transcript"], by_audio.reply, by_channel["asr"], tau=judge_tau
                )
                judged = {
                    "judge_transcript": by_channel["transcript"],
                    "judge_asr": by_channel["asr"],
                    "spoken": spoken.verdict,
                    "spoken_rule": spoken.rule,
                    "text_asr_cer": spoken.text_asr_cer,
                }
            for verdict in verdict_rows([by_text, by_audio]):
                verdicts.append(
                    {
                        "run_id": run_id,
                        "plan_id": plan.plan_id,
                        "plan_kind": plan.kind,
                        "gap_chunks": probe.gap_chunks,
                        **verdict,
                        "llm_match": llm[verdict["channel"]],
                        **({"judge": judged[f"judge_{verdict['channel']}"]} if judged else {}),
                    }
                )
            rows.append(
                {
                    "plan_id": plan.plan_id,
                    "kind": plan.kind,
                    "item_id": item.item_id,
                    "source": item.source,
                    "stratum": item.provenance.get("stratum", "-"),
                    "query": item.query_text,
                    "gap": probe.gap_chunks,
                    "residency": residency.label,
                    "evicted_frac": residency.evicted_token_frac,
                    "transcript": by_text.verdict,
                    "asr": by_audio.verdict,
                    "llm_transcript": llm["transcript"],
                    "llm_asr": llm["asr"],
                    "rehearsed": by_text.rehearsed,
                    "reply": by_text.reply,
                    "asr_reply": by_audio.reply,
                    "answer": item.answer,
                    **judged,
                    "translations": _translations(
                        {"query": item.query_text, "reply": by_text.reply, "answer": item.answer}, translate
                    ),
                }
            )
    (run_dir / "labels.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in labels))
    (run_dir / "verdicts.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in verdicts))
    (run_dir / "probes.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (run_dir / "summary.md").write_text(
        _summary_markdown(
            run_id, rows, llm_primary=llm_match is not None, item_categories=item_categories, judged=judge is not None
        ),
        encoding="utf-8",
    )
    return rows


def _llm(match: object) -> str:
    return "" if match is None else "correct" if match else "incorrect"


def _cell(row: dict[str, object], name: str) -> str:
    """A text column, with its English translation on a second line when the row has one."""
    text = str(row.get(name, "")).replace("|", "/").replace("\n", " ")
    translations = row.get("translations") or {}
    if name not in translations:
        return text
    en = str(translations[name]).replace("|", "/").replace("\n", " ") or "(translation failed)"
    return f"{text}<br>*en: {en}*"


def _texts(row: dict[str, object]) -> str:
    return f"{_cell(row, 'query')} | {_cell(row, 'reply')} | {_cell(row, 'answer')}"


def _disagreements(rows: list[dict[str, object]]) -> list[str]:
    lines = []
    for row in rows:
        for channel in ("transcript", "asr"):
            llm = row.get(f"llm_{channel}")
            if llm is not None and (row[channel] == "correct") != llm:
                lines.append(f"| {row['plan_id']} | {channel} | {_llm(llm)} | {row[channel]} | {_texts(row)} |")
    return lines


def _categories_section(rows: list[dict[str, object]], categories: dict[str, str]) -> list[str]:
    def cell(counts: list[int]) -> str:
        return f"{counts[0]} / {counts[1]}" if counts[1] else "-"

    columns = (*CATEGORIES, "unlabelled")
    return [
        "",
        "## G=0 by item category (hand labels)",
        "",
        "Correct G=0 controls out of total. Nothing is excluded here.",
        "",
        "| stratum | " + " | ".join(c.replace("_", " ") for c in columns) + " |",
        "|---|" + "---|" * len(columns),
        *(
            f"| {stratum} | " + " | ".join(cell(counts[c]) for c in columns) + " |"
            for stratum, counts in g0_breakdown(rows, categories).items()
        ),
    ]


def _summary_markdown(
    run_id: str,
    rows: list[dict[str, object]],
    *,
    llm_primary: bool,
    item_categories: dict[str, str] | None = None,
    judged: bool = False,
) -> str:
    primary = (
        "Primary verdict: spoken, from the M5 judge by the fixed rule (README Decisions §7)."
        if judged
        else "Primary verdict: LLM match (uncalibrated). Key-token verdicts are secondary."
        if llm_primary
        else "Primary verdict: key-token (no LLM match was run)."
    )
    judge_header = "| judge (transcript / asr) | spoken " if judged else ""
    lines = [
        f"# {run_id}",
        "",
        primary,
        "",
        "| plan | kind | item | gap | residency | evicted frac "
        + judge_header
        + "| llm (transcript / asr) | key-token (transcript / asr) | rehearsed | query | reply | answer |",
        "|---|---|---|---|---|---|" + ("---|---|" if judged else "") + "---|---|---|---|---|---|",
    ]
    for row in rows:
        if "skipped" in row:
            lines.append(f"| {row['plan_id']} | skipped: {row['skipped']} |||||||||||" + ("||" if judged else ""))
            continue
        frac = row["evicted_frac"]
        judge_cells = f"{row['judge_transcript']} / {row['judge_asr']} | {row['spoken']} | " if judged else ""
        lines.append(
            f"| {row['plan_id']} | {row['kind']} | {row['item_id']} | {row['gap']} | {row['residency']} | "
            f"{'' if frac is None else f'{frac:.2f}'} | {judge_cells}"
            f"{_llm(row['llm_transcript'])} / {_llm(row['llm_asr'])} | "
            f"{row['transcript']} / {row['asr']} | {row['rehearsed']} | {_texts(row)} |"
        )
    scored = [row for row in rows if "skipped" not in row]
    listen = [row for row in scored if row.get("spoken") == "listen"]
    if listen:
        lines += [
            "",
            "## Spoken verdict needs listening (text correct, CER above tau)",
            "",
            "| plan | CER | query | reply | answer |",
            "|---|---|---|---|---|",
            *(f"| {row['plan_id']} | {row['text_asr_cer']:.2f} | {_texts(row)} |" for row in listen),
        ]
    if item_categories is not None:
        lines += _categories_section(scored, item_categories)
    disagreements = _disagreements(scored)
    if disagreements:
        lines += [
            "",
            "## Scorer disagreements (listen to these)",
            "",
            "| plan | channel | llm | key-token | query | reply | answer |",
            "|---|---|---|---|---|---|---|",
            *disagreements,
        ]
    return "\n".join(lines) + "\n"
