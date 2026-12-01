# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build a named item set (e.g. ``m3``) for one source: annotate candidates, pick items, cut clips, write plans.

Stages, each resumable (LLM/VLM calls are cached, clips are cut deterministically):

1. ``*_candidates``: query rewrite (OmniInteract: LLM; StreamArena: recency words
   replaced by ``sources.streamarena.lag_neutral``), the OmniInteract reference answer
   (``annotate.SHORT_ANSWER``: shortest answer plus aliases), LLM tags, evidence clip, ASR of the
   evidence audio and grounding, one record per candidate in
   ``<source>/sets/<set>/candidates.jsonl`` (excluded candidates keep their reason).
   *Grounded* = the LLM judges the VLM's own answer from the evidence frames (it is not
   shown the answer) a match, or the LLM finds the answer stated in the evidence
   transcript and its quote occurs there (substring CER <= ``QUOTE_MAX_CER``; the LLM
   otherwise invents quotes). Grounding is advisory (decision 2026-11-26): it orders
   picking, and the model's own G=0 control decides validity. The VLM's answer-given
   verdict is recorded but not used: on the M3 StreamArena candidates it said "no" even
   where its own observation stated the answer.
   Each candidate also gets an advisory ``fine_text`` flag (``annotate.fine_text``, given the
   evidence transcript): the answer must be read from small or dense on-screen text and is not
   spoken. It is recorded only: it agreed poorly with the M4 hand labels, so ``pick`` ignores it.
2. ``build_items``: picks ``n`` candidates, grounded first (StreamArena: quotas per stratum
   ``zh``, ``en``, ``zh+en``), speaks their queries (TTS), lays each over a backdrop
   checked for visual leakage (its audio is muted, so only the query is heard) and writes
   ``items.jsonl`` and the set's ``filler.jsonl``. It refuses an item id that the pilot
   or another set already uses, before any clip is cut: clips are shared across sets
   and keyed by item id, so a reused id would overwrite the other set's clips.
3. ``build_plans``: per item, a G=0 control, its blind control and both modality
   ablations (context window, 60 units), and single-probe retention plans
   (basic window, ``<set>-<item>-basic-g<lag>``). ``build_grid_plans`` adds only the
   retention plans to a set whose controls already ran (see its docstring); ``context_plans``
   copies them to the context-window arm (``<set>-<item>-context-g<lag>``). Every
   filler clip an item's plans play is checked for leakage by the VLM (frames) and
   by an ASR keyword scan (speech). A hit adds the clip
   to the item's ``filler_exclude`` and all of that item's plans are rebuilt, so
   filler stays nested across lags. An item still hitting new filler after
   ``MAX_LEAKAGE_ROUNDS`` keeps its plans and is flagged ``leakage_unsettled``: its
   hits come from a question that gives its answer away, which the blind control
   decides (Euan, 2026-11-26).

Filler: OmniInteract uses runs of 1q1a clips that are not the source of any
item in the set (domain unset: the OmniInteract taxonomy is open, plan Q2).
StreamArena uses filler of the item's stratum (video language: ``zh``, ``en``
or ``zh+en``) from videos of a different ``L1``. Backdrops are removed from the filler pool of the whole set.

LLM/VLM replies that break their schema fail closed (``annotate``; decision
2026-11-26): a grounding check counts as failed, a leakage window as leaking, and
a failed rewrite, short answer or StreamArena tag call excludes the candidate
(reason ``reply_error``). Each record lists its failures in ``reply_errors``.

Design: plan §1a, §1b, §2, §3 and §8 M3 (``~/.claude/plans/we-previously-worked-on-wiggly-octopus-…md``).
External dependencies: an LLM and a VLM (``llm.CachedChat``), a Qwen3-TTS server (``tts.py``),
Paraformer-zh and Whisper-large-v3 (transcriber callables), ffmpeg.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.av_fd_longmem import annotate as an
from benchmarks.av_fd_longmem import materialise
from benchmarks.av_fd_longmem.asr import read_audio_f32
from benchmarks.av_fd_longmem.audit import OnsetRow, omniinteract_handcheck_sample
from benchmarks.av_fd_longmem.llm import CachedChat
from benchmarks.av_fd_longmem.pilot import BACKDROP_DIR, BACKDROP_START_S, PILOT_SPEC
from benchmarks.av_fd_longmem.pilot import filler_runs as omniinteract_filler_runs
from benchmarks.av_fd_longmem.planner import PlannedProbe, ablation_variant, blind_variant, plan_chained
from benchmarks.av_fd_longmem.schema import (
    ClipRef,
    FillerClip,
    Item,
    ItemClips,
    QueryClip,
    SessionPlan,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from benchmarks.av_fd_longmem.score import answer_keys, carries_key, normalise
from benchmarks.av_fd_longmem.sources import omniinteract as oi
from benchmarks.av_fd_longmem.sources import streamarena as sa
from benchmarks.av_fd_longmem.tts import synthesise

ANSWER_TAIL_CHUNKS = 30
CONTROL_CONDITION = {"window_mode": "context", "context_max_units": 60, "temperature": 0.0}
RETENTION_CONDITION = {"window_mode": "basic", "temperature": 0.0}
#: Context-window arm (Euan, 2026-11-30): 100 units is about basic's 8000-token high mark, so residency matches the
#: baseline at every grid lag and the arm differs only in keeping the text the model said in evicted units.
CONTEXT_ARM_CONDITION = {
    "window_mode": "context",
    "context_max_units": 100,
    "context_previous_max_tokens": 500,
    "temperature": 0.0,
}
#: First-pass retention grid per source (README Decisions §1; 3600 dropped, Euan 2026-11-27). SA evidence is
#: ~15 chunks, so G=60 would be partly evicted. G=0 is a basic-window plan of its own: the context-60 G=0
#: control decides validity only.
RETENTION_LAGS = {"omniinteract": (0, 60, 120, 300, 900), "streamarena": (0, 30, 120, 300, 900)}
LEAKAGE_WINDOW_FRAMES = 30
#: Highest substring CER at which the LLM's audio quote counts as found in the evidence transcript.
QUOTE_MAX_CER = 0.3
#: Backdrop offsets into each OmniInteract cooking clip (all >= 200 s); later offsets are used once earlier run out.
OMNIINTERACT_BACKDROP_OFFSETS_S = (BACKDROP_START_S, 130)
#: The VLM server's ``--limit-mm-per-prompt`` image count; longer evidence is excluded (Euan, 2026-11-26).
VLM_MAX_FRAMES = 40
OMNIINTERACT_FILLER_POOL_CHUNKS = 4000
MAX_LEAKAGE_ROUNDS = 5

#: (lang, mono f32 16 kHz samples) -> transcript.
Transcribe = Callable[[str, Sequence[float]], str]


@dataclass(frozen=True)
class SetPaths:
    out_root: Path  # av_fd_longmem dataset root
    source: str
    set_name: str

    @property
    def source_root(self) -> Path:
        return self.out_root / self.source

    @property
    def set_root(self) -> Path:
        return self.source_root / "sets" / self.set_name

    @property
    def plans_root(self) -> Path:
        return self.out_root / "plans" / self.set_name

    def cache(self, kind: str) -> Path:
        return self.source_root / "cache" / kind

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.out_root))


@dataclass(frozen=True)
class Models:
    llm: CachedChat
    vlm: CachedChat
    transcribe: Transcribe


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pilot_clips() -> set[str]:
    return {str(entry["clip"]) for entry in json.loads(PILOT_SPEC.read_text(encoding="utf-8"))["items"]}


# --- stage 1: candidates -------------------------------------------------------------------------------------


def transcript_quote_cer(quote: str, transcript: str) -> float | None:
    """CER of the LLM's quote against its best-aligned stretch of the transcript; ``None`` for an empty quote."""
    normalised = normalise(quote)
    return oi.substring_cer(normalised, normalise(transcript)) if normalised else None


def _ground(
    models: Models, lang: str, clip: Path, chunks: int, query: str, answer: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frames = an.clip_frames(clip, chunks)
    read = an.visual_read(models.vlm, frames, query)
    read_match = an.answers_match(models.llm, query, answer, str(read.output["answer"]), fallback=False)
    given = an.ground_visual(models.vlm, frames, query, answer)
    transcript = models.transcribe(lang, read_audio_f32(clip))
    heard = an.ground_audio(models.llm, transcript, query, answer)
    visual = bool(read_match.output["match"])
    quote_cer = transcript_quote_cer(str(heard.output["quote"]), transcript)
    quote_found = quote_cer is not None and quote_cer <= QUOTE_MAX_CER
    audio = bool(heard.output["stated"]) and quote_found
    grounding = {
        "visual_read": read.output,
        "visual_read_match": read_match.output["match"],
        "visual_given": given.output,
        "audio_transcript": transcript,
        "audio": heard.output,
        "audio_quote_cer": quote_cer,
        "audio_quote_in_transcript": quote_found,
        "visual": visual,
        "audio_stated": audio,
        "grounded": visual or audio,
    }
    return grounding, [read.provenance, read_match.provenance, given.provenance, heard.provenance]


def _reply_errors(provenance: Sequence[dict[str, Any]]) -> list[str]:
    """The schema failures among a candidate's LLM and VLM calls; each one failed closed."""
    return [p["reply_error"] for p in provenance if "reply_error" in p]


def _finish(record: dict[str, Any], models: Models, clip: Path, chunks: int, provenance: list) -> dict[str, Any]:
    grounding, ground_prov = _ground(models, record["lang"], clip, chunks, record["query"], record["answer"])
    fine = an.fine_text(models.llm, record["query"], record["answer"], grounding["audio_transcript"])
    record["flags"] = record["flags"] | {"fine_text": fine.output["fine_text"]}
    record |= {"grounding": grounding, "llm_provenance": provenance + ground_prov + [fine.provenance]}
    record["reply_errors"] = _reply_errors(record["llm_provenance"])
    return record


def omniinteract_candidates(
    paths: SetPaths, data_root: Path, models: Models, *, n: int, seed: int = 0
) -> list[dict[str, Any]]:
    """Annotate ``n`` sampled realtime items (W=4, at most one per clip, pilot clips left out)."""
    onsets = [OnsetRow(**row) for row in _read_rows(paths.source_root / "audit" / "1q1a" / "onsets.jsonl")]
    sample = omniinteract_handcheck_sample(onsets, n=n, exclude_clips=_pilot_clips(), seed=seed)
    records = []
    for row in sample:
        item_id = f"oi-1q1a-{row.clip}-{row.qa_index}"
        question = oi.annotated_question(data_root, "1q1a", row.clip, row.qa_index)
        rewrite = an.rewrite_omniinteract(models.llm, question.question_text, question.answer_text)
        short = an.short_answer(models.llm, question.question_text, question.answer_text)
        assert row.onset_s is not None
        span = oi.evidence_window(row.onset_s, lookback_s=oi.EVIDENCE_LOOKBACK_S)
        assert span is not None
        start_s, chunks = span
        clip = materialise.cut_source_clip(
            oi.video_path(data_root, "1q1a", row.clip),
            start_s,
            chunks,
            paths.source_root / "clips" / "evidence" / f"{item_id}__e0.mp4",
        )
        record = {
            "item_id": item_id,
            "source": "omniinteract",
            "lang": "zh",
            "stratum": "zh",
            "domain": None,
            "question_original": question.question_text,
            "answer_original": question.answer_text,
            "query": rewrite.output["query"],
            "answer": an.reference_answer(short.output["answer"], short.output["aliases"]),
            "answer_rewrite": rewrite.output["answer"],
            "modality_declared": rewrite.output["modality"],
            "flags": {"standalone": rewrite.output["standalone"]},
            "evidence": {"path": paths.rel(clip), "chunks": chunks, "source_s": [start_s, start_s + chunks]},
            "source_video": f"1q1a/videos/{row.clip}.mp4",
            "source_clip": row.clip,
            "onset_s": row.onset_s,
        }
        provenance = [rewrite.provenance, short.provenance]
        if rewrite.reply_error or short.reply_error:
            record |= {"status": "excluded", "reason": "reply_error"}
            records.append(record | {"llm_provenance": provenance, "reply_errors": _reply_errors(provenance)})
            continue
        if rewrite.output["standalone"]:
            record |= {"status": "candidate", "reason": None}
        else:
            record |= {"status": "excluded", "reason": "non_standalone"}
        records.append(_finish(record, models, clip, chunks, provenance))
    _write_rows(paths.set_root / "candidates.jsonl", records)
    return records


def _streamarena_reports(paths: SetPaths) -> list[dict[str, Any]]:
    reports = []
    for path in sorted((paths.source_root / "audit").glob("*.json")):
        if path.name not in {"summary.json", "codec.json"}:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
    return reports


def streamarena_exclusions(windows: Sequence[Sequence[int]], tags: an.Annotation) -> list[str]:
    """Why a StreamArena candidate is excluded before grounding: its evidence windows and LLM tags."""
    return [
        name
        for name, hit in (
            ("reply_error", tags.reply_error is not None),
            ("multi_window", len(windows) != 1),
            ("evidence_too_long", windows[0][1] - windows[0][0] > VLM_MAX_FRAMES),
            ("relative_time", tags.output["relative_time"]),
            ("non_standalone", tags.output["non_standalone"]),
            ("present_referent", tags.output["present_referent"]),
        )
        if hit
    ]


def streamarena_candidates(paths: SetPaths, models: Models) -> list[dict[str, Any]]:
    """Annotate every rule survivor of the fetched videos (``audit/<video_id>.json`` reports)."""
    rows = {(r.video_id, r.qid): r for r in sa.recall_rows(paths.source_root / "annotations")}
    records = []
    for report in _streamarena_reports(paths):
        for entry in report["items"]:
            qid = int(entry["item_id"].rsplit("-", 1)[1])
            row = rows[(report["video_id"], qid)]
            tags = an.annotate_streamarena(models.llm, row.question, entry["answer"], row.evidence_hint)
            reasons = streamarena_exclusions(entry["windows"], tags)
            lo, hi = entry["windows"][0]
            record = {
                "item_id": entry["item_id"],
                "source": "streamarena",
                "lang": row.item_lang,
                "stratum": row.stratum,
                "domain": row.domain,
                "question_original": row.question,
                "answer_original": entry["answer"],
                "query": sa.lag_neutral(row.question),
                "answer": entry["answer"],
                "modality_declared": tags.output["modality"],
                "flags": {k: tags.output[k] for k in ("relative_time", "non_standalone", "present_referent")},
                "evidence": {"path": entry["clips"][0], "chunks": hi - lo, "source_s": [lo, hi]},
                "source_video": report["video_id"],
                "source_clip": report["video_id"],
                "revision": sa.REVISION,
                "status": "excluded" if reasons else "candidate",
                "reason": ",".join(reasons) or None,
            }
            if {"multi_window", "evidence_too_long"} & set(reasons):
                records.append(
                    record | {"llm_provenance": [tags.provenance], "reply_errors": _reply_errors([tags.provenance])}
                )
                continue
            clip = paths.out_root / entry["clips"][0]
            records.append(_finish(record, models, clip, hi - lo, [tags.provenance]))
    _write_rows(paths.set_root / "candidates.jsonl", records)
    return records


# --- stage 2: items ------------------------------------------------------------------------------------------


def pick(candidates: Sequence[dict[str, Any]], *, n: int, per_stratum: dict[str, int] | None = None) -> list[dict]:
    """``n`` candidates, grounded ones first; with ``per_stratum``, that many per stratum, modalities spread.

    Grounding is advisory (decision 2026-11-26): the G=0 control on the model decides validity, so
    ungrounded candidates fill a quota once the grounded ones run out. Guessable answers are left to
    the model's own blind control. The ``fine_text`` flag is recorded but not used: the text-only
    tag found 4 of 24 hand-labelled M4 fine-text items (decision 2026-11-27).
    """
    eligible = [c for c in candidates if c["status"] == "candidate"]
    eligible.sort(key=lambda c: not c["grounding"]["grounded"])
    if per_stratum is None:
        return eligible[:n]
    picked = []
    for stratum, count in per_stratum.items():
        pool = sorted(
            (c for c in eligible if c["stratum"] == stratum),
            key=lambda c: (not c["grounding"]["grounded"], c["item_id"]),
        )
        chosen: list[dict] = []
        while len(chosen) < count and pool:
            seen = {c["modality_declared"] for c in chosen}
            tier = [c for c in pool if c["grounding"]["grounded"] == pool[0]["grounding"]["grounded"]]
            fresh = [c for c in tier if c["modality_declared"] not in seen]
            nxt = (fresh or tier)[0]
            chosen.append(nxt)
            pool.remove(nxt)
        picked += chosen
    return picked


def speech_scannable(answer: str) -> bool:
    """Whether an ASR keyword scan for ``answer`` means anything (Euan, 2026-11-26).

    A key of one character, or a number of at most two digits, occurs in almost any speech
    (是, 一个 -> 1), so such answers get the VLM frame check only.
    """
    keys = answer_keys(answer)
    return bool(keys) and not any(
        len(key) <= 1 or (key.replace(" ", "").isdigit() and len(key.replace(" ", "")) <= 2) for key in keys
    )


def _window_leak(models: Models, frames: Sequence[bytes], start_s: int, query: str, answer: str) -> dict[str, Any]:
    """Whether one filler window lets the VLM answer the query unprompted (Euan, 2026-11-26).

    The VLM is not shown the answer: shown it, it restated the answer as an observation. A window
    leaks when the VLM says the frames answer the question and the LLM judges its answer a match;
    a best guess that happens to match (a colour, 是) is not a leak. A malformed reply leaks.
    """
    read = an.visual_read(models.vlm, frames, query)
    record: dict[str, Any] = {"window_s": start_s, "read": read.output, "match": None, "reply_errors": []}
    if read.reply_error:
        return record | {"leaks": True, "reply_errors": [read.reply_error]}
    if not read.output["answerable"]:
        return record | {"leaks": False}
    match = an.answers_match(models.llm, query, answer, str(read.output["answer"]), fallback=True)
    errors = [match.reply_error] if match.reply_error else []
    return record | {"match": match.output["match"], "leaks": bool(match.output["match"]), "reply_errors": errors}


def _leak_hits(
    models: Models,
    clip: Path,
    chunks: int,
    query: str,
    answer: str,
    lang: str,
    asr_cache: Path,
    *,
    scan_speech: bool,
) -> dict[str, Any]:
    """Answer-free VLM leakage over ``LEAKAGE_WINDOW_FRAMES``-frame windows, plus (``scan_speech``) an ASR keyword scan.

    Query clips are not scanned for speech: their backdrop is muted, so the only speech is the query
    itself, which may contain the answer key (是 in a yes/no question).
    """
    frames = an.clip_frames(clip, chunks)
    windows = range(0, len(frames), LEAKAGE_WINDOW_FRAMES)
    with ThreadPoolExecutor(max_workers=8) as pool:
        checks = list(
            pool.map(lambda s: _window_leak(models, frames[s : s + LEAKAGE_WINDOW_FRAMES], s, query, answer), windows)
        )
    visual = [c for c in checks if c["leaks"]]
    reply_errors = [e for c in checks for e in c["reply_errors"]]
    if not scan_speech:
        return {"visual": visual, "spoken": None, "leaks": bool(visual), "reply_errors": reply_errors}
    key = hashlib.sha256(f"{lang}\0{clip.stat().st_size}\0{clip}".encode()).hexdigest()[:16]
    cached = asr_cache / f"{key}.json"
    if cached.exists():
        transcript = json.loads(cached.read_text(encoding="utf-8"))["text"]
    else:
        transcript = models.transcribe(lang, read_audio_f32(clip))
        asr_cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"clip": str(clip), "lang": lang, "text": transcript}, ensure_ascii=False))
    spoken = carries_key(transcript, answer_keys(answer))
    return {"visual": visual, "spoken": spoken, "leaks": bool(visual) or spoken, "reply_errors": reply_errors}


def _omniinteract_backdrops(data_root: Path) -> list[Path]:
    return sorted((data_root / BACKDROP_DIR).glob("*.mp4"))


def _query_clip(
    paths: SetPaths, item_id: str, spoken_wav: Path, backdrop: Path, backdrop_start_s: int
) -> tuple[Path, QueryClip]:
    speech_ms = round(materialise.media_duration_s(spoken_wav) * 1000)
    chunks = math.ceil(speech_ms / 1000) + ANSWER_TAIL_CHUNKS
    out = materialise.cut_query_clip(
        backdrop, backdrop_start_s, chunks, spoken_wav, 0, paths.source_root / "clips" / "query" / f"{item_id}.mp4"
    )
    return out, QueryClip(
        path=paths.rel(out),
        chunks=chunks,
        query_onset_chunk=0,
        query_end_ms=speech_ms,
        answer_chunks=chunks - math.ceil(speech_ms / 1000),
    )


def omniinteract_filler(paths: SetPaths, data_root: Path, item_clips: set[str], *, seed: int = 0) -> list[FillerClip]:
    """A shuffled pool of 1q1a filler runs from clips that are not the source of any item in the set."""
    runs = omniinteract_filler_runs(data_root, "1q1a", item_clips)
    random.Random(seed).shuffle(runs)
    pool: list[FillerClip] = []
    covered = 0
    for clip, start, chunks in runs:
        if covered >= OMNIINTERACT_FILLER_POOL_CHUNKS:
            break
        filler_id = f"oi-1q1a-{clip}-f{start:04d}"
        out = paths.source_root / "clips" / "filler" / f"{filler_id}.mp4"
        if not out.exists():
            materialise.cut_source_clip(oi.video_path(data_root, "1q1a", clip), start, chunks, out)
        pool.append(
            FillerClip(
                filler_id=filler_id,
                path=paths.rel(out),
                chunks=chunks,
                source="omniinteract",
                domain=None,
                provenance={"video": f"1q1a/videos/{clip}.mp4", "src_t0": start, "encode": materialise.ENCODE_SETTINGS},
            )
        )
        covered += chunks
    return pool


def streamarena_filler(paths: SetPaths) -> list[FillerClip]:
    """Every materialised filler clip of the fetched videos, labelled with its video's ``L1``, language and stratum.

    A clip cut at the end of its source video can decode one frame short; it plays only the frames it has.
    """
    meta = {row["video_id"]: row for row in _read_rows(paths.source_root / "annotations" / "video_meta.jsonl")}
    pool = []
    for report in _streamarena_reports(paths):
        video = meta[report["video_id"]]
        for entry in report["filler"]:
            frames = materialise.probe_clip(paths.out_root / entry["path"]).video_frames
            pool.append(
                FillerClip(
                    filler_id=Path(entry["path"]).stem,
                    path=entry["path"],
                    chunks=min(int(entry["chunks"]), frames),
                    source="streamarena",
                    domain=str(video["L1"]),
                    provenance={
                        "video_id": report["video_id"],
                        "src_t0": int(entry["src_t0"]),
                        "lang": sa.ITEM_LANGS.get(str(video["language"])),
                        "stratum": str(video["language"]),
                        "revision": sa.REVISION,
                        "encode": materialise.ENCODE_SETTINGS,
                    },
                )
            )
    return pool


def item_pool(item: Item, filler: Sequence[FillerClip], *, exclude: set[str]) -> list[FillerClip]:
    """The filler an item may play, in an order fixed by the item id (so items do not all share one opening clip)."""
    if item.source == "streamarena":
        stratum = item.provenance["stratum"]
        eligible = [f for f in filler if f.provenance["stratum"] == stratum and f.domain != item.domain]
    else:
        eligible = list(filler)
    eligible = [f for f in eligible if f.filler_id not in exclude and f.filler_id not in item.filler_exclude]
    random.Random(item.item_id).shuffle(eligible)
    return eligible


def check_item_ids_unused(paths: SetPaths, item_ids: Sequence[str]) -> None:
    """Raise if any of ``item_ids`` is already an item of the pilot or of another set, in either source."""
    taken: dict[str, Path] = {}
    for path in sorted([*paths.out_root.glob("*/items.jsonl"), *paths.out_root.glob("*/sets/*/items.jsonl")]):
        if path.parent.parent.name == "sets" and path.parent.name == paths.set_name:
            continue
        for item in read_jsonl(path, Item):
            taken.setdefault(item.item_id, path)
    clashes = sorted(set(item_ids) & taken.keys())
    if clashes:
        raise ValueError(
            f"set {paths.set_name}: item ids already used by another set (clips are keyed by item id): "
            + ", ".join(f"{item_id} ({paths.rel(taken[item_id])})" for item_id in clashes)
        )


def build_items(
    paths: SetPaths,
    candidates: Sequence[dict[str, Any]],
    models: Models,
    *,
    data_root: Path | None,
    tts_url: str,
    transcribe_file: Callable[[str, Path], str],
) -> tuple[list[Item], list[FillerClip]]:
    """Spoken queries over leakage-checked backdrops.

    Writes ``items.jsonl``, ``filler.jsonl`` and ``backdrops.jsonl``. Raises before any TTS call or
    clip cut if a candidate's item id is already used by the pilot or another set.
    """
    check_item_ids_unused(paths, [candidate["item_id"] for candidate in candidates])
    if paths.source == "omniinteract":
        assert data_root is not None
        filler = omniinteract_filler(paths, data_root, {c["source_clip"] for c in candidates})
        backdrops = [
            (path, offset_s, None)
            for offset_s in OMNIINTERACT_BACKDROP_OFFSETS_S
            for path in _omniinteract_backdrops(data_root)
        ]
    else:
        filler = streamarena_filler(paths)
        backdrops = []
    used_backdrops: set[str] = set()
    backdrop_rows = []
    items = []
    for candidate in candidates:
        spoken = synthesise(
            candidate["query"],
            candidate["lang"],
            base_url=tts_url,
            cache_dir=paths.source_root / "cache" / "tts",
            transcribe=lambda wav, lang=candidate["lang"]: transcribe_file(lang, wav),
        )
        if paths.source == "streamarena":
            options = [
                (paths.out_root / f.path, 0, f.filler_id)
                for f in sorted(filler, key=lambda f: f.filler_id)
                if f.provenance["stratum"] == candidate["stratum"] and f.domain != candidate["domain"]
            ]
        else:
            options = backdrops
        for backdrop, start_s, filler_id in options:
            key = filler_id or f"{backdrop}@{start_s}"
            if key in used_backdrops:
                continue
            query_path, query = _query_clip(paths, candidate["item_id"], Path(spoken.wav), backdrop, start_s)
            check = _leak_hits(
                models, query_path, query.chunks, candidate["query"], candidate["answer"], candidate["lang"],
                paths.cache("asr"), scan_speech=False,
            )  # fmt: skip
            backdrop_rows.append({"item_id": candidate["item_id"], "backdrop": key, **check})
            if not check["leaks"]:
                break
        else:
            raise ValueError(f"{candidate['item_id']}: no leakage-free backdrop left")
        used_backdrops.add(key)
        items.append(
            Item(
                item_id=candidate["item_id"],
                source=candidate["source"],
                lang=candidate["lang"],
                clips=ItemClips(
                    evidence=[ClipRef(path=candidate["evidence"]["path"], chunks=candidate["evidence"]["chunks"])],
                    query=query,
                ),
                query_text=spoken.text,
                query_text_original=candidate["question_original"],
                answer=candidate["answer"],
                modality_declared=candidate["modality_declared"],
                domain=candidate["domain"],
                provenance={
                    "set": paths.set_name,
                    "stratum": candidate["stratum"],
                    "video": candidate["source_video"],
                    "evidence_source_s": candidate["evidence"]["source_s"],
                    "onset_s": candidate.get("onset_s"),
                    "revision": candidate.get("revision"),
                    "answer_original": candidate["answer_original"],
                    "grounding": {k: candidate["grounding"][k] for k in ("visual", "audio_stated")},
                    "backdrop": key if paths.source == "streamarena" else str(backdrop.relative_to(data_root)),
                    "backdrop_start_s": start_s,
                    "tts": {
                        "model": spoken.model,
                        "voice": spoken.voice,
                        "language": spoken.language,
                        "round_trip_text": spoken.round_trip_text,
                        "round_trip_cer": spoken.round_trip_cer,
                    },
                    "llm": candidate["llm_provenance"],
                    "encode": materialise.ENCODE_SETTINGS,
                },
            )
        )
    filler = [f for f in filler if f.filler_id not in used_backdrops]
    write_jsonl(paths.set_root / "items.jsonl", items)
    write_jsonl(paths.set_root / "filler.jsonl", filler)
    _write_rows(paths.set_root / "backdrops.jsonl", backdrop_rows)
    return items, filler


# --- stage 3: plans ------------------------------------------------------------------------------------------


def retention_plans(paths: SetPaths, item: Item, pool: Sequence[FillerClip]) -> list[SessionPlan]:
    """Single-probe basic-window plans at ``RETENTION_LAGS``, all on one filler order (nested across lags)."""
    prefix = f"{paths.set_name}-{item.item_id}"
    return [
        replace(
            plan_chained(f"{prefix}-basic-g{lag}", [PlannedProbe(item, lag)], pool, condition=RETENTION_CONDITION),
            kind="single",
        )
        for lag in RETENTION_LAGS[item.source]
    ]


def item_plans(paths: SetPaths, item: Item, pool: Sequence[FillerClip]) -> list[SessionPlan]:
    """G=0 control, blind control, audio/video ablations and the retention plans of one item, on one filler order."""
    prefix = f"{paths.set_name}-{item.item_id}"
    control = plan_chained(f"{prefix}-g0", [PlannedProbe(item, 0)], pool, condition=CONTROL_CONDITION)
    control = replace(control, kind="control_g0")
    plans = [
        control,
        blind_variant(control, pool, plan_id=f"{prefix}-blind"),
        ablation_variant(control, mode="audio", plan_id=f"{prefix}-ablate-audio"),
        ablation_variant(control, mode="video", plan_id=f"{prefix}-ablate-video"),
    ]
    return plans + retention_plans(paths, item, pool)


def _check_filler(
    paths: SetPaths, models: Models, item: Item, clips: Sequence[FillerClip]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Leakage rows for ``clips`` against the item's current query and answer, and the filler ids that leak."""
    rows, hits = [], []
    for clip in clips:
        check = _leak_hits(
            models, paths.out_root / clip.path, clip.chunks, item.query_text, item.answer, item.lang,
            paths.cache("asr"), scan_speech=speech_scannable(item.answer),
        )  # fmt: skip
        rows.append({"item_id": item.item_id, "filler_id": clip.filler_id, **check})
        if check["leaks"]:
            hits.append(clip.filler_id)
    return rows, hits


def build_plans(
    paths: SetPaths, items: Sequence[Item], filler: Sequence[FillerClip], models: Models
) -> tuple[list[Item], list[SessionPlan]]:
    """Leakage-checked plans for every item; rewrites ``items.jsonl`` with each item's ``filler_exclude``."""
    by_path = {f.path: f for f in filler}
    leakage_rows = []
    done_items, all_plans = [], []
    for item in items:
        checked: set[str] = set()
        for _round in range(MAX_LEAKAGE_ROUNDS):
            plans = item_plans(paths, item, item_pool(item, filler, exclude=set()))
            played = {s.clip for p in plans for s in p.segments if s.role == "filler"}
            rows, new_hits = _check_filler(paths, models, item, [by_path[c] for c in sorted(played - checked)])
            leakage_rows += rows
            checked |= played
            if not new_hits:
                break
            item = replace(item, filler_exclude=sorted({*item.filler_exclude, *new_hits}))
        else:
            item = replace(item, leakage_unsettled=True)
            plans = item_plans(paths, item, item_pool(item, filler, exclude=set()))
        done_items.append(item)
        all_plans += plans
    ids = [p.plan_id for p in all_plans]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate plan ids")
    for plan in all_plans:
        write_json(paths.plans_root / f"{plan.plan_id}.json", plan)
    write_jsonl(paths.set_root / "items.jsonl", done_items)
    _write_rows(paths.set_root / "leakage.jsonl", leakage_rows)
    return done_items, all_plans


def build_grid_plans(
    paths: SetPaths, item_ids: Sequence[str], filler: Sequence[FillerClip], models: Models
) -> tuple[list[Item], list[SessionPlan]]:
    """Leakage-checked retention plans (``RETENTION_LAGS``) for ``item_ids`` of a set whose controls already ran.

    The controls are not rebuilt. Every filler clip the retention plans play is checked against the
    item's current query and answer, including clips checked before (an answer may have been fixed
    since; the VLM reads are cached). Raises, before writing anything, if
    - a new leakage hit falls on a clip the item's controls played: the controls would no longer
      match their leakage check and must be re-run, not silently diverge;
    - a plan id to be written was already run by any session under ``runs/``.

    New hits extend the item's ``filler_exclude`` (merged into ``items.jsonl``; other items untouched,
    and ``provenance["grid_filler_exclude"]`` lists what this stage added). Leakage rows go to
    ``leakage-grid.jsonl``, leaving the set's ``leakage.jsonl`` as it was. An item still hitting new
    filler after ``MAX_LEAKAGE_ROUNDS`` is flagged ``leakage_unsettled``, as in ``build_plans``.
    """
    all_items = list(read_jsonl(paths.set_root / "items.jsonl", Item))
    by_id = {item.item_id: item for item in all_items}
    by_path = {f.path: f for f in filler}
    leakage_rows: list[dict[str, Any]] = []
    done: dict[str, Item] = {}
    all_plans: list[SessionPlan] = []
    for item_id in item_ids:
        item = by_id[item_id]
        prefix = f"{paths.set_name}-{item_id}"
        control_clips = {
            segment.clip
            for suffix in ("g0", "blind", "ablate-audio", "ablate-video")
            for segment in read_json(paths.plans_root / f"{prefix}-{suffix}.json", SessionPlan).segments
            if segment.role == "filler"
        }
        checked: set[str] = set()
        added: list[str] = []
        for _round in range(MAX_LEAKAGE_ROUNDS):
            plans = retention_plans(paths, item, item_pool(item, filler, exclude=set()))
            played = {s.clip for p in plans for s in p.segments if s.role == "filler"}
            rows, new_hits = _check_filler(paths, models, item, [by_path[c] for c in sorted(played - checked)])
            leakage_rows += rows
            checked |= played
            on_controls = sorted(by_path[c].filler_id for c in control_clips if by_path[c].filler_id in new_hits)
            if on_controls:
                raise ValueError(f"{item_id}: new leakage on filler its controls played ({on_controls}); re-run them")
            if not new_hits:
                break
            added += new_hits
            item = replace(item, filler_exclude=sorted({*item.filler_exclude, *new_hits}))
        else:
            item = replace(item, leakage_unsettled=True)
            plans = retention_plans(paths, item, item_pool(item, filler, exclude=set()))
        done[item_id] = replace(item, provenance=item.provenance | {"grid_filler_exclude": sorted(added)})
        all_plans += plans
    run = {d.name for d in paths.out_root.glob("runs/*/sessions/*") if d.is_dir()}
    already_run = sorted(p.plan_id for p in all_plans if p.plan_id in run)
    if already_run:
        raise ValueError(f"refusing to overwrite plans that sessions already ran: {already_run}")
    for plan in all_plans:
        write_json(paths.plans_root / f"{plan.plan_id}.json", plan)
    write_jsonl(paths.set_root / "items.jsonl", [done.get(item.item_id, item) for item in all_items])
    _write_rows(paths.set_root / "leakage-grid.jsonl", leakage_rows)
    return list(done.values()), all_plans


def context_plans(paths: SetPaths, item_ids: Sequence[str]) -> list[SessionPlan]:
    """The listed items' basic-window retention plans, copied as ``<set>-<item>-context-g<lag>``.

    Only ``condition`` changes (``CONTEXT_ARM_CONDITION``): segments, probes and seed are the baseline's,
    so the baseline's leakage check covers them. Raises, before writing anything, if an item lacks a
    baseline plan at any of its source's ``RETENTION_LAGS``, or a plan id to be written was already run by
    any session under ``runs/``.
    """
    plans = []
    for item_id in item_ids:
        for lag in RETENTION_LAGS[paths.source]:
            baseline = paths.plans_root / f"{paths.set_name}-{item_id}-basic-g{lag}.json"
            if not baseline.exists():
                raise FileNotFoundError(f"{item_id}: no baseline retention plan {baseline.name}; run grid-plans first")
            plan = read_json(baseline, SessionPlan)
            plans.append(
                replace(plan, plan_id=f"{paths.set_name}-{item_id}-context-g{lag}", condition=CONTEXT_ARM_CONDITION)
            )
    run = {d.name for d in paths.out_root.glob("runs/*/sessions/*") if d.is_dir()}
    already_run = sorted(p.plan_id for p in plans if p.plan_id in run)
    if already_run:
        raise ValueError(f"refusing to overwrite plans that sessions already ran: {already_run}")
    for plan in plans:
        write_json(paths.plans_root / f"{plan.plan_id}.json", plan)
    return plans


def load_set(paths: SetPaths) -> tuple[list[Item], list[FillerClip]]:
    return (
        list(read_jsonl(paths.set_root / "items.jsonl", Item)),
        list(read_jsonl(paths.set_root / "filler.jsonl", FillerClip)),
    )
