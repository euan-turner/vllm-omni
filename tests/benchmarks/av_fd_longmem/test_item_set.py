# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Item-set building: control variants, lag-neutral rewrites, reply checking, caching, picking and filler pools.

External dependencies: none (the chat server is faked).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.av_fd_longmem import annotate as an
from benchmarks.av_fd_longmem import llm
from benchmarks.av_fd_longmem.annotate import reference_answer
from benchmarks.av_fd_longmem.build import (
    RETENTION_LAGS,
    VLM_MAX_FRAMES,
    SetPaths,
    _window_leak,
    check_item_ids_unused,
    item_plans,
    item_pool,
    pick,
    speech_scannable,
    streamarena_exclusions,
    transcript_quote_cer,
)
from benchmarks.av_fd_longmem.evaluate import _check_plan_unchanged, _items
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
from benchmarks.av_fd_longmem.score import answer_keys, carries_key
from benchmarks.av_fd_longmem.sources.streamarena import lag_neutral

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _item(
    name: str = "x", *, source: str = "omniinteract", lang: str = "zh", stratum: str = "zh", domain: str | None = None
) -> Item:
    return Item(
        item_id=name,
        source=source,
        lang=lang,
        clips=ItemClips(
            evidence=[ClipRef(path=f"evidence/{name}.mp4", chunks=15)],
            query=QueryClip(
                path=f"query/{name}.mp4", chunks=35, query_onset_chunk=0, query_end_ms=4200, answer_chunks=30
            ),
        ),
        query_text="q",
        query_text_original="q",
        answer="a",
        modality_declared="visual",
        provenance={"stratum": stratum},
        domain=domain,
    )


def _filler(
    n: int = 20, *, chunks: int = 97, domain: str | None = None, lang: str = "zh", stratum: str = "zh"
) -> list[FillerClip]:
    return [
        FillerClip(
            filler_id=f"{domain}-f{i}",
            path=f"filler/{domain}-f{i}.mp4",
            chunks=chunks,
            source="test",
            domain=domain,
            provenance={"lang": lang, "stratum": stratum},
        )
        for i in range(n)
    ]


def _control():
    return plan_chained("c", [PlannedProbe(_item(), 0)], _filler(), condition={"window_mode": "context"})


def test_blind_variant_keeps_coordinates_and_plays_unused_filler_in_place_of_evidence() -> None:
    control = _control()
    blind = blind_variant(control, _filler(), plan_id="b")

    assert blind.kind == "control_blind"
    assert blind.probes == control.probes
    assert blind.total_chunks == control.total_chunks
    assert all(segment.role != "evidence" for segment in blind.segments)
    control_clips = {segment.clip for segment in control.segments}
    evidence = next(s for s in control.segments if s.role == "evidence")
    replacing = [s for s in blind.segments if evidence.stream_chunk0 <= s.stream_chunk0 < evidence.stream_chunk0 + 15]
    assert sum(s.play_chunks for s in replacing) == 15
    assert not {s.clip for s in replacing} & control_clips


@pytest.mark.parametrize(("mode", "field", "value"), [("audio", "audio", "mute"), ("video", "video", "freeze")])
def test_ablation_variant_changes_only_the_evidence_segments(mode: str, field: str, value: str) -> None:
    control = _control()
    ablated = ablation_variant(control, mode=mode, plan_id="a")

    assert ablated.kind == f"ablate_{mode}"
    for before, after in zip(control.segments, ablated.segments, strict=True):
        if before.role == "evidence":
            assert getattr(after, field) == value
        else:
            assert after == before


def test_ablation_variant_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError):
        ablation_variant(_control(), mode="both", plan_id="a")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("刚才佩奇妈妈给佩奇带的靴子是什么颜色", "之前佩奇妈妈给佩奇带的靴子是什么颜色"),
        ("猪爷爷刚刚的花园里有几个苹果", "猪爷爷之前的花园里有几个苹果"),
        ("What was shown just now?", "What was shown earlier?"),
        ("The press conference just mentioned, how much?", "The press conference mentioned earlier, how much?"),
        ("前面视频里提到的乐器是什么？", "前面视频里提到的乐器是什么？"),
    ],
)
def test_lag_neutral_replaces_only_recency_words(question: str, expected: str) -> None:
    assert lag_neutral(question) == expected


SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "maxLength": 20},
        "ok": {"type": "boolean"},
        "kind": {"type": "string", "enum": ["a", "b"]},
        "frame_s": {"type": "integer"},
    },
}


def test_reply_format_names_every_key_in_order() -> None:
    text = llm.reply_format(SCHEMA)

    assert text.index('"answer"') < text.index('"ok"') < text.index('"kind"') < text.index('"frame_s"')
    assert '"a" | "b"' in text and "at most 20 characters" in text


def test_parse_reply_takes_the_first_object_and_drops_extra_keys() -> None:
    raw = 'Sure: {"answer": "x", "ok": true, "kind": "b", "frame_s": 3, "extra": 1} trailing'

    assert llm.parse_reply(raw, SCHEMA) == {"answer": "x", "ok": True, "kind": "b", "frame_s": 3}


@pytest.mark.parametrize(
    "raw",
    [
        "no json here",
        '{"answer": "x", "ok": true, "kind": "b"}',
        '{"answer": "x", "ok": "yes", "kind": "b", "frame_s": 3}',
        '{"answer": "x", "ok": true, "kind": "c", "frame_s": 3}',
        '{"answer": "x", "ok": true, "kind": "a", "frame_s": true}',
    ],
)
def test_parse_reply_rejects_a_reply_that_breaks_the_schema(raw: str) -> None:
    with pytest.raises(ValueError):
        llm.parse_reply(raw, SCHEMA)


LIST_SCHEMA = {
    "type": "object",
    "properties": {"aliases": {"type": "array", "items": {"type": "string", "maxLength": 10}, "maxItems": 4}},
}


def test_a_list_of_strings_is_described_and_checked() -> None:
    assert "list of string (at most 10 characters) (at most 4 items)" in llm.reply_format(LIST_SCHEMA)
    assert llm.parse_reply('{"aliases": ["a", "b"]}', LIST_SCHEMA) == {"aliases": ["a", "b"]}
    with pytest.raises(ValueError):
        llm.parse_reply('{"aliases": "a"}', LIST_SCHEMA)
    with pytest.raises(ValueError):
        llm.parse_reply('{"aliases": ["a", 1]}', LIST_SCHEMA)


def test_reference_answer_writes_aliases_as_parentheticals_the_scorer_accepts() -> None:
    answer = reference_answer("粉色", ["粉红色", "pink", "粉色", " ", "红(深)"])

    assert answer == "粉色（粉红色）（pink）"
    assert answer_keys(answer) == ["粉色", "粉红色", "pink"]
    assert carries_key("那些花是粉红色的", answer_keys(answer))
    assert reference_answer("ugg", []) == "ugg"


class _FakeServer:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.calls: list[dict] = []
        self._content = content
        self._finish_reason = finish_reason

    def post(self, url: str, json: dict, timeout: float):  # noqa: A002 - mirrors httpx.post
        self.calls.append(json)
        content, finish = self._content, self._finish_reason

        class _Response:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict:
                return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}

        return _Response()


PROMPT = llm.Prompt(prompt_id="p", version=1, system="s", schema=SCHEMA)
REPLY = '{"answer": "x", "ok": true, "kind": "a", "frame_s": 0}'


def test_cached_chat_answers_a_repeated_call_from_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = _FakeServer(REPLY)
    monkeypatch.setattr(llm.httpx, "post", server.post)
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)

    first = chat.ask(PROMPT, [llm.text_part("q"), llm.jpeg_part(b"\xff\xd8jpeg")])
    second = chat.ask(PROMPT, [llm.text_part("q"), llm.jpeg_part(b"\xff\xd8jpeg")])

    assert len(server.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert first.output == second.output == llm.parse_reply(REPLY, SCHEMA)
    assert server.calls[0]["temperature"] == 0.0
    record = json.loads((tmp_path / f"{first.key}.json").read_text())
    assert "base64" not in json.dumps(record["request"])


def test_cached_chat_key_changes_with_revision_prompt_version_and_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.httpx, "post", _FakeServer(REPLY).post)
    base = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)
    other_rev = llm.CachedChat(llm.ChatModel("http://x", "m", "rev2"), tmp_path)
    bumped = llm.Prompt(prompt_id="p", version=2, system="s", schema=SCHEMA)

    keys = {
        base.ask(PROMPT, [llm.jpeg_part(b"a")]).key,
        base.ask(PROMPT, [llm.jpeg_part(b"b")]).key,
        other_rev.ask(PROMPT, [llm.jpeg_part(b"a")]).key,
        base.ask(bumped, [llm.jpeg_part(b"a")]).key,
    }

    assert len(keys) == 4


def test_cached_chat_fails_a_reply_cut_at_max_tokens_like_a_malformed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.httpx, "post", _FakeServer('{"answer": "xxxx', finish_reason="length").post)
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)

    with pytest.raises(ValueError, match="max_tokens"):
        chat.ask(PROMPT, "q")
    fallback = {"answer": "", "ok": False, "kind": "a", "frame_s": -1}
    result = chat.ask(PROMPT, "q", fallback=fallback)
    assert result.output == fallback and "max_tokens" in result.reply_error


def test_cached_chat_returns_the_fallback_for_a_reply_without_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _FakeServer("false")
    monkeypatch.setattr(llm.httpx, "post", server.post)
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)
    fallback = {"answer": "", "ok": False, "kind": "a", "frame_s": -1}

    first = chat.ask(PROMPT, "q", fallback=fallback)
    second = chat.ask(PROMPT, "q", fallback=fallback)

    assert len(server.calls) == 1
    assert first.output == second.output == fallback
    assert (first.cached, second.cached) == (False, True)
    assert first.reply_error == second.reply_error and "no JSON object" in first.reply_error
    assert first.provenance()["reply_error"] == first.reply_error
    record = json.loads((tmp_path / f"{first.key}.json").read_text())
    assert record["raw"] == "false" and "output" not in record


def test_cached_chat_without_a_fallback_raises_on_a_bad_reply_even_from_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.httpx, "post", _FakeServer("false").post)
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)

    for _ in range(2):
        with pytest.raises(ValueError, match="no JSON object"):
            chat.ask(PROMPT, "q")


def test_annotations_fail_closed_on_a_bad_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm.httpx, "post", _FakeServer("人类").post)
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)
    frames = [b"\xff\xd8jpeg"]

    assert an.visual_read(chat, frames, "q").output["answerable"] is False
    assert an.ground_audio(chat, "t", "q", "a").output["stated"] is False
    assert an.answers_match(chat, "q", "a", "b", fallback=False).output["match"] is False
    assert an.rewrite_omniinteract(chat, "q", "a").reply_error
    kept = an.fine_text(chat, "q", "a", "")
    assert kept.output["fine_text"] is False and kept.reply_error
    with pytest.raises(ValueError, match="no JSON object"):
        an.answers_match(chat, "q", "a", "b")


_TAGS = {"relative_time": False, "non_standalone": False, "present_referent": False, "modality": "av"}


@pytest.mark.parametrize(
    ("windows", "tags", "reply_error", "expected"),
    [
        ([[0, 15]], _TAGS, None, []),
        ([[0, VLM_MAX_FRAMES]], _TAGS, None, []),
        ([[198, 198 + VLM_MAX_FRAMES + 4]], _TAGS, None, ["evidence_too_long"]),
        ([[0, 15], [40, 50]], _TAGS, None, ["multi_window"]),
        ([[0, 15]], _TAGS | {"relative_time": True}, None, ["relative_time"]),
        ([[0, 15]], _TAGS, "annotate_streamarena: no JSON object", ["reply_error"]),
    ],
)
def test_streamarena_exclusions(windows: list, tags: dict, reply_error: str | None, expected: list) -> None:
    annotation = an.Annotation(output=tags, provenance={}, reply_error=reply_error)

    assert streamarena_exclusions(windows, annotation) == expected


def _candidate(item_id: str, stratum: str, modality: str, *, status: str = "candidate", grounded: bool = True) -> dict:
    return {
        "item_id": item_id,
        "stratum": stratum,
        "modality_declared": modality,
        "status": status,
        "grounding": {"grounded": grounded},
        "flags": {},
    }


def test_pick_skips_excluded_candidates_and_keeps_candidate_order() -> None:
    candidates = [
        _candidate("a", "zh", "visual"),
        _candidate("b", "zh", "visual", status="excluded"),
        _candidate("c", "zh", "visual"),
        _candidate("d", "zh", "visual"),
    ]

    assert [c["item_id"] for c in pick(candidates, n=3)] == ["a", "c", "d"]


def test_pick_ignores_the_fine_text_flag() -> None:
    fine = _candidate("a", "zh", "visual") | {"flags": {"fine_text": True}}
    kept = _candidate("b", "zh", "visual") | {"flags": {"fine_text": False}}

    assert [c["item_id"] for c in pick([fine, kept], n=2)] == ["a", "b"]
    assert [c["item_id"] for c in pick([fine, kept], n=2, per_stratum={"zh": 2})] == ["a", "b"]


def test_pick_per_stratum_keeps_mixed_language_videos_apart_and_spreads_modalities() -> None:
    candidates = [
        _candidate("e1", "en", "audio"),
        _candidate("e2", "en", "audio"),
        _candidate("e3", "en", "visual"),
        _candidate("m1", "zh+en", "visual"),
        _candidate("m2", "zh+en", "audio"),
        _candidate("z1", "zh", "av"),
        _candidate("z2", "zh", "av"),
        _candidate("z3", "zh", "audio"),
        _candidate("z4", "zh", "visual"),
    ]

    picked = [c["item_id"] for c in pick(candidates, n=7, per_stratum={"en": 2, "zh+en": 1, "zh": 3})]

    assert picked == ["e1", "e3", "m1", "z1", "z3", "z4"]


def test_pick_takes_grounded_candidates_first_then_fills_with_ungrounded_ones() -> None:
    candidates = [
        _candidate("a", "zh", "visual", grounded=False),
        _candidate("b", "zh", "visual"),
        _candidate("c", "zh", "visual", grounded=False),
        _candidate("d", "zh", "visual"),
    ]

    assert [c["item_id"] for c in pick(candidates, n=3)] == ["b", "d", "a"]


def test_pick_spreads_modalities_only_within_the_grounded_tier() -> None:
    candidates = [
        _candidate("e1", "en", "visual"),
        _candidate("e2", "en", "visual"),
        _candidate("e3", "en", "audio", grounded=False),
        _candidate("e4", "en", "av", grounded=False),
    ]

    picked = [c["item_id"] for c in pick(candidates, n=3, per_stratum={"en": 3})]

    assert picked == ["e1", "e2", "e3"]


def test_streamarena_pool_is_same_stratum_other_domain_and_honours_exclusions() -> None:
    filler = _filler(4, domain="anime") + _filler(4, domain="shop") + _filler(4, domain="talk", lang="en", stratum="en")
    item = _item(source="streamarena", lang="zh", domain="anime")
    item = Item(**{**item.__dict__, "filler_exclude": ["shop-f1"]})

    pool = item_pool(item, filler, exclude={"shop-f2"})

    assert sorted(f.filler_id for f in pool) == ["shop-f0", "shop-f3"]


def test_english_items_never_get_filler_from_mixed_language_videos() -> None:
    filler = _filler(4, domain="film", lang="en", stratum="zh+en") + _filler(4, domain="talk", lang="en", stratum="en")
    item = _item(source="streamarena", lang="en", stratum="en", domain="tutorial")

    assert sorted(f.filler_id for f in item_pool(item, filler, exclude=set())) == [f"talk-f{i}" for i in range(4)]


def test_item_pool_order_depends_on_the_item_only() -> None:
    filler = _filler(30)

    assert item_pool(_item("a"), filler, exclude=set()) == item_pool(_item("a"), filler, exclude=set())
    assert item_pool(_item("a"), filler, exclude=set()) != item_pool(_item("b"), filler, exclude=set())


def test_item_plans_share_one_filler_order_across_lags() -> None:
    paths = SetPaths(out_root=Path("/data"), source="streamarena", set_name="m3")
    item = _item("x", source="streamarena")
    plans = item_plans(paths, item, _filler(30, chunks=60))

    kinds = [plan.kind for plan in plans]
    assert kinds == ["control_g0", "control_blind", "ablate_audio", "ablate_video"] + ["single"] * 5
    assert [plan.probes[0].gap_chunks for plan in plans[4:]] == list(RETENTION_LAGS["streamarena"])
    assert [plan.plan_id for plan in plans[4:]] == [f"m3-x-basic-g{lag}" for lag in RETENTION_LAGS["streamarena"]]
    assert {plan.condition["window_mode"] for plan in plans[4:]} == {"basic"}
    fillers = [[s.clip for s in plan.segments if s.role == "filler"] for plan in (plans[0], *plans[4:])]
    for shorter, longer in zip(fillers, fillers[1:]):
        assert longer[: len(shorter) - 1] == shorter[:-1]
    assert len({plan.plan_id for plan in plans}) == len(plans)


def test_scoring_refuses_a_plan_that_changed_since_its_session_ran(tmp_path: Path) -> None:
    import hashlib

    plan = tmp_path / "p.json"
    plan.write_text("{}")
    session = {"plan_id": "p", "plan_sha256": hashlib.sha256(b"{}").hexdigest()}

    _check_plan_unchanged(session, plan)
    _check_plan_unchanged({"plan_id": "p"}, plan)
    plan.write_text('{"changed": 1}')
    with pytest.raises(ValueError, match="changed since"):
        _check_plan_unchanged(session, plan)


def test_items_reads_the_pilot_and_only_the_named_set(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "omniinteract" / "items.jsonl", [_item("pilot")])
    write_jsonl(tmp_path / "omniinteract" / "sets" / "m3" / "items.jsonl", [_item("m3"), _item("shared")])
    write_jsonl(
        tmp_path / "omniinteract" / "sets" / "m4" / "items.jsonl", [replace(_item("shared"), answer="m4 answer")]
    )

    assert set(_items(tmp_path, "m3")) == {"pilot", "m3", "shared"}
    assert _items(tmp_path, "m3")["shared"].answer == "a"
    assert set(_items(tmp_path, "m4")) == {"pilot", "shared"}
    assert _items(tmp_path, "m4")["shared"].answer == "m4 answer"
    assert set(_items(tmp_path, "pilot")) == {"pilot"}


def test_items_rejects_an_id_defined_twice_within_a_set_scope(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "omniinteract" / "items.jsonl", [_item("pilot")])
    write_jsonl(tmp_path / "streamarena" / "sets" / "m3" / "items.jsonl", [_item("pilot")])

    with pytest.raises(ValueError, match="defined twice"):
        _items(tmp_path, "m3")
    assert set(_items(tmp_path, "m4")) == {"pilot"}


def test_check_item_ids_unused_refuses_ids_of_the_pilot_or_another_set(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "omniinteract" / "items.jsonl", [_item("pilot")])
    write_jsonl(tmp_path / "streamarena" / "sets" / "m3" / "items.jsonl", [_item("m3")])
    write_jsonl(tmp_path / "omniinteract" / "sets" / "m4" / "items.jsonl", [_item("rebuilt")])
    paths = SetPaths(out_root=tmp_path, source="omniinteract", set_name="m4")

    check_item_ids_unused(paths, ["new", "rebuilt"])
    for taken in ("pilot", "m3"):
        with pytest.raises(ValueError, match=f"{taken} \\("):
            check_item_ids_unused(paths, ["new", taken])


def test_transcript_quote_cer_accepts_near_miss_asr_but_not_invented_quotes() -> None:
    transcript = "Our first topic for today is going to be creating tables, so open the exercise file."

    assert transcript_quote_cer("creating tables", transcript) == 0.0
    assert transcript_quote_cer("creating a tables", transcript) <= 0.3
    assert transcript_quote_cer("Szcznyck", transcript) > 0.3
    assert transcript_quote_cer("", transcript) is None
    assert transcript_quote_cer("六", "一共有九个") == 1.0


@pytest.mark.parametrize(
    ("answer", "scannable"),
    [("1", False), ("28 yuan", False), ("是", False), ("猫", False), ("2楼", False), ("165Hz", True),
     ("小米", True), ("$572.02", True), ("粉色（pink）", True), ("Szcznyck", True)],
)  # fmt: skip
def test_speech_scannable_skips_keys_that_occur_in_any_speech(answer: str, scannable: bool) -> None:
    assert speech_scannable(answer) is scannable


class _ScriptedChat:
    """A chat client whose replies are fixed per prompt id."""

    def __init__(self, replies: dict[str, dict | None]) -> None:
        self.replies = replies
        self.asked: list[str] = []

    def ask(self, prompt: llm.Prompt, content, *, fallback=None) -> llm.ChatResult:
        self.asked.append(prompt.prompt_id)
        output = self.replies[prompt.prompt_id]
        error = None if output is not None else f"{prompt.prompt_id}: no JSON object"
        return llm.ChatResult(
            output=output if output is not None else dict(fallback),
            key="k", model="m", revision="r", prompt_id=prompt.prompt_id, prompt_version=1, cached=True,
            reply_error=error,
        )  # fmt: skip


def _models(read: dict | None, match: bool | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(
        vlm=_ScriptedChat({"visual_read": read}), llm=_ScriptedChat({"answer_match": {"match": match}})
    )


@pytest.mark.parametrize(
    ("read", "match", "leaks", "llm_asked"),
    [
        ({"observation": "o", "answer": "黄色", "answerable": True}, True, True, True),
        ({"observation": "o", "answer": "红色", "answerable": True}, False, False, True),
        ({"observation": "o", "answer": "黄色", "answerable": False}, None, False, False),
        (None, None, True, False),
    ],
)
def test_window_leak_needs_an_answerable_matching_unprompted_read(
    read: dict | None, match: bool | None, leaks: bool, llm_asked: bool
) -> None:
    models = _models(read, match)

    check = _window_leak(models, [b"jpeg"], 30, "之前看到的那个M标志是什么颜色？", "黄色")

    assert check["leaks"] is leaks
    assert check["window_s"] == 30
    assert bool(models.llm.asked) is llm_asked


def test_build_plans_keeps_and_flags_an_item_whose_leakage_never_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.av_fd_longmem import build

    monkeypatch.setattr(
        build, "_leak_hits", lambda *a, **k: {"visual": [{}], "spoken": None, "leaks": True, "reply_errors": []}
    )
    paths = SetPaths(out_root=tmp_path, source="omniinteract", set_name="t")
    filler = _filler(200, chunks=60)

    items, plans = build.build_plans(paths, [_item("x")], filler, models=None)

    assert items[0].leakage_unsettled is True
    assert items[0].filler_exclude
    played = {s.clip for p in plans for s in p.segments if s.role == "filler"}
    excluded = {f.path for f in filler if f.filler_id in items[0].filler_exclude}
    assert not played & excluded


def _grid_set(tmp_path: Path) -> tuple[SetPaths, list[FillerClip], set[str]]:
    """A set with items x and y whose controls already exist on disk; returns the clips x's controls played."""
    paths = SetPaths(out_root=tmp_path, source="omniinteract", set_name="m4")
    filler = _filler(200, chunks=60)
    write_jsonl(paths.set_root / "items.jsonl", [_item("x"), _item("y")])
    controls = item_plans(paths, _item("x"), item_pool(_item("x"), filler, exclude=set()))[:4]
    for plan in controls:
        write_json(paths.plans_root / f"{plan.plan_id}.json", plan)
    return paths, filler, {s.clip for p in controls for s in p.segments if s.role == "filler"}


def _leaks_on(build, monkeypatch: pytest.MonkeyPatch, root: Path, clips: set[str]) -> None:
    def fake(models, clip, *args, **kwargs):
        leaks = str(clip.relative_to(root)) in clips
        return {"visual": [{}] if leaks else [], "spoken": None, "leaks": leaks, "reply_errors": []}

    monkeypatch.setattr(build, "_leak_hits", fake)


def test_grid_plans_add_retention_plans_and_merge_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.av_fd_longmem import build

    paths, filler, control_clips = _grid_set(tmp_path)
    plans = build.retention_plans(paths, _item("x"), item_pool(_item("x"), filler, exclude=set()))
    late = sorted({s.clip for s in plans[-1].segments if s.role == "filler"} - control_clips)[-1]
    _leaks_on(build, monkeypatch, tmp_path, {late})

    items, plans = build.build_grid_plans(paths, ["x"], filler, models=None)

    assert [p.plan_id for p in plans] == [f"m4-x-basic-g{lag}" for lag in RETENTION_LAGS["omniinteract"]]
    assert all((paths.plans_root / f"{p.plan_id}.json").exists() for p in plans)
    assert late not in {s.clip for p in plans for s in p.segments if s.role == "filler"}
    stored = {i.item_id: i for i in read_jsonl(paths.set_root / "items.jsonl", Item)}
    assert set(stored) == {"x", "y"} and stored["y"] == _item("y")
    assert stored["x"].provenance["grid_filler_exclude"] == [f.filler_id for f in filler if f.path == late]
    assert (paths.set_root / "leakage-grid.jsonl").exists() and not (paths.set_root / "leakage.jsonl").exists()


def test_grid_plans_refuse_a_new_leak_on_filler_the_controls_played(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.av_fd_longmem import build

    paths, filler, control_clips = _grid_set(tmp_path)
    _leaks_on(build, monkeypatch, tmp_path, {sorted(control_clips)[0]})

    with pytest.raises(ValueError, match="controls played"):
        build.build_grid_plans(paths, ["x"], filler, models=None)
    assert not list(paths.plans_root.glob("*-basic-g*.json"))


def test_grid_plans_refuse_to_overwrite_a_plan_a_session_ran(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.av_fd_longmem import build

    paths, filler, _ = _grid_set(tmp_path)
    _leaks_on(build, monkeypatch, tmp_path, set())
    (tmp_path / "runs" / "r" / "sessions" / "m4-x-basic-g300").mkdir(parents=True)

    with pytest.raises(ValueError, match="m4-x-basic-g300"):
        build.build_grid_plans(paths, ["x"], filler, models=None)
    assert not list(paths.plans_root.glob("*-basic-g*.json"))


def _baseline_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SetPaths:
    from benchmarks.av_fd_longmem import build

    paths, filler, _ = _grid_set(tmp_path)
    _leaks_on(build, monkeypatch, tmp_path, set())
    build.build_grid_plans(paths, ["x"], filler, models=None)
    return paths


def test_context_plans_copy_the_baseline_stimulus_with_only_the_condition_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.av_fd_longmem import build

    paths = _baseline_grid(tmp_path, monkeypatch)

    plans = build.context_plans(paths, ["x"])

    lags = RETENTION_LAGS["omniinteract"]
    assert [p.plan_id for p in plans] == [f"m4-x-context-g{lag}" for lag in lags]
    for plan, lag in zip(plans, lags):
        baseline = read_json(paths.plans_root / f"m4-x-basic-g{lag}.json", SessionPlan)
        assert plan.condition == build.CONTEXT_ARM_CONDITION
        assert replace(plan, plan_id=baseline.plan_id, condition=baseline.condition) == baseline
        assert read_json(paths.plans_root / f"{plan.plan_id}.json", SessionPlan) == plan


def test_context_plans_refuse_an_item_without_baseline_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.av_fd_longmem import build

    paths = _baseline_grid(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="y: no baseline"):
        build.context_plans(paths, ["x", "y"])
    assert not list(paths.plans_root.glob("*-context-g*.json"))


def test_context_plans_refuse_to_overwrite_a_plan_a_session_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks.av_fd_longmem import build

    paths = _baseline_grid(tmp_path, monkeypatch)
    (tmp_path / "runs" / "r" / "sessions" / "m4-x-context-g60").mkdir(parents=True)

    with pytest.raises(ValueError, match="m4-x-context-g60"):
        build.context_plans(paths, ["x"])
    assert not list(paths.plans_root.glob("*-context-g*.json"))


def test_cached_chat_reads_a_known_bare_reply_as_its_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = _FakeServer("false")
    monkeypatch.setattr(llm.httpx, "post", server.post)
    meaning = {"answer": "", "ok": False, "kind": "a", "frame_s": -1}
    prompt = llm.Prompt(prompt_id="p", version=1, system="s", schema=SCHEMA, bare_replies={"false": meaning})
    chat = llm.CachedChat(llm.ChatModel("http://x", "m", "rev"), tmp_path)

    fresh = chat.ask(prompt, "q")
    cached = chat.ask(prompt, "q")

    assert fresh.output == cached.output == meaning
    assert fresh.reply_error is None and fresh.provenance()["bare_reply"] == "false"
    assert cached.cached and len(server.calls) == 1
    assert chat.ask(PROMPT, "q", fallback=meaning).reply_error  # same cache key, prompt without the table
