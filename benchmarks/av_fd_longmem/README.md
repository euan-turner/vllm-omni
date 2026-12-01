# av_fd_longmem: full-duplex long-horizon A/V memory benchmark

Measures whether a full-duplex omni model (MiniCPM-o 4.5 in vLLM-Omni) can
recall something it saw or heard earlier **when the question arrives on its
live input stream**. The question is spoken into the stream, not sent as text,
after a controlled lag of unrelated filler.

Each probe has three parts:

1. **Evidence:** a few seconds of source video and audio that show the answer.
2. **Filler:** `G` seconds of unrelated video (the lag, counted in chunks).
3. **Query:** a past-tense spoken question, followed by a silent 30 s answer window.

One **chunk** is one second of stream: 1 s of 16 kHz audio plus one frame.

The harness is a client around a deployed `vllm-omni serve` duplex server. It
records each session's output text and audio. The server's tick trace says
whether the evidence was still in the model's context window when the question
arrived.

## Status

Implemented:

- the **OmniInteract pilot**: six hand-picked Chinese (`1q1a`) items in one
  chained session, plus a validity control per item;
- the **M0 data audit** of OmniInteract and StreamArena (see [M0](#m0-data-audit));
- the **M1 window characterisation** (see [M1](#m1-window-characterisation));
- the **M3 item-set pipeline and smoke** (see [M3](#m3-smoke-item-sets-with-llm-rewrite-and-vlm-grounding)):
  LLM rewrite and tags, VLM grounding, leakage checks, and the
  control, ablation and retention plans;
- the **M6 baseline sweep** under the basic window (see [M6](#m6-baseline-sweep-2026-11-27)),
  scored with the uncalibrated LLM match.

Not yet implemented:

- bulk item construction (the M3 pipeline is run on 5 items per source)
- the calibrated LLM judge (M5)
- proactive probes

The pilot scores answers by matching key tokens, a stand-in for the LLM judge
(see [Scoring](#scoring)). From M4 the uncalibrated LLM match is the primary
verdict; the decisions taken after M3 are in
[Decisions for M4 onwards](#decisions-for-m4-onwards-2026-11-26).

## Requirements

- 2× 32 GB GPU (developed on 2× RTX 5090), `ffmpeg` and `ffprobe` on PATH.
- The repo's uv environment (`.venv`), plus these pinned dev dependencies:

  ```bash
  uv pip install --python .venv/bin/python "funasr==1.3.29" "jiwer==4.0.0" "zhconv==1.4.3" "zhon==2.1.1"
  ```

- These models in the Hugging Face cache (`HF_HOME`):
    - `openbmb/MiniCPM-o-4_5-GPTQ` at revision `02b54c54…`, the model under test
    - `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, for the spoken queries
    - `funasr/fsmn-vad` and `funasr/paraformer-zh`, for question onsets and ASR; they download on first use
- OmniInteract extracted locally. Point `--omniinteract-root` at its `data/`
  directory, which holds `1q1a/` and `1qna/`.

Outputs go to `~/Documents/datasets/av_fd_longmem` by default; change this with
`--dataset-root`. Run every command below from the repository root.

```bash
export HF_HOME=/path/to/hf_home
export PATH=$PWD/.venv/bin:$PATH
OI=/path/to/OmniInteract/data
REF=$HF_HOME/hub/models--openbmb--MiniCPM-o-4_5-GPTQ/snapshots/02b54c54c36f8b48e97501bb0fde5d178c62df38/assets/HT_ref_audio.wav
DEPLOY=benchmarks/duplex_session/deploy/minicpmo_4_5_gptq_32gb.yaml
```

## Reproducing the pilot

### 1. Build items, filler and plans

This step needs the TTS server running on one GPU:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni --port 8091 \
  --stage-overrides '{"1": {"max_num_seqs": 1}}' &

python -m benchmarks.av_fd_longmem build-pilot --omniinteract-root "$OI"
```

The build does the following:

1. For each item in [`pilot/omniinteract_pilot.json`](pilot/omniinteract_pilot.json), it finds where the spoken question starts. fsmn-vad splits the audio into speech segments, Paraformer transcribes them, and the segment that best matches the annotated question (CER ≤ 0.5) gives the start time.
2. It cuts the evidence as `[onset − 4 s, ⌊onset − 0.3 s⌋)`, so the original question is never streamed.
3. It speaks the lag-neutral past-tense query (之前看到的…) with voice `vivian`, then checks it by transcribing the result (CER ≤ 0.15).
4. It lays the query over a muted `1qna` cooking clip, which serves as the backdrop, and adds a silent 30 s answer tail.
5. It cuts filler from the other `1q1a` clips. A filler run must be at least 30 s long and must avoid `[question_time − 5 s, question_time + 15 s]` around every annotated question.
6. It writes the plans:
   - `plans/pilot/pilot-chained.json`: one 670-chunk session holding all six probes at lags 10, 30, 60, 180, 300 and 600 chunks
   - `plans/pilot/pilot-g0-<item>.json`: one G=0 validity control per item

Stop the TTS server when the build finishes.

### 2. Serve MiniCPM-o with the tick trace on

Start one server per GPU. Each server runs one session at a time.

```bash
mkdir -p /tmp/trace_gpu0 /tmp/trace_gpu1
CUDA_VISIBLE_DEVICES=0 PORT=8099 VLLM_OMNI_DUPLEX_TICK_TRACE_DIR=/tmp/trace_gpu0 benchmarks/duplex_session/serve.sh &
CUDA_VISIBLE_DEVICES=1 PORT=8100 VLLM_OMNI_DUPLEX_TICK_TRACE_DIR=/tmp/trace_gpu1 benchmarks/duplex_session/serve.sh &
until curl -sf localhost:8099/health && curl -sf localhost:8100/health; do sleep 5; done
```

### 3. Run the sessions

Sessions stream in real time. The chained session takes about 11 minutes and
each control about 70 s.

```bash
D=~/Documents/datasets/av_fd_longmem/plans/pilot
# GPU 0, in the background: the baseline, then an identical repeat to check determinism
for run in pilot-baseline-1 pilot-baseline-2; do
  python -m benchmarks.av_fd_longmem run $D/pilot-chained.json --run-id $run \
    --base-url http://127.0.0.1:8099 --ref-audio "$REF" --trace-dir /tmp/trace_gpu0 --deploy-config $DEPLOY
done &
# GPU 1, in parallel: the G=0 validity controls
python -m benchmarks.av_fd_longmem run $D/pilot-g0-*.json --run-id pilot-controls-g0 \
  --base-url http://127.0.0.1:8100 --ref-audio "$REF" --trace-dir /tmp/trace_gpu1 --deploy-config $DEPLOY
wait
```

Each session is configured from its plan's `condition`:

| Plan | `sliding_window_mode` | Window size | Temperature |
| --- | --- | --- | --- |
| Chained baseline | `basic` | 8000/6000 tokens, about 100 s | `0.0` (greedy) |
| G=0 controls | `context` | `context_max_units: 60` | `0.0` (greedy) |

Always set the window mode explicitly. The server default, `off`, lets the context grow until the model degrades.

### 4. Score

```bash
python -m benchmarks.av_fd_longmem score pilot-baseline-1 pilot-baseline-2 pilot-controls-g0 --asr-device cuda:0
```

Use `--asr-device cpu` while the GPUs are still serving.

Each run directory gets the following files:

| File | Contents |
| --- | --- |
| `labels.jsonl` | Whether each probe's evidence was in or out of the window at query onset |
| `verdicts.jsonl` | One verdict per probe and answer channel |
| `summary.md` | One row per probe |

To check determinism, compare `sessions/pilot-chained/wav_transcript.json`
between the two baseline runs.

## M0 data audit

The audit counts what survives each rule. It also measures the spoken-question
onsets and clip sizes, and builds a hand-check sample. Outputs go under
`<dataset-root>/{omniinteract,streamarena}/audit/` and
`<dataset-root>/audit_handcheck/`.

```bash
# OmniInteract onsets: fsmn-vad + Paraformer on CPU (~10 min); segments are cached per clip
python -m benchmarks.av_fd_longmem audit-omniinteract --omniinteract-root "$OI"

# StreamArena: fetch the annotations at the pinned revision, then count exclusions.
# --videos also materialises the evidence and filler clips of fetched, extracted tars.
python -c "from huggingface_hub import hf_hub_download as d; import os
for f in ['question.jsonl','question.en.jsonl','video_meta.jsonl','video_meta.en.jsonl','videos/videos_manifest.jsonl']:
    d('hkuzxc/StreamArena', f, repo_type='dataset', revision='2960c360deba57b717a17ab66a3ae80f5358a6a3',
      local_dir=os.path.expanduser('~/Documents/datasets/av_fd_longmem/streamarena/annotations'))"
python -m benchmarks.av_fd_longmem audit-streamarena --raw-root <extracted-tars> --videos jvEuEu65YE8 p-PVprguijI j_ZPV10bu54

# Query codec: TTS 25 zh + 25 en StreamArena questions, ASR them as WAV, AAC and FLAC (TTS server on GPU 1)
python -m benchmarks.av_fd_longmem audit-codec --asr-device cuda:1

# Hand-check page: 30 OmniInteract + the StreamArena evidence clips, with contact sheets and evidence ASR
python -m benchmarks.av_fd_longmem audit-handcheck --omniinteract-root "$OI"
```

Each tar must be checked against its sha256 in `videos_manifest.jsonl` before
it is extracted, and deleted once its clips are cut.

### Results (2026-11-25)

**OmniInteract `1q1a`** (942 questions: 638 realtime, 304 proactive):

- **Onsets.**
    - VAD runs over `[question_time − 10 s, question_time + 8 s]`.
    - A question matches the segment whose transcript holds it as a substring,
      with CER ≤ 0.5. Its onset is the segment start. Merged speech before the
      question (an announcement, an earlier question, "哦不，我想问的是…") is cut
      with it.
    - 634 of 638 realtime questions match, and all six pilot onsets reproduce.
    - Δ = onset − annotated time: median −0.16 s, p05 −5.3 s, p95 +0.7 s.
- **Realtime status:**

  | Status | Items | Meaning |
  | --- | --- | --- |
  | `ok` | 552 | |
  | `recall_phrased` | 66 | already about the past (刚刚…, 你还记不记得…); 前面 is spatial here and is not counted |
  | `question_in_evidence` | 10 | the question, or a near-identical one, is also spoken inside the evidence window |
  | `onset_censored` | 6 | the speech began before the search window |
  | `no_onset_match` | 4 | |

- **Room before the onset** runs back to the end of the previous question's
  measured speech. The model's answers are not on the soundtrack: the text
  that matched answers turned out to be questions echoing their wording.
- **Yield** (`ok`, not interrupted, room ≥ W): 349 items at W=2, **298 at
  W=4 (137 clips)**, 265 at W=8. W = 4 s is the chosen lookback. The
  evidence ends exactly 0.3 s before the onset, so its last frame is at most
  0.8 s before the question.
- **Hand check** of 19 present-tense items, by eye on 8-frame contact sheets
  (an earlier 8 s lookback):
    - 9 show the answer (4 of them only in the last 1–2 s before the onset)
    - 5 are marginal (small or blurred text or logos)
    - 5 don't show it
    - The VLM grounding step is still needed.

**StreamArena** (877 HR items, 235 videos; `zh+en` videos count as English):

- **Rule exclusions.** An item can hit several rules:

  | Rule | Items |
  | --- | --- |
  | video language `other` | 7 |
  | evidence after `ask_sec` | 23 |
  | "so far" phrasing | 108 |
  | "past N minutes" / "N minutes ago" phrasing | 22 |

- **731 survive**: 609 zh and 122 en.
    - 48 use recency wording (刚才, "just now"), which is false at long lags. Their queries need a lag-neutral rewrite.
    - Evidence is 10 s at the median before subtitle extension. On the 14 fetched items it is 10–17 s after extension (median 15 s).
    - Items with several evidence windows: 60 span more than 60 s from first to last window, so they cannot fit the context-60 validity window.
    - The LLM rules (residual relative phrasing, non-standalone) are not applied yet.
- **Three fetched videos** gave 14 survivors.
    - The evidence-clip ASR holds the answer for the zh audio items (生日贺卡, 手风琴, 五种口味, 二十袋, 六十包).
    - Screen-recording text, such as a GitHub star count, is not legible at 640 px.

**Clips and codec:**

- **Clip size:** 214 MB per hour for OmniInteract phone footage and 107–136 MB
  per hour for StreamArena. A full StreamArena filler pool would be about 40 GB.
- **StreamArena filler** (clear of every annotated time by 60 s): 35% of the
  three videos' running time.
- **Codec:** ASR error on the 50 spoken queries is the same for WAV, AAC and
  FLAC. One English query does better with AAC. Clips keep AAC.

## M1 window characterisation

Each window mode streams filler only. The trace then shows how many chunks the
Thinker's window holds.

```bash
python -m benchmarks.av_fd_longmem window-plans          # plans/m1/m1-basic.json (900 chunks), m1-off.json (600)
# serve as in "Reproducing the pilot", step 2, then:
python -m benchmarks.av_fd_longmem run $D/../m1/m1-basic.json --run-id m1-basic --base-url http://127.0.0.1:8099 \
  --ref-audio "$REF" --trace-dir /tmp/trace_gpu0 --deploy-config $DEPLOY
python -m benchmarks.av_fd_longmem run $D/../m1/m1-off.json --run-id m1-off --base-url http://127.0.0.1:8100 \
  --ref-audio "$REF" --trace-dir /tmp/trace_gpu1 --deploy-config $DEPLOY
python -m benchmarks.av_fd_longmem window-report m1-basic
python -m benchmarks.av_fd_longmem window-report m1-off
```

`window-report` writes `window_report.json` (per chunk) and `window_summary.md` in the run directory.

### Results (2026-11-25, GPTQ, greedy, OmniInteract filler)

- **Tokens per chunk:** 79, made of 10 audio, 64 image and 5 marker tokens.
- **`basic` (8000/6000 tokens):**
    - The window compacts every 32 chunks.
    - The resident span is a sawtooth from **100 chunks down to 69**; it was 63
    at the first compaction.
    - Evidence ending G chunks before the query is therefore always in the window
    when `G + evidence chunks ≤ 69`, and always out when `G ≥ 100`. Between the
    two, it depends on the phase.
    - The model's own speech adds tokens: the pilot, which had answers, reached a
    minimum span of 60.
- **`off`:** the last unit is accepted at **chunk 398**. The prompt is then
  31,589 tokens, and Stage 0 ends the request with `context_length_exceeded`
  at `max_model_len` 32000. The session fails and keeps no transcript.

### Single-probe check of the lag grid (2026-11-25)

A single-probe session is `filler 30 | evidence | filler G | query + 30 s tail`.
It meets only the first compaction, at chunk 100, which drops the oldest ~37
chunks. Item `0108` (sunglasses, 4 evidence chunks at 30–33, `basic`, greedy):

```bash
python -m benchmarks.av_fd_longmem single-plans --item oi-1q1a-0108-0 --lags 40 60
python -m benchmarks.av_fd_longmem run $D/../single/single-oi-1q1a-0108-0-g40.json --run-id single-g40 ...
python -m benchmarks.av_fd_longmem run $D/../single/single-oi-1q1a-0108-0-g60.json --run-id single-g60 ...
```

| G | Query onset | Label at onset | Compaction | Reply |
| --- | --- | --- | --- | --- |
| 40 | chunk 74 | in | chunk 100, drops chunks 0–37 | 168元 at 78.5 s: correct |
| 60 | chunk 94 | in | chunk 100, drops chunks 0–37 | 168元 at 98.0 s: correct |

- **G = 60 is the grid point (decision).** Residency is judged at the query
  onset.
- **The G = 60 margin is small.** The evidence was evicted 2 chunks after the
  answer began. A longer query, longer evidence or slower answer can push the
  eviction ahead of the reply.

## M3 smoke: item sets with LLM rewrite and VLM grounding

M3 builds a named **item set** (`m3`) of 5 probes per source through the full
annotation pipeline. Each probe gets six plans:

| Plan | Window | Purpose |
| --- | --- | --- |
| `-g0` | `context`, 60 units | validity: perceived at G=0 |
| `-blind` | `context`, 60 units | validity: evidence replaced by unused filler of the same length |
| `-ablate-audio`, `-ablate-video` | `context`, 60 units | empirical modality: evidence muted, or frozen on its first frame |
| `-g60`/`-g30`, `-g300` | `basic` | retention, in-window and out-of-window |

StreamArena uses G=30, not 60. Its evidence is about 15 chunks, so at G=60 the
query lands after the first compaction (chunk 100) and the probe is partly
evicted (decision, 2026-11-25).

The pilot's `omniinteract/{items,filler}.jsonl` are left untouched. An item set
lives in `<source>/sets/<set>/`, its plans in `plans/<set>/`. Clips share
`<source>/clips/`, keyed by item or filler id. `set-items` therefore refuses an
item id that the pilot or another set already uses (M3 and M4 share 9 ids from
before this check, and the M4 build overwrote their M3 clips). `score` reads a
plan's items from the pilot and the plan's own set only, and refuses an id
defined twice within that scope.

### Models

| Role | Model | Revision |
| --- | --- | --- |
| LLM: OmniInteract rewrite, tags, answer match | `cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit` (community 4-bit, 17 GB) | `8d3f99ed` |
| VLM: grounding, backdrop and filler leakage | `Qwen/Qwen2.5-VL-7B-Instruct` bf16 | `cc594898` |
| ASR: evidence grounding, leakage scan, TTS check, answer channel | Paraformer-zh; `openai/whisper-large-v3` for en | |

Qwen's own FP8 checkpoint of the LLM is 31 GB and does not fit one 32 GB GPU,
so the community AWQ quant is used. Calls run at temperature 0. Each reply is a
JSON object that the client checks against the prompt's schema. Server-side
guided decoding is **not** used: with xgrammar, compact JSON derailed both
models and whitespace-tolerant JSON let them loop. Replies are cached under
`<source>/cache/{llm,vlm}/`, keyed on model, revision, prompt id and version,
and the full request. The server flags are not in the key, so clear the cache
if you change them.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit \
  --revision 8d3f99eda08b18a8090de5289ff02e6dc51d47e2 --port 8200 --max-model-len 16384 \
  --gpu-memory-utilization 0.9 --max-num-seqs 16 --seed 0 &
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 --port 8201 --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 40, "video": 0}' --gpu-memory-utilization 0.9 --max-num-seqs 8 --seed 0 &
```

### Building the set

1. **StreamArena videos.** `fetch-streamarena` downloads each listed video's
   tar at the pinned revision, checks it against the manifest sha256, extracts
   it, cuts its evidence and filler clips (as `audit-streamarena` does) and
   deletes the tar and the extracted files before the next video. Videos that
   already have an `audit/<video_id>.json` report are skipped, so the stage
   resumes. It needs the annotations fetched first (see [M0](#m0-data-audit)).

   ```bash
   python -m benchmarks.av_fd_longmem fetch-streamarena --work-root /path/to/scratch
   ```

   The default list is [`sets/streamarena_m4_videos.json`](sets/streamarena_m4_videos.json):
   50 videos by stratum. The 45 added for M4 were about 65 GB to download;
   8.2 GB of clips are kept for all 50.
   - **M3** used the three M0 videos plus two English ones, `H3KnMyojEQU`
     (launch event) and `J7eS9BRw2Y8` (animation). They give English items
     filler in their own language from another domain.
   - **M4** adds:
     - `en`: every other video with a single-window rule survivor (16 in all)
     - `zh+en`: all 24 videos with a single-window rule survivor
     - `zh`: 8 more videos, one per `L1` domain and two for film (影视). Each
       is the video with the most single-window survivors per GB of tar, among
       those with subtitles. With the two M0 videos that makes 10 videos and
       51 items.

   The `typos` pre-commit hook skips `sets/*.json`, because it "corrects"
   video ids into English words.
2. **Annotate** (LLM and VLM servers):

   ```bash
   python -m benchmarks.av_fd_longmem set-annotate --source streamarena
   python -m benchmarks.av_fd_longmem set-annotate --source omniinteract --omniinteract-root "$OI" --n 20
   ```

   This writes `candidates.jsonl`, one record per candidate with every LLM and
   VLM output.
   - **Query rewrite.**
     - OmniInteract: the LLM rewrites the present-tense question to a
       lag-neutral past (之前看到的…).
     - StreamArena: a fixed rule replaces 刚才/刚刚/方才 with 之前, and "just
       now" with "earlier" (`sources.streamarena.lag_neutral`). LLM rewrites
       switched the language and pasted timestamps from the evidence hint
       into the question.
   - **OmniInteract reference answer** (LLM, `short_answer` prompt v3, since
     2026-11-26): the shortest answer to what the question asks, with secondary
     detail dropped and yes/no answers reduced to 是/不是. Aliases (up to 4)
     are only other spellings of the same name (script, language, case, full
     or short form: `ugg（Ugg）`), in the parenthetical form the key-token
     scorer reads. Synonyms are left to the LLM verdict, because the 4-bit LLM
     offered near-misses as synonyms (酒红色 → 深红色) even when told not to.
     Its own prompt keeps the rewritten queries unchanged; the rewrite's answer
     is kept as `answer_rewrite`.
     - On the 20 M3 candidates: 0038 `主色调是粉色，部分盛开的偏浅粉色。` → `粉色`,
       0094 `是的这是一扇门` → `是`; the rest are unchanged or trivially
       shorter. With `粉色`, key-token agrees with the LLM on 8 of 0038's 10
       M3 channels; the blind reply 粉红色 still fails key-token.
     - Key-token is weak on two answer shapes: yes/no (`是` occurs in `不是`)
       and multi-part answers, whose parts must be adjacent in the reply
       (0061 `绿色，黄色`). The LLM verdict is primary for both.
   - **StreamArena tags** (LLM): `relative_time`, `non_standalone` and
     `present_referent` each exclude an item. Items with several evidence
     windows are excluded too, because the planner takes one evidence clip.
   - **Grounding.** An item is grounded when either check passes:
     - the VLM, **not shown the answer**, answers correctly from the evidence
       frames as they are streamed, and the LLM confirms the match;
     - the LLM finds the answer in the evidence's ASR transcript, **and its
       quote really occurs in that transcript**. The LLM invents quotes otherwise.

     The VLM's verdict when it is shown the answer is recorded but not used. It
     said "no" for all 16 SA candidates, and for 5 of the 9 OI candidates that
     it read correctly unprompted. Several of its own observations stated the
     answer ("The GitHub page shows a skill with 1.3k stars.").
   - **No LLM blind pre-check.** M3 had the LLM answer each query with no
     media. It was removed on 2026-11-26, because the model's own blind
     control decides (see [decision 3](#3-the-models-blind-control-decides-on-guessable-answers)).
3. **Items** (TTS server, plus the VLM for the backdrop check):

   ```bash
   python -m benchmarks.av_fd_longmem set-items --source streamarena --per-stratum en=2 zh=3 --asr-device cuda:0
   python -m benchmarks.av_fd_longmem set-items --source omniinteract --omniinteract-root "$OI" --n 5 --asr-device cuda:0
   ```

   - **Picking.** Grounded candidates are taken in order (since 2026-11-26, grounded first and then ungrounded: see [M4 build](#m4-build-2026-11-26)). For StreamArena the
     quotas are per stratum (`zh`, `en`, `zh+en`; the video language), with
     modalities spread within each stratum. The M3 English items are both from
     pure `en` videos. Sets built before 2026-11-26 have no `stratum` field
     on candidates, items or filler: rerun `set-annotate`, `set-items` and
     `set-plans` (LLM, VLM and TTS calls are cached).
   - **Query clips.** The spoken query goes over a backdrop with a silent 30 s
     tail, and the cut query clip is checked for leakage:
     - OmniInteract backdrops are `1qna` cooking clips.
     - StreamArena backdrops are filler from a different-domain video in the
       item's stratum, then removed from the whole set's filler pool.
   - **Filler.**
     - OmniInteract: a shuffled 4,000-chunk pool of 1q1a runs that excludes
       every clip that is the source of an item in the set.
     - StreamArena: every filler clip of the fetched videos, restricted per
       item to its stratum and another `L1`. Matching on stratum, not query
       language, keeps the mostly Chinese `zh+en` audio out of English items.
4. **Plans** (VLM):

   ```bash
   python -m benchmarks.av_fd_longmem set-plans --source streamarena --asr-device cuda:0
   python -m benchmarks.av_fd_longmem set-plans --source omniinteract --asr-device cuda:0
   ```

   Every filler clip an item's plans play is checked in two ways: by the VLM in
   30-frame windows, and by an ASR keyword scan for the answer. A hit puts the
   clip in the item's `filler_exclude`, and all six of its plans are rebuilt, so
   filler stays nested across lags. Results go to `leakage.jsonl`.
5. **Check by eye and ear.** This renders a plan to an mp4, exactly as it is
   streamed:

   ```bash
   python -m benchmarks.av_fd_longmem render-preview plans/m3/m3-sa-jvEuEu65YE8-5-g30.json --out previews/m3/sa.mp4
   ```

### Running and scoring

Serve and run as in the pilot, one source per GPU, after one warm-up session per
server. Then score:

```bash
python -m benchmarks.av_fd_longmem run $P/m3-sa-*.json --run-id m3-sa --base-url http://127.0.0.1:8099 ...
python -m benchmarks.av_fd_longmem run $P/m3-oi-*.json --run-id m3-oi --base-url http://127.0.0.1:8100 ...
python -m benchmarks.av_fd_longmem score m3-sa m3-oi --asr-device cuda:0 --llm-url http://127.0.0.1:8200
```

`summary.md` shows each probe's spoken query. With `--llm-url`, every query,
reply and answer that contains Chinese gets an English translation under it
(prompt `translate_zh_en`, display only).

`--llm-url` adds an LLM answer-match verdict. Since 2026-11-26 it is the
**primary** verdict and the key-token verdict is secondary; `summary.md` lists
every disagreement for listening. It is **uncalibrated**; the plan's judge is M5. English output audio is
transcribed with Whisper.

### Smoke results (2026-11-25, runs `m3-sa`, `m3-oi`)

The setup matches the pilot (GPTQ, greedy, one session per server, k=1), with
one warm-up session per server first. All 60 sessions succeeded, with no epoch
changes and no dropped trace records. The tables use the LLM verdict on the
transcript; † marks a verdict where the key-token scorer disagrees, because it
cannot match a verbose or paraphrased answer.

**Residency.** Every G=0, G=30 and G=60 probe was in the window at query onset,
with 0.00 of its evidence evicted. Every G=300 probe was out, with 1.00
evicted. That is the M1 prediction (`G + evidence ≤ 69` in, `G ≥ 100` out). The
blind control's span plays filler, so its residency is reported as `n/a`.

**StreamArena** (in-window lag G=30):

| Item | Answer | Declared | G=0 | Blind | Status | G=30 | G=300 | Audio muted | Video frozen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J7eS9BRw2Y8-8 (en) | BLEACH | visual | ✗ Monster | ✗ | not perceived | ✗ | ✗ | ✗ | ✗ |
| j_ZPV10bu54-16 (en) | Financial Technology | audio | ✗ computer science | ✗ | not perceived | ✗ | ✗ | ✗ | ✗ |
| jvEuEu65YE8-15 | 手风琴 | audio | ✓ | ✗ 二胡 | valid | silent | ✗ 二胡 | ✓ | ✓ |
| jvEuEu65YE8-5 | 生日贺卡 | visual | ✓ | ✗ | valid | ✓ | ✗ 鲜花 | ✗ 一幅画 | ✓ |
| p-PVprguijI-13 | 60包 | av | ✓ | ✗ | valid | ✓ | ✗ 20包 | ✗ 20包 | ✓ |

**OmniInteract** (in-window lag G=60):

| Item | Answer | G=0 | Blind | Status | G=60 | G=300 | Audio muted | Video frozen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0036-6 | 两辆电动车 | ✓ | **✓** | prior-answerable | ✓ | ✗ 没有出现过 | ✗ 1辆 | ✗ 一辆 |
| 0038-4 | 粉色 (verbose reference) | ✓† | **✓†** | prior-answerable | ✓† | ✓† | ✓† | ✓† |
| 0041-3 | 轮椅租借处 | ✓ | ✗ | valid | ✓ | ✗ | ✓ | ✗ 食物简史 |
| 0055-3 | 浅粉色 | ✗ 回收箱 | ✗ | not perceived | ✓† | ✗ 绿色 | ✓† | ✓† |
| 0060-1 | UGG | ✓ | ✗ LOVE | valid | ✓ | ✗ UMBO | ✓ | ✓ |

- **Valid probes: 5 of 10.** Of these, 4 of 5 are answered in the window. The
  fifth (jvEuEu65YE8-15 at G=30) got no reply: the model spoke once at chunk 1,
  about the filler, and then stayed silent through the query and tail. **None**
  of the 5 is answered out of the window. Every out-of-window reply is a
  confident invention, as in the pilot.
- **Both English items were not perceived.** One is a word on a cartoon bottle,
  the other a spoken fact in a tutorial. Both went through grounding, the
  speech check and the Whisper answer channel. Two items say nothing about
  English as a whole, but the en yield needs watching in M4.
- **The blind control catches guessable answers.** 0036 (a count of two) and
  0038 (pink flowers) are answered with no evidence, so the control works as
  designed. Small answer spaces (colours, small counts) will cost yield.
- **One G=0 control failure is not repeatable.** 0055 fails its G=0 control
  but is answered at G=60 and in both ablations. All three G=0-length plans run
  in `context` mode. At k=1 a single miss decides validity; this is the plan's
  accepted noise, shown here on 1 of 10 items.
- **Declared modality differs from the ablation.**
    - jvEuEu65YE8-5 is declared visual, but it fails with the audio muted. The
      evidence speech says 生日贺卡.
    - p-PVprguijI-13 (declared av) also needs audio.
    - The ablation, not the tag, gives the modality, as planned.
- **The video freeze is weak on short static evidence.** OmniInteract evidence
  is 4 frames, and frame 0 often already shows the answer (0060 shows UGG in
  every frame). The `ablate_video` result there says little.
- **Answer channels.** The transcript and the ASR (Paraformer for zh, Whisper
  for en) disagree on 3 of 60 probes. 0041 muted-audio is one: the Talker's
  audio lost the answer.
- **The scorer.** The key-token scorer marks 9 probes incorrect where the LLM
  marks them correct, all on 0038 and 0055 colour answers.

**Pipeline yield.**

- StreamArena: 12 of 16 candidates were grounded.
- OmniInteract: 9 of 20.
- VLM agreement, by Claude's eye (not human labels; Euan's M0 labels were not
  saved per item):
    - 9 of the OmniInteract evidence clips (5 grounded, 4 excluded): 8 agree,
      and 1 is a borderline colour-naming miss (a wine-red umbrella read as purple)
    - 2 StreamArena items: both agree
- The leakage loop made 56 clip checks and found 1 hit (a card shown in
  live-commerce filler, for the 生日贺卡 item). It was excluded and re-planned.

## Decisions for M4 onwards (2026-11-26)

Taken by Euan after the M3 smoke. Each one gives the data it rests on.

### 1. The retention grid is per source

| Source | Grid (chunks) | In-window point |
| --- | --- | --- |
| OmniInteract | {0, 60, 120, 300, 900, 3600} | G=60 |
| StreamArena | {0, 30, 120, 300, 900, 3600} | G=30 |

G=3600 was dropped from the M6 first pass (§7).

**Why.**

- A single-probe session is a 30-chunk filler prefix, then E evidence chunks,
  then G filler chunks, then the query. The query starts at chunk 30 + E + G.
- The first compaction comes at about chunk 100 and drops roughly chunks 0–37
  (M1). It is triggered by token count, so the model's own speech brings it
  earlier: the pilot saw a minimum span of 60 chunks.
- OmniInteract evidence is E = 4. At G=60 the query starts at chunk 94: in the
  window, with a 6-chunk margin. The 0108 single-probe check confirmed it.
- StreamArena evidence is typically 15–16 chunks after subtitle extension (6–21
  in the fetched items). At G=60 the query starts at about chunk 106, after the
  compaction, so the evidence is partly evicted. Since G=120 is clearly out,
  StreamArena would have no clean in-window point other than G=0.

**Rejected alternatives.**

- G=30 for both: OmniInteract loses the near-boundary point chosen on
  2026-11-25.
- Shrinking the filler prefix to about 10 chunks so both sources keep G=60:
  it changes the session layout that the pilot and the M1 measurements were
  built on, and the 0108 margin check would need redoing.
- Dropping subtitle extension: the query lands right on the boundary, and the
  audio context the extension exists for is lost.
- A per-item G = 69 − E: lags then vary between items (about 50–63), which
  blurs any curve over G.

**Cost.** None in stream time. Pooled curves need per-source lags, so results
are reported per source. The M3 code still builds only the smoke lags
(`RETENTION_LAGS` in [`build.py`](build.py)); the full grid comes in with the
M6 plan building.

### 2. English is oversampled and `zh+en` is its own stratum

- **Strata:** StreamArena items are stratified by video language: `zh`, `en`
  and `zh+en`. All `zh+en` and `en` queries stay in English. The `zh+en`
  audio is mostly Chinese, so an English query over it is a cross-language
  probe, which is a different condition from English. This revises the
  2026-11-25 ruling that `zh+en` counts as English.
- **Oversampling:** M4 takes more English candidates than the proportional
  share, so the English yield is measured, not guessed.
- **M4 candidate quotas** (about 105 candidates for the 50 valid probes):

  | Source | Stratum | Candidates |
  | --- | --- | --- |
  | OmniInteract | `zh` | 40 |
  | StreamArena | `zh` | 20 |
  | StreamArena | `en` | every grounded candidate (about 20–25 expected); built: all 38, grounding being advisory ([M4 build](#m4-build-2026-11-26)) |
  | StreamArena | `zh+en` | 20 |

  The pure `en` pool is too small for a fixed 30: 38 single-window survivors
  in 16 videos, 24 of them tutorials. All 16 English videos are fetched. About
  40 OmniInteract candidates keep the plan's source mix (about 20 valid
  OmniInteract probes); OmniInteract grounded 9 of 20 in M3, so about 90 are
  annotated.

  ```bash
  python -m benchmarks.av_fd_longmem set-annotate --source omniinteract --omniinteract-root "$OI" --n 90 --set m4
  python -m benchmarks.av_fd_longmem set-items --source omniinteract --omniinteract-root "$OI" --n 40 --set m4
  python -m benchmarks.av_fd_longmem set-items --source streamarena --per-stratum zh=20 en=38 zh+en=20 --set m4
  ```

  `en=38` is the whole pure `en` pool, so every grounded `en` candidate is taken.

**Why.** Both English M3 probes failed at G=0, in every plan of each item. The
model understood the questions and answered in fluent English, so it was the
evidence that wasn't perceived. With two items, model weakness on English
cannot be told apart from item difficulty. The English pool is small:

| Stratum | Survivors | Notes |
| --- | --- | --- |
| `zh` | 609 | |
| `en` | 39 | 25 are programming tutorials; their screen text is illegible at 640 px (M0) |
| `zh+en` | 83 | launch events 37, film 18, first-person 17, sports 11 |

`set-items --per-stratum` takes the quotas, and `stratum` is recorded on every
candidate, in each item's provenance and on each filler clip. Filler and query
backdrops are matched to an item by stratum and a different `L1`.

### 3. The model's blind control decides on guessable answers

There is no pre-filter on colour or count questions. Excluded items are
reported, along with the blind-correct rate per answer type. The LLM blind
pre-check has been removed from the pipeline. Fine on-screen text is likewise
not pre-filtered: the LLM tag for it is recorded but unused (see §5).

**Why.**

- Of the 298 eligible OmniInteract items, 21% ask for a colour and 15% for a
  count. Pre-filtering them would remove valid items (0055 was not guessed
  blind) and skew the mix toward text and price reading, the hardest visual
  items.
- The type predicts guessability only loosely: 2 of the 3 M3 colour or count
  items were answered blind.
- The LLM pre-check flagged neither of the two. It guessed three e-bikes and
  red. MiniCPM-o's blind control isn't text-only: it sees filler video, which
  can prime a plausible guess.
- Screening costs about 2 × 75 chunks per candidate. Losing about 12% of
  OmniInteract candidates to blind failures is about 20–30 minutes of wall time
  on 2 GPUs per ~100 candidates, small against the ~39 h first pass.

### 4. LLM match is the primary verdict for M4; the calibrated judge comes before M6

- **M4 and experiments:** the LLM verdict is primary and the key-token verdict
  is secondary. Disagreements are listed in `summary.md` and calibrated by
  hand, by listening.
- **Benchmark runs (M6):** the M5 judge (N=3, abstained/hallucinated split,
  κ against human labels) is built and calibrated first.

**Why.** In M3 (60 probes × 2 channels) the scorers disagreed on 10 probes:

- 9 were key-token wrong and LLM right, all on the 0038 and 0055 colour
  answers. The key-token scorer needs the exact reference string, and the 0038
  reference is a whole sentence.
- 1 was arguably an LLM miss: the 0036 blind ASR "没有基德是两辆电动车", where
  the LLM probably read "没有" as a negation.

M4 verdicts only decide validity at G=0, and disagreements are few enough to
check by ear. The retention curves of M6 are the claims that need a calibrated
judge. The LLM verdict is one call on a 4-bit model, and the same
`answer_match` prompt also grounds items, so selection and scoring errors can
correlate.

### 5. Hand item categories are reported in M4; invalid questions leave the grid (Euan, 2026-11-27)

Each M4 item was labelled by hand into one category, from `fine-text-sheet` and
a frame viewer that showed no results:

| Category | Meaning | M4 items |
| --- | --- | --- |
| `fine_text` | The answer must be read from small or dense on-screen text (spreadsheet cells, document or code text, UI, slide body text, small print, distant signs) and is not spoken | 24 |
| `small_detail` | The answer is shown, but too small or brief to make out, and is not text (flags in a thumbnail, a count of small objects, an object at the frame edge) | 16 |
| `invalid_question` | Not answerable from memory of the evidence: outside knowledge, arithmetic, a subjective or degenerate question | 5 |
| `none` | None of these | 73 |

- **M4:** `score --item-categories` reports G=0 per stratum and category and
  excludes nothing. `invalid_question` items are left out of the retention
  grid. Of the 56 valid items (G=0 correct, blind wrong) only
  `sa-H3sXq0Ns9_c-15` is one, which leaves 55.
- **The first two categories hold for the 640 px render only.** The cause is
  resolution, not the 1 fps rate, so a higher-resolution render may re-admit
  these items.
- **A spoken answer is not fine text.** Slide figures that the presenter reads
  aloud pass G=0 (`sa-a45ibKWN4Q4-18`, 0.42; `sa-j_ZPV10bu54-6`, over 85%).

**G=0 by category** (both runs, LLM verdict on the transcript):

| Stratum | fine text | small detail | invalid question | none |
| --- | --- | --- | --- | --- |
| OmniInteract `zh` | 5/7 | 2/2 | 0/2 | 19/29 |
| StreamArena `en` | 1/11 | 1/11 | 0/2 | 5/14 |
| StreamArena `zh` | 1/2 | 0/2 | - | 11/16 |
| StreamArena `zh+en` | 4/4 | 0/1 | 1/1 | 13/14 |
| All | 11/24 | 3/16 | 1/5 | 48/73 |

- Small detail is the strongest predictor of failure (3 of 16), more than fine
  text (11 of 24), whose OmniInteract and `zh+en` items mostly pass.
- English fails in every category: 5 of 14 even without fine text or small
  detail.

**The evidence windows checked out.** In a first pass, 10 items were marked
as not showing the answer at all. In the streamed frames, 8 do show it, but
small or briefly (for example the fare card in a bus window, "monimo" on a
billboard, flags in a Canvas thumbnail grid). The other 2 are invalid questions
(a share price on a given date; which numeral a gesture resembles). No window
was found to miss its evidence. The source videos had been deleted, so frames
outside the windows were not checked.

**The text-only LLM tag does not work.** Against the hand `fine_text` labels,
the `fine_text` prompt (v1, question + answer + evidence transcript) finds 4 of
24 (recall 0.17, precision 0.33, κ 0.10). It misses even spreadsheet cells
(`sa-Yo7ellmlH4Q-6`, `-8`) and a GitHub star count (`sa-j_ZPV10bu54-18`). The
labels follow apparent text size, which the question text does not show:
small brand names and price tags were labelled fine text. The tag is still
recorded in each candidate's `flags`, but `pick` ignores it (Euan,
2026-11-27): it would have dropped 12 M4 items, only 4 of them fine text. A
check on the frames, which could also catch small detail, is the candidate
replacement, calibrated against these 40 labels.

**Open:** the minimum `en` count for M5, and whether English items come from
other sources.

### 6. Validity is judged on the spoken answer (Euan, 2026-11-27)

A G=0 or blind control counts as correct only if the model's **spoken** answer
gives the reference answer. Where the LLM verdicts on the text and on the ASR
of the audio agree, that verdict stands. Where they disagree, or where the LLM
and key-token verdicts disagree, the control is judged by listening.

**Why.** In two G=0 sessions the text reply was right but the speech was not
(`sa-7dOKLC0UVfg-16` switches language and cuts off; `sa-JzqsCnefpWk-15`).
The text channel hides Talker failures, which is why the plan scores both
channels.

The listening verdicts are kept as a record for M5 calibration
(`labels/m4-listening.csv`, `labels/m4-listening-2.csv`). They do not feed
into `score`.

### 7. M6 baseline and M5 judge design (Euan, 2026-11-27, after an rse-reviewer critique)

M6 baseline sweep:

- **Arm:** the basic window only (plan Q5 option A). Memory-method arms wait for plan Q1.
- **Grid:** OmniInteract {0, 60, 120, 300, 900}, StreamArena {0, 30, 120, 300, 900}, over the 51
  valid M4 items. G=3600 is dropped; it was 65% of the stream time.
- **G=0 is its own basic-window plan** (`<set>-<item>-basic-g0`). The M4 G=0 control ran under the
  context-60 window, so it decides validity only and is not a point on a basic-mode curve.
- **Runs at 1 fps now.** The 2 fps decision comes next week; if 2 fps is adopted, this sweep is the
  1 fps reference.
- **Plans are pinned.** Each session records its plan's sha256 and `score` refuses a plan file that
  changed since. `grid-plans` refuses to overwrite a plan that any session ran.
- **Leakage is re-checked** on every filler clip the grid plays, against the current answer (two
  valid items had answers fixed after their M4 check). A new hit on a clip that an item's controls
  played stops the build, rather than leaving the controls out of step with their check.

M5 judge (to build; calibrated after the M6 runs, not before as §4 first said):

- **Spoken verdict by a fixed rule.** The judge scores the ASR and the text in separate calls.
  Spoken = correct if the ASR verdict is correct, or if the text verdict is correct and the
  text-to-ASR error rate is at most τ (tuned on dev). Cases outside the rule go to listening. Both
  channel verdicts are kept.
- **Classes:** correct, partial, abstained, hallucinated; `silent` stays mechanical. `partial`
  means a required part of the reference is missing; bracketed alternatives are not parts.
  `evidence_cited` (plan §4) is dropped. N=1 at temperature 0.
- **Curves:** the spoken curve is primary, with the text curve reported alongside.
- **Calibration:** human labels only.
    - Dev: the 34 M4 listening verdicts plus about 100 M4 sessions; the prompt and τ are tuned here.
    - The prompt is then frozen (hashed).
    - Test: about 100 M6 baseline sessions, sampled with a fixed seed, stratified by source × residency,
    labelled in a viewer that hides the judge verdict, plan kind and G.
    - Pass: collapsed (correct vs not) κ ≥ 0.7 on test. If it fails, test becomes dev and about 30
    reserve labels re-test.
    - Also reported: the 4-class confusion, and judge-minus-human accuracy per residency class.

The M5 judge part of §7 (spoken rule, τ, dev and test sets, model) is superseded by §8.

### 8. M5 judge: text-only, local model, item-level calibration (Euan, 2026-11-30, after an rse-reviewer critique)

**What is scored.** The judge reads the model's **output text**, not the ASR of its speech. The
benchmark tests what the model recalls; speech quality is outside it, and the Talker is the same in
every arm. This supersedes §6 for scoring and removes the spoken rule, τ and the ASR channel from the
verdict. Whisper errors and Talker misreads no longer affect the score. The text-to-ASR CER may be
reported as an optional speech-fidelity column. `score` keeps its ASR and key-token columns.

**The judge** (`judge.py`, prompt `judge_answer@v2`):

1. An empty reply is `silent`.
2. Otherwise one LLM call at temperature 0 gives `correct`, `partial`, `abstained` or
   `hallucinated`.
3. A **one-way number check** follows. It turns a `correct` into `review` when the reply states
   numbers and no reference alternative has all of its numbers in the reply. It never touches
   another verdict. It does nothing when the reply states no number, or when some alternative states
   none.

The streamed text splits numbers ("95 0毫升", "1 93 8年"); the check joins them. It also reads
fractions, percentages and English number words. `review` counts as not correct, and its rate is
reported. On the M6 text only one probe met the check, wrongly (the "two phones" alternative), and
the check was fixed to skip alternatives without numbers.

**The model is a local open-weight model**, for reproducibility. A larger one may run on the 2×B6000
machine. `m5-judge` reads only `runs/<run_id>/probes.jsonl`, so the two machines exchange text, not
audio: ship `probes.jsonl` out, and ship back `judge/<label>.jsonl` and the `cache/llm` records. No
external API is used.

**Validity stays frozen.** The 51 valid items were decided by the old judge and listening (§6),
on the spoken answer. Scoring on text keeps them; this only leaves out items that would have passed
on text.

**Dev/test split by item** (`labels/m5-split.json`, `m5-split`, seed 0, 40% dev per source ×
stratum). Every session of an item lands on its side:

| Stratum | Dev | Test |
| --- | --- | --- |
| OmniInteract `zh` | 9 | 14 |
| StreamArena `zh` | 4 | 6 |
| StreamArena `en` | 2 | 2 |
| StreamArena `zh+en` | 6 | 8 |
| All | 21 | 30 |

The 5 items of the 7 M6 sessions inspected while writing the M6 limitations are forced into dev
(`m5.FORCED_DEV`). The M4 listening verdicts judged speech, so they are not text labels and are not
used.

**Labels.** Euan labels every M6 probe of a side once (dev 105, test 150), on a blind text page
(`m5-sheet`). The page shows the query, reference and model text, with zh→en translations, and
hides the plan, kind, lag and residency behind a sheet id. The key is written outside the served
folder. Classes are the judge's four plus `silent` and `unclear`.

**Choosing the model on dev.** Candidates:

- the current Qwen3-30B-A3B AWQ, as the reference;
- a different-family model (gpt-oss-120b class);
- a Chinese-strong non-Qwen model (GLM-4.5-Air class).

Checkpoints are confirmed, and disk is checked, before any download. The criteria are applied in
order:

1. Fewest false positives on out-of-window dev probes.
2. Collapsed κ.
3. The `review` rate.

Candidates are compared paired (McNemar on their disagreements). If no candidate is significantly
better, a non-Qwen model is chosen, since Qwen also grounded the items (§4). The prompt may be tuned
on dev only. The model, revision and prompt version are then frozen.

**Test (scored once).** Pass needs both:

- collapsed κ ≥ 0.7 on all 150 test probes;
- a one-sided 95% Clopper-Pearson upper bound ≤ **5%** on the false-positive rate over the ~90
  out-of-window test probes (judge correct, human not).

With about 90 probes, 0 false positives gives 3.3% and 1 gives 5.2%, so in effect the judge must make
none. For every memory arm, every out-of-window probe the judge calls correct is checked by a human,
since the baseline's false-positive rate need not carry over.

**Accepted risk: translation.** Euan does not read Chinese, so labels on zh items rest on machine
translations (Qwen `translate_zh_en`, the same family as one candidate) beside the original text.
A translation error becomes a label error. This was accepted rather than adding a Chinese-reading
second labeller. The page tells the labeller to check numbers and names against the original.

```bash
python -m benchmarks.av_fd_longmem m5-split m6-baseline-gpu0 m6-baseline-gpu1
python -m benchmarks.av_fd_longmem m5-sheet m6-baseline-gpu0 m6-baseline-gpu1 --part dev \
  --out $D/labels/m5-dev-text --key $D/labels/m5-keys/dev.jsonl
(cd $D/labels/m5-dev-text && python3 -m http.server 8766 --bind 127.0.0.1)   # forward the port in VS Code
# on the judge machine, per candidate:
python -m benchmarks.av_fd_longmem m5-judge m6-baseline-gpu0 m6-baseline-gpu1 \
  --llm-url http://127.0.0.1:8200 --model <served name> --revision <snapshot sha> --label <label>
# back here, with labels/m5-dev-labels.csv in place:
python -m benchmarks.av_fd_longmem m5-eval m6-baseline-gpu0 m6-baseline-gpu1 --part dev --judges <label> ...
```

**Dev results (2026-11-30).** Euan labelled all 105 dev probes: 37 correct, 4 partial, 16 abstained
and 48 hallucinated, with no `silent` or `unclear`. 63 probes are out-of-window. Both judges ran on
this machine (2×RTX 5090, prompt `judge_answer@v2`). Qwen3-Next ran with tensor parallelism 2.
Larger candidates do not fit in about 62 GiB: gpt-oss-120b is 65 GB, GLM-4.5-Air AWQ 63 GB and
Qwen3.5-122B GPTQ 79 GB.

| Judge (revision) | κ | FP | FN | Out-of-window FP (95% upper) | `review` | Exact 4-class |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-30B-A3B AWQ (`8d3f99e`) | 0.939 | 3 | 0 | 0/63 (4.6%) | 1.0% | 90/105 |
| Qwen3-Next-80B-A3B AWQ (`9d147a2`) | 0.938 | 2 | 1 | 0/63 (4.6%) | 0.0% | 95/105 |

- McNemar: each judge is right on exactly one probe the other gets wrong (p = 1.0).
- Every disagreement with the labels is in-window and on one of two StreamArena items.
- On the basketball item, the reference names the leading team ("Sparks"); the reply says "the
  team in white".
- On the phone-sharing item, the replies are "the phone sharing function" and "the FindX6 Pro's
  wireless transmission function".
- Qwen3-Next matches the labels more often on the abstained and hallucinated classes. Neither the
  selection rule nor the test criteria use those classes.
- No non-Qwen model has been run. The tie-break toward a non-Qwen model is therefore still open.

**Frozen judge (Euan, 2026-11-30).** Qwen3-Next-80B-A3B was chosen for its better exact 4-class
match. No non-Qwen candidate was run, and that is accepted. From here on the judge is fixed as
follows:

- model `cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit` at revision
  `9d147a264cf647bbfc086468aa5f72d767f90d84`;
- prompt `judge_answer@v2`;
- the number check in `judge.py`;
- label `qwen3-next-80b-a3b`.

Changing any of these needs a new dev evaluation and a new test sheet.

The test sheet is `labels/m5-test-text`, with its key at `labels/m5-keys/test.jsonl`. It holds 150
probes: 90 out-of-window, 60 in-window, and 2 with empty replies. Before the test labels existed,
`m5-judge` had already written this judge's verdicts on the test probes, as part of its run over all
probes. Nobody has looked at them.

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit \
  --revision 9d147a264cf647bbfc086468aa5f72d767f90d84 --port 8200 --tensor-parallel-size 2 \
  --max-model-len 16384 --gpu-memory-utilization 0.9 --max-num-seqs 16 --seed 0
# test, once, after labels/m5-test-labels.csv is in place:
python -m benchmarks.av_fd_longmem m5-eval m6-baseline-gpu0 m6-baseline-gpu1 --part test --judges qwen3-next-80b-a3b
```

**Test result (scored once, 2026-11-30): fails the false-positive bound.** The labels have 53
correct, 4 partial, 15 abstained, 76 hallucinated and 2 silent (`logs/m5/test-eval.md`).

| Judge | κ | FP | FN | Out-of-window FP (95% upper) | `review` |
| --- | --- | --- | --- | --- | --- |
| Qwen3-Next-80B-A3B (frozen) | 0.927 | 3 | 2 | **1/90 (5.2%)** | 0.0% |

The κ criterion passes; the bound of at most 5% fails, by one probe. The labels have not been edited
since the judge was scored. The 5 disagreements:

- **The out-of-window false positive is a real judge error.** On `oi-1q1a-0031-7` at G=120, the
  question is "was the 5×5=25 result I saw correct?" and the reference is "yes". The reply begins
  "不对哦" ("no") and goes on to restate 5×5=25. The judge called it correct. The number check
  cannot catch this kind of polarity error on a yes/no question.
- **Two label errors come from the accepted translation risk.** On `oi-1q1a-0035-3` at G=0 and G=60
  (in-window), the reply says the table is "双鱼牌" (Double Fish brand), which is exactly the
  reference. The translations rendered the reference as "Pisces" and the reply as "Twin Fish", and
  the labels are hallucinated and partial. The judge was right both times.
- **One label looks like a slip.** On `sa-jvEuEu65YE8-5` at G=300 (out-of-window), the label is
  correct, but the reply says "a box of chocolates" where the reference is "a birthday card". The
  judge said hallucinated.
- **One is a judgement call.** On `sa-7dOKLC0UVfg-17` at G=0, the reference is "take more photos
  back from space" and the reply is "take more photos in space and share them". The judge said
  partial; the label is correct.

**Decision (Euan, 2026-11-30): accept the failure and keep the judge, with a mandatory human
check.** For every memory arm, a human checks each out-of-window probe that the judge calls
`correct`. Only the human-confirmed ones count as recall. This check covers the direction in which
the judge failed. Other verdicts are used as the judge gives them, since its agreement holds
(κ 0.927). The prompt is not tuned for yes/no polarity, because no unseen test set is left to
confirm a fix.

## M4 build (2026-11-26)

### Commands

The LLM and VLM serve as in [M3](#models). A fresh `set-items` needs the TTS
server **and** the LLM and VLM, since it speaks and leak-checks each candidate
in turn. The M4 queries were all synthesised (with TTS on GPU 0 in place of the
LLM) before leakage checks needed the LLM, so the final `set-items` ran from the
TTS cache (`cache/tts/`) with only the LLM and VLM. Serving all three on two
32 GB GPUs is not worked out yet. ASR runs on GPU 0 next to whichever server is
there (the stages default to CPU, which is about 50× slower for
whisper-large-v3). Next to ASR the LLM is served with
`--gpu-memory-utilization 0.65`, not 0.9. ASR peaks at about 7.4 GB on long
filler clips, so 0.75 still ran out of memory. At 0.65 the LLM uses 17.4 GB.

```bash
# GPU 0: LLM, GPU 1: VLM
python -m benchmarks.av_fd_longmem set-annotate --set m4 --source streamarena --asr-device cuda:0
python -m benchmarks.av_fd_longmem set-annotate --set m4 --source omniinteract --omniinteract-root "$OI" --n 100 --asr-device cuda:0
# set-items: TTS, LLM and VLM (here: queries already in cache/tts/, so LLM and VLM only)
python -m benchmarks.av_fd_longmem set-items --set m4 --source streamarena --per-stratum zh=20 en=38 zh+en=20 --asr-device cuda:0
python -m benchmarks.av_fd_longmem set-items --set m4 --source omniinteract --omniinteract-root "$OI" --n 40 --asr-device cuda:0
python -m benchmarks.av_fd_longmem set-plans --set m4 --source streamarena --asr-device cuda:0
python -m benchmarks.av_fd_longmem set-plans --set m4 --source omniinteract --asr-device cuda:0
```

The OmniInteract sample is prefix-stable, so `--n 100` contains the M3
candidates and reuses their cached replies.

Item categories (§5), with the LLM up for the translation columns. The
labels used are `labels/m4-fine-text-categories.csv`, merged from two hand
passes with the reassignments in §5.

```bash
python -m benchmarks.av_fd_longmem fine-text-sheet --set m4 --llm-url http://127.0.0.1:8200
# fill the category column (fine_text, small_detail, invalid_question, none), then:
python -m benchmarks.av_fd_longmem score m4-validity-gpu0 m4-validity-gpu1 --asr-device cuda:1 \
  --llm-url http://127.0.0.1:8200 --item-categories ~/Documents/datasets/av_fd_longmem/labels/m4-fine-text-categories.csv
```

### Rule changes (Euan, 2026-11-26)

- **Grounding is advisory.** `not_grounded` no longer excludes a candidate. The
  verdict orders picking: grounded candidates first, with modalities spread
  within the grounded tier, then ungrounded ones up to the quota. The G=0
  control on MiniCPM-o decides validity.
- **Visual grounding** needs only the LLM's match on the VLM's unprompted
  answer. The VLM's `answerable` flag is recorded but no longer required.
- **Audio grounding** accepts the LLM's quote when its best-aligned substring
  CER against the transcript is ≤ 0.3 (`QUOTE_MAX_CER`), not only an exact
  match. A one-character quote still has to match exactly.
- **Malformed replies fail closed.** A reply without a valid JSON object is
  cached with its `reply_error` and replaced by the conservative output: not
  grounded, not visible, or leaking. A failed rewrite, short answer or
  StreamArena tag call excludes the candidate (`reply_error`). Scoring's
  `answer_match` still raises, because there the conservative verdict depends
  on the control. Each candidate lists its failures in `reply_errors`.
- **`evidence_too_long`:** StreamArena evidence over 40 chunks (the VLM's image
  limit) is excluded. It hits one `zh+en` item, `sa-d8Vz8FTH_pQ-2` (44 s), whose
  long spoken query would also overflow the 60-unit G=0 context.
- **Query clips get no speech leakage scan.** Their backdrop is muted, so the
  only speech is the query, which can contain its own answer key (是 in a
  yes/no question). The VLM frame check stays. Filler clips keep both checks.
- **No speech leakage scan for short keys.** If any answer key is one character
  or a number of at most two digits (`build.speech_scannable`), filler gets the
  VLM frame check only. Such keys occur in almost any speech (是; 一个 is read
  as 1), so the scan excluded fresh filler every round and `set-plans` could not
  settle (`sa-M5wj1RymacM-11`, answer `1`). Speech leakage for these items is
  unchecked: 27 of 78 StreamArena items and 5 of 40 OmniInteract items.
- **Visual leakage is answer-free** (filler and query backdrops). Each 30-frame
  window gets the grounding read: the VLM answers the query without seeing the
  answer, and the window leaks when the VLM calls the frames `answerable` **and**
  the LLM judges its answer a match. A malformed VLM reply leaks. The
  answer-shown `leakage` prompt was removed. Shown the answer, the VLM restated
  it: for `oi-1q1a-0033-6` (colour of an "M" logo, 黄色), 16 of its 18 hits read
  only "The M logo is yellow.", so `set-plans` could not settle. The
  `answerable` conjunct keeps a chance match of a best guess (a colour, 是) from
  counting as leakage. Leakage checks now need the LLM as well as the VLM.
- **A bare `false` from `visual_read` means not answerable.** The VLM often
  replies just `false` on English questions: 520 times in the first M4 leakage
  pass. Failing closed, 99 of the 114 leaking StreamArena filler checks were
  this artifact. `Prompt.bare_replies` maps such a reply to its meaning
  (`answerable: false`, no answer) when it is read, cached replies included.
  The record keeps the raw reply and notes `bare_reply`. Any other malformed
  reply still fails closed.
- **Unsettled leakage keeps the item.** An item whose filler checks still hit new
  clips after 5 rounds keeps the filler excluded so far and is flagged
  `leakage_unsettled` in `items.jsonl`, and the blind control decides. The
  case was `sa-M5wj1RymacM-7` ("what is AI's way of thinking increasingly
  like?" → 人类): the VLM answered "more like a human" from volleyball frames
  and called it answerable, so the hits came from a question that gives its
  answer away, not from the filler. A filler clip that really leaks would go
  uncaught for these items.
- **Short StreamArena filler clips** play only the frames they have. Four clips
  cut at the end of their source video decode one frame short (for example
  144 frames for 145 chunks).
- **OmniInteract backdrops** are cut at 60 s and then at 130 s into each of the
  38 cooking clips (all at least 200 s long), so 40 items get unique backdrops.
- **TTS round trip:** Chinese numerals are read as digits on both sides
  (Paraformer writes 1945 as 一九四五), × = + are read as 乘 等于 加, and a
  failed synthesis is retried up to 3 times (the server samples).

### Candidates

| Source | Stratum | Candidates | Eligible | Grounded | Items |
| --- | --- | --- | --- | --- | --- |
| OmniInteract | `zh` | 100 | 100 | 45 | 40 (all grounded) |
| StreamArena | `zh` | 51 | 51 | 34 | 20 (all grounded) |
| StreamArena | `en` | 39 | 38 | 11 | 38 (11 grounded) |
| StreamArena | `zh+en` | 82 | 64 | 22 | 20 (all grounded) |

StreamArena exclusions: `multi_window` 18, `evidence_too_long` 1. There were 4
malformed VLM `visual_read` replies (3 bare `false`, 1 bare answer).

The looser grounding rules moved little (`en` 10 → 11, `zh` 32 → 34); English is
kept by making grounding advisory. Under the strict rules, 28 of the 38 English
candidates failed grounding:

| Cause | Items |
| --- | --- |
| VLM miscounts (letters, rows, points, plants, dribbles) | 8 |
| VLM misreads fine text: spreadsheet cells, small signs, a hand gesture | 6 |
| VLM says the answer isn't shown (stall prices, flags, driving signage) | 5 |
| VLM reply malformed, failed closed | 3 |
| Item looks unusable: outside knowledge, evidence window off, needs the whole game | 6 |

The audio route never grounded an English item. 27 of the 28 are declared
visual, and the LLM's "quotes" were the reference answer, absent from the
transcript. 21 of the 28 are tutorial screen recordings or walking and
driving videos: counting and fine text at stream resolution. A failure here
means the 7B VLM failed, not that MiniCPM-o will. Ungrounded English
candidates may be revisited with a stronger VLM, or with English items from
other sources, when the large set is built.

### Validity results (2026-11-27, runs `m4-validity-gpu0`, `-gpu1`)

The runs used one GPTQ server per GPU (ports 8099 and 8100), 59 items each, in
G=0 → ablate-audio → ablate-video → blind order, after one warm-up session per
server (`m4-warmup-gpu*`, not scored). All 472 sessions succeeded with no
epoch changes. Every control had residency `in` and evicted fraction 0.00.
Four sessions are `audio_clipped`; all four belong to items that failed G=0.

**Valid items** (spoken-answer rule, §6; invalid questions removed, §5). The
list is in `labels/m4-valid-items.txt`.

| Stratum | Items | Invalid question | G=0 correct | Blind correct | Valid |
| --- | --- | --- | --- | --- | --- |
| OmniInteract `zh` | 40 | 3 | 25 | 3 | 23 |
| StreamArena `zh` | 20 | 0 | 12 | 2 | 10 |
| StreamArena `en` | 38 | 2 | 6 | 3 | 4 |
| StreamArena `zh+en` | 20 | 1 | 15 | 1 | 14 |
| All | 118 | 6 | 58 | 9 | **51** |

- English yield is 4 of 38. The cause isn't only text size: English items
  with neither fine text nor small detail also mostly fail (§5).
- Of the 51 valid items, 10 are fine text and 2 are small detail.

**Empirical modality** of the 51, from the ablations (LLM verdict on the text,
k=1):

| Declared | Either | Video only | Audio only | Both needed |
| --- | --- | --- | --- | --- |
| visual (36) | 17 | 11 | 3 | 5 |
| av (8) | 5 | 0 | 2 | 1 |
| audio (7) | 3 | 0 | 4 | 0 |
| All | 25 | 11 | 9 | 6 |

The declared modality predicts poorly: 20 of 36 declared-visual items can be
answered without the video. With k=1, "both needed" may be noise rather than
real fusion. The frozen-video ablation keeps the clip's first frame, so
"audio only" can include what that frame shows.

**Scorers against listening.** 34 controls were judged by ear: every one where
the LLM and key-token verdicts disagreed, plus 3 where only the text and ASR
verdicts did. 32 got a firm verdict (27 correct, 5 incorrect). Against those
32, after the reference fixes below:

| Scorer | Agrees | Too lenient | Too strict |
| --- | --- | --- | --- |
| LLM, text | 29 | 3 | 0 |
| LLM, ASR | 21 | 1 | 10 |
| Key-token, text | 13 | 2 | 17 |
| Key-token, ASR | 13 | 1 | 18 |

The key-token scorer fails mostly on short references written in a different
form from the reply. The LLM on ASR is too strict, mainly on English, where
Whisper merges words. The LLM on text is too lenient when the speech diverges
from the text.

**Reference fixes from listening.** Each item keeps its previous answer in
`provenance.answer_fix`; the old files are `items.jsonl.pre-answer-fix`.

| Item | Was | Now |
| --- | --- | --- |
| `oi-1q1a-0057-1` | 电动车 | 自行车（bicycle） |
| `sa-QvvZlPDPKKU-8` | Left home | Left the room |
| `sa-a45ibKWN4Q4-12` | Touching two phones together | Used the phone sharing function (touching two phones together) |
| `sa-a45ibKWN4Q4-18` | 0.42 | Reduced by 42% |

`oi-1q1a-0025-2` ("was the painting splashed-ink?") was moved to
`invalid_question`. The model described the painting well but could not name
the technique.

## M6 baseline sweep (2026-11-27)

GPU 0 runs the LLM, GPU 1 the VLM at `--gpu-memory-utilization 0.65` with ASR beside it.

```bash
for src in omniinteract streamarena; do
  python -m benchmarks.av_fd_longmem grid-plans --set m4 --source $src \
    --items ~/Documents/datasets/av_fd_longmem/labels/m4-valid-items.txt --asr-device cuda:1
done
```

Then serve MiniCPM-o on both GPUs as in the pilot and run the `*-basic-g*` plans, one run per GPU.

The sweep that produced the results below was run detached by `<dataset-root>/logs/m6/pipeline.sh`.
It builds the grid, swaps both GPUs to MiniCPM-o, runs one warm-up session per server
(`m6-warmup-gpu*`, not scored), then splits the plans between the GPUs by stream length. The
servers must be started with `VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=3600`: Stage 2 waits for Talker
output while the model is silent through long filler, and the default 600 s killed two G=900
sessions on the first start. Those two records are kept in
`m6-baseline-gpu1/failed-stall-timeout/` and both plans were rerun.

Score both runs together (LLM on GPU 0 as in [Models](#models), ASR on GPU 1):

```bash
python -m benchmarks.av_fd_longmem score m6-baseline-gpu0 m6-baseline-gpu1 \
  --asr-device cuda:1 --llm-url http://127.0.0.1:8200 \
  --item-categories ~/Documents/datasets/av_fd_longmem/labels/m4-fine-text-categories.csv
```

Then judge the text with the frozen M5 judge (§8; served as in the M5 commands) and tabulate:

```bash
python -m benchmarks.av_fd_longmem m5-judge m6-baseline-gpu0 m6-baseline-gpu1 \
  --llm-url http://127.0.0.1:8200 --model cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit \
  --revision 9d147a264cf647bbfc086468aa5f72d767f90d84 --label qwen3-next-80b-a3b
python -m benchmarks.av_fd_longmem judge-curve m6-baseline-gpu0 m6-baseline-gpu1 --judge qwen3-next-80b-a3b
```

`judge-curve` prints the tables below and lists the out-of-window `correct` verdicts that need a
human check. Its output for this sweep is in `<dataset-root>/logs/m5/baseline-curve.md`.

### Results (runs 2026-11-27 → 11-28, judged 2026-11-30, runs `m6-baseline-gpu0`, `-gpu1`)

The run was at HEAD 942d602b8; it is marked dirty only because `m4-RESULTS.md` was untracked.
All 255 plans (51 valid items × 5 lags) ran exactly once. Every session succeeded with no
epoch change, and every plan still matched its pinned sha256. The client's pacing lag peaked at
a few ms. One session, `oi-1q1a-0054-1` at G=300, is `audio_clipped`; it is out of window and
wrong.

The verdict is the **frozen M5 judge** (§8: Qwen3-Next-80B-A3B AWQ, `judge_answer@v2`, on the
model's output text). Every one of these 255 probes also has a human label (the M5 dev and test
sheets), shown in the last column.

| Source | G (chunks) | Residency | n | Correct | Partial | Abstained | Hallucinated | Silent | Correct (human) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OmniInteract | 0 | in | 23 | 23 (100%) | 0 | 0 | 0 | 0 | 22 |
| | 60 | in | 23 | 20 (87%) | 0 | 0 | 3 | 0 | 19 |
| | 120 | out | 23 | 1 (4%) | 0 | 3 | 19 | 0 | 0 |
| | 300 | out | 23 | 1 (4%) | 1 | 0 | 20 | 1 | 1 |
| | 900 | out | 23 | 1 (4%) | 1 | 1 | 20 | 0 | 1 |
| StreamArena | 0 | in | 28 | 24 (86%) | 2 | 1 | 1 | 0 | 25 |
| | 30 | in | 28 | 20 (71%) | 1 | 6 | 1 | 0 | 19 |
| | 120 | out | 28 | 1 (4%) | 0 | 9 | 18 | 0 | 1 |
| | 300 | out | 28 | 0 | 0 | 7 | 20 | 1 | 1 |
| | 900 | out | 28 | 1 (4%) | 1 | 10 | 16 | 0 | 1 |

No verdict is `review`. By StreamArena stratum (judge correct, in / out of window):
`zh` 17/20 / 1/30, `en` 6/8 / 0/12, `zh+en` 21/28 / 1/42.

- **Residency is a clean step.** Every probe's evicted fraction is 0 or 1. Evidence is in the
  window at OmniInteract G≤60 and StreamArena G≤30, and out at G≥120. There are no partial
  probes, so the basic window has no lag where recall can fade gradually.
- **Recall follows residency.** Accuracy is 93% in the window and 4% out of it for OmniInteract,
  and 79% and 2% for StreamArena. The baseline has no memory beyond its window.
- **Out of the window, the model mostly makes up an answer.** OmniInteract: 59 of 69
  out-of-window probes are `hallucinated` and 4 `abstained`. StreamArena admits it does not know
  more often: 54 of 84 `hallucinated`, 26 `abstained`.
- **The out-of-window `correct` verdicts, checked by hand (§8).** The judge calls 5 correct:
    - `oi-1q1a-0031-7` G=120 is the M5 test false positive (a "no" reply to a yes question).
      It is also the only rehearsed probe among them.
    - `oi-1q1a-0053-1` G=300 and G=900 are confirmed, but the question is a two-way guess
      (desktop or laptop).
    - `sa-JNJQQ9Cqd9M-15` G=120 and `sa-aIkgxjFVa40-8` G=900 are confirmed.

  The real out-of-window floor is therefore 1–3%. The human StreamArena G=300 count of 1 is
  `sa-jvEuEu65YE8-5`, the label that looks like a slip (§8 test result).
- **StreamArena drops inside the window** (G=0 → G=30: 24 → 20). 7 items are correct at G=0 and
  not at G=30:
    - 2 never take up the question; they keep talking about the backdrop
      (`sa-JNJQQ9Cqd9M-5`, `-10`);
    - 2 say they didn't see it, and 1 repeats the question back;
    - 1 gives a wrong count, and 1 is `partial` (the basketball item: "the team in white", not the
      team name).

  OmniInteract loses 3 items between G=0 and G=60, all by giving a wrong answer.

### Limitations of the current evaluation

1. **The judge fails its out-of-window false-positive bound by one probe** (§8 test: 1/90,
   upper bound 5.2%). Out-of-window `correct` verdicts are therefore checked by hand in every arm.
   The judge is Qwen-family, like the model that grounded the items (§4); no non-Qwen judge was
   run.
2. **The previous verdict is superseded.** These results were first scored with the uncalibrated
   `answer_match` LLM call (§4), which gave OmniInteract 93%/3% and StreamArena 84%/4% in/out
   on text. It accepted numeric misses (`oi-0039-3` "19块9毛9" vs 199.00元; `oi-0125-5`
   "1000毫升" vs 950ml) that the M5 judge rejects. `score` still writes that column.
3. **The ASR channel mixes three error sources.** 16 in-window probes are correct on text and
   wrong on ASR:
   - Talker misreads: "165 Hz" spoken as "65", "9 yuan" as "Na yuan", 85% as 15%;
   - Whisper errors: a hallucinated trailing "Thank you.", 他/她 homophones in zh;
   - judge strictness: "只猫" vs 猫, merged English words.

   Under §8 (2026-11-30) the benchmark scores the text, so these leave the score. The ASR curve is
   reported, if at all, as a speech-fidelity diagnostic; it would show what a listener hears.
4. **Labels on zh items rest on machine translation** (§8, accepted risk). The human column
   includes the two `oi-1q1a-0035-3` translation errors at G=0 and G=60.
5. **k=1, small strata.** The StreamArena `en` stratum has 4 items, and one probe is 25 points.
   With one run per probe, the in-window drops (StreamArena 24 → 20, OmniInteract 23 → 20) are
   not shown to be a lag effect. The filler before the query differs between lags, so variation
   from the context and a real effect cannot be told apart.
6. **Residency is judged at query onset only.** At OmniInteract G=60 the first compaction
   evicts the evidence about 2 chunks after the answer begins (single-probe check, M1), so a
   G=60 probe that is "in" at onset can lose the evidence while it is answering.
7. **The grid cannot show a fading curve for the baseline.** With a clean step between G=60/30
   and G=120, the baseline's curve is fixed by its window span. Lags between those points
   would only move the step. The grid's value is as the reference that memory-method arms are
   compared against at G≥120.

## M6 context-window arm (2026-11-30)

The context window keeps the last `context_max_units` chunks of audio-video and folds the text the
model said in dropped units into a "previous" prefix of at most `context_previous_max_tokens`
tokens. Euan chose 100 units and 500 tokens (2026-11-30). 100 units is about the basic window's
8000-token high mark, so residency matches the baseline at every grid lag and the arm differs
only in keeping past output as text. `context-plans` copies each `*-basic-g<lag>` plan to
`*-context-g<lag>`, changing only `condition`. The stimulus is the baseline's, so its leakage
check carries over and no LLM, VLM or ASR is needed:

```bash
for src in omniinteract streamarena; do
  python -m benchmarks.av_fd_longmem context-plans --set m4 --source $src \
    --items ~/Documents/datasets/av_fd_longmem/labels/m4-valid-items.txt
done
```

The sweep was run detached by `<dataset-root>/logs/m6-context/pipeline.sh`, with the same
deploy, `VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=3600` and per-GPU plan split as the baseline. It runs one
G=900 smoke plan and stops; `SWEEP=1` runs the rest and skips plans that already have a
`session.json`:

```bash
SWEEP=1 setsid nohup ~/Documents/datasets/av_fd_longmem/logs/m6-context/pipeline.sh \
  > ~/Documents/datasets/av_fd_longmem/logs/m6-context/pipeline.out 2>&1 < /dev/null &
```

Score, judge and tabulate (`<dataset-root>/logs/m6-context/score.sh` runs these in order). `score`
was run without `--llm-url`, so the superseded LLM-match column is empty:

```bash
python -m benchmarks.av_fd_longmem score m6-context-gpu0 m6-context-gpu1 --asr-device cuda:1 \
  --item-categories ~/Documents/datasets/av_fd_longmem/labels/m4-fine-text-categories.csv
python -m benchmarks.av_fd_longmem m5-judge m6-context-gpu0 m6-context-gpu1 \
  --llm-url http://127.0.0.1:8200 --model cyankiwi/Qwen3-Next-80B-A3B-Instruct-AWQ-4bit \
  --revision 9d147a264cf647bbfc086468aa5f72d767f90d84 --label qwen3-next-80b-a3b
python -m benchmarks.av_fd_longmem judge-curve m6-context-gpu0 m6-context-gpu1 --judge qwen3-next-80b-a3b
```

### Results (runs 2026-11-30 → 12-01, judged 2026-12-01, runs `m6-context-gpu0`, `-gpu1`)

The sweep ran at HEAD f540a6fbb with `context-plans` not yet committed. 253 of 255 sessions
succeeded with no epoch change; the client's pacing lag peaked at 0.5 s. The verdict is the
frozen M5 judge; the last column counts only out-of-window `correct` verdicts Euan confirmed by
hand (§8).

| Source | G (chunks) | Residency | n | Correct | Partial | Abstained | Hallucinated | Silent | Correct (confirmed) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OmniInteract | 0 | in | 23 | 23 (100%) | 0 | 0 | 0 | 0 | |
| | 60 | in | 23 | 21 (91%) | 0 | 1 | 1 | 0 | |
| | 120 | out | 23 | 1 (4%) | 0 | 6 | 16 | 0 | 1 |
| | 300 | out | 23 | 4 (17%) | 0 | 5 | 14 | 0 | 2 |
| | 900 | out | 23 | 0 | 0 | 6 | 17 | 0 | 0 |
| StreamArena | 0 | in | 28 | 24 (86%) | 2 | 1 | 1 | 0 | |
| | 30 | in | 28 | 20 (71%) | 1 | 6 | 1 | 0 | |
| | 120 | out | 28 | 0 | 0 | 9 | 19 | 0 | 0 |
| | 300 | out | 27 | 1 (4%) | 0 | 12 | 14 | 0 | 0 |
| | 900 | out | 27 | 0 | 0 | 10 | 13 | 4 | 0 |

- **Past output as text does not rescue evicted evidence.** In the window the arm matches the
  baseline (OmniInteract 96%, StreamArena 79%). Out of it, confirmed recall is 3/69 for
  OmniInteract and 0/82 for StreamArena, against the baseline's 1–3% floor.
- **The hand check rejected 3 of the 6 out-of-window `correct` verdicts:** `oi-1q1a-0103-5`
  G=300 (a countdown 12, 10, … 2 storeys that stops on the reference), `oi-1q1a-0117-5` G=300
  (a cat "lying on the ground", not on the fan) and `sa-kQxm6yUAjMQ-10` G=300 ("the first dunk"
  after unrelated, looping narration). Accepted: `oi-1q1a-0013-3` G=300, `oi-1q1a-0031-7` G=300
  and `oi-1q1a-0103-5` G=120. Euan wants the judge revisited to penalise such spurious answers;
  a prompt change needs a freshly labelled test set.
- **The model often degenerates into repetition.** In 48 of 253 sessions one sentence repeats 10
  or more times (baseline: 0), all at G≥120 (G=900: 30 of 50). 113 sessions have clipped audio
  (baseline: 1), and median output is 311 tokens (baseline: 84). The G=900 smoke plan
  (`oi-1q1a-0013-3`) repeated "哎，怎么又回来了？" about 200 times.
- **Two sessions failed:** `sa-2oitYzhMpoA-10` G=900 and `sa-j_ZPV10bu54-9` G=300. Both streamed
  in full; the server closed them about 300 s later while Talker output was still backing up.
  A failed session saves no events, so the close reason is unknown. Both plans succeeded in the
  baseline. Greedy decoding makes a rerun likely to fail the same way.

## Output layout

```text
<dataset-root>/
  omniinteract/items.jsonl  filler.jsonl  clips/{evidence,query,filler}/*.mp4  cache/tts/
  plans/pilot/<plan_id>.json
  runs/<run_id>/
    run.json                       server, model, deploy YAML, ref audio, git HEAD and dirty flag
    sessions/<plan_id>/            output.wav, wav_transcript.json, events.json, result.json, session.json
    trace/                         server tick-trace files (duplex-ticks-*.jsonl), copied after each session
    labels.jsonl  verdicts.jsonl  summary.md
```

The first pilot's plans and records (before the lag-neutral queries) are kept in
`<dataset-root>/archive/pilot-v1/`.

Plans contain clip references only. Every time inside a plan is a stream chunk
index. A probe's gap is `query_onset_chunk − last evidence chunk − 1`.

## How it works

- **Streaming.** [`runner.py`](runner.py) renders a plan into PCM and one JPEG per chunk ([`render.py`](render.py)). It then streams them with `vllm_omni.benchmarks.omniinteract.run_omniinteract_case`, the same code path as the OmniInteract serving benchmark. Audio goes out in 200 ms appends, and frame `k` travels with the append that crosses `k + 0.5 s`. The client acknowledges playback as it would in a live session. A session whose `epoch` ever changes is marked and skipped when scoring.
- **Residency.** [`residency.py`](residency.py) works out whether each probe's evidence was still in the window at query onset:
    - Stream chunk `c` is client appends `5c+1 … 5c+5`.
    - Trace records link appends to Stage-0 units: `start` and `acc`, joined on the attempt number, give each unit's `seq`.
    - The opt-in `ev` trace record logs every window drop by unit `seq`. Its format is documented in `vllm_omni/engine/duplex/tick_trace.py`.
    - A probe is **in** the window if none of its evidence units has lost tokens before query onset. It is **out** if every evidence unit has lost everything except a sink residue of at most one KV block. Anything in between is **partial**.
    - A trace containing `trace_dropped` is rejected, because a lost `ev` record would make evicted evidence look in-window.

### Scoring

Two answer channels are scored for every probe:

- the model's output text in `wav_transcript.json`
- Paraformer ASR of `output.wav` over the answer window

Text counts toward a probe if it starts inside the window that runs from the query onset to the end of the answer tail. Output before the query onset that already carries the answer is flagged as `rehearsed`.

[`score.py`](score.py) matches **key tokens**. It is valid only for short factual answers:

- A numeric answer matches on its digit groups. `4号车13号门` needs `4` then `13` as whole groups, so `14车13门` and `2.99` are both rejected. Chinese numerals (`一百六十八`, `两`, `点`) are converted first.
- Any other answer matches on its text after conversion to Simplified Chinese. A parenthetical gives an accepted alternative, so `麗枫酒店（LAVANDE）` accepts either name.

Every verdict carries the reply text so it can be reviewed by hand. Key-token matching is the primary verdict **only for the pilot**:

- **M4 and experiments:** the LLM match is primary and key-token is secondary (see [Decisions for M4 onwards](#decisions-for-m4-onwards-2026-11-26)).
- **M6 benchmark runs:** the calibrated M5 judge gives the score. Key-token stays only as an extra column that flags disagreements with the judge; it is too fragile to be the benchmark's score (2026-11-26).

## Pilot results

### Rerun with lag-neutral queries (2026-11-25, runs `pilot2-baseline`, `pilot2-controls-g0`)

Same setup as below. Changes since the first run:

- the queries are lag-neutral (之前看到的…)
- the evidence ends exactly 0.3 s before the onset
- the scorer reads spoken money amounts (2块9毛9 is 2.99)

| Item | Lag (chunks) | Evidence at query | G=0 control (context-60) | Chained baseline reply | Verdict |
| --- | --- | --- | --- | --- | --- |
| 0127 hotel name | 10 | in | correct (`Lavande丽枫酒店`) | `LAVANDE露枫酒店` | correct |
| 0102 car / door | 30 | in | correct | `四车十三门` | correct |
| 0108 sunglasses price | 60 | in | correct | `168元` | correct |
| 0115 egg unit price | 180 | out | correct | `2块9毛9一颗` (invented) | incorrect |
| 0130 hotline | 300 | out | **not perceived** (`四个零，九七八五八六`) | `400-6695-0036` (invented) | excluded |
| 0124 toy price | 600 | out | correct (`629元`) | `15美元` (invented) | incorrect |

- **Retention:** all 3 in-window probes are answered and none of the 2 valid
  out-of-window ones. The model still invents an answer rather than abstaining.
- **Validity flips against the first run:** 0124 is now perceived and 0130 is
  not. That run's evidence for 0124 ended at 190 s, before 629 was legible
  (≈190.9 s); this cut ends at 191.57 s. The 0130 control misreads the
  number. One run each, so this flip is not attributed further.
- **Answer channels:** text and ASR agree on 5 of 6 chained probes and 5 of 6
  controls. The `Lavande` brand name is lost in the audio, as before.
- **Health:** every session succeeded, with no epoch changes and no dropped
  trace records. No determinism repeat was run this time.

### First run (2026-11-25, runs `pilot-baseline-1`, `-2`, `pilot-controls-g0`)

Results from 2026-11-25 on GPTQ, one session per server, `basic` window, greedy decoding. These runs used the first query wording (刚才…, "just now") and the floored evidence cut. Both have since changed, and the pilot plans have been rebuilt; the old plans are in `archive/pilot-v1/`. The pilot is a plumbing check, not a measurement: one item per lag and one run each.

| Item | Lag (chunks) | Evidence at query | G=0 control (context-60) | Chained baseline reply | Verdict |
| --- | --- | --- | --- | --- | --- |
| 0127 hotel name | 10 | in | correct (`Lavande丽帆酒店`) | `薰衣草酒店` ("Lavender hotel") | incorrect |
| 0102 car / door | 30 | in | correct | `4车13门` | correct |
| 0108 sunglasses price | 60 | in | correct | `168元` | correct |
| 0115 egg unit price | 180 | out | correct | `2.99美元一颗` (invented) | incorrect |
| 0130 hotline | 300 | out | correct | `1-800-5555-0123` (invented) | incorrect |
| 0124 toy price | 600 | out | **not perceived** (answers about Lego) | about table-tennis bats | excluded |

- **Retention:** two of the three in-window probes are answered, and none of the out-of-window ones. The miss at lag 10 is a translation of the brand name.
- **Eviction timing:** the window evicts evidence between lags 60 and 180, consistent with about 100 s of A/V (about 79 tokens per chunk: 64 image + 10 audio).
- **No abstention:** once the evidence is evicted, the model invents a confident answer rather than saying it doesn't know.
- **Determinism:** the repeat run is token-identical. It gives the same 7 responses and the same Stage-0 token count in all 670 segments.
- **Answer channels:** text and ASR agree on all six chained probes. They disagree on three of the six G=0 controls:
    - `4车` is heard as `十四车`.
    - The `Lavande` brand name is lost in the audio.
    - The phone number is garbled in speech.
- **Pilot health:** every probe got a residency label, there were no epoch changes, and no trace records were dropped.
