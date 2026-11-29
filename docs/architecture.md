# Architecture and design

Part of the [droid-harness documentation](../README.md#contents).

## Decisions at a glance

1. **No LLM in the reflex loop.** Capture → perceive → decide → touch runs on deterministic code plus small models, targeting ≤ 60 ms p50 / ≤ 100 ms p99 (measured: under 5 ms p50 for the loop after decode). LLMs only appear in slower loops: an optional non-blocking advisor and an offline coach/agent.
2. **One persistent scrcpy session per phone is the device bus.** Video and touches ride `scrcpy-server`'s sockets through a small Python client with a per-device port. No `screencap`, no `adb shell input` in the hot path.
3. **Perception = fixed-region HUD parsing + one YOLO26 detector + a tracker.** Card matching works on lightness with masks so greyed and selected cards still classify.
4. **Decisions in layers:** Tier 0 reflex invariants → posture → utility-scored rules (→ optional ranker), with lead targeting by deploy time, spell travel and measured action latency.
5. **A strategy is versioned code + YAML + optional weights, content-hashed.** Every decision is logged with the candidates it beat; every lane engagement gets a value and a root-cause tag.
6. **Win rate is the gate, not the guide.** Cheap filters first (replay diff, shadow, engagement value), then a paired SPRT with an outcome-blind inclusion rule and game-version pinning.
7. **Only strategy problems reach the coach.** Perception, execution and latency problems go to their own queues.
8. **The same harness drives any Android app** (accessibility tree first, then templates/OCR, then a GUI model), with successful action sequences cached.

| Goal | Measured by |
| --- | --- |
| Fastest decision-to-action | Per-stage timestamps on every frame; loopback round-trip test |
| Highest win rate | Win rate vs a fixed opponent pool under a pinned game version (§12) |
| Calculated, iterable strategies | Every change is a hypothesis with an ID, a test and a recorded result |
| Reusable for general Android | Core harness + domain plugins; same logging and experiment tables |

Non-goals: reading game memory, sniffing traffic, modifying the APK, emulators, champion-heavy decks, 2v2.

## Runtime

```
 PHONE                                        HOST (Linux, RX 7900 XT)
┌────────────────────────────┐  USB   ┌───────────────────────────────────────────────────────────┐
│ scrcpy-server (app_process) │       │ T1 video:   socket → tee(T4) → H.264 decode → [latest slot]│
│  ├ MediaCodec H.264 encoder ├─video▶│                                          │                 │
│  ├ InputManager injection   │◀ctrl──┤ T3 executor ◀── timed touches ◀── T2 brain:                │
│  └ display power control    │       │   (TCP_NODELAY)        screen → HUD → detector → tracker    │
└────────────────────────────┘       │                        → Tier 0 → posture → rules → placement│
                                      │ T4 recorder: raw .h264 (config + pre-roll) + JSONL, drops if full│
                                      │ T5 liveness: socket/process/ADB ping, stuck-screen detector     │
                                      │ UI publisher (optional): snapshot + JPEG at --ui-fps → Studio   │
                                      │ P2 advisor (optional, separate process): LLM → posture intent   │
                                      └───────────────────────────────────────────────────────────┘
 OFFLINE: matches → engagements → triage → { STRATEGY → digest/coach → candidate → funnel → SPRT }
                                           { PERCEPTION → labeling/calibration queue           }
                                           { EXECUTION / LATENCY → bug & profiling queue        }
```

| Loop | Cadence | What runs | May block the reflex loop? |
| --- | --- | --- | --- |
| L1 reflex | every frame (30–60 Hz), event-driven decisions | capture, HUD, detector, tracker, Tier 0, posture, rules, executor | — |
| L2 intent (optional) | every 3–5 s, async | LLM reads a compact text state, may suggest a posture | Never: stale intent expires (TTL = 2× cadence) |
| L3 learning | between batches | engagements, triage, digest, tuning, model training, SPRT | n/a |

A `threading.Condition` guards the latest-frame slot. If GIL contention ever shows up, the brain moves to its own process with shared memory.

## Latency budget and speed rules

| Stage | Target p50 |
| --- | --- |
| Game frame → encoder output | 10–25 ms (device-dependent, the largest term) |
| USB transfer | < 2 ms |
| Decode (~460×1024 H.264, 1 thread) | 2–5 ms (measured 3.8 ms) |
| HUD parse | < 1 ms |
| Arena detector | 3–8 ms (measured 4.1 ms, async) |
| Tracker + state + Tier 0 + posture + rules | < 2 ms |
| Control message → injected | 1–3 ms |
| Game picks up the touch | 0–17 ms (next frame at 60 Hz) |
| **Frame out → touch injected** | **≈ 35–60 ms** |

1. Drop decoded frames, never packets (H.264 frames reference earlier ones).
2. No bitstream parser: feed whole scrcpy packets, config prepended.
3. Single-threaded, low-delay decoder (frame threading adds frames of delay).
4. `TCP_NODELAY` on the control socket.
5. Static ONNX input shapes plus warm-up.
6. Adaptive detector cadence with tracker extrapolation (`--detect-every`, `--async-detect`).
7. Event-driven decisions plus a heartbeat.
8. Timed actions (`execute_at_ms`): deciding fast and placing at the right moment are separate.
9. Resolution is a sweep judged by small-unit recall and latency, not a guess (720 px long edge is only ~324 px wide on a portrait phone).
10. Phone hygiene: USB, cooling, fixed refresh rate, stay awake, display off for unattended runs.

Once p99 is under ~100 ms the bot is several times faster than human reaction (~200–250 ms); after that, perception accuracy and decision quality bound the win rate.

## Stack

| Layer | Pick | Avoid (why) |
| --- | --- | --- |
| Transport | ADB over USB | Wi-Fi in the hot path (jitter) |
| Capture + input | scrcpy-server v2.4 + own Python client | `screencap` (hundreds of ms), `adb shell input` (a process per tap) |
| Decode | PyAV software, 1 thread, low-delay | A parser in front; frame threading |
| Detector | Ultralytics YOLO26-n → `.pt` (PyTorch-ROCm) or static ONNX | A VLM per frame |
| GPU inference | PyTorch-ROCm `TorchDetector` (MIGraphX EP optional) | ONNX Runtime ROCm EP (removed upstream); TensorRT/NVDEC (NVIDIA-only) |
| Policy | Tier 0 + postures + utility rules + optional ranker | String-eval rules in YAML |
| Logging / warehouse | JSONL + raw `.h264`; DuckDB | Synchronous DB writes in the loop |
| Tuning / statistics | Offline search, Optuna, own SPRT | Eyeballing win rates under ~200 games |
| Studio | stdlib HTTP server + one HTML page (optional pywebview) | Anything that blocks the brain |
| Game data | RoyaleAPI `cr-api-data` | Hard-coded stats |

License: Ultralytics YOLO is AGPL-3.0 (or a paid license). Fine for a private project; switch to an Apache-2.0 detector such as RF-DETR before publishing or hosting.

## Device I/O

Per-device profile (`configs/device_profiles/<phone>.yaml`): serial, unique `local_port`, account, pinned `scrcpy_server_version` + jar, `max_size`, `max_fps`, `video_bit_rate`, encoder, display-power byte, `exec_latency_ms`. Server options: `video_codec=h264`, low-latency codec hints, `audio=false`, `control=true`, `tunnel_forward=true`, frame meta on, `stay_awake=true`. The server refuses a client of another version, so pin one and test the structs ([`scrcpy_protocol.py`](../src/droid_harness/core/transport/scrcpy_protocol.py), [`tests/test_scrcpy_protocol.py`](../tests/test_scrcpy_protocol.py)).

- **Card play is tap-tap:** tap the slot, then the tile (20 ms hold / 20 ms gap, [`gestures.py`](../src/droid_harness/core/actuate/gestures.py)); pre-selection makes placement a single tap at `execute_at`. Drag stays available.
- **Execution check:** the card must leave the hand within ~300 ms (one re-tap at 400 ms if the slot still shows the same card, fresh and affordable) and a matching spawn must appear near the target.
- **Liveness, not frame gaps:** scrcpy sends frames only when the screen changes, so a gap outside battle is normal. Socket errors and server exit reconnect; ADB ping failures reconnect ADB; a gap > 250 ms in battle is a latency anomaly; a stuck screen arms recovery ([`liveness.py`](../src/droid_harness/core/runtime/liveness.py), [`recovery.py`](../src/droid_harness/domains/clash_royale/recovery.py)). An app watchdog relaunches a dead game.
- **Recorder:** tees every packet before decode; a match file starts with the latest SPS/PPS and the packets since the last key frame, so it decodes from its first byte; `stream.pts` keeps exact device timestamps for replay.
- **Display off** (`turn_display_off`) cools the phone during long runs; on some LCDs only the backlight turns off.

## Perception (Clash Royale)

- **Layout:** normalized ROIs per phone; arena pixels ↔ 18×32 tiles through a homography fitted from ≥ 4 landmarks.
- **HUD every frame (< 1 ms):** hand and next card by masked normalized cross-correlation on lightly blurred luma (`local_znorm`, bottom-center/border mask), affordability from slot saturation (cross-checked against elixir), elixir by HSV fill, clock (1 Hz) and tower HP (2 Hz) by digit templates, King HP seeded from Princess max HP. A slot that fails to read keeps its last card for play detection but is **stale**: the policy never plays it.
- **Detector:** YOLO26-n on the arena crop (letterboxed to 640×384), side-aware classes (`knight_me` / `knight_opp`), `other_ground_*` / `other_air_*` catch-alls for unknown cards, spell effects attributed by your own recent casts (they land on the other half), class-offset NMS.
- **Tracking:** side-keyed association, velocity, extrapolation between detections (capped at 500 ms), flying-unit foot offset; spawn grouping turns tracks into play events, which drive opponent elixir and cycle tracking; swarms upgrade (≥ 4 minions → Minion Horde).
- **Screens:** perceptual hash of the top HUD band + battle evidence from the elixir bar (works in any arena); results are verified from the banners and crowns and must settle before a match ends.
- **QA:** replay regression over recorded matches, `eval-detector` per-class recall, `perception_warnings` per match.

## Game state and opponent model

`GameState` ([`state.py`](../src/droid_harness/domains/clash_royale/state.py)) holds time and phase, your elixir (HUD fused with a model), the opponent's elixir **interval**, hand with affordability and freshness, next card, units, towers, crowns, the opponent's seen deck and last four plays, pocket state and posture.

- **Phases:** single elixir for 2 minutes, double in the third; overtime double then triple. About 1 elixir per 2.8 s in single, cap 10.
- **Opponent elixir** = generation − costs of detected plays, as an interval. A full bar collapses it (10 is known); uncertainty comes from unknown costs and missed plays.
- **Opponent cycle:** 8 cards, 4 in hand; a played card returns after four more plays. Once their deck is known, their hand = deck − last four.
- **Card DB:** cost, type, targets, range, speed, deploy time, spell travel speed, crown-tower damage % (level 1 stats). Levels come from [`configs/accounts/`](../configs/accounts/) for your cards and from the inferred King Level for theirs, applied only by strategies with `level_aware: true` ([§6](strategies.md#account-levels)).
- **King Levels:** `my_king_level` / `opp_king_level` in `GameState`, from each side's Princess Tower max HP.

## Decision layer

| Layer | What |
| --- | --- |
| Hard constraints | Legal deploy zone (own half; pocket once a tower falls; spells anywhere), elixir at `execute_at`, one play in flight, minimum spacing, no input outside battle. Never learned, never LLM-editable. |
| Tier 0 reflexes | `t0.lethal_spell` (an affordable spell that finishes a tower), `t0.leak_guard` (elixir above a threshold too long), `t0.emergency_defend` (threat ETA to a low tower). |
| Posture | `OPENING`, `BALANCED`, `DEFEND_LEAD`, `PRESS`, `SPELL_CYCLE` from phase, crowns, time, opponent elixir and spells-to-finish; an advisor may set only allowlisted postures. |
| Utility rules | `defend.lane_threat`, `defend.air_threat`, `offense.win_condition_when_opp_low`, `offense.counter_push`, `offense.giant_back_build`, `offense.opposite_lane_punish`, `spell.value`, `spell.tower_chip`, `cycle.cheap_cycle`, `opening.safe_first_play`, … ([`policy/rules/`](../src/droid_harness/domains/clash_royale/policy/rules/)) |
| Ranker (optional) | Bounded residual on top of rule scores. |

**Lead targeting:** a placed card takes effect after action latency + deploy time (+ travel for spells), so targets are advanced along their lane path ([`path.py`](../src/droid_harness/domains/clash_royale/path.py)) by that much; predictions beyond ~1.5 s get unreliable. `predicted_tile` is logged for every play.

## Identity, logging and credit

- `strategy_id = sha256(policy source + YAML + counters + model)[:12]`.
- **Engagements:** each lane is segmented into engagements that open when a unit enters contested ground (or a card is placed there) and close when no unit is past the river in that lane for 2 s (cap 25 s). Spells join the open engagement.
- **Value with shared credit:** board value = Σ (card cost ÷ units per card) × `hp_pct`. `value = (net_me − net_opp) + λ·(tower damage dealt − taken)`, with λ = 1 elixir per 100 HP. Each of your decisions gets `value × its elixir ÷ elixir spent`. Value ranks rules and finds problems; it doesn't accept changes.
- **Root-cause triage:**

| Tag | Detection (any) | Routed to |
| --- | --- | --- |
| `PERCEPTION` | Elixir disagreement or tower HP rising in ≥ 2 frames; unreadable hand or affordability contradictions in ≥ 12 frames and ≥ 45 % of the engagement, outside the card-slide window around your plays | Labeling/calibration |
| `EXECUTION` | Card didn't leave the hand, spawn far from target, rejected placement | Executor bugs |
| `LATENCY` | Loop p99 > 100 ms or frame gap > 250 ms during the engagement | Profiling |
| `STRATEGY` | None of the above and value below threshold | Digest / coach |

- **Storage:** raw video ~60 MB/min. `retain` deletes video of clean wins and keeps loss keyframes; compact files are kept forever.
