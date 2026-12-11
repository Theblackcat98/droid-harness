# droid-harness

A deterministic, low-latency Android automation harness, with Clash Royale as the reference game. It runs **without any LLM in the loop**: scrcpy H.264 stream → computer-vision perception → rule-based utility policy → timed scrcpy touches.

Every strategy parameter, threshold, counter table and rule lives in versioned YAML/CSV files under [`configs/strategies/`](configs/strategies/). The analytics flywheel (`analyze`, `replay-diff`, `experiment`, `sprt`, `ledger`) measures, tunes and promotes strategies statistically with local Python tools only. The Studio shows what the bot sees and why it chose each play, live or after the fact; run `droid-harness` with no arguments and it opens as an app with buttons for everything below.

> **Account scope.** Supercell's terms treat bots as cheating and can ban accounts. Use a throwaway account. The plan was Training Camp, Practice and two-phone friendlies only; **operator override 2026-11-26:** ladder is approved on `<account>` (throwaway, nothing to lose). The general Android core carries none of this risk.

**Two documents.** This README covers install, playing matches, the Studio and the improvement loop; the rest of the documentation (strategies, playbook, architecture, evaluation) is in [`docs/`](docs/). [`todo.md`](todo.md) is the plan: current status, priorities, open tasks per milestone and the run log. Nothing else needs to be kept in sync. ([Where the old `docs/` files went](docs/design-history.md#where-the-old-docs-went).)

## Contents

In this README:

1. [Status](#1-status)
2. [Install and smoke-test](#2-install-and-smoke-test-no-phone-needed)
3. [Play matches](#3-play-matches-on-a-calibrated-phone)
4. [Studio: live view and replay inspector](#4-studio-live-view-and-replay-inspector)
5. [Improvement loop](#5-improvement-loop)

In [`docs/`](docs/):

6. [Strategies: files, rules, promotion](docs/strategies.md)
7. [Strategy playbook](docs/strategy-playbook.md)
8. [Analyze matches](docs/analyze-matches.md)
9. [Set up a new phone](docs/new-phone.md)
10. [Detector: retrain or add cards](docs/detector.md)
11. [Architecture and design](docs/architecture.md)
12. [Evaluation and statistics](docs/evaluation.md)
13. [LLM roles, learned policy, general Android](docs/llm-and-android.md)
14. [Design history](docs/design-history.md)
15. [Troubleshooting and operational limits](docs/troubleshooting.md)
16. [Sources](docs/sources.md)

---

## 1. Status

Measured on `phone-a` (OnePlus N10, `<device-serial>`), account `<account>`. The latest numbers and the open work are in [`todo.md`](todo.md).

| Component | Current measured state |
| --- | --- |
| Transport and loop | `scrcpy-server-v2.4` over USB + PyAV H.264 decode; battle loop `2.5–4.8 ms` p50 / `4–12 ms` p99 with `--async-detect` |
| Detector | 31-class YOLO26-n v2 ([`models/classes.txt`](models/classes.txt)): mAP50 0.728, mAP50-95 0.474; `TorchDetector` (PyTorch-ROCm) 4.1 ms p50 on the RX 7900 XT |
| Opponent tracking | Card, cost and cycle tracker locks 8-card opponent decks (10/10 matches in recent batches) |
| HUD | Tower-HP digits with a per-tower label search, locked offsets and misread correction; countdown clock; both sides' King Level inferred from Princess Tower HP. `tower_hp_diff` is only written when all six towers were read |
| Results | `ladder-vision-v4` 9W–1L near 0 trophies; at ~476 trophies EXP-0001 (v4 vs v6, 16 matches) went 2–6 vs 2–5, inconclusive. Opponents there were King Level 4–5 against your 2 |
| Strategies | Champion `ladder-vision-v9` (`daea90862e53`, per [`CHAMPION`](configs/strategies/CHAMPION)); v4 is `fa95f7aad097`, v8 `95c5a587f1b1`. Policy changes move every ID; old IDs resolve through [`legacy_ids.yaml`](configs/strategies/legacy_ids.yaml) |
| Automation | `autopilot` runs farm → diagnose → propose → test → promote → report unattended ([§5](#autopilot-unattended-loop)); a weekly coding-agent job turns its reports into one structural-rule pull request |
| Studio | `droid-harness` alone opens the app: live preview, Play and phone tools, screenshots, a tap lock for manual input, guided Speed 1 → Speed 2 rounds, settings and a log of every job ([§4](#4-studio-live-view-and-replay-inspector)). Also `play --ui`, `watch`, `inspect`, `sim --ui` |
| Tests | `pytest` 278 passed, 2 skipped without torch; `ruff check src tests tools` clean |

---

## 2. Install and smoke-test (no phone needed)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -ra
ruff check src/ tests/ tools/

# Synthetic closed loop (~3 ms loop latency, no phone); add --ui to watch it in the Studio
droid-harness sim --seconds 10 --out data/sim
droid-harness analyze --data data/sim --cards tests/fixtures/cards_min.json

# SPRT sample-size table for win-rate tests
droid-harness sprt

# The Studio app (try "Demo without a phone" under More)
droid-harness
```

Optional extras: `[detector]` (ONNX Runtime), `[tuning]` (Optuna), `[gui]` (pywebview for a desktop Studio window), `[coach]` (offline LLM coach, rarely needed). PyTorch-ROCm for `TorchDetector` and training is installed separately on the GPU host (see [§10](docs/detector.md)).

---

## 3. Play matches on a calibrated phone

`phone-a` has its calibration checked in under [`configs/`](configs/). Check `adb devices`, unlock the phone onto Clash Royale's home screen, then:

```bash
# Pre-flight: calibration, 10/10 digits, 8/8 deck templates, GPU detector, ADB (checks the champion)
.venv/bin/droid-harness doctor --live

# Stuck on a loss/result screen or a menu? Walk it back to HOME (safe while the harness is stopped)
.venv/bin/droid-harness recover --dry-run   # print the plan
.venv/bin/droid-harness recover

# Play 10 ladder matches with v6, deleting the video of clean wins; --ui serves the Studio
.venv/bin/droid-harness play --strategy v6 --mode ladder --matches 10 --prune-win-video --ui

# Paired evaluation, v4 vs v6, in one persistent session (GPU weights and scrcpy load once)
.venv/bin/droid-harness experiment --champion v4 --candidate v6 --mode ladder --prune-win-video --ui \
  --title "v6 pro rules + tower HP digits" --hypothesis "Fewer opening throws; cycle-lock/chip/punish"
```

`--device phone-a` is the default preset. It resolves `profile`, `rois`, `tiles`, `arena`, `templates`, `screens`, `towers`, `digits`, `cards.json`, `models/yolo26n-cr.pt`, `models/classes.txt` and turns on `--async-detect`. Short strategy names resolve too (`v6` → `configs/strategies/ladder-vision-v6.yaml`, `champion` → whatever [`configs/strategies/CHAMPION`](configs/strategies/CHAMPION) points at).

**Modes** (`--mode`):

| Mode | Opponent | Use |
| --- | --- | --- |
| `ladder` | Trophy Road matchmaking | Farming and confirming a result; opponents drift with trophies |
| `training_camp` | The Trainer bot | Cheap, fixed opponent for tactical A/Bs |
| `practice` | A bot with a real opponent's deck and levels, from your battle log | Fixed-deck gauntlet; in an experiment both arms of a pair face the same battle-log entry (the pair number picks the entry, rotating through the first four; recorded as `opponent_id: practice:slotN`) |
| `friendly_host` / `friendly_guest` | Your second phone | Two-phone self-play (`--test h2h`, `selfplay-schedule`) |

The `practice` and `friendly_*` flows use buttons and screens that aren't calibrated on `phone-a` yet; `doctor --mode practice` lists what's missing. A device can override any flow under `flows:` in its ROI file instead of editing code.

Explicit paths still work for custom setups:

```bash
.venv/bin/droid-harness run \
  --profile configs/device_profiles/phone-a.yaml \
  --layout configs/domains/clash_royale/rois/phone-a.yaml \
  --tiles configs/domains/clash_royale/tiles/phone-a.yaml \
  --arena configs/domains/clash_royale/arena/phone-a.yaml \
  --templates configs/domains/clash_royale/templates/phone-a \
  --screens configs/domains/clash_royale/screens/phone-a \
  --towers configs/domains/clash_royale/towers/phone-a \
  --digits configs/domains/clash_royale/digits/phone-a \
  --cards configs/domains/clash_royale/cards.json \
  --strategy configs/strategies/ladder-vision-v4.yaml \
  --detector models/yolo26n-cr.pt --classes models/classes.txt --async-detect \
  --mode ladder --matches 10 --balance-epoch 2026-11 --data data/matches-batch
```

### Key runtime flags

| Flag | Purpose |
| --- | --- |
| `--detector <path>` | `.pt` runs `TorchDetector` (PyTorch GPU/ROCm); `.onnx` runs `OnnxDetector` (MIGraphX EP if built, else CPU). Omit only for a blind strategy such as [`training-camp-blind-v1.yaml`](configs/strategies/training-camp-blind-v1.yaml). |
| `--classes models/classes.txt` | Cross-checks the model's embedded class names; refuses to load on mismatch. |
| `--async-detect` | Detection on its own thread, so the 60 Hz HUD/policy/touch loop never waits for inference. |
| `--detect-every N` | Detector every Nth frame (default 1); units are extrapolated in between. |
| `--det-conf` / `--det-iou` | Confidence threshold (0.35) and NMS IoU (0.5). |
| `--matches N` | Completed matches to play unattended (menus, queue, result screen, popups). `Ctrl+C` stops cleanly. |
| `--data <dir>` | Output. Each match writes `<dir>/<match_id>/` with `meta.json`, `summary.json`, `decisions.jsonl`, `frames.jsonl`, `stream.h264` + `stream.pts`. |
| `--ui` | Serve the Studio while playing (also on `run`, `experiment`, `run-experiment`, `autopilot`, `sim`). See [§4](#4-studio-live-view-and-replay-inspector). |
| `--harvest-templates <dir>` | Save hand crops the template matcher can't read (a newly unlocked card). Review them, then `promote-templates` ([§10](docs/detector.md#new-cards-without-hand-capturing-templates)). |
| `--prune-win-video` | Delete `stream.h264` of clean completed wins. It runs after the match is fully written (summary on disk, files closed), off the brain thread. |
| `--reconnect-deadline S` | How long to keep retrying a phone that dropped off (1, 2, 5, 10, 30, 60 s between attempts) before the run ends with a reason (default 300). |

### Running safely

- **Strategy defaults.** `play`, `watch`, `doctor`, `tune-offline` and `tune-targeted` default to `champion` (whatever [`CHAMPION`](configs/strategies/CHAMPION) points at). `autopilot --champion` is only used when `CHAMPION` is missing; with neither, it stops and says so.
- **`doctor`: problems and warnings.** Problems stop a run from working (no adb, missing calibration, templates or detector, low disk) and make `doctor` exit 1. Warnings are worth fixing but don't block, such as a strategy's tower damage that no longer matches the account file. `--strict` fails on warnings too.
- **One process per phone.** Every run takes a machine-wide lock for its phone's serial (in `$XDG_RUNTIME_DIR/droid-harness`, or `DROID_HARNESS_LOCK_DIR`), so a second `play`, `experiment` or the autopilot service fails at once, naming the PID and command that has the phone, instead of stealing its scrcpy port. The Studio shows "in use by …" on the phone chip and won't start phone jobs until that process ends. The lock is released when the process exits, even after a crash.
- **Clean stops.** A disk that fills up (or turns read-only) during a run stops it instead of recording nothing; other write errors are counted in `summary.json` (`recorder_write_errors`) and recording carries on. A phone that stays unreachable past the reconnect deadline, or a busy phone, ends the command with exit code 2 and one line saying why.
- **Experiment IDs** are reserved in the ledger before the first match, so two experiments started close together can't get the same ID. One that never gets a match is marked `void` with the reason.

### Stuck-screen recovery (automatic)

A result screen that doesn't change for **8 s**, or any other non-battle screen for **15 s**, arms a deterministic walk to HOME inside the live loop:

1. the calibrated buttons for that screen (the normal flow, again);
2. wide saturated buttons found **visually** in the lower frame, rightmost first. This is what recovers a mis-calibrated `ok`: a ladder loss with a reward chest adds "Play Again" and shifts "OK" right, so the calibrated centre lands between them;
3. BACK through scrcpy;
4. force-stop and relaunch once the plan is exhausted (or after 60 s of liveness findings).

A battle whose clock, hand and elixir all stop changing for **30 s** is also treated as over. The purple post-match chest reads as a full elixir bar, so the session would otherwise stay "in battle"; it's recorded as `aborted:battle_no_progress` and handed to the same ladder. Recovery keeps acting on each new screen until HOME. A finished batch walks itself back to HOME before disconnecting, with the normal menu flow suspended so the settle can't queue a new game. The standalone `droid-harness recover` uses the same ladder (`--dry-run`, `--stuck-after`, `--battle-stuck-after`).

---

## 4. Studio: live view and replay inspector

One browser page, served by the harness itself (standard library only, no build step). It shows the phone with what perception found drawn on top, a top-down tactical map in arena tiles, and the numbers the policy decided from. Run it as an app with buttons and settings, or next to a single command with `--ui`.

### The app: `droid-harness` with no arguments

```bash
droid-harness                        # or: droid-harness studio [--port 8765] [--no-open] [--native]
sh tools/install-desktop-entry.sh    # optional: "droid-harness Studio" in your desktop's app menu
```

It finds the checkout (the current folder, or the one the package was installed from), serves the Studio on http://localhost:8765 and opens your browser. Launching it again while it runs just reopens the page. Every button runs the same `droid-harness` command you'd type, as a child process, so the app adds no second path into the bot; nothing in `policy/` changed and no strategy ID moved.

| Section | What it does |
| --- | --- |
| **Live** | **Start preview** streams the phone with what perception reads (`watch`: the bot never taps). **Play** *N* matches in a mode with a strategy (`play`). **More**: upgrade cards (gold only), check upgrades without confirming, recover to the home screen, check setup (`doctor --live`), and a demo without a phone (`sim`). One job uses the phone at a time; Play stops a running preview first. |
| **Matches** | The replay inspector over every match under `data/`. |
| **Refine** | One guided round of Speed 1 then Speed 2 (below). |
| **Settings** | Device preset, adb serial (with **Find phones** from `adb devices`), adb location, folders, Play defaults, Speed 1 limits, the Speed 2 testbed and test, the Studio's address. Saved in `.studio/settings.json` (gitignored). |

The header shows the phone (green when `adb` reaches it), the running job with its elapsed time and a Stop button, and **Activity**: each job's command line, live output and parsed result, also kept in `.studio/jobs/*.log`. Stop sends Ctrl+C (the match in progress is cut short, as in a terminal) and escalates if the job lingers. **Quit the Studio** (bottom of Settings) stops every job and the app.

**Screenshot** (above the phone) saves the frame on screen as a lossless PNG in the screenshot folder (`data/screenshots/` by default), named by time and screen, e.g. `20261128-002149-383-in-battle.png`. With a live view running it's the stream frame at stream resolution (what the bot sees; useful for calibration and templates). With nothing streaming it's `adb screencap` at the phone's full resolution. In Matches it's the recording's frame at the playhead. With **Also save a copy with overlays** on, a second `…-overlay.png` keeps what the view shows (boxes, candidates, touches).

**Taps locked / Taps unlocked** is a safety switch for your own input. It starts locked every time the app starts; a click on the phone then only reminds you. Unlocked, the phone view gets a gold frame: a click taps the phone there, a drag swipes, a long press holds, and **Back** and **Home** send those keys. Input goes through `adb shell input`, mapped from the preview to the phone's real resolution (`wm size` and the profile's `crop`), so it works with or without a job running. If the bot is playing, your taps land in its game too. **Esc** locks again.

**Refine: one guided round of Speed 1 → Speed 2**

1. **Choose a champion and data**: a folder under `data/` that holds recorded matches; 20 or more is a good start, and a button plays more into it.
2. **Find what goes wrong**: `tune-targeted --scan` counts the champion's hits per failure pattern ([§5](#the-three-speeds-in-detail)); the most frequent is preselected.
3. **Search for a fix**: `tune-targeted --pattern … --out configs/strategies/<champion>-<pattern>-<time>.yaml`, with the trial count and limits from Settings. It shows how many hits the fix removes, how much else it changes, and the parameters it set.
4. **Check it offline**: `shadow` and `replay-diff` on the same matches, with the change the search claimed as the budget.
5. **Test on the phone**: `experiment`, champion against candidate, on the testbed from Settings (Training Camp by default) with the dense or pairs test, plus the live view and the running score. It stops a running preview first.
6. **Decide**: an accepted candidate can be promoted (`CHAMPION` moves to it); otherwise the champion stays. **Start the next round** keeps a one-line summary of this round and starts again from the current champion.

Progress is saved in `.studio/refine.json`, so a restart resumes where you were (a step that was running shows as interrupted). On the committed EXP-0001 matches, steps 2–4 took 3 s, 7 s and 5 s.

**Security.** The app listens on 127.0.0.1 unless you change it in Settings. It only answers requests that name this machine in their `Host` header (no DNS rebinding), and every action needs the page's per-start token (no other website can post to it). Anyone who can open the page can drive the phone, so keep it on localhost or an SSH tunnel.

### Next to a single command

```bash
droid-harness play --strategy v6 --ui            # play and watch: http://localhost:8765
droid-harness experiment --champion v4 --candidate v6 --ui   # adds the SPRT strip
droid-harness watch                              # you play; the bot shows what it would do, never taps
droid-harness inspect                            # replay every match under data/
droid-harness inspect data/matches-exp-v4-v6 --match matches-exp-v4-v6/32dc3e473260
droid-harness sim --ui --seconds 60              # try the live view with no phone

# From another machine (e.g. the GPU host runs the bot):
ssh -L 8765:localhost:8765 nick@192.168.1.199    # then open http://localhost:8765
```

`--native` opens the same page in a desktop window instead (`pip install -e ".[gui]"`, which installs pywebview); without pywebview it falls back to the browser. `--open` opens the default browser, `--ui-port` and `--ui-host` change the address (it binds to localhost by default), `--ui-fps` caps the live snapshot rate (15).

**What's on screen**

- **Phone** (left): the live frame (or the decoded recording) with toggleable overlays: detector boxes with class, confidence and HP; tracked units with velocity vectors; the 18×32 tile grid and river; HUD regions; the top candidates as numbered rings; the chosen play as a gold ring with a dashed line to where its target is predicted to be; and fading rings where touches landed.
- **Tactical map**: the same moment in tile space: towers with HP, units by side (air units hollow), candidates and the chosen play. It needs no video, so it's the default for recorded matches whose video was pruned.
- **Right column**: clock, elixir phase and posture; your elixir and the opponent's estimated range; the hand with stale (unread) slots outlined; the decision table (every candidate's `score × weight × posture multiplier = total`, the act threshold as a line, the chosen row in gold, and each rule's reason); the opponent's 8-card cycle (what could be in hand, what's cycling back and how much elixir it takes to return); towers; the experiment strip (record per arm, pairs, dense margin, LLR between its bounds); latency per stage.
- **Replay** adds the elixir tape along the bottom: your elixir, the opponent's range, your plays, their plays and fallen towers over the whole match, with a playhead you can drag. Space plays or pauses, arrow keys step through logged states, Shift+arrows jump between chosen plays.
- **Win chance** (replay, when `models/value.json` exists): a badge with the value model's win probability at the playhead and a line on the tape, smoothed over 2 s. Sharp drops mark the moments worth scrubbing to. Train the model with `droid-harness train-value` ([§8](docs/analyze-matches.md)); `inspect --value <path>` uses another one.

**What it costs the bot.** The brain thread hands the Studio references it already holds (frame, observation, decision, timings, detector boxes): one lock and one tuple assignment per frame. A separate publisher thread samples that at `--ui-fps`, builds the snapshot JSON and the JPEG, and serves them; building took 0.6–0.8 ms per snapshot in the simulator. The Studio lives outside `policy/`, so it doesn't change strategy IDs.

**Replay data.** `inspect` reads `decisions.jsonl` (logged every 5th frame and on every play), `summary.json` and `meta.json`. If `stream.h264` survived retention, it's decoded once in the background at 10 fps. Detector boxes aren't logged, so recorded video shows tracked units projected from their logged tiles. Strategy IDs from older policy code resolve to a name through [`legacy_ids.yaml`](configs/strategies/legacy_ids.yaml); one that still doesn't resolve shows `× weight` derived from `total ÷ score`.

Code: [`src/droid_harness/ui/`](src/droid_harness/ui/) (`telemetry.py` tap and publisher, `snapshot.py` shared schema, `library.py` recorded matches, `server.py` routes, `static/studio.html` the page; for the app, `settings.py`, `jobs.py` child processes, `phone.py` adb input, `control.py` actions and screenshots, `refine.py` the guided round, `launch.py` startup).

---

## 5. Improvement loop

Three speeds: seconds on CPU, hours on the phone, and a coding agent only for changes a parameter can't make. No LLM runs inside the harness. `autopilot` chains Speeds 1 and 2 unattended; the weekly agent job is Speed 3.

```bash
# 0. Pre-flight before every session (add --mode practice to check that flow's buttons)
.venv/bin/droid-harness doctor --live

# The whole loop, unattended (see "Autopilot" below)
.venv/bin/droid-harness autopilot --testbed training_camp --test dense --cycles 0 --ui

# Or step by step:
# 1. Collect games with the champion
.venv/bin/droid-harness play --strategy champion --mode ladder --matches 30 --prune-win-video

# 2. Speed 1: offline, between phone runs (seconds, no phone, no LLM)
.venv/bin/droid-harness tune-targeted --champion v4 --data data --scan          # pattern hits
.venv/bin/droid-harness tune-targeted --champion v4 --data data \
  --out configs/strategies/ladder-vision-v4-t1.yaml                             # 1-2 knob fix
.venv/bin/droid-harness shadow --champion v4 --candidate configs/strategies/ladder-vision-v4-t1.yaml

# 3. Speed 2: paired live test of candidate vs champion. Randomized pairs cancel opponent drift;
#    clearly worse candidates stop early (dense-margin futility); the result goes to ledger/
.venv/bin/droid-harness experiment --champion v4 --candidate configs/strategies/ladder-vision-v4-t1.yaml \
  --mode training_camp --test dense --title "narrower defend trigger" --hypothesis "less over-defending"
.venv/bin/droid-harness ledger        # renders ledger/STRATEGY_LEDGER.md

# 4. Speed 3: a <30 KB digest for a coding agent (the weekly job reads the autopilot's copy)
.venv/bin/droid-harness digest --data data/matches --out data/agent_digest.md

# 5. Housekeeping
.venv/bin/droid-harness retain --data data/matches   # prune win videos, keep loss keyframes
```

Notes:
- Use a new `--balance-epoch` after a game update; experiments are void across updates. They're also void across an upgrade (the `account_levels` recorded on every match changed).
- `tune-offline` (the older value-weighted search, 2–5 knobs) is still there, but it rewards changing decisions inside losing engagements without knowing whether the new decision is better. Prefer `tune-targeted`.

### The three speeds in detail

1. **Speed 1, targeted counterfactual search** (`tune-targeted`; CPU seconds, no phone, no LLM). Each digest failure pattern is a predicate over logged states ([`targeted.py`](src/droid_harness/flywheel/tuning/targeted.py)): `opening_throw` (a play in the first 15 s that leaves you under 3.2 elixir while they may hold ≥ 6.5), `bad_counter_timing` (win condition played while a hard counter they've shown is out of their last four plays, so in hand, and affordable), `over_defend_bleed` (defending a push worth under 3 elixir down to under 2 elixir), `wincon_starved` (≥ 8.5 elixir, a win condition ready in hand, an empty board, and something else played), `spell_inefficiency` (a spell whose own value estimate is negative). The search picks the champion's most frequent pattern (or `--pattern`), tries 1–2 knobs from that pattern's list, and keeps a candidate only when it removes at least `--min-removed` of the hits (default 50 %) while changing at most `--max-collateral` % (default 3 %) of the other decisions. One or two knobs keep each experiment one hypothesis (R8). It's a filter: whether the new decision is better is what Speed 2 measures.
2. **Speed 2, persistent paired live gate** (`experiment`; phone hours, no LLM). One `BotRunner` (detector weights and scrcpy loaded once, `CRPolicy` hot-swapped per match) plays randomized two-game blocks. **Stage A** scores every pair by crowns + tower-HP difference + speed and stops a candidate early when the upper 95 % bound of the mean pair margin is below zero (`--futility-pairs`). **Stage B** decides: `--test pairs` runs the SPRT on discordant pairs (win/loss only), `--test dense` runs an always-valid test on the paired margin itself, which uses every pair rather than only the discordant ones, so it usually needs fewer games ([§12](docs/evaluation.md)). The result goes to the [ledger](ledger/STRATEGY_LEDGER.md).
3. **Speed 3, structural rule** (a coding agent, weekly). The digest (failure clusters, loss stories, matchup matrix and, with a value model, the moments the win chance fell hardest) goes to an agent that adds **one** rule as an opt-in parameter with a unit test, in a new strategy file, as a pull request you review. The scheduled job does this from the autopilot's published reports; numeric tuning of the new rule then goes back to Speed 1.
4. **Tie-breaker, M8 v2 residual ranker** (`learn/label_from_video.py --version 2` + `train_ranker.py`). Per-lane board value, threat ETA and opponent-cycle features (`droid-harness-ranker/2`), engagement-credit advantage-weighted / filtered BC, blended as a bounded residual (`ranker_mode: residual`, `rule_score + w·(p − 0.5)`) so safety and counter gates are never overwritten.

### Autopilot (unattended loop)

`droid-harness autopilot` ([`flywheel/autopilot.py`](src/droid_harness/flywheel/autopilot.py)) runs cycles of:

1. **Farm** `--farm-matches` (20) with the current champion in `--farm-mode` (ladder), then prune clean-win video.
2. **Diagnose.** Retrain the value model on everything farmed (once there are enough matches) and write the digest for this batch.
3. **Propose.** `tune-targeted` on the champion's most frequent failure pattern; if nothing passes, the next one. The candidate is a new file, `configs/strategies/auto/<champion>-<pattern>-<stamp>.yaml`.
4. **Test** it against the champion with a paired experiment on `--testbed` (`training_camp` or `practice` for fixed opponents; `ladder` to confirm), `--test pairs|dense`, capped at `--max-games` with Stage-A futility after `--futility-pairs`.
5. **Promote** on acceptance: [`configs/strategies/CHAMPION`](configs/strategies/CHAMPION) moves to the candidate. Strategy files are never edited, and rejections stay in the ledger so the same idea isn't retried.
6. **Report** to `reports/<stamp>/` (`report.md`, `report.json`, `digest.md`) and `reports/latest.md`. With `--notify-url` it POSTs a one-line summary (an [ntfy.sh](https://ntfy.sh) topic URL puts it on your phone). With `--publish-git` it commits the reports, the ledger, `CHAMPION` and `auto/` to the `autopilot/reports` branch through a separate worktree, so your checkout is never touched, and pushes it.

`--cycles 0` runs until `data/autopilot/STOP` exists (`touch` it to stop after the current cycle). `--ui` serves the Studio for the whole run. The autopilot never writes code: new rules arrive as pull requests from the weekly job, and you merge them.

**Run it as a service** on the bot machine with [`tools/systemd/droid-autopilot.service`](tools/systemd/droid-autopilot.service) (setup steps in the file): it waits for the phone, runs `doctor` on the champion first (warnings don't block it), restarts on failure after 5 minutes, and `loginctl enable-linger` keeps it running after you log out.

**Weekly coding-agent job** (a scheduled task in Claude, Saturdays 14:17 Pacific). It reads `reports/latest.md` and `latest-digest.md` from `autopilot/reports` and does nothing when there's no report from the past 8 days or its previous PR is still open. Otherwise it picks one structural weakness the reports show and parameters didn't fix, implements it as an opt-in parameter (default off, so existing strategies don't change behaviour) with a unit test and a new strategy YAML copied from the champion, checks it with `pytest`, `ruff`, `replay-diff`, `shadow` and a pattern scan, and opens a PR against `main`. It never merges. Merging and letting the autopilot test it is your call.

### What the digest contains

`droid-harness digest --data <dir> --out data/agent_digest.md` writes six deterministic sections (never raw `decisions.jsonl`):

1. **Batch health and drift slices** by chronological quartile: W–L–D with Wilson 95 % CI, crown distribution, median duration, aborts, loop p50/p99, retry rate, 8-card deck-lock rate, triage mix.
2. **Opponent card matchup matrix**: win rate and crown differential when facing each card seen in `opp_deck_seen`.
3. **Rule and posture scorecard**: plays, share, mean and total engagement value, mean `(my_elixir, opp_elixir)` when triggered.
4. **Six failure-pattern detectors**: `opening_throw` (early plays leaving < 3 elixir while they hold ≥ 6.5, then tower damage before 60 s), `wincon_starved` (win condition played ≤ 1 time in a ≥ 120 s match), `over_defend_bleed` (> 75 % of frames below 5 elixir), `spell_inefficiency`, `bad_counter_timing` (win condition into an in-hand, affordable counter vs when it was ≥ 2 cards away), card utilization skew.
5. **Top 8–12 strategy loss stories** with elixir context and the runner-up candidates.
6. **Optional visual pack** (≤ 5 keyframes, < 250 KB) when a perception blind spot is suspected.

### Things only you can do

- **Card levels.** Upgrade cards that survive into the Hog EQ deck (Musketeer, Knight, Fireball); keep Giant, Mini P.E.K.K.A, Archers, Minions and Arrows at minimum. After every upgrade session, update [`configs/accounts/<account>.yaml`](configs/accounts/) ([§6](docs/strategies.md#account-levels)). `doctor` tells you when a strategy's `tier0.spell_tower_damage` no longer matches your spell levels.
- **New cards after an arena unlock.** Play a few matches with `--harvest-templates data/harvest`, then `promote-templates` (or capture by hand with `droid-harness template`; `doctor` flags missing ones), add counter rows or rely on the counter prior, then fine-tune the detector ([§10](docs/detector.md)).
- **Practice Mode is calibrated** (`phone-a`, 2026-11-27): `HOME → menu → battle_log → Practice` starts the match directly — there is no confirm screen. Only two battle-log entries fit on screen without scrolling, so `practice_slot_0/1` cover them and the slot index wraps. Validate another phone's flow with `run --mode practice --matches 1` after `doctor --mode practice` is clean.
- **Autopilot plumbing:** pick an ntfy topic, install the systemd unit, and decide when to merge the weekly agent's PRs.
- **Hog Rider (Arena 5).** Switch to the Hog cycle blueprint in [§7](docs/strategy-playbook.md).
- **M8 ranker** after ~50+ post-digits ladder matches: `python -m droid_harness.learn.label_from_video --version 2 --cards configs/domains/clash_royale/cards.json --min-credit -0.5`, then `train_ranker`, then test it with `experiment` like any candidate.
- Ladder botting can get the account banned; that risk is yours.

### Offline engine: training and tuning without a phone

[`sim/engine.py`](src/droid_harness/sim/engine.py) is a deterministic, headless stand-in for
the game — a local `crforge`, in the spirit of Markov Studios' Clash Royale Bench. It runs
the real `CRPolicy` on both seats at 20 Hz with an equalized reaction delay, real elixir
phases, an 8-card cycle, lane pathing, buildings, spells, towers, king activation, crowns,
overtime and draws. No phone, no account, no detector: a whole match costs milliseconds.

```bash
# one game, or N seat-balanced games, against a strategy, a baseline, or a recorded opponent
droid-harness sim-match --strategy champion --opponent ladder-vision-v4 --games 8
droid-harness sim-match --strategy champion --opponent scripted:cycle --games 8
droid-harness sim-match --strategy champion --opponent recorded:data/matches/<id> --games 4

# round-robin Elo across strategies (Bradley-Terry, anchored at 1500)
droid-harness sim-bench --strategies champion,v4,v6 --games-per-pair 6

# random 1-2 knob search scored by simulated win rate; candidates land in an isolated dir
droid-harness sim-train --strategy champion \
  --opponents mirror,scripted:beatdown,recorded:data/matches/<id> --trials 20 --games 8
```

Opponents:

- `strategy:<alias>` — any checked-in strategy YAML;
- `scripted:<style>` — `beatdown`, `cycle`, `bridgespam`, `passive` cheap baselines;
- `recorded:<match dir>` — a **ghost** that replays that match's opponent plays
  (`opp_spawn_play` events, with their real tiles and timings), so you can train and tune
  against games already on disk;
- `mirror` — the same strategy on both seats.

Every game writes `meta.json`, `decisions.jsonl` and `summary.json` under
`data/training/sim/`; bench and search reports go to `data/training/reports/`; tuning
candidates to `configs/strategies/training/`. That state is isolated from `CHAMPION`, the
ledger and live match data, and gitignored. Simulation is a filter, not a promotion gate: a
candidate that looks good here still goes through `replay-diff`, `shadow` and a paired live
SPRT before it becomes champion.

Combat numbers come from the regenerated card DB (`tools/build_card_db.py`), which now also
carries troop/building damage and attack periods. Cards whose 2023 source record has no
damage get a cost-scaled estimate; recorded unit classes the DB does not know become generic
ground/air troops.

---
