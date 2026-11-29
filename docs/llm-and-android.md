# LLM roles, learned policy, general Android

Part of the [droid-harness documentation](../README.md#contents).

**Offline coach / agent.** After a batch: digest → **one** proposal (title, hypothesis, evidence, change type, patch, target metric, expected decision-change %) → replay-diff gate → paired SPRT → ledger. Guardrails: patches touch only `configs/strategies/**`, counters and `policy/rules/**`; a rule change ships with a unit test; a replay diff much larger than claimed is rejected; one hypothesis per proposal; the ledger blocks near-duplicates of failed ideas unless the context changed.

**In-match advisor (M9, off by default)** ([`advisor.py`](../src/droid_harness/core/runtime/advisor.py)): every 3–5 s an OpenAI-compatible model reads ~300 tokens of state and may set an allowlisted posture; 1.5 s timeout, ignored after 2× cadence, separate process, never blocks. Enabled only as a strategy variant that wins an SPRT; if it wins, distill it into a small classifier. `droid-harness advise --dry-run` replays a recorded match offline.

**Learned policy (M8).** Data: the bot's logs (`label_from_video` keeps a chosen play only when a `my_play` event proves it happened) plus, later, auto-labeled human demos: `droid-harness watch` records your own matches with your plays as `my_play` events next to what the bot would have done, but the labeler doesn't turn those into demonstrations yet. Model: small network over units, hand, elixir, clock, posture and opponent cycle; numpy MLP behavior cloning → filtered BC → offline RL; ONNX, ~1–2 ms. Deployment: shadow → residual score inside the utility engine → standalone, each step SPRT-gated; the model checksum is part of `strategy_id`.

**General Android (M10).** Same core and tables (task success instead of wins). Observation ladder, cheapest first: the accessibility tree via DroidRun Portal (uiautomator2 behind the same interface; some Android skins restrict it), then templates / small detectors / OCR (RapidOCR) for what the tree can't see (game engines, Flutter canvases, custom WebViews), then a GUI-agent model with a Set-of-Mark overlay. Successful action sequences are cached by `(package, screen signature, goal)` with pre/post-condition checks. Settled = no new frame for `quiet_ms` (scrcpy only sends frames on change) or N near-identical frames, and an unchanged tree hash ([`settle.py`](../src/droid_harness/domains/android_os/settle.py)).

**Risks.**

| Risk | Mitigation |
| --- | --- |
| Account ban | Throwaway accounts |
| Game updates, balance patches | `game_version` + `balance_epoch`; void tests across updates; re-check templates |
| scrcpy protocol changes | Pinned version; protocol tests |
| Thermals, burn-in | Display off, cooling, watch `loop_p99_ms` drift |
| Perception errors steering strategy | Triage before the coach; replay regression |
| Biased win-rate tests | Outcome-blind inclusion, abort-rate comparison, paired blocks |
| Too few matches | Offline filters, dense secondary metrics, meaningful SPRT bounds |
| Disk growth | `retain`, `--prune-win-video` |
| Coach churn | Path allowlist, replay-diff gate, one hypothesis per proposal, ledger dedupe |

## Repository layout

```
configs/device_profiles/            per-phone profiles (phone-a.yaml tracked)
configs/domains/clash_royale/       rois/, tiles/, arena/, templates/, screens/, towers/, digits/, cards.json (local)
configs/strategies/                 strategy YAMLs + counters/*.csv (immutable once played), CHAMPION pointer,
                                    legacy_ids.yaml, auto/ (autopilot candidates)
configs/accounts/                   card and King levels per account
reports/                            autopilot reports (gitignored; published to the autopilot/reports branch)
src/droid_harness/core/             transport (scrcpy, decoder, frame slot), actuate, runtime (brain, liveness,
                                    watchdog, advisor), telemetry (recorder, latency, loopback, soak)
src/droid_harness/domains/clash_royale/   perception/ (incl. template harvesting), policy/ (hashed into strategy IDs),
                                    state, opponent model, account levels, session, menus, recovery, replay, hp_audit
src/droid_harness/domains/android_os/     a11y, settle, Set-of-Mark, skills cache
src/droid_harness/flywheel/         engagements, triage, report, digest, retention, shadow, eval/ (runner, SPRT,
                                    mSPRT, replay diff, live paired runs), tuning/ (targeted, offline, Optuna),
                                    autopilot, coach/, ledger, warehouse
src/droid_harness/learn/            synth, KataCR conversion, datasets, detector/ranker training, labeling,
                                    value model, unseen-card eval
src/droid_harness/ui/               the Studio (live view + replay inspector)
src/droid_harness/sim/              synthetic scene + fake scrcpy server (CI, `sim`)
ledger/                             experiments.jsonl + STRATEGY_LEDGER.md
notebooks/dashboard.py              plain-text / marimo dashboard
tools/                              card DB builder, KataCR fetch, background extraction, bootstrap bot,
                                    systemd/ (autopilot service)
data/                               recordings (gitignored; compact match files are committed selectively)
```
