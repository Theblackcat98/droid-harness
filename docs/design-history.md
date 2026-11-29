# Design history

Part of the [droid-harness documentation](../README.md#contents).

The design merged a first plan, an outside plan ("Aegis-Droid") and a critique of the first plan. Kept from the first plan: the whole backbone (stack, loops, wire-level details, data strategy with KataCR synthetic sprites, rule engine, logging, evaluation funnel, coach guardrails, macro cache, explicit account scope). Adopted from Aegis: tap-tap + pre-selection, HP-bar strip for ownership and `hp_pct`, an "avoid" column, the AGPL license note, Set-of-Mark/OCR fallbacks for general apps, core + domain plugins with per-phone profiles, display-off runs, deploy-delay lead targeting, discrete postures with reflex invariants, and root-cause triage. Rejected: an NVIDIA-only stack, an LLM in the tactical tier, a 720 px default, an "atomic index" buffer in Python, sparse-keyframe-only recording, and an all-at-once learning stack.

Flaws found and fixed in the first plan: a frame-gap watchdog (scrcpy sends no frames on static screens) → liveness checks; settle detection that waited for frames → quiescence; a hard-coded port → per-device ports; per-unit kill credit (not observable) → engagement value with shared credit; a coach fed perception errors → triage first; BGR templates failing on greyed cards → masked lightness matching; no deploy/travel model → lead targeting; recordings without SPS/PPS → config + pre-roll; excluding "unhealthy" matches from tests (biased) → outcome-blind inclusion; self-play device/account bias → seat swapping; no game-version tracking → `game_version` + `balance_epoch`; unbudgeted storage → retention.

Build notes since: the elixir cap *collapses* the opponent interval (a full bar is known); offense stands down while an unanswered threat is inbound (`attack_blocked_by_threat_eta_s`); a lane stays live while a unit is still advancing toward the river; triage ignores the ~300 ms card-slide window around confirmed plays (it had tagged 89 % of engagements `PERCEPTION`).

## Where the old docs went

| Old file | Now |
| --- | --- |
| `docs/plan.md` | [§11](architecture.md)–[§13](llm-and-android.md) (code skeletons dropped: the real code is in `src/`) |
| `docs/review.md` | [§14](#design-history) |
| `docs/pro-strategy-research.md` | [§7](strategy-playbook.md) (comments in `policy/strategy.py` and `ladder-vision-v6.yaml` still cite it; those files are hashed into strategy IDs, so they weren't edited) |
| `docs/refinement-loop-plan.md` | [§5](../README.md#5-improvement-loop); its measured bottlenecks are in the run log in `todo.md` |
| `docs/phone-a-bringup.md` | [§9](new-phone.md) (reference table) and the run log in `todo.md` |
| `docs/overnight-plan.md` | [§15](troubleshooting.md) (guardrails) and the run log in `todo.md` |
| `docs/run-2026-11-27-recovery-v4-v6.md` | The run log in `todo.md` |
