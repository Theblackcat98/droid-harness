# droid-harness

A Clash Royale bot for a throwaway account: scrcpy streams the game off an Android phone, a
YOLO26 detector reads the board, a utility policy picks plays, and an executor taps them
back. No LLM in the reflex loop — capture → perceive → decide → touch is deterministic code
plus small models; LLMs appear only in offline coaching and an optional advisor.

**Scope and governance.** Ladder play is approved on the throwaway account (operator
override, 2026-11-26). The autopilot farms, measures and opens proposals but never writes
code and never merges; new rules arrive as pull requests that a human merges (#40). The
`practice`/`friendly` screens are not calibrated on `phone-a` yet.

## Layout

| Path | What lives there |
| --- | --- |
| `src/droid_harness/core/` | scrcpy transport, actuation, reflex loop, telemetry, liveness/recovery |
| `src/droid_harness/domains/clash_royale/` | cards, arena, perception, tracker, policy (`policy/` — hashed into every strategy ID), menus, recovery |
| `src/droid_harness/sim/` | offline deterministic engine: `sim-match`, `sim-bench`, `sim-train` |
| `src/droid_harness/flywheel/` | experiments (SPRT), ledger, digest, triage, coach, autopilot, retention |
| `configs/strategies/` | versioned strategy YAMLs + `counters/` CSVs; `CHAMPION` names the live one |
| `configs/accounts/` | measured card levels and spell tower damage — data, never guesses |
| `tools/` | `build_card_db.py` (owns `configs/domains/clash_royale/cards.json`), detector data scripts, systemd unit |

Run tests with `PYTHONPATH=src python -m pytest -q`; lint with `ruff check src tests tools`.

## Rules that bite (each enforced by a test or the CLI)

1. **Strategies are immutable once they have logged matches.** Copy to a new version, set
   `parent:`, point `counters:` at its own CSV. Every file under
   `domains/clash_royale/policy/` is hashed into every `strategy_id` — even comment edits
   move every ID, which voids running experiments, so stale citations inside those files
   are left alone on purpose. Funnel and details: [docs/strategies.md](docs/strategies.md).
2. **A measurement beats an estimate.** The account file's `spell_tower_damage` overrides
   the generated card DB; `doctor` warns when they drift.
3. **Promotion is gated.** `replay-diff` → `shadow` → paired SPRT (`--test pairs` or
   `dense`, never `fixed`); the offline simulator is a filter, not a gate. Bump
   `--balance-epoch` after every game update — experiments spanning an update are void.
4. **One process per phone.** A machine-wide flock makes the second run exit 2.
5. **Generated artefacts are not hand-edited or tracked** (the generated card DB, the
   ledger's markdown view — regenerate with `droid-harness ledger`, match data, digests).
   New plan/run-log files in git fail CI (`tests/test_docs_hygiene.py`): history
   and the issue tracker are the archive, not the tree.

## Commands you will actually use

`droid-harness play` · `droid-harness doctor` · `droid-harness recover` ·
`droid-harness experiment` / `droid-harness run-experiment` · `droid-harness replay-diff` ·
`droid-harness shadow` · `droid-harness analyze` · `droid-harness digest` ·
`droid-harness ledger` · `droid-harness sim-match` / `droid-harness sim-bench` /
`droid-harness sim-train` · `droid-harness studio` · `droid-harness autopilot` ·
`droid-harness template` / `droid-harness promote-templates` · `droid-harness watch`.
`droid-harness --help` is the full index; every name here is lint-checked against `cli.py`.

## Docs

Each file below survived the 2026-12-11 docs audit because an agent needs it; keep them
linked (`tests/test_docs_hygiene.py` fails on orphans and broken links):

- [docs/strategies.md](docs/strategies.md) — immutability, strategy IDs, account levels, counter prior, promotion funnel.
- [docs/evaluation.md](docs/evaluation.md) — paired SPRT and dense stats, the inclusion rule, what a real edge costs in games.
- [docs/architecture.md](docs/architecture.md) — design constraints and traps: decode rules, latency, license, non-goals.
- [docs/troubleshooting.md](docs/troubleshooting.md) — ops runbook: ADB, device lock, disk, AMD GPU, systemd, Studio safety.
- [docs/new-phone.md](docs/new-phone.md) — bring-up checklist, calibration, the scrcpy v2.4 wire-format pin.
- [docs/sources.md](docs/sources.md) — external sources, papers, licenses.

## Operator-only work

Card upgrades and re-measuring `spell_tower_damage` after them; phone hygiene (cable,
cooling, stay-awake); merging autopilot PRs; the public/private and licensing decisions
(#24, #27).
