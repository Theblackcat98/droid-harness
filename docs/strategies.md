# Strategies: files, rules, promotion

Part of the [droid-harness documentation](../README.md).

**Immutability rule.** Never modify a strategy YAML or counter CSV once it has logged
matches. Copy it to a new version (`ladder-vision-v6.yaml` → `ladder-vision-v7.yaml`),
update `strategy:` and `parent:`, and point `counters:` at its own CSV. Every strategy gets
a 12-character `strategy_id` hashing the YAML, its counter CSV, any ranker model, **and
every file under [`policy/`](../src/droid_harness/domains/clash_royale/policy/)**: editing
policy code changes every strategy's ID, which voids running experiments. New policy
features therefore ship as **opt-in parameters, default off**, batched into one release,
with a `replay-diff` check that existing strategies make identical decisions on logged
states. When IDs move, add the old ones to
[`configs/strategies/legacy_ids.yaml`](../configs/strategies/legacy_ids.yaml) so old
matches keep their labels. (Precedent: the 2026-11-27 levels release and the 2026-11-28
account-damage fix each moved every ID; both were verified decision-identical on all logged
states first. Comments in `policy/` and old YAMLs still cite `docs/pro-strategy-research.md`,
which no longer exists — they cannot be edited, see the immutability rule.)

**Knob vocabulary.** What each parameter does is defined where it is read, not in docs:
`Params`/`DEFAULT_PARAMS` and `Tier0Params` in
[`policy/strategy.py`](../src/droid_harness/domains/clash_royale/policy/strategy.py)
(inline comments), placement in
[`policy/placement.py`](../src/droid_harness/domains/clash_royale/policy/placement.py).

**Champion pointer.** [`configs/strategies/CHAMPION`](../configs/strategies/CHAMPION) holds
the current champion's path relative to `configs/strategies/`. `--strategy champion`
resolves it; the autopilot reads it and moves it when a candidate is accepted.
`tests/test_docs_hygiene.py` fails if it names a file that does not load.

## Account levels

Card levels change the bot's strength without changing any strategy ID, so they're data:
[`configs/accounts/<account>.yaml`](../configs/accounts/) (the account comes from the
device profile) holds `king_level` and each deck card's level on the game's unified 1–15
scale; `null` means not recorded yet. Every match records them in `meta.json` as
`account_levels`, and an experiment is voided if they change partway.

Perception reads each side's King Level from its Princess Tower max HP (1400 → 1, 1512 → 2,
1624 → 3, 1750 → 4, 1890 → 5, …), so every match also logs the level gap. Both Princess
Towers have to agree (a tower first read after it took damage maps to no level and is
ignored), and the stored King Level only goes up after two matches in a row read the same
higher level, so one misread can't raise it for good. `doctor` compares the file with what
it measured and with each strategy's `tier0.spell_tower_damage`.

The upgrader writes the file back after each upgrade, keeping your comments and layout:
only the values change. A card whose level is `null` stays `null` after an upgrade (with a
warning to fill it in), because a guess could sit below the card's starting level. An
upgraded spell's `spell_tower_damage` is carried up one level (×1.1) until you measure it
again.

The file can also carry `spell_tower_damage` — the spell-vs-tower damage you measured in
game with lethal margin 0 (e.g. `fireball: 75`). That is authoritative: the card DB's
per-level damage is flat below level 4, so it derives 97 for a Lv3 Fireball, and an estimate
must never override a measurement. Level-aware strategies use it directly in Tier 0's
lethal check, ahead of the strategy's own `tier0.spell_tower_damage`, so an upgrade takes
effect without a new strategy file. For other strategies `doctor` warns when the file's
value no longer matches the measurement (it reports the level-derived value alongside).

With `params.level_aware: true`
([`policy/levels.py`](../src/droid_harness/domains/clash_royale/policy/levels.py)):

- card HP and damage scale by `1.1^(level − start level)` (start levels: common 1, rare 3,
  epic 6, legendary 9, champion 11). Your cards use the file, falling back to King Level;
  the opponent's use their inferred King Level;
- kill-aware spells use scaled damage against scaled HP. Tier 0's lethal check takes a
  spell's tower damage from the account file's measurement first, then
  `tier0.spell_tower_damage`, then derives it from your levels;
- `level_gap_respect: r` multiplies defense by `1 + r·gap` and divides offense by it when
  you're under-leveled (`gap` = their King Level − yours).

## Counter prior

A missing row in a counters CSV used to mean "this card never defends against that threat".
With `params.counter_prior: true`
([`policy/counter_prior.py`](../src/droid_harness/domains/clash_royale/policy/counter_prior.py)),
a missing pair gets a coarse effectiveness from card attributes instead (the card DB has
HP, range, unit count, targets and cost, but no DPS or splash): buildings pull
building-targeters, swarms and heavy single troops answer tanks, ranged troops answer most
things a little, spells only answer what they kill (more for swarms), and catch-all
`other_*` threats get a middling value. `Card.can_hit` still gates it, and
`counter_prior_scale` scales it. A CSV row always wins, even `0`. This is what lets a new
deck, or an opponent card you've never written a row for, get sensible defense on day one.

Corollary (the blueprint trap): a strategy that ships `counters: null` **must** set
`counter_prior: true` — without the prior, a card with no CSV row never defends. Write CSV
rows only where the prior is wrong.

## Promotion funnel (deterministic gates)

1. **Unit tests and lint:** `pytest -ra && ruff check src/ tests/ tools/`.
2. **Offline counterfactual diff:** how often the candidate changes logged decisions,
   before any match.
   ```bash
   droid-harness replay-diff --champion v13 --candidate v16 --data data/matches --expected-pct 5.0 --tolerance 4.0
   ```
3. **Shadow scoring and offline search (optional):** `droid-harness shadow` (disagreements ×
   engagement value); Optuna lives in `flywheel/tuning/optuna_study.py` but is not wired to
   the runner yet (#32).
4. **Paired live test:** `droid-harness experiment` (ladder defaults) or `run-experiment`
   (Training Camp defaults). Randomized blocks of two (`--test pairs` or `dense`) cancel
   matchmaking drift; every result appends to
   [`ledger/experiments.jsonl`](../ledger/experiments.jsonl), and `droid-harness ledger`
   renders the markdown view on demand. Never use `--test fixed` to promote; use
   `pairs`/`dense`, or `h2h` for two-phone self-play.
5. **Promotion:** move [`CHAMPION`](../configs/strategies/CHAMPION) to the accepted file
   (the autopilot does this itself).
