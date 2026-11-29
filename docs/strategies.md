# Strategies: files, rules, promotion

Part of the [droid-harness documentation](../README.md#contents).

**Immutability rule.** Never modify a strategy YAML or counter CSV once it has logged matches. Copy it to a new version (`ladder-vision-v6.yaml` → `ladder-vision-v7.yaml`), update `strategy:` and `parent:`, and point `counters:` at its own CSV. Every strategy gets a 12-character `strategy_id` hashing the YAML, its counter CSV, any ranker model, **and every file under [`policy/`](../src/droid_harness/domains/clash_royale/policy/)**: editing policy code changes every strategy's ID, which voids running experiments. New policy features therefore ship as **opt-in parameters, default off**, batched into one release, with a check that existing strategies make identical decisions on logged states.

**Current strategies.**

| File | ID | Notes |
| --- | --- | --- |
| [`ladder-vision-v4.yaml`](../configs/strategies/ladder-vision-v4.yaml) | `fa95f7aad097` | Former champion (9W–1L near 0 trophies) |
| [`ladder-vision-v6.yaml`](../configs/strategies/ladder-vision-v6.yaml) | `52d2348a1bde` | Pro-rules candidate (EXP-0001 inconclusive) |
| [`ladder-vision-v7.yaml`](../configs/strategies/ladder-vision-v7.yaml) | `1a78bd008a43` | v6 + `level_aware: true`, `level_gap_respect: 0.08` |
| [`ladder-vision-v8.yaml`](../configs/strategies/ladder-vision-v8.yaml) | `95c5a587f1b1` | v7 + the 31-match video-audit fixes (win-condition banking, confidence-gated spells) |
| [`ladder-vision-v9.yaml`](../configs/strategies/ladder-vision-v9.yaml) | `daea90862e53` | Champion ([`CHAMPION`](../configs/strategies/CHAMPION)): v8 + cheap-probe discipline, stricter spell value |

The 2026-11-27 policy release (levels, counter prior) changed every ID: v4 was `639c09fe0c3a` and v6 `ab2d9564c216`. Both make the same decisions as before on all 28,744 logged states. [`legacy_ids.yaml`](../configs/strategies/legacy_ids.yaml) maps old IDs to names so the Studio, ledger and digest still label old matches.

The 2026-11-28 fix release ([#15](https://github.com/Theblackcat98/droid-harness/issues/15): level-aware strategies take tower damage from the account file) moved every ID again; v9 was `62933852a085`, v8 `8d7922131c24` and v4 `094ff06bb8e6`. Every strategy, v4 to v9, with and without the account's levels, makes the same decisions as before on all 113,086 logged states: none of them had an opponent tower in the narrow HP window where the measured arrows damage (44) differs from v9's file (33).

**Champion pointer.** [`configs/strategies/CHAMPION`](../configs/strategies/CHAMPION) holds the path of the current champion, relative to `configs/strategies/`. `--strategy champion` resolves it; the autopilot reads it and moves it when a candidate is accepted.

## Account levels

Card levels change the bot's strength without changing any strategy ID, so they're data: [`configs/accounts/<account>.yaml`](../configs/accounts/) (the account comes from the device profile) holds `king_level` and each deck card's level on the game's unified 1–15 scale; `null` means not recorded yet. Every match records them in `meta.json` as `account_levels`, and an experiment is voided if they change partway.

Perception reads each side's King Level from its Princess Tower max HP (1400 → 1, 1512 → 2, 1624 → 3, 1750 → 4, 1890 → 5, …), so every match also logs the level gap. Both Princess Towers have to agree (a tower first read after it took damage maps to no level and is ignored), and the stored King Level only goes up after two matches in a row read the same higher level, so one misread can't raise it for good. `doctor` compares the file with what it measured and with each strategy's `tier0.spell_tower_damage`.

The upgrader writes the file back after each upgrade, keeping your comments and layout: only the values change. A card whose level is `null` stays `null` after an upgrade (with a warning to fill it in), because a guess could sit below the card's starting level. An upgraded spell's `spell_tower_damage` is carried up one level (×1.1) until you measure it again.

The file can also carry `spell_tower_damage` — the spell-vs-tower damage you measured in game with lethal margin 0 (e.g. `fireball: 75`). That is authoritative: the card DB's per-level damage is flat below level 4, so it derives 97 for a Lv3 Fireball, and an estimate must never override a measurement. Level-aware strategies use it directly in Tier 0's lethal check, ahead of the strategy's own `tier0.spell_tower_damage`, so an upgrade takes effect without a new strategy file. For other strategies `doctor` warns when the file's value no longer matches the measurement (it reports the level-derived value alongside).

With `params.level_aware: true` ([`policy/levels.py`](../src/droid_harness/domains/clash_royale/policy/levels.py)):
- card HP and damage scale by `1.1^(level − start level)` (start levels: common 1, rare 3, epic 6, legendary 9, champion 11). Your cards use the file, falling back to King Level; the opponent's use their inferred King Level;
- kill-aware spells use scaled damage against scaled HP. Tier 0's lethal check takes a spell's tower damage from the account file's measurement first, then `tier0.spell_tower_damage`, then derives it from your levels;
- `level_gap_respect: r` multiplies defense by `1 + r·gap` and divides offense by it when you're under-leveled (`gap` = their King Level − yours).

## Counter prior

A missing row in a counters CSV used to mean "this card never defends against that threat". With `params.counter_prior: true` ([`policy/counter_prior.py`](../src/droid_harness/domains/clash_royale/policy/counter_prior.py)), a missing pair gets a coarse effectiveness from card attributes instead (the card DB has HP, range, unit count, targets and cost, but no DPS or splash): buildings pull building-targeters, swarms and heavy single troops answer tanks, ranged troops answer most things a little, spells only answer what they kill (more for swarms), and catch-all `other_*` threats get a middling value. `Card.can_hit` still gates it, and `counter_prior_scale` scales it. A CSV row always wins, even `0`. This is what lets a new deck, or an opponent card you've never written a row for, get sensible defense on day one.

## Strategy file structure ([`policy/strategy.py`](../src/droid_harness/domains/clash_royale/policy/strategy.py))

| Section | Key fields | Meaning |
| --- | --- | --- |
| Identity | `strategy`, `parent`, `deck`, `win_conditions` | Name, lineage, the exact 8 card keys from [`cards.json`](../configs/domains/clash_royale/), win-condition card(s). |
| Tempo and defense | `act_threshold`, `elixir_weight`, `defend_trigger_tiles`, `defend_horizon_s`, `opening_ms`, `min_action_gap_ms` | Minimum utility to play, elixir penalty, defense radius and ETA horizon. |
| Bridge gating | `min_elixir_to_attack`, `press_opp_elixir_max`, `max_opp_elixir_to_bridge`, `min_elixir_advantage_to_bridge`, `attack_blocked_by_threat_eta_s` | Elixir floors and enemy-elixir ceilings before playing a win condition at the bridge. |
| Counter-push and back build | `counterpush_min_value`, `counterpush_tank_ahead`, `counterpush_tank_bonus`, `giant_back_build`, `giant_safe_build_elixir`, `giant_back_build_score`, `giant_build_block_tiles`, `defense_reserve`, `reserve_penalty`, `giant_back_build_allow_in_opening`, `giant_x1_min_elixir` | Snowball surviving defenders behind a tank; back-build Giant only above a safe elixir level while keeping reserve. |
| Card, cycle and spell IQ | `counter_gate`, `wc_counters`, `counter_in_hand_mult`, `counter_out_mult`, `counter_unaffordable_punish_mult`, `back_build_counter_in_hand_mult`, `cycle_punish_partial_deck`, `use_min_cycle_elixir`, `spell_aware`, `kill_aware_spells`, `save_counters_for_in_hand_threats`, `spell_value_threshold`, `spell_cycle_max_casts` | Scales pushes by the opponent's deck, cycle and affordability; kill-aware spell value; protects tank killers. |
| Pro extensions (v6) | `ignore_chip_tower_hp_frac`, `ignore_chip_max_threat_value`, `opposite_lane_punish`, `punish_min_enemy_cost`, `punish_enemy_back_y`, `punish_min_my_elixir`, `punish_score`, `punish_cards`, `placement.anti_spell_tower_offset` | Tower HP as a resource, opposite-lane punish, anti-spell spacing. |
| Tier 0 reflexes (`tier0:`) | `lethal_margin_hp`, `spell_tower_damage`, `leak_threshold`, `leak_ms`, `leak_card_preference`, `leak_tiles`, `emergency_eta_s`, `emergency_hp_frac` | Unconditional tower-finishing spells, emergency defense below 35 % HP, anti-leak dumps. Set `spell_tower_damage` to **your** card levels. |
| Placement (`placement:`) | `building_pull`, `ranged_standoff_tiles`, `bridge_tiles`, `back_tiles` | Anchor tiles and standoff distance on the 18×32 grid. |
| Weights and postures | `weights`, `posture_multipliers` | Per-rule multipliers and scaling for `OPENING`, `BALANCED`, `DEFEND_LEAD`, `PRESS`, `SPELL_CYCLE`. |
| Counters CSV (`counters:`) | `card,threat,effectiveness` (0..1) | Defense matchup matrix, always subject to `Card.can_hit(flying)`. |
| Levels and counters (2026-11-27) | `level_aware`, `level_gap_respect`, `counter_prior`, `counter_prior_scale` | Level-scaled numbers and the counter prior, below. All off by default. |
| Ranker and advisor | `learned_ranker`, `ranker_mode`, `ranker_residual_weight`, `intent_advisor`, `advisor_may_set` | Optional M8 ranker and M9 advisor (off by default). |

A candidate's final value is `score × weights[rule] × posture_multipliers[posture][family]`; the best one is played if it clears `act_threshold`. The Studio's decision table shows exactly this breakdown.

## Promotion funnel (deterministic gates)

1. **Unit tests and lint:** `pytest -ra && ruff check src/ tests/ tools/`.
2. **Offline counterfactual diff:** how often the candidate changes logged decisions, before any match.
   ```bash
   droid-harness replay-diff --champion v4 --candidate v6 --data data/matches --expected-pct 5.0 --tolerance 4.0
   ```
3. **Shadow scoring and offline search (optional):** `droid-harness shadow` (disagreements × engagement value), `tune-offline`, or Optuna (`flywheel/tuning/optuna_study.py`, `pip install -e ".[tuning]"`).
4. **Paired live test:** `droid-harness experiment` (ladder defaults) or `run-experiment` (Training Camp defaults). Randomized blocks of two (`--test pairs` or `dense`) cancel matchmaking drift; every result goes to [`ledger/experiments.jsonl`](../ledger/experiments.jsonl) and [`ledger/STRATEGY_LEDGER.md`](../ledger/STRATEGY_LEDGER.md). Never use `--test fixed` to promote; use `pairs`/`dense`, or `h2h` for two-phone self-play (`selfplay-schedule`).
5. **Promotion:** move [`CHAMPION`](../configs/strategies/CHAMPION) to the accepted file (the autopilot does this itself).
