# Strategy playbook

Part of the [droid-harness documentation](../README.md#contents).

Synthesized from web research (2026-11-26) on top-ladder macro and micro play and the Arena 1–5 card progression, translated into engine capabilities and valid strategy YAML.

## Archetypes

High-win-rate ladder decks exploit elixir and cycle rather than spamming one lane: control and bridge-spam hybrids (force elixir splits across both lanes, turn clean defense into immediate counter-pressure), anchored control beatdown (one tank or ranged anchor plus high-value defenders, two spells and cheap cycle), and 2.6–3.0 cycle or spell bait (out-rotate the opponent's one counter).

| Archetype | Win conditions | How it wins | Edge against | Weak against |
| --- | --- | --- | --- | --- |
| Beatdown | Giant, Golem, Lava Hound, Electro Giant | Survive single elixir, back-plant the tank at +2..+4 or in double elixir, stack DPS behind it | Control, siege | Fast cycle and bridge-spam punishes; hard tank killers |
| Cycle | Hog Rider, Wall Breakers, Miner | 2.6–3.0 average; out-cycle the counter building or spell, defend positively | Beatdown | Overlapping counters, heavy splash |
| Control | Graveyard, Miner + Poison, Royal Giant + Fisherman | +2..+4 trades, full-HP defenders become counter-pushes | Bridge spam, aggro | Multi-wave beatdown in double/triple elixir |
| Spell bait | Goblin Barrel, Goblin Drill, Skeleton Barrel | Bait the small spell, punish during its 3-card cooldown | Single-spell decks | Two small spells or fast cycle |
| Bridge spam | Battle Ram, Ram Rider, Bandit, Prince | Punish the opposite lane whenever the opponent invests ≥ 5 in the back | Back-plant beatdown, siege | Cheap cycle with disciplined reserves |
| Siege | X-Bow, Mortar | Protect a building on your side; spell-cycle the rest | Control without a big tank | Tanks that soak building fire |

## Upgrade path: starter deck → 2.6 Hog EQ (`<account>`)

Ladder climbing raises opponents' card levels, so **gold and wildcards go only into cards that survive into the Hog EQ cycle deck** (Hog Rider, Earthquake [Fireball until Arena 9], The Log / Barbarian Barrel [Arrows until unlocked], Musketeer / Firecracker, Cannon, Knight / Ice Golem, Skeletons, Ice / Fire Spirit):

1. **Now (Arena 1 → King Level 2):** one cheap upgrade reaches King Level 2 (+112 Princess HP, +168 King HP, +8 % tower DPS) and unlocks Bone Pit. Musketeer, Knight and Fireball can be upgraded freely: all three carry through Arena 9.
2. **Arena 2 (Bone Pit, 400+):** unlock and slot Skeletons. Optional bridge card: Valkyrie or Bomber, without spending gold on Giant, Minions or Archers.
3. **Arena 3 (Barbarian Bowl, 800+):** Cannon (the Hog deck's building) and Barbarian Barrel (replaces Arrows).
4. **Arena 4 (Spell Valley, 1400+):** Fire Spirit or Electro Spirit.
5. **Arena 5 (Builder's Workshop, 1600+):** Hog Rider: switch from Giant beatdown to the Hog cycle blueprint (`[hog_rider, knight, cannon, musketeer, skeletons, fire_spirit, fireball, barbarian_barrel]`, average 2.8).
6. **Arena 8–9:** Ice Spirit / Ice Golem, then Earthquake: full Hog EQ.

> **Before a new card goes into `deck:`** capture its `affordable` and `greyed` templates, add counter rows to its CSV, and add `<unit>_me` / `<unit>_opp` to `models/classes.txt` if the detector lacks it (then retrain, [§10](detector.md)).

## Eight mechanics the engine models

1. **Elixir gap and phase pacing.** Regeneration: 1 per 2.8 s in single, 1.4 s in double, ~0.9 s in triple overtime. Spending down to < 3 while the opponent holds 7.5–10 loses to opposite-lane rushes (v5's three ~95 s 0–3 losses opened with 1.1 s back Giants at 7.2–7.5 elixir). Never back-plant a Giant in single elixir unless at ≥ 8.5 (keeping ≥ 3.5 in reserve) or after a positive defense.
2. **Four-card cycle and the elixir cost to return a counter.** A played card returns only after four other plays. If `opp_elixir + regen < min_cycle_elixir_to_return(counter)`, the win condition has an open window (`CycleTracker.min_cycle_elixir_to_return`).
3. **Opposite-lane punish vs same-lane build.** When they spend ≥ 5 behind their King Tower in single elixir, punish the other lane if even or ahead; always keep one anti-punish card affordable when back-building.
4. **Counter-push snowballing.** Defend on your side at a +2..+4 profit, then plant the tank in front of the survivors before they cross.
5. **Tower HP as a resource.** On a healthy Princess Tower (> 60 %), accept 200–350 chip from low-value pokes rather than spending 3 elixir every 5 s; respect high-DPS threats and swarms.
6. **Tile geometry** ([`arena.py`](../src/droid_harness/domains/clash_royale/arena.py)). Center building pull at `x 7.5–10.5, y ≈ 10.5` drags building-targeters through both towers; cross-lane melee kite near `(7.5–10.5, 11–13)`; ranged defenders 3–4 tiles behind the contact tile; units are tracked by their foot (shadow) tile.
7. **Spell value discipline.** No Fireball on a lone tank; spread backline defenders ≥ 3.5 tiles from your own towers when they hold Fireball or Poison.
8. **Overtime spell cycle.** With ≤ 2–3 spells needed to finish a low tower in overtime, defend and rotate spells onto it (`SPELL_CYCLE`).

## Capability audit

| Mechanic | State | Mechanism |
| --- | --- | --- |
| Elixir-gated bridge pushes and Giant back-build | YAML | `max_opp_elixir_to_bridge`, `min_elixir_advantage_to_bridge`, `giant_safe_build_elixir`, `giant_build_block_tiles`, `defense_reserve`, `reserve_penalty` |
| Counter availability and affordability | YAML | `counter_gate`, `wc_counters`, `counter_in_hand_mult`, `counter_out_mult`, `counter_unaffordable_punish_mult`, `cycle_punish_partial_deck`, `back_build_counter_in_hand_mult` |
| Kill-aware spells, Minions vs Arrows | YAML | `spell_aware`, `kill_aware_spells`, `spell_value_threshold`, `tier0.spell_tower_damage` |
| Save tank killers while cycling | YAML | `save_counters_for_in_hand_threats` ([`rules/cycle.py`](../src/droid_harness/domains/clash_royale/policy/rules/cycle.py)) |
| Counter-push tank ahead | YAML | `counterpush_tank_ahead`, `counterpush_tank_bonus`, `counterpush_min_value` |
| Overtime spell cycle | YAML | `posture.py::SPELL_CYCLE`, `spell_cycle_max_casts`, `tier0.lethal_spell` |
| Opening / single-elixir guard on Giant back-build | Code, v6 | `giant_back_build_allow_in_opening: false`, `giant_x1_min_elixir` |
| `min_cycle_elixir_to_return` in scoring | Code, v6 | `use_min_cycle_elixir: true` |
| Tower-HP-as-resource chip filter | Code, v6 | `ignore_chip_tower_hp_frac`, `ignore_chip_max_threat_value` |
| `OppositeLanePunish` rule | Code, v6 | `opposite_lane_punish` and `punish_*` |
| Cross-lane kite, anti-spell offset | Code, v6 | `placement.anti_spell_tower_offset` (3.2 tiles) |
| Predictive pre-hover Arrows on a bridge Giant push | Open | Preselect Arrows ahead of the Giant when Skeleton Army or Minion Horde can be played |

## Blueprints

Each uses only keys accepted by `StrategySpec`. **Blueprint 1** is checked in as [`ladder-vision-v6.yaml`](../configs/strategies/ladder-vision-v6.yaml) (+ [`counters/ladder-vision-v6.csv`](../configs/strategies/counters/ladder-vision-v6.csv)): it fixes v5's opening throws with `defense_reserve: 2.5` and `giant_safe_build_elixir: 8.6`, narrower hard-counter `wc_counters`, moderate multipliers (0.55 / 1.45) and the v6 extensions above. The others need templates and detector classes for their cards before use. They ship with `counters: null`, so **add `counter_prior: true` and `level_aware: true` to their `params:`** when you instantiate one: without the prior a card with no CSV row never defends, and with `level_aware` you can leave `tier0.spell_tower_damage` empty and let your account levels supply it ([§6](strategies.md#account-levels)). Write CSV rows only where the prior is wrong.

<details><summary>Blueprint 2: 2.6 Hog cycle (<code>pro-hog-cycle-blueprint</code>)</summary>

Out-rotates building counters (Cannon, Tesla, Tombstone, Inferno Tower) with high bridge tempo.

```yaml
strategy: pro-hog-cycle-blueprint
parent: null
deck: [hog_rider, ice_golem, cannon, musketeer, skeletons, ice_spirit, fireball, the_log]
win_conditions: [hog_rider]
params:
  act_threshold: 0.08
  elixir_weight: 0.25
  defend_trigger_tiles: 11.5
  defend_horizon_s: 7.5
  min_elixir_to_attack: 4.5
  press_opp_elixir_max: 4.5
  max_opp_elixir_to_bridge: 6.5
  min_elixir_advantage_to_bridge: 1.0
  spell_value_threshold: 3.5
  spell_cycle_max_casts: 4
  opening_ms: 12000
  min_action_gap_ms: 350
  counter_push_bonus: 0.45
  counterpush_min_value: 2.0
  counterpush_tank_ahead: true
  counterpush_tank_bonus: 0.20
  giant_back_build: false
  attack_blocked_by_threat_eta_s: 5.5
  counter_gate: true
  wc_counters: [cannon, tesla, tombstone, bomb_tower, inferno_tower, mini_pekka, pekka, skeleton_army, tornado, fisherman]
  counter_in_hand_mult: 0.40
  counter_out_mult: 1.60
  counter_unaffordable_punish_mult: 1.35
  cycle_punish_partial_deck: true
  defense_reserve: 1.5
  reserve_penalty: 0.65
  spell_aware: true
  kill_aware_spells: true
  save_counters_for_in_hand_threats: false
tier0:
  lethal_margin_hp: 20
  spell_tower_damage: {fireball: 207, the_log: 58}  # update to your card levels
  leak_threshold: 9.2
  leak_ms: 600
  leak_card_preference: [skeletons, ice_spirit, ice_golem, the_log, musketeer]
  emergency_eta_s: 1.6
  emergency_hp_frac: 0.35
placement:
  building_pull: {left: [8.0, 10.5], right: [10.0, 10.5]}
  ranged_standoff_tiles: 3.5
  bridge_tiles: {left: [2.5, 14.0], right: [15.5, 14.0]}  # edge hog pig-push alignment
weights:
  defend.lane_threat: 1.05
  defend.air_threat: 1.05
  offense.win_condition_when_opp_low: 1.15
  offense.counter_push: 0.85
  spell.value: 0.90
  spell.tower_chip: 0.85
  opening.safe_first_play: 1.0
  cycle.cheap_cycle: 1.20
posture_multipliers:
  OPENING:     {offense: 0.7, cycle: 1.4}
  DEFEND_LEAD: {offense: 0.8, defend: 1.35}
  PRESS:       {offense: 1.5, cycle: 1.2}
  SPELL_CYCLE: {spell: 2.2, offense: 0.7}
counters: null  # add a counters CSV covering hog/tank/swarm defense
```
</details>

<details><summary>Blueprint 3: control / counter-push (<code>pro-control-blueprint</code>)</summary>

Positive defensive trades first, high counter-push reward, strict anti-punish reserve.

```yaml
strategy: pro-control-blueprint
parent: null
deck: [royal_giant, knight, baby_dragon, mini_pekka, skeletons, bomber, fireball, arrows]
win_conditions: [royal_giant]
params:
  act_threshold: 0.10
  elixir_weight: 0.45
  defend_trigger_tiles: 10.5
  defend_horizon_s: 7.5
  min_elixir_to_attack: 6.5
  press_opp_elixir_max: 3.5
  max_opp_elixir_to_bridge: 5.0
  min_elixir_advantage_to_bridge: 2.5
  spell_value_threshold: 4.0
  spell_cycle_max_casts: 3
  opening_ms: 20000
  min_action_gap_ms: 350
  counter_push_bonus: 0.85
  counterpush_min_value: 2.5
  counterpush_tank_ahead: true
  counterpush_tank_bonus: 0.30
  giant_back_build: false
  attack_blocked_by_threat_eta_s: 6.5
  counter_gate: true
  wc_counters: [inferno_tower, mini_pekka, pekka, barbarians, goblin_cage, cannon, tombstone]
  counter_in_hand_mult: 0.45
  counter_out_mult: 1.50
  counter_unaffordable_punish_mult: 1.35
  cycle_punish_partial_deck: true
  defense_reserve: 3.0
  reserve_penalty: 0.45
  spell_aware: true
  kill_aware_spells: true
  save_counters_for_in_hand_threats: true
tier0:
  lethal_margin_hp: 25
  spell_tower_damage: {fireball: 207, arrows: 93}
  leak_threshold: 9.4
  leak_ms: 900
  leak_card_preference: [skeletons, bomber, knight, baby_dragon]
  emergency_eta_s: 1.8
  emergency_hp_frac: 0.35
weights:
  defend.lane_threat: 1.15
  defend.air_threat: 1.15
  offense.win_condition_when_opp_low: 0.90
  offense.counter_push: 1.15
  spell.value: 0.95
  spell.tower_chip: 0.65
  opening.safe_first_play: 1.0
  cycle.cheap_cycle: 1.0
posture_multipliers:
  OPENING:     {offense: 0.4, defend: 1.1, cycle: 1.2}
  DEFEND_LEAD: {offense: 0.6, defend: 1.4}
  PRESS:       {offense: 1.4}
  SPELL_CYCLE: {spell: 2.0, defend: 1.2, offense: 0.5}
counters: null
```
</details>

<details><summary>Blueprint 4: dual-lane bridge spam (<code>pro-bridgespam-blueprint</code>)</summary>

Punishes opponent elixir deficits immediately while holding P.E.K.K.A and Musketeer for heavy defense.

```yaml
strategy: pro-bridgespam-blueprint
parent: null
deck: [battle_ram, bandit, pekka, prince, musketeer, minions, fireball, arrows]
win_conditions: [battle_ram, prince]
params:
  act_threshold: 0.08
  elixir_weight: 0.30
  defend_trigger_tiles: 12.0
  defend_horizon_s: 8.0
  min_elixir_to_attack: 4.5
  press_opp_elixir_max: 5.0
  max_opp_elixir_to_bridge: 6.0
  min_elixir_advantage_to_bridge: 1.0
  spell_value_threshold: 3.5
  spell_cycle_max_casts: 2
  opening_ms: 12000
  min_action_gap_ms: 350
  counter_push_bonus: 0.70
  counterpush_min_value: 2.5
  counterpush_tank_ahead: true
  counterpush_tank_bonus: 0.30
  giant_back_build: false
  attack_blocked_by_threat_eta_s: 5.0
  counter_gate: true
  wc_counters: [tombstone, goblin_cage, cannon, barbarians, skeleton_army, valkyrie, mega_knight]
  counter_in_hand_mult: 0.60
  counter_out_mult: 1.45
  counter_unaffordable_punish_mult: 1.40
  cycle_punish_partial_deck: true
  defense_reserve: 2.0
  reserve_penalty: 0.55
  spell_aware: true
  kill_aware_spells: true
  save_counters_for_in_hand_threats: true
  opposite_lane_punish: true
tier0:
  lethal_margin_hp: 20
  spell_tower_damage: {fireball: 207, arrows: 93}
  leak_threshold: 9.0
  leak_ms: 700
  leak_card_preference: [bandit, minions, battle_ram, knight]
  emergency_eta_s: 1.6
  emergency_hp_frac: 0.35
weights:
  defend.lane_threat: 1.0
  defend.air_threat: 1.0
  offense.win_condition_when_opp_low: 1.25
  offense.counter_push: 1.0
  spell.value: 0.85
  spell.tower_chip: 0.5
  opening.safe_first_play: 0.9
  cycle.cheap_cycle: 1.0
posture_multipliers:
  OPENING:     {offense: 0.8, cycle: 1.1}
  DEFEND_LEAD: {offense: 0.7, defend: 1.3}
  PRESS:       {offense: 1.6}
  SPELL_CYCLE: {spell: 1.8, offense: 0.7}
counters: null
```
</details>

<details><summary>Blueprint 5: spell bait (<code>pro-spellbait-blueprint</code>)</summary>

Holds Goblin Barrel while their small spell is in hand and affordable, spikes as soon as it leaves the cycle, finishes with Rocket in overtime.

```yaml
strategy: pro-spellbait-blueprint
parent: null
deck: [goblin_barrel, princess, goblin_gang, knight, valkyrie, inferno_tower, rocket, the_log]
win_conditions: [goblin_barrel]
params:
  act_threshold: 0.08
  elixir_weight: 0.35
  defend_trigger_tiles: 12.0
  defend_horizon_s: 8.5
  min_elixir_to_attack: 4.0
  press_opp_elixir_max: 5.0
  max_opp_elixir_to_bridge: 7.5
  min_elixir_advantage_to_bridge: 0.5
  spell_value_threshold: 4.5
  spell_cycle_max_casts: 4
  opening_ms: 15000
  min_action_gap_ms: 350
  counter_push_bonus: 0.40
  counterpush_min_value: 2.0
  counterpush_tank_ahead: true
  counterpush_tank_bonus: 0.25
  giant_back_build: false
  attack_blocked_by_threat_eta_s: 5.5
  counter_gate: true
  wc_counters: [the_log, arrows, zap, barbarian_barrel, giant_snowball]
  counter_in_hand_mult: 0.35
  counter_out_mult: 1.70
  counter_unaffordable_punish_mult: 1.45
  cycle_punish_partial_deck: true
  defense_reserve: 2.5
  reserve_penalty: 0.60
  spell_aware: true
  kill_aware_spells: true
  save_counters_for_in_hand_threats: false
tier0:
  lethal_margin_hp: 25
  spell_tower_damage: {rocket: 371, the_log: 58}
  leak_threshold: 9.2
  leak_ms: 700
  leak_card_preference: [princess, the_log, knight, goblin_gang]
  emergency_eta_s: 1.7
  emergency_hp_frac: 0.35
weights:
  defend.lane_threat: 1.1
  defend.air_threat: 1.1
  offense.win_condition_when_opp_low: 1.25
  offense.counter_push: 0.70
  spell.value: 0.90
  spell.tower_chip: 1.10
  opening.safe_first_play: 1.0
  cycle.cheap_cycle: 1.25
posture_multipliers:
  OPENING:     {offense: 0.85, cycle: 1.3}
  DEFEND_LEAD: {offense: 0.70, defend: 1.35}
  PRESS:       {offense: 1.55}
  SPELL_CYCLE: {spell: 2.4, defend: 1.3, offense: 0.6}
counters: null
# Goblin Barrel casts on tower coordinates would benefit from a dedicated spell-wincon placement rule.
```
</details>
