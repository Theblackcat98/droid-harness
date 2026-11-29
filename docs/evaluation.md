# Evaluation and statistics

Part of the [droid-harness documentation](../README.md#contents).

**Opponent pools.** Training Camp (baseline); the ladder (approved on the throwaway account; trophy-based matchmaking keeps moving the pool, so only paired comparisons are meaningful); a Practice gauntlet of 10–20 archetypes from your battle log (keep opponents where the champion wins 15–85 %); two-phone self-play with strategy ↔ (phone, account) swapped every game so device and card-level bias cancel.

**Inclusion rule (fixed before results):** count every completed match. Exclude only infrastructure aborts and compare abort rates between arms (an arm that aborts more is failing). Never exclude by triage tags. Every match records `game_version` and `balance_epoch`; an experiment that spans an update is void.

**Sample size.** ~3–5 min per match plus menus → ~10–15 matches/hour per phone. 95 % Wilson interval at 50 %: ±13 pts at 50 games, ±10 at 100, ±7 at 200, ±5 at 400.

| True candidate edge (H1) | ≈ Elo | Avg decisive comparisons to decide (H0 = 50 %, α = β = 0.05) | Hours at 12/h, one phone |
| --- | --- | --- | --- |
| 55 % | +35 | ~530 | ~44 |
| 58 % | +56 | ~205 | ~17 |
| 60 % | +70 | ~130 | ~11 |
| 65 % | +108 | ~57 | ~5 |

In the paired test only **discordant pairs** count, so the games needed are this number divided by the share of discordant pairs (~40–50 % at a 25–50 % win rate): several hundred games for a +8-point edge. Filter candidates offline and test changes worth having.

**Dense test** (`--test dense`). Each pair contributes the difference of `dense_match_score` (result, crowns, tower-HP difference when all six towers were read, speed), so win-win and loss-loss pairs count too. An always-valid mixture SPRT (mSPRT; Johari et al.) on the mean difference x̄ over n pairs, with plug-in variance σ² and mixture scale τ (`--dense-tau`, the margin difference you care about, default 0.5):

  Λₙ = √(σ² / (σ² + nτ²)) · exp(n²τ²x̄² / (2σ²(σ² + nτ²)))

It decides when Λₙ ≥ 1/α, in the direction of x̄, and can be checked after every pair without inflating the error rate. It measures margin, not win rate directly: a candidate that wins bigger and loses smaller is "better" even before it wins more often. Confirm an accepted dense result on the ladder with `pairs` when the decision matters.

**SPRT** ([`sprt.py`](../src/droid_harness/flywheel/eval/sprt.py)): `LLR = wins·ln(p1/p0) + losses·ln((1−p1)/(1−p0))`, accept at `ln((1−β)/α)`, reject at `ln(β/(1−α))`. Non-regression changes use bounds like [0.47, 0.50]. `pairs` (default) tests whether the candidate wins discordant pairs > 50 %; draws are the middle score; aborted slots are replayed. Stage A futility uses the dense pair margin.

**Optuna** (`flywheel/tuning/optuna_study.py`): search over `params`, `tier0` and posture multipliers; one trial = a block of ~8 matches; objective = crown + tower-HP differential; ≤ 30 trials per study. The best trial is a candidate that still goes through the funnel.
