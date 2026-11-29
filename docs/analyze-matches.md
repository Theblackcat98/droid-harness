# Analyze matches

Part of the [droid-harness documentation](../README.md#contents).

All analytics run on recorded directories, with no API calls:

```bash
# Lane engagements, triage tags (PERCEPTION/EXECUTION/LATENCY/STRATEGY/OK), DuckDB ingest, report
droid-harness analyze --data data/matches-batch --db data/warehouse.duckdb

# Plain-text dashboard: win rate with CI by strategy and game version, rule/posture value, triage mix, loop p99
python notebooks/dashboard.py data/matches-batch

# Scrub any match visually
droid-harness inspect data/matches-batch

# Win-probability model from finished matches (Studio win-chance line, digest swing moments)
droid-harness train-value data --out models/value.json

# Tower-HP label coverage on recorded video: fixed regions vs the label search, per tower
droid-harness hp-audit --data data/matches-exp-v4-v6 --crops data/hp-crops
```

**Value model** ([`learn/value_model.py`](../src/droid_harness/learn/value_model.py)). Logistic regression (numpy, no extra dependencies) from a logged state to P(win), over 23 features: time and phase, your elixir and the opponent's range, all six tower HP fractions, crown difference, unit counts and HP on each half, the King Level gap, how much of their deck is known, and hand freshness. It's split by match, so the validation score is honest. On the 56 committed matches (39 train / 17 validation) it reaches validation AUC 0.69 and is under-confident at the low end, so read it as a ranking of moments, not a calibrated probability. It finds the 2–3 seconds where a match turned (`digest` lists them as swings) and is the first piece of the M8 learned ranker. Retrain whenever data grows; the autopilot does it every cycle.

**Tower HP.** Opponent tower labels move with the arena art and the King Tower's bar appears only once it's activated, so fixed regions miss many reads. Each tower's label is now found by a small vertical and horizontal search around its region (~14 ms the first time), the offset is locked and reused across matches, and failed searches back off (2 s doubling to 20 s). A reading that drops and then three agreeing reads go back up is treated as a misread and corrected (`tower_hp_corrected` event). `summary.json` carries `tower_hp_reads` per tower and leaves `tower_hp_diff` empty unless all six towers were read, so no analysis gets a one-sided difference.

Each match folder holds:
- `meta.json`: device, account, `strategy_id`, `strategy_name`, `game_version`, `balance_epoch`, experiment tags, and `account_levels` (your recorded King and card levels).
- `summary.json`: `result`, `my_crowns`, `opp_crowns`, `tower_hp_diff` (empty unless all six towers were read), `tower_hp_reads`, `my_king_level_seen` / `opp_king_level_seen`, `strategy_id`, `status`, `duration_s`, `elixir_leaked`, `loop_p50_ms`, `loop_p99_ms`, `perception_warnings`, `warning_counts`, `opp_deck_seen`, `events` (your plays, spawn plays, fallen towers).
- `decisions.jsonl`: every 5th frame and every play: `t_ms`, `posture`, `chosen_rule`, `chosen_card`, `tile`, `predicted_tile`, `score`, `candidates` (with totals), the `state` snapshot (elixir, opponent range, hand and freshness, units, towers, opponent cycle), and stage latency.
- `frames.jsonl`, `stream.h264`, `stream.pts`: per-frame timings and the raw video with exact device timestamps.

Compact files are ~1.5 MB per match; video is ~60 MB per minute (see retention below).

## Re-run perception on saved video (`replay`)

Test a new detector checkpoint or perception change against past recordings without the phone:

```bash
droid-harness replay --data data/matches-batch \
  --detector models/yolo26n-cr.pt --classes models/classes.txt \
  --out data/replay/run-new.json --baseline data/replay/run-prev.json
```
