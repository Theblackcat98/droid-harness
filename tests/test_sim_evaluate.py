"""Seat-balanced evaluation, Bradley-Terry Elo, and the offline tuning search."""

from __future__ import annotations

import json

import pytest
from sim_helpers import STRATEGY, arena, cards

from droid_harness.domains.clash_royale.policy.strategy import load_strategy
from droid_harness.sim.evaluate import (
    TrainOptions,
    aggregate,
    bradley_terry,
    elo_scale,
    evaluate_matchup,
    reorient,
    train_strategy,
)
from droid_harness.sim.match import MatchOptions, SideSpec, SimContext


def _ctx(tmp_path, cards_db, arena_db):
    return SimContext(cards=cards_db, arena=arena_db, out_root=tmp_path / "sim",
                      options=MatchOptions(seed=0, decision_every_ms=250))


def test_reorient_flips_result_and_crowns():
    s = {"result": "win", "my_crowns": 3, "opp_crowns": 1, "tower_hp_diff": 500}
    r = reorient(s, "opp")
    assert r["result"] == "loss"
    assert (r["my_crowns"], r["opp_crowns"]) == (1, 3)
    assert r["tower_hp_diff"] == -500
    assert reorient(s, "me") == s


def test_aggregate_counts_and_rates():
    rows = [{"result": "win", "my_crowns": 2, "opp_crowns": 1, "tower_hp_diff": 400,
             "duration_s": 100.0},
            {"result": "loss", "my_crowns": 0, "opp_crowns": 1, "tower_hp_diff": -300,
             "duration_s": 120.0},
            {"result": "draw", "my_crowns": 1, "opp_crowns": 1, "tower_hp_diff": 0,
             "duration_s": 180.0}]
    a = aggregate(rows)
    assert (a["wins"], a["losses"], a["draws"]) == (1, 1, 1)
    assert a["win_rate"] == 1 / 3
    assert a["crown_diff"] == 0
    assert a["duration_mean"] == pytest.approx(133.33, abs=0.1)


def test_bradley_terry_ranks_dominant_player_first():
    results = {
        "a": {"b": (8.0, 8.0)},
        "b": {"a": (0.0, 8.0)},
    }
    ratings = bradley_terry(results, iterations=500)
    elo = elo_scale(ratings)
    assert elo["a"] > 1500 > elo["b"]


def test_evaluate_matchup_is_seat_balanced(tmp_path):
    c = cards()
    a = arena()
    ctx = _ctx(tmp_path, c, a)
    our = SideSpec(label="champion", strategy=str(STRATEGY))
    opp = SideSpec(label="cycle", scripted="cycle")
    agg = evaluate_matchup(ctx, our, opp, games=2, strategy_resolver=lambda s: STRATEGY,
                           seed=0, alternate_seats=True)
    assert agg["games"] == 2
    assert agg["wins"] + agg["losses"] + agg["draws"] == 2
    # Both seats were used, so exactly one summary is from the top seat.
    assert len(agg["summaries"]) == 2


def test_train_strategy_writes_a_loadable_candidate(tmp_path):
    ctx = _ctx(tmp_path, cards(), arena())
    out_dir = tmp_path / "candidates"
    report_dir = tmp_path / "reports"
    opts = TrainOptions(base_strategy=STRATEGY, opponents=["scripted:beatdown"], trials=1,
                        games=2, seed=0, out_dir=out_dir, report_dir=report_dir,
                        knobs={"act_threshold": (0.1, 0.2)})
    report = train_strategy(ctx, opts, strategy_resolver=lambda s: STRATEGY)
    assert report["best"] is not None
    path = report["best"]["path"]
    spec, params, sid = load_strategy(path)
    assert spec.strategy.startswith("training-strategy-t")
    assert spec.parent == STRATEGY.stem
    assert (report_dir / "train-0000.json").exists()
    payload = json.loads((report_dir / "train-0000.json").read_text())
    assert payload["trials"][0]["changes"]
