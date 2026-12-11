"""Recorded games as simulator opponents: loading, ghost replay, generic classes."""

from __future__ import annotations

import json

from matchgen import write_match
from sim_helpers import idle_side, run_until, world

from droid_harness.domains.clash_royale.opponent_model import OpponentModel
from droid_harness.sim.engine import Side
from droid_harness.sim.recorded import (
    GENERIC_AIR,
    GENERIC_GROUND,
    RecordedGhost,
    RecordedMatch,
    with_generic_cards,
)


def _recording(tmp_path):
    return write_match(tmp_path / "rec", "rec0")


def test_load_extracts_opponent_plays_and_tower_max(cards, tmp_path):
    d = _recording(tmp_path)
    rec = RecordedMatch.load(d, cards)
    assert rec.result == "win"
    assert any(p.card == "hog_rider" and p.t_ms == 10_000 for p in rec.opp_plays)
    assert rec.tower_max["me_left"] == 2534
    # Our own plays come from the logged decisions (they carry the placement tile).
    assert any(p.card == "cannon" for p in rec.me_plays)


def test_ghost_replays_recorded_plays(tmp_path, cards, arena):
    rec = RecordedMatch.load(_recording(tmp_path), cards)
    me = idle_side("me", ["knight", "musketeer", "fireball", "arrows"])
    ghost = RecordedGhost(rec.opp_plays, deck=["hog_rider", "knight", "musketeer", "fireball"],
                          name="rec")
    opp = Side(name="opp", deck=["hog_rider", "knight", "musketeer", "fireball"], brain=ghost,
               king_level=1, reaction_ms=0, decision_every_ms=50)
    opp.tracker = OpponentModel()
    ghost.bind(opp)
    w = world(me, opp)
    run_until(w, seconds=25)
    plays = [e for e in w.events if e["kind"] == "opp_play"]
    assert plays and plays[0]["card"] == "hog_rider"
    assert any(u.kind == "hog_rider" for u in w.units) or any(
        e["kind"] == "unit_died" for e in w.events)


def test_ghost_waits_for_its_timestamps(cards, tmp_path):
    rec = RecordedMatch.load(_recording(tmp_path), cards)
    ghost = RecordedGhost(rec.opp_plays, deck=["hog_rider"], name="rec")
    state = type("S", (), {"hand": []})()
    assert ghost.decide(state, 5_000) is None
    cand = ghost.decide(state, 10_000)
    assert cand is not None and cand.card == "hog_rider"


def test_generic_classes_are_known_to_the_engine(cards):
    merged = with_generic_cards(cards)
    assert merged[GENERIC_GROUND].hitpoints == 500
    assert merged[GENERIC_AIR].flying is True


def test_recording_without_events_is_a_quiet_ghost(cards, tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"result": "loss", "events": []}))
    rec = RecordedMatch.load(d, cards)
    assert rec.opp_plays == []
    ghost = RecordedGhost(rec.opp_plays, deck=rec.deck_for_ghost(cards, []), name="quiet")
    assert ghost.decide(type("S", (), {"hand": []})(), 1000) is None
