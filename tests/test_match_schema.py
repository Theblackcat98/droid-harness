"""The match-folder contract, formerly described in docs/analyze-matches.md.

The prose died in the 2026-12-11 docs audit; this test owns the schema now. If you
change what `recorder`/`session` write, update this contract deliberately — the
digest, flywheel and analyze commands all read these keys.
"""

from __future__ import annotations

import json

from matchgen import write_match

SUMMARY_KEYS = (
    "match_id", "device", "account", "strategy_id", "game_version", "balance_epoch",
    "opponent_kind", "opponent_id", "status", "result", "my_crowns", "opp_crowns",
    "duration_s", "overtime", "events",
)
DECISION_KEYS = ("seq", "t_ms", "posture", "chosen_rule", "chosen_card", "tile",
                 "execute_at_ms", "state", "lat")


def test_summary_contract(tmp_path):
    d = write_match(tmp_path, "schema1")
    s = json.loads((d / "summary.json").read_text())
    for k in SUMMARY_KEYS:
        assert k in s, f"summary.json lost the '{k}' key"


def test_decisions_contract(tmp_path):
    d = write_match(tmp_path, "schema2")
    row = json.loads((d / "decisions.jsonl").read_text().splitlines()[0])
    for k in DECISION_KEYS:
        assert k in row, f"decisions.jsonl lost the '{k}' key"


def test_event_kinds_are_the_shared_vocabulary(tmp_path):
    d = write_match(tmp_path, "schema3")
    s = json.loads((d / "summary.json").read_text())
    kinds = {e["kind"] for e in s["events"]}
    assert {"opp_spawn_play", "my_play"} <= kinds
