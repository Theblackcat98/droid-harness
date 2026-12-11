"""Shared builders for the offline-simulator tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from droid_harness.domains.clash_royale.arena import Arena  # noqa: E402
from droid_harness.domains.clash_royale.cards import CardDB  # noqa: E402
from droid_harness.domains.clash_royale.opponent_model import OpponentModel  # noqa: E402
from droid_harness.domains.clash_royale.policy.levels import Levels  # noqa: E402
from droid_harness.domains.clash_royale.policy.strategy import load_strategy  # noqa: E402
from droid_harness.domains.clash_royale.policy.utility import CRPolicy  # noqa: E402
from droid_harness.sim.engine import PolicyBrain, Side, World  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
STRATEGY = FIX / "strategy.yaml"


class IdleBrain:
    """A side that never plays; used to test engine mechanics directly."""

    def decide(self, state, t_ms):
        return None

    def confirm_played(self, card, t_ms):
        pass

    def reset_match(self):
        pass


def cards() -> CardDB:
    return CardDB.load(FIX / "cards_min.json")


def arena() -> Arena:
    return Arena()


def params():
    return load_strategy(STRATEGY)[1]


def policy_side(cards_db: CardDB, arena_db: Arena, name: str, *, mirror: bool = False,
                king_level: int = 1, reaction_ms: int = 250,
                decision_every_ms: int = 200) -> Side:
    _, p, _ = load_strategy(STRATEGY)
    levels = Levels(king_level=king_level)
    policy = CRPolicy(cards_db, arena_db, p, exec_latency_s=0.0, levels=levels)
    side = Side(name=name, deck=list(p.deck), brain=PolicyBrain(policy, mirror=mirror,
                                                                height=arena_db.height),
                king_level=king_level, levels=levels, reaction_ms=reaction_ms,
                decision_every_ms=decision_every_ms)
    side.tracker = OpponentModel()
    return side


def idle_side(name: str, deck: list[str], *, king_level: int = 1) -> Side:
    side = Side(name=name, deck=list(deck), brain=IdleBrain(), king_level=king_level)
    side.tracker = OpponentModel()
    return side


def world(me: Side, opp: Side, *, seed: int = 0, tick_hz: float = 20.0) -> World:
    w = World(cards(), arena(), me=me, opp=opp, seed=seed, tick_hz=tick_hz)
    w.reset()
    return w


def run_until(w: World, seconds: float | None = None, max_ticks: int = 20 * 320) -> World:
    n = 0
    limit = int(seconds * w.tick_hz) if seconds is not None else max_ticks
    while w.result is None and n < min(limit, max_ticks):
        w.step()
        n += 1
    return w
