"""Run simulated matches: policy vs policy, policy vs scripted baseline, policy vs recording.

The runner is deliberately thin. It builds two ``Side`` objects (any mix of ``CRPolicy``,
``ScriptedBrain`` and ``RecordedGhost``), steps a ``World`` until it has a result, and
writes the same per-match artefacts a phone run writes (``meta.json``, ``decisions.jsonl``,
``summary.json``) into an isolated output directory.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.telemetry.recorder import Recorder
from ..domains.clash_royale.arena import Arena
from ..domains.clash_royale.cards import CardDB
from ..domains.clash_royale.opponent_model import OpponentModel
from ..domains.clash_royale.policy.candidate import Candidate
from ..domains.clash_royale.policy.levels import Levels
from ..domains.clash_royale.policy.strategy import load_strategy
from ..domains.clash_royale.policy.utility import CRPolicy
from .engine import MAX_S, TICK_HZ, MirroredBrain, PolicyBrain, Side, World
from .recorded import RecordedGhost, RecordedMatch, ghost_side, with_generic_cards

SCRIPTED_DECKS: dict[str, list[str]] = {
    "beatdown": ["giant", "musketeer", "mini_pekka", "fireball", "knight", "archers", "arrows", "zap"],
    "cycle": ["hog_rider", "musketeer", "ice_golem", "cannon", "fireball", "the_log", "ice_spirit",
              "skeletons"],
    "bridgespam": ["battle_ram", "bandit", "pekka", "prince", "musketeer", "minions", "fireball",
                   "arrows"],
    "passive": ["knight", "musketeer", "fireball", "cannon", "ice_golem", "skeletons", "the_log",
                "arrows"],
}


class ScriptedBrain:
    """A small rule-based opponent used when no strategy or recording is available.

    It is written from the bottom seat's perspective like ``CRPolicy``; ``MirroredBrain``
    adapts it to the top seat. It is not meant to be strong; it exists so a candidate can
    be sanity-checked offline (does it beat a cheap baseline?) and so a field of opponents
    can mix styles.
    """

    def __init__(self, cards: CardDB, arena: Arena, deck: list[str], *, style: str = "balanced") -> None:
        self.cards, self.arena, self.deck, self.style = cards, arena, deck, style
        self.win_conditions = [c for c in deck if c in cards and cards[c].kind != "spell"][:1]

    def reset_match(self) -> None:
        pass

    def confirm_played(self, card: str, t_ms: int) -> None:
        pass

    def decide(self, state, t_ms: int) -> Candidate | None:
        affordable = state.affordable_hand(self.cards)
        if not affordable:
            return None
        elixir = state.my_elixir

        # 1. Answer an immediate threat with the cheapest card that can hit it.
        threats = state.threats(self.arena, self.cards)
        if threats:
            th = threats[0]
            urgent = th.eta_to_tower_s <= (2.0 if self.style != "passive" else 1.2) or th.distance < 3.5
            if urgent:
                options = [(self.cards.cost(c), slot, c) for slot, c in affordable
                           if self.cards[c].can_hit(th.unit.flying)]
                if options:
                    _, slot, card = min(options)
                    from ..domains.clash_royale import path as crpath
                    tile = crpath.advance(th.unit, 0.4, self.arena, alive=state.tower_alive(),
                                          target=th.tower_pos)
                    return Candidate("scripted.defend", card, slot, tile, 9.0,
                                     reason=f"answer {th.kind}")

        # 2. Push a win condition when the elixir bank is healthy.
        push_at = {"aggressive": 6.0, "beatdown": 7.0, "cycle": 8.0, "balanced": 8.0,
                   "bridgespam": 7.0, "passive": 10.0}.get(self.style, 8.0)
        if elixir >= push_at:
            for slot, card in affordable:
                if card in self.win_conditions:
                    lane = self._lane(state)
                    x = self.arena.bridges_x[0 if lane == "left" else 1]
                    return Candidate("scripted.push", card, slot, (x, self.arena.river_y[0] - 0.5),
                                     5.0, reason="banked push")

        # 3. Cycle a cheap card when nearly full, so elixir is not wasted.
        if elixir >= 9.3:
            cheap = sorted(((self.cards.cost(c), slot, c) for slot, c in affordable
                            if not self.cards[c].is_spell and c not in self.win_conditions))
            if cheap:
                _, slot, card = cheap[0]
                lane = self._lane(state)
                x = self.arena.bridges_x[0 if lane == "left" else 1]
                return Candidate("scripted.cycle", card, slot, (x, 5.0), 1.0, reason="cycle")

        # 4. A passive bot also plays cheap defense proactively.
        if self.style == "passive" and elixir >= 5.0:
            cheap = sorted((self.cards.cost(c), slot, c) for slot, c in affordable
                           if not self.cards[c].is_spell)
            if cheap:
                _, slot, card = cheap[0]
                return Candidate("scripted.probe", card, slot, (9.0, 8.0), 1.0, reason="probe")
        return None

    def _lane(self, state) -> str:
        """Alternate lanes deterministically, favouring the weaker enemy tower."""
        left = state.towers.get("opp_left", 1)
        right = state.towers.get("opp_right", 1)
        if left != right:
            return "left" if left < right else "right"
        return "left" if (state.t_ms // 20000) % 2 == 0 else "right"


@dataclass
class SideSpec:
    label: str
    strategy: str | None = None
    scripted: str | None = None
    recorded: str | None = None
    deck: list[str] | None = None
    king_level: int = 1
    card_levels: dict[str, int] | None = None


@dataclass
class MatchOptions:
    seed: int = 0
    tick_hz: float = TICK_HZ
    reaction_ms: int = 250
    decision_every_ms: int = 200
    max_seconds: float = MAX_S


@dataclass
class SimContext:
    cards: CardDB
    arena: Arena
    out_root: Path
    options: MatchOptions = field(default_factory=MatchOptions)
    _loaded: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The engine must know the detector's generic classes so recorded ghosts can spawn them.
        self.cards = with_generic_cards(self.cards)

    def policy_side(self, name: str, spec: SideSpec, *, mirror: bool, strategy_resolver) -> Side:
        path = strategy_resolver(spec.strategy)
        strat_spec, params, sid = load_strategy(path)
        deck = list(params.deck)
        missing = [c for c in deck if c not in self.cards]
        if missing:
            raise ValueError(f"{spec.label}: deck cards missing from card DB: {missing}")
        levels = Levels(king_level=spec.king_level, cards=dict(spec.card_levels or {}),
                        tower_damage={})
        policy = CRPolicy(self.cards, self.arena, params, exec_latency_s=0.0, levels=levels)
        side = Side(name=name, deck=deck, brain=PolicyBrain(policy, mirror=mirror,
                                                            height=self.arena.height),
                    king_level=spec.king_level, levels=levels,
                    reaction_ms=self.options.reaction_ms,
                    decision_every_ms=self.options.decision_every_ms)
        side.tracker = OpponentModel()
        return side

    def scripted_side(self, name: str, spec: SideSpec) -> Side:
        style = spec.scripted or "balanced"
        deck = list(spec.deck or SCRIPTED_DECKS.get(style) or SCRIPTED_DECKS["cycle"])
        deck = [c for c in deck if c in self.cards]
        while len(deck) < 8:
            deck.append(deck[-1])
        brain = ScriptedBrain(self.cards, self.arena, deck[:8], style=style)
        if name == "opp":
            brain = MirroredBrain(brain, height=self.arena.height)
        side = Side(name=name, deck=deck[:8], brain=brain, king_level=spec.king_level,
                    levels=Levels(king_level=spec.king_level),
                    reaction_ms=self.options.reaction_ms,
                    decision_every_ms=self.options.decision_every_ms)
        side.tracker = OpponentModel()
        return side

    def ghost_side(self, name: str, spec: SideSpec, cards: CardDB) -> Side:
        rec = self._loaded.get(("recording", spec.recorded))
        if rec is None:
            rec = RecordedMatch.load(spec.recorded, cards)
            self._loaded[("recording", spec.recorded)] = rec
        plays = rec.opp_plays if name == "opp" else rec.me_plays
        deck = rec.deck_for_ghost(cards, rec.opp_deck if name == "opp" else [])
        level = spec.king_level or rec.opp_king_level or rec.my_king_level or 1
        ghost = RecordedGhost(plays, deck=deck, name=spec.label)
        side = ghost_side(ghost, king_level=int(level))
        side.tracker = OpponentModel()
        return side

    def build(self, name: str, spec: SideSpec, *, mirror: bool, strategy_resolver) -> Side:
        if spec.recorded:
            return self.ghost_side(name, spec, self.cards)
        if spec.scripted:
            return self.scripted_side(name, spec)
        return self.policy_side(name, spec, mirror=mirror, strategy_resolver=strategy_resolver)


def run_game(ctx: SimContext, me_spec: SideSpec, opp_spec: SideSpec, *, strategy_resolver,
             match_id: str | None = None, title: str = "") -> dict:
    """Play one game and write its match directory. Returns the summary (world perspective)."""
    mid = match_id or f"sim-{uuid.uuid4().hex[:8]}"
    me = ctx.build("me", me_spec, mirror=False, strategy_resolver=strategy_resolver)
    opp = ctx.build("opp", opp_spec, mirror=True, strategy_resolver=strategy_resolver)
    world = World(ctx.cards, ctx.arena, me=me, opp=opp, seed=ctx.options.seed,
                  tick_hz=ctx.options.tick_hz)
    world.reset()

    max_ticks = int(ctx.options.max_seconds * ctx.options.tick_hz) + 10
    for _ in range(max_ticks):
        world.step()
        if world.result is not None:
            break
    res = world.result
    if res is None:  # hard stop: call it a draw rather than inventing a winner
        world._finish("draw", "max_ticks")
        res = world.result

    rec = Recorder(ctx.out_root, record_video=False)
    rec.start_match(mid, {
        "mode": "sim", "seed": ctx.options.seed, "tick_hz": ctx.options.tick_hz,
        "reaction_ms": ctx.options.reaction_ms, "decision_every_ms": ctx.options.decision_every_ms,
        "me": me_spec.label, "opp": opp_spec.label, "title": title,
        "me_strategy": me_spec.strategy, "opp_strategy": opp_spec.strategy,
        "opp_recorded": opp_spec.recorded,
    })
    for side_name, rows in world.decisions.items():
        for row in rows:
            rec.log("decisions", {"side": side_name, **row})
    summary = {
        "match_id": mid, "device": "sim", "account": "sim", "mode": "sim",
        "status": "completed", "result": res.result, "my_crowns": res.my_crowns,
        "opp_crowns": res.opp_crowns, "duration_s": res.duration_s, "overtime": res.overtime,
        "tower_hp_diff": res.tower_hp_diff, "elixir_leaked": 0.0,
        "opp_deck_seen": sorted({e["card"] for e in world.events
                                 if e["kind"].endswith("spawn_play") and "card" in e}),
        "events": world.events, "strategy_id": me_spec.label, "strategy_name": me_spec.label,
        "opp_strategy_id": opp_spec.label, "seed": ctx.options.seed, "reason": res.reason,
        "balance_epoch": "sim",
    }
    rec.end_match(summary)
    rec.close()
    return summary


def aggregate(summaries: list[dict]) -> dict:
    wins = sum(1 for s in summaries if s["result"] == "win")
    losses = sum(1 for s in summaries if s["result"] == "loss")
    draws = sum(1 for s in summaries if s["result"] == "draw")
    n = len(summaries) or 1
    crowns_for = sum(int(s.get("my_crowns") or 0) for s in summaries)
    crowns_against = sum(int(s.get("opp_crowns") or 0) for s in summaries)
    diffs = [int(s.get("tower_hp_diff") or 0) for s in summaries]
    return {"games": len(summaries), "wins": wins, "losses": losses, "draws": draws,
            "win_rate": wins / n, "crowns_for": crowns_for, "crowns_against": crowns_against,
            "crown_diff": crowns_for - crowns_against,
            "tower_hp_diff_mean": sum(diffs) / n, "duration_mean": sum(float(s.get("duration_s") or 0)
                                                                       for s in summaries) / n}


def parse_side_spec(raw: str, *, default_strategy: str | None = None,
                    strategy_resolver=None) -> SideSpec:
    """Parse ``strategy:v13``, ``scripted:cycle``, ``recorded:data/matches/x``, ``mirror``."""
    if raw.startswith("recorded:"):
        return SideSpec(label=raw, recorded=raw.split(":", 1)[1])
    if raw.startswith("scripted:"):
        return SideSpec(label=raw, scripted=raw.split(":", 1)[1])
    if raw == "mirror":
        return SideSpec(label="mirror", strategy=default_strategy)
    if raw.startswith("strategy:"):
        raw = raw.split(":", 1)[1]
    return SideSpec(label=raw, strategy=raw)
