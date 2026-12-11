"""Load recorded matches and turn them into simulator opponents ("ghosts").

A recording is the closest thing we have to a real opponent: its card sequence, tiles,
timings and tower damage came off the phone. ``RecordedGhost`` replays the opponent's
plays inside the deterministic engine, so a strategy can train and be tuned against real
games without a phone, an account, or a second device.

What is used:
* ``summary.json`` for the result, crowns, king levels and ``opp_spawn_play`` events
  (card, tile, t_ms);
* ``meta.json`` / ``account_levels`` when present, for levels;
* ``decisions.jsonl`` for the tower-HP maxima and the final opponent deck, so the initial
  towers and the cycle are realistic.

Missing data degrades gracefully: unknown unit classes become a generic troop/air troop,
missing tower maxima fall back to the King-Level table, and a recording without opponent
events yields a quiet ghost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..domains.clash_royale.cards import Card, CardDB
from ..domains.clash_royale.policy.candidate import Candidate

GENERIC_GROUND = "other_ground"
GENERIC_AIR = "other_air"


def with_generic_cards(cards: CardDB) -> CardDB:
    """A CardDB copy that also knows the detector's two catch-all classes."""
    merged = dict(cards.cards)
    merged.setdefault(GENERIC_GROUND, Card(
        key=GENERIC_GROUND, name="Unknown ground", cost=3, kind="troop", units=1,
        speed_tiles_s=1.0, range_tiles=1.0, hitpoints=500, targets_ground=True, damage=60))
    merged.setdefault(GENERIC_AIR, Card(
        key=GENERIC_AIR, name="Unknown air", cost=3, kind="troop", units=1, flying=True,
        speed_tiles_s=1.2, range_tiles=1.6, hitpoints=300, targets_air=True, damage=50))
    return CardDB(merged, dict(cards.meta))


@dataclass
class RecordedPlay:
    t_ms: int
    card: str
    tile: tuple[float, float]


@dataclass
class RecordedMatch:
    directory: Path
    summary: dict
    meta: dict
    decisions: list[dict]
    events: list[dict]
    opp_plays: list[RecordedPlay] = field(default_factory=list)
    me_plays: list[RecordedPlay] = field(default_factory=list)
    tower_max: dict[str, int] = field(default_factory=dict)
    opp_deck: list[str] = field(default_factory=list)
    my_deck: list[str] = field(default_factory=list)
    opp_king_level: int | None = None
    my_king_level: int | None = None

    @classmethod
    def load(cls, directory: str | Path, cards: CardDB) -> RecordedMatch:
        d = Path(directory)
        summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        events = list(summary.get("events") or [])
        decisions: list[dict] = []
        if (d / "decisions.jsonl").exists():
            for line in (d / "decisions.jsonl").read_text().splitlines():
                line = line.strip()
                if line:
                    try:
                        decisions.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        def resolve(raw: str) -> str | None:
            if raw in cards:
                return raw
            c = cards.card_for_class(raw)
            return c.key if c is not None else (raw if raw in (GENERIC_GROUND, GENERIC_AIR) else None)

        opp_plays = []
        for e in events:
            if e.get("kind") != "opp_spawn_play" or "tile" not in e:
                continue
            card = resolve(str(e.get("card")))
            if card is None:
                continue
            x, y = e["tile"]
            opp_plays.append(RecordedPlay(int(e["t_ms"]), card, (float(x), float(y))))
        opp_plays.sort(key=lambda p: p.t_ms)

        # Our own plays: prefer decisions (they carry the placement tile).
        me_plays = []
        for rec in decisions:
            card = rec.get("chosen_card")
            tile = rec.get("tile")
            if card and tile and resolve(str(card)) is not None:
                me_plays.append(RecordedPlay(int(rec["t_ms"]), resolve(str(card)),
                                             (float(tile[0]), float(tile[1]))))
        if not me_plays:
            for e in events:
                if e.get("kind") == "my_play":
                    card = resolve(str(e.get("card")))
                    if card is not None:
                        me_plays.append(RecordedPlay(int(e["t_ms"]), card, (9.0, 10.0)))
        me_plays.sort(key=lambda p: p.t_ms)

        tower_max: dict[str, int] = {}
        for rec in decisions:
            st = rec.get("state") or {}
            for name, hp in (st.get("towers") or {}).items():
                try:
                    hp = int(hp)
                except (TypeError, ValueError):
                    continue
                if hp > tower_max.get(name, 0):
                    tower_max[name] = hp
        opp_deck: list[str] = []
        for rec in decisions:
            st = rec.get("state") or {}
            for c in st.get("opp_deck_seen") or []:
                if c not in opp_deck:
                    opp_deck.append(c)
        summary_levels = summary.get("account_levels") or meta.get("account_levels") or {}
        opp_king = summary.get("opp_king_level_seen")
        my_king = summary.get("my_king_level_seen") or summary_levels.get("king_level")
        return cls(directory=d, summary=summary, meta=meta, decisions=decisions, events=events,
                   opp_plays=opp_plays, me_plays=me_plays, tower_max=tower_max,
                   opp_deck=opp_deck, my_deck=[], opp_king_level=opp_king, my_king_level=my_king)

    @property
    def result(self) -> str:
        return str(self.summary.get("result") or "unknown")

    @property
    def duration_s(self) -> float:
        return float(self.summary.get("duration_s") or 0.0)

    def deck_for_ghost(self, cards: CardDB, seen: list[str]) -> list[str]:
        """An 8-card cycle for a ghost: its seen cards, padded by repeating them."""
        deck: list[str] = []
        for c in seen:
            if c in cards and c not in deck:
                deck.append(c)
        if not deck:
            deck = ["knight", "musketeer", "fireball"]
        while len(deck) < 8:
            deck.append(deck[len(deck) - 1])
        return deck[:8]


class RecordedGhost:
    """A Brain that replays one side's recorded plays at their recorded times."""

    def __init__(self, plays: list[RecordedPlay], *, deck: list[str], name: str = "ghost",
                 reaction_ms: int = 0, decision_every_ms: int = 50) -> None:
        self.plays = sorted(plays, key=lambda p: p.t_ms)
        self.deck = deck
        self.name = name
        self.reaction_ms = reaction_ms
        self.decision_every_ms = decision_every_ms
        self.i = 0
        self.skipped: list[tuple[int, str]] = []
        self.side = None  # bound by the runner so the real hand can be set

    def bind(self, side) -> None:
        self.side = side

    def reset_match(self) -> None:
        self.i = 0
        self.skipped = []

    def confirm_played(self, card: str, t_ms: int) -> None:
        pass

    def decide(self, state, t_ms: int) -> Candidate | None:
        if self.i >= len(self.plays):
            return None
        p = self.plays[self.i]
        if p.t_ms > t_ms + 1:  # not yet (1 ms tolerance for tick rounding)
            return None
        self.i += 1
        card = p.card
        # The world checks the hand; put the card in slot 0 for the duration of the play.
        target_side = self.side
        if target_side is not None and card not in target_side.hand:
            target_side.hand[0] = card
        elif state.hand and card not in state.hand:
            state.hand[0] = card
        return Candidate("ghost.replay", card, 0, p.tile, 1.0,
                         reason=f"replay {self.name} #{self.i}")


def ghost_side(ghost: RecordedGhost, *, king_level: int):
    """Build a simulator Side for a ghost (imported lazily to avoid a cycle)."""
    from .engine import Side

    side = Side(name="opp", deck=list(ghost.deck), brain=ghost, king_level=king_level,
                reaction_ms=ghost.reaction_ms, decision_every_ms=ghost.decision_every_ms)
    ghost.bind(side)
    return side
