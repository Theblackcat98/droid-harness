"""Typed, unit-testable strategy rules. Each proposes scored candidates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from .....core.runtime.intent_bus import Intent
from ...arena import Arena
from ...cards import CardDB
from ...state import GameState
from ..candidate import Candidate
from ..levels import Levels
from ..placement import Placement
from ..strategy import Params


@dataclass
class RuleContext:
    cards: CardDB
    arena: Arena
    placement: Placement
    levels: Levels = field(default_factory=Levels)  # your card levels (account file)
    recent_plays: list[tuple[str, tuple[float, float], int]] = field(default_factory=list)


class Rule(Protocol):
    """Rules may also define ``reset()`` (new match) and ``on_played(card, t_ms, params, ctx)``
    (perception confirmed our card left the hand); CRPolicy calls them when present."""

    id: str

    def propose(self, s: GameState, p: Params, ctx: RuleContext, intent: Intent | None) -> Iterable[Candidate]:
        ...


def default_rules() -> list[Rule]:
    from .blind import BlindPush
    from .cycle import CheapCycle, OpeningSafeFirstPlay
    from .defend import DefendAirThreat, DefendLaneThreat
    from .offense import CounterPush, GiantBackBuild, OppositeLanePunish, WinConditionWhenOppLow
    from .spells import SpellTowerChip, SpellValue

    return [DefendLaneThreat(), DefendAirThreat(), WinConditionWhenOppLow(), CounterPush(), SpellValue(),
            SpellTowerChip(), OpeningSafeFirstPlay(), CheapCycle(), BlindPush(), GiantBackBuild(),
            OppositeLanePunish()]
