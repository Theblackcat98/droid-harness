"""Tier 0 reflex invariants: deterministic overrides checked before any scoring.

Each still has its thresholds in the strategy file and goes through the same evaluation
funnel as everything else.
"""

from __future__ import annotations

from ..arena import Arena
from ..cards import CardDB
from ..state import GameState
from .candidate import Candidate
from .counter_prior import effectiveness
from .levels import Levels
from .placement import Placement
from .strategy import Params


class Tier0:
    def __init__(self, cards: CardDB, arena: Arena, placement: Placement, levels: Levels | None = None) -> None:
        self.cards, self.arena, self.placement = cards, arena, placement
        self.levels = levels or Levels()
        self._king_level: int | None = None
        self.reset()

    def reset(self) -> None:
        self._leak_since_ms: int | None = None
        self._tower_max: dict[str, int] = {}

    def check(self, s: GameState, p: Params) -> Candidate | None:
        for k, hp in s.towers.items():
            self._tower_max[k] = max(self._tower_max.get(k, 0), hp)
        self._king_level = getattr(s, "my_king_level", None) or self._king_level
        return self.lethal_spell(s, p) or self.emergency_defend(s, p) or self.leak_guard(s, p)

    # --- invariants -----------------------------------------------------------
    def spell_tower_damage(self, card_key: str, p: Params) -> int:
        """Crown-tower damage of a spell. Level-aware strategies take your account's in-game
        measurement first (it follows every upgrade; strategy files can't), then the strategy's
        value, then the level-scaled card database (issue #15)."""
        if p.level_aware and card_key in self.levels.tower_damage:
            return int(self.levels.tower_damage[card_key])
        if card_key in p.tier0.spell_tower_damage:
            return p.tier0.spell_tower_damage[card_key]
        c = self.cards[card_key]
        mult = self.levels.mine(card_key, self._king_level) if p.level_aware else 1.0
        return int(c.damage * mult * c.ct_damage_pct / 100)

    def lethal_spell(self, s: GameState, p: Params) -> Candidate | None:
        best = None
        stable = getattr(s, "tower_hp_stable_ms", None) or {}
        for slot, key in s.affordable_hand(self.cards):
            if not self.cards[key].is_spell:
                continue
            dmg = self.spell_tower_damage(key, p)
            for tower in ("opp_king", "opp_left", "opp_right"):  # the king first: it ends the game
                if tower == "opp_king" and s.towers.get("opp_left", 1) > 0 and s.towers.get("opp_right", 1) > 0:
                    continue
                hp = s.towers.get(tower, 0)
                if not (0 < hp and dmg >= hp + p.tier0.lethal_margin_hp):
                    continue
                # Only trust a value that has held still: one misread digit must not spend a
                # spell. Missing tracker data (old replay states) means "unknown", not "unstable".
                if stable and stable.get(tower, 10**9) < p.tier0.lethal_min_stable_ms:
                    continue
                cand = Candidate("t0.lethal_spell", key, slot, self.arena.towers[tower], 10.0,
                                 reason=f"{key} {dmg} >= {tower} {hp}")
                if best is None:
                    best = cand
        return best

    def emergency_defend(self, s: GameState, p: Params) -> Candidate | None:
        threats = s.threats(self.arena, self.cards)
        # Prioritize threats actively hitting our tower (dist <= 3.0) before mid-lane units.
        threats.sort(key=lambda t: (t.distance > 3.0, t.eta_to_tower_s))
        for th in threats:
            if th.eta_to_tower_s > p.tier0.emergency_eta_s:
                continue
            if th.unit.conf < p.emergency_min_conf:
                continue
            hp, hp_max = s.towers.get(th.tower, 0), self._tower_max.get(th.tower, 0)
            if hp <= 0 or not hp_max or hp / hp_max > p.tier0.emergency_hp_frac:
                continue
            options = []
            for slot, k in s.affordable_hand(self.cards):
                card = self.cards[k]
                if not card.can_hit(th.unit.flying):
                    continue
                if effectiveness(p, k, th.kind, self.cards, flying=th.unit.flying) <= 0:
                    continue
                if card.is_spell:
                    if th.unit.conf < p.spell_min_conf:
                        continue
                    u_card = self.cards.card_for_class(th.kind)
                    if u_card is not None and u_card.hitpoints > 0 and card.damage > 0:
                        rem_hp = max(1.0, u_card.hitpoints * th.unit.hp_pct)
                        if card.damage < 0.45 * rem_hp:
                            continue  # never fire Arrows/Fireball at a tank it barely scratches
                options.append((self.cards.cost(k), slot, k))
            if not options:
                continue
            _, slot, key = min(options)
            tile, predicted = self.placement.defensive(self.cards[key], th, s, s.t_ms)
            return Candidate("t0.emergency_defend", key, slot, tile, 9.0, predicted_tile=predicted,
                             reason=f"{th.kind} eta {th.eta_to_tower_s:.1f}s, {th.tower} at {hp}/{hp_max}")
        return None

    def leak_guard(self, s: GameState, p: Params) -> Candidate | None:
        if s.my_elixir < p.tier0.leak_threshold:
            self._leak_since_ms = None
            return None
        if self._leak_since_ms is None:
            self._leak_since_ms = s.t_ms
        if s.t_ms - self._leak_since_ms < p.tier0.leak_ms:
            return None
        hand = s.affordable_hand(self.cards)
        troops = [(slot, k) for slot, k in hand if not self.cards[k].is_spell]
        pref = [(slot, k) for k in p.tier0.leak_card_preference for slot, kk in troops if kk == k]
        if pref:
            slot, key = pref[0]
        else:
            others = [(self.cards.cost(k), slot, k) for slot, k in troops if k not in p.win_conditions]
            if others:
                _, slot, key = min(others)
            else:
                spells = [(self.cards.cost(k), slot, k) for slot, k in hand if self.cards[k].is_spell]
                if not spells:
                    return None
                _, slot, key = min(spells)
        if self.cards[key].is_spell:
            alive = {k: hp for k, hp in s.towers.items() if k.startswith("opp_") and hp > 0}
            tower = min(alive, key=alive.get) if alive else "opp_right"
            return Candidate("t0.leak_guard", key, slot, self.arena.towers[tower], 8.0,
                             reason=f"elixir {s.my_elixir:.1f} (spell on {tower})")
        lanes = {"left": 0, "right": 0}
        for u in s.enemy_units():
            lanes[self.arena.lane_of(u.tile[0])] += 1
        lane = min(lanes, key=lambda k: lanes[k])
        tile = self.placement.snap(tuple(p.tier0.leak_tiles[lane]), self.cards[key], s)
        return Candidate("t0.leak_guard", key, slot, tile, 8.0, reason=f"elixir {s.my_elixir:.1f}")
