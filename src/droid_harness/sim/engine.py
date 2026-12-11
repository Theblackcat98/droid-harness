"""A deterministic, headless Clash Royale-like engine for offline training and tuning.

This is the "clone": a local, deterministic stand-in for the phone game, in the spirit of
Markov Studios' ``crforge`` (their Clash Royale Bench engine). It is *not* the game and it
does not try to be pixel-faithful. It keeps the parts a strategy can act on:

* fixed-tick simulation (default 20 Hz, like the bench) with an equalized reaction delay;
* elixir phases, a real 8-card cycle (4 in hand, played card goes to the back);
* troops, buildings, spells, towers, crowns, king activation, overtime and draws;
* the exact ``GameState`` the rule policy already consumes, so ``CRPolicy`` runs unchanged
  against either a mirror policy, a scripted baseline, or a recorded-game ghost.

Everything here is shared code. All generated artefacts (matches, candidates, reports) go
to isolated state directories under ``data/training`` and ``configs/strategies/training``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Protocol

from ..domains.clash_royale.arena import Arena, Point
from ..domains.clash_royale.cards import Card, CardDB
from ..domains.clash_royale.elixir import MAX_ELIXIR, PHASES, generated_between, phase_at
from ..domains.clash_royale.opponent_model import OpponentModel
from ..domains.clash_royale.policy.candidate import Candidate
from ..domains.clash_royale.policy.levels import Levels, king_level_from_princess_hp
from ..domains.clash_royale.state import GameState, Unit

TICK_HZ = 20.0
REGULATION_S = 180.0
OVERTIME_S = 60.0
MAX_S = REGULATION_S + OVERTIME_S + 60.0  # hard stop, then a draw

TOWER_RANGE = 7.0
TOWER_RADIUS = 1.5
PRINCESS_DMG = 52.0
PRINCESS_PERIOD_S = 0.8
KING_DMG = 65.0
KING_PERIOD_S = 1.0
AGGRO_TILES = 6.0
SPELL_ORIGIN = {"me": (9.0, 3.0), "opp": (9.0, 29.0)}

PRINCESS_HP_BY_LEVEL = (1400, 1512, 1624, 1750, 1890, 2030, 2184, 2352, 2534, 2786, 3052, 3346,
                        3668, 4032, 4424)
KING_HP_BY_LEVEL = (2400, 2568, 2736, 2904, 3096, 3312, 3528, 3768, 4008, 4392, 4824, 5304, 5832,
                    6408, 7032)


def tower_max_hp(king_level: int) -> dict[str, int]:
    i = max(0, min(14, int(king_level) - 1))
    return {"me_left": PRINCESS_HP_BY_LEVEL[i], "me_right": PRINCESS_HP_BY_LEVEL[i],
            "me_king": KING_HP_BY_LEVEL[i], "opp_left": PRINCESS_HP_BY_LEVEL[i],
            "opp_right": PRINCESS_HP_BY_LEVEL[i], "opp_king": KING_HP_BY_LEVEL[i]}


def _fallback_damage(card: Card) -> int:
    """Cards whose 2023 source record has no damage (or hand-written fixtures) get a
    cost-scaled estimate so combat still resolves."""
    if card.damage > 0:
        return int(card.damage)
    return max(20, int(card.cost * 25))


def _hit_period(card: Card) -> float:
    return max(0.3, (card.hit_speed_ms or 1000.0) / 1000.0)


class Brain(Protocol):
    """What the engine needs from a side: produce a candidate, and learn a play landed."""

    def decide(self, state: GameState, t_ms: int) -> Candidate | None: ...

    def confirm_played(self, card: str, t_ms: int) -> None: ...

    def reset_match(self) -> None: ...


@dataclass
class PolicyBrain:
    """Wraps the real ``CRPolicy`` so existing strategies run unchanged in simulation.

    A policy is written for the bottom side of the arena (``me`` at small y). When it plays
    the simulator's top side, the state is mirrored before the call and the chosen tile is
    mirrored back, so the same strategy code works on either seat.
    """

    policy: object  # CRPolicy; typed loosely to keep the engine import-light
    mirror: bool = False
    height: float = 32.0

    def decide(self, state: GameState, t_ms: int) -> Candidate | None:
        s = mirror_state(state, self.height) if self.mirror else state
        c = self.policy.decide(s).chosen
        return unmirror_candidate(c, self.height) if (c is not None and self.mirror) else c

    def confirm_played(self, card: str, t_ms: int) -> None:
        self.policy.confirm_played(card, t_ms)

    def reset_match(self) -> None:
        self.policy.reset_match()


def mirror_state(state: GameState, height: float) -> GameState:
    """Reflect a world-space state across the river for a top-seat (``opp``) policy.

    Unit tiles/velocities flip in y and their ``me``/``opp`` labels swap; tower names and
    the tower dictionaries swap prefixes. Everything else (elixir, hand, cycle, crowns,
    king levels) is already side-relative.
    """
    m = copy.copy(state)
    m.units = [Unit(u.track_id, u.kind, "opp" if u.side == "me" else "me",
                    (u.tile[0], height - u.tile[1]), (u.vel[0], -u.vel[1]), u.hp_pct,
                    u.first_seen_ms, u.conf, u.flying)
               for u in state.units]

    def swap(name: str) -> str:
        if name.startswith("me_"):
            return "opp_" + name[3:]
        if name.startswith("opp_"):
            return "me_" + name[4:]
        return name

    m.towers = {swap(k): v for k, v in state.towers.items()}
    if getattr(state, "tower_max_hp", None):
        m.tower_max_hp = {swap(k): v for k, v in state.tower_max_hp.items()}
    if getattr(state, "tower_hp_stable_ms", None):
        m.tower_hp_stable_ms = {swap(k): v for k, v in state.tower_hp_stable_ms.items()}
    return m


def unmirror_candidate(c: Candidate, height: float) -> Candidate:
    from dataclasses import replace
    tile = (c.tile[0], height - c.tile[1])
    pred = (c.predicted_tile[0], height - c.predicted_tile[1]) if c.predicted_tile else None
    return replace(c, tile=tile, predicted_tile=pred)


@dataclass
class MirroredBrain:
    """Adapts any bottom-perspective Brain to the simulator's top seat."""

    inner: Brain
    height: float = 32.0

    def decide(self, state: GameState, t_ms: int) -> Candidate | None:
        c = self.inner.decide(mirror_state(state, self.height), t_ms)
        return unmirror_candidate(c, self.height) if c is not None else None

    def confirm_played(self, card: str, t_ms: int) -> None:
        self.inner.confirm_played(card, t_ms)

    def reset_match(self) -> None:
        self.inner.reset_match()


@dataclass
class SimUnit:
    uid: int
    card: str
    kind: str
    side: str
    tile: Point
    hp: float
    max_hp: float
    damage: float
    hit_period_s: float
    range_tiles: float
    speed_tiles_s: float
    targets_air: bool
    targets_ground: bool
    buildings_only: bool
    flying: bool
    is_building: bool
    deploy_at_s: float
    cool_s: float = 0.0
    first_seen_ms: int = 0
    # buildings
    lifetime_s: float | None = None
    spawn_class: str | None = None
    spawn_count: int = 0
    spawn_interval_s: float = 0.0
    next_spawn_s: float = 0.0
    spawn_cap: int = 12

    def can_hit(self, other: SimUnit) -> bool:
        if self.buildings_only:
            return False
        if other.flying:
            return self.targets_air
        return self.targets_ground


@dataclass
class Tower:
    name: str
    side: str
    pos: Point
    hp: float
    max_hp: float
    cool_s: float = 0.0
    active: bool = True
    last_change_ms: int = 0
    destroyed: bool = False

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def tile(self) -> Point:
        """Towers are targetable like units; the engine uses ``.tile`` uniformly."""
        return self.pos


@dataclass
class Side:
    name: str
    deck: list[str]
    brain: Brain
    king_level: int = 1
    levels: Levels | None = None
    elixir: float = 5.0
    hand: list[str] = field(default_factory=list)
    queue: list[str] = field(default_factory=list)
    reaction_ms: int = 250
    decision_every_ms: int = 200
    next_decision_ms: int = 0
    last_action_ms: int = -10_000
    scheduled: list[tuple[float, str, Point, int]] = field(default_factory=list)  # (t_s, card, tile, slot)
    tracker: OpponentModel | None = None  # this side's view of the other side

    def __post_init__(self) -> None:
        self.hand = list(self.deck[:4])
        self.queue = list(self.deck[4:])

    def draw(self, card: str) -> None:
        """Play ``card`` from hand: spend happens in the world, this fixes the cycle."""
        try:
            i = self.hand.index(card)
        except ValueError:
            return
        nxt = self.queue.pop(0) if self.queue else card
        self.hand[i] = nxt
        self.queue.append(card)


@dataclass
class SpellEffect:
    side: str
    card: str
    tile: Point
    at_s: float
    radius: float
    damage: float
    ct_pct: float
    projectile_speed: float | None


@dataclass
class SimResult:
    result: str  # win | loss | draw, from the "me" perspective
    my_crowns: int
    opp_crowns: int
    duration_s: float
    overtime: bool
    tower_hp_diff: int
    reason: str = ""


class World:
    """One simulated match between two sides."""

    def __init__(self, cards: CardDB, arena: Arena, *, me: Side, opp: Side, seed: int = 0,
                 tick_hz: float = TICK_HZ, sudden_death: bool = True) -> None:
        self.cards, self.arena = cards, arena
        self.me, self.opp = me, opp
        self.seed = seed
        self.dt = 1.0 / tick_hz
        self.tick_hz = tick_hz
        self.sudden_death = sudden_death
        self.t_s = 0.0
        self.units: list[SimUnit] = []
        self.spells: list[SpellEffect] = []
        self.events: list[dict] = []
        self.decisions: dict[str, list[dict]] = {"me": [], "opp": []}
        self._uid = 0
        self._overtime = False
        self._result: SimResult | None = None
        self._next_uid = 1
        max_hp = tower_max_hp(me.king_level)
        opp_hp = tower_max_hp(opp.king_level)
        self.towers: dict[str, Tower] = {}
        for name, pos in arena.towers.items():
            side = "me" if name.startswith("me_") else "opp"
            hp = max_hp[name] if side == "me" else opp_hp[name]
            king = name.endswith("_king")
            self.towers[name] = Tower(name, side, pos, hp, hp, active=not king,
                                      last_change_ms=0)
        self._tower_ref: dict[str, Tower] = self.towers

    # --- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        self.t_s = 0.0
        self.units, self.spells, self.events = [], [], []
        self.decisions = {"me": [], "opp": []}
        self._result, self._overtime = None, False
        self._next_uid = 1
        for side in (self.me, self.opp):
            side.elixir = 5.0
            side.hand = list(side.deck[:4])
            side.queue = list(side.deck[4:])
            side.scheduled = []
            side.last_action_ms = -10_000
            side.next_decision_ms = 0
            side.brain.reset_match()
            if side.tracker is not None:
                side.tracker.elixir.low = side.tracker.elixir.high = 5.0
                side.tracker.elixir.t_s = 0.0
                side.tracker.cycle.deck_seen.clear()
                side.tracker.cycle.history.clear()
        for name, t in self.towers.items():
            t.hp = t.max_hp
            t.active = not name.endswith("_king")
            t.cool_s = 0.0
            t.last_change_ms = 0
            t.destroyed = False

    # --- helpers ----------------------------------------------------------
    def _mult(self, side: Side, card: Card) -> float:
        levels = side.levels
        if levels is None:
            return 1.0
        return levels.mine(card.key, side.king_level)

    def _stats(self, side: Side, card: Card) -> tuple[float, float]:
        m = self._mult(side, card)
        return card.hitpoints * m, _fallback_damage(card) * m

    def _spawn(self, side: Side, card: Card, tile: Point, at_s: float) -> None:
        hp, dmg = self._stats(side, card)
        classes = list(card.unit_classes) or [card.key]
        count = max(1, card.units)
        is_building = card.kind == "building"
        for i in range(count):
            cls = classes[i % len(classes)]
            off = 0.0 if count == 1 else (i - (count - 1) / 2.0) * 0.7
            pos = (tile[0] + off, tile[1])
            u = SimUnit(uid=self._next_uid, card=card.key, kind=cls, side=side.name, tile=pos,
                        hp=hp, max_hp=hp, damage=dmg, hit_period_s=_hit_period(card),
                        range_tiles=card.range_tiles, speed_tiles_s=0.0 if is_building else card.speed_tiles_s,
                        targets_air=card.targets_air, targets_ground=card.targets_ground,
                        buildings_only=card.buildings_only, flying=card.flying, is_building=is_building,
                        deploy_at_s=at_s + card.deploy_time_s,
                        first_seen_ms=int(at_s * 1000),
                        lifetime_s=card.lifetime_s, spawn_class=card.spawn_class,
                        spawn_count=card.spawn_count, spawn_interval_s=card.spawn_interval_s,
                        next_spawn_s=at_s + card.deploy_time_s + card.spawn_interval_s)
            self._next_uid += 1
            self.units.append(u)
            self.events.append({"kind": f"{side.name}_spawn_play", "card": card.key, "cls": cls,
                                "tile": [round(pos[0], 3), round(pos[1], 3)], "t_ms": int(at_s * 1000)})

    def _cast_spell(self, side: Side, card: Card, tile: Point, at_s: float) -> None:
        delay = 0.0
        if card.projectile_speed_tiles_s:
            d = math.dist(SPELL_ORIGIN[side.name], tile)
            delay = d / card.projectile_speed_tiles_s
        self.spells.append(SpellEffect(side.name, card.key, tile, at_s + delay,
                                      card.radius_tiles if card.radius_tiles > 0 else 1.2,
                                      card.damage, card.ct_damage_pct, card.projectile_speed_tiles_s))
        self.events.append({"kind": "spell_cast", "side": side.name, "card": card.key,
                            "tile": [round(tile[0], 3), round(tile[1], 3)], "t_ms": int(at_s * 1000)})

    def _deployable(self, side: Side, card: Card, tile: Point) -> bool:
        if card.kind == "spell":
            return True
        check = (tile[0], self.arena.height - tile[1]) if side.name == "opp" else tile
        return self.arena.deployable(check, card.kind, self._pocket(side))

    def _pocket(self, side: Side) -> dict[str, bool]:
        enemy = "opp" if side.name == "me" else "me"
        return {"left": self.towers[f"{enemy}_left"].hp <= 0,
                "right": self.towers[f"{enemy}_right"].hp <= 0}

    def play(self, side: Side, card: str, tile: Point) -> bool:
        """Apply a card play for ``side``. Returns False when illegal (never raises)."""
        c = self.cards.get(card)
        if c is None or side.hand.count(card) == 0:
            return False
        if c.cost > side.elixir + 1e-6:
            return False
        if not self._deployable(side, c, tile):
            return False
        slot = side.hand.index(card)
        side.elixir = max(0.0, side.elixir - c.cost)
        side.last_action_ms = int(self.t_s * 1000)
        side.draw(card)
        other = self.opp if side is self.me else self.me
        if other.tracker is not None:
            other.tracker.on_play(card, c.cost, self.t_s)
        self.events.append({"kind": "my_play" if side is self.me else "opp_play", "card": card,
                            "slot": slot, "t_ms": int(self.t_s * 1000)})
        if c.is_spell:
            self._cast_spell(side, c, tile, self.t_s)
        else:
            self._spawn(side, c, tile, self.t_s)
        side.brain.confirm_played(card, int(self.t_s * 1000))
        return True

    # --- per-tick update --------------------------------------------------
    def step(self) -> None:
        if self._result is not None:
            return
        prev_t = self.t_s
        self.t_s = round(self.t_s + self.dt, 6)
        for side in (self.me, self.opp):
            side.elixir = min(MAX_ELIXIR, side.elixir + generated_between(prev_t, self.t_s, PHASES))
            if side.tracker is not None:
                side.tracker.advance(self.t_s)

        # due scheduled actions (reaction-delayed)
        for side in (self.me, self.opp):
            due = [a for a in side.scheduled if a[0] <= self.t_s]
            side.scheduled = [a for a in side.scheduled if a[0] > self.t_s]
            for _, card, tile, _slot in sorted(due):
                self.play(side, card, tile)

        self._update_units()
        self._update_towers()
        self._update_spells()
        self._cleanup()
        self._check_end()

        # brains decide at their own cadence, only when no action is in flight
        for side in (self.me, self.opp):
            if side.scheduled:
                continue
            t_ms = int(self.t_s * 1000)
            if t_ms < side.next_decision_ms:
                continue
            side.next_decision_ms = t_ms + side.decision_every_ms
            state = self.view(side)
            cand = side.brain.decide(state, t_ms)
            if cand is None:
                continue
            self.decisions[side.name].append({"t_ms": t_ms, "card": cand.card,
                                              "rule": cand.rule_id, "tile": list(cand.tile),
                                              "score": cand.score})
            exec_ms = cand.execute_at_ms if cand.execute_at_ms is not None else t_ms
            when = max(exec_ms, t_ms + side.reaction_ms) / 1000.0
            side.scheduled.append((when, cand.card, cand.tile, cand.slot))

    def _update_units(self) -> None:
        for u in list(self.units):
            if u.hp <= 0 or self.t_s < u.deploy_at_s:
                continue
            if u.cool_s > 0:
                u.cool_s = max(0.0, u.cool_s - self.dt)
            card = self.cards.get(u.card)
            # buildings: lifetime expiry and periodic spawns
            if u.is_building:
                if u.lifetime_s is not None and self.t_s > u.deploy_at_s + u.lifetime_s:
                    u.hp = 0
                    continue
                if u.spawn_class and self.t_s >= u.next_spawn_s:
                    sc = self.cards.card_for_class(u.spawn_class)
                    if sc is not None and sum(1 for x in self.units if x.card == sc.key
                                              and x.side == u.side) < u.spawn_cap:
                        hp, dmg = self._stats_side(u.side, sc)
                        self._spawn_unit_entity(u.side, sc.key, sc.unit_classes[0],
                                               (u.tile[0], u.tile[1] + 0.8), hp, dmg, sc,
                                               self.t_s, first_seen=int(self.t_s * 1000))
                    u.next_spawn_s = self.t_s + max(0.5, u.spawn_interval_s)
            target = self._acquire(u)
            if target is None:
                continue
            dist = math.dist(u.tile, target.tile)
            reach = u.range_tiles + (TOWER_RADIUS if isinstance(target, Tower) else 0.0)
            if dist > reach:
                self._move(u, target.tile)
            elif u.cool_s <= 0:
                self._attack(u, target, card)

    def _stats_side(self, side_name: str, card: Card) -> tuple[float, float]:
        side = self.me if side_name == "me" else self.opp
        return self._stats(side, card)

    def _spawn_unit_entity(self, side_name: str, card_key: str, cls: str, tile: Point, hp: float,
                           dmg: float, card: Card, at_s: float, first_seen: int) -> None:
        u = SimUnit(uid=self._next_uid, card=card_key, kind=cls, side=side_name, tile=tile, hp=hp,
                    max_hp=hp, damage=dmg, hit_period_s=_hit_period(card), range_tiles=card.range_tiles,
                    speed_tiles_s=card.speed_tiles_s, targets_air=card.targets_air,
                    targets_ground=card.targets_ground, buildings_only=card.buildings_only,
                    flying=card.flying, is_building=False, deploy_at_s=at_s, first_seen_ms=first_seen)
        self._next_uid += 1
        self.units.append(u)
        self.events.append({"kind": f"{side_name}_spawn_play", "card": card_key, "cls": cls,
                            "tile": [round(tile[0], 3), round(tile[1], 3)], "t_ms": first_seen})

    def _acquire(self, u: SimUnit) -> SimUnit | Tower | None:
        enemies = [e for e in self.units if e.side != u.side and e.hp > 0]
        if u.buildings_only:
            buildings = [e for e in enemies if e.is_building]
            if buildings:
                return min(buildings, key=lambda e: math.dist(u.tile, e.tile))
            return self._lane_tower(u)
        hittable = [e for e in enemies if u.can_hit(e)]
        near = [e for e in hittable if math.dist(u.tile, e.tile) <= AGGRO_TILES]
        if near:
            return min(near, key=lambda e: (math.dist(u.tile, e.tile), e.uid))
        if hittable:
            return min(hittable, key=lambda e: (math.dist(u.tile, e.tile), e.uid))
        return self._lane_tower(u)

    def _lane_tower(self, u: SimUnit) -> Tower:
        enemy = "opp" if u.side == "me" else "me"
        lane = self.arena.lane_of(u.tile[0])
        princess = f"{enemy}_{lane}"
        if self.towers[princess].alive:
            return self.towers[princess]
        return self.towers[f"{enemy}_king"]

    def _route(self, u: SimUnit, target: Point) -> list[Point]:
        """Lane-following waypoints from ``u`` to ``target``, never behind the unit.

        ``path.waypoints`` always starts with the lane's near bridge, which makes a unit
        that has already reached the bridge walk backwards first and oscillate. This
        version only includes bridges still ahead.
        """
        if u.flying:
            return [target]
        lane = self.arena.lane_of(u.tile[0])
        bx = self.arena.bridges_x[0 if lane == "left" else 1]
        y = u.tile[1]
        if u.side == "me":
            if y >= self.arena.river_y[1]:
                return [target]
            if y < self.arena.river_y[0]:
                return [(bx, self.arena.river_y[0]), (bx, self.arena.river_y[1]), target]
            return [(bx, self.arena.river_y[1]), target]
        if y <= self.arena.river_y[0]:
            return [target]
        if y > self.arena.river_y[1]:
            return [(bx, self.arena.river_y[1]), (bx, self.arena.river_y[0]), target]
        return [(bx, self.arena.river_y[0]), target]

    @staticmethod
    def _walk(pts: list[Point], start: Point, dist: float) -> Point:
        cur = start
        for b in pts:
            seg = math.dist(cur, b)
            if seg < 1e-6:
                continue
            if dist <= seg:
                f = dist / seg
                return (cur[0] + (b[0] - cur[0]) * f, cur[1] + (b[1] - cur[1]) * f)
            cur, dist = b, dist - seg
        return cur

    def _move(self, u: SimUnit, target: Point) -> None:
        if u.speed_tiles_s <= 0:
            return
        new = self._walk(self._route(u, target), u.tile, u.speed_tiles_s * self.dt)
        u.tile = (round(new[0], 4), round(new[1], 4))

    def _attack(self, u: SimUnit, target: SimUnit | Tower, card: Card | None) -> None:
        if u.cool_s > 0:
            return
        u.cool_s = u.hit_period_s
        dmg = u.damage
        if isinstance(target, Tower):
            target.hp = max(0.0, target.hp - dmg)
            target.last_change_ms = int(self.t_s * 1000)
            if target.name.endswith("_king"):
                target.active = True
            self._maybe_destroy_tower(target)
        else:
            target.hp -= dmg

    def _update_towers(self) -> None:
        for name, t in self.towers.items():
            if not t.alive:
                continue
            if name.endswith("_king") and not t.active:
                continue
            if t.cool_s > 0:
                t.cool_s = max(0.0, t.cool_s - self.dt)
                continue
            enemies = [u for u in self.units if u.side != t.side and u.hp > 0
                       and self.t_s >= u.deploy_at_s]
            in_range = [u for u in enemies if math.dist(u.tile, t.pos) <= TOWER_RANGE]
            if not in_range:
                continue
            target = min(in_range, key=lambda u: (math.dist(u.tile, t.pos), u.uid))
            level = self.me.king_level if t.side == "me" else self.opp.king_level
            mult = 1.1 ** max(0, level - 1)
            base = PRINCESS_DMG if not name.endswith("_king") else KING_DMG
            period = PRINCESS_PERIOD_S if not name.endswith("_king") else KING_PERIOD_S
            target.hp -= base * mult
            t.cool_s = period
            if target.hp <= 0:
                self.events.append({"kind": "unit_died", "side": target.side, "cls": target.kind,
                                    "t_ms": int(self.t_s * 1000)})

    def _update_spells(self) -> None:
        due = [s for s in self.spells if s.at_s <= self.t_s]
        self.spells = [s for s in self.spells if s.at_s > self.t_s]
        for s in due:
            enemy = "opp" if s.side == "me" else "me"
            if s.damage > 0:
                for u in self.units:
                    if u.side != enemy or u.hp <= 0:
                        continue
                    if math.dist(u.tile, s.tile) <= s.radius:
                        u.hp -= s.damage
            # crown towers in radius take the reduced spell damage
            for name, t in self.towers.items():
                if t.side != enemy or not t.alive:
                    continue
                if math.dist(t.pos, s.tile) <= s.radius + TOWER_RADIUS:
                    t.hp = max(0.0, t.hp - s.damage * s.ct_pct / 100.0)
                    t.last_change_ms = int(self.t_s * 1000)
                    if name.endswith("_king"):
                        t.active = True
                    self._maybe_destroy_tower(t)

    def _maybe_destroy_tower(self, t: Tower) -> None:
        if t.destroyed or t.hp > 0:
            return
        t.destroyed = True
        self.events.append({"kind": "tower_destroyed", "tower": t.name,
                            "t_ms": int(self.t_s * 1000)})
        if t.name.endswith("_king"):
            t.active = False
        else:
            # a fallen princess wakes the king
            king = self.towers[f"{t.side}_king"]
            if king.alive:
                king.active = True

    def _cleanup(self) -> None:
        self.units = [u for u in self.units if u.hp > 0]

    # --- state view -------------------------------------------------------
    def view(self, side: Side) -> GameState:
        enemy = "opp" if side is self.me else "me"
        units = [Unit(u.uid, u.kind, u.side, u.tile, (0.0, 0.0), max(0.0, u.hp / u.max_hp),
                      u.first_seen_ms, 0.95, flying=u.flying)
                 for u in self.units if u.hp > 0]
        towers = {name: int(round(t.hp)) for name, t in self.towers.items()}
        my_crowns = sum(1 for n, t in self.towers.items() if n.startswith(enemy) and t.hp <= 0)
        opp_crowns = sum(1 for n, t in self.towers.items() if n.startswith(side.name) and t.hp <= 0)
        if self.towers[f"{enemy}_king"].hp <= 0:
            my_crowns = 3
        if self.towers[f"{side.name}_king"].hp <= 0:
            opp_crowns = 3
        t_ms = int(self.t_s * 1000)
        tracker = side.tracker
        other = self.opp if side is self.me else self.me
        stable = {n: max(0, t_ms - t.last_change_ms) for n, t in self.towers.items()}
        state = GameState(
            t_ms=t_ms, host_ns=0, frame_size=(464, 1024), phase=phase_at(self.t_s),
            my_elixir=round(side.elixir, 3),
            opp_elixir=tracker.elixir.interval() if tracker is not None
            else (round(other.elixir, 2), round(other.elixir, 2)),
            hand=list(side.hand),
            hand_affordable=[c is not None and c in self.cards and self.cards.cost(c) <= side.elixir + 1e-6
                             for c in side.hand],
            hand_fresh=[True] * len(side.hand), next_card=side.queue[0] if side.queue else None,
            units=units, towers=towers, crowns=(my_crowns, opp_crowns),
            opp_deck_seen=list(tracker.cycle.deck_seen) if tracker is not None else [],
            opp_hand_possible=set(tracker.cycle.possible_hand()) if tracker is not None else set(),
            opp_last_four=list(tracker.cycle.last_four) if tracker is not None else [],
            pocket_open=self._pocket(side), warnings=[])
        state.match_t_s = self.t_s
        state.clock_drift_s = 0.0
        state.clock_activity = None
        state.tower_max_hp = {n: t.max_hp for n, t in self.towers.items()}
        state.tower_hp_stable_ms = stable
        state.my_king_level = side.king_level
        state.opp_king_level = (self.opp if side is self.me else self.me).king_level
        return state

    # --- end conditions ---------------------------------------------------
    def _crown_counts(self) -> tuple[int, int]:
        my = sum(1 for n, t in self.towers.items() if n.startswith("opp_") and t.hp <= 0)
        opp = sum(1 for n, t in self.towers.items() if n.startswith("me_") and t.hp <= 0)
        if self.towers["opp_king"].hp <= 0:
            my = 3
        if self.towers["me_king"].hp <= 0:
            opp = 3
        return my, opp

    def _tower_hp_diff(self) -> int:
        mine = sum(max(0, t.hp) for n, t in self.towers.items() if n.startswith("me_"))
        theirs = sum(max(0, t.hp) for n, t in self.towers.items() if n.startswith("opp_"))
        return int(mine - theirs)

    def _check_end(self) -> None:
        if self._result is not None:
            return
        my_king_dead = self.towers["me_king"].hp <= 0
        opp_king_dead = self.towers["opp_king"].hp <= 0
        if opp_king_dead or my_king_dead:
            self._finish("win" if opp_king_dead and not my_king_dead else
                         "loss" if my_king_dead and not opp_king_dead else "draw",
                         "king_tower")
            return
        if self.t_s < REGULATION_S:
            return
        if not self._overtime:
            my, opp = self._crown_counts()
            if my != opp:
                self._finish("win" if my > opp else "loss", "crowns_regulation")
                return
            self._overtime = True
        my, opp = self._crown_counts()
        if my != opp:
            self._finish("win" if my > opp else "loss", "crowns_overtime")
            return
        if self.t_s >= REGULATION_S + OVERTIME_S:
            self._finish("draw", "time")

    def _finish(self, result: str, reason: str) -> None:
        my, opp = self._crown_counts()
        self._result = SimResult(result, my, opp, round(self.t_s, 3), self._overtime,
                                 self._tower_hp_diff(), reason)
        self.events.append({"kind": "match_end", "result": result, "reason": reason,
                            "t_ms": int(self.t_s * 1000)})

    @property
    def result(self) -> SimResult | None:
        return self._result


def king_level_of_towers(towers: dict[str, int]) -> int | None:
    """Infer a King Level from Princess Tower HP values (used when loading recordings)."""
    levels = {king_level_from_princess_hp(towers.get(f"{side}_{pos}"))
              for side in ("me", "opp") for pos in ("left", "right")}
    levels.discard(None)
    return levels.pop() if len(levels) == 1 else None
