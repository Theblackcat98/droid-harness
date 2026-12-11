"""The offline engine: determinism, elixir/cycle, movement, combat, spells, end states."""

from __future__ import annotations

import pytest
from sim_helpers import idle_side, policy_side, run_until, world


def test_two_identical_runs_are_deterministic(cards, arena):
    results = []
    for _ in range(2):
        w = world(policy_side(cards, arena, "me"), policy_side(cards, arena, "opp", mirror=True),
                  seed=7)
        run_until(w, seconds=45)
        results.append((w.result.result if w.result else None,
                        [e for e in w.events if e["kind"] != "unit_died"],
                        {k: round(t.hp, 3) for k, t in w.towers.items()},
                        sorted((u.kind, u.side, round(u.tile[0], 3), round(u.tile[1], 3),
                                round(u.hp, 3)) for u in w.units)))
    assert results[0] == results[1]


def test_play_cycle_returns_first_card_after_four_plays(cards, arena):
    deck = ["knight", "musketeer", "ice_golem", "cannon", "fireball", "the_log", "ice_spirit",
            "skeletons"]
    me = idle_side("me", deck)
    opp = idle_side("opp", list(deck))
    w = world(me, opp)
    first = me.hand[0]
    order = [me.hand[i] for i in range(4)]
    for card in order:
        me.elixir = 10.0
        assert w.play(me, card, (9.0, 12.0)) is True
    assert first not in me.hand  # it is now at the front of the cycle queue
    assert me.queue[0] == first
    me.elixir = 10.0
    assert w.play(me, me.hand[0], (9.0, 12.0)) is True
    assert first in me.hand


def test_elixir_regenerates_and_caps(cards, arena):
    me = idle_side("me", ["knight", "musketeer", "fireball", "arrows"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    me.elixir = 2.0
    run_until(w, seconds=6)
    assert me.elixir == pytest.approx(min(10.0, 2.0 + 6 / 2.8), abs=0.15)


def test_ground_unit_crosses_river_and_damages_tower(cards, arena):
    me = idle_side("me", ["golem", "knight", "musketeer", "fireball"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    me.elixir = 10.0
    assert w.play(me, "golem", (3.5, 14.5))
    run_until(w, seconds=60)
    assert w.towers["opp_left"].hp < w.towers["opp_left"].max_hp


def test_flying_unit_takes_direct_path(cards, arena):
    me = idle_side("me", ["baby_dragon", "knight", "musketeer", "fireball"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    me.elixir = 10.0
    assert w.play(me, "baby_dragon", (9.0, 10.0))
    run_until(w, seconds=6)
    dragon = next(u for u in w.units if u.kind == "baby_dragon")
    assert dragon.tile[1] > 15.0  # flying straight over the river, no bridge detour


def test_spell_damages_units_in_radius(cards, arena):
    me = idle_side("me", ["fireball", "knight", "musketeer", "arrows"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    # An enemy skeleton trio right where the fireball will land.
    w._spawn(opp, w.cards["skeletons"], (9.0, 12.0), 0.0)
    for u in w.units:
        u.deploy_at_s = 0.0
    me.elixir = 10.0
    assert w.play(me, "fireball", (9.0, 12.0))
    run_until(w, seconds=4)
    assert all(u.hp <= 0 for u in w.units if u.side == "opp")


def test_building_is_stationary_and_shoots(cards, arena):
    me = idle_side("me", ["cannon", "knight", "musketeer", "fireball"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    me.elixir = 10.0
    assert w.play(me, "cannon", (7.5, 10.5))
    run_until(w, seconds=2)
    cannon = next(u for u in w.units if u.kind == "cannon")
    assert cannon.tile == (7.5, 10.5)
    # Put an enemy next to it; the cannon must shoot without moving.
    w._spawn(opp, w.cards["knight"], (9.5, 10.5), 0.0)
    run_until(w, seconds=4)
    knight = next(u for u in w.units if u.side == "opp")
    assert knight.hp < knight.max_hp
    assert cannon.tile == (7.5, 10.5)


def test_tower_destruction_opens_pocket_and_wakes_king(cards, arena):
    me = idle_side("me", ["golem", "knight", "musketeer", "fireball"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    tower = w.towers["opp_left"]
    tower.hp = 0
    w._maybe_destroy_tower(tower)
    assert not tower.alive
    assert w.towers["opp_king"].active is True
    assert w._pocket(me)["left"] is True
    my_crowns, _ = w._crown_counts()
    assert my_crowns == 1


def test_king_death_ends_match(cards, arena):
    me = idle_side("me", ["golem", "knight", "musketeer", "fireball"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    w.towers["opp_king"].hp = 0
    w._maybe_destroy_tower(w.towers["opp_king"])
    w.step()
    assert w.result is not None
    assert w.result.result == "win"
    assert w.result.reason == "king_tower"


def test_tied_regulation_goes_to_overtime_then_draw(cards, arena):
    me = idle_side("me", ["knight", "musketeer", "fireball", "arrows"])
    opp = idle_side("opp", ["knight", "musketeer", "fireball", "arrows"])
    w = world(me, opp)
    w.t_s = 179.0
    run_until(w, seconds=70)
    assert w.result is not None
    assert w.result.overtime is True
    assert w.result.result == "draw"
    assert w.result.duration_s >= 240.0


def test_top_seat_policy_places_on_its_own_half(cards, arena):
    me = idle_side("me", ["knight", "musketeer", "fireball", "arrows"])
    opp = policy_side(cards, arena, "opp", mirror=True)
    w = world(me, opp)
    run_until(w, seconds=40)
    opp_spawns = [e for e in w.events if e["kind"] == "opp_spawn_play"]
    assert opp_spawns
    assert all(e["tile"][1] > 15.0 for e in opp_spawns)  # opponent deploys on the top half


def test_mirrored_state_swaps_sides_and_towers(cards, arena):
    from droid_harness.domains.clash_royale.state import GameState, Unit
    from droid_harness.sim.engine import mirror_state

    s = GameState(t_ms=0, towers={"me_left": 100, "opp_right": 50}, crowns=(1, 0))
    s.units = [Unit(1, "knight", "me", (3.0, 4.0))]
    m = mirror_state(s, 32.0)
    assert m.towers == {"opp_left": 100, "me_right": 50}
    assert m.units[0].side == "opp"
    assert m.units[0].tile == (3.0, 28.0)
    assert m.crowns == (1, 0)
