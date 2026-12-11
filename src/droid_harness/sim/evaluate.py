"""Evaluate strategies offline: seat-balanced matchups, round-robin Elo, and tuning search."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .match import SideSpec, SimContext, aggregate, parse_side_spec, run_game


def reorient(summary: dict, our_seat: str) -> dict:
    """Re-express a world-perspective summary from our strategy's seat."""
    if our_seat == "me":
        return summary
    out = dict(summary)
    res = summary.get("result")
    out["result"] = {"win": "loss", "loss": "win"}.get(res, res)
    out["my_crowns"], out["opp_crowns"] = summary.get("opp_crowns", 0), summary.get("my_crowns", 0)
    out["tower_hp_diff"] = -int(summary.get("tower_hp_diff") or 0)
    return out


def evaluate_matchup(ctx: SimContext, our_spec: SideSpec, opp_spec: SideSpec, *, games: int,
                     strategy_resolver: Callable[[str], Path], seed: int = 0,
                     alternate_seats: bool = True) -> dict:
    """Play ``games`` and aggregate from our strategy's perspective.

    With ``alternate_seats`` the odd games swap sides, so arena/mirrror bias cancels.
    """
    rows = []
    for i in range(games):
        our_seat = "me"
        if alternate_seats and i % 2 == 1:
            s = run_game(ctx, opp_spec, our_spec, strategy_resolver=strategy_resolver,
                         match_id=f"eval-{seed}-{i}-swapped", title=f"game {i} (swapped)")
            our_seat = "opp"
        else:
            s = run_game(ctx, our_spec, opp_spec, strategy_resolver=strategy_resolver,
                         match_id=f"eval-{seed}-{i}", title=f"game {i}")
        rows.append(reorient(s, our_seat))
    agg = aggregate(rows)
    agg["summaries"] = rows
    return agg


# --- Bradley-Terry -------------------------------------------------------
def bradley_terry(results: dict[str, dict[str, tuple[float, float]]], iterations: int = 200,
                  prior_games: float = 2.0, prior_strength: float = 0.0) -> dict[str, float]:
    """L2-regularized Bradley-Terry MLE over ``results[a][b] = (score_a, games_ab)``.

    Draws count as half a win. ``prior_games`` pseudo-games at ``prior_strength`` pull every
    rating toward the anchor, which keeps small round-robins finite.
    """
    names = list(results)
    r = {n: 0.0 for n in names}
    for _ in range(iterations):
        new = {}
        for a in names:
            wins = prior_games * (1.0 / (1.0 + math.exp(-prior_strength)) if prior_games else 0.0)
            expected = prior_games * (1.0 / (1.0 + math.exp(prior_strength)))
            for b in names:
                if a == b:
                    continue
                sa, n = results[a].get(b, (0.0, 0.0))
                sb, m = results[b].get(a, (0.0, 0.0))
                games = n + m
                if games <= 0:
                    continue
                p = 1.0 / (1.0 + math.exp(-(r[a] - r[b])))
                wins += sa
                expected += games * p
            new[a] = r[a] + (math.log(max(wins, 1e-9)) - math.log(max(expected, 1e-9)))
        scale = sum(new.values()) / len(new)
        r = {k: v - scale for k, v in new.items()}
        if max(abs(new[k] - r[k]) for k in names) < 1e-6:
            break
    return r


def elo_scale(ratings: dict[str, float], anchor: float = 1500.0) -> dict[str, float]:
    """Map centered log-ratings onto the Elo scale (400 points per 10x likelihood)."""
    mean = sum(ratings.values()) / len(ratings)
    k = 400.0 / math.log(10.0)
    return {name: anchor + (r - mean) * k for name, r in ratings.items()}


def run_bench(ctx: SimContext, entrants: list[SideSpec], *, games_per_pair: int,
              strategy_resolver: Callable[[str], Path], seed: int = 0) -> dict:
    """Round-robin every pair, both decks/seats, then rank by Bradley-Terry Elo."""
    results: dict[str, dict[str, tuple[float, float]]] = {e.label: {} for e in entrants}
    crowns: dict[str, int] = {e.label: 0 for e in entrants}
    for i, a in enumerate(entrants):
        for b in entrants[i + 1:]:
            a_score = 0.0
            a_games = 0
            for g in range(games_per_pair):
                # Alternate which entrant plays the simulator's bottom seat.
                a_is_me = g % 2 == 0
                ours, theirs = (a, b) if a_is_me else (b, a)
                s = run_game(ctx, ours, theirs, strategy_resolver=strategy_resolver,
                             match_id=f"bench-{seed}-{a.label[:12]}-{b.label[:12]}-{g}",
                             title=f"bench {a.label} vs {b.label}")
                ra = reorient(s, "me" if a_is_me else "opp")
                a_score += {"win": 1.0, "draw": 0.5}.get(ra["result"], 0.0)
                a_games += 1
                crowns[a.label] += int(ra["my_crowns"]) - int(ra["opp_crowns"])
            results[a.label][b.label] = (a_score, float(a_games))
            results[b.label][a.label] = (float(a_games) - a_score, float(a_games))
    ratings = bradley_terry(results)
    elo = elo_scale(ratings)
    table = []
    for e in entrants:
        wins = sum(v[0] for v in results[e.label].values())
        games = sum(v[1] for v in results[e.label].values())
        table.append({"name": e.label, "elo": round(elo[e.label], 1),
                      "score": wins, "games": games, "win_rate": wins / games if games else 0.0,
                      "crown_diff": crowns[e.label]})
    table.sort(key=lambda r: r["elo"], reverse=True)
    return {"entrants": table, "ratings": elo, "pair_results": results}


# --- tuning search -------------------------------------------------------
DEFAULT_KNOBS: dict[str, tuple[float, float]] = {
    "act_threshold": (0.08, 0.30),
    "defense_reserve": (0.0, 4.0),
    "giant_safe_build_elixir": (7.0, 10.0),
    "spell_value_threshold": (2.5, 5.5),
    "counter_in_hand_mult": (0.2, 0.8),
    "counter_out_mult": (0.8, 1.8),
    "press_opp_elixir_max": (2.0, 5.0),
    "min_elixir_to_attack": (4.0, 8.0),
    "max_opp_elixir_to_bridge": (4.0, 8.5),
}


@dataclass
class TrainOptions:
    base_strategy: Path
    opponents: list[str]
    trials: int = 12
    games: int = 6
    seed: int = 0
    out_dir: Path = Path("configs/strategies/training")
    report_dir: Path = Path("data/training/reports")
    knobs: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_KNOBS))


def _candidate_yaml(base: Path, name: str, changes: dict[str, float], candidate_dir: Path) -> dict:
    raw = yaml.safe_load(base.read_text())
    params = dict(raw.get("params") or {})
    for k, v in changes.items():
        params[k] = v
    raw["params"] = params
    raw["strategy"] = name
    raw["parent"] = base.stem
    if raw.get("counters"):
        # The candidate lives in an isolated directory; point back at the shared CSV.
        cpath = (base.parent / raw["counters"]).resolve()
        raw["counters"] = str(Path(os.path.relpath(cpath, candidate_dir.resolve())))
    return raw


def train_strategy(ctx: SimContext, opts: TrainOptions, *, strategy_resolver) -> dict:
    """Random search over 1-2 strategy knobs, scored by seat-balanced simulated win rate."""
    rng = random.Random(opts.seed)
    base = opts.base_strategy
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    opts.report_dir.mkdir(parents=True, exist_ok=True)

    opponent_specs = [parse_side_spec(o, default_strategy=str(base)) for o in opts.opponents]
    trials = []
    best = None
    knob_names = list(opts.knobs)
    for t in range(opts.trials):
        changes = {}
        for name in rng.sample(knob_names, k=min(2, len(knob_names))):
            lo, hi = opts.knobs[name]
            changes[name] = round(rng.uniform(lo, hi), 3)
        name = f"training-{base.stem}-t{t:03d}"
        raw = _candidate_yaml(base, name, changes, opts.out_dir)
        path = opts.out_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(raw, sort_keys=False))
        spec = SideSpec(label=name, strategy=str(path))
        scores = []
        for opp in opponent_specs:
            agg = evaluate_matchup(ctx, spec, opp, games=opts.games,
                                   strategy_resolver=strategy_resolver,
                                   seed=opts.seed * 1000 + t * 10)
            scores.append(agg)
        wins = sum(s["wins"] for s in scores)
        losses = sum(s["losses"] for s in scores)
        draws = sum(s["draws"] for s in scores)
        n = sum(s["games"] for s in scores) or 1
        crown_diff = sum(s["crown_diff"] for s in scores)
        hp_diff = sum(s["tower_hp_diff_mean"] for s in scores) / len(scores)
        score = (wins + 0.5 * draws) / n + 0.05 * crown_diff / (3 * n) + 0.01 * hp_diff / 1000.0
        trials.append({"trial": t, "name": name, "changes": changes, "path": str(path),
                       "wins": wins, "losses": losses, "draws": draws, "games": n,
                       "crown_diff": crown_diff, "tower_hp_diff_mean": round(hp_diff, 1),
                       "score": round(score, 4)})
        if best is None or score > best["score"]:
            best = trials[-1]
        print(f"[train] {name} {changes} -> {wins}-{losses}-{draws} score {score:.3f}", flush=True)

    stamp = f"{opts.seed:04d}"
    report = {"base": str(base), "seed": opts.seed, "trials": trials, "best": best,
              "opponents": opts.opponents, "games_per_opponent": opts.games}
    (opts.report_dir / f"train-{stamp}.json").write_text(json.dumps(report, indent=1))
    lines = [f"# Training search: {base.stem}", "",
             f"Seed {opts.seed}, {opts.trials} trials, {opts.games} games per opponent.",
             f"Opponents: {', '.join(opts.opponents)}", "",
             "| trial | changes | W-L-D | crown diff | score |", "| --- | --- | --- | --- | --- |"]
    for r in sorted(trials, key=lambda x: x["score"], reverse=True):
        ch = ", ".join(f"{k}={v}" for k, v in r["changes"].items())
        lines.append(f"| {r['name']} | {ch} | {r['wins']}-{r['losses']}-{r['draws']} | "
                     f"{r['crown_diff']} | {r['score']} |")
    (opts.report_dir / f"train-{stamp}.md").write_text("\n".join(lines) + "\n")
    return report
