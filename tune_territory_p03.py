#!/usr/bin/env python3
"""Controlled Territory-weight sweep for Cinderfall Project 3.

Place this file beside cinderfall_todo.py and run:
    python tune_territory_p03.py

Optional quick run:
    python tune_territory_p03.py --module cinderfall_todo.py --seeds 1411,1513 --scales 0,1,1.5

The project file is never edited. Baseline uses its original evaluator;
candidate agents use the same evaluator with only the reachable-territory
term (0.12 * territory) multiplied by a candidate scale. Relic Potential and
all other heuristic terms remain unchanged. Both agents use Alpha-Beta at the
same depth, with each seed tested from both player seats.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import random
import statistics
import sys
import time
from pathlib import Path


DEFAULT_SEEDS = "1411,1513,1617,1721,1823,1931,2039,2141,2243,2351,2459,2561"
DEFAULT_SCALES = "0,0.5,0.75,1,1.25,1.5"


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}")
    spec = importlib.util.spec_from_file_location("cinderfall_territory_tuning_project", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_evaluator(project, original_evaluate, territory_scale: float):
    """Reproduce current evaluate_state, scaling only the territory term."""
    def evaluate_state(world, state, perspective):
        if world.is_terminal(state):
            return original_evaluate(world, state, perspective)

        opponent = 1 - perspective
        late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

        def side_value(side: int) -> float:
            value = 8.0 * state.score_of(side)

            moves = len(world.movement_actions_for(state, side))
            value += 1.15 * moves
            if moves <= 1:
                value -= 8.0
            if moves == 0:
                value -= 10.0

            territory, relic_potential = world.reachable_summary(state, side)
            value += territory_scale * 0.12 * territory
            value += 2.8 * relic_potential

            position = state.pos_of(side)
            value += 0.65 * world.tile_stability(state, position)
            if world.is_shrine(position):
                value += 0.35 + 2.0 * late_game

            value += 1.35 * state.vaults_of(side)
            quake_targets = world.quake_targets(state, side)
            quake_ready = state.quake_cd_of(side) == 0 and bool(quake_targets)
            if quake_ready:
                value += 0.9

            cracked_targets = sum(
                1 for idx in quake_targets
                if world.tile_stability(state, idx) == 1
            )
            pressure_weight = 0.9 if quake_ready else 0.3
            value += pressure_weight * min(cracked_targets, 4)
            return value

        return side_value(perspective) - side_value(opponent)

    return evaluate_state


def random_opening(project, world, seed: int, opening_plies: int):
    rng = random.Random(seed)
    state = world.initial_state()
    for _ in range(opening_plies):
        if world.is_terminal(state):
            break
        actions = world.legal_actions(state)
        if not actions:
            break
        state = world.apply_action(state, rng.choice(actions))
    if world.is_terminal(state):
        raise RuntimeError(
            f"Seed {seed} produced a terminal opening at ply {state.ply}; "
            "choose another seed or fewer opening plies."
        )
    return state


def run_search(project, world, state, evaluator, depth):
    previous = project.evaluate_state
    try:
        project.evaluate_state = evaluator
        started = time.perf_counter()
        action, score, nodes = project.alpha_beta_search(
            world, state, depth, state.turn
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
    finally:
        project.evaluate_state = previous

    if action not in world.legal_actions(state):
        raise AssertionError(f"Illegal action {action!r} at ply {state.ply}.")
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(f"Invalid search result: {action}, {score}, {nodes}.")
    return action, float(score), int(nodes), elapsed_ms


def play_match(project, world, opening_state, baseline_eval, candidate_eval,
               candidate_scale, baseline_side, depth, seed, move_rows):
    state = opening_state
    stats = {
        "baseline": {"nodes": [], "times": [], "moves": 0},
        "candidate": {"nodes": [], "times": [], "moves": 0},
    }

    for _ in range(project.MAX_PLIES - state.ply + 1):
        if world.is_terminal(state):
            break
        agent = "baseline" if state.turn == baseline_side else "candidate"
        evaluator = baseline_eval if agent == "baseline" else candidate_eval
        action, score, nodes, elapsed = run_search(
            project, world, state, evaluator, depth
        )
        stats[agent]["nodes"].append(nodes)
        stats[agent]["times"].append(elapsed)
        stats[agent]["moves"] += 1
        move_rows.append({
            "candidate_territory_scale": candidate_scale,
            "baseline_side": baseline_side,
            "seed": seed,
            "ply_before_move": state.ply,
            "side_to_move": state.turn,
            "agent": agent,
            "depth": depth,
            "action": action,
            "root_score": f"{score:.8f}",
            "nodes": nodes,
            "elapsed_ms": f"{elapsed:.4f}",
        })
        state = world.apply_action(state, action)

    if not world.is_terminal(state):
        raise AssertionError(
            f"Match did not reach a terminal state (scale={candidate_scale}, seed={seed})."
        )

    score0, score1, reason = world.final_scores(state)
    baseline_score = score0 if baseline_side == project.SOLARIS else score1
    candidate_score = score1 if baseline_side == project.SOLARIS else score0
    winner = "baseline" if baseline_score > candidate_score else (
        "candidate" if candidate_score > baseline_score else "draw"
    )

    def avg(values):
        return statistics.mean(values) if values else 0.0

    return {
        "candidate_territory_scale": candidate_scale,
        "baseline_territory_scale": 1.0,
        "baseline_side": baseline_side,
        "candidate_side": 1 - baseline_side,
        "seed": seed,
        "opening_ply": opening_state.ply,
        "depth": depth,
        "final_ply": state.ply,
        "solaris_score": score0,
        "vesper_score": score1,
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "candidate_minus_baseline": candidate_score - baseline_score,
        "winner": winner,
        "terminal_reason": reason,
        "baseline_moves": stats["baseline"]["moves"],
        "candidate_moves": stats["candidate"]["moves"],
        "baseline_avg_nodes": round(avg(stats["baseline"]["nodes"]), 2),
        "candidate_avg_nodes": round(avg(stats["candidate"]["nodes"]), 2),
        "baseline_avg_ms": round(avg(stats["baseline"]["times"]), 4),
        "candidate_avg_ms": round(avg(stats["candidate"]["times"]), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Cinderfall Territory-weight scale sweep")
    parser.add_argument("--module", default="cinderfall_todo.py")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--opening-plies", type=int, default=6)
    parser.add_argument("--scales", default=DEFAULT_SCALES)
    parser.add_argument("--output-dir", default="p03_territory_weight_results")
    args = parser.parse_args()

    if args.depth < 1 or args.opening_plies < 0:
        raise SystemExit("Depth must be >= 1 and opening plies must be >= 0.")
    try:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        scales = [float(x.strip()) for x in args.scales.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit("Seeds must be integers and scales must be numbers.") from exc
    if not seeds or not scales or any(s < 0 for s in scales):
        raise SystemExit("Provide at least one seed and non-negative scales.")
    if len(set(seeds)) != len(seeds) or len(set(scales)) != len(scales):
        raise SystemExit("Seeds and scales must not contain duplicates.")
    if 1.0 not in scales:
        raise SystemExit("Include scale 1.0 as the control candidate.")

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    if world.num_hexes != 37:
        raise SystemExit(f"Expected 37 hexes, found {world.num_hexes}.")

    original_eval = project.evaluate_state
    baseline_eval = original_eval
    control_eval = build_evaluator(project, original_eval, 1.0)
    check_states = [world.initial_state()]
    check_states.extend(
        random_opening(project, world, seed, args.opening_plies) for seed in seeds
    )
    for state in check_states:
        for side in (project.SOLARIS, project.VESPER):
            reference = original_eval(world, state, side)
            reproduced = control_eval(world, state, side)
            if not math.isclose(float(reference), float(reproduced), rel_tol=0.0, abs_tol=1e-8):
                raise SystemExit(
                    "Scale=1.0 control does not reproduce the current evaluator. "
                    "Stop and synchronize this script with cinderfall_todo.py."
                )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    match_rows, move_rows = [], []
    total_games = len(scales) * len(seeds) * 2
    print(f"Project: {project_path}")
    print(f"Depth={args.depth}; seeds={len(seeds)}; scales={scales}; games={total_games}")
    print("Baseline territory scale=1.0; all agents use Alpha-Beta at equal depth.")

    for scale in scales:
        candidate_eval = build_evaluator(project, original_eval, scale)
        print(f"\n=== Candidate Territory scale: {scale:g} ===")
        for seed in seeds:
            opening = random_opening(project, world, seed, args.opening_plies)
            for baseline_side in (project.SOLARIS, project.VESPER):
                result = play_match(
                    project, world, opening, baseline_eval, candidate_eval,
                    scale, baseline_side, args.depth, seed, move_rows
                )
                match_rows.append(result)
                print(
                    f"seed={seed} baseline_side={baseline_side} "
                    f"winner={result['winner']:9s} "
                    f"baseline={result['baseline_score']:2d} "
                    f"candidate={result['candidate_score']:2d} "
                    f"ply={result['final_ply']}"
                )

    matches_path = output_dir / "territory_weight_matches.csv"
    moves_path = output_dir / "territory_weight_moves.csv"
    with matches_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(match_rows[0].keys()))
        writer.writeheader()
        writer.writerows(match_rows)
    with moves_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(move_rows[0].keys()))
        writer.writeheader()
        writer.writerows(move_rows)

    print("\n=== SUMMARY ===")
    print("scale | games | baseline W-D-L | mean(candidate-baseline score)")
    for scale in scales:
        rows = [r for r in match_rows if r["candidate_territory_scale"] == scale]
        baseline_wins = sum(r["winner"] == "baseline" for r in rows)
        draws = sum(r["winner"] == "draw" for r in rows)
        candidate_wins = sum(r["winner"] == "candidate" for r in rows)
        mean_diff = statistics.mean(r["candidate_minus_baseline"] for r in rows)
        print(
            f"{scale:5.2f} | {len(rows):5d} | "
            f"{baseline_wins:2d}-{draws:2d}-{candidate_wins:2d} | {mean_diff: .3f}"
        )
    print(f"\nSaved: {matches_path.resolve()}")
    print(f"Saved: {moves_path.resolve()}")
    print("Analyze paired seed results after swapping seats; local results do not guarantee hidden-test performance.")


if __name__ == "__main__":
    main()
