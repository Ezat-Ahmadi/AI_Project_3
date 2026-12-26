#!/usr/bin/env python3
"""Controlled weight sweep for the Relic Potential term in Cinderfall P03.

Place beside cinderfall_todo.py and run:
    python tune_relic_potential_p03.py

The project file is never edited. The baseline uses the project's original
-evaluate_state; candidate agents use the same formula with only the Relic
Potential coefficient changed. Both agents use Alpha-Beta at the same depth.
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


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}")
    spec = importlib.util.spec_from_file_location("cinderfall_weight_tuning_project", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_evaluator(project, original_evaluate, relic_weight: float):
    """Copy the current heuristic exactly except for the relic-potential weight."""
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
            value += 0.12 * territory
            value += relic_weight * relic_potential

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
        raise RuntimeError(f"Seed {seed} produced a terminal opening at ply {state.ply}.")
    return state


def search(project, world, state, evaluator, depth):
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
               candidate_weight, baseline_side, depth, seed, move_rows):
    state = opening_state
    stats = {
        "baseline": {"nodes": [], "times": [], "moves": 0},
        "candidate": {"nodes": [], "times": [], "moves": 0},
    }

    while not world.is_terminal(state):
        agent = "baseline" if state.turn == baseline_side else "candidate"
        evaluator = baseline_eval if agent == "baseline" else candidate_eval
        action, score, nodes, elapsed = search(project, world, state, evaluator, depth)
        stats[agent]["nodes"].append(nodes)
        stats[agent]["times"].append(elapsed)
        stats[agent]["moves"] += 1
        move_rows.append({
            "candidate_relic_weight": candidate_weight,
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

    score0, score1, reason = world.final_scores(state)
    baseline_score = score0 if baseline_side == project.SOLARIS else score1
    candidate_score = score1 if baseline_side == project.SOLARIS else score0
    winner = "baseline" if baseline_score > candidate_score else (
        "candidate" if candidate_score > baseline_score else "draw"
    )

    def avg(key, metric):
        values = stats[key][metric]
        return statistics.mean(values) if values else 0.0

    return {
        "candidate_relic_weight": candidate_weight,
        "baseline_relic_weight": 2.8,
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
        "baseline_score_diff": baseline_score - candidate_score,
        "winner": winner,
        "terminal_reason": reason,
        "baseline_moves": stats["baseline"]["moves"],
        "candidate_moves": stats["candidate"]["moves"],
        "baseline_avg_nodes": round(avg("baseline", "nodes"), 2),
        "candidate_avg_nodes": round(avg("candidate", "nodes"), 2),
        "baseline_avg_ms": round(avg("baseline", "times"), 4),
        "candidate_avg_ms": round(avg("candidate", "times"), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Cinderfall Relic Potential weight sweep")
    parser.add_argument("--module", default="cinderfall_todo.py")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seeds", default="101,202,303,404,505,606,707,808,909,1001,1102,1203")
    parser.add_argument("--opening-plies", type=int, default=6)
    parser.add_argument("--weights", default="0,0.7,1.4,2.1,2.8,3.5")
    parser.add_argument("--output-dir", default="p03_relic_weight_results")
    args = parser.parse_args()

    if args.depth < 1 or args.opening_plies < 0:
        raise SystemExit("Depth must be >= 1 and opening plies must be >= 0.")
    try:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit("Seeds must be integers and weights must be numbers.") from exc
    if not seeds or not weights or any(w < 0 for w in weights):
        raise SystemExit("Provide at least one seed and non-negative candidate weights.")

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    if world.num_hexes != 37:
        raise SystemExit(f"Expected 37 hexes, found {world.num_hexes}.")

    original_eval = project.evaluate_state
    baseline_eval = original_eval
    control_eval = build_evaluator(project, original_eval, 2.8)
    states = [world.initial_state()] + [
        random_opening(project, world, seed, args.opening_plies) for seed in seeds
    ]
    for state in states:
        for side in (project.SOLARIS, project.VESPER):
            ref = original_eval(world, state, side)
            got = control_eval(world, state, side)
            if not math.isclose(float(ref), float(got), rel_tol=0.0, abs_tol=1e-8):
                raise SystemExit(
                    "Weight=2.8 control does not reproduce current evaluate_state. "
                    "Stop and synchronize the script with the project evaluator."
                )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    match_rows, move_rows = [], []
    total_games = len(weights) * len(seeds) * 2
    print(f"Project: {project_path}")
    print(f"Depth={args.depth}; seeds={len(seeds)}; weights={weights}; games={total_games}")
    print("Baseline weight=2.8; all agents use Alpha-Beta at equal depth.")

    for weight in weights:
        candidate_eval = build_evaluator(project, original_eval, weight)
        print(f"\n=== Candidate Relic Potential weight: {weight:g} ===")
        for seed in seeds:
            opening = random_opening(project, world, seed, args.opening_plies)
            for baseline_side in (project.SOLARIS, project.VESPER):
                result = play_match(
                    project, world, opening, baseline_eval, candidate_eval,
                    weight, baseline_side, args.depth, seed, move_rows
                )
                match_rows.append(result)
                print(
                    f"seed={seed} baseline_side={baseline_side} "
                    f"winner={result['winner']:9s} "
                    f"score={result['baseline_score']}-{result['candidate_score']} "
                    f"ply={result['final_ply']}"
                )

    matches_path = output_dir / "relic_weight_matches.csv"
    moves_path = output_dir / "relic_weight_moves.csv"
    with matches_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(match_rows[0].keys()))
        writer.writeheader(); writer.writerows(match_rows)
    with moves_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(move_rows[0].keys()))
        writer.writeheader(); writer.writerows(move_rows)

    print("\n=== SUMMARY ===")
    print("weight | games | baseline W-D-L | mean baseline score diff")
    for weight in weights:
        rows = [r for r in match_rows if r["candidate_relic_weight"] == weight]
        wins = sum(r["winner"] == "baseline" for r in rows)
        draws = sum(r["winner"] == "draw" for r in rows)
        losses = sum(r["winner"] == "candidate" for r in rows)
        mean_diff = statistics.mean(r["baseline_score_diff"] for r in rows)
        print(f"{weight:6.2f} | {len(rows):5d} | {wins:2d}-{draws:2d}-{losses:2d} | {mean_diff: .3f}")
    print(f"\nSaved: {matches_path.resolve()}")
    print(f"Saved: {moves_path.resolve()}")
    print("These are controlled local experiments, not proof of hidden-test performance.")


if __name__ == "__main__":
    main()
