#!/usr/bin/env python3
"""Controlled heuristic ablation experiment for Cinderfall Project 3.

Place this file beside cinderfall_todo.py and run:
    python ablation_bench_p03.py

Optional:
    python ablation_bench_p03.py --depth 3 --seeds 101,202,303 --opening-plies 6

The script does NOT edit cinderfall_todo.py. It temporarily replaces the
module-level evaluate_state function in memory while each AI makes a move.
All players use the same Alpha-Beta implementation and the same search depth;
only the evaluation feature group differs. Terminal scoring is always delegated
to the original evaluator, so terminal rewards remain unchanged.

This is an exploratory ablation study, not proof of global playing strength.
Use more seeds / repeated tournaments before making final claims.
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
from typing import Callable

ABLATIONS = {
    "no_material": "Material score difference",
    "no_mobility": "Mobility and trap-risk terms",
    "no_territory": "Reachable territory",
    "no_relic_potential": "Distance-weighted reachable relic value",
    "no_stability_shrine": "Underfoot stability and shrine control",
    "no_tactical_resources": "Vault, Quake readiness, and quake pressure",
}


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}")
    spec = importlib.util.spec_from_file_location("cinderfall_ablation_project", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_evaluator(project, original_evaluate: Callable, disabled_group: str | None):
    """Create an evaluation function identical to baseline except one group."""
    multipliers = {name: 1.0 for name in ABLATIONS}
    if disabled_group is not None:
        if disabled_group not in multipliers:
            raise ValueError(f"Unknown ablation: {disabled_group}")
        multipliers[disabled_group] = 0.0

    def evaluate_state(world, state, perspective):
        # Preserve the engine's exact terminal score convention.
        if world.is_terminal(state):
            return original_evaluate(world, state, perspective)

        opponent = 1 - perspective
        late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

        def side_value(side: int) -> float:
            value = 0.0

            value += multipliers["no_material"] * 8.0 * state.score_of(side)

            moves = len(world.movement_actions_for(state, side))
            value += multipliers["no_mobility"] * (
                1.15 * moves
                - (8.0 if moves <= 1 else 0.0)
                - (10.0 if moves == 0 else 0.0)
            )

            territory, relic_potential = world.reachable_summary(state, side)
            value += multipliers["no_territory"] * 0.12 * territory
            value += multipliers["no_relic_potential"] * 2.8 * relic_potential

            position = state.pos_of(side)
            value += multipliers["no_stability_shrine"] * (
                0.65 * world.tile_stability(state, position)
            )
            if world.is_shrine(position):
                value += multipliers["no_stability_shrine"] * (
                    0.35 + 2.0 * late_game
                )

            value += multipliers["no_tactical_resources"] * (
                1.35 * state.vaults_of(side)
            )
            quake_targets = world.quake_targets(state, side)
            quake_ready = state.quake_cd_of(side) == 0 and bool(quake_targets)
            if quake_ready:
                value += multipliers["no_tactical_resources"] * 0.9

            cracked_targets = sum(
                1
                for idx in quake_targets
                if world.tile_stability(state, idx) == 1
            )
            pressure_weight = 0.9 if quake_ready else 0.3
            value += multipliers["no_tactical_resources"] * (
                pressure_weight * min(cracked_targets, 4)
            )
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


def run_search_as(project, world, state, evaluator, depth):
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

    legal = world.legal_actions(state)
    if action not in legal:
        raise AssertionError(
            f"Illegal Alpha-Beta action at ply {state.ply}: {action!r}; "
            f"legal actions={legal}"
        )
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(
            f"Invalid search result: action={action}, score={score}, nodes={nodes}"
        )
    return action, float(score), int(nodes), elapsed_ms


def play_match(
    project,
    world,
    opening_state,
    baseline_eval,
    variant_eval,
    variant_name: str,
    baseline_side: int,
    depth: int,
):
    state = opening_state
    per_agent = {
        "baseline": {"moves": 0, "nodes": [], "times": []},
        "variant": {"moves": 0, "nodes": [], "times": []},
    }
    move_rows = []

    for _ in range(project.MAX_PLIES - state.ply + 1):
        if world.is_terminal(state):
            break

        agent_name = "baseline" if state.turn == baseline_side else "variant"
        evaluator = baseline_eval if agent_name == "baseline" else variant_eval
        action, score, nodes, elapsed_ms = run_search_as(
            project, world, state, evaluator, depth
        )

        per_agent[agent_name]["moves"] += 1
        per_agent[agent_name]["nodes"].append(nodes)
        per_agent[agent_name]["times"].append(elapsed_ms)

        move_rows.append({
            "variant": variant_name,
            "baseline_side": baseline_side,
            "ply_before_move": state.ply,
            "side_to_move": state.turn,
            "agent": agent_name,
            "algorithm": "Alpha-Beta",
            "depth": depth,
            "action": action,
            "root_score": f"{score:.8f}",
            "nodes": nodes,
            "elapsed_ms": f"{elapsed_ms:.4f}",
        })
        state = world.apply_action(state, action)

    if not world.is_terminal(state):
        raise AssertionError(
            f"Match did not reach a terminal state within MAX_PLIES "
            f"(variant={variant_name}, baseline_side={baseline_side})."
        )

    score0, score1, reason = world.final_scores(state)
    baseline_score = score0 if baseline_side == project.SOLARIS else score1
    variant_score = score1 if baseline_side == project.SOLARIS else score0
    if baseline_score > variant_score:
        winner = "baseline"
    elif variant_score > baseline_score:
        winner = "variant"
    else:
        winner = "draw"

    def average(values):
        return statistics.mean(values) if values else 0.0

    summary = {
        "variant": variant_name,
        "baseline_side": baseline_side,
        "variant_side": 1 - baseline_side,
        "depth": depth,
        "final_ply": state.ply,
        "solaris_score": score0,
        "vesper_score": score1,
        "baseline_score": baseline_score,
        "variant_score": variant_score,
        "baseline_score_diff": baseline_score - variant_score,
        "winner": winner,
        "terminal_reason": reason,
        "baseline_moves": per_agent["baseline"]["moves"],
        "variant_moves": per_agent["variant"]["moves"],
        "baseline_avg_nodes": f"{average(per_agent['baseline']['nodes']):.2f}",
        "variant_avg_nodes": f"{average(per_agent['variant']['nodes']):.2f}",
        "baseline_avg_ms": f"{average(per_agent['baseline']['times']):.4f}",
        "variant_avg_ms": f"{average(per_agent['variant']['times']):.4f}",
    }
    return summary, move_rows


def main():
    parser = argparse.ArgumentParser(description="Cinderfall heuristic ablation benchmark")
    parser.add_argument("--module", default="cinderfall_todo.py")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seeds", default="101,202,303")
    parser.add_argument("--opening-plies", type=int, default=6)
    args = parser.parse_args()

    if args.depth < 1:
        raise SystemExit("--depth must be >= 1")
    if args.opening_plies < 0:
        raise SystemExit("--opening-plies must be >= 0")
    try:
        seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    except ValueError as exc:
        raise SystemExit("--seeds must be comma-separated integers") from exc
    if not seeds:
        raise SystemExit("At least one seed is required.")

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    if world.num_hexes != 37:
        raise SystemExit(f"Expected 37 hexes, found {world.num_hexes}")

    original_evaluate = project.evaluate_state
    baseline_eval = build_evaluator(project, original_evaluate, None)

    # Guard against a mismatch between the parameterized baseline formula
    # and the currently submitted evaluate_state implementation.
    check_states = [world.initial_state()]
    for seed in seeds:
        check_states.append(random_opening(project, world, seed, args.opening_plies))
    for state in check_states:
        for perspective in (project.SOLARIS, project.VESPER):
            reference = original_evaluate(world, state, perspective)
            reproduced = baseline_eval(world, state, perspective)
            if not math.isclose(
                float(reference), float(reproduced), rel_tol=0.0, abs_tol=1e-8
            ):
                raise SystemExit(
                    "Ablation evaluator does not reproduce the current baseline "
                    f"evaluate_state: reference={reference}, reproduced={reproduced}. "
                    "Do not run the experiment until the evaluator is synchronized."
                )

    output_dir = Path(__file__).with_name("p03_ablation_results")
    output_dir.mkdir(exist_ok=True)
    match_rows = []
    move_rows = []

    print(f"Project: {project_path}")
    print(f"Depth: {args.depth} | seeds: {seeds} | random opening plies: {args.opening_plies}")
    print("All matches use Alpha-Beta at the same depth; only the evaluator changes.")

    for variant_name, description in ABLATIONS.items():
        variant_eval = build_evaluator(project, original_evaluate, variant_name)
        print(f"\n=== {variant_name}: {description} ===")
        for seed in seeds:
            opening_state = random_opening(
                project, world, seed, args.opening_plies
            )
            for baseline_side in (project.SOLARIS, project.VESPER):
                summary, moves = play_match(
                    project,
                    world,
                    opening_state,
                    baseline_eval,
                    variant_eval,
                    variant_name,
                    baseline_side,
                    args.depth,
                )
                summary["seed"] = seed
                summary["opening_ply"] = opening_state.ply
                match_rows.append(summary)
                for row in moves:
                    row["seed"] = seed
                    row["opening_ply"] = opening_state.ply
                    move_rows.append(row)

                print(
                    f"seed={seed} baseline_side={baseline_side} "
                    f"result={summary['winner']:8s} "
                    f"score={summary['baseline_score']}-{summary['variant_score']} "
                    f"plies={summary['final_ply']} "
                    f"reason={summary['terminal_reason']}"
                )

    matches_path = output_dir / "ablation_matches.csv"
    moves_path = output_dir / "ablation_moves.csv"
    with matches_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(match_rows[0].keys()))
        writer.writeheader()
        writer.writerows(match_rows)
    with moves_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(move_rows[0].keys()))
        writer.writeheader()
        writer.writerows(move_rows)

    print("\n=== ABLATION SUMMARY ===")
    print("Variant              Baseline W-D-L   Mean baseline score diff")
    for variant_name in ABLATIONS:
        rows = [r for r in match_rows if r["variant"] == variant_name]
        wins = sum(r["winner"] == "baseline" for r in rows)
        draws = sum(r["winner"] == "draw" for r in rows)
        losses = sum(r["winner"] == "variant" for r in rows)
        mean_diff = statistics.mean(float(r["baseline_score_diff"]) for r in rows)
        print(
            f"{variant_name:21s} {wins:2d}-{draws:2d}-{losses:2d} "
            f"{mean_diff:10.3f}"
        )

    print(f"\nMatches saved: {matches_path.resolve()}")
    print(f"Moves saved:   {moves_path.resolve()}")
    print("Reminder: this is an exploratory paired ablation test, not a hidden-test guarantee.")


if __name__ == "__main__":
    main()
