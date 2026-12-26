"""Independent experiment harness for Cinderfall AI Project 3.

Place beside cinderfall_todo.py, activate the project's virtual environment,
and run:
    python bench_p03.py

Optional:
    python bench_p03.py --module cinderfall_todo_completed.py
    python bench_p03.py --skip-tournament
    python bench_p03.py --skip-random

The script does not edit the project module. It writes CSV results into
p03_experiment_results/.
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
from typing import Any


def load_project(path: Path):
    if not path.exists():
        raise SystemExit(
            f"Project file not found: {path}\n"
            "Put bench_p03.py beside cinderfall_todo.py or pass --module."
        )
    spec = importlib.util.spec_from_file_location("cinderfall_project_under_test", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def search(project, world, state, algorithm: str, depth: int):
    side = state.turn
    fn = {
        "Minimax": project.minimax_search,
        "Alpha-Beta": project.alpha_beta_search,
        "Expectimax": project.expectimax_search,
    }[algorithm]
    started = time.perf_counter()
    action, score, nodes = fn(world, state, depth, side)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return action, float(score), int(nodes), elapsed_ms


def make_snapshots(project, world):
    """Create reproducible opening/midgame snapshots using legal engine moves."""
    snapshots: list[tuple[str, Any]] = []
    state = world.initial_state()
    snapshots.append(("opening_ply_0", state))
    targets = {6: "early_midgame_ply_6", 12: "midgame_ply_12", 18: "late_midgame_ply_18"}
    while not world.is_terminal(state) and state.ply < max(targets):
        actions = world.legal_actions(state)
        if not actions:
            break
        # Deterministic legal progression; no random behavior is introduced.
        action = actions[0]
        state = world.apply_action(state, action)
        if state.ply in targets:
            snapshots.append((targets[state.ply], state))
    return snapshots


def run_depth_bench(project, world, out_dir: Path):
    print("\n=== A) Search cost versus depth (initial state) ===")
    state = world.initial_state()
    rows = []
    for depth in range(1, 6):
        for algorithm in ("Minimax", "Alpha-Beta", "Expectimax"):
            action, score, nodes, elapsed = search(project, world, state, algorithm, depth)
            row = {
                "state": "initial",
                "depth": depth,
                "algorithm": algorithm,
                "action": action,
                "score": f"{score:.8f}",
                "nodes": nodes,
                "elapsed_ms": f"{elapsed:.4f}",
            }
            rows.append(row)
            print(
                f"depth={depth} | {algorithm:10s} | action={action:10s} "
                f"score={score:11.5f} | nodes={nodes:6d} | {elapsed:9.3f} ms"
            )
        mini = next(r for r in rows if r["depth"] == depth and r["algorithm"] == "Minimax")
        ab = next(r for r in rows if r["depth"] == depth and r["algorithm"] == "Alpha-Beta")
        if not math.isclose(float(mini["score"]), float(ab["score"]), rel_tol=0.0, abs_tol=1e-8):
            raise AssertionError(f"Minimax/Alpha-Beta root score mismatch at depth {depth}")
    write_csv(out_dir / "depth_benchmark.csv", rows)
    return rows


def run_ordering_bench(project, world, out_dir: Path):
    print("\n=== B) Move ordering impact on Alpha-Beta ===")
    rows = []
    original_ordered_actions = project.ordered_actions
    snapshots = make_snapshots(project, world)
    try:
        for label, state in snapshots:
            depth = 4
            ordered_runs = [search(project, world, state, "Alpha-Beta", depth) for _ in range(3)]
            ordered_nodes = ordered_runs[0][2]
            ordered_ms = statistics.median(run[3] for run in ordered_runs)

            project.ordered_actions = lambda w, s, p: w.legal_actions(s)
            try:
                natural_runs = [search(project, world, state, "Alpha-Beta", depth) for _ in range(3)]
            finally:
                project.ordered_actions = original_ordered_actions

            natural_nodes = natural_runs[0][2]
            natural_ms = statistics.median(run[3] for run in natural_runs)
            node_reduction = (
                (natural_nodes - ordered_nodes) / natural_nodes * 100.0
                if natural_nodes else 0.0
            )
            time_change = (
                (ordered_ms - natural_ms) / natural_ms * 100.0
                if natural_ms > 0 else 0.0
            )
            row = {
                "snapshot": label,
                "ply": state.ply,
                "depth": depth,
                "ordered_nodes": ordered_nodes,
                "natural_nodes": natural_nodes,
                "node_reduction_percent": f"{node_reduction:.3f}",
                "ordered_median_ms": f"{ordered_ms:.4f}",
                "natural_median_ms": f"{natural_ms:.4f}",
                "ordered_time_change_percent": f"{time_change:.3f}",
            }
            rows.append(row)
            print(
                f"{label:25s} | ordered={ordered_nodes:6d} nodes, "
                f"natural={natural_nodes:6d} | node reduction={node_reduction:7.2f}% | "
                f"time change={time_change:8.2f}%"
            )
    finally:
        project.ordered_actions = original_ordered_actions
    write_csv(out_dir / "move_ordering.csv", rows)
    return rows


def run_match(project, alg_p0: str, alg_p1: str | None, random_side: int | None, seed: int):
    world = project.CinderWorld()
    state = world.initial_state()
    rng = random.Random(seed)
    move_rows: list[dict[str, Any]] = []
    per_algorithm: dict[str, list[tuple[int, float]]] = {}

    while not world.is_terminal(state):
        side = state.turn
        algorithm = (alg_p0 if side == 0 else alg_p1) if random_side != side else "Random"
        if algorithm == "Random":
            actions = world.legal_actions(state)
            if not actions:
                break
            action = rng.choice(actions)
            score, nodes, elapsed = float("nan"), 0, 0.0
        else:
            depth = project.BASE_DEPTHS[algorithm]
            action, score, nodes, elapsed = search(project, world, state, algorithm, depth)
            per_algorithm.setdefault(algorithm, []).append((nodes, elapsed))
        if action not in world.legal_actions(state):
            raise AssertionError(f"Illegal action during match at ply {state.ply}: {action}")
        move_rows.append({
            "ply": state.ply + 1,
            "player": "Solaris" if side == 0 else "Vesper",
            "algorithm": algorithm,
            "action": action,
            "depth": project.BASE_DEPTHS.get(algorithm, ""),
            "score": "" if math.isnan(score) else f"{score:.8f}",
            "nodes": nodes,
            "elapsed_ms": f"{elapsed:.4f}",
        })
        state = world.apply_action(state, action)

    score0, score1, reason = world.final_scores(state)
    winner = "Draw" if score0 == score1 else ("Solaris" if score0 > score1 else "Vesper")
    return {
        "score_solaris": score0,
        "score_vesper": score1,
        "winner": winner,
        "plies": state.ply,
        "reason": reason,
        "algorithm_p0": alg_p0,
        "algorithm_p1": "Random" if random_side == 1 else (alg_p1 or ""),
        "random_side": "Solaris" if random_side == 0 else ("Vesper" if random_side == 1 else ""),
        "avg_nodes_solaris_ai": f"{statistics.mean(n for n, _ in per_algorithm.get(alg_p0, [])):.2f}" if per_algorithm.get(alg_p0) else "",
        "avg_ms_solaris_ai": f"{statistics.mean(t for _, t in per_algorithm.get(alg_p0, [])):.4f}" if per_algorithm.get(alg_p0) else "",
        "avg_nodes_vesper_ai": f"{statistics.mean(n for n, _ in per_algorithm.get(alg_p1 or '', [])):.2f}" if alg_p1 and per_algorithm.get(alg_p1) else "",
        "avg_ms_vesper_ai": f"{statistics.mean(t for _, t in per_algorithm.get(alg_p1 or '', [])):.4f}" if alg_p1 and per_algorithm.get(alg_p1) else "",
    }, move_rows


def run_tournament(project, out_dir: Path, include_random: bool):
    print("\n=== C) AI-vs-AI round robin (both seat assignments) ===")
    algorithms = ("Minimax", "Alpha-Beta", "Expectimax")
    pairs = (("Minimax", "Alpha-Beta"), ("Minimax", "Expectimax"), ("Alpha-Beta", "Expectimax"))
    match_rows: list[dict[str, Any]] = []
    move_rows: list[dict[str, Any]] = []
    for pair_index, (a, b) in enumerate(pairs):
        for seat_index, (p0, p1) in enumerate(((a, b), (b, a))):
            result, moves = run_match(project, p0, p1, None, 1000 + pair_index * 10 + seat_index)
            result["match_type"] = "AI_vs_AI"
            result["match_id"] = f"AI_{p0.replace('-', '')}_vs_{p1.replace('-', '')}"
            match_rows.append(result)
            move_rows.extend({**m, "match_id": result["match_id"], "match_type": "AI_vs_AI"} for m in moves)
            print(
                f"{p0:10s} (Solaris) vs {p1:10s} (Vesper) | "
                f"{result['score_solaris']}-{result['score_vesper']} | "
                f"{result['winner']} | plies={result['plies']} | {result['reason']}"
            )

    if include_random:
        print("\n=== D) Each AI algorithm versus uniform-random opponent (both seats) ===")
        random_index = 0
        for algorithm in algorithms:
            for ai_side in (0, 1):
                random_index += 1
                # random_side identifies the seat played by the random agent.
                random_side = 1 - ai_side
                if ai_side == 0:
                    result, moves = run_match(project, algorithm, None, random_side, 2000 + random_index)
                else:
                    result, moves = run_match(project, "Random", algorithm, random_side, 2000 + random_index)
                    # Normalize the player-0 algorithm field for clear CSV reporting.
                    result["algorithm_p0"] = "Random"
                    result["algorithm_p1"] = algorithm
                result["match_type"] = "AI_vs_Random"
                result["match_id"] = f"{algorithm.replace('-', '')}_vs_Random_{'P1' if ai_side == 0 else 'P2'}"
                match_rows.append(result)
                move_rows.extend({**m, "match_id": result["match_id"], "match_type": "AI_vs_Random"} for m in moves)
                print(
                    f"{algorithm:10s} as {'Solaris' if ai_side == 0 else 'Vesper':7s} vs Random | "
                    f"{result['score_solaris']}-{result['score_vesper']} | "
                    f"{result['winner']} | plies={result['plies']} | {result['reason']}"
                )

    write_csv(out_dir / "matches.csv", match_rows)
    write_csv(out_dir / "match_moves.csv", move_rows)
    return match_rows


def main():
    parser = argparse.ArgumentParser(description="Cinderfall P03 benchmark and tournament runner")
    parser.add_argument("--module", default="cinderfall_todo.py", help="Project Python file (default: cinderfall_todo.py)")
    parser.add_argument("--skip-tournament", action="store_true", help="Run depth and move-ordering benchmarks only")
    parser.add_argument("--skip-random", action="store_true", help="Skip AI-versus-random games")
    args = parser.parse_args()

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    if world.num_hexes != 37:
        raise SystemExit(f"Unexpected board size: {world.num_hexes}")
    if any(getattr(project, name).__doc__ is None for name in (
        "evaluate_state", "ordered_actions", "minimax_search", "alpha_beta_search", "expectimax_search"
    )):
        print("Warning: one or more assignment functions have no docstring.")

    out_dir = Path(__file__).with_name("p03_experiment_results")
    out_dir.mkdir(exist_ok=True)
    print(f"Project module: {project_path}")
    print(f"Results folder: {out_dir.resolve()}")

    depth_rows = run_depth_bench(project, world, out_dir)
    ordering_rows = run_ordering_bench(project, world, out_dir)
    match_rows = [] if args.skip_tournament else run_tournament(project, out_dir, not args.skip_random)

    print("\n=== SUMMARY ===")
    print(f"Depth benchmark rows: {len(depth_rows)}")
    print(f"Move-ordering comparison rows: {len(ordering_rows)}")
    print(f"Tournament matches: {len(match_rows)}")
    print("CSV files saved in:", out_dir.resolve())
    print("Use the generated CSV data in the report; do not invent or round results beyond the recorded precision.")


if __name__ == "__main__":
    main()
