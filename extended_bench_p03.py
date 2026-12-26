"""Controlled multi-state benchmark for Cinderfall Project 3.

Place this file beside the student's completed cinderfall_todo.py and run:
    python extended_bench_p03.py

Optional:
    python extended_bench_p03.py --module cinderfall_todo.py --repeats 3

This script does NOT edit the project source. It creates legal, reproducible
snapshots using seeded random legal moves, tests all three algorithms at the
same depths on the same states, and checks Minimax/Alpha-Beta score equality.
Results are written to p03_extended_results/controlled_search_benchmark.csv.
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
    spec = importlib.util.spec_from_file_location("cinderfall_project_extended", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_snapshots(project, seeds: list[int], target_plies: list[int]):
    """Return reproducible reachable states at selected plies."""
    snapshots = []
    world = project.CinderWorld()
    for seed in seeds:
        rng = random.Random(seed)
        state = world.initial_state()
        targets = set(target_plies)
        if 0 in targets and seed == seeds[0]:
            snapshots.append((f"seed{seed}_ply0", "opening", seed, state))
        while not world.is_terminal(state) and state.ply < max(targets):
            actions = world.legal_actions(state)
            if not actions:
                break
            action = rng.choice(actions)
            state = world.apply_action(state, action)
            if state.ply in targets and state.ply != 0:
                stage = (
                    "early_game" if state.ply <= 7 else
                    "mid_game" if state.ply <= 14 else "late_midgame"
                )
                snapshots.append((f"seed{seed}_ply{state.ply}", stage, seed, state))
        reached = {item[3].ply for item in snapshots if item[2] == seed}
        missing = sorted(targets - reached)
        if missing:
            print(f"[WARN] seed {seed}: could not reach target plies {missing} before terminal.")
    return snapshots


def run_one(project, world, state, algorithm: str, depth: int):
    fn = {
        "Minimax": project.minimax_search,
        "Alpha-Beta": project.alpha_beta_search,
        "Expectimax": project.expectimax_search,
    }[algorithm]
    started = time.perf_counter()
    action, score, nodes = fn(world, state, depth, state.turn)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    legal = world.legal_actions(state)
    if action not in legal:
        raise AssertionError(
            f"{algorithm} returned illegal action {action!r} at ply {state.ply}; legal={legal}"
        )
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(f"Invalid output from {algorithm}: score={score}, nodes={nodes}")
    return action, float(score), int(nodes), elapsed_ms


def main():
    parser = argparse.ArgumentParser(description="Controlled Cinderfall search benchmark")
    parser.add_argument("--module", default="cinderfall_todo.py", help="Completed project module")
    parser.add_argument("--repeats", type=int, default=3, help="Timing repeats per configuration (default: 3)")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    if world.num_hexes != 37:
        raise SystemExit(f"Expected 37 hexes; got {world.num_hexes}")

    # Include both player-to-move perspectives while sampling opening, middle,
    # and later reachable states. Fixed seeds make the experiment reproducible.
    snapshots = make_snapshots(project, seeds=[31415, 27182], target_plies=[0, 7, 14, 21])
    if len(snapshots) < 4:
        raise SystemExit("Too few snapshots were generated; inspect game termination and seeds.")

    out_dir = Path(__file__).with_name("p03_extended_results")
    out_dir.mkdir(exist_ok=True)
    rows = []
    print(f"Project: {project_path}")
    print(f"Snapshots: {len(snapshots)} | repeats: {args.repeats}")

    for snapshot_id, stage, seed, state in snapshots:
        print(f"\n--- {snapshot_id} ({stage}), turn={state.turn}, ply={state.ply} ---")
        paired_scores = {}
        for depth in range(1, 6):
            for algorithm in ("Minimax", "Alpha-Beta", "Expectimax"):
                runs = [run_one(project, world, state, algorithm, depth) for _ in range(args.repeats)]
                action, score, nodes, _ = runs[0]
                median_ms = statistics.median(run[3] for run in runs)
                rows.append({
                    "snapshot_id": snapshot_id,
                    "stage": stage,
                    "seed": seed,
                    "ply": state.ply,
                    "turn": state.turn,
                    "depth": depth,
                    "algorithm": algorithm,
                    "action": action,
                    "score": f"{score:.8f}",
                    "nodes": nodes,
                    "median_elapsed_ms": f"{median_ms:.4f}",
                    "repeats": args.repeats,
                })
                print(f"depth={depth} {algorithm:10s} action={action:10s} score={score:12.5f} nodes={nodes:6d} median={median_ms:8.3f} ms")
                if algorithm in ("Minimax", "Alpha-Beta"):
                    paired_scores[depth, algorithm] = score
        for depth in range(1, 6):
            mini = paired_scores[depth, "Minimax"]
            ab = paired_scores[depth, "Alpha-Beta"]
            if not math.isclose(mini, ab, rel_tol=0.0, abs_tol=1e-8):
                raise AssertionError(
                    f"Minimax/Alpha-Beta score mismatch at {snapshot_id}, depth {depth}: {mini} vs {ab}"
                )
            print(f"[PASS] Minimax and Alpha-Beta scores match at depth {depth}.")

    output = out_dir / "controlled_search_benchmark.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\n=== SUMMARY ===")
    print(f"Snapshots tested: {len(snapshots)}")
    print(f"Search records: {len(rows)}")
    print("Minimax/Alpha-Beta score equality: PASS for every shared state and depth.")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
