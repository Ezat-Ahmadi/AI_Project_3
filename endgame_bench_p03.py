"""Late-game controlled benchmark for Cinderfall Project 3.

Place next to cinderfall_todo.py and run:
    python endgame_bench_p03.py

Optional:
    python endgame_bench_p03.py --module cinderfall_todo.py --repeats 3

This script does not modify the project source. It creates reproducible legal
late-game snapshots from seeded random games, benchmarks all three search
algorithms at depths 1..5, checks legal root actions, and verifies that
Minimax and Alpha-Beta return equal root scores for each snapshot/depth.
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

SEEDS = (210, 308, 493)
TARGET_PLIES = (28, 31, 34, 35)
ALGORITHMS = ("Minimax", "Alpha-Beta", "Expectimax")


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}")
    spec = importlib.util.spec_from_file_location("cinderfall_late_benchmark", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_snapshots(project):
    world = project.CinderWorld()
    snapshots = []
    for seed in SEEDS:
        rng = random.Random(seed)
        state = world.initial_state()
        targets = set(TARGET_PLIES)
        captured = set()
        while not world.is_terminal(state):
            if state.ply in targets:
                snapshots.append((f"seed{seed}_ply{state.ply}", seed, state))
                captured.add(state.ply)
            actions = world.legal_actions(state)
            if not actions:
                break
            state = world.apply_action(state, rng.choice(actions))
        missing = sorted(targets - captured)
        if missing:
            raise SystemExit(
                f"Seed {seed} did not reach requested live snapshots: {missing}. "
                "Check whether the project game rules have changed."
            )
    return world, snapshots


def run_one(project, world, state, algorithm: str, depth: int):
    fn = {
        "Minimax": project.minimax_search,
        "Alpha-Beta": project.alpha_beta_search,
        "Expectimax": project.expectimax_search,
    }[algorithm]
    started = time.perf_counter()
    action, score, nodes = fn(world, state, depth, state.turn)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    legal_actions = world.legal_actions(state)
    if action not in legal_actions:
        raise AssertionError(
            f"Illegal action from {algorithm} at ply {state.ply}: {action!r}; "
            f"legal={legal_actions}"
        )
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(
            f"Invalid output from {algorithm}: score={score}, nodes={nodes}"
        )
    return action, float(score), int(nodes), elapsed_ms


def main():
    parser = argparse.ArgumentParser(description="Cinderfall late-game benchmark")
    parser.add_argument("--module", default="cinderfall_todo.py")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world, snapshots = make_snapshots(project)
    if world.num_hexes != 37:
        raise SystemExit(f"Expected 37 board hexes; found {world.num_hexes}")

    output_dir = Path(__file__).with_name("p03_late_game_results")
    output_dir.mkdir(exist_ok=True)
    rows = []

    print(f"Project: {project_path}")
    print(f"Late-game snapshots: {len(snapshots)} | repeats: {args.repeats}")

    for snapshot_id, seed, state in snapshots:
        relics_left = state.relic_mask.bit_count()
        print(
            f"\n--- {snapshot_id}: turn={state.turn}, relics_left={relics_left}, "
            f"score=({state.p0_score},{state.p1_score}) ---"
        )
        paired_scores = {}
        for depth in range(1, 6):
            for algorithm in ALGORITHMS:
                runs = [
                    run_one(project, world, state, algorithm, depth)
                    for _ in range(args.repeats)
                ]
                action, score, nodes, _ = runs[0]
                median_ms = statistics.median(run[3] for run in runs)
                rows.append({
                    "snapshot_id": snapshot_id,
                    "stage": "late_game",
                    "seed": seed,
                    "ply": state.ply,
                    "turn": state.turn,
                    "relics_remaining": relics_left,
                    "p0_score": state.p0_score,
                    "p1_score": state.p1_score,
                    "depth": depth,
                    "algorithm": algorithm,
                    "action": action,
                    "score": f"{score:.8f}",
                    "nodes": nodes,
                    "median_elapsed_ms": f"{median_ms:.4f}",
                    "repeats": args.repeats,
                })
                print(
                    f"depth={depth} {algorithm:10s} action={action:10s} "
                    f"score={score:12.5f} nodes={nodes:6d} median={median_ms:8.3f} ms"
                )
                if algorithm in ("Minimax", "Alpha-Beta"):
                    paired_scores[depth, algorithm] = score
        for depth in range(1, 6):
            mini = paired_scores[depth, "Minimax"]
            alpha_beta = paired_scores[depth, "Alpha-Beta"]
            if not math.isclose(mini, alpha_beta, rel_tol=0.0, abs_tol=1e-8):
                raise AssertionError(
                    f"Score mismatch at {snapshot_id}, depth {depth}: "
                    f"Minimax={mini}, Alpha-Beta={alpha_beta}"
                )
        print("[PASS] Minimax/Alpha-Beta scores match at all tested depths.")

    output = output_dir / "late_game_search_benchmark.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== SUMMARY ===")
    print(f"Snapshots tested: {len(snapshots)}")
    print(f"Search records: {len(rows)}")
    print("Legal root actions: PASS")
    print("Minimax/Alpha-Beta score equality: PASS")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
