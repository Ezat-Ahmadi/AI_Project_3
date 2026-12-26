#!/usr/bin/env python3
"""Batched heuristic experiments for Cinderfall Project 3.

Place this file beside the student's completed cinderfall_todo.py and run:
    python heuristic_batch_p03.py

The project file is never edited. This single batch runs:
  A) Stability weight sweep
  B) Shrine weight sweep
  C) Vault-charge value sweep
  D) Quake readiness / cracked-tile pressure sweep
  E) A small joint probe for the previously explored Mobility=0.75,
     Territory=0.50 combination.

Each one-factor sweep compares a candidate evaluator against the untouched
baseline evaluator at the same Alpha-Beta depth, using the same opening seed
and swapping seats. Results are bundled into one ZIP to minimize uploads.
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
import zipfile
from collections import defaultdict
from pathlib import Path

DEFAULT_SEEDS = "1411,1513,1617,1721,1823,1931,2039,2141"
DEFAULT_SCALES = "0,0.5,0.75,1,1.25,1.5"
DEFAULT_DEPTH = 3
DEFAULT_OPENING_PLIES = 6


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}\nPlace this script beside your completed cinderfall_todo.py.")
    spec = importlib.util.spec_from_file_location("cinderfall_batch_experiment_project", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if getattr(module, "evaluate_state", None) is None:
        raise SystemExit("The loaded project has no evaluate_state function.")
    return module


def parse_csv_numbers(raw: str, cast, label: str):
    try:
        values = [cast(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise SystemExit(f"Invalid {label}: {raw}") from exc
    if not values:
        raise SystemExit(f"No values supplied for {label}.")
    return values


def build_evaluator(original_evaluate, *, stability_scale=1.0,
                    shrine_scale=1.0, vault_scale=1.0, quake_scale=1.0,
                    mobility_scale=1.0, territory_scale=1.0,
                    relic_weight=2.8):
    """Reproduce the supplied heuristic, parameterizing selected feature groups."""
    def evaluate_state(world, state, perspective):
        opponent = 1 - perspective
        if world.is_terminal(state):
            return original_evaluate(world, state, perspective)

        late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

        def side_value(side: int) -> float:
            value = 8.0 * state.score_of(side)

            moves = len(world.movement_actions_for(state, side))
            mobility_term = 1.15 * moves
            if moves <= 1:
                mobility_term -= 8.0
            if moves == 0:
                mobility_term -= 10.0
            value += mobility_scale * mobility_term

            territory, relic_potential = world.reachable_summary(state, side)
            value += territory_scale * 0.12 * territory
            value += relic_weight * relic_potential

            position = state.pos_of(side)
            value += stability_scale * 0.65 * world.tile_stability(state, position)
            if world.is_shrine(position):
                value += shrine_scale * (0.35 + 2.0 * late_game)

            value += vault_scale * 1.35 * state.vaults_of(side)

            quake_targets = world.quake_targets(state, side)
            quake_ready = state.quake_cd_of(side) == 0 and bool(quake_targets)
            quake_value = 0.9 if quake_ready else 0.0

            cracked_targets = sum(
                1 for idx in quake_targets
                if world.tile_stability(state, idx) == 1
            )
            pressure_weight = 0.9 if quake_ready else 0.3
            quake_value += pressure_weight * min(cracked_targets, 4)
            value += quake_scale * quake_value
            return value

        return side_value(perspective) - side_value(opponent)

    return evaluate_state


def random_opening(world, seed: int, opening_plies: int):
    rng = random.Random(seed)
    state = world.initial_state()
    for _ in range(opening_plies):
        if world.is_terminal(state):
            break
        legal = world.legal_actions(state)
        if not legal:
            break
        state = world.apply_action(state, rng.choice(legal))
    if world.is_terminal(state):
        raise RuntimeError(f"Seed {seed} produced a terminal opening at ply {state.ply}.")
    return state


def validate_evaluator_parity(project, baseline, seeds, opening_plies):
    """Ensure all-scale-one copy exactly matches the current evaluator."""
    world = project.CinderWorld()
    control = build_evaluator(baseline)
    checked = 0
    for seed in seeds[:min(4, len(seeds))]:
        state = random_opening(world, seed, opening_plies)
        probes = [state]
        rng = random.Random(seed + 70001)
        cur = state
        for _ in range(5):
            if world.is_terminal(cur):
                break
            acts = world.legal_actions(cur)
            if not acts:
                break
            cur = world.apply_action(cur, rng.choice(acts))
            probes.append(cur)
        for probe in probes:
            for side in (project.SOLARIS, project.VESPER):
                a = float(baseline(world, probe, side))
                b = float(control(world, probe, side))
                if not math.isclose(a, b, rel_tol=0.0, abs_tol=1e-10):
                    raise SystemExit(
                        "Evaluator parity check failed at "
                        f"seed={seed}, ply={probe.ply}, side={side}: {a} != {b}"
                    )
                checked += 1
    return checked


def search(project, world, state, evaluator, depth):
    previous = project.evaluate_state
    try:
        project.evaluate_state = evaluator
        started = time.perf_counter()
        action, score, nodes = project.alpha_beta_search(world, state, depth, state.turn)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
    finally:
        project.evaluate_state = previous

    if action not in world.legal_actions(state):
        raise AssertionError(f"Illegal action {action!r} at ply {state.ply}.")
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(f"Invalid search result: {action}, {score}, {nodes}.")
    return action, float(score), int(nodes), elapsed_ms


def play_match(project, world, opening, baseline_eval, candidate_eval,
               experiment, candidate_config, baseline_side, depth, seed,
               move_rows):
    state = opening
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
            "experiment": experiment,
            "candidate_config": candidate_config,
            "seed": seed,
            "baseline_side": baseline_side,
            "candidate_side": 1 - baseline_side,
            "ply_before_move": state.ply,
            "side_to_move": state.turn,
            "agent": agent,
            "depth": depth,
            "action": action,
            "root_score": score,
            "nodes": nodes,
            "elapsed_ms": elapsed,
        })
        state = world.apply_action(state, action)

    s0, s1, reason = world.final_scores(state)
    baseline_score = s0 if baseline_side == project.SOLARIS else s1
    candidate_score = s1 if baseline_side == project.SOLARIS else s0
    if candidate_score > baseline_score:
        winner = "candidate"
    elif candidate_score < baseline_score:
        winner = "baseline"
    else:
        winner = "draw"

    def avg(values):
        return statistics.fmean(values) if values else 0.0

    return {
        "experiment": experiment,
        "candidate_config": candidate_config,
        "seed": seed,
        "baseline_side": baseline_side,
        "candidate_side": 1 - baseline_side,
        "depth": depth,
        "opening_ply": opening.ply,
        "final_ply": state.ply,
        "solaris_score": s0,
        "vesper_score": s1,
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "candidate_minus_baseline": candidate_score - baseline_score,
        "winner": winner,
        "terminal_reason": reason,
        "baseline_moves": stats["baseline"]["moves"],
        "candidate_moves": stats["candidate"]["moves"],
        "baseline_avg_nodes": avg(stats["baseline"]["nodes"]),
        "candidate_avg_nodes": avg(stats["candidate"]["nodes"]),
        "baseline_avg_ms": avg(stats["baseline"]["times"]),
        "candidate_avg_ms": avg(stats["candidate"]["times"]),
    }


def write_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write to {path.name}.")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(matches):
    grouped = defaultdict(list)
    for row in matches:
        grouped[(row["experiment"], row["candidate_config"])].append(row)
    rows = []
    for (experiment, config), group in sorted(grouped.items()):
        diffs = [float(r["candidate_minus_baseline"]) for r in group]
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        draws = sum(d == 0 for d in diffs)
        rows.append({
            "experiment": experiment,
            "candidate_config": config,
            "games": len(group),
            "candidate_wins": wins,
            "baseline_wins": losses,
            "draws": draws,
            "candidate_win_rate": wins / len(group),
            "mean_candidate_minus_baseline": statistics.fmean(diffs),
            "median_candidate_minus_baseline": statistics.median(diffs),
            "mean_final_ply": statistics.fmean(float(r["final_ply"]) for r in group),
            "mean_baseline_nodes": statistics.fmean(float(r["baseline_avg_nodes"]) for r in group),
            "mean_candidate_nodes": statistics.fmean(float(r["candidate_avg_nodes"]) for r in group),
            "mean_baseline_ms": statistics.fmean(float(r["baseline_avg_ms"]) for r in group),
            "mean_candidate_ms": statistics.fmean(float(r["candidate_avg_ms"]) for r in group),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Batched Cinderfall heuristic weight experiments.")
    parser.add_argument("--module", default="cinderfall_todo.py", help="Path to completed project file")
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--scales", default=DEFAULT_SCALES)
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    parser.add_argument("--opening-plies", type=int, default=DEFAULT_OPENING_PLIES)
    parser.add_argument("--output-dir", default="p03_heuristic_batch_results")
    parser.add_argument("--smoke", action="store_true", help="Small quick run for checking setup")
    args = parser.parse_args()

    seeds = parse_csv_numbers(args.seeds, int, "seeds")
    scales = parse_csv_numbers(args.scales, float, "scales")
    if args.depth < 1 or args.opening_plies < 0:
        raise SystemExit("Depth must be >= 1 and opening plies must be >= 0.")
    if any(not math.isfinite(s) or s < 0 for s in scales):
        raise SystemExit("All scales must be finite and non-negative.")

    if args.smoke:
        seeds = seeds[:2]
        scales = [s for s in (0.0, 1.0, 1.5) if s in scales] or [0.0, 1.0]

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    world = project.CinderWorld()
    baseline_eval = project.evaluate_state

    checked = validate_evaluator_parity(project, baseline_eval, seeds, args.opening_plies)
    print(f"[PASS] Parameterized evaluator matches baseline on {checked} perspective/state probes.")

    openings = {seed: random_opening(world, seed, args.opening_plies) for seed in seeds}
    matches, moves = [], []

    sweeps = [
        ("stability", "stability_scale", "stability"),
        ("shrine", "shrine_scale", "shrine"),
        ("vault", "vault_scale", "vault"),
        ("quake", "quake_scale", "quake"),
    ]

    expected_matches = len(seeds) * 2 * len(scales) * len(sweeps)
    expected_matches += len(seeds) * 2  # joint mobility/territory probe
    print(f"Starting {expected_matches} matches (depth={args.depth}, seeds={len(seeds)}, scales={len(scales)}).")

    for experiment, scale_name, selected in sweeps:
        for scale in scales:
            config = f"{scale_name}={scale:g}"
            if selected == "stability":
                candidate_eval = build_evaluator(baseline_eval, stability_scale=scale)
            elif selected == "shrine":
                candidate_eval = build_evaluator(baseline_eval, shrine_scale=scale)
            elif selected == "vault":
                candidate_eval = build_evaluator(baseline_eval, vault_scale=scale)
            else:
                candidate_eval = build_evaluator(baseline_eval, quake_scale=scale)

            for seed in seeds:
                opening = openings[seed]
                for baseline_side in (project.SOLARIS, project.VESPER):
                    row = play_match(
                        project, world, opening, baseline_eval, candidate_eval,
                        experiment, config, baseline_side, args.depth, seed, moves
                    )
                    matches.append(row)
                    print(
                        f"[{experiment:18s}] {config:20s} seed={seed} "
                        f"baseline_side={baseline_side} result={row['winner']:9s} "
                        f"score={row['candidate_score']}-{row['baseline_score']}"
                    )

    # Exploratory interaction test: candidate receives the previously promising
    # individual settings for Mobility and Territory; all other terms stay at base.
    joint_eval = build_evaluator(
        baseline_eval, mobility_scale=0.75, territory_scale=0.50
    )
    joint_name = "mobility=0.75+territory=0.50"
    for seed in seeds:
        opening = openings[seed]
        for baseline_side in (project.SOLARIS, project.VESPER):
            row = play_match(
                project, world, opening, baseline_eval, joint_eval,
                "joint_probe", joint_name, baseline_side, args.depth, seed, moves
            )
            matches.append(row)
            print(
                f"[joint_probe        ] {joint_name:20s} seed={seed} "
                f"baseline_side={baseline_side} result={row['winner']:9s} "
                f"score={row['candidate_score']}-{row['baseline_score']}"
            )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    matches_path = out_dir / "batch_matches.csv"
    moves_path = out_dir / "batch_moves.csv"
    summary_path = out_dir / "batch_summary.csv"
    readme_path = out_dir / "README.txt"
    write_csv(matches_path, matches)
    write_csv(moves_path, moves)
    write_csv(summary_path, summarize(matches))

    readme_path.write_text(
        "Cinderfall P03 Batched Heuristic Experiments\n"
        "============================================\n\n"
        f"Project file: {project_path.name}\n"
        f"Seeds: {', '.join(map(str, seeds))}\n"
        f"Scales: {', '.join(map(str, scales))}\n"
        f"Alpha-Beta depth: {args.depth}\n"
        f"Random opening plies: {args.opening_plies}\n"
        f"Matches: {len(matches)}\n"
        f"Move records: {len(moves)}\n\n"
        "Experiments: stability, shrine, vault, quake, joint_probe.\n"
        "Each one-factor candidate is compared with the untouched baseline.\n"
        "Every seed is played with baseline on both Solaris and Vesper seats.\n"
        "Terminal utility is delegated to the project's original evaluate_state.\n"
        "The original project file is not modified.\n\n"
        "Important: These are exploratory finite-seed results, not proof of\n"
        "general superiority. Report paired seat-swapped differences and avoid\n"
        "choosing weights from raw win counts alone.\n",
        encoding="utf-8"
    )

    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in (matches_path, moves_path, summary_path, readme_path):
            zf.write(p, arcname=f"{out_dir.name}/{p.name}")

    print("\n=== SUMMARY ===")
    for row in summarize(matches):
        print(
            f"{row['experiment']:18s} {row['candidate_config']:28s} "
            f"games={row['games']:3d} wins/loss/draw="
            f"{row['candidate_wins']}/{row['baseline_wins']}/{row['draws']} "
            f"mean_diff={row['mean_candidate_minus_baseline']:+.3f}"
        )
    print(f"\n[PASS] Matches: {len(matches)} | Move records: {len(moves)}")
    print(f"Results folder: {out_dir}")
    print(f"Single upload file: {zip_path}")
    print("Done. The project source file was not modified.")


if __name__ == "__main__":
    main()
