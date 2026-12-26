#!/usr/bin/env python3
"""Cinderfall P03 finalist validation benchmark.

Place beside cinderfall_todo.py and run:
    python next_stage_bench_p03.py

Runs six candidate heuristic configurations against the untouched baseline,
using 12 reproducible seeds, two opening conditions (initial and random 6-ply),
and seat-swapped matches. It never edits the project source file.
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

SEEDS_DEFAULT = [1411, 1513, 1617, 1721, 1823, 1931, 2039, 2141,
                 2251, 2357, 2467, 2579]
DEPTH_DEFAULT = 3
OPENINGS_DEFAULT = [("initial", 0), ("random6", 6)]
def t_critical_95(n: int) -> float:
    # Two-sided 95% Student-t critical values for small seed samples.
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
             7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228,
             12: 2.201}
    return table.get(n, 1.96)

CANDIDATES = {
    "stability_1.5": dict(stability_scale=1.5),
    "shrine_0.5": dict(shrine_scale=0.5),
    "quake_0.75": dict(quake_scale=0.75),
    "core_combo": dict(stability_scale=1.5, shrine_scale=0.5, quake_scale=0.75),
    "mobility_territory_combo": dict(mobility_scale=0.75, territory_scale=0.50),
    "full_combo": dict(stability_scale=1.5, shrine_scale=0.5, quake_scale=0.75,
                        mobility_scale=0.75, territory_scale=0.50),
}


def load_project(path: Path):
    if not path.is_file():
        raise SystemExit(f"Project file not found: {path}\nPlace this script beside cinderfall_todo.py.")
    spec = importlib.util.spec_from_file_location("cinderfall_finalist_benchmark_project", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load project module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ("CinderWorld", "evaluate_state", "alpha_beta_search"):
        if not hasattr(module, name):
            raise SystemExit(f"Project is missing required symbol: {name}")
    return module


def build_evaluator(original_evaluate, **overrides):
    """Parameterized reproduction of the supplied non-terminal heuristic."""
    cfg = {
        "stability_scale": 1.0,
        "shrine_scale": 1.0,
        "vault_scale": 1.0,
        "quake_scale": 1.0,
        "mobility_scale": 1.0,
        "territory_scale": 1.0,
    }
    cfg.update(overrides)

    def evaluate_state(world, state, perspective):
        if world.is_terminal(state):
            return original_evaluate(world, state, perspective)
        opponent = 1 - perspective
        late_game = max(0.0, min(1.0, (state.ply - 20) / 16.0))

        def side_value(side):
            value = 8.0 * state.score_of(side)
            moves = len(world.movement_actions_for(state, side))
            mobility_term = 1.15 * moves
            if moves <= 1:
                mobility_term -= 8.0
            if moves == 0:
                mobility_term -= 10.0
            value += cfg["mobility_scale"] * mobility_term

            territory, relic_potential = world.reachable_summary(state, side)
            value += cfg["territory_scale"] * 0.12 * territory
            value += 2.8 * relic_potential

            position = state.pos_of(side)
            value += cfg["stability_scale"] * 0.65 * world.tile_stability(state, position)
            if world.is_shrine(position):
                value += cfg["shrine_scale"] * (0.35 + 2.0 * late_game)

            value += cfg["vault_scale"] * 1.35 * state.vaults_of(side)

            quake_targets = world.quake_targets(state, side)
            quake_ready = state.quake_cd_of(side) == 0 and bool(quake_targets)
            quake_value = 0.9 if quake_ready else 0.0
            cracked_targets = sum(
                1 for idx in quake_targets if world.tile_stability(state, idx) == 1
            )
            pressure_weight = 0.9 if quake_ready else 0.3
            quake_value += pressure_weight * min(cracked_targets, 4)
            value += cfg["quake_scale"] * quake_value
            return value

        return side_value(perspective) - side_value(opponent)

    return evaluate_state


def make_opening(world, seed: int, plies: int):
    state = world.initial_state()
    if plies == 0:
        return state
    rng = random.Random(seed)
    for _ in range(plies):
        if world.is_terminal(state):
            break
        legal = world.legal_actions(state)
        if not legal:
            break
        state = world.apply_action(state, rng.choice(legal))
    if world.is_terminal(state):
        raise RuntimeError(f"Seed {seed} generated a terminal opening at ply={state.ply}.")
    return state


def validate_parity(project, baseline, seeds):
    world = project.CinderWorld()
    control = build_evaluator(baseline)
    checks = 0
    for seed in seeds[:4]:
        for plies in (0, 6):
            state = make_opening(world, seed, plies)
            probes = [state]
            rng = random.Random(seed + 91000 + plies)
            cur = state
            for _ in range(4):
                if world.is_terminal(cur):
                    break
                legal = world.legal_actions(cur)
                if not legal:
                    break
                cur = world.apply_action(cur, rng.choice(legal))
                probes.append(cur)
            for probe in probes:
                for side in (project.SOLARIS, project.VESPER):
                    expected = float(baseline(world, probe, side))
                    actual = float(control(world, probe, side))
                    if not math.isclose(expected, actual, rel_tol=0.0, abs_tol=1e-10):
                        raise SystemExit(
                            f"Baseline parity failed: seed={seed}, ply={probe.ply}, side={side}, "
                            f"expected={expected}, actual={actual}"
                        )
                    checks += 1
    return checks


def take_search(project, world, state, evaluator, depth):
    previous = project.evaluate_state
    try:
        project.evaluate_state = evaluator
        started = time.perf_counter()
        action, score, nodes = project.alpha_beta_search(world, state, depth, state.turn)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
    finally:
        project.evaluate_state = previous
    legal = world.legal_actions(state)
    if action not in legal:
        raise AssertionError(f"Illegal action {action!r} at ply={state.ply}; legal={legal}")
    if not math.isfinite(float(score)) or int(nodes) <= 0:
        raise AssertionError(f"Invalid search return: {action}, {score}, {nodes}")
    return action, float(score), int(nodes), elapsed_ms


def play_match(project, world, opening, baseline_eval, candidate_eval,
               config_name, opening_name, baseline_side, depth, seed, move_rows):
    state = opening
    stats = {
        "baseline": {"nodes": [], "times": [], "moves": 0},
        "candidate": {"nodes": [], "times": [], "moves": 0},
    }
    while not world.is_terminal(state):
        agent = "baseline" if state.turn == baseline_side else "candidate"
        evaluator = baseline_eval if agent == "baseline" else candidate_eval
        action, score, nodes, elapsed = take_search(project, world, state, evaluator, depth)
        stats[agent]["nodes"].append(nodes)
        stats[agent]["times"].append(elapsed)
        stats[agent]["moves"] += 1
        move_rows.append({
            "candidate_config": config_name,
            "opening_condition": opening_name,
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
        "candidate_config": config_name,
        "opening_condition": opening_name,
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
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summaries(matches):
    by_opening = defaultdict(list)
    overall = defaultdict(list)
    by_seed_opening = defaultdict(list)
    by_seed_overall = defaultdict(list)
    for row in matches:
        cfg = row["candidate_config"]
        opening = row["opening_condition"]
        seed = int(row["seed"])
        by_opening[(cfg, opening)].append(row)
        overall[cfg].append(row)
        by_seed_opening[(cfg, opening, seed)].append(float(row["candidate_minus_baseline"]))
        by_seed_overall[(cfg, seed)].append(float(row["candidate_minus_baseline"]))

    def aggregate_rows(groups, include_opening):
        rows = []
        for key, group in sorted(groups.items()):
            cfg = key[0]
            opening = key[1] if include_opening else "both"
            diffs = [float(r["candidate_minus_baseline"]) for r in group]
            rows.append({
                "candidate_config": cfg,
                "opening_condition": opening,
                "games": len(group),
                "candidate_wins": sum(d > 0 for d in diffs),
                "baseline_wins": sum(d < 0 for d in diffs),
                "draws": sum(d == 0 for d in diffs),
                "candidate_win_rate": sum(d > 0 for d in diffs) / len(diffs),
                "mean_candidate_minus_baseline": statistics.fmean(diffs),
                "median_candidate_minus_baseline": statistics.median(diffs),
                "mean_final_ply": statistics.fmean(float(r["final_ply"]) for r in group),
                "mean_baseline_nodes": statistics.fmean(float(r["baseline_avg_nodes"]) for r in group),
                "mean_candidate_nodes": statistics.fmean(float(r["candidate_avg_nodes"]) for r in group),
                "mean_baseline_ms": statistics.fmean(float(r["baseline_avg_ms"]) for r in group),
                "mean_candidate_ms": statistics.fmean(float(r["candidate_avg_ms"]) for r in group),
            })
        return rows

    by_opening_rows = aggregate_rows(by_opening, True)
    overall_rows = aggregate_rows(overall, False)

    paired_rows = []
    # Pair the two seat-swapped games for each seed/opening.
    for (cfg, opening, seed), diffs in sorted(by_seed_opening.items()):
        if len(diffs) != 2:
            raise AssertionError(f"Expected 2 seat-swapped matches for {cfg}/{opening}/{seed}; got {len(diffs)}")
        paired_rows.append({
            "candidate_config": cfg,
            "opening_condition": opening,
            "seed": seed,
            "paired_mean_difference": statistics.fmean(diffs),
            "seat_swapped_difference_sum": sum(diffs),
        })

    # Inferential seed-level summaries use random6 only. The initial board is
    # identical for every seed, so its single seat-swapped pair is descriptive
    # and must not be repeated/count-weighted as independent observations.
    seed_overall_rows = []
    for row in paired_rows:
        if row["opening_condition"] == "random6":
            seed_overall_rows.append({
                "candidate_config": row["candidate_config"],
                "seed": row["seed"],
                "paired_mean_difference": row["paired_mean_difference"],
            })

    # The full run has 12 independent random6 seed-level pairs per candidate.
    ci_rows = []
    for cfg in CANDIDATES:
        seed_vals = [r["paired_mean_difference"] for r in seed_overall_rows
                     if r["candidate_config"] == cfg]
        mean = statistics.fmean(seed_vals)
        sd = statistics.stdev(seed_vals) if len(seed_vals) > 1 else 0.0
        margin = t_critical_95(len(seed_vals)) * sd / math.sqrt(len(seed_vals)) if len(seed_vals) > 1 else 0.0
        ci_rows.append({
            "candidate_config": cfg,
            "seed_pairs": len(seed_vals),
            "paired_mean_difference": mean,
            "paired_sd": sd,
            "ci95_low": mean - margin,
            "ci95_high": mean + margin,
            "positive_seed_pairs": sum(x > 0 for x in seed_vals),
            "negative_seed_pairs": sum(x < 0 for x in seed_vals),
            "zero_seed_pairs": sum(x == 0 for x in seed_vals),
        })
    return by_opening_rows, overall_rows, paired_rows, seed_overall_rows, ci_rows


def main():
    parser = argparse.ArgumentParser(description="Cinderfall P03 finalist heuristic benchmark")
    parser.add_argument("--module", default="cinderfall_todo.py")
    parser.add_argument("--depth", type=int, default=DEPTH_DEFAULT)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS_DEFAULT)))
    parser.add_argument("--output-dir", default="p03_finalist_results")
    parser.add_argument("--smoke", action="store_true", help="Run a small setup check, not the full benchmark")
    args = parser.parse_args()
    try:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    except ValueError as exc:
        raise SystemExit("--seeds must be comma-separated integers") from exc
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise SystemExit("Provide at least two unique seeds")
    if args.depth < 1:
        raise SystemExit("Depth must be at least 1")
    if args.smoke:
        seeds = seeds[:2]

    project_path = Path(args.module).resolve()
    project = load_project(project_path)
    project_bytes_before = project_path.read_bytes()
    world = project.CinderWorld()
    baseline_eval = project.evaluate_state
    parity_checks = validate_parity(project, baseline_eval, seeds)
    print(f"[PASS] Parameterized baseline matches original evaluator on {parity_checks} probes.")

    opening_specs = [("initial", 0, world.initial_state())]
    for seed in seeds:
        opening_specs.append(("random6", seed, make_opening(world, seed, 6)))

    candidates = CANDIDATES
    expected_matches = len(candidates) * len(opening_specs) * 2
    print(f"Starting {expected_matches} matches: {len(candidates)} candidates x "
          f"(1 initial board + {len(seeds)} random6 seeds) x 2 seat assignments; depth={args.depth}.")

    matches, moves = [], []
    for config_name, params in candidates.items():
        candidate_eval = build_evaluator(baseline_eval, **params)
        for opening_name, seed, opening in opening_specs:
            for baseline_side in (project.SOLARIS, project.VESPER):
                result = play_match(
                    project, world, opening, baseline_eval, candidate_eval,
                    config_name, opening_name, baseline_side, args.depth, seed, moves
                )
                matches.append(result)
                print(
                    f"[{config_name:28s}] opening={opening_name:7s} seed={seed} "
                    f"baseline_side={baseline_side} winner={result['winner']:9s} "
                    f"score={result['candidate_score']}-{result['baseline_score']}"
                )

    if len(matches) != expected_matches:
        raise AssertionError(f"Expected {expected_matches} matches, got {len(matches)}")
    if project_path.read_bytes() != project_bytes_before:
        raise AssertionError("Project source file changed during the benchmark.")

    by_opening, overall, paired, seed_effects, ci_rows = build_summaries(matches)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "matches.csv": matches,
        "moves.csv": moves,
        "summary_by_opening.csv": by_opening,
        "summary_overall.csv": overall,
        "paired_seed_effects.csv": paired,
        "overall_seed_effects.csv": seed_effects,
        "paired_ci95.csv": ci_rows,
    }
    for filename, rows in outputs.items():
        write_csv(out_dir / filename, rows)

    readme = (
        "Cinderfall P03 - Finalist Heuristic Benchmark\n"
        "============================================\n\n"
        f"Seeds: {', '.join(map(str, seeds))}\n"
        f"Depth: {args.depth}\n"
        "Opening conditions: one initial-board seat-swapped pair, plus fixed-seed random6 openings.\n"
        f"Candidate configs: {len(candidates)}\n"
        f"Matches: {len(matches)}\n"
        f"Move records: {len(moves)}\n\n"
        "Candidates compared against untouched baseline:\n"
        "- stability_1.5: stability scale 1.5\n"
        "- shrine_0.5: shrine scale 0.5\n"
        "- quake_0.75: quake scale 0.75\n"
        "- core_combo: stability 1.5 + shrine 0.5 + quake 0.75\n"
        "- mobility_territory_combo: mobility 0.75 + territory 0.50\n"
        "- full_combo: stability 1.5 + shrine 0.5 + quake 0.75 + mobility 0.75 + territory 0.50\n\n"
        "Vault and Relic Potential remain at baseline values.\n"
        "Each opening is played with baseline on both Solaris and Vesper seats.\n"
        "The initial board is run once (one pair); random6 is run for every seed.\n"
        "95% paired confidence intervals use only the 12 independent random6 seed pairs.\n"
        "Terminal evaluations delegate to the original project evaluator.\n"
        "The source project file is never edited.\n"
        "CI uses 12 seed-level pairs; interpret as exploratory evidence, not proof of universal superiority.\n"
    )
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")

    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(out_dir.iterdir()):
            if path.is_file():
                zf.write(path, arcname=f"{out_dir.name}/{path.name}")

    print("\n=== OVERALL SUMMARY ===")
    for row in ci_rows:
        print(f"{row['candidate_config']:28s} mean_diff={row['paired_mean_difference']:+.3f} "
              f"CI95=[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}] "
              f"seed_pairs={row['seed_pairs']}")
    print(f"\n[PASS] Matches={len(matches)} | Move records={len(moves)}")
    print(f"[PASS] Original source file unchanged: {project_path}")
    print(f"Results ZIP: {zip_path}")


if __name__ == "__main__":
    main()
