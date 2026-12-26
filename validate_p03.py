"""Local validation for the Cinderfall AI P03 implementation.

Place this file beside cinderfall_todo.py, activate the project's .venv,
and run: python validate_p03.py
This is a test helper only; do not include it in the submission ZIP unless requested.
"""
from __future__ import annotations

import importlib.util
import math
import statistics
import sys
import time
from pathlib import Path


PROJECT_FILE = Path(__file__).with_name("cinderfall_todo.py")
if not PROJECT_FILE.exists():
    raise SystemExit(
        f"Cannot find {PROJECT_FILE.name}. Put validate_p03.py beside cinderfall_todo.py."
    )

spec = importlib.util.spec_from_file_location("cinderfall_project", PROJECT_FILE)
if spec is None or spec.loader is None:
    raise SystemExit("Could not load cinderfall_todo.py")
project = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = project
spec.loader.exec_module(project)

world = project.CinderWorld()
state0 = world.initial_state()
passed: list[str] = []
failed: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        passed.append(label)
        print(f"[PASS] {label}")
    else:
        failed.append(label)
        print(f"[FAIL] {label}" + (f" -- {detail}" if detail else ""))


print("\n=== 1. Initial-state and evaluation checks ===")
check("Board contains 37 hexes", world.num_hexes == 37, str(world.num_hexes))
initial_actions = world.legal_actions(state0)
initial_steps = [a for a in initial_actions if a.startswith("STEP_")]
check("Initial player has 3 legal STEP moves", len(initial_steps) == 3, str(initial_actions))
check("Initial QUAKE is legal", "QUAKE" in initial_actions, str(initial_actions))
score_p0 = project.evaluate_state(world, state0, project.SOLARIS)
score_p1 = project.evaluate_state(world, state0, project.VESPER)
check("Initial evaluation is zero for Solaris", abs(score_p0) < 1e-9, str(score_p0))
check("Initial evaluation is zero for Vesper", abs(score_p1) < 1e-9, str(score_p1))
check("Evaluation is antisymmetric by perspective", abs(score_p0 + score_p1) < 1e-9)
ordered = project.ordered_actions(world, state0, project.SOLARIS)
check("Move ordering preserves all legal actions", len(ordered) == len(initial_actions) and set(ordered) == set(initial_actions), str(ordered))

print("\n=== 2. Search algorithm comparison from initial state ===")
for depth in range(1, 5):
    mini_action, mini_score, mini_nodes = project.minimax_search(
        world, state0, depth, project.SOLARIS
    )
    ab_action, ab_score, ab_nodes = project.alpha_beta_search(
        world, state0, depth, project.SOLARIS
    )
    exp_action, exp_score, exp_nodes = project.expectimax_search(
        world, state0, depth, project.SOLARIS
    )
    legal = world.legal_actions(state0)
    check(f"Depth {depth}: Minimax and Alpha-Beta scores match", math.isclose(mini_score, ab_score, rel_tol=0.0, abs_tol=1e-9), f"{mini_score} vs {ab_score}")
    check(f"Depth {depth}: all algorithms return legal actions", mini_action in legal and ab_action in legal and exp_action in legal, f"{mini_action}, {ab_action}, {exp_action}")
    check(f"Depth {depth}: node counters are positive", mini_nodes > 0 and ab_nodes > 0 and exp_nodes > 0, f"{mini_nodes}, {ab_nodes}, {exp_nodes}")
    print(
        f"  depth={depth}: Minimax={mini_action}, nodes={mini_nodes}; "
        f"Alpha-Beta={ab_action}, nodes={ab_nodes}; "
        f"Expectimax={exp_action}, nodes={exp_nodes}; "
        f"root scores Minimax/AB={mini_score:.4f}/{ab_score:.4f}"
    )

print("\n=== 3. Mid-game states from both players' perspectives ===")
state = state0
snapshots = []
for ply in range(8):
    actions = world.legal_actions(state)
    if not actions or world.is_terminal(state):
        break
    # Deterministic sequence: exercises distinct legal actions without randomness.
    chosen = actions[(ply * 2 + 1) % len(actions)]
    state = world.apply_action(state, chosen)
    if not world.is_terminal(state):
        snapshots.append(state)

for index, snapshot in enumerate(snapshots, start=1):
    perspective = snapshot.turn
    depth = 2
    ma, ms, mn = project.minimax_search(world, snapshot, depth, perspective)
    aa, ass, an = project.alpha_beta_search(world, snapshot, depth, perspective)
    ea, es, en = project.expectimax_search(world, snapshot, depth, perspective)
    legal = world.legal_actions(snapshot)
    check(f"Snapshot {index}: Alpha-Beta score matches Minimax", math.isclose(ms, ass, rel_tol=0.0, abs_tol=1e-9), f"ply={snapshot.ply}, {ms} vs {ass}")
    check(f"Snapshot {index}: all selected actions are legal", ma in legal and aa in legal and ea in legal, f"{ma}, {aa}, {ea}")
    check(f"Snapshot {index}: all evaluations are finite", all(math.isfinite(x) for x in (ms, ass, es)), f"{ms}, {ass}, {es}")
    print(f"  ply={snapshot.ply}, turn={perspective}: Mini={ma}, AB={aa}, Exp={ea}")

print("\n=== 4. Terminal-state return convention ===")
terminal = state
while not world.is_terminal(terminal):
    actions = world.legal_actions(terminal)
    if not actions:
        break
    terminal = world.apply_action(terminal, actions[0])
check("A terminal state was reached", world.is_terminal(terminal), f"ply={terminal.ply}")
for search_fn in (project.minimax_search, project.alpha_beta_search, project.expectimax_search):
    action, value, nodes = search_fn(world, terminal, 2, terminal.turn)
    check(f"{search_fn.__name__}: terminal root returns empty action and one node", action == "" and nodes == 1 and math.isfinite(value), f"action={action!r}, nodes={nodes}, value={value}")

print("\n=== 5. Complete AI-vs-AI smoke match (default depths) ===")
match_state = world.initial_state()
match_stats: dict[int, list[tuple[int, float]]] = {0: [], 1: []}
match_start = time.perf_counter()
while not world.is_terminal(match_state):
    side = match_state.turn
    algorithm = "Alpha-Beta" if side == project.SOLARIS else "Expectimax"
    depth = project.BASE_DEPTHS[algorithm]
    started = time.perf_counter()
    if algorithm == "Alpha-Beta":
        action, value, nodes = project.alpha_beta_search(world, match_state, depth, side)
    else:
        action, value, nodes = project.expectimax_search(world, match_state, depth, side)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    legal = world.legal_actions(match_state)
    if action not in legal:
        check("AI-vs-AI match only selects legal moves", False, f"ply={match_state.ply}, action={action}")
        break
    match_stats[side].append((nodes, elapsed_ms))
    match_state = world.apply_action(match_state, action)
    print(f"  ply {match_state.ply:02d}: {algorithm:<10} {action:<9} nodes={nodes:4d}, time={elapsed_ms:7.2f} ms")
else:
    pass

if world.is_terminal(match_state):
    final0, final1, reason = world.final_scores(match_state)
    check("AI-vs-AI match reached a valid terminal state", True)
    print(f"  Result: Solaris={final0}, Vesper={final1}, plies={match_state.ply}, reason={reason}")
    for side, label in ((0, "Solaris / Alpha-Beta"), (1, "Vesper / Expectimax")):
        entries = match_stats[side]
        if entries:
            avg_nodes = statistics.mean(row[0] for row in entries)
            avg_ms = statistics.mean(row[1] for row in entries)
            print(f"  {label}: moves={len(entries)}, average nodes={avg_nodes:.1f}, average time={avg_ms:.2f} ms")
else:
    check("AI-vs-AI match reached a valid terminal state", False)
print(f"  Match runtime: {time.perf_counter() - match_start:.2f} s")

print("\n=== SUMMARY ===")
print(f"Passed: {len(passed)} | Failed: {len(failed)}")
if failed:
    print("Failed checks:")
    for item in failed:
        print(" -", item)
    raise SystemExit(1)
print("All validation checks passed. This is a local smoke-test result, not a guarantee against hidden tests.")
