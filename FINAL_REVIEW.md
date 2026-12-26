# Project 3 – Final Code Review and Heuristic Decision

## Scope and repository integrity

- Repository: `Ezat-Ahmadi/AI_Project_3`
- Reviewed source: `cinderfall_todo.py`
- Reviewed blob: `5c9fc4d9879d84fbca50b1e991d6fda7d8d240ee`
- The local reviewed copy's Git blob SHA matched the repository blob.
- A structural comparison against the supplied starter file found changes only in the five permitted student functions: `evaluate_state`, `ordered_actions`, `minimax_search`, `alpha_beta_search`, and `expectimax_search`. Text outside those functions was identical apart from a blank-line difference.
- No engine, GUI, signature, or `BASE_DEPTHS` changes are required.

## Code validation

- Existing validation script: 48 passed, 0 failed.
- Additional randomized search cross-check: 360 Minimax vs Alpha-Beta comparisons across generated states and depths 1–3; 0 score mismatches and 0 illegal root actions.
- The complete GUI was also manually verified by the project owner.
- Alpha-Beta and Minimax returned equal root scores in the tested positions. Alpha-Beta's move ordering reduced evaluated nodes substantially in the earlier benchmarks.

## Heuristic selection evidence

The 12-seed holdout comparison tested six candidate configurations. Every candidate's paired 95% confidence interval included zero, so none established a reliable improvement over the baseline.

The most promising candidate, Mobility scale 0.75 + Territory scale 0.50, was then tested on 60 additional, non-overlapping random six-ply opening seeds, with both player seats swapped (120 matches total), at Alpha-Beta depth 3.

Confirmatory result:

- Mean paired candidate-minus-baseline final-score difference: +0.0417
- 95% paired t interval: [-0.5657, +0.6490]
- Positive / negative / zero paired seed effects: 17 / 18 / 25

The interval includes zero and the sign of the paired effects is nearly balanced. The candidate therefore does not demonstrate a reproducible advantage.

## Final recommended weights

Retain the baseline implementation already in `cinderfall_todo.py`:

| Feature | Final value |
|---|---:|
| Material score | 8.0 |
| Mobility | 1.15 |
| Mobility penalty when moves <= 1 | -8.0 |
| Additional penalty when moves == 0 | -10.0 |
| Territory | 0.12 |
| Relic Potential | 2.8 |
| Stability | 0.65 |
| Shrine value | 0.35 + 2.0 * late_game |
| Vault charge | 1.35 |
| Quake readiness | 0.9 |
| Cracked-target pressure | 0.9 if Quake ready, otherwise 0.3, capped at 4 targets |

No heuristic weight changes are recommended from the available evidence. This is a conservative evidence-based decision, not a claim that the current heuristic is globally optimal.

## Tooling note

This review used the connected GitHub repository tools and local Python execution. A separate Codex execution tool was not available in this chat, so this document does not claim that Codex ran the tests.

## Handoff

The source file remains unchanged from the reviewed implementation. For the course submission, package the required source and the separately prepared project report using the exact naming convention stated in the assignment. Do not include local benchmark scripts or cache files unless the course staff explicitly asks for them.
