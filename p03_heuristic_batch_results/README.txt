Cinderfall P03 Batched Heuristic Experiments
============================================

Project file: cinderfall_todo.py
Seeds: 1411, 1513, 1617, 1721, 1823, 1931, 2039, 2141
Scales: 0.0, 0.5, 0.75, 1.0, 1.25, 1.5
Alpha-Beta depth: 3
Random opening plies: 6
Matches: 400
Move records: 11202

Experiments: stability, shrine, vault, quake, joint_probe.
Each one-factor candidate is compared with the untouched baseline.
Every seed is played with baseline on both Solaris and Vesper seats.
Terminal utility is delegated to the project's original evaluate_state.
The original project file is not modified.

Important: These are exploratory finite-seed results, not proof of
general superiority. Report paired seat-swapped differences and avoid
choosing weights from raw win counts alone.
