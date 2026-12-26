Cinderfall P03 - Finalist Heuristic Benchmark
============================================

Seeds: 1411, 1513, 1617, 1721, 1823, 1931, 2039, 2141, 2251, 2357, 2467, 2579
Depth: 3
Opening conditions: one initial-board seat-swapped pair, plus fixed-seed random6 openings.
Candidate configs: 6
Matches: 156
Move records: 4120

Candidates compared against untouched baseline:
- stability_1.5: stability scale 1.5
- shrine_0.5: shrine scale 0.5
- quake_0.75: quake scale 0.75
- core_combo: stability 1.5 + shrine 0.5 + quake 0.75
- mobility_territory_combo: mobility 0.75 + territory 0.50
- full_combo: stability 1.5 + shrine 0.5 + quake 0.75 + mobility 0.75 + territory 0.50

Vault and Relic Potential remain at baseline values.
Each opening is played with baseline on both Solaris and Vesper seats.
The initial board is run once (one pair); random6 is run for every seed.
95% paired confidence intervals use only the 12 independent random6 seed pairs.
Terminal evaluations delegate to the original project evaluator.
The source project file is never edited.
CI uses 12 seed-level pairs; interpret as exploratory evidence, not proof of universal superiority.
