# Cold structural selection: measured bottleneck and next decision

After the general row-normalizer candidate was verified, remote CPU profiling of the ordinary 20-coordinate binary matrix request (1,048,575 vertices, 39 row quotient representatives) located its actual cold-call bottleneck. Uninstrumented public API completed in approximately 2.47 s; the diagnostic cProfile run took 9.42 s, so its absolute times are instrumented and not transferable as production times.

Cumulative instrumented costs included:
- full analytic candidate cascade: 9.39 s;
- two different affine-coordinate compilers: 3.18 s (the central attempt uses structural precompression, the affine product uses plain physical coordinates, so these are NOT identical computations that can be deduplicated indiscriminately);
- the matrix-block candidate: 2.98 s, including affine product 2.69 s;
- repeated deep copies of GraphDefinition.action across the whole run: 2.31 s (overlap with candidate costs);
- central traversal candidate: 2.01 s;
- the ultimately successful root-row quotient compiler: 1.78 s including actual quotient exhaustion.

This evidence changes the next decision: optimizing only generator expansion or normalizer key lookup cannot eliminate the dominant prior failed-candidate work. Prioritize the cold analytic portfolio choice. First capture normal, unprofiled per-candidate compile times, outcomes, structural certificates, and calibration provenance in the existing response receipt, including failed/deferred candidates and the full time before the selected exact result or GPU continuation. This uses work already performed, without running extra trials solely for accounting. Then use actual observed costs and proven input properties to decide which candidates deserve exploration first. Do not give root symmetry automatic high priority just because it happened to win this example. The common matrix and permutation proof portfolio must preserve every unproven alternative and explicit options. Distinguish time-budget abandonment from mathematical exclusion.

Independent ideas still open: (i) compact matrix/word symmetries and arbitrary automorphisms with root compatibility; (ii) exact edge-credit retirement for directed BFS; (iii) costed structural discovery, reuse of immutable certificate fragments, and per-state stabilizer reduction of label orbits. No new rental. The previous user's request remains broadening the universal selector; focus next on this measured bottleneck, not a benchmark-specific reorder.
