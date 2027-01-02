# Defer dense hidden clock in the ordinary path selector

2027-01-02 UTC, full goal check: reread AGENTS.md and docs/active-goal.md. Active target is exact adaptive BFS/nearest/window with full cost; no user PC, no new paid GPU resources. Structural reduction, native lifetime, and native placement/resource choice remain distinct; native acceptance across physical 1/2/3/5 GPUs remains open.

## Decision and evidence

The fusion proof alone was fast but the public nearest was slow. Instrumented the original full public path on the actual 12-pair physical matrix graph: 76.443 s CPU, of which analytic_path_options 74.521 s and _project_clock 73.468 s. The clock acquired no certificate; the subsequent structural solver succeeded. This is measured selection overhead, not a guessed bottleneck. The same general active-row separation proof already orders the traversal portfolio. Reuse it for path mode, not a special case tied to dimensions, names, or observed instance sizes. No new numeric cutoff.

Supply a pending clock continuation in analytic_path_options; identify actual independent active dependencies, try other exact product proofs and then the target-aware structural compiler. If neither yields a certificate, resume the unmodified pending clock with the original deadline-controlled check. Secondary domain checks and general search remain available. A deferral is not a proof of impossibility; no cache entry records a negative result. Standalone analytic_path_options without a continuation retains its previous behavior. A regression explicitly refuses the intermediate product and observes the original clock continuation being called afterwards.

Actual ordinary public nearest after the change: 5.924 s CPU while the old diagnostic ran concurrently, d=12, original target index1, exact replay; inconsistent index0 excluded by fused pair domain. Previously 76.443 s on same input (also under concurrent activity); observed ~12.9x, not an isolation-controlled hardware benchmark. The BFS count on this graph remains 1,054,691 exact. Public window on eight pairs: d=8, exactly 40,320 original labelled shortest words (independent factorial), three saved replayed words, 3.527 s CPU; selected rectangular window, not symbolic window. No GPU throughput claim.

The policy ordering is based on actual structural feasibility and measured price of a declined proof; it is not a universal speed bound. If the alternate proof refuses, the exact clock proposal remains available and no semantics change. Full cost includes cold selector, acquisition, output and replay. Future improvements should focus on actual remaining work and general factor fusion beyond disjoint pairs rather than tuning this example.

