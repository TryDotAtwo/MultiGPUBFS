# Shared placement search on installed dev112

[Package](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52404298482) · [Vast execution](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52404998825) · [HF observation](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/resolve/38ce176b49eb845522614020f727e6dcbe4b82b5/runs/portability-52404998825/observation.tar.gz)

The prior [dev111 observation](2026-12-28-directed-exchange.md) predicted that one timed-out merge could exhaust the shared search budget. The new run used the ordinary installed API with four visible RTX 4060 GPUs and no fixed GPU count or IDs. Selection measured two prefixes to depth 16 and attempted a two-device merge. Worker ready at 0.072 s, first committed layer at 0.914 s, last observed depth 10 at 1.415 s from dispatch. The enclosing attempt took 1.720 s against a 1.488 s allowance, including cancellation. The next quote recorded 1.726 s spent against 1.492 s and MERGE_SEARCH_BUDGET_SPENT. The censored arm supplied no matched rate.

| Observed | dev111 | dev112 |
|---|---:|---:|
| Timed-out placements | 9 | 1 |
| Selection seconds | 22.775 | 8.954 |
| Native BFS seconds | 8.135 | 8.215 |
| API seconds | 38.578 | 24.916 |

Different leases and setup times prevent attributing the entire difference to the policy. Both selected four devices. All 28 layers, graph identity and terminal set digest matched the reference for 6,227,020,800 reachable vertices. Production payload was 28,217,548,448 bytes, arena allocation 590,549,736 bytes per device and simultaneous sampled device-wide peak 5,958,336,512 bytes. This establishes the stopping behavior, without establishing the best device count.

The controller confirmed instance absence and reported $0.012 posted to date. The accounting reserve remains $1. The later change [10af23b](https://github.com/TryDotAtwo/MultiGPUBFS/commit/10af23bf6711fd527fa5083c0e74f25d2f63fdc2) extends the same envelope to ordinary substitutions and was checked by [CPU contracts](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52405284815) separately.
