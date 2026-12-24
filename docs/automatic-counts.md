# Automatic layer counts

These results apply to the source revisions linked below. The installed
release can predate them. Use the normal public session with automatic tuning,
no backend override and `save_all_states=False`. Archived traversal and path
queries have different output requirements.

## Coupled permutation factors

The `analytic_coupled_permutation` backend computes exact counts on the CPU.
The positions of each orbit form a block. A generator acting on one block
is local. Every other nonidentity generator is shared. Fix a word of shared
generators, preserving their order. Between two shared moves we can perform
any local words independently, since disjoint blocks commute.

For each block the solver stores the minimum number of local moves to reach
each concrete row. It starts with directed distances from the initial row.
For a shared step it permutes those distances and relaxes local edges to
closure. Two shared words with identical tables have identical continuations,
so only the shorter word is needed. For any state, minimize the shared word
length plus the sum of its local distances over the resulting tables.
Counting tuples of rows by their distance vectors counts a state once even
when several words minimize its distance. Backtracking recovers samples in
original coordinates. If the bounded search cannot establish closure or the
count convolution exceeds its budget, ordinary planning continues.

## Fixed device arenas

An admitted orbit traversal can certify its full domain and simultaneous
allocation by rank. A cheap initial prefix can earn one extra cold launch
slot to finish the traversal. A completed result must agree with prior
prefixes, the graph, allocation and output contract before reuse. The
selection reports `COMPLETE_FIXED_DOMAIN` and leaves relative speed unverified.
On a timeout the comparison still uses the original prefix.

After a bitmap memory refusal, a sparse growing prefix can leave only
growing histories to challenge a certified arena. The selector can skip
that final race (`SPARSE_GROWING_HISTORY_ONLY`). This is a capacity decision.
It does not prove that other plans would run out of memory.

## Installed-package evidence on two RTX 3060 GPUs

Each row compares warmed public calls on the same host. Times include
selection. These single pairs do not estimate variance.

| Workload | Source revisions | API seconds | Checks |
| --- | --- | --- | --- |
| [M2(13,1), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/ba603a03a638ac4f0605ad8dfd42198bc3ffea77/runs/m2-selector-4167-20261224) | 14394a7 → d889db9 | 48.63 → 4.46 | 88 counts against archived reference |
| M2(13,1), maxmemory, same archive | 14394a7 → d889db9 | 46.57 → 5.77 | 88 counts against archived reference |
| [M2(15,4), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/7e2d05ca7b19ef4e8f333a5e7dfa91c41c405960/runs/m2154-selector-e2a6-20261224) | 14394a7 → e2a6dfe | 181.85 → 96.38 | 110 counts against reference, 29 terminal states agree across runs |
| [M2(15,4), maxmemory](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/eed9995031b10cf1d3b1c701444b8167df92fc5b/runs/m2154max-selector-4ae2-20261224) | 14394a7 → 4ae2376 | 204.75 → 120.10 | 110 counts against reference, 29 terminal states agree across runs |
| [Globe(11,1), balanced](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/021db0b631886778b5e3badaa742f7ea98a752b9/runs/coupled-2874273-20261224) | e2a6dfe → 2874273 | 41.14 → 0.063 | 18 counts and last-layer sample against independent oracle |

The M2 gains came from selection. The Globe gain came from analytic counting.
On [Globe(15,1)](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBFS-results/tree/f992eee108e86d1fa7fd41206be0d82d5adda9d3/runs/globe15-2874273-20261224)
the same solver matched all 23 reference counts in a 0.337 s call. Neither
terminal set was independently checked at that size.
