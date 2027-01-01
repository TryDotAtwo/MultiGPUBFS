# Exact per-peer duplicate attribution in the sender selector

## Decision
The sender previously observed each peer's retained rows but only the total
number removed. On three or more ranks it therefore had to use the kept
counts alone for its conservative control-work normalization. This can
discard a genuinely beneficial filter simply because a destination has
many exact duplicates. Adding a separate link-time estimate would double
charge already measured retirement. Instead observe actual raw work by
destination while acquiring the existing crossover evidence.

For comparable control A and filtered B, under the existing conditional
nonnegative affine setup/local/per-peer cost model, define B's raw
destination count r_j = retained_j + removed_j. The ratio of counterfactual
unfiltered B work to measured A is bounded below by
min(1, local_B/local_A, min_j r_j/raw_A_j), skipping zero coordinates.
This follows by multiplying every nonnegative term of A by the common
minimum. Actual peer attribution tightens that bound without inventing
destination rates or assuming global linear GPU behavior. Example:
A sends 100,100; B retains 20,100 and suppresses 80 at peer 1.
Legacy scale 0.2, exact scale 1. With observed A=1000 and B=500 ns,
the conditional lower saving changes from -300 to +500 ns. This is a
constructed selector control, not a GPU timing.

## Native path and complete price
- Optional `mgbfs_segmented_compact_rank_prefilter_v2` has a 128-byte
  argument contract; v1 remains 120 bytes. It is used only on adaptive
  *sampled filtered* tiles, on supported direct rank routes with at least
  two remote peers. Steady-state deployed tiles retain specialized v1
  kernel and original metadata copy. Old CUDA libraries fall back to
  total-only evidence; two ranks need no extra attribution.
- Each exact suppressed identity already has one retained representative
  at the same owner. In the sampled kernel, all lanes of every complete
  warp enter a uniform iteration and ballot (including tail lanes);
  duplicate lanes group by physical peer with match-any and one atomic
  addition per group, with a pre-SM70 individual-atomic fallback. No
  guessed assignment of the total and no new global sum atomic in v2.
- Preallocate at most one u32 per physical rank per producer; a conservative
  reservation is in the native memory planner, including the lookahead
  slot. Actual producer and pinned/pageable metadata grow only when the
  resolved capability applies. Status prefix unchanged; copies contain
  the extra words only for the exact immutable sampled tile choice.
  No additional stream synchronization or production readback.
- Validate lengths, summed rows, no local removal, zero legacy total,
  overflow and retained peer support before accepting evidence; the
  existing producer candidate-count equality also checks the total.
  No effect on graph semantics, distances or archive. Wire protocol
  unchanged. Source-local capability heterogeneity is legal.
- Crossover pricing includes actual kernel/readback and review time.
  Native receipts expose sampled waves/removed counts and evidence model.
  Python requires positive exercised evidence when a v2 policy commits
  removal and binds the per-rank acquisition model from pilot to production.
  Old receipts explicitly mean total-only; no speed transfer across models.

## Evidence
- Rust sender selector and metadata tests: 6 passed. Native memory
  reservation tests: 11 passed, including one u32 per rank per producer
  and alternate lookahead slot. Python matched policy/selection tests:
  44 passed, including changed model and missing evidence rejection.
- Rebuilt diagnostic native library and CLI, linked both ABI symbols.
  CUDA target sm86, existing fast-compile setting only for unrelated
  generic-sorted TU. No physical GPU visible. The 2/3/5-rank physical
  acceptance fixture now checks realized v2 samples on provisioned
  rank counts (set MGBFS_TEST_NATIVE_COMPACT_MAX_WORLD on the GPU host).
  No physical speed, GPU memory or multi-rank acceptance claimed.

Diagnostic artifact binding: final CUDA translation unit matches this
commit; linked library SHA-256
`a9aa90bb549fc66cf47c4fb491bebd90b0852972e4f3a0f04b242f8cb1b178c5`.
CLI SHA-256
`bf6ab1a8f1c80637fc39ded7a2505039ed2ac56c86df25654451111505bc2dd7`;
live key-info reports bitmap_dense_rank_prefilter_peer_evidence_v2=true.
