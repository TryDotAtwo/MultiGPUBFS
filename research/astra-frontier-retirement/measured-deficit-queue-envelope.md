# Measured-deficit recovery envelope (2027-01-02)

A failed segment allocation provides a rank-local byte deficit, not evidence that blindly cutting every queue and producer dimension in half is useful. This change applies to automatic hash Batch recovery from a committed, typed segment-budget stop with recognized allocation receipts. It does not turn a plan into a completed traversal.

## Exact conditional model

For each constrained rank i, the observed gap is
`max(0, requested_i - min(remaining_i, free_i - reserve_i))`.
The receipt must refer to the retained completed depth and rank. All constrained ranks must independently support the same allocation class. Unknown, stale or incompatible evidence cannot certify this route.

For rectangular queues, the observed bytes are `K_i S (4 + Q_i W_i)`: K_i=world times the actual two/three bank contract, S=old shards, Q_i=allocated queue rows, W_i=record plus payload stride. For any legal common shard count s and queue cap q, conditional released bytes lower bound is
`old_bytes_i - K_i s (4 + q W_i)`.
Keep the common controls at or below every observed rank's batch/queue cap, require q>=G and b<=q/G for complete parents, preserve actual/explicit owner lanes, and enumerate every integer shard count allowed by the native 1..4096 contract. No artificial power-of-two restriction. At each s only the largest feasible common q and b can be Pareto optimal.

For compact producers, hold the shard/header/slot class fixed. The actual producer has r_i rows and T_i bytes per row over all observed slots. A new common parent batch b produces at most bG rows. Credit only `(r_i-bG)T_i`. When the existing TX3/RX3 carousel geometry is independently verified, also credit `(Q_i-q)R_i`, with R_i the six slots' record+payload bytes per row. Ignore ring-header shrink and unrecognized buffers; require bG<=r_i. Thus the largest feasible q(b) is nonincreasing. The retained batch fraction increases, so the optimum lower envelope lies at their integer crossing or its neighbor; extend equal-q plateaus to retain the most batch.

The new compact stride parser also accounts for the sampled-peer-v2 fixed status words (world extra u32 words). If the legacy receipt lacks the evidence-model field and multiple valid interpretations exist, use the **smallest** compatible stride. Never credit fixed header bytes as releasable row data.

## Selection and scope

Among recognized feasible controls maximize the worst retained fraction of old common shards, queue and batch. For any nonnegative resource price vector summing to one, this is the worst weighted retention; no prior or guessed throughput is required. Lexicographically maximize the sorted retained fractions for a Pareto-efficient tie; deterministic final tie only. Constrained ranks' actual released-queue lower bounds and their observed gaps are explicit in the proposal receipt. This is **conditional on the same queue allocation class**. It does not prove new total peak, owner skew, another layer's allocation, or completion. Mandatory live native re-admission and original archive/prefix protections remain.

Incomplete, malformed, mixed-class or insufficient queue evidence falls back to the existing exploratory shrink (explicitly marked UNVERIFIED_LEGACY_SHRINK); its halving policy is not a measured optimum. No positive deficit certificate is transferred to another transport/placement. No change to exact graph semantics, GPU owner or archive format.

## Evidence

- One-byte measured gap on 8 shards, 1024 queue rows, 128 complete-parent batch, 8 owner lanes: retain all 8 shards, queue 1023, batch 127; old heuristic would halve queue/batch and (without explicitly recording lanes) shards. This is a synthetic observed-allocation control, not a physical run.
- At the one-parent floor, 8 shards with a deficit one byte greater than four shards' allocation: 3 shards now feasible; old halving offered 2. Real CUDA-linked **host planning** accepts 3 shards (and controls 2/8) on synthetic 1/2/3/5 rank inventories, preserving queue 8 and batch 1. Per-rank capacity for 3 shards: 9395197/9395136/9395089/9394996. Reproduce `tests/capacity_deficit_native_plan.py` with the existing native executable and library.
- Compact example with no verified carousel: producer constraint requires 32 parents, but queue 1024 remains legal; old heuristic additionally reduced it to 512. A verified six-slot carousel continues to participate when recognized.
- Independent exhaustive integer oracle over 360 small heterogeneous rectangular/compact fixtures (including impossible, unequal ranks, variable slots and wire payload, observed owner lanes and extra status words) matched the chosen geometry or refusal exactly and checked release >= gap. Existing mapped/registry/retry tests and typed refusal tests passed.
- At the maximum supported synthetic 128-rank, 4096-shard grid, one host proof calculation took 0.192 s; retained sh=3344, q=13378, b=1672 of 4096/16384/2048. One CPU observation, not a general performance benchmark.
- Final focused regression: 76 passed. Full repository suite's collection could not proceed without optional fsspec/cayleypy packages; do not report a full-suite pass.
- No physical GPU, no rentals; CUDA and Rust binaries unchanged from prior verified build.
- Wider integration regression (capacity workspace/session/cluster/path/production/frontier/preset): 691 passed, 2 skipped, 2 failed in the preexisting affine catalog deadline tests. Both failing tests were rerun with the exact parent `capacity_recovery.py` blob (17b90c5b57b3435a41baed3d468d236309a57130), and failed identically. Current focused final tests passed after restoring the new file. These unrelated failures remain open; no all-green claim.
