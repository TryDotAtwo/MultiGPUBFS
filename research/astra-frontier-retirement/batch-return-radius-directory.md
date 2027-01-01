# Positive return-radius retirement in the default sorted Batch directory

The earlier birth-age certificate applied only to private Atomic/Warp
pages. In the sorted Batch owner, a released extent may still be referenced
by its raw run directory and a cached sorted prefix. Blindly remapping
such references is neither valid nor useful. This extends the existing
positive-return theorem to the actual Batch data structure, not merely
to another graph example.

## Exact directory contract

Every nonempty one-bank extent has authoritative raw runs covering its
initialized key/row interval exactly. Validate bank, segment ID,
nonempty ranges, bounds, gap/overlap-free coverage, device/host run count
and each snapshot's covered run count and sum of row lengths. The
snapshot is a redundant exact ordered index over a consecutive raw-run
prefix; it is not the only copy of history.

A candidate page must already pass the committed newest-birth/positive
return-radius inequality and have no live range lease. Remove **all**
its raw runs, retaining the order and original hash/key metadata of
every surviving run. An old snapshot is retained only when every raw run
it covers survives, and the retained snapshots still cover a contiguous
prefix of the new raw directory. A completely removed snapshot contributes
no prefix gap; a partly removed snapshot must be discarded in its
entirety, so any subsequent index with an uncovered live prefix is
discarded as well. No individual device state or key is read back.

This can make a proposed retirement inadmissible under the existing
lookup-series bound. There are at most three snapshots by native ABI.
For each subset K that could be preserved, maximally remove all eligible
pages not referenced by K. The actual retained prefix and surviving
raw-run count determine the exact lookup series. For any feasible
retirement preserving K, deleting more eligible pages outside K cannot
increase its surviving raw count or destroy the prefix of K: earlier
discarded snapshots before a retained one already had no surviving runs.
Any additional completely preserved prefix snapshot can only reduce the
lookup-series count. Thus the maximal-removal candidate dominates that
choice in retired page bytes. Enumerating all snapshot subsets covers
all feasible choices and finds the maximum page capacity under the
actual per-shard lookup cap. Equal page budgets prefer fewer lookup
series, then released snapshot bytes. This is not a claim of globally
optimal physical time, nor a speculative claim that a new snapshot can
be built on memory that has not been admitted.

## Drained native integration

Read only the affected shards' authoritative 96-byte run metadata and
count. Charge the actual host payload admission. Build and validate
all shard proposals, including selected row/extent totals, **before
any mutation**. If no candidate meets the lookup bound or host budget,
keep the original directory. On a settled proposal upload surviving
raw runs/count, release invalid snapshots and their actual device-byte
charge, then use the existing native segment remap ABI for the raw and
unchanged snapshot references. A fault is terminal, not a partially
reclaimed fallback. No new CUDA kernel or additional full-state
representation. The native descriptor-admission helper is shared with
the ordinary allocator, including initial Batch directory bytes and the
correct sorted minimum extent layout. Readiness respects explicit full
history, archive, path, bitmap, packed, cold and staged-generation
contracts as before.

The actual storage pressure policy buys no additional return-word
search when an existing discardable exact snapshot prefix can already
fund the minimum extent (raw lookup cap checked). Static useful page
certificates may still release memory. No guessed bandwidth or
probability prior. Report actual directory D2H/H2D bytes, removed runs,
released snapshot bytes, deferred shards and full maintenance time.
A retained spare page is still reusable capacity, not an assertion that
its bytes left VRAM.

## Validation
- 720 constructed random directory geometries (2..7 pages, varying
  1..4 runs per page, arbitrary valid raw ordering, 0..3 snapshot
  prefixes, varied eligibility, page bytes and lookup cap).
  Compare against independent enumeration of every page subset.
  All optimum page-byte results match. Independently verify each
  retained original run, prefix identity and coverage after remap.
- Explicit full/partial snapshot removal, cap-driven preservation of
  otherwise old pages, and malformed run/snapshot rejection.
- Existing 150 operator and 12 age-page controls remain, including
  every exact directed BFS layer and remapped page.
- 9 focused return/Batch tests and 6 retirement-plan regression tests
  passed before the final no-extra-proof-when-discardable-prefix gate.
  Final nine focused tests also passed after the pressure gate. The
  linked native CLI reports segmented_batch_return_radius_history_v1=true.
  Diagnostic CLI SHA-256:
  52b077b7ac42d21b7254b8a35a0cc4d0fbbd757018810652e02f62b8cc8d51fa;
  CUDA artifact unchanged from the previous checked sm86 build.
- Physical fixture tests/return_radius_native_gpu.py now offers Batch
  raw-directory control with explicitly unbounded series, in addition
  to prior Atomic/Warp worlds 1/2/3/5. It derives pressure from the
  observed local baseline counts and real directory/descriptor geometry;
  uninformative geometry is UNVERIFIED. Bounded-snapshot GPU execution
  remains unverified. No rent, no physical GPU timing or acceptance claim.

This opens a materially different native storage route on the actual
default strategy; the earlier private and matrix image proofs survive.
Next work should move to a different graph/selection problem unless
actual evidence distinguishes a needed Batch snapshot compaction.
