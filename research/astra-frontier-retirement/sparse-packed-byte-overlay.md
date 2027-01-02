# Sparse packed byte overlay (2027-01-02)

**Status:** exact host primitive and CUDA compile evidence; no physical GPU performance or traversal claim.

## General invariant

A valid packed parent is a little-endian concatenation of independent fixed-width (possibly zero-width) ordinal fields. For each generator the verified sparse directory lists strictly increasing nonidentity destination rows. Each such row computes its new ordinal using only the original parent. All bits outside these disjoint destination intervals are identical to the parent, including canonical trailing zeros. Consequently the child byte is the union of newly computed bits on the changed-interval mask with the unmodified original byte on its complement. No hash-only equality, label deletion or changed owner partition is introduced.

The cursor maintains two pending u64 bitstreams (replacement/mask). At each output byte it visits only changed intervals *starting* inside that byte, appends at most 32+7 bits, emits the low byte and shifts both by 8. A row spanning multiple byte boundaries is evaluated once. If the replacement mask covers all actual bits of the byte, the old byte is not read. A zero-width field occupies no bits; any trailing zero-width rows have zero effect. The existing native rank cap 256 bounds offsets to 8192 bits. No extra program arrays or materialized child, unchanged workspace and queue shape.

The exact ordered byte hash, inline record and wide exact SoA scatter consume the same byte stream. Input validation and graph labels remain unchanged. The ordinary route chooses independently compiled `AffinePackedOverlayAction` rather than branching inside the original kernel. The old dense/uncertain stream and byte producer remain available; no additional registers in those kernels are required by the new path.

## Selection and costs

For uniform width w, a changed interval overlaps at most ceil((w + 8 - gcd(w,8))/8) bytes; for variable-width fields use the safe worst-case offset 7 and maximum width w. The old digit cursor visits exactly rank fields per label for uniform width, and at least ceil(((packed_bytes-1)*8+1)/w) fields for a variable-width nonempty key. The header contains actual total changed rows and generator count. Select the independent overlay only when the upper bound on changed-byte incidences is strictly below this lower bound for the *complete label set*, or the sparse directory is empty (identity). This is a conservative structural scheduling comparison with no fitted threshold or device read. It does not assert wall-clock dominance. The new algorithm in fact appends exactly one row per changed interval, not one visit per incidence. Shared per-byte hash/output work and row dependency reads remain. The native route still validates every key and still sorts, routes and compares complete exact keys.

Logical global-byte loads attributable to unchanged fields do not increase: on each byte with an unchanged stored bit, the old cursor performs at least one unpack read, whereas the overlay reads that byte once. Fully covered bytes require no unchanged read; canonical padding is known zero. This is a logical read-count bound, not a DRAM transaction estimate or occupancy prediction.

On the actual acquired rooted-flat chart of the earlier cross-column control q=12, 64 coordinates, 128 labels, 32-byte keys, each label changes one coordinate. For one parent and complete label set per hash/scatter pass: old 8192 digit visits versus 128 changed interval appends (64x); logical unchanged-byte reads 8064 versus 4096 (1.96875x). The hash still has 4096 byte mix operations in either route. Reproduce with `PYTHONPATH=.:tests python tests/affine_packed_overlay_geometry.py`. These are counts from the actual checked program, not speedups.

## Validation

Hosted C++ `cuda/tests/affine_packed_primitives.cpp` compares overlay bytes against the existing independent random-access byte implementation, full digit cursor and original labelled physical arithmetic. All 1–32 bit widths, ranks 0/1/7/17/256, dense/sparse/identity labels, crossing intervals, nontrivial SoA stride, zero-width fields interspersed and trailing, 32-bit variable ideal fields, exact padding. Existing 1800 variable-ideal keys, 3125 odd-width keys and original matrix/permutation controls preserved; 256 additional mixed-ideal input states x10 labels. PASS.

An initial mixed runtime branch in a minimal SM86 hash probe increased registers 48->64 without spills; rejected. Separate kernels using the same device action in `cuda/tests/affine_packed_overlay_device.cu` compile to 48 registers for original hash, overlay hash and overlay write, zero spills/stack. This is compilation of minimal entrypoints, not occupancy or performance of the full route. Reproduce with nvcc -O3 --generate-code=arch=compute_86,code=sm_86 -Xptxas=-v --expt-relaxed-constexpr -I cuda -c cuda/tests/affine_packed_overlay_device.cu. Other architectures and real hardware are unmeasured.

Full CUDA SM86 route library rebuilt successfully (shared-library SHA256 3aa360744632377d2d88add426d817ae5845efe1ebb18e254b69f131fee2f6ae). The native CLI linked the new library and reported the expected unchanged packed ABI capabilities. No device is available; physical throughput, peak, end-to-end runtime or traffic remain unverified.

Native host-planner smoke after linking the rebuilt library: on the existing wide rooted-flat control, all synthetic 1/2/3/5-rank inventories returned the same selected 32-byte candidate and actual admitted per-rank capacities 11218178/11217950/11229782/11597511 as the previous build. The previous unverified ideal baseline remains explicitly conditional. This verifies host integration only; no GPU kernel was launched.
