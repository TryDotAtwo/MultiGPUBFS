# Streaming exact affine key evaluation, without a materialized child (2027-01-02)

## Mechanism and bounds

The native packed transition formerly recomputed a sparse digit row in each byte that intersects that digit, in both hash and scatter. This is not an inherent requirement of canonical byte-SoA keys. Each transition digit is an exact affine form of the unchanged parent. Evaluate the digits in ordinal order, append their bits to a small accumulator, emit bytes in exactly the original little-endian order, then reuse the remaining bits. No whole child array, additional tile allocation or communication is required. Before appending there are fewer than eight pending bits; the largest admitted digit has 32 bits, so 39 bits suffice. A u64 holds this exactly. Rank zero emits its single canonical zero byte. Canonical padding is unchanged.

For r>0, b=ceil(log2(q)), direct per-byte evaluation visits
    V = r + floor((rb-1)/8) - floor((r-1)/(8/gcd(8,b)))
digit rows, counting each intersection of a digit interval and byte interval. The inverse subtraction removes aligned internal boundaries. The stream visits exactly r. For a single-byte key or widths dividing eight, no digit overlaps an internal byte boundary and the original path already achieves r, so retain it natively. Otherwise the stream is selected by this exact structural criterion, not a graph-specific threshold. The sum of original digit and bias is <2q; exact conditional reduction replaces the redundant division in both paths, even q near 2^32. Arbitrary coefficients continue using modular multiply and exact reduction. The hash byte sequence and resident key equality are identical to the old implementation.

Integrate both native emission paths (inline record and separate byte payload), with the correct local padded or compact live-row stride. The generic nonaffine candidate action is untouched. No ABI change, no additional scratch, graph proof, or route buffer. Hash and scatter remain separate passes; an optional per-parent shared sparse row evaluation or cached child vector would need full extra workspace and traffic compared under actual use. No premise that visits imply equal wall time.

## Evidence

* Exact host C++ shared code: all 32 digit widths and ranks 0,1,7,17,256, two sparse labelled maps each; independent original modular arithmetic and bitwise packing checked, nontrivial input stride. Structural selector equals (V>r) at every geometry. Aggregate across the 160 geometries: 24,720 old digit row visits versus 8,992 streamed, 2.749x fewer row visits. This unweighted validation grid is NOT an input distribution or measured runtime. On 12 digits of 17 bits, 36 vs 12 per pass; seven digits of 31 bits, 34 vs 7 per pass. All previous primitive controls including signed output and zero rank, and homogeneous membership host controls, pass. No CPU throughput extrapolation.
* Real CUDA build and shared link, SHA256 d594edcca9d2a2e3c3a710d2c44ceeef5bdeb738413f3e264d21ed93aab96a4b. Compiled native CLI still advertises the exact wide route up to 1024 bytes. Dynamic-program capability is conservatively unavailable in this run with no validated live host headroom; static 65536-byte bound retained. No new GPU allocation.
* Actual GPU throughput, register pressure and end-to-end cost are unverified. The independent physical original/wide acceptance script from the preceding change covers this path; only compiled and host equivalence here. Do not interpret counts as measured acceleration.

## Independent next decisions

Explore reusable common affine row computations across distinct generators (cost of full parent-tile materialization versus independent sparse recompute), further semantic compression from intrinsic root stabilizers, and immutable exact history retirement under pressure. Choose only a route that provides a certified improvement or useful measured decision under the complete cost. Same physical output and general fallback.
