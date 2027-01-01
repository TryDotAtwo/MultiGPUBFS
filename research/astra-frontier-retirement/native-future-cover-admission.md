# A checked native algebraic certificate, not a trusted proposal

## Goal and scope

The existing Python filtration produced algebraic future-target covers and the experimental CUDA kernel consumed congruence tables. A table alone is not a proof that a graph can never generate a state again. The native owner must derive the physical ring from the actual graph and reject malformed or prematurely applied evidence. This step adds an independently checked Rust certificate and a native span proposal builder. It does **not** yet enable the retirement route in the native dispatcher.

For a uniform matrix action over $R=\mathbb Z/q\mathbb Z$, including $q=2^{64}$, let $C_k$ be a finite family of column submodules, initialized by the identity basis of $R^n$. Each module is represented by a matrix $B$ whose columns generate it. Suppose each labeled operator $A$ and each source basis $B$ has a certified target basis $T$ and coefficient matrix $W$ with
\[
A B=T W \pmod q.
\]
For each proposed target basis, verify that every advertised congruence modulo a divisor of $q$ vanishes on every basis column. Induction proves that every state after at least $k$ physical linear steps belongs to the corresponding cover of submodules (one module for all columns of that state). The congruence predicate is therefore a necessary condition for future arrival even if the proposer supplies a nonminimal span or a weaker description. Equality of the congruence set and the image is **not necessary for safety**.

Admission checks every basis column and every labeled operator, not just sampled states; malformed witnesses leave the previous induction unchanged. A positive-modulus noncanonical root conservatively consumes one extra initial step before the linear suffix. Nonpower-of-two moduli require a signed int64 no-wrap bound on the canonical domain. Mixed moduli and uncertified wrap decline; the original traversal remains the fallback. The earliest expansion depth is \(\max(1,k+\text{offset})\) for a certificate of target level \(k+1\); this matches the committed expansion boundary before the next generation.

## Native proposal and verification

The Rust module `future_cover_certificate.rs` independently diagonalizes arbitrary rectangular residue matrices by invertible row/column operations, without factoring the modulus. For $D=UAV$, $W=U^{-1}$, image generators are the nonzero columns of $W\operatorname{diag}(\gcd(D_{ii},q))$. Membership and coefficient witnesses follow from the transformed coordinates $Ux$; each coefficient is an exact integral quotient of a divisible coordinate. The span builder streams one operator/source-module pair at a time, merging no more than $2n$ columns when the prior source has bounded width $n$; it retains at most $n$ basis columns. A verifier independently checks all target congruences and all factorization columns by modular multiplication, streaming each coefficient column instead of retaining $g n^2$ coefficients. It also supports a family of target modules, rather than assuming a single span in the proof rule.

The checked receipt produces a typed CUDA wire table for the intended native binding. Its exact table widths match the existing C ABI (8/16/16 bytes). Preparation must be admitted against resources; wire conversion uses checked sizes, charges host and device copies, and uses fallible reservations. This experimental builder is not a default path or a claim of full workspace-byte admission. The native binding must still admit proposal work and all temporary matrices, actual page buffers, collective agreement and leases.

## Verification

- Pinned Rust 1.75.0 official distribution, SHA-256 checked. Standalone native test passed eight tests including exhaustive 353 two-dimensional maps over moduli 2, 3 and 4; 200 three-dimensional two-label controls across 2, 3, 4 and 6, each checked over four levels using independent finite-set spans; composite and word-ring controls; malformed/omitted witnesses, nonpower wrap, exact depth gating and ABI budget.
- Previous CUDA fixture now **linked** with the real pinned sm75 `segmented_history.cu`, `segmented_credit.cu`, `segmented_future.cu` and test translation unit. Its execution returns 77 because the machine lacks a CUDA device. This is ABI/link evidence, not a GPU kernel run.
- Native crate `cargo check --locked -p mgbfs-runtime --features cuda` was possible with library search configuration, but a successful typecheck is not a shared-library link or device test.

## Integration boundary

The existing one-bank capacity limit explicitly means *all visited states*, not currently resident detector keys. Physically reclaiming a page must not weaken this contract, nor conflate detector count with cumulative unique-state count. The current and previous frontier references, archive copying, path/window/parent/index leases, and callbacks must drain independently. Batch's shared lookup directory is not a private page table and is ineligible without an exact directory-removal/remap contract. Plain/warp private tables are the first useful generic target. No deployment or GPU speed claim is made.
