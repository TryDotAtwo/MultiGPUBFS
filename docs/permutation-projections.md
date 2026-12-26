# Exact elimination of dependent position orbits

For a gather g, a successor satisfies x′[i] = x[g(i)]. Split the positions into the transitive components of the moves. Finite permutations have finite order, so a positive word can realize each inverse. This is a statement about reachability in the **position** action. It does not reverse a directed path in the state graph.

## Covers

Let A and B be two components. Suppose there is a surjection p from A onto B such that p(g(j)) = g(p(j)) for every position j in A and every label g. Suppose the initial symbols satisfy x[p(j)] = f(x[j]) for a single function f on the symbols of A. Then

    x′[p(j)] = x[g(p(j))] = x[p(g(j))] = f(x[g(j)]) = f(x′[j]).

Consequently deleting B is injective on reachable states after projection to the retained coordinates. All of B is recovered from A. This commutation gives equality of labelled walks, including loops and multiple labels, preserves distances and permits exact layer decoding. The fibre over a position consists of all its preimages. A target for a path must satisfy the same equation for **every** preimage, even in inverse search. Otherwise the original problem is retained or another independently valid representation is used.

Transitivity forces equal fibre sizes. Thus |B| divides |A|. Also f is onto the symbols of B. For equal alphabet cardinality it is a bijection, so the symbol multiplicities on A must agree with those on B multiplied by |A|/|B|, up to a permutation. These are necessary conditions only. Fix one anchor of A and try its possible images in B. For each candidate, propagation forces the entire position map. Conflicting word images or incompatible symbol values refute that candidate. Covers compose, so a removed candidate source can always be replaced by its retained covering component. This justifies processing components by decreasing size and then decreasing alphabet cardinality. Worst-case propagation is quadratic in the number of positions per label over all component pairs. The caller's deadline can interrupt discovery.

## Stable positions and replay

For the remaining positions, begin with equal initial symbols. Split cells by images under all generators until the partition is invariant. Images are a partition of the same size, so each image that is a union of final cells must equal one cell. This also proves invariance under inverses. An already processed splitter only needs its smaller child queued, since the other image is obtained by subtraction. The refinement is O(G n log n) for G labels and n positions, with linear auxiliary space beyond the input. Distinct symbols or a stable partition can finish earlier. A constant component is removable when a nonconstant action remains.

The archive reader verifies the stored action, covering map, symbol maps, position partition, root and graph identities directly. It never reruns the search. Coordinate schemas 1–3 remain supported. Schema 4 writes a position once per preimage for a nontrivial cover. The surrounding archive format stays unchanged. A reader predating schema 4 must be upgraded to read such a new projection.

This mechanism proves a reduction for the stated relations. It does not find every possible state encoding or prove faster wall time. Exact tests use the public rank archive writer and reader, a conflicting reverse target and a forged map that reconstructs the start but fails to commute. A second regression traverses the public path-coordinate preparation over a large labelled input without launching a GPU. No benchmark values participate in discovery.

## Composition with exact layer counts

The public traversal applies its existing analytic recognizers again to the
proved quotient. A successful certificate counts layers on that action,
restores samples in the original coordinates and preserves the archive
decoder. The absolute request deadline covers both discovery passes.
No analytic formula is assumed when the reduced action lacks a certificate.

[Public API regression](https://github.com/TryDotAtwo/MultiGPUBFS/actions/runs/52014556443)
exercises simultaneous conjugate adjacent moves on two 18-position orbits.
The quotient has 18 positions. Each of the 154 layer sizes agrees with the
coefficients of the inversion generating polynomial, totalling 18! states.
A smaller example checks every archived state after decoding. The test counts
the large graph analytically. It does not materialize 18! states.
