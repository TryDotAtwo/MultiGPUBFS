# Exact tied physical rows across mixed moduli

## Mechanism and theorem

Uniform affine and linear module charts do not cover arbitrary operators with
different final moduli. A direct physical relation does: equal rows of the
state matrix, and rows fixed to zero. Include one synthetic permanent zero
row and partition physical rows by their complete root row vectors. Equal
root columns can independently be shared, since left multiplication acts
identically on each column.

For a current partition P and a labeled matrix A, sum the coefficients of
each input class in its row, omitting the zero class. The actual native
signed dot product is unchanged modulo 2^64 by this aggregation.
For each row, use the following exact signature:

- A word operation: the aggregated coefficients modulo 2^64.
- A positive modulus m dividing 2^64: the aggregated coefficients modulo m.
- A nondividing modulus m: word signature, unless all post-action states lie
  in [0,M) and the aggregated signed dot product is proved not to wrap on
  that box. In that case use the aggregated signed coefficients modulo m.
  The signed extrema follow directly from the coefficients and M, the
  maximum positive modulus of the actual labels. This can prove equality
  even when the original large coefficients cancel only after tying inputs.
  An initial root outside the canonical box is handled using its actual
  wrapped labeled successor, not the post-domain linear model.

Rows in the same class must have equal signatures for every original label
and, where required, equal exceptional-root successor vectors. Refine each
class by these signatures until there is no split. Each strict refinement
increases the number of blocks. The stable partition is the coarsest
refinement certified by these equality rules, not a claim about every
possible nonlinear physical relation. Indeed word equality is preserved
under coarsening, and a finer certified no-wrap dot remains safe when its
arguments are constrained equal or zero. Equal safe modular signatures
remain equal on this restricted domain. The exceptional-root condition is
independent of the proposed partition.

At a stable partition, retain one representative per nonzero row class
and per root-column class. The reduced generator for a representative uses
the signed word equivalents of the aggregate coefficients, with the
*original label's* physical modulus. The decoder copies the representatives
and inserts exact zeros. The root round-trip and every original labeled
operator identity are independently rechecked; no search witness is trusted.
Induction on words gives an isomorphism of reachable labeled graphs,
including noninvertible moves and duplicate labels. This is not a quotient
that identifies distinct vertices. All distances, partial layers, samples
and archives are preserved. The output locator stores the actual row and
column maps; its reader validates those maps without repeating refinement.

The number of root-distinct nonzero row classes and root-distinct columns
gives a compulsory width and dense operation floor; neither can decrease
during refinement. Auto maxmemory discards a proposal when that floor cannot
improve the existing certified physical alternative. This is exact geometry,
not a time prediction; the caller's work deadline and live host storage
bound the proof. The general raw path remains available. No graph name,
hardware ID, or fitted threshold is used.

## Results

- 200 independent constructed mixed-modulus graph controls, half combining
  actual signed-word wrapping with positive moduli, half differing in
  physical moduli only. Arbitrary row/column partitions and coefficient
  splits, noninvertible and duplicate labels; compared every physical
  vertex, every labeled successor and every full layer through the CPU
  oracle. The proof is general under the stated signature identities;
  this is not exhaustive coverage of arbitrary input matrices.
- Explicit exceptional-root counterexample prevents a false odd-modulus
  merge after wrap; power-of-two and word-label compatibility, cancellation
  of huge tied coefficients, split propagation, exact archive replay,
  corrupt maps and derived resource-floor refusals verified.
- A separate 24x6 mixed-modulus control: 144 -> 4 physical elements
  (raw signed key 1152 -> 32 bytes), all 204 vertices, all 14 layers.
  One CPU wall-clock control: direct oracle 0.380779 s; preparation
  0.003517 s, compact oracle 0.003793 s, full decode 0.001512 s,
  total 0.008822 s (~43.16x in this control). This is a complete CPU
  oracle comparison, not a GPU performance or VRAM measurement.

## Live selection of equal-width modulus charts

The prior affine torsion transformation may keep raw width unchanged but
enable a much smaller packed native representation. The pure host
compiler can expose that candidate. Ordinary open_session now defers this
particular decision until actual rank capability discovery. The original
graph remains when the packed adapter, packet exchange or full archive
capability is absent, or explicit settings prevent it. The existing shared
native packed catalog, rather than a guessed hardware rule, certifies
the candidate. Native admission and actual production remain mandatory.
The public session receipt records preparation and live-decision elapsed
time, reason, key bytes and program digest for a proposed arm. It never
claims actual packed execution merely because this catalog accepts it.

Tests exercise the complete public coordinator callback with and without
capabilities (two ranks), archive and packet restrictions and the existing
balanced dense projection path. Actual physical GPU execution is still
unverified, since the current worker exposes no CUDA GPU.

Final related suite: 108 passed, one previously reproduced unrelated
permutation archive test deselected. Includes the real coordinator/follower
control-plane test with synthetic rank inventory and the public graph
callback; neither is a physical GPU benchmark.
