# Affine torsion coordinates and reuse of the native packed program

## Mathematical change

The absolute invariant module can include unit-valued fixed coordinates even
when the dynamics is confined to a small coset. Let the original uniform ring
be (R=\mathbb Z/q\mathbb Z), with q=2^64 for the signed-word operation.
For an arbitrary canonical root X0, construct the least invariant row
module W containing each column of (A_g-I)X0. It is the increasing closure
under additions of A_g W; finite cardinality gives termination, and
X-X0 lies in W for every reachable X. No inverse moves are required.

As before, exact row operations provide an injective ideal box D diag(d_i)R,
P D=I; the verifier checks both the labeled linear restriction and the
new displacement identity, for every original label. Let s=gcd(q,d_1,...,d_r).
Every projected displacement is divisible by s. The map
Z=P(X-X0)/s is exact on the ideal box and lives in R'=Z/(q/s)Z.
If the native positive modulus cannot represent q/s, preserve the exact
word ring (s=1), not a truncated quotient. The native affine moves are
Z -> (P A_g D) Z + b_g, where b_g=P(A_g-I)X0/s.

To use the ordinary left matrix ABI with multiple columns, all bias rows
share one fixed basis B of their row module over R'. Factor each b_g=H_g B,
verify the identity for every label, and store the fixed anchor rows B
with the variable rows Z. The augmented action is [[P A_g D, H_g],[0,I]],
with start [0;B]. The number of anchor rows is derived algebraically from
the actual joint bias-row space, not the number of labels or columns.
Decoding checks the fixed anchors, the per-row torsion restrictions, and
reconstructs X0+s D Z in the original physical ring. Signed arithmetic
is certified on the native canonical domain. Complete and partial traversals
preserve every original labeled edge and exact layer; hull size is an upper
bound only. The existing column chart can be composed, sharing its
verification between the linear and affine proposals.

## Admission and evidence

Automatic maxmemory compares the current certified alternative's raw width
and dense dot-product terms. The maximum candidate row count is derived from
these two bounds; a nontrivial displacement needs at least one fixed anchor.
No additional arbitrary search cutoff. A strictly smaller raw representation
with no greater dense work can replace the prior candidate. For equal raw
width, consider a smaller *representable* residue ring only when the prior
word-modulus graph cannot offer the existing u32 packed affine arm and the
candidate actually yields a checked Python packed certificate. Native
capabilities, program validation and live memory admission remain mandatory;
the unchanged-size raw fallback is still available on old workers. No speed
or actual physical GPU memory claim follows from this selection.

- 225 basis-changed synthetic graph instances across composite 12 and 18
  and signed word arithmetic; 25 arbitrary bases, one/two/three physical
  columns, directed noninvertible reset and duplicate labels. Every reached
  vertex, every labeled successor and decoded layer matched the independent
  physical oracle; archive witness reconstruction also checked.
- A word-ring graph with four physical i64 coordinates and root [1,1,1,1]
  has increments of 2^62 in three coordinates. Its absolute row module
  cannot reduce raw width. The displacement chart has reduced modulus 4
  and three variable digits, hence the actual existing residue packed
  certificate uses one byte instead of 32 raw bytes. All 64 states and
  ten layer counts are exact. No GPU execution is claimed.
- A two-bias test uses two anchors instead of three physical columns;
  explicit derived maximum-row rejection and unsupported quotient fallback
  tested. Composed archive replay rejects corrupt anchors.
- 96 related Python tests passed; one existing unrelated permutation archive
  expectation is still deselected, documented with exact parent reproduction.
- The native cross-language fixture records the Python graph and packed
  program digest. The compiled Rust library test passed: identical program
  digest, one-byte keys, all 64 vertices and every native packed transition,
  exact ten layer counts. The unrestricted Cargo test command also tried
  linking unrelated integration targets and ran out of temporary disk; the
  successfully compiled targeted library executable was run directly. No
  unrelated test suite pass or CUDA execution is asserted.
