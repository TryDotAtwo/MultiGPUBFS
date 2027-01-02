# Variable-width exact residue keys

## General construction

Let a verified rooted affine program over R=Z/qZ have coordinates
z, zero root and labelled delta maps z'=z+b+D z. An independent
product of coordinate ideals z_i in d_i R (d_i | q) is invariant
iff d_i divides every b_i and D_ij d_j. Start with d_i=q (zero)
and take gcd with all labelled biases. Propagate the labelled
nonzero dependencies using d_i <- gcd(d_i,D_ij d_j). This yields
the least closed product of ideals containing the root: every
invariant product must contain all intermediate enlargements,
and the final divisibility inequalities certify closure. Each
strict divisor decrease reduces that positive divisor by at least
a factor two. Use the actual sparse dependency list and a work
queue; no graph family or GPU enters the criterion. This is a
product overapproximation, not an assertion of reachability of
every combination.

Encode ordinal x_i=z_i/d_i using bitlength(q/d_i-1) bits.
Order-one digits need zero bits. The exact key is the concatenation
of these variable-width ordinal fields, padded only to a byte
boundary, with strict rejection of unused ordinals and nonzero
tail padding. Encode/decode are inverse on the admitted product.

For an original delta term a_ij, closure gives the normalized
coefficient (a_ij d_j mod q)/d_i, with modulus m_i=q/d_i.
Likewise the normalized bias is b_i/d_i. Ordinal generation
computes x_i' = x_i + normalized bias + sum normalized terms
modulo m_i. A physical decoder coefficient is scaled by d_j
modulo q. Thus no runtime division of the original residue or
materialized child vector is required; arithmetic on ordinals
is exactly conjugate to the original labelled transitions.
This composes with both original support and synchrony charts
and preserves distances and all original label multiplicities.

## Implementation and resource contract

Python reuses the complete rooted sparse wire; the native
compiler independently derives the same divisor fixed point
before label deduplication and checks its exact receipt digest.
Schemas 4/5 carry the divisors, original sparse semantic program,
variable-width encoding and closed-ideal-box domain. Old schemas
and their keys remain unchanged. The capacity candidate is offered
only for a strictly smaller byte width; inability to reduce bytes
does not establish lack of any possible arithmetic improvement.

A new capability gates the existing CUDA program descriptor's
dense/sparse version 3/4. The descriptor size is unchanged.
The uploaded offset array contains a rank+1-entry u64 prefix
(bit offset and per-digit modulus, final total-bit sentinel).
Its exact storage is charged to the native plan; host transient
ordinal lowering and dependency scratch are bounded too.
The CUDA validator independently checks metadata, per-row ordinal
moduli, CSR and canonical input. The sequential byte cursor and
bounded decoder consume the normalized program. Original host CSR
remains in the original q-ring for mathematical proofs. The host
ordinal-array lowering is directly tested, not only the formula.

The existing uniform-width future-cover GPU reader is not allowed
to interpret these keys. The ideal codec is explicitly marked as
incompatible with that reader; full history and exact return-age
retirement still work. Extension of that reader will have its own
capability and verification. There is no claimed physical speedup
from smaller bytes or per-digit arithmetic.

## Evidence

- 220 random small sparse affine programs over q=2..12, compared
  the proposed ideals against every possible divisor product and
  checked every valid key and every labelled transition. Exact
  least-box, canonical padding and noncanonical ordinal tests.
- Actual hosted CUDA primitives: 1800 keys of a heterogeneous
  q=60 chart (moduli 60,5,3,1,2,1), three labels, dense and sparse
  normalized ordinal generation, native byte cursor and physical
  decoder compared with uncompressed ring arithmetic. All prior
  fixed-width primitive controls passed.
- 17 Rust packed tests (including actual host ordinal-array lowerer
  with nonzero cross-ideal dependency, zero width, key canonicality),
  36 future-cover and 14 return-radius tests passed. 101 related
  Python tests passed before additional schema-5 check, which also
  passed. Native CUDA library actually rebuilt (no physical GPU).
- Actual CUDA-linked host native graph-plan on q=60, 24 independent
  translation coordinates of orders 2,3,4,5,6,10 repeated four times,
  one extra syntactic support coordinate proved fixed by torsion.
  Orbit size is 7200^4, by independent translation generation.
  Uniform rank 25, 150 bits -> 60 bits, keys 19 -> 8 bytes,
  generator charge 132672 -> 132880 bytes. Independent worker
  recomputation of the program digest and live-admission receipt
  matched for synthetic 2 GiB/rank on all four inventories:

| Ranks | Uniform capacity/rank | Ideal capacity/rank |
|---:|---:|---:|
| 1 | 29927616 | 35954567 |
| 2 | 29927613 | 35954562 |
| 3 | 30669704 | 37170363 |
| 5 | 31054729 | 37809614 |

  Ordinary automatic candidate catalog offers the ideal variant.
  Separately schema 5 composes synchrony (three classes) and ideals
  (orders 2,3,5): 3-byte uniform -> 1-byte ideal, exact orbit 30;
  actual one-rank host graph-plan accepted identical digest.
  These are host planning and CPU semantic controls, not actual
  GPU BFS, throughput or measured GPU memory.
