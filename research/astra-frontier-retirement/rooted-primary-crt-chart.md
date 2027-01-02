# Primary-component coordinate composition (2027-01-02)

## General construction

Let R = Z/qZ, where q is within the existing unsigned packed residue
contract, and split q into pairwise coprime prime powers p_l. Assume
the actual source matrix arithmetic is ring arithmetic (the signed
i64 no-wrap certificate of the rooted support compiler is mandatory).
Let x0 be the canonical root. The existing support chart represents
every reachable deviation x - x0 by a subset of physical coordinates.

For each primary factor p_l, reduce the complete *rooted sparse wire*
modulo p_l, not the original physical matrices again. Recompute the
least support closure under the actual labelled displacements and
nonzero dependencies. Then refine the equality partition of rooted
digits, using the distinguished fixed-zero class and exact sparse
class coefficient totals. This gives a closed component chart with
r_l digits and a decoder of each physical displacement as zero or
one of those digits. The full composite ring may have no such
synchrony even when its primary partitions are small and cross.

Let E_l = (q/p_l) inverse(q/p_l modulo p_l) modulo q. These are the
orthogonal CRT idempotents. Use r = max_l r_l slots; slot j represents
the j-th digit of each component with r_l > j, and is zero modulo
p_l otherwise. Put d_j = product of the missing p_l. A valid key is
z_j in d_j R; the box contains product_l p_l^r_l points, not q^r in
general. Composition commutes with every original labelled move:
the physical sparse decoder D is the sum of projected component
decoders times E_l. The combined transition z' = T_g z + b_g
is the sum of component delta maps times E_l, plus identity. Missing
components remain zero. Each active primary slot has a physical
representative: its residue can be recovered from (x-x0), then
recombined by CRT. Thus decoder and encoder are inverse on the
admitted box. Every finite word, equality of reached states, shortest
distance and original label multiplicity are preserved. This is a
general composition of independently valid component charts, not
a claim that support/equality finds all possible component bases.

## Independent verification and existing native ABI

Emit a standard matrix graph with r variable rows and a fixed
affine anchor 1. Center coefficients and require actual i64
no-wrap on the native ring too. The native worker can use the
existing packed rooted-support/residue/other catalog. There is
no new CUDA ABI and no physical output alias: the coordinator
decoder checks the anchor and every inactive residue explicitly.
A submitted archive certificate is checked without rerunning search:

- Per factor, every physical decoder row is zero or exactly one
  unit coefficient of an active digit. Every active digit has a
  representative.
- For each label and slot, d_i divides b_i and T_ij d_j.
- D b_g equals A_g x0 - x0; D T_g e_j d_j equals A_g D e_j d_j.
  Checking the independent generators of the ideal box suffices.
- Original labels, graph binding, shape and exact native graph
  digest must all reconstruct.

The capacity-only count catalog offers this chart to the existing
live native comparator; the prior chart remains available. A
portfolio of exact encodings of the same graph may use the minimum
of their independently certified upper bounds and the maximum of
their independently certified lower bounds; different boxes need
not have the same size. Conflicting bounds are an error. Archive
and host-only callers use the existing physical width/dense work
contract. Explicit configurations and balanced defaults are unchanged.

The compact rooted receipt of one older baseline hit unknown host
headroom on this worker, even though an independently compiled
residue adapter was admitted. Do not call it a refusal of the graph
or fabricate an admitted compact receipt. For a failed compact
schema-2 variant, convert only a separately admitted residue
identity-basis receipt to the canonical sparse wire. Match full
wire bytes, source binding, labels, ring, rank, key widths, reduction,
layout, launch options, backend, strategy and generator allocation.
Require a real one-bank HASH plan; the compact schema-2 path has
no rolling proof. The exact same device program under the same
planner inputs bounds the capacity comparison; record the host
failure and its admitted equivalent explicitly. No alias on an
unmatched receipt, different history geometry, timeout or arbitrary
basis. No speed is inferred from this equivalence.

## Evidence

- On eight small controls spanning q = 6, 12, 18, 30 and one/two
  physical columns, enumerated the complete admitted product, checked
  every original label, recovered all physical states and independently
  verified BFS layers. Unequal component ranks, duplicates and singular
  resets included. Single-prime-power, mixed-modulus, overflow,
  noncanonical root and deadline fallback tested.
- On four crossing-primary partitions (q = 6,12,18,20), each
  component has two classes, different across factors. All q^2 keys
  inject, some physical decoder rows use two distinct packed digits,
  and all labelled transitions agree with the physical oracle.
- Real archive publication/reopening and full decoded layers checked;
  bad anchor, forbidden padding residue and corrupt transition rejected.
  No discovery replay needed for the submitted certificate.
- Direct per-component physical graph rebuild vs reusing the sparse
  source proof, ABBA with identical decoder and transitions:
  60 varying digits, q=30, 62 original labels, 20 independent
  translations per primary factor: 0.6091/0.6690 s vs 0.1501/0.1319 s.
  This compares acquisition only, before independent outer-chart
  validation. One separate observation of source baseline 0.127 s,
  whole-ring synchrony 0.038 s (no gain), CRT discovery 0.108 s,
  previous affine-module proposal 0.374 s (no chart).
- Large control: 30^20 = 348678440100000000000000000000 reachable
  states because independent translation labels reach each primary
  digit. This is a mathematical fact of this control, not a general
  assumption or an asserted completed traversal. Ordinary chart catalog
  has existing 60-row raw module baseline plus the 21-row CRT
  and 81-row field-polynomial alternatives. Native keys 38 -> 13
  bytes (CRT); field-polynomial 30 bytes. Real CUDA-linked *host*
  graph-plan on synthetic inventories of 2 GiB available per rank
  chooses CRT in the complete live offered portfolio:

| Ranks | Best baseline capacity/rank | CRT capacity/rank | Field-polynomial capacity/rank |
|---:|---:|---:|---:|
| 1 | 11969050 | 30350635 | 15614946 |
| 2 | 11969049 | 30350633 | 15614945 |
| 3 | 12974260 | 32283514 | 16777216 |
| 5 | 13543051 | 33345342 | 16777216 |

  Every selected plan uses the existing native packed sparse-row
  generation, full byte equality, one history bank, allocation below
  the same budget, and matched ownership cuts. Best baseline immutable
  generator charge 142472 bytes, CRT 133832 bytes. Capacity gain
  2.46–2.54x, not throughput or physically measured VRAM.
  Each comparison took roughly 10–13 s on this host, including all
  baseline plans and the offered alternative. Acquisition/admission
  overhead is the next limiting factor; duplicate equivalent plans
  may be avoided only on proved identical planner inputs.

Verification: 170 related Python tests passed. Existing CUDA-linked
CLI SHA-256 4b71362764a73bf949053d4d4b0df671e716bbadafff97a18a02bbf68842da73
is unchanged; no Rust/CUDA source altered. Reproduce host planner with
tests/rooted_crt_native_plan.py; physical GPU and distributed execution
remain unverified.

### Avoiding a duplicate host plan

Acquire residue evidence before the compact support alias when both
are offered. A separately admitted residue variant with one history
bank establishes precisely the same capacity inputs for its byte-for-byte
support alias. Reuse only this capacity evidence; the unqueried
compact variant is recorded as NOT_ACQUIRED. When equality or the
history contract cannot be established, query the variant normally.
The residue variant may independently prove rolling history, so the
reverse implication is not valid. Cache the canonical wire for the
same request and certificate instead of serializing it per layout.

Matched real host-plan ABBA at one synthetic rank: 17 -> 13 native
queries, seconds 14.1156/9.9414 -> 10.9533/8.8609, identical selected
capacity 30350635. Both 1/2/3/5 inventory runs selected the same CRT
capacity as above; no actual baseline receipt was fabricated. 170
Python tests again passed. These measurements cover preparation and
host comparison only.
