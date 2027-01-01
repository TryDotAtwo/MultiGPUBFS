# Partially synchronized deterministic matrix factors

## Decision and applicability

The previous exact block product recognized independent labels or a full
Cartesian synchronous label catalogue. An arbitrary partial catalogue
does not satisfy either condition. Enumerating its joined orbit can be
exponential in the sum of local orbit sizes. Arbitrary directed matrix
operators may merge states, so the permutation proof cannot be applied
by treating them as invertible.

Use a certified dependency partition of physical row coordinates, retaining
the original generator order, moduli and signed 64-bit wrap semantics.
A row is frozen only when every label fixes it at the root and every
nonzero dependency is another frozen row. Induction proves that every
such row is unchanged for every word. Join every remaining output row to
all of its variable input rows. The resulting factors have independent
local update functions for each original label, including the exact
constant contributions from frozen rows. Evaluate only their local
reachable sets (not the joined orbit) and exact projected label maps.
A shared label means at least two maps actually change reachable local
states; a private label means exactly one. Labels that all fix the
factor support are loops. A physical modulus change is not treated as
identity just because the written matrix is diagonal.

If every nonidentity label is already witnessed to change >=2 factors at
the root, and other labels are certified identities, there is no private
closure to compress. Decline before local enumeration. Uniform canonical
independent products retain the prior certified implementation. Otherwise
local closure uses actual remaining host/cgroup memory, deadline and
observed progress, then falls back on failure. No graph name, GPU count,
modulus threshold or predicted success probability is used.

## Distance theorem

Let F_i be the finite projected orbit of factor i. For a fixed ordered
word w of shared labels, let p_i^w(x) be the minimum number of private
moves in factor i that realize x when interleaved with w. The recurrence
is exact: push the previous private-closed profile through the next
deterministic map by taking the minimum over all preimages, then take
the shortest private closure. Invertibility is unnecessary. Private
moves on different factors commute and can be interleaved in each gap
between successive shared labels. Consequently

    d(x_1,...,x_k) = min_w [ |w| + sum_i p_i^w(x_i) ].

Equal profiles reached with less shared depth dominate later copies.
The root profile dominates a candidate when the maximum componentwise
cost difference over the candidate's Cartesian support, which separates
into a sum of factor maxima, is no larger than the extra shared depth.
This dominance remains valid after any common suffix, even for merging
maps. For any reachable tuple there is a simple shortest path of length
D <= product_i |F_i| - 1. Discard shared words longer than D and private
costs exceeding D minus the current shared depth; neither can occur in a
shortest witness. If one profile covers the full Cartesian product,
the stronger bound |w| + sum_i max_x p_i^w(x) is certified and can
replace the ambient bound. This is a finite exact search, not a claim
that every graph admits a small profile family.

Combine factor columns by min-plus normalization: factor out the
additive minimum, hash the resulting vector, and combine offset
histograms. This gives exact distance multiplicities and backlinks
for materializing the *original* physical layer states. All-infinite
combinations are unreachable. Equal transition functions can be shared
internally; the public graph retains its original labeled actions and
multiplicity. This mode returns exact counts and optional exact state
archives, not a new shortest-word/lineage implementation.

## Controls and actual CPU execution

- 120 scalar and 60 two-row randomized deterministic-factor controls all
  matched an independent full physical BFS, including every layer set,
  duplicate-free decoding, signed wrapping, singular maps, arbitrary
  mixed moduli and root exceptions. Additional explicit wide-word and
  merging-preimage controls.
- Constructed 4-factor graph: 625 states, 14 layers, exact full archive
  through ordinary open_session; actual direct CPU oracle 0.0364 s,
  profile preparation 0.01109 s, full API including archive 0.1892 s.
  Different output contracts preclude using these as an end-to-end
  speedup claim.
- Constructed 20-factor graph: five states per factor; independent
  increments plus an arbitrary shared reset, duplicate labels and
  identity. 95,367,431,640,625 reachable states across 65 distance layers.
  Computed using 100 local states and two distinct shared profiles,
  with a proved distance bound of 80. Independent DP on the two explicit
  route lengths verified every count. One remote CPU observation:
  profile preparation 0.0502 s, full ordinary API (counts and terminal
  sampling, no massive archive) 0.2417 s, process high-water 32,284 KiB.
  This is exact analytic counting, NOT enumerating 95 trillion vertices
  or measured GPU throughput.
- Two actual local control-store peers: coordinator produces the normal
  archive without either peer's command sequence advancing; worker
  remains live for subsequent collective work. No GPU used.
- 23 final focused, structural decoder and structural product tests
  passed; 13 related session/path regressions passed before the final
  no-private root gate, one skipped. No physical GPU benchmark.

## Hourly goal/principles review (21:33 UTC, 02 Jan 00:33 MSK)

1. Generality: deterministic finite product actions, no assumption of
   bijectivity, no fixed modulus or target graph. The examples test the
   theorem. Generation, omission, profile dominance, distance and
   original-row decoding each have separate conditions; no universal
   performance claim.
2. Adaptation: ordinary analytical portfolio is used by both local
   sessions and the cluster coordinator; preceding verified candidates,
   explicit settings, host leases, and generic native fallback remain.
   Existing structural work covers root and affine modules, mixed-modulus
   tied rows, label-separated future-history retirement and native
   serialization-aware delegation/owner migration. This extends the
   reachable graph types rather than refining the same lease optimizer.
3. Decision: this is a bounded exact proof search when local tables offer
   a smaller representation; no probability from a single sample.
   The observed progress budget can stop unresolved searches, and the
   existing structural portfolio learns measured ordering under censoring.
   Root support and full-cover bounds avoid buying otherwise redundant
   searches. No new paid run.
4. Evidence: exact arithmetic and independent oracles for counts/sets;
   measured CPU selection and output time separate. Physical GPU
   acceptance is still unavailable. The native code diagnostic link is
   not GPU execution. The full goal remains open until matched real
   1/2/3/5-GPU runs with time, traffic, memory and output equality.
   No new GPU rent or change to main, other branches or user's PC.

Three different active lines remain: (a) certified graph coordinates and
factorization, (b) exact directed future-history capacity, (c) physical
transport/owner placement and measured selection. Do not buy additional
proof search for an already solved test unless it changes the actual
choice. The next substantial route should investigate a different
native or graph class gap, not merely vary the reset product.
