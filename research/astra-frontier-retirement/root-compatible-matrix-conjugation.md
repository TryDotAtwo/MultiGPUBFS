# Root-compatible coupled row and column symmetries

The root row multiset method fixes equal root rows. This excludes even the identity matrix, where every root row is distinct. A stronger structural certificate lets column permutations compensate row permutations. For every physical left operator F_(A,m), any row and column permutations P,Q satisfy

    P F_(A,m)(X) Q^-1 = F_(P A P^-1,m)(P X Q^-1).

Only summand order is changed and column indexing is transported. This identity holds for the actual signed wrapping and modulus contract, including singular and mixed-modulus operators. It does not require arbitrary linear right transformations (those would need separate arithmetic proofs).

Choose row transpositions that normalize the full operator support and preserve the multiset of *root column vectors* under their row action. The second property is invariant under composition, so the pairwise relation again defines product-symmetric row blocks H. For each p in H, a compatible column q exists; columns of the same root-vector type can be matched in a fixed occurrence order to produce a consistent action. The whole root-stabilizing row/column group G_root has order |H| times the product of factorials of repeated root-column multiplicities. The kernel of permutations of identical root columns acts trivially on every reachable matrix, because all left operations preserve equality of these columns.

For a physical state X, consider its combined colored bipartite graph: row vertices colored by H blocks, column vertices of a separate type, and edge color (root_ij, X_ij). Canonical isomorphism of two such colored graphs is *exactly* equivalence under G_root. No need to materialize H or its orbit. An exact individualization/refinement search splits cells by incident colored-edge multiplicities; at a discrete leaf use the lexicographically least combined adjacency signature. The number of leaves achieving that signature equals the combined graph automorphism order: automorphisms act freely on discrete orders and equivariantly on the invariant branch tree. Genuine identical vertices can be fixed in arbitrary deterministic order multiplying by their cell factorial. Thus the physical orbit size is |G_root| / |Aut(root,X)|.

Expand one actual physical representative per canonical key. Distances are preserved by the root-fixing intertwining argument; summing orbit sizes over completed quotient layers gives exact physical counts. This is a general graph canonization subproblem, not a claim that all cases admit polynomial time. A proof failure or exhausted budget would keep the ordinary exact path. The reference implementation currently computes completed counts only and has no public dispatch or full archive restoration yet. Unique orbit streaming/coset enumeration and bounded terminal sampling need separate acceptance proofs, as does productive acquisition versus native fallback.

## Remote CPU controls

- Exhausted all 512 binary 3×3 states with identity root: canonical signatures partitioned exactly as brute simultaneous row/column conjugation; multiplicity from automorphism order matched every orbit.
- Exhausted binary rectangular states with duplicated root columns, compared against the full independently enumerated compatible row/column group.
- Actual 3×3 identity-root binary transvection BFS: 168 physical states, 33 representatives, layer counts (1,6,24,51,60,24,2) exactly matched the ordinary append-only oracle. The previous equal-root-row quotient cannot apply at this root. Three reference tests passed. No measured speedup, no GPU execution, no production selector claim. Next derive and test bounded restoration and native/analytic acquisition; replace reference memory estimates with explicit real storage admissions before public dispatch.

## Public count/sample route

The ordinary structural portfolio now offers the combined root-compatible
quotient for matrix actions after the root-row candidate, without removing
any inherited candidate. It is independently eligible for the existing
observed cold/replay selection. One distinct root column or generators
that fix every root row separately do not introduce a different quotient;
the previous row method covers those cases. The full-state archive contract
does not offer this candidate, since unique lifting without materializing
a large orbit has not yet been implemented. This is a contract restriction,
not a proof of mathematical impossibility.

The compulsory storage bound uses the actual matrix dimensions and live
host memory. With nonzero moduli the number of physical states is at most
(max modulus)^(rows × distinct root columns), plus an out-of-domain
start. No division by a group order is made for the upper bound. Mixed
signed-wrap operations use the entire signed-64 alphabet. A non-fitting
finite upper needs a caller lease or observed alternative; table growth
is admitted during the proof and observed remaining work is priced against
the lease. Exact terminal and small penultimate samples stream new
physical states at discovery under the anchor generators, stopping at the
existing output schema's limit rather than enumerating the full orbit.

Controls, remote CPU, independently compared with exact physical layers:
- 3×3 binary transvections, identity root: 168 physical states, 33
  representatives, 198 action applications instead of the 1,008 direct
  applications; exact counts and all physical lifts.
- 4×4 binary transvections, identity root: 20,160 physical states, 908
  representatives, 10,896 versus 241,920 physical action applications;
  every layer count matched (1,12,96,542,2058,5316,7530,4058,541,6).
  Ordinary API completed in 4.740 s in one observed run; standalone physical
  CPU enumeration in the same environment took 5.828 s, with background
  test load. This is not a native GPU speedup, nor a general runtime bound.
- Rectangular 2×4 matrix, duplicate columns, two distinct root rows,
  mixed moduli 0/2/3 and signed-wrap noninvertible operators: 16 states,
  9 representatives, exact all layer lifts. The ordinary API chooses the
  combined quotient and matches counts.

A focused 30-test suite passed. The chief unresolved price is exact
canonization per child; normalized operator orbits and an observed-cost
choice between implicit canonization and finite group maps may reduce it.
No claim of universal polynomial canonization, GPU speed or archive support.

## Exact physical witness memo

An already processed physical state is also evidence of visited quotient
membership. The memo stores only exact physical destination tuples which
have actually passed through the canonical detector, never hashes without
equality or speculative equivalent states. Hit skips canonization, miss
uses the exact general detector. Layer boundaries change the workload:
measure the first forced whole representative expansion, credit each hit
with the actually measured past cost of canonizing that same state
(one-point observational bootstrap estimate), and compare the cumulative
estimated savings against actual lookup and insertion expenses. Stop
optional memo work for the rest of the layer if not positive; reconsider
on the next layer. This is an empirical price decision, not a claimed
speed guarantee or mathematical exclusion. Memory is admitted against
the same table resource inventory. On optional proof storage refusal the
memo is dropped; on mandatory allocation/canonical scratch refusal retry
once without its retained keys. No loss of distance semantics.

On a paired standalone CPU experiment with identical inputs, full
compilation from the same state:
- 3×3 control: 0.0696 → 0.0287 s, 100/198 action destinations avoided a
  repeated canonization.
- 4×4 control: 3.6426 → 2.0766 s, 5,691/10,896 action destinations avoided
  a repeated canonization. Measured memo work 0.04247 s; same-input
  estimated saved canonical cost 1.70735 s. Both traversals returned the
  identical complete layer count vector. Single ordered CPU control,
  not a throughput or GPU scaling claim.
