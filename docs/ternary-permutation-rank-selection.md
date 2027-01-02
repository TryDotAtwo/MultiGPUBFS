# Exact rank arithmetic and negative alternative results

The exact multiset lexicographic rank is unchanged. If all active symbols
are distinct, ordinary factorial digits suffice: unrank by selecting the
indexed remaining set bit; rank by popcount of remaining lower labels.
There is no need to evaluate proportional multiset blocks in this case.
The native ternary codec selects this representation from the actual
multiplicity chart, not a graph name.

For repeated labels, another exact construction is available. At a
suffix of length m with M arrangements, each cumulative multiplicity c
has boundary M*c/m, which is an integer for an actual prefix of symbol
classes. The next label therefore contains occurrence
floor(rank*m/M) in the sorted remaining multiset. The quotient is exact
even near uint64 overflow: compare the widened integer products in a
binary search. A float approximation of this bounded occurrence can
also be corrected by the exact inequalities
M*t <= rank*m < M*(t+1). No approximate value ever determines the
returned rank. A second alternative computes cumulative multiplicities
from binary count planes and popcount, then searches their boundaries.

Both repeated-label alternatives are retained separately as research
reference code, **not selected in the native kernel**. Their CPU
work/timing tradeoff did not establish a robust advantage, and there
is no comparable physical CUDA observation. Fewer block evaluations
alone do not prove lower latency or better occupancy.

## Matched checks

310,787 independently checked rank/action controls across degrees
2..20, including fully enumerated distinct permutations to degree 8,
and 100,000 independent widened-product occurrence checks covering
the full uint64 range. The certified scaled decoder also matches the
ordinary rank on the multiset controls. The CUDA library was rebuilt.

The generic benchmark reads the chart's real multiplicities and
action rows. On 100,000 uniformly sampled physical ranks, 300,000
labelled edges are checked against the previous codec:

- M2(14,1): old decode evaluates 10,500,000 proportional blocks;
  direct factorial decoding evaluates none. Representative matched
  CPU runs old 0.152–0.162 seconds, distinct codec 0.109–0.136 seconds.
- M2(15,1): old 12,000,000 proportional block evaluations; distinct
  factorial decoding none. Representative CPU old 0.166–0.190,
  distinct 0.121–0.134 seconds.
- M2(15,4): old 11,400,000 blocks; bit-plane alternative
  8,173,528 boundary evaluations but its matched CPU combinations
  were slower. The certified occurrence/scan combination varied
  across paired CPU runs, so the repeated-label baseline remains.

These are CPU timings of rank decode and all supplied label encodes
only, not the full BFS, CUDA timing, GPU speedup or physical memory
peak. The benchmark source is `tests/ternary_rank_codec_benchmark.cpp`;
the nonselected research alternatives are separate in
`tests/ternary_rank_plane_reference.hpp`.
