# Exact closed-form adjacent rank edits with repeated symbols

The previous factoradic edit handled distinct permutation suffixes.
A multiset rank has value-dependent radix weights: treating repeated
symbols as distinct would be incorrect. Instead consider the remaining
word immediately before the adjacent pair a,b, and let c_x be its
multiplicities, m their sum, M=m!/prod(c_x!), and L_x=sum_{t<x} c_t.
For a<b, old two-symbol rank contribution is

  M L_a/m + (M c_a/m)(L_b-1)/(m-1)

and the new contribution is

  M L_b/m + (M c_b/m)L_a/(m-1).

The difference is the exact integer

  delta = M ((m-1)(L_b-L_a) + c_b L_a - c_a(L_b-1)) / (m(m-1)).

The remaining suffix after the pair is identical. Earlier prefixes
and their multiplicities are unchanged; add delta for a<b, subtract
for a>b, equal symbols have zero effect. This applies to any actual
adjacent pair under any proved multiset coordinate chart. Native
multiplicities use four-bit fields totaling at most 15; the numerator
fits uint64 (at most 15!*15^2). Use the nibble prefix sum and divide the
multinomial only by actual repeated-symbol factorials.

In the existing dihedral multiset chart preserve the real anchor frame:
exclude both singleton anchor slots, and the third singleton in the
antipodal case. A certified adjacent crossing becomes adjacent slots in
the actual canonical frame or falls back. Recover suffix counts from
the cheaper counted read of prefix or suffix, reusing already-read
pair symbols. Nonzero edits are admitted only when actual compulsory
token reads are strictly fewer than the full-rank path; the formula
also uses fewer rank divisions. That is structural work evidence,
not a GPU speed prediction. Keep the exact full-rank fallback for
every excluded or inconclusive edge. The existing decoded ring is
shared; distinct ring/blocked codec behavior is unchanged.

Negotiate a separate native multiset rank-edit ABI. Offer the same
admitted arena with direct on/off as a matched choice, preserve caller
override and verify actual enabled setting on the loaded worker.
No fixed geometric phase fraction is asserted for the variable
anchor/word conditions.

## Verified CPU and compile evidence (not a GPU run)

- Standalone independent physical rank oracle: 782,016 edges across
  arbitrary repeated alphabets, exhaustive small words and sampled
  N=6..17, including 18,645 admitted antipodal cases.
  496,454 direct admitted edges matched exact independently ranked
  physical endpoints (376,898 nonzero). Counted token reads on all
  nonzero accepted edits 1,580,159 vs 3,669,312 full-rank token reads.
- Sample of the benchmark alphabet for Rapaport M2(15,4), 4096 shuffled
  physical states with 11 singleton labels and four copies of the
  twelfth. 61,440 cyclic adjacent edges checked; 45,630 admitted direct
  (74.27%), including 42,051 nonzero. Actual accepted nonzero token
  reads 200,629 vs 504,612 (2.52x fewer token reads).
  This is a reproducible sample of eligible physical states, NOT
  frontier distribution, full BFS cost or throughput.
- Actual unchanged Rapaport M2(15,4) graph has 54,486,432,000 vertices;
  native key-info loaded both distinct and multiset ABI markers, and
  the ordinary request offered a matched direct/decoded variant.
  M2(14,4) also receives the multiset offer; original distinct M2(14,1)
  remains eligible.
- 79 Python orbit/selector controls and 33 related local/cluster
  selection controls passed. Standalone native-contract C++ oracle
  added. Actual CUDA library rebuilt and linked (sm86); Rust CLI
  rebuilt. No physical GPU execution or rental. Speed UNVERIFIED.
  CUDA SHA256 91448967b25426243b104a82f51b5abf9969cc46d35f892e748d49359ac9c251;
  CLI SHA256 7069db6b0bf1d3fcab77c79e0e8b9bc1b19a84d59d1dc4e282c5d28fa8db1b65.
