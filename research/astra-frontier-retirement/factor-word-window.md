# Multiplicity-preserving exact bounded walks, with synchronized factors

## Two exact decompositions, one shared implementation

Let each original label act as a total deterministic product of
certified local maps. For a fixed length l and fixed cut k, define
F_k(x) as the count of original prefix words of length k taking the
root to point x. Define R_s(Q,t) as the count of original suffix
words of length s whose exact inverse image of target t is rectangle
Q. Total deterministic component maps preserve these rectangles
under inverse image, even when noninjective and noncommuting.

    count(l,t) = sum_Q R_(l-k)(Q,t) * sum_(x in Q) F_k(x).

Each actual original word has exactly one prefix/suffix at the chosen
cut. Overlapping rectangles correspond to distinct suffix words;
**never** use nearest-only containment dominance for these counts.
Only exact equality of rectangles can share a table entry, while
counts and predecessor links preserve every original label alias.
The reverse dictionary shares one rectangle geometry across targets
but keeps separate exact target counts. Identity labels are genuine
unit-length loops, not discarded.

For certified cross-commuting alphabets A and B, each original word
instead has unique A and B subsequences and their interleaving.
Within either alphabet labels need not commute. Put all identity
aliases in A. Build prefix tables with A only, inverse suffix tables
with B only (the previously checked B inverse entries are reused).
Then for every total l,

    count(l,t) = sum_(k=0..l) choose(l,k)
                  * sum_Q R^B_(l-k)(Q,t) * sum_(x in Q) F^A_k(x).

The binomial factor is used only for the disjoint, cross-commuting
alphabet decomposition, never for the ordinary time cut. It counts
each distinct interleaving exactly, because original label sets
are disjoint. All counts use arbitrary precision integers.

Reuse the nearest certificate and its actual inverse tables; there
is no repeated factor compilation. A completed opposite orbit also
gives an exact lower length bound: if the reverse B orbit is closed,
min d_A(x) over observed meeting points is the least A length to
any meeting (undiscovered A points necessarily have greater depth).
Symmetrically for B given a closed forward orbit. A partial
opposite orbit gives no positive bound. Thus no need to construct
A levels >max_length-min_B, nor B levels >max_length-min_A.
This is not an estimate from the selected shortest witness.

## Selection, counting, and lazy output

For the general word decomposition build one cut per length by
actual frontier cardinalities and observed accounted work of the
prior expansion in that direction. No forced half-length cut or
guessed probabilities. Empty complete reverse layers certify all
longer suffix layers empty. For each length cut compare the actual
concrete point/rectangle scan geometry with building/reusing
point posting indexes and querying the actual masks. Union allowed
local value postings, intersect across factors, then sum the exact
point weights; complement unions are legal for concrete points.
The joins store matching bitsets, not all path pairs.

Parent links record one edge per distinct effective transition and
its original label alias list. Lazily produce the original prefix
and suffix words, or their exact shuffles, only as requested by
the output writer. This preserves duplicate action IDs, loops,
target IDs, exact integer length counts, path/byte/length limits,
cancellation and ordinary exact fallback. A proof acquisition
refusal is not an unreachable result. Host admission checks
actual table/list growth and arbitrary precision counts. Accounted
operation cap is a bounded materialized forward DP's Cartesian
map-read geometry; it is not a calibrated runtime or a universal
speed guarantee.

## Verified CPU evidence

- 60 arbitrary finite componentwise action catalogues, independently
  enumerated all original words up to the requested bound. Every
  exact count and every emitted (word,target ID) matched. All 60
  admitted under the production work lease. Additional direct
  reverse-table control explicitly retains two unequal nested
  rectangles at the same length and counts both original labels.
- Fully synchronized noncommuting one-hot matrix graph with
  6,685,349,671 reachable states. Five original labels including
  rotation/reset and two identity labels. Independent exact local
  tuple DP confirms **2,792,015,328** original words at lengths
  5..15; public max_paths=5 emits exactly five distinct valid words
  and preserves the full count. 168 forward length entries, 4
  reverse rectangle entries, 417+3 transition applications,
  7,296 counted operations; public CPU 3.26 s including selection.
- Fully shared S3xS3 group example: 236,196 reachable vertices,
  d_min=10, lengths 10..12. Independent separate group word DP
  confirms **13,722,048** words. Initial full-depth split used
  2,195+2,195 length entries. Both completed opposite orbit
  certificates prove min_A=min_B=5; exact cut bounds now use only
  7 levels per side, 980+980 entries, 91,402 rather than 249,846
  counted operations. Same public count, five output words,
  actual CPU 0.0916 s on the updated test.
- 48 related regression tests green, covering previous nearest,
  rectangular meeting, moving separator and labelled-window
  contracts. New explicit public length/output-cap tests are
  included. No physical GPU available; no new rental.

Next: the two commuting alphabets may also yield an exact full
layer histogram if their independently enumerated root orbits
have trivial intersection (reversible case). More generally their
overlap is a finite free transport on the product of the two
orbit sets; investigate its exact quotient and min-plus
distance profiles, rather than enumerating the Cartesian product.
