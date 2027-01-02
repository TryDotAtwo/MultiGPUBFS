# General shared affine macro states, exact word counts and priority

The parity suffix construction extends to any number of distinct
invertible shared affine maps. Search the macro graph of (inverse
prefix affine map, conjugate union, shared-step parity) in BFS
order. Equal macro states reached by longer shared words are
dominated, for exact-length suffix existence only. Keep the minimum
shared depth; repeated or distinct original shared labels retain
their IDs in the actual word stream. A depth-limited macro search is
complete for every suffix within that length bound.

Counting cannot merge by union alone. For a particular shared word,
the inverse prefix affine map and **multiset of conjugated gap
catalogues** determine every coefficient of the character-resolvent
product. At each shared depth merge equal such macro states by summing
the numbers of original shared words. Transition weights include
the exact multiplicity of labels inducing the same affine map.
Each resulting character count is multiplied by its macro state's
weight. This counts repetitions, arbitrary shared order and all
translation-gap placements, and never uses nearest-distance dominance
for counts. If the optional factored row upper loses its strict
advantage over the entire finite-state length table, decline this
count proposal, not the exact stream.

For a general shared group, there is a useful cheap upper bound
before acquiring its closure. In homogeneous GF(2) coordinates let
H=sum im(A_i-I), and K=intersection ker(A_i-I) for actual shared maps.
Every generated map fixes K pointwise and differs from identity by
a map with image contained in H (H is invariant). Thus a group element
is determined by an element of Hom(V/K,H), giving the cardinality
upper bound 2^(dim H * codim K). If this bound is already too large
to prove a strict improvement relative to the certified physical
orbit lower bound, defer the acquisition. Otherwise close the actual
finite augmented group, compute distinct translation conjugate
catalogue sets C, and bound parity macro states by
2 * |G| * 2^(|C|-1), since the root catalogue is always present.
The selector offers the method early only if this proved bound is
strictly smaller than the physical orbit lower bound. It is a
structural row bound, not a claim of universally faster time.
The original single-map order certificate remains the cheaper first
offer; proof refusal retains all previous routes and exact fallback.

70 new random multi-shared affine counts compared all lengths 0..4
to an independent labelled-word DP; 60 new random multi-shared
window controls compare all arbitrary start suffix feasibility and
every returned original labelled word. 45 related regression tests
passed; additional focused tests cover unreachable and length domain.

Large independent CPU control: dense hidden binary matrix with 2^30
reachable states, two distinct shared maps. The group acquisition
certifies image rank 2, common fixed codimension 3, group upper 64,
actual group 24, 3 conjugate catalogues, parity macro upper 192.
Public auto yields d_min=2, 18 suffix profiles, 30 count macro states,
exact histogram (2,6,368) at lengths 2,3,4, and one valid path
(max_paths=1, INCOMPLETE) in 1.100 s CPU. Independent explicit compact
labelled-word DP through depth 4 visited 1/31/466/4526/31931 endpoint
sets at each depth and matched every count. No physical GPU run.
