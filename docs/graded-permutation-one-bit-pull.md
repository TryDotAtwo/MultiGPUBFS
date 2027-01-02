# Exact layer retirement in graded permutation domains

For any undirected bipartite graph, the BFS layers from a single root
satisfy
`F[t+1] = N(F[t]) \\ F[t-1]`. An edge joins distances differing by at
most one, and bipartite parity excludes equality. Thus only the preceding
layer can be an already visited neighbor of the current layer.

Store the two parity domains in separate bitmaps, one bit per physical
vertex. Given immutable current parity, independently recompute each
opposite-parity bit: it must have been absent in the old opposite
(previous) layer and have a neighbor in the current layer. This overwrites
the previous plane in place, without a second generation plane or visited
history. This is exact for **undirected bipartite graphs**, including
disconnected ambient domains. It is not justified by mere two-color
metadata or for arbitrary directed graphs.

## A general dense permutation implementation

Remove only positions fixed by every supplied generator. Require distinct
tokens on all active positions, all nonidentity actual rows odd, and the
inverse of every such row present. Duplicate labels and identity loops
do not affect vertex distance. Normalize the root to the identity.
Consecutive lexicographic ranks 2i and 2i+1 differ only by swapping the
last two tokens and have opposite signs. Decode index i with the desired
parity by reading the prefix factoradic digits and choosing the last two
accordingly; encode a neighbor by its ordinary lexicographic rank / 2.
No named graph or cyclic/dihedral normal form is required.

The CUDA candidate owns complete bitmap words. Each warp reads the
old target word, computes a ballot from the immutable opposite plane
(including peer memory when needed), and replaces its word once.
Each active rank has both parity partitions; the actual ordered CUDA
peer matrix and enable calls must succeed before any graph-sized
allocation. All ranks synchronize before advancing parity or freeing
memory. No claim is made for systems without direct peer access.
Ordinary physical ranks are returned for complete terminal/previous
layers up to the caller's capacity. Cancellation is checked at layer
boundaries; an isolated worker must enforce a hard wall-clock deadline
if needed. Sent messages do not measure direct peer load traffic.

The exact arena is 8*ceil(n!/64) bytes before small per-rank label,
counter, sample and context costs. `GradedPermutation.estimate`
accounts for the actual number of words, all immutable rows, the
counter, caller-specified sample capacity and existing context guard.
Unknown/nonreciprocal peer reachability cannot certify a multi-rank
placement. The planner may use one fitting rank; general clique search
is a deferred alternative, not excluded by failure of this check.

## Evidence and economic scope

* C++ rank test: exhaustive permutations of degrees 2..8 and sampled
  degrees 9..20, 166,234 independently checked physical ranks and
  transformed ranks.
* 35 independent deterministic random distinct-permutation graphs
  (including disconnected ambient domains and fixed repeated tokens):
  each exact layer agrees with ordinary visited BFS. Native C++ row
  certification also checks the same actual rows independently.
* Repository Rapaport M2(7,1): all 23 layers, 5,040 states agree.
  M2(15,1) qualifies, while M2(8,1), M2(14,1), M2(15,4), M2(17,1)
  do not qualify for this specific sign certificate.
* M2(15,1): ambient 15! vertices. The arena is 152.23 GiB rather
  than 304.47 GiB for a two-bit arena. Two hypothetical GPUs with
  80 GiB usable each and reciprocal direct peer access satisfy the
  one-bit allocation model, including the existing 64 MiB guard
  and 4096 terminal slots per rank. These are synthetic inventory
  calculations, not allocations on real GPUs.
* CUDA is compiled and linked; actual execution, remote load traffic,
  occupancy and throughput are not measured. The native ABI and host
  capacity proof are an additional, narrowly admitted capacity fallback;
  see the local selector conditions below. Each layer scans half the ambient domain and may
  perform many more rank evaluations than a push traversal; repeated
  small-layer terminal extraction has a cost as well. The one-bit
  representation is an additional capacity option, not evidence of
  a faster BFS. Keep existing measured alternatives and exact fallback.

## Local automatic capacity fallback

The ordinary local session can now discover the grade without an orbit
name, obtain an independent full-domain certificate, and propose the
one-bit allocation only when the summed usable memory is strictly below
the necessary two-bit full-domain floor and no other exact arm survived
ordinary native admission. Full symmetric orbit is independently
certified when conjugates of actual transposition labels under the
actual generator rows connect all active positions. Connected
transpositions generate the full symmetric group; failure of this
sufficient test is not an exclusion. An independent existing exact
reachability proof is also accepted. An explicit arena override,
archive contract, missing native marker, unproved peer topology, or
unavailable capacity retains the old paths. Peer discovery is skipped
when one rank can hold the exact arena, and the C++ backend rechecks
actual access before allocation.

One-bit output uses ordinary lexicographic physical ranks, not dihedral
ring ranks; the host checks the precise allocation and word boundaries
before returning its distinct receipt. It does not claim a layer clock
or a measurement of direct peer loads. The ordinary selector fallback
has speed status UNVERIFIED. This is not a general automatic post-run
recovery yet; an admitted alternative whose eventual capacity is
insufficient is a separate potential opportunity. External distributed
worker topology is not admitted by this local direct-peer backend.
