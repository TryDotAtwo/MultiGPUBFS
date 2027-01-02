# Compact proof lifetimes and exact streaming rank agreement

The previous compact rooted host allowance summed discovery scratch,
wire/receipt/report copies, sparse program arrays and ideal upload
scratch even though their lifetimes differed. More importantly, the
rank agreement read **all** peer JSON descriptors into a vector, so
a large rooted receipt was materialized once per rank on each rank
before any CUDA allocation.

The new rank-agreement path serializes the local descriptor by
reference and reads then checks one exact peer Value at a time.
Equality to the local descriptor is equivalent to pairwise equality
of all descriptors; no hash substitutes for Value equality. The
failure message identifies the first observed unequal field without
copying entire wire programs. All peer records are still checked,
and rank-ordered local failures precede descriptor mismatches as
before. Same-node device checks keep only the required identity
pairs. Retained descriptor storage is now independent of world size.

Inside arena setup the already verified host receipt is moved into
the configuration Value for agreement and restored afterwards;
it is not cloned. The configuration descriptor is dropped before
device construction. The verified host codec itself is transferred
into the device object, so normalized ideal upload arrays do not
coexist with a second full host program. Terminal report assembly
moves the memory Value rather than cloning it again, and serializes
JSON directly into the same temporary file before atomic publication.

The original rooted wire, program digest, native device arrays,
all original labels, and label alias semantics are unchanged.
Dependency lists, coefficient scratch and label-length arrays
are freed when no longer used. Ideal adjacency counts are acquired
exactly and each adjacency vector is reserved to its actual extent.
The reduction pass sorts exact wire slices and keeps the first
representative of each identical nonidentity label, then restores
the original route order. The hex string is moved into the receipt.

Host admission now uses separate conservative proof-specific phase
allowances: discovery/wire/ideal propagation, primitive construction,
receipt construction, rank/report copies, and optional normalized
device upload. The report phase retains the metadata allowance and
three hex copies (local descriptor, one serialized peer record and
its parsed Value); these are not summed with already freed discovery
or upload arrays. The historical 65,536-byte legacy program allowance
is unchanged; unavailable live host memory is not assumed to exist.
This is explicit proof workspace accounting, not a claim that the
entire process, allocator overhead, graph data, or GPU peak is bounded
by that legacy allowance.

## Verified controls

All 18 packed-codec Rust tests passed, including the new wide q=12
two-column control: unknown headroom now admits the 64-byte uniform
sparse rooted key, with identical receipt and generator geometry to
ample headroom, and every sampled physical transition matches. A
zero explicit host allowance still refuses. Three CPU host agreement
tests passed, including eight ranks with 64 KiB descriptors, an
actual differing descriptor and a later rank failure; failure
precedence and timeout/stale-record behavior were retained.

The actual CUDA-linked host planner on synthetic usable 2 GiB/rank
inventory, q=12 count64 (132 original entries, 128 labels), now
admits the uniform sparse baseline on all 1/2/3/5 rank controls
where it previously returned HOST_MEMORY_UNVERIFIED. Its admitted
default capacity exactly matches the earlier conditional geometry
(6,931,739 / 6,931,558 / 6,935,653 / 6,948,725 per rank).
The variable-ideal baseline still lacks host admission and remains
conditionally compared, not falsely admitted. The new 32-byte chart
continues to admit and win the same default-capacity decision.
The q=12 count32 all-rank comparison also continues to pass.
No physical GPU allocation or measured device speedup is claimed.
