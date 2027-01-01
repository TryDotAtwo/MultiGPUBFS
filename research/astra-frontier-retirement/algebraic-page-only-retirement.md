# Algebraic-only retirement of whole history pages

A zero-future-arrival certificate is stronger than a consumed
incoming-credit count: it proves no later transition can reach that
physical key, regardless of how many previous occurrences arrived.
Therefore for certified uniform-ring actions an entire sealed page
can be retired without any per-edge credit debit, including when
the ambient cap cannot fit a 64-bit counter. This does not require
the exact incoming occurrence multiplicity ledger of the separate
numeric-credit backend. It still requires exact graph identity,
complete committed expansion depths, and independently drained
frontier, durable archive and lookup leases. Removing a page from
the detector does not authorize reuse of its physical storage.

For each immutable page keep one monotone cursor at the first key
not yet proved impossible in the future. All earlier proofs remain
valid at every later committed depth, even if a later valid cover
is weaker. Test the current witness first; if it is still contained,
no other key needs querying. If excluded, advance the cursor to
the first possible future key. Same-cover repeated checks can
reuse the witness. Each excluded row is inspected only once
after its final exclusion, and no dead prefix is rescanned.

Two optional whole-page certificates were tested:
1. Coordinate differences from an anchor are divisible by their
   exact GCDs. For a membership congruence L(x)=0 mod d, the
   reachable residue coset is contained in L(anchor)+gZ mod d,
   where g=gcd(d, coefficient_i*gcd_difference_i). If g does not
   divide L(anchor), every page key is outside the target image.
2. A correlated affine envelope a+H uses compact difference
   modules per column. Encode each image's congruence homomorphism
   in the uniform ring by scaling row i by q/d_i. The affine
   envelope intersects its kernel iff the negative anchor
   syndrome belongs to the syndrome image F(H). Rectangular
   modular reduction provides the exact membership proof.
For union covers, every component must be excluded. Inconclusive
summaries keep the direct exact cursor scan as fallback. Forced
summary modes are comparison controls; the robust default is scan
without evidence that summary preparation will pay.

The CPU page-capacity reference reserves actual page extents, not
only occupied detector rows. It asks for stronger future certificates
only if exact newly generated distinct keys cannot fit. Physically
leased pages cannot free capacity now and are not probed for that
request. It may use the span first, then the stronger union only for
a remaining shortage, with one distinct operator choosing the
single-image union directly. Output archive lag is explicit.

## Evidence

- 3,600 independent GCD page controls: no false exclusions.
- 450 correlated affine controls, including a page with x0+x1=1
  where independent coordinate GCDs cannot detect the separation.
- 45 random graph controls, two page placement policies, exact
  layers, archive lag and a nonrepresentable numeric-credit case.
- Directed 32-coordinate shift, page extent one, independent
  archive lag: 33 allocated history rows without retirement versus
  exact whole traversal with peak three reserved rows, 30 pages
  retired; no incoming credit counter.
- Constructed 12-coordinate branching filtration, 449 states:
  exact full independent layers. Three page-proof variants had
  identical peak allocation 288 rows and 20 certified retired
  pages. Direct cursor 470 row queries / 0.0031 s query work; GCD
  48 / 0.0029 s including summary; affine 43 / 0.0045 s.
  On a different short-diameter control all variants retired zero
  pages and the summaries added work. No universal summary win.
- Portable C++ membership arithmetic tested 70,000 random terms
  via a wide reference, including full word and composite divisors.
  Wire descriptors independently reproduce exact membership.
- Focused 31-test suite passed.

## Experimental native implementation and admission boundary

The optional CUDA source uses a witness kernel, scans only suffixes
of pages with failed witnesses (atomic minimum of the earliest
possible row), and commits the monotone cursor after the full drain.
The exact signed-word/modular membership code is shared with the
host compiler test, and the Python serializer uses checked ABI
widths and a sentinel for divisor 2^64. The existing GPU library
remains unchanged unless the experimental flag is explicitly set.

Pinned project CUDA 12.9.86 compiler, cudart and CCCL archives were
downloaded to the remote test environment and SHA-256 verified.
On this Debian glibc 2.41 host, the unmodified toolkit fails on
four unused sinpi/cospi exception declarations; a compatibility-only
patch adding noexcept to those four temporary SDK declarations
allowed separate sm_75 compilation of both experimental CUDA
translation units and the GPU fixture, plus sm_120 compilation of both kernels. No project compiler header
was changed. Actual device execution remains unverified.

The existing plain/warp independent segment path can eventually
remove fully retired pages through its drained descriptor remap
(reclaim_empty_hash_segments); shared sorted/hash-batch directories
have additional reference retirement requirements, so must not be
silently admitted. Current/previous frontier references and any
parent/archive/window leases must all be accounted, and cumulative
visited cardinality must not be replaced by live-detector counts.
No automatic GPU route or Rust runtime integration is enabled yet.
