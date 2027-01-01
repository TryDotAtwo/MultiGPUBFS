# Incoming credits for physical matrix operators

For exact detector retirement it is enough to prove a uniform cap U
on the number of incoming labeled edge occurrences to any reachable
state; a cap need not equal the reachable indegree. Each occurrence
must be accounted exactly once. Retire a detector key only after a
committed drain reduces its remaining credit to zero. Overestimation
may retain keys but cannot retire early. Repeated labels are not
deduplicated for this certificate.

A permutation label is a bijection of its physical multiset domain;
U is the number of labels. For matrix multiplication in a uniform
residue ring Z/q, each nonempty fiber has cardinality equal to the
kernel. For matrices with c columns, the fiber count is kernel_size^c.
The exact kernel count is obtained by unimodular row and column
operations modulo q; diagonal divisors need not be Smith-ordered.
Each nondivisible elimination uses a Bezout two-row or two-column
matrix of determinant one, decreasing a positive pivot. Clear the
isolated row and column and recurse. A diagonal entry d has gcd(d,q)
solutions to dx=0, including q solutions for d=0. No factorization
or floating-point rank test is needed.

The existing physical action wraps the signed sum to 64 bits before
modulus. On the word ring Z/(2^64) this is exact linear arithmetic.
For positive q dividing 2^64, reduction after wrap is also the exact
linear residue action. For other q, certify no wrap on the source
interval using signed per-row minimum and maximum. Otherwise count
the possible signed word residues mapping to an output entry: at most
ceil(2^64/q). Multiply the word-ring kernel count by this output-fiber
bound per dimension. This may be loose yet sound.

If every modulus is positive, post-action states are contained in
[0,M) where M is their maximum; each residue modulo q has at most
ceil(M/q) preimages in that interval. If some modulus is zero, use the
whole signed word space. A root outside the post-action domain may add
at most one incoming edge occurrence per label. Combine labeled upper
bounds, each capped also by the source domain cardinality. If the
counter representation cannot hold the resulting sum, decline early
instead of treating a saturation marker as a true bound.

720 direct small prime/composite-ring kernel controls, 90 random mixed
modulus/exceptional-root signed-wrap physical domain controls, duplicate
label and word-ring controls passed. Existing directed frontier-credit
reference tests also pass (7 test functions). This is a mathematical
certificate and executable CPU reference, not an enabled GPU backend.

## Native interface audit and next step

The ordinary dense generic route kernel enumerates each valid
(parent-position,label) once, reserving one output route row. Sorting
origins reorders, rather than deduplicating, the rows. The distributed
native round vote rejects/retries an invalid source attempt before
owner acceptance/exchange; successful dense-route rounds can therefore
supply the occurrence ledger, subject to full end-to-end verification.
Do not infer this for compact, sorted-owner, or other transport modes
without their separate proof of multiplicity and retry semantics.

Current accept_rolling discards duplicates including transient pending
claims, so it cannot decrement an existing persistent row credit
correctly inside the same duplicate branch. A safe initial two-pass
route admits/materializes exact states, then after all owner lanes have
drained, initializes credits for new rows and looks up each valid
incoming occurrence against final persistent keys. Credit-zero detector
removal must be delayed until the complete drain. Frontier and archive
leases remain independent: never reuse a row read by a pending expansion
or archive. Three fixed rolling banks cannot generally represent sparse
retirement in directed graphs; a paged or free-list arena is a separate
storage candidate. Actual GPU correctness, duplicate-heavy contention,
network retry and complete-result cost remain untested. Do not expose
this as a production selector route before those checks.
