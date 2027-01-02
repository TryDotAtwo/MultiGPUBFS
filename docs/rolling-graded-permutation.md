# Exact rolling history for directed graded graphs

Let every directed edge admit a directed reverse path of length at most
\(K\), and let the graph admit an exact cyclic grade
\(g(v)\in\mathbb Z/m\) which increases by one along each edge, with
\(m\ge 2\). Write \(L_t\) for the exact distance layer from the root.
If a neighbor of \(L_t\) was previously discovered at depth \(s\le t\),
then \(s\equiv t+1\pmod m\) and \(t\le s+K\), by the reverse witness.
Thus \(s=t+1-jm\) with \(1\le j\le J=\lfloor(K+1)/m\rfloor\).
No earlier same-grade layer can block a new discovery. Retaining precisely
these \(J\) layers suffices; it does not require the reverse edge itself.
A new layer's grade is distinct from the previous frontier grade.

For a distinct-symbol permutation action, remove actual identities and
duplicates. If every remaining action is odd, parity of the permutation
relative to the root is such a grade (m=2). The actual inverse action is
computed independently of the labels. If it is offered as a label, its
reverse witness has length one; otherwise a positive power of the label
has length order(label)-1. Use the maximum witnessed length, not a graph
name or known benchmark histogram. This upper bound is not necessarily
the smallest possible reverse radius.

Each grade's plane keeps neutral digit 0 and J cyclic age digits. The
current source plane is immutable; the other grade is the destination.
A target digit that is nonzero blocks discovery; clear it only when it
equals the slot being reused, preserving all other live ages. A neutral
target tests incoming neighbors by actual inverse actions against the
current source digit. The slot for layer t is 1+floor(t/m) mod J. Stop on
an empty new layer, or when an independently certified full domain has
been exhausted. An arena size is not a proof of reachability.

CUDA parity implementation packs the largest integer number w of digits
such that (J+1)^w <= 2^32 into each uint32 word. A full warp owns the
destination word, preserving old live digits and accumulating new
discoveries. For each grade of n!/2 states, exact arena allocation is
4*ceil((n!/2)/w) bytes; sum over two grades and charge all actual
immutable rows, sample buffers, counters and context headroom. J=2 gives
20 digits/word (1.6 bits/state before padding); for J>=3 capacity can be
less attractive. The normal selector considers this arm only after
ordinary alternatives refuse, with an independent full-orbit certificate
and the same necessary two-bit admission bound as other capacity arms.
After a witnessed ordinary memory stop, a partial-orbit plan can also be
considered if the full representation fits actual live resources; its
result must preserve the old exact prefix. No archive mode or explicit
memory override is changed. Direct peer access is independently required
for every participating ordered pair, but remote atomics are unnecessary.
Finite execution uses cooperative pure-pull chunk accounting.

The parity grade, inverse witnesses, exact radius, packing width and
owner cuts are independently checked in the native implementation.
The independent reference tests compare exact sets, not just histogram
counts, for directed permutations and arbitrary grade-advancing
bijections, including non-full orbits. CUDA compilation and native
pre-device refusal tests are evidence of build and ABI correctness only.
No physical GPU performance, allocation or throughput is asserted.

## Rooted affine ideal charts

The same construction extends to the verified rooted affine ideal-box
chart with an additive cyclic character. The character determines a
factor-free rank in each equal-size class; the rank does not imply that
the rooted reachable component fills the box. For label A and grade
period m, every identity power of A has exponent divisible by m. Find
the order of B=A^m up to a capacity-derived maximum J, using exact
baby-step/giant-step collisions of canonical effective affine maps on the
admitted box. On a coordinate ideal d_i Z/qZ, comparing action columns
multiplied by d_i and the translation compares the entire actual map,
not a nominal coefficient matrix. A collision yields a candidate k;
verify B^k=I on the whole box. If the first collision is not an identity,
B is not invertible on that box, so it admits no positive identity power.
The bounded search doubles its horizon, with sqrt(horizon) baby keys,
live host-memory admission and the existing proof deadline. This finds
a minimal witnessed same-label return length mk-1; other positive
return words may be shorter and are not ruled out. Actual grade-two
direct inverses retain their one-step witness.

The maximum useful history is calculated from the actual aggregate
available owner words after fixed rows, count/sample storage and
context guard. If at least w digits per word are required, the largest
admitted color count c satisfies c^w <= 2^32. J=c-1. The candidate is
then independently admitted against real owner cuts and peer links.
No arbitrary search bound is introduced. Native code independently
checks each positive witness and the exact maximum history before
allocating; parity and affine backends share the radix helpers and
finite deadline machinery. The one-bit affine arm remains first when
short positive witnesses already suffice.
