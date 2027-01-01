# Certified commutation in joined independent components (Jan 1 22:29 UTC)

## Choice and boundary

The observed cost of a pure synchronized independent component is still explicit
generation of every local state by every distinct move. Operators may commute
even when their support components overlap and some maps are noninvertible.
We use the existing closed local map identities/aliases rather than buy all
pairwise composition proofs. The alternative is ordinary local closure;
more expensive candidate certificates require separate price/evidence. The
admission doesn't depend on graph name, alphabet size, device or benchmark
shape. A single move has no possible pruning. No mask is allocated if no
independent pair is certified. An optional structural proof retains its
existing lease and conservative live-memory checks. Actual pending awake
applications in a committed layer are known; no forecast of future masks,
GPGPU speed or probability is invented. A physical-state layer/archive contract
is required: path counts, label multiplicities, arbitrary label-changing
quotients and native GPU paths are not modified.

## Proof

Let each label denote a total deterministic map on a closed physical domain.
Choose any fixed total order. Let I(g) contain only distinct labels h such
that g and h commute on the domain (symmetric relation). For a word's sleep
mask F, its allowed extension g is not in F, and its next mask is
(F union {h: h<g}) intersect I(g). Thus if h is asleep, some earlier larger
label can be crossed by h, including all intervening letters commuting with
h, yielding a lexicographically smaller word of the same length and endpoint.
For any vertex choose its lexicographically least shortest word. Every
prefix is itself lexicographically least among shortest paths to that
prefix's endpoint; otherwise its replacement shortens the word or makes it
lexicographically smaller. No letter of such a word can be asleep.

In layer traversal the mask stored for a newly reached physical state is the
intersection of every generated arrival mask at that same depth. The update
is monotone under set inclusion, so by induction the stored mask is a
subset of the mask of the least shortest word to that state. All of that
word's extensions remain admitted. A later-depth arrival cannot be a
prefix of a shortest word; discarding it is safe. Every generated edge is
real, so neither distance underestimation nor extra vertices can occur.
Exactly the same distance layers and distinct physical states result,
independently of arrival order. No claim is made for arbitrary first/union
merge or equal-cost path multiplicity.

For factor maps, g and h commute if the corresponding maps commute in every
factor. Identity, or the same immutable local map object, is a sufficient
certificate. For a factor, mark A of all nonidentity labels and C(g) of
labels sharing g's nonidentity map object; for active g, the only unresolved
labels in this factor are A minus C(g). OR these conflict masks across factors;
take their complement, omit g. This uses existing map classes with no
pairwise composition scans, and may omit genuine additional commuting pairs.
The separate composition checker verifies every local input; it is not
automatically bought by the selector. Classical prior art:
[Wehrle and Helmert 2012](https://ai.dmi.unibas.ch/papers/wehrle-helmert-icaps2012.pdf#page=6)
and [Alkhazraji and Wehrle et al., 2016, Sleep Sets Meet Duplicate Elimination](https://ai.dmi.unibas.ch/papers/alkhazraji-wehrle-socs2016.pdf#page=3).
This is an implementation of established partial-order reduction, not a claim
to invent sleep sets.

## CPU evidence

Matched ordinary open_session on independent synchronized components with
shared noninvertible resets and sign changes; same exact previous module
blob 74f64cd014c874ac8c55ed16bdb30375c8992d62 from parent 8dfce902. For the
baseline only that compiler was substituted into the current otherwise
identical API, adding the equivalent new report counter. Fresh processes,
same graph/start/output, one observation per row, full call including
selector/prepare. All layer counts match. Peak RSS in KiB.

| Active labels of large component | Parent sec | New sec | Parent RSS | New RSS | Parent label applications | New |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .163568 | .162421 | 29848 | 29892 | 165 | 67 |
| 12 | .216295 | .122818 | 30548 | 30696 | 49164 | 8202 |
| 16 | 1.735295 | .488206 | 44120 | 45048 | 1048592 | 131086 |

Additional independent two-state second-component cost is two applications.
The largest paired control is 131074 states, 18 layer counts, ~3.55x full
CPU call, ~8x large-component applications; slightly higher RSS. An initial
small case with frequent host-inventory refreshes regressed, so the
implementation charges actual table growth and refreshes at concrete
persistent growth instead. A commuting binary translation control was
instead selected by the existing analytic translation route under public API;
do not infer the new path won that competition. New route is already limited
to the optional joined component under the ordinary exact structural
portfolio. No GPU or remote cluster performance accepted.

Tests compare complete physical layer sets against an independent full
enumerator: 320 varied deterministic factor maps, 136 two-label
two-state/two-factor cases, overlapping translations, reordered labels, plus
an ordinary API archive of noninvertible shared actions. Both partial alias
and full composition certificates are checked against explicit compositions.
