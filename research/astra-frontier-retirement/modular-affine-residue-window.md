# Exact-length labelled windows over finite residue ideals

For any fixed shared subsequence, a translation word is possible
iff its conjugated vectors can be placed in the corresponding
gaps. The directed word metric on their union suffices for
nearest distance, but exact length requires more than a lower
bound. Choose m as the smallest order of an actual literal
translation label (including order-one identity labels). The
order divides the common modulus q. Augment each conjugated
translation with raw coordinate q/m in Z/qZ; its value records the
word length modulo m. For an exact translation length t, query
the directed minimum to the residual with extra coordinate
(q/m)*(t mod m). Existence holds iff the returned minimum is at
most t. Necessity is immediate. For sufficiency pad m copies
of the actual literal translation of order m, assigned to its
eligible gap. The extra coordinate may be omitted if m=1.
Different translation orders need not divide one another.

Search suffix macro states (inverse affine prefix, union of
conjugates, shared depth residue modulo m) in BFS order. A shorter
shared word with the same macro state and residue leaves strictly
more translation slots by a multiple of m, hence dominates all
later copies for exact existence, not for counts. Then a labelled
DFS over actual transition maps uses exact suffix feasibility.
Duplicate maps share only evaluation; original labels and target
IDs are emitted separately. The optional live cache may be
discarded without changing semantics.

This is integrated into the ordinary public modular window
selector. Early priority requires the actual shared-group macro
bound times m to be strictly below the physical reachable lower
bound. It does not predict throughput. Exact word total is not
claimed by this new modular stream; the independent binary
counter remains available on binary inputs.

Six small modulus/ideal controls checked all original words in
the requested windows; a separate mixed ideal test used q=12,
orders 6,3,4 (m=3 does not divide 4), all initial suffix states,
and the m=1 identity case. 20 related regression tests plus
3 final focused tests passed.

On the 46,221,064,723,759,104-state q=12 control the independently
verified far target has nearest distance 160. The ordinary public
API with extra_steps=2, max_paths=1, max_seconds=30 selected the
modular suffix stream: 11 profiles, six metrics, padding order 6,
one replay-verified length-160 path in 2.206 s CPU. Status was
INCOMPLETE/PATH_LIMIT, as requested, not complete enumeration.
No physical GPU measurement was made.
