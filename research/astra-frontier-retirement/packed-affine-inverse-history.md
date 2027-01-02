# Prove exact rolling history in the represented affine hull

2027-01-02. The native packed HASH traversal used to test inverse
closure on the *ambient physical generators*. This was sufficient, but
not necessary: a singular physical matrix can act bijectively on the
rooted invariant hull, and generator labels can differ only on a
frozen physical component. The already-certified packed coordinate
map is injective on reachable states and preserves every labelled
successor. It is the appropriate object for the lifetime proof.

Let F_g(z)=A_g z+b_g on the represented invariant residue module.
If for every original label g there is an original label h with
A_h=A_g^{-1} and b_h=-A_g^{-1}b_g, every reachable edge has an
opposite edge. Hence along an edge from BFS layer d the opposite
distance differs by at most one. Earlier than d-1 can never be
revisited by that expansion. Three-bank exact history is sound:
previous, current and new layer. No claim that the full hull is
reachable is used. Failure of this sufficient certificate does not
rule out reversibility on a smaller reachable domain or longer
return words.

## Algebra and implementation

The inverse computation works over Z/mZ, including composite m.
If the remaining pivot column of an invertible matrix contains no
unit entry, its entries still generate the unit ideal. For two
column values a,b, an integer Bezout pair s,t with sa+tb=d=gcd(a,b)
gives a unimodular row transformation with rows (s,t) and
(-b/d,a/d). This produces pivot d and zero below without changing
invertibility. Repeating gives a unit pivot exactly when the
column generates the unit ideal modulo m; scale it by its unit
inverse, eliminate and continue. The inverse is canonical modulo
m and does not require factoring m. Arithmetic uses signed i128
before reduction rather than physical signed-word wrapping.

Sort indexes to the original affine maps, merge duplicate labels
only for this proof, group equal linear parts, compute an inverse
at most once per distinct nonidentity matrix, and look up the
complete inverse affine map including translation. Translation-only
groups use direct negation. This avoids quadratic pairwise dense
matrix composition. Storage is O(G+r^2), not a second copy of all
G matrix programs; inversion uses fallible scratch allocation.
A resource-unavailable proof is not a refutation. The already
valid direct permutation check is retained, and the old physical
closure route remains available if the affine proof is unavailable.
A failed closure leaves exact full history.

Native graph-plan can now choose three rolling banks for a packed
codec whose physical inverse-closure test fails. Each rank repeats
the proof against its actual native program before allocating or
retiring a bank; the coordinator's assertion alone is insufficient.
Explicit full history and cold-history/path contracts stay separate.
The native plan and actual rank execution receipts record the
proof type; Python requires consistent three-bank geometry and
proof type on all ranks. No changes to state keys, labels, transitions,
wire digest or output. Older native workers retain the old path.

## Evidence and physical acceptance

Independent exhaustive 2x2 matrix checks for moduli 2 through 10
compare this modular inverse algorithm with the determinant/unit
criterion and both exact products. Composite-ring examples have
no unit individual pivot but a unit ideal; wrong translations and
singular matrices must refuse. A compiled native packed control
with singular ambient matrix, two translations modulo 97 and a
fixed anchor matches all 49 original BFS layers independently with
only previous/current sets retained; the missing inverse-label
control does not certify rolling history.

The actual native CUDA-linked graph-plan on synthetic 4 GiB/rank
with 2 GiB reserve admitted both full and rolling shapes for a
singular-ambient translation over the prime 2,147,483,647.
The latter has rigorously known layer width at most two, while
its entire reachable orbit has 2,147,483,647 states. Under the
tested 1/2/3/5 rank resources the full-history capacity is less
than the orbit even with perfectly balanced ownership; the
rolling per-layer capacity greatly exceeds the required two rows
under arbitrary skew. This is a lifetime/capacity distinction,
not measured end-to-end traversal speed. The test isolates the
packed native route, not a claim the ordinary selector should
prefer it to possible analytic alternatives.

| Ranks | Full-history capacity/rank | Rolling capacity/layer/rank | Rolling planned device bytes/rank |
|---:|---:|---:|---:|
|1|65,821,685|22,369,621|2,079,005,676|
|2|65,821,681|22,369,621|2,079,005,729|
|3|66,032,515|22,369,621|2,075,510,569|
|5|66,138,435|22,369,621|2,073,762,953|

The explicit full-history setting produced one bank for all four
configurations; removal of the inverse label also produced one bank.
Other actual native-plan admissions: a nonidentity matrix (48
reachable states, 25 layers, largest 2) with affine maps 2z+1 and
49z+48 modulo 97; a physical permutation with frozen component
(3 states, 2 layers, largest 2), both alphabet and cyclic adapters.
All three had physical inverse closure false and certified native
rolling history true. Independent CPU enumeration supplied the
small exact state/layer counts.

Final native CLI SHA256
86ce92f70e467369cdc235911d9bfe61c05966cd9f3b606099d27aa64848688c.
CUDA-linked build and no-CUDA check succeeded. 36 affine Rust
tests passed, including exhaustive ring inversion and exact packed
rolling layers. 96 focused Python tests passed, including a corrupt
rank bank/proof and mismatched rank agreement refusal. No physical
GPU was launched and no rental was made.
