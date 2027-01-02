# Implicit full-cylinder decision diagram representation

For any certified finite factor domain D at level i, a nonempty
decision-diagram node with exactly the edges (v,S), v in D, has the
exact set D x S. Store a single width and child ID instead of a tuple
with one edge per value, when its actual Python object storage is
smaller. Canonicalize the same full cylinder regardless of how its
edges were acquired. Cardinality is |D| times the child cardinality;
ordinary enumeration still emits each distinct physical coordinate.

The union and difference of two full cylinders at the same level
are D x (S union T) and D x (S minus T). One recursive child operation
replaces all repeated edge operations. The image under a coordinatewise
total map is local(D) x image(S), retaining an implicit full cylinder
when the actual local map is surjective. A non-surjective image uses
ordinary distinct edge values. General partially populated or
nonuniform nodes retain the exact merge and noninjective collision
union. Root marking and final compaction need inspect a single child
reference for a full cylinder. Stable IDs, physical output, labelled
path and previous storage-refusal recovery are maintained.

The representation is chosen by the actual node geometry and object
size, never by graph names, family, input dimension, or a fitted
threshold. Charge the input edge scan when an expanded cylinder was
provided; construct implicit results directly after the algebraic
operation.

Controlled exact set algebra with four local domains of 10,000 values
and different bottom subsets: union and image both contain 10^16
states, difference 2.5 x 10^15. Against the verified prior source
b32771935db0c0ddf29082bd01db92528287d789, union/difference/image
accounted operations 162,512 -> 42,518 (3.82x fewer), retained edge
object bytes 9,280,640 -> 960,744 (9.66x less), elapsed CPU operations
0.102 -> 0.0105 seconds in this specific synthetic diagram control.
Not full API performance or physical GPU memory. Explicit local map
input and initial expanded edge setup were already present on both
sides and are excluded from this operations-only time.

Exact small and large set algebra controls check union, difference,
noninjective image, membership, archive decoding and compaction.
The earlier constrained liveness control still succeeds at 33
layers (8.59 billion states) while disabling reclamation refuses
after 17 layers. Its synthetic ceiling is recomputed from actual
unconstrained retained objects, now 18,563,112 bytes. Eight focused
controls passed, then five final algebra tests and two public matrix/
permutation archive regressions passed. No physical
GPU run.
