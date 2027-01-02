# Full BFS layers from affine macro-distance histograms

The normal form yields a finite set of reachable macro states
(T,U,h), inverse affine prefix T, union of available conjugate
translations U, and minimal shared depth h. The distance of physical
target x is the minimum over macros of h plus the directed translation
distance to T(x). No physical target enumeration is needed if the
translation metrics admit a common direct product decomposition.

Use the actual coordinate supports of all restricted linear maps
(join every nonzero off-diagonal dependency) and literal pure
translation vectors (join every nonzero support). Shared biases can
affect multiple factors simultaneously; they are included in the
macro affine map, not used as an unjustified direct-product split of
the shared labels. For every actual macro independently check block
preservation and translation locality. Within each block enumerate
only its finite ideal product, evaluate exact local directed distances
for each macro, and aggregate identical distance vectors.

For a distance vector d with possibly infinite entries, subtract its
minimum finite entry b to store a relative vector plus scalar b.
All-infinite rows cannot occur in any reachable target and are omitted.
Combine blocks by componentwise addition of finite entries, then
renormalize; scalar histograms combine by exact integer convolution.
The final distance is scalar plus min(relative_j + h_j).
Identical costs across macros contribute only an ordinary scalar
histogram. Suffix histograms allow exact layer enumeration without
expanding the Cartesian product merely to find terminal samples:
for each local profile, check that a suffix coefficient exists
at the required scalar distance. Every physical decoded state is
emitted once, no fake state samples.

For a single shared affine map, if the conservative group cardinality
priority fails, verify its additive-exponent power directly. More
generally if A-I is nilpotent, its descending image sizes certify
termination; q*lcm(1,...,k-1) annihilates the binomial terms for
nilpotence index k. Verify the resulting power exactly. Twice this
period multiple bounds macro states. This certificate does not
enumerate a potentially huge group, nor assert exact period.

The new layer proposal enters the actual coupled-block callback only
when a shared label affects multiple certified independent factors;
otherwise ordinary independent traversal remains preferred. Strict
macro, local-domain and realized histogram representation bounds are
compared to the proven physical lower bound, with live resource
admission. These are not timing predictions.

Four small modular controls independently checked every layer and
every emitted state. For the 46,221,064,723,759,104-state q12 control,
the direct new proof matched all 161 layers (0.182 s CPU); the old
ordinary block product was faster (0.095 s public CPU), hence no
early substitution for the uncoupled case. A genuinely coupled q3
control with 12 two-coordinate factors, 3^24=282,429,536,481 reachable
states, has verified shared period multiple 3, five macro states,
108 local states, 37,706 normalized global histogram rows and 26
complete layers. Direct proof 0.965 s CPU; prior public coupled
matrix 2.475 s, new public 1.938 s, all layers identical.
Physical GPU throughput was not measured.
