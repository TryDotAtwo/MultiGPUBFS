# Positive return radius on exact packed affine resident keys

2027-01-02. The existing one-bank page-age mechanism was artificially
unavailable whenever a packed affine resident codec was present.
The retirement test does not need to interpret raw physical state
coordinates: it needs a bound on how far any labelled edge can
decrease the BFS distance, the latest committed birth of an extent,
and its actual current/previous leases. The packed codec already
proves injectivity, exact key equality and every labelled transition.

Let each label have a positive return word of length at most R such
that the composed action after that label is identity on the invariant
represented set. An edge from a layer-d state then reaches a state of
distance at least d-R. Any fully committed page with latest birth
strictly less than d-R and no live leases can never be hit by this or
later expansions. This bound is independent of the data layout and
does not rely on uniform owner distribution or a complete affine
hull being reachable. The existing native batch age plan, raw run
directory / authoritative snapshot removal, descriptor remap and
quiescence checks apply to packed exact equality unchanged. The
physical future-image scan is still unavailable for packed keys;
no scan is used or inferred from the age proof.

## Representation and cost

The native arena verifies the actual codec, source graph and names,
key width, source width, program digest and generator charge against
the resident plan. A count-only one-bank packed traversal gets a
pending proof, with no graph clone or inversion at startup. It is
prepared only when the existing allocator observes actual minimum
extent pressure and there are old, unleased full pages. The useful
inverse-word horizon is the observed page age; host budget and
cancellation remain mandatory. No retirement on missing proof,
explicit full-history mode, archive, path/window, cold history,
incompatible batch ABI or an unverified representation.

For a general affine operator use exact homogeneous coordinate
matrices over the certified residue ring, not a synthetic submitted
physical matrix with ambiguous signed-word wrap. The previously
proved modular inverse algorithm works over composite rings and
checks cancellation during elimination. Equal linear parts reuse
one inverse. Distinct labels are sorted/deduplicated for proof only;
original graph and wire certificate remain unchanged. An existing
inverse label gives a one-step bound. The existing incremental
operator-product search proves shorter positive inverse words and
resumes within the actual pressure horizon.

When every linear part is the identity, the proof automatically
uses additive vectors of rank r instead of homogeneous matrices.
For a translation b over Z/qZ the order is exactly
q/gcd(q,b_1,...,b_r), giving a return bound order-1 from the label's
own powers. The exact operator-search representation is now the
sum of translations, with O(G r) persistent coefficient storage
instead of O(G r^2). The host payload screen is derived from the
actual chosen array sizes, index and vector metadata, augmented
scratch and still-live search; it is not an allocator guarantee.
Unverified workspace or interruption defers the proof. Singular
maps on the full hull decline this sufficient proof, not every
possible smaller-domain return certificate.

The per-rank memory receipt binds any retirement to the unchanged
packed program digest, exact model, proven radius, concrete
per-distinct-map bounds and all-time distinct count. Python rejects
a mismatched program, absent radius after any retired rows, wrong
bank geometry, impossible counters, or retirement on an archive.

## Actual host controls

- Singular ambient translations +1 and -2 modulo 97: initial
  own-power bound 96; exact vector inverse-word search proves R=2,
  including deferred/cancelled budget controls. All original BFS
  layers agree under deletion of older packed keys. A nonidentity
  affine action proves its inverse after two products; composite
  ring and singular-hull refusal controls pass.
- Bound native resident plan + actual codec in ReturnHistory,
  including wrong digest, wrong root, changed names, wrong bank
  count and absent codec refusal. The age plan removes precisely
  the eligible earlier page while keeping the exact boundary.
- Independent physical BFS with eight independently rotating
  directed 3-phases: 6561 distinct states. For all 12 combinations
  of 1/2/3/5 owners and 7/31/128-row extents, actual packed key
  operations plus the exact native host age planner reproduce
  every physical layer. Peak retained keys 3926–4226 vs 6561
  all-time keys (35.6–40.2% lower resident-key count in the model);
  6400–6510 keys retired. This is not device memory or throughput.
  Owner placement in this test is deterministic synthetic placement;
  no CUDA queue or physical transport measurements are inferred.

A real-device acceptance path is added to
tests/return_radius_native_gpu.py --action packed-cyclic.
It requires available devices and the native capability, uses
Batch only and compact exchange for multiple ranks, derives pressure
from observed baseline rank layer counts, checks every original
layer and actual retired rows/directory receipts. No GPU rental or
physical execution was made in this run.

Final CUDA-linked CLI SHA256
4ba198555c8bd5e44d8a41021051c71f9f9fed51dc28dfd16e72b4fbf9ce360e.
No-CUDA check succeeded. Twenty focused Rust return/age/binding
tests passed, including the twelve packed page geometries. Ninety-seven
focused Python tests passed. Actual native key-info advertises both
packed affine return radius and underlying Batch return ABI. Actual
native graph-plan admitted the directed 7-phase control with 2187
states and a two-byte packed key, one history bank, on each 1/2/3/5
synthetic rank configuration. This verifies native admission/ABI
only, not that the pressure-boundary retirement ran on a GPU.
