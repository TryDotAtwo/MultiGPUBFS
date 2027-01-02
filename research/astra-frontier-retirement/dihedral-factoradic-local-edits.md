# Direct adjacent rank edits in dihedral permutation coordinates

An arbitrary actual cyclic adjacent exchange is detected from its entire
permutation row, independently of the graph name, degree or hardware.
For each active dihedral phase, convert both physical support coordinates
to the oriented canonical frame. If they are consecutive middle-word
coordinates (not the anchor token or either oriented endpoint), the endpoint
pair, canonical orientation and anchor phase are unchanged. The suffix
word of length m=N-3 retains its symbol set.

For two consecutive Lehmer digits a,b at mixed-radix weights H,L, the
swapped digits are b+[a<=b], a-[a>b]. All other digits are unchanged.
Thus change the original rank by substituting the two contributions,
without decoding the token word or ranking all its entries. Use the
actual native ring index width (32 or 64 bits) and widen the final
physical vertex ID. If any condition fails, use the old exact decoded
transition; lazily decode a ring only when an actual crossing requires it.
No modification of the original generator alphabet or frontier/ownership
semantics. Existing rotational path unchanged.

The selector negotiates a new native capability. Offer one matched
direct/decoded contrast at the admitted default arena; all other
capacity/width variants remain in the ordinary portfolio. Existing
full-cost measured-prefix selection, explicit MGBFS_ORBIT_DIRECT_STEPS
override, exact fallback, and cache binding remain. Verify the loaded
worker capability and enabled-mode receipt; do not claim actual direct
transition count from geometric eligibility.

## Verification (no physical GPU execution)

- Independent C++ physical encoding oracle: every adjacent exchange of
  all distinct permutations for N=3..8, and 4096 random permutations per
  N=9..17. 842,106 total edge controls; 509,736 admitted direct transitions
  matched exact independently ranked physical endpoints, all refusals
  matched the frame-eligibility condition. Both narrow and wide ring
  indices covered (including values > UINT32_MAX).
- 76 orbit/selector tests, 33 related local/cluster selection tests and
  two final rank-edit/stale-ABI targeted tests passed. A host-only
  C++ check was added to the native-contract workflow.
- Actual CUDA library compiled and linked (sm86 build, no device run);
  Rust CLI rebuilt. Native key-info readback
  dihedral_adjacent_rank_v1=true. CUDA SHA256
  eb91c02907dde73afc8f4a3f00117618b1ff2381f524de8acdcb8ef44b5344dc,
  CLI SHA256 05cbf6b3354ae2cb655023d9d382c117c6052bab5c2e7e6c5dea2e88cedeccf4.
- Actual existing Rapaport M2(14,1) graph: 87,178,291,200 reachable
  vertices; one discovered cyclic adjacent crossing label. For each
  ring 20 of 28 possible phases (71.43%) meet the exact frame condition,
  not a measurement of active phase density or throughput. Actual
  loaded capability offered both modes. M2 with repeated tokens uses
  another rank codec and remains on exact decoded path for now.
  Independent result applies to arbitrary verified adjacent labels
  and dihedral coordinate descriptions, including arbitrary relabellings.
- No physical GPU launched or rented. Speed remains UNVERIFIED.
