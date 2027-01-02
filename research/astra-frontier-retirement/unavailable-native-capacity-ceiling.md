# A conditional capacity ceiling for an unavailable native baseline

The native cold resource envelope first computes the largest
history capacity of each rank at a one-parent batch, then selects
a common tile. The selected capacity is not monotone under an
arbitrary change in immutable program bytes: a different batch
can release queue resources. Hence comparing only the selected
capacities of an unverified dense row layout and its admitted
sparse row twin would be unsound.

For the *same checked rooted program*, same exact labelled routes,
key width, graph binding, preset, backend, worker settings except
the changed-row switch, and same live inventory, compare
one-parent plans. The exact native descriptor geometry proves
the dense immutable program bytes are larger. Both rooted
layouts use one-bank history. At any fixed capacity and batch,
all mandatory arena, table, and queue allocations of the
sparse layout are the same except for smaller immutable bytes.
At batch one the queue is no larger than at any legal batch.
Thus any capacity feasible for the unverified dense layout at
any tile is feasible for its sparse twin at batch one. The
sparse twin's actual native one-parent history maximum is a
conditional upper bound on the unavailable dense layout.

This is conditional on the original host-unverified program
being executable; it is **not** an admission, an estimate of
host memory, or evidence of equal owner cuts/throughput. Consume
the native COMMON_RESOURCE_ENVELOPE_V1 PLAN_ONLY witness only when
its per-rank maxima and selected tile agree with the validated
rank receipt. Otherwise retain UNVERIFIED. All actual admitted
baseline candidates still require matched owner/history geometry
in the usual comparator. An unavailable baseline can be
capacity-dominated only if the actual new candidate exceeds its
optimistic ceiling strictly on every rank. Keep the unavailable
receipt explicit and distinguish this result from normal matched
native admission. Equality or a missing witness retains UNVERIFIED.

## Actual host-native control

Same q=12 32 independent row lines across two physical columns
as the prior flat-module report. Original key 28 bytes in the
ideal layout; new key 16 bytes. The previously unavailable
dense-row ideal arm still reports
AFFINE_PACKED_PROGRAM_HOST_MEMORY_UNVERIFIED. Its own memory
admission is not claimed. The sparse twin's immutable charge
136496 bytes versus the dense 183080 bytes yields the following
actual one-parent ceilings, now strictly dominated by the new
native candidate on synthetic 2 GiB/rank inventory:

| ranks | best actually admitted old capacity | unavailable old ceiling per rank | new actual capacity per rank |
|---:|---:|---:|---:|
| 1 | 16481033 | 25163569 | 26841319 |
| 2 | 16481032 | 25163448 | 26841317 |
| 3 | 16777216 | 25163387 | 28420171 |
| 5 | 16777216 | 25163326 | 29281404 |

This is a plan-level gain even against the unverified
alternative's optimistic storage bound, not a measured GPU
speedup. Wider q=12 count64 remains unverified on the current
host unless an independent bound for every missing arm is
acquired. No worker or physical GPU allocation occurred.
Reproduction: FLAT_TEST_COUNT=32 python tests/rooted_flat_native_plan.py.
