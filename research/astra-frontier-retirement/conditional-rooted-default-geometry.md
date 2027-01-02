# Conditional native default geometry without host program admission

Some exact rooted programs have a valid coordinator certificate but
the native host compiler declines because its live memory headroom
cannot be established. An admitted sparse twin may not exist either.
The previous one-parent ceiling can then be unavailable or too loose.

The ordinary default HASH selector is a deterministic resource
envelope: its inputs are resident key bytes, immutable generator
bytes, actual routed generator count, one/three history banks,
inventory/reserve, graph upper bound, world/shards, output and
transport/kernel settings. It is *not* a monotone function of
program bytes alone because it selects a common parent tile.
Reusing this exact selector is stronger than inventing a selected
capacity from a byte ratio.

For rooted compact matrix codecs, the actual compiler has
`coordinates=None` and therefore its rolling_history_proof
returns None; ordinary count-only traversal has one bank.
The coordinator's exact checked program supplies key width,
immutable program/decoder bytes, and the routed label count.
No host/GPU allocation of that program is claimed.

The graph upper bound may be resource-dependent. Let L be a
separately certified lower bound on the reachable graph, W the
world size and Cmax the native MAX_ARENA_CAPACITY.
If L > W*Cmax, every valid graph upper is too large to clip any
rank history capacity or trigger either the preserve or aggregate
storage condition in the cold resource envelope. Thus the actual
upper can be replaced by None *without changing the selector*.
The conditional query checks this derived threshold, rejects
a smaller external sizing hint or coordinator cap, and otherwise
calls the very same native path_queue::admit with the ordinary
prepared environment and inventory/reserve. It rejects other
history, path, sorted, bitmap and explicit tile configurations.

A new versioned CLI response is always
CONDITIONAL_GEOMETRY_ONLY / NOT_ADMITTED; it contains no executable
Plan or native admission receipt. Its result is conditional
on the independently checked coordinator descriptor geometry.
The comparator consumes it only for a host-unverified rooted arm
without an actual admitted twin ceiling. The new candidate must
still pass *actual* native graph-plan, strictly exceed every
conditional default capacity on every rank, match conditional
owner cuts, and satisfy all comparisons against actual old plans.
The final ordinary selection and worker admission are unchanged.
If any input, capability, conditional receipt, comparison, or
deadline is unresolved, retain the unverified alternative.
This does not compare every possible manually requested batch;
the previous one-parent all-tiles ceiling is still preferred when
available. No physical throughput claim follows.

## Evidence

The new conditional query exactly reproduced actual default capacity,
owner cuts, tile sizes and one-parent maxima of admitted q=12 count32
rooted layouts, separately from unadmitted dense-row alternatives
(the latter still report HOST_MEMORY_UNVERIFIED). Actual host planner
runs on synthetic inventories for 1/2/3/5 ranks; independent
heterogeneous-rank and inactive-upper controls are included.

The prior wide q=12 count64 graph (132 original entries, 65 compact
physical entries including anchor, 128 original labels) previously
had no admitted packed baseline. Both old packed plans remain
host-unverified. On the same synthetic inventory with 2 GiB/rank
usable device memory, the exact conditional default comparison
is now available:

| ranks | uniform old 64-byte key conditional | ideal old 56-byte key conditional | actual admitted new 32-byte key |
|---:|---:|---:|---:|
| 1 | 6931739 | 7854939 | 11218178 |
| 2 | 6931558 | 7854938 | 11217950 |
| 3 | 6935653 | 7859316 | 11229782 |
| 5 | 6948725 | 7873748 | 11597511 |

Owner cuts match and new plan differs from the best conditional
old default by +42.8--47.3% capacity, not from an actual old
device run. The unverified old *one-parent* maximum is larger
(about 15.66 million), so no assertion of dominating every
manually selected old tile is made. The new candidate is an
actual host-native admission, with ordinary re-admission still
required at execution. No physical GPU allocation was performed.

Reproduction: tests/rooted_capacity_geometry_native_plan.py,
FLAT_TEST_COUNT=64 python tests/rooted_flat_native_plan.py.
