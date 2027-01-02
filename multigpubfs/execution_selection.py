"""Select exact traversal candidates with one bounded, comparable pilot."""

import json
from math import fsum, isfinite, ulp
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic

from ._topspin import FrontierUnavailable
from .affine_packed import (
    PACKED_AFFINE_ARMS, PACKED_AFFINE_MAPPED_ARMS, execution_evidence as packed_affine_execution_evidence,
)
from .capacity_recovery import _COLD_STORAGE_LIMITS, _HASH_CAPACITY_STOPS, capacity_stop, pilot_capacity_stop
from .memory_admission import (
    BALANCED_COMPACT_CONTROL_ARM,
    COLD_HISTORY_MEDIA,
    COLD_HISTORY_REDUCED_ARMS,
    COMPACT_CAROUSEL_ARM,
    CYCLIC_ADJACENT_PREFILTER_ARM,
    DENSE_COLOR_ARMS,
    DENSE_COLOR_CONTROLS,
    DENSE_COORDINATE_CODECS,
    DENSE_COORDINATE_RECIPES,
    DENSE_LAYOUT_CONTROLS,
    DENSE_COORDINATE_PULL_CONTROLS,
    coordinate_generation_program,
    affine_binary_pull_groups,
    dense_archive_layout,
    DENSE_CYCLIC_PHASE_ARM,
    DENSE_PHASE_INTERVAL_ARM,
    DENSE_DIRECT_OWNER_ARM,
    DENSE_DIRECT_OWNER_CONTROL,
    DENSE_DIRECT_JOINT_ARM,
    DENSE_DIRECT_JOINT_CONTROL,
    DENSE_GENERATION_ARM,
    DENSE_GENERATION_ARMS,
    DENSE_INTERVAL_COLOR_ARM,
    DENSE_INTERVAL_COLOR_CONTROL,
    DENSE_INTERVAL_GENERATION_ARM,
    DENSE_MIXED_INTERVAL_ARM,
    DENSE_MIXED_INTERVAL_CONTROL,
    DENSE_OWNER_ARM,
    DENSE_OWNER_CONTROL,
    DENSE_WEIGHTED_INTERVAL_ARM,
    DENSE_WEIGHTED_ROTATION_ARM,
    BOUNDARY_WIDE_FILTER_ARM,
    BOUNDARY_WIDE_FILTER_CONTROL,
    HASH_DEDUP_ALTERNATE,
    HASH_DEDUP_ARMS,
    HASH_DEDUP_REDUCED,
    HASH_RECIPE_EXCHANGES,
    HASH_REDUCED_GENERATOR_ARMS,
    HASH_TRAVERSAL_RECIPES,
    LOCAL_DIRECT_RANK_ARM,
    LOCAL_MIXED_PULL_ARM,
    LOCAL_PULL_ARMS,
    LOCAL_XOR_PULL_ARM,
    LOOP_FREE_HASH_ARM,
    MAX_DENSE_PULL_WORKSPACE_BYTES,
    REDUCED_WIDE_FILTER_ARM,
    REDUCED_WIDE_FILTER_CONTROL,
    WIDE_SENDER_FILTER_CONTROLS,
    compact_carousel_control,
    dense_grouped_prefix_bytes,
    mixed_interval_generation_version,
)
from .preset_policy import (
    _capacity_comparison, _compatible_memory, _covers_declared_ranks, _observed_memory,
    _FULL_REASONS,
)
from .process_control import NativeGraphAdmissionError, PilotWallDeadline, ProfileBudgetExpired, profile_budget
from .transport_evidence import (
    _PILOT_DEPTH,
    _boundary_filter_shape,
    _cold_history_evidence,
    _compact_carousel_shape,
    _compact_hash_rank_geometry,
    _compare_generation_work,
    _confirm_generation_work,
    _generation_parent_overlap,
    _generation_samples,
    _generation_transfers,
    _generation_window,
    _hash_full_history_executed,
    _heavy_prefix_window,
    _loop_counts_between,
    _loop_route_checkpoints,
    _loop_route_evidence,
    _segmented_exchange,
    _wide_sender_counts_between,
    _wide_sender_evidence,
)


# Two disjoint phases and the two samples needed for a difference
# within each phase. This is a data requirement, not a vertex threshold.
_PAIRED_OBSERVATIONS = 2 * 2


def _growing_beyond_block(sizes, domain):
    """Would another observed block still leave unvisited address space?"""
    if len(sizes) < 3 or sizes[-1] <= sizes[-2]:
        return False
    width = len(sizes) // 2
    earlier, later = sum(sizes[-2 * width:-width]), sum(sizes[-width:])
    return earlier > 0 and (domain - sum(sizes)) * earlier > later * later


_SHORT_EXTERNAL_COUNTS = "EXTERNAL_COUNTS_SETUP_DOMINATES"
_RETAINED_EXTERNAL_COUNTS = "EXTERNAL_COUNTS_RETAINED"
_SHORT_LOCAL_COUNTS = "LOCAL_COUNTS_SETUP_DOMINATES"
_SHORT_ARCHIVE = "ARCHIVE_SETUP_DOMINATES"
_RESIDENT_REFERENCE_ARCHIVE = "RESIDENT_REFERENCE_ARCHIVE_COMPLETE"
_SHORT_EXTERNAL_DIRECT_COUNTS = "EXTERNAL_DIRECT_COUNTS_SETUP_DOMINATES"
_EXTERNAL_DIRECT_RESULTS = (_SHORT_EXTERNAL_DIRECT_COUNTS, "EXTERNAL_DIRECT_COUNTS_RETAINED")
_SHORT_LOCAL_DIRECT_COUNTS = "LOCAL_DIRECT_COUNTS_SETUP_DOMINATES"
_RESIDENT_DIRECT_COUNTS = "LOCAL_RESIDENT_DIRECT_COUNTS_COMPLETE"
_LOCAL_DIRECT_RESULTS = (_SHORT_LOCAL_DIRECT_COUNTS, _RESIDENT_DIRECT_COUNTS)
_SHORT_LOCAL_DIRECT_ARCHIVE = "LOCAL_DIRECT_ARCHIVE_SETUP_DOMINATES"
_RESIDENT_DIRECT_ARCHIVE = "LOCAL_RESIDENT_DIRECT_ARCHIVE_COMPLETE"
_SHORT_DIRECT_RESULTS = (*_EXTERNAL_DIRECT_RESULTS, *_LOCAL_DIRECT_RESULTS,
                         _SHORT_LOCAL_DIRECT_ARCHIVE, _RESIDENT_DIRECT_ARCHIVE)
_MIXED_PUSH_ARM = "ranked_dense_mixed_push"
_XOR_PULL_ARM = "ranked_dense_xor_pull"
_MIXED_PULL_ARM = "ranked_dense_mixed_pull"
_HASH_GENERATION_ARM = "hash_generation_adaptive"
_HASH_GENERATION_CONTROL = "hash_generation_control"
DORMANT_MIXED_PULL_STATUS = "DORMANT_POLICY_UNVERIFIED"
_DENSE_PULL_CONTROLS = {
    _XOR_PULL_ARM: ("ranked_dense_xor_push", "xor"),
    _MIXED_PULL_ARM: (_MIXED_PUSH_ARM, "mixed-radix"),
    LOCAL_XOR_PULL_ARM: (LOCAL_DIRECT_RANK_ARM, "xor"),
    LOCAL_MIXED_PULL_ARM: (LOCAL_DIRECT_RANK_ARM, "mixed-radix"),
}
_RANK_PREFILTER_CONTROLS = {
    "ranked_dense_product_prefilter": "ranked_dense_product",
    CYCLIC_ADJACENT_PREFILTER_ARM: "ranked_dense",
}
_MATCHED_CONTROLS = (
    *DENSE_COLOR_CONTROLS.items(),
    *DENSE_LAYOUT_CONTROLS.items(),
    *DENSE_COORDINATE_PULL_CONTROLS.items(),
    (DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL),
    (DENSE_OWNER_ARM, DENSE_OWNER_CONTROL),
    (DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL),
    ("hash_generation_adaptive", "hash_generation_control"),
    *WIDE_SENDER_FILTER_CONTROLS.items(),
    *_RANK_PREFILTER_CONTROLS.items(),
    ("ranked_dense_grouped", "ranked_dense"),
)
_ADAPTATION_REQUIRES_CONTROL = DENSE_GENERATION_ARMS | set(_DENSE_PULL_CONTROLS) | {
    DENSE_OWNER_ARM, DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_JOINT_ARM,
    *WIDE_SENDER_FILTER_CONTROLS, COMPACT_CAROUSEL_ARM, _HASH_GENERATION_ARM,
    *DENSE_LAYOUT_CONTROLS, *DENSE_COORDINATE_PULL_CONTROLS,
}
_SEGMENTED_EXCHANGE_ARMS = {
    **HASH_RECIPE_EXCHANGES,
    BALANCED_COMPACT_CONTROL_ARM: "compact",
    COMPACT_CAROUSEL_ARM: "compact",
    **dict.fromkeys((*WIDE_SENDER_FILTER_CONTROLS, *WIDE_SENDER_FILTER_CONTROLS.values()), "compact"),
    DENSE_DIRECT_OWNER_ARM: "compact",
    DENSE_DIRECT_OWNER_CONTROL: "compact",
    DENSE_DIRECT_JOINT_ARM: "compact",
    DENSE_DIRECT_JOINT_CONTROL: "compact",
}
_REDUCED_GENERATOR_ARMS = frozenset({
    *HASH_REDUCED_GENERATOR_ARMS,
    REDUCED_WIDE_FILTER_ARM, REDUCED_WIDE_FILTER_CONTROL,
    *COLD_HISTORY_REDUCED_ARMS.values(),
})

_PREFIX_REASONS = {"LAYER_CAPACITY_LIMIT", "PROFILE_LAYER_LIMIT"}
_TIME_REASONS = {"TIME_LIMIT", "DEADLINE"}
_PILOT_TIMEOUTS = _TIME_REASONS | {"PILOT_DEADLINE", "ProfileBudgetExpired", "TimeoutExpired"}
EXECUTION_MEMORY_REFUSALS = frozenset({
    "GENERIC_DISTRIBUTED_HEADROOM", "GENERIC_DISTRIBUTED_NO_CAPACITY",
    "GENERIC_DISTRIBUTED_EMPTY_BOUND", "GENERIC_VRAM_CAPACITY", "REQUESTED_CAPACITY_EXCEEDS_ADMISSION",
    "DENSE_BITMAP_NO_VRAM", "DENSE_BITMAP_PARENT_NO_VRAM", "SORTED_ADMISSION_HEADROOM",
    "SORTED_ADMISSION_NO_CAPACITY", "SORTED_EMPTY_BOUND", "SORTED_OWNER_ADMISSION_NO_CAPACITY",
    "REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION", "SEGMENTED_ADMISSION_HEADROOM", "SEGMENTED_NO_CAPACITY",
    "SEGMENTED_BATCH_ROUTE_ADMISSION", "SEGMENTED_LANE_ADMISSION_FAILED", "BITMAP_DOMAIN_NO_VRAM",
    "AFFINE_PACKED_PROGRAM_HOST_MEMORY", "AFFINE_PACKED_PROGRAM_DEVICE_MEMORY",
})
# Fixed native compatibility refusals, not resource evidence. Keep this explicit:
# an unknown code (even one ending in ABI_MISSING) may describe a different fault.
# These codes are emitted by the segmented plan/strategy/coordinate consumers.
EXECUTION_NATIVE_INCOMPATIBILITIES = frozenset({
    "SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING", "SEGMENT_WARP_SAFE_NATIVE_ABI_MISSING",
    "BITMAP_OWNER_PAGE_NATIVE_ABI_MISSING", "BITMAP_PACK4_NATIVE_ABI_MISSING",
    "DENSE_BITMAP_NATIVE_ABI_MISSING", "BITMAP_CYCLIC_PHASE_NATIVE_ABI_MISSING",
    "BITMAP_PRIME_PHASE_NATIVE_ABI_MISSING", "BITMAP_AFFINE_NATIVE_ABI_MISSING",
    "BITMAP_AFFINE_REQUIRES_DENSE_EXACT_STATE_LAYOUT", "BITMAP_AFFINE_MATRIX_REQUIRES_COMPACT_OR_LOCAL_RANK",
    "BITMAP_MATRIX_STRUCTURAL_NATIVE_ABI_MISSING", "BITMAP_AFFINE_BINARY_NATIVE_ABI_MISSING",
    "BITMAP_AFFINE_SPARSE_NATIVE_ABI_MISSING",
    "AFFINE_PACKED_NATIVE_ABI_MISSING", "AFFINE_PACKED_KEY_BYTES_LIMIT", "AFFINE_PACKED_PROGRAM_LIMIT",
    "AFFINE_PACKED_OUTPUT_WORK_LIMIT",
    "AFFINE_PACKED_STRUCTURAL_OUTPUT_UNAVAILABLE", "AFFINE_PACKED_REQUIRES_SEGMENTED_BATCH_TRAVERSAL",
    "BITMAP_AFFINE_BINARY_GROUPED_PULL_NATIVE_ABI_MISSING", "BITMAP_AFFINE_BINARY_GROUPED_PULL_UNAVAILABLE",
    *("BITMAP_AFFINE_LAYOUT_" + suffix for suffix in (
        "REQUEST_LIMIT", "REQUEST_SHAPE", "BINDING", "CANONICAL_MISMATCH", "MATRIX_SHAPE",
        "OWNER_GEOMETRY", "OWNER_AXES", "OWNER_PROOF", "INVERSE_PROOF", "NATIVE_ABI_MISSING",
        "REQUIRES_AFFINE_CODEC", "CYCLIC_NATIVE_ABI_MISSING",
    )),
    "BITMAP_OWNER_INTERVAL_NATIVE_ABI_MISSING", "BITMAP_OWNER_MULTISET_INTERVAL_NATIVE_ABI_MISSING",
    "BITMAP_MIXED_INTERVAL_NATIVE_ABI_MISSING", "BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING",
    "DENSE_COLOR_MIXED_INTERVAL_NATIVE_ABI_MISSING", "DENSE_COLOR_GROUPED_PREFIX_ABI_MISSING",
    "DENSE_COLOR_NATIVE_ABI_MISSING", "SEGMENTED_CSR_LOCAL_NATIVE_ABI_MISSING",
    "SEGMENTED_CSR_NATIVE_ABI_MISSING", "SEGMENTED_CSR_COMPACT_NATIVE_ABI_MISSING",
    "SEGMENTED_HASH_EXACT_MISS_CUDA_ABI_UNAVAILABLE", "SEGMENT_HASH_SERIES_CUDA_ABI_UNAVAILABLE",
    "SEGMENT_PACKET_BITMAP_XOR_ABI_UNAVAILABLE", "SEGMENT_PACKET_PACK4_OWNER_ABI_UNAVAILABLE",
    "SEGMENT_PACKET_BITMAP_OWNER_ABI_UNAVAILABLE", "SEGMENTED_UNSUPPORTED_PROFILE",
    "SEGMENTED_UNSUPPORTED_SIZE_PROFILE", "BITMAP_PACK4_STRATEGY_UNSUPPORTED",
})


def native_execution_admission(error, *, requested_batch=False):
    """Classify only native evidence that proves capacity or implementation refusal."""
    code = error.native_code
    if code in EXECUTION_MEMORY_REFUSALS or (requested_batch and code == "REQUESTED_BATCH_EXCEEDS_ADMISSION"):
        admitted, status = False, "NATIVE_ADMISSION_REFUSED"
    elif code in EXECUTION_NATIVE_INCOMPATIBILITIES:
        admitted, status = False, "NATIVE_PLAN_INCOMPATIBLE"
    else:
        admitted, status = None, "ADMISSION_UNVERIFIED"
    return admitted, {"status": status, "reason": str(error), "native_code": code}


def admission_only_execution_eligible(candidate):
    """Whether an admitted recipe can run without a matched execution comparison."""
    return candidate not in _ADAPTATION_REQUIRES_CONTROL


def _dense_pull_control(candidate, candidates):
    control, _ = _DENSE_PULL_CONTROLS[candidate]
    return control if candidate in LOCAL_PULL_ARMS or control in candidates else "ranked_dense_product"


def _dense_generation_control(candidate, candidates):
    if candidate == DENSE_DIRECT_JOINT_CONTROL:
        return DENSE_DIRECT_OWNER_CONTROL
    if candidate == DENSE_INTERVAL_GENERATION_ARM:
        return DENSE_MIXED_INTERVAL_ARM
    return "ranked_dense_product" if "ranked_dense_product" in candidates else "ranked_dense"


def _dense_generation_comparison_key(candidate):
    if candidate == DENSE_DIRECT_JOINT_CONTROL:
        return "dense_direct_joint_delegation_comparison"
    return ("dense_mixed_interval_generation_comparison" if candidate == DENSE_INTERVAL_GENERATION_ARM
            else "dense_generation_comparison")


def _dense_color_comparison_key(candidate):
    recipe = DENSE_COORDINATE_RECIPES.get(candidate)
    if recipe is not None:
        return f"{recipe.coordinates.candidate}_color_comparison"
    return ("dense_mixed_interval_color_comparison" if candidate == DENSE_INTERVAL_COLOR_ARM
            else "dense_color_comparison")


def _dense_color_control_capacity_refused(control, excluded):
    absence = (excluded or {}).get(control, {})
    return absence.get("status") in {"CAPACITY_SCREEN_REFUSED", "NATIVE_ADMISSION_REFUSED"}


def _matched_controls(candidates):
    # Resolve the joint dependency first: its delegation control itself needs
    # the scalar control in the same finalist workload.
    joint = ((DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL),) if DENSE_DIRECT_JOINT_ARM in candidates else ()
    generation = tuple((arm, _dense_generation_control(arm, candidates)) for arm in candidates
                       if arm in DENSE_GENERATION_ARMS)
    control = compact_carousel_control(candidates)
    carousel = ((COMPACT_CAROUSEL_ARM, control),) if COMPACT_CAROUSEL_ARM in candidates and control else ()
    # The interval delegation control can itself require its cyclic control.
    return (*joint, *generation, *carousel, *_MATCHED_CONTROLS)


def automatic_selection_seconds(max_seconds):
    """External ceiling only. None and zero are the public unlimited modes."""
    if max_seconds is None:
        return None
    if type(max_seconds) not in (int, float) or not isfinite(max_seconds) or max_seconds < 0:
        raise ValueError("INVALID_MAX_SECONDS")
    return max_seconds or None


def initial_selection_deadline(tune, max_seconds, *, deadline=None):
    """Keep a finite caller lease across discovery and all control handoffs."""
    if tune != "auto":
        return None
    if deadline is not None:
        return deadline
    seconds = automatic_selection_seconds(max_seconds)
    return None if seconds is None else monotonic() + seconds


def portfolio_response_deadline(deadline, candidates, preset, env):
    """Give the control protocol a finite lease if the request has none.

    Native graph-plan queries have an existing response timeout. Account for
    a cold plan per candidate and each possible execution trial separately,
    including dependents. This bounds unanswered RPCs. It is not a measured
    price, a lower bound on useful work or an obligation to fill the lease.
    """
    if deadline is not None:
        return deadline
    from .process_control import startup_timeout

    keys = tuple(dict.fromkeys(candidates))
    queries = len(keys)
    trials = execution_trial_bound(keys, preset, keys, may_certify=True)
    return monotonic() + (queries + trials) * startup_timeout(env)


def selection_phase_deadline(startup_deadline, seconds):
    """Cap a subphase without renewing the shared selection deadline."""
    end = monotonic() + seconds
    return end if startup_deadline is None else min(end, startup_deadline)


def selection_budget_expired(deadline):
    return deadline is not None and monotonic() >= deadline


def _cpu_prefix(graph, deadline):
    sizes = [1]
    edges = 0

    bounds = {}

    def receipt(reason):
        return {"layer_sizes": sizes, "checked_edges": edges, "stop": reason, **bounds}

    width = graph.state_elements
    # Algebraic certificates validate every layer. The caller's live
    # deadline applies even when the generator array is large.
    if monotonic() < deadline:
        from .process_control import ProfileBudgetExpired

        def check_analysis():
            if monotonic() >= deadline:
                raise ProfileBudgetExpired("EXECUTION_CPU_PREFIX_DEADLINE")

        try:
            plan = graph.xor_orbit(check=check_analysis)
            if plan is not None and plan.has_analytic_distance:
                return {"layer_sizes": list(plan.layer_sizes()), "checked_edges": 0,
                        "stop": "EXHAUSTED", "method": "CERTIFIED_XOR_WEIGHT"}
            if plan is not None:
                # A basis of the generator span can be chosen among the
                # generators. Every displacement uses each at most once.
                bounds.update(certified_reachable_states=plan.domain,
                              certified_diameter_bound=len(plan.basis))
            if monotonic() < deadline and plan is None:
                from .workload_geometry import transposition_geometry

                geometry = transposition_geometry(graph, include_layers=True, check=check_analysis)
                if geometry is not None:
                    bounds.update(certified_reachable_states=geometry["rank_domain"],
                                  certified_diameter_bound=geometry["diameter_upper_bound"])
                if geometry is not None and "layer_sizes" in geometry:
                    return {"layer_sizes": list(geometry["layer_sizes"]), "checked_edges": 0,
                            "stop": "EXHAUSTED", "method": "CERTIFIED_TRANSPOSITION_PATHS"}
        except ProfileBudgetExpired:
            return receipt("TIME_LIMIT")
    from .host_memory import inventory
    from sys import getsizeof

    # This is an independent reference, not a second traversal used to
    # estimate a GPU's rate. Check the two matched phases required by
    # the timing protocol. A caller with an existing complete proof
    # passes it through reference_prefix and does not pay for enumeration.
    start = tuple(graph.start)
    seen = {start}
    frontier = seen.copy()
    generators = graph.generator_count
    state_bytes = _startup_vector_bytes(width)
    for _ in range(min(_PAIRED_OBSERVATIONS, _PILOT_DEPTH)):
        expanded = generators * len(frontier)
        if monotonic() >= deadline:
            return receipt("TIME_LIMIT")
        memory = inventory()["available_bytes"]
        # Estimate the largest all-new next frontier before starting a
        # layer. Later arrivals can only reduce this set. Count both
        # destination sets and the sorted input references separately.
        set_per_item = max(getsizeof(seen) // len(seen), getsizeof(frontier) // len(frontier))
        refs = getsizeof([]) + len(frontier) * (getsizeof([None]) - getsizeof([]))
        stage_bytes = expanded * (state_bytes + 2 * set_per_item) + refs
        if memory is not None and stage_bytes > memory:
            return receipt("MEMORY_LIMIT")
        following = set()
        for parent in sorted(frontier):
            parent = list(parent)
            for generator in range(generators):
                if monotonic() >= deadline:
                    return receipt("TIME_LIMIT")
                child = tuple(graph.successor(parent, generator))
                edges += 1
                if child in seen or child in following:
                    continue
                following.add(child)
        if not following:
            return receipt("EXHAUSTED")
        seen.update(following)
        frontier = following
        sizes.append(len(frontier))
    return receipt("REFERENCE_PHASES_CHECKED")


def _startup_vector_bytes(width):
    """CPython storage estimate for one tuple of signed 64-bit values."""
    from sys import getsizeof
    ref = getsizeof((None,)) - getsizeof(())
    return getsizeof(()) + width * (ref + getsizeof(-(1 << 63)))


def startup_prefix(graph, deadline):
    """Use the caller's deadline. No graph-size or device-identity gate."""
    return _cpu_prefix(graph, deadline)


def fully_enumerated(graph, prefix):
    """Require actual closure and all labelled edges, independently of size."""
    return (prefix.get("stop") == "EXHAUSTED"
            and prefix.get("checked_edges") == graph.generator_count * sum(prefix["layer_sizes"])
            and prefix["checked_edges"] > 0)


def _check_prefix(sizes, complete, known, known_complete):
    overlap = min(len(sizes), len(known))
    if (sizes[:overlap] != known[:overlap] or
            complete and len(sizes) < len(known) or
            known_complete and len(known) < len(sizes)):
        raise RuntimeError("EXECUTION_PILOT_PREFIX_MISMATCH")


def _merge_graph_bounds(current, inherited):
    """Exact counts agree; independent diameter upper bounds intersect."""
    merged = dict(current)
    for key in ("certified_reachable_states", "certified_layer_count", "certified_diameter_bound"):
        value = inherited.get(key)
        if value is None:
            continue
        if type(value) is not int or value < int(key != "certified_diameter_bound"):
            raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
        if key == "certified_diameter_bound":
            value = min(value, merged.get(key, value))
        elif merged.get(key, value) != value:
            raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
        merged[key] = value
    return merged


def _priced_prefix(graph, prefix, inherited):
    """Attach exact work facts before scheduling, without altering the CPU receipt."""
    if not inherited:
        return prefix
    if "graph_digest" in inherited and inherited["graph_digest"] != graph.digest():
        raise RuntimeError("ORBIT_BOUNDS_GRAPH_MISMATCH")
    result = _merge_graph_bounds(prefix, inherited)
    _check_graph_bounds(result.get("layer_sizes") or (), result.get("stop") == "EXHAUSTED", result)
    return result


def _check_graph_bounds(sizes, complete, proof):
    """A capacity estimate cannot certify the cardinality of a component."""
    count = proof.get("certified_reachable_states")
    diameter = proof.get("certified_diameter_bound")
    layers = proof.get("certified_layer_count")
    if layers is not None:
        if (len(sizes) > layers or (complete and len(sizes) != layers)
                or (diameter is not None and layers > diameter + 1)
                or (count is not None and (count - sum(sizes) < layers - len(sizes)
                    or (layers == len(sizes) and count != sum(sizes))))):
            raise RuntimeError("INCONSISTENT_PREFIX_LAYER_BOUND")
    if count is not None:
        seen = sum(sizes)
        if seen > count or (complete and seen != count):
            raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
    if diameter is not None:
        # At the diameter bound the pending frontier can still require
        # expansion, but no further vertex can remain undiscovered.
        depth = len(sizes) - 1
        if depth > diameter or (depth == diameter and count is not None and seen < count):
            raise RuntimeError("INCONSISTENT_PREFIX_LAYER_BOUND")


def _clock_error(*values):
    """Representational error for elapsed intervals, not device noise.

    Rust Duration stores seconds and integer nanoseconds. A difference
    can lose a tick at its endpoints. Use the larger binary64 spacing
    for long timestamps. Add the errors of independent intervals.
    """
    return sum(max(1 / 10**9, ulp(value)) for value in values)


def _resolved_prefix(row, control, timing, stamps, evidence):
    """Use actual matched cost, keeping uncertainty about the next block separate."""
    if row is control:
        return False
    start, end = evidence.get("heavy_window_checkpoints", (0, control["last_depth"]))
    left, right = ((stamps or {}).get(r["candidate"]) for r in (row, control))
    gap = control[timing] - row[timing]
    bound = _clock_error(row[timing], control[timing])
    support = dict(observed_saving_seconds=gap, timing_basis=timing)
    if (timing != "native_seconds" and left and right and 0 <= start < end < min(len(left), len(right))):
        bound = _clock_error(left[end], right[end])
        mid = (start + end) // 2
        if start < mid < end:
            durations = [(t[mid] - t[start], t[end] - t[mid]) for t in (left, right)]
            if all(min(pair) > _clock_error(t[end]) for pair, t in zip(durations, (left, right))):
                deltas = [b - a for a, b in zip(*durations)]
                support.update(block_savings_seconds=deltas, direction_changes=min(deltas) < 0 < max(deltas))
    # This decision ranks only the observed common work. Disagreement
    # is passed on to replay pricing rather than adding a fixed margin.
    support["recording_error_seconds"] = bound
    evidence.setdefault("prefix_timing_support", {})[row["candidate"]] = support
    return gap > bound


def _choose_measured(preset, reports, evidence, stamps=None, *, timed_out_pushes=None):
    base, *alternatives = reports
    balanced_reference_work = None
    if preset == "maxmemory" and base["scope"] == "MATCHED_PREFIX" and stamps:
        # Replay balanced's ranking on the original reports. Its
        # representative window can choose a different reference, while the
        # slowdown and physical peaks here still cover the whole common cap.
        reference_evidence = {
            "status": "INCONCLUSIVE",
            "candidates": evidence["candidates"],
            "product_rank_domains": evidence.get("product_rank_domains", {}),
            "dense_plan_recipes": evidence.get("dense_plan_recipes", {}),
            "excluded": evidence.get("excluded", {}),
        }
        reference, decision = _choose_measured("balanced", [dict(row) for row in reports], reference_evidence, stamps)
        if decision.get("timing_basis") == "heavy_commit_seconds":
            balanced_reference_work = {
                "candidate": reference,
                "timing_basis": decision["timing_basis"],
                "expansion_checkpoints": decision["heavy_window_checkpoints"],
            }
    # Both history policies can add substantial work or allocations after
    # a short probe. Only complete traversals establish their performance.
    full_history_arms = {"hash_full_history", *COLD_HISTORY_MEDIA}
    if base["candidate"] in COLD_HISTORY_MEDIA and base["scope"] != "FULL_BFS":
        return base["candidate"], evidence
    compatible = [row for row in alternatives if row["scope"] == base["scope"]
                  and row["last_depth"] == base["last_depth"]
                  and (row["candidate"] not in full_history_arms or row["scope"] == "FULL_BFS")]
    if not compatible:
        return base["candidate"], evidence
    comparable = [base, *compatible]

    for arm, control_arm in DENSE_COLOR_CONTROLS.items():
        color = next((row for row in comparable if row["candidate"] == arm), None)
        if color is None:
            continue
        control = next((row for row in comparable if row["candidate"] == control_arm), None)
        candidate = color["dense_color_layout"]
        comparison_key = _dense_color_comparison_key(arm)
        if (control is None and _dense_color_control_capacity_refused(control_arm, evidence.get("excluded"))
                and all(row["candidate"] != control_arm for row in reports)):
            # Keep the capacity-only recipe in the same-work preset race.
            # Its receipt cannot establish a two- versus three-bit speedup.
            evidence[comparison_key] = {
                "status": "CONTROL_CAPACITY_REFUSED",
                "control": control_arm,
                "candidate_bytes_by_rank": candidate["storage_bytes_by_rank"],
            }
            continue
        if (not _matched_rank_geometry(color, control)
                or color.get("admitted_batches") is None
                or color["admitted_batches"] != control.get("admitted_batches")
                or candidate["shape"] != control["dense_color_layout"]["shape"]
                or candidate["workspace_bytes_by_rank"] != control["dense_color_layout"]["workspace_bytes_by_rank"]):
            evidence[comparison_key] = "MATCHED_CONTROL_UNAVAILABLE"
            comparable.remove(color)
        else:
            evidence[comparison_key] = {
                "control_bytes_by_rank": control["dense_color_layout"]["storage_bytes_by_rank"],
                "candidate_bytes_by_rank": candidate["storage_bytes_by_rank"],
            }
    if base not in comparable:
        return base["candidate"], evidence

    wide_filter = next((row for row in comparable if row["candidate"] in WIDE_SENDER_FILTER_CONTROLS), None)
    wide_control = None
    if wide_filter is not None:
        control = WIDE_SENDER_FILTER_CONTROLS[wide_filter["candidate"]]
        wide_control = next((row for row in comparable if row["candidate"] == control), None)
        wide_end = wide_filter["last_depth"] + int(wide_filter["scope"] == "FULL_BFS")
        filtered = _wide_sender_counts_between(wide_filter, 0, wide_end)
        reference = _wide_sender_counts_between(wide_control, 0, wide_end) if wide_control else None
        matched = (_matched_compact_hash_geometry(wide_filter, wide_control, wide_filter=True)
                   and wide_filter.get("admitted_batches") is not None
                   and wide_filter["admitted_batches"] == wide_control.get("admitted_batches")
                   and wide_filter.get("generator_counts") == wide_control.get("generator_counts")
                   and filtered is not None and reference is not None
                   and any(filtered["policy_removed_by_rank"])
                   and filtered["raw_by_rank"] == reference["raw_by_rank"]
                   and filtered.get("generated_by_rank") == reference.get("generated_by_rank")
                   and wide_filter.get("boundary_filter_shape") == wide_control.get("boundary_filter_shape"))
        if not matched:
            evidence["wide_sender_filter_comparison"] = "MATCHED_CONTROL_UNAVAILABLE"
            if wide_filter is base:
                return base["candidate"], evidence
            comparable.remove(wide_filter)
            wide_filter = None

    loop_free = next((row for row in compatible if row["candidate"] == LOOP_FREE_HASH_ARM), None)
    if loop_free is not None:
        end = base["last_depth"] + int(base["scope"] == "FULL_BFS")
        matched = (
            base.get("loop_route") == "all-generators"
            and _matched_rank_geometry(loop_free, base)
            and base.get("admitted_batches") is not None
            and loop_free.get("admitted_batches") == base["admitted_batches"]
            and all(_loop_counts_between(row, 0, end) is not None for row in (base, loop_free))
        )
        if not matched:
            evidence["loop_route_comparison"] = "MATCHED_COUNTERS_UNAVAILABLE"
            comparable.remove(loop_free)
            loop_free = None

    grouped = next((row for row in comparable if row["candidate"] == "ranked_dense_grouped"), None)
    if grouped is not None:
        control = next((row for row in comparable if row["candidate"] == "ranked_dense"), None)
        grouped_index = grouped["dense_prefix_index_by_rank"]
        control_index = control.get("dense_prefix_index_by_rank") if control is not None else None
        if not control_index or any(index["prefix_layout"] != "flat" for index in control_index):
            evidence["dense_prefix_comparison"] = "FLAT_CONTROL_UNAVAILABLE"
        elif (not _matched_rank_geometry(grouped, control)
              or grouped.get("admitted_batches") is None
              or grouped["admitted_batches"] != control.get("admitted_batches")
              or [index["capacity_tiles"] for index in grouped_index]
              != [index["capacity_tiles"] for index in control_index]):
            evidence["dense_prefix_comparison"] = "CONTROL_GEOMETRY_UNVERIFIED"
        elif preset == "balanced" and (
            any(row.get("dense_prefix_scope_unverified") for row in (grouped, control))
            or not any(index["sequential_layers"] for index in grouped_index)
            or not any(index["sequential_layers"] for index in control_index)
        ):
            evidence["dense_prefix_comparison"] = "SEQUENTIAL_SCAN_NOT_VERIFIED_IN_PREFIX"
        else:
            evidence["dense_prefix_comparison"] = {
                "flat_index_by_rank": control_index, "grouped_index_by_rank": grouped_index,
                "sequential_scan_required": preset == "balanced",
            }
        if isinstance(evidence["dense_prefix_comparison"], str):
            if grouped is base:
                return base["candidate"], evidence
            comparable.remove(grouped)
            grouped = None

    # Use identical timing boundaries across arms. Some engines only expose the
    # native expansion time for the entire capped run.
    stamp_arms = sum(row["commit_seconds"] is not None for row in comparable)
    native_arms = sum(row["native_seconds"] is not None for row in comparable)
    use_stamp = base["scope"] == "MATCHED_PREFIX" and base["commit_seconds"] is not None and (
        base["native_seconds"] is None or stamp_arms >= native_arms
    )
    timing = "commit_seconds" if use_stamp else "native_seconds"
    # Native sequential counters cover the entire completed run. They cannot
    # establish whether a grouped scan ran within a narrower heavy window.
    if preset == "balanced" and base["scope"] == "MATCHED_PREFIX" and grouped is None:
        window = _heavy_prefix_window(base["layer_sizes"])
        if stamps and window is not None:
            first, last = window
            # A migration begins after its layer is committed. Comparing only
            # the heavy window could credit the new ownership after skipping
            # the cost of the transfer that produced it.
            if any(0 <= row.get("dense_owner_migrated_at", -1) < first for row in comparable):
                evidence["heavy_window_excluded"] = "DENSE_OWNER_MIGRATION_BEFORE_WINDOW"
                window = None
            elif any(0 <= row.get("generation_first_delegated_depth", -1) < first for row in comparable):
                evidence["heavy_window_excluded"] = "FIRST_GENERATION_DELEGATION_BEFORE_WINDOW"
                window = None
            elif any("rank_prefilter_first_removal_depth" in row for row in comparable):
                # The samples used to choose the runtime policy precede the
                # first active wave. Charge them to the same prefix.
                evidence["heavy_window_excluded"] = "SENDER_PREFILTER_PROBE_OUTSIDE_WINDOW"
                window = None
            elif wide_filter is not None:
                evidence["heavy_window_excluded"] = "SENDER_PREFILTER_PROBE_OUTSIDE_WINDOW"
                window = None
            elif any(row.get("dense_pull_layers_by_rank") and not first <= row.get("dense_first_pull_depth", -1) < last
                     for row in comparable):
                evidence["heavy_window_excluded"] = "PULL_NOT_VERIFIED_IN_HEAVY_WINDOW"
                window = None
            elif loop_free is not None and any(
                _loop_counts_between(row, first, last) is None for row in (base, loop_free)
            ):
                evidence["heavy_window_excluded"] = "LOOP_ROUTE_COUNTERS_UNAVAILABLE_IN_WINDOW"
                window = None
        if stamps and window is not None:
            first, last = window
            durations = {}
            for row in comparable:
                timestamps = stamps.get(row["candidate"])
                if timestamps and len(timestamps) > last:
                    seconds = _seconds(timestamps[last] - timestamps[first])
                    if seconds is not None:
                        durations[row["candidate"]] = seconds
            if len(durations) == len(comparable):
                timing = "heavy_commit_seconds"
                evidence["heavy_window_checkpoints"] = [first, last]
                evidence["heavy_window_expanded_parents"] = sum(base["layer_sizes"][first:last])
                for row in comparable:
                    row[timing] = durations[row["candidate"]]
    if base[timing] is None:
        return base["candidate"], evidence
    comparable = [row for row in comparable if row[timing] is not None]
    # A scalar control can itself lose to canonical Push. Its measured
    # execution is still essential to isolate grouping in the new basis.
    measured_coordinates = {row["candidate"]: row for row in comparable}
    for candidate in tuple(comparable):
        control_key = _layout_control(candidate["candidate"], evidence["candidates"])
        if control_key is None:
            continue
        control = measured_coordinates.get(control_key)
        comparison = _coordinate_layout_comparison(candidate, control, evidence, stamps)
        evidence.setdefault("coordinate_layout_comparisons", {})[candidate["candidate"]] = comparison
        if not isinstance(comparison, dict):
            comparable.remove(candidate)
    for candidate in tuple(comparable):
        control_key = DENSE_COORDINATE_PULL_CONTROLS.get(candidate["candidate"])
        if control_key is None:
            continue
        control = measured_coordinates.get(control_key)
        if control is None and candidate["candidate"] in (timed_out_pushes or {}):
            # A completed scalar Pull can be a reference for another
            # basis or for grouping. No inference about Push is possible.
            evidence.setdefault("coordinate_pull_comparisons", {})[candidate["candidate"]] = "PUSH_CONTROL_TIMED_OUT"
            continue
        comparison = _coordinate_pull_comparison(candidate, control, timing, evidence, preset)
        evidence.setdefault("coordinate_pull_comparisons", {})[candidate["candidate"]] = comparison
        if not isinstance(comparison, dict):
            comparable.remove(candidate)
    if base not in comparable:
        return base["candidate"], evidence
    carousel = next((row for row in comparable if row["candidate"] == COMPACT_CAROUSEL_ARM), None)
    if carousel is not None:
        control_key = compact_carousel_control(evidence["candidates"])
        control = next((row for row in comparable if row["candidate"] == control_key), None)
        if control is None:
            evidence["compact_carousel_comparison"] = "MATCHED_CONTROL_UNAVAILABLE"
        elif (not _matched_compact_hash_geometry(carousel, control)
                or carousel.get("admitted_batches") is None
                or carousel["admitted_batches"] != control.get("admitted_batches")
                or carousel["compact_carousel_shape"] != control.get("compact_carousel_shape")):
            evidence["compact_carousel_comparison"] = "CONTROL_GEOMETRY_UNVERIFIED"
        elif carousel[timing] >= control[timing]:
            evidence["compact_carousel_comparison"] = "MATCHED_CONTROL_FASTER_OR_EQUAL"
        else:
            evidence["compact_carousel_comparison"] = {
                "control": control_key, "timing_basis": timing,
                "carousel_seconds": carousel[timing], "control_seconds": control[timing],
            }
        if not isinstance(evidence["compact_carousel_comparison"], dict):
            if carousel is base:
                return base["candidate"], evidence
            comparable.remove(carousel)
    if wide_filter is not None and wide_filter in comparable:
        if wide_control not in comparable or wide_filter[timing] >= wide_control[timing]:
            evidence["wide_sender_filter_comparison"] = "MATCHED_CONTROL_FASTER_OR_UNMEASURED"
            if wide_filter is base:
                return base["candidate"], evidence
            comparable.remove(wide_filter)
        else:
            comparison = dict(filtered, control=wide_control["candidate"],
                              expansion_checkpoints=[0, wide_end], timing_basis=timing,
                              adaptive_seconds=wide_filter[timing], control_seconds=wide_control[timing])
            if wide_filter["scope"] == "MATCHED_PREFIX" and stamps:
                work_window = _heavy_prefix_window(wide_filter["layer_sizes"])
                if work_window is not None:
                    first, last = work_window
                    filtered_work = _wide_sender_counts_between(wide_filter, first, last)
                    reference_work = _wide_sender_counts_between(wide_control, first, last)
                    durations = [
                        _seconds(times[last] - times[first]) if len(times) > last else None
                        for row in (wide_filter, wide_control) if (times := stamps.get(row["candidate"]))
                    ]
                    if (filtered_work is not None and reference_work is not None
                            and filtered_work["raw_by_rank"] == reference_work["raw_by_rank"]
                            and filtered_work.get("generated_by_rank") == reference_work.get("generated_by_rank")
                            and len(durations) == 2 and all(durations)):
                        comparison["heavy_window"] = dict(
                            filtered_work, expansion_checkpoints=[first, last],
                            adaptive_seconds=durations[0], control_seconds=durations[1],
                        )
            evidence["wide_sender_filter_comparison"] = comparison
    if loop_free is not None and loop_free in comparable:
        end = base["last_depth"] + int(base["scope"] == "FULL_BFS")
        first, last = evidence.get("heavy_window_checkpoints", (0, end))
        control_counts = _loop_counts_between(base, first, last)
        filtered_counts = _loop_counts_between(loop_free, first, last)
        if sum(filtered_counts) < sum(control_counts):
            evidence["loop_route_comparison"] = {
                "control_candidates_by_rank": control_counts,
                "filtered_candidates_by_rank": filtered_counts,
                "expansion_checkpoints": [first, last],
                "last_depth": base["last_depth"],
            }
        else:
            evidence["loop_route_comparison"] = "NO_CANDIDATE_REDUCTION"
            comparable.remove(loop_free)
    for prefilter in tuple(comparable):
        candidate = prefilter["candidate"]
        control_key = _RANK_PREFILTER_CONTROLS.get(candidate)
        if control_key is None:
            continue
        control = next((row for row in comparable if row["candidate"] == control_key), None)
        end = prefilter["last_depth"] + int(prefilter["scope"] == "FULL_BFS")
        models = prefilter.get("rank_prefilter_evidence_models")
        exercised = prefilter.get("rank_prefilter_first_removal_depth", end) < end and models is not None
        matched = (_matched_rank_geometry(prefilter, control)
                   and prefilter.get("admitted_batches") is not None
                   and prefilter.get("admitted_batches") == control.get("admitted_batches"))
        if matched and candidate == CYCLIC_ADJACENT_PREFILTER_ARM:
            matched = control.get("cyclic_adjacent_without_prefilter") is True
        if not exercised:
            comparison = "POLICY_NOT_EXERCISED_IN_PREFIX"
        elif not matched:
            comparison = "MATCHED_CONTROL_UNAVAILABLE"
        else:
            comparison = {
                "first_filtered_depth": prefilter["rank_prefilter_first_removal_depth"],
                "evidence_models": models,
                "timing_basis": timing, "adaptive_seconds": prefilter[timing], "control_seconds": control[timing],
            }
        evidence.setdefault("rank_prefilter_comparisons", {})[candidate] = comparison
        if candidate == "ranked_dense_product_prefilter":
            evidence["rank_prefilter_comparison"] = comparison
        if prefilter is not base and (not exercised or not matched or prefilter[timing] >= control[timing]):
            comparable.remove(prefilter)
    delegation = next((row for row in comparable if row["candidate"] == _HASH_GENERATION_ARM), None)
    if delegation is not None:
        control = next((row for row in comparable if row["candidate"] == _HASH_GENERATION_CONTROL), None)
        if control is None:
            comparison = "MATCHED_CONTROL_UNAVAILABLE"
        elif not _matched_compact_hash_geometry(delegation, control):
            comparison = "CONTROL_GEOMETRY_UNVERIFIED"
        elif delegation[timing] >= control[timing]:
            comparison = "MATCHED_CONTROL_FASTER_OR_EQUAL"
        else:
            comparison = _compare_generation_work(delegation, control, timing, stamps, evidence)
        evidence["hash_generation_comparison"] = comparison
        if isinstance(comparison, str):
            comparable.remove(delegation)
    joint_control = next((row for row in comparable if row["candidate"] == DENSE_DIRECT_JOINT_CONTROL), None)
    joint_scalar = next((row for row in comparable if row["candidate"] == DENSE_DIRECT_OWNER_CONTROL), None)
    for dense_delegation in tuple(row for row in comparable if row["candidate"] in DENSE_GENERATION_ARMS):
        candidate = dense_delegation["candidate"]
        control_name = _dense_generation_control(candidate, evidence["candidates"])
        control = next((row for row in comparable if row["candidate"] == control_name), None)
        if (not _matched_rank_geometry(dense_delegation, control)
              or dense_delegation.get("admitted_batches") is None
              or dense_delegation["admitted_batches"] != control.get("admitted_batches")
              or dense_delegation.get("dense_generation_shape") is None
              or dense_delegation["dense_generation_shape"] != control.get("dense_generation_shape")):
            comparison = "MATCHED_DIRECT_CONTROL_UNAVAILABLE"
        elif dense_delegation[timing] >= control[timing]:
            comparison = "MATCHED_CONTROL_FASTER_OR_EQUAL"
        else:
            comparison = _compare_generation_work(dense_delegation, control, timing, stamps, evidence)
            if isinstance(comparison, dict):
                comparison["parent_overlap"] = dense_delegation["generation_parent_overlap"]
        evidence[_dense_generation_comparison_key(candidate)] = comparison
        if isinstance(comparison, str):
            comparable.remove(dense_delegation)
    joint = next((row for row in comparable if row["candidate"] == DENSE_DIRECT_JOINT_ARM), None)
    if joint is not None:
        end = joint["last_depth"] + int(joint["scope"] == "FULL_BFS")
        first, last = evidence.get("heavy_window_checkpoints", (0, end))
        depths = joint.get("dense_owner_migration_depths", ())
        whole = "commit_seconds" if timing == "heavy_commit_seconds" else timing
        if not any(first <= depth < last for depth in depths):
            comparison = "JOINT_MIGRATION_NOT_EXERCISED"
        elif any(not _matched_rank_geometry(joint, control)
                 or joint.get("admitted_batches") is None
                 or joint["admitted_batches"] != control.get("admitted_batches")
                 for control in (joint_control, joint_scalar)):
            comparison = "MATCHED_JOINT_CONTROL_UNAVAILABLE"
        elif (joint.get("dense_joint_shape") != joint_control.get("dense_joint_shape")
              or joint.get("dense_joint_policy") is None
              or joint.get("generation_parent_overlap") != joint_control.get("generation_parent_overlap")
              or joint.get("generation_transfers",{}).get("cost_model") != joint_control.get("generation_transfers",{}).get("cost_model")):
            comparison = "JOINT_PIPELINE_GEOMETRY_UNVERIFIED"
        elif any(_seconds(row.get(whole)) is None for row in (joint, joint_control, joint_scalar)):
            comparison = "JOINT_WHOLE_WORK_TIMING_UNAVAILABLE"
        elif any(joint[timing] >= control[timing] or joint[whole] >= control[whole]
                 for control in (joint_control, joint_scalar)):
            comparison = "MATCHED_JOINT_CONTROL_FASTER_OR_EQUAL"
        else:
            comparison = dict(
                control=DENSE_DIRECT_JOINT_CONTROL, scalar_control=DENSE_DIRECT_OWNER_CONTROL,
                expansion_checkpoints=[first, last], depths=list(depths),
                pairs=joint["dense_direct_owner_pairs"], policy=joint["dense_joint_policy"],
                measured_transfers=_generation_window(joint["generation_transfers"], first, last),
                parent_overlap=joint["generation_parent_overlap"], timing_basis=timing,
                adaptive_seconds=joint[timing], control_seconds=joint_control[timing],
                whole_work_comparison=dict(timing_basis=whole, adaptive_seconds=joint[whole],
                                           control_seconds=joint_control[whole], scalar_seconds=joint_scalar[whole]),
            )
            if "cost_model" in joint["generation_transfers"]:
                comparison["generation_cost_model"]=joint["generation_transfers"]["cost_model"]
            if comparison["measured_transfers"] is None:
                comparison = "JOINT_DELEGATION_SCOPE_UNVERIFIED"
        evidence["dense_direct_joint_comparison"] = comparison
        if isinstance(comparison, str):
            comparable.remove(joint)
    direct_owner = next((row for row in comparable if row["candidate"] == DENSE_DIRECT_OWNER_ARM), None)
    if direct_owner is not None:
        control = next((row for row in comparable if row["candidate"] == DENSE_DIRECT_OWNER_CONTROL), None)
        end = direct_owner["last_depth"] + int(direct_owner["scope"] == "FULL_BFS")
        first, last = evidence.get("heavy_window_checkpoints", (0, end))
        depths = direct_owner.get("dense_owner_migration_depths", ())
        if not any(first <= depth < last for depth in depths):
            comparison = "MIGRATION_NOT_EXERCISED"
        elif (not _matched_rank_geometry(direct_owner, control)
              or direct_owner.get("admitted_batches") is None
              or direct_owner["admitted_batches"] != control.get("admitted_batches")
              or direct_owner["dense_direct_owner_codec"] != control["dense_direct_owner_codec"]):
            comparison = "MATCHED_DIRECT_CONTROL_UNAVAILABLE"
        elif direct_owner[timing] >= control[timing]:
            comparison = "MATCHED_CONTROL_FASTER_OR_EQUAL"
        else:
            comparison = {
                "depths": list(depths), "expansion_checkpoints": [first, last],
                "pairs": [pair for depth, pair in zip(depths, direct_owner["dense_direct_owner_pairs"])
                          if first <= depth < last],
                "timing_basis": timing, "adaptive_seconds": direct_owner[timing],
                "control_seconds": control[timing],
            }
        evidence["dense_direct_owner_comparison"] = comparison
        if isinstance(comparison, str):
            comparable.remove(direct_owner)
    interval = next((row for row in comparable if row["candidate"] == DENSE_MIXED_INTERVAL_ARM), None)
    if interval is not None:
        control = next((row for row in comparable if row["candidate"] == DENSE_MIXED_INTERVAL_CONTROL), None)
        if (not _matched_rank_geometry(interval, control)
                or interval.get("admitted_batches") is None
                or interval["admitted_batches"] != control.get("admitted_batches")
                or _mixed_interval_work_shape(interval) != _mixed_interval_work_shape(control)):
            evidence["dense_mixed_interval_comparison"] = "MATCHED_CONTROL_UNAVAILABLE"
            comparable.remove(interval)
            composite = next((row for row in comparable
                              if row["candidate"] == DENSE_INTERVAL_GENERATION_ARM), None)
            if composite is not None:
                evidence[_dense_generation_comparison_key(DENSE_INTERVAL_GENERATION_ARM)] = "INTERVAL_CONTROL_UNVERIFIED"
                comparable.remove(composite)
        else:
            evidence["dense_mixed_interval_comparison"] = {
                "timing_basis": timing, "interval_seconds": interval[timing], "cyclic_seconds": control[timing],
            }
    adaptive = next((row for row in comparable if row["candidate"] == DENSE_OWNER_ARM), None)
    if adaptive is not None:
        control = next((row for row in comparable if row["candidate"] == DENSE_OWNER_CONTROL), None)
        migration = adaptive.get("dense_owner_migrated_at")
        last_source_end = adaptive["last_depth"] + int(adaptive["scope"] == "FULL_BFS")
        first, last = evidence.get("heavy_window_checkpoints", (0, last_source_end))
        if (migration is None or not first <= migration < last
                or adaptive.get("dense_owner_adaptation_enabled") is not True):
            comparison = "MIGRATION_NOT_EXERCISED"
        elif control is None:
            comparison = "MATCHED_CONTROL_UNAVAILABLE"
        elif (not _matched_rank_geometry(adaptive, control)
              or adaptive.get("admitted_batches") is None
              or adaptive["admitted_batches"] != control.get("admitted_batches")
              or control.get("dense_owner_adaptation_enabled") is True
              or control.get("dense_owner_migrated_at") is not None):
            comparison = "CONTROL_GEOMETRY_UNVERIFIED"
        elif preset == "balanced" and adaptive[timing] >= control[timing]:
            comparison = "MATCHED_CONTROL_FASTER_OR_EQUAL"
        else:
            comparison = {
                "depth": migration,
                "timing_basis": timing,
                "adaptive_seconds": adaptive[timing],
                "control_seconds": control[timing],
            }
        evidence["dense_owner_adaptation_comparison"] = comparison
        if isinstance(comparison, str):
            if adaptive is base:
                return base["candidate"], evidence
            comparable.remove(adaptive)
    for candidate, (_, action) in _DENSE_PULL_CONTROLS.items():
        pull = next((row for row in comparable if row["candidate"] == candidate), None)
        if pull is None:
            continue
        local = candidate in LOCAL_PULL_ARMS
        qualified = candidate in evidence.get("product_rank_domains", {})
        control_name = _dense_pull_control(candidate, evidence["candidates"])
        push = next((row for row in comparable if row["candidate"] == control_name), None)
        pull_depth = pull.get("dense_first_pull_depth")
        # Alignment can shorten the measured prefix after reading pilot receipts.
        if pull_depth is None:
            pull_executed = not qualified and not pull.get("pull_tail_trimmed")
        else:
            pull_executed = pull_depth < pull["last_depth"] + int(pull["scope"] == "FULL_BFS")
        matched = push is not None and (candidate == _XOR_PULL_ARM and not qualified or (
            _matched_rank_geometry(pull, push)
            and pull.get("admitted_batches") == push.get("admitted_batches")
        ))
        if local and matched:
            matched = (pull["dense_local_direct_action"] == push["dense_local_direct_action"]
                       and pull.get("admitted_batches") is not None
                       and not push.get("dense_pull_layers_by_rank"))
        if qualified and matched:
            if candidate == _XOR_PULL_ARM:
                matched = (pull.get("xor_push_shape") is not None
                           and pull["xor_push_shape"] == push.get("xor_push_shape")
                           and pull.get("admitted_batches") is not None
                           and pull.get("xor_pull_exchange") is not None
                           and not push.get("dense_pull_layers_by_rank"))
            else:
                matched = _matched_mixed_pull_shape(pull, push)
        key = "local_pull_comparison" if local else "xor_pull_comparison" if action == "xor" else "mixed_pull_comparison"
        if not pull_executed or not matched or ((preset == "balanced" or local) and pull[timing] >= push[timing]):
            evidence[key] = (
                "PULL_NOT_EXERCISED_IN_PREFIX" if not pull_executed else
                "MATCHED_PUSH_UNAVAILABLE" if push is None else
                "CONTROL_GEOMETRY_UNVERIFIED" if not matched else "MATCHED_PUSH_FASTER_OR_EQUAL"
            )
            if pull is base:
                return base["candidate"], evidence
            comparable.remove(pull)
        elif local:
            evidence[key] = {"control": control_name, "action": action}
        elif candidate == _XOR_PULL_ARM:
            evidence[key] = {"control": control_name, "push_shape": pull.get("xor_push_shape"),
                             "exchange": pull.get("xor_pull_exchange"), "first_source_depth": pull_depth,
                             "committed_layers_by_rank": pull["dense_pull_layers_by_rank"]
                             if pull["scope"] == "FULL_BFS" else None}
        else:
            evidence[key] = {"control": control_name, "push_shape": pull.get("mixed_push_shape"),
                             "policy": pull.get("dense_mixed_tail_policy")}
    if len(comparable) < 2:
        return base["candidate"], evidence
    fastest = min(comparable, key=lambda row: row[timing])
    prefix = base["scope"] == "MATCHED_PREFIX"
    resolved = {row["candidate"] for row in comparable
                if (_resolved_prefix(row, base, timing, stamps, evidence) if prefix else row[timing] < base[timing])}
    balanced = fastest if fastest["candidate"] in resolved else base
    if balanced_reference_work is not None:
        evidence["balanced_reference_work"] = balanced_reference_work
        balanced = next((row for row in comparable if row["candidate"] == balanced_reference_work["candidate"]), None)
        if balanced is None:
            return base["candidate"], evidence
    evidence.update(scope=base["scope"], timing_basis=timing, matched_depth=base["last_depth"],
                    matched_states=base["states"], balanced_reference=balanced["candidate"],
                    matched_layer_sizes=base["layer_sizes"], compared_candidates=[row["candidate"] for row in comparable],
                    compared_seconds={row["candidate"]: row[timing] for row in comparable})
    if preset == "balanced":
        return balanced["candidate"], dict(evidence, status="MEASURED")

    return _choose_capacity_cohort(base, comparable, balanced, timing, resolved, evidence)


def confirmed_capacity_cohort(selection, row):
    """Reproduce the original full-work decision before promoting retained output."""
    key, status = selection.get("selected"), selection.get("status")
    compared = selection.get("compared_seconds")
    if (not isinstance(compared, dict) or len(compared) < 2 or not row.get("layer_sizes")
            or row.get("candidate") != key or row.get("native_seconds") != compared.get(key)
            or selection.get("scope") != "FULL_BFS" or selection.get("timing_basis") != "native_seconds"):
        return False
    names = selection.get('compared_candidates')
    if (selection.get('balanced_reference_scope') != 'MATCHED_PILOT_COHORT'
            or not isinstance(names, list) or len(names) != len(compared)
            or set(names) != set(compared)):
        return False
    # Rebuild only the original, ordered full-work cohort. Never borrow a
    # prefix, a cached timing, or a second launch with the same duration.
    cohort = []
    for name in names:
        matches = [r for r in selection['attempts'] if r.get('candidate') == name
                   and r.get('native_seconds') == compared[name]
                   and r.get('scope') == 'FULL_BFS' and r.get('layer_sizes') == row['layer_sizes']
                   and r.get('reason') in _FULL_REASONS
                   and not r.get('comparison_excluded') and not r.get('reused_full_pilot')]
        if len(matches) != 1 or not _seconds(compared[name]):
            return False
        cohort.append(dict(matches[0]))
    reference = min(cohort, key=lambda r: r['native_seconds'])
    if reference['candidate'] != selection.get('balanced_reference'):
        return False
    resolved = {row['candidate'] for row in cohort if row['native_seconds'] < cohort[0]['native_seconds']}
    winner, decision = _choose_capacity_cohort(cohort[0], cohort, reference, 'native_seconds', resolved, {})
    if winner != key or decision['status'] != status:
        return False
    return True


def _choose_capacity_cohort(base, comparable, balanced, timing, resolved, evidence):
    """Apply the same capacity policy during selection and full-result publication."""
    # A separately requested Balanced run can select outside this cohort
    # or use different admitted geometry. These measurements guard only
    # this comparison, even when it contains a shared Balanced recipe.
    evidence["balanced_reference_scope"] = "MATCHED_PILOT_COHORT"
    reference_peaks = balanced.get("physical_peak_bytes_by_rank")
    if not reference_peaks:
        return base["candidate"], dict(evidence, status="PHYSICAL_PEAK_UNAVAILABLE")
    reference = max(reference_peaks)
    admissible = []
    compared_memory = False
    retained = balanced
    for row in comparable:
        comparison = _capacity_comparison(row, balanced, timing)
        if comparison is None:
            continue
        compared_memory |= row is not balanced
        peak, slowdown, limit = comparison
        row.update(slowdown_vs_balanced=slowdown, slowdown_limit=limit, guarded_peak_bytes=peak)
        if peak < reference:
            admissible.append((peak, row[timing], row["candidate"]))
    if not admissible:
        if compared_memory:
            return retained["candidate"], dict(evidence, status="NO_ADMISSIBLE_MEMORY_GAIN")
        return base["candidate"], dict(evidence, status="PHYSICAL_PEAK_UNAVAILABLE")
    return min(admissible)[2], dict(evidence, status="MEASURED")


def _layout_control(key, candidates):
    canonical = DENSE_LAYOUT_CONTROLS.get(key)
    if canonical is not None and canonical not in candidates and DENSE_COORDINATE_RECIPES[key].grouped_pull:
        # Q can create reuse where the original basis has no grouped kernel.
        # Compare the whole composition to canonical scalar Pull, plus a
        # separate same-Q scalar trial for the contribution of grouping.
        return DENSE_COORDINATE_PULL_CONTROLS[canonical]
    return canonical


def _beats_resident_leader(challenger, leader, stamps, evidence):
    """Compare against the best actual launch even if the parent lost."""
    from math import fsum
    from .pilot_value import production_work_samples, matched_rate_evidence

    key, best = challenger["candidate"], leader["candidate"]
    before, after = stamps.get(best), stamps.get(key)
    sizes = leader["layer_sizes"]
    rates = matched_rate_evidence(sizes, before, after)
    domain = leader["fixed_domain"]["domain"]
    walls = (leader.get("wall_seconds"), challenger.get("wall_seconds"))
    if (not rates or sizes != challenger.get("layer_sizes") or sum(sizes) > domain
            or any(not _seconds(w) or w < ts[-1] - ts[0] for w, ts in zip(walls, (before, after)))):
        return False
    mid = rates["shared_split"]
    work = sum(sizes[:-1])
    half = (len(sizes) - 1) // 2
    previous = sum(sizes[-1-2*half:-1-half])
    latest = sum(sizes[-1-half:-1])
    ceiling = min(domain - work, max(sizes[-1], latest * latest / previous))
    paths = production_work_samples(sizes, domain, ceiling, (leader, challenger))
    if not paths:
        return False
    future = dict(exchangeable=fsum(paths.values()) / len(paths), recent=next(reversed(paths.values())))
    prefix = walls[0] - walls[1]
    scenarios = {}
    for name, start in (("pooled", 0), ("reset", mid)):
        inputs = sum(sizes[start:-1])
        saving = fsum((before[-1], -before[start], -after[-1], after[start])) / inputs
        error = _clock_error(before[-1], before[start], after[-1], after[start]) / inputs
        scenarios[name] = {k: prefix + n * saving - _clock_error(*walls) - n * error
                           for k, n in future.items()}
    ok = all(min(row.values()) > 0 for row in scenarios.values())
    evidence.setdefault("resident_layout_decisions", {})[key] = dict(
        incumbent=best, matched_rates=rates, beats_incumbent=ok, prefix_wall_saving=prefix,
        remaining_inputs=future, conditional_net_after_clock_error=scenarios)
    return ok


def _coordinate_layout_comparison(candidate, control, evidence, stamps, *, resident=False):
    """Require actual matched generation and native timing for both layouts."""
    key = candidate["candidate"]
    recipes = evidence.get("dense_plan_recipes", {})
    reference_key = _layout_control(key, evidence["candidates"])
    recipe, reference = recipes.get(key, {}), recipes.get(reference_key, {})
    changed, canonical = candidate.get("cyclic_phase_rank", {}), (control or {}).get("cyclic_phase_rank", {})
    certificate = changed.get("certificate", {})
    plan = DENSE_COORDINATE_RECIPES[key]
    if plan.owner_layout == "mixed-rank-interval" and plan.coordinates.canonical_candidate is not None:
        # Q may change the generated program and its length. Hold the algorithm,
        # launch geometry and physical interval map fixed. Each program has its
        # own independently checked receipt.
        proof = certificate.get("layout") or {}
        if (proof.get("schema") != 3 or proof.get("canonical") != canonical.get("certificate")
                or not changed.get("layout_request_digest") or canonical.get("layout_request_digest")
                or changed.get("generation") != "compact-mixed" or not changed.get("shape")
                or any(r.get("layout") != "mixed-rank-interval" for r in changed["shape"])
                or changed.get("shape") != canonical.get("shape")
                or recipe.get("route_geometry") != reference.get("route_geometry")
                or recipe.get("logical_owners") != reference.get("logical_owners")
                or (changed.get("generation_operator") or {}).get("key")
                != (canonical.get("generation_operator") or {}).get("key")):
            return "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    elif plan.owner_layout == "mixed-rank-interval":
        # Moving the start's logical owner may also move a rounded-up row.
        # Check both actual maps before normalizing those differences away.
        other, base = changed.get("shape"), canonical.get("shape")
        if (not other or not base or changed.get("generation") != "compact-mixed"
                or changed.get("certificate") != canonical.get("certificate")
                or changed.get("generation_operator") != canonical.get("generation_operator")
                or recipe.get("route_geometry") != reference.get("route_geometry")
                or any(row.get("layout") != "mixed-rank-interval" for row in other)
                or any(row.get("layout") != "cyclic" for row in base)
                or _interval_transport(other) != _interval_transport(base)):
            return "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    elif (recipe.get("logical_owners") != reference.get("logical_owners")
          or changed.get("shape") != canonical.get("shape")
          or certificate.get("layout", {}).get("canonical") != canonical.get("certificate")):
        return "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    same_geometry = _matched_rank_geometry(candidate, control)
    if not same_geometry and control and candidate.get("fixed_domain") == control.get("fixed_domain") and (
            (control.get("fixed_domain") or {}).get("scope") == "RESIDENT_COORDINATE_PLANES"):
        # Both actual allocations use the certified owner length. Only the
        # unused legacy HASH estimate may differ across live admissions.
        same_geometry = (_same_dense_launch_shape(candidate.get("rank_geometry"), control.get("rank_geometry"))
                         and candidate.get("admitted_queue_capacities") == control.get("admitted_queue_capacities"))
    if (not same_geometry or control["candidate"] != reference_key
            or candidate.get("admitted_batches") is None
            or candidate["admitted_batches"] != control.get("admitted_batches")
            or recipe.get("generation") not in ("direct", "materialized")
            or recipe.get("generation") != reference.get("generation")
            or recipe.get("expansion_policy", "push") != reference.get("expansion_policy", "push")
            or recipe.get("frontier_bits") != reference.get("frontier_bits")
            or changed.get("generation") != canonical.get("generation")):
        return "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    left, right = (stamps or {}).get(key), (stamps or {}).get(control["candidate"])
    if not left or not right:
        return "POST_START_COMMIT_TIMING_UNAVAILABLE"
    first, last = 1, min(len(left), len(right)) - 1
    window = evidence.get("heavy_window_checkpoints")
    if window and window[0] >= 1 and window[1] <= last:
        first, last = window
    if first >= last:
        return "POST_START_COMMIT_WORK_UNAVAILABLE"
    changed_seconds, canonical_seconds = _seconds(left[last] - left[first]), _seconds(right[last] - right[first])
    changed_total, canonical_total = _seconds(candidate.get("native_seconds")), _seconds(control.get("native_seconds"))
    if any(value is None for value in (changed_seconds, canonical_seconds, changed_total, canonical_total)):
        return "MATCHED_CANONICAL_TIMING_UNAVAILABLE"
    if not resident and (canonical_seconds - changed_seconds <= _clock_error(left[last], right[last])
            or canonical_total - changed_total <= _clock_error(changed_total, canonical_total)):
        return "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING"
    return dict(control=control["candidate"], generation=recipe["generation"],
                comparison_scope=("LAYOUT_AND_GROUPING" if reference_key != DENSE_LAYOUT_CONTROLS[key]
                                  else "LAYOUT_ONLY"),
                timing_basis="post_start_commit_seconds", expansion_checkpoints=[first, last],
                layout_seconds=changed_seconds, canonical_seconds=canonical_seconds,
                layout_native_seconds=changed_total, canonical_native_seconds=canonical_total,
                model_status="MODEL_PROPOSAL_ONLY",
                model_target=(recipe.get("coordinate_proposal") or {}).get("model_target", "XOR_PULL_SOURCE_GROUPS"),
                actual_generation=(recipe.get("coordinate_proposal") or {}).get("actual_generation", (
                    "MIXED_AFFINE_PUSH" if recipe["generation"] == "direct" else "MATERIALIZED_AFFINE_PUSH")))


def _coordinate_pull_comparison(candidate, control, timing, evidence, preset):
    phase, reference = candidate.get("cyclic_phase_rank", {}), (control or {}).get("cyclic_phase_rank", {})
    grouping = phase.get("pull", {}).get("grouping")
    if grouping is None:
        without_pull = {key: value for key, value in phase.items() if key != "pull"}
    else:
        without_pull = dict(phase, pull={key: value for key, value in phase["pull"].items() if key != "grouping"})
    if (not _matched_rank_geometry(candidate, control) or candidate.get("admitted_batches") is None
            or candidate["admitted_batches"] != control.get("admitted_batches")
            or without_pull != reference or "pull" not in phase):
        return "MATCHED_SCALAR_PULL_UNAVAILABLE" if grouping is not None else "MATCHED_BINARY_PUSH_UNAVAILABLE"
    if grouping is not None and (candidate.get("dense_first_pull_depth") != control.get("dense_first_pull_depth")
                                 or not candidate.get("dense_pull_layers_by_rank")
                                 or candidate["dense_pull_layers_by_rank"] != control.get("dense_pull_layers_by_rank")):
        return "MATCHED_SCALAR_PULL_POLICY_UNAVAILABLE"
    first, last = evidence.get("heavy_window_checkpoints", (0, candidate["last_depth"]
                                                          + int(candidate["scope"] == "FULL_BFS")))
    if not first <= candidate.get("dense_first_pull_depth", -1) < last:
        return "PULL_NOT_EXERCISED_IN_MATCHED_WORK"
    if preset == "balanced" and candidate[timing] >= control[timing]:
        return "MATCHED_SCALAR_PULL_FASTER_OR_EQUAL" if grouping is not None else "MATCHED_BINARY_PUSH_FASTER_OR_EQUAL"
    # Source-word count is a static proposal. Contradictory whole-native timing
    # cannot turn a favorable slice into a grouped-kernel performance proof.
    if grouping is not None and preset == "balanced":
        whole = [_seconds(row.get("native_seconds")) for row in (candidate, control)]
        if any(value is None for value in whole) or whole[0] >= whole[1]:
            return "SCALAR_PULL_FASTER_OR_CONTRADICTORY_NATIVE_TIMING"
    return dict(control=control["candidate"], timing_basis=timing, pull=phase["pull"],
                generation_operator=phase["generation_operator"])


def _matched_rank_geometry(arm, control):
    return (control is not None and arm.get("rank_geometry") is not None
            and arm["rank_geometry"] == control.get("rank_geometry")
            and arm.get("admitted_queue_capacities") == control.get("admitted_queue_capacities"))


def _matched_compact_hash_geometry(arm, control, *, wide_filter=False):
    if control is None or arm.get("admitted_queue_capacities") != control.get("admitted_queue_capacities"):
        return False
    field = "compact_hash_pin_shape"
    if field not in arm and field not in control:
        return _matched_rank_geometry(arm, control)
    left, right = arm.get(field), control.get(field)
    if any(shape is None or shape.get("owner_weights_pinned") is not True for shape in (left, right)):
        return False
    geometry = _compact_hash_rank_geometry(arm.get("rank_geometry"), left)
    if (geometry is None or geometry != _compact_hash_rank_geometry(control.get("rank_geometry"), right)
            or arm.get("admitted_batches") is None or arm["admitted_batches"] != control.get("admitted_batches")):
        return False
    if wide_filter:
        # Wide filtering changes the policy field while preserving packet shape.
        left, right = [dict(shape, ranks=[{key: value for key, value in rank.items()
                                         if key != "wide_sender_filter_policy"} for rank in shape["ranks"]])
                       for shape in (left, right)]
    return left == right


def _partial_admission(report):
    """Legacy plans may omit a metric entirely, never on a subset of ranks."""
    ranks = report.get("segment_memory_by_rank")
    if not ranks:
        return False
    return (not isinstance(ranks, (list, tuple)) or not _covers_declared_ranks(report, len(ranks))
            or not all(isinstance(row, dict) for row in ranks)
            or any(any(key in row for row in ranks) and read(report) is None
                   for key, read in (("actual_queue_capacity", _admitted_queue_capacities),
                                     ("admitted_batch", _admitted_batches))))


def _rank_geometry(report):
    fields = ("world", "shards", "batch", "queue_capacity", "capacity", "state_bytes")
    plans = report.get("rank_plans")
    if not plans or not all(isinstance(plan, dict) and all(type(plan.get(key)) is int for key in fields)
                            for plan in plans):
        return None
    return [{key: plan[key] for key in fields} for plan in plans]


def _same_dense_launch_shape(measured, live):
    """Only the legacy table estimate may move after fresh native admission."""
    if not measured or not live or len(measured) != len(live):
        return False
    for before, after in zip(measured, live):
        for plan in (before, after):
            if (not isinstance(plan, dict) or any(type(plan.get(k)) is not int or plan[k] <= 0
                    for k in ("world", "shards", "batch", "queue_capacity", "capacity", "state_bytes"))
                    or plan["world"] != len(live) or plan["shards"] != 1 or plan["capacity"] < plan["batch"]):
                return False
        if dict(before, capacity=after["capacity"]) != after:
            return False
    return True


def _fixed_coordinate_planes(report, phase):
    """Only certified direct Push with all resident planes and no per-rank cap."""
    if (not phase or phase.get("generation") not in ("compact-xor", "compact-mixed")
            or not phase.get("certificate") or phase.get("pull")
            or report.get("state_archive") is not None):
        return None
    ranks = report.get("segment_memory_by_rank") or ()
    domain = phase.get("domain")
    if type(domain) is not int or not ranks or len(ranks) != report.get("world"):
        return None
    owners = []
    bits = ranks[0].get("bitmap_storage_bits_per_state")
    if bits not in (2, 3):
        return None
    shape = phase.get("shape") or ()
    layout = shape[0].get("layout", "cyclic") if shape else "cyclic"
    if phase.get("layout_request_digest"):
        proof = phase["certificate"].get("layout") or {}
        # The phase binds each native rank to the requested algebra.
        # Match the ownership ABI independently of the actual plane sizes.
        schema = proof.get("schema")
        if type(schema) is not int or len(shape) != len(ranks):
            return None
        if schema == 1:
            prime = phase["certificate"].get("prime")
            axes = proof.get("owner_axes")
            if (layout != "cyclic" or proof.get("execution_status") != "NATIVE_EXPLICIT_LAYOUT_V1"
                    or type(prime) is not int or prime < 2 or not isinstance(axes, list)
                    or axes != list(range(len(axes))) or prime ** len(axes) != len(ranks)):
                return None
        elif schema in (2, 3):
            interval = schema == 3
            if (layout != ("mixed-rank-interval" if interval else "cyclic")
                    or proof.get("owner_mode") != ("interval_rank" if interval else "cyclic_rank")
                    or proof.get("execution_status") != ("NATIVE_INTERVAL_LAYOUT_V3" if interval
                                                         else "NATIVE_CYCLIC_LAYOUT_V2")
                    or proof.get("owner_axes") != [] or type(proof.get("owner_world")) is not int
                    or proof["owner_world"] != len(ranks)):
                return None
        else:
            return None
    if layout != "cyclic" and (layout != "mixed-rank-interval"
                               or phase["generation"] != "compact-mixed" or len(shape) != len(ranks)):
        return None
    for rank in ranks:
        owner = rank.get("bitmap_logical_owner")
        if type(owner) is not int or not 0 <= owner < len(ranks) or owner in owners:
            return None
        rows = domain // len(ranks) + (owner < domain % len(ranks))
        size = 8 * ((rows + 31) // 32 if bits == 2 else 3 * ((rows + 63) // 64))
        if (rows < 1 or rank.get("resident_codec") != "dense-ranked-v1"
                or rank.get("bitmap_frontier") != "dense" or rank.get("bitmap_domain") != domain
                or rank.get("bitmap_owner_layout", "cyclic") != layout or rank.get("bitmap_owner_page") != 0
                or rank.get("bitmap_owner_rows") != rows or rank.get("rows_per_bank") != rows
                or rank.get("bitmap_storage_bits_per_state") != bits or rank.get("bitmap_storage_bytes") != size
                or rank.get("capacity_limit_per_rank", 0) is not None or rank.get("dense_archive") is not None):
            return None
        owners.append(owner)
    return dict(scope="RESIDENT_COORDINATE_PLANES", domain=domain, bits=bits, owners=owners)


def _dense_xor_allocation(report, phase):
    """Bind realized storage, separately from the generic planner's hash row estimate.

    Only the segmented Dense counter layout uses owner_len instead of plan.capacity
    here. The full coordinate and packet certificate is checked separately.
    """
    if (not phase or phase.get("generation") != "compact-xor" or not phase.get("generation_operator")
            or report.get("status") != "COMPLETE" or report.get("reason") not in _FULL_REASONS
            or report.get("state_archive") is not None):
        return None
    ranks = report["segment_memory_by_rank"]
    plans = _rank_geometry(report)
    if not plans or len(plans) != len(ranks) or not _same_dense_launch_shape(plans, plans):
        return None
    fields = ("device_total_bytes", "reserve_bytes", "bitmap_storage_bytes", "frontier_workspace_bytes",
              "queues_allocated_bytes", "transport_allocated_bytes", "transport_device_peak_bytes",
              "storage_allocated_bytes", "owner_spill_allocated_bytes", "owner_control_allocated_bytes",
              "batch_route_scratch_bytes", "segment_counter_allocated_bytes", "owner_lanes")
    result = []
    for i, (rank, shape) in enumerate(zip(ranks, phase["shape"])):
        rows = shape["rows"]
        plane = 8 * max(1, (rows + 63) // 64)
        budget = rank.get("storage_budget_bytes")
        if (rank.get("rank", i) != i or rank.get("segment_strategy") != "atomic"
                or rank.get("legacy_plan_capacity_is_not_the_segment_limit") is not True
                or rank.get("capacity_limit_is_hard") is not True or rank.get("capacity_limit_per_rank", 0) is not None
                or rank.get("dense_archive") is not None or rank.get("batch_recoveries") != 0
                or rank.get("rows_per_bank") != rows or rank.get("bitmap_storage_bits_per_state") != 3
                or rank.get("bitmap_bytes") != plane or rank.get("frontier_bitmap_bytes") != 2 * plane
                or rank.get("bitmap_storage_bytes") != 3 * plane
                or any(type(rank.get(k)) is not int or rank[k] < 0 for k in fields)
                or type(budget) is not int or budget < rank["storage_allocated_bytes"]
                or rank["reserve_bytes"] + rank["bitmap_storage_bytes"] > rank["device_total_bytes"]):
            return None
        result.append({key: rank[key] for key in fields})
    return result


def _admitted_queue_capacities(report):
    # rank_plans describe the requested shape. Segmented admission can
    # shrink the queues independently, including at an unchanged batch.
    ranks = report.get("segment_memory_by_rank") or ()
    if not ranks or not all(isinstance(row, dict) and type(row.get("actual_queue_capacity")) is int
                            and row["actual_queue_capacity"] > 0 for row in ranks):
        return None
    return [row["actual_queue_capacity"] for row in ranks]


def _admitted_batches(report):
    ranks = report.get("segment_memory_by_rank") or ()
    if not ranks or not all(isinstance(rank, dict) and type(rank.get("admitted_batch")) is int
                            and rank["admitted_batch"] > 0 for rank in ranks):
        return None
    return [rank["admitted_batch"] for rank in ranks]


def _admitted_hash_owner_cuts(report):
    """Validate the realized map independently of the prelaunch geometry."""
    cuts = report.get("owner_cuts")
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    if (type(world) is not int or not 1 <= world <= 128 or not isinstance(cuts, list) or len(cuts) != world + 1
            or any(type(cut) is not int for cut in cuts) or cuts[0] != 0 or cuts[-1] != 1 << 32
            or any(left >= right for left, right in zip(cuts, cuts[1:]))
            or not isinstance(ranks, (list, tuple)) or len(ranks) != world):
        return None
    rank_cuts = [rank.get("admitted_owner_cuts") if isinstance(rank, dict) else None for rank in ranks]
    if any(observed != cuts or any(type(cut) is not int for cut in observed) for observed in rank_cuts):
        return None
    return list(cuts)


def _dense_owner_migration_depths(ranks, last_depth):
    """Read a consistent committed migration sequence, including older receipts."""
    agreed = None
    for rank in ranks:
        first = rank.get("dense_owner_migrated_at")
        depths = rank.get("dense_owner_migration_depths", [] if first is None else [first])
        if (not isinstance(depths, list)
                or first is not None and type(first) is not int
                or first != (depths[0] if depths else None)
                or not all(type(depth) is int and 0 < depth <= last_depth for depth in depths)
                or any(left >= right for left, right in zip(depths, depths[1:]))
                or agreed is not None and depths != agreed):
            return None
        agreed = depths
    return agreed


def _dense_prefix_indexes(report):
    ranks = report.get("segment_memory_by_rank") or ()
    indexes = [rank.get("frontier_tile_index") for rank in ranks if isinstance(rank, dict)]
    fields = ("capacity_tiles", "prefix_bytes", "scan_workspace_bytes", "sequential_layers")
    if not ranks or len(indexes) != len(ranks) or not all(
        isinstance(index, dict) and index.get("prefix_layout") in ("flat", "grouped")
        and all(type(index.get(key)) is int and index[key] >= 0 for key in fields)
        and index["prefix_bytes"] > 0 and index["scan_workspace_bytes"] > 0
        for index in indexes
    ):
        return None
    return [{key: index[key] for key in ("prefix_layout", *fields)} for index in indexes]


def _dense_owner_swap_pairs(ranks, depths):
    world = len(ranks)
    pairs = ranks[0].get("dense_owner_migration_pairs", [])
    if (not isinstance(pairs, list) or len(pairs) != len(depths)
            or any(not isinstance(pair, list) or len(pair) != 2 or any(type(rank) is not int for rank in pair)
                   or not 0 <= pair[0] < pair[1] < world for pair in pairs)
            or any(rank.get("dense_owner_migration_pairs", []) != pairs for rank in ranks)):
        return None
    return pairs


def _bind_selected_pilot(evidence, attempt):
    for field in ("rank_geometry", "admitted_batches", "admitted_queue_capacities", "admitted_hash_owner_cuts",
                  "external_trial", "dense_prefix_index_by_rank", "dense_xor_allocation",
                  "dense_owner_migration_depths", "dense_owner_migration_pairs", "cold_history_by_rank",
                  "dense_generation_shape",
                  "dense_local_direct_action", "dense_direct_owner_codec", "dense_direct_owner_pairs",
                  "dense_joint_shape", "dense_joint_policy",
                  "dense_color_layout", "dense_mixed_interval_shape", "dense_weighted_interval_geometry",
                  "dense_weighted_interval_workspace", "compact_carousel_shape", "compact_hash_pin_shape",
                  "boundary_filter_shape", "generator_counts", "cyclic_phase_rank", "affine_packed",
                  "dense_first_pull_depth", "dense_pull_layers_by_rank"):
        key = f"selected_{field}"
        if field in attempt:
            evidence[key] = attempt[field]
        else:
            evidence.pop(key, None)


def _dormant_mixed_pull_pair(preset, selected, evidence, attempts=None, *, for_probe=False):
    if (preset != "balanced" or evidence.get("status") != "MEASURED"
            or evidence.get("scope") != "MATCHED_PREFIX"
            or selected != _dense_pull_control(_MIXED_PULL_ARM, evidence["candidates"])):
        return None
    rows = evidence["attempts"] if attempts is None else attempts
    control = next((row for row in rows if row["candidate"] == selected), {})
    hybrid = next((row for row in rows if row["candidate"] == _MIXED_PULL_ARM), {})
    layers = hybrid.get("layer_sizes")
    control_seconds, hybrid_seconds = control.get("commit_seconds"), hybrid.get("commit_seconds")
    batches = hybrid.get("admitted_batches")
    if (control.get("comparison_excluded") is not None
            or hybrid.get("comparison_excluded") != "PULL_NOT_EXERCISED"
            or control.get("scope") != "MATCHED_PREFIX" or hybrid.get("scope") != "MATCHED_PREFIX"
            or not layers or control.get("layer_sizes") != layers or evidence["matched_layer_sizes"][:len(layers)] != layers
            or not _matched_rank_geometry(hybrid, control) or not _matched_mixed_pull_shape(hybrid, control)
            or hybrid["rank_geometry"] != evidence.get("selected_rank_geometry")
            or hybrid.get("admitted_queue_capacities") != evidence.get("selected_admitted_queue_capacities")
            or batches != evidence.get("selected_admitted_batches")
            or control_seconds is None or hybrid_seconds is None
            or not for_probe and hybrid_seconds - control_seconds > _clock_error(hybrid_seconds, control_seconds)):
        return None
    return control, hybrid


def _keep_dormant_mixed_pull(preset, selected, evidence, attempts=None):
    """Carry an installed policy past a measured Push-only prefix."""
    pair = _dormant_mixed_pull_pair(preset, selected, evidence, attempts)
    if pair is None:
        return selected, evidence
    control, hybrid = pair
    shape = hybrid["mixed_push_shape"]
    evidence.update(selected=_MIXED_PULL_ARM, status=DORMANT_MIXED_PULL_STATUS, speed_status="UNVERIFIED",
                    mixed_pull_dormant_prefix={"control": selected, "push_seconds": control["commit_seconds"],
                                              "hybrid_seconds": hybrid["commit_seconds"],
                                              "committed_depth": hybrid["last_depth"],
                                              "policy": hybrid["dense_mixed_tail_policy"], "push_shape": shape})
    evidence["product_rank_domains"] = {**evidence.get("product_rank_domains", {}), _MIXED_PULL_ARM: shape[0]["domain"]}
    _bind_selected_pilot(evidence, hybrid)
    return _MIXED_PULL_ARM, evidence


def _mixed_pull_boundary_probe(preset, selected, screening, final_depth):
    # A mandatory Push control cannot prove the unexercised Pull cost.
    # The native tail gate can qualify a measured comparison, never a
    # production promotion of a demonstrably slower dormant policy.
    pair = _dormant_mixed_pull_pair(preset, selected, screening, for_probe=True)
    if pair is None:
        return None
    _, hybrid = pair
    layers = hybrid["layer_sizes"]
    source = len(layers) - 1
    if (source >= (final_depth or _PILOT_DEPTH)
            or layers != screening["matched_layer_sizes"]):
        return None
    shape = hybrid["mixed_push_shape"]
    domain = shape[0]["domain"]
    frontier = layers[-1]
    remaining = domain - sum(layers)
    if remaining <= 0 or source <= 0 or hybrid.get("dense_mixed_next_request") is not True:
        return None
    # Native ranks already evaluated the committed partition, successor
    # work and actual peer slices. Do not reconstruct them from uniform
    # owner assumptions here. This is an ordering hint only. The ordinary
    # cohort pricing still controls admission and depth.
    push_seconds = pair[0]["commit_seconds"]
    replay = _seconds(hybrid.get("wall_seconds"))
    if replay is None:
        return None
    # A fresh hybrid owes at least its observed prefix under unchanged
    # setup and pace. Even a free suffix cannot recover this if both
    # per-layer and per-source forecasts fall short. This optimistic
    # screen is not a claim about the probability of winning.
    opportunity = push_seconds * max(
        (frontier + remaining) / sum(layers[:-1]), (remaining + 1) / source)
    excess = max(0., hybrid["commit_seconds"] - push_seconds)
    if replay + excess >= opportunity:
        return None
    return {"source_depth": source, "frontier": frontier, "remaining": remaining}


def _seconds(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def _small_completion_reason(native, wall):
    """The maximum possible native saving on a single query is one full BFS."""
    if _seconds(native) and _seconds(wall) and wall - native >= native:
        return "LAUNCH_DOMINATES_SMALL_BFS"
    return None


_CAPACITY_COMPLETIONS = {
    "STATE_ARCHIVE": "CAPACITY_ARCHIVE_LAUNCH_DOMINATED",
    "LAYER_COUNTS": "CAPACITY_COUNTS_LAUNCH_DOMINATED",
}


def _direct_counts_arm(key):
    """Only ordinary direct Push can stand alone without a matched control."""
    if key == _MIXED_PUSH_ARM:
        return True
    plan = DENSE_COORDINATE_RECIPES.get(key)
    return bool(plan and plan.coordinates.certificate_field and plan.route_geometry == "requested"
                and plan.expansion == "push" and plan.generation != "materialized"
                and not plan.color_control
                and not (plan.control or plan.coordinate_control or plan.execution_control)
                and admission_only_execution_eligible(key))


def _contingent_arms():
    return (set(_DENSE_PULL_CONTROLS) | set(DENSE_COORDINATE_PULL_CONTROLS)
            | set(_RANK_PREFILTER_CONTROLS) | set(WIDE_SENDER_FILTER_CONTROLS)
            | set(DENSE_GENERATION_ARMS) | {_HASH_GENERATION_ARM})


def _coordinate_opening(eligible, candidates, domains, recipes, *, trace=None, cost_groups=None):
    """Cold experiment design on the smallest common rank space.

    No speed observations yet. Prefer a reference exposing more independent
    single-factor contrasts without needing another control first. Duplicate
    plans for a factor cannot increase its weight. Missing factor receipts
    are not evidence against an otherwise eligible reference.
    """
    from .experiment_design import contrast, factors

    size = min((domains.get(k, float("inf")) for k in eligible), default=None)
    tied = [k for k in eligible if domains.get(k, float("inf")) == size]
    if len(tied) < 2 or type(size) is not int:
        return next(iter(tied), None)
    pool = {k: factors(dict(recipes[k], color_control=DENSE_COORDINATE_RECIPES[k].color_control))
            for k in candidates if domains.get(k) == size and k in DENSE_COORDINATE_RECIPES
            and recipes.get(k)}
    if not all(pool.get(k) for k in tied):
        return tied[0]
    controls = _comparison_controls(candidates)
    contingent = _contingent_arms()
    axes = {}
    edges = {}
    contexts = {}
    for key in tied:
        isolated = set()
        for other, features in pool.items():
            if other in contingent or any(c != key for c in controls.get(other, ())):
                continue
            path = cost_groups.get(key) if cost_groups else None
            if cost_groups and (path is None or path != cost_groups.get(other)):
                continue
            diff = contrast(pool[key], features)
            if len(diff) == 1:
                name, before, after = diff[0]
                isolated.add(name)
                # An observed A -> A' can inform B -> B' only for the
                # identical intervention in a distinct context. No timing
                # is inferred here. experiment_values checks actual launches.
                try:
                    signature = (path, name, before, after)
                    hash(signature)
                except TypeError:
                    continue
                edges.setdefault(key, set()).add(signature)
                context = contexts.setdefault(signature, pool[key])
                if context != pool[key]:
                    contexts[signature] = None
        axes[key] = sorted(isolated)
    transferable = {key: sorted({edge[1] for edge in edges.get(key, ())
                                 if contexts[edge] is None}) for key in tied}
    if trace is not None:
        trace["opening_contrasts"] = axes
        trace["opening_transferable_contrasts"] = transferable
    return max(tied, key=lambda k: (len(axes[k]), len(transferable[k])))


def _first_direct_counts(candidates, domains, recipes, *, trace=None, cost_groups=None):
    eligible = []
    for key in candidates:
        domain = domains.get(key)
        if type(domain) is not int or domain < 1 or not _direct_counts_arm(key):
            continue
        if key == _MIXED_PUSH_ARM:
            if domains.get(_MIXED_PULL_ARM) != domain:
                continue
        else:
            recipe = recipes.get(key) or {}
            certificate = recipe.get("coordinate_certificate")
            if (recipe.get("generation") != "direct"
                    or not isinstance(certificate, dict) or certificate.get("domain") != domain
                    or recipe.get("coordinate_codec") != DENSE_COORDINATE_RECIPES[key].coordinates.receipt_codec):
                continue
        eligible.append(key)
    return _coordinate_opening(eligible, candidates, domains, recipes, trace=trace, cost_groups=cost_groups)


def _direct_retry_order(screen, finalists, recipes):
    """Prioritize the certified direct retry over unpacking the same coordinates."""
    direct = screen.get("first_direct_probe")
    if (screen.get("screening_stop") != "NO_COMPARABLE_DIRECT_PREFIX"
            or len(finalists) < 3 or finalists[0] != "current"
            or direct not in finalists[1:] or not _direct_counts_arm(direct)):
        return None
    source = recipes.get(direct) or {}
    certificate = source.get("coordinate_certificate")
    if not certificate or not source.get("coordinate_codec") or source.get("generation") != "direct":
        return None
    others = [k for k in finalists[1:] if k != direct]
    for key in others:
        plan = recipes.get(key) or {}
        if (plan.get("generation") != "materialized"
                or plan.get("coordinate_certificate") != certificate
                or plan.get("coordinate_codec") != source["coordinate_codec"]):
            return None
    return [finalists[0], direct, *others]


def _reused_direct_group(row):
    if not row or row.get("pilot_launch_mode") != "resident":
        return False
    ranks = row.get("pilot_communicator_reused_by_rank")
    return isinstance(ranks, list) and len(ranks) > 1 and all(v is True for v in ranks)


def _terminal_first_trial(evidence, sizes):
    """Accept the raw rank consensus or its normalized trial receipt."""
    return bool(evidence and type(evidence.get("external_trial")) is int
                and evidence["external_trial"] == 0 and evidence.get("reason") in _FULL_REASONS
                and tuple(evidence.get("layer_sizes") or ()) == tuple(sizes)
                and (evidence.get("status") == "COMPLETE" or evidence.get("scope") == "FULL_BFS"))


def _completion_reason(preset, candidate, sizes, native, wall, contract, external_trial=None, *, evidence=None):
    # Called only for a complete first trial, then again on the normalized
    # receipt. Capture and publication separately validate the actual output.
    if (contract not in _CAPACITY_COMPLETIONS or not _seconds(native)
            or not _seconds(wall) or native > wall):
        return None
    local = candidate == "current" and external_trial is None
    external = candidate == "balanced_default" and type(external_trial) is int and external_trial == 0
    covers = wall - native >= native
    warm = _reused_direct_group(evidence)
    resident = (evidence or {}).get("pilot_launch_mode") == "resident"
    if preset == "balanced":
        if _direct_counts_arm(candidate):
            if external_trial is None and warm:
                return _RESIDENT_DIRECT_ARCHIVE if contract == "STATE_ARCHIVE" else _RESIDENT_DIRECT_COUNTS
            if contract == "LAYER_COUNTS" and type(external_trial) is int and external_trial == 0:
                # The verified snapshots already answer the request. Setup
                # share describes the observation, not its validity.
                if covers:
                    return _SHORT_EXTERNAL_DIRECT_COUNTS
                if _terminal_first_trial(evidence, sizes):
                    return "EXTERNAL_DIRECT_COUNTS_RETAINED"
                return None
            if not covers:
                return None
            if external_trial is None:
                return _SHORT_LOCAL_DIRECT_ARCHIVE if contract == "STATE_ARCHIVE" else _SHORT_LOCAL_DIRECT_COUNTS
            return None
        if not (local or external):
            return None
        if contract == "STATE_ARCHIVE":
            if covers:
                return _SHORT_ARCHIVE
            return _RESIDENT_REFERENCE_ARCHIVE if local and resident else None
        if covers or (local and warm):
            return _SHORT_LOCAL_COUNTS if local else _SHORT_EXTERNAL_COUNTS
        if external and _terminal_first_trial(evidence, sizes):
            return _RETAINED_EXTERNAL_COUNTS
        return None
    if preset != "maxmemory" or not (local or external):
        return None
    if local and contract == "LAYER_COUNTS" and resident:
        # Partial communicator reuse or missing admission data cannot
        # establish the resident contract, even on a very short traversal.
        if not warm:
            return None
        group = len(evidence["pilot_communicator_reused_by_rank"])
        if "rank_plans" in evidence:
            geometry = _rank_geometry(evidence)
            batches = _admitted_batches(evidence)
            queues = _admitted_queue_capacities(evidence)
        else:
            geometry = evidence.get("rank_geometry")
            batches = evidence.get("admitted_batches")
            queues = evidence.get("admitted_queue_capacities")
        if (geometry and len(geometry) == group and all(plan.get("world") == group for plan in geometry)
                and batches and queues and len(batches) == len(queues) == group):
            return _RESIDENT_CAPACITY_COUNTS
        return None
    if covers:
        return _CAPACITY_COMPLETIONS[contract]
    if local and contract == "LAYER_COUNTS":
        return _FAST_CAPACITY_COUNTS
    return None


_RESIDENT_CAPACITY_COUNTS = "CAPACITY_RESIDENT_REFERENCE_COMPLETE"
_FAST_CAPACITY_COUNTS = "CAPACITY_COUNTS_SHORT_COMPLETE"
_RECOVERED_RESULTS = {"STATE_ARCHIVE": "CAPACITY_COMPLETED_LOCAL_ARCHIVE",
                      "LAYER_COUNTS": "CAPACITY_COMPLETED_LOCAL_COUNTS"}
_RECOVERY_HASH_ARMS = HASH_REDUCED_GENERATOR_ARMS | HASH_DEDUP_ARMS | {
    "capacity_default", "segmented_exchange_exact", "hash_index_mapped", "hash_index_hybrid",
}


_EXTERNAL_RECOVERY = "CAPACITY_COMPLETED_EXTERNAL_COUNTS"
_EXTERNAL_ARCHIVE_RECOVERY = "CAPACITY_COMPLETED_EXTERNAL_ARCHIVE"


def _recovery_matches(trials, key, sizes, *, external=False):
    # Duplicate actions preserve traversal layers. Their labels still matter
    # to path enumeration, which never uses this traversal shortcut.
    if len(trials) < 2 or (key not in _RECOVERY_HASH_ARMS and not (external and key in PACKED_AFFINE_ARMS)):
        return False
    first = trials[0]
    prefix = first.get("capacity_prefix_layer_sizes")
    if external:
        if (first.get("candidate") != "balanced_default" or type(first.get("external_trial")) is not int
                or first["external_trial"] != 0 or first.get("reused_full_pilot")):
            return False
    elif first.get("candidate") != "current" or first.get("external_trial") is not None:
        return False
    return (pilot_capacity_stop(first) is not None and isinstance(prefix, list)
            and len(prefix) == first["last_depth"] + 1 and prefix == list(sizes[:len(prefix)]))


def _external_reference_setup(selection, expected):
    trials = selection.get("attempts") or ()
    if len(trials) != 1 or selection.get("selected") != "balanced_default":
        return False
    trial = trials[0]
    return (trial.get("candidate") == selection["selected"]
            and trial.get("scope") == "FULL_BFS" and trial.get("reason") in _FULL_REASONS
            and not trial.get("comparison_excluded") and not trial.get("reused_full_pilot")
            and type(trial.get("external_trial")) is int and trial["external_trial"] == 0
            and selection.get("selected_external_trial") == 0
            and tuple(trial.get("layer_sizes", ())) == expected
            and all(trial.get(k) and trial[k] == selection.get("selected_" + k)
                    for k in ("rank_geometry", "admitted_batches", "admitted_queue_capacities"))
            and selection.get("final_round_skipped") == "LAUNCH_DOMINATES_SMALL_BFS"
            and _small_completion_reason(trial.get("native_seconds"),
                                         trial.get("wall_seconds")) == selection["final_round_skipped"])


def _completed_reference_result(selection, expected):
    # A maxmemory request can run the balanced reference. Its capacity
    # policy cannot justify skipping a balanced comparison on a large graph.
    preset = selection.get("completed_pilot_preset", "maxmemory")
    trials = selection.get("attempts", ())
    contract = selection.get("requested_result_contract")
    key = selection.get("selected")
    external = selection.get("final_round_skipped") in (_EXTERNAL_RECOVERY, _EXTERNAL_ARCHIVE_RECOVERY)
    if external or selection.get("final_round_skipped") in _RECOVERED_RESULTS.values():
        if not _recovery_matches(trials, key, expected, external=external):
            return False
        trial = trials[-1]
        if key in PACKED_AFFINE_ARMS and (not trial.get("affine_packed")
                or trial["affine_packed"] != selection.get("selected_affine_packed")):
            return False
        if key in HASH_DEDUP_ARMS and (
                trial.get("recovery_segment_strategy") not in ("atomic", "warp", "batch")
                or trial["recovery_segment_strategy"] != selection.get("launch_segment_strategy")):
            return False
        if key in HASH_REDUCED_GENERATOR_ARMS and (
                (contract == "STATE_ARCHIVE" and not trial.get("archive_pilot_output_verified"))
                or not trial.get("generator_counts")
                or trial["generator_counts"] != selection.get("selected_generator_counts")):
            return False
        return (selection.get("completed_pilot_preset") == "maxmemory"
                and contract == selection.get("pilot_result_contract")
                and (contract == ("STATE_ARCHIVE" if selection["final_round_skipped"] == _EXTERNAL_ARCHIVE_RECOVERY
                                  else "LAYER_COUNTS") if external else
                     _RECOVERED_RESULTS.get(contract) == selection["final_round_skipped"])
                and trial.get("candidate") == key and trial.get("scope") == "FULL_BFS"
                and trial.get("external_trial") == selection.get("selected_external_trial")
                and (type(trial.get("external_trial")) is int and trial["external_trial"] > 0
                     if external else trial.get("external_trial") is None)
                and not trial.get("comparison_excluded") and not trial.get("reused_full_pilot")
                and trial.get("reason") in _FULL_REASONS
                and tuple(trial.get("layer_sizes", ())) == expected)
    if (preset not in ("balanced", "maxmemory") or contract not in _CAPACITY_COMPLETIONS
            or not selection.get("final_round_skipped")
            or selection.get("pilot_result_contract") != contract
            or len(trials) != 1):
        return False
    trial = trials[0]
    wall = _seconds(trial.get("wall_seconds"))
    return (trial.get("candidate") == key and trial.get("scope") == "FULL_BFS"
            and trial.get("external_trial") == selection.get("selected_external_trial")
            and trial.get("reason") in _FULL_REASONS
            and not trial.get("comparison_excluded") and not trial.get("reused_full_pilot")
            and tuple(trial.get("layer_sizes", ())) == expected
            and wall is not None and selection["final_round_skipped"] == _completion_reason(
                preset, key, expected, _seconds(trial.get("native_seconds")), wall, contract,
                trial.get("external_trial"), evidence=trial))


def _cold_cut_opening(reference, order, recipes, domains, controls, reachable, cost_groups=None, *, rank_nodes=None):
    """Order an already funded counts launch, without a throughput prior.

    For a full labelled stencil, at least one sender and one receiver
    bear ceil(crossings/world). The same argument holds for every
    nonnegative combination of send and receive prices by averaging.
    This does not predict active frontiers or physical packet timings.
    """
    from fractions import Fraction

    base = recipes.get(reference) or {}
    owners = base.get("logical_owners") or ()
    world = len(owners)
    domain = domains.get(reference)
    if (world < 2 or type(reachable) is not int or type(domain) is not int
            or not 0 < reachable <= domain):
        return None
    from .affine_interval_measure import _node_runs
    runs = _node_runs(rank_nodes, world)
    if rank_nodes is not None and (not runs or tuple(owners) != tuple(range(world))):
        return None
    choices = []
    for key in order:
        recipe = recipes.get(key) or {}
        parent = DENSE_LAYOUT_CONTROLS.get(key)
        if (not parent or not recipe.get("coordinate_request_digest")
                or recipe.get("owner_layout") != "mixed-rank-interval"
                or recipe.get("generation") != "direct"
                or recipe.get("expansion_policy", "push") != "push"
                or _comparison_group(key, controls) != (reference, parent, key)
                or any(domains.get(k) != domain for k in (key, parent))
                or any(recipe.get(k) != base.get(k) for k in (
                    "logical_owners", "route_geometry", "frontier_bits"))
                or cost_groups and (reference not in cost_groups or cost_groups.get(key) != cost_groups[reference])):
            continue
        control = recipes.get(parent) or {}
        bounds = (control.get("coordinate_proposal") or {}).get("bounds") or {}
        proposal = recipe.get("coordinate_proposal") or {}
        measure = (proposal.get("basis_proof") or {}).get("proposed_measure") or {}
        lower = bounds.get("cyclic_crossings_lower")
        arcs = bounds.get("labelled_arcs")
        if (type(arcs) is not int or arcs <= 0 or arcs % domain
                or bounds.get("domain") != domain or bounds.get("world") != world
                or type(lower) is not int or lower <= 0
                or bounds.get("scope") != "FULL_COORDINATE_DOMAIN"
                or (not runs and (bounds.get("cyclic_node_crossings_lower") is not None or measure.get("inter_node")))
                or measure.get("exact") is not True
                or measure.get("scope") != "FULL_COORDINATE_DOMAIN"
                or proposal.get("labelled_arcs") != bounds.get("labelled_arcs")):
            continue
        # Every omitted source removes one arc per label, even for
        # singular maps or repeated generators. Interval loads can only
        # decrease, independently of which ranks the new basis omits.
        missing = (domain - reachable) * (arcs // domain)
        lower -= missing
        if lower <= 0:
            continue
        total = measure.get("total")
        loads = (measure.get("by_source"), measure.get("by_destination"))
        if (type(total) is not int or not 0 <= total < lower or any(
                not v or len(v) != world or sum(v) != total or min(v) < 0 for v in loads)):
            continue
        peak = max(map(max, loads))
        # Use the unrounded average for mixed directional prices.
        ratio = Fraction(peak * world, lower)
        network = {}
        if runs:
            # Separate minimax bounds for rank and node bottlenecks.
            # Never infer a network price from a logical crossing count.
            cut = measure.get("inter_node") or {}
            floor = bounds.get("cyclic_node_crossings_lower")
            count = cut.get("total")
            directions = (cut.get("by_source"), cut.get("by_destination"))
            if (type(floor) is not int or floor <= 0 or type(count) is not int
                    or not 0 <= count <= total or cut.get("exact") is not True
                    or cut.get("scope") != "FULL_COORDINATE_DOMAIN"
                    or any(tuple(tuple(map(tuple, spans)) for spans in x.get("rank_runs", ()))
                           != tuple(map(tuple, runs)) for x in (cut, bounds))
                    or any(not v or len(v) != len(runs) or sum(v) != count or min(v) < 0 for v in directions)):
                continue
            floor -= missing
            if floor <= 0:
                continue
            node_peak = max(map(max, directions))
            ratio = max(ratio, Fraction(node_peak * len(runs), floor))
            network["network"] = dict(rank_runs=runs, cyclic_lower=floor, interval_total=count,
                                      interval_peak=node_peak)
        if ratio >= 1:
            continue
        if missing:
            network.update(coordinate_domain=domain, reachable_states=reachable,
                           excluded_labelled_arcs=missing, interval_counts="UPPER_BOUNDS")
        choices.append((ratio, total, dict(candidate=key, control=parent, reference=reference,
                                          cyclic_lower=lower, interval_total=total, interval_peak=peak,
                                          scope="REACHABLE_SUBSET" if missing else "FULL_COORDINATE_DOMAIN",
                                          speed_status="UNVERIFIED", **network)))
    return min(choices, key=lambda item: item[:2])[2] if choices else None


def _first_layout_pair(candidates, recipes, domains, floor, *, reference=None, cost_groups=None):
    """Prefer an admitted direct comparison on the smallest certified domain."""
    if type(floor) is not int or floor < 1:
        return None
    controls = _comparison_controls(candidates)
    for key in candidates:
        control = DENSE_LAYOUT_CONTROLS.get(key)
        proposal = (recipes.get(key) or {}).get("coordinate_proposal")
        if reference is not None and control != reference:
            continue
        if (control not in candidates or not proposal or not admission_only_execution_eligible(control)
                or key in DENSE_COORDINATE_PULL_CONTROLS):
            continue
        # The two-launch comparison must isolate the layout. A storage
        # change with a third required control stays in the full catalogue.
        if _comparison_group(key, controls) != (control, key):
            continue
        if cost_groups and (control not in cost_groups or cost_groups[control] != cost_groups.get(key)):
            continue
        width = recipes.get(control, {}).get("frontier_bits")
        if type(width) is not int or width < 1:
            continue
        if all(domains.get(k) == floor and recipes.get(k, {}).get("generation") == "direct"
               and recipes[k].get("frontier_bits") == width == DENSE_COORDINATE_RECIPES[k].frontier_bits
               and DENSE_COORDINATE_RECIPES[k].expansion == "push"
               and not DENSE_COORDINATE_RECIPES[k].color_control for k in (control, key)):
            return control, key
    return None


def _product_screen_order(candidates, screen, domains, excluded):
    """Keep direct siblings and their controls together, without taking a reserved layout's slot."""
    filtered = "ranked_dense_product_prefilter"
    control = _RANK_PREFILTER_CONTROLS[filtered]
    domain = domains.get(_MIXED_PUSH_ARM)
    if (not domain or any(k not in screen or domains.get(k) != domain
                          for k in (_MIXED_PUSH_ARM, _MIXED_PULL_ARM, control, filtered))
            or any(k in DENSE_COORDINATE_RECIPES or k in (
                DENSE_MIXED_INTERVAL_ARM, DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM,
            ) for k in candidates)):
        return ()
    # Include the full dependency closure (e.g. delegation when admitted).
    # A split cohort must retain the original broad search.
    controls = _comparison_controls(candidates, excluded=excluded)
    roots = {_MIXED_PUSH_ARM, control}
    siblings = [k for k in candidates if roots.intersection(controls.get(k, ()))]
    group = dict.fromkeys(key for arm in siblings for key in _comparison_group(arm, controls))
    if not group.keys() <= set(screen):
        return ()
    # Finish with the filter. An installed but dormant Pull is recorded as
    # excluded before we consider the matched filter comparison.
    return (_MIXED_PUSH_ARM, control, *(k for k in group if k not in roots and k != filtered), filtered)


def _complete_product_lead(attempts, group, domain):
    """Bound tuning on an exhausted external counts job, never extrapolate to a larger one."""
    if tuple(row["candidate"] for row in attempts) != group:
        return None
    push, control, *_, filtered = attempts
    shape = push.get("mixed_push_shape")
    if (not shape or control.get("mixed_push_shape") != shape or push["states"] > domain
            or not push.get("admitted_batches") or not push.get("admitted_queue_capacities")):
        return None
    for index, row in enumerate(attempts):
        if (row.get("scope") != "FULL_BFS" or row.get("reused_full_pilot")
                or row.get("external_trial") != index or row.get("layer_sizes") != push["layer_sizes"]
                or not _matched_rank_geometry(row, push) or row.get("admitted_batches") != push["admitted_batches"]
                or not all(_seconds(row.get(k)) for k in ("native_seconds", "commit_seconds", "wall_seconds"))
                or row["commit_seconds"] > row["native_seconds"] or row["native_seconds"] > row["wall_seconds"]):
            return None
        if row.get("comparison_excluded") and not (
                row["candidate"] == _MIXED_PULL_ARM and row["comparison_excluded"] == "PULL_NOT_EXERCISED"):
            return None
        if row["candidate"] == DENSE_GENERATION_ARM:
            if row.get("dense_generation_shape") != shape:
                return None
        elif row.get("product_route_generators_by_rank") != push["product_route_generators_by_rank"]:
            return None
    # The gain must exceed the entire observed spread among the other
    # implementations. Reject an order reversed by launch or finalization
    # costs, including a faster dormant policy which could own the retained result.
    peers = attempts[:-1]
    times = [row["native_seconds"] for row in peers]
    spread = max(times) - min(times)
    gap = min(times) - filtered["native_seconds"]
    if (gap <= spread or any(filtered[k] >= row[k] for row in peers for k in ("wall_seconds", "commit_seconds"))):
        return None
    return dict(candidates=list(group), control=control["candidate"], native_lead_seconds=gap,
                other_native_spread_seconds=spread, reference_scope="DEFERRED")


def _launch_dominated_layout(reports, base, key, evidence, stamps, *, domain_floor=None, leading=False):
    """Estimate whether another fresh launch can repay its cost on this call.

    A zero-time traversal could recover at most one eligible complete BFS.
    The cheapest observed overhead is a scenario for the next launch, not
    a guarantee. A timeout gives only a lower bound on the reference cost.
    """
    if key not in DENSE_LAYOUT_CONTROLS or key in DENSE_COORDINATE_PULL_CONTROLS:
        return None
    control = _layout_control(key, evidence["candidates"])
    if len({base, control, key}) != 3 or (base not in reports and not leading) or control not in reports:
        return None
    reference, canonical, changed = reports.get(base, {}), reports[control], reports[key]
    if any(row.get("scope") != "FULL_BFS" or row.get("reused_full_pilot")
           or row.get("comparison_excluded") or row.get("layer_sizes") != canonical.get("layer_sizes")
           or not _seconds(row.get("native_seconds")) or not _seconds(row.get("wall_seconds"))
           for row in (canonical, changed)):
        return None
    if reference.get("reused_full_pilot") or reference.get("comparison_excluded"):
        return None
    comparison = _coordinate_layout_comparison(changed, canonical, evidence, stamps)
    eligible = isinstance(comparison, dict)
    if not eligible and comparison != "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING":
        return None
    # A contradictory layout remains ineligible even when its native
    # total is lower. In that case only the canonical cost is recoverable.
    best = (changed if eligible else canonical)["native_seconds"]
    sizes = canonical.get("layer_sizes")
    timed = reference.get("scope") == "MATCHED_PREFIX" and reference.get("reason") in _TIME_REASONS
    if timed or leading:
        domains = evidence.get("coordinate_rank_domains") or {}
        if (not eligible or domain_floor is None or domains.get(key) != domain_floor
                or domains.get(control) != domain_floor):
            return None
        if timed:
            elapsed = _seconds(reference.get("commit_seconds"))
            prefix = reference.get("layer_sizes")
            if (elapsed is None or elapsed - best <= _clock_error(elapsed, best)
                    or not prefix or not sizes or sizes[:len(prefix)] != prefix or len(prefix) >= len(sizes)):
                return None
    elif reference.get("scope") != "FULL_BFS":
        return None

    overheads = []
    for name, row in reports.items():
        if row.get("scope") != "FULL_BFS" or row.get("comparison_excluded"):
            continue
        native, wall = _seconds(row.get("native_seconds")), _seconds(row.get("wall_seconds"))
        if (row.get("reused_full_pilot") or not native or not wall or wall < native
                or row.get("layer_sizes") != sizes):
            return None
        if name not in (key, control) and native - best <= _clock_error(native, best):
            return None
        overheads.append(wall - native)
    overhead = min(overheads)
    if overhead < best:
        return None
    return dict(reference=base, reference_scope=reference.get("scope", "DEFERRED"), canonical=control, layout=key,
                layout_timing_eligible=eligible, maximum_recoverable_native_seconds=best,
                minimum_launch_seconds=overhead,
                slower_native_seconds=max(canonical["native_seconds"], changed["native_seconds"]))


def _mapped_hash_index_evidence(report, *, allow_mapped_scratch):
    ranks = report.get("segment_memory_by_rank") or ()
    if not ranks or any(not isinstance(row, dict) for row in ranks):
        return None
    installations = [row.get("hash_snapshot_mapped_host_installations") for row in ranks]
    if not all(type(value) is int and value >= 0 for value in installations):
        return None
    peaks = [row.get("hash_snapshot_mapped_peak_bytes") for row in ranks]
    if not all(type(peak) is int and peak >= 0 for peak in peaks):
        peaks = None
    # Hybrid rebuilds can use mapped sort scratch and keep the index in VRAM.
    if not any(installations) and not (allow_mapped_scratch and peaks and any(peaks)):
        return None
    return installations, peaks


def _confirm_hash_storage(selection, report):
    """Verify the key codec and the snapshot placement independently, also on replay."""
    selected = selection.get("selected")
    confirmed = True
    if selected in PACKED_AFFINE_MAPPED_ARMS or selected in {
            "hash_index_mapped", "hash_index_mapped_geometry", "hash_index_hybrid"}:
        mapped = _mapped_hash_index_evidence(report, allow_mapped_scratch=selected == "hash_index_hybrid")
        installations, peaks = mapped if mapped is not None else (None, None)
        selection["production_mapped_hash_index_installations_by_rank"] = installations
        selection["production_mapped_hash_index_peak_bytes_by_rank"] = peaks
        confirmed = mapped is not None
    if selected in PACKED_AFFINE_ARMS:
        recipe = selection.get("hash_coordinate_recipes", {}).get(selected, {})
        contract = selection.get("requested_result_contract", selection.get("pilot_result_contract"))
        packed = packed_affine_execution_evidence(
            report, recipe.get("coordinate_certificate"),
            archive=contract == "STATE_ARCHIVE" or recipe.get("archive") is True, reduced=recipe.get("reduced",False),sparse_rows=recipe.get("sparse_rows",False))
        expected = selection.get("selected_affine_packed")
        exact = packed is not None and (expected is None or packed == expected)
        selection["production_affine_packed_confirmed"] = exact
        confirmed = confirmed and exact
    return confirmed


def _align_balanced_prefixes(reports, stamps):
    base, *alternatives = reports
    if (base["scope"] == "FULL_BFS" and base["native_seconds"] is not None
            and any(row["scope"] == "FULL_BFS" and row["native_seconds"] is not None
                    for row in alternatives)):
        return reports
    base_stamps = stamps.get(base["candidate"])
    if not base_stamps:
        return reports
    depths = []
    full_depths = []
    for row in alternatives:
        if row["scope"] == base["scope"] and row["last_depth"] == base["last_depth"]:
            if (row["commit_seconds"] is None and row["native_seconds"] is not None
                    and base["native_seconds"] is not None):
                # Keep the largest existing checkpoint even if this arm only
                # supplies whole-prefix native time.
                depths.append(base["last_depth"])
        row_stamps = stamps.get(row["candidate"])
        if row_stamps:
            depth = min(row["last_depth"], base["last_depth"])
            if (_seconds(row_stamps[depth] - row_stamps[0]) is not None and
                    _seconds(base_stamps[depth] - base_stamps[0]) is not None):
                if row["scope"] == base["scope"] == "FULL_BFS":
                    full_depths.append(depth)
                else:
                    depths.append(depth)
    depths = depths or full_depths
    if not depths:
        return reports
    depth = max(depths)
    sizes = base["layer_sizes"][:depth + 1]
    comparable = []
    for row in reports:
        arm = stamps.get(row["candidate"])
        if row["scope"] == "MATCHED_PREFIX" and row["last_depth"] == depth:
            comparable.append(row)
        elif arm and len(arm) > depth:
            comparable.append(dict(row, scope="MATCHED_PREFIX", last_depth=depth, layer_sizes=sizes,
                                   states=sum(sizes), native_seconds=None,
                                   pull_tail_trimmed=bool(row.get("dense_pull_layers_by_rank")),
                                   dense_prefix_scope_unverified=(
                                       row.get("dense_prefix_scope_unverified", False)
                                       or row["scope"] == "FULL_BFS" or row["last_depth"] > depth
                                   ),
                                   commit_seconds=_seconds(arm[depth] - arm[0])))
    return comparable


def _hash_dedup_strategy(report):
    ranks = report.get("segment_memory_by_rank")
    world = report.get("world")
    if (type(world) is not int or world < 1 or not isinstance(ranks, list)
            or len(ranks) != world or not isinstance(ranks[0], dict)):
        return None
    strategy = ranks[0].get("segment_strategy")
    if (strategy not in ("atomic", "warp", "batch")
            or any(not isinstance(rank, dict) or rank.get("segment_strategy") != strategy for rank in ranks)):
        return None
    return strategy


def check_hash_dedup_receipt(report, strategy):
    if strategy is None or _hash_dedup_strategy(report) != strategy:
        raise RuntimeError("EXECUTION_HASH_DEDUP_STRATEGY_MISMATCH")


def _reduced_generator_counts(report):
    ranks = report.get("segment_memory_by_rank") or ()
    if (not ranks or len(ranks) != report.get("world", len(ranks))
            or not all(isinstance(row, dict) for row in ranks)):
        return None
    counts = [(row.get("traversal_input_generators"), row.get("traversal_active_generators")) for row in ranks]
    original, active = counts[0]
    if (type(original) is not int or type(active) is not int or not 0 < active < original
            or any(pair != counts[0] for pair in counts[1:])):
        return None
    return [original, active]


def _dense_pull_layers_by_rank(report, candidate=None):
    ranks = report.get("segment_memory_by_rank", ())
    if not ranks or not all(isinstance(rank, dict) for rank in ranks):
        return None
    _, action = _DENSE_PULL_CONTROLS.get(candidate, (None, None))
    if candidate in LOCAL_PULL_ARMS:
        rank = ranks[0]
        expected_route = "product" if action == "xor" else "mixed"
        if (_local_direct_rank_evidence(report, None) != expected_route
                or rank.get("dense_pull_exchange") != "local"
                or any(rank.get(field) != 0 for field in ("dense_pull_peer_planes_per_rank",
                        "dense_pull_peer_payload_received_bytes", "dense_pull_exchange_workspace_bytes_per_rank"))):
            return None
    if action == "mixed-radix" or candidate in LOCAL_PULL_ARMS:
        depth = ranks[0].get("dense_first_pull_depth")
        if type(depth) is not int or depth < 0 or any(
                rank.get("dense_pull_action") != action
                or rank.get("dense_first_pull_depth") != depth for rank in ranks):
            return None
    counts = [rank.get("dense_pull_layers", 0) for rank in ranks]
    if not all(type(count) is int and count > 0 and count == counts[0] for count in counts):
        return None
    return counts


def _product_rank_evidence(report, domain):
    ranks = report.get("segment_memory_by_rank")
    if not ranks or len(ranks) != report.get("world", len(ranks)):
        return None
    generators = []
    for rank in ranks:
        if not isinstance(rank, dict) or rank.get("bitmap_domain") != domain:
            return None
        count = rank.get("product_route_generators")
        if type(count) is not int or count <= 0:
            return None
        generators.append(count)
    return generators if all(count == generators[0] for count in generators) else None


def _dense_direct_owner_codec(report, domain, *, active):
    """Bind each packet decoder to the rank's committed bitmap owner."""
    if type(domain) is not int or domain <= 0:
        return None
    generators = _product_rank_evidence(report, domain)
    if generators is None or _segmented_exchange(report) != "compact":
        return None
    ranks = report["segment_memory_by_rank"]
    world = len(ranks)
    owners, maps, signatures, routed = [], [], [], 0
    for physical, rank in enumerate(ranks):
        packet = rank["packet_transport"]
        owner = rank.get("bitmap_logical_owner")
        width = packet.get("destination_local_rank_bytes")
        mixed = packet.get("mixed_rank_action")
        candidates = packet.get("rank_route_candidates")
        if (type(owner) is not int or not 0 <= owner < world or rank.get("bitmap_owner_page") != 0
                or packet.get("destination_rank_logical_owner") != owner
                or packet.get("product_rank_action") is not True or type(mixed) is not bool
                or width not in (4, 8) or packet.get("wire_record_bytes_per_row") != width
                or type(candidates) is not int or candidates < 0
                or packet.get("wire_state_bytes_per_row") != 0
                or packet.get("rank_prefilter_policy") != "off"
                or rank.get("resident_codec") != "dense-ranked-v1" or rank.get("bitmap_frontier") != "dense"
                or rank.get("dense_pull_action") is not None
                or (rank.get("dense_owner_adaptation_enabled") is True) != active):
            return None
        owner_map = rank.get("dense_owner_map")
        if owner_map is None and rank.get("dense_owner_migrated_at") is not None:
            return None
        if owner_map is not None and (not isinstance(owner_map, list) or len(owner_map) != world
                                      or owner_map[owner] != physical):
            return None
        owners.append(owner)
        maps.append(owner_map)
        routed += candidates
        signatures.append([mixed, width, generators[physical], packet.get("protocol")])
    if not routed or sorted(owners) != list(range(world)):
        return None
    mapping = sorted(range(world), key=owners.__getitem__)
    # The start owner is placed on physical rank zero. A static run can omit
    # the map even when this permutes the initial logical owner assignment.
    if any(owner_map is not None and owner_map != mapping for owner_map in maps):
        return None
    return signatures


def _rank_prefilter_models(report):
    models=[]
    for rank in report.get("segment_memory_by_rank",()):
        packet=rank.get("packet_transport") if isinstance(rank,dict) else None
        if not isinstance(packet,dict):
            return None
        model=packet.get("rank_prefilter_evidence_model","total-v1")
        if model not in ("total-v1","sampled-peer-v2"):
            return None
        if model=="sampled-peer-v2" and len(report.get("segment_memory_by_rank",()))<3:
            return None
        models.append(model)
    return models or None


def _rank_prefilter_evidence(report):
    ranks = report.get("segment_memory_by_rank") or ()
    if not ranks or len(ranks) != report.get("world", len(ranks)):
        return None
    expanded_depths = len(report["layer_sizes"]) - int(report["status"] != "COMPLETE")
    depths, removed = [], []
    for rank in ranks:
        packet = rank.get("packet_transport") if isinstance(rank, dict) else None
        if not isinstance(packet, dict) or packet.get("rank_prefilter_policy") != "auto":
            return None
        policy = packet.get("rank_prefilter_auto")
        if not isinstance(policy, dict):
            return None
        total = packet.get("rank_prefilter_removed_remote_rows")
        count = policy.get("committed_policy_removed_rows")
        depth = policy.get("first_committed_policy_removal_depth")
        # Total removals also include calibration and work that never committed.
        if type(total) is not int or type(count) is not int or not 0 <= count <= total:
            return None
        if packet.get("rank_prefilter_evidence_model")=="sampled-peer-v2":
            waves=packet.get("rank_prefilter_peer_sampled_waves")
            attributed=packet.get("rank_prefilter_peer_sampled_removed")
            if (type(waves) is not int or waves<0 or type(attributed) is not int
                    or not 0<=attributed<=total or count and (not waves or not attributed)):
                return None
        if count:
            first = policy.get("first_committed_policy_depth")
            if type(first) is not int or type(depth) is not int or not 0 <= first <= depth < expanded_depths:
                return None
            depths.append(depth)
        elif depth is not None:
            return None
        removed.append(count)
    return (min(depths), removed) if depths else None


def _observed_cyclic_adjacent_rank(report, domain, prefilter_policy):
    ranks = report.get("segment_memory_by_rank") or ()
    if domain is None or not ranks or len(ranks) != report.get("world", len(ranks)):
        return False
    for rank in ranks:
        packet = rank.get("packet_transport") if isinstance(rank, dict) else None
        if (not isinstance(packet, dict) or rank.get("bitmap_domain") != domain
                or rank.get("bitmap_owner_page") != 0
                or rank.get("bitmap_owner_layout") not in (None, "cyclic")
                or packet.get("adjacent_rank_action") is not True
                or packet.get("destination_local_rank_bytes") not in (4, 8)
                or packet.get("rank_prefilter_policy") != prefilter_policy):
            return False
    return True


def _dense_generation_shape(report, domain, *, allow_pull=False, allow_mixed_interval=False, allow_owner=False):
    """Identify the installed direct Push codec, owner map and packet geometry."""
    if type(domain) is not int or domain <= 0 or _segmented_exchange(report) != "compact":
        return None
    fields = ("protocol", "wire_record_bytes_per_row", "tx_exchange_slots", "rx_exchange_slots",
              "producer_slots", "producer_rows", "tx_pack_stream_separate", "rx_unpack_stream_separate")
    world = report["world"]
    shape = []
    for rank in report["segment_memory_by_rank"]:
        packet = rank["packet_transport"]
        owner, rows = rank.get("bitmap_logical_owner"), rank.get("bitmap_owner_rows")
        layout = rank.get("bitmap_owner_layout", "cyclic")
        mixed_interval = allow_mixed_interval and layout == "mixed-rank-interval"
        adj, product = packet.get("adjacent_rank_action"), packet.get("product_rank_action")
        mixed = packet.get("mixed_rank_action")
        index = rank.get("frontier_tile_index")
        if (rank.get("resident_codec") != "dense-ranked-v1" or rank.get("bitmap_frontier") != "dense"
                or rank.get("bitmap_domain") != domain or rank.get("bitmap_owner_page") != 0
                or type(owner) is not int or not 0 <= owner < world
                or type(rows) is not int or rows < 0
                or not mixed_interval and layout not in ("cyclic", "lex-rank-interval")
                or (layout == "lex-rank-interval" and rank.get("bitmap_owner_suffix") != 0)
                or type(adj) is not bool or type(product) is not bool or adj == product
                or type(mixed) is not bool or mixed and not product
                or product and not (layout == "cyclic" or mixed and mixed_interval)
                or mixed_interval and not mixed
                or packet.get("rank_prefilter_policy") != "off"
                or packet.get("rank_prefilter_enabled") is not False
                or packet.get("destination_local_rank_bytes") not in (4, 8)
                or packet.get("wire_record_bytes_per_row") != packet["destination_local_rank_bytes"]
                or packet.get("wire_state_bytes_per_row") != 0
                or any(key not in packet for key in fields)
                or not allow_pull and (rank.get("dense_pull_action") is not None or rank.get("dense_pull_layers", 0) != 0)
                or not allow_owner and (rank.get("dense_owner_adaptation_enabled") is True
                    or rank.get("dense_owner_migration_depths") or rank.get("dense_owner_migrated_at") is not None)
                or not isinstance(index, dict) or index.get("prefix_layout") not in ("flat", "grouped")):
            return None
        shape.append({"domain": domain, "layout": layout, "owner": owner, "rows": rows,
                      "action": "adjacent" if adj else ("mixed-radix" if mixed else "xor"),
                      "prefix_layout": index["prefix_layout"], **{key: packet[key] for key in fields}})
    if (sum(rank["rows"] for rank in shape) != domain
            or sorted(rank["owner"] for rank in shape) != list(range(world))
            or len({(rank["layout"], rank["action"]) for rank in shape}) != 1):
        return None
    if shape[0]["action"] != "adjacent":
        generators = _product_rank_evidence(report, domain)
        if generators is None:
            return None
        for rank, count in zip(shape, generators):
            rank["product_route_generators"] = count
    return shape


def _dense_joint_evidence(report, domain, *, active):
    """Consume actual native joint decisions, never configured flags alone."""
    if type(domain) is not int or domain <= 0:
        return None
    codec = _dense_direct_owner_codec(report, domain, active=active)
    shape = _dense_generation_shape(report, domain, allow_owner=active)
    geometry = _rank_geometry(report)
    ranks = report.get("segment_memory_by_rank", ())
    if (not 2 <= len(ranks) <= min(128, domain) or codec is None or shape is None
            or shape[0]["action"] != "mixed-radix"
            or geometry is None or len(geometry) != len(ranks)
            or any(plan["shards"] != 1 or plan["world"] != len(ranks) for plan in geometry)
            or any(rank.get("bitmap_owner_layout", "cyclic") != "cyclic"
                   or rank.get("dense_owner_migration_forced_preparations") for rank in ranks)):
        return None
    # Logical owner IDs may legitimately move between physical ranks. Both
    # decoders verify that map; compare the storage/packet shape per owner.
    shape = sorted(shape, key=lambda row: row["owner"])
    if not active:
        return shape, None
    fields = ("dense_joint_adaptation_model", "dense_joint_adaptation_status",
              "dense_joint_adaptation_depth", "dense_joint_delegation_max_model_saving_ns")
    policy = {field: ranks[0].get(field) for field in fields}
    depth, saving = policy[fields[2]], policy[fields[3]]
    if (policy[fields[0]] not in {"one-layer-whole-owner-heuristic-v1",
                                "one-layer-whole-owner-bottleneck-bound-v2"}
            or policy[fields[1]] not in {"FIXED_VISITED_RETAINED", "OWNER_MIGRATION_SELECTED",
                                        "OWNER_MIGRATION_MEMORY_REFUSED"}
            or type(depth) is not int or not 0 < depth < len(report["layer_sizes"])
            or type(saving) is not int or saving < 0
            or any(rank.get("dense_owner_adaptation_cost_model") != "exposed-source-tail-v1"
                   or rank.get("dense_owner_adaptation_dormant_reason") is not None
                   or any(rank.get(field) != value for field, value in policy.items()) for rank in ranks)):
        return None
    return shape, policy


def _dense_pull_push_shape(report, domain, *, action, allow_pull=False, allow_mixed_interval=False,
                           allow_generation=False):
    shape = _dense_generation_shape(report, domain, allow_pull=allow_pull, allow_mixed_interval=allow_mixed_interval)
    if not shape or shape[0]["action"] != action:
        return None
    ranks = report["segment_memory_by_rank"]
    if any((not allow_generation and "generation_parent_format" in rank)
           or rank["packet_transport"].get("destination_rank_logical_owner") != info["owner"]
           or (action == "xor" and rank.get("bitmap_storage_bits_per_state") != 3)
           for rank, info in zip(ranks, shape)):
        return None
    return shape


def _mixed_push_shape(report, domain, *, allow_pull=False, allow_mixed_interval=False, allow_generation=False):
    return _dense_pull_push_shape(
        report, domain, action="mixed-radix", allow_pull=allow_pull, allow_mixed_interval=allow_mixed_interval,
        allow_generation=allow_generation,
    )


def _xor_pull_exchange(ranks):
    fields = ("dense_pull_exchange", "dense_pull_peer_planes_per_rank", "dense_pull_exchange_workspace_bytes_per_rank")
    shape = {field: ranks[0].get(field) for field in fields}
    exchange, peers, workspace = (shape[field] for field in fields)
    if (exchange not in ("sparse_peers", "all_gather")
            or type(peers) is not int or not 0 <= peers < len(ranks)
            or exchange == "all_gather" and peers != len(ranks) - 1
            or type(workspace) is not int or not 0 <= workspace <= MAX_DENSE_PULL_WORKSPACE_BYTES
            or any(rank.get("dense_pull_action") != "xor"
                   or ((rank["bitmap_owner_rows"] + 63) // 64) * 8
                   * (peers + int(exchange == "all_gather")) != workspace
                   or any(rank.get(field) != value for field, value in shape.items()) for rank in ranks)):
        return None
    return shape


def _matched_mixed_pull_shape(hybrid, control):
    shape = hybrid.get("mixed_push_shape")
    batches = hybrid.get("admitted_batches")
    return (bool(shape) and shape == control.get("mixed_push_shape")
            and bool(batches) and batches == control.get("admitted_batches")
            and len(hybrid["rank_geometry"]) == len(batches) == len(shape)
            and control.get("dense_mixed_tail_policy") is None
            and hybrid.get("dense_mixed_tail_policy") is not None)


def _mixed_interval_shape(report, domain, candidate):
    layout = "cyclic" if candidate == DENSE_MIXED_INTERVAL_CONTROL else "mixed-rank-interval"
    generation = candidate == DENSE_INTERVAL_GENERATION_ARM
    shape = _mixed_push_shape(report, domain, allow_mixed_interval=True, allow_generation=generation)
    if not shape or (generation and mixed_interval_generation_version(report["segment_memory_by_rank"]) is None):
        return None
    rows, extra = divmod(domain, len(shape))
    if any(rank["layout"] != layout or rank["rows"] != rows + (rank["owner"] < extra) for rank in shape):
        return None
    return shape


def _mixed_interval_work_shape(attempt):
    return _interval_transport(attempt["dense_mixed_interval_shape"])


def _interval_transport(shape):
    # Reassigning the logical start owner can move the larger blocks to
    # different ranks. Transport, action and workspace policy still match.
    return [{key: value for key, value in rank.items() if key not in ("layout", "owner", "rows")}
            for rank in shape]


def _weighted_interval_geometry(report, domain):
    from .memory_admission import valid_weighted_rotation_geometry

    if _segmented_exchange(report) != "compact" or type(domain) is not int:
        return None
    ranks = report["segment_memory_by_rank"]
    first_packet = ranks[0]["packet_transport"]
    ordinal = first_packet.get("ordinal_rank_action") is True
    adjacent = first_packet.get("adjacent_rank_action") is True
    rotation = first_packet.get("rotation_rank_action") is True
    if sum((ordinal, adjacent, rotation)) > 1:
        return None
    product = not (ordinal or adjacent or rotation)
    if product and _product_rank_evidence(report, domain) is None:
        return None
    ends = ranks[0].get("bitmap_weighted_owner_ends")
    if not isinstance(ends, list) or len(ends) != len(ranks) or ends[-1] != domain:
        return None
    rotation_codec = ranks[0].get("bitmap_rotation_rank") if rotation else None
    if rotation and not valid_weighted_rotation_geometry(rotation_codec, ends):
        return None
    begin = 0
    for device, (rank, end) in enumerate(zip(ranks, ends)):
        packet = rank["packet_transport"]
        if (type(end) is not int or end <= begin or rank.get("bitmap_weighted_owner_ends") != ends
                or rank.get("bitmap_owner_layout") != "weighted-rank-interval" or rank.get("bitmap_domain") != domain
                or rank.get("bitmap_logical_owner") != device or rank.get("bitmap_owner_rows") != end - begin
                or rank.get("bitmap_owner_begin") != begin or rank.get("bitmap_storage_bits_per_state") != 3
                or packet.get("destination_rank_logical_owner") != device
                or packet.get("destination_global_rank_bytes") != 8
                or packet.get("wire_record_bytes_per_row") != 8 or packet.get("wire_state_bytes_per_row") != 0
                or packet.get("adjacent_rank_action", False) is not adjacent
                or packet.get("ordinal_rank_action", False) is not ordinal
                or packet.get("rotation_rank_action", False) is not rotation
                or (rotation and rank.get("bitmap_rotation_rank") != rotation_codec)
                or packet.get("mixed_rank_action") is not product
                or packet.get("product_rank_action") is not product):
            return None
        begin = end
    if rotation:
        return {"ends": ends, "action": "rotation", "rotation": rotation_codec}
    return {"ends": ends, "action": "ordinal" if ordinal else "adjacent" if adjacent else "mixed"}


def _weighted_interval_workspace(report):
    indexes = _dense_prefix_indexes(report)
    if indexes is None:
        return None
    # Counters accumulate as BFS advances. Only the allocated plan must match.
    return [
        {**{key: value for key, value in index.items() if key != "sequential_layers"},
         "adjacent_rank_action": rank["packet_transport"].get("adjacent_rank_action") is True}
        for index, rank in zip(indexes, report["segment_memory_by_rank"])
    ]


def _dense_color_layout(report, domain, candidate):
    recipe = DENSE_COORDINATE_RECIPES.get(candidate)
    bits = recipe.frontier_bits if recipe is not None else (2 if candidate in DENSE_COLOR_CONTROLS else 3)
    interval = (candidate in (DENSE_INTERVAL_COLOR_ARM, DENSE_INTERVAL_COLOR_CONTROL)
                or recipe is not None and recipe.owner_layout == "mixed-rank-interval")
    local = report.get("world") == 1
    if interval:
        shape = _mixed_interval_shape(report, domain, candidate)
    elif local:
        action = _local_direct_rank_evidence(report, domain)
        if type(domain) is not int or domain <= 0 or action is None:
            return None
        rank = report["segment_memory_by_rank"][0]
        index = rank.get("frontier_tile_index")
        if (rank.get("remote_payload_transfers") != 0
                or rank.get("dense_pull_action") is not None or rank.get("dense_pull_layers", 0) != 0
                or rank.get("dense_owner_adaptation_enabled") is True
                or rank.get("dense_owner_migration_depths") or rank.get("dense_owner_migrated_at") is not None
                or not isinstance(index, dict)):
            return None
        shape = [{"domain": domain, "layout": rank.get("bitmap_owner_layout", "cyclic"),
                  "owner": 0, "rows": domain, "action": action, "protocol": "local-owner",
                  "prefix_layout": index.get("prefix_layout")}]
    else:
        shape = _dense_generation_shape(report, domain)
    if not shape:
        return None
    storage, workspace = [], []
    expected_layout = "mixed-rank-interval" if interval else "cyclic"
    for rank, layout in zip(report["segment_memory_by_rank"], shape):
        rows = layout["rows"]
        expected = 8 * (max(1, (rows + 31) // 32) if bits == 2 else 3 * max(1, (rows + 63) // 64))
        index = rank["frontier_tile_index"]
        prefix = layout["prefix_layout"]
        tiles = (rows + 511) // 512
        scratch = rank.get("frontier_workspace_bytes")
        if (layout["layout"] != expected_layout or prefix not in ("flat", "grouped")
                or prefix == "grouped" and (bits != 2 or index.get("prefix_bytes") != dense_grouped_prefix_bytes(tiles))
                or index.get("capacity_tiles") != 0
                or "generation_parent_format" in rank
                or not local and rank["packet_transport"].get("destination_rank_logical_owner") != layout["owner"]
                or rank.get("bitmap_storage_bits_per_state") != bits
                or rank.get("bitmap_storage_bytes") != expected
                or type(scratch) is not int or scratch <= 0):
            return None
        storage.append(expected)
        workspace.append(scratch)
    return {"shape": shape, "storage_bytes_by_rank": storage, "workspace_bytes_by_rank": workspace}


def _dense_color_archive(report):
    """Bind actual export scratch to the existing, fully committed archive locator.

    Payload/hash verification remains with the ordinary archive writer/reader;
    selection consumes that receipt without rereading every exported state.
    """
    from .traversal_receipt import _archive_prefix, _digest, _validate_rank_archive

    archive = report.get("state_archive")
    ranks = report.get("segment_memory_by_rank")
    if not isinstance(archive, dict) or not isinstance(ranks, list) or not ranks:
        return None
    try:
        locators = archive["ranks"]
        width, world = archive["state_width"], report["world"]
        if (type(world) is not int or len(ranks) != world or not isinstance(locators, list)
                or len(locators) != world or archive.get("manifest") != "state-archive.json"
                or not _digest(archive.get("manifest_sha256"))):
            return None
        expected = dense_archive_layout(width, [rank["bitmap_owner_rows"] for rank in ranks])
        fields = dict(schema=1, world=world, graph_digest=report["graph_digest"], state_width=width,
                      state_encoding="signed_int64_le_vectors", archive_status=report["status"],
                      completed_through_depth=archive["completed_through_depth"])
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"))
        if canonical({key: archive.get(key) for key in fields}) != canonical(fields):
            return None
        sizes = _archive_prefix(report, archive["completed_through_depth"])
        if (archive.get("layer_sizes") != sizes or type(archive.get("rows")) is not int
                or archive["rows"] != sum(sizes)):
            return None
        for owner, (rank, locator, layout) in enumerate(zip(ranks, locators, expected)):
            _validate_rank_archive(locator)
            if (canonical(rank.get("dense_archive")) != canonical(layout)
                    or locator["rank"] != owner
                    or canonical({key: locator.get(key) for key in fields}) != canonical(fields)):
                return None
        if sum(locator["rows"] for locator in locators) != archive["rows"]:
            return None
    except (KeyError, TypeError, ValueError, RuntimeError):
        return None
    return expected


def _dense_mixed_tail_policy(ranks):
    policy = ranks[0].get("dense_mixed_tail_policy") if ranks else None
    if (not isinstance(policy, dict) or policy.get("exchange") not in ("local", "sparse_peers", "all_gather")
            or type(policy.get("workspace_bytes_per_rank")) is not int
            or not 0 <= policy["workspace_bytes_per_rank"] <= MAX_DENSE_PULL_WORKSPACE_BYTES
            or any(rank.get("dense_mixed_tail_policy") != policy for rank in ranks)):
        return None
    return policy


def _local_direct_rank_evidence(report, domain):
    ranks = report.get("segment_memory_by_rank")
    if (report.get("world") != 1 or not isinstance(ranks, list) or len(ranks) != 1
            or not isinstance(ranks[0], dict)):
        return None
    rank = ranks[0]
    route = rank.get("dense_local_direct_action")
    actual_domain = rank.get("bitmap_domain")
    if (rank.get("dense_local_direct_rank") is not True or route not in ("adjacent", "product", "mixed")
            or rank.get("bitmap_frontier") != "dense" or rank.get("resident_codec") != "dense-ranked-v1"
            or rank.get("bitmap_logical_owner") != 0 or rank.get("bitmap_owner_page") != 0
            or type(actual_domain) is not int or actual_domain < 1
            or domain is not None and actual_domain != domain or rank.get("bitmap_owner_rows") != actual_domain
            or rank.get("packet_transport") is not None or rank.get("remote_records_sent") != 0):
        return None
    return route


def _cyclic_phase_rank_evidence(report, domain, *, coordinate_codec="cyclic-phase-product-v1",
                               action="mixed-radix", allow_pull=False, interval=False):
    """Bind the exact coordinate codec independently of its generation path."""
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    if (type(domain) is not int or domain < 1 or type(world) is not int or world < 1
            or not isinstance(ranks, list) or len(ranks) != world
            or any(not isinstance(rank, dict) or rank.get("bitmap_domain") != domain
                   or rank.get("bitmap_coordinate_codec") != coordinate_codec for rank in ranks)):
        return None
    direct = any(rank.get("product_route_generators") is not None
                 or rank.get("dense_local_direct_rank") is True for rank in ranks)
    if not direct:
        return {"domain": domain, "generation": "materialized"}
    generators = _product_rank_evidence(report, domain)
    if generators is None:
        return None
    if world == 1:
        expected = "product" if action == "xor" else "mixed"
        if _local_direct_rank_evidence(report, domain) != expected:
            return None
        return {"domain": domain, "generation": "local-xor" if action == "xor" else "local-mixed",
                "generators": generators[0]}
    if interval:
        shape = _mixed_interval_shape(report, domain, DENSE_MIXED_INTERVAL_ARM)
    elif action == "xor":
        shape = _dense_generation_shape(report, domain, allow_pull=allow_pull)
        if (not shape or shape[0]["action"] != "xor" or any(
                rank["packet_transport"].get("destination_rank_logical_owner") != row["owner"]
                for rank, row in zip(ranks, shape))):
            return None
    else:
        shape = _mixed_push_shape(report, domain, allow_pull=allow_pull)
    return None if shape is None else {"domain": domain,
                                      "generation": "compact-xor" if action == "xor" else "compact-mixed",
                                      "shape": shape}


def _coordinate_xor_pull_evidence(report, grouping=None):
    ranks = report.get("segment_memory_by_rank", ())
    counts = _dense_pull_layers_by_rank(report)
    end = len(report.get("layer_sizes", ())) - int(report.get("status") != "COMPLETE")
    if not counts or any(rank.get("bitmap_storage_bits_per_state") != 3 for rank in ranks):
        return None
    first = ranks[0].get("dense_first_pull_depth")
    if (type(first) is not int or not 0 <= first < end or counts[0] > end - first
            or any(rank.get("dense_pull_action") != "xor" or rank.get("dense_first_pull_depth") != first
                   for rank in ranks)):
        return None
    if grouping is None:
        if any(rank.get("dense_xor_pull_grouping") is not None
               or rank.get("dense_xor_pull_grouped_active") is True for rank in ranks):
            return None
    else:
        expected = json.dumps(grouping, separators=(",", ":"))
        if any(rank.get("dense_xor_pull_grouped_active") is not True
               or rank.get("bitmap_owner_rows", 0) < 2048
               or json.dumps(rank.get("dense_xor_pull_grouping"), separators=(",", ":")) != expected for rank in ranks):
            return None
    if len(ranks) == 1:
        rank = ranks[0]
        if (rank.get("dense_pull_exchange") != "local" or any(rank.get(key) != 0 for key in (
                "dense_pull_peer_planes_per_rank", "dense_pull_peer_payload_received_bytes",
                "dense_pull_exchange_workspace_bytes_per_rank"))):
            return None
        return {"action": "xor", "exchange": "local"}
    exchange = _xor_pull_exchange(ranks)
    return None if exchange is None else dict(action="xor", **exchange)


def _coordinate_recipe_evidence(report, domain, recipe, *, candidate=None):
    """Verify the requested coordinates, generation and physical frontier independently."""
    # Layout codecs share the same native receipt name. Bind known candidates
    # to their own adapter and operator rather than the first matching name.
    if candidate is None:
        candidate = recipe.get("coordinate_plan")
    if candidate is not None and not isinstance(candidate, str):
        return None
    template = DENSE_COORDINATE_RECIPES.get(candidate)
    codec = template.coordinates if template else next((item for item in DENSE_COORDINATE_CODECS
                  if item.receipt_codec == recipe.get("coordinate_codec")), None)
    if template and codec.receipt_codec != recipe.get("coordinate_codec"):
        return None
    if (codec is None or recipe.get("generation") not in (None, "direct", "materialized")
            or type(recipe.get("frontier_bits")) is not int or recipe["frontier_bits"] not in (2, 3)
            or recipe.get("expansion_policy", "push") not in ("push", "xor-pull-auto")):
        return None
    standalone = template and template.unrepresentable_control is not None
    if codec.canonical_candidate is not None:
        digest = recipe.get("coordinate_request_digest")
        plan = recipe.get("coordinate_plan")
        if not isinstance(plan, str):
            return None
        control = DENSE_LAYOUT_CONTROLS.get(plan)
        if (control is None and not standalone or recipe.get("coordinate_control") != control
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            return None
    operator = recipe.get("generation_operator")
    interval = recipe.get("owner_layout", "cyclic") == "mixed-rank-interval"
    if template and (recipe.get("coordinate_plan", candidate) != candidate
                     or template.frontier_bits != recipe["frontier_bits"]
                     or template.route_geometry != recipe.get("route_geometry", "requested")
                     or template.expansion != recipe.get("expansion_policy", "push")
                     or template.grouped_pull != recipe.get("xor_pull_grouped", False)
                     or template.generation is not None and template.generation != recipe.get("generation")
                     or (operator is None) != (template.operator is None)):
        return None
    if (recipe.get("owner_layout", "cyclic") != (template.owner_layout if template else "cyclic")
            or interval and (recipe.get("coordinate_plan") != candidate
                             or recipe.get("coordinate_control") != template.coordinate_control
                             or not recipe.get("logical_owners") or report.get("world") == 1)):
        return None
    ranks = report.get("segment_memory_by_rank")
    if not isinstance(ranks, list) or not all(isinstance(rank, dict) for rank in ranks):
        return None
    # Both decoders emit mixed actions. A second receipt or a receipt on an
    # unflagged control is not evidence of the requested native program.
    fields = {item.receipt_field for item in codec.generation_operators}
    if isinstance(operator, dict):
        fields = {field for field in fields if field != operator.get("receipt_field")}
    if any(rank.get(field) is not None for rank in ranks for field in fields):
        return None
    action, pull = "mixed-radix", recipe.get("expansion_policy", "push") == "xor-pull-auto"
    grouped = recipe.get("xor_pull_grouped", False)
    if (type(grouped) is not bool or grouped != (recipe.get("xor_pull_grouping") is not None)
            or grouped and not pull):
        return None
    if operator is not None:
        definition = next((item for item in codec.generation_operators
                           if isinstance(operator, dict) and item.key == operator.get("key")), None)
        expected_program = coordinate_generation_program(definition, recipe.get("coordinate_certificate"))
        if (definition is None or template and definition != template.operator
                or recipe.get("generation") != "direct" or not isinstance(operator, dict)
                or set(operator) != {"key", "receipt_field", "certificate"}
                or operator.get("receipt_field") != definition.receipt_field
                or expected_program is None):
            return None
        serialized = json.dumps(expected_program, sort_keys=True, separators=(",", ":"))
        if json.dumps(operator.get("certificate"), sort_keys=True, separators=(",", ":")) != serialized:
            return None
        if any(json.dumps(rank.get(definition.receipt_field), sort_keys=True,
                          separators=(",", ":")) != serialized
               for rank in report.get("segment_memory_by_rank", ())):
            return None
        action = "mixed-radix" if expected_program["mixed_rank_action"] else "xor"
    if interval and action != "mixed-radix":
        return None
    if pull and (operator is None or action != "xor" or recipe["frontier_bits"] != 3):
        return None
    phase = _cyclic_phase_rank_evidence(report, domain, coordinate_codec=codec.receipt_codec,
                                       action=action, allow_pull=pull, interval=interval)
    if phase is None:
        return None
    if operator is not None:
        if any(type(rank.get("product_route_generators")) is not int
               or rank["product_route_generators"] != expected_program["original_generators"]
               for rank in ranks):
            return None
        phase["generation_operator"] = operator
    if pull:
        grouping = recipe.get("xor_pull_grouping")
        if grouping is not None:
            expected_grouping = affine_binary_pull_groups(recipe.get("coordinate_certificate"), report["world"])
            if expected_grouping is None or json.dumps(grouping) != json.dumps(expected_grouping):
                return None
        observed_pull = _coordinate_xor_pull_evidence(report, grouping)
        if observed_pull is None:
            return None
        if grouping is not None:
            observed_pull["grouping"] = grouping
        phase["pull"] = observed_pull
    certificate_field = codec.certificate_field
    if certificate_field is not None and recipe.get("coordinate_certificate_field") != certificate_field:
        return None
    if certificate_field is not None:
        expected = recipe.get("coordinate_certificate")
        if not isinstance(expected, dict) or expected.get("domain") != domain:
            return None
        proof = expected.get("layout")
        if standalone:
            from .memory_admission import affine_program_barrier
            from .physical_coordinates import verifies_layout_program

            proposal = recipe.get("coordinate_proposal")
            if (not isinstance(proof, dict) or not isinstance(proposal, dict)
                    or proposal.get("requires_matched_canonical_pilot") is not False
                    or proposal.get("measured_speed_status") != "UNVERIFIED"
                    or proposal.get("unavailable_control") != template.unrepresentable_control
                    or json.dumps(recipe.get("logical_owners")) != json.dumps(list(range(len(ranks))))):
                return None
            barrier = affine_program_barrier(definition, proof.get("canonical"), expected_program)
            if (barrier is None or json.dumps(proposal.get("canonical_program_barrier"), sort_keys=True)
                    != json.dumps(barrier, sort_keys=True)
                    or not verifies_layout_program(expected, digest, len(ranks), codec.worker_value)):
                return None
        if codec.canonical_candidate and codec.worker_value == "matrix-structural":
            # The structure certificate proves the coordinate transform.
            # Rank action, generation operator and expansion are separate
            # axes. Check the registered executable combination, including
            # all-rank program equality verified above.
            if (not isinstance(proof, dict) or expected.get("adapter") != codec.worker_value
                    or template is None or recipe.get("coordinate_plan") != candidate
                    or recipe.get("generation") not in ("direct", "materialized")):
                return None
            canonical = proof.get("canonical")
            if (not isinstance(canonical, dict) or canonical.get("adapter") != "matrix-structural"
                    or type(canonical.get("device_metadata_words")) is not int
                    or expected.get("device_metadata_words") !=
                    canonical["device_metadata_words"] + len(canonical.get("basis", ())) ** 2):
                return None
        if codec.canonical_candidate is not None:
            if (not isinstance(proof, dict) or (proof.get("schema") == 3) != interval
                    or type(proof.get("schema")) is not int or proof["schema"] not in (1, 2, 3)):
                return None
            if interval:
                from .physical_coordinates import verifies_layout_program
                if (proof.get("owner_mode") != "interval_rank" or proof.get("owner_axes") != []
                        or proof.get("execution_status") != "NATIVE_INTERVAL_LAYOUT_V3"
                        or not standalone and not verifies_layout_program(expected, digest, len(ranks), codec.worker_value)):
                    return None
        elif isinstance(proof, dict) and proof.get("schema") == 3:
            return None
        if isinstance(proof, dict) and proof.get("schema") == 2:
            if (proof.get("owner_mode") != "cyclic_rank" or proof.get("owner_axes") != []
                    or type(proof.get("owner_world")) is not int
                    or proof["owner_world"] != len(report["segment_memory_by_rank"])
                    or proof.get("execution_status") != "NATIVE_CYCLIC_LAYOUT_V2"):
                return None
        # Canonical JSON distinguishes booleans from integers as well as binding
        # every original labeled delta. Missing old cache evidence is inconclusive.
        expected_json = json.dumps(expected, sort_keys=True, separators=(",", ":"))
        if any(json.dumps(rank.get(certificate_field), sort_keys=True, separators=(",", ":")) != expected_json
               for rank in report["segment_memory_by_rank"]):
            return None
        phase["certificate"] = expected
    if codec.canonical_candidate is not None:
        phase["layout_request_digest"] = recipe["coordinate_request_digest"]
    direct = phase["generation"] != "materialized"
    generation = recipe.get("generation")
    if generation is not None and direct != (generation == "direct"):
        return None
    # Old cache/caller descriptors did not bind physical shape. Newly compiled
    # recipes must agree with the exact start-owner permutation and rounded arena.
    owners = recipe.get("logical_owners", [])
    ranks = report["segment_memory_by_rank"]
    if owners:
        if (len(owners) != len(ranks) or sorted(owners) != list(range(len(ranks)))
                or [rank.get("bitmap_logical_owner") for rank in ranks] != owners):
            return None
        whole, extra = divmod(domain, len(ranks))
        bits = recipe["frontier_bits"]
        for rank, owner in zip(ranks, owners):
            rows = whole + (owner < extra)
            storage = 8 * (max(1, (rows + 31) // 32) if bits == 2 else 3 * max(1, (rows + 63) // 64))
            if (rank.get("bitmap_owner_rows") != rows or rank.get("bitmap_storage_bits_per_state") != bits
                    or rank.get("bitmap_storage_bytes") != storage):
                return None
    return phase


def completed_external_coordinates(selection):
    """A completed ranked pilot may establish a usable plan without a speed ratio."""
    selected = selection.get("selected")
    baseline = selection.get("unmeasured_baseline") or {}
    sizes = selection.get("completed_candidate_layer_sizes")
    trial = selection.get("selected_external_trial")
    if (selected not in DENSE_COORDINATE_RECIPES or selected in _ADAPTATION_REQUIRES_CONTROL
            or selected in DENSE_COLOR_ARMS or selected in _RANK_PREFILTER_CONTROLS
            or selected != selection.get("completed_candidate") or selection.get("speed_status") != "UNVERIFIED"
            or baseline.get("candidate") == selected
            or not sizes or type(trial) is not int or trial < 0
            or not selection.get("selected_cyclic_phase_rank")):
        return False
    attempts = selection.get("attempts") or ()
    if baseline.get("reason") == "PILOT_DEADLINE":
        if not any(row.get("candidate") == baseline.get("candidate") and row.get("reason") in _PILOT_TIMEOUTS
                   and (row.get("external_trial_failure") or {}).get("reason") == "NATIVE_DEADLINE"
                   for row in attempts):
            return False
    else:
        # A resource refusal can justify reusing a completed direct traversal,
        # never a speed comparison. Bind the exact committed prefix to a
        # single distinct external trial, including when the direct ran first.
        phase = selection["selected_cyclic_phase_rank"]
        if (baseline.get("candidate") != "balanced_default" or not _direct_counts_arm(selected)
                or phase.get("generation") not in ("compact-xor", "compact-mixed")
                or not phase.get("certificate")):
            return False
        stops = [row for row in attempts if row.get("candidate") == baseline["candidate"]
                 and pilot_capacity_stop(row) and row["capacity_stop"] == baseline.get("reason")]
        if len(stops) != 1:
            return False
        stop = stops[0]
        index = stop.get("external_trial")
        if (type(index) is not int or index < 0 or index == trial or stop.get("reused_full_pilot")
                or sum(row.get("external_trial") == index for row in attempts) != 1
                or stop["last_depth"] >= len(sizes)
                or stop.get("capacity_prefix_layer_sizes") != list(sizes[:stop["last_depth"] + 1])):
            return False
    return any(row.get("candidate") == selected and row.get("scope") == "FULL_BFS"
               and row.get("reason") in _FULL_REASONS and row.get("external_trial") == trial
               and row.get("layer_sizes") == sizes and not row.get("comparison_excluded")
               and all(row.get(field) and row[field] == selection.get("selected_" + field)
                       for field in ("rank_geometry", "admitted_batches", "admitted_queue_capacities",
                                     "cyclic_phase_rank"))
               for row in attempts)


def _uncompared_coordinate_pull(selection, selected):
    """A complete, verified scalar Pull can prove coverage without proving speed."""
    control = selection.get("unmeasured_pull_control", {})
    return (selection.get("status") == "COMPLETION_FALLBACK_UNVERIFIED"
            and selection.get("speed_status") == "UNVERIFIED"
            and selected == selection.get("completed_candidate")
            and selected in DENSE_COORDINATE_PULL_CONTROLS
            and not DENSE_COORDINATE_RECIPES[selected].grouped_pull
            and control.get("candidate") == DENSE_COORDINATE_PULL_CONTROLS[selected]
            and control.get("reason") in _PILOT_TIMEOUTS)


def _archive_quota_prefix(report):
    """Bound the best possible partition of the already computed layer.

    All candidates write the same signed 64-bit vectors, including when
    the invocation has reduced the graph before creating its catalog.
    Ignore index bytes in the lower bound. A single saturated rank alone
    cannot exclude another map with a larger committed archive.
    """
    from .host_memory import archive_finalization_reserve
    from .traversal_receipt import _archive_prefix

    archive = report.get("state_archive")
    memory = report.get("segment_memory_by_rank")
    world = report.get("world")
    failed = report.get("state_archive_failed_depth")
    if (report.get("status") != "INCOMPLETE" or report.get("reason") != "STATE_ARCHIVE_DISK_BUDGET"
            or type(failed) is not int or failed < 0 or type(world) is not int or not 1 <= world <= 128
            or not isinstance(memory, list) or len(memory) != world
            or not isinstance(archive, dict) or archive.get("schema") != 1
            or archive.get("state_encoding") != "signed_int64_le_vectors"
            or archive.get("archive_status") != "INCOMPLETE" or archive.get("world") != world
            or not report.get("graph_digest") or archive.get("graph_digest") != report["graph_digest"]):
        return None
    width = archive.get("state_width")
    sealed = archive.get("completed_through_depth")
    if type(width) is not int or not 0 < width < 1 << 32:
        return None
    sizes = _archive_prefix(report, sealed)
    if (sizes != archive.get("layer_sizes") or sum(sizes) != archive.get("rows")
            or not report["layer_sizes"] or report["layer_sizes"][0] != 1
            or any(n <= 0 for n in report["layer_sizes"])):
        return None
    reserve = archive_finalization_reserve(width)
    quotas = [r.get("state_archive_disk_budget_bytes") if isinstance(r, dict) else None for r in memory]
    if any(type(q) is not int or not reserve <= q < 1 << 64 for q in quotas):
        return None
    available = sum(q - reserve for q in quotas)
    required = sum(report["layer_sizes"]) * width * 8
    if required <= available:
        return None
    return dict(failed_depth=failed, archived_through_depth=sealed, rows=sum(sizes),
                required_payload_bytes=required, available_payload_bytes=available,
                rank_budgets_bytes=quotas, state_width=width)


def _owned_layout_answer(selection, key):
    """A completed, privately held result never authorizes replay of Q."""
    return (selection.get("status") == "COMPLETION_FALLBACK_UNVERIFIED"
            and selection.get("completed_candidate") == key and not selection.get("reused")
            and selection.get("scope") == "FULL_BFS" and selection.get("speed_status") == "UNVERIFIED"
            and selection.get("requested_result_contract") == "LAYER_COUNTS"
            and selection.get("final_round_skipped") == "RETAINED_EXACT_COUNTS"
            and key in DENSE_LAYOUT_CONTROLS and key not in DENSE_COORDINATE_PULL_CONTROLS
            and bool((selection.get("dense_plan_recipes", {}).get(key) or {}).get("coordinate_request_digest")))


def confirms_execution(selection, report):
    """Check a production result against the recorded pilot before reuse."""
    actual = tuple(report["layer_sizes"])
    complete = report["status"] == "COMPLETE"
    for phase in (selection, selection.get("screening"), selection.get("final_round")):
        if phase:
            _check_graph_bounds(actual, complete, phase.get("cpu_prefix") or {})
            _check_graph_bounds(actual, complete, phase.get("graph_bounds") or {})
    selected = selection.get("selected")
    placement = selection.get("arena_placements", {}).get(selected)
    if placement is not None and tuple(report.get("devices", ())) != tuple(placement):
        return False
    completion_pull = _uncompared_coordinate_pull(selection, selected)
    if selected in DENSE_COORDINATE_PULL_CONTROLS and not completion_pull:
        comparison = selection.get("coordinate_pull_comparisons", {}).get(selected)
        if not isinstance(comparison, dict) or comparison.get("control") != DENSE_COORDINATE_PULL_CONTROLS[selected]:
            return False
    if selected in DENSE_LAYOUT_CONTROLS and not (
            _owned_layout_answer(selection, selected)
            and selection.get("production_result_source") == "COMPLETED_UNRATED_LOCAL_PILOT"
            and selection.get("selected_cyclic_phase_rank")):
        comparison = selection.get("coordinate_layout_comparisons", {}).get(selected)
        if (not isinstance(comparison, dict)
                or comparison.get("control") != _layout_control(selected, selection.get("candidates", ()))):
            return False
    if selected in DENSE_COORDINATE_RECIPES:
        selection.pop("production_layout_feasibility", None)
        # Coordinate decoding can be materialized; it is not proof of rank->rank.
        selection.pop("production_direct_rank_confirmed", None)
        selection["production_cyclic_phase_rank_confirmed"] = False
    if selected in _RANK_PREFILTER_CONTROLS:
        selection["production_adaptation_confirmed"] = False
    if selected in DENSE_GENERATION_ARMS or selected in (_HASH_GENERATION_ARM, DENSE_DIRECT_JOINT_ARM):
        selection["production_adaptation_confirmed"] = False
        selection.pop("production_dense_generation_parents", None)
        selection.pop("production_hash_generation_parents", None)
    pilot_contract = selection.get("pilot_result_contract")
    requested_contract = selection.get("requested_result_contract", pilot_contract)
    hash_storage_confirmed = _confirm_hash_storage(selection, report)
    if selected in PACKED_AFFINE_ARMS and not hash_storage_confirmed:
        if selection.get("reused") and selection["status"] == "CAPACITY_REPLANNED":
            selection["production_recovery_confirmed"] = False
        return False
    if pilot_contract is not None:
        selection["archive_performance_status"] = "UNVERIFIED"
    # Exact reference layers still apply if a runtime detail prevents a
    # performance comparison.
    oracle = selection.get("cpu_prefix", {})
    oracle_sizes = tuple(oracle.get("layer_sizes", ()))
    if oracle_sizes:
        _check_prefix(actual, complete, oracle_sizes, oracle.get("stop") == "EXHAUSTED")
    completed_sizes = tuple(selection.get("completed_candidate_layer_sizes", ()))
    if completed_sizes and selection["selected"] == selection.get("completed_candidate"):
        _check_prefix(actual, complete, completed_sizes, True)
    recovery = selection.get("capacity_recovery")
    if recovery is not None and selection["selected"] == recovery["candidate"]:
        _check_prefix(actual, complete, tuple(recovery["layer_sizes"]), recovery["complete"])
        earlier, earlier_complete = _screening_reference(selection.get("screening", {}))
        if earlier:
            _check_prefix(actual, complete, earlier, earlier_complete)
    if selection.get("selected") in HASH_DEDUP_ARMS:
        check_hash_dedup_receipt(report, selection.get("launch_segment_strategy"))
    key = selection.get("selected")
    wide_filter = key in WIDE_SENDER_FILTER_CONTROLS
    boundary = key in (BOUNDARY_WIDE_FILTER_ARM, BOUNDARY_WIDE_FILTER_CONTROL)
    if wide_filter:
        selection["production_wide_sender_filter_confirmed"] = False
        selection.pop("production_wide_sender_filter", None)
    if boundary:
        shape = _boundary_filter_shape(report)
        expected_shape = selection.get("selected_boundary_filter_shape")
        confirmed = shape is not None and (
            shape == expected_shape or (expected_shape is None and not wide_filter)
        )
        selection["production_boundary_route_confirmed"] = confirmed
        if not confirmed:
            return False
    if wide_filter:
        sender = _wide_sender_evidence(report, adaptive=True, expanded_depths=len(actual) - int(not complete),
                                       boundary=boundary)
        if sender is None:
            return False
    if selection.get("selected") in _REDUCED_GENERATOR_ARMS:
        counts = _reduced_generator_counts(report)
        if counts is None:
            raise RuntimeError("EXECUTION_REDUCED_GENERATOR_PLAN_NOT_VERIFIED")
        selection["production_generator_counts"] = counts
        expected_counts = selection.get("selected_generator_counts")
        if expected_counts is not None and counts != expected_counts:
            return False
    if selection.get("selected") == LOOP_FREE_HASH_ARM:
        route = _loop_route_evidence(report)
        confirmed = route is not None and route[0] == "permutation-self-loop"
        selection["production_loop_free_confirmed"] = confirmed
        if not confirmed:
            return False
        selection["production_loop_free_candidates_by_rank"] = route[1]
    if selection.get("selected") == "hash_full_history":
        confirmed = _hash_full_history_executed(report)
        selection["production_hash_full_history_confirmed"] = confirmed
        if not confirmed:
            raise RuntimeError("EXECUTION_HASH_FULL_HISTORY_NOT_VERIFIED")
    history_medium = COLD_HISTORY_MEDIA.get(selection.get("selected"))
    if history_medium is not None:
        history = _cold_history_evidence(report, history_medium, allow_invalidated_guard=True)
        if history is None:
            raise RuntimeError("EXECUTION_COLD_HISTORY_PLAN_NOT_VERIFIED")
        selection["production_cold_history_by_rank"] = history
        prefix = tuple(selection.get("cold_history_layer_sizes", ()))
        if prefix:
            _check_prefix(actual, complete, prefix, False)
            selection["production_cold_history_matched_depth"] = min(len(actual), len(prefix)) - 1
        if any(row.get("tmpfs_swap_guard_verified") is False for row in history):
            matched = tuple(selection.get("matched_layer_sizes", ()))
            if matched:
                _check_prefix(actual, complete, matched, selection.get("scope") == "FULL_BFS")
            selection["production_performance_status"] = "UNVERIFIED_COLD_HISTORY"
            return False
        pilot = selection.get("selected_cold_history_by_rank")
        if pilot is not None:
            quotas = ("ram_budget_bytes", "disk_budget_bytes", "state_archive_disk_budget_bytes",
                      "tmpfs_budget_bytes", "tmpfs_page_reserve_bytes", "tmpfs_swap_guard",
                      "tmpfs_groups_sha256", "tmpfs_group_index", "tmpfs_group_ranks")
            same_quotas = len(history) == len(pilot) and all(
                all(row.get(key) == reference.get(key) for key in quotas) for row, reference in zip(history, pilot)
            )
            if not same_quotas or (complete and not any(row["rows"] for row in history)):
                selection["production_performance_status"] = "UNVERIFIED_COLD_HISTORY"
                return False
    if selection.get("selected") in {LOCAL_DIRECT_RANK_ARM, *LOCAL_PULL_ARMS}:
        route = _local_direct_rank_evidence(report, selection.get("local_direct_rank_domain"))
        expected_route = selection.get("selected_dense_local_direct_action")
        confirmed = route is not None and (expected_route is None or expected_route == route)
        selection["production_direct_rank_confirmed"] = confirmed
        if not confirmed:
            return False
        selection["production_dense_local_direct_action"] = route
    exchange = _SEGMENTED_EXCHANGE_ARMS.get(selection.get("selected"))
    if exchange is not None:
        realized = _segmented_exchange(report)
        selection["production_transport"] = realized
        selection["production_transport_confirmed"] = realized == exchange
        if realized != exchange:
            return False
    pilot_carousel = selection.get("selected_compact_carousel_shape")
    pilot_pin = selection.get("selected_compact_hash_pin_shape")
    if selected == COMPACT_CAROUSEL_ARM or pilot_pin is not None:
        shape = _compact_carousel_shape(report, 3 if selected == COMPACT_CAROUSEL_ARM else 1)
        selection["production_transport_confirmed"] = (
            shape is not None and shape == (pilot_pin or pilot_carousel)
        )
        if not selection["production_transport_confirmed"]:
            selection["production_performance_status"] = "UNVERIFIED_GEOMETRY"
            return False
    if selection.get("selected") == "ranked_dense_grouped":
        indexes = _dense_prefix_indexes(report)
        pilot_indexes = selection.get("selected_dense_prefix_index_by_rank")
        comparison = selection.get("dense_prefix_comparison")
        confirmed = bool(indexes and all(index["prefix_layout"] == "grouped" for index in indexes))
        if confirmed and pilot_indexes is not None:
            confirmed = ([index["capacity_tiles"] for index in indexes]
                         == [index["capacity_tiles"] for index in pilot_indexes])
        if confirmed and isinstance(comparison, dict) and comparison.get("sequential_scan_required"):
            confirmed = any(index["sequential_layers"] for index in indexes)
        selection["production_dense_prefix_index_by_rank"] = indexes
        selection["production_dense_prefix_confirmed"] = confirmed
        if not confirmed:
            return False
    expected_color_layout = None
    if selected in DENSE_COLOR_ARMS:
        expected_color_layout = selection.get("selected_dense_color_layout")
        color_domain = (expected_color_layout["shape"][0]["domain"] if expected_color_layout
                        else selection.get("dense_color_rank_domain"))
        layout = _dense_color_layout(report, color_domain, selected)
        selection["production_dense_color_confirmed"] = layout is not None and (
            expected_color_layout is None or layout == expected_color_layout
        )
        if requested_contract == "STATE_ARCHIVE":
            archived = _dense_color_archive(report)
            selection["production_archive_prefix_confirmed"] = archived is not None
            if archived is None:
                return False
    coordinate_phase = None
    if selected in DENSE_COORDINATE_RECIPES:
        recipe = selection.get("dense_plan_recipes", {}).get(selected)
        if recipe is None:
            recipe = DENSE_COORDINATE_RECIPES[selected].evidence()
        coordinate_domain = selection.get("coordinate_rank_domains", {}).get(
            selected, selection.get("product_rank_domains", {}).get(selected))
        coordinate_phase = _coordinate_recipe_evidence(report, coordinate_domain, recipe, candidate=selected)
        selected_phase = selection.get("selected_cyclic_phase_rank")
        confirmed = coordinate_phase is not None and (selected_phase is None or coordinate_phase == selected_phase)
        if selection.get("final_round_skipped") in ("RESIDENT_DOMAIN_BEYOND_CAPACITY_STOP",
                                                   "HASH_STORAGE_LOWER_BOUND"):
            actual_planes = _fixed_coordinate_planes(report, coordinate_phase)
            confirmed = confirmed and bool(actual_planes) and actual_planes == selection.get("selected_fixed_domain")
            selection["production_resident_planes_confirmed"] = confirmed
        selection["production_cyclic_phase_rank_confirmed"] = confirmed
        if coordinate_phase is not None and coordinate_phase["generation"] != "materialized":
            selection["production_direct_rank_confirmed"] = confirmed
        if coordinate_phase is None and DENSE_COORDINATE_RECIPES[selected].unrepresentable_control is not None:
            # A standalone layout has no reference execution to fall back on.
            # A missing or inconsistent actual program is a correctness error.
            raise RuntimeError("AFFINE_STANDALONE_EXECUTION_MISMATCH")
        if not confirmed:
            return False
        if DENSE_COORDINATE_RECIPES[selected].unrepresentable_control is not None:
            # The exact result can stand alone. An absent canonical executable
            # cannot give evidence of a speedup, even on a cached selection.
            if (selection.get("coordinate_layout_comparisons") or {}).get(selected) is not None:
                return False
            selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED",
                             production_layout_feasibility=recipe["coordinate_proposal"]["canonical_program_barrier"])
        if selected in DENSE_COORDINATE_PULL_CONTROLS:
            counts = _dense_pull_layers_by_rank(report)
            selection["production_pull_layers_by_rank"] = counts
            first_pull = selection.get("selected_dense_first_pull_depth")
            if (not counts or first_pull is not None and any(
                    rank.get("dense_first_pull_depth") != first_pull for rank in report["segment_memory_by_rank"])
                    or (completion_pull or selection.get("scope") == "FULL_BFS")
                    and selection.get("selected_dense_pull_layers_by_rank", counts) != counts):
                selection["production_performance_status"] = "UNVERIFIED_PULL_POLICY"
                return False
    expected = tuple(selection.get("matched_layer_sizes", ()))
    dormant_pull = selection["status"] == DORMANT_MIXED_PULL_STATUS
    if completion_pull:
        expected = completed_sizes
        selection["production_performance_status"] = "UNVERIFIED"
        if (not expected or not coordinate_phase.get("pull") or report.get("reason") not in _FULL_REASONS
                or not selection.get("selected_rank_geometry")
                or not selection.get("selected_admitted_batches")
                or not selection.get("selected_admitted_queue_capacities")
                or sum(expected) != coordinate_domain or requested_contract == "STATE_ARCHIVE"):
            return False
    elif selection["status"] == "ADMISSION_ONLY_UNVERIFIED" and selection.get("resident_coordinate_plan"):
        # There was no comparable isolated timing. Bind the live launch to
        # the certified plan and to the independent bounded prefix only.
        witness = selection["resident_coordinate_plan"]
        selection["production_performance_status"] = "UNVERIFIED"
        if (coordinate_phase is None or coordinate_phase["generation"] == "materialized"
                or witness.get("candidate") != selected or witness.get("rank_domain") != coordinate_domain
                or selection.get("attempts") or not oracle_sizes or not actual or actual[0] != 1
                or sum(actual) > coordinate_domain or not _rank_geometry(report) or _partial_admission(report)
                or not _covers_declared_ranks(report, len(report["rank_plans"]))
                or witness.get("save_all_states") is not (requested_contract == "STATE_ARCHIVE")):
            return False
        if requested_contract == "STATE_ARCHIVE":
            archive = report.get("state_archive")
            valid = (isinstance(archive, dict) and archive.get("layer_sizes") == list(actual)
                     and archive.get("completed_through_depth") == len(actual) - 1
                     and (not complete or archive.get("archive_status") == "COMPLETE"))
            selection["production_archive_prefix_confirmed"] = valid
            if not valid:
                return False
        selection["reference_layers_checked"] = min(len(oracle_sizes), len(actual))
        return True
    elif selection["status"] == "CAPACITY_REPLANNED" and selection.get("reused"):
        from .recovery_profile import confirm_recovery_profile

        # The saved completion proves feasibility under its own limits.
        selection.update(production_performance_status="UNVERIFIED", speed_status="UNVERIFIED",
                         public_balanced_slowdown_status="UNVERIFIED")
        return confirm_recovery_profile(selection, report)
    elif selection["status"] == "VERIFIED_FULL_PILOT":
        selection["production_performance_status"] = "UNVERIFIED"
        if (not completed_external_coordinates(selection) or expected != completed_sizes
                or selection.get("scope") != "FULL_BFS" or not complete or report.get("reason") not in _FULL_REASONS
                or requested_contract == "STATE_ARCHIVE" or pilot_contract == "STATE_ARCHIVE"
                or report.get("state_archive") is not None):
            return False
    elif selection["status"] == "ADMISSION_ONLY_UNVERIFIED" and selection.get("scope") == "EXTERNAL_ADMISSION_PREFIX":
        # A live witness can pin a replay after a complete traversal. It
        # carries no timing comparison, even if the second request is warm.
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
        if (len(expected) != 2 or requested_contract == "STATE_ARCHIVE"
                or pilot_contract == "STATE_ARCHIVE" or report.get("state_archive") is not None
                or not selection.get("selected_rank_geometry")
                or not selection.get("selected_admitted_batches")
                or not selection.get("selected_admitted_queue_capacities")):
            return False
    elif selection["status"] == "SMALL_EXACT_GRAPH" and selection.get("enumerated_reference"):
        # There was no timing contest. Only the fully enumerated domain can
        # certify this direct run, and only after all its rows are committed.
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
        if (not expected or selected != "current" or selection.get("attempts")
                or oracle_sizes != expected or oracle.get("stop") != "EXHAUSTED"
                or not complete or report.get("reason") not in _FULL_REASONS):
            return False
        if requested_contract == "STATE_ARCHIVE":
            archive = report.get("state_archive")
            valid = (isinstance(archive, dict) and archive.get("archive_status") == "COMPLETE"
                     and archive.get("layer_sizes") == list(expected)
                     and archive.get("completed_through_depth") == len(expected) - 1)
            selection.update(production_archive_prefix_confirmed=valid, archive_performance_status="UNVERIFIED")
            if not valid:
                return False
        elif report.get("state_archive") is not None:
            return False
    elif selection["status"] == "ARCHIVE_QUOTA_PREFIX":
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED",
                         archive_performance_status="UNVERIFIED", production_archive_prefix_confirmed=False)
        proof = _archive_quota_prefix(report)
        if (proof is None or proof != selection.get("archive_quota_prefix")
                or selection.get("reused") or selection.get("scope") != "COMMITTED_PREFIX"
                or selected not in ("current", "balanced_default")
                or pilot_contract != "STATE_ARCHIVE" or requested_contract != pilot_contract
                or not selection.get("selected_rank_geometry") or actual != expected):
            return False
    elif selection["status"] == "SMALL_NATIVE_COMPLETE":
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
        archive = report.get("state_archive")
        capacity_result = selection.get("final_round_skipped") in (
            *_CAPACITY_COMPLETIONS.values(), *_RECOVERED_RESULTS.values(), _EXTERNAL_RECOVERY, _EXTERNAL_ARCHIVE_RECOVERY, _FAST_CAPACITY_COUNTS, _RESIDENT_CAPACITY_COUNTS)
        short_direct = selection.get("final_round_skipped") in _SHORT_DIRECT_RESULTS
        short_result = short_direct or selection.get("final_round_skipped") in (
            _SHORT_EXTERNAL_COUNTS, _RETAINED_EXTERNAL_COUNTS, _SHORT_LOCAL_COUNTS, _SHORT_ARCHIVE, _RESIDENT_REFERENCE_ARCHIVE)
        retained_reference = capacity_result or short_result or "completed_pilot_preset" in selection
        if (not expected or completed_sizes != expected or selected != selection.get("completed_candidate")
                or selection.get("scope") != "FULL_BFS" or not complete or report.get("reason") not in _FULL_REASONS
                or retained_reference and not _completed_reference_result(selection, expected)
                or not retained_reference
                and not (selection.get("production_result_source") == "COMPLETED_LOCAL_PILOT"
                         and selected == "current" and "external_trial" not in report
                         and not selection.get("attempts") and not selection.get("reused")
                         and not selection.get("final_round_skipped") and actual == expected)
                and not (selected == "current" and selection.get("completed_candidate_geometry")
                         and selection["completed_candidate_geometry"] == selection.get("selected_rank_geometry")
                         and selection.get("selected_admitted_batches")
                         and selection.get("selected_admitted_queue_capacities")
                         and len(selection.get("attempts", ())) == 1
                         and selection["attempts"][0].get("candidate") == selected
                         and selection["attempts"][0].get("scope") == "FULL_BFS"
                         and selection["attempts"][0].get("reason") == report.get("reason"))
                and not (selection.get("final_round_skipped") == "STARTUP_EDGE_SET_EXHAUSTED"
                         and selected == "current" and requested_contract == "STATE_ARCHIVE"
                         and (selection.get("cpu_prefix") or {}).get("stop") == "EXHAUSTED"
                         and tuple(selection["cpu_prefix"].get("layer_sizes", ())) == expected)
                and not _external_reference_setup(selection, expected)):
            return False
        resident_reason = selection.get("final_round_skipped")
        if resident_reason in (_RESIDENT_CAPACITY_COUNTS, _RESIDENT_DIRECT_COUNTS, _RESIDENT_DIRECT_ARCHIVE):
            trial = selection["attempts"][0]
            hits = trial.get("pilot_communicator_reused_by_rank")
            if not _reused_direct_group(trial) or len(hits) != report.get("world"):
                return False
            if selection.get("reused"):
                # A production replay has no pilot communicator counters.
                # Bind it to the newly admitted plan. The common checks below
                # still compare the actual geometry, owner cuts and output.
                live = selection.get("live_admission") or {}
                if (live.get("status") not in {"EXACT_SELECTED_PLAN_READMITTED", "HASH_RECIPE_READMITTED"}
                        or live.get("status") == "HASH_RECIPE_READMITTED" and not live.get("recipe_preserved")
                        or not selection.get("selected_rank_geometry")
                        or not selection.get("selected_admitted_batches")
                        or not selection.get("selected_admitted_queue_capacities")
                        or "external_trial" in report or "pilot_launch_mode" in report):
                    return False
            elif not _reused_direct_group(report) or hits != report["pilot_communicator_reused_by_rank"]:
                return False
            elif resident_reason == _RESIDENT_CAPACITY_COUNTS and (
                    trial.get("rank_geometry") != _rank_geometry(report)
                    or trial.get("admitted_batches") != _admitted_batches(report)
                    or trial.get("admitted_queue_capacities") != _admitted_queue_capacities(report)):
                return False
        if short_direct:
            domain = selection.get("product_rank_domains", {}).get(selected)
            trial = selection["attempts"][0]
            if (not _direct_counts_arm(selected) or selection.get("first_direct_probe") != selected
                    or type(domain) is not int or sum(expected) > domain
                    or any(not trial.get(field) or selection.get("selected_" + field) != trial[field]
                           for field in ("rank_geometry", "admitted_batches", "admitted_queue_capacities"))):
                return False
            if selected == _MIXED_PUSH_ARM:
                if not trial.get("mixed_push_shape") or _mixed_push_shape(report, domain) != trial["mixed_push_shape"]:
                    return False
            elif (not coordinate_phase or coordinate_phase["generation"] == "materialized"
                  or domain != coordinate_domain or recipe.get("generation") != "direct"
                  or coordinate_phase != trial.get("cyclic_phase_rank")
                  or coordinate_phase != selection.get("selected_cyclic_phase_rank")):
                return False
        if requested_contract == "STATE_ARCHIVE" or pilot_contract == "STATE_ARCHIVE":
            if (requested_contract != pilot_contract or not isinstance(archive, dict)
                    or archive.get("archive_status") != "COMPLETE" or archive.get("layer_sizes") != list(expected)
                    or archive.get("completed_through_depth") != len(expected) - 1):
                return False
        elif archive is not None:
            return False
    elif (selection["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
          and selection.get("production_result_source") == "COMPLETED_UNRATED_LOCAL_PILOT"):
        expected = completed_sizes
        if (not complete or not expected or selected != selection.get("completed_candidate")
                or selection.get("reused") or selection.get("speed_status") != "UNVERIFIED"
                or report.get("reason") not in _FULL_REASONS or actual != expected
                or requested_contract == "STATE_ARCHIVE" or pilot_contract == "STATE_ARCHIVE"
                or report.get("state_archive") is not None or "external_trial" in report
                or selection.get("completed_candidate_geometry") != (_rank_geometry(report) or None)):
            return False
        selection["production_performance_status"] = "UNVERIFIED"
    elif (selection["status"] == "PHYSICAL_PEAK_UNAVAILABLE"
          and selection.get("production_result_source") == "COMPLETED_UNRATED_LOCAL_PILOT"):
        if (selected != "current" or selection.get("reused") or not expected or not complete
                or selection.get("scope") != "FULL_BFS" or report.get("reason") not in _FULL_REASONS
                or requested_contract == "STATE_ARCHIVE" or pilot_contract == "STATE_ARCHIVE"
                or report.get("state_archive") is not None or "external_trial" in report):
            return False
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
    elif selection["status"] == "FIXED_DOMAIN_CAPACITY":
        proof = selection.get("selected_fixed_domain")
        actual_proof = report.get("orbit_full_domain_allocation")
        if isinstance(proof, dict) and proof.get("scope") == "RESIDENT_COORDINATE_PLANES":
            actual_proof = _fixed_coordinate_planes(report, coordinate_phase)
            if proof != actual_proof:
                return False
        selection.update(speed_status="UNVERIFIED", production_performance_status="UNVERIFIED")
        if (not expected or not isinstance(proof, dict) or not isinstance(actual_proof, dict)
                or requested_contract == "STATE_ARCHIVE" or report.get("state_archive") is not None
                or any(proof.get(k) != actual_proof.get(k) for k in ("scope", "domain", "bits", "owner_ends"))):
            return False
    elif selection["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN", DORMANT_MIXED_PULL_STATUS} or not expected:
        return False
    domain = selection.get("product_rank_domains", {}).get(selection.get("selected"))
    if selected in DENSE_COORDINATE_RECIPES:
        if coordinate_phase != selection.get("selected_cyclic_phase_rank"):
            return False
    elif domain is not None:
        selected = selection["selected"]
        if selected in (DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL,
                        DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL):
            signature = _dense_direct_owner_codec(report, domain, active=selected in (
                DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_JOINT_ARM))
            confirmed = signature is not None and signature == selection.get("selected_dense_direct_owner_codec")
        elif selected in (DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL):
            shape = _mixed_interval_shape(report, domain, selected)
            confirmed = shape is not None and shape == selection.get("selected_dense_mixed_interval_shape")
        elif selected in (DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM):
            weighted = _weighted_interval_geometry(report, domain)
            workspace = _weighted_interval_workspace(report)
            confirmed = (weighted is not None and weighted == selection.get("selected_dense_weighted_interval_geometry")
                         and workspace is not None
                         and workspace == selection.get("selected_dense_weighted_interval_workspace"))
        else:
            confirmed = _product_rank_evidence(report, domain) is not None
        selection["production_direct_rank_confirmed"] = confirmed
        if not confirmed:
            return False
    pilot_complete = (completion_pull or selection.get("production_result_source") == "COMPLETED_UNRATED_LOCAL_PILOT"
                      or selection["scope"] == "FULL_BFS")
    _check_prefix(actual, complete, expected, pilot_complete)
    if pilot_contract == "STATE_ARCHIVE":
        archive = report.get("state_archive")
        archived = archive.get("layer_sizes") if isinstance(archive, dict) else None
        export = expected[:-1] if selection["status"] == "ARCHIVE_QUOTA_PREFIX" else expected
        covers_pilot = isinstance(archived, list) and tuple(archived[:len(export)]) == export
        selection["production_archive_prefix_confirmed"] = covers_pilot
        if not covers_pilot:
            return False
    owner_cuts = selection.get("selected_admitted_hash_owner_cuts")
    if owner_cuts is not None:
        actual_cuts = _admitted_hash_owner_cuts(report)
        selection["production_admitted_hash_owner_cuts"] = actual_cuts
        selection["production_hash_owner_cuts_confirmed"] = actual_cuts == owner_cuts
        if actual_cuts != owner_cuts:
            selection["production_performance_status"] = "UNVERIFIED_OWNER_CUTS"
            return False
    geometry = selection.get("selected_rank_geometry")
    if geometry is not None:
        batches = selection.get("selected_admitted_batches")
        queues = selection.get("selected_admitted_queue_capacities")
        if queues is not None:
            selection["production_admitted_queue_capacities"] = _admitted_queue_capacities(report)
        live = _rank_geometry(report)
        same_admission = (not _partial_admission(report)
                          and (queues is None or selection["production_admitted_queue_capacities"] == queues)
                          and (batches is None or _admitted_batches(report) == batches))
        matches = (same_admission and _compact_hash_rank_geometry(live, pilot_pin)
                   == _compact_hash_rank_geometry(geometry, pilot_pin))
        if (not matches and selection.get("status") == "FIXED_DOMAIN_CAPACITY"
                and selection.get("final_round_skipped") == "HASH_STORAGE_LOWER_BOUND"
                and coordinate_phase and selection.get("production_resident_planes_confirmed")
                and same_admission and queues and batches and not selection.get("reused")
                and _same_dense_launch_shape(geometry, live)):
            # The planner also reports a legacy HASH capacity on bitmap runs.
            # It may move after readmission. The actual bitmap, batch, queue,
            # owner map and every other launch dimension must still match.
            matches = True
            selection["production_legacy_capacity_by_rank"] = [row["capacity"] for row in live]
            selection["production_performance_status"] = "UNVERIFIED"
        allocation = selection.get("selected_dense_xor_allocation")
        if allocation and coordinate_phase is not None and selection["status"] == "MEASURED":
            # NCCL allocations already reduce free memory in a warm session.
            # Only the allowance changes. Compare every allocated byte as before.
            reserves = selection.get("production_warm_reserve_bytes_by_rank")
            if reserves is not None:
                if (selection.get("reused") is not True or len(reserves) != len(allocation)
                        or (selection.get("cache_decision") or {}).get("status") != "HIT"):
                    return False
                allocation = [dict(row, reserve_bytes=value) for row, value in zip(allocation, reserves)]
            bound = (same_admission and bool(queues and batches)
                     and requested_contract in (None, "LAYER_COUNTS")
                     and _same_dense_launch_shape(geometry, live)
                     and allocation == _dense_xor_allocation(report, coordinate_phase))
            selection["production_dense_allocation_confirmed"] = bound
            matches = bound
            if bound and reserves is not None:
                selection.update(production_performance_status="UNVERIFIED_PRESSURE", speed_status="UNVERIFIED",
                                 public_balanced_slowdown_status="UNVERIFIED")
                selection["live_admission"].update(reserve_changed=True, comparison_scope="ORIGINAL_PILOT_ONLY")
            if bound and live != geometry:
                selection["production_legacy_capacity_by_rank"] = [row["capacity"] for row in live]
                selection.setdefault("production_performance_status", "UNVERIFIED_AUTO_CAPACITY")
                selection.update(speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED")
                selection.setdefault("live_admission", {}).update(
                    geometry_changed=True, legacy_capacity_changed=True, comparison_scope="ORIGINAL_PILOT_ONLY")
        # A fully exported segmented traversal supplies its own capacity
        # witness. Keep pilot timings scoped to the original allocation.
        if (not matches and same_admission and queues and batches and complete
                and pilot_contract == "STATE_ARCHIVE" and selection.get("scope") == "FULL_BFS"
                and selection.get("production_archive_prefix_confirmed") is True
                and selection.get("production_affine_packed_confirmed") is True
                and selection.get("selected_affine_packed") is not None
                and (not selection.get("reused") or (
                    selection.get("reused") is True
                    and selection.get("final_round_skipped") == _EXTERNAL_ARCHIVE_RECOVERY
                    and selection.get("speed_status") == "UNVERIFIED"
                    and selection.get("requested_result_contract") == "STATE_ARCHIVE"
                    and selection.get("cache_decision") == {
                        "status": "HIT", "reason": "ARCHIVE_AND_GEOMETRY_READMITTED"}
                    and actual == expected))
                and not allocation and pilot_pin is None
                and _same_dense_launch_shape(geometry, live)):
            from .distributed_launch import _live_hash_owner_plan, hash_archive_recipe, hash_recipe_storage

            archive = report["state_archive"]
            if (archive.get("archive_status") == "COMPLETE" and archived == list(actual)
                    and archive.get("completed_through_depth") == len(actual) - 1
                    and _live_hash_owner_plan(report, archive=True) and hash_archive_recipe(report)
                    and hash_recipe_storage(report)):
                selection.setdefault("pilot_original_rank_geometry", geometry)
                selection["selected_rank_geometry"] = live
                selection.update(production_performance_status="UNVERIFIED_AUTO_CAPACITY",
                                 speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED",
                                 production_geometry_source="COMPLETED_HASH_ARCHIVE",
                                 production_pilot_geometry_matched=False)
                matches = True
        selection["production_geometry_confirmed"] = matches
        if not matches:
            selection["production_performance_status"] = "UNVERIFIED_GEOMETRY"
            return False
    first, last = selection.get("heavy_window_checkpoints", (0, len(expected) - int(not pilot_complete)))
    last = min(last, len(actual) - int(not complete))
    if selected in WIDE_SENDER_FILTER_CONTROLS:
        exercised = any(depth is not None and first <= depth < last
                        for depth in sender["first_policy_removal_depth_by_rank"])
        selection["production_wide_sender_filter_confirmed"] = exercised
        if not exercised:
            return False
        selection["production_wide_sender_filter"] = {
            key: value for key, value in sender.items()
            if key not in {"committed_by_rank", "committed_generated_by_rank"}
        }
    if selected in DENSE_COLOR_ARMS:
        if expected_color_layout is None or not selection["production_dense_color_confirmed"]:
            return False
    if dormant_pull:
        witness = selection["mixed_pull_dormant_prefix"]
        ranks = report.get("segment_memory_by_rank", ())
        policy = _dense_mixed_tail_policy(ranks)
        installed = (policy == witness["policy"]
                     and _mixed_push_shape(report, domain, allow_pull=True) == witness["push_shape"])
        selection["production_mixed_tail_policy_confirmed"] = installed
        selection["production_performance_status"] = "UNVERIFIED_DORMANT_POLICY"
        if not installed:
            return False
        counts = _dense_pull_layers_by_rank(report, selected)
        depth = ranks[0].get("dense_first_pull_depth") if counts is not None else None
        selection["production_pull_committed"] = depth is not None and 0 <= depth < len(actual) - 1
        return len(actual) >= len(expected)
    if selected == DENSE_DIRECT_JOINT_ARM:
        comparison = selection.get("dense_direct_joint_comparison")
        observed = _dense_joint_evidence(report, domain, active=True)
        ranks = report.get("segment_memory_by_rank", ())
        depths = _dense_owner_migration_depths(ranks, len(actual) - 1) if observed is not None else None
        pairs = _dense_owner_swap_pairs(ranks, depths) if depths is not None else None
        generation_receipt=_generation_transfers(report, actual, complete, dense=True)
        transfers = _generation_window(generation_receipt, first, last)
        matched = (isinstance(comparison, dict) and generation_receipt is not None
                   and generation_receipt.get("cost_model","route-locality-v2")==comparison.get("generation_cost_model","route-locality-v2") and comparison.get("control") == DENSE_DIRECT_JOINT_CONTROL
                   and comparison.get("scalar_control") == DENSE_DIRECT_OWNER_CONTROL
                   and observed is not None and observed[0] == selection.get("selected_dense_joint_shape")
                   and observed[1].get("dense_joint_adaptation_model") == (
                       comparison.get("policy") or {}).get("dense_joint_adaptation_model")
                   and _generation_parent_overlap(report) is comparison.get("parent_overlap")
                   and depths is not None and pairs is not None and transfers is not None)
        if matched:
            checkpoints = comparison.get("expansion_checkpoints")
            measured_depths, measured_pairs = comparison.get("depths"), comparison.get("pairs")
            measured = comparison.get("measured_transfers")
            matched = (isinstance(checkpoints, list) and len(checkpoints) == 2
                       and all(type(value) is int for value in checkpoints)
                       and isinstance(measured_depths, list) and isinstance(measured_pairs, list)
                       and len(measured_depths) == len(measured_pairs) and isinstance(measured, list))
            if matched:
                start, end = checkpoints
                actual_rows = {tuple(row[:3]): row[3] for row in transfers}
                matched = (first <= start < end <= last
                           and all(isinstance(row, list) and len(row) == 4
                                   and all(type(value) is int for value in row)
                                   and actual_rows.get(tuple(row[:3]), 0) >= row[3] for row in measured)
                           and any(type(d) is int and start <= d < end for d in measured_depths)
                           and all(type(d) is int for d in measured_depths)
                           and [(d, p) for d, p in zip(depths, pairs) if d < end]
                           == [(d, p) for d, p in zip(measured_depths, measured_pairs) if d < end])
        selection["production_adaptation_confirmed"] = matched
        if not matched:
            selection["production_performance_status"] = "UNVERIFIED_JOINT_POLICY"
            return False
        selection["production_dense_joint_policy"] = observed[1]
        selection["production_dense_owner_migration_depths"] = depths
        selection["production_dense_generation_parents"] = sum(row[3] for row in transfers)
    if selected in DENSE_GENERATION_ARMS:
        comparison = selection.get(_dense_generation_comparison_key(selected))
        shape = selection.get("selected_dense_generation_shape")
        domain = shape[0]["domain"] if shape else None
        actual_shape = (_mixed_interval_shape(report, domain, selected) if selected == DENSE_INTERVAL_GENERATION_ARM
                        else _dense_generation_shape(report, domain))
        matched_schedule = (isinstance(comparison, dict) and actual_shape is not None
                            and _generation_parent_overlap(report) is comparison.get("parent_overlap", False))
        transfers = (_confirm_generation_work(comparison, report, actual, complete, first, last, dense=True)
                     if shape is not None and actual_shape == shape and matched_schedule else None)
        selection["production_adaptation_confirmed"] = bool(transfers)
        if not transfers:
            return False
        selection["production_dense_generation_parents"] = sum(row[3] for row in transfers)
    if selected == _HASH_GENERATION_ARM:
        transfers = _confirm_generation_work(
            selection.get("hash_generation_comparison"), report, actual, complete, first, last, dense=False,
        )
        selection["production_adaptation_confirmed"] = bool(transfers)
        if not transfers:
            return False
        selection["production_hash_generation_parents"] = sum(row[3] for row in transfers)
    if selected in _RANK_PREFILTER_CONTROLS:
        prefilter = _rank_prefilter_evidence(report)
        comparison=selection.get("rank_prefilter_comparisons",{}).get(selected)
        if not isinstance(comparison,dict) and selected=="ranked_dense_product_prefilter":
            comparison=selection.get("rank_prefilter_comparison")
        models=_rank_prefilter_models(report)
        expected=(comparison or {}).get("evidence_models") if isinstance(comparison,dict) else None
        # Historical cached receipts represent total-only acquisition.
        confirmed = (prefilter is not None and first <= prefilter[0] < last
                     and models is not None and models==(expected if expected is not None else ["total-v1"]*len(models)))
        if confirmed and selected == CYCLIC_ADJACENT_PREFILTER_ARM:
            confirmed = _observed_cyclic_adjacent_rank(report, selection.get("cyclic_adjacent_rank_domain"), "auto")
        selection["production_adaptation_confirmed"] = confirmed
        if not confirmed:
            return False
    if not hash_storage_confirmed:
        return False
    if selected in _DENSE_PULL_CONTROLS:
        counts = _dense_pull_layers_by_rank(report, selected)
        selection["production_pull_layers_by_rank"] = counts
        if counts is None:
            return False
        ranks = report["segment_memory_by_rank"]
        if selected == _XOR_PULL_ARM and domain is not None:
            witness = selection.get("xor_pull_comparison")
            if (not isinstance(witness, dict) or not witness.get("push_shape") or not witness.get("exchange")
                    or _dense_pull_push_shape(report, domain, action="xor", allow_pull=True) != witness["push_shape"]
                    or _xor_pull_exchange(ranks) != witness["exchange"]
                    or any(rank.get("dense_first_pull_depth") != witness.get("first_source_depth") for rank in ranks)
                    or (pilot_complete and counts != witness.get("committed_layers_by_rank"))):
                selection["production_adaptation_confirmed"] = False
                return False
        mixed_comparison = selection.get("mixed_pull_comparison")
        if selected == _MIXED_PULL_ARM and isinstance(mixed_comparison, dict) and (
            _mixed_push_shape(report, domain, allow_pull=True) != mixed_comparison["push_shape"]
            or _dense_mixed_tail_policy(ranks) != mixed_comparison["policy"]
        ):
            selection["production_adaptation_confirmed"] = False
            return False
        depths = [rank.get("dense_first_pull_depth") for rank in ranks]
        if (any(depth is not None for depth in depths) or "heavy_window_checkpoints" in selection
                or selected == _XOR_PULL_ARM and domain is not None):
            in_window = all(type(depth) is int and depth == depths[0] and first <= depth < last
                            for depth in depths)
            selection["production_adaptation_confirmed"] = in_window
            if not in_window:
                return False
    elif selected in {"ranked_dense_adaptive", DENSE_DIRECT_OWNER_ARM}:
        ranks = report.get("segment_memory_by_rank") or ()
        in_window = False
        if ranks and all(isinstance(rank, dict) for rank in ranks):
            depths = _dense_owner_migration_depths(ranks, len(actual) - 1)
            if depths:
                selection["production_dense_owner_migration_depths"] = depths
                pair_field = ("dense_direct_owner_pairs" if selected == DENSE_DIRECT_OWNER_ARM
                              else "dense_owner_migration_pairs")
                pairs = _dense_owner_swap_pairs(ranks, depths)
                selection[f"production_{pair_field}"] = pairs
                measured = selection.get("selected_dense_owner_migration_depths")
                measured_pairs = selection.get(f"selected_{pair_field}")
                if (first <= depths[0] < last and pairs is not None
                        and isinstance(measured, list) and isinstance(measured_pairs, list)
                        and len(measured) == len(measured_pairs)):
                    in_window = ([(depth, pair) for depth, pair in zip(depths, pairs) if depth < last]
                                 == [(depth, pair) for depth, pair in zip(measured, measured_pairs) if depth < last])
        selection["production_adaptation_confirmed"] = in_window
        if not in_window:
            return False
    confirmed = len(actual) >= len(expected) and (not pilot_complete or complete)
    if (confirmed and pilot_contract == "STATE_ARCHIVE"
            and selection["status"] not in {"SMALL_NATIVE_COMPLETE", "ARCHIVE_QUOTA_PREFIX"}):
        selection["archive_performance_status"] = selection["scope"]
    return confirmed


def prefer_admitted_orbit(preset, selection, orbit, world):
    """Orbit locality is useful for scheduling probes, never for replacing their result."""
    return selection["selected"]


def _orbit_pressure_order(candidates, orbits, domains, inventory):
    """Schedule a capacity comparison, without inferring any admission result."""
    if not inventory or not orbits or not set(orbits) <= set(candidates) or "ranked_dense" not in candidates:
        return None
    free = [row.get("free_bytes") for row in inventory]
    if any(type(n) is not int or n <= 0 for n in free):
        return None
    # Only defer alternative growing histories and layouts of this bitmap.
    # Independent coordinate systems, transports and other direct arms still
    # receive their ordinary screen.
    variants = {"ranked_dense_grouped", "ranked_dense_owner"}
    allowed = {*orbits, *variants, "ranked_dense", *HASH_DEDUP_ARMS, *PACKED_AFFINE_ARMS}
    if candidates[0] not in ("current", "balanced_default") or set(candidates[1:]) - allowed:
        return None
    domain = domains.get("ranked_dense")
    if (type(domain) is not int or domain <= 0
            or any(domains.get(k) != domain for k in variants.intersection(candidates))):
        return None
    from .memory_admission import bitmap_bytes_by_rank

    reserves = [row.get("additional_reserve_bytes", 0) for row in inventory]
    if any(type(n) is not int or n < 0 for n in reserves):
        return None
    budgets = [max(0, n - r) for n, r in zip(free, reserves)]
    planes = [3 * n for n in bitmap_bytes_by_rank(domain, len(free))]
    if all(n <= budget for n, budget in zip(planes, budgets)):
        return None
    return dict(domain=domain, free_bytes_by_rank=free, orbits=list(orbits),
                available_bytes_by_rank=budgets, dense_plane_bytes_by_rank=planes)


def _committed_times(report, sizes):
    values = report.get("layer_committed_seconds") or ()
    if (isinstance(values, (list, tuple)) and len(values) == len(sizes) and len(values) > 1
            and all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in values)
            and all(a <= b for a, b in zip(values, values[1:])) and values[-1] > values[0]):
        return values
    return None


def _hash_bound_probe(key, domains, recipes, storage, controls, domain_floor):
    """A large domain can justify a probe. Only committed layers can exclude HASH."""
    plan = DENSE_COORDINATE_RECIPES.get(key)
    recipe = recipes.get(key) or {}
    domain = domains.get(key)
    return bool(plan and plan.expansion == "push" and not plan.color_control
                and not (plan.control or plan.coordinate_control or plan.execution_control)
                and admission_only_execution_eligible(key) and not controls.get(key)
                and type(domain) is int and domain == domain_floor and domain > storage["optimistic_rows"]
                and recipe.get("generation") == "direct"
                and (recipe.get("coordinate_certificate") or {}).get("domain") == domain)


def _smaller_storage_witness(key, pending, domains, recipes, storage):
    """Try the same capacity proof in strictly fewer resident bytes.

    Keep the rank function, generated actions, owner map and route fixed.
    No speed order is implied. A speed claim still requires its control.
    """
    plan = DENSE_COORDINATE_RECIPES.get(key)
    recipe = recipes.get(key) or {}
    domain = domains.get(key)
    world = len(storage.get("total_bytes_by_rank", ()))
    if (not plan or not world or type(domain) is not int or domain < world
            or recipe.get("generation") != "direct" or plan.expansion != "push"
            or not recipe.get("coordinate_certificate")):
        return None

    def bytes_per_owner(bits):
        # One word stores 32 color rows. Each independent bitmap plane
        # rounds up to 64 rows. Compare both possible owner lengths.
        lengths = sorted({domain // world, (domain + world - 1) // world})
        return tuple(8 * ((n + 31) // 32 if bits == 2 else 3 * ((n + 63) // 64)) for n in lengths)

    before = bytes_per_owner(plan.frontier_bits)
    for alternative in pending:
        other = DENSE_COORDINATE_RECIPES.get(alternative)
        alt = recipes.get(alternative) or {}
        if (not other or not admission_only_execution_eligible(alternative)
                or other.coordinate_control or other.execution_control or other.color_control
                or other.expansion != "push" or other.coordinates != plan.coordinates
                or other.operator != plan.operator or other.owner_layout != plan.owner_layout
                or other.route_geometry != plan.route_geometry or domains.get(alternative) != domain
                or alt.get("frontier_bits") != other.frontier_bits
                or any(alt.get(k) != recipe.get(k) for k in (
                    "generation", "generation_operator", "coordinate_codec", "coordinate_certificate",
                    "logical_owners", "coordinate_request_digest", "route_geometry"))):
            continue
        after = bytes_per_owner(other.frontier_bits)
        if all(a < b for a, b in zip(after, before, strict=True)):
            return dict(refused=key, candidate=alternative, domain=domain,
                        owner_bytes_before=before, owner_bytes_after=after)
    return None


def _hash_storage_proof(storage, sizes):
    # Append-only HASH holds the entire ball. A rolling layout allocates
    # three equal banks, each large enough for the largest committed layer.
    visited, largest = sum(sizes), max(sizes)
    required = min(visited, 3 * largest)
    if required > storage["optimistic_rows"]:
        return dict(storage, candidate="current", visited_rows=visited,
                    largest_layer=largest, required_rows=required)
    return None


def _compare_execution(graph, candidates, preset, deadline, launch, *, first_probe=None, dense_domains=None,
                     fallback=None, pilot_depth=None, excluded=None, admitted_fallback=False, pilot_directory=None,
                     completed_pilots=None, save_all_states=False, dense_recipes=None, pull_cohort=None,
                     allow_small_completion=True, adaptive_layout_screen=False, capture_archive=None, capture_counts=None,
                     direct_enumerated=False, reference_prefix=None, portfolio_domain_floor=None,
                     finalist_seconds=None, product_screen=(), recovery_reference=None,
                     adaptive_cold_screen=False, retry_direct=None, fixed_trial=None, early_arenas=(),
                     pressure_screen=None, retained_screen=None, screen_width=None, ready_counts=None, bounded_counts=None,
                     certified_sizes=None, inherited_bounds=None,
                     capacity_screen=False, reference_storage=None,
                     hash_stop_supported=False, capacity_direct=None, route_batch=None, owner_screen=None, wave_budgets=None,
                     replay_prices=None):
    """Return an ID and evidence, with the first ID as the exact fallback.

    `launch(candidate, target, depth, phase_end)` must isolate the candidate
    and honor its absolute deadline. Any physical peaks must use the same
    hardware and sampling scope across arms. A prefix winner covers only the
    measured layers. A certified work estimate may choose a shallower common
    `pilot_depth` when the default depth would exceed the startup budget.
    """
    candidates = tuple(dict.fromkeys(candidates))
    if not candidates:
        raise ValueError("EXECUTION_CANDIDATES_REQUIRED")
    if preset not in ("balanced", "maxmemory"):
        raise ValueError("EXECUTION_PRESET_INVALID")
    if pilot_depth is not None and (type(pilot_depth) is not int or not 1 <= pilot_depth <= _PILOT_DEPTH):
        raise ValueError("EXECUTION_PILOT_DEPTH_INVALID")
    base = next((candidate for candidate in candidates if admission_only_execution_eligible(candidate)), None)
    if base is None:
        raise ValueError("EXECUTION_DENSE_GENERATION_REQUIRES_REFERENCE")
    fallback = base if fallback is None else fallback
    archive_reductions = _REDUCED_GENERATOR_ARMS.intersection(candidates) if save_all_states else set()
    rotation_archive = save_all_states and DENSE_WEIGHTED_ROTATION_ARM in candidates
    carousel_control = compact_carousel_control(candidates) if COMPACT_CAROUSEL_ARM in candidates else None
    started = monotonic()
    evidence = {"status": "INCONCLUSIVE", "candidates": list(candidates), "attempts": []}
    recipes = {
        key: ((dense_recipes or {}).get(key) or template.evidence())
        for key, template in DENSE_COORDINATE_RECIPES.items() if key in candidates
    }
    hash_recipes = {
        key: recipe for key, recipe in (dense_recipes or {}).items()
        if key in candidates and key in PACKED_AFFINE_ARMS
        and recipe.get("kind") == "packed-affine-hash"
    }
    if hash_recipes:
        evidence["hash_coordinate_recipes"] = hash_recipes
    if recipes:
        evidence["dense_plan_recipes"] = recipes
        evidence["coordinate_rank_domains"] = {
            key: dense_domains[key] for key in recipes if key in (dense_domains or {})
        }
    if preset == "maxmemory":
        evidence["public_balanced_slowdown_status"] = "UNVERIFIED"
    local_domain = (dense_domains or {}).get(LOCAL_DIRECT_RANK_ARM)
    if local_domain is not None:
        evidence["local_direct_rank_domain"] = local_domain
    if excluded is not None:
        evidence["excluded"] = excluded

    def finish(selected=None, decision=None):
        selected = fallback if selected is None else selected
        result = dict(evidence if decision is None else decision, selected=selected, seconds=monotonic() - started)
        if selected in DENSE_GENERATION_ARMS and (
            result["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
            or not isinstance(result.get(_dense_generation_comparison_key(selected)), dict)
        ):
            control = _dense_generation_control(selected, candidates)
            selected = result["selected"] = control if control in candidates else base
        if selected == _HASH_GENERATION_ARM and (
            result["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
            or not isinstance(result.get("hash_generation_comparison"), dict)
        ):
            selected = result["selected"] = _HASH_GENERATION_CONTROL if _HASH_GENERATION_CONTROL in candidates else base
        if selected == DENSE_DIRECT_OWNER_ARM and not isinstance(result.get("dense_direct_owner_comparison"), dict):
            selected = result["selected"] = DENSE_DIRECT_OWNER_CONTROL if DENSE_DIRECT_OWNER_CONTROL in candidates else base
        if selected == DENSE_DIRECT_JOINT_ARM and not isinstance(result.get("dense_direct_joint_comparison"), dict):
            # A dormant migration cannot promote the combined policy. Reuse
            # delegation only when its own matched comparison is already valid.
            delegated = result.get(_dense_generation_comparison_key(DENSE_DIRECT_JOINT_CONTROL))
            selected = result["selected"] = (DENSE_DIRECT_JOINT_CONTROL if isinstance(delegated, dict)
                                             else DENSE_DIRECT_OWNER_CONTROL if DENSE_DIRECT_OWNER_CONTROL in candidates
                                             else base)
        if selected == DENSE_OWNER_ARM and not isinstance(result.get("dense_owner_adaptation_comparison"), dict):
            selected = result["selected"] = fallback if fallback not in _ADAPTATION_REQUIRES_CONTROL else base
        if selected in WIDE_SENDER_FILTER_CONTROLS:
            control = WIDE_SENDER_FILTER_CONTROLS[selected]
            comparison = result.get("wide_sender_filter_comparison")
            if (result["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
                    or not isinstance(comparison, dict) or comparison.get("control") != control):
                selected = result["selected"] = control if control in candidates else fallback
        if selected == COMPACT_CAROUSEL_ARM and (
            result["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
            or not isinstance(result.get("compact_carousel_comparison"), dict)
        ):
            selected = result["selected"] = carousel_control or base
        if selected in LOCAL_PULL_ARMS and not isinstance(result.get("local_pull_comparison"), dict):
            selected = result["selected"] = LOCAL_DIRECT_RANK_ARM if LOCAL_DIRECT_RANK_ARM in candidates else base
        if selected in (_XOR_PULL_ARM, _MIXED_PULL_ARM) and selected in (dense_domains or {}):
            key = "xor_pull_comparison" if selected == _XOR_PULL_ARM else "mixed_pull_comparison"
            if not isinstance(result.get(key), dict):
                control = _dense_pull_control(selected, candidates)
                selected = result["selected"] = control if control in candidates else base
        if selected in DENSE_COORDINATE_PULL_CONTROLS and not _uncompared_coordinate_pull(result, selected):
            comparison = result.get("coordinate_pull_comparisons", {}).get(selected)
            if not isinstance(comparison, dict) or comparison.get("control") != DENSE_COORDINATE_PULL_CONTROLS[selected]:
                control = DENSE_COORDINATE_PULL_CONTROLS[selected]
                selected = result["selected"] = control if control in candidates else base
        if selected in DENSE_LAYOUT_CONTROLS and not _owned_layout_answer(result, selected):
            comparison = result.get("coordinate_layout_comparisons", {}).get(selected)
            control = _layout_control(selected, candidates)
            if not isinstance(comparison, dict) or comparison.get("control") != control:
                selected = result["selected"] = control if control in candidates else base
        if selected in DENSE_COLOR_ARMS:
            result["dense_color_rank_domain"] = (dense_domains or {}).get(selected)
        if result["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN", "COMPLETION_FALLBACK_UNVERIFIED",
                                "SMALL_NATIVE_COMPLETE", "ARCHIVE_QUOTA_PREFIX"}:
            _bind_selected_pilot(result, reports.get(selected, {}))
        return selected, result

    def finish_completed(completed, unmeasured, **comparison):
        evidence.update(status="COMPLETION_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                        unmeasured_baseline=unmeasured, completed_candidate=completed["candidate"],
                        completed_candidate_geometry=completed.get("rank_geometry"),
                        completed_candidate_layer_sizes=completed["layer_sizes"], **comparison)
        return finish(completed["candidate"])

    if admitted_fallback:
        evidence.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    single_export = (candidates == ("current",) and preset == "balanced" and save_all_states
                     and capture_archive is not None and direct_enumerated and not admitted_fallback
                     and reference_prefix is not None and fully_enumerated(graph, reference_prefix))
    if (len(candidates) < 2 and not single_export) or deadline <= started:
        return finish()
    cpu = evidence["cpu_prefix"] = reference_prefix if reference_prefix is not None else startup_prefix(graph, deadline)
    priced = _priced_prefix(graph, cpu, inherited_bounds)
    known = tuple(cpu["layer_sizes"])
    cpu_full = cpu["stop"] == "EXHAUSTED"
    if (direct_enumerated and not single_export and preset == "balanced" and not admitted_fallback
            and base == fallback == "current" and first_probe not in candidates
            and fully_enumerated(graph, cpu)):
        # The bounded startup traversal already exhausted the graph, including
        # the last frontier. Run the admitted reference once on the production
        # workers. An analytic layer formula alone says nothing about edge work.
        evidence.update(status="SMALL_EXACT_GRAPH", speed_status="UNVERIFIED",
                        matched_layer_sizes=list(known), enumerated_reference=True,
                        scope="FULL_BFS", final_round_skipped="STARTUP_EDGE_SET_EXHAUSTED")
        return finish(base)
    # Actual enumeration already paid for every labelled edge. An
    # analytic formula supplies counts, not a bound on traversal time.
    # Fewer than two input layers per phase cannot supply paired
    # spreads. A known complete curve can still end in fewer commits.
    if cpu_full and (fully_enumerated(graph, cpu) or len(known) < _PAIRED_OBSERVATIONS) and not single_export:
        if not admitted_fallback:
            evidence["status"] = "SMALL_EXACT_GRAPH"
        return finish()
    # One extra allowed expansion observes the empty frontier when the CPU
    # proved the exhaustion depth.
    requested_depth = pilot_depth if pilot_depth is not None else _PILOT_DEPTH
    if inherited_bounds and not cpu_full and pilot_depth is None:
        requested_depth = min(requested_depth, _cold_horizon(priced, None)[0])
    depth = evidence["pilot_depth"] = min(len(known), requested_depth) if cpu_full else requested_depth
    order = candidates if first_probe not in candidates else (first_probe, *(c for c in candidates if c != first_probe))
    external_admission = False
    if pull_cohort:
        priority = pull_cohort["candidates"]
        order = tuple(dict.fromkeys((*priority, *order)))
        evidence[pull_cohort.get("evidence_key", "binary_pull_schedule")] = pull_cohort
        if (pull_cohort.get("evidence_key") == "external_launch_schedule"
                and pull_cohort.get("admission_depth") == 1):
            if preset != "balanced" or save_all_states or priority != [base] or base != fallback or depth != 1:
                raise ValueError("INVALID_EXTERNAL_ADMISSION_SCHEDULE")
            external_admission = True
            evidence["screening_deferred_candidates"] = list(order[1:])
            order = (base,)
    dense_domains = dense_domains or {}
    product_domains = {
        candidate: dense_domains[candidate]
        for candidate in ("ranked_dense_product", "ranked_dense_product_prefilter",
                          "ranked_dense_xor_push", _XOR_PULL_ARM,
                          "ranked_dense_mixed_push", "ranked_dense_mixed_pull",
                          DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL, DENSE_WEIGHTED_INTERVAL_ARM,
                          DENSE_WEIGHTED_ROTATION_ARM, *DENSE_COORDINATE_RECIPES,
                          DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL,
                          DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL)
        if candidate in candidates and candidate in dense_domains
    }
    if product_domains:
        evidence["product_rank_domains"] = product_domains
    # Direct Push has an exact rank transition and sends destination-local
    # IDs. Try it once ahead of the ordinary reference
    # only when we can publish the requested output, and no smaller
    # certified representation, pinned probe or reserved cohort competes.
    direct_key = _first_direct_counts(candidates, product_domains, recipes, trace=evidence,
                                      cost_groups=getattr(launch, "cost_groups", None))
    direct_domain = product_domains.get(direct_key)
    # Local archive capture owns the complete directory on the destination
    # filesystem. External probes cannot promise that all rank files survive.
    retain_direct = (capture_archive is not None and base == "current" and direct_enumerated
                     if save_all_states else capture_counts is not None)
    # When both designs nominate the same independent Push, retain the
    # original pair and budget. A complete first answer can end the search.
    remote_direct = bool(pull_cohort and pull_cohort.get("evidence_key") == "external_launch_schedule"
                         and not save_all_states and retained_screen is not None
                         and priority == [base, direct_key])
    direct_first = (
        allow_small_completion and retain_direct
        and preset == "balanced" and base in ("balanced_default", "current") and not admitted_fallback
        and first_probe not in candidates and (not pull_cohort or remote_direct)
        and type(direct_domain) is int and direct_domain > 0
        and (portfolio_domain_floor is None or portfolio_domain_floor >= direct_domain)
        and all(not (type(n) is int and 0 < n < direct_domain)
                for n in (dense_domains.get(key) for key in candidates))
    )
    if direct_first:
        order = [direct_key, *(key for key in order if key != direct_key)]
        evidence["first_direct_probe"] = direct_key
        if remote_direct:
            priority = [direct_key, base]
            evidence["external_launch_schedule"] = dict(pull_cohort, candidates=priority,
                                                        reason="RETAINABLE_DIRECT_AND_REFERENCE")
    if not (direct_first and direct_key == _MIXED_PUSH_ARM and base == "balanced_default"
            and adaptive_layout_screen and not save_all_states and completed_pilots is not None):
        product_screen = ()
    leading = None
    if (adaptive_layout_screen and retain_direct and not save_all_states and preset == "balanced"
            and not admitted_fallback and not pull_cohort and first_probe not in candidates
            and allow_small_completion and base in ("balanced_default", "current")):
        pair = _first_layout_pair(candidates, recipes, product_domains, portfolio_domain_floor,
                                  reference=direct_key if direct_first else None,
                                  cost_groups=getattr(launch, "cost_groups", None))
        storage_first = (pair and capacity_screen and reference_storage and hash_stop_supported
                         and base == fallback == "current" and direct_first
                         and _hash_bound_probe(pair[0], product_domains, recipes, reference_storage,
                                               _comparison_controls(candidates, excluded=excluded),
                                               portfolio_domain_floor))
        if pair and not storage_first and (not direct_first or pair[0] == direct_key):
            leading = pair
            # Reserve the ordinary reference's share. Only move the second
            # trial ahead of it if the canonical run really finishes.
            order = [pair[0], *(k for k in order if k != pair[0])]
            evidence["first_layout_pair"] = list(pair)
    adjacent_domain = dense_domains.get(CYCLIC_ADJACENT_PREFILTER_ARM)
    if adjacent_domain is not None and CYCLIC_ADJACENT_PREFILTER_ARM in candidates:
        evidence["cyclic_adjacent_rank_domain"] = adjacent_domain
    generation_arms = {
        key: adaptive for adaptive in candidates if adaptive in DENSE_GENERATION_ARMS
        for key in (adaptive, _dense_generation_control(adaptive, candidates))
    }
    observed = []
    reports = {}
    # Reachability belongs to this graph and start, never to the
    # representation's allocation. Keep it across changes of layout.
    work_proof = {k: cpu[k] for k in ("certified_reachable_states", "certified_diameter_bound") if k in cpu}
    if cpu_full:
        work_proof.update(certified_reachable_states=sum(known), certified_layer_count=len(known))
    # The second round belongs to the same graph and start. Preserve
    # certified cardinality independently of its physical witness, never
    # a device price, allocation or extrapolated layer curve.
    if inherited_bounds:
        work_proof = _merge_graph_bounds(work_proof, inherited_bounds)
        _check_graph_bounds(known, cpu_full, work_proof)
        evidence["graph_bounds"] = dict(work_proof)
        evidence["reachability_source"] = ("ORBIT_ISOMORPHISM" if "graph_digest" in inherited_bounds else "SCREENING")
    affine_proof_pending = bool(recipes or hash_recipes) and "certified_reachable_states" not in work_proof
    stamps = {}
    runnable = set()
    baseline_refusal = None
    reusable = {
        candidate: report for candidate, report in (completed_pilots or {}).items()
        if len(report["layer_sizes"]) <= depth
    }
    # Keep balanced's scheduled probe. Move the ordinary maxmemory Push
    # first only if this runtime can stop at the first sufficient commit.
    storage_probe = None
    if (capacity_screen and reference_storage and base == fallback == "current"
            and not (pressure_screen or product_screen or pull_cohort or cpu_full or leading)
            and retain_direct and not save_all_states and not admitted_fallback
            and (preset == "balanced" and direct_first or preset == "maxmemory" and hash_stop_supported)):
        proposed = order[0] if preset == "balanced" else capacity_direct
        if proposed in order and _hash_bound_probe(
                proposed, product_domains, recipes, reference_storage,
                _comparison_controls(candidates, excluded=excluded), portfolio_domain_floor):
            storage_probe = proposed
            order = [proposed, *(key for key in order if key != proposed)]
            evidence["hash_storage_probe"] = proposed
    cut_opening = None
    if storage_probe and preset == "balanced":
        order = list(order)
        if (ready_counts is not None and adaptive_cold_screen and hash_stop_supported
                and getattr(launch, "soft_capacity_checkpoint", False) is True
                and not completed_pilots and not fixed_trial and route_batch is None
                and not wave_budgets and not owner_screen):
            cut_opening = _cold_cut_opening(
                storage_probe, order, recipes, product_domains,
                _comparison_controls(candidates, excluded=excluded),
                work_proof.get("certified_reachable_states"), getattr(launch, "cost_groups", None))
            if cut_opening:
                # Only a validated, privately held complete result may
                # bypass the matched controls. Keep both on the live tail.
                key = cut_opening["candidate"]
                order = [key, *(k for k in order if k != key)]
                evidence["cold_cut_opening"] = cut_opening
                evidence.pop("first_direct_probe", None)
                direct_first = False
    if pressure_screen:
        # Compare one admitted orbit with the reference and the bitmap
        # before spending a launch on another width of the same arena.
        first_orbit = (pressure_screen.get("proposal") or {}).get("candidate")
        if first_orbit not in order or first_orbit not in pressure_screen["orbits"]:
            first_orbit = next(k for k in order if k in pressure_screen["orbits"])
        priority = [k for k in order if k in (base, first_orbit)]
        order = list(dict.fromkeys((*priority, "ranked_dense", *order)))
        evidence["orbit_pressure_screen"] = pressure_screen
    remote_schedule = bool(pull_cohort and not external_admission
                           and pull_cohort.get("evidence_key") == "external_launch_schedule")
    if screen_width or early_arenas or remote_schedule:
        screen_controls = _comparison_controls(candidates, excluded=excluded)
    if screen_width:
        evidence["screen_plan"] = dict(first_comparison=screen_width, pilot_depth=depth,
                                       depth_basis="CALLER_OR_AVAILABLE_EXPANSIONS")
    # Reuse a committed prefix for distinct, dependent direct trials.
    # A separate incumbent survives failure of any subsequent launch.
    resident_control = resident_best = None
    resident_rows = {}
    layout_pool = ()

    def schedule_layout():
        nonlocal resident_control
        from .resident_route import next_layout

        # A failed comparison is neither a new control nor evidence
        # against unrelated transforms. Never pay for the same trial twice.
        tried = {row["candidate"] for row in evidence["attempts"]}
        pending = (key for key in layout_pool if key not in tried)
        choice = next_layout(evidence, pending, resident_rows, resident_best, stamps,
                             deadline - monotonic(), replay=route_batch is not None)
        if choice is None:
            return False
        partner, resident_control = choice
        order[index + 1:] = [partner]
        return True

    # Only standalone optional proposals can be deferred. Never strand
    # another candidate's control, a selected group or a capacity recovery.
    basis_leaves = {}
    owner_leaves = {}
    followups = {}
    # The opener has already been ordered. A cold screen must still price
    # optional controls, changes of depth and the remaining launch budget.
    # Pinned comparisons never enable adaptive_cold_screen.
    if adaptive_cold_screen:
        first_probe = None
    if (preset == "balanced" and not save_all_states and not admitted_fallback and not first_probe
            and not pressure_screen and not product_screen and not route_batch and not fixed_trial):
        dependencies = _comparison_controls(candidates, excluded=excluded)
        required = {k for group in dependencies.values() for k in group}
        if pull_cohort:
            required.update(pull_cohort["candidates"])
        required.update((base, fallback))
        if leading:
            required.update(leading)
        for k in candidates:
            if k in required:
                continue
            control = _owner_control(k)
            if control and control in candidates and screen_width:
                owner_leaves[k] = control
            elif k in DENSE_LAYOUT_CONTROLS:
                basis_leaves[k] = _layout_control(k, candidates)
        if owner_screen and not pull_cohort and not leading and not screen_width:
            required.add(order[0])
            eligible = {k: parent for k in order if (parent := _owner_control(k)) in order}
            order, followups = _owner_followups(order, eligible, required, dependencies, owner_screen,
                                                dense_domains or {}, deadline - monotonic())
            if followups:
                evidence["owner_followups"] = followups
                owner_leaves.update({k: entry["control"] for k, entry in followups.items()})
        if basis_leaves and (screen_width or pull_cohort and
                             pull_cohort.get("evidence_key") == "external_launch_schedule"):
            from .resident_route import order_interval_leaves
            order = order_interval_leaves(order, basis_leaves, recipes, dependencies, evidence)
    if (remote_direct and direct_first and remote_schedule and not cpu_full
            and not fixed_trial and not completed_pilots and not first_probe and not wave_budgets
            and not route_batch and not pressure_screen and not product_screen
            and getattr(launch, "rank_nodes", None) and list(order[:len(priority)]) == priority):
        # Preserve the entire funded opening. Order the optional dependency
        # chain only. Measured offers and the live slot budget still apply.
        tail = order[len(priority):]
        remote_cut = _cold_cut_opening(
            direct_key, tail, recipes, product_domains, screen_controls,
            work_proof.get("certified_reachable_states"), getattr(launch, "cost_groups", None),
            rank_nodes=launch.rank_nodes)
        if remote_cut and remote_cut["control"] in tail:
            chain = (remote_cut["control"], remote_cut["candidate"])
            order = [*priority, *chain, *(k for k in tail if k not in chain)]
            evidence["external_cut_comparison"] = remote_cut
    factors_by_arm = {}
    rotations = dict(getattr(launch, "rotation_choices", {}))
    if rotations:
        rotations.update(getattr(launch, "live_rotations", {}))
    if ((screen_width or remote_schedule) and (recipes or rotations) and preset == "balanced" and not save_all_states
            and not admitted_fallback and not first_probe and not pressure_screen
            and not product_screen and not route_batch and not fixed_trial and (not pull_cohort or remote_schedule)):
        from .experiment_design import experiment_values, factors
        factors_by_arm = {k: factors(dict(r, color_control=DENSE_COORDINATE_RECIPES[k].color_control))
                          for k, r in recipes.items()}
        from .experiment_design import rotation_factors, rotation_geometry
        priced_domains = dict(dense_domains)
        for k, request in rotations.items():
            if k in candidates and (features := rotation_factors(request)):
                factors_by_arm[k] = features
                priced_domains[k] = request["rank_domain"]
        order = list(order)
    if getattr(launch, "placement_sources", None):
        order = list(order)
    exchange_started = None
    opening_pair = None
    with TemporaryDirectory(prefix="mgbfs-execution-pilots-", dir=pilot_directory) as directory:
        for index, candidate in enumerate(order):
            if opening_pair and index == len(opening_pair):
                # A refused or censored placement never replaces the
                # reference. The public fallback is unchanged in either case.
                anchor, peer = opening_pair
                if (peer in reports and _matched_opening(anchor, opening_pair, screen_controls, reports)
                        and (reports[peer].get("fixed_domain") or {}).get("domain")
                        == reports[anchor]["fixed_domain"]["domain"]):
                    evidence["placement_reference"] = dict(previous=base, anchor=anchor, peer=peer)
                    base = anchor
            buy = None
            forecast = None
            probing_storage = candidate == storage_probe and (
                not index or "capacity_replans" in evidence or cut_opening is not None and index == 1)
            if route_batch is not None and (not storage_probe or (index and resident_control is None)):
                # This replay owns only the measured prefix and its dependent control.
                # A refusal never opens a second general screening round.
                return finish()
            now = monotonic()
            offer = None
            # A remote opening reserves its controls, not the ordering of
            # the optional tail. An intervention needs three measured
            # corners of a matched rectangle before pricing the fourth.
            remote_tail = (remote_schedule and factors_by_arm and len(reports) >= 3
                           and set(priority) <= set(order[:index]))
            if (screen_width or remote_tail) and not pressure_screen and resident_control is None:
                # The catalogue bound protects startup before measurements.
                # A larger unrelated control group cannot force another call
                # once the actual prefix contains a matched experiment.
                if (adaptive_cold_screen and not pull_cohort and index < screen_width and not leading
                        and not fixed_trial and not completed_pilots
                        and _matched_opening(base, order[:index], screen_controls, reports)):
                    evidence["screen_plan"].update(catalogue_width=screen_width, first_comparison=index)
                    screen_width = index
                if remote_tail:
                    # No separate local final round on this path. Price
                    # against live time, keeping the ordinary cold schedule
                    # for arms that lack a matched intervention.
                    offer, stop = deadline - now, None
                else:
                    offer, stop = _screen_offer(order, index, evidence["attempts"], screen_controls,
                                                screen_width, deadline - now, set(completed_pilots or ()), preset,
                                                domains=dense_domains if adaptive_cold_screen else None, stamps=stamps,
                                                cost_groups=getattr(launch, "cost_groups", None), base=base)
                if (factors_by_arm and (remote_tail or index >= screen_width) and len(reports) >= 3
                        and not completed_pilots and not any(r.get("capacity_stop") for r in evidence["attempts"])):
                    # Re-evaluate the optional queue after each new observation.
                    # Never split a pending control group or replace the reference.
                    protected = required.union((base, fallback))
                    if candidate not in protected and not (set(order[index:]) & {
                            k for arm in order[:index] for k in screen_controls.get(arm, ())}):
                        available = deadline-now
                        if stop is not None and stop.get("reason") == "RESERVE_MEASURED_FINAL_ROUND":
                            if "available_seconds" in stop:
                                offer = stop["available_seconds"]
                            elif stop["slots"] > stop["reserve"]:
                                offer = available / stop["slots"]
                        # Purchase windows and posterior gains must see the
                        # same replay obligation as actual optional launches.
                        if (offer > 0 and adaptive_cold_screen and not fixed_trial and not pull_cohort
                                and getattr(launch, "placement_sources", None)):
                            reserve = _placement_window(base, candidate, order[:index], screen_controls,
                                                        reports, deadline - monotonic())
                            if reserve is not None:
                                offer = min(offer, reserve["available_seconds"])
                                if offer <= 0:
                                    stop = dict(reason="RESERVE_MATCHED_REPLAY", **reserve)
                        if offer > 0:
                            values = experiment_values(order[index:], screen_controls, factors_by_arm,
                                                       reports, stamps, priced_domains, offer, protected=protected,
                                                       cost_groups=getattr(launch, "cost_groups", None))
                            if values:
                                worthwhile = [k for k, value in values.items() if value["probe"]]
                                decision = dict(after=len(reports), offers=values)
                                evidence.setdefault("probe_decisions", []).append(decision)
                                if worthwhile:
                                    candidate = max(worthwhile, key=lambda k: values[k]["net_range_seconds"][0])
                                    order.insert(index, order.pop(order.index(candidate, index)))
                                    forecast = values[candidate]
                                    offer = forecast["budget_seconds"]
                                    decision["next"] = candidate
                                    stop = None
                                elif candidate in values and stop is None:
                                    # Other transformations lack a usable contrast.
                                    # Preserve their original control-complete order.
                                    unknown = [k for k in order[index:] if k not in values]
                                    if unknown:
                                        order[index:] = [*unknown, *values]
                                        candidate = order[index]
                                        decision["next"] = candidate
                                    else:
                                        stop = dict(reason="NO_ROBUST_INTERVENTION_VALUE")
                                if stop is not None and not worthwhile:
                                    evidence["priced_optional_deferrals"] = list(values)
                            # Include model evaluation time in the same deadline.
                            now = monotonic()
                            offer = min(offer, max(0., deadline-now))
                if remote_tail and forecast is None:
                    offer = None
                contrast_offer = None
                # A standalone resident opener already supplies the control
                # for a measured exchange intervention. An unrelated cold
                # launcher is not a prerequisite for that comparison.
                opener = order[0]
                opening_merge = (index == 1 and stop is None and not leading
                                 and base != opener
                                 and not screen_controls.get(opener)
                                 and admission_only_execution_eligible(opener)
                                 and (reports.get(opener, {}).get("sent_bytes") or 0) > 0
                                 and reports[opener].get("fixed_domain"))
                if (adaptive_cold_screen and not completed_pilots and not fixed_trial
                        and not product_screen and not pull_cohort and not cpu_full
                        and getattr(launch, "placement_sources", None)
                        and (opening_merge or (stop and stop["reason"] == "RESERVE_MEASURED_FINAL_ROUND"
                             and _matched_opening(base, order[:index], screen_controls, reports)))):
                    # All optional merges compete for the same single
                    # production replay. A timeout consumes real wall and
                    # cannot renew the original acquisition allowance.
                    if exchange_started is None:
                        exchange_started = monotonic()
                    contrast_offer = _exchange_contrast(
                        order[index:], launch.placement_sources, launch.cost_groups, evidence["attempts"],
                        reports, stamps, screen_controls, portfolio_domain_floor, deadline - monotonic(),
                        programs=getattr(launch, "placement_programs", None),
                        peer_snapshot=getattr(launch, "placement_peers", None),
                        prices=evidence.setdefault("placement_prices", []),
                        trial_limit=offer if opening_merge else None,
                        matched=reports[opener if opening_merge else base]["layer_sizes"])
                    if contrast_offer:
                        now = monotonic()
                        if not _charge_merge_search(contrast_offer, now - exchange_started):
                            stop = dict(reason="MERGE_SEARCH_BUDGET_SPENT", **contrast_offer)
                            contrast_offer = None
                    if contrast_offer:
                        candidate = contrast_offer["candidate"]
                        order.insert(index, order.pop(order.index(candidate, index)))
                        limit = contrast_offer["budget_seconds"]
                        offer = min(offer, limit) if opening_merge and offer is not None else limit
                        if opening_merge:
                            opening_pair = (opener, candidate)
                        evidence.setdefault("exchange_contrasts", []).append(contrast_offer)
                        stop = None
                # Check the actual next arm after all forecast-driven reordering.
                # Unknown cold cost does not make the measured fallback free.
                if (stop is None and adaptive_cold_screen and not completed_pilots
                        and getattr(launch, "placement_sources", None)
                        and not pull_cohort and index >= screen_width and not fixed_trial):
                    window = _placement_window(base, candidate, order[:index], screen_controls,
                                               reports, deadline - monotonic(), stamps=stamps,
                                               domain=portfolio_domain_floor,
                                               cost_groups=getattr(launch, "cost_groups", None),
                                               search_elapsed=0. if exchange_started is None else now - exchange_started)
                    if window is not None:
                        if window.get("target_rate") == "UNOBSERVED" and exchange_started is None:
                            exchange_started = now
                        evidence.setdefault("placement_windows", []).append(dict(candidate=candidate, **window))
                        offer = (window["available_seconds"] if offer is None else
                                 min(offer, window["available_seconds"]))
                        if offer <= 0:
                            exhausted = window.get("budget_seconds") == 0
                            stop = dict(reason="PLACEMENT_SEARCH_BUDGET_SPENT" if exhausted
                                        else "RESERVE_MATCHED_REPLAY", **window)
                if (stop is None and forecast is None and not contrast_offer and adaptive_cold_screen
                        and ready_counts is not None and depth < _PILOT_DEPTH and not cpu_full
                        and not first_probe and not fixed_trial and not product_screen and not pull_cohort
                        and index >= screen_width and not completed_pilots and base in reports
                        and not any(r.get("capacity_stop") or r.get("scope") == "FULL_BFS"
                                    for r in evidence["attempts"])):
                    # A positive measured intervention has priority. Without
                    # one, price the *depth* of the next experiment, leaving
                    # the exact same candidate and all its controls available.
                    used = set(order[:index])
                    outstanding = {k for a in used for k in _comparison_group(a, screen_controls)
                                   if k not in used and k in candidates}
                    group = _comparison_group(candidate, screen_controls)
                    # Dependency order need not be dispatch order. The
                    # censoring cap belongs to the actual next launch.
                    fresh = [candidate, *(k for k in group if k != candidate and k not in used)]
                    anchors = [k for k in reports if set(_comparison_group(k, screen_controls)) <= reports.keys()
                               and not reports[k].get("comparison_excluded")]
                    if (not outstanding and fresh and base in anchors and len(anchors) >= 2
                            and set(fresh) <= set(order[index:]) and admission_only_execution_eligible(fresh[0])):
                        from .experiment_design import depth_purchase

                        now = monotonic()
                        buy = depth_purchase(reports, stamps, anchors, fresh, deadline-now,
                                             domain=portfolio_domain_floor, probe_cap=offer,
                                             previous=evidence["attempts"],
                                             launch_paths=(getattr(launch, "cost_groups", None)
                                                           or getattr(launch, "launch_paths", None)))
                        now = monotonic()
                        offer = min(offer if offer is not None else deadline-now, max(0., deadline-now))
                        if buy is not None:
                            if buy["decision"] == "KEEP_SCREEN":
                                offer = min(offer, buy["acquisition"]["cap_seconds"])
                            evidence["deepen_decision"] = buy
                            if buy["decision"] == "PRODUCTIVE_PROBE":
                                stop = dict(reason="BUY_DEEPER_OBSERVATION", group=list(group),
                                            next=fresh[0], after=index)
                if stop is not None:
                    evidence.setdefault("screen_plan", {})["stop"] = stop
                    evidence["screening_stop"] = stop["reason"]
                    evidence["screening_deferred_candidates"] = list(order[index:])
                    break
            if (pressure_screen and preset == "maxmemory" and candidate == "ranked_dense"
                    and any((reports.get(k, {}).get("fixed_domain") or {}).get("bits") == 2
                            for k in pressure_screen["orbits"])
                    and any(k in pressure_screen["orbits"] for k in order[index + 1:])):
                evidence["bitmap_before_wide_arena"] = True
            # A committed reference prefix by itself cannot be compared
            # against a direct launch that never returned a layer. Keep
            # the prefix as evidence and give finalists longer trials.
            if (adaptive_cold_screen and index == 2 and index < len(order)
                    and direct_first and order[1] == base and not product_screen
                    and len(evidence["attempts"]) == 2
                    and evidence["attempts"][0].get("reason") == "PILOT_DEADLINE"
                    and all(a.get("reason") in _PILOT_TIMEOUTS for a in evidence["attempts"])
                    and _cold_pilot_slots(deadline - now, evidence["attempts"]) < len(order)):
                evidence["screening_stop"] = "NO_COMPARABLE_DIRECT_PREFIX"
                evidence["screening_deferred_candidates"] = list(order[index:])
                break
            if (pull_cohort and pull_cohort.get("evidence_key") == "mixed_pull_schedule"
                    and index == len(priority) and list(order[:index]) == priority):
                # Once the complete direct family has actually run, stop
                # spending startup time on unrelated cold variants. This
                # only ends exploration. Normal comparison still picks the plan.
                group = [reports.get(k, {}) for k in priority if k != base]
                pull = reports.get(_MIXED_PULL_ARM, {})
                if (group and pull.get("dense_pull_layers_by_rank")
                        and all(r.get("scope") == "FULL_BFS" and not r.get("comparison_excluded")
                                and r.get("native_seconds") for r in group)
                        and _matched_mixed_pull_shape(pull, reports.get(_MIXED_PUSH_ARM, {}))
                        and _matched_rank_geometry(pull, reports[_MIXED_PUSH_ARM])):
                    evidence["screening_deferred_candidates"] = list(order[index:])
                    evidence["screening_stop"] = "COMPLETE_MIXED_FAMILY"
                    break
            held_contract = None
            held_quota = None
            attempt = {"candidate": candidate}
            evidence["attempts"].append(attempt)
            previous = reusable.get(candidate)
            live_domain = None
            next_calls = (_next_cold_comparison(order, index, reusable, screen_controls)
                          if candidate in early_arenas else ())
            recovery_depth = None
            if previous is not None:
                report = previous
                attempt["reused_full_pilot"] = True
            else:
                remaining = [key for key in order[index:] if key not in reusable]
                if pull_cohort:
                    # Every member, including the ordinary fallback, gets a
                    # full share. Return unused time to the remaining plans.
                    if candidate in priority:
                        remaining = [key for key in remaining if key in priority]
                    elif forecast is None:
                        slots = _cold_pilot_slots(deadline - now, evidence["attempts"])
                        if not slots:
                            attempt["reason"] = "STARTUP_BUDGET"
                            evidence["screening_deferred_candidates"] = remaining
                            break
                        remaining = remaining[:slots]
                # Give unpriced launches equal opportunity. Recompute from
                # actual wall time after each return, including failed calls.
                phase_end = now + _replay_window(candidate, remaining, replay_prices, deadline - now)
                if replay_prices:
                    attempt["budget_seconds"] = max(0., phase_end - now)
                if wave_budgets and candidate in wave_budgets:
                    phase_end = min(deadline, now + wave_budgets[candidate])
                    attempt["budget_seconds"] = max(0., phase_end - now)
                if offer is not None:
                    phase_end = min(deadline, now + offer)
                    attempt["budget_seconds"] = max(0., phase_end - now)
                trial_depth = depth
                if not index and cut_opening:
                    trial_depth = _PILOT_DEPTH
                    attempt.update(capacity_depth=trial_depth, capacity_checkpoint="FULL_STENCIL_CUT_OPENING")
                # Once the reference hit a real allocation/series stop, a
                # timing race against it cannot establish a slowdown bound.
                # Ask a standalone direct arena to cross that boundary once.
                # This is a request, not evidence that the arena was installed.
                follows_hash = (index == 1 and base == order[0] or
                                index == 2 and candidate == storage_probe and order[1] == base
                                and "shorter_storage_retry_depth" in evidence)
                if (capacity_screen and preset == "maxmemory" and follows_hash and not cpu_full
                        and not pressure_screen and candidate in recipes
                        and candidate not in _ADAPTATION_REQUIRES_CONTROL
                        and candidate not in DENSE_COLOR_ARMS and candidate not in _RANK_PREFILTER_CONTROLS
                        and recipes[candidate].get("generation") == "direct"
                        and recipes[candidate].get("coordinate_certificate")
                        and recipes[candidate].get("expansion_policy", "push") == "push"):
                    failed = evidence["attempts"][index - 1]
                    if (pilot_capacity_stop(failed) in _HASH_CAPACITY_STOPS.values()
                            and failed.get("capacity_prefix_layer_sizes") and failed["last_depth"] < depth):
                        recovery_depth = trial_depth = failed["last_depth"] + 1
                        attempt["recovery_probe_depth"] = trial_depth
                if fixed_trial and candidate == fixed_trial["selected"]:
                    # This backend has a bounded native layer array and can
                    # report exhaustion independently of transport sampling.
                    from ._topspin import _LAYER_CAPACITY

                    trial_depth = _LAYER_CAPACITY - 1
                    # Split only when the remaining portfolio and a full
                    # fixed-domain run are both eligible to close this call.
                    phase_end = max(phase_end, now + (deadline - now) / (1 + int(len(remaining) > 1)))
                    attempt.update(capacity_depth=trial_depth, budget_seconds=phase_end - now)
                # A capacity-stopped reference consumed only part of the graph.
                # Price a replay of its prefix at the observed wall time,
                # then split the residual budget across the remaining arms.
                if (index == 1 and not pull_cohort and preset == "maxmemory"
                        and allow_small_completion and base == order[0] == "balanced_default"
                        and (capture_archive if save_all_states else capture_counts) is not None
                        and (candidate in _RECOVERY_HASH_ARMS or candidate in PACKED_AFFINE_ARMS)):
                    first = evidence["attempts"][0]
                    cost = _seconds(first.get("wall_seconds"))
                    if (cost and first.get("external_trial") == 0 and pilot_capacity_stop(first)
                            and not first.get("reused_full_pilot")):
                        available = deadline - now
                        limit = cost + (available - cost) / len(remaining) if cost < available else 0.
                        if now + limit > phase_end:
                            attempt["capacity_reference_wall_seconds"] = cost
                            phase_end = now + limit
                            attempt["budget_seconds"] = limit
                if finalist_seconds is not None:
                    phase_end = min(phase_end, now + finalist_seconds)
                if pull_cohort or finalist_seconds is not None:
                    attempt["budget_seconds"] = max(0.0, phase_end - now)
                if phase_end <= now:
                    attempt["reason"] = "STARTUP_BUDGET"
                    if not reusable:
                        break
                    continue
                if forecast is None and candidate in owner_leaves and resident_control is None and recovery_depth is None:
                    price = _owner_replay_value(
                        candidate, owner_leaves[candidate], reports, stamps, dense_domains, phase_end - now,
                        witness=followups.get(candidate, {}).get("witness"))
                    if price:
                        evidence.setdefault("owner_replay_values", {})[candidate] = price
                        if not price["probe"]:
                            attempt.update(reason="OPTIONAL_OWNER_REPLAY_DEFERRED", wall_seconds=0.,
                                           comparison_excluded=price["reason"])
                            continue
                if forecast is None and candidate in basis_leaves and resident_control is None:
                    proposal = (recipes.get(candidate) or {}).get("coordinate_proposal") or {}
                    price = _basis_replay_value(candidate, basis_leaves[candidate], proposal, reports, stamps,
                                                dense_domains, phase_end - now, recipes=recipes)
                    if price:
                        evidence.setdefault("basis_replay_values", {})[candidate] = price
                        if not price["probe"]:
                            attempt.update(reason="OPTIONAL_BASIS_REPLAY_DEFERRED", wall_seconds=0.,
                                           comparison_excluded=price["reason"])
                            continue
                launch_options = {}
                if (probing_storage and hash_stop_supported
                        or resident_control is not None):
                    # Only an automatic screen can set storage_probe. Ask
                    # for the first proof within the native checkpoint ABI,
                    # independently of the ordinary timing screen depth.
                    trial_depth = _PILOT_DEPTH
                    attempt["capacity_depth"] = trial_depth
                    ceiling = reference_storage["optimistic_rows"]
                    # An isolated worker loses its committed frontier on
                    # return. A proof against HASH alone cannot justify
                    # buying that replay. On a cold, publishable full-domain
                    # run keep the existing depth and wall envelope. Recheck
                    # HASH from the returned layers at either boundary.
                    productive = (
                        probing_storage and not index and preset == "balanced"
                        and ready_counts is not None and adaptive_cold_screen
                        and not completed_pilots and not fixed_trial and not opening_pair
                        and route_batch is None and resident_control is None
                        and not forecast and not reports and not stamps
                        and work_proof.get("certified_reachable_states") == direct_domain
                        and getattr(launch, "soft_capacity_checkpoint", False) is True
                    )
                    if productive:
                        launch_options["isolated_capacity_ceiling"] = ceiling
                        attempt["capacity_checkpoint"] = "KEEP_LIVE_UNTIL_EXISTING_BOUNDARY"
                    else:
                        launch_options["hash_row_ceiling"] = ceiling
                        attempt["profile_hash_row_ceiling"] = ceiling
                    if route_batch is not None:
                        launch_options["route_batch"] = route_batch
                        attempt["requested_route_batch"] = route_batch
                # Once an arena
                # is admitted, both modes can finish the same live traversal
                # instead of discarding it to measure unrelated storage.
                if (candidate in early_arenas and preset in ("balanced", "maxmemory") and not pressure_screen
                        and not save_all_states and capture_counts is not None and not cpu_full
                        and not any(done for _, done in observed)):
                    live_domain = getattr(launch, "live_domains", {}).get(candidate)
                    rotation = rotations.get(candidate) or getattr(launch, "live_rotations", {}).get(candidate) or {}
                    # Checkpoint capability belongs to the current worker.
                    matched_domain = (live_domain and ready_counts is not None and adaptive_cold_screen
                                      and (getattr(launch, "launch_paths", None) or {}).get(candidate) == "library")
                    if (ready_counts is not None and adaptive_cold_screen
                            and trial_depth == depth and not launch_options
                            and (matched_domain or (rotation.get("rotation_full_domain") is True
                            and rotation.get("mode") == "dense" and rotation.get("rotation_moves")
                            and rotation.get("orbit_kind", "rotation") == "rotation"))
                            and (getattr(launch, "launch_paths", None) or {}).get(candidate) == "library"):
                        # Ask at the original screen boundary, never by charging
                        # another launcher's price or treating spare time as gain.
                        launch_options["live_budget"] = dict(
                            start=now, observe=phase_end, screening_cost=0.,
                            domain=live_domain or rotation["rank_domain"], commit_layers=depth+1)
                        checkpoint = dict(candidate=candidate, commit_layers=depth+1, hard_seconds=phase_end-now)
                        evidence.setdefault("live_screen", checkpoint)
                        evidence.setdefault("placement_checkpoints", []).append(checkpoint)
                    elif live_domain and not matched_domain:
                        from ._topspin import _LAYER_CAPACITY

                        # Reserve a share for this observation, another
                        # for continuation and one per pending comparison call.
                        # The worker prices continuation after reserving its
                        # process return time inside the same hard deadline.
                        trial_depth = _LAYER_CAPACITY - 1
                        share = (deadline - now) / (len(next_calls) + 2)
                        observe = min(phase_end, now + share) if offer is not None else now + share
                        phase_end = min(deadline, observe + share)
                        if finalist_seconds is not None:
                            phase_end = min(phase_end, now + finalist_seconds)
                        observe = min(observe, phase_end)
                        launch_options["live_budget"] = dict(start=now, observe=observe,
                                                            screening_cost=0., domain=live_domain)
                        evidence["live_screen"] = dict(candidate=candidate, observation_seconds=observe - now,
                                                       hard_seconds=phase_end - now)
                if "live_budget" in launch_options:
                    if "certified_layer_count" in work_proof:
                        launch_options["live_budget"]["diameter_bound"] = work_proof["certified_layer_count"] - 1
                    elif "certified_diameter_bound" in work_proof:
                        launch_options["live_budget"]["diameter_bound"] = work_proof["certified_diameter_bound"]
                # Keep the forecast made before dispatch, even if a later
                # decision overwrites the screen summary. Only an unchanged
                # observation protocol can supply a censoring likelihood.
                if (buy and buy["decision"] == "KEEP_SCREEN" and not launch_options
                        and trial_depth == depth and candidate == buy["acquisition"]["candidate"]
                        and offer == buy["acquisition"]["cap_seconds"] and phase_end == now + offer):
                    attempt["depth_prediction"] = dict(buy["acquisition"])
                try:
                    with profile_budget(phase_end), TemporaryDirectory(dir=directory, prefix=f"arm-{index}-") as arm:
                        report = launch(candidate, Path(arm) / "result", trial_depth, phase_end, **launch_options)
                        if "isolated_capacity_ceiling" in launch_options and report.get("pilot_launch_mode") == "resident":
                            attempt.pop("capacity_checkpoint")
                            attempt["profile_hash_row_ceiling"] = launch_options["isolated_capacity_ceiling"]
                        # This is the last point before the private pilot directory is
                        # removed. Retain a complete result or an archive at
                        # the proven aggregate limit. Normal checks still follow.
                        capture = capture_archive if save_all_states else capture_counts
                        contract = "STATE_ARCHIVE" if save_all_states else "LAYER_COUNTS"
                        if (capture is not None and allow_small_completion
                                and index == 0 and (candidate == base or direct_first)
                                and report.get("status") == "COMPLETE" and report.get("reason") in _FULL_REASONS
                                and (single_export or _completion_reason(
                                    preset, candidate, report["layer_sizes"],
                                    _seconds(report.get("bfs_seconds")), monotonic() - now, contract,
                                    report.get("external_trial"), evidence=report))
                                and (not direct_first or (
                                    (base == "current") == ("external_trial" not in report) and
                                    _rank_geometry(report) and _admitted_batches(report)
                                    and _admitted_queue_capacities(report) and not _partial_admission(report)
                                    and sum(report["layer_sizes"]) <= direct_domain
                                    and (_mixed_push_shape(report, direct_domain) if candidate == _MIXED_PUSH_ARM
                                         else _coordinate_recipe_evidence(report, direct_domain, recipes[candidate]))))
                                and capture(graph, candidate, Path(arm) / "result", report)):
                            held_contract = contract
                        elif (save_all_states and capture is not None and allow_small_completion
                              and index == 0 and candidate == base and candidate in ("current", "balanced_default")
                              and report.get("reason") == "STATE_ARCHIVE_DISK_BUDGET"
                              and report.get("graph_digest") == graph.digest()
                              and _rank_geometry(report) and _covers_declared_ranks(report, len(report["rank_plans"]))):
                            proof = _archive_quota_prefix(report)
                            if (proof is not None and proof["state_width"] == graph.state_elements
                                    and capture(graph, candidate, Path(arm) / "result", report)):
                                held_quota = proof
                        elif (index and (allow_small_completion or recovery_reference is not None)
                              and preset == "maxmemory"
                              and capture is not None and report.get("status") == "COMPLETE"
                              and ((base == "current" and "external_trial" not in report)
                                   or (base == "balanced_default"
                                       and type(report.get("external_trial")) is int and report["external_trial"] > 0
                                       and report.get("backend") == "EXPERIMENTAL_SEGMENTED24"
                                       and _rank_geometry(report) and _admitted_batches(report)
                                       and _admitted_queue_capacities(report) and not _partial_admission(report)))
                              and report.get("reason") in _FULL_REASONS
                              and _recovery_matches(([recovery_reference] if recovery_reference is not None else [])
                                                    + evidence["attempts"], candidate, report["layer_sizes"],
                                                    external="external_trial" in report)
                              and (candidate not in PACKED_AFFINE_ARMS or packed_affine_execution_evidence(
                                  report, hash_recipes.get(candidate, {}).get("coordinate_certificate"),
                                  archive=save_all_states,reduced=hash_recipes.get(candidate,{}).get("reduced",False),sparse_rows=hash_recipes.get(candidate,{}).get("sparse_rows",False)) is not None)
                              and (candidate not in HASH_DEDUP_ARMS
                                   or (strategy := _hash_dedup_strategy(report)) is not None)
                              and (candidate not in HASH_REDUCED_GENERATOR_ARMS or (
                                  (counts := _reduced_generator_counts(report)) is not None
                                  and counts[0] == graph.generator_count
                                  and (not save_all_states or (
                                      isinstance(report.get("state_archive"), dict)
                                      and report["state_archive"].get("layer_sizes") == list(report["layer_sizes"])))))
                              and capture(graph, candidate, Path(arm) / "result", report)):
                            if candidate in HASH_DEDUP_ARMS:
                                attempt["recovery_segment_strategy"] = strategy
                            held_contract = contract
                except (NativeGraphAdmissionError, ProfileBudgetExpired, TimeoutExpired, FrontierUnavailable) as error:
                    attempt.update(reason=type(error).__name__, wall_seconds=monotonic() - now)
                    if isinstance(error, ProfileBudgetExpired) and getattr(error, "pilot_progress", None):
                        attempt.update(error.pilot_progress)
                    if isinstance(getattr(error, "trial_evidence", None), dict):
                        attempt["external_trial_failure"] = error.trial_evidence
                    if isinstance(error, NativeGraphAdmissionError) and error.native_code:
                        attempt["admission"] = error.native_code
                        if (probing_storage and preset == "balanced" and hash_stop_supported
                                and route_batch is None and error.native_code in
                                {"BITMAP_DOMAIN_NO_VRAM", "DENSE_BITMAP_NO_VRAM"}):
                            witness = _smaller_storage_witness(
                                candidate, order[index + 1:], product_domains, recipes, reference_storage)
                            if witness:
                                storage_probe = witness["candidate"]
                                evidence.setdefault("capacity_replans", []).append(witness)
                                order.insert(index + 1, order.pop(order.index(storage_probe, index + 1)))
                        if candidate == base and error.native_code in EXECUTION_MEMORY_REFUSALS:
                            baseline_refusal = error.native_code
                        if (pressure_screen and candidate == "ranked_dense"
                                and error.native_code in {"BITMAP_DOMAIN_NO_VRAM", "DENSE_BITMAP_NO_VRAM"}
                                and len(reports) == index and base in reports
                                and all(r.get("scope") == "MATCHED_PREFIX"
                                        and not r.get("comparison_excluded")
                                        and r.get("reason") in _PREFIX_REASONS
                                        and (k == base or (r.get("fixed_domain") or {}).get("domain")
                                             == pressure_screen["domain"])
                                        for k, r in reports.items())):
                            sizes = reports[base]["layer_sizes"]
                            if _growing_beyond_block(sizes, pressure_screen["domain"]):
                                evidence["screening_stop"] = "SPARSE_FIXED_ARENA_BITMAP_REFUSED"
                                evidence["screening_deferred_candidates"] = list(order[index + 1:])
                                break
                    continue
                except RuntimeError as error:
                    if str(error) != "AUTOTUNE_PILOT_WALL_DEADLINE" and not str(error).startswith(
                            ("NATIVE_EXECUTION_TIMEOUT:", "NATIVE_STARTUP_QUERY_TIMEOUT:")):
                        raise
                    attempt.update(reason="PILOT_DEADLINE", wall_seconds=monotonic() - now)
                    if isinstance(error, PilotWallDeadline) and error.diagnostics is not None:
                        attempt["pilot_deadline_diagnostics"] = error.diagnostics
                    continue

            for stage in ("pilot_admission_wall_seconds", "launch_wall_seconds", "pilot_launch_mode",
                          "pilot_communicator_reused_by_rank", "pilot_soft_deadline_ms_by_rank",
                          "pilot_native_setup_seconds", "pilot_launch_phases"):
                if stage in report:
                    attempt[stage] = report[stage]
            sizes = tuple(report.get("layer_sizes", ()))
            reason = report.get("reason")
            # Only a supervisor-issued resident deadline has timing semantics.
            # Keep the native cancellation visible. The timed-prefix path
            # below requires committed stamps and discards partial-layer time.
            if (reason == "CANCELLED" and report.get("status") == "INCOMPLETE"
                    and report.get("pilot_launch_mode") == "resident"
                    and report.get("pilot_cancel_at_budget") is True):
                attempt["native_stop_reason"] = reason
                reason = "DEADLINE"
            complete = report.get("status") == "COMPLETE" and reason in _FULL_REASONS
            returned = monotonic()
            elapsed = returned - now
            native_duration = _seconds(report.get("bfs_seconds"))
            # A fresh synchronous call contains its native interval. Only
            # reconcile a discrepancy within endpoint representation error.
            # Preserve the raw difference for audit and reject larger gaps
            # as before. Cached traversals have no such containment relation.
            if (previous is None and native_duration and 0 < elapsed < native_duration
                    and native_duration - elapsed <= _clock_error(now, returned, native_duration)):
                attempt["raw_wall_seconds"] = elapsed
                elapsed = native_duration
            attempt.update(reason=reason, wall_seconds=elapsed, last_depth=len(sizes) - 1)
            if not sizes or sizes[0] != 1 or any(type(size) is not int or size <= 0 for size in sizes):
                raise RuntimeError("EXECUTION_PILOT_INVALID_LAYERS")
            _check_prefix(sizes, complete, known, cpu_full)
            if certified_sizes:
                _check_prefix(sizes, complete, tuple(certified_sizes), False)
            for prior_sizes, previous_complete in observed:
                _check_prefix(sizes, complete, prior_sizes, previous_complete)
            previous_count = work_proof.get("certified_reachable_states")
            observed.append((sizes, complete))
            count = report.get("orbit_reachable_states")
            if count is not None and report.get("graph_digest") == graph.digest():
                domain = report.get("topspin_rank_domain")
                if (type(count) is not int or type(domain) is not int or not sum(sizes) <= count <= domain
                        or count != work_proof.get("certified_reachable_states", count)
                        or complete and sum(sizes) != count):
                    raise RuntimeError("ORBIT_REACHABILITY_MISMATCH")
                if "certified_reachable_states" not in work_proof:
                    work_proof["certified_reachable_states"] = count
                    for prior in reports.values():
                        prior.update(work_proof)
            if (affine_proof_pending and (reports or resident_rows) and not complete
                    and "certified_reachable_states" not in work_proof):
                # Spend proof time only once there are measured alternatives.
                # The canonical and conjugate programs describe one graph.
                affine_proof_pending = False
                from .physical_coordinates import triangular_orbit_size
                from .affine_coordinates import AffineBudgetExceeded
                from .rooted_translation_bound import packed_translation_bound
                checked = set();source_digest=graph.digest() if hash_recipes else None
                for key, recipe in (*hash_recipes.items(),*recipes.items()):
                    cert = recipe.get("coordinate_certificate") or {}
                    token = cert.get("program_digest") or recipe.get("coordinate_request_digest") or id(cert)
                    if token in checked:
                        continue
                    checked.add(token)
                    exact=None;method=None
                    if key in hash_recipes:
                        # The already acquired sparse/dense affine certificate
                        # is bound to this graph. A translation subgroup and
                        # all-label closure can certify a proper orbit without
                        # a triangularity assumption or another traversal.
                        if cert.get("source_graph_digest")!=source_digest:continue
                        bound=packed_translation_bound(cert,deadline)
                        if bound is not None:
                            evidence.setdefault("translation_reachability",[]).append(
                                dict(candidate=key,**bound.proof()))
                            if bound.exact_orbit:exact=bound.count;method="TRANSLATION_SUBGROUP_CLOSURE"
                    elif cert.get("domain_kind")=="invariant-affine-hull":
                        try:exact=triangular_orbit_size(cert,deadline=deadline)
                        except AffineBudgetExceeded:break
                        method="TRIANGULAR_STABILIZER_TRANSLATIONS"
                    if exact is None:continue
                    if exact<sum(sizes):raise RuntimeError("AFFINE_REACHABILITY_MISMATCH")
                    evidence["affine_reachability"]=dict(candidate=key,states=exact,proof=method)
                    work_proof["certified_reachable_states"]=exact
                    for measured in (reports,resident_rows):
                        for prior in measured.values():prior.update(work_proof)
                    break
            if work_proof:
                if previous_count != work_proof.get("certified_reachable_states"):
                    for prefix, exhausted in observed[:-1]:
                        _check_graph_bounds(prefix, exhausted, work_proof)
                _check_graph_bounds(sizes, complete, work_proof)
                evidence["graph_bounds"] = dict(work_proof)
            attempt.update(work_proof)
            allocation = report.get("orbit_full_domain_allocation")
            if (isinstance(allocation, dict) and allocation.get("scope") == "FIXED_DEVICE_ARENAS"
                    and (report.get("orbit_full_domain_certified") is True or
                         (live_domain and complete and report.get("orbit_reachable_states") == live_domain))
                    and allocation.get("domain") == report.get("topspin_rank_domain")
                    and type(allocation.get("domain")) is int and allocation["domain"] >= sum(sizes)
                    and allocation.get("allocated_bytes_by_rank") and allocation.get("owner_ends")):
                attempt["fixed_domain"] = allocation
            if report.get("live_decision"):
                attempt["live_decision"] = report["live_decision"]
            if live_domain:
                if complete:
                    expected = (allocation["domain"] if attempt.get("fixed_domain")
                                and report.get("orbit_full_domain_certified") is True
                                else report.get("orbit_reachable_states"))
                    if (not attempt.get("fixed_domain") or expected != live_domain
                            or sum(sizes) != live_domain or report.get("graph_digest") != graph.digest()):
                        raise RuntimeError("FIXED_DOMAIN_COMPLETION_MISMATCH")
                    fixed_trial = dict(selected=candidate, matched_layer_sizes=sizes,
                                       selected_fixed_domain=allocation)
                    evidence["certified_reachable_states"] = live_domain
            # A cheap, fully allocated arm may exhaust the graph for the
            # price of one cold challenger. Preserve its original timing if the
            # extra launch times out. Never rank that longer prefix as a peer.
            completion_budget = False
            # Reserve the next comparison plus recovery. Only its first
            # launch is credited: later controls may become unnecessary.
            slot = (deadline - monotonic()) / (len(next_calls) + 2)
            if (candidate in early_arenas and not live_domain and not report.get("live_decision")
                    and attempt.get("fixed_domain")
                    and "early_completion" not in evidence and not any(done for _, done in observed)
                    and reason == "PROFILE_LAYER_LIMIT" and len(sizes) == depth + 1
                    and report.get("status") == "INCOMPLETE" and not cpu_full
                    and report.get("graph_digest") == graph.digest()
                    and next_calls and 0 < attempt["wall_seconds"] < slot):
                from .pilot_value import completion_decision

                price = attempt["wall_seconds"]
                reserved = (len(next_calls) - 1) * price
                attempt["completion_reserve"] = dict(calls=list(next_calls), control_seconds=reserved,
                                                     next_launch_estimate_seconds=price)
                forecast = completion_decision(sizes, report.get("layer_committed_seconds"),
                                               allocation["domain"], attempt["wall_seconds"],
                                               slot, remaining=deadline - monotonic() - reserved if preset == "balanced" else None,
                                               screening_cost=price)
                window = (forecast or {}).get("window") if preset == "balanced" else None
                predicted = (forecast or {}).get("decision")
                completion_budget = predicted == "TRY_COMPLETION"
                if forecast is not None:
                    attempt["bayesian_completion"] = dict(forecast, scheduled=completion_budget,
                                                          policy="FRESH_REPLAY")
                if window and completion_budget:
                    attempt["bayesian_window"] = window
            if completion_budget:
                from ._topspin import _LAYER_CAPACITY

                begin = monotonic()
                end = min(deadline, begin + (window["seconds"] if window else slot))
                probe = evidence["early_completion"] = dict(candidate=candidate, budget_seconds=end - begin)
                try:
                    with profile_budget(end), TemporaryDirectory(dir=directory, prefix="exhaust-") as arm:
                        full = launch(candidate, Path(arm) / "result", _LAYER_CAPACITY - 1, end)
                except (ProfileBudgetExpired, TimeoutExpired, PilotWallDeadline):
                    probe["reason"] = "PILOT_DEADLINE"
                except (NativeGraphAdmissionError, FrontierUnavailable) as error:
                    probe["reason"] = type(error).__name__
                else:
                    probe["reason"] = full.get("reason")
                    if full.get("live_decision"):
                        attempt["live_decision"] = full["live_decision"]
                    if (full.get("status") == "INCOMPLETE" and full.get("reason") == "TIME_LIMIT"
                            and not full.get("live_decision")
                            and full.get("graph_digest") == graph.digest()
                            and full.get("orbit_full_domain_certified") is True
                            and full.get("topspin_rank_domain") == allocation["domain"]
                            and full.get("orbit_full_domain_allocation") == allocation
                            and not save_all_states and capture_counts is not None):
                        from .pilot_value import completion_retry

                        partial = tuple(full["layer_sizes"])
                        if any(type(x) is not int or x <= 0 for x in partial):
                            raise RuntimeError("EXECUTION_PILOT_INVALID_LAYERS")
                        _check_prefix(partial, False, tuple(sizes), False)
                        retry = completion_retry(partial, full.get("layer_committed_seconds"),
                                                 allocation["domain"], monotonic() - begin,
                                                 deadline - monotonic() - reserved, price)
                        if retry:
                            attempt["bayesian_retry"] = retry
                            retry_start = monotonic()
                            retry_end = min(deadline, retry_start + retry["seconds"])
                            try:
                                with profile_budget(retry_end), TemporaryDirectory(dir=directory, prefix="retry-") as arm:
                                    full = launch(candidate, Path(arm) / "result", _LAYER_CAPACITY - 1, retry_end)
                                retry["reason"] = full.get("reason")
                                if full.get("status") == "COMPLETE":
                                    _check_prefix(tuple(full["layer_sizes"]), True, partial, False)
                            except (ProfileBudgetExpired, TimeoutExpired, PilotWallDeadline):
                                retry["reason"] = "PILOT_DEADLINE"
                            except (NativeGraphAdmissionError, FrontierUnavailable) as error:
                                retry["reason"] = type(error).__name__
                            finally:
                                retry["wall_seconds"] = monotonic() - retry_start
                    if full.get("status") == "COMPLETE" and full.get("reason") in _FULL_REASONS:
                        layers = tuple(full["layer_sizes"])
                        if (not layers or any(type(n) is not int or n <= 0 for n in layers)
                                or sum(layers) != allocation["domain"]
                                or full.get("orbit_full_domain_certified") is not True
                                or full.get("topspin_rank_domain") != allocation["domain"]
                                or full.get("orbit_full_domain_allocation") != allocation):
                            raise RuntimeError("FIXED_DOMAIN_COMPLETION_MISMATCH")
                        _check_prefix(layers, True, known, cpu_full)
                        _check_graph_bounds(layers, True, work_proof)
                        if certified_sizes:
                            _check_prefix(layers, True, tuple(certified_sizes), False)
                        for prefix, exhausted in observed:
                            _check_prefix(layers, True, prefix, exhausted)
                        fixed_trial = dict(selected=candidate, matched_layer_sizes=sizes,
                                           selected_fixed_domain=allocation)
                        report, sizes, complete = full, layers, True
                        attempt = dict(candidate=candidate, reason=full["reason"], fixed_domain=allocation,
                                       wall_seconds=monotonic() - (retry_start if "bayesian_retry" in attempt else begin),
                                       last_depth=len(layers) - 1)
                        evidence["attempts"].append(attempt)
                finally:
                    probe["wall_seconds"] = monotonic() - begin
            if fixed_trial and candidate == fixed_trial["selected"]:
                _check_prefix(sizes, complete, tuple(fixed_trial["matched_layer_sizes"]), False)
                if complete:
                    proof = fixed_trial["selected_fixed_domain"]
                    if (not attempt.get("fixed_domain") or sum(sizes) > proof["domain"]
                            or any(allocation.get(k) != proof.get(k) for k in ("scope", "domain", "bits", "owner_ends"))
                            or report.get("graph_digest") != graph.digest()
                            or report.get("state_archive") is not None or "external_trial" in report):
                        raise RuntimeError("FIXED_DOMAIN_COMPLETION_MISMATCH")
                    attempt.update(scope="FULL_BFS", layer_sizes=list(sizes), states=sum(sizes),
                                   native_seconds=_seconds(report.get("bfs_seconds")))
                    attempt.update(_observed_memory(report))
                    clock = _committed_times(report, sizes)
                    if clock:
                        attempt["commit_seconds"] = clock[-1] - clock[0]
                    evidence.update(status="FIXED_DOMAIN_CAPACITY", scope="FULL_BFS",
                                    selected_fixed_domain=allocation, matched_layer_sizes=list(sizes),
                                    speed_status="UNVERIFIED", pilot_result_contract="LAYER_COUNTS",
                                    requested_result_contract="LAYER_COUNTS",
                                    capacity_reason="FIXED_ARENA_FRONTIER_EXHAUSTED",
                                    final_round_skipped="COMPLETE_FIXED_DOMAIN")
                    return finish(candidate)
                # A longer timed prefix is coverage evidence only. Keep the
                # matched screen as the admission witness on a timeout.
                if reason in _TIME_REASONS:
                    attempt.update(checkpoint_layer_sizes=list(sizes), native_stop_reason=reason,
                                   reason="PILOT_DEADLINE")
                    continue
            if reason == "STATE_ARCHIVE_LAYER":
                # Native export failed on the current committed frontier. This
                # can be a decode or I/O error, even if a different plan already
                # finished. Only the distinct disk-budget stop is a quota.
                from .production_selection import NativeSelectionError

                attempt.update(archive_stop="STATE_ARCHIVE_WRITE_FAILED", archive_failed_depth=len(sizes) - 1)
                raise NativeSelectionError(dict(evidence, selected=candidate, status="PILOT_FAILED"),
                                           f"STATE_ARCHIVE_LAYER failed_depth={len(sizes) - 1}")
            if save_all_states and candidate in DENSE_COLOR_ARMS and _dense_color_archive(report) is None:
                attempt["comparison_excluded"] = "STATE_ARCHIVE_PILOT_OUTPUT_NOT_VERIFIED"
                continue
            if rotation_archive or archive_reductions and (candidate == base or candidate in archive_reductions):
                archive = report.get("state_archive")
                attempt["archive_pilot_output_verified"] = (
                    isinstance(archive, dict) and archive.get("layer_sizes") == list(sizes)
                )
                # A disk quota can stop export after the frontier committed.
                if (rotation_archive and not attempt["archive_pilot_output_verified"]
                        and reason != "STATE_ARCHIVE_DISK_BUDGET"):
                    attempt["comparison_excluded"] = "STATE_ARCHIVE_PILOT_OUTPUT_NOT_VERIFIED"
                    continue
            if candidate in _REDUCED_GENERATOR_ARMS:
                counts = _reduced_generator_counts(report)
                if counts is None:
                    attempt["comparison_excluded"] = "REDUCED_GENERATOR_PLAN_NOT_VERIFIED"
                    continue
                attempt["generator_counts"] = counts
            if LOOP_FREE_HASH_ARM in candidates and candidate in (base, LOOP_FREE_HASH_ARM):
                route = _loop_route_evidence(report)
                if candidate == LOOP_FREE_HASH_ARM and (route is None or route[0] != "permutation-self-loop"):
                    attempt["comparison_excluded"] = "LOOP_FREE_ROUTE_NOT_VERIFIED"
                    continue
                if route is not None:
                    attempt["loop_route"], attempt["loop_route_candidate_counts"] = route
                    checkpoints = _loop_route_checkpoints(report, route[1])
                    if checkpoints is not None:
                        attempt["loop_route_committed_counts_by_rank"] = checkpoints
            if candidate == "hash_full_history" and not _hash_full_history_executed(report):
                attempt["comparison_excluded"] = "HASH_FULL_HISTORY_NOT_VERIFIED"
                continue
            history_medium = COLD_HISTORY_MEDIA.get(candidate)
            if history_medium is not None:
                history = _cold_history_evidence(report, history_medium)
                if history is None:
                    attempt["comparison_excluded"] = "COLD_HISTORY_PLAN_NOT_VERIFIED"
                    continue
                attempt["cold_history_by_rank"] = history
                if not any(row["rows"] for row in history):
                    attempt["comparison_excluded"] = "COLD_HISTORY_NOT_EXERCISED"
                    continue
                attempt["cold_history_layer_sizes"] = list(sizes)
            exchange = _SEGMENTED_EXCHANGE_ARMS.get(candidate)
            if exchange is not None:
                realized = _segmented_exchange(report)
                if realized != exchange:
                    attempt["comparison_excluded"] = "SEGMENTED_EXCHANGE_NOT_VERIFIED"
                    continue
                attempt["transport"] = realized
            ranks = report.get("segment_memory_by_rank") or ()
            reports_owner_cuts = (
                ("external_trial" in report and report.get("owner_cuts") is not None)
                or any(isinstance(rank, dict) and "admitted_owner_cuts" in rank for rank in ranks)
            )
            if reports_owner_cuts:
                cuts = _admitted_hash_owner_cuts(report)
                if cuts is None:
                    attempt["comparison_excluded"] = "HASH_OWNER_CUTS_NOT_VERIFIED"
                    continue
                attempt["admitted_hash_owner_cuts"] = cuts
            reports_pin = any(isinstance(rank, dict) and "owner_weights_pinned" in rank for rank in ranks)
            if reports_pin or candidate in (COMPACT_CAROUSEL_ARM, carousel_control):
                challenger = candidate == COMPACT_CAROUSEL_ARM
                shape = _compact_carousel_shape(report, 3 if challenger else 1)
                if reports_pin:
                    attempt["compact_hash_pin_shape"] = shape
                if challenger and shape is None:
                    attempt["comparison_excluded"] = "COMPACT_CAROUSEL_NOT_VERIFIED"
                    continue
                if shape is not None and candidate in (COMPACT_CAROUSEL_ARM, carousel_control):
                    attempt["compact_carousel_shape"] = shape
            boundary = candidate in (BOUNDARY_WIDE_FILTER_ARM, BOUNDARY_WIDE_FILTER_CONTROL)
            if boundary:
                shape = _boundary_filter_shape(report)
                if shape is None:
                    attempt["comparison_excluded"] = "COMPACT_BOUNDARY_ROUTE_NOT_VERIFIED"
                    continue
                attempt["boundary_filter_shape"] = shape
            if any(arm in candidates and candidate in (arm, control)
                   for arm, control in WIDE_SENDER_FILTER_CONTROLS.items()):
                adaptive = candidate in WIDE_SENDER_FILTER_CONTROLS
                sender = _wide_sender_evidence(report, adaptive=adaptive, expanded_depths=len(sizes) - int(not complete),
                                               boundary=boundary)
                if (adaptive or boundary) and sender is None:
                    attempt["comparison_excluded"] = "WIDE_SENDER_FILTER_NOT_EXERCISED"
                    continue
                if sender is not None:
                    attempt["wide_sender_filter"] = sender
            if candidate in {"ranked_dense", "ranked_dense_grouped"}:
                indexes = _dense_prefix_indexes(report)
                if candidate == "ranked_dense_grouped" and (
                    not indexes or any(index["prefix_layout"] != "grouped" for index in indexes)
                ):
                    attempt["comparison_excluded"] = "GROUPED_PREFIX_NOT_VERIFIED"
                    continue
                if indexes is not None:
                    attempt["dense_prefix_index_by_rank"] = indexes
                    if not complete and reason in _TIME_REASONS:
                        attempt["dense_prefix_scope_unverified"] = True
            if candidate in {"hash_index_mapped", "hash_index_hybrid"}:
                mapped = _mapped_hash_index_evidence(report, allow_mapped_scratch=candidate == "hash_index_hybrid")
                if mapped is None:
                    attempt["comparison_excluded"] = "MAPPED_HASH_INDEX_NOT_EXERCISED"
                    continue
                installations, peaks = mapped
                attempt["mapped_hash_index_installations_by_rank"] = installations
                if peaks is not None:
                    attempt["mapped_hash_index_peak_bytes_by_rank"] = peaks
            product_domain = product_domains.get(candidate)
            if candidate in PACKED_AFFINE_ARMS:
                packed = packed_affine_execution_evidence(
                    report, hash_recipes.get(candidate, {}).get("coordinate_certificate"), archive=save_all_states, reduced=hash_recipes.get(candidate,{}).get("reduced",False),sparse_rows=hash_recipes.get(candidate,{}).get("sparse_rows",False))
                if packed is None:
                    attempt["comparison_excluded"] = "AFFINE_PACKED_PLAN_NOT_VERIFIED"
                    continue
                attempt["affine_packed"] = packed
            if candidate in DENSE_COLOR_ARMS:
                layout = _dense_color_layout(report, dense_domains.get(candidate), candidate)
                if layout is None:
                    attempt["comparison_excluded"] = "DENSE_COLOR_PLAN_NOT_VERIFIED"
                    continue
                attempt["dense_color_layout"] = layout
            weighted_arm = candidate in (DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM)
            if candidate in recipes:
                phase = _coordinate_recipe_evidence(report, product_domain, recipes[candidate], candidate=candidate)
                if phase is None:
                    attempt["comparison_excluded"] = "CYCLIC_PHASE_RANK_PLAN_NOT_VERIFIED"
                    continue
                attempt["cyclic_phase_rank"] = phase
                if (not save_all_states and candidate not in _ADAPTATION_REQUIRES_CONTROL
                        and (candidate not in DENSE_COLOR_ARMS or candidate == storage_probe)
                        and candidate not in _RANK_PREFILTER_CONTROLS and candidate not in _DENSE_PULL_CONTROLS):
                    planes = _fixed_coordinate_planes(report, phase)
                    if planes:
                        attempt["fixed_domain"] = planes
                if preset == "balanced" and not save_all_states:
                    allocation = _dense_xor_allocation(report, phase)
                    if allocation:
                        attempt["dense_xor_allocation"] = allocation
            elif product_domain is not None and not weighted_arm:
                generators = _product_rank_evidence(report, product_domain)
                if generators is None:
                    attempt["comparison_excluded"] = "DIRECT_RANK_PLAN_NOT_VERIFIED"
                    continue
                attempt["product_route_generators_by_rank"] = generators
            if candidate in (DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL,
                             DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL):
                codec = _dense_direct_owner_codec(report, product_domain, active=candidate in (
                    DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_JOINT_ARM))
                if codec is None:
                    attempt["comparison_excluded"] = "DIRECT_RANK_PLAN_NOT_VERIFIED"
                    continue
                attempt["dense_direct_owner_codec"] = codec
            if candidate in (DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL):
                joint = _dense_joint_evidence(report, product_domain, active=candidate == DENSE_DIRECT_JOINT_ARM)
                transfers = _generation_transfers(report, sizes, complete, dense=True)
                overlap = _generation_parent_overlap(report)
                if joint is None or transfers is None or overlap is None:
                    attempt["comparison_excluded"] = "DENSE_JOINT_PLAN_NOT_VERIFIED"
                    continue
                attempt.update(dense_joint_shape=joint[0], dense_joint_policy=joint[1],
                               generation_transfers=transfers, generation_parent_overlap=overlap)
            if candidate in (DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL):
                shape = _mixed_interval_shape(report, product_domain, candidate)
                if shape is None:
                    attempt["comparison_excluded"] = "MIXED_INTERVAL_PLAN_NOT_VERIFIED"
                    continue
                attempt["dense_mixed_interval_shape"] = shape
            if weighted_arm:
                weighted = _weighted_interval_geometry(report, product_domain)
                workspace = _weighted_interval_workspace(report)
                if (weighted is None or workspace is None
                        or (weighted["action"] == "rotation") != (candidate == DENSE_WEIGHTED_ROTATION_ARM)):
                    attempt["comparison_excluded"] = "WEIGHTED_INTERVAL_PLAN_NOT_VERIFIED"
                    continue
                attempt["dense_weighted_interval_geometry"] = weighted
                attempt["dense_weighted_interval_workspace"] = workspace
            if candidate in {LOCAL_DIRECT_RANK_ARM, *LOCAL_PULL_ARMS}:
                action = _local_direct_rank_evidence(report, dense_domains.get(candidate, local_domain))
                if action is None:
                    attempt["comparison_excluded"] = "DIRECT_RANK_PLAN_NOT_VERIFIED"
                    continue
                attempt["dense_local_direct_action"] = action
            if candidate in generation_arms:
                adaptive = generation_arms[candidate]
                generation_domain = dense_domains.get(adaptive)
                if adaptive == DENSE_INTERVAL_GENERATION_ARM:
                    shape = _mixed_interval_shape(report, generation_domain, candidate)
                else:
                    shape = _dense_generation_shape(report, generation_domain)
                if candidate == adaptive:
                    transfers = _generation_transfers(report, sizes, complete, dense=True) if shape is not None else None
                    overlap = _generation_parent_overlap(report) if transfers is not None else None
                    if overlap is None:
                        attempt["comparison_excluded"] = "DENSE_GENERATION_PLAN_NOT_VERIFIED"
                        continue
                    attempt["generation_transfers"] = transfers
                    attempt["generation_parent_overlap"] = overlap
                    if candidate == DENSE_GENERATION_ARM:
                        attempt["generation_staging_rows_by_rank"] = [
                            rank["generation_staging_rows"] for rank in report["segment_memory_by_rank"]
                        ]
                elif shape is not None and any("generation_parent_format" in rank
                                               for rank in report["segment_memory_by_rank"]):
                    shape = None
                if shape is not None:
                    attempt["dense_generation_shape"] = shape
            if candidate == _HASH_GENERATION_ARM:
                transfers = _generation_transfers(report, sizes, complete, dense=False)
                if transfers is None:
                    attempt["comparison_excluded"] = "HASH_GENERATION_PLAN_NOT_VERIFIED"
                    continue
                attempt["generation_transfers"] = transfers
            if "generation_transfers" in attempt:
                samples = _generation_samples(report, sizes, complete)
                if samples is not None:
                    attempt["generation_samples_by_rank"] = samples
                    attempt["generation_sampled_source_layers"] = len(samples[0])
            if candidate == "ranked_dense" and adjacent_domain is not None:
                attempt["cyclic_adjacent_without_prefilter"] = _observed_cyclic_adjacent_rank(
                    report, adjacent_domain, "off",
                )
            if candidate in _RANK_PREFILTER_CONTROLS:
                if (candidate == CYCLIC_ADJACENT_PREFILTER_ARM
                        and not _observed_cyclic_adjacent_rank(report, adjacent_domain, "auto")):
                    attempt["comparison_excluded"] = "DIRECT_RANK_PLAN_NOT_VERIFIED"
                    continue
                prefilter = _rank_prefilter_evidence(report)
                if prefilter is None:
                    attempt["comparison_excluded"] = "SENDER_PREFILTER_NOT_EXERCISED"
                    continue
                models=_rank_prefilter_models(report)
                if models is None:
                    attempt["comparison_excluded"]="SENDER_PREFILTER_EVIDENCE_MODEL_UNVERIFIED"
                    continue
                attempt["rank_prefilter_first_removal_depth"], attempt["rank_prefilter_committed_removed_by_rank"] = prefilter
                attempt["rank_prefilter_evidence_models"]=models
            if _partial_admission(report):
                attempt["comparison_excluded"] = "PARTIAL_RANK_ADMISSION"
                continue
            if (complete and completed_pilots is not None and not attempt.get("reused_full_pilot")
                    and (preset == "balanced" or report.get("physical_peak_bytes_by_rank"))):
                completed_pilots[candidate] = report

            states = sum(sizes)
            if report.get("status") == "INCOMPLETE" and reason == "STATE_ARCHIVE_DISK_BUDGET":
                attempt["archive_stop"] = reason
            elif report.get("status") == "INCOMPLETE" and reason == "RESOURCE_10":
                stop = capacity_stop(report)
                history_stop = _COLD_STORAGE_LIMITS.get(history_medium)
                if stop and (stop not in _COLD_STORAGE_LIMITS.values() or stop == history_stop):
                    attempt.update(capacity_stop=stop, capacity_stop_depth=len(sizes) - 1)
                    if ((preset == "maxmemory" and candidate in ("current", "balanced_default")
                         and (not index or index == 1 and storage_probe and candidate == base))
                            or (preset == "balanced" and candidate == "balanced_default"
                                and not save_all_states and "external_trial" in report)):
                        attempt["capacity_prefix_layer_sizes"] = list(sizes)
                    exercised_placement = (
                        stop == history_stop
                        or candidate == "hash_index_hybrid" and any(attempt["mapped_hash_index_installations_by_rank"])
                    )
                    if not save_all_states and exercised_placement:
                        # A native resource stop publishes only the prefix committed before the failed layer.
                        # It is evidence of coverage, with no comparable timing or memory claim.
                        attempt["resource_checkpoint_layer_sizes"] = list(sizes)
            if complete or (report.get("status") == "INCOMPLETE" and reason in _PREFIX_REASONS | _TIME_REASONS):
                runnable.add(candidate)
            cap = attempt["capacity_depth"] if attempt.get("capacity_checkpoint") else depth
            capped = reason in _PREFIX_REASONS and len(sizes) == cap + 1
            if report.get("status") == "INCOMPLETE" and (capped or reason in _TIME_REASONS):
                # A committed prefix can prove coverage even without comparable timing.
                attempt["checkpoint_layer_sizes"] = list(sizes)
            if report.get("topspin_rank_layout") and report.get("devices"):
                # Bind comparisons to actual placement even when factor pricing
                # is disabled or the measured program is a dihedral arena.
                attempt["orbit_execution"] = {
                    k: report.get(k) for k in ("devices", "cuda_library_sha256", "topspin_rank_layout",
                                               "topspin_coordinates", "orbit_owner_ends", "orbit_storage_bits_per_state",
                                               "rotation_direct_steps", "frontier_mode")}
                if report.get("peer_bytes") is not None:
                    attempt["peer_bytes"] = report["peer_bytes"]
                    if report.get("last_peer_bytes") is not None:
                        attempt["last_peer_bytes"] = report["last_peer_bytes"]
                for field in ("sent_bytes", "sent_messages"):
                    if type(report.get(field)) is int:
                        attempt[field] = report[field]
            if candidate in factors_by_arm and candidate in rotations:
                actual_layout = rotation_geometry(report, rotations[candidate])
                if actual_layout:
                    attempt["local_geometry"] = actual_layout
                else:
                    factors_by_arm.pop(candidate)
            geometry = _rank_geometry(report)
            if geometry is not None:
                attempt["rank_geometry"] = geometry
                queues = _admitted_queue_capacities(report)
                if queues is not None and len(queues) == len(geometry):
                    attempt["admitted_queue_capacities"] = queues
                batches = _admitted_batches(report)
                if batches is not None and len(batches) == len(geometry):
                    attempt["admitted_batches"] = batches
            if "external_trial" in report:
                attempt["external_trial"] = report["external_trial"]
            if (reason == "PROFILE_HASH_FOOTPRINT" and preset == "balanced"
                    and (resident_control is not None or probing_storage)):
                from .resident_route import record_transport

                observed_route = record_transport(report, _committed_times(report, sizes))
                if observed_route:
                    attempt["committed_route"] = observed_route
                    attempt["native_seconds"] = _seconds(report.get("bfs_seconds"))
                    attempt["layer_sizes"] = list(sizes)
            if resident_control is not None:
                planes = _fixed_coordinate_planes(report, attempt.get("cyclic_phase_rank"))
                failures = []
                if attempt.get("comparison_excluded"):
                    failures.append(attempt["comparison_excluded"])
                if reason != "PROFILE_HASH_FOOTPRINT" or report.get("status") != "INCOMPLETE":
                    failures.append("STOP_CONTRACT")
                if sizes != tuple(resident_control["layer_sizes"]):
                    failures.append("LAYERS")
                if "external_trial" in report:
                    failures.append("EXTERNAL_TRIAL")
                if report.get("graph_digest") != graph.digest():
                    failures.append("GRAPH")
                if not planes:
                    failures.append("UNCONFIRMED_PLANES")
                elif planes != resident_control["fixed_domain"]:
                    failures.append("DIFFERENT_PLANES")
                if not geometry or not attempt.get("admitted_queue_capacities") or not attempt.get("admitted_batches"):
                    failures.append("LAUNCH_GEOMETRY")
                if monotonic() > deadline:
                    failures.append("DEADLINE")
                if failures:
                    attempt["resident_failure_reasons"] = "+".join(failures)
                    attempt["comparison_excluded"] = "RESIDENT_LAYOUT_PREFIX_UNVERIFIED"
                    # Only a local geometry or storage rejection leaves the
                    # matched prefix and its execution context intact.
                    if (route_batch is None and set(failures) <= {
                            "UNCONFIRMED_PLANES", "DIFFERENT_PLANES", "LAUNCH_GEOMETRY"}
                            and schedule_layout()):
                        continue
                    break
                attempt.update(scope="COMMITTED_PREFIX", layer_sizes=list(sizes), fixed_domain=planes,
                               checkpoint_layer_sizes=list(sizes), native_seconds=_seconds(report.get("bfs_seconds")))
                committed = _committed_times(report, sizes)
                if committed:
                    stamps[candidate] = committed
                if (attempt.get("pilot_launch_mode") != resident_control.get("pilot_launch_mode")
                        or attempt.get("pilot_communicator_reused_by_rank") !=
                        resident_control.get("pilot_communicator_reused_by_rank")):
                    attempt["comparison_excluded"] = "PILOT_WORKER_STATE_CHANGED"
                    break
                comparison = _coordinate_layout_comparison(attempt, resident_control, evidence, stamps, resident=True)
                evidence.setdefault("coordinate_layout_comparisons", {})[candidate] = comparison
                if not isinstance(comparison, dict):
                    attempt["comparison_excluded"] = comparison
                    if route_batch is None and schedule_layout():
                        continue
                    break
                resident_rows[candidate] = attempt
                if _beats_resident_leader(attempt, resident_best, stamps, evidence):
                    resident_best = attempt
                    _bind_selected_pilot(evidence, attempt)
                if schedule_layout():
                    continue
                return finish(resident_best["candidate"])
            if probing_storage and report.get("status") == "INCOMPLETE":
                proof = _hash_storage_proof(reference_storage, sizes)
                footprint_stop = reason == "PROFILE_HASH_FOOTPRINT"
                if footprint_stop and (not proof or not attempt.get("profile_hash_row_ceiling")):
                    raise RuntimeError("INVALID_HASH_FOOTPRINT_STOP")
                planes = attempt.get("fixed_domain") or {}
                if (proof and (footprint_stop or capped or reason in _TIME_REASONS)
                        and 1 < len(sizes) <= attempt.get("capacity_depth", depth) + 1
                        and "external_trial" not in report and report.get("graph_digest") == graph.digest()
                        and planes.get("scope") == "RESIDENT_COORDINATE_PLANES"
                        and sum(sizes) <= planes["domain"] and geometry
                        and len(geometry) == len(planes["owners"]) == len(proof["total_bytes_by_rank"])
                        and attempt.get("admitted_batches") and attempt.get("admitted_queue_capacities")
                        and not _partial_admission(report) and not attempt.get("comparison_excluded")
                        and not attempt.get("capacity_stop") and not attempt.get("admission")):
                    # No native HASH allocation failed. A prefix proves the
                    # storage conflict, not the speed or completion of the run.
                    attempt.update(scope="COMMITTED_PREFIX", checkpoint_layer_sizes=list(sizes))
                    evidence.update(status="FIXED_DOMAIN_CAPACITY", scope="COMMITTED_PREFIX",
                                    speed_status="UNVERIFIED", selected_fixed_domain=planes,
                                    matched_layer_sizes=list(sizes), hash_storage_proof=proof,
                                    unmeasured_baseline=dict(candidate=base, reason="HASH_STORAGE_LOWER_BOUND"),
                                    final_round_skipped="HASH_STORAGE_LOWER_BOUND")
                    _bind_selected_pilot(evidence, attempt)
                    if footprint_stop:
                        committed = _committed_times(report, sizes)
                        attempt.update(native_seconds=_seconds(report.get("bfs_seconds")), layer_sizes=list(sizes))
                        if committed and attempt["native_seconds"]:
                            layout_pool = tuple(key for key in order[index + 1:] if key not in reusable)
                            resident_rows[candidate] = resident_best = attempt
                            stamps[candidate] = committed
                            if schedule_layout():
                                continue
                    return finish(candidate)
            resident = None
            if (recovery_depth is not None and report.get("status") == "INCOMPLETE"
                    and reason == "PROFILE_LAYER_LIMIT" and len(sizes) == recovery_depth + 1):
                resident = attempt
                resident["checkpoint_layer_sizes"] = list(sizes)
            elif (capacity_screen and (direct_first or storage_probe) and index == 1 and candidate == base
                  and not pressure_screen and not product_screen and not cpu_full
                  and pilot_capacity_stop(attempt) in _HASH_CAPACITY_STOPS.values()):
                # Balanced can already have a checked direct prefix when its
                # hash reference stops. Keep only completed layers. A hard
                # pilot deadline without a native checkpoint proves nothing.
                first = reports.get(storage_probe or direct_key, {})
                if (first.get("scope") == "MATCHED_PREFIX" and first.get("commit_seconds")
                        and first.get("reason") in _PREFIX_REASONS | _TIME_REASONS):
                    failed, resident = attempt, first
                elif storage_probe and preset == "maxmemory":
                    first = evidence["attempts"][0]
                    if first.get("reason") in _PREFIX_REASONS | _TIME_REASONS and first.get("checkpoint_layer_sizes"):
                        failed, resident = attempt, first
                    elif (first.get("reason") == "PILOT_DEADLINE" and attempt.get("capacity_prefix_layer_sizes")
                          and attempt["last_depth"] + 1 < depth):
                        # A hard timeout gave no usable prefix. The actual HASH
                        # stop now makes a strictly shorter trial informative.
                        # Share the remaining screen budget with the other arms.
                        evidence["shorter_storage_retry_depth"] = attempt["last_depth"] + 1
                        order.insert(index + 1, storage_probe)
            if (resident and (resident.get("fixed_domain") or {}).get("scope") == "RESIDENT_COORDINATE_PLANES"
                    and sum(resident["checkpoint_layer_sizes"]) <= resident["fixed_domain"]["domain"]
                    and len(resident.get("rank_geometry", ())) == len(resident["fixed_domain"]["owners"])
                    and resident.get("admitted_batches") and resident.get("admitted_queue_capacities")
                    and not resident.get("comparison_excluded") and not resident.get("external_trial_failure")):
                # _check_prefix has already compared every shared layer. All
                # owners have now installed the entire closed domain, without
                # a row cap. No remaining storage probe can extend that domain.
                # The normal production path still readmits and checks the
                # recipe. A prefix cannot certify speed or eventual completion.
                recovery = _recover_capacity(failed, [resident], preferred=fallback)
                if recovery is not None:
                    _, coverage = recovery
                    evidence.update(status="CAPACITY_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                                    unmeasured_baseline=dict(candidate=base, reason=coverage["reason"]),
                                    capacity_recovery=coverage, selected_fixed_domain=resident["fixed_domain"],
                                    final_round_skipped="RESIDENT_DOMAIN_BEYOND_CAPACITY_STOP")
                    _bind_selected_pilot(evidence, resident)
                    return finish(resident["candidate"])
            if held_quota is not None:
                attempt.update(scope="COMMITTED_PREFIX", layer_sizes=list(sizes), states=states,
                               native_seconds=_seconds(report.get("bfs_seconds")))
                reports[candidate] = attempt
                evidence.update(status="ARCHIVE_QUOTA_PREFIX", scope="COMMITTED_PREFIX",
                                speed_status="UNVERIFIED", archive_quota_prefix=held_quota,
                                matched_layer_sizes=list(sizes), completed_pilot_preset=preset,
                                pilot_result_contract="STATE_ARCHIVE", requested_result_contract="STATE_ARCHIVE",
                                final_round_skipped="AGGREGATE_ARCHIVE_QUOTA_EXCEEDED")
                return finish(candidate)
            if external_admission:
                # All rank identities, receipts and commits have passed the
                # external validator. One expansion only verifies admission.
                if (previous is not None or monotonic() >= phase_end or reason != "PROFILE_LAYER_LIMIT"
                        or not capped or report.get("status") != "INCOMPLETE"
                        or sizes != known[:2] or "external_trial" not in report or not geometry
                        or not _covers_declared_ranks(report, len(geometry))
                        or not attempt.get("admitted_batches") or not attempt.get("admitted_queue_capacities")):
                    attempt["comparison_excluded"] = "EXTERNAL_ADMISSION_PREFIX_UNVERIFIED"
                    return finish()
                evidence.update(status="ADMISSION_ONLY_UNVERIFIED", scope="EXTERNAL_ADMISSION_PREFIX",
                                speed_status="UNVERIFIED", matched_layer_sizes=list(sizes))
                _bind_selected_pilot(evidence, attempt)
                return finish(candidate)
            if not complete and max(sizes) * 64 < dense_domains.get(candidate, 0):
                attempt["density_estimate"] = "SPARSE_PREFIX"
            # Only the first real reference launch can short-circuit the search.
            # Reused pilots and finalist probes have separate comparison obligations.
            small_stop = None
            if (index and held_contract in _RECOVERED_RESULTS and complete
                    and not attempt.get("comparison_excluded")
                    and (not report.get("rank_plans") or geometry and _covers_declared_ranks(report, len(geometry)))):
                small_stop = _RECOVERED_RESULTS[held_contract]
                if "external_trial" in report:
                    small_stop = _EXTERNAL_ARCHIVE_RECOVERY if save_all_states else _EXTERNAL_RECOVERY
                evidence["completed_pilot_preset"] = preset
            if (allow_small_completion and (preset == "balanced" or held_contract)
                    and complete and index == 0 and (candidate == base or direct_first and held_contract)
                    and (held_contract or (not save_all_states and report.get("state_archive") is None))
                    and (not report.get("rank_plans") or geometry and _covers_declared_ranks(report, len(geometry)))
                    and not attempt.get("reused_full_pilot")):
                native = _seconds(report.get("bfs_seconds"))
                if single_export:
                    small_stop = "STARTUP_EDGE_SET_EXHAUSTED"
                elif held_contract:
                    small_stop = _completion_reason(preset, candidate, sizes, native, attempt["wall_seconds"],
                                                    held_contract, report.get("external_trial"), evidence=report)
                elif (candidate == "balanced_default" and type(report.get("external_trial")) is int
                      and report["external_trial"] == 0 and geometry and _admitted_batches(report)
                      and _admitted_queue_capacities(report) and not _partial_admission(report)):
                    small_stop = _small_completion_reason(native, attempt["wall_seconds"])
            if monotonic() > deadline:
                continue
            committed = _committed_times(report, sizes)
            commit = None
            if committed:
                commit = _seconds(committed[-1] - committed[0])
                if commit is not None:
                    stamps[candidate] = committed
            timed = reason in _TIME_REASONS and commit is not None and preset == "balanced"
            if not complete and (report.get("status") != "INCOMPLETE" or not (capped or timed)):
                continue
            # A time limit may include unfinished work after the final commit.
            # Only timestamps taken at the layer boundary are comparable then.
            attempt.update(scope="FULL_BFS" if complete else "MATCHED_PREFIX", states=states,
                           native_seconds=None if timed else _seconds(report.get("bfs_seconds")),
                           commit_seconds=commit, layer_sizes=list(sizes))
            if "loop_route" in attempt and not timed:
                attempt["loop_route_counter_boundary"] = (attempt["scope"], attempt["last_depth"])
            if "wide_sender_filter" in attempt and not timed:
                attempt["wide_sender_counter_boundary"] = (attempt["scope"], attempt["last_depth"])
            rank_memory = report.get("segment_memory_by_rank", ())
            if rank_memory and all(isinstance(rank, dict) for rank in rank_memory):
                pull_layers = _dense_pull_layers_by_rank(report, candidate)
                if (_XOR_PULL_ARM in product_domains
                        and candidate in (_XOR_PULL_ARM, _dense_pull_control(_XOR_PULL_ARM, candidates))):
                    shape = _dense_pull_push_shape(report, product_domain, action="xor",
                                                   allow_pull=candidate == _XOR_PULL_ARM and pull_layers is not None)
                    if shape is not None:
                        attempt["xor_push_shape"] = shape
                    if candidate == _XOR_PULL_ARM and shape is not None and pull_layers is not None:
                        attempt["xor_pull_exchange"] = _xor_pull_exchange(rank_memory)
                if (_MIXED_PULL_ARM in candidates
                        and candidate in (_MIXED_PULL_ARM, "ranked_dense_mixed_push", "ranked_dense_product")):
                    mixed_shape = _mixed_push_shape(
                        report, product_domain, allow_pull=candidate == _MIXED_PULL_ARM and pull_layers is not None,
                    )
                    if mixed_shape is not None:
                        attempt["mixed_push_shape"] = mixed_shape
                        attempt["dense_mixed_tail_policy"] = _dense_mixed_tail_policy(rank_memory)
                        if rank_memory and all(r.get("dense_mixed_next_request") is True for r in rank_memory):
                            attempt["dense_mixed_next_request"] = True
                if all(rank.get("dense_owner_adaptation_enabled") is True for rank in rank_memory):
                    attempt["dense_owner_adaptation_enabled"] = True
                depths = _dense_owner_migration_depths(rank_memory, len(sizes) - 1)
                if depths is None:
                    raise RuntimeError("EXECUTION_DENSE_OWNER_MIGRATION_MISMATCH")
                if depths:
                    attempt["dense_owner_migrated_at"] = depths[0]
                    attempt["dense_owner_migration_depths"] = depths
                if candidate in ("ranked_dense_adaptive", "ranked_dense_adaptive_control"):
                    pairs = _dense_owner_swap_pairs(rank_memory, depths)
                    if pairs is None or (candidate == "ranked_dense_adaptive_control" and pairs):
                        attempt["comparison_excluded"] = "DENSE_OWNER_SCHEDULE_NOT_VERIFIED"
                        continue
                    attempt["dense_owner_migration_pairs"] = pairs
                if candidate in (DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL,
                                 DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL):
                    pairs = _dense_owner_swap_pairs(rank_memory, depths)
                    if pairs is None or (candidate in (DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_JOINT_CONTROL) and pairs):
                        attempt["comparison_excluded"] = "DIRECT_RANK_PLAN_NOT_VERIFIED"
                        continue
                    attempt["dense_direct_owner_pairs"] = pairs
                if pull_layers is not None:
                    attempt["dense_pull_layers_by_rank"] = pull_layers
                    pull_depths = [rank.get("dense_first_pull_depth") for rank in rank_memory]
                    if any(depth is not None for depth in pull_depths):
                        if not all(type(depth) is int and 0 <= depth < len(sizes) and depth == pull_depths[0]
                                   for depth in pull_depths):
                            raise RuntimeError("EXECUTION_DENSE_PULL_DEPTH_MISMATCH")
                        attempt["dense_first_pull_depth"] = pull_depths[0]
                delegated = [rank.get("generation_delegated_parents_received") for rank in rank_memory]
                if all(type(value) is int and value >= 0 for value in delegated):
                    attempt["generation_delegated_parents_received_by_rank"] = delegated
                    first_delegated = [rank.get("generation_first_delegated_depth") for rank in rank_memory]
                    if any(delegated) and all(
                        type(depth) is int and 0 <= depth < len(sizes) if count else depth is None
                        for count, depth in zip(delegated, first_delegated)
                    ):
                        attempt["generation_first_delegated_depth"] = min(
                            depth for depth in first_delegated if depth is not None
                        )
                domains = [rank.get("bitmap_domain") for rank in rank_memory]
                sizes_bytes = [rank.get("bitmap_bytes") for rank in rank_memory]
                if all(type(domain) is int and domain > 0 for domain in domains) and all(
                        type(size) is int and size > 0 for size in sizes_bytes):
                    attempt["bitmap_domain_by_rank"] = domains
                    attempt["bitmap_plane_bytes_by_rank"] = sizes_bytes
            attempt.update(_observed_memory(report))
            if candidate in _DENSE_PULL_CONTROLS and not attempt.get("dense_pull_layers_by_rank"):
                # The pilot only exercised the paired push path. Timing noise
                # cannot establish that enabling pull helps this workload.
                attempt["comparison_excluded"] = "PULL_NOT_EXERCISED"
                continue
            reports[candidate] = attempt
            # A one-shot counts request has zero remaining traversal loss
            # once a publishable exact answer exists. It need not prove a
            # speed ordering. Preserve separate control requirements for
            # adapting, archiving, caching or rating a recipe.
            accept_counts = ready_counts if bounded_counts is None else bounded_counts
            if (accept_counts is not None and complete and not held_contract
                    and not attempt.get("comparison_excluded") and previous is None
                    and "external_trial" not in report and report.get("state_archive") is None
                    and _seconds(attempt.get("native_seconds"))
                    and (admission_only_execution_eligible(candidate) or candidate in DENSE_LAYOUT_CONTROLS)):
                pending = list(order[index + 1:])
                proposed = dict(evidence, scope="FULL_BFS", requested_result_contract="LAYER_COUNTS",
                                status="COMPLETION_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                                completed_candidate=candidate, completed_candidate_geometry=geometry,
                                completed_candidate_layer_sizes=list(sizes), matched_layer_sizes=list(sizes),
                                matched_depth=len(sizes)-1, matched_states=sum(sizes),
                                final_round_skipped="RETAINED_EXACT_COUNTS",
                                screening_deferred_candidates=pending,
                                pilot_value=dict(reason="ZERO_REMAINING_TRAVERSAL", selected=candidate,
                                                 remaining_bfs_seconds=0., avoided_round=pending))
                chosen, ready = finish(candidate, proposed)
                if chosen == candidate and accept_counts(ready):
                    return chosen, ready
            if (retained_screen is not None and complete and index + 1 < len(order)
                    and base in reports and len(reports) >= 2 and not leading
                    and not pressure_screen and not product_screen
                    and (not pull_cohort or remote_schedule and set(priority) <= reports.keys())
                    and all(r.get("scope") == "FULL_BFS" and r.get("layer_sizes") == list(sizes)
                            and not r.get("comparison_excluded") and r.get("native_seconds")
                            for r in reports.values())):
                # A confirmed, publishable answer has zero remaining execution
                # loss. No further observation can offset its own launch cost.
                from copy import deepcopy

                controls = _comparison_controls(candidates, excluded=excluded)
                timed = [reports[base], *(r for k, r in reports.items() if k != base)]
                if all(set(_comparison_group(r["candidate"], controls)) <= reports.keys() for r in timed):
                    trial_rows, snapshot = deepcopy((timed, evidence))
                    trial, decision = _choose_measured(preset, trial_rows, snapshot, stamps)
                    if (decision.get("status") == "MEASURED" and decision.get("scope") == "FULL_BFS"
                            and decision.get("timing_basis") == "native_seconds"
                            and len(decision.get("compared_seconds", {})) >= 2
                            and set(_comparison_group(trial, controls)) <= decision["compared_seconds"].keys()):
                        chosen, ready = finish(trial, decision)
                        ready.update(final_round_skipped="RETAINED_EXACT_COUNTS",
                                     screening_deferred_candidates=list(order[index + 1:]),
                                     pilot_value=dict(reason="ZERO_REMAINING_TRAVERSAL", selected=chosen,
                                                      remaining_bfs_seconds=0., avoided_round=list(order[index + 1:])))
                        if chosen == trial and retained_screen(ready):
                            return chosen, ready
            if (retry_direct and index == 1 and candidate == retry_direct and complete
                    and preset == "balanced" and not save_all_states and base == order[0] == "current"
                    and "external_trial" not in report and not attempt.get("comparison_excluded")
                    and attempt.get("scope") == "FULL_BFS" and attempt.get("rank_geometry")
                    and candidate not in _ADAPTATION_REQUIRES_CONTROL and base not in reports
                    and pilot_capacity_stop(evidence["attempts"][0])):
                # The reference could not finish. Keep the ordinary completion
                # checks below and make no speed claim for the untried variant.
                evidence["screening_stop"] = "COMPLETE_DIRECT_AFTER_CAPACITY_STOP"
                evidence["screening_deferred_candidates"] = list(order[index + 1:])
                break
            if adaptive_layout_screen and preset == "balanced" and not save_all_states and complete:
                if (product_screen and not index and not small_stop and attempt.get("mixed_push_shape")
                        and attempt.get("external_trial") == 0 and attempt.get("admitted_batches")
                        and attempt.get("admitted_queue_capacities") and states <= direct_domain):
                    # The iterator sees the updated tail only after the first
                    # real job exhausted the frontier. Keep the reference's
                    # reserved budget if any of these comparisons fail.
                    order[1:] = [*product_screen[1:], *(k for k in order if k not in product_screen)]
                if product_screen and candidate == product_screen[-1]:
                    lead = _complete_product_lead(evidence["attempts"], product_screen, direct_domain)
                    if lead:
                        selected, decision = _choose_measured(preset, list(reports.values()), dict(evidence), stamps)
                        if (selected == candidate and decision["status"] == "MEASURED"
                                and decision.get("scope") == "FULL_BFS"
                                and isinstance(decision.get("rank_prefilter_comparison"), dict)):
                            decision.update(completed_product_screen=lead, unmeasured_baseline=dict(
                                candidate=base, reason="DEFERRED_BY_DIRECT_COMPARISON"))
                            return finish(selected, decision)
                if leading and index == 0 and candidate == leading[0] and not small_stop:
                    order.remove(leading[1])
                    order.insert(1, leading[1])
                first_pair = bool(leading and index == 1 and candidate == leading[1] and base not in reports)
                cost = None
                if not any(k in reusable for k in order[index + 1:]):
                    cost = _launch_dominated_layout(reports, base, candidate, evidence, stamps,
                                                    domain_floor=portfolio_domain_floor, leading=first_pair)
                if cost is not None and first_pair:
                    selected, decision = _choose_measured(
                        preset, [reports[k] for k in leading], dict(evidence), stamps)
                    if (selected == candidate and decision["status"] == "MEASURED"
                            and decision.get("scope") == "FULL_BFS"):
                        decision.pop("speed_status", None)
                        decision.update(completed_layout_screen=cost,
                                        unmeasured_baseline=dict(candidate=base, reason="DEFERRED_BY_LAYOUT_COST"))
                        return finish(selected, decision)
                    cost = None
                if cost is not None:
                    evidence["completed_layout_screen"] = cost
                    break
            if small_stop:
                if held_contract:
                    evidence.update(pilot_result_contract=held_contract, requested_result_contract=held_contract)
                if small_stop in (_FAST_CAPACITY_COUNTS, _RESIDENT_CAPACITY_COUNTS, *_SHORT_DIRECT_RESULTS,
                        _SHORT_ARCHIVE, _RESIDENT_REFERENCE_ARCHIVE, _SHORT_EXTERNAL_COUNTS, _RETAINED_EXTERNAL_COUNTS, _SHORT_LOCAL_COUNTS):
                    evidence["completed_pilot_preset"] = preset
                evidence.update(status="SMALL_NATIVE_COMPLETE", scope="FULL_BFS", speed_status="UNVERIFIED",
                                completed_candidate=candidate, completed_candidate_geometry=geometry,
                                completed_candidate_layer_sizes=list(sizes), matched_layer_sizes=list(sizes),
                                final_round_skipped=small_stop)
                return finish(candidate)
    if resident_control is not None:
        # Timeout, refusal or insufficient matched evidence leaves the
        # independently admitted capacity proof and canonical plan intact.
        return finish(resident_best["candidate"])
    for candidate in archive_reductions.intersection(reports):
        attempt = reports[candidate]
        if (base in archive_reductions or not reports.get(base, {}).get("archive_pilot_output_verified")
                or not attempt["archive_pilot_output_verified"]):
            attempt["comparison_excluded"] = "REDUCED_GENERATOR_ARCHIVE_COMPARISON_UNVERIFIED"
            del reports[candidate]
    # Slow Push probes can time out even when several exact Pull programs
    # finish. Compare those programs on the full graph, retaining every
    # same-basis scalar and canonical control. Timeouts prove no speedup.
    if preset == "balanced" and not save_all_states:
        timeouts = {attempt["candidate"]: attempt["reason"] for attempt in evidence["attempts"]
                    if attempt["reason"] in _PILOT_TIMEOUTS and not attempt.get("comparison_excluded")}
        completed = [row for row in reports.values() if row["scope"] == "FULL_BFS"]
        if base in timeouts and completed and all(
            row["candidate"] in DENSE_COORDINATE_PULL_CONTROLS for row in completed
        ):
            pulls = [row for row in completed if row["states"] == dense_domains.get(row["candidate"])
                     and row["cyclic_phase_rank"].get("pull") and row.get("rank_geometry")
                     and row.get("admitted_batches") and row.get("admitted_queue_capacities")]
            missed = {}
            for row in pulls:
                key = row["candidate"]
                control = DENSE_COORDINATE_PULL_CONTROLS[key]
                if not DENSE_COORDINATE_RECIPES[key].grouped_pull and control in timeouts:
                    missed[key] = dict(candidate=control, reason=timeouts[control])
            anchor = next((row for row in pulls if row["candidate"] in missed
                           and row["candidate"] not in DENSE_LAYOUT_CONTROLS), None)
            if anchor is not None:
                baseline = dict(candidate=base, reason=timeouts[base])
                selected = anchor["candidate"]
                if len(pulls) > 1:
                    pulls.remove(anchor)
                    evidence.update(unmeasured_baseline=baseline, unmeasured_push_controls=missed,
                                    comparison_reference_scope="COMPLETED_PULL_ONLY")
                    selected, decision = _choose_measured(
                        preset, [anchor, *pulls], evidence, stamps, timed_out_pushes=missed,
                    )
                    if selected not in missed and decision["status"] == "MEASURED":
                        # Grouped won both against its actual scalar kernel
                        # and (for a changed basis) against canonical Pull.
                        return finish(selected, decision)
                return finish_completed(reports[selected], baseline, unmeasured_pull_control=missed[selected])
    if base not in reports:
        baseline_stop = next((
            attempt for attempt in evidence["attempts"]
            if attempt["candidate"] == base and (
                attempt["reason"] in _PILOT_TIMEOUTS
                or attempt.get("capacity_stop") is not None
                or attempt.get("archive_stop") is not None
            )
        ), None)
        if baseline_stop is not None or baseline_refusal:
            reason = (baseline_refusal or baseline_stop.get("capacity_stop")
                      or baseline_stop.get("archive_stop", "PILOT_DEADLINE"))
            unmeasured = {"candidate": base, "reason": reason}
            hard_capacity = bool(baseline_refusal or pilot_capacity_stop(baseline_stop))
            finished = [reports[key] for key in candidates
                        if key in reports and reports[key]["scope"] == "FULL_BFS"
                        and (key not in COLD_HISTORY_MEDIA or hard_capacity)]
            if len(finished) >= 2:
                # The first argument is the ordinary comparison reference.
                finished.sort(key=lambda row: row["candidate"] in _ADAPTATION_REQUIRES_CONTROL
                              or row["candidate"] in DENSE_COLOR_CONTROLS)
                selected, decision = _choose_measured(preset, finished, evidence, stamps)
                if decision["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}:
                    decision["unmeasured_baseline"] = unmeasured
                    return finish(selected, decision)
            finished = [row for row in finished if row["candidate"] not in _ADAPTATION_REQUIRES_CONTROL]
            if finished:
                fastest = min(finished, key=lambda row: row["native_seconds"] or float("inf"))
                return finish_completed(fastest, unmeasured)
            cold = max((attempt for attempt in evidence["attempts"]
                        if attempt["candidate"] in COLD_HISTORY_MEDIA and attempt["candidate"] in runnable
                        and "cold_history_layer_sizes" in attempt), key=lambda row: row["last_depth"], default=None)
            if (hard_capacity and cold is not None
                    and cold["last_depth"] > max(
                        (attempt.get("last_depth", -1) for attempt in evidence["attempts"] if attempt is not cold),
                        default=-1,
                    )):
                evidence.update(status="CAPACITY_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                                unmeasured_baseline=unmeasured, cold_history_committed_depth=cold["last_depth"],
                                cold_history_layer_sizes=cold["cold_history_layer_sizes"])
                _bind_selected_pilot(evidence, cold)
                return finish(cold["candidate"])
            resource_checkpoints = [row for row in evidence["attempts"] if "resource_checkpoint_layer_sizes" in row]
            if baseline_stop is not None and (
                baseline_stop.get("capacity_stop") in _HASH_CAPACITY_STOPS.values()
                or resource_checkpoints and baseline_stop.get("capacity_stop") in _COLD_STORAGE_LIMITS.values()
            ):
                excluded_controls = {"hash_generation_adaptive", DENSE_OWNER_ARM, *WIDE_SENDER_FILTER_CONTROLS,
                                     *_DENSE_PULL_CONTROLS}
                if not resource_checkpoints:
                    excluded_controls.update(COLD_HISTORY_MEDIA)
                # Prefer completion or a live checkpoint over a resource-capped plan.
                # Coverage must extend the refused arm in every case.
                alternatives = [row for row in evidence["attempts"] if row["candidate"] in runnable
                                and row["candidate"] not in excluded_controls]
                alternatives.extend(resource_checkpoints)
                recovery = _recover_capacity(baseline_stop, alternatives, preferred=fallback)
                if recovery is not None:
                    alternative, coverage = recovery
                    evidence.update(status="CAPACITY_FALLBACK_UNVERIFIED", speed_status="UNVERIFIED",
                                    unmeasured_baseline=unmeasured, capacity_recovery=coverage)
                    _bind_selected_pilot(evidence, alternative)
                    return finish(coverage["candidate"])
        if baseline_refusal:
            evidence["baseline_refusal"] = baseline_refusal
            admitted_runnable = {candidate for candidate in runnable if admission_only_execution_eligible(candidate)}
            admitted_runnable.difference_update(key for key in COLD_HISTORY_MEDIA
                                                if not (admitted_fallback and fallback == key))
            if admitted_runnable or admitted_fallback:
                evidence.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
                if fallback not in admitted_runnable and admitted_runnable:
                    fallback = next(candidate for candidate in candidates if candidate in admitted_runnable)
        return finish()
    comparable = [reports[key] for key in candidates if key in reports]
    if preset == "balanced":
        reference = reports[base]
        lower_bound = reference["commit_seconds"]
        if reference["reason"] in _TIME_REASONS and lower_bound is not None:
            # A full run can beat the elapsed reference without prefix stamps.
            # Keep plans that require stronger evidence on the usual path.
            scoped = {arm for arm, _ in _matched_controls(candidates)} | {
                *_DENSE_PULL_CONTROLS, *COLD_HISTORY_MEDIA, LOOP_FREE_HASH_ARM,
            } | archive_reductions
            faster = [row for row in comparable if row["scope"] == "FULL_BFS"
                      and base not in scoped and row["candidate"] not in scoped
                      and row["native_seconds"] is not None and row["native_seconds"] < lower_bound]
            # A dependent plan may beat the bound even when its own
            # standalone control does not. Compare the whole family first.
            # Only the measured winner must beat the timed reference.
            controls = faster
            if not faster and (evidence.get("screening_stop") == "COMPLETE_MIXED_FAMILY"
                               or evidence.get("completed_layout_screen")):
                controls = [row for row in comparable if row["scope"] == "FULL_BFS"
                            and base not in scoped and row["candidate"] not in scoped
                            and row["native_seconds"] is not None]
            if controls:
                fastest = min(controls, key=lambda row: row["native_seconds"])
                unmeasured = {"candidate": base, "reason": reference["reason"]}
                # The elapsed reference is only a lower bound. Among fully
                # completed trials we can still verify each layout, filter
                # and transfer against its own measured control. Start with
                # a standalone plan. It is not necessarily the winner.
                finished = [fastest, *(row for row in comparable
                                      if row is not fastest and row["scope"] == "FULL_BFS"
                                      and row["native_seconds"] is not None
                                      and row["candidate"] not in COLD_HISTORY_MEDIA
                                      and row["candidate"] not in archive_reductions
                                      and row["candidate"] != LOOP_FREE_HASH_ARM)]
                if len(finished) > 1:
                    selected, decision = _choose_measured(preset, [dict(row) for row in finished], dict(evidence), stamps)
                    if decision["status"] == "MEASURED" and reports[selected]["native_seconds"] < lower_bound:
                        decision.pop("speed_status", None)
                        decision.update(unmeasured_baseline=unmeasured, completed_faster_than_reference={
                            "reference_committed_depth": reference["last_depth"],
                            "reference_seconds_lower_bound": lower_bound,
                            "completed_native_seconds": reports[selected]["native_seconds"],
                            "complete_control": fastest["candidate"],
                        })
                        return finish(selected, decision)
                if faster:
                    return finish_completed(fastest, unmeasured, completed_faster_than_reference={
                        "reference_committed_depth": reference["last_depth"],
                        "reference_seconds_lower_bound": lower_bound,
                        "completed_native_seconds": fastest["native_seconds"],
                    })
        comparable = _align_balanced_prefixes(comparable, stamps)
    selected, decision = _choose_measured(preset, comparable, evidence, stamps)
    if preset == "balanced" and decision.get("scope") == "MATCHED_PREFIX":
        layers = decision.get("matched_layer_sizes") or []
        last = len(layers) - 1
        mid = last // 2
        # Two disjoint durations need three timestamps. Neither duration
        # requires an additional difference within its phase.
        if 0 < mid < last:
            # Keep raw wall cost but condition only on the shared prefix.
            for row in decision["attempts"]:
                key = row["candidate"]
                ts = stamps.get(key)
                if (key in decision.get("compared_seconds", {}) and ts and len(ts) > last
                        and row.get("layer_sizes", [])[:last + 1] == layers):
                    row["matched_commit_blocks"] = [ts[mid] - ts[0], ts[last] - ts[mid]]
    if (preset == "balanced" and decision.get("scope") == "MATCHED_PREFIX"
            and decision.get("status") == "MEASURED" and not save_all_states and not admitted_fallback):
        keys = decision["compared_candidates"]
        # A paid prefix is not a retained traversal. Switch only between
        # already admitted independent launches on the identical work.
        # The same startup-versus-suffix tradeoff exists with pinned
        # devices. Never relax a dependent treatment's control contract.
        if all(admission_only_execution_eligible(k) and k in reports for k in keys):
            from .experiment_design import replay_choice
            remaining = deadline - monotonic()
            bounds = [reports[k]["fixed_domain"]["domain"] for k in keys
                      if type((reports[k].get("fixed_domain") or {}).get("domain")) is int]
            if portfolio_domain_floor is not None:
                bounds.append(portfolio_domain_floor)
            bound = min(bounds, default=None)
            replay = replay_choice(reports, stamps, keys, selected, remaining, domain=bound)
            if replay:
                decision["production_replay"] = replay
                selected = decision["balanced_reference"] = replay["selected"]
                # The later capacity fallback may require a fully allocated
                # domain. Recompute regret over that feasible set alone.
                fixed = [k for k in keys if reports[k].get("fixed_domain")]
                if selected not in fixed and len(fixed) > 1:
                    incumbent = min(fixed, key=decision["compared_seconds"].get)
                    decision["allocated_replay"] = replay_choice(
                        reports, stamps, fixed, incumbent, remaining, domain=bound)
    if admitted_fallback and decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE"}:
        decision.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    if decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE", "ADMISSION_ONLY_UNVERIFIED"}:
        selected = fallback
    else:
        decision.pop("speed_status", None)
    return finish(selected, decision)

def order_execution_candidates(candidates, rotations, *, preset="balanced", live_domains=None):
    """Keep the comparison reference and give different execution strategies pilot time."""
    candidates = list(dict.fromkeys(candidates))
    if LOCAL_DIRECT_RANK_ARM not in candidates:
        candidates = [candidate for candidate in candidates if candidate not in LOCAL_PULL_ARMS]
    for adaptive in DENSE_GENERATION_ARMS:
        if adaptive in candidates and _dense_generation_control(adaptive, candidates) not in candidates:
            candidates.remove(adaptive)
    for adaptive, control in ((DENSE_OWNER_ARM, DENSE_OWNER_CONTROL),
                              (DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL),
                              (DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL)):
        if adaptive in candidates and control not in candidates:
            candidates.remove(adaptive)
    for adaptive, control in WIDE_SENDER_FILTER_CONTROLS.items():
        if adaptive in candidates and control not in candidates:
            candidates.remove(adaptive)
    carousel_control = compact_carousel_control(candidates) if COMPACT_CAROUSEL_ARM in candidates else None
    if preset == "maxmemory" and carousel_control != BALANCED_COMPACT_CONTROL_ARM:
        carousel_control = None
    if carousel_control is None and COMPACT_CAROUSEL_ARM in candidates:
        candidates.remove(COMPACT_CAROUSEL_ARM)
    if DENSE_MIXED_INTERVAL_ARM in candidates and DENSE_MIXED_INTERVAL_CONTROL not in candidates:
        candidates.remove(DENSE_MIXED_INTERVAL_ARM)
        if DENSE_INTERVAL_GENERATION_ARM in candidates:
            candidates.remove(DENSE_INTERVAL_GENERATION_ARM)
    # Keep catalogue construction independent of the cost of an experiment.
    # Only precedence implied by an actual comparison belongs here. The
    # screen knows the available slots, live admission and measured costs.
    controls = _comparison_controls(candidates)
    available = set(candidates)
    ordered = dict.fromkeys(candidates[:1])
    for arm in candidates:
        for key in _comparison_group(arm, controls):
            if key in available:
                ordered.setdefault(key, None)
    return list(ordered)



def execution_trial_bound(candidates, preset, external_candidates, *, certified_pilot_depth=None, may_certify=False):
    """Allocate collective sequence numbers, never a quota for optional measurements.

    Each remote candidate occurs at most once in the screen and once in
    the follow-up. Local completion/restart work uses no collectives.
    """
    ordered = tuple(dict.fromkeys(candidates))
    external = set(ordered).intersection(external_candidates)
    extend = may_certify and len(ordered) > 1
    rounds = 2 if extend or _needs_screen(ordered, _comparison_controls(ordered), certified_pilot_depth) else 1
    return len(external) * rounds


def _needs_screen(candidates, controls, certified):
    if len(candidates) < 2:
        return False
    # A single indivisible comparison has no shortlist decision. Spend
    # its time once unless a certified work curve permits an extension.
    if certified is not None:
        return True
    return not any({candidates[0], *_comparison_group(key, controls)} >= set(candidates)
                   for key in candidates)


def _certified_cold_depth(sizes, cap):
    """Minimax multiplicative exposure before observing any native price.

    For a committed prefix d let C(d) = setup + barrier*d + rate*W(d).
    W counts expanded parents, including repeated labels through the
    common rate. With unknown nonnegative coefficients and unknown
    feasible depth in [lo, hi], the worst cost ratio in either direction
    is attained at an endpoint and on a single term. Setup gives 1.
    This is a scale-free scheduling loss, not a traversal-time prediction.
    Observed replay costs take over after the first real measurement.
    """
    from fractions import Fraction
    from itertools import accumulate

    hi = min(len(sizes), cap)
    lo = min(_PAIRED_OBSERVATIONS, hi)
    if lo == hi:
        return hi
    work = (0, *accumulate(sizes[:hi]))
    if work[lo] <= 0 or any(n <= 0 for n in sizes[:hi]):
        raise ValueError("INVALID_CERTIFIED_WORK_CURVE")

    def exposure(d):
        return max(Fraction(d, lo), Fraction(hi, d),
                   Fraction(work[d], work[lo]), Fraction(work[hi], work[d]))

    return min(range(lo, hi + 1), key=exposure)


def _uncertain_work_depth(sizes, degree, cap, domain=None, *, horizon=None):
    """Minimize a worst-case relative cost bound before the first timing.

    With f[i+1] <= degree * f[i], let W(d) count expanded parents
    through d barriers. A nonnegative combination of fixed setup, barriers
    and parent work has a cost ratio bounded by the largest term ratio.
    The unknown useful comparison extends from the identifiable minimum
    to the last observable commit in one record. A smaller pilot cap
    restricts the *action*, not the possible size of the production job.
    A rank box limits width, it does not identify a distance curve.
    """
    from fractions import Fraction
    from itertools import accumulate

    lo = min(cap, _PAIRED_OBSERVATIONS)
    if lo == cap:
        return cap
    permitted = cap
    if horizon is not None:
        if type(horizon) is not int or horizon < cap:
            raise ValueError("INVALID_OBSERVATION_HORIZON")
        cap = horizon
    known = tuple(sizes[:cap])
    work = (0, *accumulate(known))
    if not known or any(type(n) is not int or n <= 0 for n in known) or degree <= 0:
        raise ValueError("INVALID_PREFIX_WORK")
    # The first unknown layer is bounded by all labeled successes.
    # A terminated graph has zero further work, which can only reduce
    # the upper envelope. No branching-rate estimate is needed.
    limit = domain if type(domain) is int and domain >= work[-1] else None
    high = list(work)
    wave = known[-1]
    while len(high) <= cap:
        wave *= degree
        nxt = high[-1] + wave
        high.append(nxt if limit is None else min(nxt, limit))
    def work_ratio(start, end):
        """Upper envelope of W(end)/W(start) on the SAME continuation."""
        if start == end:
            return Fraction(1)
        if start <= len(known):
            return Fraction(high[end], work[start])
        # x is the unknown part of W(start). A last frontier of y
        # requires at least a*y parents in that part and permits at most
        # b*y later parents. The ratio is therefore bounded by both
        # high[end]/(known_work+x) and 1+(b/a)*x/(known_work+x).
        # The first decreases and the second increases. Their crossing,
        # clipped to the feasible interval, gives an upper bound even
        # when the crossing is not an integer.
        missing = start - len(known)
        if degree == 1:
            a, b = missing, end - start
        else:
            a = Fraction(degree**missing-1, (degree-1)*degree**(missing-1))
            b = degree * (degree**(end-start)-1)//(degree-1)
        slope = Fraction(b, a)
        x = min(high[start]-work[-1], (high[end]-work[-1]) / (1+slope))
        return 1 + slope*x / (work[-1]+x)

    def exposure(d):
        return max(Fraction(d, lo), Fraction(cap, d), work_ratio(lo, d), work_ratio(d, cap))

    return min(range(lo, permitted+1), key=exposure)


def _cold_horizon(prefix, domain):
    """Bound expansion count, including the last nonempty frontier.

    A nonempty unseen layer consumes at least one not-yet-seen state.
    A diameter bound D permits source layers 0 through D inclusive.
    The checkpoint ABI is a record limit, not an estimate of either.
    """
    sizes = prefix.get("layer_sizes") or ()
    seen = sum(sizes)
    horizon = _PILOT_DEPTH
    if prefix.get("stop") == "EXHAUSTED" and sizes:
        return min(horizon, len(sizes)), seen
    states = prefix.get("certified_reachable_states")
    bounds = [n for n in (states, domain) if type(n) is int and n >= max(1, seen)]
    ceiling = min(bounds, default=None)
    if ceiling is not None:
        horizon = min(horizon, len(sizes) + ceiling - seen)
    layers = prefix.get("certified_layer_count")
    if type(layers) is int and layers >= max(1, len(sizes)):
        horizon = min(horizon, layers)
    diameter = prefix.get("certified_diameter_bound")
    if type(diameter) is int and diameter >= max(0, len(sizes)-1):
        horizon = min(horizon, diameter + 1)
    return horizon, ceiling


def _observation_depth(prefix, cap, *, degree=None, domain=None):
    """Set a cold observation boundary without assuming a rate per vertex.

    Use the work already available. For an exact curve, split the total
    expansion cost under a constant per-input rate at its work median.
    With a generator count, use the envelope of all continuations.
    A legacy caller without that count only supplies one observed block;
    reserve a second equally long block to estimate a change in pace.
    """
    sizes = prefix.get("layer_sizes") or ()
    horizon, ceiling = _cold_horizon(prefix, domain)
    cap = min(cap, horizon)
    if sizes and prefix.get("stop") != "EXHAUSTED" and degree is not None:
        return _uncertain_work_depth(sizes, degree, cap, ceiling, horizon=horizon)
    if not sizes or len(sizes) == 1 and prefix.get("stop") != "EXHAUSTED":
        return cap
    minimum = _PAIRED_OBSERVATIONS
    if prefix.get("stop") == "EXHAUSTED":
        total = sum(sizes)
        left = 0
        for depth, count in enumerate(sizes, 1):
            left += count
            if left >= total - left:
                return min(len(sizes), cap, max(minimum, depth))
    return min(cap, max(minimum, 2 * (len(sizes) - 1)))


def _matched_opening(base, attempted, controls, reports):
    """Has the actual prefix paid for a complete comparison yet?"""
    reference = reports.get(base)
    if not reference or reference.get("scope") != "MATCHED_PREFIX" or not reference.get("layer_sizes"):
        return False
    matched = {key for key, row in reports.items()
               if row.get("scope") == "MATCHED_PREFIX" and row.get("layer_sizes") == reference["layer_sizes"]
               and not any(row.get(k) for k in ("capacity_stop", "comparison_excluded", "admission",
                                                "external_trial_failure", "reused_full_pilot"))}
    required = {control for key in attempted for control in _comparison_group(key, controls)
                if control != key}
    return base in matched and len(matched) > 1 and required <= matched


def _screen_width(candidates, controls, preset, speed_probe=None):
    """Size one intact comparison before any launch price is observable."""
    if not candidates:
        return 0
    reference = {candidates[0]}
    if preset == "maxmemory":
        # Capacity is relative to the fastest admissible reference.
        # Leave room for a separate speed witness as well as the low peak.
        reference.add(speed_probe or next((key for key in candidates[1:] if not controls.get(key)),
                                          candidates[0]))
    return max((len(reference | group) for key in candidates
                if (group := set(_comparison_group(key, controls))) <= set(candidates)),
               default=len(reference))


def _complete_overheads(screen):
    prices = []
    for row in screen["attempts"]:
        if (row.get("scope") != "FULL_BFS" or row.get("reused_full_pilot") or row.get("comparison_excluded")
                or row.get("layer_sizes") != screen.get("matched_layer_sizes")
                or row["candidate"] not in screen.get("compared_seconds", {})):
            continue
        wall = _seconds(row.get("wall_seconds"))
        native = _seconds(row.get("native_seconds"))
        if not native or not wall or wall < native:
            return []
        prices.append(wall - native)
    return prices


def _replay_opportunity(rows, domains, *, winner=None, matched=None, stamps=None):
    """Time a new production pass might avoid, conditional on observed pace.

    A prefix of d commits has expanded W inputs. A domain D permits at
    most D-W further inputs and D-seen+1 commits, including exhaustion.
    For nonnegative per-layer and per-input costs, scaling by the larger
    ratio covers every mixture at unchanged prices. Allow both the whole
    prefix and a reset to its second block. This is a scheduling forecast,
    never evidence that the domain is reachable or that rates persist.
    """
    if not domains or len(rows) < 2:
        return None
    sizes = matched or rows[0].get("layer_sizes")
    if (not sizes or len(sizes) < 3 or any(type(n) is not int or n <= 0 for n in sizes)
            or any(r.get("scope") != "MATCHED_PREFIX" or r.get("layer_sizes") != sizes
                   or r.get("reason") not in ("PROFILE_LAYER_LIMIT", "LAYER_CAPACITY_LIMIT")
                   or not _seconds(r.get("wall_seconds"))
                   or any(r.get(k) for k in ("capacity_stop", "comparison_excluded", "external_trial_failure",
                                             "admission", "reused_full_pilot")) for r in rows)):
        return None
    depth = len(sizes) - 1
    mid = depth // 2
    expanded = sum(sizes[:-1])
    seen = expanded + sizes[-1]
    forecasts = []
    for row in rows:
        key = row["candidate"]
        domain = domains.get(key)
        if (winner is not None and key != winner) or type(domain) is not int or domain < seen:
            continue
        blocks = row.get("matched_commit_blocks")
        if stamps is not None:
            ts = stamps.get(key)
            if not ts or len(ts) != len(sizes):
                continue
            blocks = (ts[mid] - ts[0], ts[-1] - ts[mid])
        if not blocks or len(blocks) != 2 or not all(_seconds(t) for t in blocks):
            continue
        wall = row["wall_seconds"]
        if sum(blocks) > wall:
            continue
        pending = domain - expanded
        levels = domain - seen + 1
        try:
            pooled = sum(blocks) * max(pending / expanded, levels / depth)
            reset = blocks[-1] * max(pending / sum(sizes[mid:-1]), levels / (depth - mid))
        except OverflowError:
            continue
        forecast = wall + max(pooled, reset)
        if isfinite(forecast):
            forecasts.append((forecast, key, domain, pooled, reset))
    if not forecasts:
        return None
    forecast, key, domain, pooled, reset = min(forecasts)
    price = min(r["wall_seconds"] for r in rows)
    return dict(model="CONDITIONAL_FULL_DOMAIN", anchor=key, expanded=expanded, domain=domain,
                suffix_seconds=[pooled, reset], avoidable_seconds=forecast, low_wall_seconds=price)


def _coarser_owners(before, width, program):
    """A coarsening preserves every formerly local transition in rank space.

    This concerns logical crossings only. Batching, link traffic and time
    still require measurements. Never move a boundary to claim a merge.
    """
    if not before or not 0 < width < len(before):
        return None
    if any(type(v) is not int or v <= u for u, v in zip((0, *before), before)):
        return None
    if width == 1:
        return (before[-1],)
    if not program:
        return None
    if "owner_ends" in program:
        ends = tuple(program["owner_ends"])
    elif (program.get("orbit_kind", "rotation") == "rotation"
          and program.get("rotation_full_domain") is True
          and program.get("rank_domain") == before[-1] * program.get("n", 0)):
        ends = tuple(i * before[-1] // width for i in range(1, width + 1))
    else:
        return None
    if (len(ends) != width or ends[-1] != before[-1] or not set(ends) < set(before)
            or any(v <= u for u, v in zip((0, *ends), ends))):
        return None
    return ends


def _retained_span(before, original, ends, devices):
    """Domain rows assigned to the same physical device in both plans.

    This is a control for the placement intervention. A cold replay does
    not transfer the previous frontier and has no implied migration cost.
    """
    previous = {d: (start, end) for d, start, end in zip(original, (0, *before), before)}
    return sum(max(0, min(end, previous[d][1]) - max(start, previous[d][0]))
               for d, start, end in zip(devices, (0, *ends), ends))


def _merge_design(before, alternatives, *, peer_bytes=None, sent_bytes=None, last_peer_bytes=None):
    """Minimax regret among candidate experiments, never a speed ranking.

    Express both losses relative to the measured partition. Under a
    uniform full-domain scan the parallel load is the largest owner span
    divided by the previous peak. In a purely crossing-limited model,
    consider the observed payload mix if it is available and consistent.
    Otherwise allow any distribution over the old rank pairs.
    A retained boundary missing in a competing cut gives regret one:
    concentrate all mass on its two adjacent old owners. Otherwise every
    crossing retained here is retained by every competitor, giving zero.
    With measured pairs also consider the busiest sender and receiver.
    For any nonnegative mixture normalized at the source, worst regret
    occurs at an endpoint. No prior on bottlenecks or link rates is used.
    """
    def peak(ends):
        return max(b-a for a, b in zip((0, *ends), ends))

    baseline = peak(before)
    spans = {ends: peak(ends) for ends in alternatives}
    minimum = min(spans.values())
    common = set.intersection(*(set(ends) for ends in spans))
    payload, recent = {}, {}
    from fractions import Fraction
    port_models = {}
    world = len(before)
    last_total = 0
    if (type(sent_bytes) is int and sent_bytes > 0
            and isinstance(peer_bytes, list) and len(peer_bytes) == world
            and all(isinstance(row, list) and len(row) == world and row[i] == 0
                    and all(type(x) is int and x >= 0 for x in row)
                    for i, row in enumerate(peer_bytes))
            and sum(map(sum, peer_bytes)) == sent_bytes):
        # Exact reclassification of observed payload endpoints only.
        # Changed batching and different future frontiers can change traffic.
        from bisect import bisect_left
        if (isinstance(last_peer_bytes, list) and len(last_peer_bytes) == world
                and all(isinstance(row, list) and len(row) == world
                        and all(type(x) is int and 0 <= x <= peer_bytes[i][j] for j, x in enumerate(row))
                        for i, row in enumerate(last_peer_bytes))):
            last_total = sum(map(sum, last_peer_bytes))
        # A shared bus, independent injection ports and independent
        # receive ports are distinct limiting cases. Normalize each by
        # the measured source load in that same model and time window.
        def project(matrix, totals, window):
            tx, rx = {}, {}
            for ends in spans:
                owner = [bisect_left(ends, end) for end in before]
                sent, received = [0]*len(ends), [0]*len(ends)
                for i, row in enumerate(matrix):
                    for j, value in enumerate(row):
                        if owner[i] != owner[j]:
                            sent[owner[i]] += value
                            received[owner[j]] += value
                totals[ends] = sum(sent)
                tx[ends], rx[ends] = max(sent), max(received)
            port_models[window + "_tx"] = max(map(sum, matrix)), tx
            port_models[window + "_rx"] = max(map(sum, zip(*matrix))), rx

        project(peer_bytes, payload, "prefix")
        if last_total:
            project(last_peer_bytes, recent, "last")

    models = dict(port_models)
    if payload:
        models["prefix_total"] = sent_bytes, payload
    if recent:
        models["last_total"] = last_total, recent
    minima = {name: min(loads.values()) for name, (_, loads) in models.items()}

    def regret(ends):
        worst = Fraction(spans[ends] - minimum, baseline)
        if not models:
            return max(worst, int(not common.issuperset(ends)))
        return max(worst, *(Fraction(loads[ends] - minima[name], reference)
                            for name, (reference, loads) in models.items()))

    chosen = min(spans, key=lambda ends: (regret(ends), -alternatives[ends][0]))
    return chosen, dict(model="CONDITIONAL_MERGE_MINIMAX", source_peak=baseline,
                        crossing_model="OBSERVED_PAIR_MIX" if payload else "UNKNOWN_PAIR_MIX",
                        last_expansion_bytes=last_total if recent else None,
                        options=[dict(ends=list(ends), peak=span, retained_span=alternatives[ends][0],
                                      reclassified_remote_bytes=payload.get(ends),
                                      last_reclassified_remote_bytes=recent.get(ends),
                                      peak_port_bytes={k: loads[ends] for k, (_, loads) in port_models.items()},
                                      worst_relative_regret=float(regret(ends)),
                                      exposed_cut=not common.issuperset(ends))
                                 for ends, span in spans.items()])


def _staging_design(before, ends, alternatives, groups, report, design, peer_snapshot):
    """Choose a physical witness for a logical merge, without inferring rates."""
    from bisect import bisect_left
    from fractions import Fraction

    if (len(alternatives) < 2 or len(ends) < 2 or peer_snapshot is None
            or design["crossing_model"] != "OBSERVED_PAIR_MIX"):
        return None
    owner = [bisect_left(ends, end) for end in before]
    traffic = {}
    for name in ("peer_bytes", "last_peer_bytes"):
        if name == "last_peer_bytes" and not design["last_expansion_bytes"]:
            continue
        flows = {}
        for i, row in enumerate(report[name]):
            for j, value in enumerate(row):
                if value and owner[i] != owner[j]:
                    pair = owner[i], owner[j]
                    flows[pair] = flows.get(pair, 0) + value
        if flows:
            traffic[name] = flows
    if not traffic:
        return None
    edges = peer_snapshot()
    if not edges:
        return None
    costs = {}
    for retained, key in alternatives:
        devices = groups[key][1]
        def staged(i, j):
            # peer_topology checks access from the receiving device.
            # exchange_tiles uses one bidirectional mode for both streams.
            direct = edges[devices[j], devices[i]]
            if len(devices) == 2:
                direct = direct and edges[devices[i], devices[j]]
            return not direct
        try:
            costs[key] = {name: sum(n for (i, j), n in flows.items() if staged(i, j))
                          for name, flows in traffic.items()}
        except KeyError:
            return None
    best = {name: min(row[name] for row in costs.values()) for name in traffic}
    totals = {name: sum(flows.values()) for name, flows in traffic.items()}

    def loss(option):
        retained, key = option
        return max(Fraction(costs[key][n] - best[n], totals[n]) for n in traffic), -retained

    retained, key = min(alternatives, key=loss)
    design["physical_witness"] = dict(model="CONDITIONAL_HOST_STAGING", candidate=key,
                                      staged_payload_bytes=costs[key], crossing_bytes=totals,
                                      minimum_staged_bytes=best, alternatives=len(costs),
                                      retained_span=retained)
    return key


def _charge_merge_search(offer, elapsed):
    """One search and one replay, both priced against a single incumbent.

    Before knowing the winner the most expensive measured prefix could
    consume the entire search window. Reserve its replay at the same price.
    Repricing may change the envelope but never refunds prior experiments.
    """
    ceiling = offer["budget_seconds"]
    offer.update(search_ceiling_seconds=ceiling, search_elapsed_seconds=elapsed,
                 budget_seconds=max(0., ceiling - elapsed))
    return offer["budget_seconds"] > 0


def _exchange_contrast(pending, sources, groups, attempts, reports, stamps, controls, domain, seconds,
                       *, programs=None, matched=None, peer_snapshot=None, prices=None, trial_limit=None):
    """Price a strict coarsening of a measured placement with positive traffic.

    No timing distribution is identified for a new worker set. Estimate only
    the incumbent's remaining replay from its own committed intervals. For
    a nonproductive observation both the trial and a fresh production call
    must pay for the same prefix. Even a free suffix cannot recover more.
    This is a conditional acquisition ceiling, not a predicted speedup.
    """
    from .experiment_design import _timed, replay_choice

    if not sources or not groups or seconds <= 0:
        return None
    attempted = {row["candidate"] for row in attempts}
    programs = programs or {}
    # Any actually measured member of a program family can be the
    # anchor, including a subset picked by the opening design.
    observations = {}
    measured_cuts = set()
    for key, row in reports.items():
        if (matched is not None and row.get("layer_sizes") != matched
                or row.get("scope") != "MATCHED_PREFIX" or row.get("comparison_excluded")
                or row.get("capacity_stop") or not row.get("fixed_domain")):
            continue
        family = sources.get(key, key)
        before = tuple(row["fixed_domain"].get("owner_ends") or ())
        measured_cuts.add((family, before))
        devices = (row.get("orbit_execution") or {}).get("devices") or ()
        if (len(before) == len(devices) and row.get("sent_bytes", 0) > 0
                and _timed(row, stamps.get(key))):
            observations.setdefault(family, []).append((key, before, set(devices)))
    choices, witnesses = {}, {}
    for k in pending:
        family = sources.get(k)
        if family not in observations or k in attempted or controls.get(k) or k not in groups:
            continue
        devices = groups[k][1]
        for source, before, observed in observations[family]:
            if not set(devices) <= observed:
                continue
            ends = _coarser_owners(before, len(devices), programs.get(k))
            # Skip an already observed logical merge before comparing
            # other cuts. This experiment tests locality, not device speed.
            if not ends or (family, ends) in measured_cuts:
                continue
            # Identical logical partitions share this contrast only.
            # Device-specific observations remain separate in replay_choice.
            original = reports[source]["orbit_execution"]["devices"]
            retained = _retained_span(before, original, ends, devices)
            witnesses.setdefault((source, ends), []).append((retained, k))
            options = choices.setdefault(source, {})
            if ends not in options or retained > options[ends][0]:
                options[ends] = (retained, k)
    if not choices:
        return None
    # Use the same conditional posterior as the execution choice. A
    # constant per-layer cost cannot be extrapolated as per-input work.
    # Price only observed peers covering exactly the same committed layers.
    bounds = [reports[k]["fixed_domain"]["domain"] for k in choices]
    if domain is not None:
        bounds.append(domain)
    sizes = reports[next(iter(choices))].get("layer_sizes")
    eligible = [k for k, row in reports.items() if row.get("layer_sizes") == sizes
                and _timed(row, stamps.get(k))]
    sources_seen = [k for k in eligible if k in choices]
    if not sources_seen:
        return None
    incumbent = min(sources_seen, key=lambda k: reports[k]["wall_seconds"])
    replay = replay_choice(reports, stamps, eligible, incumbent, seconds, domain=min(bounds))
    if not replay:
        return None
    leader = replay["selected"]
    if leader not in choices:
        return None
    # A probe followed by a replay of the same prefix must break even
    # even in the cheapest plausible continuation of the incumbent.
    low, high = replay["replay_ranges_seconds"][leader]
    cap = low / 2
    if cap <= 0 or not isfinite(cap):
        return None
    before = tuple(reports[leader]["fixed_domain"]["owner_ends"])
    # Compare all supported interventions before collapsing equal cuts
    # to a topology witness. Unobserved devices have no inferred rate.
    from .experiment_design import placement_value
    if trial_limit is not None:
        cap = min(cap, trial_limit)
    if cap <= 0:
        return None
    priced, cold = {}, {}
    for ends in choices[leader]:
        for retained, key in witnesses[leader, ends]:
            value = (placement_value(leader, key, ends, groups, sources, reports, stamps,
                                     reports[leader]["fixed_domain"]["domain"], cap)
                     if len(eligible) >= 3 else None)
            if value is None:
                cold.setdefault(ends, []).append((retained, key))
                continue
            if prices is not None:
                prices.append(dict(candidate=key, **value))
            if value["probe"]:
                priced[key] = (ends, value)
    if priced:
        candidate = max(priced, key=lambda k: priced[k][1]["net_range_seconds"][0])
        ends, value = priced[candidate]
        cap = value["budget_seconds"]
        design = dict(model=value["model"], net_range_seconds=value["net_range_seconds"])
        rate = "MATCHED_PLACEMENT_RATIO"
    elif cold:
        options = {ends: max(rows, key=lambda row: row[0]) for ends, rows in cold.items()}
        ends, design = _merge_design(before, options, peer_bytes=reports[leader].get("peer_bytes"),
                                     sent_bytes=reports[leader]["sent_bytes"],
                                     last_peer_bytes=reports[leader].get("last_peer_bytes"))
        witness = _staging_design(before, ends, cold[ends], groups, reports[leader], design, peer_snapshot)
        candidate = witness or options[ends][1]
        rate = "UNOBSERVED"
    else:
        return None
    return dict(candidate=candidate, source=leader, budget_seconds=cap,
                source_sent_bytes=reports[leader]["sent_bytes"], proposed_owner_ends=list(ends),
                merge_design=design,
                replay_seconds=low, remaining_inputs=replay.get("remaining_inputs"),
                layer_model=replay.get("layer_model"),
                replay_range_seconds=[low, high], replay_model=replay["model"],
                model="CONDITIONAL_TWO_PREFIX_BREAK_EVEN", target_rate=rate)


def _placement_window(base, candidate, attempted, controls, reports, seconds, *,
                      stamps=None, domain=None, cost_groups=None, search_elapsed=0.):
    """Leave room for one intact measured comparison after an optional launch.

    This is a conditional replay estimate at the observed depth, never
    a forecast of the new placement or a guarantee about a deeper run.
    Use the cheapest intact comparison because requiring all possible
    finalists to fit would let one slow outlier veto further exploration.
    """
    if not _matched_opening(base, attempted, controls, reports):
        return None
    if any(candidate in _comparison_group(k, controls) for k in attempted):
        return None
    sizes = reports[base]["layer_sizes"]
    prices = {k: row["wall_seconds"] for k, row in reports.items()
              if row.get("scope") == "MATCHED_PREFIX" and row.get("layer_sizes") == sizes
              and _seconds(row.get("wall_seconds"))
              and not any(row.get(tag) for tag in ("capacity_stop", "comparison_excluded", "admission",
                                                   "external_trial_failure", "reused_full_pilot"))}
    groups = [tuple(dict.fromkeys((*_comparison_group(base, controls), *_comparison_group(k, controls))))
              for k in prices if k != base]
    choices = [(sum(prices[k] for k in group), group) for group in groups if prices.keys() >= set(group)]
    if not choices:
        return None
    reserve, group = min(choices)
    window = dict(replay_candidates=list(group), measured_prefix_seconds=reserve,
                  available_seconds=max(0., seconds - reserve))
    target = (cost_groups or {}).get(candidate)
    if not target or not stamps or not window["available_seconds"]:
        return window
    from .experiment_design import _timed, replay_choice

    eligible = [k for k in prices if _timed(reports[k], stamps.get(k))
                and prices.keys() >= set(_comparison_group(k, controls))]
    if base not in eligible or any(cost_groups.get(k) == target for k in eligible):
        return window
    # A new device set has no measured price. Estimate only the time
    # avoidable on the incumbent. A matched probe must pay its prefix
    # again in production even if all subsequent work were free.
    replay = replay_choice(reports, stamps, eligible, base, seconds, domain=domain)
    if replay:
        incumbent = replay["selected"]
        low, high = replay["replay_ranges_seconds"][incumbent]
        window.update(incumbent=incumbent, replay_range_seconds=[low, high],
                      target_rate="UNOBSERVED", model="CONDITIONAL_TWO_PREFIX_BREAK_EVEN",
                      budget_seconds=low / 2)
        # Reordering the catalogue can reach this path without ever
        # entering the coarsening branch. Both spend one replay saving.
        _charge_merge_search(window, search_elapsed)
        window["available_seconds"] = min(window["available_seconds"], window["budget_seconds"])
    return window


def _grouped_screen_window(order, index, attempts, controls, seconds, cost_groups, base):
    """Compare a heterogeneous tail with one intact same-depth replay.

    Use actual per-arm walls for replay. For new launches the Bayesian
    bootstrap expectation is the sample mean within the same launcher,
    ordered devices and matched work. No samples from another placement
    stand in for an unseen price. The window is conditional on reusing
    this prefix, never a promise about the cost of a deeper comparison.
    """
    if not cost_groups or not index:
        return None
    paths = {cost_groups.get(k) for k in order}
    if len(paths) < 2:
        return None
    reports = {row["candidate"]: row for row in attempts}
    window = _placement_window(base, order[index], order[:index], controls, reports, seconds)
    if window is None:
        return None
    sizes = reports[base]["layer_sizes"]
    samples = {}
    for row in attempts:
        path = cost_groups.get(row["candidate"])
        if (path is not None and row.get("scope") == "MATCHED_PREFIX"
                and row.get("layer_sizes") == sizes and _seconds(row.get("wall_seconds"))
                and not any(row.get(k) for k in ("capacity_stop", "comparison_excluded",
                                                 "admission", "external_trial_failure", "reused_full_pilot"))):
            samples.setdefault(path, []).append(row["wall_seconds"])
    means = {path: sum(walls)/len(walls) for path, walls in samples.items()}
    tail = order[index:]
    known = {k: means[cost_groups[k]] for k in tail if cost_groups.get(k) in means}
    unknown = [k for k in tail if k not in known]
    window.update(expected_known_seconds=sum(known.values()), unpriced=unknown,
                  next_expected_seconds=known.get(tail[0]))
    return window


def _screen_offer(order, index, attempts, controls, width, seconds, completed, preset, *,
                  domains=None, stamps=None, cost_groups=None, base=None):
    """Charge fresh wall and reserve whole dependent comparisons.

    With no price, cover one control-complete comparison symmetrically.
    Later calls may use the entire catalogue. Charge a replay only for
    witnesses which would need to launch again. A censored wall is a
    lower bound on that probe's cost, never a measured production rate.
    """
    pending = len(order) - index
    comparable = attempts
    if cost_groups:
        path = cost_groups.get(order[index])
        comparable = [row for row in attempts if path is not None and cost_groups.get(row["candidate"]) == path]
    observed = _cold_price(comparable)
    if seconds <= 0.:
        return 0., dict(reason="DEADLINE")
    window = (_grouped_screen_window(order, index, attempts, controls, seconds, cost_groups,
                                     order[0] if base is None else base)
              if preset == "balanced" and not completed and index >= width else None)
    if window is not None and (not window["available_seconds"] or
                               window["expected_known_seconds"] > window["available_seconds"]):
        return 0., dict(reason="RESERVE_MEASURED_FINAL_ROUND", **window)
    if index and (not observed or window is not None and window["next_expected_seconds"] is None):
        if window is not None:
            seconds = window["available_seconds"]
        # An unobserved placement also reaches this branch.
        # Refusals consume wall time but supply neither a timing witness
        # nor a launch price. Rebuild the next contrast from the live tail.
        # A control and its treatment already form a pair. With a standalone
        # first plan, protect the next distinct plan and its controls.
        tail = order[index:]
        fresh = set(tail) - completed
        needed = set()
        for arm in tail:
            if arm not in fresh or arm in needed:
                continue
            needed.update(fresh.intersection(_comparison_group(arm, controls)))
            if completed or len(needed) > 1:
                break
        # A cached result can be consumed even with no fresh calls left.
        return seconds / len(needed) if needed else seconds, None
    if index < width:
        return seconds / (width - index), None
    used = set(order[:index])
    required = set().union(*(_comparison_group(k, controls) for k in used)) - used
    # A direct-first reorder must not orphan the corresponding controls.
    required.intersection_update(order[index:])
    groups = [{order[0], *_comparison_group(k, controls)} for k in used]
    reserve = max((len(g - completed) for g in groups if g <= used), default=0)
    if preset == "maxmemory":
        # Unrepresented media may still rescue a resource stop.
        media = {COLD_HISTORY_MEDIA[k] for k in order[index:] if k in COLD_HISTORY_MEDIA}
        seen = {COLD_HISTORY_MEDIA[k] for k in used if k in COLD_HISTORY_MEDIA}
        reserve = max(reserve, min(width, len(used - completed))) + len(media - seen)
    available = max(0, int(seconds // observed))
    slots = min(pending, max(0, available - reserve))
    cohort = set(_comparison_group(order[index], controls)) - used
    # If the unseen catalogue no longer fits alongside replay, choose
    # the next complete experiment by value now. Spending the remainder
    # in list order could strand an untested storage class or a control.
    # Price the remaining cold calls against a measured complete result.
    full = [r for r in attempts if r["candidate"] in completed and not r.get("comparison_excluded")
            and _seconds(r.get("native_seconds")) and r["wall_seconds"] >= r["native_seconds"]]
    paid_scope = (preset == "balanced" and len(full) >= 2
                  and observed * pending > min(r["native_seconds"] for r in full))
    if not required and preset == "balanced" and not completed and domains:
        opportunity = _replay_opportunity(attempts, domains, stamps=stamps)
        if opportunity:
            # If even the cheapest fresh cohort cannot pay for itself,
            # reprice individual groups in the ordinary finalist decision.
            price = opportunity["low_wall_seconds"] * len(cohort)
            if cost_groups:
                # An unseen placement has no observed opportunity cost.
                # Keep the deadline and replay reserve, but do not reject
                # this cohort using another worker group's launch time.
                prices = [min((r["wall_seconds"] for r in attempts
                               if cost_groups.get(r["candidate"]) == cost_groups[k]), default=None)
                          for k in cohort if k in cost_groups]
                price = (sum(prices) if len(prices) == len(cohort) and None not in prices else None)
            if price is not None and price >= opportunity["avoidable_seconds"]:
                return 0., dict(reason="REPRICE_OPTIONAL_GROUPS", group=sorted(cohort),
                                cohort_price_seconds=price, **opportunity)
    if window is not None:
        # Leave each other measured intervention its own predicted cost.
        # Unpriced programs may compete for the slack on the next decision.
        return min(window["available_seconds"], window["next_expected_seconds"] +
                   max(0., window["available_seconds"] - window["expected_known_seconds"])), None
    if not required and (pending > slots or paid_scope):
        return 0., dict(reason="RESERVE_MEASURED_FINAL_ROUND", price_seconds=observed,
                        slots=available, reserve=reserve, group=sorted(cohort))
    return seconds / (max(len(required), slots) + reserve), None


def _memory_retry_checkpoint(attempts, reference, screen_depth):
    baseline = next((arm for arm in attempts if arm["candidate"] == reference), None)
    if baseline is None or baseline.get("capacity_stop") or baseline.get("comparison_excluded"):
        return None

    def capped_depth(arm):
        return arm["last_depth"] - int(arm.get("scope") == "FULL_BFS")

    baseline_sizes = baseline.get("layer_sizes") or baseline.get("checkpoint_layer_sizes")
    baseline_timed = baseline["reason"] in _PILOT_TIMEOUTS
    if not baseline_sizes and not baseline_timed:
        return None
    retry = None
    for arm in attempts:
        if arm is baseline or arm.get("comparison_excluded") or arm.get("capacity_stop"):
            continue
        sizes = arm.get("layer_sizes") or arm.get("checkpoint_layer_sizes")
        if not sizes or not (baseline_timed or arm["reason"] in _PILOT_TIMEOUTS):
            continue
        limit = min(capped_depth(arm), screen_depth)
        if baseline_sizes:
            checkpoint = min(limit, capped_depth(baseline))
        else:
            # The reference process supplied no commit. Reuse the
            # shortest actually observed block, with no guessed rate.
            checkpoint = min(limit, 1)
        if checkpoint < 1:
            continue
        priority = (checkpoint, bool(arm.get("physical_peak_bytes_by_rank")), arm["reason"] not in _PILOT_TIMEOUTS)
        if retry is None or priority > retry[0]:
            retry = priority, arm["candidate"]
    return None if retry is None else (retry[0][0], retry[1])


def _screening_reference(screening):
    completed = screening.get("completed_candidate_layer_sizes")
    if completed:
        return tuple(completed), True
    matched = screening.get("matched_layer_sizes")
    if matched:
        return tuple(matched), screening.get("scope") == "FULL_BFS"
    recovery = screening.get("capacity_recovery") or {}
    if recovery:
        return tuple(recovery["layer_sizes"]), recovery["complete"]
    return tuple(screening.get("cold_history_layer_sizes", ())), False


def _recover_capacity(failed, alternatives, *, preferred):
    refusal = pilot_capacity_stop(failed)
    if refusal is None and failed.get("admission") in EXECUTION_MEMORY_REFUSALS:
        refusal = failed["admission"]
    if refusal is None:
        return None
    failed_depth = failed.get("last_depth", -1)
    viable = []
    for row in alternatives:
        resource_layers = row.get("resource_checkpoint_layer_sizes")
        if (row is failed or row["candidate"] in _ADAPTATION_REQUIRES_CONTROL
                or (row.get("capacity_stop") and not resource_layers) or row.get("comparison_excluded")
                or row.get("admission") in EXECUTION_MEMORY_REFUSALS):
            continue
        complete = row.get("scope") == "FULL_BFS"
        layers = row.get("layer_sizes") or row.get("checkpoint_layer_sizes") or resource_layers
        if layers and (len(layers) - 1 > failed_depth or complete and len(layers) - 1 == failed_depth):
            viable.append((complete, not resource_layers, len(layers), row["candidate"] == preferred, row, layers))
    if not viable:
        return None
    complete, live, _, _, alternative, layers = max(viable, key=lambda entry: entry[:4])
    coverage = {"failed_candidate": failed["candidate"], "reason": refusal, "failed_depth": failed_depth,
                "candidate": alternative["candidate"], "layer_sizes": layers, "complete": complete}
    if not live:
        coverage["candidate_stop"] = alternative["capacity_stop"]
    return alternative, coverage


def _recover_screening_capacity(winner, screening, final):
    failed = next((row for row in final["attempts"] if row["candidate"] == winner), None)
    recovery = None if failed is None else _recover_capacity(failed, final["attempts"], preferred=final["selected"])
    if recovery is None:
        return None
    _, coverage = recovery
    earlier, earlier_complete = _screening_reference(screening)
    if earlier:
        _check_prefix(tuple(coverage["layer_sizes"]), coverage["complete"], earlier, earlier_complete)
        if coverage.get("candidate_stop") and (earlier_complete or len(coverage["layer_sizes"]) <= len(earlier)):
            return None
    return recovery


def _priced_prefix_extension(screen, winner, finalists, degree, domain, cap, seconds, *, can_retain=False, known_layers=()):
    """Price the whole cold cohort and leave room to resume productive work.

    Through d commits we expanded W parents. A further commit expands
    the known frontier. Subsequent widths are bounded by labelled degree
    and, when certified, remaining rank space. Under unchanged nonnegative
    setup, per-commit and per-parent prices, the largest term ratio covers
    any mixture. Only the work envelope is mathematical. No wall forecast
    is a feasibility certificate, especially for an unobserved control.
    """
    sizes = screen.get("matched_layer_sizes")
    if (not sizes or len(sizes) < 2 or degree <= 0 or not finalists
            or any(type(n) is not int or n <= 0 for n in sizes)):
        return None
    d = len(sizes) - 1
    if d >= cap:
        return None
    rows = {r["candidate"]: r for r in screen["attempts"]
            if r.get("scope") == "MATCHED_PREFIX" and r.get("layer_sizes") == sizes
            and r.get("reason") == "PROFILE_LAYER_LIMIT" and _seconds(r.get("wall_seconds"))
            and not any(r.get(k) for k in ("capacity_stop", "comparison_excluded",
                                          "external_trial_failure", "admission", "reused_full_pilot"))}
    if winner not in rows:
        return None
    # A native interval longer than its enclosing wall is not a usable
    # clock pair. Do not extrapolate a speed from inconsistent observations.
    if any((_seconds(r.get("native_seconds")) or 0) > r["wall_seconds"] for r in rows.values()):
        return None
    expanded = sum(sizes[:-1])
    seen = expanded + sizes[-1]
    limit = domain if type(domain) is int and domain >= seen else None
    # Only graph-wide certificates transfer between physical launches.
    # A domain bound alone cannot establish that the traversal must
    # discover more vertices, even if it is much larger than the prefix.
    exact = levels = None
    for row in rows.values():
        count = row.get("certified_reachable_states")
        if count is not None:
            if (type(count) is not int or count < seen or limit is not None and count > limit
                    or exact is not None and count != exact):
                raise RuntimeError("INCONSISTENT_PREFIX_REACHABILITY")
            exact = limit = count
        for key, offset in (("certified_layer_count", 0), ("certified_diameter_bound", 1)):
            value = row.get(key)
            if value is None:
                continue
            if type(value) is not int or value + offset <= d:
                raise RuntimeError("INCONSISTENT_PREFIX_LAYER_BOUND")
            remaining = value + offset - d
            levels = min(levels, remaining) if levels is not None else remaining
    if levels is not None:
        cap = min(cap, d + levels)
    proxy = max(r["wall_seconds"] for r in rows.values())

    def price(key, extra, work):
        row = rows.get(key)
        if row is None:
            wall = native = proxy
        else:
            wall = row["wall_seconds"]
            native = row.get("native_seconds")
            if not _seconds(native) or native > wall:
                native = wall
        return wall + native * max(extra / d, work / expanded)

    reserve = price(winner, 1, sizes[-1])
    decision = dict(model="CONDITIONAL_LINEAR_PREFIX", cohort=list(finalists),
                    production_prefix_seconds=reserve,
                    remaining_seconds=seconds, depth=d, proxy_arms=[k for k in finalists if k not in rows])
    decision.update(reachable_states=exact, remaining_layer_ceiling=levels)
    wave, work = sizes[-1], 0
    # Each expanded parent can discover at most degree new states.
    discovered_ceiling = seen
    for extra in range(1, cap - d + 1):
        work += wave
        cost = sum(price(k, extra, work) for k in finalists)
        if cost + reserve >= seconds:
            decision["next_cohort_seconds"] = cost
            break
        decision.update(depth=d + extra, cohort_seconds=cost, extra_parents_ceiling=work)
        discovered_ceiling = seen + degree * work
        wave *= degree
        if limit is not None:
            wave = min(wave, limit - expanded - work)
            if not wave:
                break
    # A confirmed nonempty layer at the proposed depth rules out an
    # exhaustion commit there. A rank-domain upper bound cannot do this.
    depth = decision["depth"]
    productive = can_retain and (exact is None or discovered_ceiling >= exact) and not (
        len(known_layers) > depth and tuple(known_layers[:d+1]) == tuple(sizes)
        and all(type(n) is int and n > 0 for n in known_layers[d+1:depth+1]))
    if depth > d:
        from .pilot_value import prefix_information_ceiling

        value = prefix_information_ceiling(rows, winner, finalists, sizes, limit, max_levels=levels)
        if value:
            decision["information"] = value
            replay = sum(rows[k]["wall_seconds"] for k in finalists)
            value.update(cold_replay_seconds=replay, completion_credit_possible=productive)
            if not productive and replay >= value["optimistic_seconds"]:
                decision.update(stop="PREFIX_REPLAY_EXCEEDS_INFORMATION",
                                proposed_depth=depth, depth=d)
    return decision


def _decision_cohorts(order, winner, controls):
    """One named alternative plus the mandatory transitive controls.

    The first reference stays first. A shared control is paid once.
    With a single named-switch payoff, unrelated additional launches
    cannot improve that payoff and have nonnegative cost.
    """
    base = order[0]
    anchors = set(_comparison_group(base, controls)) | set(_comparison_group(winner, controls))
    available = set(order)
    for arm in order:
        if arm == winner:
            continue
        required = anchors.union(_comparison_group(arm, controls))
        if required <= available:
            yield arm, [k for k in order if k in required]


def _measured_placement_reference(screen, winner, controls):
    """A measured standalone winner can anchor replay without a cold default."""
    pair = screen.get("placement_reference") or {}
    measured = screen.get("compared_seconds", {})
    if (screen.get("status") != "MEASURED" or screen.get("scope") != "MATCHED_PREFIX"
            or pair.get("previous") in measured or winner not in measured
            or winner not in (pair.get("anchor"), pair.get("peer"))
            or controls.get(winner) or not admission_only_execution_eligible(winner)):
        return False
    return all(k in measured for k in (pair.get("anchor"), pair.get("peer")))


def _joint_next_wave(screen, winner, order, controls, domain, seconds):
    from .pilot_value import next_wave_value

    rows = {r["candidate"]: r for r in screen["attempts"]}
    best = None
    # Heavy-window scores rank plans, but replay pays both committed blocks.
    timing = screen.get("timing_basis")
    if timing == "heavy_commit_seconds":
        timing = "commit_seconds"
    for arm, group in _decision_cohorts(order, winner, controls):
        if not set(group) <= rows.keys():
            continue
        offer = next_wave_value({k: rows[k] for k in group}, winner, arm,
                                screen["matched_layer_sizes"], domain, seconds, timing)
        if offer and offer["net_seconds"] > 0 and (best is None or offer["net_seconds"] > best["net_seconds"]):
            best = dict(offer, cohort=group, challenger=arm)
    return best


def _joint_certified_replay(sizes, depth, leader, order, controls, attempts, seconds):
    """Price complete decisions before imposing any common depth ceiling."""
    from .pilot_value import certified_replay

    best = None
    for challenger, group in _decision_cohorts(order, leader, controls):
        ceiling = _certified_final_depth(sizes, depth, group, attempts, seconds)
        if ceiling <= depth:
            continue
        offer = certified_replay(sizes, depth, ceiling, leader, group, attempts,
                                 seconds, only=challenger)
        if not offer or "net_seconds" not in offer:
            continue
        if best is None or offer["net_seconds"] > best["net_seconds"]:
            best = dict(offer, cohort=group, coverage_ceiling=ceiling)
    return best


def _certified_final_depth(sizes, depth, finalists, attempts, seconds, *, schedule=None):
    """Find the deepest shared prefix whose combined replay fits.

    For each launch charge its own wall and the more expensive of
    input-linear and barrier-linear extension. Equal fractional slack
    maximizes the common slowdown all predicted launches can tolerate.
    """
    from math import fsum
    from itertools import accumulate

    measured = {row["candidate"]: row for row in attempts if row.get("scope") == "MATCHED_PREFIX"
                and "layer_sizes" in row}
    curve = (0, *accumulate(sizes))
    prices = {}
    for key in finalists:
        arm = measured.get(key)
        if arm is None:
            return depth
        observed = len(arm["layer_sizes"]) - 1
        if observed < 1 or tuple(arm["layer_sizes"]) != tuple(sizes[:observed + 1]):
            return depth
        native, wall = _seconds(arm.get("native_seconds")), _seconds(arm.get("wall_seconds"))
        if native is None or wall is None or native > wall or curve[observed] <= 0:
            return depth
        prices[key] = (wall, native, observed)
    best = depth
    for target in range(depth + 1, min(_PILOT_DEPTH, len(sizes)) + 1):
        cost = {key: wall + native * max(0., target / observed - 1,
                                          curve[target] / curve[observed] - 1)
                for key, (wall, native, observed) in prices.items()}
        total = fsum(cost.values())
        if not total or total > seconds:
            break
        best = target
        if schedule is not None:
            schedule.update({key: seconds * (value / total) for key, value in cost.items()})
    return best


def _cold_price(attempts):
    # A reused result costs no new startup. Do not project a censored
    # duration as a complete launch when a completed price is available.
    fresh = [row for row in attempts if not row.get("reused_full_pilot") and _seconds(row.get("wall_seconds"))]
    return (max((row["wall_seconds"] for row in fresh if row.get("scope")), default=None)
            or max((row["wall_seconds"] for row in fresh if row.get("reason") in _PILOT_TIMEOUTS), default=None))


def _cold_pilot_slots(seconds, attempts):
    cost = _cold_price(attempts)
    return max(0, int(seconds // cost)) if cost else 0


def _comparison_controls(candidates, *, excluded=None):
    controls = {}
    edges = (*_matched_controls(candidates),
             *((arm, _dense_pull_control(arm, candidates)) for arm in _DENSE_PULL_CONTROLS if arm in candidates))
    for arm, control in edges:
        if arm not in candidates:
            continue
        if control == DENSE_LAYOUT_CONTROLS.get(arm):
            control = _layout_control(arm, candidates)
        if (arm in DENSE_COLOR_CONTROLS and control == DENSE_COLOR_CONTROLS[arm]
                and control not in candidates and _dense_color_control_capacity_refused(control, excluded)):
            continue
        if control not in controls.setdefault(arm, []):
            controls[arm].append(control)
    return controls


def _comparison_group(arm, controls):
    group, visiting = [], set()

    def visit(key):
        if key in group:
            return
        if key in visiting:
            raise ValueError("EXECUTION_CONTROL_CYCLE")
        visiting.add(key)
        for control in controls.get(key, ()):
            visit(control)
        visiting.remove(key)
        group.append(key)

    visit(arm)
    return tuple(group)


def _next_cold_comparison(order, index, reusable, controls):
    """Price only the next decision and outstanding control obligations.

    Once the next observation returns the optional queue is repriced.
    A reusable result has no launch cost, even when it is a control.
    """
    pending = [k for k in order[index + 1:] if k not in reusable]
    if not pending:
        return ()
    needed = set(_comparison_group(pending[0], controls))
    for arm in order[:index + 1]:
        needed.update(_comparison_group(arm, controls))
    return tuple(k for k in pending if k in needed)


def _balanced_coordinate_probe(candidates, domains, recipes, *, route_geometry="balanced", cost_groups=None,
                               include_independent=False, design_candidates=None):
    """Compare cold Push anchors without assigning a speed to their domain."""
    # The external caller has already removed arms with prerequisites.
    # A plain ranker needs no coordinate receipt to enter the same design.
    contingent = _contingent_arms() if include_independent else set()
    eligible = []
    for key in candidates:
        plan = DENSE_COORDINATE_RECIPES.get(key)
        if plan is None and include_independent and key not in contingent:
            eligible.append(key)
            continue
        if (plan is None or plan.route_geometry != route_geometry or plan.expansion != "push"
                or plan.coordinate_control or plan.color_control or plan.control or plan.execution_control):
            continue
        if (recipes.get(key) or {}).get("generation", plan.generation) == "direct":
            eligible.append(key)
    # Eligibility applies to the first launch. Dependent arms are still
    # informative contrasts after their own control has been measured.
    pool = candidates if design_candidates is None else design_candidates
    return _coordinate_opening(eligible, pool, domains, recipes, cost_groups=cost_groups)


def _owner_control(key):
    """Return the compatible control for a pure change of owner map."""
    if key == DENSE_MIXED_INTERVAL_ARM:
        return DENSE_MIXED_INTERVAL_CONTROL
    prefix = "ranked_dense_owner_"
    if key == "ranked_dense_owner" or key.startswith(prefix) and key[len(prefix):].isdecimal():
        return "ranked_dense"
    plan = DENSE_COORDINATE_RECIPES.get(key)
    if plan and plan.owner_layout == "mixed-rank-interval" and not plan.coordinates.canonical_candidate:
        return DENSE_LAYOUT_CONTROLS.get(key)
    return None


def _owner_followups(order, eligible, required, dependencies, screen, domains, budget):
    """Keep one observed challenger and its control before optional siblings.

    Only a measured, comparable sibling can be deferred. Protect any
    earlier phase reversal or robustly profitable paired trial. A second
    decision using fresh measurements is required at the point of launch.
    """
    from .pilot_value import rank_challengers

    order = list(order)
    rows = {r["candidate"]: r for r in screen["attempts"]
            if r["candidate"] in screen.get("compared_seconds", {})}
    groups = {}
    for key, parent in eligible.items():
        if (key not in rows or parent not in rows or not _matched_rank_geometry(rows[key], rows[parent])
                or any(rows[key].get(k) != rows[parent].get(k) for k in (
                    "pilot_launch_mode", "pilot_communicator_reused_by_rank", "admitted_batches"))
                or set(dependencies.get(key, ())) - {parent}):
            continue
        groups.setdefault(parent, []).append(key)
    offers = {}
    for parent, keys in groups.items():
        if len(keys) < 2 or parent not in order:
            continue
        leader = min(keys, key=screen["compared_seconds"].__getitem__)
        scores = rank_challengers(list(rows.values()), leader, keys, screen.get("matched_layer_sizes"),
                                  budget, domain=domains.get(leader))
        optional = [k for k in keys if k not in required and k in scores and not scores[k]["late_reversal"]
                    and min(scores[k]["net_seconds"]) <= 0]
        if not optional:
            continue
        # Move only the parent and optional siblings within their slots.
        # Preserve every prerequisite of the parent and every reserved arm.
        start = max([order.index(k) for k in _comparison_group(parent, dependencies)
                     if k in order and k != parent], default=-1)
        slots = [i for i, k in enumerate(order) if i > start and (k == parent or k in optional)]
        if order.index(parent) in slots and parent != order[0]:
            pending = [order[i] for i in slots if order[i] != parent]
            for i, k in zip(slots, [parent, *pending], strict=True):
                order[i] = k
        for key in optional:
            if order.index(key) > max(order.index(parent), order.index(leader)):
                offers[key] = dict(control=parent, witness=leader, previous=scores[key])
    return order, offers


def _owner_replay_value(candidate, control, rows, stamps, domains, budget, *, witness=None):
    """Update a trial offer only from this launch and common committed inputs."""
    from .pilot_value import ownership_probe_value

    anchor = rows.get(control)
    if not anchor or control not in stamps:
        return None
    # The alternative may encode more addressable states. The known
    # smaller exact representation still bounds traversal work.
    domain = domains.get(control)
    target = domains.get(candidate)
    if type(domain) is not int or type(target) is not int:
        return None
    samples = []
    for key in dict.fromkeys([control, *rows]):
        trial = rows[key]
        if key != control and (_owner_control(key) != control or key == candidate
                               or not _matched_rank_geometry(trial, anchor)
                               or any(trial.get(field) != anchor.get(field) for field in (
                                   "pilot_launch_mode", "pilot_communicator_reused_by_rank",
                                   "admitted_batches", "layer_sizes"))):
            continue
        if (trial.get("scope") != "MATCHED_PREFIX" or key not in stamps
                or trial.get("reason") not in ("PROFILE_LAYER_LIMIT", "LAYER_CAPACITY_LIMIT")
                or any(trial.get(field) for field in ("comparison_excluded", "capacity_stop",
                       "external_trial_failure", "admission", "reused_full_pilot"))):
            if key == control:
                return None
            continue
        samples.append((key, trial.get("layer_sizes"), stamps[key], trial.get("wall_seconds")))
    # A follow-up needs its fresh matched witness. Once present, apply
    # the joint decision unchanged, including disagreement between models.
    if witness is not None and not any(key == witness for key, *_ in samples):
        return None
    return ownership_probe_value(samples, min(domain, target), budget, proofs=(rows[k] for k, *_ in samples))


def _basis_replay_value(key, control, proposal, rows, stamps, domains, budget, *, recipes=None):
    """Price a fresh, optional equal-work layout against a real control.

    Use only committed observations from this comparison. A control for
    another operator, a capacity attempt or an owner's changed communication
    path is not a prior speed measurement. Lack of a price leaves that
    decision to the normal comparison policy.
    """
    if not proposal.get("construction"):
        return None
    anchor = rows.get(control) or {}
    domain = domains.get(key)
    if (type(domain) is not int or domain != domains.get(control)
            or anchor.get("scope") != "MATCHED_PREFIX"
            or anchor.get("reason") not in ("PROFILE_LAYER_LIMIT", "LAYER_CAPACITY_LIMIT")
            or any(anchor.get(k) for k in ("comparison_excluded", "reused_full_pilot", "capacity_stop",
                                           "external_trial_failure", "admission"))
            or not _seconds(anchor.get("wall_seconds")) or control not in stamps):
        return None
    if proposal.get("owner_reassignment_possible"):
        # This is a joint change of coordinates and routing. A same-owner
        # timing model cannot price it. Use whole observed effective rates
        # only within this control's layout family and launch geometry.
        from .pilot_value import ownership_probe_value
        from .resident_route import _replay_bounds

        recipes = recipes or {}
        recipe = recipes.get(key) or {}
        sizes = anchor.get("layer_sizes")
        if (not sizes or not recipe or DENSE_LAYOUT_CONTROLS.get(key) != control
                or not anchor.get("rank_geometry") or not anchor.get("admitted_batches")
                or not anchor.get("admitted_queue_capacities") or not anchor.get("pilot_launch_mode")):
            return None
        bounds = _replay_bounds(proposal, sum(sizes[:-1]))
        if not bounds:
            return None
        samples = [(control, sizes, stamps[control], anchor["wall_seconds"])]
        eligible = {control}
        comparison_evidence = dict(dense_plan_recipes=recipes, candidates=tuple(recipes))
        for other, row in rows.items():
            peer = recipes.get(other) or {}
            if (other in (control, key) or DENSE_LAYOUT_CONTROLS.get(other) != control
                    or domains.get(other) != domain or other not in stamps
                    or not (peer.get("coordinate_proposal") or {}).get("owner_reassignment_possible")
                    or any(peer.get(k) != recipe.get(k) for k in (
                        "generation", "frontier_bits", "route_geometry", "logical_owners", "owner_layout"))
                    or not _matched_rank_geometry(row, anchor)
                    or any(row.get(k) != anchor.get(k) for k in (
                        "scope", "reason", "layer_sizes", "pilot_launch_mode",
                        "pilot_communicator_reused_by_rank", "admitted_batches"))
                    or row.get("comparison_excluded") not in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                    or any(row.get(k) for k in ("reused_full_pilot", "capacity_stop", "external_trial_failure", "admission"))
                    or row.get("candidate") != other or anchor.get("candidate") != control):
                continue
            # The final comparison ordinarily happens after scheduling.
            # Apply its physical checks before using this timing here.
            verdict = _coordinate_layout_comparison(row, anchor, comparison_evidence, stamps)
            if isinstance(verdict, dict):
                if not row.get("comparison_excluded"):
                    eligible.add(other)
            elif verdict != "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING":
                continue
            samples.append((other, sizes, stamps[other], row.get("wall_seconds")))
        price = ownership_probe_value(samples, domain, budget, eligible=eligible,
                                      proofs=(rows[name] for name, *_ in samples))
        if not price:
            return None
        return dict(price, control=control, construction=proposal["construction"],
                    assumption="JOINT_BASIS_OWNER_EXCHANGEABLE_EFFECTIVE_RATE", replay_cut_bounds=bounds)
    from .pilot_value import layout_probe_value

    # A fresh process still has access to committed sibling measurements.
    # Reuse the canonical comparison, including losing timings, but never
    # promote a rejected timing to the incumbent or transfer across routes.
    recipes = recipes or {}
    recipe = recipes.get(key) or {}
    evidence = dict(dense_plan_recipes=recipes, candidates=tuple(recipes))
    siblings = []
    incumbent = control
    for other, row in rows.items():
        peer = recipes.get(other) or {}
        if (other in (control, key) or DENSE_LAYOUT_CONTROLS.get(other) != control
                or domains.get(other) != domain or not recipe or not peer
                or not (peer.get("coordinate_proposal") or {}).get("construction")
                or peer["coordinate_proposal"].get("owner_reassignment_possible")
                or any(peer.get(k) != recipe.get(k) for k in (
                    "generation", "frontier_bits", "route_geometry", "logical_owners",
                    "owner_layout", "expansion_policy"))
                or not anchor.get("rank_geometry") or not anchor.get("admitted_queue_capacities")
                or not anchor.get("pilot_launch_mode") or not _matched_rank_geometry(row, anchor)
                or any(row.get(k) != anchor.get(k) for k in (
                    "scope", "reason", "layer_sizes", "pilot_launch_mode",
                    "pilot_communicator_reused_by_rank", "admitted_batches"))
                or row.get("comparison_excluded") not in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                or any(row.get(k) for k in ("reused_full_pilot", "capacity_stop", "external_trial_failure", "admission"))
                or not _seconds(row.get("wall_seconds")) or not stamps.get(other)
                or len(stamps[other]) != len(stamps[control])
                or row.get("candidate") != other or anchor.get("candidate") != control):
            continue
        match = _coordinate_layout_comparison(row, anchor, evidence, stamps)
        if not isinstance(match, dict) and match != "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING":
            continue
        siblings.append((stamps[other], row["wall_seconds"]))
        if (isinstance(match, dict) and not row.get("comparison_excluded")
                and anchor.get("layer_sizes") and _beats_resident_leader(
                    row, dict(rows[incumbent], fixed_domain={"domain": domain}), stamps, evidence)):
            incumbent = other
    price = layout_probe_value(anchor.get("layer_sizes"), stamps[control], domain,
                               anchor["wall_seconds"], budget, proofs=(anchor,), siblings=siblings,
                               incumbent_stamps=stamps[incumbent], incumbent_wall=rows[incumbent]["wall_seconds"])
    if not price.get("posteriors") and price.get("reason") != "RESTART_CANNOT_PAY":
        return None
    return dict(price, control=control, construction=proposal["construction"],
                assumption="SAME_OWNER_EXCHANGEABLE_EFFECTIVE_RATE", incumbent=incumbent,
                comparisons=evidence.get("resident_layout_decisions", {}), calibration="UNVERIFIED")


def _binary_pull_cohort(candidates, domains, recipes, seconds, excluded):
    """Schedule a whole executable basis comparison before unrelated cold probes."""
    controls = _comparison_controls(candidates, excluded=excluded)
    choices = []
    for key in candidates:
        plan = DENSE_COORDINATE_RECIPES.get(key)
        if plan is None or not plan.grouped_pull:
            continue
        recipe = recipes.get(key) or {}
        grouping = recipe.get("xor_pull_grouping")
        domain = domains.get(key)
        if (not isinstance(grouping, (list, tuple)) or len(grouping) != 3
                or any(type(x) is not int or x < 1 for x in grouping)
                or grouping[0] >= grouping[1] or type(domain) is not int or domain < 1):
            continue
        dependencies = _comparison_group(key, controls)
        if any(arm not in candidates or domains.get(arm) != domain for arm in dependencies):
            continue
        cohort = list(dict.fromkeys((candidates[0], *dependencies)))
        # For the same grouping ABI, the number of output tiles is
        # proportional to domain. No relative hardware prices enter here.
        # Unscheduled layouts stay in the queue behind the complete cohort.
        choices.append((domain * grouping[0], dict(
            reason="KEEP_GROUPED_PULL_AND_MATCHED_CONTROLS_TOGETHER",
            candidates=cohort, proposal=key, domain=domain, source_groups=grouping[0],
            original_generators=grouping[1], model_status="SCHEDULING_ONLY",
        )))
    return min(choices, key=lambda pair: pair[0])[1] if choices else None


def _screening_cohort(candidates, slots, preset, *, placement=None, excluded=None, speed_probe=None,
                      dense_recipes=None):
    controls = _comparison_controls(candidates, excluded=excluded)
    order = candidates
    if preset == "balanced":
        # Before timing, rank interventions per required launch. A
        # conditional treatment may act exactly like its control. Drop
        # its outgoing comparisons, but charge the entire dependency
        # closure. Each connected component of the remaining difference
        # graph contributes |V|-1 independent contrasts (incidence rank).
        from fractions import Fraction
        reference = {candidates[0]}
        available = set(candidates)
        contingent = _contingent_arms()

        def initial_information(arm):
            group = _comparison_group(arm, controls)
            bundle = reference.union(group)
            if placement is not None:
                bundle.add(placement)
            if not bundle <= available or len(bundle) > slots:
                return (-1, 0)
            parent = {k: k for k in group}

            def root(k):
                while parent[k] != k:
                    parent[k] = parent[parent[k]]
                    k = parent[k]
                return k

            rank = 0
            for key in group:
                if key in contingent:
                    continue
                for control in controls.get(key, ()):
                    a, b = root(key), root(control)
                    if a != b:
                        parent[a] = b
                        rank += 1
            # A wholly conditional chain has no identified intervention
            # to anchor a larger bundle. It cannot outrank a standalone
            # observation merely by adding untriggered modes.
            if not rank:
                return (0, 0)
            return Fraction(rank, len(bundle)), Fraction(len(group)-1, len(bundle))

        order = sorted(candidates, key=initial_information, reverse=True)
    if speed_probe is not None:
        # Color controls disable the active index. They cannot stand in for
        # the ordinary direct program even with the same route queue.
        direct = DENSE_COORDINATE_RECIPES[speed_probe]
        colors = [key for key in candidates if key in DENSE_COLOR_CONTROLS
                  and (plan := DENSE_COORDINATE_RECIPES.get(key)) is not None
                  and plan.route_geometry == direct.route_geometry and plan.operator == direct.operator
                  and plan.coordinates == direct.coordinates]
        order = (speed_probe, *colors, *candidates)
        # In a single round, reserve a cold tier unless its slot alone
        # would break a complete, admitted comparison group.
        if placement is not None:
            for key in colors:
                group = {candidates[0], speed_probe, *_comparison_group(key, controls)}
                if group.issubset(candidates) and len(group) <= slots < len(group | {placement}):
                    placement = None
                    break
    reserved = () if placement is None else (placement,)
    chosen = [candidates[0]]
    for arm in order:
        if arm == placement:
            continue
        additions = [key for key in _comparison_group(arm, controls) if key not in chosen]
        if len(chosen) + len(additions) + len(reserved) <= slots and all(key in candidates for key in additions):
            chosen.extend(additions)
    return (*chosen, *reserved)


def _deferred_final_probe(final_order, finalists, deferred, winner, candidates, *, excluded=None):
    """Fit one new plan and its controls in the existing finalist slots."""
    available = set(final_order)
    base = final_order[0]
    if winner not in finalists:
        return finalists, None
    controls = _comparison_controls(candidates, excluded=excluded)
    required = {base, *_comparison_group(winner, controls)}
    for challenger in deferred:
        if challenger in finalists:
            return finalists, challenger
        next_cohort = required.union(_comparison_group(challenger, controls))
        if len(next_cohort) > len(finalists) or not next_cohort <= available:
            continue
        for previous in finalists:
            group = next_cohort.union(_comparison_group(previous, controls))
            if len(group) <= len(finalists) and group <= available:
                next_cohort = group
        return [key for key in final_order if key in next_cohort], challenger
    return finalists, None


def _joint_delegation_probe(screening, final_order, finalists, controls, reusable, slots):
    """A full delegation buffer can justify measuring migration, never selecting it."""
    if (DENSE_DIRECT_JOINT_ARM not in screening.get("screening_deferred_candidates", ())
            or DENSE_DIRECT_JOINT_ARM in finalists):
        return None
    attempt = next((row for row in screening["attempts"] if row["candidate"] == DENSE_GENERATION_ARM), None)
    if (not attempt or attempt.get("comparison_excluded") or attempt.get("reused_full_pilot")
            or attempt.get("scope") not in ("FULL_BFS", "MATCHED_PREFIX")):
        return None
    shape = attempt.get("dense_generation_shape") or ()
    limits = attempt.get("generation_staging_rows_by_rank") or ()
    sizes = attempt.get("layer_sizes") or ()
    heavy = _heavy_prefix_window(sizes)
    if (not heavy or len(shape) != len(limits) or len(shape) < 2
            or any(r["action"] != "mixed-radix" or r["layout"] != "cyclic" for r in shape)):
        return None
    # _generation_transfers has matched both peers at each committed source
    # depth. The native pair limit is the smaller of their staging arenas.
    transfers = _generation_window(attempt.get("generation_transfers"), *heavy)
    full = {(depth, source, helper, rows) for depth, source, helper, rows in transfers or ()
            if rows == min(limits[source], limits[helper]) and 2 * rows < sizes[depth]}
    streak = next((row for row in sorted(full) if (row[0] + 1, *row[1:]) in full), None)
    if streak is None:
        return None
    group = _comparison_group(DENSE_DIRECT_JOINT_ARM, controls)
    if (not set(group).issubset(final_order)
            or not {DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_JOINT_CONTROL}.issubset(group)):
        return None
    # A deferred arm still owns its unused screening launch. Spend it only
    # when the complete matched set fits without dropping existing finalists.
    deferred = set(screening["screening_deferred_candidates"])
    cohort = list(dict.fromkeys([finalists[0], *(key for key in finalists if key not in deferred),
                                 *group, *finalists]))
    if len(set(cohort).difference(reusable)) > slots:
        return None
    depth, source, helper, rows = streak
    return cohort, dict(reason="CONSECUTIVE_SATURATED_DELEGATION", candidates=list(group),
                        source_depths=[depth, depth + 1], source=source, helper=helper,
                        rows_per_transfer=rows, model_status="SCHEDULING_ONLY")


def _prioritize_cold_placement(order, anchors, attempts, deferred, reusable):
    """Prioritize one recipe per storage tier without reusable evidence."""
    represented = {COLD_HISTORY_MEDIA[key] for key in (*anchors, *reusable) if key in COLD_HISTORY_MEDIA}
    observed = {attempt["candidate"]: attempt for attempt in attempts}
    eligible = {}
    for key in order:
        medium = COLD_HISTORY_MEDIA.get(key)
        if medium is None or medium in represented:
            continue
        attempt = observed.get(key)
        if attempt is None or (
            attempt["reason"] in _PILOT_TIMEOUTS | _PREFIX_REASONS | {"STARTUP_BUDGET"}
            and not attempt.get("capacity_stop")
            and not attempt.get("admission")
            and attempt.get("comparison_excluded") in (None, "COLD_HISTORY_NOT_EXERCISED")
        ):
            eligible.setdefault(medium, []).append(key)
    placements = []
    for arms in eligible.values():
        folded = COLD_HISTORY_REDUCED_ARMS.get(arms[0])
        placements.append(folded if folded in arms else arms[0])
    return [*placements, *(key for key in deferred if key not in placements)]


def _final_replay_prices(order, attempts, reusable, groups, matched):
    """Posterior predictive mean wall under exchangeable matched launches.

    Prefer the arm itself. Borrow only within a declared launch path and
    ordered placement. Censored observations on a path
    with no completions supply a waiting scenario, never a speed sample.
    Unknown paths require residual time.
    """
    direct, shared, censored, floors = {}, {}, {}, {}
    # A launcher without placement/path overrides has one session-wide
    # startup context. Never pool missing keys in a partitioned session.
    if not groups:
        groups = dict.fromkeys(order, "session")
        groups.update(dict.fromkeys((row["candidate"] for row in attempts), "session"))
    groups = {k: (v[0], tuple(v[1])) if isinstance(v, (tuple, list)) and len(v) == 2
              and isinstance(v[1], (tuple, list)) else v for k, v in (groups or {}).items()}
    for row in attempts:
        key, wall = row["candidate"], row.get("wall_seconds")
        if not _seconds(wall) or any(row.get(tag) for tag in (
                "reused_full_pilot", "admission", "capacity_stop", "external_trial_failure",
                "comparison_excluded")):
            continue
        if row.get("reason") in _PILOT_TIMEOUTS:
            censored[key] = max(censored.get(key, 0.), wall)
            path = groups.get(key)
            if path is not None:
                floors[path] = min(floors.get(path, wall), wall)
            continue
        if not row.get("scope") or (matched and row.get("layer_sizes") != matched):
            continue
        direct.setdefault(key, []).append(wall)
        if groups and groups.get(key) is not None:
            shared.setdefault(groups[key], []).append(wall)
    prices = {}
    for key in set(order) - reusable:
        sample = direct.get(key) or shared.get(groups.get(key))
        if sample:
            prices[key] = max(censored.get(key, 0.), fsum(sample) / len(sample))
        elif key in censored:
            prices[key] = censored[key]
        elif groups.get(key) in floors:
            # All observations on this path were censored. Reserve the
            # shortest observed wait for planning only. This is not a
            # lower bound on an unseen arm or evidence of its throughput.
            prices[key] = floors[groups[key]]
    return prices


def _replay_fits(cohort, reusable, prices, seconds):
    fresh = set(cohort) - reusable
    if not fresh:
        return True
    cost = fsum(prices[k] for k in fresh if k in prices)
    return cost <= seconds if fresh <= prices.keys() else cost < seconds


def _replay_window(candidate, remaining, prices, seconds):
    """Reserve measured replay costs before sharing the uncommitted wall.

    Equal slack maximizes the least extra allowance without assuming a
    rate for an unobserved path. Recompute after each return. If all
    measured costs no longer fit, equal relative coverage is the max-min
    allocation. With missing prices there is no common relative scale.
    """
    if not prices:
        return seconds / len(remaining)
    known = fsum(prices[k] for k in remaining if k in prices)
    if known < seconds:
        return min(seconds, prices.get(candidate, 0.) + (seconds - known) / len(remaining))
    if known and all(k in prices for k in remaining):
        return seconds * (prices[candidate] / known)
    return seconds / len(remaining)


def _replay_slots(order, reusable, prices, seconds):
    # Optimistic cardinality bound only. Actual dependency unions are
    # charged separately. Unpriced members still need positive wall.
    fresh = set(order) - reusable
    if seconds <= 0:
        return 0
    unknown = len(fresh - prices.keys())
    known = sorted(prices[k] for k in fresh if k in prices)
    total = 0.
    slots = unknown
    for i, cost in enumerate(known, 1):
        total += cost
        if total > seconds:
            break
        slots = max(slots, i + (unknown if total < seconds else 0))
    return slots


def _priced_final_cohort(order, anchors, deferred, controls, reusable, cold_slots, unused_screening,
                         *, fits=None):
    """Keep the memory comparison and test untried alternatives in spare slots."""
    available = set(order)
    reusable = reusable & available
    groups = {arm: set(_comparison_group(arm, controls)) for arm in order}
    chosen = {arm for group in groups.values() if group <= reusable for arm in group}

    def include(arm):
        group = groups.get(arm)
        if (group is None or not group <= available or len((chosen | group) - reusable) > cold_slots
                or (fits is not None and not fits(chosen | group))):
            return False
        chosen.update(group)
        return True

    for arm in dict.fromkeys(anchors):
        include(arm)
    challengers = []
    # The reference, memory arm, and their controls have already reserved
    # their slots. Account for a deferred arm's entire group before adding it.
    for arm in deferred:
        if arm not in chosen and include(arm):
            challengers.append(arm)
            # Another physical tier can use its deferred screening launch only
            # when both tiers were skipped by that round.
            medium = COLD_HISTORY_MEDIA.get(arm)
            if medium is not None and arm in unused_screening:
                for other in deferred:
                    other_medium = COLD_HISTORY_MEDIA.get(other)
                    if (other_medium is not None and other_medium != medium
                            and other in unused_screening and other not in chosen and include(other)):
                        challengers.append(other)
                        break
            break
    for arm in order:
        include(arm)
    return [arm for arm in order if arm in chosen] or order[:1], challengers


def _same_trial_context(earlier, later):
    fields = ("pilot_launch_mode", "pilot_communicator_reused_by_rank", "orbit_execution",
              "rank_geometry", "admitted_batches", "admitted_queue_capacities", "admitted_hash_owner_cuts",
              "dense_generation_shape", "dense_mixed_interval_shape",
              "dense_weighted_interval_geometry", "dense_weighted_interval_workspace", "cyclic_phase_rank",
              "dense_owner_migration_depths", "dense_owner_migration_pairs", "dense_direct_owner_pairs",
              "dense_joint_shape", "dense_joint_policy",
              "compact_carousel_shape", "compact_hash_pin_shape", "mixed_push_shape", "dense_mixed_tail_policy",
              "xor_push_shape", "xor_pull_exchange", "dense_first_pull_depth", "dense_pull_layers_by_rank",
              "physical_devices_by_rank", "physical_work_identity", "physical_peak_scope")
    if later.get("reused_full_pilot") or any(earlier.get(k) != later.get(k) for k in fields):
        return False
    before, after = (row.get("physical_baseline_bytes_by_rank") for row in (earlier, later))
    # A peak comparison can charge bytes of drift. There is no measured
    # conversion from a changed idle allocation to a timing correction.
    return before == after


def _cold_archive_probe(graph, inventory, depth):
    """Limit the diagnostic launch, never infer completion from a domain bound."""
    if (len(inventory) < 2 or type(depth) is not int or not 1 <= depth <= _PILOT_DEPTH
            or graph.action_kind != "permutation"):
        return False
    for row in inventory:
        reserve = row.get("additional_reserve_bytes")
        free = row.get("free_bytes")
        if (row.get("nccl_warmed") is not False or type(reserve) is not int
                or reserve < 2 << 30 or reserve != row.get("cold_additional_reserve_bytes")
                or type(free) is not int or free <= reserve):
            return False
    return _small_action_screen(graph, archive=True, inventory=inventory)


def _small_action_screen(graph, domain_floor=None, *, archive=False, inventory=None):
    """Check whether a fully skewed successor wave fits the current headroom.

    This is a sufficient size screen for the logical rows only. The native
    planner admits actual buffers and the pilot deadline still limits time.
    """
    from collections import Counter
    from .permutation_coordinates import multiset_domain, position_components

    width, degree = graph.state_elements, graph.generator_count
    # Each visited state emits one successor per action and at most one
    # additional archive row. No speed or compression assumption enters.
    if not width or not degree:
        return False
    budgets = []
    for row in inventory or ():
        free = row.get("free_bytes")
        reserve = row.get("additional_reserve_bytes")
        if type(free) is not int or type(reserve) is not int or not 0 <= reserve < free:
            return False
        physical = row.get("physical_free_bytes", free)
        if type(physical) is not int or physical <= reserve:
            return False
        budgets.append(min(physical, free) - reserve)
    limit = min(budgets, default=0) // (8 * width * (degree + int(archive)))
    if not limit:
        return False
    # The smallest admitted rank box bounds reachable states even when the
    # first probe uses hash storage. Never substitute a user size estimate.
    if type(domain_floor) is int and 0 < domain_floor <= limit:
        return True
    # graph.action deep-copies the generators. Use the startup oracle's
    # Python vector footprint estimate, not its edge count. Include the
    # seed and one successor. Matrix rows cannot exceed flattened width.
    rows_per_move = width if graph.action_kind == "matrix" else 1
    from .host_memory import inventory as host_inventory
    available = host_inventory()["available_bytes"]
    if available is None or (degree * rows_per_move + 2) * _startup_vector_bytes(width) > available:
        return False
    if graph.action_kind == "matrix":
        action, seed = graph.action, graph.start
        moves = action["generators"]
        rows, cols = action["rows"], action["cols"]
        modulus = max(g["modulo"] for g in moves)
        # A row can vary in one column and remain constant in another.
        # Seed changes use the graph's exact wrap-before-mod semantics.
        # Propagate along every nonzero dependency, including generators
        # fixing the seed. Left multiplication never mixes columns.
        readers = [set() for _ in range(rows)]
        changing = set()
        for label, move in enumerate(moves):
            child = graph.successor(seed, label)
            changing.update(i for i, x in enumerate(child) if x != seed[i])
            for index, weight in enumerate(move["matrix"]):
                if weight:
                    readers[index % rows].add(index // rows)
        if not changing:
            return True
        if any(not g["modulo"] for g in moves):
            return False
        pending = list(changing)
        states, outside = 1, False
        while pending:
            index = pending.pop()
            states *= modulus
            outside |= not 0 <= seed[index] < modulus
            if states > limit:
                return False
            row, column = divmod(index, cols)
            for reader in readers[row]:
                dst = reader * cols + column
                if dst not in changing:
                    changing.add(dst)
                    pending.append(dst)
        # All nonempty words end in the modular box. A noncanonical
        # seed contributes at most one additional state.
        return states + int(outside) <= limit
    if graph.action_kind != "permutation":
        return False
    # A permutation preserves each position orbit's multiset independently.
    # Different orbits may move together, so this product is only a bound.
    seed = graph.start
    if multiset_domain(Counter(seed).values()) <= limit:
        return True
    states = 1
    for block in position_components(len(seed), graph.action["generators"]):
        states *= multiset_domain(Counter(seed[i] for i in block).values())
        if states > limit:
            return False
    return True


def _retain_fixed_capacity(selected, evidence, domains):
    """A prefix timing cannot establish that a growing history fits the full graph."""
    rows = evidence.get("attempts", ())
    if (evidence.get("scope") == "FULL_BFS" or evidence.get("reused")
            or any(r.get("scope") == "FULL_BFS" for r in rows)):
        return selected, evidence
    latest = {}
    for row in rows:
        key = row["candidate"]
        if (row.get("reason") in {"PILOT_DEADLINE", "STARTUP_BUDGET"}
                and latest.get(key, {}).get("fixed_domain")
                and not any(row.get(k) for k in ("admission", "capacity_stop", "comparison_excluded"))):
            continue
        latest[key] = row
    current = latest.get(selected, {})
    if ((current.get("fixed_domain") or current.get("bitmap_domain_by_rank") or selected in domains)
            and current.get("scope") and not current.get("admission") and not current.get("capacity_stop")):
        return selected, evidence
    eligible = [r for r in latest.values() if r.get("fixed_domain")
                and r.get("scope") == "MATCHED_PREFIX" and len(r.get("layer_sizes", ())) > 1
                and not any(r.get(k) for k in ("capacity_stop", "comparison_excluded", "admission"))]
    if not eligible:
        return selected, evidence
    # Use only matched measurements to distinguish equally feasible arenas.
    times = evidence.get("compared_seconds", {})
    best = min(eligible, key=lambda r: times.get(r["candidate"]) or float("inf"))
    replay = evidence.get("allocated_replay") or {}
    if (replay.get("selected") and set(replay.get("replay_regret_seconds", {})) ==
            {r["candidate"] for r in eligible} and all(
                r["layer_sizes"] == evidence.get("matched_layer_sizes")
                and r.get("wall_seconds") == replay["prefix_wall_seconds"][r["candidate"]] for r in eligible)):
        best = next(r for r in eligible if r["candidate"] == replay["selected"])
    key = best["candidate"]
    decision = dict(evidence, selected=key, status="FIXED_DOMAIN_CAPACITY",
                    selected_fixed_domain=best["fixed_domain"], scope="MATCHED_PREFIX",
                    speed_status="UNVERIFIED", matched_layer_sizes=best["layer_sizes"],
                    prefix_choice=selected, capacity_reason="FULL_ALLOCATION_VS_UNPROVEN_HISTORY")
    _bind_selected_pilot(decision, best)
    for field in ("compared_seconds", "compared_candidates", "timing_basis", "balanced_reference"):
        if field in decision:
            decision["prefix_" + field] = decision.pop(field)
    return key, decision


def _prefer_allocated_history(screen, winner, finalists, orbits, domains, *, capacity=False):
    """Stop a sparse race when only growing histories made the final.

    A faster prefix does not prove that a growing visited set fits. This
    is a capacity preference, never an extrapolated speed measurement.
    """
    statuses = {"MEASURED"}
    if capacity:
        statuses.update(("PHYSICAL_PEAK_UNAVAILABLE", "NO_ADMISSIBLE_MEMORY_GAIN"))
    if screen.get("scope") != "MATCHED_PREFIX" or screen.get("status") not in statuses:
        return None
    rows = screen["attempts"]
    if not any(r.get("admission") in {"BITMAP_DOMAIN_NO_VRAM", "DENSE_BITMAP_NO_VRAM"}
               for r in rows):
        return None
    key, decision = _retain_fixed_capacity(winner, screen, domains)
    if (key not in orbits or decision.get("status") != "FIXED_DOMAIN_CAPACITY"
            or key not in screen.get("compared_seconds", {})):
        return None
    # In capacity mode the same arena can already have qualified as a
    # finalist by time. Only a distinct allocation is a competitor.
    challengers = [k for k in finalists if not capacity or k != key]
    if (any(k in orbits or k in domains for k in challengers)
            or any(r.get("fixed_domain") or r.get("bitmap_domain_by_rank")
                   for r in rows if r["candidate"] in challengers)):
        return None
    proof = decision["selected_fixed_domain"]
    sizes = decision["matched_layer_sizes"]
    if (proof.get("scope") != "FIXED_DEVICE_ARENAS" or len(sizes) < 3
            or not _growing_beyond_block(sizes, proof["domain"])):
        return None
    if capacity:
        # Skip the timed completion retry only if the prefix choice also
        # minimizes allocation on every rank. This does not prove a physical
        # peak or a slowdown ratio against a different execution plan.
        chosen = proof["allocated_bytes_by_rank"]
        for row in rows:
            other = row.get("fixed_domain")
            if not other or row["candidate"] == key:
                continue
            peer = other.get("allocated_bytes_by_rank", ())
            if (other.get("domain") != proof["domain"] or len(peer) != len(chosen)
                    or any(a > b for a, b in zip(chosen, peer))):
                return None
        decision["public_balanced_slowdown_status"] = "UNVERIFIED"
    return key, dict(decision, final_round_skipped="SPARSE_GROWING_HISTORY_ONLY",
                     deferred_finalists=challengers)


def _diverse_prefix_finalists(screen, ordered, controls, domains, depth):
    """Recheck distinct execution families when a growing prefix barely samples the arena."""
    if screen.get("scope") != "MATCHED_PREFIX":
        return None
    sizes = screen.get("matched_layer_sizes") or ()
    if len(sizes) < 3 or len(sizes) > depth or sizes[-1] <= sizes[-2]:
        return None
    times = screen.get("compared_seconds", {})
    rows = {r["candidate"]: r for r in screen["attempts"]
            if r["candidate"] in times and r["candidate"] in ordered
            and r.get("scope") == "MATCHED_PREFIX"
            and not any(r.get(k) for k in ("comparison_excluded", "admission", "capacity_stop"))}
    fixed = []
    dense = []
    for key, row in rows.items():
        proof = row.get("fixed_domain") or {}
        if proof.get("scope") == "FIXED_DEVICE_ARENAS" and _growing_beyond_block(sizes, proof.get("domain", 0)):
            fixed.append(key)
        elif key in domains or row.get("bitmap_domain_by_rank"):
            dense.append(key)
    if not fixed or not dense:
        return None
    orbit = min(fixed, key=times.get)
    reference = screen.get("balanced_reference", screen.get("selected"))
    if reference not in dense or controls.get(orbit) or not admission_only_execution_eligible(orbit):
        return None
    # Preserve a materially smaller allocation as well as the early speed leader.
    compact = min(fixed, key=lambda k: max(rows[k]["fixed_domain"]["allocated_bytes_by_rank"]))
    group = list(dict.fromkeys([orbit, compact, *_comparison_group(reference, controls),
                               *_comparison_group(screen["selected"], controls)]))
    if not set(group).issubset(rows):
        return None
    return group


def _same_route_program(old, new, world):
    # The number of producer rows is the variable under test. Every
    # other field, including arithmetic and rank placement, must match.
    if (not old or not new or len(old.get("shape", ())) != world or len(new.get("shape", ())) != world
            or dict(old, shape=new["shape"]) != new):
        return False
    for before, after in zip(old["shape"], new["shape"]):
        a, b = before.get("producer_rows"), after.get("producer_rows")
        if type(a) is not int or type(b) is not int or not 0 < a <= b or dict(before, producer_rows=b) != after:
            return False
    return True


def _cohort_comparison(original, wider, offer, record):
    """Hold the physical map fixed for each matched change of tile or program."""
    from .pilot_value import matched_rate_evidence

    target = offer["proposed_batch"]
    program = offer["kind"] == "program"
    replacements = offer["alternatives"]
    rows = {replacements[row["candidate"]]["replacement"]: row for row in original["attempts"]}
    attempts = wider["attempts"]
    for row in attempts:
        part = row.get("layer_sizes") or row.get("checkpoint_layer_sizes")
        if part:
            _check_prefix(tuple(part), row.get("scope") == "FULL_BFS", tuple(original["matched_layer_sizes"]), False)
    if (wider.get("status") != original["status"]
            or wider.get("final_round_skipped") != "HASH_STORAGE_LOWER_BOUND"
            or wider.get("hash_storage_proof") != original["hash_storage_proof"]
            or wider.get("matched_layer_sizes") != original["matched_layer_sizes"]
            or wider.get("selected_fixed_domain") != original["selected_fixed_domain"]
            or [row["candidate"] for row in attempts] != list(rows)):
        return "COHORT_INCOMPLETE"
    for row in attempts:
        previous = rows[row["candidate"]]
        plans, initial = row.get("rank_geometry"), previous["rank_geometry"]
        route = row.get("committed_route")
        if (row.get("reason") != "PROFILE_HASH_FOOTPRINT" or not route
                or row.get("comparison_excluded") not in (None, "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING")
                or any(row.get(k) != previous.get(k) for k in (
                    "pilot_launch_mode", "pilot_communicator_reused_by_rank"))
                or not program and not _same_route_program(
                    previous.get("cyclic_phase_rank"), row.get("cyclic_phase_rank"), len(initial))
                or not plans or len(plans) != len(initial)
                or not row.get("admitted_batches") or not row.get("admitted_queue_capacities")
                or len(row["admitted_batches"]) != len(plans)
                or len(row["admitted_queue_capacities"]) != len(plans)):
            return "ROUTE_RECEIPT_UNAVAILABLE"
        if program:
            old, new = previous.get("cyclic_phase_rank"), row.get("cyclic_phase_rank")
            if (not old or not new
                    or old.get("generation_operator") == new.get("generation_operator")
                    or dict(old, generation_operator=None) != dict(new, generation_operator=None)
                    or not _same_dense_launch_shape(initial, plans)
                    or row["admitted_batches"] != previous["admitted_batches"]
                    or row["admitted_queue_capacities"] != previous["admitted_queue_capacities"]
                    or [r["queue_batch_ceiling"] for r in route["ranks"]] != [
                        r["queue_batch_ceiling"] for r in previous["committed_route"]["ranks"]]):
                return "PROGRAM_OR_ROUTE_DRIFT"
            continue
        # One source can be saturated while another gains useful rows.
        # Require a monotone change on every rank, and a real increase
        # in usable queue width somewhere in this matched plan.
        old_ranks = previous["committed_route"]["ranks"]
        new_ranks = route["ranks"]
        if len(old_ranks) != len(initial) or len(new_ranks) != len(plans):
            return "ROUTE_RECEIPT_UNAVAILABLE"
        widened = []
        for i, (a, b) in enumerate(zip(initial, plans)):
            old_limit = old_ranks[i]["queue_batch_ceiling"]
            new_limit = new_ranks[i]["queue_batch_ceiling"]
            if (b["batch"] != target or b["capacity"] < target
                    or any(a[k] != b[k] for k in ("shards", "world", "state_bytes"))
                    or row["admitted_batches"][i] < previous["admitted_batches"][i]
                    or row["admitted_queue_capacities"][i] < previous["admitted_queue_capacities"][i]
                    or not 0 < old_limit <= new_limit <= row["admitted_batches"][i]):
                return "WIDER_ROUTE_NOT_INSTALLED"
            if new_limit > old_limit:
                widened.append(i)
        if not widened:
            return "WIDER_ROUTE_NOT_INSTALLED"
        record.setdefault("widened_ranks", {})[row["candidate"]] = widened
    leader = rows[replacements[original["selected"]]["replacement"]]
    chosen = next((row for row in attempts if row["candidate"] == wider.get("selected")), None)
    if not chosen or not _seconds(chosen.get("native_seconds")):
        return "COHORT_INCOMPLETE"
    # Require a strict win against both the earlier winning plan and
    # the same ownership policy at the previous geometry.
    comparisons = record.setdefault("matched_rates", {})
    for previous in (leader, rows[wider["selected"]]):
        if previous["candidate"] in comparisons:
            continue
        a, b = previous["committed_route"]["stamps"], chosen["committed_route"]["stamps"]
        rates = matched_rate_evidence(original["matched_layer_sizes"], a, b)
        comparisons[previous["candidate"]] = rates
        from .resident_route import continuation_cost
        forecast = continuation_cost(previous, chosen, original["matched_layer_sizes"],
                                     original["selected_fixed_domain"]["domain"], _clock_error)
        if forecast is not None:
            record.setdefault("continuation", {})[previous["candidate"]] = forecast
            if not forecast["improves"]:
                return "UNCONFIRMED_PHASE_GAIN"
            continue
        if (len(a) != len(b) or len(a) <= 2 or not _seconds(chosen.get("native_seconds"))
                or (a[-1] - a[1]) - (b[-1] - b[1]) <= _clock_error(a[-1], b[-1])
                or previous["native_seconds"] - chosen["native_seconds"] <= _clock_error(
                    previous["native_seconds"], chosen["native_seconds"])):
            return "NO_MATCHED_IMPROVEMENT"
        if not rates or not rates["improves"]:
            return "UNCONFIRMED_PHASE_GAIN"
    if record.get("continuation"):
        return "PROJECTED_MATCHED_CONTINUATION"
    return "MEASURED_PROGRAM_PREFIX" if program else "MEASURED_WIDER_PREFIX"


def _price_resident_cohorts(graph, launch, options, deadline, selected, evidence):
    from .resident_route import price_repeated_axis, resident_offers

    start = monotonic()
    initial_seconds = evidence["seconds"]
    attempted = set()
    measured = {row["candidate"] for row in evidence["attempts"]}
    history = []
    accepted = []
    snapshots = {}
    while monotonic() < deadline:
        choices = []
        for offer in resident_offers(evidence, options.get("capacity_inventory"), deadline - monotonic()):
            target = offer["proposed_batch"]
            trials = tuple(row["replacement"] for row in offer["alternatives"].values())
            current = tuple(offer["alternatives"])
            # Do not re-buy an arm at a geometry that was already observed.
            attempted.add((current, offer["current_batch"]))
            if (trials, target) not in attempted:
                choices.append((price_repeated_axis(evidence, offer, accepted), trials, target))
        if not choices:
            break
        # The less favorable of the two models sets the net value.
        # When the observations do not distinguish two new effects,
        # prefer the smaller projected allocation at equal expected value.
        def value(item):
            offer = item[0]
            return (offer["probe"], min(m["net_seconds"] for m in offer["scenarios"].values()),
                    -offer["projected_extra_bytes_per_rank"])

        offer, trials, target = max(choices, key=value)
        record = dict(offer=offer, promoted=False, competing=[
            {k: row[k] for k in ("kind", "proposed_batch", "projected_extra_bytes_per_rank", "scenarios")}
            for row, _, _ in choices if row is not offer])
        history.append(record)
        field = "program_experiment" if offer["kind"] == "program" else "route_batch_experiment"
        if not offer["probe"] or any(m["charged_seconds"] > deadline - monotonic()
                                     for m in offer["scenarios"].values()):
            record["reason"] = "NO_POSITIVE_FEASIBLE_TRIAL"
            snapshots.setdefault(field, record)
            break
        snapshots.setdefault(field, record)
        attempted.add((trials, target))
        domain = evidence["selected_fixed_domain"]["domain"]
        winner, other = _compare_execution(
            graph, ("current", *trials), "balanced", deadline, launch,
            dense_domains={key: domain for key in trials},
            dense_recipes=evidence["dense_plan_recipes"], pilot_directory=options.get("pilot_directory"),
            reference_prefix=evidence["cpu_prefix"], capture_counts=options.get("capture_counts"),
            portfolio_domain_floor=domain, reference_storage=options["reference_storage"],
            capacity_screen=True, hash_stop_supported=True, route_batch=target,
            inherited_bounds=evidence.get("graph_bounds"),
        )
        measured.update(row["candidate"] for row in other["attempts"])
        decision = _cohort_comparison(evidence, other, offer, record)
        promote = decision in ("MEASURED_WIDER_PREFIX", "MEASURED_PROGRAM_PREFIX",
                               "PROJECTED_MATCHED_CONTINUATION")
        record.update(reason=decision, promoted=promote, other_selected=(selected if promote else winner))
        secondary = evidence if promote else other
        record["other"] = {k: secondary[k] for k in (
            "attempts", "coordinate_layout_comparisons", "resident_layout_offer",
            "resident_layout_offers", "resident_layout_decisions", "status", "seconds"
        ) if k in secondary}
        if promote:
            # A later non-winning reverse probe on another geometry must
            # not erase the actual source of the active program or batch.
            snapshots[field] = record
            accepted.append((offer, evidence["attempts"], other["attempts"]))
            selected = winner
            evidence = dict(other, candidates=evidence["candidates"], excluded=evidence.get("excluded", {}),
                            dense_plan_recipes=evidence["dense_plan_recipes"],
                            coordinate_rank_domains=evidence["coordinate_rank_domains"],
                            product_rank_domains=evidence["product_rank_domains"])
        # Any further replay must be priced from the current cohort. A failed
        # launch or worker drift invalidates the availability assumptions.
        elif decision not in ("NO_MATCHED_IMPROVEMENT", "UNCONFIRMED_PHASE_GAIN"):
            break
    if not history:
        return selected, evidence
    return selected, dict(evidence, **snapshots, resident_experiments=history,
                          screening_deferred_candidates=[k for k in evidence["candidates"]
                                                         if k != "current" and k not in measured],
                          seconds=initial_seconds + (monotonic() - start))


def _resident_probe(candidates, requests, inventory, storage, controls, *, placements=None, bitmap_pressure=False):
    """Price a first *measurement*, never certify an allocation or reject HASH.

    A full append-only history cannot fit above optimistic_rows. Rolling
    banks may still fit. Prefer a probe that can also settle fixed storage
    and completion, using the native uniform partition and arena floor.
    """
    from ._topspin import _resident_floor, _ORBIT_MODES

    # A separately established bitmap shortfall also warrants comparing
    # arenas. It says nothing about the capacity of an append-only log.
    ceiling = (storage or {}).get("optimistic_rows")
    if not inventory or (not bitmap_pressure and type(ceiling) is not int):
        return None
    budgets = []
    for row in inventory:
        free, reserve = row.get("free_bytes"), row.get("additional_reserve_bytes", 0)
        if type(free) is not int or type(reserve) is not int or not 0 <= reserve < free:
            return None
        budgets.append(free - reserve)
    initial = tuple(row.get("device") for row in inventory)
    by_device = dict(zip(initial, budgets))
    pressure_by_key = {}
    placement_by_key = {}
    proposals = []
    for key in candidates:
        spec = requests.get(key) or {}
        domain, period = spec.get("rank_domain"), spec.get("n")
        moves, local = spec.get("rotation_moves"), spec.get("rotation_shifts")
        bits = spec.get("orbit_storage_bits", 3)
        if (controls.get(key) or spec.get("mode") != "dense" or spec.get("rotation_full_domain") is not True
                or "owner_ends" in spec or "arena" in spec or spec.get("orbit_kind") == "dihedral"
                or type(period) is not int or period <= 0 or type(domain) is not int or domain % period
                or domain <= 0 or (not bitmap_pressure and domain <= ceiling) or bits not in _ORBIT_MODES
                or not moves or type(local) is not int or not 0 < local <= len(moves)):
            continue
        devices = tuple((placements or {}).get(key, initial))
        if devices != initial and (not devices or None in initial or len(by_device) != len(initial)
                                   or not set(devices) <= by_device.keys()):
            # No headroom inference for GPUs absent from this inventory.
            continue
        capacity = budgets if devices == initial else [by_device[d] for d in devices]
        rings, world = domain // period, len(capacity)
        planes, slots = (3, 32) if bits == 3 else (1, 32 // (3 if bits == "packed3" else bits))
        floors = []
        for rank in range(world):
            states = ((rank + 1) * rings // world - rank * rings // world) * period
            floors.append(_resident_floor(4 * planes * ((states + slots - 1) // slots), states))
        if all(n <= budget for n, budget in zip(floors, capacity)):
            pressure_by_key[key] = capacity
            placement_by_key[key] = devices
            proposals.append(dict(candidate=key, domain=domain, arena_floor_bytes_by_rank=floors,
                                  off_ring_edges=domain * (len(moves) - local),
                                  append_only_row_ceiling=ceiling))
    if not proposals:
        return None
    from fractions import Fraction
    from .experiment_design import rotation_factors

    # Cold design only. A single-factor neighbour lets the experiment
    # model isolate one intervention. Count independent axes, never the
    # number of aliases of an arm. Index by all unchanged factors.
    buckets = {}
    keys = {}
    for row in proposals:
        k = row["candidate"]
        spec = requests[k]
        features = rotation_factors(spec) or {}
        if features and placements:
            features["devices"] = placement_by_key[k]
        axes = keys[k] = {}
        for name, value in features.items():
            fixed = tuple((axis, repr(v)) for axis, v in features.items() if axis != name)
            group = (row["domain"], spec["n"], name, fixed)
            axes[name] = group
            buckets.setdefault(group, set()).add(repr(value))

    def cold_design(row):
        axes = keys[row["candidate"]]
        isolated = sorted(name for name, group in axes.items() if len(buckets[group]) > 1)
        pressure = max(Fraction(size, available) for size, available in
                       zip(row["arena_floor_bytes_by_rank"], pressure_by_key[row["candidate"]]))
        row.update(isolatable_axes=isolated, peak_floor_fraction=float(pressure),
                   design="COLD_MATCHED_AXES_THEN_MEMORY_HEADROOM")
        # No timing prior. Equal designs retain catalogue order.
        return -len(isolated), pressure

    return min(proposals, key=cold_design)


def _resident_inputs(launch):
    placements = {k: group[1] for k, group in getattr(launch, "cost_groups", {}).items()
                  if k in getattr(launch, "placement_sources", {})}
    requests = dict(launch.rotation_choices)
    requests.update({k: spec for k, spec in getattr(launch, "live_rotations", {}).items() if k in placements})
    return requests, placements


def choose_execution(graph, candidates, preset, deadline, launch, *, allow_route_batch=False, **options):
    proposal = None
    if (preset == "balanced" and not options.get("save_all_states") and not options.get("admitted_fallback")
            and options.get("first_probe") is None and options.get("pilot_depth") is None
            and options.get("capture_counts") is not None and options.get("retained_counts") is not None
            and options.get("fixed_orbits") and getattr(launch, "rotation_choices", None)):
        candidates = tuple(candidates)
        requests, placements = _resident_inputs(launch)
        proposal = _resident_probe(
            [k for k in candidates if k in options["fixed_orbits"]], requests,
            options.get("capacity_inventory"), options.get("reference_storage"),
            _comparison_controls(candidates, excluded=options.get("excluded")), placements=placements)
        if proposal:
            options["opening_probe"] = proposal["candidate"]
    selected, evidence = _choose_execution_rounds(graph, candidates, preset, deadline, launch, **options)
    if proposal:
        evidence["resident_probe_proposal"] = proposal
    if (allow_route_batch and preset == "balanced" and not options.get("save_all_states")
            and options.get("hash_stop_supported") and options.get("reference_storage")
            and evidence.get("final_round_skipped") == "HASH_STORAGE_LOWER_BOUND"):
        selected, evidence = _price_resident_cohorts(graph, launch, options, deadline, selected, evidence)
    if options.get("save_all_states"):
        return selected, evidence
    return _retain_fixed_capacity(selected, evidence, options.get("dense_domains") or {})


def _choose_execution_rounds(graph, candidates, preset, deadline, launch, *, first_probe=None, dense_domains=None,
                     fallback=None, pilot_depth=None, excluded=None, admitted_fallback=False, pilot_directory=None,
                     pilot_layer_sizes=None, save_all_states=False, dense_recipes=None, adaptive_layout_screen=False,
                     capture_archive=None, capture_counts=None, direct_enumerated=False, reference_prefix=None,
                     fixed_orbits=(), capacity_inventory=None, local_orbits=(), retained_counts=None,
                     reference_storage=None, hash_stop_supported=False, opening_probe=None, orbit_bounds=None):
    """Screen an open portfolio, then spend the remaining budget on the finalists."""
    candidates = tuple(dict.fromkeys(candidates))
    # Screening can defer a smaller certified representation. Only
    # admitted candidates in the original portfolio veto the shortcut.
    domain_floor = min((n for k, n in (dense_domains or {}).items()
                        if k in candidates and type(n) is int and n > 0), default=None)
    # The internally proposed opener is a scheduling suggestion only.
    # Keep the ordinary comparison controls and a caller's pinned probe.
    if first_probe is None and opening_probe in candidates:
        first_probe = opening_probe
    else:
        opening_probe = None
    options = dict(first_probe=first_probe, dense_domains=dense_domains, dense_recipes=dense_recipes,
                   inherited_bounds=orbit_bounds,
                   portfolio_domain_floor=domain_floor,
                   fallback=fallback, excluded=excluded, admitted_fallback=admitted_fallback,
                   pilot_directory=pilot_directory, save_all_states=save_all_states, capture_archive=capture_archive,
                   capture_counts=capture_counts, direct_enumerated=direct_enumerated, reference_prefix=reference_prefix)
    started = monotonic()
    # Only the caller owning the immutable output may close the decision.
    # A benchmark callback with measurements alone is not a result holder.
    if (preset == "balanced" and not save_all_states and not admitted_fallback
            and capture_counts is not None and retained_counts is not None):
        # An explicit bound permits consumption, not an invitation to
        # purchase deeper probes using the unconstrained horizon.
        options["ready_counts" if pilot_depth is None else "bounded_counts"] = retained_counts
    if pilot_layer_sizes:
        options["certified_sizes"] = pilot_layer_sizes
    # An explicit capacity comparison must retain the other measured
    # arms even if the first launch happens to exhaust the graph.
    if preset == "maxmemory" and not save_all_states and pilot_depth is not None and len(candidates) > 1:
        options["allow_small_completion"] = False
    has_certified_extension = pilot_depth is not None and bool(pilot_layer_sizes) and len(candidates) > 1
    groups = _comparison_controls(candidates, excluded=excluded)
    speed_probe = (_balanced_coordinate_probe(candidates, dense_domains or {}, dense_recipes or {},
                                              cost_groups=getattr(launch, "cost_groups", None))
                   if preset == "maxmemory" else None)
    screen_slots = _screen_width(candidates, groups, preset, speed_probe)
    # Reserve a complete comparison even after a direct-first reorder.
    if (adaptive_layout_screen and preset == "balanced" and not save_all_states
            and capture_counts is not None and first_probe not in candidates and not has_certified_extension):
        family = _product_screen_order(candidates, candidates, dense_domains or {}, excluded)
        if family:
            screen_slots = max(screen_slots, max(candidates.index(k) for k in family) + 1)
    # An arm missing a required control remains a legal recovery route.
    # It cannot supply another measurable contrast that justifies a replay.
    available = set(candidates)
    comparable = sum(available.issuperset(_comparison_group(k, groups)) for k in candidates)
    bounded_screen = screen_slots < comparable
    if (bounded_screen and preset == "balanced" and not save_all_states
            and first_probe not in candidates and not has_certified_extension):
        cohort = _binary_pull_cohort(candidates, dense_domains or {}, dense_recipes or {},
                                     deadline - started, excluded)
        if not cohort and _MIXED_PUSH_ARM in candidates[screen_slots:] and _MIXED_PULL_ARM in candidates:
            domains = dense_domains or {}
            domain = domains.get(_MIXED_PUSH_ARM)
            group = _comparison_group(_MIXED_PULL_ARM, _comparison_controls(candidates, excluded=excluded))
            matched = tuple(dict.fromkeys(("ranked_dense_product", _MIXED_PUSH_ARM, *group)))
            priority = list(dict.fromkeys((candidates[0], "ranked_dense", *matched)))
            # A truncated screen would spend the entire first round on
            # materialized variants. Reserve one comparable direct family.
            if (type(domain) is int and domain > 0 and domain == domain_floor
                    and all(k in candidates for k in priority)
                    and all(domains.get(k) == domain for k in matched)
                    and _first_direct_counts(candidates, domains, dense_recipes or {},
                                             cost_groups=getattr(launch, "cost_groups", None)) == _MIXED_PUSH_ARM):
                cohort = dict(evidence_key="mixed_pull_schedule", candidates=priority,
                              reason="DIRECT_FAMILY_OUTSIDE_SCREEN", domain=domain,
                              model_status="SCHEDULING_ONLY")
        if cohort:
            # Avoid splitting the matched Pull comparison across rounds.
            # Keep the original deadline and visit each program at most once.
            return _compare_execution(graph, candidates, preset, deadline, launch,
                                      pilot_depth=pilot_depth, pull_cohort=cohort, **options)
    # A retained exact traversal can replace production even when there
    # is no finalist round. Keep the same admission and result contract
    # for both schedules. Never skip a required control of the chosen arm.
    early_arenas = ()
    if (capture_counts is not None and not save_all_states and pilot_depth is None
            and not admitted_fallback and (first_probe is None or first_probe in fixed_orbits)):
        early_arenas = tuple(k for k in fixed_orbits if k in candidates and not groups.get(k))
    retained_screen = (retained_counts if preset == "balanced" and not save_all_states
                       and not admitted_fallback and pilot_depth is None and first_probe is None else None)
    if (deadline <= started or not _needs_screen(candidates, groups,
                                                  pilot_depth if has_certified_extension else None)
            or (preset == "maxmemory" and not bounded_screen and not has_certified_extension
                and not fixed_orbits and not local_orbits and not reference_storage)):
        selected, evidence = _compare_execution(graph, candidates, preset, deadline, launch,
                                                pilot_depth=pilot_depth, early_arenas=early_arenas,
                                                retained_screen=retained_screen, **options)
        return _keep_dormant_mixed_pull(preset, selected, evidence)

    # Order the entire valid catalogue. Width protects only the first
    # matched experiment. Measured wall, not list length, ends exploration.
    screen_candidates = (
        _screening_cohort(candidates, len(candidates), preset, excluded=excluded, speed_probe=speed_probe,
                          dense_recipes=dense_recipes)
        if bounded_screen else candidates
    )
    options["completed_pilots"] = {}
    product_screen = ()
    if (bounded_screen and adaptive_layout_screen and preset == "balanced" and not save_all_states
            and not has_certified_extension and first_probe not in candidates and capture_counts is not None):
        product_screen = _product_screen_order(candidates, screen_candidates, dense_domains or {}, excluded)
    # Compute the bounded oracle once and reuse it in both rounds.
    if reference_prefix is None:
        options["reference_prefix"] = reference_prefix = startup_prefix(graph, deadline)
    priced = _priced_prefix(graph, reference_prefix, orbit_bounds)
    horizon, work_ceiling = _cold_horizon(priced, domain_floor)
    cap = pilot_depth if pilot_depth is not None else _PILOT_DEPTH
    screen_depth = cap if has_certified_extension else _observation_depth(
        priced, cap, degree=graph.generator_count, domain=domain_floor)
    # Fitting a logical successor wave is a capacity fact, not evidence
    # that extending every trial to the record limit pays for itself.
    # Retain any exact completion at the selected depth as usual.
    if not has_certified_extension and pilot_depth is not None and screen_depth == cap:
        # Nothing deeper can be requested. Share the caller's cap across
        # all alternatives once instead of duplicating the same observation.
        selected, evidence = _compare_execution(graph, candidates, preset, deadline, launch,
                                                pilot_depth=cap, early_arenas=early_arenas,
                                                retained_screen=retained_screen, **options)
        return _keep_dormant_mixed_pull(preset, selected, evidence)
    pressure = None
    if (bounded_screen and not save_all_states and not admitted_fallback and pilot_depth is None
            and not product_screen and "ranked_dense" not in screen_candidates
            and domain_floor == (dense_domains or {}).get("ranked_dense")
            and (first_probe is None or first_probe in (fixed_orbits or local_orbits))
            and _orbit_pressure_order(candidates, fixed_orbits or local_orbits,
                                      dense_domains or {}, capacity_inventory)):
        screen_candidates = (*screen_candidates, "ranked_dense")
    pressure_orbits = tuple(k for k in (fixed_orbits or local_orbits) if k in screen_candidates)
    if (not save_all_states and not admitted_fallback and pilot_depth is None
            and not product_screen and domain_floor == (dense_domains or {}).get("ranked_dense")
            and (first_probe is None or first_probe in pressure_orbits) and pressure_orbits):
        pressure = _orbit_pressure_order(screen_candidates, pressure_orbits, dense_domains or {}, capacity_inventory)
    if pressure and first_probe is None and getattr(launch, "rotation_choices", None):
        requests, placements = _resident_inputs(launch)
        design = _resident_probe(pressure_orbits, requests, capacity_inventory, reference_storage,
                                 groups, placements=placements, bitmap_pressure=True)
        if design:
            pressure["proposal"] = design
    winner, screening = _compare_execution(
        graph, screen_candidates, preset, deadline, launch,
        capacity_screen=(pilot_depth is None and not save_all_states
                         and not admitted_fallback and not first_probe),
        pressure_screen=pressure, reference_storage=reference_storage,
        hash_stop_supported=hash_stop_supported, capacity_direct=speed_probe,
        screen_width=screen_slots if not product_screen else None,
        retained_screen=retained_screen,
        early_arenas=() if product_screen else early_arenas,
        adaptive_cold_screen=(preset == "balanced" and not save_all_states and not has_certified_extension
                              and not product_screen and (opening_probe is not None or first_probe not in candidates)),
        pilot_depth=screen_depth, product_screen=product_screen, adaptive_layout_screen=(
            adaptive_layout_screen and not has_certified_extension and first_probe not in candidates
        ), **options,
    )
    if opening_probe is not None:
        # A preferred first sample cannot dictate the production replay.
        first_probe = options["first_probe"] = None
        screening["opening_probe"] = opening_probe
    if screening.get("screen_plan") is not None:
        screening["screen_plan"].update(
            depth_basis=("CALLER_CERTIFIED" if has_certified_extension else
                         "CERTIFIED_WORK_MEDIAN" if reference_prefix.get("stop") == "EXHAUSTED" else
                         "COLD_COST_RATIO_ENVELOPE" if reference_prefix.get("layer_sizes") else "NO_PREFIX"),
            degree=graph.generator_count, rank_domain_ceiling=domain_floor,
            reference_layers=len(reference_prefix.get("layer_sizes", [])), allowed_expansions=cap,
            observation_horizon=(cap if has_certified_extension else horizon),
            work_ceiling=work_ceiling,
            measurable_candidates=comparable)
    # Screening may itself prove a smaller orbit. Price remaining
    # transitions with it, never shrink an allocation or a required control.
    learned = _priced_prefix(graph, priced, screening.get("graph_bounds"))
    work_horizon, work_ceiling = _cold_horizon(learned, domain_floor)
    tried = {row["candidate"] for row in screening["attempts"]}
    deferred = [k for k in candidates if k not in tried]
    bounded_screen = bool(deferred) or bool(product_screen)
    reuse_finished = not bounded_screen and preset == "balanced" and not has_certified_extension
    if screening.get("final_round_skipped") in ("RESIDENT_DOMAIN_BEYOND_CAPACITY_STOP", "HASH_STORAGE_LOWER_BOUND"):
        tried = {a["candidate"] for a in screening["attempts"]}
        return _keep_dormant_mixed_pull(preset, winner, dict(screening, candidates=list(candidates),
            screening_deferred_candidates=[k for k in candidates if k not in tried]))
    if screening.get("final_round_skipped") == "RETAINED_EXACT_COUNTS":
        attempted = {row["candidate"] for row in screening["attempts"]}
        return winner, dict(screening, candidates=list(candidates), seconds=monotonic() - started,
                            screening_deferred_candidates=[k for k in candidates if k not in attempted])
    if screening.get("final_round_skipped") == "COMPLETE_FIXED_DOMAIN":
        return winner, dict(screening, candidates=list(candidates), seconds=monotonic() - started)
    if screening.get("screening_stop") == "SPARSE_FIXED_ARENA_BITMAP_REFUSED":
        capacity = _prefer_allocated_history(screening, winner, [candidates[0]], pressure_orbits,
                                             dense_domains or {}, capacity=preset == "maxmemory")
        if capacity:
            attempted = {row["candidate"] for row in screening["attempts"]}
            return capacity[0], dict(capacity[1], candidates=list(candidates), seconds=monotonic() - started,
                                     screening_deferred_candidates=[k for k in candidates if k not in attempted])
    if reuse_finished:
        # Preserve independent second samples for close full-run races.
        cached = options["completed_pilots"]
        archive_matches = not save_all_states or all(
            isinstance(report.get("state_archive"), dict)
            and report["state_archive"].get("layer_sizes") == list(report["layer_sizes"])
            for report in cached.values()
        )
        finished = {row["candidate"] for row in screening["attempts"]
                    if row.get("scope") == "FULL_BFS" and row.get("native_seconds") is not None
                    and not row.get("comparison_excluded")}
        # When only some arms finish, the all-complete fast exit below
        # cannot fire. Retain the exact comparable cohort and spend
        # the remaining time on unfinished challengers.
        times = screening.get("compared_seconds") or {}
        clear_partial = (
            1 < len(cached) < len(candidates) and screening.get("scope") == "FULL_BFS"
            # A timed-out reference only supplies a lower bound. Preserve
            # the independent comparison that carries this proof forward.
            and not screening.get("completed_faster_than_reference")
            and candidates[0] in cached
            and screening["status"] == "MEASURED" and set(times) == set(cached)
            and all(row["candidate"] in cached or row.get("reason") in _PILOT_TIMEOUTS
                    for row in screening["attempts"])
        )
        if (not archive_matches or not set(cached).issubset(finished)
                or len(cached) != 1 and not clear_partial):
            options.pop("completed_pilots")
    if (screening.get("completed_layout_screen") and screening["status"] == "MEASURED"
            and screening.get("scope") == "FULL_BFS" and winner in (
                screening["completed_layout_screen"]["canonical"], screening["completed_layout_screen"]["layout"])):
        tried = {row["candidate"] for row in screening["attempts"]}
        return winner, dict(screening, candidates=list(candidates),
                            screening_deferred_candidates=[key for key in candidates if key not in tried],
                            final_round_skipped="COMPLETE_LAYOUT_LAUNCH_OVERHEAD")
    if bounded_screen:
        screening["screening_deferred_candidates"] = deferred
    if screening["status"] in {"SMALL_EXACT_GRAPH", "SMALL_NATIVE_COMPLETE", "ARCHIVE_QUOTA_PREFIX"}:
        return winner, dict(screening, candidates=list(candidates))
    if (preset == "maxmemory" and len(screening["attempts"]) == len(candidates)
            and {row["candidate"] for row in screening["attempts"]} == set(candidates)
            and all(pilot_capacity_stop(row) for row in screening["attempts"])):
        # A deeper cap cannot create a timed cohort out of resource stops.
        # Retain every receipt for live production replanning. A pilot stop
        # does not prove that a fresh production arena will also fail.
        return winner, dict(screening, candidates=list(candidates),
                            final_round_skipped="ALL_PILOTS_CAPACITY_STOPPED",
                            speed_status="UNVERIFIED")
    options["allow_small_completion"] = False
    if preset == "balanced" and screening.get("scope") == "FULL_BFS" and screening["status"] == "MEASURED":
        times = screening["compared_seconds"]
        # The comparison can drop a completed arm, for example when its
        # adaptive branch never ran. That arm still covered the full graph.
        full_arms = {
            attempt["candidate"] for attempt in screening["attempts"]
            if attempt.get("scope") == "FULL_BFS"
            and attempt.get("layer_sizes") == screening["matched_layer_sizes"]
            and attempt.get("comparison_excluded") is None
        }
        if full_arms == set(candidates):
            fastest = min(times.values())
            # A second full run is a precision check. Avoid paying for another
            # worker launch if even the cheapest observed setup covers
            # the entire incumbent traversal. Repeats cannot fill missing arms.
            launch_overheads = {}
            for attempt in screening["attempts"]:
                key = attempt["candidate"]
                wall = _seconds(attempt.get("wall_seconds"))
                native = _seconds(attempt.get("native_seconds"))
                if (key in times and attempt.get("scope") == "FULL_BFS"
                        and attempt.get("layer_sizes") == screening["matched_layer_sizes"]
                        and not attempt.get("comparison_excluded") and not attempt.get("reused_full_pilot")
                        and wall and native):
                    launch_overheads[key] = min(wall - native, launch_overheads.get(key, wall - native))
            if fastest > 0 and launch_overheads.keys() == times.keys() and min(launch_overheads.values()) >= fastest:
                return winner, dict(screening, final_round_skipped="FULL_PORTFOLIO_REPROBE_OVERHEAD")
            # A precision replay of both completed arms has to beat
            # executing the incumbent once, even under perfect information.
            # Invalid cross-clock timings cannot justify this deferral.
            if (fastest > 0 and launch_overheads.keys() == times.keys()
                    and min(launch_overheads.values()) >= 0):
                return winner, dict(screening, final_round_skipped="FULL_PORTFOLIO_REPLAY_COST",
                                    remaining_native_seconds=fastest)
    if (
        preset == "maxmemory"
        and screening.get("scope") == "FULL_BFS"
        and screening["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
        and {arm["candidate"] for arm in screening["attempts"] if "guarded_peak_bytes" in arm}
        == set(candidates)
    ):
        # All plans already ran on the entire graph with compatible physical
        # peak evidence. A deeper checkpoint cannot add any comparable work.
        return winner, dict(screening, final_round_skipped="FULL_PORTFOLIO_MEASURED")
    # For an automatic local counts query the ordinary plan already proved
    # capacity. Bound further tuning by the cost of that actual traversal.
    # Equal completed work can establish capacity even when the live GPU
    # baselines differ. In that case keep current with no performance claim.
    if (preset == "maxmemory" and capture_counts is not None and not save_all_states
            and not admitted_fallback and not has_certified_extension
            and screening.get("scope") == "FULL_BFS"
            and (screening["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
                 or screening["status"] == "PHYSICAL_PEAK_UNAVAILABLE" and winner == "current")
            and "current" in screening.get("compared_seconds", {})
            and screening["attempts"]):
        anchor = screening["attempts"][0]
        cost = _seconds(anchor.get("wall_seconds"))
        chosen = [row for row in screening["attempts"] if row["candidate"] == winner]
        if (anchor["candidate"] == "current" and "external_trial" not in anchor
                and cost and 0 < (anchor.get("native_seconds") or 0) <= cost
                and len(chosen) == 1 and cost >= (chosen[0].get("native_seconds") or cost)
                and confirmed_capacity_cohort(screening, chosen[0])):
            return winner, dict(screening, candidates=list(candidates),
                                final_round_skipped="COMPLETE_CAPACITY_SCREEN_COST")
    # An aligned prefix uses derived timings at the common boundary. The raw
    # attempt timestamps may describe a longer run and cannot rank finalists.
    measured = screening.get("compared_seconds", {})
    ranked = sorted(measured, key=measured.__getitem__)
    priorities = [winner, *ranked]
    memory_choice = winner
    if ranked and preset == "maxmemory":
        # Retain the measured speed reference and the best memory alternative.
        # An arm that misses the slowdown limit on early layers can still
        # qualify on the larger matched workload in the final round.
        memory_ranked = sorted(
            (attempt for attempt in screening["attempts"]
             if attempt["candidate"] in measured and "guarded_peak_bytes" in attempt),
            key=lambda attempt: (attempt["guarded_peak_bytes"], measured[attempt["candidate"]]),
        )
        priorities = [winner, screening["balanced_reference"],
                      *(attempt["candidate"] for attempt in memory_ranked), *ranked]
        if winner == screening["balanced_reference"] and memory_ranked:
            memory_choice = memory_ranked[0]["candidate"]
    final_depth = pilot_depth
    if not ranked:
        # A missing reference can make the round inconclusive even when a
        # late candidate completed the entire graph. Preserve that candidate
        # before filling the remaining slots with unmeasured defaults.
        completed = [attempt for attempt in screening["attempts"]
                     if attempt.get("scope") == "FULL_BFS" and attempt.get("native_seconds") is not None
                     and attempt.get("comparison_excluded") is None]
        completed.sort(key=lambda attempt: attempt["native_seconds"])
        priorities = [*(attempt["candidate"] for attempt in completed), winner]
        if bounded_screen:
            priorities.extend(screen_candidates)
        if preset == "maxmemory":
            retry = _memory_retry_checkpoint(screening["attempts"], candidates[0], screen_depth)
            if retry is not None:
                final_depth, arm = retry
                priorities = [arm, *priorities]
                screening["memory_retry_checkpoint"] = final_depth
    if preset == "maxmemory" and screening.get("scope") == "FULL_BFS" and ranked:
        attempts = {arm["candidate"]: arm["reason"] for arm in screening["attempts"]}
        retry = [key for key in candidates if key not in attempts
                 or attempts[key] in _PILOT_TIMEOUTS | {"STARTUP_BUDGET"}]
        priorities = [winner, screening["balanced_reference"], *retry, *priorities]
    measured_pair = (preset == "balanced" and not save_all_states and not admitted_fallback
                     and not has_certified_extension and pilot_depth is None and not product_screen
                     and _measured_placement_reference(screening, winner, groups))
    reference = winner if measured_pair else candidates[0]
    final_order = list(dict.fromkeys([reference, *priorities, *candidates]))
    if (screening.get("priced_optional_deferrals") and screening.get("scope") == "MATCHED_PREFIX"
            and screening.get("status") == "MEASURED" and not has_certified_extension):
        # Don't silently schedule a declined optional trial in a fresh process.
        # A changed phase, recovery or mandatory control has its own decision.
        priced = set(screening["priced_optional_deferrals"])
        required = {k for group in groups.values() for k in group}
        priced.difference_update(required | {reference, winner})
        final_order = [k for k in final_order if k not in priced]
    if _MIXED_PULL_ARM in final_order:
        late_probe = _mixed_pull_boundary_probe(preset, winner, screening, final_depth)
        if late_probe is not None:
            # Keep the dormant hybrid adjacent to its measured control.
            final_order.remove(_MIXED_PULL_ARM)
            final_order.insert(final_order.index(winner) + 1, _MIXED_PULL_ARM)
            screening["mixed_pull_late_probe"] = late_probe
    if any(attempt.get("scope") == "FULL_BFS" for attempt in screening["attempts"]):
        # A shorter replay can hide a capacity failure already observed on this
        # graph. Keep the failed arm in screening evidence and spend the final
        # budget on alternatives that have not hit a storage limit.
        exhausted = {attempt["candidate"] for attempt in screening["attempts"]
                     if attempt.get("capacity_stop") is not None
                     or attempt.get("admission") in EXECUTION_MEMORY_REFUSALS}
        final_order = [candidate for candidate in final_order if candidate not in exhausted]
        if exhausted:
            screening["excluded_from_final_by_capacity"] = sorted(exhausted)
    beaten = screening.get("completed_faster_than_reference") or {}
    control = beaten.get("complete_control")
    if (bounded_screen and preset == "balanced" and control in options.get("completed_pilots", {})
            and winner in options["completed_pilots"] and screening.get("scope") == "FULL_BFS"):
        # A timed prefix whose committed work already costs more than a
        # complete reference cannot win by doing more work in this round.
        # Retain its scope separately and use a completed anchor instead.
        limit = beaten["completed_native_seconds"]
        slow = {a["candidate"] for a in screening["attempts"]
                if a.get("reason") in _TIME_REASONS and (a.get("commit_seconds") or 0) > limit}
        dependencies = _comparison_controls(candidates, excluded=excluded)
        final_order = [control, *(key for key in final_order if key != control
                                  and slow.isdisjoint(_comparison_group(key, dependencies)))]
        screening["excluded_from_final_by_elapsed_time"] = sorted(slow)
    controls = _comparison_controls(candidates, excluded=excluded)
    reusable = {key for key, report in options.get("completed_pilots", {}).items()
                if key in final_order and len(report["layer_sizes"]) <= (final_depth or _PILOT_DEPTH)}
    available = max(0., deadline - monotonic())
    prices = _final_replay_prices(final_order, screening["attempts"], reusable,
                                  getattr(launch, "cost_groups", None) or getattr(launch, "launch_paths", None),
                                  screening.get("matched_layer_sizes"))
    slots = _replay_slots(final_order, reusable, prices, available)

    def fits(group):
        return _replay_fits(group, reusable, prices, min(available, deadline - monotonic()))

    screening["followup_budget"] = dict(remaining_seconds=available,
                                        cold_price_seconds=max(prices.values(), default=None),
                                        replay_seconds_by_candidate=prices,
                                        unpriced=sorted(set(final_order) - reusable - prices.keys()),
                                        fresh_slots=slots, reusable=sorted(reusable))
    uneconomic = set()
    if (preset == "balanced" and not save_all_states and not admitted_fallback
            and pilot_depth is None and not product_screen
            and not options.get("completed_pilots") and not has_certified_extension
            and screening.get("scope") == "MATCHED_PREFIX" and screening.get("status") == "MEASURED"):
        from .pilot_value import rank_challengers

        # Every admitted injective rank codec bounds the same reachable
        # states, even when the timing leader stores them in a hash table.
        # Keep this local to pricing. Never claim a fixed allocation for it.
        pricing_domains = {winner: work_ceiling} if work_ceiling is not None else {}
        opportunity = _replay_opportunity(screening["attempts"], pricing_domains, winner=winner,
                                           matched=screening.get("matched_layer_sizes"))
        if opportunity is not None and not fixed_orbits:
            # With no completed result, each finalist owes a fresh wall.
            # Apply the opportunity ceiling to each complete group. An
            # unpriced placement cannot inherit another placement's wall.
            budget = opportunity["avoidable_seconds"]
            available = min(available, budget)
            slots = min(slots, _replay_slots(final_order, reusable, prices, available))
            screening["followup_budget"].update(fresh_slots=slots, opportunity=opportunity)

        dependencies = _comparison_controls(candidates, excluded=excluded)
        protected = set(_comparison_group(winner, dependencies)) | {reference, winner}
        optional = [k for k in final_order if k in measured and k not in protected and not dependencies.get(k)
                    and not any(k in group for group in dependencies.values())]
        # Score the complete optional queue before allocating measured slots.
        # _compare_execution still enforces the actual remaining deadline.
        # A single optional intervention competes with doing nothing
        # after the reference and its controls, not all other challengers
        # launched simultaneously.
        reserved = fsum(prices.get(k, 0.) for k in protected - reusable)
        slot = max(0., available - reserved) if slots else 0.
        scores = rank_challengers(screening["attempts"], winner, optional,
                                  screening.get("matched_layer_sizes"), slot,
                                  domain=work_ceiling)
        if scores:
            # Keep the measured order if either the phase model or frontier
            # growth changes the preference. Both trials can hit the same cap.
            ranked_probes = list(scores)
            for i in range(1, len(ranked_probes)):
                for j in range(i, 0, -1):
                    left, right = ranked_probes[j - 1:j + 1]
                    lhs, rhs = scores[left]["net_seconds"], scores[right]["net_seconds"]
                    if lhs == rhs or any(x > y for x, y in zip(lhs, rhs, strict=True)):
                        break
                    ranked_probes[j - 1:j + 1] = [right, left]
            queue = iter(ranked_probes)
            final_order = [next(queue) if k in scores else k for k in final_order]
            uneconomic = {k for k in scores if scores[k]["defer"] and k not in fixed_orbits}
            screening["bayesian_challengers"] = dict(
                model="paired_rate_v4", calibration="UNVERIFIED", anchor=winner,
                estimated_slot_seconds=slot, scores=scores, order=ranked_probes,
                priors=["persistent", "reset"], workloads=["exchangeable", "recent"],
                defer_candidates=[k for k in ranked_probes if k in uneconomic], deferred=[],
            )
    finalists, _ = _priced_final_cohort(final_order, [*final_order[:1], winner], [], controls,
                                           reusable, slots, set(), fits=fits)
    if bounded_screen and preset == "maxmemory":
        anchors = [*final_order[:1], screening["balanced_reference"], memory_choice] if ranked else final_order[:2]
        # A cold-start timeout is not a measurement of the direct reference.
        # Use a spare finalist slot before trying a new storage tier. Keep the
        # same collective launch bound and never retry a capacity refusal.
        if (speed_probe in final_order and speed_probe not in anchors
                and len(set(anchors) - reusable) < slots
                and any(row["candidate"] == speed_probe and row["reason"] in _PILOT_TIMEOUTS | {"STARTUP_BUDGET"}
                        and not row.get("capacity_stop") and not row.get("admission")
                        and not row.get("comparison_excluded") for row in screening["attempts"])):
            anchors.append(speed_probe)
            final_order.remove(speed_probe)
            final_order.insert(1, speed_probe)
        challengers = _prioritize_cold_placement(
            final_order, anchors, screening["attempts"], screening["screening_deferred_candidates"], reusable,
        )
        finalists, challengers = _priced_final_cohort(
            final_order, anchors, challengers, _comparison_controls(candidates, excluded=excluded),
            reusable, slots, set(screening["screening_deferred_candidates"]), fits=fits,
        )
        if challengers:
            screening["deferred_final_probe"] = challengers[0]
            if len(challengers) > 1:
                screening["deferred_final_probes"] = challengers
    elif screening.get("completed_product_screen"):
        # Only the observed saturation trigger below can add a new cohort.
        # Keep both direct controls even when their timestamps were slower.
        finalists = list(product_screen)
    elif (bounded_screen and not reusable and screening.get("scope") == "MATCHED_PREFIX" and ranked
          and len(finalists) == slots):
        proposed, challenger = _deferred_final_probe(
            final_order, finalists, screening["screening_deferred_candidates"], winner, candidates, excluded=excluded,
        )
        if challenger is not None and fits(proposed):
            finalists = proposed
            screening["deferred_final_probe"] = challenger
    # When the hybrid advances, reserve its matched one-shard control.
    # If the product arm already uses one shard, the compiler omits the
    # duplicate push recipe and the product arm itself is the control.
    diverse = None
    if (not save_all_states and not admitted_fallback and pilot_depth is None
            and not options.get("completed_pilots")):
        diverse = _diverse_prefix_finalists(screening, final_order, controls,
                                            dense_domains or {}, final_depth or _PILOT_DEPTH)
    if diverse and slots >= len(diverse) and fits(diverse):
        finalists = diverse
        options["first_probe"] = diverse[0]
        screening["diverse_prefix_finalists"] = list(diverse)
    elif (fixed_orbits and preset == "maxmemory" and not save_all_states and capture_counts is not None
            and first_probe is None and pilot_depth is None and not admitted_fallback
            and candidates[0] == "current" and not options.get("completed_pilots")):
        # The growing baseline can win a sparse prefix yet lack any proof
        # for the full history. Give its certified alternative a finalist
        # slot before spending the budget on unbounded histories.
        key, trial = _retain_fixed_capacity(candidates[0], screening, dense_domains or {})
        if (trial.get("status") == "FIXED_DOMAIN_CAPACITY" and key in fixed_orbits
                and key in final_order and trial["selected_fixed_domain"].get("scope") == "FIXED_DEVICE_ARENAS"):
            capacity = _prefer_allocated_history(screening, winner, finalists, fixed_orbits,
                                                  dense_domains or {}, capacity=True)
            if capacity and capacity[0] == key:
                return key, dict(capacity[1], candidates=list(candidates), seconds=monotonic() - started)
            if key not in finalists:
                finalists.append(key)
            options.update(first_probe=key, fixed_trial=trial)
            screening["fixed_domain_finalist"] = key
    for alternate in tuple(finalists):
        for control in _comparison_group(alternate, controls):
            if control in final_order and control not in finalists:
                finalists.append(control)
    if bounded_screen and preset == "balanced" and not save_all_states and not has_certified_extension:
        reusable = {key for key, report in options["completed_pilots"].items()
                    if len(report["layer_sizes"]) <= (final_depth or _PILOT_DEPTH)}
        probe = _joint_delegation_probe(screening, final_order, finalists, controls, reusable, slots)
        if probe and not _replay_fits(probe[0], reusable, prices, deadline - monotonic()):
            probe = None
        # A saturated transfer buffer alone also occurs on balanced ranks.
        # Spend three more traversals only when the completed product screen
        # leaves a reason to test migration. Preserve ordinary prefix probes.
        gain = screening.get("dense_generation_comparison")
        # A delegation speedup does not estimate a migration speedup.
        # On the same full scope, price just the fresh group startups
        # even if migration were to remove all native work. This is a
        # conditional forecast, never a measured rate of an untried plan.
        if probe and isinstance(gain, dict) and screening.get("completed_product_screen"):
            overheads = _complete_overheads(screening)
            best = measured.get(winner)
            fresh = set(probe[1]["candidates"]) - reusable
            if best and fresh and overheads:
                low, high = len(fresh) * min(overheads), len(fresh) * max(overheads)
                screening["joint_probe_cost"] = dict(
                    winner_seconds=best, fresh_members=sorted(fresh), startup_range_seconds=[low, high],
                    model_status="SCHEDULING_ONLY")
                if low >= best:
                    gain = "JOINT_STARTUP_EXCEEDS_REMAINING_WORK"
        if (probe and screening.get("completed_product_screen") and screening["status"] == "MEASURED"
                and screening.get("scope") == "FULL_BFS" and winner == "ranked_dense_product_prefilter"
                and gain in ("MATCHED_CONTROL_FASTER_OR_EQUAL", "DELEGATION_LAYER_GAIN_UNVERIFIED", "JOINT_STARTUP_EXCEEDS_REMAINING_WORK")):
            screening["joint_delegation_deferred"] = dict(reason=gain, trigger=probe[1])
            probe = None
        if probe:
            finalists, screening["joint_delegation_probe"] = probe
        elif screening.get("completed_product_screen"):
            return winner, dict(screening, candidates=list(candidates),
                                final_round_skipped="COMPLETE_DIRECT_FILTER_LEAD")
        # An admitted, reusable full answer already exists. Limit each new
        # cold challenger independently; otherwise the last pair can spend
        # the whole unused portfolio budget on a much slower representation.
        # The incumbent traversal and the slowest observed launch overhead
        # bound a challenger that could still win on this measured scope.
        if (not admitted_fallback and screening["status"] == "MEASURED"
                and screening.get("scope") == "FULL_BFS" and winner in reusable
                and set(_comparison_group(winner, controls)).issubset(finalists)
                and set(_comparison_group(winner, controls)).issubset(reusable)
                and any(k not in reusable for k in finalists)):
            wall = next((_seconds(row.get("wall_seconds")) for row in screening["attempts"]
                         if row["candidate"] == winner and row.get("scope") == "FULL_BFS"
                         and not row.get("comparison_excluded") and not row.get("reused_full_pilot")
                         and row.get("layer_sizes") == screening.get("matched_layer_sizes")), None)
            if wall:
                overheads = _complete_overheads(screening)
                limit = measured[winner] + max(overheads, default=wall)
                options["finalist_seconds"] = limit
                screening["finalist_budget"] = dict(reference=winner, full_wall_seconds=wall,
                                                      max_seconds_per_new_trial=limit)
    if (has_certified_extension and len(finalists) > 1 and final_depth == pilot_depth
            and screening.get("scope") == "MATCHED_PREFIX"):
        scheduled = {}
        final_depth = _certified_final_depth(
            pilot_layer_sizes, final_depth, finalists, screening["attempts"], deadline - monotonic(),
            schedule=scheduled,
        )
        screening["certified_screen_depth"] = screen_depth
        screening["certified_coverage_ceiling"] = final_depth
        # A retained completion may replace production. A required
        # capacity witness or an archive has a different loss function.
        productive = capture_counts is not None and final_depth == len(pilot_layer_sizes)
        if (preset == "balanced" and not save_all_states and not admitted_fallback and not productive
                and screening.get("status") == "MEASURED"
                and winner in finalists and set(finalists) <= set(measured)):
            if (screening.get("joint_delegation_probe") or product_screen or options.get("first_probe")
                    or fixed_orbits or reusable):
                from .pilot_value import certified_replay

                price = certified_replay(pilot_layer_sizes, screen_depth, final_depth, winner, finalists,
                                         screening["attempts"], deadline - monotonic())
            else:
                price = _joint_certified_replay(pilot_layer_sizes, screen_depth, winner, finalists, controls,
                                                screening["attempts"], deadline - monotonic())
            if price and price["probe"] and "cohort" in price:
                finalists = price["cohort"]
                screening["certified_coverage_ceiling"] = price["coverage_ceiling"]
            screening["certified_replay"] = price or dict(probe=False, reason="NO_MATCHED_REPLAY_PRICE")
            final_depth = price["depth"] if price and price["probe"] else screen_depth
            scheduled = price["launch_budgets"] if price and price["probe"] else {}
        if scheduled and final_depth > screen_depth:
            options["wave_budgets"] = scheduled
        screening["certified_final_depth"] = final_depth
    # A short screening slot can expire before any alternate finishes.
    # Preserve the original external stop as the comparison anchor. Only
    # fresh complete results may own files in the current rank directories.
    first = next(iter(screening["attempts"]), {})
    if (preset == "maxmemory" and first.get("candidate") == "balanced_default"
            and first.get("external_trial") == 0 and pilot_capacity_stop(first)):
        options["recovery_reference"] = first
    if preset == "balanced" and capture_counts is not None and not save_all_states:
        retry = _direct_retry_order(screening, finalists, dense_recipes or {})
        if retry:
            finalists = retry
            options["retry_direct"] = retry[1]
        if (fixed_orbits and not admitted_fallback and pilot_depth is None
                and not options.get("completed_pilots") and not retry):
            capacity = _prefer_allocated_history(screening, winner, finalists, fixed_orbits, dense_domains or {})
            if capacity:
                key, decision = capacity
                return key, dict(decision, candidates=list(candidates), seconds=monotonic() - started)
    if (preset == "balanced" and retained_counts is not None and not save_all_states
            and not admitted_fallback and pilot_depth is None and not has_certified_extension
            and not options.get("retry_direct") and not screening.get("joint_delegation_probe")
            and screening.get("scope") == "FULL_BFS" and screening.get("status") == "MEASURED"
            and screening.get("selected") == winner and screening.get("timing_basis") == "native_seconds"):
        # A retained exact result has zero remaining traversal time in all
        # scenarios. A report without the corresponding files cannot buy
        # that saving. Keep all deferred plans available to later requests.
        measured_full = {row["candidate"] for row in screening["attempts"]
                         if row.get("scope") == "FULL_BFS" and not row.get("comparison_excluded")
                         and row.get("layer_sizes") == screening.get("matched_layer_sizes")
                         and row["candidate"] in measured}
        group = _comparison_group(winner, controls)
        ready = dict(screening, candidates=list(candidates), final_round_skipped="RETAINED_EXACT_COUNTS")
        if set(group) <= measured_full and retained_counts(ready):
            return winner, dict(ready, seconds=monotonic() - started,
                                pilot_value=dict(reason="ZERO_REMAINING_TRAVERSAL", selected=winner,
                                                 remaining_bfs_seconds=0.0, avoided_round=list(finalists)))
    if (uneconomic and not options.get("retry_direct") and not screening.get("joint_delegation_probe")
            and not screening.get("diverse_prefix_finalists") and not screening.get("deferred_final_probe")
            and first_probe is None):
        decision = screening["bayesian_challengers"]
        decision["deferred"] = decision["defer_candidates"]
        room = len(finalists)
        finalists = [k for k in finalists if k not in uneconomic]
        for key in final_order:
            if len(finalists) >= room:
                break
            if key in finalists or key in uneconomic or key not in measured:
                continue
            additions = [k for k in _comparison_group(key, controls) if k not in finalists]
            if len(finalists) + len(additions) <= room and all(
                    k in measured and k in final_order and k not in uneconomic for k in additions):
                finalists.extend(additions)
        if finalists == [winner] and set(candidates) == uneconomic | {winner}:
            return winner, dict(screening, candidates=list(candidates), seconds=monotonic() - started,
                                final_round_skipped="NO_POSITIVE_CHALLENGER_VALUE")
    promoted = screening.get("deepen_decision", {})
    if (promoted.get("decision") == "PRODUCTIVE_PROBE" and screening.get("status") == "MEASURED"
            and not options.get("first_probe") and not options.get("retry_direct")
            and not options.get("fixed_trial") and not options.get("completed_pilots")
            and not screening.get("joint_delegation_probe") and final_depth is None):
        # Once breadth is uneconomic, price a productive replay instead
        # of inheriting the next unmeasured catalogue entry. This changes
        # only launch order, never eligibility or the control obligations.
        regrets = promoted.get("replay_regret_seconds", {})
        offered = [k for k in finalists if k in regrets and k in measured
                   and admission_only_execution_eligible(k) and not controls.get(k)]
        if offered:
            arm = min(offered, key=regrets.get)
            promoted["choice_basis"] = "MINIMAX_POSTERIOR_REPLAY_REGRET"
        else:
            arm = promoted["fresh"][0]
            promoted["choice_basis"] = "NO_INDEPENDENT_MEASURED_REPLAY"
        controls_due = set(_comparison_group(arm, controls))
        if arm in finalists and controls_due <= set(finalists):
            options["first_probe"] = arm
            promoted["scheduled"] = arm
    # A slow unrelated placement cannot price every member of the final
    # round. Try intact measured contrasts before accepting a slot veto.
    # An unmeasured catalogue entry supplies no price or timing witness.
    # Start from the measured action and let the joint purchase below add
    # only a positive-value challenger with its complete dependency set.
    if (measured_pair and not reusable and final_depth is None
            and not screening.get("joint_delegation_probe")
            and not any(options.get(k) for k in ("retry_direct", "fixed_trial", "first_probe"))):
        finalists = [winner]
        screening["final_reference"] = winner
        screening.pop("deferred_final_probe", None)
    wave_reserve = 0.
    if (len(finalists) < 2 and preset == "balanced" and not reusable and not save_all_states
            and not admitted_fallback and not product_screen and final_depth is None
            and not any(options.get(k) for k in ("retry_direct", "fixed_trial", "first_probe"))
            and screening.get("scope") == "MATCHED_PREFIX" and screening.get("status") == "MEASURED"
            and winner in final_order and len(screening["matched_layer_sizes"]) - 1 < cap):
        anchor = next((r for r in screening["attempts"] if r["candidate"] == winner), {})
        sizes = screening["matched_layer_sizes"]
        if _seconds(anchor.get("wall_seconds")) and len(sizes) > 1 and sum(sizes[:-1]) > 0:
            reserve = anchor["wall_seconds"] + (anchor.get("native_seconds") or anchor["wall_seconds"]) * max(
                1 / (len(sizes) - 1), sizes[-1] / sum(sizes[:-1]))
            offer = _joint_next_wave(screening, winner, final_order, controls, work_ceiling,
                                     deadline - monotonic() - reserve)
            if offer:
                screening["joint_next_wave"] = offer
                finalists, final_depth = offer["cohort"], offer["depth"]
                wave_reserve = reserve
                options["wave_budgets"] = offer["launch_budgets"]
    # Do not burn the residual budget on a lone replay, or on the
    # same certified work when the price of one extra layer does not fit.
    if (not options.get("retry_direct") and not options.get("fixed_trial")
            and (len(finalists) < 2 or set(finalists) <= reusable
                 or has_certified_extension and final_depth == screen_depth and ranked
                 and set(finalists) <= set(measured) and screening.get("scope") == "MATCHED_PREFIX")):
        return _keep_dormant_mixed_pull(preset, winner, dict(
            screening, candidates=list(candidates), seconds=monotonic() - started,
            final_round_skipped="NO_ADDITIONAL_COMPARISON"))
    comparison_deadline = deadline - wave_reserve
    if (preset == "balanced" and final_depth is None and not save_all_states and not admitted_fallback
            and reference_prefix.get("stop") != "EXHAUSTED"
            and not product_screen and not reusable and not options.get("retry_direct")
            and not options.get("fixed_trial") and not options.get("first_probe")
            and screening.get("scope") == "MATCHED_PREFIX" and screening.get("status") == "MEASURED"):
        extension = _priced_prefix_extension(screening, winner, finalists, graph.generator_count,
                                             work_ceiling, min(cap, work_horizon), deadline - monotonic(),
                                             can_retain=capture_counts is not None or retained_counts is not None,
                                             known_layers=reference_prefix.get("layer_sizes") or ())
        if extension:
            screening["prefix_extension"] = extension
            final_depth = extension["depth"]
            if (final_depth <= len(screening["matched_layer_sizes"]) - 1
                    and extension.get("next_cohort_seconds") and winner in finalists
                    and not screening.get("joint_delegation_probe")
                    and not screening.get("deferred_final_probe") and not extension["proxy_arms"]
                    and screening.get("timing_basis") in ("native_seconds", "commit_seconds")):
                offer = _joint_next_wave(screening, winner, final_order, controls, work_ceiling,
                                         deadline - monotonic() - extension["production_prefix_seconds"])
                if offer:
                    screening["joint_next_wave"] = offer
                    options["wave_budgets"] = offer["launch_budgets"]
                    finalists, final_depth = offer["cohort"], offer["depth"]
            if final_depth <= len(screening["matched_layer_sizes"]) - 1:
                return _keep_dormant_mixed_pull(preset, winner, dict(
                    screening, candidates=list(candidates), seconds=monotonic() - started,
                    final_round_skipped=extension.get("stop", "EXTENSION_OUTSIDE_REMAINING_WALL")))
            comparison_deadline -= extension["production_prefix_seconds"]
            if not options.get("wave_budgets"):
                options["owner_screen"] = screening
    selected, final = _compare_execution(
        graph, finalists, preset, comparison_deadline, launch, pilot_depth=final_depth,
        replay_prices=prices,
        **dict(options, fallback=winner, inherited_bounds=screening.get("graph_bounds") or orbit_bounds),
    )
    if preset == "balanced":
        deferred_set = set(screening.get("screening_deferred_candidates", ()))
        measured_deferred = [row["candidate"] for row in final.get("attempts", ())
                             if row["candidate"] in deferred_set and row.get("scope")
                             and not row.get("comparison_excluded") and not row.get("reused_full_pilot")]
        if measured_deferred:
            screening["deferred_final_probes"] = measured_deferred
    if final.get("final_round_skipped") == "RETAINED_EXACT_COUNTS":
        for trial in screening["attempts"]:
            prior = trial.get("layer_sizes") or trial.get("checkpoint_layer_sizes")
            if prior:
                _check_prefix(tuple(final["matched_layer_sizes"]), True, tuple(prior), trial.get("scope") == "FULL_BFS")
        return selected, dict(final, candidates=list(candidates), screening=screening, final_round=final,
                              attempts=[*screening["attempts"], *final["attempts"]],
                              seconds=monotonic() - started)
    if final.get("final_round_skipped") in (_EXTERNAL_RECOVERY, _EXTERNAL_ARCHIVE_RECOVERY, "COMPLETE_FIXED_DOMAIN"):
        return selected, dict(final, candidates=list(candidates), screening=screening, final_round=final,
                              attempts=[*screening["attempts"], *final["attempts"]],
                              seconds=monotonic() - started)
    final_inconclusive = final["status"] in {
        "INCONCLUSIVE", "ADMISSION_ONLY_UNVERIFIED", "PHYSICAL_PEAK_UNAVAILABLE",
    }
    screening_proved_full = (
        screening.get("scope") == "FULL_BFS"
        and screening["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
    ) or (
        screening["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        and screening.get("unmeasured_baseline", {}).get("reason") != "PILOT_DEADLINE"
    )
    final_proved_full = (
        final.get("scope") == "FULL_BFS"
        and final["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
    ) or (
        final["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        and ("completed_faster_than_reference" not in screening
             or "completed_faster_than_reference" in final)
    )
    rejected_in_final = {
        attempt["candidate"] for attempt in final["attempts"]
        if attempt.get("comparison_excluded") in {
            "DIRECT_RANK_PLAN_NOT_VERIFIED", "SEGMENTED_EXCHANGE_NOT_VERIFIED", "HASH_FULL_HISTORY_NOT_VERIFIED",
            "REDUCED_GENERATOR_PLAN_NOT_VERIFIED", "COLD_HISTORY_PLAN_NOT_VERIFIED", "DENSE_COLOR_PLAN_NOT_VERIFIED",
            "LOOP_FREE_ROUTE_NOT_VERIFIED", "DENSE_GENERATION_PLAN_NOT_VERIFIED",
            "MIXED_INTERVAL_PLAN_NOT_VERIFIED", "COMPACT_CAROUSEL_NOT_VERIFIED", "DENSE_OWNER_SCHEDULE_NOT_VERIFIED",
            "DENSE_JOINT_PLAN_NOT_VERIFIED",
        }
    }
    rejected_in_final.update(arm for arm in DENSE_GENERATION_ARMS
                             if isinstance(final.get(_dense_generation_comparison_key(arm)), str))
    if isinstance(final.get("hash_generation_comparison"), str):
        rejected_in_final.add(_HASH_GENERATION_ARM)
    rejected_in_final.update(arm for arm in DENSE_COLOR_CONTROLS
                             if isinstance(final.get(_dense_color_comparison_key(arm)), str))
    if isinstance(final.get("dense_direct_owner_comparison"), str):
        rejected_in_final.add(DENSE_DIRECT_OWNER_ARM)
    if isinstance(final.get("dense_direct_joint_comparison"), str):
        rejected_in_final.add(DENSE_DIRECT_JOINT_ARM)
    if winner == DENSE_OWNER_ARM:
        migration_depths = screening.get("selected_dense_owner_migration_depths") or ()
        if migration_depths and any(
            row["candidate"] == winner and row.get("dense_owner_adaptation_enabled") is True
            and row.get("dense_owner_migration_pairs") == []
            and row.get("rank_geometry") == screening.get("selected_rank_geometry")
            and row.get("admitted_batches") == screening.get("selected_admitted_batches")
            and row.get("admitted_queue_capacities") == screening.get("selected_admitted_queue_capacities")
            and row["last_depth"] + int(row.get("scope") == "FULL_BFS") > migration_depths[0]
            for row in final["attempts"]
        ):
            rejected_in_final.add(winner)
    if isinstance(final.get("dense_mixed_interval_comparison"), str):
        rejected_in_final.add(DENSE_MIXED_INTERVAL_ARM)
    if final.get("compact_carousel_comparison") in ("CONTROL_GEOMETRY_UNVERIFIED", "MATCHED_CONTROL_FASTER_OR_EQUAL"):
        rejected_in_final.add(COMPACT_CAROUSEL_ARM)
    for arm, field in ((_XOR_PULL_ARM, "xor_pull_comparison"), (_MIXED_PULL_ARM, "mixed_pull_comparison")):
        if final.get(field) == "CONTROL_GEOMETRY_UNVERIFIED":
            rejected_in_final.add(arm)
    if isinstance(final.get("local_pull_comparison"), str):
        rejected_in_final.update(LOCAL_PULL_ARMS)
    for attempt in final["attempts"]:
        candidate = attempt["candidate"]
        if "compact_hash_pin_shape" not in attempt:
            continue
        if (candidate in WIDE_SENDER_FILTER_CONTROLS
                and final.get("wide_sender_filter_comparison") == "MATCHED_CONTROL_UNAVAILABLE"):
            rejected_in_final.add(candidate)
    retain_screening = (final_inconclusive or (screening_proved_full and not final_proved_full)
                        or (screening["status"] == "CAPACITY_FALLBACK_UNVERIFIED" and not final_proved_full))
    measured_statuses = {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"}
    if (screening.get("scope") == final.get("scope") == "MATCHED_PREFIX"
            and screening["status"] in measured_statuses and final["status"] in measured_statuses):
        earlier = tuple(screening["matched_layer_sizes"])
        later = tuple(final["matched_layer_sizes"])
        _check_prefix(later, False, earlier, False)
        # A final launch can time out before the earlier common checkpoint.
        # Its valid but shallower race cannot replace the deeper comparison.
        retain_screening |= len(later) < len(earlier)
    final_recovery = final.get("capacity_recovery") or {}
    if final_recovery.get("candidate_stop"):
        earlier, earlier_complete = _screening_reference(screening)
        if earlier:
            _check_prefix(tuple(final_recovery["layer_sizes"]), False, earlier, earlier_complete)
            if earlier_complete or len(final_recovery["layer_sizes"]) <= len(earlier):
                retain_screening = True
            elif screening.get("capacity_recovery", {}).get("candidate_stop"):
                retain_screening = False
    recovery = _recover_screening_capacity(winner, screening, final) if retain_screening else None
    if recovery is not None:
        alternative, coverage = recovery
        selected = coverage["candidate"]
        evidence = {key: final[key] for key in ("cpu_prefix", "pilot_depth", "excluded", "public_balanced_slowdown_status")
                    if key in final}
        evidence.update(selected=selected, status="CAPACITY_FALLBACK_UNVERIFIED",
                        speed_status="UNVERIFIED", capacity_recovery=coverage)
        _bind_selected_pilot(evidence, alternative)
    elif retain_screening:
        if winner in rejected_in_final:
            selected = next((key for key in (fallback, *candidates)
                             if key is not None and key not in _ADAPTATION_REQUIRES_CONTROL
                             and key not in rejected_in_final), None)
            if selected is None:
                raise RuntimeError("EXECUTION_NO_VERIFIED_CANDIDATE")
            evidence = dict(final, selected=selected, status="INCONCLUSIVE",
                            speed_status="UNVERIFIED")
        else:
            selected, evidence = winner, dict(screening)
    else:
        evidence = dict(final)
        # Both samples cover the whole graph. Compare only finalists observed
        # in both rounds, retaining the reference on equal means.
        if (preset == "balanced" and screening.get("scope") == final.get("scope") == "FULL_BFS"
                and screening.get("matched_layer_sizes") == final.get("matched_layer_sizes")):
            initial_times = screening["compared_seconds"]
            final_times = final["compared_seconds"]
            earlier = {row["candidate"]: row for row in screening["attempts"] if row["candidate"] in initial_times}
            later = {row["candidate"]: row for row in final["attempts"] if row["candidate"] in final_times}
            if len(final_times) > 1 and all(
                key in earlier and not later[key].get("reused_full_pilot")
                and _same_trial_context(earlier[key], later[key])
                for key in final_times
            ):
                mean_times = {key: (initial_times[key] + seconds) / 2 for key, seconds in final_times.items()}
                selected = min(mean_times, key=mean_times.__getitem__)
                evidence.update(selected=selected, balanced_reference=selected,
                                timing_basis="two_round_mean_native_seconds", compared_seconds=mean_times)
                _bind_selected_pilot(evidence, later[selected])
    # No replay just to refine a FULL_BFS timing order. Under the same
    # predictive model, the pair includes the incumbent, so its expected
    # charge already covers one remaining traversal before the challenger
    # and setup. Perfect information can save at most that one traversal.
    # Keep the independent measurements above when depth or coverage
    # required the second round. Do not assume extra future requests.
    if ((screening.get("excluded_from_final_by_elapsed_time") or screening.get("completed_product_screen"))
            and "unmeasured_baseline" not in evidence):
        evidence["unmeasured_baseline"] = screening["unmeasured_baseline"]
    evidence.update(candidates=list(candidates), screening=screening, final_round=final,
                    attempts=[*screening["attempts"], *final["attempts"]], seconds=monotonic() - started)
    fresh = any(attempt["candidate"] == _MIXED_PULL_ARM for attempt in final["attempts"])
    chosen_round = final if fresh else screening
    return _keep_dormant_mixed_pull(preset, selected, evidence, chosen_round["attempts"])
