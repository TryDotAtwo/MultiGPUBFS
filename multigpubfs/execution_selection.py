"""Select exact traversal candidates with one bounded, comparable pilot."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic

from ._topspin import FrontierUnavailable
from .affine_packed import PACKED_AFFINE_ARMS, execution_evidence as packed_affine_execution_evidence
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
    _FULL_REASONS, _PHYSICAL_BASELINE_TOLERANCE, maxmemory_slowdown_limit,
)
from .process_control import NativeGraphAdmissionError, PilotWallDeadline, ProfileBudgetExpired, profile_budget


_CPU_EDGE_LIMIT = 12_000
_CPU_RAM_BYTES = 4 << 20
_CPU_SECONDS = 0.18
AUTO_SELECTION_SECONDS = 110
_PILOT_DEPTH = 64
_FINAL_PILOT_COUNT = 3
_WIDE_PORTFOLIO_MIN = 8
# Isolated two-rank pilots can spend about five seconds in admission and
# worker startup on a 3060 host before the BFS has reported comparable work.
_COLD_PILOT_SLOT_SECONDS = 5.5
_XOR_PULL_ARM = "ranked_dense_xor_pull"
_MIXED_PULL_ARM = "ranked_dense_mixed_pull"
_HASH_GENERATION_ARM = "hash_generation_adaptive"
_HASH_GENERATION_CONTROL = "hash_generation_control"
DORMANT_MIXED_PULL_STATUS = "DORMANT_POLICY_UNVERIFIED"
_DENSE_PULL_CONTROLS = {
    _XOR_PULL_ARM: ("ranked_dense_xor_push", "xor"),
    _MIXED_PULL_ARM: ("ranked_dense_mixed_push", "mixed-radix"),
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
_MIN_WORK = 4096

_PREFIX_REASONS = {"LAYER_CAPACITY_LIMIT", "PROFILE_LAYER_LIMIT"}
_TIME_REASONS = {"TIME_LIMIT", "DEADLINE"}
_PILOT_TIMEOUTS = _TIME_REASONS | {"PILOT_DEADLINE", "ProfileBudgetExpired", "TimeoutExpired"}
_HASH_CAPACITY_STOPS = {
    "hash_lookup_series_limit": "HASH_SERIES_LIMIT",
    "segment_budget": "SEGMENT_MEMORY_BUDGET",
}
_COLD_STORAGE_LIMITS = {"disk": "EXACT_HISTORY_DISK_LIMIT", "tmpfs": "EXACT_HISTORY_TMPFS_LIMIT"}
EXECUTION_MEMORY_REFUSALS = frozenset({
    "GENERIC_DISTRIBUTED_HEADROOM", "GENERIC_DISTRIBUTED_NO_CAPACITY",
    "GENERIC_DISTRIBUTED_EMPTY_BOUND", "GENERIC_VRAM_CAPACITY", "REQUESTED_CAPACITY_EXCEEDS_ADMISSION",
    "DENSE_BITMAP_NO_VRAM", "DENSE_BITMAP_PARENT_NO_VRAM", "SORTED_ADMISSION_HEADROOM",
    "SORTED_ADMISSION_NO_CAPACITY", "SORTED_EMPTY_BOUND", "SORTED_OWNER_ADMISSION_NO_CAPACITY",
    "REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION", "SEGMENTED_ADMISSION_HEADROOM", "SEGMENTED_NO_CAPACITY",
    "SEGMENTED_BATCH_ROUTE_ADMISSION", "SEGMENTED_LANE_ADMISSION_FAILED", "BITMAP_DOMAIN_NO_VRAM",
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
        "REQUIRES_AFFINE_CODEC",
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
    if max_seconds in (None, 0):
        return AUTO_SELECTION_SECONDS
    return min(AUTO_SELECTION_SECONDS, max_seconds / 3)


def initial_selection_deadline(tune, max_seconds, *, deadline=None):
    """One caller-owned optional discovery budget, before any semantic prepass."""
    if tune != "auto":
        return None
    return monotonic() + automatic_selection_seconds(max_seconds) if deadline is None else deadline


def selection_phase_deadline(startup_deadline, seconds):
    """Cap a subphase without renewing the shared selection deadline."""
    end = monotonic() + seconds
    return end if startup_deadline is None else min(end, startup_deadline)


def selection_budget_expired(deadline):
    return deadline is not None and monotonic() >= deadline


def _cpu_prefix(graph, deadline):
    sizes = [1]
    edges = 0

    def receipt(reason):
        return {"layer_sizes": sizes, "checked_edges": edges, "stop": reason}

    width = graph.state_elements
    if width > 256:
        return receipt("WIDTH_LIMIT")
    # A certified formula supplies exact reference layers even when the
    # graph is too large for the startup oracle to enumerate.
    if (graph.generator_count * width <= _CPU_EDGE_LIMIT
            and monotonic() < deadline):
        from .process_control import ProfileBudgetExpired

        def check_analysis():
            if monotonic() >= deadline:
                raise ProfileBudgetExpired("EXECUTION_CPU_PREFIX_DEADLINE")

        try:
            plan = graph.xor_orbit(check=check_analysis)
            if plan is not None and plan.has_analytic_distance:
                return {"layer_sizes": list(plan.layer_sizes()), "checked_edges": 0,
                        "stop": "EXHAUSTED", "method": "CERTIFIED_XOR_WEIGHT"}
            if monotonic() < deadline and plan is None:
                from .workload_geometry import transposition_geometry

                geometry = transposition_geometry(graph, include_layers=True, check=check_analysis)
                if geometry is not None and "layer_sizes" in geometry:
                    return {"layer_sizes": list(geometry["layer_sizes"]), "checked_edges": 0,
                            "stop": "EXHAUSTED", "method": "CERTIFIED_TRANSPOSITION_PATHS"}
        except ProfileBudgetExpired:
            return receipt("TIME_LIMIT")
    state_limit = _CPU_RAM_BYTES // (128 + 40 * width)
    start = tuple(graph.start)
    seen = {start}
    frontier = seen.copy()
    generators = graph.generator_count
    for _ in range(_PILOT_DEPTH):
        if edges + generators * len(frontier) > _CPU_EDGE_LIMIT:
            return receipt("EDGE_LIMIT")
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
                if len(seen) + len(following) >= state_limit:
                    return receipt("MEMORY_LIMIT")
                following.add(child)
        if not following:
            return receipt("EXHAUSTED")
        seen.update(following)
        frontier = following
        sizes.append(len(frontier))
    return receipt("DEPTH_LIMIT")


def _check_prefix(sizes, complete, known, known_complete):
    overlap = min(len(sizes), len(known))
    if (sizes[:overlap] != known[:overlap] or
            complete and len(sizes) < len(known) or
            known_complete and len(known) < len(sizes)):
        raise RuntimeError("EXECUTION_PILOT_PREFIX_MISMATCH")


def _heavy_prefix_window(sizes):
    # Commit i -> i+1 expands frontier i. A prefix may already be past its
    # maximum width, so select work around the peak using source layers.
    if len(sizes) < 5:
        return None
    sources = sizes[:-1]
    peak = max(range(len(sources)), key=sources.__getitem__)
    target = max(_MIN_WORK, (sum(sources) + 1) // 2)
    first = work = 0
    best = None
    for last, count in enumerate(sources, start=1):
        work += count
        if last <= peak:
            continue
        while first < peak and last - first > 2 and work - sources[first] >= target:
            work -= sources[first]
            first += 1
        if last - first >= 2 and work >= target:
            window = (last - first, -work, first, last)
            if best is None or window < best:
                best = window
    return None if best is None else best[2:]


def _loop_counts_between(row, first, last):
    boundary = row["scope"], row["last_depth"]
    if (first == 0 and last == boundary[1] + int(boundary[0] == "FULL_BFS")
            and row.get("loop_route_counter_boundary") == boundary):
        return row.get("loop_route_candidate_counts")
    checkpoints = row.get("loop_route_committed_counts_by_rank")
    if checkpoints and last < len(checkpoints[0]):
        return [counts[last] - counts[first] for counts in checkpoints]
    return None


def _wide_sender_counts_between(row, first, last):
    evidence = row.get("wide_sender_filter")
    if evidence is None:
        return None
    boundary = row["scope"], row["last_depth"]
    keys = ("raw_by_rank", "removed_by_rank", "policy_removed_by_rank")
    if (first == 0 and last == boundary[1] + int(boundary[0] == "FULL_BFS")
            and row.get("wide_sender_counter_boundary") == boundary):
        if "generated_by_rank" in evidence:
            keys += ("generated_by_rank",)
        return {key: evidence[key] for key in keys}
    checkpoints = evidence.get("committed_by_rank")
    if checkpoints and last < len(checkpoints[0]):
        result = {key: [counts[last][i] - counts[first][i] for counts in checkpoints]
                  for i, key in enumerate(keys)}
        if "generated_by_rank" in evidence:
            generated = evidence.get("committed_generated_by_rank")
            if generated is None:
                return None
            result["generated_by_rank"] = [counts[last] - counts[first] for counts in generated]
        return result
    return None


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
        exercised = prefilter.get("rank_prefilter_first_removal_depth", end) < end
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
              or joint.get("generation_parent_overlap") != joint_control.get("generation_parent_overlap")):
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
    margin = 0.9 if base["scope"] == "MATCHED_PREFIX" else 1.0
    balanced = fastest if fastest[timing] < margin * base[timing] else base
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

    # A separately requested Balanced run can select outside this cohort
    # or use different admitted geometry. These measurements guard only
    # this comparison, even when it contains a shared Balanced recipe.
    evidence["balanced_reference_scope"] = "MATCHED_PILOT_COHORT"
    reference_peaks = balanced.get("physical_peak_bytes_by_rank")
    if not reference_peaks:
        return base["candidate"], dict(evidence, status="PHYSICAL_PEAK_UNAVAILABLE")
    reference = max(reference_peaks)
    shared = min(
        (row for row in comparable if row["candidate"] in (BALANCED_COMPACT_CONTROL_ARM, COMPACT_CAROUSEL_ARM)
         and row[timing] < margin * base[timing]),
        key=lambda row: row[timing], default=None,
    )
    if shared is balanced:
        shared = None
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
        shared_comparison = _capacity_comparison(row, shared, timing) if shared is not None else None
        if shared_comparison is not None and shared_comparison[1] > shared_comparison[2]:
            # A comparable shared recipe can rule out a capacity arm without
            # establishing that the separate Balanced request would choose it.
            _, shared_slowdown, shared_limit = shared_comparison
            row["shared_balanced_recipe_refusal"] = dict(
                candidate=shared["candidate"], slowdown=shared_slowdown, limit=shared_limit,
            )
            if row is balanced:
                retained = shared
            continue
        if peak < reference and slowdown <= limit:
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


def _coordinate_layout_comparison(candidate, control, evidence, stamps):
    """Require actual matched generation and native timing for both layouts."""
    key = candidate["candidate"]
    recipes = evidence.get("dense_plan_recipes", {})
    reference_key = _layout_control(key, evidence["candidates"])
    recipe, reference = recipes.get(key, {}), recipes.get(reference_key, {})
    changed, canonical = candidate.get("cyclic_phase_rank", {}), (control or {}).get("cyclic_phase_rank", {})
    certificate = changed.get("certificate", {})
    if (not _matched_rank_geometry(candidate, control) or control["candidate"] != reference_key
            or candidate.get("admitted_batches") is None
            or candidate["admitted_batches"] != control.get("admitted_batches")
            or recipe.get("generation") not in ("direct", "materialized")
            or recipe.get("generation") != reference.get("generation")
            or recipe.get("expansion_policy", "push") != reference.get("expansion_policy", "push")
            or recipe.get("frontier_bits") != reference.get("frontier_bits")
            or recipe.get("logical_owners") != reference.get("logical_owners")
            or changed.get("generation") != canonical.get("generation")
            or changed.get("shape") != canonical.get("shape")
            or certificate.get("layout", {}).get("canonical") != canonical.get("certificate")):
        return "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    left, right = (stamps or {}).get(key), (stamps or {}).get(control["candidate"])
    if not left or not right:
        return "POST_START_COMMIT_TIMING_UNAVAILABLE"
    first, last = 1, min(len(left), len(right)) - 1
    window = evidence.get("heavy_window_checkpoints")
    if window and window[0] >= 1 and window[1] <= last:
        first, last = window
    if first >= last or sum(candidate["layer_sizes"][first:last]) < _MIN_WORK:
        return "POST_START_COMMIT_WORK_UNAVAILABLE"
    changed_seconds, canonical_seconds = _seconds(left[last] - left[first]), _seconds(right[last] - right[first])
    changed_total, canonical_total = _seconds(candidate.get("native_seconds")), _seconds(control.get("native_seconds"))
    if any(value is None for value in (changed_seconds, canonical_seconds, changed_total, canonical_total)):
        return "MATCHED_CANONICAL_TIMING_UNAVAILABLE"
    if changed_seconds >= canonical_seconds or changed_total >= canonical_total:
        return "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING"
    return dict(control=control["candidate"], generation=recipe["generation"],
                comparison_scope=("LAYOUT_AND_GROUPING" if reference_key != DENSE_LAYOUT_CONTROLS[key]
                                  else "LAYOUT_ONLY"),
                timing_basis="post_start_commit_seconds", expansion_checkpoints=[first, last],
                layout_seconds=changed_seconds, canonical_seconds=canonical_seconds,
                layout_native_seconds=changed_total, canonical_native_seconds=canonical_total,
                model_status="MODEL_PROPOSAL_ONLY", model_target="XOR_PULL_SOURCE_GROUPS",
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


def _dormant_mixed_pull_pair(preset, selected, evidence, attempts=None):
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
            or control_seconds is None or hybrid_seconds is None or hybrid_seconds > 1.1 * control_seconds):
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
    pair = _dormant_mixed_pull_pair(preset, selected, screening)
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
    if remaining <= 0 or 4 * frontier >= domain:
        return None

    world = len(shape)
    largest_owner = max(rank["rows"] for rank in shape)
    words = (largest_owner + 63) // 64
    moves = shape[0]["product_route_generators"]
    max_unseen = min(remaining, largest_owner)
    min_hottest = (frontier + world - 1) // world
    # Use bounds in the same direction as the native mixed tail gate.
    if 2 * (words + max_unseen * moves) > min_hottest * moves:
        return None
    policy = hybrid["dense_mixed_tail_policy"]
    received_bytes = policy["workspace_bytes_per_rank"]
    if policy["exchange"] == "all_gather":
        received_bytes -= words * 8  # Gather reserves its own frontier slice too.
    row_bytes = max(rank["wire_record_bytes_per_row"] for rank in shape)
    if policy["exchange"] != "local" and (
        received_bytes <= 0 or frontier * moves * row_bytes <= world * received_bytes
    ):
        return None
    # The actual exchange gate and live workspace admission are checked by
    # the runtime. Only a committed Pull expansion can win the comparison.
    return {"source_depth": source, "frontier": frontier, "remaining": remaining}


def _seconds(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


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
                    _seconds(base_stamps[depth] - base_stamps[0]) is not None and
                    sum(base["layer_sizes"][:depth + 1]) >= _MIN_WORK):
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


def check_hash_dedup_receipt(report, strategy):
    ranks = report.get("segment_memory_by_rank")
    world = report.get("world")
    if (strategy not in ("atomic", "warp", "batch") or type(world) is not int or world < 1
            or not isinstance(ranks, list) or len(ranks) != world
            or any(not isinstance(rank, dict) or rank.get("segment_strategy") != strategy for rank in ranks)):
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
    if (policy[fields[0]] != "one-layer-whole-owner-heuristic-v1"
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
    # Reassigning the logical start owner can move the larger blocks to
    # different ranks. Transport, action and workspace policy still match.
    return [{key: value for key, value in rank.items() if key not in ("layout", "owner", "rows")}
            for rank in attempt["dense_mixed_interval_shape"]]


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
    interval = candidate in (DENSE_INTERVAL_COLOR_ARM, DENSE_INTERVAL_COLOR_CONTROL)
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


def _generation_transfers(report, sizes, complete, *, dense):
    """Verify peer witnesses and account only expansions of committed layers."""
    end = len(sizes) - int(not complete)
    ranks = report.get("segment_memory_by_rank") or ()
    if (not isinstance(ranks, list) or not ranks or report.get("world") != len(ranks)
            or not all(isinstance(rank, dict) for rank in ranks)):
        return None
    limit = ranks[0].get("generation_transfer_depth_limit")
    row_bytes = ranks[0].get("generation_parent_row_bytes")
    if type(limit) is not int or limit <= 0 or type(row_bytes) is not int or row_bytes <= 0:
        return None
    if dense and row_bytes != 8:
        return None
    parent_format = "dense-local-rank-u64" if dense else "state-soa"
    witnesses, depth_totals = {}, {}
    sent_total, received_total = 0, 0
    for physical, rank in enumerate(ranks):
        sent = rank.get("generation_delegated_parents_sent")
        received = rank.get("generation_delegated_parents_received")
        first = rank.get("generation_first_delegated_depth")
        entries = rank.get("generation_committed_transfers")
        slots = rank.get("generation_staging_rows")
        if (rank.get("generation_transfer_depth_limit") != limit
                or rank.get("generation_parent_format") != parent_format
                or rank.get("generation_parent_row_bytes") != row_bytes
                or type(sent) is not int or sent < 0 or type(received) is not int or received < 0
                or rank.get("generation_parent_payload_bytes_sent") != row_bytes * sent
                or rank.get("generation_parent_payload_bytes_received") != row_bytes * received
                or type(slots) is not int or slots < 0
                or rank.get("generation_staging_bytes") != (row_bytes * (slots + int(dense)) if slots else 0)
                or not isinstance(entries, list)
                or len(entries) > min(end, limit)
                or ((type(first) is not int or not 0 <= first < end) if received else first is not None)):
            return None
        sent_in_scope, received_in_scope = 0, 0
        first_in_scope = None
        previous = -1
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], dict):
                return None
            depth, transfer = entry
            source, helper, rows = (transfer.get(key) for key in ("source", "helper", "rows"))
            if (not all(type(value) is int for value in (depth, source, helper, rows))
                    or not previous < depth < min(end, limit)
                    or not 0 <= source < len(ranks) or not 0 <= helper < len(ranks)
                    or source == helper or physical not in (source, helper) or not 0 < rows <= slots):
                return None
            previous = depth
            key = (depth, source, helper, rows)
            witnesses[key] = witnesses.get(key, 0) | (1 if physical == source else 2)
            if physical == source:
                depth_totals[depth] = depth_totals.get(depth, 0) + rows
                sent_in_scope += rows
            else:
                received_in_scope += rows
                if first_in_scope is None:
                    first_in_scope = depth
        if (sent_in_scope > sent or received_in_scope > received
                or end <= limit and (sent_in_scope != sent or received_in_scope != received)
                or (first if first is not None and first < limit else None) != first_in_scope):
            return None
        sent_total += sent
        received_total += received
    if (sent_total != received_total or sent_total > sum(sizes[:end])
            or any(mask != 3 for mask in witnesses.values())
            or any(rows > sizes[depth] for depth, rows in depth_totals.items())):
        return None
    return {"limit": limit, "rows": [list(row) for row in sorted(witnesses)]}


def _generation_window(transfers, first, last):
    if transfers is None or not 0 <= first < last <= transfers["limit"]:
        return None
    return [row for row in transfers["rows"] if first <= row[0] < last]


def _generation_parent_overlap(report):
    # Earlier CLIs only ran the serialized schedule and omit this field.
    modes = [rank.get("generation_parent_overlap", False) for rank in report["segment_memory_by_rank"]]
    if modes and type(modes[0]) is bool and all(mode is modes[0] for mode in modes):
        return modes[0]
    return None


def _compare_generation_work(adaptive, control, timing, stamps, evidence):
    sizes = adaptive["layer_sizes"]
    last_commit = len(sizes) - 1
    first, last = evidence.get("heavy_window_checkpoints", (0, last_commit))
    heavy = _heavy_prefix_window(sizes)
    if heavy is not None:
        first, last = max(first, heavy[0]), min(last, heavy[1])
    transfers = _generation_window(adaptive.get("generation_transfers"), first, last)
    if not transfers:
        return "DELEGATION_NOT_VERIFIED_IN_REPRESENTATIVE_WORK"
    active = {row[0] for row in transfers}
    idle = [depth for depth in range(first, last) if depth not in active]
    stamps = stamps or {}
    compared = [stamps.get(row["candidate"]) for row in (adaptive, control)]
    if any(values is None or len(values) <= last for values in compared):
        return "DELEGATION_LAYER_TIME_UNAVAILABLE"
    whole_timing = "commit_seconds" if timing == "heavy_commit_seconds" else timing
    if adaptive[whole_timing] >= control[whole_timing]:
        return "MATCHED_WHOLE_CONTROL_FASTER_OR_EQUAL"

    def elapsed(values, depths):
        return sum(values[depth + 1] - values[depth] for depth in depths)

    active_times = [elapsed(values, sorted(active)) for values in compared]
    idle_times = [elapsed(values, idle) for values in compared]
    # Control for drift that also improves layers where neither run moves parents.
    faster = active_times[0] < active_times[1]
    if min(idle_times) > 0:
        faster = faster and active_times[0] * idle_times[1] < active_times[1] * idle_times[0]
    if not faster:
        return "DELEGATION_LAYER_GAIN_UNVERIFIED"
    return {
        "control": control["candidate"], "expansion_checkpoints": [first, last],
        "transferred_source_depths": sorted(active), "transfers": len(transfers),
        "measured_transfers": transfers,
        "parents": sum(row[3] for row in transfers), "expanded_parents": sum(sizes[first:last]),
        "transfer_layer_seconds": active_times, "other_layer_seconds": idle_times,
        "timing_basis": timing, "adaptive_seconds": adaptive[timing], "control_seconds": control[timing],
        "whole_work_comparison": {"timing_basis": whole_timing, "adaptive_seconds": adaptive[whole_timing],
                                  "control_seconds": control[whole_timing]},
    }


def _confirm_generation_work(comparison, report, sizes, complete, first, last, *, dense):
    if not isinstance(comparison, dict):
        return None
    checkpoints = comparison.get("expansion_checkpoints")
    measured = comparison.get("measured_transfers")
    if not checkpoints or len(checkpoints) != 2 or not measured:
        return None
    start, end = checkpoints
    if not first <= start < end <= last:
        return None
    transfers = _generation_window(_generation_transfers(report, sizes, complete, dense=dense), start, end)
    if transfers is None:
        return None
    actual_rows = {tuple(row[:3]): row[3] for row in transfers}
    if any(actual_rows.get(tuple(row[:3]), 0) < row[3] for row in measured):
        return None
    return transfers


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
                               action="mixed-radix", allow_pull=False):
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
    if action == "xor":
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


def _coordinate_recipe_evidence(report, domain, recipe):
    """Verify the requested coordinates, generation and physical frontier independently."""
    codec = next((codec for codec in DENSE_COORDINATE_CODECS
                  if codec.receipt_codec == recipe.get("coordinate_codec")), None)
    if (codec is None or recipe.get("generation") not in (None, "direct", "materialized")
            or type(recipe.get("frontier_bits")) is not int or recipe["frontier_bits"] not in (2, 3)
            or recipe.get("expansion_policy", "push") not in ("push", "xor-pull-auto")):
        return None
    if codec.canonical_candidate is not None:
        digest = recipe.get("coordinate_request_digest")
        control = DENSE_LAYOUT_CONTROLS.get(recipe.get("coordinate_plan"))
        if (control is None or recipe.get("coordinate_control") != control
                or not isinstance(digest, str) or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)):
            return None
    operator = recipe.get("generation_operator")
    action, pull = "mixed-radix", recipe.get("expansion_policy", "push") == "xor-pull-auto"
    grouped = recipe.get("xor_pull_grouped", False)
    if (type(grouped) is not bool or grouped != (recipe.get("xor_pull_grouping") is not None)
            or grouped and not pull):
        return None
    if operator is not None:
        ranks = report.get("segment_memory_by_rank")
        if not isinstance(ranks, list) or not all(isinstance(rank, dict) for rank in ranks):
            return None
        definition = next((item for item in codec.generation_operators
                           if isinstance(operator, dict) and item.key == operator.get("key")), None)
        expected_program = coordinate_generation_program(definition, recipe.get("coordinate_certificate"))
        if (definition is None or recipe.get("generation") != "direct" or not isinstance(operator, dict)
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
    if pull and (operator is None or action != "xor" or recipe["frontier_bits"] != 3):
        return None
    phase = _cyclic_phase_rank_evidence(report, domain, coordinate_codec=codec.receipt_codec,
                                       action=action, allow_pull=pull)
    if phase is None:
        return None
    if operator is not None:
        if any(rank.get("product_route_generators") != expected_program["original_generators"]
               for rank in report["segment_memory_by_rank"]):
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


def _hash_full_history_executed(report):
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    return (type(world) is int and world > 0 and isinstance(ranks, list) and len(ranks) == world
            and all(isinstance(row, dict) and row.get("banks") == 1
                    and row.get("segment_strategy") == "batch" and not row.get("bitmap_bytes")
                    and row.get("exact_cold_history") is None for row in ranks))


def _cold_history_evidence(report, medium, *, allow_invalidated_guard=False):
    ranks = report.get("segment_memory_by_rank")
    world = report.get("world")
    if type(world) is not int or world < 1 or not isinstance(ranks, list) or len(ranks) != world:
        return None
    if medium == "tmpfs":
        storage, peak, budget = "storage_bytes", "peak_storage_bytes_upper_bound", "tmpfs_budget_bytes"
        fields = ("storage_medium", "tmpfs_page_reserve_bytes")
    else:
        storage, peak, budget = "disk_bytes", "peak_disk_bytes_upper_bound", "disk_budget_bytes"
        fields = ()
    numeric_fields = ("rows", storage, peak, "ram_budget_bytes", budget)
    group_fields = ("tmpfs_groups_sha256", "tmpfs_group_index", "tmpfs_group_ranks")
    history = []
    for rank in ranks:
        if (not isinstance(rank, dict) or rank.get("banks") != 3
                or rank.get("segment_strategy") != "batch" or rank.get("exact_exchange") is not True
                or rank.get("packet_transport") is not None):
            return None
        stats = rank.get("exact_cold_history")
        if (not isinstance(stats, dict)
                or any(type(stats.get(field)) is not int or stats[field] < 0 for field in numeric_fields)
                or stats["ram_budget_bytes"] == 0 or stats[budget] == 0
                or not stats[storage] <= stats[peak] <= stats[budget]
                or bool(stats["rows"]) != bool(stats[storage])):
            return None
        observed = medium
        guard = stats.get("tmpfs_swap_guard")
        verified = stats.get("tmpfs_swap_guard_verified")
        guarded = "tmpfs_swap_guard" in stats or "tmpfs_swap_guard_verified" in stats
        if guarded:
            if medium != "tmpfs" or guard != "cgroup-v2-zero-swap" or type(verified) is not bool:
                return None
            if not verified:
                if not allow_invalidated_guard:
                    return None
                observed = "tmpfs-unverified"
        if stats.get("storage_medium", "disk") != observed:
            return None
        if medium == "tmpfs":
            reserve = stats.get("tmpfs_page_reserve_bytes")
            if (type(reserve) is not int or not 0 < reserve < stats[budget]
                    or stats[peak] and stats[peak] < reserve + stats[storage]
                    or "state_archive_disk_budget_bytes" in rank):
                return None
        row = {field: stats[field] for field in (*numeric_fields, *fields)}
        if guarded:
            row.update(tmpfs_swap_guard=guard, tmpfs_swap_guard_verified=verified)
        if any(field in stats for field in group_fields):
            digest, index, count = (stats.get(field) for field in group_fields)
            if (not guarded or not isinstance(digest, str) or len(digest) != 64
                    or any(value not in "0123456789abcdef" for value in digest)
                    or type(index) is not int or not 0 <= index < world
                    or type(count) is not int or not 1 <= count <= world):
                return None
            row.update((field, stats[field]) for field in group_fields)
        if "state_archive_disk_budget_bytes" in rank:
            archive_disk = rank["state_archive_disk_budget_bytes"]
            if type(archive_disk) is not int or archive_disk <= 0:
                return None
            row["state_archive_disk_budget_bytes"] = archive_disk
        history.append(row)
    grouped = [row for row in history if group_fields[0] in row]
    if grouped:
        counts = Counter(row["tmpfs_group_index"] for row in grouped)
        if (len(grouped) != world or len({row["tmpfs_groups_sha256"] for row in grouped}) != 1
                or set(counts) != set(range(len(counts)))
                or any(counts[row["tmpfs_group_index"]] != row["tmpfs_group_ranks"] for row in grouped)):
            return None
    return history


def _segmented_exchange(report):
    world = report.get("world")
    ranks = report.get("segment_memory_by_rank")
    if type(world) is not int or world < 2 or not isinstance(ranks, list) or len(ranks) != world:
        return None
    if not all(isinstance(row, dict) and row.get("exact_exchange") is True for row in ranks):
        return None
    packets = [row.get("packet_transport") for row in ranks]
    if all(packet is None for packet in packets):
        return "exact"
    if all(isinstance(packet, dict) and packet.get("protocol") in (
            "nccl_compact_credit_v1", "nccl_compact_credit_v2") for packet in packets):
        if len({packet["protocol"] for packet in packets}) == 1:
            return "compact"
    return None


def _compact_carousel_shape(report, slots):
    if _segmented_exchange(report) != "compact":
        return None
    ranks = report["segment_memory_by_rank"]
    plans = report.get("rank_plans") or ()
    if len(plans) != len(ranks):
        return None
    # These are invariant across the two schedules. Protocol v2 and the
    # dedicated pack/unpack streams are specific to TX3/RX3.
    rank_fields = ("segment_strategy", "resident_codec", "owner_lanes", "banks", "actual_queue_capacity",
                   "configured_segment_rows", "compact_positions", "admitted_owner_cuts", "bitmap_owner_page",
                   "bitmap_logical_owner", "bitmap_owner_rows", "hash_lookup_series_limit", "batch_owner_tile",
                   "batch_hash_merge_rows", "batch_hash_prefix_probe", "candidate_route",
                   "boundary_moves_per_parent_bound")
    packet_fields = ("producer_rows", "wire_record_bytes_per_row", "wire_state_bytes_per_row", "pack4_direct_owner",
                     "byte_direct_owner", "wide_sender_filter_policy", "rank_prefilter_policy")
    pin_requested = any("owner_weights_pinned" in rank for rank in ranks)
    cuts = report.get("owner_cuts")
    if pin_requested:
        # A stale pin is a valid exact run, but isn't the requested transport comparison.
        if (not isinstance(cuts, list) or len(cuts) != len(ranks) + 1
                or any(rank.get("owner_weights_pinned") is not True
                       or rank.get("legacy_plan_capacity_is_not_the_segment_limit") is not True
                       or rank.get("admitted_owner_cuts") != cuts
                       or any(type(rank.get(key)) is not int or rank[key] <= 0
                              for key in ("rows_per_bank", "slots_per_segment", "bytes_per_segment"))
                       for rank in ranks)):
            return None
        rank_fields += ("rows_per_bank", "slots_per_segment", "bytes_per_segment",
                        "capacity_limit_per_rank", "capacity_limit_scope")
    ring = slots == 3
    shape = []
    for plan, rank in zip(plans, ranks):
        packet = rank["packet_transport"]
        if (not isinstance(plan, dict) or plan.get("compact_transport") is not True
                or plan.get("compact_route_lookahead", False) is not False
                or plan.get("compact_packet_slots", 1) != slots or plan.get("compact_receive_slots", 1) != slots
                or packet.get("protocol") != ("nccl_compact_credit_v2" if ring else "nccl_compact_credit_v1")
                or packet.get("tx_exchange_slots") != slots or packet.get("rx_exchange_slots") != slots
                or packet.get("producer_slots") != 1
                or packet.get("tx_pack_stream_separate") is not ring
                or packet.get("rx_unpack_stream_separate") is not ring):
            return None
        shape.append(dict({key: rank.get(key) for key in rank_fields},
                          **{key: packet.get(key) for key in packet_fields}))
    result = {"owner_cuts": cuts, "ranks": shape}
    if pin_requested:
        result["owner_weights_pinned"] = True
    return result


def _compact_hash_rank_geometry(geometry, shape):
    if geometry is not None and shape is not None and shape.get("owner_weights_pinned") is True:
        # Segmented hash allocates extents independently of this legacy estimate.
        return [{key: value for key, value in plan.items() if key != "capacity"} for plan in geometry]
    return geometry


def _wide_sender_checkpoints(checkpoints, expanded_depths, totals):
    if not isinstance(checkpoints, list) or len(checkpoints) != min(expanded_depths, _PILOT_DEPTH) + 1:
        return False
    if checkpoints[0] != [0, 0, 0] or any(
        not isinstance(row, list) or len(row) != 3 or any(type(value) is not int for value in row)
        for row in checkpoints
    ):
        return False
    for previous, current in zip(checkpoints, checkpoints[1:]):
        raw, removed, policy = (right - left for left, right in zip(previous, current))
        if not 0 <= policy <= removed <= raw:
            return False
    return all(left <= right for left, right in zip(checkpoints[-1], totals))


def _boundary_filter_shape(report):
    if _segmented_exchange(report) != "compact":
        return None
    ranks = report["segment_memory_by_rank"]
    rank_fields = ("boundary_moves_per_parent_bound", "actual_queue_capacity", "owner_lanes", "banks")
    packet_fields = ("producer_rows", "producer_slots", "tx_exchange_slots", "rx_exchange_slots",
                     "wire_record_bytes_per_row", "wire_state_bytes_per_row")
    shape = []
    for rank in ranks:
        packet = rank["packet_transport"]
        if (rank.get("candidate_route") != "adjacent-boundary" or rank.get("segment_strategy") != "batch"
                or "generation_delegated_parents_received" in rank
                or any(type(rank.get(key)) is not int or rank[key] <= 0 for key in rank_fields)
                or any(type(packet.get(key)) is not int or packet[key] <= 0 for key in packet_fields)):
            return None
        shape.append({**{key: rank[key] for key in rank_fields},
                      **{key: packet[key] for key in packet_fields},
                      "admitted_owner_cuts": rank.get("admitted_owner_cuts")})
    if len({row["boundary_moves_per_parent_bound"] for row in shape}) != 1:
        return None
    return shape


def _wide_sender_evidence(report, *, adaptive, expanded_depths, boundary=False):
    if expanded_depths < 0 or _segmented_exchange(report) != "compact":
        return None
    raw, removed, active_removed, depths, committed = [], [], [], [], []
    generated, committed_generated = [], []
    for rank in report["segment_memory_by_rank"]:
        packet = rank["packet_transport"]
        before = packet.get("wide_sender_filter_raw_remote_rows")
        reduction = packet.get("wide_sender_filter_removed_remote_rows")
        policy = packet.get("wide_sender_filter_auto")
        if (packet.get("wide_sender_filter_enabled") is not adaptive
                or packet.get("wide_sender_filter_policy") != ("auto" if adaptive else "off")
                or type(before) is not int or type(reduction) is not int or not 0 <= reduction <= before):
            return None
        if not adaptive:
            if policy is not None or reduction != 0:
                return None
            count, depth = 0, None
        else:
            if not isinstance(policy, dict):
                return None
            count = policy.get("committed_policy_removed_rows")
            depth = policy.get("first_committed_policy_removal_depth")
            if (type(count) is not int or not 0 <= count <= reduction
                    or depth is not None and (type(depth) is not int or not 0 <= depth < expanded_depths)
                    or (count == 0) != (depth is None)):
                return None
        checkpoints = packet.get("wide_sender_committed_counters")
        if checkpoints is not None and not _wide_sender_checkpoints(
            checkpoints, expanded_depths, (before, reduction, count),
        ):
            return None
        if boundary:
            # Send counters can include an interrupted expansion. The
            # compact route total, like these checkpoints, stops at Commit.
            covers_end = checkpoints is not None and expanded_depths < len(checkpoints)
            if covers_end:
                before, reduction, policy_removed = checkpoints[-1]
                if policy_removed != count:
                    return None
            routed = rank.get("compact_batch_routed_candidates")
            if type(routed) is not int or not 0 <= before - reduction <= routed:
                return None
            total = routed + reduction
            if total >= (1 << 64) - 1:
                return None  # Native counters may have saturated.
            generated.append(total)
            rows = packet.get("wide_sender_committed_generated_rows")
            if rows is not None:
                if (checkpoints is None or not isinstance(rows, list) or len(rows) != len(checkpoints)
                        or rows[0] != 0 or any(type(value) is not int for value in rows)
                        or rows[-1] > total or (covers_end and rows[-1] != total)
                        or any(next_count - count < next_remote[0] - remote[0]
                               for count, next_count, remote, next_remote in
                               zip(rows, rows[1:], checkpoints, checkpoints[1:]))):
                    return None
            committed_generated.append(rows)
        committed.append(checkpoints)
        active_removed.append(count)
        depths.append(depth)
        raw.append(before)
        removed.append(reduction)
    if adaptive and not any(active_removed):
        return None
    result = {"raw_by_rank": raw, "removed_by_rank": removed, "policy_removed_by_rank": active_removed,
              "first_policy_removal_depth_by_rank": depths,
              "committed_by_rank": committed if all(value is not None for value in committed) else None}
    if boundary:
        result["generated_by_rank"] = generated
        if all(rows is not None for rows in committed_generated):
            result["committed_generated_by_rank"] = committed_generated
    return result


def _loop_route_evidence(report):
    if _segmented_exchange(report) != "exact":
        return None
    ranks = report["segment_memory_by_rank"]
    route = ranks[0].get("candidate_route")
    if route not in ("all-generators", "permutation-self-loop"):
        return None
    counts = [rank.get("exact_batch_routed_candidates") for rank in ranks]
    if not all(rank.get("segment_strategy") == "batch" and rank.get("candidate_route") == route
               and type(count) is int and count >= 0 for rank, count in zip(ranks, counts)):
        return None
    return route, counts


def _loop_route_checkpoints(report, totals):
    checkpoints = [rank.get("exact_batch_committed_candidates") for rank in report["segment_memory_by_rank"]]
    length = min(len(report["layer_sizes"]), _PILOT_DEPTH + 1)
    if length and all(
        isinstance(values, list) and len(values) == length and values[0] == 0
        and all(type(count) is int and 0 <= count <= total for count in values)
        and all(left <= right for left, right in zip(values, values[1:]))
        for values, total in zip(checkpoints, totals)
    ):
        return checkpoints
    return None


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


def confirms_execution(selection, report):
    """Check a production result against the recorded pilot before reuse."""
    actual = tuple(report["layer_sizes"])
    complete = report["status"] == "COMPLETE"
    selected = selection.get("selected")
    completion_pull = _uncompared_coordinate_pull(selection, selected)
    if selected in DENSE_COORDINATE_PULL_CONTROLS and not completion_pull:
        comparison = selection.get("coordinate_pull_comparisons", {}).get(selected)
        if not isinstance(comparison, dict) or comparison.get("control") != DENSE_COORDINATE_PULL_CONTROLS[selected]:
            return False
    if selected in DENSE_LAYOUT_CONTROLS:
        comparison = selection.get("coordinate_layout_comparisons", {}).get(selected)
        if (not isinstance(comparison, dict)
                or comparison.get("control") != _layout_control(selected, selection.get("candidates", ()))):
            return False
    if selected in DENSE_COORDINATE_RECIPES:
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
    if selected in PACKED_AFFINE_ARMS:
        recipe = selection.get("hash_coordinate_recipes", {}).get(selected, {})
        packed = packed_affine_execution_evidence(
            report, recipe.get("coordinate_certificate"), archive=requested_contract == "STATE_ARCHIVE")
        expected_packed = selection.get("selected_affine_packed")
        confirmed = packed is not None and (expected_packed is None or packed == expected_packed)
        selection["production_affine_packed_confirmed"] = confirmed
        if not confirmed:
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
    mapped_index = selected in {"hash_index_mapped", "hash_index_hybrid"}
    mapped = None
    if mapped_index:
        mapped = _mapped_hash_index_evidence(report, allow_mapped_scratch=selected == "hash_index_hybrid")
        installations, peaks = mapped if mapped is not None else (None, None)
        selection["production_mapped_hash_index_installations_by_rank"] = installations
        selection["production_mapped_hash_index_peak_bytes_by_rank"] = peaks
    coordinate_phase = None
    if selected in DENSE_COORDINATE_RECIPES:
        recipe = selection.get("dense_plan_recipes", {}).get(selected)
        if recipe is None:
            recipe = DENSE_COORDINATE_RECIPES[selected].evidence()
        coordinate_domain = selection.get("coordinate_rank_domains", {}).get(
            selected, selection.get("product_rank_domains", {}).get(selected))
        coordinate_phase = _coordinate_recipe_evidence(report, coordinate_domain, recipe)
        selected_phase = selection.get("selected_cyclic_phase_rank")
        confirmed = coordinate_phase is not None and (selected_phase is None or coordinate_phase == selected_phase)
        selection["production_cyclic_phase_rank_confirmed"] = confirmed
        if coordinate_phase is not None and coordinate_phase["generation"] != "materialized":
            selection["production_direct_rank_confirmed"] = confirmed
        if not confirmed:
            return False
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
    pilot_complete = completion_pull or selection["scope"] == "FULL_BFS"
    _check_prefix(actual, complete, expected, pilot_complete)
    if pilot_contract == "STATE_ARCHIVE":
        archive = report.get("state_archive")
        archived = archive.get("layer_sizes") if isinstance(archive, dict) else None
        covers_pilot = isinstance(archived, list) and tuple(archived[:len(expected)]) == expected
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
        allocation = selection.get("selected_dense_xor_allocation")
        if allocation and coordinate_phase is not None and selection["status"] == "MEASURED":
            bound = (same_admission and bool(queues and batches)
                     and requested_contract in (None, "LAYER_COUNTS")
                     and _same_dense_launch_shape(geometry, live)
                     and allocation == _dense_xor_allocation(report, coordinate_phase))
            selection["production_dense_allocation_confirmed"] = bound
            matches = bound
            if bound and live != geometry:
                selection["production_legacy_capacity_by_rank"] = [row["capacity"] for row in live]
                selection.setdefault("production_performance_status", "UNVERIFIED_AUTO_CAPACITY")
                selection.update(speed_status="UNVERIFIED", public_balanced_slowdown_status="UNVERIFIED")
                selection.setdefault("live_admission", {}).update(
                    geometry_changed=True, legacy_capacity_changed=True, comparison_scope="ORIGINAL_PILOT_ONLY")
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
        transfers = _generation_window(_generation_transfers(report, actual, complete, dense=True), first, last)
        matched = (isinstance(comparison, dict) and comparison.get("control") == DENSE_DIRECT_JOINT_CONTROL
                   and comparison.get("scalar_control") == DENSE_DIRECT_OWNER_CONTROL
                   and observed is not None and observed[0] == selection.get("selected_dense_joint_shape")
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
        confirmed = prefilter is not None and first <= prefilter[0] < last
        if confirmed and selected == CYCLIC_ADJACENT_PREFILTER_ARM:
            confirmed = _observed_cyclic_adjacent_rank(report, selection.get("cyclic_adjacent_rank_domain"), "auto")
        selection["production_adaptation_confirmed"] = confirmed
        if not confirmed:
            return False
    if mapped_index and mapped is None:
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
    if confirmed and pilot_contract == "STATE_ARCHIVE":
        selection["archive_performance_status"] = selection["scope"]
    return confirmed


def prefer_admitted_orbit(preset, selection, orbit, world):
    """Use a certified local-action majority when a pilot can't rank full plans."""
    status = selection["status"]
    orbit_compared = any(key.startswith("dihedral_dense") for key in selection.get("compared_candidates", ()))
    full_comparison = status == "MEASURED" and selection.get("scope") == "FULL_BFS"
    orbit_refused = any(
        attempt["candidate"] == "dihedral_dense"
        and (attempt.get("admission") in EXECUTION_MEMORY_REFUSALS or attempt.get("capacity_stop"))
        for attempt in selection.get("attempts", ())
    )
    if (preset != "balanced" or status not in {"INCONCLUSIVE", "ADMISSION_ONLY_UNVERIFIED", "MEASURED",
                                              DORMANT_MIXED_PULL_STATUS}
            or orbit_compared or full_comparison or orbit_refused
            or orbit is None or world < 2 or not orbit.get("rotation_full_domain")
            or orbit["allocated_rank_domain"] < _MIN_WORK):
        return selection["selected"]
    local, total = orbit["orbit_local_generators"], len(orbit["rotation_moves"])
    if 2 * local <= total:
        return selection["selected"]
    # Within-orbit actions never send state payload to another rank. This
    # is a bound on candidate traffic, not a prediction of elapsed time.
    selection.update(selected="dihedral_dense", speed_status="UNVERIFIED",
                     status="STRUCTURAL_FALLBACK_UNVERIFIED",
                     fallback_evidence={"kind": "CERTIFIED_ORBIT_LOCAL_ACTIONS", "pilot_status": status,
                                        "local_generators": local,
                                        "generator_count": total, "rank_domain": orbit["allocated_rank_domain"]})
    return selection["selected"]


def _compare_execution(graph, candidates, preset, deadline, launch, *, first_probe=None, dense_domains=None,
                     fallback=None, pilot_depth=None, excluded=None, admitted_fallback=False, pilot_directory=None,
                     completed_pilots=None, save_all_states=False, dense_recipes=None, pull_cohort=None):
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
        if selected in DENSE_LAYOUT_CONTROLS:
            comparison = result.get("coordinate_layout_comparisons", {}).get(selected)
            control = _layout_control(selected, candidates)
            if not isinstance(comparison, dict) or comparison.get("control") != control:
                selected = result["selected"] = control if control in candidates else base
        if selected in DENSE_COLOR_ARMS:
            result["dense_color_rank_domain"] = (dense_domains or {}).get(selected)
        if result["status"] in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN", "COMPLETION_FALLBACK_UNVERIFIED"}:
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
    if len(candidates) < 2 or deadline <= started:
        return finish()
    cpu = evidence["cpu_prefix"] = _cpu_prefix(graph, min(deadline, started + _CPU_SECONDS))
    known = tuple(cpu["layer_sizes"])
    cpu_full = cpu["stop"] == "EXHAUSTED"
    if cpu_full and sum(known) < _MIN_WORK:
        if not admitted_fallback:
            evidence["status"] = "SMALL_EXACT_GRAPH"
        return finish()
    # One extra allowed expansion observes the empty frontier when the CPU
    # proved the exhaustion depth.
    requested_depth = pilot_depth if pilot_depth is not None else _PILOT_DEPTH
    depth = evidence["pilot_depth"] = min(len(known), requested_depth) if cpu_full else requested_depth
    order = candidates if first_probe not in candidates else (first_probe, *(c for c in candidates if c != first_probe))
    if pull_cohort:
        priority = pull_cohort["candidates"]
        order = tuple(dict.fromkeys((*priority, *order)))
        evidence["binary_pull_schedule"] = pull_cohort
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
    adjacent_domain = dense_domains.get(CYCLIC_ADJACENT_PREFILTER_ARM)
    if adjacent_domain is not None and CYCLIC_ADJACENT_PREFILTER_ARM in candidates:
        evidence["cyclic_adjacent_rank_domain"] = adjacent_domain
    generation_arms = {
        key: adaptive for adaptive in candidates if adaptive in DENSE_GENERATION_ARMS
        for key in (adaptive, _dense_generation_control(adaptive, candidates))
    }
    observed = []
    reports = {}
    stamps = {}
    runnable = set()
    baseline_refusal = None
    reusable = {
        candidate: report for candidate, report in (completed_pilots or {}).items()
        if len(report["layer_sizes"]) <= depth
    }
    timed_count = sum(candidate not in reusable for candidate in order)
    with TemporaryDirectory(prefix="mgbfs-execution-pilots-", dir=pilot_directory) as directory:
        for index, candidate in enumerate(order):
            now = monotonic()
            attempt = {"candidate": candidate}
            evidence["attempts"].append(attempt)
            previous = reusable.get(candidate)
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
                    else:
                        slots = _cold_pilot_slots(deadline - now)
                        if not slots:
                            attempt["reason"] = "STARTUP_BUDGET"
                            evidence["screening_deferred_candidates"] = remaining
                            break
                        remaining = remaining[:slots]
                # Reserve an extra share for a wide portfolio's timed reference.
                reference_reserve = int(not pull_cohort and timed_count >= 5 and base in remaining)
                weight = 1 + (reference_reserve if candidate == base else 0)
                phase_end = now + (deadline - now - 0.5) * weight / (len(remaining) + reference_reserve)
                if pull_cohort:
                    attempt["budget_seconds"] = max(0.0, phase_end - now)
                if phase_end - now < 0.35:
                    attempt["reason"] = "STARTUP_BUDGET"
                    if not reusable:
                        break
                    continue
                try:
                    with profile_budget(phase_end), TemporaryDirectory(dir=directory, prefix=f"arm-{index}-") as arm:
                        report = launch(candidate, Path(arm) / "result", depth, phase_end)
                except (NativeGraphAdmissionError, ProfileBudgetExpired, TimeoutExpired, FrontierUnavailable) as error:
                    attempt.update(reason=type(error).__name__, wall_seconds=monotonic() - now)
                    if isinstance(error, NativeGraphAdmissionError) and error.native_code:
                        attempt["admission"] = error.native_code
                        if candidate == base and error.native_code in EXECUTION_MEMORY_REFUSALS:
                            baseline_refusal = error.native_code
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
                          "pilot_native_setup_seconds"):
                if stage in report:
                    attempt[stage] = report[stage]
            sizes = tuple(report.get("layer_sizes", ()))
            reason = report.get("reason")
            complete = report.get("status") == "COMPLETE" and reason in _FULL_REASONS
            attempt.update(reason=reason, wall_seconds=monotonic() - now, last_depth=len(sizes) - 1)
            if not sizes or sizes[0] != 1 or any(type(size) is not int or size <= 0 for size in sizes):
                raise RuntimeError("EXECUTION_PILOT_INVALID_LAYERS")
            _check_prefix(sizes, complete, known, cpu_full)
            for previous, previous_complete in observed:
                _check_prefix(sizes, complete, previous, previous_complete)
            observed.append((sizes, complete))
            if save_all_states and candidate in DENSE_COLOR_ARMS and _dense_color_archive(report) is None:
                attempt["comparison_excluded"] = "STATE_ARCHIVE_PILOT_OUTPUT_NOT_VERIFIED"
                continue
            if rotation_archive or archive_reductions and (candidate == base or candidate in archive_reductions):
                archive = report.get("state_archive")
                attempt["archive_pilot_output_verified"] = (
                    isinstance(archive, dict) and archive.get("layer_sizes") == list(sizes)
                )
                # A computed frontier can be ahead of the exported prefix on a
                # real write failure. Keep its capacity status but never time it.
                if rotation_archive and not attempt["archive_pilot_output_verified"] and reason not in {
                    "STATE_ARCHIVE_LAYER", "STATE_ARCHIVE_DISK_BUDGET",
                }:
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
                    report, hash_recipes.get(candidate, {}).get("coordinate_certificate"), archive=save_all_states)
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
                phase = _coordinate_recipe_evidence(report, product_domain, recipes[candidate])
                if phase is None:
                    attempt["comparison_excluded"] = "CYCLIC_PHASE_RANK_PLAN_NOT_VERIFIED"
                    continue
                attempt["cyclic_phase_rank"] = phase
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
                attempt["rank_prefilter_first_removal_depth"], attempt["rank_prefilter_committed_removed_by_rank"] = prefilter
            if _partial_admission(report):
                attempt["comparison_excluded"] = "PARTIAL_RANK_ADMISSION"
                continue
            if (complete and completed_pilots is not None and not attempt.get("reused_full_pilot")
                    and (preset == "balanced" or report.get("physical_peak_bytes_by_rank"))):
                completed_pilots[candidate] = report

            states = sum(sizes)
            if (report.get("status") == "INCOMPLETE" and reason == "STATE_ARCHIVE_LAYER"):
                attempt["capacity_stop"] = "STATE_ARCHIVE_WRITE_FAILED"
            elif report.get("status") == "INCOMPLETE" and reason == "STATE_ARCHIVE_DISK_BUDGET":
                attempt["capacity_stop"] = reason
            elif report.get("status") == "INCOMPLETE" and reason == "RESOURCE_10":
                details = [rank.get("resource_detail") or {} for rank in report.get("segment_memory_by_rank", ())]
                stops = [("reason", detail, stop) for detail, stop in _HASH_CAPACITY_STOPS.items()]
                history_stop = _COLD_STORAGE_LIMITS.get(history_medium)
                if history_stop is not None:
                    stops.append(("detail", history_stop, history_stop))
                for field, detail, stop in stops:
                    stopped = [rank for rank in details if rank.get(field) == detail]
                    if not stopped:
                        continue
                    attempt["capacity_stop"] = stop
                    exercised_placement = (
                        stop == history_stop
                        or candidate == "hash_index_hybrid" and any(attempt["mapped_hash_index_installations_by_rank"])
                    )
                    if (not save_all_states and exercised_placement
                            and any(rank.get("completed_depth") == len(sizes) - 1 for rank in stopped)):
                        # A native resource stop publishes only the prefix committed before the failed layer.
                        # It is evidence of coverage, with no comparable timing or memory claim.
                        attempt["resource_checkpoint_layer_sizes"] = list(sizes)
                    break
            if complete or (report.get("status") == "INCOMPLETE" and reason in _PREFIX_REASONS | _TIME_REASONS):
                runnable.add(candidate)
            capped = reason in _PREFIX_REASONS and len(sizes) == depth + 1
            if report.get("status") == "INCOMPLETE" and (capped or reason in _TIME_REASONS):
                # A committed prefix can prove coverage even without comparable timing.
                attempt["checkpoint_layer_sizes"] = list(sizes)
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
            if not complete and max(sizes) * 64 < dense_domains.get(candidate, 0):
                attempt["density_estimate"] = "SPARSE_PREFIX"
            if states < _MIN_WORK or monotonic() > deadline:
                continue
            committed = report.get("layer_committed_seconds") or ()
            commit = None
            if len(committed) == len(sizes) and all(
                type(value) in (int, float) and isfinite(value) for value in committed
            ) and all(previous <= following for previous, following in zip(committed, committed[1:])):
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
            )
        ), None)
        if baseline_stop is not None or baseline_refusal:
            reason = baseline_refusal or baseline_stop.get("capacity_stop", "PILOT_DEADLINE")
            unmeasured = {"candidate": base, "reason": reason}
            hard_capacity = bool(baseline_refusal or baseline_stop.get("capacity_stop"))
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
            if faster:
                fastest = min(faster, key=lambda row: row["native_seconds"])
                unmeasured = {"candidate": base, "reason": reference["reason"]}
                return finish_completed(fastest, unmeasured, completed_faster_than_reference={
                    "reference_committed_depth": reference["last_depth"],
                    "reference_seconds_lower_bound": lower_bound,
                    "completed_native_seconds": fastest["native_seconds"],
                })
        comparable = _align_balanced_prefixes(comparable, stamps)
    selected, decision = _choose_measured(preset, comparable, evidence, stamps)
    if admitted_fallback and decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE"}:
        decision.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    if decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE", "ADMISSION_ONLY_UNVERIFIED"}:
        selected = fallback
    else:
        decision.pop("speed_status", None)
    return finish(selected, decision)

def order_execution_candidates(candidates, rotations, *, preset="balanced"):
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
    rotations = {key: request for key, request in rotations.items() if key in candidates}
    first_rotation = next(iter(rotations), None)
    action_variants = []
    if first_rotation is not None:
        coordinates = rotations[first_rotation].get("coordinates")
        action_variants = [
            key for key, request in rotations.items()
            if key.endswith("_decoded") or request.get("coordinates") != coordinates
        ]
    structural = ["dihedral_dense", DENSE_WEIGHTED_ROTATION_ARM, *DENSE_COORDINATE_RECIPES,
                  *sorted(PACKED_AFFINE_ARMS), "ranked_dense",
                  DENSE_WEIGHTED_INTERVAL_ARM, CYCLIC_ADJACENT_PREFILTER_ARM,
                  "ranked_dense_product", LOCAL_DIRECT_RANK_ARM, LOCAL_XOR_PULL_ARM, LOCAL_MIXED_PULL_ARM,
                  DENSE_GENERATION_ARM, "ranked_dense_grouped",
                  DENSE_MIXED_INTERVAL_CONTROL, DENSE_MIXED_INTERVAL_ARM, DENSE_INTERVAL_GENERATION_ARM,
                  "ranked_dense_product_prefilter", "ranked_dense_xor_push",
                  "ranked_dense_xor_pull", "ranked_dense_mixed_push", "ranked_dense_mixed_pull",
                  DENSE_OWNER_ARM, DENSE_OWNER_CONTROL,
                  DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_OWNER_ARM,
                  DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_JOINT_ARM,
                  "ranked_dense_owner_adjacent", "ranked_dense_owner", "segmented_exchange_compact",
                  f"{HASH_DEDUP_ALTERNATE}_compact",
                  LOOP_FREE_HASH_ARM, "hash_generator_reduced",
                  HASH_DEDUP_REDUCED,
                  *(name for name, recipe in HASH_TRAVERSAL_RECIPES.items()
                    if recipe.dedup == "alternate" and recipe.generators == "reduced"
                    and recipe.transport is not None),
                  "hash_generator_reduced_compact", "hash_generator_reduced_exact",
                  *WIDE_SENDER_FILTER_CONTROLS.values(),
                  *WIDE_SENDER_FILTER_CONTROLS, "hash_generation_adaptive"]
    priority = ([first_rotation] if first_rotation is not None else []) + structural
    if carousel_control is not None and carousel_control != BALANCED_COMPACT_CONTROL_ARM:
        priority.insert(priority.index(carousel_control) + 1, COMPACT_CAROUSEL_ARM)
    if preset == "maxmemory":
        # Try storage and index plans before changes to the generation or
        # packet processing schedule.
        generation_arms = (
            "hash_generation_adaptive", *WIDE_SENDER_FILTER_CONTROLS.values(), *WIDE_SENDER_FILTER_CONTROLS,
            DENSE_GENERATION_ARM,
            DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL, DENSE_INTERVAL_GENERATION_ARM,
            DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL,
        )
        colors = [key for arm, control in DENSE_COLOR_CONTROLS.items() for key in (control, arm)]
        # Give storage comparisons with ordinary route throughput a bounded
        # pilot before their capacity-queue variants. Each color keeps its own
        # same-geometry control, and native admission still gates every arm.
        def normal_coordinate_route(key):
            recipe = DENSE_COORDINATE_RECIPES.get(key)
            return recipe is not None and recipe.route_geometry == "balanced"

        colors.sort(key=lambda key: not normal_coordinate_route(key))
        normal_coordinates = [key for key in priority if normal_coordinate_route(key)]
        priority = [*normal_coordinates, *priority]
        priority = [*colors, *(key for key in priority if key not in generation_arms)]
        priority.extend(("capacity_default", "segmented_exchange_exact", HASH_DEDUP_ALTERNATE,
                         f"{HASH_DEDUP_ALTERNATE}_exact",
                         *COLD_HISTORY_MEDIA, "hash_full_history", "hash_index_mapped", "hash_index_hybrid"))
        if carousel_control == BALANCED_COMPACT_CONTROL_ARM:
            index = priority.index("capacity_default") + 1
            priority[index:index] = [carousel_control, COMPACT_CAROUSEL_ARM]
        return list(dict.fromkeys([
            *candidates[:1], *(key for key in priority if key in candidates), *action_variants,
            *(key for key in candidates if key not in generation_arms),
            *(key for key in generation_arms if key in candidates),
        ]))
    return list(dict.fromkeys([
        *candidates[:1], *(key for key in priority if key in candidates), *action_variants, *candidates,
    ]))


def execution_trial_bound(candidates, preset, external_candidates, *, certified_pilot_depth=None):
    """Bound collective launches, including required finalist controls."""
    candidates = set(candidates)
    external = candidates.intersection(external_candidates)
    certified_extension = certified_pilot_depth is not None and len(candidates) > 1
    if len(candidates) <= _FINAL_PILOT_COUNT and not certified_extension:
        return len(external)
    controls = sum(alternate in candidates and control in external
                   for alternate, control in _matched_controls(candidates))
    controls += sum(_dense_pull_control(candidate, candidates) in external
                    for candidate in _DENSE_PULL_CONTROLS
                    if candidate in candidates)
    # A deferred extra arm consumes its unused screening launch. Required
    # controls can be replayed and are accounted for in the final allowance.
    return len(external) + min(len(external), _FINAL_PILOT_COUNT + controls)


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
            # A killed process supplied no checkpoint. Leave the reference
            # room to finish while keeping the represented work nontrivial.
            checkpoint = min(limit, max(1, limit // 3))
            while checkpoint < limit and sum(sizes[:checkpoint + 1]) < _MIN_WORK:
                checkpoint += 1
        if checkpoint < 1 or sum(sizes[:checkpoint + 1]) < _MIN_WORK:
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
    refusal = failed.get("capacity_stop")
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


def _certified_final_depth(sizes, depth, finalists, attempts, seconds):
    """Estimate a common layer cap, including launch time, from completed pilots."""
    measured = {row["candidate"]: row for row in attempts if row.get("scope") == "MATCHED_PREFIX"
                and "layer_sizes" in row}
    share = (seconds - 0.5) / (len(finalists) + int(len(finalists) >= 5))
    work_limits = []
    for candidate in finalists:
        arm = measured.get(candidate)
        if arm is None:
            return depth
        expanded_depth = len(arm["layer_sizes"]) - 1
        if expanded_depth < 1 or tuple(arm["layer_sizes"]) != tuple(sizes[:expanded_depth + 1]):
            return depth
        native = _seconds(arm.get("native_seconds"))
        wall = _seconds(arm.get("wall_seconds"))
        if native is None or wall is None:
            return depth
        overhead = max(0.35, (wall - native) * 1.25)
        work_limits.append(sum(sizes[:expanded_depth]) * max(0, share - overhead) / (1.5 * native))
    work_limit = min(work_limits)
    expanded = 0
    for source, parents in enumerate(sizes[:_PILOT_DEPTH]):
        expanded += parents
        if expanded > work_limit:
            return max(depth, source)
    return max(depth, min(len(sizes), _PILOT_DEPTH))


def _cold_pilot_slots(seconds):
    slots = max(0, int((seconds - 0.5) // _COLD_PILOT_SLOT_SECONDS))
    # _compare_execution gives the reference an extra share with five or
    # more timed launches.
    return slots - int(slots >= 5)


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


def _balanced_coordinate_probe(candidates, domains, recipes):
    """Reserve one ordinary Push before trying multiple storage geometries."""
    eligible = []
    for key in candidates:
        plan = DENSE_COORDINATE_RECIPES.get(key)
        if (plan is None or plan.route_geometry != "balanced" or plan.expansion != "push"
                or plan.coordinate_control or plan.color_control or plan.frontier_bits != 3):
            continue
        if (recipes.get(key) or {}).get("generation", plan.generation) == "direct":
            eligible.append(key)
    # The domain estimates scan cost. Break ties in favor of a compiled
    # transition program, then use the admitted order. Only timing ranks plans.
    return min(eligible, key=lambda key: (domains.get(key, float("inf")),
                                          DENSE_COORDINATE_RECIPES[key].operator is None), default=None)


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
                or grouping[0] >= grouping[1] or type(domain) is not int or domain < _MIN_WORK):
            continue
        dependencies = _comparison_group(key, controls)
        if any(arm not in candidates or domains.get(arm) != domain for arm in dependencies):
            continue
        cohort = list(dict.fromkeys((candidates[0], *dependencies)))
        if len(cohort) * _COLD_PILOT_SLOT_SECONDS + 0.5 > seconds:
            continue
        # Source groups predict loads per output tile. The model decides
        # which basis to try first, never which one to execute in production.
        proposal = recipe.get("coordinate_proposal") or {}
        cost = _seconds(proposal.get("proposed_model_cost")) or float("inf")
        choices.append(((domain * grouping[0], cost), dict(
            reason="KEEP_GROUPED_PULL_AND_MATCHED_CONTROLS_TOGETHER",
            candidates=cohort, proposal=key, domain=domain, source_groups=grouping[0],
            original_generators=grouping[1], model_status="SCHEDULING_ONLY",
        )))
    return min(choices, key=lambda pair: pair[0])[1] if choices else None


def _screening_cohort(candidates, slots, preset, *, placement=None, excluded=None, speed_probe=None):
    controls = _comparison_controls(candidates, excluded=excluded)
    order = candidates
    if preset == "balanced" and DENSE_MIXED_INTERVAL_ARM in candidates:
        # This arm only exists when the compiler's structural owner forecast
        # predicts a benefit. Give the forecast a matched experiment.
        order = (DENSE_MIXED_INTERVAL_ARM, *candidates)
    if preset == "balanced":
        # A new layout may be the only one able to reuse source words.
        # Reserve one coherent comparison, only if the entire group fits.
        for key in candidates:
            if key in DENSE_LAYOUT_CONTROLS and DENSE_COORDINATE_RECIPES[key].grouped_pull:
                group = {candidates[0], *_comparison_group(key, controls)}
                if len(group) <= slots and group.issubset(candidates):
                    order = (key, *order)
                    break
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


def _maxmemory_final_cohort(order, anchors, deferred, controls, reusable, cold_slots, unused_screening):
    """Keep the memory comparison and test untried alternatives in spare slots."""
    available = set(order)
    reusable = reusable & available
    groups = {arm: set(_comparison_group(arm, controls)) for arm in order}
    chosen = {arm for group in groups.values() if group <= reusable for arm in group}

    def include(arm):
        group = groups.get(arm)
        if group is None or not group <= available or len((chosen | group) - reusable) > cold_slots:
            return False
        chosen.update(group)
        return True

    cold_arms = 0
    for arm in dict.fromkeys(anchors):
        if arm not in chosen and include(arm):
            cold_arms += 1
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
        if cold_arms == _FINAL_PILOT_COUNT:
            break
        if arm not in chosen and include(arm):
            cold_arms += 1
    return [arm for arm in order if arm in chosen] or order[:1], challengers


def _same_trial_context(earlier, later):
    fields = ("pilot_launch_mode", "pilot_communicator_reused_by_rank",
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
    return (before == after or bool(before and after and len(before) == len(after)
                                    and all(abs(x - y) <= _PHYSICAL_BASELINE_TOLERANCE
                                            for x, y in zip(before, after))))


def _confirm_close_finalists(graph, final, screening, depth, deadline, launch, options):
    """Reprobe exactly two once when end-of-run overhead can reverse the order."""
    if (final.get("status") != "MEASURED" or final.get("scope") != "FULL_BFS"
            or final.get("timing_basis") != "native_seconds"):
        return None
    times = final["compared_seconds"]
    if len(times) < 2:
        return None
    keys = sorted(times, key=times.get)[:2]
    launches = [row for row in (*screening["attempts"], *final["attempts"])
                if not row.get("reused_full_pilot")]
    first = {row["candidate"]: row for row in launches}
    # The existing external launch bound reserves three extra launches.
    # Never schedule a third observation or spend a control's retry slot.
    if len(launches) != len(first) or any(key not in first for key in keys):
        return None
    commits = [first[key].get("commit_seconds") for key in keys]
    if any(c is None or c > times[key] for key, c in zip(keys, commits)):
        return None
    a, b = keys
    gap = times[b] - times[a]
    spread = abs((times[a] - commits[0]) - (times[b] - commits[1]))
    if gap > spread or final["selected"] not in keys:
        return None
    note = dict(candidates=keys, native_gap_seconds=gap, tail_spread_seconds=spread)
    cached = options["completed_pilots"]
    ordered = [key for key in first if key in keys]
    remaining = deadline - monotonic()
    if (any(key not in cached for key in final["candidates"])
            or _cold_pilot_slots(remaining) < 2
            or 2 * max(first[key]["wall_seconds"] for key in keys) + 0.5 > remaining):
        return dict(note, status="NO_MATCHED_REPROBE_BUDGET")
    # Replay the complete cohort for control checks, changing only these
    # two observations. Reverse physical order, including deferred launches.
    saved = {key: report for key, report in cached.items() if key not in keys}
    _, repeat = _compare_execution(
        graph, final["candidates"], "balanced", deadline, launch, pilot_depth=depth,
        **dict(options, first_probe=ordered[-1], completed_pilots=saved, fallback=final["selected"]),
    )
    fresh = {row["candidate"]: row for row in repeat["attempts"] if not row.get("reused_full_pilot")}
    note.update(attempts=list(fresh.values()), status="UNVERIFIED_REPROBE")
    if (repeat.get("scope") != "FULL_BFS" or repeat.get("status") != "MEASURED"
            or repeat.get("timing_basis") != "native_seconds"
            or list(fresh) != ordered[::-1]
            or any(key not in repeat["compared_seconds"] or not _same_trial_context(first[key], fresh[key])
                   for key in keys)):
        return note
    _check_prefix(tuple(repeat["matched_layer_sizes"]), True, tuple(final["matched_layer_sizes"]), True)
    means = {key: (times[key] + repeat["compared_seconds"][key]) / 2 for key in keys}
    return dict(note, status="PAIRED_FULL_BFS", means=means,
                selected=min(means, key=means.get), repeat=repeat)


def choose_execution(graph, candidates, preset, deadline, launch, *, first_probe=None, dense_domains=None,
                     fallback=None, pilot_depth=None, excluded=None, admitted_fallback=False, pilot_directory=None,
                     pilot_layer_sizes=None, save_all_states=False, dense_recipes=None):
    """Screen an open portfolio, then spend the remaining budget on the finalists."""
    candidates = tuple(dict.fromkeys(candidates))
    options = dict(first_probe=first_probe, dense_domains=dense_domains, dense_recipes=dense_recipes,
                   fallback=fallback, excluded=excluded, admitted_fallback=admitted_fallback,
                   pilot_directory=pilot_directory, save_all_states=save_all_states)
    started = monotonic()
    # Maxmemory compares full-scope physical peaks. Retain exhausted arms
    # while giving timed-out candidates the remaining launch budget.
    if preset == "maxmemory" and len(candidates) > _FINAL_PILOT_COUNT and deadline - started >= 10:
        options["completed_pilots"] = {}
    has_certified_extension = pilot_depth is not None and bool(pilot_layer_sizes) and len(candidates) > 1
    screen_end = started + (deadline - started) * 0.45
    screen_slots = _cold_pilot_slots(screen_end - started)
    bounded_screen = len(candidates) >= _WIDE_PORTFOLIO_MIN and screen_slots < len(candidates)
    if (bounded_screen and preset == "balanced" and not save_all_states
            and first_probe not in candidates and not has_certified_extension):
        cohort = _binary_pull_cohort(candidates, dense_domains or {}, dense_recipes or {},
                                     deadline - started, excluded)
        if cohort:
            # Two short rounds can leave every Pull unfinished, after which
            # the default finalist slots cannot hold the complete control DAG.
            # Keep the original deadline and visit each program at most once.
            return _compare_execution(graph, candidates, preset, deadline, launch,
                                      pilot_depth=pilot_depth, pull_cohort=cohort, **options)
    speed_probe = (_balanced_coordinate_probe(candidates, dense_domains or {}, dense_recipes or {})
                   if bounded_screen and preset == "maxmemory" else None)
    if bounded_screen and screen_slots < _FINAL_PILOT_COUNT:
        # Put the full available time behind one cohort if splitting the
        # deadline cannot accommodate the reference and a comparison pair.
        slots = max(1, _cold_pilot_slots(deadline - started))
        # Maxmemory has no finalist round here. Give one admitted cold tier
        # a slot alongside a reference and another execution plan.
        placement = None
        if preset == "maxmemory" and _FINAL_PILOT_COUNT <= slots < len(candidates):
            eligible = _prioritize_cold_placement(candidates, candidates[:1], (), (), ())
            if eligible:
                placement = eligible[0]
        cohort = _screening_cohort(candidates, slots, preset, placement=placement, excluded=excluded,
                                   speed_probe=speed_probe)
        selected, evidence = _compare_execution(graph, cohort, preset, deadline, launch,
                                                pilot_depth=pilot_depth, **options)
        evidence.update(candidates=list(candidates), screening_deferred_candidates=[
            key for key in candidates if key not in cohort
        ])
        return _keep_dormant_mixed_pull(preset, selected, evidence)
    if (len(candidates) <= _FINAL_PILOT_COUNT and not has_certified_extension) or deadline - started < 10:
        selected, evidence = _compare_execution(graph, candidates, preset, deadline, launch,
                                                pilot_depth=pilot_depth, **options)
        return _keep_dormant_mixed_pull(preset, selected, evidence)

    screen_depth = min(pilot_depth or _PILOT_DEPTH, 32)
    screen_candidates = (
        _screening_cohort(candidates, screen_slots, preset, excluded=excluded, speed_probe=speed_probe)
        if bounded_screen else candidates
    )
    if bounded_screen:
        options["completed_pilots"] = {}
    winner, screening = _compare_execution(
        graph, screen_candidates, preset, screen_end, launch,
        pilot_depth=screen_depth, **options,
    )
    if bounded_screen:
        screening["screening_deferred_candidates"] = [key for key in candidates if key not in screen_candidates]
    if screening["status"] == "SMALL_EXACT_GRAPH":
        return winner, dict(screening, candidates=list(candidates))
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
            fastest, runner_up = sorted(times.values())[:2]
            # A close race still gets a second sample. With a clear lead
            # and no unmeasured arms, it would only repeat the same work.
            if fastest > 0 and runner_up >= fastest * 1.5:
                return winner, dict(screening, final_round_skipped="FULL_PORTFOLIO_CLEAR_LEAD")
            # A second full run is a precision check. Avoid paying for another
            # worker launch when orchestration dwarfs the cost of the whole
            # runner-up traversal, even if the native timings are close.
            launch_overheads = [
                attempt["wall_seconds"] - attempt["native_seconds"]
                for attempt in screening["attempts"]
                if attempt["candidate"] in times
                and attempt.get("scope") == "FULL_BFS"
                and attempt.get("wall_seconds") is not None
                and attempt.get("native_seconds") is not None
            ]
            if len(launch_overheads) >= len(times) and min(launch_overheads) >= 16 * runner_up:
                return winner, dict(screening, final_round_skipped="FULL_PORTFOLIO_REPROBE_OVERHEAD")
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
    final_order = list(dict.fromkeys([candidates[0], *priorities, *candidates]))
    late_probe = None
    if _MIXED_PULL_ARM not in final_order[:_FINAL_PILOT_COUNT]:
        late_probe = _mixed_pull_boundary_probe(preset, winner, screening, final_depth)
        if late_probe is not None:
            # The screened winner is the matched control. Give the hybrid
            # the remaining slot ahead of an already measured alternative.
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
    finalists = final_order[:_FINAL_PILOT_COUNT]
    if bounded_screen and preset == "maxmemory":
        reusable = {key for key, report in options["completed_pilots"].items()
                    if len(report["layer_sizes"]) <= (final_depth or _PILOT_DEPTH)}
        anchors = [*final_order[:1], screening["balanced_reference"], memory_choice] if ranked else final_order[:2]
        # A cold-start timeout is not a measurement of the direct reference.
        # Use a spare finalist slot before trying a new storage tier. Keep the
        # same collective launch bound and never retry a capacity refusal.
        if (speed_probe in final_order and speed_probe not in anchors
                and len(set(anchors) - reusable) < _FINAL_PILOT_COUNT
                and any(row["candidate"] == speed_probe and row["reason"] in _PILOT_TIMEOUTS | {"STARTUP_BUDGET"}
                        and not row.get("capacity_stop") and not row.get("admission")
                        and not row.get("comparison_excluded") for row in screening["attempts"])):
            anchors.append(speed_probe)
            final_order.remove(speed_probe)
            final_order.insert(1, speed_probe)
        challengers = _prioritize_cold_placement(
            final_order, anchors, screening["attempts"], screening["screening_deferred_candidates"], reusable,
        )
        finalists, challengers = _maxmemory_final_cohort(
            final_order, anchors, challengers, _comparison_controls(candidates, excluded=excluded),
            reusable, _cold_pilot_slots(deadline - monotonic()), set(screening["screening_deferred_candidates"]),
        )
        if challengers:
            screening["deferred_final_probe"] = challengers[0]
            if len(challengers) > 1:
                screening["deferred_final_probes"] = challengers
    elif bounded_screen and options["completed_pilots"]:
        completed = [key for key in screen_candidates if key in final_order and key in options["completed_pilots"]
                     and len(options["completed_pilots"][key]["layer_sizes"]) <= (final_depth or _PILOT_DEPTH)]
        # Cached evidence from this selection uses the same job and layer
        # scope. It takes no cold-launch share and its control stays present.
        uncached = [key for key in final_order if key not in completed][:_FINAL_PILOT_COUNT]
        finalists = list(dict.fromkeys([*final_order[:1], *completed, *uncached]))
    elif preset == "maxmemory" and screening.get("scope") == "FULL_BFS" and ranked:
        # Retain every compatible measured arm. A fresh speed reference can
        # change the slowdown allowance of arms outside the initial finalists.
        measured_full = {arm["candidate"] for arm in screening["attempts"]
                         if "guarded_peak_bytes" in arm}
        # Cached arms do not count against the three additional native launches.
        uncached = [key for key in final_order if key not in measured_full][:_FINAL_PILOT_COUNT]
        finalists = list(dict.fromkeys([
            *final_order[:1],
            *(key for key in final_order if key in measured_full),
            *uncached,
        ]))
    elif (bounded_screen and screening.get("scope") == "MATCHED_PREFIX" and ranked
          and late_probe is None and len(finalists) == _FINAL_PILOT_COUNT
          and _cold_pilot_slots(deadline - monotonic()) >= len(finalists)):
        finalists, challenger = _deferred_final_probe(
            final_order, finalists, screening["screening_deferred_candidates"], winner, candidates, excluded=excluded,
        )
        if challenger is not None:
            screening["deferred_final_probe"] = challenger
    # When the hybrid advances, reserve its matched one-shard control.
    # If the product arm already uses one shard, the compiler omits the
    # duplicate push recipe and the product arm itself is the control.
    controls = _comparison_controls(candidates, excluded=excluded)
    for alternate in tuple(finalists):
        for control in _comparison_group(alternate, controls):
            if control in final_order and control not in finalists:
                finalists.append(control)
    if (has_certified_extension and len(finalists) > 1 and final_depth == pilot_depth
            and screening.get("scope") == "MATCHED_PREFIX"):
        final_depth = _certified_final_depth(
            pilot_layer_sizes, final_depth, finalists, screening["attempts"], deadline - monotonic(),
        )
        screening["certified_screen_depth"] = screen_depth
        screening["certified_final_depth"] = final_depth
    selected, final = _compare_execution(
        graph, finalists, preset, deadline, launch, pilot_depth=final_depth,
        **dict(options, fallback=winner),
    )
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
                key in earlier and _same_trial_context(earlier[key], later[key])
                for key in final_times
            ):
                mean_times = {key: (initial_times[key] + seconds) / 2 for key, seconds in final_times.items()}
                selected = min(mean_times, key=mean_times.__getitem__)
                evidence.update(selected=selected, balanced_reference=selected,
                                timing_basis="two_round_mean_native_seconds", compared_seconds=mean_times)
                _bind_selected_pilot(evidence, later[selected])
    extra = []
    if (bounded_screen and preset == "balanced" and not retain_screening
            and evidence.get("timing_basis") == "native_seconds"):
        check = _confirm_close_finalists(graph, final, screening, final_depth, deadline, launch, options)
        if check:
            extra = check.get("attempts", [])
            if check["status"] == "PAIRED_FULL_BFS":
                selected = check["selected"]
                evidence = dict(check.pop("repeat"), selected=selected, balanced_reference=selected,
                                timing_basis="two_round_mean_native_seconds",
                                compared_candidates=check["candidates"], compared_seconds=check["means"])
                _bind_selected_pilot(evidence, next(row for row in extra if row["candidate"] == selected))
            evidence["finalist_confirmation"] = check
    evidence.update(candidates=list(candidates), screening=screening, final_round=final,
                    attempts=[*screening["attempts"], *final["attempts"], *extra], seconds=monotonic() - started)
    fresh = any(attempt["candidate"] == _MIXED_PULL_ARM for attempt in final["attempts"])
    chosen_round = final if fresh else screening
    return _keep_dormant_mixed_pull(preset, selected, evidence, chosen_round["attempts"])
