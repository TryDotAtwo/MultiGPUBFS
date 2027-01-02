"""Small public interface for repeated exact BFS and path searches."""

from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import threading
import time

from . import generic_session
from .artifact_paths import artifact_path
from .csr import (
    CsrDataset, CsrTraversalResult, _CSR_BATCH, _csr_batch, _csr_route_environment,
    _csr_route_policy, _record_csr_route, collect_csr_result,
)
from .execution_cache import (
    _cached_launch_geometry, archive_pilot_failed, cache_pressure_policy, execution_pressure, local_request_identity,
    recovered_execution, remember_execution, replay_local_selection, selected_only_eligible,
)
from .graph_definition import GraphDefinition, _flatten, _normalize_graph
from .launch import (
    _COLD_HISTORY_ENV, _PACKET_ADDR, _PACKET_BIND, _PACKET_ENV, _PACKET_RING, _PACKET_RX, _PATH_COMPACT,
    _PATH_SEGMENTED_NEAREST, _PATH_SEGMENTED_WINDOW,
    _compact_path_capability, _native_key_info, _require_memory_backend, _require_segmented_path_capabilities,
    _require_segmented_nearest_world, _supports_segmented_path, launch_csr_workers, run_graph,
)
from .memory_admission import (
    DENSE_COLOR_ARMS, HASH_DEDUP_ARMS, LOCAL_DIRECT_RANK_ARM, LOCAL_PULL_ARMS, TraversalOutput,
    configure_bitmap_owner_layout, explicit_frontier_environment,
    resolve_traversal_memory,
)
from .native_distribution import native_runtime
from .process_control import query as native_query
from .process_control import startup_timeout, startup_timeout_error
from .work_limits import normalize as normalize_work_seconds, wire as wire_work_seconds


_session_lock = threading.RLock()
_active_session = None

# These native planner statuses establish that the requested launch did not
# fit. A missing/broken planner response and an elapsed deadline do not.
_DIRECTION_OMITTED = object()


def _default_path_direction(preset, goal_mode, tune, env):
    # Respect explicit native routing and placement controls, including
    # switches set to zero. Both session launch paths share this decision.
    if preset == "maxmemory" and goal_mode == "nearest" and tune == "auto":
        from .path_capacity import _PINNED, _QUEUE_CAP
        controls = (_PATH_COMPACT, _PATH_SEGMENTED_NEAREST, "MGBFS_NATIVE_DISTRIBUTED_NEAREST",
                    _QUEUE_CAP, "MGBFS_SEGMENT_TEST_QUEUE_CAP", *_PINNED)
        if not any(key in env for key in controls):
            return "auto"
    return "forward"


def _preset(value):
    if value == "max_capacity":
        return "maxmemory"
    if value not in ("balanced", "maxmemory"):
        raise ValueError("INVALID_MEMORY_PRESET")
    return value


def _validate_compact_path_request(world, distributed_enabled):
    if world is not None and world < 2:
        raise ValueError("NATIVE_PATH_COMPACT_REQUIRES_MULTIPLE_GPUS")
    if not distributed_enabled:
        raise ValueError("NATIVE_PATH_COMPACT_DISTRIBUTED_DISABLED")


def _require_compact_path_capabilities(capabilities, *, direction, window):
    bidirectional = direction == "bidirectional"
    nearest = "graph_path_nearest_bidirectional_v1" if bidirectional else "graph_path_nearest_distributed_v1"
    required = (_compact_path_capability(bidirectional), nearest)
    if window:
        required += (f"graph_path_window_{direction}_v1",)
    if any(capabilities.get(key) is not True for key in required):
        raise RuntimeError("NATIVE_PATH_COMPACT_UNAVAILABLE: rebuild the native executable and CUDA library")


def _record_graph(output, graph):
    path = output / "graph.json"
    if not path.exists():
        path.write_text(graph.to_json(), encoding="utf-8")


def _record_capacity_policy(policy, report):
    selection = report.get("execution_selection") or {}
    replan = selection.get("pilot_capacity_replan")
    if replan and not selection.get("reused"):
        # Keep pilots outside production timing, even when only a pilot
        # ran out of memory and the first full-size attempt completed.
        from .capacity_recovery import annotate_recovery, attempt_record

        receipt = report.get("capacity_recovery")
        if receipt is None:
            key = selection["selected"]
            receipt = annotate_recovery(report, [attempt_record(key, report)])
            receipt.update(mode="PILOT_REPLAN", selected=key)
        receipt["pilot_stop"] = dict(replan)
    if report.get("capacity_recovery"):
        policy.update(capacity_recovery=report["capacity_recovery"]["status"],
                      capacity_slowdown_status="UNVERIFIED")
        return
    registry = policy.get("profile_registry", {})
    bound = registry.get("capacity_slowdown_status", "UNVERIFIED")
    policy["capacity_slowdown_status"] = bound
    comparison = registry.get("capacity_comparison")
    if comparison and comparison["baseline_memory_backend"] != comparison["selected_memory_backend"]:
        policy["cross_backend_slowdown_status"] = bound
    elif policy["memory_backend"] == "permutation_bitmap":
        policy["cross_backend_slowdown_status"] = "UNVERIFIED"
    slowdown = report.get("autotune", {}).get("capacity_slowdown", {})
    if slowdown:
        policy["same_backend_pilot_slowdown_status"] = slowdown.get("status", "UNVERIFIED")


def _record_execution_scope(policy, report):
    """Separate the original comparison from work done by this API call."""
    execution = report.get("execution_selection", {})
    if not execution:
        return
    # Keep seconds and attempts together as evidence for the chosen profile.
    # A cache hit still pays for admission and launch, but runs no new pilots.
    reused = execution.get("reused") is True
    execution["pilot_selection_seconds_this_call"] = 0.0 if reused else execution.get("seconds")
    live = execution.get("live_admission") or {}
    changed = (live.get("pressure_changed") or live.get("geometry_changed")
               or execution.get("cache_pressure_change"))
    if execution.get("enumerated_reference") or execution.get("status") == "SMALL_NATIVE_COMPLETE":
        # A complete first traversal proves coverage but supplies no second
        # measurement to compare, including after live readmission.
        policy["execution_comparison_scope"] = "UNVERIFIED"
        if live:
            live["comparison_scope"] = "UNVERIFIED"
    elif execution.get("recovery_profile") is not None:
        # Completion under pressure is evidence of capacity. There was
        # never a comparable timing pilot for this learned recipe.
        policy["execution_comparison_scope"] = "UNVERIFIED"
        if live:
            live["comparison_scope"] = "UNVERIFIED"
    elif reused or changed:
        policy["execution_comparison_scope"] = "ORIGINAL_PILOT_ONLY"
    elif execution.get("scope"):
        policy["execution_comparison_scope"] = execution["scope"]
    if changed:
        # A reusable exact launch is not a new physical comparison under the
        # changed pressure. Its original pilot remains historical evidence.
        for field in ("capacity_slowdown_status", "cross_backend_slowdown_status",
                      "same_backend_pilot_slowdown_status"):
            if field in policy:
                policy[field] = "UNVERIFIED"
        if "archive_performance_status" in execution:
            execution["archive_performance_status"] = "UNVERIFIED"


def _execution_arm_identity(arm, *, options=True):
    """Semantic catalog identity; live limits matter only for the selected arm."""
    workers = arm.memory.workers
    if not options and workers.cold_history is not None:
        cold = workers.cold_history
        workers = replace(workers, cold_history=replace(
            # An unselected automatic scratch destination follows output.parent.
            # The selected arm still compares its complete directory and limits
            # below (options=True), and explicit request paths remain in env.
            cold, directory="", ram_bytes=0, disk_bytes=0,
            archive_disk_bytes=None if cold.archive_disk_bytes is None else 0,
            tmpfs_bytes=None if cold.tmpfs_bytes is None else 0,
        ))
    return (arm.memory.backend, arm.memory.strategy, workers, arm.preset,
            arm.rank_domain, json.dumps(arm.memory.launch_options, sort_keys=True) if options else None,
            json.dumps(arm.recipe.evidence(), sort_keys=True) if arm.recipe else None)


def _execution_hardware(inventory):
    return tuple(tuple(row.get(field) for field in (
        "device", "uuid", "pci_bus_id", "total_bytes", "compute_major", "compute_minor", "sm_count", "l2_bytes",
        "cold_additional_reserve_bytes",
    )) for row in inventory)


def _geometry_family_identity(arm):
    options = {key: value for key, value in arm.memory.launch_options.items()
               if key not in ("shards", "_batch")}
    return (_execution_arm_identity(arm, options=False), json.dumps(options, sort_keys=True))


def _execution_catalog_identity(configurations, candidates, geometry_arms):
    """Generated batch sizes are live proposals, not new logical requests."""
    names, recipes = [], []
    for key in candidates:
        name = "native_hash_geometry_family_v1" if key in geometry_arms else key
        if name not in names:
            names.append(name)
        if key in configurations:
            recipe = (name, _geometry_family_identity(configurations[key]) if key in geometry_arms
                      else _execution_arm_identity(configurations[key], options=False))
            if recipe not in recipes:
                recipes.append(recipe)
    return tuple(names), tuple(recipes)


def _selected_launch_memory(arm, selected, selection, world):
    """Bind the same native recipe and per-rank geometry on cold and warm calls."""
    from .memory_admission import bind_traversal_recipe

    bind_traversal_recipe(selection, selected, arm)
    if selected in {LOCAL_DIRECT_RANK_ARM, *LOCAL_PULL_ARMS}:
        selection["local_direct_rank_domain"] = arm.rank_domain
    if selected in DENSE_COLOR_ARMS:
        selection["dense_color_rank_domain"] = arm.rank_domain
    memory = arm.memory
    geometry = selection.get("selected_rank_geometry")
    if selected == selection.get("completed_candidate"):
        geometry = selection.get("completed_candidate_geometry")
    if selected == selection["selected"] and geometry and len(geometry) == world:
        shards = {plan["shards"] for plan in geometry}
        batches = {plan["batch"] for plan in geometry}
        if len(shards) == len(batches) == 1 and min(shards | batches) > 0:
            options = dict(memory.launch_options)
            options.setdefault("shards", shards.pop())
            options.setdefault("_batch", batches.pop())
            memory = replace(memory, launch_options=options)
    return memory


def _archive_cache_context(saved, directory, capabilities):
    """Check the live output volume before admitting a cached traversal."""
    from shutil import disk_usage

    required = saved.get("_archive_required_disk_bytes")
    if type(required) is not int or required <= 0:
        return None
    free = disk_usage(directory).free
    if free < required:
        return None
    return dict(save_all_states=True, disk_free_bytes=free,
                rank_budget_capable=capabilities.get("graph_state_archive_rank_budget_v1") is True)


def _readmit_selected_local(profiles, identity, graph, native, load_inventory, deadline, prepare, decision,
                            *, archive_directory=None, archive_filesystem=None, capabilities=None):
    """Recheck one previously executed plan before any portfolio preflight."""
    from .production_selection import require_native_selection

    if archive_directory is not None and archive_filesystem is None:
        return None
    key = next((key for key in reversed(profiles) if key[0] == identity and key[-1] == archive_filesystem
                and "_execution_cache_selected_arm" in profiles[key]), None)
    if key is None:
        return None
    started = time.monotonic()
    saved = profiles[key]
    selected = saved["selected"]
    geometry = saved["_execution_cache_geometry"]
    archive_context = None
    if archive_directory is not None:
        # Older HASH profiles without a quota-bound writer still use the
        # normal catalog and its original exact-geometry admission.
        if not geometry["bitmap"] and (not geometry.get("hash_archive_recipe")
                                       or capabilities.get("graph_state_archive_rank_budget_v1") is not True):
            return None
        archive_context = _archive_cache_context(saved, archive_directory, capabilities)
    arm = deepcopy(saved["_execution_cache_selected_arm"])
    live = load_inventory()
    pressure = execution_pressure(live)
    change = cache_pressure_policy(saved.get("_execution_cache_pressure"), pressure, "balanced")
    # A miss here resumes normal selection. Do not retry the refused cache
    # entry after catalog construction, or erase its native refusal reason.
    check = decision["selected_only"] = {"selected": selected}
    if archive_directory is not None and archive_context is None:
        check.update(status="MISS", reason="ARCHIVE_DISK_RESERVE_REFUSED")
    elif (key[1] != _execution_hardware(live)
            or saved.get("_execution_cache_arm") != _execution_arm_identity(arm)):
        check.update(status="MISS", reason="SELECTED_RECIPE_OR_HARDWARE_CHANGED")
    elif change == "REFUSE":
        check.update(status="MISS", reason="MEMORY_PRESSURE_CHANGED")
    else:
        plan = _readmit_cached_execution(graph, native, lambda: prepare(arm), live, deadline, geometry, check,
                                         archive_context=archive_context, selected_only=True)
        if plan is not None and (plan.get("graph_digest") != graph.digest()
                                 or plan.get("devices") != [rank.get("device") for rank in live]):
            check.update(status="MISS", reason="NATIVE_GRAPH_IDENTITY_UNVERIFIED")
        elif plan is not None and (check.get("reason") == "EXACT_NATIVE_GEOMETRY_READMITTED"
                                   or archive_context and plan.get("hash_archive_readmission")):
            evidence, replay, archive_budget = replay_local_selection(saved, plan, live, change, excluded={})
            if geometry["bitmap"] or replay:
                require_native_selection(evidence, {selected: True})
                check["seconds"] = time.monotonic() - started
                decision.update(status="HIT", reason=check["reason"], catalog_rebuilt=False)
                return key, pressure, evidence, replay, archive_budget, arm
            check.update(status="MISS", reason="HASH_RECIPE_UNVERIFIED")
        elif plan is not None:
            check.update(status="MISS", reason="SELECTED_GEOMETRY_CHANGED")
    profiles.pop(key, None)
    check["seconds"] = time.monotonic() - started
    decision["catalog_rebuilt"] = True
    return None


def _readmit_cached_execution(graph, native, prepare, inventory, deadline, geometry, decision, *,
                               archive_context=None, selected_only=False):
    """Fresh native admission, retaining exact plans or explicit HASH recipes."""
    from .distributed_launch import (_execution_geometry_matches, _execution_graph_plan,
                                    hash_recipe_readmission, readmit_hash_archive)
    from .execution_selection import _rank_geometry, _same_dense_launch_shape
    from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget
    from .segmented_profile import batch_profile_geometry

    if (not isinstance(geometry, dict) or not inventory
            or any(type(row.get("free_bytes")) is not int or row["free_bytes"] <= 0
                   or type(row.get("additional_reserve_bytes")) is not int
                   or row["additional_reserve_bytes"] < 0 for row in inventory)
            or len({row["additional_reserve_bytes"] for row in inventory}) != 1):
        decision.update(status="MISS", reason="LIVE_INVENTORY_UNVERIFIED")
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="execution-reuse-") as temporary:
            directory = Path(temporary)
            definition = directory / "graph.json"
            definition.write_text(graph.to_json(), encoding="utf-8")
            with profile_budget(deadline):
                prepared = prepare()
                plan = _execution_graph_plan(
                    native, prepared, definition, directory, inventory,
                    geometry["shards"], geometry["batch"], raise_refusal=True,
                )
        if plan is None or not _execution_geometry_matches(
                plan, (geometry["shards"], geometry["batch"]), len(inventory)):
            decision.update(status="MISS", reason="NATIVE_GEOMETRY_REFUSED")
            return None
        if geometry["bitmap"]:
            plan = dict(plan, owner_cuts=None)
        same_admission = batch_profile_geometry(plan) == geometry["admission"]
        ranks = _rank_geometry(plan) if same_admission else None
        exact = same_admission and ranks == geometry["rank_geometry"]
        # A shortcut around catalog admission must bind the writer's current
        # per-rank limit even when the GPU geometry did not change.
        if "hash_archive_recipe" in geometry and (selected_only or not exact):
            context = dict(archive_context or {}, environment=prepared)
            proof = readmit_hash_archive(geometry, plan, context)
            if proof is None:
                decision.update(status="MISS", reason="ARCHIVE_PER_RANK_RECIPE_OR_QUOTA_REFUSED")
                return None
            plan = dict(plan, hash_archive_readmission=proof)
        if exact:
            decision.update(status="HIT", reason="EXACT_NATIVE_GEOMETRY_READMITTED")
            return plan
        if (same_admission and geometry["bitmap"] and archive_context is None
                and _same_dense_launch_shape(geometry.get("dense_xor_pilot_geometry"), ranks)):
            decision.update(status="HIT", reason="DENSE_XOR_SHAPE_READMITTED",
                            live_legacy_capacity_by_rank=[row["capacity"] for row in ranks])
            return plan
        if not geometry["bitmap"] and hash_recipe_readmission(geometry, plan):
            decision.update(status="HIT", reason="HASH_RECIPE_LIVE_GEOMETRY_READMITTED")
            return plan
        decision.update(status="MISS", reason="NATIVE_RECIPE_OR_GEOMETRY_CHANGED")
        return None
    except NativeGraphAdmissionError as error:
        decision.update(status="MISS", reason="NATIVE_ADMISSION_REFUSED", native_code=error.native_code)
    except (ProfileBudgetExpired, subprocess.TimeoutExpired):
        decision.update(status="MISS", reason="NATIVE_READMISSION_DEADLINE")
    except (KeyError, TypeError, ValueError):
        decision.update(status="MISS", reason="CACHED_GEOMETRY_UNVERIFIED")
    return None


def _archive_filesystem_identity(directory):
    # Destination names do not change the original-state output contract.
    # stat's device identifies the local filesystem; missing identity must not
    # make two unknown destinations look like the same reusable storage.
    try:
        device = directory.stat().st_dev
    except (OSError, ValueError):
        return None
    return ("stat-device-v1", os.name, device) if type(device) is int and device > 0 else None


def _completed_archive_disk_bytes(graph, output, report):
    from .traversal_receipt import completed_archive_rank_bytes

    required = completed_archive_rank_bytes(graph, output, report)
    return sum(required) if required else None


@dataclass(frozen=True)
class TraversalResult:
    output: Path
    graph: GraphDefinition
    report: dict
    layers: dict[int, list[list[int]]]
    layer_samples: dict[int, list[list[int]]]
    # Time until this local result is usable, measured outside the native
    # receipt. Final JSON publication is included, optional Atlas upload is not.
    api_seconds: float | None = None

    @property
    def layer_sizes(self):
        return self.report["layer_sizes"]

    @property
    def execution_backend(self):
        """The actual execution recorded in the traversal receipt."""
        return self.report.get("backend")

    @property
    def bfs_completed(self):
        return self.report["status"] == "COMPLETE"

    @property
    def completed_depth(self):
        return len(self.layer_sizes) - 1

    def num_vertices(self):
        return sum(self.layer_sizes)

    @property
    def state_archive(self):
        return self.report.get("state_archive")

    @property
    def archived_through_depth(self):
        """Last depth fully written to the state archive, if any."""
        archive = self.state_archive
        return None if archive is None else archive.get("completed_through_depth")

    @property
    def atlas_publication(self):
        receipt = self.output / "atlas-publication.json"
        return json.loads(receipt.read_bytes()) if receipt.is_file() else None

    def iter_states(self, depth):
        """Yield the archived states at one committed depth as tuples of integers."""
        from .traversal_receipt import iter_archived_states

        return iter_archived_states(self.output, self.state_archive, depth)

    def get_layer(self, depth):
        return self.layers[depth]

    def last_layer(self):
        return self.get_layer(self.completed_depth)


def _traversal_result(graph, output, report, policy):
    snapshot = json.loads((output / "states.json").read_text(encoding="utf-8"))
    sizes = report["layer_sizes"]
    layers, samples = {}, {}
    for depth, key in ((len(sizes) - 1, "current"), (len(sizes) - 2, "previous_small")):
        rows = snapshot.get(key, [])
        if depth >= 0 and rows:
            samples[depth] = rows
            if len(rows) == sizes[depth]:
                layers[depth] = rows
    _record_graph(output, graph)
    _record_execution_scope(policy, report)
    report["session_policy"] = policy
    temporary = output / "report.json.session-tmp"
    # Nested plan certificates can contain hundreds of thousands of scalar
    # entries. Keep every field without expanding each scalar onto a new line.
    temporary.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(output / "report.json")
    return TraversalResult(output, graph, report, layers, samples)


def _analytic_plan(session, graph, check, selection_deadline, deadline, archive,
                   *, attempts=None, scope="physical"):
    """Exact structural portfolio with observed costs and safe winner replay.

    A prior certificate changes probe order for the same semantic request;
    it does not bypass compilation, resource checks or fallback.
    """
    from .process_control import ProfileBudgetExpired
    from .workload_geometry import (CyclicTranslationLayers, IndependentPermutationLayers,
                                    MatrixBlockProductLayers, MatrixTranslationProductLayers,
                                    StarTranspositionLayers, TranspositionPathLayers, XorRelationLayers)
    from .structural_storage import ProofUnavailable, timed_check
    from .structural_selection import ColdStructuralPortfolio

    lease = getattr(check, "structural_lease", None)
    preset = getattr(check, "structural_preset", None)
    evidence = getattr(check, "swap_evidence", None)
    if attempts is None:
        attempts = getattr(check, "structural_attempts", None)
    scope = getattr(check, "structural_scope", scope)
    check = timed_check(check, deadline, selection_deadline=selection_deadline)
    phase_memo = {}

    def xor_result(orbit):
        if orbit is None:
            return None, None
        if orbit.has_analytic_distance:
            return orbit, "analytic_xor"
        return XorRelationLayers.compile(orbit, check), None

    def deferred(module, target, name=None, *, method="compile", kwargs=None):
        # Build the registry without importing unused optional candidates.
        def run():
            from importlib import import_module
            obj = getattr(import_module(module, __package__), target)
            compiler = getattr(obj, method) if method else obj
            return compiler(graph, **(kwargs or {})), name
        return run

    def matrix_xor():
        from .permutation_coordinates import XorOrbit
        return xor_result(XorOrbit.compile_binary_matrix(graph, check=check))

    def central():
        from .central_traversal import compile_central_traversal
        return compile_central_traversal(graph, check, selection_deadline, deadline), None

    def radix():
        from .radix_layers import session_radix_layers
        return session_radix_layers(graph,check,session,traversal=True,
                                    deferred_clock=phase_memo.setdefault("radix_clock",[])),None

    def radix_hidden_clock():
        from .radix_layers import session_radix_layers
        # A previous winner may replay this phase directly. This
        # re-acquires a full certificate rather than assuming a memo.
        if "radix_clock" not in phase_memo:
            return session_radix_layers(graph,check,session,traversal=True),None
        if not phase_memo["radix_clock"]:return None,None
        return session_radix_layers(graph,check,session,traversal=True,
                                    resume_clock=phase_memo["radix_clock"]),None

    def phases():
        return CyclicTranslationLayers.compile(graph, check=check, _phase_memo=phase_memo), None

    def swap_bounds():
        from .workload_geometry import record_swap_bounds
        record_swap_bounds(graph.start, graph._data["action"]["generators"], evidence, check)
        return None, None

    def root_row():
        from .row_multiset_quotient import RowMultisetLayers
        return RowMultisetLayers.compile(graph, check), None

    def root_matrix():
        from .root_bipartite_canonical import MatrixConjugateLayers
        try:
            return MatrixConjugateLayers.compile(graph, check, sample_limit=_ANALYTIC_SAMPLE_LIMIT), None
        except MemoryError as exc:
            raise ProofUnavailable("MATRIX_CONJUGATE_STORAGE") from exc

    def explicit_coordinate():
        from .explicit_matrix_normalizer import ExplicitCoordinateLayers
        try:
            return ExplicitCoordinateLayers.compile(
                graph,check,archive=archive,sample_limit=_ANALYTIC_SAMPLE_LIMIT),None
        except MemoryError as exc:
            raise ProofUnavailable("MATRIX_NORMALIZER_STORAGE") from exc

    def coupled_matrix():
        # Both the block compiler's pre-enumeration branch and independent
        # portfolio stage can ask. One proof acquisition per actual request.
        if "coupled_matrix" not in phase_memo:
            from .matrix_coupled_layers import compile_coupled_matrix_layers
            from .profile_route_replay import ProfileRouteHistory,available_memory
            route_key=(graph.digest(),archive,preset,lease,scope)
            history=getattr(session,"_coupled_subroute_history",None) if session is not None else None
            routes,available=history.replay(route_key) if history is not None else (None,None)
            if available is None:available=available_memory()
            if history is not None and history.key==route_key and evidence is not None:
                # Cardinality is a previously verified graph invariant;
                # the exact same graph digest binds it independently of
                # the new live allocator or timing decision.
                from .execution_selection import _merge_graph_bounds
                evidence.update(_merge_graph_bounds(evidence,dict(
                    certified_reachable_states=history.count,
                    certified_diameter_bound=history.diameter_bound)))
            result=compile_coupled_matrix_layers(graph,check,evidence=evidence,preferred_routes=routes)
            phase_memo["coupled_matrix"]=result
            if result is not None and session is not None:
                observed=ProfileRouteHistory.observe(route_key,available,result)
                # A successful warm replay has no discarded race; retain
                # the earlier measured comparison rather than erase it.
                invalidated=any(row is not None and row.get("decision") in (
                    "WARM_QUOTIENT_MEMORY_REFUSAL","WARM_PROFILE_MEMORY_REFUSAL",
                    "PROFILE_RETRY_AFTER_QUOTIENT_MEMORY") for row in result.group_profile_quotient
                    if row is not None and not isinstance(row.get("decision"),dict))
                if observed is not None and (observed.avoided_seconds>0 or history is None
                        or history.key!=route_key or invalidated):
                    session._coupled_subroute_history=observed
        return phase_memo["coupled_matrix"], None

    def fitting_product(witnessed=None):
        if "fitting_coupled_product" in phase_memo:
            return phase_memo["fitting_coupled_product"],None
        from .fitting_coupled_product import compile_fitting_coupled_product
        result=compile_fitting_coupled_product(graph,check,evidence=evidence,
                                                early_witnesses=witnessed)
        # The early probe requires an actual private-label gain. If the
        # physical proof subsequently fails, the unrestricted later offer
        # remains admissible. A successful proof is never acquired twice.
        if result is not None or witnessed is None:
            phase_memo["fitting_coupled_product"]=result
        return result,None

    def modular_normal_layers():
        if "modular_normal_layers" not in phase_memo:
            from .modular_affine_normal_layers import compile_modular_normal_layers
            phase_memo["modular_normal_layers"]=compile_modular_normal_layers(graph,check,require_coupled=True)
        return phase_memo["modular_normal_layers"],None

    def binary_permutation_hull():
        from .permutation_binary_hull import compile_permutation_binary_hull,BinaryPermutationHullLayers
        chart=compile_permutation_binary_hull(graph,check=check)
        if chart is None:return None,None
        # The compact matrix enters the same exact structural portfolio;
        # it cannot recurse to this permutation-only proposal.
        result=_analytic_plan(None,chart.graph,check,selection_deadline,deadline,archive,
                              scope="binary-permutation-hull")
        if result is None:return None,None
        plan,name=result
        return BinaryPermutationHullLayers(chart,plan,name),None

    def candidates():
        # Third item: independent candidate can move before a prefix. Stages
        # sharing phase memo, persistent radix state or swap bounds are not
        # moved by the cold comparison. This is a dependency contract, not a
        # performance ranking or a graph-family rule.
        if graph.action_kind == "permutation":
            yield "permutation_xor", lambda: xor_result(graph.xor_orbit(check=check)), False
            yield "transposition_paths", lambda: (TranspositionPathLayers.compile(graph, check=check),
                                                   "analytic_transposition_paths"), True
            yield "star_transpositions", lambda: (StarTranspositionLayers.compile(graph, check=check), None), True
            yield "independent_permutation", lambda: (IndependentPermutationLayers.compile(
                graph, check=check, traversal=True), None), True
            if evidence is not None:
                yield "swap_bounds", swap_bounds, False
        yield "cyclic_translation", phases, graph.action_kind == "permutation"
        if graph.action_kind == "matrix":
            yield "matrix_binary_xor", matrix_xor, True
            yield "matrix_translation_product", lambda: (MatrixTranslationProductLayers.compile(
                graph, check=check, _phase_memo=phase_memo), None), False
            yield "cyclic_module_translation", deferred(".cyclic_module_translation",
                "CyclicModuleTranslationLayers", kwargs=dict(check=check,_phase_memo=phase_memo)), False
            yield "additive_translation_product", deferred(".additive_translation_product",
                "AdditiveTranslationProductLayers", kwargs=dict(check=check,_phase_memo=phase_memo,paths=False)), False
            yield "matrix_row_coordinates", deferred(".workload_geometry", "MatrixRowCoordinates",
                kwargs=dict(check=check, evidence=evidence)), False
            yield "tree_frame", deferred(".tree_frame", "TreeFrame",
                kwargs=dict(check=check, evidence=evidence)), False
        if not archive:
            yield "central_traversal", central, True
        if graph.action_kind == "matrix":
            yield "matrix_radix", radix, False
            yield "matrix_block_product", lambda: (MatrixBlockProductLayers.compile(
                graph, check=check, traversal=True,coupled_probe=lambda:modular_normal_layers()[0] or coupled_matrix()[0],
                fitting_probe=lambda witnessed:fitting_product(witnessed)[0]), None), False
            yield "coupled_matrix", coupled_matrix, False
            yield "fitting_coupled_product", fitting_product, False
            yield "modular_normal_layers", modular_normal_layers, False
            yield "matrix_radix_hidden_clock", radix_hidden_clock, False
        yield "affine_phase_product", deferred(".affine_product", "compile_affine_phase_product",
            method=None, kwargs=dict(check=check, traversal=True)), True
        if graph.action_kind == "permutation":
            yield "coupled_permutation", deferred(".coupled_layers", "compile_coupled_layers",
                "analytic_coupled_permutation", method=None, kwargs=dict(check=check)), True
            yield "binary_permutation_hull", binary_permutation_hull, True
        yield "root_row_multiset", root_row, True
        if graph.action_kind == "matrix":
            if not archive:
                yield "root_matrix_conjugation", root_matrix, True
            yield "explicit_matrix_normalizer", explicit_coordinate, True
        elif graph.action_kind == "permutation":
            yield "explicit_permutation_normalizer", explicit_coordinate, True

    key = (graph.digest(), archive) if session is not None else None
    prior = getattr(session, "_analytic_winner", None)
    preferred = prior[1] if prior is not None and prior[0] == key else None
    portfolio = list(candidates())
    order = tuple(stage for stage, _, _ in portfolio)
    eligible = frozenset(stage for stage, _, independent in portfolio if independent)
    chosen, available, estimates, model = None, None, {}, None
    if (session is not None and preferred is None and scope == "physical"
            and getattr(check, "continuation", None) is None):
        started_context = time.perf_counter()
        model = getattr(session, "_cold_structural_portfolio", None)
        if model is None:
            model = session._cold_structural_portfolio = ColdStructuralPortfolio()
        try:
            check()
            chosen, available, estimates = model.prepare(
                graph, archive, lease, preset, order, eligible, check)
        except ProfileBudgetExpired:
            if attempts is not None:
                attempts.append({"scope": scope, "stage": "cold_order_decision",
                                 "outcome": "DEADLINE",
                                 "seconds": time.perf_counter() - started_context})
            return None
        if attempts is not None:
            attempts.append({"scope": scope, "stage": "cold_order_decision",
                             "outcome": "ORDER_CHANGED" if chosen else "INHERITED_ORDER",
                             "chosen": chosen, "estimates": estimates,
                             "available_host_bytes": available,
                             "replay_prior_winner": False,
                             "seconds": time.perf_counter() - started_context})
    hoisted = preferred or chosen
    if hoisted is not None:
        # Stable reorder, no candidate is deleted. Only replay a compiler,
        # never trust an old proof or an old resource/latency estimate.
        portfolio.sort(key=lambda row: row[0] != hoisted)
    trace = []
    try:
        check()
    except (ProfileBudgetExpired, ProofUnavailable):
        return None
    try:
        for stage, compile_candidate, _ in portfolio:
            started = time.perf_counter()
            item = {"scope": scope, "stage": stage, "replay_prior_winner": stage == preferred}
            try:
                check()
                plan, name = compile_candidate()
                check()
                if stage == "swap_bounds":
                    # The side effect is evidence for later native admission,
                    # never a layer certificate.
                    item["outcome"] = "EVIDENCE_ONLY"
                    continue
                if plan is None:
                    if stage=="matrix_radix" and phase_memo.get("radix_clock"):
                        item.update(outcome="DEFERRED",reason="ACTIVE_DEPENDENCY_BLOCKS_CLOCK_CONTINUATION")
                    else:
                        item["outcome"] = "NO_CERTIFICATE"
                    continue
                if archive and plan.domain * graph.state_elements * 8 >= 1 << 64:
                    item["outcome"] = "ARCHIVE_OFFSET_LIMIT"
                    continue
                backend = name or getattr(plan, "backend", "analytic_xor")
                item.update(outcome="CERTIFIED", backend=backend, domain=plan.domain)
                if session is not None:
                    session._analytic_winner = key, stage
                return plan, backend
            except ProfileBudgetExpired:
                item["outcome"] = "DEADLINE"
                return None
            except ProofUnavailable:
                item["outcome"] = "DEFERRED"
                # One optional proof may be unaffordable while an independent
                # certificate is cheap. The shared deadline still governs all.
                continue
            finally:
                item["seconds"] = time.perf_counter() - started
                if attempts is not None:
                    attempts.append(item)
                trace.append(item)
        if session is not None and preferred is not None:
            session._analytic_winner = None
        return None
    finally:
        if model is not None and trace:
            model.observe(order, eligible, chosen, available, trace)


_ANALYTIC_SAMPLE_LIMIT = 1000


def _analytic_traversal(graph, orbit, output, preset, started, deadline, *, save_all_states,
                        backend="analytic_xor", finish_projection=None, structural_attempts=None):
    from hashlib import sha256

    disk_budget = None
    if save_all_states:
        from .host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve, parse_archive_disk_budget

        if STATE_ARCHIVE_DISK_ENV in os.environ:
            disk_budget = parse_archive_disk_budget(os.environ[STATE_ARCHIVE_DISK_ENV])
            if disk_budget is None:
                raise ValueError(f"STATE_ARCHIVE_DISK_BUDGET: expected positive {STATE_ARCHIVE_DISK_ENV}")
            if disk_budget < archive_finalization_reserve(graph.state_elements):
                raise OSError("STATE_ARCHIVE_DISK_BUDGET: limit is below the finalization reserve")
    sizes = orbit.layer_sizes()
    counted = time.perf_counter()
    complete = deadline is None or counted < deadline
    if not complete:
        sizes = (1,)
    output.mkdir(parents=True, exist_ok=False)
    archive = None
    disk_limited = False
    sampling_timed_out = False
    sample_limit = _ANALYTIC_SAMPLE_LIMIT
    states = {"schema": 2, "state_encoding": "signed_int64_vectors",
              "current_sample_limit": sample_limit, "current": [], "previous_small": []}
    if save_all_states:
        from .traversal_receipt import write_analytic_state_archive

        archive, states["current"], states["previous_small"], disk_limited = write_analytic_state_archive(
            output, graph, orbit, sizes, deadline, count_complete=complete, sample_limit=sample_limit,
            disk_budget=disk_budget,
        )
        archived_depth = archive["completed_through_depth"]
        if archived_depth is None:
            # The traversal knows the root, even if the archive could not store it.
            sizes = sizes[:1]
            states["current"] = [list(graph.start)]
        else:
            sizes = sizes[:archived_depth + 1]
        complete = archive["archive_status"] == "COMPLETE"
    else:
        from itertools import islice

        for depth, key in ((len(sizes) - 1, "current"), (len(sizes) - 2, "previous_small")):
            if depth >= 0 and (key == "current" or sizes[depth] < sample_limit):
                if depth == 0:
                    states[key] = [list(graph.start)]
                    continue
                if deadline is not None and time.perf_counter() >= deadline:
                    sampling_timed_out = True
                    continue
                for row in islice(orbit.iter_layer_states(depth), sample_limit):
                    if deadline is not None and time.perf_counter() >= deadline:
                        sampling_timed_out = True
                        break
                    states[key].append(list(row))
        # Counts were proved before the deadline. Only the optional state samples
        # may be incomplete. Never present a partial penultimate layer as exact.
        if len(sizes) > 1 and len(states["previous_small"]) != sizes[-2]:
            states["previous_small"].clear()
    raw = json.dumps(states).encode("utf-8")
    (output / "states.json").write_bytes(raw)
    elapsed = time.perf_counter() - started
    report = {
        "schema": 2, "backend": backend, "graph_digest": graph.digest(),
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "reason": ("GRAPH_EXHAUSTED" if complete else
                   "STATE_ARCHIVE_DISK_BUDGET" if disk_limited else "TIME_LIMIT"),
        "layer_sizes": list(sizes), "devices": [], "bfs_seconds": 0.0, "wall_seconds": elapsed,
        "analytic_count_seconds": counted - started,
        "states_sha256": sha256(raw).hexdigest(),
    }
    if sampling_timed_out:
        report["terminal_sample_stop"] = "TIME_LIMIT"
    if backend == "analytic_modular_affine_normal_layers":
        report["modular_normal_layers"]=dict(orbit.facts,certified_reachable_states=orbit.domain)
    if backend == "analytic_binary_permutation_hull":
        report["binary_permutation_hull"]=dict(
            rank=orbit.chart.bits,original_elements=orbit.chart.original_width,
            native_elements=orbit.chart.graph.state_elements,
            translation_rank=orbit.chart.translation_rank,compact_backend=orbit.compact_backend,
            source_graph_sha256=orbit.chart.source_digest,native_graph_sha256=orbit.chart.graph.digest(),
            reachable_lower_bound=orbit.chart.lower_bound,hull_states=orbit.chart.hull_size)
    if backend == "analytic_affine_action_product":
        report["affine_action_product"]={
            "proof":"rooted-displacement-module-interaction-direct-sum-v1",
            "factor_hull_orders":list(orbit.hull_orders),
            "factor_reachable_orders":[chart.count for chart in orbit.charts],
            "factor_coordinate_widths":[len(f.seed) for f in orbit.components],
            "label_factors":[None if move is None else move[0] for move in orbit.moves_by_label],
            "rank_oracle_calls":orbit.proof_work[0],"rank_oracle_cache_hits":orbit.proof_work[1],
            "certified_reachable_states":orbit.domain,
        }
        column_reduction=getattr(orbit,"column_reduction",None)
        if column_reduction is not None:
            report["affine_action_product"]["column_reduction"]=column_reduction
    if backend == "analytic_additive_translation_product":
        report["additive_translation_product"]={
            "proof":"forced-minimal-dependency-merge-v1",
            "factor_orders":[chart.count for chart in orbit.charts],
            "factor_coordinate_widths":[len(f.seed) for f in orbit.components],
            "label_factors":[None if move is None else move[0] for move in orbit.moves_by_label],
            "rank_oracle_calls":orbit.proof_work[0],"rank_oracle_cache_hits":orbit.proof_work[1],
            "certified_reachable_states":orbit.domain,
        }
    if backend == "analytic_cyclic_module_translation":
        report["cyclic_module_translation"] = {
            "proof":"direct-sum-image-cardinality-v1",
            "factor_orders":list(orbit.orders),
            "physical_support_blocks":[{"coordinates":len(row[0]),"factors":len(row[1])}
                                       for row in orbit.reduction_blocks],
            "certified_reachable_states":orbit.domain,
            "label_factors":[None if move is None else move[0] for move in orbit.moves_by_label],
        }
    if backend == "analytic_xor":
        report.update(xor_rank_domain=orbit.domain, xor_maximum_generator_weight=orbit.maximum_weight)
    else:
        report["rank_domain"] = orbit.domain
        if backend == "analytic_root_row_multiset":
            report.update(row_multiset_representatives=sum(map(len, orbit.layers)),
                          row_multiset_blocks=[len(block) for block in orbit.blocks],
                          row_multiset_operator_applications=orbit.operator_applications,
                          row_multiset_operator_direct_equivalent=orbit.operator_direct_equivalent,
                          row_multiset_operator_grouping_seconds=orbit.operator_grouping_seconds,
                          row_multiset_operator_map_count=orbit.operator_map_count,
                          row_multiset_operator_decisions=dict(orbit.operator_decisions),
                          row_multiset_block_coset_receipt=orbit.coset_receipt,
                          row_multiset_block_coset_active_from=orbit.coset_active_from,
                          row_multiset_block_coset_lift_receipt=(dict(orbit.block_cosets.lift_receipt)
                               if orbit.block_cosets is not None else {}))
        if backend == "analytic_root_matrix_conjugation":
            report.update(matrix_conjugation_representatives=sum(map(len, orbit.layers)),
                          matrix_conjugation_blocks=[len(block) for block in orbit.blocks],
                          matrix_conjugation_group_order=orbit.group_order,
                          matrix_conjugation_operator_applications=orbit.operator_applications,
                          matrix_conjugation_witness_stats=dict(orbit.witness_stats),
                          matrix_conjugation_witness_overhead_seconds=orbit.witness_overhead,
                          matrix_conjugation_witness_estimated_saved_seconds=orbit.witness_estimated_saved)
        if backend in ("analytic_explicit_matrix_normalizer","analytic_explicit_permutation_normalizer"):
            prefix="explicit_matrix" if orbit.decode is None else "explicit_permutation"
            report.update({prefix+"_"+name:value for name,value in dict(
                representatives=sum(map(len,orbit.layers)), group_order=len(orbit.group),
                full_group=orbit.full_group, search_tested=orbit.search_tested,
                operator_applications=orbit.applications, lift_memo=orbit.lift_memo,
                lift_receipt=dict(orbit.lift_receipt)).items()})
        if backend == "analytic_coupled_permutation" and hasattr(orbit,"central_labels"):
            report.update(coupled_permutation_central_labels=orbit.central_labels,
                          coupled_permutation_core_states=orbit.core_states,
                          coupled_permutation_exponent_transitions=orbit.exponent_transitions,
                          coupled_permutation_core_label_applications=orbit.label_applications,
                          coupled_permutation_commutation_components=orbit.component_count,
                          coupled_permutation_component_states=orbit.component_states,
                          coupled_permutation_component_applications=orbit.component_applications,
                          coupled_permutation_separator_peak_factors=orbit.separator_peak_factors,
                          coupled_permutation_separator_peak_domain=orbit.separator_peak_domain,
                          coupled_permutation_separator_profile_entries=orbit.separator_profile_entries)
            if getattr(orbit,"cross_orbit",None) is not None:
                report["coupled_permutation_cross_orbit"]=dict(orbit.cross_orbit)
        if backend in ("analytic_coupled_matrix","analytic_fitting_coupled_product"):
            if backend == "analytic_fitting_coupled_product":
                report["fitting_coupled_product"]=dict(
                    proof="invariant-module-bias-and-fitting-direct-sum-v1",
                    hull_orders=list(orbit.hull_orders),splits=list(orbit.splits),
                    certified_reachable_states=orbit.domain)
                column_reduction=getattr(orbit,"column_reduction",None)
                if column_reduction is not None:
                    report["fitting_coupled_product"]["column_reduction"]=column_reduction
            report.update(coupled_matrix_profiles=orbit.profile_count,
                          coupled_matrix_distance_upper_bound=orbit.profile_distance_upper_bound,
                          coupled_matrix_factor_states=list(orbit.factor_state_counts),
                          coupled_matrix_group_states=list(orbit.group_state_counts),
                          coupled_matrix_group_profiles=list(orbit.group_profile_counts),
                          coupled_matrix_group_normal_form=list(getattr(orbit,"group_normal_form_evidence",())),
                          coupled_matrix_group_profile_types=list(getattr(orbit,"group_profile_types",())),
                          coupled_matrix_group_profile_quotient=list(getattr(orbit,"group_profile_quotient",())),
                          coupled_matrix_profile_storage_receipt=getattr(orbit,"profile_storage_receipt",None),
                          coupled_matrix_group_profile_local_advances=list(getattr(orbit,"group_profile_local_advances",())),
                          coupled_matrix_group_profile_unshared_advances=list(getattr(orbit,"group_profile_unshared_advances",())),
                          coupled_matrix_group_profile_column_values=list(getattr(orbit,"group_profile_column_values",())),
                          coupled_matrix_group_profile_suffix_removed=list(getattr(orbit,"group_profile_suffix_removed",())),
                          coupled_matrix_group_enumerated_states=list(orbit.group_enumerated_state_counts),
                          coupled_matrix_group_label_applications=list(orbit.group_label_applications),
                          coupled_matrix_group_exponent_transitions=list(orbit.group_exponent_transitions),
                          coupled_matrix_group_core_states=list(orbit.group_core_states),
                          coupled_matrix_group_central_labels=list(orbit.group_central_labels),
                          coupled_matrix_group_commutation_components=list(orbit.group_commutation_components),
                          coupled_matrix_group_component_states=list(orbit.group_component_states),
                          coupled_matrix_group_component_applications=list(orbit.group_component_applications),
                          coupled_matrix_group_separator_peak_factors=list(orbit.group_separator_peak_factors),
                          coupled_matrix_group_separator_peak_domain=list(orbit.group_separator_peak_domain),
                          coupled_matrix_group_separator_profile_entries=list(orbit.group_separator_profile_entries))
            if any(x is not None for x in getattr(orbit,"group_cross_orbit",())):
                report["coupled_matrix_group_cross_orbit"]=list(orbit.group_cross_orbit)
        if backend == "analytic_central_binary":
            report.update(quotient_dimension=orbit.plan.quotient_dimension,
                          center_dimension=orbit.plan.center_dimension,
                          noncommuting_pairs=sum(m.bit_count() for m in orbit.plan.conflicts) // 2)
    if archive is not None:
        from .traversal_receipt import write_state_archive

        report["world"] = 1
        if disk_budget is not None:
            report["state_archive_disk_budget_bytes"] = disk_budget
        if archive["completed_through_depth"] is None:
            report["state_archive_failed_depth"] = 0
        write_state_archive(output, report, [archive])
    policy = {
        "preset": preset, "memory_backend": backend, "placement": "cpu",
        "selection_reason": {
            "analytic_xor": "CERTIFIED_XOR_DISTANCE",
            "analytic_xor_relations": "CERTIFIED_XOR_WEIGHT_QUOTIENT",
            "analytic_transposition_paths": "CERTIFIED_TRANSPOSITION_PATHS",
            "analytic_star_transpositions": "CERTIFIED_STAR_TRANSPOSITIONS",
            "analytic_independent_permutation": "CERTIFIED_INDEPENDENT_PERMUTATION_FACTORS",
            "analytic_coupled_permutation": "CERTIFIED_SHARED_GENERATOR_DISTANCES",
            "analytic_coupled_matrix": "CERTIFIED_DETERMINISTIC_SHARED_FACTOR_DISTANCES",
            "analytic_fitting_coupled_product": "CERTIFIED_INVARIANT_SHARED_FACTOR_DISTANCES",
            "analytic_modular_affine_normal_layers": "CERTIFIED_RELATIVE_MACRO_DISTANCE_HISTOGRAM",
            "analytic_prime_translation": "CERTIFIED_PRIME_TRANSLATION_FACTORS",
            "analytic_cyclic_translation": "CERTIFIED_CYCLIC_TRANSLATION_FACTORS",
            "analytic_matrix_translation": "CERTIFIED_MODULAR_MATRIX_TRANSLATIONS",
            "analytic_matrix_translation_product": "CERTIFIED_MODULAR_TRANSLATION_PRODUCT",
            "analytic_cyclic_module_translation": "CERTIFIED_CYCLIC_SUBMODULE_DIRECT_SUM",
            "analytic_additive_translation_product": "CERTIFIED_FINEST_ADDITIVE_DIRECT_SUM",
            "analytic_affine_action_product": "CERTIFIED_AFFINE_ACTION_DIRECT_SUM",
            "analytic_binary_permutation_hull": "CERTIFIED_PACKED_BINARY_PERMUTATION_HULL",
            "analytic_matrix_block_product": "CERTIFIED_INDEPENDENT_MATRIX_BLOCKS",
            "analytic_root_row_multiset": "CERTIFIED_ROOT_ROW_NORMALIZER",
            "analytic_root_matrix_conjugation": "CERTIFIED_ROOT_COMPATIBLE_MATRIX_CONJUGATION",
            "analytic_explicit_matrix_normalizer": "CERTIFIED_ROOT_COMPATIBLE_EXPLICIT_GROUP",
            "analytic_explicit_permutation_normalizer": "CERTIFIED_ROOT_COMPATIBLE_EXPLICIT_GROUP",
            "analytic_matrix_tree_frame": "CERTIFIED_TREE_INCIDENCE_FRAME",
            "analytic_matrix_row_coordinates": "CERTIFIED_DIAGONAL_ROW_CONJUGACY",
            "analytic_matrix_phased_radix": "CERTIFIED_PERIODIC_RADIX_PRODUCT",
            "analytic_matrix_radix": "CERTIFIED_PERIODIC_RADIX_DECODER",
            "analytic_matrix_scaled_digits": "CERTIFIED_DISJOINT_RADIX_LAYERS",
            "analytic_affine_hamming": "CERTIFIED_SINGLE_AXIS_DISTANCES",
            "analytic_affine_phase_product": "CERTIFIED_AFFINE_PHASE_FACTORS",
            "analytic_central_binary": "CERTIFIED_BINARY_CENTRAL_EXTENSION",
        }[backend],
    }
    if structural_attempts:
        policy["structural_selection_attempts"] = structural_attempts
    if finish_projection is not None:
        return finish_projection(report, policy)
    return _traversal_result(graph, output, report, policy)


def _explicit_transport_env(env, capabilities, world, transport):
    if world < 2:
        raise ValueError("TRAVERSAL_TRANSPORT_REQUIRES_MULTIPLE_RANKS")
    feature = {
        "exact": "segmented_exact_exchange_v1",
        "compact": "segmented_packet_transport_v1",
    }[transport]
    if capabilities.get(feature) is not True:
        raise RuntimeError(f"TRAVERSAL_TRANSPORT_UNAVAILABLE: {transport}")
    env = dict(env, MGBFS_SEGMENT_EXACT_EXCHANGE="1")
    env.pop("_MGBFS_PRESET_IMPLICIT_PACKET", None)
    if transport == "exact":
        for key in _PACKET_ENV:
            env.pop(key, None)
    return env


def _traversal_exchange_env(env, capabilities, world, transport, preset, autotune, packet_address, *,
                            packet_slots=None, external=False):
    env = dict(env)
    if _COLD_HISTORY_ENV[0] in env:
        if (transport not in (None, "exact") or packet_slots is not None or _PACKET_ADDR in env
                or env.get("MGBFS_SEGMENT_EXACT_EXCHANGE", "1") != "1"):
            raise ValueError("EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL")
        return dict(env, MGBFS_SEGMENT_EXACT_EXCHANGE="1")
    if transport is not None:
        env = _explicit_transport_env(env, capabilities, world, transport)
    if packet_slots is not None:
        env.update({_PACKET_RING: str(packet_slots), _PACKET_RX: str(packet_slots)})
    implicit = (
        transport is None and preset == "maxmemory" and world > 1 and packet_address is not None
        and capabilities.get("segmented_packet_transport_v1") is True
        and all(key not in env for key in (
            _PACKET_ADDR, _PACKET_BIND, "MGBFS_SEGMENT_EXACT_EXCHANGE",
        ))
    )
    if (implicit or transport == "compact") and _PACKET_ADDR not in env:
        if packet_address is None:
            raise RuntimeError("CLUSTER_COMPACT_TRANSPORT_REQUIRES_PACKET_PORT")
        env[_PACKET_ADDR] = packet_address()
        env["MGBFS_SEGMENT_EXACT_EXCHANGE"] = "1"
        if implicit:
            env["_MGBFS_PRESET_IMPLICIT_PACKET"] = "1"
    if (external or not autotune) and world > 1 and capabilities.get("segmented_exact_exchange_v1") is True:
        env.setdefault("MGBFS_SEGMENT_EXACT_EXCHANGE", "1")
    return env


class BfsSession:
    """Reuse native ranks and their buffers across sequential calls in one context."""

    def __init__(self, *, gpus=None, devices=None, output_root=None, tune="auto",
                 executable=None, profile_registry=None, profile_registry_sha256=None):
        if gpus is not None and (type(gpus) is not int or gpus < 1):
            raise ValueError("INVALID_GPU_COUNT")
        if devices is not None:
            devices = tuple(devices)
            if (gpus is not None or not devices or len(set(devices)) != len(devices)
                    or any(type(device) is not int or device < 0 for device in devices)):
                raise ValueError("INVALID_DEVICES")
        if tune not in ("auto", "off", "full"):
            raise ValueError("INVALID_TUNING_POLICY")
        self._configured_placement = (gpus, devices)
        self._gpus = gpus
        self._devices = devices
        self._session_cluster = None
        self._observe_local_devices = None
        self._output_root = Path(output_root) if output_root is not None else artifact_path("bfs-results")
        self._tune = tune
        self._executable = executable
        self._profile_registry = profile_registry
        self._profile_registry_sha256 = profile_registry_sha256
        self._local_devices = self._prepared_devices = None
        self._packet_address = None
        self._lock = threading.RLock()
        self._scope = None
        self._pool = None
        self._path_ran = False
        self._csr_resident_active = False
        self._execution_profiles = {}
        self._warm_continuation = None
        self._analytic_winner = None
        self._cold_structural_portfolio = None
        self._radix_certificate = None
        self._resident_bfs_preset = None

    def __enter__(self):
        global _active_session
        from .cluster import current_cluster

        with _session_lock:
            if _active_session is not None:
                raise RuntimeError("BFS_SESSION_ALREADY_OPEN")
            pool = generic_session._active
            scope = nullcontext(pool)
            if pool is None and current_cluster() is None:
                scope = generic_session.persistent_graph_workers()
            self._pool = scope.__enter__()
            self._scope = scope
            self._session_thread = threading.current_thread()
            self._session_cluster = current_cluster()
            _active_session = self
        return self

    def __exit__(self, *exc):
        global _active_session
        with self._lock, _session_lock:
            scope, self._scope = self._scope, None
            self._pool = None
            self._local_devices = self._prepared_devices = None
            self._gpus, self._devices = self._configured_placement
            self._packet_address = None
            self._csr_resident_active = False
            self._execution_profiles.clear()
            self._warm_continuation = None
            self._analytic_winner = None
            self._cold_structural_portfolio = None
            self._radix_certificate = None
            self._resident_bfs_preset = None
            try:
                return scope.__exit__(*exc)
            finally:
                _active_session = None
                self._session_thread = self._session_cluster = None

    def _release_path_memory(self):
        if self._path_ran:
            import torch

            torch.cuda.empty_cache()
            self._path_ran = False

    def _release_csr_memory(self):
        if self._csr_resident_active:
            self._pool.release_memory()
            self._csr_resident_active = False

    def _output(self, requested):
        if self._scope is None:
            raise RuntimeError("BFS_SESSION_REQUIRES_CONTEXT")
        if requested is not None:
            path = Path(requested).absolute()
            if path.exists():
                raise FileExistsError(path)
            return path
        self._output_root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="run-", dir=self._output_root)).absolute() / "result"

    def _native_runtime(self):
        requested = self._devices or self._local_devices or self._prepared_devices
        if (requested is not None or self._tune != "auto" or self._session_cluster is not None
                or self._executable or os.environ.get("MGBFS_EXECUTABLE")):
            if requested is None and self._gpus is not None:
                requested = range(self._gpus)
            return native_runtime(self._executable, devices=requested)

        from .gpu_memory import discover_subset

        count = self._gpus
        requested = range(count) if count is not None else None
        proposed = discover_subset(count) if count is not None else None
        try:
            runtime = native_runtime(self._executable, devices=proposed or requested)
        except RuntimeError as error:
            pools = getattr(error, "compatible_groups", ())
            if pools:
                # Preserve all visible ranks whenever possible. Only an
                # unconstrained session may recover with fewer devices.
                if count is None:
                    count = max(map(len, pools))
                feasible = tuple(pool for pool in pools if len(pool) >= count)
                if not feasible:
                    raise
                group = discover_subset(count, feasible) or feasible[0][:count]
                if len(set(group)) != count or not any(set(group) <= set(pool) for pool in feasible):
                    raise
            elif (proposed and proposed != tuple(requested)
                  and str(error).startswith("NATIVE_ASSET_ARCHITECTURE_UNSUPPORTED:")
                  and not hasattr(error, "compatible_groups")):
                group = tuple(requested)
            else:
                raise
            runtime = native_runtime(self._executable, devices=group)
            proposed = group
        self._prepared_devices = proposed
        return runtime

    def _native_devices(self, native, env):
        if self._devices is not None:
            if self._observe_local_devices is not None:
                self._observe_local_devices(self._devices, env)
            return self._devices
        if self._local_devices is None:
            count = native_query([native, "graph-count"], env=env, capture_output=True, text=True)
            if count.returncode:
                raise RuntimeError("NATIVE_GPU_DISCOVERY_FAILED: " + count.stderr[-4000:])
            available = int(count.stdout.strip())
            self._visible_count = available
            requested = available if self._gpus is None else self._gpus
            if not 1 <= requested <= available:
                raise ValueError(f"CUDA_GPU_COUNT_UNAVAILABLE: requested {requested}, visible {available}")
            chosen = self._prepared_devices or tuple(range(requested))
            if max(chosen) >= available:
                raise ValueError("NATIVE_ASSET_DEVICE_NOT_VISIBLE: prepared GPU ordinal unavailable")
            if (self._prepared_devices is None and requested < available
                    and self._tune == "auto" and self._session_cluster is None
                    and not self._executable and not env.get("MGBFS_EXECUTABLE")):
                from .gpu_memory import capacity_subset

                proposed = capacity_subset(available, requested, env)
                if proposed and proposed != chosen:
                    try:
                        binary, settings = native_runtime(self._executable, devices=proposed)
                    except (RuntimeError, OSError, ValueError):
                        pass
                    else:
                        if binary == native and settings == env:
                            chosen = proposed
            self._local_devices = chosen
        if self._observe_local_devices is not None:
            self._observe_local_devices(self._local_devices, env)
        return self._local_devices

    def _arena_groups(self, native, env, devices, demand, inventory, deadline):
        from .gpu_memory import discover_subset
        from .execution_selection import selection_budget_expired
        from .process_control import ProfileBudgetExpired, profile_budget

        spec = {"guarded_minimum_bytes_by_rank": demand}
        if len(inventory) != len(devices) or len(demand) != len(devices):
            return ()
        reserve = [row.get("additional_reserve_bytes", 0) for row in inventory]
        if any(type(n) is not int or n < 0 for n in reserve):
            return ()
        required = [n + r for n, r in zip(demand, reserve)]
        try:
            with profile_budget(deadline):
                pool = discover_subset(len(devices), dict(current=devices, arena_demands=required))
        except (ProfileBudgetExpired, subprocess.TimeoutExpired, OSError, ValueError):
            return ()
        groups = []
        for group in pool or ():
            if selection_budget_expired(deadline):
                break
            if self._arena_alternative(native, env, devices, spec, inventory, deadline, proposed=group):
                groups.append(group)
        return tuple(groups)

    def _arena_alternative(self, native, env, devices, spec, inventory, deadline, *, proposed=None):
        from .gpu_memory import discover_subset
        from .execution_selection import selection_budget_expired
        from .process_control import ProfileBudgetExpired, profile_budget

        need = spec["guarded_minimum_bytes_by_rank"]
        if len(need) != len(devices) or len(inventory) != len(devices):
            return None
        reserve = [row.get("additional_reserve_bytes", 0) for row in inventory]
        if any(type(n) is not int or n < 0 for n in reserve):
            return None
        required = [n + r for n, r in zip(need, reserve)]
        try:
            with profile_budget(deadline):
                group = proposed or discover_subset(len(devices), dict(current=devices, arena_bytes=required))
                if (not group or len(set(group)) != len(devices) or set(group) == set(devices)
                        or selection_budget_expired(deadline)):
                    return None
                from .native_assets import same_prepared_image
                if not same_prepared_image(native, devices, group):
                    return None
                binary, settings = native_runtime(self._executable, devices=group)
                if binary != native or settings != env or selection_budget_expired(deadline):
                    return None
        except (ProfileBudgetExpired, subprocess.TimeoutExpired, OSError, ValueError):
            return None
        except RuntimeError as error:
            if "OWNED_DIAGNOSTIC_PROCESS_COULD_NOT_BE_REAPED" in str(error):
                raise
            return None
        return tuple(group)

    def _local_packet_address(self):
        if self._packet_address is None:
            with socket.socket() as reserve:
                reserve.bind(("127.0.0.1", 0))
                self._packet_address = f"127.0.0.1:{reserve.getsockname()[1]}"
        return self._packet_address

    def _live_inventory(self, native, devices, env):
        probe_env = dict(env, MGBFS_EXPERIMENTAL_SEGMENTED24="1", MGBFS_GENERIC_HISTORY="hash")
        timeout = startup_timeout(probe_env)
        try:
            return self._pool.inventory(native, devices, probe_env, timeout)
        except subprocess.TimeoutExpired as error:
            raise startup_timeout_error(error) from error

    def _memory_policy(self, graph, devices, native, env, preset, options, *, load_inventory=None):
        capabilities = _require_memory_backend(native, env, options.get("memory_backend", "segmented24"))
        memory = resolve_traversal_memory(
            graph, preset, capabilities, env, options,
            load_inventory if load_inventory is not None else lambda: self._live_inventory(native, devices, env),
        )
        return memory, capabilities

    def _native_nearest(self, devices, direction="forward", *, window=False, maxmemory=False):
        distributed_enabled = os.environ.get("MGBFS_NATIVE_DISTRIBUTED_NEAREST") != "0"
        compact = os.environ.get(_PATH_COMPACT) == "1"
        eligible = direction in ("forward", "bidirectional") and (devices is None or len(devices) > 1)
        setting = os.environ.get(_PATH_SEGMENTED_WINDOW if window else _PATH_SEGMENTED_NEAREST)
        segmented_window = window and setting == "1"
        segmented_nearest = not window and setting == "1"
        if segmented_nearest and devices is not None:
            _require_segmented_nearest_world(len(devices))
        segmented = segmented_window or segmented_nearest
        if segmented_window:
            _validate_compact_path_request(None if devices is None else len(devices), distributed_enabled)
        elif compact and not segmented:
            _validate_compact_path_request(None if devices is None else len(devices), distributed_enabled)
        elif not segmented and not distributed_enabled and (
            direction == "bidirectional" or window or maxmemory or devices is not None and len(devices) != 1
        ):
            return None
        native, env = self._native_runtime()
        env = dict(env)
        env.pop(_PATH_SEGMENTED_NEAREST, None)
        env.pop(_PATH_SEGMENTED_WINDOW, None)
        compact = env.get(_PATH_COMPACT) == "1"
        capabilities = _require_memory_backend(native, env, "segmented24")
        preferred = (not compact and setting is None and eligible and distributed_enabled
                     and _supports_segmented_path(capabilities, direction == "bidirectional", window=window))
        if not (compact or segmented or preferred) and capabilities.get("graph_path_nearest_v1") is not True:
            return None
        devices = self._native_devices(native, env)
        if segmented_nearest:
            _require_segmented_nearest_world(len(devices))
        if preferred and len(devices) > 1:
            segmented = True
            segmented_window = window
        if segmented_window:
            _validate_compact_path_request(len(devices), distributed_enabled)
        if segmented and len(devices) > 1:
            if not distributed_enabled:
                raise ValueError("NATIVE_PATH_SEGMENTED_NEAREST_DISTRIBUTED_DISABLED")
            _require_segmented_path_capabilities(capabilities, direction == "bidirectional", window=segmented_window)
            env.pop(_PATH_COMPACT, None)
            env[_PATH_SEGMENTED_NEAREST] = "1"
            if segmented_window:
                env[_PATH_SEGMENTED_WINDOW] = "1"
            if _PACKET_ADDR not in env:
                env[_PACKET_ADDR] = self._local_packet_address()
            return native, env, tuple(devices), True
        if not compact and capabilities.get("graph_path_nearest_v1") is not True:
            return None
        if compact:
            _validate_compact_path_request(len(devices), distributed_enabled)
            _require_compact_path_capabilities(capabilities, direction=direction, window=window)
            if _PACKET_ADDR not in env:
                env = dict(env, **{_PACKET_ADDR: self._local_packet_address()})
            return native, env, tuple(devices), True
        if window:
            return (native, env, tuple(devices), True) if capabilities.get(f"graph_path_window_{direction}_v1") is True else None
        if direction == "bidirectional":
            return (native, env, tuple(devices), True) if capabilities.get("graph_path_nearest_bidirectional_v1") is True else None
        if len(devices) == 1 and not maxmemory:
            return native, env, devices[0], capabilities.get("graph_path_nearest_resident_v1") is True
        if distributed_enabled and capabilities.get("graph_path_nearest_distributed_v1") is True:
            return native, env, tuple(devices), True
        return None

    def traverse_csr(self, dataset: CsrDataset, *, root: int, output=None, max_seconds=None,
                     save_all_states=False) -> CsrTraversalResult:
        """Traverse a directed CSR dataset prepared with one shard per GPU rank.

        On two ranks auto tuning can route only remote endpoints on local-heavy
        shards, or request adaptive packet batching with a device sender filter.
        """
        from .cluster import current_cluster

        if not isinstance(dataset, CsrDataset):
            raise TypeError("dataset must be a CsrDataset")
        if type(save_all_states) is not bool:
            raise TypeError("save_all_states must be a bool")
        seconds = normalize_work_seconds(max_seconds)
        with self._lock:
            if self._scope is None:
                raise RuntimeError("BFS_SESSION_REQUIRES_CONTEXT")
            cluster = current_cluster()
            if cluster is not None:
                if dataset._snapshot_max_bytes is not None:
                    # The external command serializes only ordinary source
                    # paths. Dropping snapshot semantics would change the query.
                    raise RuntimeError("CSR_SNAPSHOT_REQUIRES_LOCAL_SESSION")
                return cluster.traverse_csr(self, dataset, root, output, seconds, save_all_states)

            native, env = self._native_runtime()
            devices = self._native_devices(native, env)
            manifest = dataset.native_manifest(
                root=root, devices=devices, batch=_CSR_BATCH, max_seconds=wire_work_seconds(seconds),
                packet_job_token=secrets.token_hex(16), archive_layers=save_all_states,
            )
            single_gpu = len(devices) == 1
            capability = "segmented_explicit_csr_local_v1" if single_gpu else "segmented_explicit_csr_v1"
            capabilities = _native_key_info(native, env)
            if capabilities.get(capability) is not True:
                code = "CSR_LOCAL_NATIVE_ABI_UNAVAILABLE" if single_gpu else "CSR_NATIVE_ABI_UNAVAILABLE"
                raise RuntimeError(f"{code}: a matching Linux CUDA runtime is required")
            resident = (capabilities.get("segmented_explicit_csr_resident_v1") is True
                        and env.get("MGBFS_CSR_RESIDENT", "1") != "0")
            if dataset._snapshot_max_bytes is not None:
                if not resident:
                    raise RuntimeError("CSR_SNAPSHOT_REQUIRES_RESIDENT")
                if capabilities.get("segmented_explicit_csr_sealed_snapshot_v1") is not True:
                    raise RuntimeError("CSR_SNAPSHOT_NATIVE_ABI_UNAVAILABLE")
            from .csr import _csr_wire

            wire_plan = _csr_wire(env, len(devices))
            route_policy = _csr_route_policy(env, len(devices), self._tune, capabilities)

            destination = self._output(output)
            self._release_path_memory()
            if not resident or not self._csr_resident_active:
                self._pool.release_memory()
            def binding():
                return (dataset.identity, dataset._snapshot_max_bytes, tuple(devices), str(native),
                        route_policy, save_all_states,
                        self._pool.generation, tuple(self._pool.workers))

            parked = getattr(self, "_csr_parked_batch", None) if self._csr_resident_active else None
            self._csr_parked_batch = None
            manifest["batch"] = _csr_batch(
                dataset, route_policy, (lambda: self._live_inventory(native, devices, env)) if resident else None,
                resident_batch=lambda: parked[1] if parked and parked[0] == binding() else None,
            )
            destination.mkdir(parents=True, exist_ok=False)
            configuration = destination / "launch.json"
            configuration.write_text(json.dumps(manifest), encoding="utf-8")
            rank_paths = tuple(destination / f"rank-{rank}" for rank in range(len(devices)))
            with tempfile.TemporaryDirectory(prefix=".csr-control-", dir=destination) as scratch:
                bootstrap = Path(scratch) / "nccl-id"
                commands = [
                    ("csr-rank", configuration, rank, shard.path, bootstrap, rank_path)
                    for rank, (shard, rank_path) in enumerate(zip(dataset.shards, rank_paths, strict=True))
                ]
                launch = launch_csr_workers(
                    executable=native, executable_env=_csr_route_environment(env, route_policy),
                    commands=commands, devices=devices,
                    output=destination, max_seconds=seconds,
                    resident=resident,
                )
            try:
                result = collect_csr_result(
                    dataset, root, destination, rank_paths, archive_layers=save_all_states, devices=devices,
                )
            except BaseException:
                if resident:
                    selection = (self._pool, self._pool.generation, tuple(self._pool.workers),
                                 str(native), tuple(devices))
                    generic_session.invalidate_launch_group(selection)
                raise
            self._csr_resident_active = resident
            if resident and len(result.rank_reports) == len(dataset.shards) and all(
                (r.get("csr_resident") or {}).get("shard_reused") is True
                or (r.get("csr_resident") or {}).get("device_payload_upload_bytes", 0) > 0
                for r in result.rank_reports
            ):
                peaks = tuple(r["csr_resident"].get("mandatory_construction_peak_bytes")
                              for r in result.rank_reports)
                self._csr_parked_batch = (binding(), (manifest["batch"], peaks))
            result.report.update(launch)
            result.report["csr_wire_plan"] = wire_plan
            _record_csr_route(result, route_policy)
            result._write_report()
            return result

    def traverse(self, graph, *, start=None, preset="balanced", output=None, max_seconds=None,
                 native_options=None, save_all_states=False, atlas_token=None, atlas_author=None):
        """Run an exact BFS and optionally archive all states or publish its local result."""
        call_started = time.perf_counter()
        if type(save_all_states) is not bool:
            raise TypeError("save_all_states must be a bool")
        if atlas_token is not None:
            from .atlas import _explicit_token, _publish_saved_traversal

            atlas_token = _explicit_token(atlas_token)
            if not isinstance(atlas_author, str) or not atlas_author.strip():
                raise ValueError("atlas_author must be nonempty when atlas_token is supplied")
        result = self._traverse(graph, start, preset, output, max_seconds, native_options, save_all_states)
        if isinstance(result, TraversalResult):
            result = replace(result, api_seconds=time.perf_counter() - call_started)
        if atlas_token is not None:
            _publish_saved_traversal(result, atlas_token, atlas_author)
        return result

    def _traverse(self, graph, start, preset, output, max_seconds, native_options, save_all_states):
        from .work_limits import launch_seconds
        entered = time.monotonic()
        with self._lock, ExitStack() as pilot_scope:
            self._release_csr_memory()
            graph = _normalize_graph(graph, start)
            preset = _preset(preset)
            output_contract = TraversalOutput.requested(save_all_states)
            from .execution_selection import initial_selection_deadline, selection_budget_expired
            from .process_control import profile_request_deadline

            selection_deadline = initial_selection_deadline(self._tune, max_seconds)
            if selection_deadline is not None:
                selection_deadline = entered + max_seconds
            allowed = {"memory_backend", "segment_strategy", "bitmap_pack4", "bitmap_frontier", "shards",
                       "capacity", "batch", "segment_rows", "bitmap_owner_page", "bitmap_owner_layout",
                       "queue_capacity", "owner_lanes", "resident_alphabet8", "transport", "packet_slots",
                       "topspin_frontier", "topspin_ring_capacity", "topspin_arena"}
            if native_options is not None and (not isinstance(native_options, dict)
                                              or native_options.keys() - allowed):
                raise ValueError("INVALID_TRAVERSAL_NATIVE_OPTIONS")
            manual = dict(native_options or {})
            registry_deadline = None if manual else profile_request_deadline(selection_deadline, max_seconds)
            if {"topspin_frontier", "topspin_ring_capacity", "topspin_arena"} & manual.keys():
                if save_all_states:
                    raise ValueError("STATE_ARCHIVE_REQUIRES_SEGMENTED_BACKEND")
                return self._traverse_topspin(graph, preset, output, max_seconds, manual)
            if _COLD_HISTORY_ENV[0] in os.environ:
                if (manual.get("memory_backend", "segmented24") != "segmented24"
                        or manual.get("segment_strategy", "batch") != "batch"):
                    raise ValueError("EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL")
                manual.update(memory_backend="segmented24", segment_strategy="batch")
            configure_bitmap_owner_layout(graph, manual)
            if "transport" in manual and manual["transport"] not in ("exact", "compact"):
                raise ValueError("INVALID_TRAVERSAL_TRANSPORT")
            if "packet_slots" in manual and (
                    manual.get("transport") != "compact" or type(manual["packet_slots"]) is not int
                    or manual["packet_slots"] not in (1, 3)):
                raise ValueError("TRAVERSAL_PACKET_SLOTS_REQUIRE_COMPACT_AND_1_OR_3")
            if manual.get("resident_alphabet8") is True:
                manual.setdefault("memory_backend", "segmented24")
            if "memory_backend" in manual and manual["memory_backend"] not in ("segmented24", "permutation_bitmap"):
                raise ValueError("INVALID_TRAVERSAL_MEMORY_BACKEND")
            if "batch" in manual:
                manual["_batch"] = manual.pop("batch")
            default_output = output is None
            output = self._output(output)
            from .cluster import current_cluster

            cluster = current_cluster()
            analytic = None
            warm_binding = forecast = None
            swap_evidence = {}
            structural_attempts = []
            if (self._tune == "auto" and not manual
                    and self._profile_registry is None and "MGBFS_PROFILE_REGISTRY" not in os.environ
                    and not explicit_frontier_environment(os.environ)
                    and not any(key in os.environ for key in (
                        "MGBFS_DENSE_PRODUCT_RANK", "MGBFS_DENSE_ADJACENT_RANK", "MGBFS_DENSE_XOR_SPAN",
                        "MGBFS_DENSE_XOR_PULL", "MGBFS_DENSE_XOR_PULL_GROUPED", "MGBFS_DENSE_CYCLIC_PHASE",
                        "MGBFS_DENSE_PRIME_PHASE_SPAN", "MGBFS_DENSE_AFFINE_COORDINATES", "MGBFS_DENSE_AFFINE_LAYOUT",
                        "MGBFS_DENSE_AFFINE_BINARY",
                        "MGBFS_DENSE_AFFINE_SPARSE",
                    ))
                    and (cluster is not None or os.environ.get("WORLD_SIZE", "1") == "1")):
                from .path_search import _deadline

                if cluster is not None:
                    cluster._validate_session(self)
                started = time.perf_counter()
                deadline = _deadline(max_seconds, started)

                from .process_control import ProfileBudgetExpired

                def check_analysis():
                    if (selection_budget_expired(selection_deadline)
                            or deadline is not None and time.perf_counter() >= deadline):
                        raise ProfileBudgetExpired("ANALYTIC_TRAVERSAL_DEADLINE")

                original_analytic_graph = graph

                def analytic(candidate):
                    scope = "physical" if candidate is original_analytic_graph else "projection"
                    check_analysis.structural_attempts = structural_attempts
                    check_analysis.structural_scope = scope
                    check_analysis.structural_lease = max_seconds
                    check_analysis.structural_preset = preset
                    entered_analysis = time.perf_counter()
                    try:
                        return _analytic_plan(self, candidate, check_analysis, selection_deadline,
                                              deadline, save_all_states)
                    finally:
                        structural_attempts.append({"scope": scope, "stage": "portfolio_total",
                                                    "outcome": "SUMMARY",
                                                    "seconds": time.perf_counter() - entered_analysis})

                # Observe only complete, non-archiving calls between
                # unchanged live workers. A cold launch, different request,
                # placement or output filesystem is not a warm sample.
                def binding():
                    pool = self._pool
                    if (pool is None or not getattr(pool, "workers", None)
                            or getattr(pool, "poisoned", False)):
                        return None
                    from .autotune import _configuration_digest
                    return (pool.generation, tuple(pool.workers), self._devices,
                            self._local_devices, self._prepared_devices, self._gpus,
                            self._resident_bfs_preset, _configuration_digest(os.environ))

                if cluster is None and not save_all_states:
                    warm_binding = binding()
                    if warm_binding is not None:
                        output_base = self._output_root.absolute() if default_output else output.parent
                        warm_key = (graph.digest(), preset, max_seconds, output_base, warm_binding)
                        history = self._warm_continuation
                        if history is not None and history.key == warm_key:
                            forecast = history.estimate()
                            check_analysis.continuation = forecast
                check_analysis.swap_evidence = swap_evidence
                plan = analytic(graph)
                check_analysis.swap_evidence = None
                # The measured alternative itself includes any projected
                # analysis. Never price that subproblem against its own cost.
                check_analysis.continuation = None
                continuation_started = time.perf_counter()
                if plan is not None:
                    # A new structural proof can now solve an action
                    # before the old synchronized-coordinate path is
                    # reached. For row-wise archives, keep the exact
                    # completed counts and compress their physical
                    # payload without a second layer acquisition.
                    if (save_all_states and graph.action_kind=="permutation"
                            and getattr(plan[0],"archive_blocks",None) is None
                            and getattr(plan[0],"packed_archive_reader",None) is None):
                        from .synchronized_coordinates import compile_synchronized
                        from .host_memory import HostDiskAdmissionError
                        from .traversal_coordinates import (
                            ProjectedAnalyticArchive,projected_output,restore_traversal_result,
                        )
                        coordinate_started=time.perf_counter()
                        compact,certificate=compile_synchronized(graph,deadline=selection_deadline)
                        if certificate is not None and compact.state_elements<graph.state_elements:
                            structural_attempts.append({"scope":"coordinates","stage":"analytic_archive_projection",
                                "outcome":"CERTIFIED","seconds":time.perf_counter()-coordinate_started,
                                "physical_elements":graph.state_elements,"candidate_elements":compact.state_elements})
                            try:
                                pending,release=pilot_scope.enter_context(projected_output(
                                    graph,compact,output,certificate,save_all_states=True))
                            except HostDiskAdmissionError:
                                pending=None
                            if pending is not None:
                                def publish_compact(report,policy):
                                    release()
                                    restored=restore_traversal_result(graph,compact,pending,report,certificate,
                                                                      save_all_states=True)
                                    restored["wall_seconds"]=time.perf_counter()-started
                                    result=_traversal_result(graph,pending,restored,policy)
                                    return replace(result,output=output)
                                return _analytic_traversal(compact,ProjectedAnalyticArchive(plan[0],certificate),
                                    pending,preset,started,deadline,save_all_states=True,backend=plan[1],
                                    finish_projection=publish_compact,structural_attempts=structural_attempts)
                    return _analytic_traversal(graph, plan[0], output, preset, started, deadline,
                                               save_all_states=save_all_states, backend=plan[1],
                                               structural_attempts=structural_attempts)
            # Only the coordinator lowers the request. External ranks receive
            # the same graph through the normal launch and identity exchange.
            from .traversal_coordinates import (
                compile_traversal_coordinates, projection_publisher, restore_traversal_result,
                certified_orbit_environment,
            )
            public_graph, public_output = graph, output
            select_output = pilot_scope.enter_context(projection_publisher(
                public_graph, public_output, save_all_states=save_all_states))
            projected_plan = None
            orbit_bounds = {}
            deferred_projection = []

            def certify_projection(candidate):
                nonlocal projected_plan
                projected_plan = analytic(candidate)
                return projected_plan is not None

            coordinate_started = time.perf_counter()
            graph, coordinates = compile_traversal_coordinates(
                public_graph, preset=preset, save_all_states=save_all_states,
                tune=self._tune, native_options=manual, registry=self._profile_registry,
                deadline=selection_deadline, output=public_output,
                certify_projection=certify_projection if analytic is not None else None,
                orbit_bounds=orbit_bounds, deferred_projection=deferred_projection,
            )
            structural_attempts.append({"scope":"coordinates","stage":"chart_preparation",
                "outcome":"CANDIDATE" if coordinates is not None else "DEFERRED" if deferred_projection else "NONE",
                "seconds":time.perf_counter()-coordinate_started,
                "physical_elements":public_graph.state_elements,"candidate_elements":graph.state_elements})
            if swap_evidence:
                # A verified coordinate change preserves distances and
                # counts. Bind only to the graph actually sent to workers.
                from .execution_selection import _merge_graph_bounds
                orbit_bounds.update(_merge_graph_bounds(orbit_bounds, swap_evidence))
                orbit_bounds["graph_digest"] = graph.digest()
            if coordinates is not None:
                output, release_publication_reserve = select_output(graph, coordinates)

                # Compression can turn a simultaneous move into one elementary
                # action. The new graph gets the same certification procedure
                # before any native admission or distributed launch.
                plan = projected_plan
                if plan is None and analytic is not None:
                    plan = analytic(graph)
                if plan is not None:
                    def publish_analytic(report, policy):
                        release_publication_reserve()
                        restored = restore_traversal_result(
                            public_graph, graph, output, report, coordinates,
                            save_all_states=save_all_states,
                            analytic_sample_timeout=report.get("terminal_sample_stop") == "TIME_LIMIT",
                        )
                        restored["wall_seconds"] = time.perf_counter() - started
                        result = _traversal_result(public_graph, output, restored, policy)
                        return replace(result, output=public_output)

                    return _analytic_traversal(graph, plan[0], output, preset, started, deadline,
                                               save_all_states=save_all_states, backend=plan[1],
                                               finish_projection=publish_analytic,
                                               structural_attempts=structural_attempts)

            # A segmented traversal trims the previous request's inactive
            # pool at entry. Across presets, do that before *any* inventory,
            # isolated pilot or NVML window. Same-preset hits keep their arena.
            handoff = (self._tune == "auto" and not manual
                       and self._resident_bfs_preset not in (None, preset))

            def finish(report, policy):
                if handoff:
                    policy["released_idle_storage_from_preset"] = self._resident_bfs_preset
                self._resident_bfs_preset = (
                    preset if policy["memory_backend"] in ("segmented24", "permutation_bitmap") else None
                )
                if coordinates is not None:
                    release_publication_reserve()
                    report = restore_traversal_result(
                        public_graph, graph, output, report, coordinates, save_all_states=save_all_states,
                    )
                if forecast is not None:
                    policy["direct_proof_continuation"] = forecast
                if structural_attempts:
                    policy["structural_selection_attempts"] = structural_attempts
                result = _traversal_result(public_graph, output, report, policy)
                if warm_binding is not None and binding() == warm_binding:
                    if result.bfs_completed:
                        from .structural_storage import WarmContinuation
                        history = self._warm_continuation
                        if history is None or history.key != warm_key:
                            history = self._warm_continuation = WarmContinuation(warm_key)
                        history.observe(time.perf_counter() - continuation_started)
                    else:
                        # Censoring is not a fast completion.
                        self._warm_continuation = None
                return replace(result, output=public_output) if coordinates is not None else result

            proof_scope = None
            if deferred_projection:
                from .affine_semantic_cache import affine_semantic_scope
                proof_scope = pilot_scope.enter_context(affine_semantic_scope())

            def choose_projection(inventory, capabilities, env, cutoff, *, topology=None,native_plan_query=None):
                nonlocal graph, coordinates, output, release_publication_reserve
                from .traversal_coordinates import capacity_projection,_FiniteDomainProof

                started_projection=time.perf_counter()
                diagnostic={"scope":"coordinates","stage":"live_projection"}
                chosen=None
                if (len(deferred_projection)>1 and all(isinstance(p,_FiniteDomainProof) for _,p in deferred_projection)
                        and inventory and not save_all_states and preset=="maxmemory" and native_plan_query is not None
                        and not any(k.startswith("MGBFS_DENSE_") for k in env)):
                    from .finite_domain_projection import compare_finite_domain_portfolio
                    comparison=compare_finite_domain_portfolio(graph,
                        tuple((candidate,p.plan) for candidate,p in deferred_projection),
                        inventory,capabilities,env,cutoff,topology,native_plan_query)
                    diagnostic.update(outcome=comparison["status"],reason=comparison["reason"],
                        comparison=comparison,acquisition=list(getattr(deferred_projection[0][1],"acquisition_attempts",())))
                    if comparison["status"]=="CANDIDATE":
                        chosen=next((c for c in deferred_projection if c[0].digest()==comparison["selected_chart_digest"]),None)
                        if chosen is None:raise RuntimeError("FINITE_DOMAIN_PORTFOLIO_SELECTED_UNKNOWN")
                else:
                    accepted=capacity_projection(deferred_projection[0], inventory, capabilities, env,
                                           cutoff, save_all_states, topology=topology,
                                           baseline=graph, preset=preset, diagnostics=diagnostic,native_plan_query=native_plan_query)
                    if accepted:chosen=deferred_projection[0]
                    if len(deferred_projection)>1:diagnostic["other_offers"]="DEFERRED_INCOMPATIBLE_PORTFOLIO"
                    if isinstance(deferred_projection[0][1],_FiniteDomainProof):
                        diagnostic["acquisition"]=list(getattr(deferred_projection[0][1],"acquisition_attempts",()))
                diagnostic["seconds"]=time.perf_counter()-started_projection
                structural_attempts.append(diagnostic)
                if chosen is not None:
                    graph, coordinates = chosen
                    orbit_bounds["graph_digest"] = graph.digest()
                    output, release_publication_reserve = select_output(graph, coordinates)
                    if proof_scope is not None:
                        proof_scope.retain_graph(graph)
                    return graph, output
                if proof_scope is not None:
                    proof_scope.retain_graph(graph)
                return None

            if cluster is not None:
                settings = {"native_options": manual} if manual else {}
                if deferred_projection:
                    settings["_choose_projection"] = choose_projection
                if handoff:
                    settings["_release_idle_traversal"] = True
                if save_all_states:
                    settings["save_all_states"] = True
                settings["_selection_deadline"] = selection_deadline if manual else registry_deadline
                if orbit_bounds:
                    settings["_orbit_bounds"] = orbit_bounds
                report = cluster.traverse(self, graph, output, preset, max_seconds, **settings)
                policy = {"preset": preset, "memory_backend": report["cluster_memory_backend"], "placement": "external_ranks"}
                if "cluster_memory_selection_reason" in report:
                    policy["selection_reason"] = report["cluster_memory_selection_reason"]
                if "cluster_profile_registry" in report:
                    policy["profile_registry"] = report["cluster_profile_registry"]
                if preset == "maxmemory":
                    _record_capacity_policy(policy, report)
                return finish(report, policy)
            if os.environ.get("WORLD_SIZE", "1") != "1":
                raise RuntimeError("BFS_SESSION_EXTERNAL_RANKS_REQUIRE_CLUSTER_RUNNER")
            from .process_control import ProfileBudgetExpired, profile_budget, profile_timeout

            def startup_control(operation, *args):
                # Selection and production have distinct public clocks. Discovery
                # may spend its remaining lease but cannot restart it at each RPC.
                if selection_deadline is None or manual:
                    return operation(*args)
                try:
                    with profile_budget(selection_deadline):
                        if not selection_budget_expired(selection_deadline):
                            result = operation(*args)
                            if not selection_budget_expired(selection_deadline):
                                return result
                except ProfileBudgetExpired as error:
                    raise TimeoutError("STARTUP_BUDGET_EXHAUSTED") from error
                raise TimeoutError("STARTUP_BUDGET_EXHAUSTED")

            self._release_path_memory()
            startup_control(self._pool.release_nearest_memory)
            if handoff:
                startup_control(self._pool.release_traversal_memory)
            native, env = self._native_runtime()
            env = certified_orbit_environment(graph, env, orbit_bounds)
            if _PATH_SEGMENTED_NEAREST in env or _PATH_SEGMENTED_WINDOW in env:
                env = dict(env)
                env.pop(_PATH_SEGMENTED_NEAREST, None)
                env.pop(_PATH_SEGMENTED_WINDOW, None)
            devices = startup_control(self._native_devices, native, env)
            from .profile_selection import (load_activated_catalog, local_profile_hardware,
                                            registry_recovery_selection, registry_run_receipt, registry_source,
                                            select_registry_recipe)

            registry = registry_source(self._profile_registry, self._profile_registry_sha256, env) if not manual else None
            profile_status = None
            original_devices = devices
            if save_all_states and (self._tune != "auto" or explicit_frontier_environment(env)):
                registry = None
            catalog = None
            if registry is not None and registry["source"] is None:
                catalog = load_activated_catalog(
                    registry, env, graph, startup_deadline=registry_deadline, save_all_states=save_all_states,
                )
                if catalog is None:
                    registry = None
            deadline = None
            inventory = expected = None
            if deferred_projection and registry is None:
                inventory = startup_control(self._live_inventory, native, devices, env)
                capabilities = _require_memory_backend(native, env, "segmented24")
                from .packed_projection_admission import native_packed_projection_query
                planner=native_packed_projection_query(native,capabilities,inventory,env,selection_deadline,
                    packet_address=self._local_packet_address,orbit_bounds=orbit_bounds)
                choose_projection(inventory, capabilities, env, selection_deadline,native_plan_query=planner)
                env = certified_orbit_environment(graph, env, orbit_bounds)
                deferred_projection.clear()
            recipe = None
            if registry is not None:
                capabilities = _require_memory_backend(native, env, "segmented24")
                # The worker inventory is required for native memory admission.
                inventory = startup_control(self._live_inventory, native, devices, env)

                # A compatible image may cover only a subset of visible GPUs.
                # A capacity seed is not a user constraint on profile placement.
                visible_slots = {}
                checked_groups = {}
                movable = (self._devices is None
                           and (self._gpus is not None or self._prepared_devices is not None)
                           and self._tune == "auto" and preset == "balanced"
                           and not save_all_states and not explicit_frontier_environment(env)
                           and not self._executable and not env.get("MGBFS_EXECUTABLE"))

                def group_inventory(group):
                    if (not movable or not group or (self._gpus is not None and len(group) != self._gpus)
                            or len(set(group)) != len(group)
                            or not set(group) <= set(visible_slots.values())):
                        return None
                    try:
                        binary, settings = native_runtime(self._executable, devices=group)
                    except (RuntimeError, OSError, ValueError):
                        return None
                    if binary != native or settings != env:
                        return None
                    rows = startup_control(self._live_inventory, native, group, env)
                    if tuple(row["device"] for row in rows) != group:
                        return None
                    checked_groups[group] = rows
                    return rows

                def hardware():
                    identity = (local_profile_hardware(devices, env, visible=visible_slots)
                                if movable else local_profile_hardware(devices, env))
                    return (inventory, devices, *identity) if identity is not None else None

                def archive_volumes():
                    from .cluster import _archive_volume
                    return [_archive_volume(Path(output).parent, env)] * len(devices)

                recipe, profile_status = select_registry_recipe(
                    registry, graph, preset, native, env, capabilities, registry_deadline,
                    hardware=hardware, inventory=lambda: inventory, packet_address=self._local_packet_address,
                    catalog=catalog, save_all_states=save_all_states, archive_volumes=archive_volumes,
                    required_count=self._gpus, visible_slots=visible_slots, group_inventory=group_inventory,
                    free_placement=(self._devices is None and self._tune == "auto"
                                    and not explicit_frontier_environment(env)),
                )
                if recipe is not None and (profile_status or {}).get("selected_local_devices"):
                    devices = tuple(profile_status["selected_local_devices"])
                    if (self._devices is not None or preset != "balanced"
                            or (self._gpus is not None and len(devices) != self._gpus)
                            or save_all_states or self._tune != "auto" or manual
                            or any(type(d) is not int for d in devices) or len(set(devices)) != len(devices)
                            or devices == original_devices or (devices not in checked_groups
                                and not set(devices) <= set(original_devices))):
                        raise RuntimeError("INVALID_REGISTRY_SUBGROUP")
                    by_device = {row["device"]: row for row in checked_groups.get(devices, inventory)}
                    inventory = [by_device[d] for d in devices]
                    if self._observe_local_devices is not None:
                        self._observe_local_devices(devices, env)

            from .execution_selection import automatic_selection_seconds, portfolio_response_deadline

            tuning = {"capacity_slowdown_limit": "auto"}
            startup_budget = automatic_selection_seconds(max_seconds) if self._tune == "auto" else None
            if self._tune == "auto":
                tuning.update(preserve_implicit_bitmap_banks=True)
                deadline = selection_deadline
                tuning["startup_deadline"] = deadline

            execution_selection = None
            graded_reachable = None
            frontier_selection = None
            execution_cache_key = None
            execution_cache_pressure = None
            execution_cache_decision = {"status": "NOT_CHECKED"}
            execution_replay_geometry = None
            execution_archive_budget = None
            pilot_attempted = False
            from .production_selection import LocalPilotResult

            local_pilot = LocalPilotResult(pilot_scope, output)

            def record_execution(report):
                from .execution_selection import DORMANT_MIXED_PULL_STATUS, confirms_execution

                replay_confirmed = True
                if execution_replay_geometry is not None:
                    from .distributed_launch import bind_hash_recipe_replay

                    replay_confirmed = bind_hash_recipe_replay(execution_selection, execution_replay_geometry, report)
                    execution_selection["production_hash_recipe_confirmed"] = replay_confirmed
                    if not replay_confirmed:
                        execution_cache_decision.update(status="MISS", reason="PRODUCTION_RECIPE_CHANGED")
                execution_selection["cache_decision"] = dict(execution_cache_decision)
                execution_selection["requested_result_contract"] = output_contract.value
                if save_all_states:
                    if not execution_selection.get("enumerated_reference") and output_contract.pilot_refusal(capabilities) is None:
                        execution_selection["pilot_result_contract"] = output_contract.value
                    else:
                        execution_selection["archive_performance_status"] = "UNVERIFIED"
                report["execution_selection"] = execution_selection
                confirmed = confirms_execution(execution_selection, report) and replay_confirmed
                execution_selection["production_prefix_confirmed"] = confirmed
                if "live_batch_readmission" in execution_selection:
                    execution_selection.update(speed_status="UNVERIFIED",
                                               production_performance_status="UNVERIFIED")
                    execution_selection["cache_store"] = {"status": "NOT_STORED", "reason": "LIVE_BATCH_CHANGED"}
                    if execution_cache_key is not None:
                        self._execution_profiles.pop(execution_cache_key, None)
                    return
                if execution_cache_key is None:
                    return
                if execution_selection["status"] == "CAPACITY_REPLANNED":
                    self._execution_profiles.pop(execution_cache_key, None)
                    learned = recovered_execution(
                        graph, report, execution_selection, configurations, preset=preset,
                        save_all_states=save_all_states, pressure=execution_cache_pressure,
                    )
                    if learned is not None and save_all_states:
                        required = _completed_archive_disk_bytes(graph, output, report)
                        if not required:
                            learned = None
                    if learned is None:
                        execution_selection["cache_store"] = dict(status="NOT_STORED", reason="RECOVERY_UNVERIFIED")
                    else:
                        selected = learned["selected"]
                        cached = dict(learned["evidence"],
                                      _execution_cache_arm=_execution_arm_identity(configurations[selected]),
                                      _execution_cache_geometry=learned["geometry"],
                                      _execution_cache_pressure=learned["pressure"])
                        if save_all_states:
                            cached["_archive_required_disk_bytes"] = required
                        remember_execution(self._execution_profiles, execution_cache_key, cached)
                        execution_selection["cache_store"] = dict(status="STORED", reason="COMPLETED_RECOVERY",
                                                                  selected=selected)
                    return
                # A committed storage lower bound excludes one reference for
                # this admission. It supplies no reusable speed comparison.
                if (not confirmed or execution_selection.get("final_round_skipped") == "HASH_STORAGE_LOWER_BOUND"
                        or execution_selection["status"] in {
                            "COMPLETION_FALLBACK_UNVERIFIED", "PHYSICAL_PEAK_UNAVAILABLE"}):
                    reason = "UNVERIFIED_SPEED" if confirmed else "PRODUCTION_PREFIX_OR_RECIPE_UNVERIFIED"
                    execution_selection["cache_store"] = {"status": "NOT_STORED", "reason": reason}
                    self._execution_profiles.pop(execution_cache_key, None)
                    return
                if save_all_states and archive_pilot_failed(execution_selection):
                    # A missing arm here reflects current output capacity, and
                    # its ranking can change when space becomes available.
                    self._execution_profiles.pop(execution_cache_key, None)
                    execution_selection["cache_store"] = {"status": "NOT_STORED", "reason": "ARCHIVE_PILOT_FAILED"}
                    return
                if confirmed and execution_selection["status"] != DORMANT_MIXED_PULL_STATUS:
                    cached = deepcopy({key: value for key, value in execution_selection.items()
                                       if not key.startswith("production_") and key not in ("reused", "cache_decision")})
                    selected = execution_selection["selected"]
                    arm = configurations.get(selected)
                    geometry = (_cached_launch_geometry(report, arm, execution_selection)
                                if arm is not None else None)
                    if (geometry is None or compact_geometry is not None
                            and selected in compact_geometry["arms"]):
                        # Do not silently reconstruct an unsupported owner pin,
                        # orbit launch or incomplete native geometry.
                        self._execution_profiles.pop(execution_cache_key, None)
                        execution_selection["cache_store"] = {"status": "NOT_STORED",
                                                              "reason": "NATIVE_GEOMETRY_UNVERIFIED"}
                        return
                    cached["_execution_cache_arm"] = _execution_arm_identity(arm)
                    if (allow_selected_only and report.get("status") == "COMPLETE"
                            and report.get("graph_digest") == graph.digest()
                            and selected_only_eligible(execution_selection, arm, geometry)):
                        # Preserve the actual lowered plan, including any queue
                        # bound proved while compiling other coordinates.
                        cached["_execution_cache_selected_arm"] = deepcopy(arm)
                    if (selected in geometry_arms
                            or execution_selection.get("live_admission", {}).get("geometry_source") == "CACHED_EXACT_GEOMETRY"):
                        cached["_execution_cache_geometry_arm"] = deepcopy(arm)
                    # A user may inspect or mutate the returned report between calls.
                    cached["_execution_cache_geometry"] = deepcopy(geometry)
                    cached["_execution_cache_pressure"] = execution_cache_pressure
                    cached["_execution_cache_completed"] = (
                        report.get("status") == "COMPLETE" and report.get("graph_digest") == graph.digest()
                    )
                    if save_all_states:
                        required = _completed_archive_disk_bytes(graph, output, report)
                        if required is None:
                            self._execution_profiles.pop(execution_cache_key, None)
                            return
                        cached["_archive_required_disk_bytes"] = required
                    if len(self._execution_profiles) >= 32:
                        self._execution_profiles.pop(next(iter(self._execution_profiles)))
                    self._execution_profiles[execution_cache_key] = cached
                    execution_selection["cache_store"] = {"status": "STORED", "selected": selected}
                elif (execution_selection.get("production_performance_status") == "UNVERIFIED_COLD_HISTORY"
                      or execution_selection.get("production_archive_prefix_confirmed") is False
                      or execution_selection.get("production_geometry_confirmed") is False
                      or execution_selection.get("production_hash_owner_cuts_confirmed") is False
                      or execution_selection.get("production_adaptation_confirmed") is False
                      or execution_selection.get("production_direct_rank_confirmed") is False
                      or execution_selection.get("production_cyclic_phase_rank_confirmed") is False
                      or execution_selection.get("production_affine_packed_confirmed") is False
                      or execution_selection.get("production_dense_color_confirmed") is False
                      or execution_selection.get("production_transport_confirmed") is False
                      or execution_selection.get("production_loop_free_confirmed") is False
                      or ("production_mapped_hash_index_installations_by_rank" in execution_selection
                          and execution_selection["production_mapped_hash_index_installations_by_rank"] is None)
                      or ("production_pull_layers_by_rank" in execution_selection
                          and execution_selection["production_pull_layers_by_rank"] is None)):
                    self._execution_profiles.pop(execution_cache_key, None)

            def launch(memory, capabilities, recipe=None, *, target=output, phase_end=None, probe_depth=None,
                       probe_inventory=None, preset_override=None, prepare_execution=False, resident_pilot=None,
                       soft_profile_deadline=False, work_seconds=max_seconds, retry_env=None,
                       hash_row_ceiling=None, profile_observations=None):
                chosen = (preset_override or preset) if recipe is None else recipe.preset
                probing = phase_end is not None
                autotune = (output_contract.allows_layer_count_pilots and self._tune != "off"
                            and not manual and recipe is None and not probing
                            and not pilot_attempted and not prepare_execution
                            and not selection_budget_expired(selection_deadline))
                launch_env = env if recipe is None else dict(env, **recipe.settings)
                if retry_env is not None:
                    launch_env = retry_env
                options, launch_env = memory.compile_launch(launch_env)
                if execution_archive_budget is not None and not probing and not prepare_execution:
                    from .host_memory import STATE_ARCHIVE_DISK_ENV

                    launch_env = dict(launch_env, **{STATE_ARCHIVE_DISK_ENV: str(execution_archive_budget)})
                if (output_contract.allows_layer_count_pilots and self._tune == "auto" and recipe is None
                        and not probing and not pilot_attempted
                        and not selection_budget_expired(selection_deadline)
                        and options.get("bitmap_frontier", launch_env.get("MGBFS_BITMAP_FRONTIER")) == "dense"):
                    options.setdefault("bitmap_owner_layout", "auto")
                kwargs = {} if not probing else {"_profile_layers": probe_depth,
                                                  "_profile_deadline": phase_end,
                                                  "_profile_isolated": resident_pilot is None}
                if probing and profile_observations is not None:
                    kwargs["_profile_observations"] = profile_observations
                if resident_pilot is not None:
                    kwargs["_resident_owner_pilot"] = resident_pilot
                if soft_profile_deadline:
                    kwargs["_profile_soft_deadline"] = True
                if probing and hash_row_ceiling is not None:
                    kwargs["_profile_hash_row_ceiling"] = hash_row_ceiling
                if prepare_execution:
                    kwargs["_prepare_execution_env"] = True
                if save_all_states and not prepare_execution:
                    refusal = output_contract.pilot_refusal(capabilities) if probing else None
                    if refusal is not None:
                        raise RuntimeError(refusal)
                    kwargs["save_all_states"] = True
                if probing and probe_inventory is not None:
                    from .distributed_launch import _match_resident_reserve

                    launch_env = _match_resident_reserve(launch_env, probe_inventory)
                    launch_env["_MGBFS_PROFILE_INVENTORY"] = json.dumps(probe_inventory)
                launch_env = _traversal_exchange_env(
                    launch_env, capabilities, len(devices), options.pop("transport", None), chosen,
                    autotune, self._local_packet_address, packet_slots=options.pop("packet_slots", None),
                )
                def submit():
                    # A failed isolated trial must retire before another arm
                    # starts. An unlimited request still has the portfolio's
                    # finite response deadline, distinct from this trial slot.
                    profile_options = dict(tuning, startup_deadline=phase_limit) if probing else tuning
                    if not probing and selection_deadline is not None:
                        kwargs["_work_deadline"] = selection_deadline
                    return run_graph(
                        graph, target, devices=devices, executable=native, backend="generic",
                        autotune=autotune, max_seconds=None if probing else launch_seconds(work_seconds, selection_deadline),
                        memory_backend=memory.backend, segment_strategy=memory.strategy, memory_preset=chosen,
                        _native_env=launch_env, _profile_options=profile_options, _registry_recipe=recipe, **kwargs, **options,
                    )

                def execute():
                    from .process_control import NativeGraphAdmissionError
                    try:
                        return submit()
                    except NativeGraphAdmissionError as exc:
                        # A pilot batch is valid for its own free-memory snapshot.
                        # Before any rank starts, let graph-info size the same
                        # exact plan once against the live inventory.
                        if (exc.native_code != "REQUESTED_BATCH_EXCEEDS_ADMISSION"
                                or probing or prepare_execution or autotune or recipe is not None
                                or manual or self._tune != "auto" or save_all_states
                                or memory.backend != "permutation_bitmap" or not options.get("_batch")
                                or execution_selection is None or Path(target).exists()
                                or self._pool.poisoned or explicit_frontier_environment(env)):
                            raise
                        previous = options.pop("_batch")
                        options["_live_batch_retry"] = True
                        result = submit()
                        execution_selection["live_batch_readmission"] = {
                            "reason": exc.native_code, "pilot_batch": previous,
                            "production_batch": (result.get("plan") or {}).get("batch"),
                        }
                        return result

                if probing or prepare_execution or autotune:
                    return execute()

                from .gpu_memory import sample_local_peak

                with sample_local_peak(devices, launch_env) as peak:
                    report = execute()
                if peak.get("samples", 0) and not peak.get("error"):
                    report["production_gpu_memory"] = {
                        **peak, "measurement_window": "production_launch",
                    }
                return report

            preseed_error = None
            prepare_registry_recovery = (
                recipe is not None and preset == "maxmemory" and self._tune == "auto"
                and not manual and not explicit_frontier_environment(env)
            )
            if recipe is not None and not prepare_registry_recovery:
                from .capacity_recovery import retired_preseed
                from .process_control import NativeGraphAdmissionError
                from .profile_selection import RegistryAdmissionRefused

                memory = recipe.memory
                try:
                    report = launch(memory, capabilities, recipe)
                except (NativeGraphAdmissionError, RegistryAdmissionRefused) as exc:
                    refusal = exc.__cause__ if isinstance(exc, RegistryAdmissionRefused) else exc
                    if (devices == original_devices or self._pool.poisoned
                            or not retired_preseed(output, refusal) or Path(output).exists()
                            or selection_budget_expired(selection_deadline)):
                        raise
                    # Only the profiled subgroup was refused. Retire its
                    # allocations and re-enter ordinary planning with the
                    # original devices and the original absolute deadline.
                    startup_control(self._pool.release_memory)
                    profile_status = dict(status="SUBGROUP_ADMISSION_REFUSED", reason=refusal.native_code,
                                          refused_devices=list(devices), restored_devices=list(original_devices),
                                          evidence_sha256=profile_status.get("evidence_sha256"))
                    devices = original_devices
                    if self._observe_local_devices is not None:
                        self._observe_local_devices(devices, env)
                    inventory = startup_control(self._live_inventory, native, devices, env)
                    recipe = None
                else:
                    expected = recipe.evidence
            if recipe is None or prepare_registry_recovery:
                def load_inventory():
                    nonlocal inventory
                    if inventory is None:
                        inventory = startup_control(self._live_inventory, native, devices, env)
                    return inventory

                baseline, capabilities = self._memory_policy(
                    graph, devices, native, env, preset, manual, load_inventory=load_inventory)
                memory = baseline
                execution_preset = preset
                allow_selected_only = False
                request = None
                if self._tune != "off" and not manual and not selection_budget_expired(selection_deadline):
                    from .autotune import _configuration_digest
                    from .memory_admission import TraversalArm, TraversalRequest

                    request = TraversalRequest.build(
                        graph, preset, self._tune, output_contract, capabilities, env, manual,
                        world=len(devices), compact_allowed=len(devices) > 1, same_host=True,
                        max_seconds=max_seconds, deadline=deadline, inventory=inventory,
                    )
                    archive_directory = archive_filesystem = None
                    if save_all_states:
                        archive_directory = output.parent.resolve()
                        archive_directory.mkdir(parents=True, exist_ok=True)
                        archive_filesystem = _archive_filesystem_identity(archive_directory)
                    allow_selected_only = (
                        request.automatic and preset == "balanced"
                        and registry is None and not explicit_frontier_environment(env)
                    )
                    request_identity = None
                    if allow_selected_only:
                        request_identity = (
                            local_request_identity(request, self._pool.worker_identity(native, devices, env),
                                                   _configuration_digest(env), startup_budget),
                            _execution_arm_identity(TraversalArm(baseline, preset)),
                        )
                        hot = _readmit_selected_local(
                            self._execution_profiles, request_identity, graph, native, load_inventory, deadline,
                            lambda arm: launch(arm.memory, capabilities, target=None, prepare_execution=True,
                                               preset_override=arm.preset),
                            execution_cache_decision, archive_directory=archive_directory,
                            archive_filesystem=archive_filesystem, capabilities=capabilities,
                        )
                        if hot is not None:
                            (execution_cache_key, execution_cache_pressure, execution_selection,
                             execution_replay_geometry, execution_archive_budget, arm) = hot
                            selected = execution_selection["selected"]
                            configurations, geometry_arms, compact_geometry = {selected: arm}, {}, None
                            pilot_attempted = True
                            memory = _selected_launch_memory(arm, selected, execution_selection, len(devices))
                            execution_selection["launch_segment_strategy"] = memory.strategy
                if request is not None and execution_selection is None and not selection_budget_expired(selection_deadline):
                    from ._topspin import (FrontierUnavailable, admit_frontier, rotation_execution_candidates,
                                           dihedral_request, dihedral_storage_candidates, prioritize_dihedral_capacity, dihedral_rank_edit_requests, dihedral_conjugate_candidate,
                                           traverse as orbit_traverse)
                    from .distributed_launch import (_cold_profile_inventory, _execution_geometry_matches,
                                                     compact_hash_group_geometry, execution_geometry_arms,
                                                     preflight_execution_candidates)
                    from .execution_selection import (check_hash_dedup_receipt, choose_execution,
                                                      order_execution_candidates, prefer_admitted_orbit)
                    from .gpu_memory import sample_local_peak
                    from .memory_admission import (COLD_HISTORY_TMPFS_ABI,
                                                   preliminary_traversal_candidates,
                                                   DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL,
                                                   MIXED_INTERVAL_ENV, choose_traversal_fallback,
                                                   compact_hash_pilot_group,
                                                   cold_history_available, cold_history_coordinate_bytes,
                                                   mapped_hash_index_budget,
                                                   ranked_dense_owner_arms)
                    from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired

                    preliminary = preliminary_traversal_candidates(request, load_inventory)
                    candidate, geometry = preliminary.dense, preliminary.dense_geometry
                    orbit = (dihedral_request(graph, max_seconds) if self._tune == "auto"
                             and not explicit_frontier_environment(env) else None)
                    # Preserve an independently proved reachable count even
                    # if the ordinary dihedral arena is later refused.
                    graded_reachable = (orbit.get("orbit_reachable_states") if orbit else None)
                    graded_structural = False
                    if (orbit is None and request.automatic and self._tune=="auto" and not save_all_states
                            and capabilities.get("graded_permutation_pull_v1") is True
                            and "MGBFS_ORBIT_BITS" not in env and "MGBFS_DIHEDRAL_BITS" not in env
                            and not explicit_frontier_environment(env)):
                        from .graded_permutation import GradedPermutation
                        grading = GradedPermutation.compile(graph)
                        if grading is not None and grading.full_domain:
                            grade_inventory=load_inventory() or ()
                            if grade_inventory and all(type(row.get("free_bytes")) is int
                                    and type(row.get("additional_reserve_bytes",0)) is int
                                    for row in grade_inventory):
                                available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0))
                                              for row in grade_inventory)
                                graded_structural = 8*grading.words <= available < (2*grading.domain+7)//8
                                if graded_structural:
                                    graded_reachable=grading.domain
                    if (not graded_structural and orbit is None and request.automatic and self._tune=="auto"
                            and not save_all_states and capabilities.get("ternary_permutation_pull_v1") is True
                            and "MGBFS_ORBIT_BITS" not in env and "MGBFS_DIHEDRAL_BITS" not in env
                            and not explicit_frontier_environment(env)):
                        from .ternary_permutation import TernaryPermutation
                        ternary=TernaryPermutation.compile(graph)
                        if ternary is not None and ternary.full_domain:
                            grade_inventory=load_inventory() or ()
                            if grade_inventory and all(type(row.get("free_bytes")) is int
                                    and type(row.get("additional_reserve_bytes",0)) is int for row in grade_inventory):
                                available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0))
                                              for row in grade_inventory)
                                graded_structural=4*ternary.words<=available<(2*ternary.domain+7)//8
                                if graded_structural:graded_reachable=ternary.domain
                    if (not graded_structural and orbit is None and request.automatic and self._tune=="auto"
                            and not save_all_states and capabilities.get("rolling_graded_permutation_pull_v1") is True
                            and "MGBFS_ORBIT_BITS" not in env and "MGBFS_DIHEDRAL_BITS" not in env
                            and not explicit_frontier_environment(env)):
                        from .rolling_graded_permutation import RollingGradedPermutation
                        rolling=RollingGradedPermutation.compile(graph)
                        if rolling is not None and rolling.full_domain:
                            grade_inventory=load_inventory() or ()
                            if grade_inventory and all(type(row.get("free_bytes")) is int
                                    and type(row.get("additional_reserve_bytes",0)) is int for row in grade_inventory):
                                available=sum(max(0,row["free_bytes"]-row.get("additional_reserve_bytes",0))
                                              for row in grade_inventory)
                                graded_structural=rolling.arena_bytes<=available<(2*rolling.domain+7)//8
                                if graded_structural:graded_reachable=rolling.domain
                    rotations = (rotation_execution_candidates(graph, max_seconds, preset, env)
                                 if self._tune == "auto" and not save_all_states else {})
                    excluded = preliminary.excluded
                    if orbit is not None and save_all_states:
                        excluded["dihedral_dense"] = {"status": "UNSUPPORTED_ARCHIVE"}
                        orbit = None
                    domain, certified = geometry or (None, False)
                    automatic = request.automatic

                    def host_budget(*, ceiling=512 << 20):
                        from .host_memory import inventory as host_inventory
                        available = host_inventory()["available_bytes"]
                        return mapped_hash_index_budget([("local", available)] * len(devices), ceiling=ceiling)

                    def resolve(other_preset):
                        return self._memory_policy(graph, devices, native, env, other_preset, manual,
                                                   load_inventory=load_inventory)[0]

                    cold_budget = tmpfs_budget = None
                    if automatic and cold_history_available(capabilities, env, save_all_states=save_all_states):
                        from .host_memory import (STATE_ARCHIVE_DISK_ENV, cold_history_budgets,
                                                  cold_history_inventory, tmpfs_history_budgets)

                        # The archive and history share a disk quota when all
                        # states are saved. Otherwise the worker scratch can
                        # host history independently of the result filesystem.
                        history_roots = (output.parent,) if save_all_states else (output.parent, self._pool.root)
                        coordinate_bytes = cold_history_coordinate_bytes(graph, capabilities)
                        for root in dict.fromkeys(history_roots):
                            scratch = cold_history_inventory(root)
                            if scratch is None:
                                continue
                            if save_all_states and STATE_ARCHIVE_DISK_ENV in env:
                                scratch = dict(scratch, archive_disk_limit=env[STATE_ARCHIVE_DISK_ENV])
                            budgets = cold_history_budgets(
                                [scratch] * len(devices),
                                archive_state_elements=graph.state_elements if save_all_states else None,
                                history_coordinate_bytes=coordinate_bytes,
                            )
                            if budgets:
                                cold_budget = budgets[0]
                                break
                        if not save_all_states and capabilities.get(COLD_HISTORY_TMPFS_ABI) is True:
                            scratch = cold_history_inventory("/dev/shm", medium="tmpfs")
                            budgets = tmpfs_history_budgets([scratch] * len(devices))
                            if budgets:
                                tmpfs_budget = budgets[0]

                    configurations = preliminary.compile(
                        baseline, resolve, balanced_key="current", host_budget=host_budget,
                        cold_budget=cold_budget, tmpfs_budget=tmpfs_budget, excluded=excluded,
                    )
                    phase_limit = portfolio_response_deadline(deadline, configurations, preset, env)
                    default = "current" if preset == "balanced" else "capacity_default"
                    pilot_refusal = output_contract.pilot_refusal(capabilities)
                    # The caller's deadline already bounds discovery,
                    # admission and pilots. No fixed wall time predicts a
                    # launch on a cold, cached or resident process group.
                    time_for_probe = (automatic and not prepare_registry_recovery and pilot_refusal is None
                                      and not selection_budget_expired(phase_limit))
                    geometry_arms = {}
                    probe_inventory = None
                    if (time_for_probe and len(devices) > 1 and candidate is None and orbit is None and not rotations
                            and configurations[default].memory.backend == "segmented24"
                            and not selection_budget_expired(phase_limit)):
                        probe_inventory = _cold_profile_inventory(load_inventory())
                        if probe_inventory is not None:
                            base = configurations[default]
                            base_env = launch(base.memory, capabilities, target=None, prepare_execution=True,
                                              preset_override=base.preset)
                            geometry_arms = execution_geometry_arms(
                                graph, native, base, base_env, probe_inventory, phase_limit,
                            )
                    if (prepare_registry_recovery or candidate is not None or orbit is not None or rotations or graded_structural
                            or automatic and (preset == "maxmemory" or len(configurations) > 1 or geometry_arms)
                            or "hash_index_mapped" in configurations
                            or (automatic and self._tune=="auto" and not save_all_states and candidate is None
                                and graph.action_kind=="permutation" and capabilities.get("lifted_tuple_grade_pull_v1") is True
                                and not explicit_frontier_environment(env))):
                        if probe_inventory is None:
                            probe_inventory = _cold_profile_inventory(load_inventory())
                        owner_evidence = None
                        if candidate is not None and automatic and len(devices) > 1:
                            dense_preset = preset if certified else "balanced"
                            owner_arms, owner_evidence = ranked_dense_owner_arms(
                                graph, candidate, domain, capabilities, load_inventory(),
                                [0] * len(devices), deadline=phase_limit, relative_env=env,
                            )
                            configurations.update((key, TraversalArm(arm.memory, dense_preset, arm.domain))
                                                  for key, arm in owner_arms.items())
                        configurations.update(geometry_arms)
                        geometry_by_arm = {
                            key: (arm.memory.launch_options["shards"], arm.memory.launch_options["_batch"])
                            for key, arm in geometry_arms.items()
                        }
                        dense_domains = {key: arm.rank_domain for key, arm in configurations.items()
                                         if arm.rank_domain is not None}
                        dense_recipes = {key: arm.recipe.evidence() for key, arm in configurations.items()
                                         if arm.recipe is not None}

                        from .production_selection import warm_capacity_proposal

                        warm_proposal = None
                        if time_for_probe and preset == "maxmemory" and "hash_index_mapped" in configurations:
                            warm_proposal = warm_capacity_proposal(
                                configurations, load_inventory(), save_all_states=save_all_states, env=env,
                                snapshot_budget=host_budget(ceiling=1 << 30) if save_all_states else 0,
                            )
                        prepare = {}
                        dense_first = ("ranked_dense", "ranked_dense_product")
                        for key in dict.fromkeys((*dense_first, *dense_domains, *configurations)):
                            if key not in configurations:
                                continue
                            arm = configurations[key]
                            if arm.memory.backend == "legacy":
                                excluded[key] = {"status": "LEGACY_EXECUTION_PREFLIGHT_UNAVAILABLE"}
                                continue
                            prepare[key] = lambda arm=arm: launch(
                                arm.memory, capabilities, target=None, prepare_execution=True, preset_override=arm.preset,
                            )
                        if warm_proposal is not None:
                            proposal = warm_proposal[0]
                            prepare[proposal.recipe.candidate] = lambda: launch(
                                proposal.memory, capabilities, target=None, prepare_execution=True,
                                preset_override=proposal.preset,
                            )
                        if orbit is not None:
                            try:
                                orbit = admit_frontier(graph, native, env, devices, orbit,
                                                       load_inventory(), deadline=phase_limit,
                                                       v2_available=capabilities.get("dihedral_frontier_v2") is True,
                                                       memory_preset=preset,
                                                       dihedral_modes=capabilities.get("dihedral_frontier_arena_modes", 0))
                            except (FrontierUnavailable, ProfileBudgetExpired, subprocess.TimeoutExpired) as error:
                                excluded["dihedral_dense"] = {
                                    "status": "NATIVE_ADMISSION_REFUSED" if isinstance(error, FrontierUnavailable)
                                    else "ADMISSION_UNVERIFIED", "reason": str(error),
                                }
                                orbit = None
                        # On cold workers, a separate NCCL calibration and rehearsal
                        # can cost more than the entire small export. Admit the
                        # reference alone only when every edge has been checked.
                        reference_prefix = cold_selection = None
                        single_export = False
                        admitted, generic_exclusions = {}, {}
                        remaining = prepare
                        if (allow_selected_only and time_for_probe and save_all_states
                                and max_seconds in (None, 0) and not self._execution_profiles
                                and not certified and not rotations and orbit is None
                                and "current" in prepare and baseline.backend == "segmented24"
                                and len(devices) > 1 and len(prepare) > 1 and probe_inventory
                                and all(row.get("nccl_warmed") is False for row in probe_inventory)
                                and not selection_budget_expired(phase_limit)):
                            from .execution_selection import fully_enumerated, startup_prefix

                            reference_prefix = startup_prefix(graph, phase_limit)
                            if fully_enumerated(graph, reference_prefix):
                                settings = prepare["current"]()
                                if settings.get("MGBFS_SEGMENT_EXACT_EXCHANGE") == "1" and not settings.get(_PACKET_ADDR):
                                    cold_selection = generic_session.owner_pilot_selection(
                                        native, devices, settings, load_inventory(), warmed=False,
                                    )
                                if cold_selection:
                                    admitted, generic_exclusions = preflight_execution_candidates(
                                        graph, native, {"current": prepare["current"]}, load_inventory(), phase_limit,
                                    )
                                    single_export = admitted.get("current") is True
                                    remaining = {key: f for key, f in prepare.items() if key != "current"}
                        reference_storage = {}
                        if not single_export:
                            preflight_options = {"geometry_by_arm": geometry_by_arm} if geometry_by_arm else {}
                            # The graph-plan pass already has the real HASH row width and all devices.
                            # No extra admission or allocation is needed for this upper bound.
                            if (time_for_probe and not save_all_states and self._tune == "auto" and (dense_recipes or rotations)
                                    and registry is None and not explicit_frontier_environment(env)
                                    and "current" in remaining and configurations["current"].memory.backend == "segmented24"
                                    and (preset == "balanced" or capabilities.get("graph_profile_hash_footprint_v1") is True)
                                    and all(row.get("total_bytes") for row in load_inventory())):
                                preflight_options["reference_storage"] = reference_storage
                            other, rejections = preflight_execution_candidates(
                                graph, native, remaining, load_inventory(), phase_limit, **preflight_options,
                            )
                            admitted.update(other)
                            generic_exclusions.update(rejections)
                        if warm_proposal is not None and admitted.pop(warm_proposal[0].recipe.candidate, None) is not True:
                            warm_proposal = None
                        excluded.update(generic_exclusions)

                        candidates = [key for key in configurations if admitted.get(key)]
                        orbit_requests = {}
                        orbit_placements = {}
                        if orbit is not None:
                            orbit, decoded_rank_edit = dihedral_rank_edit_requests(orbit,capabilities,env)
                            orbit_requests["dihedral_dense"] = orbit
                            if orbit.get("dihedral_abi") == 2:
                                for variant in dihedral_storage_candidates(
                                        graph, native, env, devices, orbit, load_inventory(),
                                        capabilities.get("dihedral_frontier_arena_modes", 0) or 0, phase_limit):
                                    orbit_requests[f'dihedral_dense_{variant["dihedral_bits"]}bit'] = variant
                            if decoded_rank_edit is not None:
                                orbit_requests["dihedral_dense_decoded"] = decoded_rank_edit
                            grouped=dihedral_conjugate_candidate(orbit,capabilities,env,load_inventory())
                            if grouped is not None:
                                orbit_requests["dihedral_dense_conjugate"] = grouped
                        orbit_requests.update(rotations)
                        # Capacity-only recovery: only when ordinary admission
                        # has refused the default and no alternate exact arm
                        # is admitted. A full-domain pull is not a cheap speed
                        # probe merely because its bitmap is small.
                        if (automatic and self._tune == "auto" and not save_all_states
                                and admitted.get(default) is False and not candidates and not orbit_requests
                                and not selection_budget_expired(phase_limit)):
                            from ._topspin import graded_permutation_capacity_request
                            graded = graded_permutation_capacity_request(
                                graph, max_seconds, capabilities, env, devices, load_inventory(),
                                reachable=graded_reachable, deadline=phase_limit)
                            if graded is not None:
                                orbit_requests["graded_permutation_dense"] = graded
                            else:
                                from ._topspin import ternary_permutation_capacity_request
                                ternary=ternary_permutation_capacity_request(
                                    graph,max_seconds,capabilities,env,devices,load_inventory(),
                                    reachable=graded_reachable,deadline=phase_limit,native=native)
                                if ternary is not None:
                                    orbit_requests["ternary_permutation_dense"]=ternary
                                else:
                                    from ._topspin import graded_affine_capacity_request
                                    affine_grade=graded_affine_capacity_request(graph,max_seconds,capabilities,env,
                                        devices,load_inventory(),deadline=phase_limit)
                                    if affine_grade is not None:orbit_requests[affine_grade["orbit_kind"]+"_dense"]=affine_grade
                                    else:
                                        from ._topspin import rolling_graded_permutation_capacity_request
                                        rolling=rolling_graded_permutation_capacity_request(graph,max_seconds,
                                            capabilities,env,devices,load_inventory(),reachable=graded_reachable,deadline=phase_limit)
                                        if rolling is not None:orbit_requests["rolling_graded_permutation_dense"]=rolling
                                        else:
                                            from ._topspin import lifted_tuple_grade_capacity_request
                                            lifted=lifted_tuple_grade_capacity_request(graph,max_seconds,capabilities,env,
                                                devices,load_inventory(),deadline=phase_limit)
                                            if lifted is not None:orbit_requests["lifted_tuple_grade_dense"]=lifted
                        # Dihedral frontiers passed their own live ABI/memory admission;
                        # rotation descriptors still require execution comparison.
                        admitted.update({key: True for key in orbit_requests if key not in rotations})
                        candidates.extend(orbit_requests)
                        fallback, safe_fallback = choose_traversal_fallback(
                            configurations, admitted, candidates, rotations, default=default, balanced_key="current",
                            certified_dense=certified, excluded=excluded,
                        )
                        from ._topspin import admitted_live_domains, order_live_arenas
                        live_domains = order_live_arenas(admitted_live_domains(candidates, orbit_requests),
                                                         orbit_requests)
                        candidates = order_execution_candidates(candidates, rotations, preset=preset,
                                                                live_domains=live_domains)
                        candidates = prioritize_dihedral_capacity(candidates, orbit_requests, preset, env)
                        selected = fallback
                        compact_geometry = None
                        if (single_export or len(candidates) > 1) and time_for_probe and time.monotonic() < phase_limit:
                            pilot_attempted = True
                            compact_group = compact_hash_pilot_group(candidates)
                            if (preset == "balanced" and len(compact_group) > 1
                                    and capabilities.get('graph_segmented_owner_pin_v1') is True):
                                compact_geometry = compact_hash_group_geometry(
                                    graph, native, {key: prepare[key]() for key in compact_group},
                                    probe_inventory, phase_limit,
                                )

                            def apply_compact_geometry(memory):
                                shared = compact_geometry
                                options = dict(
                                    memory.launch_options, shards=shared['shards'], _batch=shared['batch'],
                                    _segmented_owner_weights=shared['owner_weights'],
                                )
                                if shared.get('segment_rows') is not None:
                                    options['segment_rows'] = shared['segment_rows']
                                return replace(memory, launch_options=options)

                            if single_export:
                                resident_arms = ("current",)
                            elif save_all_states:
                                resident_arms = ("current", "hash_generator_reduced")
                                varying_setting = "MGBFS_SEGMENT_REDUCE_GENERATORS"
                            else:
                                resident_arms = (DENSE_MIXED_INTERVAL_CONTROL, DENSE_MIXED_INTERVAL_ARM)
                                varying_setting = MIXED_INTERVAL_ENV
                            pilot_selection = cold_selection if single_export else None
                            pilot_used = False
                            first_probe_pending = True
                            footprint_group = None
                            # Prices never cross requests or implementation arms.
                            profile_observations = {}
                            pilot_timing = []

                            def resident_setup(key, end, depth):
                                nonlocal pilot_selection, resident_inventory

                                # Reuse an idle, already calibrated exact-exchange group.
                                # Keep the later coordinate cohort's selection independent.
                                if (first_probe_pending and key == "current"
                                        and (allow_selected_only or (preset == "maxmemory" and registry is None
                                                                     and not explicit_frontier_environment(env)))
                                        and retain_counts and len(devices) > 1 and resident_inventory
                                        and len(resident_inventory) == len(devices)
                                        and all(row.get("nccl_warmed") is True for row in resident_inventory)
                                        and configurations[key].memory.backend == "segmented24"
                                        and not selection_budget_expired(end)):
                                    settings = prepare[key]()
                                    if (not settings.get(_PACKET_ADDR)
                                            and settings.get("MGBFS_SEGMENT_EXACT_EXCHANGE") == "1"):
                                        group = generic_session.owner_pilot_selection(
                                            native, devices, settings, resident_inventory, warmed=True)
                                        if group:
                                            pilot, fresh = resident_inventory_for(group, settings, end, require_warm=True)
                                            return replace(pilot, exact_counts=True), fresh

                                # A complete first archive may become the public result.
                                # Use the session's idle ranks so the next request inherits
                                # their communicator. A domain bound is not a depth proof.
                                # The archive generation pair must see the same
                                # communicator state. A cold preflight on only the
                                # first side would charge the control alone.
                                if (first_probe_pending and not single_export and key == "current"
                                        and not (preset == "balanced" and all(
                                            arm in candidates for arm in resident_arms))
                                        and allow_selected_only and save_all_states and not safe_fallback
                                        and len(devices) > 1 and admitted.get(key) is True
                                        and configurations[key].memory.backend == "segmented24"
                                        and resident_inventory and not selection_budget_expired(end)):
                                    from .execution_selection import _small_action_screen

                                    settings = prepare[key]()
                                    warmed = resident_inventory[0].get("nccl_warmed")
                                    if (warmed is False and not settings.get(_PACKET_ADDR)
                                            and settings.get("MGBFS_SEGMENT_EXACT_EXCHANGE") == "1"
                                            and len(resident_inventory) == len(devices)
                                            and _small_action_screen(graph, archive=True,
                                                                     inventory=resident_inventory)):
                                        group = generic_session.owner_pilot_selection(
                                            native, devices, settings, resident_inventory, warmed=warmed)
                                        if group:
                                            from .nccl_preflight import prepare as preflight
                                            from .nccl_preflight import bind_communication_group

                                            # For a bounded domain the first archived trial can
                                            # exercise the actual exchange under the cold reserve.
                                            # Leave competitors and the normal completion checks intact.
                                            from .execution_selection import _cold_archive_probe
                                            if (_cold_archive_probe(graph, resident_inventory, depth)
                                                    and self._tune == "auto" and max_seconds in (None, 0)):
                                                pilot, fresh = resident_inventory_for(
                                                    group, settings, end, require_warm=False)
                                                if _cold_archive_probe(graph, fresh, depth):
                                                    resident_inventory = fresh
                                                    return replace(pilot, cold_archive_probe_depth=depth), fresh

                                            # Calibrate before this group holds a large arena.
                                            # The prefix is a real graph launch on these ranks.
                                            probe_settings = dict(settings)
                                            for limit in ("MGBFS_SEGMENT_MAX_RANK_STATES",
                                                          "MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES",
                                                          "MGBFS_SEGMENT_HASH_HOST_BYTES",
                                                          "MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES"):
                                                probe_settings.pop(limit, None)
                                            _, proof = preflight(native, devices, probe_settings,
                                                                 str(public_output) + "-pilot", graph, end=end)
                                            pilot, fresh = resident_inventory_for(
                                                group, settings, end, require_warm=True)
                                            bind_communication_group(self._pool)
                                            resident_inventory = fresh
                                            return replace(pilot, archive_preflight=proof), fresh

                                # A stand-alone first probe can return the complete
                                # result. Borrow the existing communicator without
                                # replacing the pinned selection for later cohorts.
                                direct_export = (save_all_states and self._tune == "auto" and not safe_fallback
                                                 and admitted.get("current") is True
                                                 and capabilities.get("bitmap_dense_product_archive_v1") is True)
                                if (first_probe_pending and allow_selected_only and (retain_counts or direct_export)
                                        and len(devices) > 1 and key in prepare and key != fallback
                                        and fallback == "current" and preset == "balanced"):
                                    from .execution_selection import _direct_counts_arm

                                    if _direct_counts_arm(key) and configurations[key].memory.backend == "permutation_bitmap":
                                        launch_env = prepare[key]()
                                        group = generic_session.owner_pilot_selection(
                                            native, devices, launch_env, resident_inventory,
                                        ) if launch_env.get(_PACKET_ADDR) else None
                                        if group:
                                            return resident_inventory_for(group, launch_env, end, require_warm=True,
                                                                          direct_archive=direct_export)
                                if (key not in resident_arms or preset != "balanced"
                                        or not all(arm in candidates for arm in resident_arms)):
                                    return None, probe_inventory
                                if pilot_selection is None:
                                    pair = [prepare[arm]() for arm in resident_arms]
                                    # Fix the worker settings across arms apart from the measured feature.
                                    scoped = [{name: value for name, value in settings.items() if name != varying_setting}
                                              for settings in pair]
                                    pilot_selection = False
                                    if save_all_states:
                                        # The archive cohort borrows an already certified exact-exchange group.
                                        compatible = (
                                            len(devices) > 1 and not scoped[0].get(_PACKET_ADDR)
                                            and scoped[0].get("MGBFS_SEGMENT_EXACT_EXCHANGE") == "1"
                                            and all(configurations[arm].memory.backend == "segmented24"
                                                    for arm in resident_arms)
                                            and pair[0].get(varying_setting) in (None, "0")
                                            and pair[1].get(varying_setting) == "1"
                                        )
                                    else:
                                        compatible = bool(scoped[0].get(_PACKET_ADDR))
                                    if scoped[0] == scoped[1] and compatible:
                                        live = resident_inventory if pilot_used else load_inventory()
                                        warmed = live[0].get("nccl_warmed") if live else None
                                        if type(warmed) is bool and (warmed or not save_all_states):
                                            pilot_selection = generic_session.owner_pilot_selection(
                                                native, devices, scoped[0], live, warmed=warmed,
                                            ) or False
                                if pilot_selection is False:
                                    return None, probe_inventory
                                if not pilot_selection:
                                    raise FrontierUnavailable("EXECUTION_RESIDENT_PILOT_GROUP_RETIRED")
                                return resident_inventory_for(
                                    pilot_selection, prepare[key](), end,
                                    require_warm=pilot_used or (save_all_states and not single_export),
                                )

                            def resident_inventory_for(group, launch_env, end, *, require_warm, direct_archive=False):
                                from .owner_layout import _ResidentOwnerPilot
                                from .pilot_timing import ensure_time

                                end = min(end, phase_limit)
                                ensure_time(end, time.monotonic())
                                fresh = generic_session.read_owner_pilot_inventory(
                                    group, launch_env, end, release_storage=pilot_used,
                                )
                                warmed = fresh[0].get("nccl_warmed") if fresh else None
                                if (type(warmed) is not bool or require_warm and not warmed or single_export and warmed
                                        or generic_session.owner_pilot_selection(
                                            native, devices, launch_env, fresh, warmed=warmed,
                                        ) != group):
                                    raise FrontierUnavailable("EXECUTION_RESIDENT_PILOT_GROUP_UNAVAILABLE")
                                # A live inventory reply prices the current control
                                # channel. At actual admission the launcher also knows
                                # the physical rank plans and any matched return costs.
                                ensure_time(end, time.monotonic())
                                return _ResidentOwnerPilot(
                                    None, group, end, phase_limit, communicator_warm=warmed,
                                    save_all_states=save_all_states,
                                    enumerated_archive_depth=len(reference_prefix["layer_sizes"]) if single_export else None,
                                    direct_archive=direct_archive,
                                ), fresh

                            first_archive = save_all_states and self._tune == "auto"

                            def probe(key, target, depth, end, *, live_budget=None, hash_row_ceiling=None,
                                      route_batch=None, isolated_capacity_ceiling=None):
                                nonlocal pilot_selection, pilot_used, first_archive, first_probe_pending, footprint_group
                                end = min(end, phase_limit)
                                if selection_budget_expired(end):
                                    raise ProfileBudgetExpired("AUTOTUNE_STARTUP_DEADLINE")
                                sample_archive, first_archive = first_archive, False
                                sampler = (sample_local_peak(devices, env)
                                           if preset == "maxmemory" or sample_archive else nullcontext({}))
                                with sampler as measured:
                                    if key in orbit_requests:
                                        first_probe_pending = False
                                        actual = orbit_traverse(graph, target, native, env, orbit_placements.get(key, devices),
                                                                dict(orbit_requests[key], max_seconds=None,
                                                                     pilot_layers=depth + 1, live_budget=live_budget),
                                                                pilot_deadline=end)
                                        if key in orbit_placements and tuple(actual.get("devices", ())) != orbit_placements[key]:
                                            raise RuntimeError("ORBIT_PILOT_PLACEMENT_MISMATCH")
                                        # Legacy dihedral V2 stops on commit. The profiled
                                        # orbit ABI already reports PROFILE_LAYER_LIMIT.
                                        if (actual.get("backend") == "dihedral_dense_frontier"
                                                and actual.get("status") == "INCOMPLETE"
                                                and actual.get("reason") == "LAYER_CAPACITY_LIMIT"
                                                and len(actual["layer_sizes"]) == depth + 1
                                                and actual.get("graph_digest") == graph.digest()):
                                            actual["native_stop_reason"] = actual["reason"]
                                            actual["reason"] = "PROFILE_LAYER_LIMIT"
                                    else:
                                        arm = configurations[key]
                                        memory = arm.memory
                                        if compact_geometry is not None and key in compact_geometry['arms']:
                                            memory = apply_compact_geometry(memory)
                                        if route_batch is not None:
                                            if (hash_row_ceiling is None or not allow_selected_only or manual
                                                    or memory.backend != "permutation_bitmap"
                                                    or any(k in memory.launch_options for k in ("_batch", "queue_capacity"))):
                                                raise FrontierUnavailable("EXPLICIT_OR_UNSUPPORTED_ROUTE_GEOMETRY")
                                            memory = replace(memory, launch_options=dict(
                                                memory.launch_options, _batch=route_batch))
                                        try:
                                            # Price and replay a committed prefix on the exact same
                                            # group. A cold second launch would confound the map and
                                            # queue comparison and invalidate the measured startup price.
                                            if hash_row_ceiling is not None and footprint_group is not None:
                                                if footprint_group is False:
                                                    resident, arm_inventory = None, probe_inventory
                                                else:
                                                    settings = prepare[key]()
                                                    if generic_session.owner_pilot_selection(
                                                            native, devices, settings, resident_inventory,
                                                    ) != footprint_group:
                                                        raise FrontierUnavailable("FOOTPRINT_WORKERS_CHANGED")
                                                    resident, arm_inventory = resident_inventory_for(
                                                        footprint_group, settings, end, require_warm=True)
                                            else:
                                                resident, arm_inventory = resident_setup(key, end, depth)
                                                if isolated_capacity_ceiling is not None and resident is not None:
                                                    hash_row_ceiling = isolated_capacity_ceiling
                                                if hash_row_ceiling is not None:
                                                    footprint_group = resident.selection if resident else False
                                        finally:
                                            first_probe_pending = False
                                        soft_profile_deadline = (
                                            resident is None and not save_all_states
                                            and memory.backend in ("segmented24", "permutation_bitmap")
                                            and capabilities.get("graph_profile_soft_deadline_v1") is True
                                        )
                                        try:
                                            actual = launch(memory, capabilities, target=target, phase_end=end,
                                                            probe_depth=depth, probe_inventory=arm_inventory,
                                                            preset_override=arm.preset, resident_pilot=resident,
                                                            soft_profile_deadline=soft_profile_deadline,
                                                            hash_row_ceiling=hash_row_ceiling,
                                                            profile_observations=profile_observations.setdefault(key, {}))
                                            if "pilot_timing" in actual:
                                                pilot_timing.append(dict(actual["pilot_timing"], candidate=key))
                                        except NativeGraphAdmissionError as error:
                                            if resident is not None:
                                                if self._pool.poisoned:
                                                    raise RuntimeError("EXECUTION_RESIDENT_PILOT_GROUP_UNHEALTHY") from error
                                                if error.drained_rank_output is not None:
                                                    # This generation is gone. Do not score the other arm with
                                                    # different processes after a certified preseed refusal.
                                                    pilot_selection = ()
                                            raise
                                        pilot_used = pilot_used or resident is not None
                                        if resident is not None and getattr(resident, "archive_preflight", None):
                                            actual["communication_preflight"] = resident.archive_preflight
                                        requested = geometry_by_arm.get(key)
                                        if requested is not None and not _execution_geometry_matches(
                                            actual, requested, len(devices),
                                        ):
                                            raise NativeGraphAdmissionError("EXECUTION_REQUESTED_GEOMETRY_MISMATCH")
                                        if key in HASH_DEDUP_ARMS:
                                            check_hash_dedup_receipt(actual, arm.memory.strategy)
                                        if save_all_states:
                                            actual["layer_committed_seconds"] = actual.get(
                                                "archive_layer_committed_seconds",
                                            )
                                if (sample_archive or preset == "maxmemory" and (key == "current" or key in orbit_requests)) and (
                                        measured.get("samples") and not measured.get("error")):
                                    actual["production_gpu_memory"] = {
                                        **measured, "measurement_window": "completed_local_pilot",
                                    }
                                # A first maxmemory trial may supply the final archive
                                # or take part in a normal comparison. Keep both scopes.
                                if (not sample_archive or preset == "maxmemory") and (
                                        measured.get("samples", 0) >= 3 and not measured.get("error")):
                                    from .gpu_memory import physical_work_identity

                                    actual["physical_peak_bytes_by_rank"] = measured["peak_bytes_by_rank"]
                                    actual["physical_baseline_bytes_by_rank"] = measured["baseline_bytes_by_rank"]
                                    actual["physical_peak_scope"] = measured["scope"]
                                    actual["physical_devices_by_rank"] = measured["pci_bus_ids_by_rank"]
                                    actual["physical_work_identity"] = physical_work_identity(
                                        graph.digest(), actual, save_all_states=save_all_states,
                                    )
                                if retain_counts and key in orbit_requests and (preset == "balanced" or live_budget):
                                    from ._topspin import _LAYER_CAPACITY

                                    if depth == _LAYER_CAPACITY - 1:
                                        local_pilot.capture_capacity(graph, key, target, actual, fixed_completion=True)
                                        return actual
                                if preset == "maxmemory" and retain_counts:
                                    local_pilot.capture_capacity(graph, key, target, actual)
                                if preset == "balanced" and not save_all_states:
                                    local_pilot.capture(key, target, actual, layout_graph=(
                                        graph if self._tune == "auto" and request.automatic else None
                                    ))
                                return actual

                            # Actual dispatch boundary. A library call has no
                            # external rank launcher to amortize or pay for.
                            probe.launch_paths = {k: ("library" if k in orbit_requests else "rank_workers")
                                                  for k in candidates}
                            probe.soft_capacity_checkpoint = (
                                capabilities.get("graph_profile_soft_deadline_v1") is True)
                            probe.live_domains = live_domains
                            # Optional pricing only. No live admission or capacity proof.
                            if "MGBFS_ORBIT_BITS" not in env and "MGBFS_ORBIT_DIRECT_STEPS" not in env:
                                probe.rotation_choices = rotations
                            pilot_directory = archive_directory
                            retain_counts = (self._tune == "auto" and not save_all_states
                                             and request.automatic and not safe_fallback and admitted.get("current") is True)
                            counts_callback = None
                            if retain_counts:
                                counts_callback = (local_pilot.capture_counts if preset == "maxmemory"
                                                   else local_pilot.confirm_direct_counts)
                            if (preset == "balanced" and not save_all_states) or retain_counts:
                                # Keep promotion a rename, including when TEMP is on another volume.
                                output.parent.mkdir(parents=True, exist_ok=True)
                                pilot_directory = output.parent
                            orbit_recipes = tuple(
                                (key, json.dumps({field: value for field, value in request.items()
                                                  if field != "max_seconds"}, sort_keys=True))
                                for key, request in orbit_requests.items() if key in candidates
                            )
                            catalog, recipes = _execution_catalog_identity(configurations, candidates, geometry_arms)
                            live = load_inventory()
                            hardware = _execution_hardware(live)
                            # The deadline controls how many arms and layers a pilot can cover.
                            if request_identity is None:
                                request_identity = local_request_identity(
                                    request, self._pool.worker_identity(native, devices, env),
                                    _configuration_digest(env), startup_budget,
                                )
                            identity = (request_identity, hardware, catalog, recipes, orbit_recipes, archive_filesystem)

                            cached_geometry_restored = False
                            cached_native_plan = None
                            pressure_change = None

                            def cached_execution(key):
                                nonlocal live, inventory, cached_geometry_restored, cached_native_plan, pressure_change
                                if key is None:
                                    execution_cache_decision.update(status="MISS", reason="ARCHIVE_FILESYSTEM_IDENTITY_UNAVAILABLE")
                                    return None
                                archive_context = None
                                saved = self._execution_profiles.get(key)
                                if saved is None:
                                    execution_cache_decision.update(status="MISS", reason="REQUEST_IDENTITY_NOT_FOUND",
                                                                    existing_profiles=len(self._execution_profiles))
                                if saved is not None and save_all_states:
                                    archive_context = _archive_cache_context(saved, archive_directory, capabilities)
                                    if archive_context is None:
                                        self._execution_profiles.pop(key, None)
                                        execution_cache_decision.update(status="MISS", reason="ARCHIVE_DISK_RESERVE_REFUSED")
                                        return None
                                if saved is not None:
                                    live = startup_control(self._live_inventory, native, devices, env)
                                    inventory = live
                                    pressure_change = cache_pressure_policy(
                                        saved.get("_execution_cache_pressure"), execution_pressure(live), preset,
                                        recovered=saved.get("recovery_profile") is not None,
                                        completed=saved.get("_execution_cache_completed"))
                                    if pressure_change == "REFUSE":
                                        self._execution_profiles.pop(key, None)
                                        execution_cache_decision.update(status="MISS", reason="MEMORY_PRESSURE_CHANGED")
                                        return None
                                    selected = saved["selected"]
                                    arm = configurations.get(selected)
                                    restored = False
                                    configure = prepare.get(selected)
                                    if saved.get("recovery_profile") is not None:
                                        from .recovery_profile import recovery_arm

                                        arm = recovery_arm(saved["recovery_profile"], configurations, admitted,
                                                           world=len(devices), env=env, save_all_states=save_all_states)
                                        if arm is not None and arm is not configurations.get(selected):
                                            restored = True
                                            configure = lambda arm=arm: launch(
                                                arm.memory, capabilities, target=None, prepare_execution=True,
                                                preset_override=arm.preset,
                                            )
                                    elif arm is None:
                                        previous = saved.get("_execution_cache_geometry_arm")
                                        compatible = (previous is not None and any(
                                            admitted.get(name) is True
                                            and _geometry_family_identity(previous) == _geometry_family_identity(template)
                                            for name, template in geometry_arms.items()
                                        ))
                                        if compatible:
                                            arm = deepcopy(previous)
                                            restored = True
                                            configure = lambda arm=arm: launch(
                                                arm.memory, capabilities, target=None, prepare_execution=True,
                                                preset_override=arm.preset,
                                            )
                                    if (arm is None or (not restored and admitted.get(selected) is not True)
                                            or _execution_hardware(live) != hardware
                                            or saved.get("_execution_cache_arm") != _execution_arm_identity(arm)):
                                        self._execution_profiles.pop(key, None)
                                        execution_cache_decision.update(status="MISS", reason="SELECTED_RECIPE_OR_HARDWARE_CHANGED")
                                        return None
                                    cached_native_plan = _readmit_cached_execution(
                                        graph, native, configure, live, phase_limit,
                                        saved.get("_execution_cache_geometry"), execution_cache_decision,
                                        archive_context=archive_context,
                                    )
                                    if cached_native_plan is None:
                                        self._execution_profiles.pop(key, None)
                                        return None
                                    if saved.get("recovery_profile") is not None:
                                        execution_cache_decision.update(
                                            status="HIT", reason="RECOVERY_RECIPE_READMITTED",
                                            admission=execution_cache_decision.get("reason"),
                                        )
                                    if restored:
                                        # Only the successful exact native check admits the
                                        # saved arm. It never changes this call's pilot set.
                                        configurations[selected] = arm
                                        prepare[selected] = configure
                                        admitted[selected] = True
                                        cached_geometry_restored = True
                                return saved

                            execution_cache_key = (None if save_all_states and archive_filesystem is None else identity)
                            saved = cached_execution(execution_cache_key)
                            execution_cache_pressure = execution_pressure(live)
                            resident_inventory = live
                            if saved is None and not handoff:
                                startup_control(self._pool.release_memory)
                                if any(row.get("cached_reusable_bytes") or row.get("pool_reusable_bytes")
                                       for row in live):
                                    resident_inventory = startup_control(self._live_inventory, native, devices, env)
                                    probe_inventory = _cold_profile_inventory(resident_inventory)
                            # Isolated hash trials need a fresh communicator. Keep
                            # live profile hits and resident comparisons ahead of
                            # either admission-only plan on the existing workers.
                            warm_reference = warm_hash = warm_coordinates = None
                            joint_choice = None
                            if (saved is None and warm_proposal is not None and save_all_states
                                    and automatic and self._tune == "auto" and registry is None
                                    and not orbit_requests and not prepare_registry_recovery
                                    and not selection_budget_expired(phase_limit)):
                                from .production_selection import resident_archive_choice

                                joint_choice = resident_archive_choice(
                                    configurations, admitted, resident_inventory, candidates, excluded, env,
                                    native=native, devices=devices, prepare=prepare, proposal=warm_proposal,
                                    host_budget=host_budget,
                                )
                            if (joint_choice is None and saved is None and allow_selected_only
                                    and default == fallback == "current" and admitted.get("current") is True
                                    and baseline.backend == "segmented24" and "current" in prepare
                                    and not orbit_requests and not any(k in dense_domains for k in candidates)
                                    and not selection_budget_expired(phase_limit)):
                                from .production_selection import resident_reference

                                warm_reference = resident_reference(
                                    resident_inventory, native, devices, prepare["current"],
                                )
                            elif (saved is None and (preset == "maxmemory" or allow_selected_only)
                                  and automatic and self._tune == "auto"
                                  and registry is None and not orbit_requests
                                  and warm_proposal is None and not selection_budget_expired(phase_limit)):
                                from .production_selection import resident_coordinate_plan, resident_hash_plan

                                dense_choice = resident_coordinate_plan(
                                    configurations, admitted, resident_inventory, native=native, devices=devices,
                                    prepare=prepare, deadline=phase_limit, save_all_states=save_all_states, preset=preset,
                                )
                                if dense_choice is not None:
                                    warm_reference, warm_coordinates = dense_choice
                                elif preset == "maxmemory":
                                    proposal = resident_hash_plan(
                                        graph, configurations, admitted, resident_inventory,
                                        native=native, devices=devices, env=env, host_budget=host_budget,
                                        deadline=phase_limit, excluded=excluded, save_all_states=save_all_states,
                                        prepare=lambda arm: launch(arm.memory, capabilities, target=None,
                                                                   prepare_execution=True, preset_override=arm.preset),
                                    )
                                    if proposal is not None:
                                        warm_arm, warm_reference, warm_hash = proposal
                                        placement = warm_hash.get("deferred_candidate", warm_hash["candidate"])
                                        configurations[placement] = warm_arm
                            if joint_choice is not None:
                                selected = joint_choice["selected"]
                                execution_selection = joint_choice["evidence"]
                                execution_cache_pressure = execution_pressure(resident_inventory)
                            elif warm_reference:
                                execution_cache_key = None
                                execution_selection = dict(
                                    status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED",
                                    selected=(warm_coordinates or warm_hash or {"candidate": "current"})["candidate"],
                                    candidates=candidates, excluded=excluded, attempts=[],
                                    pilot_skip_reason=("ISOLATED_ARCHIVE_LOW_HEADROOM"
                                                       if "isolated_archive_margin_bytes" in warm_reference[0]
                                                       else "COLD_COMMUNICATOR_RESERVE_EXCEEDS_FREE_MEMORY"),
                                    resident_admission_by_rank=warm_reference,
                                )
                                if warm_hash:
                                    execution_selection["resident_hash_plan"] = warm_hash
                                    execution_selection["public_balanced_slowdown_status"] = "UNVERIFIED"
                                if warm_coordinates:
                                    from .execution_selection import startup_prefix

                                    execution_selection["cpu_prefix"] = reference_prefix or startup_prefix(
                                        graph, phase_limit)
                                    execution_selection["resident_coordinate_plan"] = warm_coordinates
                                    if preset == "maxmemory":
                                        execution_selection["public_balanced_slowdown_status"] = "UNVERIFIED"
                            elif saved is None:
                                # Compare placement as an intervention on the same admitted
                                # fixed-arena program. Discovery is inside the caller deadline.
                                # Keep the old plan and the ordinary exact fallback available.
                                if ((live_domains or rotations) and retain_counts and preset == "balanced"
                                        and self._devices is None
                                        and (self._gpus is None or self._gpus == len(devices)
                                             < getattr(self, "_visible_count", 0))
                                        and not self._executable and not env.get("MGBFS_EXECUTABLE")
                                        and not explicit_frontier_environment(env)
                                        and not selection_budget_expired(phase_limit)):
                                    from ._topspin import arena_count_proposals, rotation_placement_bytes

                                    # Placement is an independent choice for every admitted program.
                                    # Reuse discovery only for identical ordered capacity demands.
                                    discovered = {}
                                    placement_sources = {}

                                    def peer_snapshot():
                                        from .gpu_memory import discover_arena_peers
                                        if "peers" not in discovered:
                                            discovered["peers"] = discover_arena_peers(devices, env, phase_limit)
                                        return discovered["peers"]

                                    for source in tuple(candidates):
                                        if source not in live_domains and source not in rotations:
                                            continue
                                        if selection_budget_expired(phase_limit):
                                            break
                                        spec = orbit_requests[source]
                                        if self._gpus is None:
                                            alternatives = arena_count_proposals(
                                                spec, devices, live, peer_snapshot=peer_snapshot,
                                                expired=lambda: selection_budget_expired(phase_limit))
                                        else:
                                            need = (spec["guarded_minimum_bytes_by_rank"] if source in live_domains
                                                    else rotation_placement_bytes(spec, len(devices)))
                                            if not need:
                                                continue
                                            demand = tuple(need)
                                            if demand not in discovered:
                                                discovered[demand] = self._arena_groups(
                                                    native, env, devices, demand, live, phase_limit)
                                            alternatives = ((group, spec) for group in discovered[demand])
                                        for placement, program in alternatives:
                                            if selection_budget_expired(phase_limit):
                                                break
                                            key = source + f"_placement_{len(placement)}"
                                            if self._gpus is not None or key in orbit_placements:
                                                key += "_device_" + "_".join(map(str, placement))
                                            placement_sources[key] = source
                                            orbit_placements[key] = placement
                                            orbit_requests[key] = program
                                            if source in live_domains:
                                                live_domains[key] = live_domains[source]
                                            probe.launch_paths[key] = "library"
                                            admitted[key] = True
                                    if orbit_placements:
                                        candidates = [*candidates, *orbit_placements]
                                        # No rate transfer across devices, even for identical programs.
                                        probe.placement_sources = placement_sources
                                        probe.placement_peers = peer_snapshot
                                        probe.placement_programs = {k: orbit_requests[k] for k in placement_sources}
                                        probe.live_rotations = {k: orbit_requests[k] for k, source in placement_sources.items()
                                                                if source in rotations}
                                        probe.cost_groups = {
                                            name: (path, orbit_placements.get(name, devices))
                                            for name, path in probe.launch_paths.items()
                                        }
                                        # The existing cache binds the original worker group.
                                        execution_cache_key = None
                                selected, execution_selection = choose_execution(
                                    graph, candidates, preset, phase_limit, probe, fallback=fallback,
                                    **({"orbit_bounds": orbit_bounds} if orbit_bounds else {}),
                                    dense_domains=dense_domains, dense_recipes=dense_recipes,
                                    excluded=excluded,
                                    admitted_fallback=safe_fallback, pilot_directory=pilot_directory,
                                    capture_archive=local_pilot.capture_archive if self._tune == "auto" else None,
                                    capture_counts=counts_callback,
                                    retained_counts=local_pilot.can_publish_counts if retain_counts else None,
                                    capacity_inventory=live,
                                    reference_storage=reference_storage if retain_counts else None,
                                    hash_stop_supported=capabilities.get("graph_profile_hash_footprint_v1") is True,
                                    allow_route_batch=allow_selected_only and retain_counts and not manual,
                                    fixed_orbits=(tuple(orbit_requests) if retain_counts else ()),
                                    direct_enumerated=request.automatic and admitted.get("current") is True,
                                    reference_prefix=reference_prefix,
                                    adaptive_layout_screen=self._tune == "auto",
                                    save_all_states=save_all_states,
                                )
                                if orbit_placements:
                                    execution_selection["arena_placements"] = {
                                        **{k: list(devices) for k in placement_sources.values()},
                                        **{k: list(v) for k, v in orbit_placements.items()}}
                                    execution_selection["placement_sources"] = placement_sources
                                if pilot_timing:
                                    execution_selection["pilot_timing"] = pilot_timing
                                if single_export:
                                    execution_selection["screening_deferred_candidates"] = list(remaining)
                            else:
                                (execution_selection, execution_replay_geometry,
                                 execution_archive_budget) = replay_local_selection(
                                    saved, cached_native_plan, live, pressure_change,
                                    excluded=excluded, restored=cached_geometry_restored,
                                )
                                selected = execution_selection["selected"]
                        else:
                            execution_selection = {
                                "status": "ADMISSION_ONLY_UNVERIFIED" if safe_fallback else "INCONCLUSIVE",
                                "selected": selected, "candidates": candidates, "excluded": excluded, "attempts": [],
                            }
                            if safe_fallback:
                                pilot_attempted = True
                                execution_selection["speed_status"] = "UNVERIFIED"
                            if pilot_refusal is not None:
                                execution_selection.update(pilot_skip_reason=pilot_refusal, speed_status="UNVERIFIED")
                        if owner_evidence is not None:
                            execution_selection["owner_layout_screening"] = owner_evidence
                        selected = (default if prepare_registry_recovery else
                                    prefer_admitted_orbit(preset, execution_selection, orbit, len(devices)))
                        if not prepare_registry_recovery:
                            from .production_selection import select_native_plan

                            selected = select_native_plan(
                                execution_selection, admitted, configurations, preset, save_all_states=save_all_states,
                                warm_proposal=warm_proposal,
                            )
                        if selected in orbit_requests:
                            if selected in orbit_placements:
                                devices = orbit_placements[selected]
                                if self._observe_local_devices is not None:
                                    self._observe_local_devices(devices, env)
                            self._pool.release_memory()
                            report = local_pilot.publish(execution_selection)
                            if report is None:
                                request = orbit_requests[selected]
                                if selection_deadline is not None:
                                    request = dict(request, work_deadline=selection_deadline)
                                report = orbit_traverse(graph, output, native, env, devices, request)
                            if selected in orbit_placements and tuple(report.get("devices", ())) != devices:
                                raise RuntimeError("ORBIT_PRODUCTION_PLACEMENT_MISMATCH")
                            record_execution(report)
                            policy = dict(preset=preset, memory_backend=report["backend"],
                                          selection_reason="EXACT_EXECUTION_SELECTION")
                            if preset == "maxmemory":
                                _record_capacity_policy(policy, report)
                            return finish(report, policy)
                        arm = configurations[selected]
                        execution_preset = arm.preset
                        memory = _selected_launch_memory(arm, selected, execution_selection, len(devices))
                        if (compact_geometry is not None and selected in compact_geometry['arms']
                                and selected == execution_selection['selected']
                                and execution_selection.get('selected_compact_hash_pin_shape') is not None):
                            memory = apply_compact_geometry(memory)
                        execution_selection["launch_segment_strategy"] = memory.strategy
                    elif excluded:
                        frontier_selection = {"status": "CANDIDATE_EXCLUSIONS", "excluded": excluded}
                if (recipe is None and selection_budget_expired(selection_deadline) and not manual
                        and not explicit_frontier_environment(env) and execution_selection is None):
                    raise TimeoutError("STARTUP_BUDGET_EXHAUSTED")
                started = time.perf_counter()
                from .process_control import NativeGraphAdmissionError
                from .profile_selection import RegistryAdmissionRefused

                if prepare_registry_recovery:
                    memory, expected = recipe.memory, recipe.evidence
                    report = None
                else:
                    report = local_pilot.publish(execution_selection)
                if report is None:
                    try:
                        if prepare_registry_recovery:
                            report = launch(memory, capabilities, recipe)
                        else:
                            report = launch(memory, capabilities, preset_override=execution_preset)
                    except (NativeGraphAdmissionError, RegistryAdmissionRefused) as exc:
                        from .capacity_recovery import retired_preseed

                        refusal = exc.__cause__ if isinstance(exc, RegistryAdmissionRefused) else exc
                        if (preset != "maxmemory" or self._tune != "auto" or manual
                                or explicit_frontier_environment(env) or execution_selection is None
                                or self._pool.poisoned or not retired_preseed(output, refusal)):
                            raise
                        preseed_error = refusal
            original_registry = recipe
            if prepare_registry_recovery and recipe is not None:
                from .capacity_recovery import capacity_stop

                if (preseed_error is not None or capacity_stop(report)) and execution_selection is not None:
                    execution_selection = registry_recovery_selection(
                        recipe, configurations, execution_selection, save_all_states=save_all_states,
                    )
                    recipe = None
                else:
                    execution_selection = None
            if (preset == "maxmemory" and self._tune == "auto" and not manual
                    and recipe is None and execution_selection is not None
                    and not explicit_frontier_environment(env)):
                from .capacity_recovery import capacity_stop, local_recovery, recovery_environment, recovery_geometry_options

                if preseed_error is not None or capacity_stop(report):
                    # The initial traversal and all recovery work share one clock.
                    # No new pilot portfolio, pinned geometry or second time budget.
                    production_end = None if not max_seconds else started + max_seconds
                    if selection_deadline is not None:
                        production_end = time.perf_counter() + (selection_deadline - time.monotonic())
                    execution_archive_budget = execution_replay_geometry = None
                    pilot_attempted = True
                    if execution_cache_key is not None:
                        self._execution_profiles.pop(execution_cache_key, None)
                    # Keep the request key until we know whether the replacement completed.

                    retry_pressure = {}

                    def readmit(key, arm, quota, retained):
                        # Translate the remaining production clock once. The release,
                        # inventory and new admission all spend the same remainder.
                        end = (None if production_end is None else
                               time.monotonic() + (production_end - time.perf_counter()))
                        try:
                            with profile_budget(end):
                                if selection_budget_expired(end):
                                    return False, "WORK_DEADLINE"
                                self._pool.release_memory()
                                live = self._live_inventory(native, devices, env)
                                # An unanswered planning RPC uses the configured
                                # transport timeout even when work is unlimited.
                                admission_end = time.monotonic() + profile_timeout(startup_timeout(env))
                        except ProfileBudgetExpired:
                            return False, "WORK_DEADLINE"

                        def prepare_retry():
                            prepared = launch(arm.memory, capabilities, target=None, prepare_execution=True,
                                              preset_override=arm.preset,
                                              retry_env=recovery_environment(env, original_registry, arm.memory))
                            if quota is not None:
                                from .host_memory import STATE_ARCHIVE_DISK_ENV

                                prepared = dict(prepared, **{STATE_ARCHIVE_DISK_ENV: str(quota)})
                            return prepared

                        accepted, refused = preflight_execution_candidates(
                            graph, native, {key: prepare_retry}, live, admission_end,
                            **recovery_geometry_options(key, arm, retained, graph),
                        )
                        if accepted.get(key) is True:
                            retry_pressure[key] = execution_pressure(live)
                        return accepted.get(key) is True, refused.get(key, {}).get("reason", "LIVE_ADMISSION_UNVERIFIED")

                    def retry_storage(arm, target, remaining, *, archive_budget=None):
                        nonlocal execution_archive_budget
                        execution_archive_budget = archive_budget
                        return launch(arm.memory, capabilities, target=target,
                                      preset_override=arm.preset, work_seconds=remaining,
                                      retry_env=recovery_environment(env, original_registry, arm.memory))

                    report, execution_selection = local_recovery(
                        output, report, execution_selection, configurations, admitted, retry_storage,
                        deadline=production_end, save_all_states=save_all_states,
                        archive_env=env if capabilities.get("graph_state_archive_rank_budget_v1") is True else None,
                        archive_graph=graph, capabilities=capabilities,
                        readmit=readmit, generators=graph.generator_count, env=env,
                        preseed_error=preseed_error, world=len(devices),
                    )
                    if report.get("status") != "COMPLETE":
                        execution_cache_key = None
                    elif execution_selection["selected"] in retry_pressure:
                        execution_cache_pressure = retry_pressure[execution_selection["selected"]]
                    memory = configurations[execution_selection["selected"]].memory
                    # An early streaming admission is not a proof that its
                    # growing history fits. After genuinely exhausted ordinary
                    # capacity recovery, allow the separate fixed-domain proof
                    # to rescue count-only traversals. Do not spend an
                    # unpriced finite remainder on a full restart.
                    if (not save_all_states and capacity_stop(report)
                            and not self._pool.poisoned
                            and "MGBFS_ORBIT_BITS" not in env and "MGBFS_DIHEDRAL_BITS" not in env
                            and (capabilities.get("graded_permutation_pull_v1") is True
                                 or capabilities.get("ternary_permutation_pull_v1") is True
                                 or capabilities.get("graded_affine_pull_v1") is True
                                 or capabilities.get("rolling_graded_permutation_pull_v1") is True
                                 or capabilities.get("rolling_graded_affine_pull_v1") is True
                                 or capabilities.get("lifted_tuple_grade_pull_v1") is True)):
                        from .capacity_recovery import late_low_bit_recovery
                        from ._topspin import (graded_permutation_capacity_request,
                                              ternary_permutation_capacity_request,graded_affine_capacity_request,rolling_graded_permutation_capacity_request,lifted_tuple_grade_capacity_request,
                                              traverse as low_bit_traverse)
                        def offer_low_bit():
                            try:
                                self._pool.release_memory()
                                live=self._live_inventory(native,devices,env)
                                end=time.monotonic()+profile_timeout(startup_timeout(env))
                                with profile_budget(end):
                                    candidate=graded_permutation_capacity_request(
                                        graph,None,capabilities,env,devices,live,reachable=graded_reachable,
                                        deadline=end,witnessed_capacity_stop=True)
                                    if candidate is not None:return "graded_permutation_dense",candidate
                                    candidate=ternary_permutation_capacity_request(
                                        graph,None,capabilities,env,devices,live,reachable=graded_reachable,
                                        deadline=end,native=native,witnessed_capacity_stop=True)
                                    if candidate is not None:return "ternary_permutation_dense",candidate
                                    candidate=graded_affine_capacity_request(graph,None,capabilities,env,devices,live,
                                        deadline=end,witnessed_capacity_stop=True)
                                    if candidate is not None:return candidate["orbit_kind"]+"_dense",candidate
                                    candidate=rolling_graded_permutation_capacity_request(graph,None,capabilities,env,
                                        devices,live,reachable=graded_reachable,deadline=end,witnessed_capacity_stop=True)
                                    if candidate is not None:return "rolling_graded_permutation_dense",candidate
                                    candidate=lifted_tuple_grade_capacity_request(graph,None,capabilities,env,devices,live,
                                        deadline=end,witnessed_capacity_stop=True)
                                    return ("lifted_tuple_grade_dense",candidate) if candidate is not None else None
                            except (ProfileBudgetExpired,subprocess.TimeoutExpired):
                                return None
                        def launch_low_bit(request,target):
                            return low_bit_traverse(graph,target,native,env,devices,request)
                        report,execution_selection,low_bit_recovered=late_low_bit_recovery(
                            output,report,execution_selection,offer_low_bit,launch_low_bit,deadline=production_end)
                        if low_bit_recovered:
                            execution_cache_key=None;execution_replay_geometry=None
                            record_execution(report)
                            policy=dict(preset=preset,memory_backend=report["backend"],
                                        selection_reason="EXACT_LOW_BIT_CAPACITY_RECOVERY")
                            _record_capacity_policy(policy,report)
                            return finish(report,policy)
            if execution_selection is not None:
                record_execution(report)
            if frontier_selection is not None:
                report["frontier_selection"] = frontier_selection
            policy = {"preset": preset, "memory_backend": memory.backend, "selection_reason": memory.reason}
            if profile_status is not None:
                policy["profile_registry"] = registry_run_receipt(
                    profile_status, expected, report, graph=graph, output=output,
                )
            if preset == "maxmemory":
                _record_capacity_policy(policy, report)
            return finish(report, policy)

    bfs = traverse

    def _traverse_topspin(self, graph, preset, output, max_seconds, options):
        from ._topspin import admit_frontier, prepare, traverse
        from .cluster import current_cluster

        request = prepare(graph, max_seconds, options)
        cluster = current_cluster()
        if cluster is not None:
            output = self._output(output)
            report = cluster.traverse(self, graph, output, preset, max_seconds, orbit_request=request)
            return self._topspin_result(
                graph, output, preset, report, "EXPLICIT_TOPSPIN_FRONTIER", placement="external_ranks",
            )
        if os.environ.get("WORLD_SIZE", "1") != "1":
            raise ValueError("TOPSPIN_FRONTIER_REQUIRES_LOCAL_GPUS")
        output = self._output(output)
        native, env = self._native_runtime()
        devices = self._native_devices(native, env)
        self._release_path_memory()
        self._pool.release_memory()
        if request.get("orbit_kind") == "dihedral":
            request = admit_frontier(graph, native, env, devices, request,
                                     self._live_inventory(native, devices, env), memory_preset=preset)
        report = traverse(graph, output, native, env, devices, request)
        return self._topspin_result(graph, output, preset, report, "EXPLICIT_TOPSPIN_FRONTIER")

    @staticmethod
    def _topspin_result(graph, output, preset, report, reason, *, placement=None):
        policy = {"preset": preset, "memory_backend": report["backend"],
                  "selection_reason": reason}
        if placement is not None:
            policy["placement"] = placement
        if preset == "maxmemory":
            _record_capacity_policy(policy, report)
        return _traversal_result(graph, output, report, policy)

    def solve(self, graph, *, start=None, targets, direction=_DIRECTION_OMITTED, goal_mode="nearest",
              extra_steps=0, preset="balanced", output=None, max_seconds=None,
              max_paths=None, max_output_bytes=None, lineage_dir=None,
              lineage_cache_bytes=None, max_lineage_bytes=None):
        with self._lock:
            self._release_csr_memory()
            graph = _normalize_graph(graph, start)
            preset = _preset(preset)
            output = self._output(output)
            from .cluster import current_cluster
            cluster = current_cluster()
            direction_default = direction is _DIRECTION_OMITTED
            if direction_default:
                direction = _default_path_direction(preset, goal_mode, self._tune, os.environ)
            options = {"direction": direction, "goal_mode": goal_mode, "extra_steps": extra_steps,
                       "preset": preset, "max_seconds": max_seconds, "max_paths": max_paths,
                       "max_output_bytes": max_output_bytes}
            if lineage_dir is not None:
                options["lineage_dir"] = os.fspath(lineage_dir)
            if lineage_cache_bytes is not None:
                options["lineage_cache_bytes"] = lineage_cache_bytes
            if max_lineage_bytes is not None:
                options["max_lineage_bytes"] = max_lineage_bytes
            if cluster is not None:
                options["targets"] = [_flatten(target) for target in targets]
                if direction_default and direction == "auto":
                    options["_default_direction"] = True
                return cluster.solve(self, graph, output, options)
            if os.environ.get("WORLD_SIZE", "1") != "1":
                raise RuntimeError("BFS_SESSION_EXTERNAL_RANKS_REQUIRE_CLUSTER_RUNNER")
            from .path_search import (_auto_nearest_direction, _deadline, _graph_and_targets, _path_options,
                                      _select_analytic_path, solve)

            selection_started = time.perf_counter()
            if direction == "auto":
                graph, targets = _graph_and_targets(graph, None, targets)
                plan = _auto_nearest_direction(graph, targets, goal_mode)
                if direction_default:
                    plan["source"] = "MAXMEMORY_DEFAULT"
                direction = options["direction"] = plan["selected"]
                options["_direction_selection"] = plan
            devices = self._devices or self._local_devices
            if devices is None and self._gpus is not None:
                devices = tuple(range(self._gpus))
            native = None
            native_mode = goal_mode in ("nearest", "window")
            native_eligible = (direction in ("forward", "bidirectional") and native_mode
                               and graph.generator_count < 0x7fff_ffff)
            compact = os.environ.get(_PATH_COMPACT) == "1"
            path_setting = os.environ.get(_PATH_SEGMENTED_WINDOW if goal_mode == "window" else _PATH_SEGMENTED_NEAREST)
            segmented_nearest = path_setting == "1" and goal_mode == "nearest"
            segmented_window = path_setting == "1" and goal_mode == "window"
            # An explicit distributed request takes precedence when the local
            # runtime can actually launch it. Ordinary auto needs no GPU probe.
            legacy_preflight = (self._tune == "auto" and native_eligible and not compact and path_setting != "1"
                                and os.environ.get("MGBFS_NATIVE_DISTRIBUTED_NEAREST") == "1"
                                and (devices is None or len(devices) > 1))
            if legacy_preflight:
                native = self._native_nearest(devices, direction, window=goal_mode == "window",
                                              maxmemory=preset == "maxmemory")
            distributed = native is not None and isinstance(native[2], tuple) and len(native[2]) > 1
            native_requested = compact or path_setting == "1" or distributed
            target_count = None
            if self._tune == "auto" and native_mode and not native_requested:
                # Quote the same distinct goals that solve will search. The
                # callers may supply a one-shot iterable rather than a list.
                _deadline(max_seconds, selection_started)
                _path_options(**{key: value for key, value in options.items()
                                 if key not in ("max_seconds", "lineage_dir", "_direction_selection")})
                graph, targets = _graph_and_targets(graph, None, targets)
                target_count = len(targets)
            deadline, analytic, proof = _select_analytic_path(
                graph, goal_mode, max_seconds, selection_started, tune=self._tune,
                extra_steps=extra_steps,
                native_requested=native_requested, target_count=target_count, session=self,
                targets=targets if target_count is not None else None, direction=direction,
                output_bounded=options.get("max_paths") is not None or options.get("max_output_bytes") is not None,
            )
            started = selection_started if deadline is not None else None
            if analytic:
                result = solve(graph, targets=targets, output=output, _started=selection_started,
                               **analytic, **options)
                _record_graph(output, graph)
                return result
            if native_eligible and not legacy_preflight:
                native = self._native_nearest(devices, direction, window=goal_mode == "window",
                                              maxmemory=preset == "maxmemory")
            if deadline is not None and time.perf_counter() >= deadline:
                result = solve(graph, targets=targets, output=output, _started=started,
                               _selection_timed_out=True, **options)
                _record_graph(output, graph)
                return result
            if native is None:
                if segmented_window:
                    raise RuntimeError("NATIVE_PATH_SEGMENTED_WINDOW_UNAVAILABLE_FOR_QUERY")
                if segmented_nearest:
                    raise RuntimeError("NATIVE_PATH_SEGMENTED_NEAREST_UNAVAILABLE_FOR_QUERY")
                if compact and direction in ("forward", "bidirectional") and native_mode:
                    raise RuntimeError("NATIVE_PATH_COMPACT_UNAVAILABLE_FOR_QUERY")
                if native_mode:
                    raise RuntimeError("NATIVE_PATH_NO_COMPATIBLE_PLAN")
                if not self._path_ran:
                    self._pool.release_memory()
                self._path_ran = True
            else:
                options["native"] = native
                if proof is not None and preset in ("maxmemory", "max_capacity"):
                    options["_marker_distance"] = proof.window_distance(graph, targets)
                self._release_path_memory()
                if isinstance(native[2], tuple):
                    self._pool.release_nearest_memory()
                if not native[3]:
                    self._pool.release_memory()
            result = solve(graph, targets=targets, devices=devices, output=output, _started=started, **options)
            _record_graph(output, graph)
            return result


def open_session(*, gpus=None, devices=None, output_root=None, tune="auto",
                 executable=None, profile_registry=None, profile_registry_sha256=None):
    """Use visible GPUs, an exact count, or explicit ordered device IDs.

    Without a device constraint, auto can recover from an incompatible
    CUDA image by using a largest compatible group.
    """
    return BfsSession(gpus=gpus, devices=devices, output_root=output_root, tune=tune,
                      executable=executable, profile_registry=profile_registry,
                      profile_registry_sha256=profile_registry_sha256)
