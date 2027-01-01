from itertools import accumulate
from math import factorial
from time import monotonic

import pytest

from multigpubfs.execution_selection import choose_execution, confirms_execution, prefer_admitted_orbit
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired


@pytest.mark.parametrize("action", ("mixed", "adjacent", "ordinal", "rotation"))
def test_weighted_interval_requires_same_action_and_physical_ranges_on_each_rank(action):
    from multigpubfs.execution_selection import _weighted_interval_geometry, _weighted_interval_workspace
    from multigpubfs.launch import _check_weighted_bitmap_owner_receipt
    from multigpubfs.memory_admission import DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM
    from multigpubfs.segmented_profile import batch_profile_geometry

    rotation = action == "rotation"
    ends = [13 * 12345, factorial(13)] if rotation else [1, 2**32 + 2]
    descriptor = {"codec": "cyclic-anchored-v1", "coordinates": list(range(13)),
                  "even_domain": False, "phases_per_orbit": 13, "orbit_count": factorial(12)}
    ranks = [{"exact_exchange": True, "bitmap_domain": ends[-1], "bitmap_weighted_owner_ends": ends,
              "bitmap_logical_owner": physical, "bitmap_owner_rows": end - begin,
              "bitmap_owner_begin": begin, "bitmap_storage_bits_per_state": 3,
              "bitmap_owner_layout": "weighted-rank-interval",
              "frontier_tile_index": {"prefix_layout": "flat", "capacity_tiles": 2, "prefix_bytes": 24,
                                      "scan_workspace_bytes": 128, "sequential_layers": 1},
              "packet_transport": {"protocol": "nccl_compact_credit_v1", "wire_record_bytes_per_row": 8,
                                   "destination_global_rank_bytes": 8, "wire_state_bytes_per_row": 0,
                                   "destination_rank_logical_owner": physical,
                                   "adjacent_rank_action": action == "adjacent",
                                   "rotation_rank_action": rotation,
                                   "ordinal_rank_action": action == "ordinal", "mixed_rank_action": action == "mixed",
                                   "product_rank_action": action == "mixed"}}
             for physical, (begin, end) in enumerate(zip([0, ends[0]], ends))]
    if action == "mixed":
        for rank in ranks:
            rank["product_route_generators"] = 7
    if rotation:
        for rank in ranks:
            rank["bitmap_rotation_rank"] = descriptor
    report = {"world": 2, "segment_memory_by_rank": ranks, "status": "COMPLETE", "layer_sizes": [1, 3]}
    observed = {"ends": ends, "action": action}
    if rotation:
        observed["rotation"] = descriptor
    assert _weighted_interval_geometry(report, ends[-1]) == observed
    _check_weighted_bitmap_owner_receipt(report, ends, action=action,
                                        admitted_rotation=descriptor if rotation else None)
    if action == "mixed":
        with pytest.raises(RuntimeError, match="BITMAP_WEIGHTED_GENERATION_RECEIPT_MISMATCH"):
            _check_weighted_bitmap_owner_receipt(report, ends, action=action, require_generation=True)
        for rank in ranks:
            rank.update(bitmap_weighted_generation_version=1, generation_parent_format="dense-local-rank-u64")
        _check_weighted_bitmap_owner_receipt(report, ends, action=action, require_generation=True)
        ranks[1]["generation_parent_format"] = "state-soa"
        with pytest.raises(RuntimeError, match="BITMAP_WEIGHTED_GENERATION_RECEIPT_MISMATCH"):
            _check_weighted_bitmap_owner_receipt(report, ends, action=action, require_generation=True)
    other_action = "adjacent" if action == "ordinal" else "ordinal"
    with pytest.raises(RuntimeError, match="BITMAP_OWNER_WEIGHTED_INTERVAL_RECEIPT_MISMATCH"):
        _check_weighted_bitmap_owner_receipt(report, ends, action=other_action)
    with pytest.raises(RuntimeError, match="BITMAP_OWNER_WEIGHTED_INTERVAL_RECEIPT_MISMATCH"):
        _check_weighted_bitmap_owner_receipt(report, [2, ends[-1]], action=action)
    selected = DENSE_WEIGHTED_ROTATION_ARM if rotation else DENSE_WEIGHTED_INTERVAL_ARM
    reference = {"status": "MEASURED", "scope": "FULL_BFS", "selected": selected,
                 "matched_layer_sizes": report["layer_sizes"],
                 "product_rank_domains": {selected: ends[-1]},
                 "selected_dense_weighted_interval_geometry": observed,
                 "selected_dense_weighted_interval_workspace": _weighted_interval_workspace(report)}
    ranks[1]["frontier_tile_index"]["sequential_layers"] = 3
    assert confirms_execution(reference, report)
    packet = ranks[1]["packet_transport"]
    packet["ordinal_rank_action"] = not packet["ordinal_rank_action"]
    assert not confirms_execution(reference, report)
    packet["ordinal_rank_action"] = not packet["ordinal_rank_action"]
    ranks[1]["frontier_tile_index"]["capacity_tiles"] = 0
    assert not confirms_execution(reference, report)
    assert reference["production_direct_rank_confirmed"] is False

    plan = {"rank_plans": [{"batch": 4, "queue_capacity": 8}] * 2,
            "weighted_dense_owner_ends": ends, "owner_cuts": [0, 2**31, 2**32]}
    if rotation:
        changed = dict(descriptor, coordinates=[0, 2, 1, *range(3, 13)])
        plan["bitmap_rotation_rank"] = descriptor
        assert batch_profile_geometry(plan) != batch_profile_geometry(dict(plan, bitmap_rotation_rank=changed))
        with pytest.raises(RuntimeError, match="BITMAP_OWNER_WEIGHTED_INTERVAL_RECEIPT_MISMATCH"):
            _check_weighted_bitmap_owner_receipt(report, ends, action=action, admitted_rotation=changed)
    assert batch_profile_geometry(plan) == batch_profile_geometry(dict(plan, owner_cuts=None))
    assert batch_profile_geometry(plan) != batch_profile_geometry(dict(plan, weighted_dense_owner_ends=[2, ends[-1]]))
    ranks[1]["bitmap_weighted_owner_ends"] = [2, ends[-1]]
    assert _weighted_interval_geometry(report, ends[-1]) is None


@pytest.mark.parametrize("other, domain", (([1, 0, 2, 3, 4], 120), ([1, 2, 0, 3, 4], 60)))
def test_external_rotation_candidate_requires_real_codec_and_archive_capability(other, domain):
    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_ROTATION_ABI, BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI, WEIGHTED_ROTATION_ENV,
        distributed_rotation_arm, weighted_interval_action,
    )

    cycle = [1, 2, 3, 4, 0]
    labels = [-32, 5, 300, -71, 16]
    graph = GraphDefinition.permutation([cycle, other], labels)
    capabilities = dict.fromkeys((BITMAP_WEIGHTED_ROTATION_ABI, "bitmap_dense_frontier_v1",
                                 "segmented_packet_transport_v1", "segmented_exact_exchange_v1"), True)
    scope = {"world": 2, "compact_allowed": True, "save_all_states": False}
    arm = distributed_rotation_arm(graph, "balanced", capabilities, {}, **scope)
    assert arm.rank_domain == domain
    options, env = arm.memory.compile_launch({})
    assert (options["shards"], options["transport"], options["bitmap_frontier"]) == (1, "compact", "dense")
    assert weighted_interval_action(env) == "rotation"
    assert env[WEIGHTED_ROTATION_ENV] == "1"
    archive_scope = dict(scope, save_all_states=True)
    archive_base = dict(capabilities, graph_save_all_states_v1=True)
    assert distributed_rotation_arm(graph, "balanced", archive_base, {}, **archive_scope) is None
    archive_capabilities = dict(archive_base, **{BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI: True})
    assert distributed_rotation_arm(graph, "balanced", archive_capabilities, {}, **archive_scope) == arm
    assert distributed_rotation_arm(graph, "balanced", capabilities, {WEIGHTED_ROTATION_ENV: "0"},
                                    **scope) is None
    assert distributed_rotation_arm(graph, "balanced", dict(capabilities, **{BITMAP_WEIGHTED_ROTATION_ABI: False}),
                                    {}, **scope) is None
    repeated = GraphDefinition.permutation([cycle, other], [labels[1], *labels[1:]])
    without_cycle = GraphDefinition.permutation([other], labels)
    for unsupported in (repeated, without_cycle):
        assert distributed_rotation_arm(unsupported, "balanced", capabilities, {}, **scope) is None


@pytest.mark.parametrize("degree, advertised, supported", (
    (13, None, True), (14, None, False), (14, 13, False), (14, 16, True),
    (16, 16, True), (16, "16", False), (13, True, False), (13, 0, False), (17, 16, False),
))
def test_external_rotation_rank_width_follows_native_capability(degree, advertised, supported):
    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_ROTATION_ABI, BITMAP_WEIGHTED_ROTATION_MAX_DEGREE,
        distributed_rotation_arm, weighted_rotation_admitted,
    )

    cycle = [*range(1, degree), 0]
    swap = [1, 0, *range(2, degree)]
    graph = GraphDefinition.permutation([cycle, swap], list(range(degree)))
    capabilities = dict.fromkeys((BITMAP_WEIGHTED_ROTATION_ABI, "bitmap_dense_frontier_v1",
                                 "segmented_packet_transport_v1", "segmented_exact_exchange_v1"), True)
    if advertised is not None:
        capabilities[BITMAP_WEIGHTED_ROTATION_MAX_DEGREE] = advertised
    arm = distributed_rotation_arm(graph, "balanced", capabilities, {}, world=2, compact_allowed=True,
                                   save_all_states=False)
    assert (arm is not None) == supported
    if arm is not None:
        assert arm.rank_domain == factorial(degree)
        cuts = [arm.rank_domain // 2, arm.rank_domain]
        rotation = {"codec": "cyclic-anchored-v1", "coordinates": list(range(degree)),
                    "phases_per_orbit": degree, "even_domain": False, "orbit_count": factorial(degree - 1)}
        plan = {"weighted_dense_owner_ends": cuts, "bitmap_rotation_rank": rotation}
        assert weighted_rotation_admitted(plan, 2, graph)
        wrong_coordinates = dict(rotation, coordinates=[0, 2, 1, *range(3, degree)])
        assert not weighted_rotation_admitted(dict(plan, bitmap_rotation_rank=wrong_coordinates), 2, graph)
        assert not weighted_rotation_admitted(dict(plan, weighted_dense_owner_ends=[cuts[0] + 1, cuts[1]]), 2, graph)


def test_cyclic_multiset_certificate_has_exact_anchored_rings():
    from collections import Counter
    from itertools import permutations

    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_ROTATION_ABI, BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI, BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE,
        DENSE_WEIGHTED_ROTATION_ARM, WEIGHTED_ROTATION_MULTISET_ENV, TraversalMemory,
        compile_traversal_arms, distributed_rotation_arm, valid_weighted_rotation_geometry,
        weighted_rotation_admitted,
    )
    from multigpubfs.orbit_actions import discover_cyclic_orbit

    cycle = [1, 2, 3, 4, 5, 0]
    inverse = [5, 0, 1, 2, 3, 4]
    swap = [1, 0, 2, 3, 4, 5]
    start = [4, 1, 1, 4, 4, -7]
    graph = GraphDefinition.permutation([inverse, swap, cycle], start)
    orbit = discover_cyclic_orbit(graph)
    assert orbit.multiset and orbit.labels == (-7, 4, 1) and orbit.start_tokens == (0, 1, 2, 2, 1, 1)
    assert orbit.describe() == {"codec": "cyclic-anchored-multiset-v1", "coordinates": [5, 0, 1, 2, 3, 4],
                                "phases_per_orbit": 6, "orbit_count": 10, "even_domain": False,
                                "tail_counts": [3, 2]}
    rings = Counter()
    for state in set(permutations(start)):
        phase = state.index(-7)
        rings[state[phase:] + state[:phase]] += 1
    assert len(rings) == orbit.orbit_count and set(rings.values()) == {6}
    assert sum(rings.values()) == orbit.rank_domain == 60

    # With no singleton, states can have shorter rotation periods.
    periodic = GraphDefinition.permutation([cycle, swap], [4, 1, 4, 1, 4, 1])
    assert discover_cyclic_orbit(periodic) is None
    capabilities = dict.fromkeys((BITMAP_WEIGHTED_ROTATION_ABI, "bitmap_dense_frontier_v1",
                                 "segmented_packet_transport_v1", "segmented_exact_exchange_v1"), True)
    assert distributed_rotation_arm(graph, "balanced", capabilities, {}, world=2, compact_allowed=True,
                                    save_all_states=False) is None
    capabilities.pop(BITMAP_WEIGHTED_ROTATION_ABI)
    capabilities[BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE] = 16
    baseline = TraversalMemory("segmented24", "atomic", "TEST_EXACT_FALLBACK", {})

    def recipes(definition, preset, *, env=None, save_all_states=False):
        return compile_traversal_arms(
            definition, preset, baseline, lambda _: baseline, capabilities, env or {}, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=save_all_states, world=2,
        )

    for preset in ("balanced", "maxmemory"):
        arm = recipes(graph, preset)[DENSE_WEIGHTED_ROTATION_ARM]
        assert arm.preset == preset and arm.rank_domain == 60
        options, workers = arm.memory.compile_launch({})
        assert options["transport"] == "compact" and options["shards"] == 1
        assert workers[WEIGHTED_ROTATION_MULTISET_ENV] == "1"
    assert DENSE_WEIGHTED_ROTATION_ARM not in recipes(graph, "balanced", save_all_states=True)
    capabilities["graph_save_all_states_v1"] = True
    capabilities[BITMAP_WEIGHTED_ROTATION_ARCHIVE_ABI] = True
    assert recipes(graph, "balanced", save_all_states=True)[DENSE_WEIGHTED_ROTATION_ARM] == recipes(
        graph, "balanced",
    )[DENSE_WEIGHTED_ROTATION_ARM]
    assert DENSE_WEIGHTED_ROTATION_ARM not in recipes(graph, "balanced", env={WEIGHTED_ROTATION_MULTISET_ENV: "0"})
    assert DENSE_WEIGHTED_ROTATION_ARM not in recipes(periodic, "balanced")

    cuts = [30, 60]
    plan = {"weighted_dense_owner_ends": cuts, "bitmap_rotation_rank": orbit.describe()}
    assert weighted_rotation_admitted(plan, 2, graph, multiset=True)
    assert not weighted_rotation_admitted(plan, 2, graph, multiset=False)
    wrong_counts = dict(orbit.describe(), tail_counts=[2, 3])
    assert valid_weighted_rotation_geometry(wrong_counts, cuts)
    assert not weighted_rotation_admitted(dict(plan, bitmap_rotation_rank=wrong_counts), 2, graph)
    assert not weighted_rotation_admitted(dict(plan, weighted_dense_owner_ends=[31, 60]), 2, graph)


@pytest.mark.parametrize("start, domain", [(list(range(6)), 720), ([4, 1, 1, 4, 4, -7], 60)])
def test_weighted_cycle_can_use_two_original_shorter_rotations(start, domain):
    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_ROTATION_ABI, BITMAP_WEIGHTED_ROTATION_COMPOSED_ABI,
        BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE, distributed_rotation_arm, weighted_rotation_admitted,
    )
    from multigpubfs.orbit_actions import discover_cyclic_orbit

    positions = list(range(6))
    shift_two = [*positions[2:], *positions[:2]]
    shift_three = [*positions[3:], *positions[:3]]
    swap = [1, 0, *positions[2:]]
    moves = [shift_three, swap, shift_two, shift_three]
    graph = GraphDefinition.permutation(moves, start)
    old = dict.fromkeys((BITMAP_WEIGHTED_ROTATION_ABI, "bitmap_dense_frontier_v1",
                         "segmented_packet_transport_v1", "segmented_exact_exchange_v1"), True)
    old[BITMAP_WEIGHTED_ROTATION_MULTISET_MAX_DEGREE] = 16
    new = dict(old, **{BITMAP_WEIGHTED_ROTATION_COMPOSED_ABI: True})
    scope = {"world": 2, "compact_allowed": True, "save_all_states": False}
    assert distributed_rotation_arm(graph, "balanced", old, {}, **scope) is None
    assert distributed_rotation_arm(graph, "balanced", new, {}, **scope).rank_domain == domain

    orbit = discover_cyclic_orbit(graph)
    anchor = 5 if domain == 60 else 0
    assert orbit.coordinates == tuple((anchor - i) % 6 for i in positions)
    plan = {"weighted_dense_owner_ends": [domain // 2, domain], "bitmap_rotation_rank": orbit.describe()}
    assert weighted_rotation_admitted(plan, 2, graph)

    # The product is not a unit move. From the original start it is first
    # reached at depth two, with both shorter rotations still at depth one.
    def apply(state, sources):
        return tuple(state[i] for i in sources)

    source = tuple(start)
    via_product = apply(apply(source, shift_two), shift_three)
    depth_one = {apply(source, move) for move in moves} - {source}
    assert via_product not in depth_one | {source}
    assert any(apply(parent, move) == via_product for parent in depth_one for move in moves)

    direct = [*positions[1:], 0]
    explicit = GraphDefinition.permutation([*moves, direct], start)
    assert discover_cyclic_orbit(explicit).coordinates == tuple((anchor + i) % 6 for i in positions)
    assert distributed_rotation_arm(explicit, "balanced", old, {}, **scope) is not None


def _binary_graph(bits=30):
    # Its first coordinate follows x -> 2*x or 2*x+1. The optional
    # modulus limits the orbit earlier than the default i64 wrap.
    modulus = 0 if bits is None else 1 << bits
    if modulus > 1 << 31:
        # Append one binary digit per step using a shift register and
        # a constant coordinate. The scalar modulus would exceed the ABI.
        width = bits + 1
        shift = [0] * (width * width)
        for row in range(bits - 1):
            shift[row * width + row + 1] = 1
        shift[-1] = 1
        append_one = shift.copy()
        append_one[bits * width - 1] = 1
        return GraphDefinition.matrix(width, 1, [(shift, 2), (append_one, 2)], [0] * bits + [1])
    return GraphDefinition.matrix(
        2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1]
    )


def _layers(depth):
    return [1, *(1 << index for index in range(depth))]


def _physical_fields(report, peaks, graph_digest="same-fixture-graph"):
    from multigpubfs.gpu_memory import physical_work_identity

    return dict(physical_peak_bytes_by_rank=peaks,
                physical_peak_scope="device_wide", physical_devices_by_rank=[f"GPU-{rank}" for rank in range(len(peaks))],
                physical_baseline_bytes_by_rank=[0] * len(peaks),
                physical_work_identity=physical_work_identity(graph_digest, report))


def _bind_physical_work(report):
    from multigpubfs.gpu_memory import physical_work_identity

    report["physical_work_identity"] = physical_work_identity("same-fixture-graph", report)
    return report


def _prefix_report(depth, seconds, peak=None):
    report = {
        "status": "INCOMPLETE",
        "reason": "PROFILE_LAYER_LIMIT",
        "layer_sizes": _layers(depth),
        "bfs_seconds": seconds,
        "physical_peak_bytes_by_rank": peak,
    }
    if peak:
        report.update(_physical_fields(report, peak))
    return report


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
def test_complete_allocation_survives_short_prefix_race(preset):
    from multigpubfs.production_selection import require_native_selection

    allocation = dict(scope="FIXED_DEVICE_ARENAS", domain=1 << 30, bits=2,
                      owner_ends=[1 << 24, 1 << 25], allocated_bytes_by_rank=[150000000] * 2)

    def launch(key, target, depth, end):
        row = _prefix_report(depth, 0.1 if key == "current" else 1.0)
        if key == "fixed":
            row.update(reason="LAYER_CAPACITY_LIMIT", orbit_full_domain_allocation=allocation,
                       topspin_rank_domain=1 << 30, orbit_full_domain_certified=True)
        return row

    chosen, selection = choose_execution(_binary_graph(), ("current", "fixed"), preset,
                                         monotonic() + 30, launch, pilot_depth=20)
    assert chosen == "fixed" and selection["prefix_choice"] == "current"
    assert selection["speed_status"] == "UNVERIFIED" and "compared_seconds" not in selection
    require_native_selection(selection, {"current": True, "fixed": True})
    production = launch("fixed", None, 21, None)
    assert confirms_execution(selection, production)
    production["orbit_full_domain_allocation"] = dict(allocation, bits=3)
    assert not confirms_execution(selection, production)


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("challengers", [(), ("cold1", "cold2")])
def test_cheap_fixed_screen_publishes_exhaustion_before_cold_challengers(
        tmp_path, preset, full, monkeypatch, challengers):
    from contextlib import ExitStack
    from hashlib import sha256
    from multigpubfs.production_selection import LocalPilotResult, require_native_selection
    from multigpubfs._topspin import _LAYER_CAPACITY

    from multigpubfs import execution_selection
    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    graph = _binary_graph(33)
    reachable = 1 << 33
    domain = reachable if full else 2 * reachable
    allocation = dict(scope="FIXED_DEVICE_ARENAS", domain=domain, bits=3,
                      owner_ends=[domain // 64, domain // 32], allocated_bytes_by_rank=[domain // 4] * 2)
    calls = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")

        def launch(key, target, depth, end, *, live_budget=None):
            calls.append((key, depth))
            clock[0] += .25
            if key == "current":
                if depth > 32:
                    return dict(_prefix_report(32, 0.01), reason="TIME_LIMIT")
                return _prefix_report(depth, 0.01)
            assert key == "fixed"
            assert live_budget["domain"] == reachable
            assert live_budget["observe"] < end
            complete = depth == _LAYER_CAPACITY - 1
            row = dict(_prefix_report(33 if complete else depth, 0.2), backend="dihedral_dense_frontier",
                       graph_digest=graph.digest(), orbit_full_domain_allocation=allocation,
                       topspin_rank_domain=domain, orbit_full_domain_certified=full,
                       orbit_reachable_states=reachable)
            row["layer_committed_seconds"] = [i / 200 for i in range(len(row["layer_sizes"]))]
            if complete:
                target.mkdir()
                (target / "states.json").write_bytes(b"[]")
                row.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED", states_sha256=sha256(b"[]").hexdigest())
                pilot.capture_capacity(graph, key, target, row, fixed_completion=True)
            elif preset == "balanced":
                pilot.capture(key, target, row)
            return row

        launch.live_domains = {"fixed": reachable}
        candidates = ("current", "fixed", *challengers)
        selected, decision = choose_execution(
            graph, candidates, preset, monotonic() + 110, launch, fixed_orbits=("fixed",),
            first_probe="fixed" if preset == "balanced" else None, capture_counts=pilot.capture_counts,
        )
        assert selected == "fixed" and decision["speed_status"] == "UNVERIFIED"
        require_native_selection(decision, dict.fromkeys(candidates, True))
        if challengers:
            published = pilot.publish(decision)
        else:
            from types import SimpleNamespace
            from multigpubfs import _topspin
            from multigpubfs.cluster import Cluster

            monkeypatch.setattr(_topspin, "traverse", lambda *args: pytest.fail("replayed held BFS"))
            messages = {"job/orbit-ready/1": True}
            coordinator = SimpleNamespace(
                placement=SimpleNamespace(rank=0, world=2),
                store=SimpleNamespace(put=messages.__setitem__, get=messages.__getitem__),
                _release_traversal_memory=lambda: None)
            published = Cluster._dispatch_same_host_orbit(
                coordinator, graph, tmp_path / "out", None, {}, (0, 1), {}, "job/", decision, retained=pilot)
            assert messages["job/orbit-done"] == {"complete": True}
            assert published["execution_selection"]["production_result_source"] == "COMPLETED_UNRATED_LOCAL_PILOT"
        assert published["layer_sizes"] == _layers(33)
        if preset == "balanced":
            assert calls == [("fixed", _LAYER_CAPACITY - 1)]
        else:
            assert calls == [("current", decision["pilot_depth"]),
                             ("fixed", _LAYER_CAPACITY - 1)]
        assert (tmp_path / "out" / "states.json").read_bytes() == b"[]"


def test_fixed_finalist_finishes_without_racing_an_unbounded_history():
    from multigpubfs.execution_selection import _compare_execution
    graph = _binary_graph()
    allocation = dict(scope="FIXED_DEVICE_ARENAS", domain=1 << 30, bits=2,
                      owner_ends=[1 << 24, 1 << 25], allocated_bytes_by_rank=[150000000] * 2)
    trial = dict(selected="fixed", selected_fixed_domain=allocation, matched_layer_sizes=_layers(20))
    def launch(key, target, depth, end):
        assert key == "fixed" and depth >= 30
        return dict(_prefix_report(30, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    graph_digest=graph.digest(), orbit_full_domain_allocation=allocation,
                    topspin_rank_domain=1 << 30, orbit_full_domain_certified=True)
    key, selection = _compare_execution(graph, ("current", "fixed"), "maxmemory",
                                       monotonic() + 30, launch, pilot_depth=20,
                                       first_probe="fixed", fixed_trial=trial)
    assert key == "fixed" and selection["scope"] == "FULL_BFS"
    assert selection["speed_status"] == "UNVERIFIED"
    assert selection["matched_layer_sizes"] == list(_layers(30))


def test_storage_bound_uses_admitted_rows_and_all_physical_memory(monkeypatch):
    from multigpubfs import distributed_launch
    from multigpubfs.capacity_recovery import resident_hash_ceiling
    from multigpubfs.execution_selection import _hash_storage_proof
    from multigpubfs.launch import _rank_launch_config

    graph = _binary_graph()
    width = graph.state_elements
    size = width * 8 + 12
    inventory = [dict(device=i, total_bytes=size * n + size - 1, free_bytes=size) for i, n in enumerate((7, 5))]
    plan = dict(graph_digest=graph.digest(), devices=[0, 1], rank_plans=[
        dict(world=2, elements=width, state_bytes=8, history_algorithm="HASH", history_layers=3)
        for _ in inventory])
    env = {"MGBFS_EXPERIMENTAL_SEGMENTED24": "1"}
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", lambda *a, **kw: plan)
    storage = {}
    admitted, excluded = distributed_launch.preflight_execution_candidates(
        graph, "native", {"current": lambda: env}, inventory, monotonic() + 30, reference_storage=storage)
    assert admitted == {"current": True} and not excluded and storage["optimistic_rows"] == 12
    assert _hash_storage_proof(storage, (1, 5, 6)) is None  # append-only fits exactly
    assert _hash_storage_proof(storage, (1, 4, 4, 4)) is None  # three equal banks fit
    assert _hash_storage_proof(storage, (1, 5, 7))["required_rows"] == 13
    for key in ("MGBFS_EXPERIMENTAL_BITMAP", "MGBFS_SEGMENT_HISTORY_DIRECTORY",
                "MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED", "MGBFS_SEGMENT_RESIDENT_ALPHABET8"):
        assert resident_hash_ceiling(graph, plan, inventory, dict(env, **{key: "1"})) is None
    assert resident_hash_ceiling(graph, plan, inventory[::-1], env) is None
    assert resident_hash_ceiling(graph, plan, inventory[:1], env) is None
    config = _rank_launch_config(plan, graph.digest(), bitmap=True, depth=20, hash_row_ceiling=12)
    assert config["profile_hash_row_ceiling"] == 12 and "profile_hash_row_ceiling" not in plan
    with pytest.raises(ValueError, match="BITMAP_COUNT_PILOT"):
        _rank_launch_config(plan, graph.digest(), bitmap=True, hash_row_ceiling=12)


@pytest.mark.parametrize("preset,source", [
    (preset, source) for preset in ("balanced", "maxmemory")
    for source in ("refusal", "hash_bound", "no_native_stop")
] + [("maxmemory", "hard_timeout"), ("balanced", "live_boundary")])
def test_capacity_screen_stops_on_installed_domain_beyond_the_refusal(preset, source):
    from multigpubfs.production_selection import require_native_selection

    from multigpubfs.memory_admission import DENSE_COORDINATE_RECIPES

    direct = "ranked_dense_affine_matrix" + ("_normal_geometry" if preset == "maxmemory" else "")
    domain = 1 << 30
    certificate = {"domain": domain}
    recipe = dict(DENSE_COORDINATE_RECIPES[direct].evidence(), coordinate_certificate=certificate,
                  logical_owners=[0, 1], generation="direct")
    assert recipe["route_geometry"] == ("balanced" if preset == "maxmemory" else "requested")
    calls = []

    graph = _binary_graph()
    bound = dict(minimum_bytes_per_row=28, total_bytes_by_rank=[28 * (1 << 14)] * 2, optimistic_rows=1 << 15)

    def launch(key, output, depth, cutoff, *, hash_row_ceiling=None, isolated_capacity_ceiling=None):
        calls.append((key, depth))
        if key == "current":
            assert hash_row_ceiling is None
            return dict(_prefix_report(15, 1.), reason="RESOURCE_10", segment_memory_by_rank=[
                dict(resource_detail=dict(reason="hash_lookup_series_limit", completed_depth=15))])
        assert key == direct
        ranks = _mixed_pull_ranks(domain)
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=recipe["coordinate_codec"],
                        bitmap_affine_coordinates=certificate, rows_per_bank=domain // 2,
                        bitmap_storage_bits_per_state=3, bitmap_storage_bytes=3 * domain // 16,
                        actual_queue_capacity=1024, capacity_limit_per_rank=None)
        plan = dict(world=2, shards=1, batch=512, queue_capacity=1024, capacity=1024, state_bytes=8)
        if source == "live_boundary" and len(calls) == 1:
            assert hash_row_ceiling is None and isolated_capacity_ceiling == bound["optimistic_rows"]
            layers = _layers(16) + [1] * (depth - 16)
            return dict(_prefix_report(16, .5), layer_sizes=layers, world=2, graph_digest=graph.digest(),
                        segment_memory_by_rank=ranks, rank_plans=[plan]*2)
        if hash_row_ceiling is not None:
            if source == "hard_timeout":
                raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
            assert hash_row_ceiling == 1 << 15 and source == "hash_bound"
            return dict(_prefix_report(16, .5), reason="PROFILE_HASH_FOOTPRINT", world=2,
                        graph_digest=graph.digest(), segment_memory_by_rank=ranks, rank_plans=[plan]*2)
        if preset == "balanced" and len(calls) == 1:
            return dict(_prefix_report(16, .5), reason="DEADLINE", world=2, graph_digest=graph.digest(),
                        layer_committed_seconds=[i / 40 for i in range(17)],
                        segment_memory_by_rank=ranks, rank_plans=[plan]*2)
        return dict(_prefix_report(depth, .5), world=2, segment_memory_by_rank=ranks, rank_plans=[plan]*2)

    launch.soft_capacity_checkpoint = True
    arms = ("current", direct, "other", "another")
    if source != "refusal":
        arms += ("x", "y", "z", "last")
    key, result = choose_execution(graph, arms, preset, monotonic() + 90, launch,
                                   dense_domains={direct: domain}, dense_recipes={direct: recipe},
                                   capture_counts=lambda *args: False,
                                   reference_storage=bound if source != "refusal" else None,
                                   orbit_bounds=(dict(graph_digest=graph.digest(), certified_reachable_states=domain)
                                                 if source == "live_boundary" else None),
                                   retained_counts=lambda _: False,
                                   hash_stop_supported=source in ("hash_bound", "hard_timeout", "live_boundary"))
    require_native_selection(result, dict.fromkeys(arms, True))
    cap = calls[0][1]
    assert cap >= 16
    if source == "live_boundary":
        assert result["attempts"][0]["capacity_checkpoint"] == "KEEP_LIVE_UNTIL_EXISTING_BOUNDARY"
        assert calls == [(direct, cap)]
        assert result["hash_storage_proof"]["required_rows"] == (1 << 16) + cap - 16
        assert result["status"] == "FIXED_DOMAIN_CAPACITY"
        return
    if source == "hash_bound" or (preset == "balanced" and source == "no_native_stop"):
        assert calls == [(direct, cap)]
        assert result["hash_storage_proof"]["required_rows"] == 1 << 16
        assert "capacity_recovery" not in result and "capacity_stop" not in result["attempts"][0]
        assert result["status"] == "FIXED_DOMAIN_CAPACITY"
    else:
        expected = [(direct, cap), ("current", cap)] if preset == "balanced" else [("current", cap), (direct, 16)]
        if source == "hard_timeout":
            # The optional early-stop search is bounded by the native
            # checkpoint array. HASH gets the ordinary timing depth.
            expected[0] = ("current", result["pilot_depth"])
            expected.insert(0, (direct, cap))
            assert result["shorter_storage_retry_depth"] == 16
        assert calls == expected
        assert result["capacity_recovery"]["layer_sizes"] == _layers(16)
    assert key == direct and result["speed_status"] == "UNVERIFIED"
    assert set(result["screening_deferred_candidates"]) == set(arms) - {name for name, _ in calls}
    production = launch(key, None, 20, None)
    confirms_execution(result, production)
    assert result["production_resident_planes_confirmed"]
    if "hash_storage_proof" in result:
        assert result["production_geometry_confirmed"]
        production["rank_plans"][0] = dict(production["rank_plans"][0], capacity=2048)
        assert confirms_execution(result, production)
        assert result["production_legacy_capacity_by_rank"] == [2048, 1024]
        assert result["production_performance_status"] == "UNVERIFIED"
        production["segment_memory_by_rank"][0]["actual_queue_capacity"] = 512
        assert not confirms_execution(result, production)
        production["segment_memory_by_rank"][0]["actual_queue_capacity"] = 1024
    production["segment_memory_by_rank"][0]["capacity_limit_per_rank"] = 1
    assert not confirms_execution(result, production)
    assert not result["production_resident_planes_confirmed"]


def test_resident_coordinate_planes_require_full_allocation_on_every_rank():
    from multigpubfs.execution_selection import _fixed_coordinate_planes, _retain_fixed_capacity

    domain = 1 << 29
    phase = dict(generation="compact-xor", domain=domain, certificate={"domain": domain})
    ranks = [dict(bitmap_logical_owner=i, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                  bitmap_domain=domain, bitmap_owner_page=0, bitmap_owner_rows=domain // 2,
                  rows_per_bank=domain // 2, bitmap_storage_bits_per_state=3,
                  bitmap_storage_bytes=3 * domain // 16, capacity_limit_per_rank=None) for i in (1, 0)]
    report = dict(world=2, segment_memory_by_rank=ranks)
    proof = _fixed_coordinate_planes(report, phase)
    assert proof["owners"] == [1, 0]
    for layout in (dict(schema=1, owner_axes=[0], execution_status="NATIVE_EXPLICIT_LAYOUT_V1"),
                   dict(schema=2, owner_axes=[], owner_world=2, owner_mode="cyclic_rank",
                        execution_status="NATIVE_CYCLIC_LAYOUT_V2")):
        transformed = dict(phase, layout_request_digest="verified", shape=[{}, {}],
                           certificate=dict(domain=domain, prime=2, layout=layout))
        assert _fixed_coordinate_planes(report, transformed) == proof
        layout["owner_axes"] = [1]
        assert _fixed_coordinate_planes(report, transformed) is None
    trial = dict(candidate="dense", fixed_domain=proof, scope="MATCHED_PREFIX", layer_sizes=[1, 28])
    choice, selection = _retain_fixed_capacity("current", dict(attempts=[trial]), {"dense": domain})
    assert choice == "dense" and selection["speed_status"] == "UNVERIFIED"
    ranks[1]["bitmap_storage_bytes"] -= 8
    assert _fixed_coordinate_planes(report, phase) is None


def test_fixed_allocation_cannot_replace_completed_or_proven_plan():
    from multigpubfs.execution_selection import _retain_fixed_capacity

    trial = dict(candidate="fixed", fixed_domain={"domain": 32}, layer_sizes=[1, 2],
                 scope="MATCHED_PREFIX")
    decision = dict(attempts=[trial, dict(candidate="other", scope="MATCHED_PREFIX")])
    assert _retain_fixed_capacity("other", decision, {"other": 32})[0] == "other"
    decision["attempts"].append(dict(candidate="other", scope="FULL_BFS"))
    assert _retain_fixed_capacity("other", decision, {})[0] == "other"


@pytest.mark.parametrize("preset,base", [("balanced", "current"), ("maxmemory", "current"),
                                        ("balanced", "balanced_default")])
def test_pressure_screen_measures_arena_and_reference_before_deferring_variants(preset, base):
    from multigpubfs.process_control import NativeGraphAdmissionError
    from multigpubfs.production_selection import require_native_selection

    graph = _binary_graph(None)
    domain = 1 << 64
    allocation = dict(scope="FIXED_DEVICE_ARENAS", domain=domain, bits=3,
                      owner_ends=[1 << 58, 1 << 59], allocated_bytes_by_rank=[3 << 60] * 2)
    calls, depths = [], set()

    def launch(key, target, depth, end):
        calls.append(key)
        depths.add(depth)
        if key == "ranked_dense":
            raise NativeGraphAdmissionError("no room", "BITMAP_DOMAIN_NO_VRAM")
        if key == base:
            return _prefix_report(depth, 0.01)
        assert key == "dihedral_dense"
        return dict(_prefix_report(depth, 0.3), graph_digest=graph.digest(),
                    orbit_full_domain_allocation=allocation, topspin_rank_domain=domain,
                    orbit_full_domain_certified=True)

    candidates = (base, "dihedral_dense", "hash_affine_packed_permutation",
                  "ranked_dense", "ranked_dense_grouped")
    if base == "current":
        # The remaining orbits are catalogued but
        # cannot be required to have measurements in this round.
        candidates += ("ranked_dense_owner", "hash_dedup_alternate_compact",
                       "dihedral_dense_2bit", "dihedral_dense_packed3bit")
    if preset == "maxmemory":
        allocation.update(bits=2, allocated_bytes_by_rank=[2 << 60] * 2)
        candidates = (*candidates[:2], "dihedral_dense_3bit", *candidates[2:])
    kw = {"fixed_orbits" if base == "current" else "local_orbits":
          tuple(k for k in candidates if k.startswith("dihedral_dense"))}
    selected, report = choose_execution(
        graph, candidates, preset, monotonic() + 110, launch, **kw,
        first_probe="dihedral_dense" if preset == "balanced" else None,
        dense_domains={k: domain for k in candidates if k.startswith("ranked_dense")},
        capacity_inventory=[{"free_bytes": 1 << 62}, {"free_bytes": 1 << 61}],
        capture_counts=lambda *args: False)
    assert selected == "dihedral_dense" and report["speed_status"] == "UNVERIFIED"
    assert depths == {report["pilot_depth"]}
    assert len(calls) == 3 and calls[-1] == "ranked_dense"
    if preset == "maxmemory":
        assert report["bitmap_before_wide_arena"]
    assert report["screening_deferred_candidates"] == [k for k in candidates if k not in calls]
    require_native_selection(report, dict.fromkeys(candidates, True))


def test_joint_pilot_value_keeps_complementary_measurements_and_branch_deadlines():
    from multigpubfs.pilot_value import Probe, choose_probe, posterior

    # Neither signal alone changes the best execution. Together they
    # distinguish the two worlds in which the alternative saves 40 s.
    plans = {"safe": (60,) * 4, "alternative": (20, 120, 120, 20)}
    probes = [Probe("frontier", (0, 0, 1, 1), (3,) * 4),
              Probe("exchange", (0, 1, 0, 1), (4,) * 4)]
    weights = (1,) * 4
    assert choose_probe(weights, plans, probes, 7, horizon=1)["probe"] is None
    assert choose_probe(weights, plans, probes, 6)["probe"] is None
    assert choose_probe(weights, plans, probes, 7)["expected_seconds"] == pytest.approx(47)
    assert posterior(weights, (1, 0, 0, 1)) == (0.5, 0, 0, 0.5)
    assert posterior(weights, (0,) * 4) is None


def test_optional_completion_uses_only_observed_work_and_preserves_uncertainty():
    from multigpubfs.pilot_value import completion_decision

    sizes = (1,) * 17
    stamps = [i / 32 for i in range(17)]
    assert completion_decision(sizes, None, 30, 1., 5.5) is None
    assert completion_decision(sizes, stamps, 30, 1., 5.5)["decision"] == "TRY_COMPLETION"
    assert completion_decision(sizes, stamps, 20000, 1., 5.5)["decision"] == "CONTINUE_SCREEN"

    # The first second is replay. Of 80 outstanding expansions, one
    # belongs to the next layer. A deadline is not a noiseless forecast.
    wider = completion_decision(sizes, stamps, 96, 1., 3., remaining=18., screening_cost=4.)
    slot, extended = wider["window"]["choices"]
    p = (2 / (2 + 1 / 32)) * (2 / (2 + 79 / 32))
    assert min(slot["net_seconds_range"]) == pytest.approx(4 * p - 3 * (1 - p))
    assert wider["decision"] == "TRY_COMPLETION"
    assert wider["window"]["seconds"] == 18. - 4. - 3.
    assert wider["net_seconds_range"] == extended["net_seconds_range"]
    assert min(extended["net_seconds_range"]) > min(slot["net_seconds_range"])
    tail = completion_decision(sizes, stamps, 20000, 1., 3., remaining=18., screening_cost=4.)
    assert tail["decision"] == "CONTINUE_SCREEN"
    assert tail["window"]["seconds"] == 0.


def test_completion_after_timeout_charges_restart_and_preserves_screen_budget():
    from multigpubfs.pilot_value import completion_retry

    sizes = [1] * 81
    stamps = [i / 20 for i in range(81)]
    # Four seconds of committed work, one of startup. Without a checkpoint
    # the proposed deadline must pay that same cost again.
    decision = completion_retry(sizes, stamps, 100, 5., 32., 6.)
    assert decision["prefix_replay_seconds"] == 5.
    assert decision["seconds"] == 32. - 6.
    assert min(decision["net_seconds_range"]) > 0
    assert completion_retry(sizes, stamps, 100, 5., 9., 6.) is None
    assert completion_retry(sizes, stamps, 100, 5., 32., 0.) is None
    assert completion_retry(sizes, stamps, 10000, 5., 32., 6.) is None


def test_live_observation_must_pay_for_the_next_committed_layer():
    from multigpubfs.pilot_value import completion_retry

    sizes = [1] * 81
    stamps = [i / 20 for i in range(81)]
    reason = {}
    assert completion_retry(sizes, None, 100, 5., 32., 0., live=True, diagnostics=reason) is None
    assert reason["decision"] == "INSUFFICIENT_EVIDENCE"
    assert completion_retry(sizes, stamps, 10000, 5., 32., 0., live=True, diagnostics=reason) is None
    assert reason["decision"] == "NO_ROBUST_GAIN"
    live = completion_retry(sizes, stamps, 100, 5., 32., 0., live=True)
    assert live["decision"] == "CHECK_NEXT_LAYER" and live["replay_seconds"] == 5.
    assert live["prefix_replay_seconds"] == 0.
    # At the limiting observation the recent-block posterior gives zero
    # advantage to continuing. Stop at x costs x and timeout costs 32 s.
    x = live["next_layer_limit_seconds"]
    scale = 19 * (.05 + x)
    failure = (scale / (scale + 32 - x)) ** 2
    assert (1 - failure) * (5 + x) == pytest.approx(failure * (32 - x))
    plain = completion_retry(sizes, stamps, 100, 5., 32., 0., live=True, observe=False)
    assert plain["decision"] == "EXTEND"
    assert min(live["net_seconds_range"]) > min(plain["net_seconds_range"])
    assert completion_retry(sizes, stamps, 100, 5., 1.5, 0., live=True)["seconds"] <= 1.5
    # A different unit of time must not change the action, the phase reset
    # or the part of the budget that belongs to the screen.
    scale = 1 / 1000
    scaled = completion_retry(sizes, [t * scale for t in stamps], 100, 5 * scale, 32 * scale, 0., live=True)
    assert scaled["decision"] == live["decision"]
    assert scaled["next_layer_limit_seconds"] == pytest.approx(x * scale)
    assert scaled["net_seconds_range"] == pytest.approx([gain * scale for gain in live["net_seconds_range"]])


def test_sparse_history_shortcut_requires_memory_refusal_and_no_dense_finalist():
    from multigpubfs.execution_selection import _prefer_allocated_history

    fixed = dict(candidate="fixed", scope="MATCHED_PREFIX", layer_sizes=[1, 3, 5],
                 fixed_domain=dict(scope="FIXED_DEVICE_ARENAS", domain=1 << 30))
    refusal = dict(candidate="bitmap", admission="BITMAP_DOMAIN_NO_VRAM")
    screen = dict(status="MEASURED", scope="MATCHED_PREFIX", selected="current",
                  attempts=[fixed, refusal, dict(candidate="current", scope="MATCHED_PREFIX")],
                  compared_seconds={"current": 0.01, "fixed": 0.2})

    def choose(*finalists):
        return _prefer_allocated_history(screen, "current", finalists, ("fixed",), {"bitmap": 1 << 30})

    key, decision = choose("current", "hash")
    assert key == "fixed" and decision["speed_status"] == "UNVERIFIED"
    assert decision["prefix_choice"] == "current" and "compared_seconds" not in decision
    assert choose("current", "bitmap") is None
    assert choose("current", "fixed") is None
    screen["status"] = "PHYSICAL_PEAK_UNAVAILABLE"
    fixed["fixed_domain"]["allocated_bytes_by_rank"] = [100, 100]
    peer = dict(fixed, candidate="wide", fixed_domain=dict(fixed["fixed_domain"],
                                                           allocated_bytes_by_rank=[140, 140]))
    screen["attempts"].append(peer)
    args = (screen, "current", ["current", "hash", "fixed"], ("fixed", "wide"), {})
    key, chosen = _prefer_allocated_history(*args, capacity=True)
    assert key == "fixed" and chosen["deferred_finalists"] == ["current", "hash"]
    peer["fixed_domain"]["allocated_bytes_by_rank"][1] = 90
    assert _prefer_allocated_history(*args, capacity=True) is None
    screen["status"] = "MEASURED"
    refusal["admission"] = "PILOT_DEADLINE"
    assert choose("current", "hash") is None


def test_capacity_screen_survives_finalist_timeouts_but_not_a_new_arena_refusal():
    from multigpubfs.execution_selection import _retain_fixed_capacity
    trial = dict(candidate="fixed", fixed_domain={"domain": 32}, layer_sizes=[1, 2],
                 scope="MATCHED_PREFIX")
    final = dict(candidate="fixed", reason="PILOT_DEADLINE")
    decision = dict(attempts=[trial, dict(candidate="current", reason="PILOT_DEADLINE"), final])
    assert _retain_fixed_capacity("current", decision, {})[0] == "fixed"
    final["admission"] = "DENSE_BITMAP_NO_VRAM"
    assert _retain_fixed_capacity("current", decision, {})[0] == "current"


@pytest.mark.parametrize("seconds,from_trial", [(8, False), (110, False), (8, True), (8, "projection")])
def test_cluster_certified_screen_budget_can_reach_later_work(seconds, from_trial, monkeypatch):
    from multigpubfs import execution_selection
    from multigpubfs.distributed_launch import _execution_pilot_bound

    # A committed prefix cannot take less wall time than its native work.
    clock = [0.]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    start = list(range(13))
    moves = []
    for offset in range(12):
        move = start.copy()
        move[offset:offset + 2] = reversed(move[offset:offset + 2])
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    from multigpubfs.transport_evidence import _PILOT_DEPTH
    prefix = execution_selection.startup_prefix(graph, seconds)
    screen, states, certified = _execution_pilot_bound(prefix)
    assert states == sum(certified[:screen+1])
    lo = execution_selection._PAIRED_OBSERVATIONS
    hi = min(len(certified), _PILOT_DEPTH)
    cost = [sum(certified[:depth]) for depth in range(hi+1)]
    def exposure(d):
        return max(cost[d]/cost[lo], cost[hi]/cost[d], d/lo, hi/d)
    assert exposure(screen) == min(exposure(d) for d in range(lo, hi+1))
    assert certified[34] == 249_909_685

    calls = []

    def launch(key, _target, depth, _deadline):
        calls.append((key, depth))
        time = {"plain": 0.13, "challenger": 0.15}[key]
        if depth > screen:
            time = {"plain": 2.0, "challenger": 1.0}[key]
        assert clock[0] + time <= _deadline
        clock[0] += time
        report = dict(_prefix_report(depth, time), layer_sizes=list(certified[:depth + 1]),
                    layer_committed_seconds=[time * (n / cost[depth]) for n in cost[:depth + 1]])

        if from_trial is True and depth == screen and key == "challenger":
            report.update(graph_digest=graph.digest(), topspin_rank_domain=sum(certified),
                          orbit_reachable_states=sum(certified))
        return report

    winner, evidence = choose_execution(
        graph, ("plain", "challenger"), "balanced", clock[0] + seconds, launch,
        pilot_depth=screen, pilot_layer_sizes=certified,
        orbit_bounds=(dict(graph_digest=graph.digest(), certified_reachable_states=sum(certified))
                      if from_trial == "projection" else None),
        reference_prefix=dict(layer_sizes=[1], stop="LIMIT") if from_trial else None,
    )
    if from_trial == "projection":
        assert evidence["attempts"][0]["certified_reachable_states"] == sum(certified)
    if from_trial:
        final = evidence["final_round"]
        assert final["reachability_source"] == "SCREENING"
        assert final["attempts"][0]["certified_reachable_states"] == sum(certified)
        assert "certified_reachable_states" not in final["cpu_prefix"]
    assert calls[:2] == [("plain", screen), ("challenger", screen)]
    deeper = calls[2][1]
    assert deeper > screen and calls[2:] == [("plain", deeper), ("challenger", deeper)]
    # Both launches owe their own measured prefix. Only the sum must
    # fit the remaining window. No forecast sees future trial prices.
    available = seconds - 0.13 - 0.15
    affordable = [d for d in range(screen, hi+1)
                  if (0.13 + 0.15) * max(d/screen, cost[d]/cost[screen]) <= available]
    assert evidence["screening"]["certified_coverage_ceiling"] == max(affordable)
    price = evidence["screening"]["certified_replay"]
    assert price["probe"] and price["depth"] == deeper <= max(affordable)
    assert sum(price["launch_budgets"].values()) == pytest.approx(available)
    assert {r["candidate"]: r["budget_seconds"] for r in evidence["final_round"]["attempts"]} == (
        pytest.approx(price["launch_budgets"]))
    assert price["net_seconds"] > 0
    assert winner == "challenger" and evidence["matched_depth"] == deeper
    assert evidence["matched_layer_sizes"] == list(certified[:deeper + 1])


@pytest.mark.parametrize("route,count,seconds,winner", [
    ("permutation-self-loop", 9_000, 1.0, True),
    ("permutation-self-loop", 9_000, 3.0, False),
    ("permutation-self-loop", 18_000, 1.0, False),
    ("all-generators", 9_000, 1.0, False),
])
def test_generic_loop_filter_requires_a_runtime_receipt_and_matched_benefit(route, count, seconds, winner):
    baseline, filtered = "current", "hash_loop_free"
    geometry = dict(world=2, shards=8, batch=512, queue_capacity=4096, capacity=32768, state_bytes=16)

    def launch(candidate, _output, depth, _deadline):
        alternative = candidate == filtered
        rank = dict(segment_strategy="batch", exact_exchange=True, packet_transport=None,
                    candidate_route=route if alternative else "all-generators",
                    exact_batch_routed_candidates=count if alternative else 18_000, admitted_batch=512)
        return dict(_prefix_report(depth, seconds if alternative else 2.0),
                    world=2, rank_plans=[geometry, geometry], segment_memory_by_rank=[rank.copy(), rank.copy()])

    chosen, evidence = choose_execution(
        _binary_graph(), (baseline, filtered), "balanced", monotonic() + 3, launch, pilot_depth=14,
    )
    assert chosen == (filtered if winner else baseline)
    if winner:
        assert evidence["loop_route_comparison"]["filtered_candidates_by_rank"] == [count, count]
        production = launch(filtered, None, evidence["matched_depth"], None)
        assert confirms_execution(evidence, production)
        production["segment_memory_by_rank"][1]["candidate_route"] = "all-generators"
        assert not confirms_execution(evidence, production)


@pytest.mark.parametrize("savings_in_window", [True, False])
def test_loop_filter_matches_timed_pilots_on_heavy_commits(savings_in_window):
    baseline, filtered = "current", "hash_loop_free"
    geometry = dict(world=2, shards=8, batch=512, queue_capacity=4096, capacity=32768, state_bytes=16)

    def launch(candidate, _output, _depth, _deadline):
        alternative = candidate == filtered
        last = 14 if alternative else 16
        seconds = 0.1 if alternative else 0.2
        checkpoints = list(range(0, (last + 1) * 1000, 1000))
        if alternative:
            checkpoints = [
                count - 500 * (index if savings_in_window else min(index, 8))
                for index, count in enumerate(checkpoints)
            ]
        rank = dict(segment_strategy="batch", exact_exchange=True, packet_transport=None,
                    candidate_route="permutation-self-loop" if alternative else "all-generators",
                    exact_batch_committed_candidates=checkpoints, admitted_batch=512,
                    exact_batch_routed_candidates=25_000 if alternative else 18_000)
        return dict(_prefix_report(last, seconds * last), reason="DEADLINE", world=2,
                    rank_plans=[geometry, geometry], segment_memory_by_rank=[rank.copy(), rank.copy()],
                    layer_committed_seconds=[seconds * depth for depth in range(last + 1)])

    chosen, evidence = choose_execution(
        _binary_graph(), (baseline, filtered), "balanced", monotonic() + 3, launch, pilot_depth=17,
    )
    if savings_in_window:
        assert chosen == filtered
        first, last = evidence["heavy_window_checkpoints"]
        assert evidence["matched_depth"] == last == 14
        comparison = evidence["loop_route_comparison"]
        assert comparison["expansion_checkpoints"] == [first, last]
        assert comparison["filtered_candidates_by_rank"] == [500 * (last - first)] * 2
        assert comparison["control_candidates_by_rank"] == [1000 * (last - first)] * 2
    else:
        assert chosen == baseline
        assert evidence["loop_route_comparison"] == "NO_CANDIDATE_REDUCTION"


@pytest.mark.parametrize("memory_stop", [True, False])
@pytest.mark.parametrize("medium,folded", [("disk", False), ("tmpfs", False), ("tmpfs", True)])
def test_cold_history_prefix_can_replace_capacity_failure_but_not_timeout(memory_stop, medium, folded):
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, COLD_HISTORY_REDUCED_ARMS, TMPFS_HISTORY_ARM

    cold = COLD_HISTORY_ARM if medium == "disk" else TMPFS_HISTORY_ARM
    if folded:
        cold = COLD_HISTORY_REDUCED_ARMS[cold]
    quota_field = "disk_budget_bytes" if medium == "disk" else "tmpfs_budget_bytes"
    cold_rank = {
        "banks": 3,
        "segment_strategy": "batch",
        "exact_exchange": True,
        "packet_transport": None,
        "exact_cold_history": {
            "rows": 64,
            "disk_bytes": 2048,
            "peak_disk_bytes_upper_bound": 4096,
            "ram_budget_bytes": 1 << 20,
            "disk_budget_bytes": 4 << 20,
        },
    }
    if medium == "tmpfs":
        cold_rank["exact_cold_history"] = {
            "storage_medium": "tmpfs",
            "rows": 64,
            "storage_bytes": 2048,
            "peak_storage_bytes_upper_bound": 4096 + (1 << 20),
            "ram_budget_bytes": 1 << 20,
            "tmpfs_budget_bytes": 4 << 20,
            "tmpfs_page_reserve_bytes": 1 << 20,
        }

    if folded:
        cold_rank.update(traversal_input_generators=12, traversal_active_generators=4)

    def launch(candidate, target, depth, phase_end):
        if candidate == cold:
            return dict(_prefix_report(depth, 2.0), world=2, segment_memory_by_rank=[cold_rank] * 2)
        report = _prefix_report(depth - 1, 1.0)
        report["reason"] = "RESOURCE_10" if memory_stop else "TIME_LIMIT"
        if memory_stop:
            report["segment_memory_by_rank"] = [
                {"resource_detail": {"reason": "segment_budget", "completed_depth": depth - 1}}]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("resident", cold), "balanced", monotonic() + 3, launch, pilot_depth=14
    )
    if memory_stop:
        assert selected == cold
        assert evidence["status"] == "CAPACITY_FALLBACK_UNVERIFIED"
        assert evidence["speed_status"] == "UNVERIFIED"
        assert evidence["cold_history_committed_depth"] == 14
        assert evidence["cold_history_layer_sizes"] == _layers(14)
        assert evidence["selected_cold_history_by_rank"] == [cold_rank["exact_cold_history"]] * 2

        shorter = dict(_prefix_report(13, 2.0), world=2, reason="RESOURCE_10",
                       segment_memory_by_rank=[cold_rank] * 2)
        assert not confirms_execution(evidence, shorter)
        assert evidence["production_cold_history_matched_depth"] == 13

        if folded:
            assert evidence["selected_generator_counts"] == [12, 4]
            wrong_active_count = dict(cold_rank, traversal_active_generators=5)
            different_reduction = dict(shorter, segment_memory_by_rank=[wrong_active_count] * 2)
            assert not confirms_execution(evidence, different_reduction)
            assert evidence["production_generator_counts"] == [12, 5]

        changed_rank = dict(cold_rank,
                            exact_cold_history=dict(cold_rank["exact_cold_history"], **{quota_field: 8 << 20}))
        changed_quota = dict(shorter, segment_memory_by_rank=[changed_rank, cold_rank])
        assert not confirms_execution(evidence, changed_quota)
        assert evidence["production_performance_status"] == "UNVERIFIED_COLD_HISTORY"
        differing_layer = dict(changed_quota, layer_sizes=[*_layers(13), _layers(14)[-1] + 1])
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
            confirms_execution(evidence, differing_layer)
    else:
        assert selected == "resident"
        assert evidence["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("capacity,stop,placement,screening,recover", [
    ("hash_lookup_series_limit", "PROFILE_LAYER_LIMIT", True, False, True),
    ("segment_budget", "TIME_LIMIT", True, False, True),
    ("hash_lookup_series_limit", "TIME_LIMIT", True, True, True),
    ("hash_lookup_series_limit", "SAME_DEPTH", True, False, False),
    ("hash_lookup_series_limit", "RESOURCE_10", True, False, False),
    ("hash_lookup_series_limit", "PROFILE_LAYER_LIMIT", False, False, False),
    ("stale_depth", "TIME_LIMIT", True, False, False),
    ("missing_depth", "TIME_LIMIT", True, False, False),
    (None, "TIME_LIMIT", True, False, False),
])
def test_mapped_hash_prefix_replaces_a_confirmed_capacity_failure(capacity, stop, placement, screening, recover):
    mapped = "hash_index_hybrid"
    cap = 15
    target_depth = cap if stop == "PROFILE_LAYER_LIMIT" else cap - 1
    failed_depth = target_depth if stop == "SAME_DEPTH" else cap - 2
    geometry = dict(world=1, shards=8, batch=512, queue_capacity=4096, capacity=32768, state_bytes=16)
    rank = dict(admitted_batch=384, hash_snapshot_mapped_host_installations=int(placement),
                hash_snapshot_mapped_peak_bytes=(32 << 20) if placement else 0)

    def launch(candidate, _output, depth, _deadline):
        if depth == 42 or candidate not in {"resident", mapped}:
            raise ProfileBudgetExpired("pilot deadline")
        if candidate == "resident":
            report = _prefix_report(failed_depth, 1.0)
            if capacity is None:
                return dict(report, reason="TIME_LIMIT")
            detail = {"reason": capacity, "completed_depth": failed_depth}
            if capacity in {"stale_depth", "missing_depth"}:
                detail = {"reason": "segment_budget"}
                if capacity == "stale_depth":
                    detail["completed_depth"] = failed_depth - 1
            return dict(report, reason="RESOURCE_10", segment_memory_by_rank=[{"resource_detail": detail}])
        report = _prefix_report(target_depth, 3.0)
        # The contender's unbound stop cannot establish a deeper checkpoint.
        receipt = dict(rank, resource_detail={"reason": "segment_budget"}) if stop == "RESOURCE_10" else rank
        return dict(report, reason="TIME_LIMIT" if stop == "SAME_DEPTH" else stop,
                    rank_plans=[geometry], segment_memory_by_rank=[receipt])

    candidates = ("resident", mapped, "dense", "other") if screening else ("resident", mapped)
    selected, evidence = choose_execution(
        _binary_graph(None), candidates, "maxmemory", monotonic() + (15 if screening else 3),
        launch, pilot_depth=42 if screening else cap,
    )
    assert selected == (mapped if recover else "resident")
    reference = next(row for row in evidence["attempts"] if row["candidate"] == "resident" and "last_depth" in row)
    if capacity in {"stale_depth", "missing_depth"}:
        assert "capacity_stop" not in reference
    elif capacity:
        assert reference["capacity_stop_depth"] == failed_depth
    if not recover:
        assert "capacity_recovery" not in evidence
        return
    assert evidence["status"] == "CAPACITY_FALLBACK_UNVERIFIED"


    assert evidence["speed_status"] == "UNVERIFIED"
    if screening:
        assert evidence["screening"]["status"] == "CAPACITY_FALLBACK_UNVERIFIED"
        assert evidence["final_round"]["status"] == "INCONCLUSIVE"
    assert evidence["selected_rank_geometry"] == [geometry]
    assert evidence["selected_admitted_batches"] == [384]
    refusal = "HASH_SERIES_LIMIT" if capacity == "hash_lookup_series_limit" else "SEGMENT_MEMORY_BUDGET"
    assert evidence["capacity_recovery"] == {
        "failed_candidate": "resident", "reason": refusal, "failed_depth": failed_depth, "candidate": mapped,
        "layer_sizes": _layers(target_depth), "complete": False,
    }
    attempt = next(row for row in evidence["attempts"] if row["candidate"] == mapped)
    assert attempt["mapped_hash_index_installations_by_rank"] == [1]
    assert attempt["mapped_hash_index_peak_bytes_by_rank"] == [32 << 20]
    production = launch(mapped, None, cap, None)
    assert not confirms_execution(evidence, production)  # Coverage does not certify speed.
    assert evidence["production_mapped_hash_index_installations_by_rank"] == [1]
    production["layer_sizes"][-1] += 1
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(evidence, production)


@pytest.mark.parametrize("matches", [True, False])
def test_tmpfs_guard_invalidation_preserves_only_the_exact_prefix(matches):
    from multigpubfs.execution_selection import _cold_history_evidence
    from multigpubfs.memory_admission import TMPFS_HISTORY_ARM

    selection = dict(selected=TMPFS_HISTORY_ARM, status="MEASURED",
                     scope="FULL_BFS", matched_layer_sizes=_layers(4))
    report = dict(_prefix_report(3, 0.75), world=1, reason="RESOURCE_10")
    report["segment_memory_by_rank"] = [dict(
        banks=3, segment_strategy="batch", exact_exchange=True, packet_transport=None,
        exact_cold_history=dict(storage_medium="tmpfs-unverified", tmpfs_swap_guard="cgroup-v2-zero-swap",
                                tmpfs_swap_guard_verified=False, rows=32, storage_bytes=2048,
                                peak_storage_bytes_upper_bound=8192, ram_budget_bytes=1 << 20,
                                tmpfs_budget_bytes=4 << 20, tmpfs_page_reserve_bytes=4096),
    )]
    assert _cold_history_evidence(report, "tmpfs") is None
    if not matches:
        report["layer_sizes"][-1] += 1
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
            confirms_execution(selection, report)
        return

    assert not confirms_execution(selection, report)
    assert report["layer_sizes"] == _layers(3)
    assert selection["production_performance_status"] == "UNVERIFIED_COLD_HISTORY"
    assert selection["production_cold_history_by_rank"][0]["tmpfs_swap_guard_verified"] is False


def test_grouped_tmpfs_receipt_binds_the_group_of_each_rank():
    from multigpubfs.execution_selection import _cold_history_evidence

    def rank(index, count, stamp):
        history = dict(storage_medium="tmpfs", tmpfs_swap_guard="cgroup-v2-zero-swap", tmpfs_swap_guard_verified=True,
                       rows=32, storage_bytes=2048, peak_storage_bytes_upper_bound=8192, ram_budget_bytes=1 << 20,
                       tmpfs_budget_bytes=4 << 20, tmpfs_page_reserve_bytes=4096,
                       tmpfs_groups_sha256=stamp, tmpfs_group_index=index, tmpfs_group_ranks=count)
        return dict(banks=3, segment_strategy="batch", exact_exchange=True, packet_transport=None,
                    exact_cold_history=history)

    digest = "f" * 64
    report = dict(world=3, segment_memory_by_rank=[rank(0, 2, digest), rank(1, 1, digest), rank(0, 2, digest)])
    rows = _cold_history_evidence(report, "tmpfs")
    assert [row["tmpfs_group_index"] for row in rows] == [0, 1, 0]
    assert [row["tmpfs_groups_sha256"] for row in rows] == [digest] * 3
    for invalid in (rank(0, 1, digest), rank(1, 1, "a" * 64), rank(2, 1, digest)):
        report["segment_memory_by_rank"][1] = invalid
        assert _cold_history_evidence(report, "tmpfs") is None


@pytest.mark.parametrize("scenario,expected", [
    ("both_limited", "hash_cold_history"),
    ("ssd_not_exercised", "hash_index_hybrid"),
    ("complete_alternative", "other"),
    ("live_alternative", "other"),
    ("archive_requested", "resident"),
    ("conflicting_prefix", None),
])
def test_known_storage_stops_are_ranked_as_count_only_coverage(scenario, expected):
    cold, hybrid = "hash_cold_history", "hash_index_hybrid"
    candidates = ("resident", hybrid, cold, "other")

    def launch(candidate, _output, depth, _deadline):
        if candidate == "other":
            if scenario == "complete_alternative":
                return dict(_prefix_report(depth, 3.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
            if scenario == "live_alternative":
                return dict(_prefix_report(depth - 3, 3.0), reason="TIME_LIMIT")
            raise ProfileBudgetExpired("pilot deadline")
        committed = depth - {"resident": 4, hybrid: 3, cold: 2}[candidate]
        resource = {"completed_depth": committed, "reason": "segment_budget"}
        rank = {"resource_detail": resource}
        if candidate == hybrid:
            rank.update(hash_snapshot_mapped_host_installations=1, hash_snapshot_mapped_peak_bytes=8 << 20)
        if candidate == cold:
            resource.update(reason="exact_cold_history_retire", detail="EXACT_HISTORY_DISK_LIMIT")
            exercised = scenario != "ssd_not_exercised"
            rank.update(banks=3, exact_exchange=True, segment_strategy="batch", packet_transport=None,
                        exact_cold_history={"rows": 64 if exercised else 0, "disk_bytes": 2048 if exercised else 0,
                                            "peak_disk_bytes_upper_bound": 4096, "ram_budget_bytes": 1 << 20,
                                            "disk_budget_bytes": 4 << 20})
        report = dict(_prefix_report(committed, 1.0), world=1, reason="RESOURCE_10", segment_memory_by_rank=[rank])
        if candidate == cold and scenario == "conflicting_prefix":
            report["layer_sizes"][depth - 4] += 1
        return report

    options = dict(pilot_depth=16, save_all_states=scenario == "archive_requested")
    graph = _binary_graph(16)
    if expected is None:
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
            choose_execution(graph, candidates, "maxmemory", monotonic() + 3, launch, **options)
        return

    selected, evidence = choose_execution(graph, candidates, "maxmemory", monotonic() + 3, launch, **options)
    assert selected == expected
    if selected == "resident":
        assert "capacity_recovery" not in evidence
        return
    assert evidence["speed_status"] == "UNVERIFIED"
    if scenario == "complete_alternative":
        assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        return

    assert evidence["status"] == "CAPACITY_FALLBACK_UNVERIFIED"
    coverage = evidence["capacity_recovery"]
    assert coverage["layer_sizes"] == _layers(14 if selected == cold else 13)
    assert coverage["reason"] == "SEGMENT_MEMORY_BUDGET" and coverage["failed_depth"] == 12
    assert not coverage["complete"]
    assert coverage.get("candidate_stop") == {
        cold: "EXACT_HISTORY_DISK_LIMIT", hybrid: "SEGMENT_MEMORY_BUDGET",
    }.get(selected)
    shorter = dict(launch(selected, None, 16, None), layer_sizes=_layers(12))
    assert not confirms_execution(evidence, shorter)
    shorter["layer_sizes"][-1] += 1
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(evidence, shorter)


@pytest.mark.parametrize("seconds,active,transport,winner", [
    (1.0, 9, None, True), (3.0, 9, None, False), (1.0, 20, None, False),
    (1.0, 9, "compact", True), (1.0, 9, "exact", False), (1.0, 20, "compact", False),
])
def test_reduced_generator_arm_requires_measured_win_and_runtime_receipt(seconds, active, transport, winner):
    reduced = "hash_generator_reduced_compact" if transport else "hash_generator_reduced"
    counts = {"traversal_input_generators": 20, "traversal_active_generators": active,
              "exact_exchange": transport is not None,
              "packet_transport": {"protocol": "nccl_compact_credit_v2"} if transport == "compact" else None}

    def launch(candidate, _output, depth, _deadline):
        report = _prefix_report(depth, seconds if candidate == reduced else 2.0)
        if candidate == reduced:
            report.update(world=2, segment_memory_by_rank=[counts.copy(), counts.copy()])
        return report

    chosen, evidence = choose_execution(_binary_graph(), ("current", reduced), "balanced", monotonic() + 3, launch)
    assert chosen == (reduced if winner else "current")
    if winner:
        assert confirms_execution(evidence, launch(reduced, None, evidence["matched_depth"], None))
        assert evidence["production_generator_counts"] == [20, 9]
        if transport:
            assert evidence["production_transport_confirmed"]
    elif transport == "exact":
        assert evidence["attempts"][-1]["comparison_excluded"] == "SEGMENTED_EXCHANGE_NOT_VERIFIED"


@pytest.mark.parametrize("transport", [None, "compact", "exact"])
def test_folded_alternate_hash_requires_both_production_receipts(transport):
    from multigpubfs.memory_admission import HashTraversalRecipe

    recipe = HashTraversalRecipe(dedup="alternate", generators="reduced", transport=transport)
    candidate_name = recipe.candidate
    packet = {"protocol": "nccl_compact_credit_v2"} if transport == "compact" else None

    def launch(candidate, _target, depth, _deadline):
        alternate = candidate == candidate_name
        report = _prefix_report(depth, 1.0 if alternate else 2.0)
        if alternate:
            report.update(world=2, segment_memory_by_rank=[
                dict(segment_strategy="warp", traversal_input_generators=20, traversal_active_generators=9,
                     exact_exchange=transport is not None, packet_transport=packet)
                for _ in range(2)
            ])
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("current", candidate_name), "balanced", monotonic() + 3, launch,
    )
    assert selected == candidate_name
    assert evidence["selected_generator_counts"] == [20, 9]
    evidence["launch_segment_strategy"] = "warp"
    production = launch(selected, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    if transport is not None:
        assert evidence["attempts"][-1]["transport"] == transport
        assert evidence["production_transport_confirmed"]

    for rank in production["segment_memory_by_rank"]:
        rank["traversal_active_generators"] = 10
    assert not confirms_execution(evidence, production)
    production = launch(selected, None, evidence["matched_depth"], None)
    production["segment_memory_by_rank"][-1]["segment_strategy"] = "batch"
    with pytest.raises(RuntimeError, match="EXECUTION_HASH_DEDUP_STRATEGY_MISMATCH"):
        confirms_execution(evidence, production)
    if transport is not None:
        production = launch(selected, None, evidence["matched_depth"], None)
        production["segment_memory_by_rank"][-1]["packet_transport"] = (
            None if transport == "compact" else {"protocol": "nccl_compact_credit_v2"}
        )
        assert not confirms_execution(evidence, production)
        assert evidence["production_transport_confirmed"] is False


@pytest.mark.parametrize("missing_archive", [None, "current", "hash_generator_reduced"])
def test_reduced_generator_archive_compares_only_exported_layers(missing_archive):
    reduced = "hash_generator_reduced"
    modulus = 1 << 30
    graph = GraphDefinition.matrix(
        2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1],
    )

    def launch(candidate, _output, depth, _deadline):
        folded = candidate == reduced
        seconds = 1.0 if folded else 2.0
        report = _prefix_report(depth, seconds)
        report["segment_memory_by_rank"] = [{
            "traversal_input_generators": 3,
            "traversal_active_generators": 2 if folded else 3,
        }]
        if candidate != missing_archive:
            report["state_archive"] = {"layer_sizes": report["layer_sizes"]}
            report["layer_committed_seconds"] = [seconds * i / depth for i in range(depth + 1)]
        return report

    chosen, evidence = choose_execution(
        graph, ("current", reduced), "balanced", monotonic() + 3, launch, save_all_states=True,
    )
    if missing_archive is None:
        assert chosen == reduced and evidence["status"] == "MEASURED"
        assert evidence["compared_candidates"] == ["current", reduced]
        evidence["pilot_result_contract"] = "STATE_ARCHIVE"
        assert confirms_execution(evidence, launch(reduced, None, evidence["matched_depth"], None))
        assert evidence["production_archive_prefix_confirmed"]
    else:
        assert chosen == "current" and evidence["status"] != "MEASURED"
        assert evidence["attempts"][-1]["comparison_excluded"] == "REDUCED_GENERATOR_ARCHIVE_COMPARISON_UNVERIFIED"


@pytest.mark.parametrize("incomplete_archive", ["current", "rotation"])
def test_weighted_rotation_archive_pilot_excludes_unexported_layers(incomplete_archive):
    from multigpubfs.memory_admission import DENSE_WEIGHTED_ROTATION_ARM as rotation

    unexported = rotation if incomplete_archive == "rotation" else incomplete_archive

    def launch(candidate, _output, depth, _deadline):
        report = _prefix_report(depth, 1.0 if candidate == rotation else 2.0)
        archived_sizes = report["layer_sizes"]
        if candidate == unexported:
            archived_sizes = archived_sizes[:-1]
        report["state_archive"] = {"layer_sizes": archived_sizes}
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("current", rotation), "balanced", monotonic() + 3, launch,
        save_all_states=True, dense_domains={rotation: factorial(9)},
    )
    failed = next(attempt for attempt in evidence["attempts"] if attempt["candidate"] == unexported)
    assert failed["comparison_excluded"] == "STATE_ARCHIVE_PILOT_OUTPUT_NOT_VERIFIED"
    assert selected == "current" and evidence["status"] != "MEASURED"


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
@pytest.mark.parametrize("complete,banks", [(False, 1), (True, 3), (True, 1)])
def test_hash_full_history_needs_exhaustion_and_the_actual_one_bank_layout(preset, complete, banks):
    from math import comb

    root = list(range(26))
    moves = []
    for left in range(0, len(root), 2):
        move = root.copy()
        move[left:left + 2] = reversed(move[left:left + 2])
        moves.append(move)
    graph = GraphDefinition.permutation(moves, root)
    sizes = [comb(len(moves), i) for i in range(len(moves) + 1)]
    alternate = "hash_full_history"

    def launch(candidate, _output, depth, _deadline):
        is_alternate = candidate == alternate
        peak = (1 if is_alternate else 3) << 30
        report = {
            "world": 2,
            "status": "COMPLETE" if complete else "INCOMPLETE",
            "reason": "FRONTIER_EXHAUSTED" if complete else "PROFILE_LAYER_LIMIT",
            "layer_sizes": sizes if complete else sizes[:depth + 1],
            "bfs_seconds": 1.0 if is_alternate else 2.0,
            "physical_peak_bytes_by_rank": [peak, peak],
            "segment_memory_by_rank": [
                {"banks": banks if is_alternate else 3, "segment_strategy": "batch", "bitmap_bytes": 0}
                for _ in range(2)
            ],
        }
        report.update(_physical_fields(report, [peak, peak], graph.digest()))
        return report

    depth = len(sizes) if complete else 10
    selected, evidence = choose_execution(
        graph, ("current", alternate), preset, monotonic() + 3, launch, pilot_depth=depth,
    )
    won = complete and banks == 1
    assert selected == (alternate if won else "current")
    if banks != 1:
        assert evidence["attempts"][-1]["comparison_excluded"] == "HASH_FULL_HISTORY_NOT_VERIFIED"
    if won:
        production = launch(alternate, None, depth, None)
        assert confirms_execution(evidence, production)
        assert evidence["production_hash_full_history_confirmed"] is True
        production["segment_memory_by_rank"][1]["banks"] = 3
        with pytest.raises(RuntimeError, match="EXECUTION_HASH_FULL_HISTORY_NOT_VERIFIED"):
            confirms_execution(evidence, production)


def test_execution_selection_compares_only_matched_prefixes():
    calls = []

    def launch(candidate, target, depth, phase_end):
        assert monotonic() < phase_end
        calls.append((candidate, target))
        if candidate == "unmatched":
            return _prefix_report(depth - 1, 1.0)
        return _prefix_report(depth, {"generic": 10.0, "orbit": 6.0, "fourth": 12.0}[candidate])

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit", "unmatched", "fourth"), "balanced", monotonic() + 2, launch,
        pilot_depth=24,
    )
    assert selected == "orbit"
    assert evidence["scope"] == "MATCHED_PREFIX"
    assert evidence["matched_depth"] == evidence["pilot_depth"]
    assert evidence["cpu_prefix"]["layer_sizes"][:4] == [1, 1, 2, 4]
    prefix = evidence["cpu_prefix"]
    assert prefix["checked_edges"] == _binary_graph().generator_count * sum(prefix["layer_sizes"][:-1])
    assert [candidate for candidate, _ in calls] == ["generic", "orbit", "unmatched", "fourth"]
    assert len({target for _, target in calls}) == 4
    assert confirms_execution(evidence, _prefix_report(evidence["matched_depth"] + 1, 5.0))
    assert not confirms_execution(evidence, _prefix_report(evidence["matched_depth"] - 1, 5.0))


@pytest.mark.parametrize("candidate, action", [
    ("ranked_dense_xor_pull", None),
    ("ranked_dense_mixed_pull", "mixed-radix"),
])
@pytest.mark.parametrize("pull_layers", [0, 2])
def test_dense_pull_must_run_before_it_can_win_a_comparison(candidate, action, pull_layers):
    plan = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=1 << 20, state_bytes=1)
    extra = {"dense_pull_action": action, "dense_first_pull_depth": 1} if action is not None else {}

    def launch(candidate, target, depth, phase_end):
        is_pull = candidate.endswith("_pull")
        report = _prefix_report(depth, 1.0 if is_pull else 2.0)
        report["rank_plans"] = [plan, plan]
        if is_pull:
            report["segment_memory_by_rank"] = [dict(extra, dense_pull_layers=pull_layers)] * 2
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("ranked_dense_product", candidate),
        "balanced", monotonic() + 3, launch,
    )

    assert selected == (candidate if pull_layers else "ranked_dense_product")
    pull = evidence["attempts"][1]
    if pull_layers:
        assert pull["dense_pull_layers_by_rank"] == [2, 2]
        production = _prefix_report(evidence["matched_depth"], 1.0)
        production["rank_plans"] = [plan, plan]
        assert not confirms_execution(evidence, production)
        assert evidence["production_pull_layers_by_rank"] is None
        production["segment_memory_by_rank"] = [
            dict(extra, dense_pull_layers=2), dict(extra, dense_pull_layers=1),
        ]
        assert not confirms_execution(evidence, production)
        production["segment_memory_by_rank"][1]["dense_pull_layers"] = 2
        assert confirms_execution(evidence, production)
        assert evidence["production_pull_layers_by_rank"] == [2, 2]
        if action is not None:
            production["segment_memory_by_rank"][1]["dense_pull_action"] = "xor"
            assert not confirms_execution(evidence, production)
    else:
        assert pull["comparison_excluded"] == "PULL_NOT_EXERCISED"


@pytest.mark.parametrize(("direct", "prefilter"), [
    ("ranked_dense_product", "ranked_dense_product_prefilter"),
    ("ranked_dense", "ranked_dense_adjacent_prefilter"),
])
@pytest.mark.parametrize("world",[2,3])
def test_sender_prefilter_requires_committed_policy_and_matched_direct_rank(direct, prefilter,world):
    plan = dict(world=world, shards=1, batch=512, queue_capacity=16384, capacity=1 << 20, state_bytes=1)
    domain = 1 << 20
    policy_removed = 64
    adaptive_seconds = 1.0
    control_matches = True

    def launch(candidate, _target, depth, _end):
        adaptive = candidate == prefilter
        report = _prefix_report(depth, adaptive_seconds if adaptive else 2.0)
        packet = {"rank_prefilter_policy": "auto" if adaptive else "off",
                  "rank_prefilter_removed_remote_rows": 256 if adaptive else 0,
                  "adjacent_rank_action": adaptive or control_matches,
                  "destination_local_rank_bytes": 4,
                  "rank_prefilter_auto": {
                      "first_committed_policy_depth": max(0, depth - 2),
                      "committed_policy_removed_rows": policy_removed,
                      "first_committed_policy_removal_depth": depth - 1 if policy_removed else None,
                  }}
        if adaptive and world==3:
            packet.update(rank_prefilter_evidence_model="sampled-peer-v2",
                          rank_prefilter_peer_sampled_waves=2,rank_prefilter_peer_sampled_removed=32)
        return dict(report, world=world, rank_plans=[plan]*world, segment_memory_by_rank=[
            dict(bitmap_domain=domain, bitmap_owner_page=0, product_route_generators=2, admitted_batch=512,
                 packet_transport=dict(packet))
            for _ in range(world)
        ])

    def choose():
        return choose_execution(
            _binary_graph(), (direct, prefilter), "balanced", monotonic() + 3, launch,
            dense_domains={direct: domain, prefilter: domain},
        )

    selected, evidence = choose()
    assert selected == prefilter and evidence["status"] == "MEASURED"
    assert evidence["attempts"][1]["rank_prefilter_committed_removed_by_rank"] == [64]*world
    production = launch(prefilter, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    if world==3:
        packet=production["segment_memory_by_rank"][1]["packet_transport"]
        packet["rank_prefilter_evidence_model"]="total-v1"
        assert not confirms_execution(evidence,production)
        packet["rank_prefilter_evidence_model"]="sampled-peer-v2"
        packet["rank_prefilter_peer_sampled_waves"]=0
        assert not confirms_execution(evidence,production)
        packet["rank_prefilter_peer_sampled_waves"]=2
    if direct == "ranked_dense":
        packet = production["segment_memory_by_rank"][1]["packet_transport"]
        packet["adjacent_rank_action"] = False
        assert not confirms_execution(evidence, production)
        packet["adjacent_rank_action"] = True
        control_matches = False
        assert choose()[0] == direct
        control_matches = True
    # Trial filtering still saved rows and the policy still ran, but it never
    # removed a row on any committed adaptive wave.
    policy_removed = 0
    calibration_only = launch(prefilter, None, evidence["matched_depth"], None)
    assert not confirms_execution(evidence, calibration_only)
    assert evidence["production_adaptation_confirmed"] is False
    selected, unexercised = choose()
    assert selected == direct
    assert unexercised["attempts"][1]["comparison_excluded"] == "SENDER_PREFILTER_NOT_EXERCISED"

    for rank in production["segment_memory_by_rank"]:
        policy = rank["packet_transport"]["rank_prefilter_auto"]
        policy["first_committed_policy_removal_depth"] = evidence["matched_depth"]
    assert not confirms_execution(evidence, production)

    policy_removed = 64
    adaptive_seconds = 3.0
    selected, slower = choose()
    assert selected == direct
    comparison = slower["rank_prefilter_comparisons"][prefilter]
    assert comparison["adaptive_seconds"] > comparison["control_seconds"]


@pytest.mark.parametrize("case", [
    "matched", "folded", "folded-different-work", "pinned", "pin-failed", "probe-only", "different-work",
    "trimmed-tail", "timed-checkpoints",
    "timed-late-policy", "slower", "boundary-matched", "boundary-mismatched-route", "boundary-different-generated",
    "boundary-timed", "boundary-timed-different-generated", "boundary-timed-legacy", "boundary-saturated",
])
def test_wide_sender_filter_requires_committed_benefit_against_same_scope(case):
    from multigpubfs.memory_admission import (
        BOUNDARY_WIDE_FILTER_ARM, BOUNDARY_WIDE_FILTER_CONTROL, REDUCED_WIDE_FILTER_ARM, REDUCED_WIDE_FILTER_CONTROL,
        WIDE_SENDER_FILTER_ARM, WIDE_SENDER_FILTER_CONTROL,
    )

    boundary = case.startswith("boundary-")
    boundary_timed = case.startswith("boundary-timed")
    folded = case.startswith("folded")
    if boundary:
        filtered, control = BOUNDARY_WIDE_FILTER_ARM, BOUNDARY_WIDE_FILTER_CONTROL
    elif folded:
        filtered, control = REDUCED_WIDE_FILTER_ARM, REDUCED_WIDE_FILTER_CONTROL
    else:
        filtered, control = WIDE_SENDER_FILTER_ARM, WIDE_SENDER_FILTER_CONTROL
    plan = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=1 << 20, state_bytes=8)

    def launch(candidate, _target, depth, _end):
        adaptive = candidate == filtered
        checkpointed = boundary_timed or case in ("timed-checkpoints", "timed-late-policy")
        trimmed = (case == "trimmed-tail" or checkpointed) and not adaptive
        depth -= int(trimmed)
        seconds = 1.0 if adaptive and case != "slower" else 2.0
        policy = {"first_committed_policy_removal_depth": 8,
                  "committed_policy_removed_rows": 800} if adaptive else None
        if policy is not None and case == "probe-only":
            policy.update(first_committed_policy_removal_depth=None, committed_policy_removed_rows=0)
        pinned = case in ("pinned", "pin-failed", "folded")
        packet = dict(protocol="nccl_compact_credit_v1" if pinned else "nccl_compact_credit_v2",
                      wide_sender_filter_enabled=adaptive,
                      wide_sender_filter_policy="auto" if adaptive else "off", wide_sender_filter_auto=policy,
                      wide_sender_filter_raw_remote_rows=16_000 + int(adaptive and case == "different-work"),
                      wide_sender_filter_removed_remote_rows=1000 if adaptive else 0)
        if checkpointed:
            start = 15 if case == "timed-late-policy" else 8
            packet["wide_sender_committed_counters"] = [
                [i * 1100, 100 + 100 * max(0, i - start), 100 * max(0, i - start)]
                if adaptive and i >= 7 else [i * 1100, 0, 0] for i in range(depth + 1)
            ]
            if adaptive:
                # This arm completes the extra source layer; only the common
                # checkpoint is comparable to the timed control.
                policy.update(first_committed_policy_removal_depth=start,
                              committed_policy_removed_rows=100 * (depth - start))
                packet["wide_sender_filter_raw_remote_rows"] = 1100 * depth
                packet["wide_sender_filter_removed_remote_rows"] = 100 + 100 * (depth - start)
            else:
                # The control may already have sent part of its next layer.
                packet["wide_sender_filter_raw_remote_rows"] = 1100 * depth + 987
        report = _prefix_report(depth, seconds)
        if trimmed or boundary_timed:
            report["reason"] = "DEADLINE"
        rank = dict(admitted_batch=512, exact_exchange=True, packet_transport=packet)
        if folded:
            rank.update(traversal_input_generators=17,
                        traversal_active_generators=11 - int(case == "folded-different-work" and not adaptive))
        if boundary:
            packet.update(producer_rows=48_640, producer_slots=1, tx_exchange_slots=3, rx_exchange_slots=3,
                          wire_record_bytes_per_row=32, wire_state_bytes_per_row=768)
            rank.update(candidate_route=(
                "all-generators" if adaptive and case == "boundary-mismatched-route" else "adjacent-boundary"
            ), boundary_moves_per_parent_bound=8, segment_strategy="batch",
                compact_batch_routed_candidates=24_000 - packet["wide_sender_filter_removed_remote_rows"]
                + int(adaptive and case == "boundary-different-generated"),
                actual_queue_capacity=16_384, owner_lanes=2, banks=3, admitted_owner_cuts=[0, 1 << 31, 1 << 32])
            report["owner_cuts"] = rank["admitted_owner_cuts"]
            if case == "boundary-saturated":
                rank["compact_batch_routed_candidates"] = (1 << 64) - 1 - packet["wide_sender_filter_removed_remote_rows"]
            if boundary_timed:
                rank["compact_batch_routed_candidates"] = (
                    1400 * depth - packet["wide_sender_filter_removed_remote_rows"]
                )
                if adaptive:
                    # A failed expansion may submit and filter more rows
                    # than the preceding prefix alone could have produced.
                    packet["wide_sender_filter_raw_remote_rows"] += 12_000
                    packet["wide_sender_filter_removed_remote_rows"] += 300
                if case != "boundary-timed-legacy":
                    packet["wide_sender_committed_generated_rows"] = [
                        i * 1400 + int(adaptive and case == "boundary-timed-different-generated"
                                       and 0 < i < depth)
                        for i in range(depth + 1)
                    ]
        arm_plan = plan.copy()
        if pinned:
            cuts = [0, 1 << 31, 1 << 32]
            report["owner_cuts"] = cuts
            arm_plan.update(compact_transport=True, capacity=1 << (19 if adaptive else 20))
            packet.update(tx_exchange_slots=1, rx_exchange_slots=1, producer_slots=1, tx_pack_stream_separate=False,
                          rx_unpack_stream_separate=False)
            rank.update(owner_weights_pinned=not (adaptive and case == "pin-failed"), admitted_owner_cuts=cuts,
                        legacy_plan_capacity_is_not_the_segment_limit=True, rows_per_bank=512,
                        slots_per_segment=1024, bytes_per_segment=16384)
        return dict(report, world=2, rank_plans=[arm_plan.copy() for _ in range(2)],
                    layer_committed_seconds=[seconds * i / depth for i in range(depth + 1)],
                    segment_memory_by_rank=[dict(rank, packet_transport=packet.copy())
                                            for _ in range(2)])

    chosen, evidence = choose_execution(
        _binary_graph(), (control, filtered), "balanced", monotonic() + 3, launch,
        pilot_depth=16 if boundary_timed or case in ("timed-checkpoints", "timed-late-policy") else 14,
    )
    assert chosen == (filtered if case in (
        "matched", "folded", "pinned", "timed-checkpoints", "boundary-matched", "boundary-timed",
    ) else control)
    if case in ("matched", "folded", "pinned", "boundary-matched"):
        comparison = evidence["wide_sender_filter_comparison"]
        assert comparison["policy_removed_by_rank"] == [800, 800]
        assert comparison["adaptive_seconds"] < comparison["control_seconds"]
        production = launch(filtered, None, 14, None)
        assert confirms_execution(evidence, production)
        if folded:
            assert evidence["production_generator_counts"] == [17, 11]
            for rank in production["segment_memory_by_rank"]:
                rank["traversal_active_generators"] -= 1
            assert not confirms_execution(evidence, production)
            production = launch(filtered, None, 14, None)
        if boundary:
            assert comparison["generated_by_rank"] == [24_000, 24_000]
            production["segment_memory_by_rank"][1]["candidate_route"] = "all-generators"
            assert not confirms_execution(evidence, production)
            production = launch(filtered, None, 14, None)
        if case == "pinned":
            production["segment_memory_by_rank"][1]["admitted_owner_cuts"] = [0, 1 << 30, 1 << 32]
            assert not confirms_execution(evidence, production)
            production = launch(filtered, None, 14, None)
        production["segment_memory_by_rank"][1]["packet_transport"]["wide_sender_filter_policy"] = "on"
        assert not confirms_execution(evidence, production)
        late = launch(filtered, None, 17, None)
        for rank in late["segment_memory_by_rank"]:
            rank["packet_transport"]["wide_sender_filter_auto"] = dict(
                committed_policy_removed_rows=800, first_committed_policy_removal_depth=15,
            )
        assert not confirms_execution(evidence, late)
    elif case == "folded-different-work":
        assert evidence["wide_sender_filter_comparison"] == "MATCHED_CONTROL_UNAVAILABLE"
    elif case == "timed-checkpoints":
        comparison = evidence["wide_sender_filter_comparison"]
        assert comparison["expansion_checkpoints"] == [0, 15]
        assert comparison["raw_by_rank"] == [16_500, 16_500]
        assert comparison["policy_removed_by_rank"] == [700, 700]
        assert comparison["timing_basis"] == "commit_seconds"
        assert comparison["heavy_window"]["expansion_checkpoints"] == [13, 15]
    elif case == "boundary-timed":
        comparison = evidence["wide_sender_filter_comparison"]
        assert comparison["expansion_checkpoints"] == [0, 15]
        assert comparison["raw_by_rank"] == [16_500, 16_500]
        assert comparison["generated_by_rank"] == [21_000, 21_000]
        assert comparison["timing_basis"] == "commit_seconds"
        production = launch(filtered, None, 17, None)
        assert confirms_execution(evidence, production)
        assert evidence["production_wide_sender_filter"]["generated_by_rank"] == [23_800, 23_800]
    elif case == "probe-only":
        assert evidence["attempts"][1]["comparison_excluded"] == "WIDE_SENDER_FILTER_NOT_EXERCISED"
    elif case == "boundary-saturated":
        assert "wide_sender_filter_comparison" not in evidence
        assert evidence["attempts"][1]["comparison_excluded"] == "WIDE_SENDER_FILTER_NOT_EXERCISED"
    elif case == "boundary-mismatched-route":
        assert evidence["attempts"][1]["comparison_excluded"] == "COMPACT_BOUNDARY_ROUTE_NOT_VERIFIED"
    elif case == "slower":
        assert evidence["wide_sender_filter_comparison"] == "MATCHED_CONTROL_FASTER_OR_UNMEASURED"
    else:
        assert evidence["wide_sender_filter_comparison"] == "MATCHED_CONTROL_UNAVAILABLE"


@pytest.mark.parametrize("preset,control", [
    ("balanced", "ranked_dense"),
    ("maxmemory", "ranked_dense_product"),
    ("balanced", "ranked_dense_product_interval"),
])
def test_dense_generation_requires_matched_direct_work_and_committed_parent_bytes(preset, control):
    from multigpubfs.memory_admission import (
        DENSE_GENERATION_ARM, DENSE_INTERVAL_GENERATION_ARM, DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL,
    )

    domain = 1 << 20
    interval = control == DENSE_MIXED_INTERVAL_ARM
    adaptive_key = DENSE_INTERVAL_GENERATION_ARM if interval else DENSE_GENERATION_ARM
    comparison = "dense_mixed_interval_generation_comparison" if interval else "dense_generation_comparison"
    candidates = ((DENSE_MIXED_INTERVAL_CONTROL, control, adaptive_key) if interval else (control, adaptive_key))
    world = 2 if interval else 3
    plan = dict(world=world, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)
    product = control != "ranked_dense"
    proof = "active"

    def launch(candidate, _target, depth, _deadline):
        adaptive = candidate == adaptive_key
        seconds = 2.0 if not adaptive or proof == "equal" else 1.0
        if candidate == DENSE_MIXED_INTERVAL_CONTROL:
            seconds = 3.0
        report = _prefix_report(depth, seconds, [3 << 30] * world)
        transfer_depth = 4 if proof in ("startup-only", "startup-only-full") else depth - 1
        if proof == "startup-only-full":
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        durations = [1 / 16] * (depth - 1) + [1.0]
        if candidate == DENSE_MIXED_INTERVAL_CONTROL:
            durations = [duration * 2 for duration in durations]
        if adaptive:
            if proof == "uniform-gain":
                durations = [duration / 2 for duration in durations]
            elif proof == "gain-elsewhere":
                durations[-2] /= 2
            elif proof != "equal":
                durations[transfer_depth] /= 4
                if proof == "heavy-gain-full-loss":
                    durations[0] += 2.0
        if proof != "missing-layer-times":
            report["layer_committed_seconds"] = list(accumulate(durations, initial=0))
        ranks = []
        for physical in range(world):
            slot = 16 if physical < 2 else 0
            interval_layout = interval and candidate != DENSE_MIXED_INTERVAL_CONTROL
            owner = 1 - physical if interval_layout else physical
            packet = dict(protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                          wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                          tx_exchange_slots=3, rx_exchange_slots=3, producer_slots=2, producer_rows=512,
                          tx_pack_stream_separate=True, rx_unpack_stream_separate=True,
                          adjacent_rank_action=not product, product_rank_action=product, mixed_rank_action=interval,
                          rank_prefilter_policy="off", rank_prefilter_enabled=False)
            rank = dict(exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                        bitmap_domain=domain, bitmap_owner_page=0, bitmap_logical_owner=owner,
                        bitmap_owner_rows=(domain + world - 1 - owner) // world, admitted_batch=512,
                        frontier_tile_index={"prefix_layout": "flat"}, packet_transport=packet)
            if product:
                rank["product_route_generators"] = 2
            if interval:
                packet["destination_rank_logical_owner"] = (
                    physical if adaptive and proof == "wrong-decoder" else owner
                )
                if interval_layout and not (adaptive and proof == "wrong-layout"):
                    rank["bitmap_owner_layout"] = "mixed-rank-interval"
            if adaptive:
                activated = proof != "idle" and physical < 2
                rows = 1 if proof == "fewer-transferred" else 8
                source, helper = (1, 0) if proof == "reverse-pair" else (0, 1)
                sent = rows if activated and physical == source else 0
                received = rows if activated and physical == helper else 0
                rank.update(
                    generation_parent_format="dense-local-rank-u64", generation_parent_row_bytes=8,
                    generation_staging_rows=slot, generation_staging_bytes=8 * (slot + 1) if slot else 0,
                    generation_transfer_depth_limit=65, generation_delegated_parents_sent=sent,
                    generation_delegated_parents_received=received,
                    generation_parent_payload_bytes_sent=sent * (7 if proof == "wrong-bytes" else 8),
                    generation_parent_payload_bytes_received=received * 8,
                    generation_committed_transfers=(
                        [[transfer_depth, dict(source=source, helper=helper, rows=rows)]]
                        if activated and not (proof == "missing-peer" and received) else []
                    ),
                )
                if received:
                    rank["generation_first_delegated_depth"] = transfer_depth
                if interval:
                    rank["generation_parent_overlap"] = (
                        proof != "serialized-schedule" and (proof != "mixed-schedule" or physical == 0)
                    )
                if proof == "different-control":
                    packet["producer_rows"] //= 2
            ranks.append(rank)
        return dict(report, world=world, rank_plans=[plan] * world, segment_memory_by_rank=ranks)

    def choose():
        return choose_execution(
            _binary_graph(bits=16 if proof == "startup-only-full" else 30),
            candidates, preset, monotonic() + 3, launch, pilot_depth=16,
            dense_domains=dict.fromkeys(candidates, domain),
        )

    selected, evidence = choose()
    assert selected == adaptive_key
    assert evidence[comparison]["parents"] == 8
    assert evidence[comparison]["transferred_source_depths"] == [15]
    assert evidence[comparison]["transfer_layer_seconds"] == [0.25, 1.0]
    assert evidence[comparison]["control"] == control
    assert evidence[comparison]["parent_overlap"] is interval
    assert confirms_execution(evidence, launch(selected, None, 16, None))
    assert evidence["production_dense_generation_parents"] == 8
    invalid = ("idle", "startup-only", "wrong-bytes", "missing-peer", "different-control")
    if interval:
        invalid += ("wrong-layout", "wrong-decoder", "mixed-schedule")
    for proof in invalid:
        assert choose()[0] == control
        assert not confirms_execution(evidence, launch(selected, None, 16, None))
        assert "production_dense_generation_parents" not in evidence
    cases = {
        "equal": "MATCHED_CONTROL_FASTER_OR_EQUAL",
        "startup-only-full": "DELEGATION_NOT_VERIFIED_IN_REPRESENTATIVE_WORK",
        "missing-layer-times": "DELEGATION_LAYER_TIME_UNAVAILABLE",
        "uniform-gain": "DELEGATION_LAYER_GAIN_UNVERIFIED",
        "gain-elsewhere": "DELEGATION_LAYER_GAIN_UNVERIFIED",
    }
    if preset == "balanced":
        cases["heavy-gain-full-loss"] = "MATCHED_WHOLE_CONTROL_FASTER_OR_EQUAL"
    for proof, reason in cases.items():
        winner, receipt = choose()
        assert winner == control
        assert receipt[comparison] == reason
    for proof in ("fewer-transferred", "reverse-pair"):
        assert not confirms_execution(evidence, launch(selected, None, 16, None))
    if interval:
        proof = "serialized-schedule"
        assert not confirms_execution(evidence, launch(selected, None, 16, None))
        assert choose()[1][comparison]["parent_overlap"] is False


def test_mixed_interval_requires_a_matching_cyclic_control_and_installed_layout():
    from multigpubfs.memory_admission import DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL

    domain = (1 << 20) + 1
    plan = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)
    control, interval = DENSE_MIXED_INTERVAL_CONTROL, DENSE_MIXED_INTERVAL_ARM
    installed = True
    match_geometry = True

    def launch(candidate, _target, depth, _deadline):
        changed = candidate == interval
        report = _prefix_report(depth, 1.0 if changed else 2.0)
        ranks = []
        for physical in range(2):
            owner = 1 - physical if changed else physical
            packet = dict(protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                          wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                          destination_rank_logical_owner=owner, tx_exchange_slots=3, rx_exchange_slots=3,
                          producer_slots=2, producer_rows=512 if match_geometry or not changed else 256,
                          tx_pack_stream_separate=True, rx_unpack_stream_separate=True,
                          adjacent_rank_action=False, product_rank_action=True, mixed_rank_action=True,
                          rank_prefilter_policy="off", rank_prefilter_enabled=False)
            ranks.append(dict(
                exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                bitmap_domain=domain, bitmap_owner_page=0, bitmap_logical_owner=owner,
                bitmap_owner_layout="mixed-rank-interval" if changed and installed else "cyclic",
                bitmap_owner_rows=(domain + 1 - owner) // 2, admitted_batch=512,
                frontier_tile_index={"prefix_layout": "flat"}, product_route_generators=16, packet_transport=packet,
            ))
        return dict(report, world=2, rank_plans=[plan] * 2, segment_memory_by_rank=ranks)

    def choose():
        return choose_execution(
            _binary_graph(), (control, interval), "balanced", monotonic() + 3, launch, pilot_depth=16,
            dense_domains={control: domain, interval: domain},
        )

    selected, evidence = choose()
    assert selected == interval
    assert isinstance(evidence["dense_mixed_interval_comparison"], dict)
    assert confirms_execution(evidence, launch(interval, None, 16, None))
    match_geometry = False
    assert choose()[0] == control
    match_geometry = True
    installed = False
    assert choose()[0] == control
    assert not confirms_execution(evidence, launch(interval, None, 16, None))


@pytest.mark.parametrize("preset,transport", [("balanced", "compact"), ("maxmemory", "exact")])
@pytest.mark.parametrize("alternate_dedup", [False, True])
def test_segmented_exchange_must_match_every_ranks_receipt(preset, transport, alternate_dedup):
    from multigpubfs.execution_selection import check_hash_dedup_receipt
    from multigpubfs.memory_admission import HASH_DEDUP_ALTERNATE

    recipe = HASH_DEDUP_ALTERNATE if alternate_dedup else "segmented_exchange"
    alternative = f"{recipe}_{transport}"
    compact = {"protocol": "nccl_compact_credit_v2"}
    expected = compact if transport == "compact" else None
    opposite = None if expected else compact

    def launch(candidate, _target, depth, _end):
        alternate = candidate == alternative
        peak = (1 if alternate else 3) << 30
        packet = expected if alternate else opposite
        strategy = "warp" if alternate and alternate_dedup else "batch"
        return dict(_prefix_report(depth, 1.0 if alternate else 2.0, [peak, peak]), world=2,
                    segment_memory_by_rank=[dict(exact_exchange=True, packet_transport=packet,
                                                 segment_strategy=strategy) for _ in range(2)])

    selected, evidence = choose_execution(
        _binary_graph(), ("current", alternative), preset, monotonic() + 3, launch,
    )
    assert selected == alternative
    assert evidence["attempts"][-1]["transport"] == transport
    production = launch(alternative, None, evidence["matched_depth"], None)
    if alternate_dedup:
        evidence["launch_segment_strategy"] = "warp"
        check_hash_dedup_receipt(production, "warp")
        rank = production["segment_memory_by_rank"][-1]
        rank["segment_strategy"] = "batch"
        with pytest.raises(RuntimeError, match="EXECUTION_HASH_DEDUP_STRATEGY_MISMATCH"):
            confirms_execution(evidence, production)
        rank["segment_strategy"] = "warp"
    assert confirms_execution(evidence, production)
    assert evidence["production_transport"] == transport
    production["segment_memory_by_rank"][-1]["packet_transport"] = opposite
    assert not confirms_execution(evidence, production)
    assert evidence["production_transport_confirmed"] is False

    def mismatched(candidate, target, depth, end):
        if candidate == alternative:
            return production
        return launch(candidate, target, depth, end)

    selected, evidence = choose_execution(
        _binary_graph(), ("current", alternative), preset, monotonic() + 3, mismatched,
    )
    assert selected == "current"
    assert evidence["attempts"][-1]["comparison_excluded"] == "SEGMENTED_EXCHANGE_NOT_VERIFIED"


@pytest.mark.parametrize(("control_has_shape", "generation_transfer", "pinned"), [
    (False, False, False), (False, True, False), (True, False, False), (True, True, False), (True, False, True),
    (True, True, True),
])
def test_compact_carousel_requires_matched_one_slot_control(control_has_shape, generation_transfer, pinned):
    from dataclasses import replace

    from multigpubfs.api import _traversal_exchange_env
    from multigpubfs.execution_selection import order_execution_candidates
    from multigpubfs.memory_admission import (
        BALANCED_COMPACT_CONTROL_ARM, COMPACT_CAROUSEL_ARM, TraversalMemory, compact_carousel_control,
        compile_traversal_arms,
    )

    graph = _binary_graph()
    base = TraversalMemory("segmented24", "warp", "DEFAULT", {"shards": 1})
    capacity = replace(base, strategy="batch", launch_options={"shards": 1, "resident_alphabet8": True})
    recipes = {"balanced": base, "maxmemory": capacity}
    caps = dict(segmented_exact_exchange_v1=True, segmented_packet_transport_v1=True,
                segmented_generation_transfer_v1=generation_transfer)
    tx_env = "MGBFS_SEGMENT_PACKET_RING_SLOTS"
    rx_env = "MGBFS_SEGMENT_PACKET_RX_SLOTS"

    def compile_arms(env, preset="balanced", archive=False):
        return compile_traversal_arms(
            graph, preset, recipes[preset], recipes.__getitem__, caps, env, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=archive, world=2,
        )

    arms = compile_arms({})
    control = compact_carousel_control(arms)
    assert control == ("hash_generation_control" if generation_transfer else "segmented_exchange_compact")
    ordinary = arms[control].memory
    carousel = arms[COMPACT_CAROUSEL_ARM].memory
    assert carousel == replace(ordinary, workers=replace(ordinary.workers, compact_packet_slots="3"))
    assert COMPACT_CAROUSEL_ARM not in compile_arms({tx_env: "1"})
    capacity_arms = compile_arms({}, preset="maxmemory")
    assert capacity_arms[BALANCED_COMPACT_CONTROL_ARM] == arms[control]
    assert capacity_arms[COMPACT_CAROUSEL_ARM] == arms[COMPACT_CAROUSEL_ARM]
    assert capacity_arms["capacity_default"].memory == capacity
    assert COMPACT_CAROUSEL_ARM not in compile_arms({tx_env: "1"}, preset="maxmemory")
    assert COMPACT_CAROUSEL_ARM not in compile_arms({}, preset="maxmemory", archive=True)
    remaining = order_execution_candidates(("current", control, COMPACT_CAROUSEL_ARM), {}, preset="maxmemory")
    assert COMPACT_CAROUSEL_ARM not in remaining
    for external in (False, True):
        options, env = carousel.compile_launch({})
        launch_env = _traversal_exchange_env(env, caps, 2, options["transport"], "balanced", False,
                                             lambda: "127.0.0.1:12345", external=external)
        assert (launch_env[tx_env], launch_env[rx_env]) == ("3", "3")

    def launch(candidate, _target, depth, _deadline):
        ring = candidate == COMPACT_CAROUSEL_ARM
        packet = None
        cuts = None
        pin_evidence = {}
        plan = dict(world=2, shards=1, batch=128, queue_capacity=256, capacity=4096, state_bytes=8)
        if candidate != "current":
            plan["compact_transport"] = True
            packet = dict(protocol="nccl_compact_credit_v2" if ring else "nccl_compact_credit_v1")
            if ring or control_has_shape:
                slots = 3 if ring else 1
                packet.update(tx_exchange_slots=slots, rx_exchange_slots=slots, producer_slots=1,
                              tx_pack_stream_separate=ring, rx_unpack_stream_separate=ring,
                              producer_rows=256, wire_record_bytes_per_row=32, wire_state_bytes_per_row=16)
                if ring:
                    plan.update(compact_packet_slots=3, compact_receive_slots=3)
            if pinned:
                cuts = [0, 1 << 31, 1 << 32]
                plan["capacity"] = 2048 if ring else 4096
                pin_evidence = dict(owner_weights_pinned=True, admitted_owner_cuts=cuts,
                                    legacy_plan_capacity_is_not_the_segment_limit=True,
                                    rows_per_bank=512, slots_per_segment=1024, bytes_per_segment=16_384,
                                    capacity_limit_per_rank=None, capacity_limit_scope="all visited states per rank")
        elapsed = 1.0 if ring else 2.0 if candidate == control else 3.0
        return dict(_prefix_report(depth, elapsed), world=2, owner_cuts=cuts, rank_plans=[plan.copy() for _ in range(2)],
                    segment_memory_by_rank=[dict(exact_exchange=True, packet_transport=packet.copy() if packet else None,
                                                 admitted_batch=128, segment_strategy="warp", resident_codec="unpacked-soa",
                                                 **pin_evidence)
                                            for _ in range(2)])

    candidates = order_execution_candidates(("current", COMPACT_CAROUSEL_ARM, control), {})
    assert candidates == ["current", control, COMPACT_CAROUSEL_ARM]
    selected, evidence = choose_execution(graph, candidates, "balanced", monotonic() + 3, launch, pilot_depth=16)
    if not control_has_shape:
        assert selected == control
        assert evidence["compact_carousel_comparison"] == "CONTROL_GEOMETRY_UNVERIFIED"
        return
    assert selected == COMPACT_CAROUSEL_ARM
    assert evidence["compact_carousel_comparison"]["control"] == control
    production = launch(selected, None, 16, None)
    if pinned:
        production["rank_plans"][0]["capacity"] = 3072
    assert confirms_execution(evidence, production)
    if pinned:
        rank = production["segment_memory_by_rank"][-1]
        rank["rows_per_bank"] = 256
        assert not confirms_execution(evidence, production)
        rank["rows_per_bank"] = 512
        rank["owner_weights_pinned"] = False
        assert not confirms_execution(evidence, production)
        rank["owner_weights_pinned"] = True
    production["segment_memory_by_rank"][-1]["packet_transport"]["rx_exchange_slots"] = 1
    assert not confirms_execution(evidence, production)

    def select_capacity(capacity_peak):
        order = order_execution_candidates(
            ("current", "capacity_default", BALANCED_COMPACT_CONTROL_ARM, COMPACT_CAROUSEL_ARM),
            {}, preset="maxmemory",
        )

        def capacity_probe(candidate, target, depth, deadline):
            source = {BALANCED_COMPACT_CONTROL_ARM: control, "capacity_default": "current"}.get(candidate, candidate)
            report = launch(source, target, depth, deadline)
            peak = capacity_peak if candidate == "capacity_default" else 1400
            seconds = 6.0 if candidate == "capacity_default" else report["bfs_seconds"]
            if not pinned:
                # The representative heavy window prefers current, but the
                # whole committed prefix still proves the shared recipe faster.
                heavy = {"current": 0.1, BALANCED_COMPACT_CONTROL_ARM: 0.4,
                         COMPACT_CAROUSEL_ARM: 0.2, "capacity_default": 2.0}[candidate]
                report["layer_committed_seconds"] = [
                    (seconds - heavy) * layer / (depth - 2) for layer in range(depth - 1)
                ] + [seconds - heavy / 2, seconds]
            report.update(_prefix_report(depth, seconds, [peak << 20] * 2))
            report.update(physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                          physical_baseline_bytes_by_rank=[100 << 20] * 2)
            return report

        return choose_execution(graph, order, "maxmemory", monotonic() + 4, capacity_probe, pilot_depth=16)

    # The capacity arm is only 2× slower than current, but 6× slower
    # than the measured Balanced recipe. That requires half the VRAM.
    peak = 700 if pinned else 900
    selected, comparison = select_capacity(peak)
    expected_reference = COMPACT_CAROUSEL_ARM if pinned else "current"
    assert selected == "capacity_default"
    assert comparison["balanced_reference"] == expected_reference
    assert comparison["balanced_reference_scope"] == "MATCHED_PILOT_COHORT"
    assert comparison["public_balanced_slowdown_status"] == "UNVERIFIED"
    candidate = next(row for row in comparison["attempts"] if row["candidate"] == "capacity_default")
    assert candidate["slowdown_vs_balanced"] == (6.0 if pinned else 2.0)
    assert candidate["slowdown_limit"] is None
    assert "shared_balanced_recipe_refusal" not in candidate


def test_compact_hash_pilots_share_one_batch_and_owner_weights(monkeypatch, tmp_path):
    from multigpubfs import distributed_launch, shard_policy
    from multigpubfs.launch import _pin_segmented_owner_weights
    from multigpubfs.memory_admission import COMPACT_CAROUSEL_ARM, WIDE_SENDER_FILTER_ARM, WIDE_SENDER_FILTER_CONTROL

    control = WIDE_SENDER_FILTER_CONTROL
    generation = "hash_generation_adaptive"
    arms = [control, COMPACT_CAROUSEL_ARM, WIDE_SENDER_FILTER_ARM, generation]
    plan_shape = dict(zip(arms, [(128, [900, 600]), (64, [400, 700]), (96, [710, 660]), (80, [880, 500])]))
    calls = []

    def plan(_native, env, _graph, _directory, inventory, shards, batch):
        arm = env["arm"]
        slots = 3 if arm == COMPACT_CAROUSEL_ARM else 1
        native_batch, capacities = plan_shape[arm]
        assert len(inventory) == 2
        calls.append((arm, shards, batch))
        plans = [dict(shards=shards, batch=batch or native_batch, capacity=capacity,
                      compact_transport=True, history_algorithm="HASH", compact_packet_slots=slots,
                      compact_receive_slots=slots)
                 for capacity in capacities]
        return dict(plan=plans[0], rank_plans=plans)

    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    monkeypatch.setattr(shard_policy, "choose_segmented_shards", lambda *args, **kwargs: {"target_shards": 2})
    environments = {arm: {"arm": arm, "MGBFS_SEGMENT_MAX_ROWS": "1024"} for arm in (*arms, "unrelated")}
    shared = distributed_launch.compact_hash_group_geometry(
        _binary_graph(), "native", environments, [{}, {}], monotonic() + 5, scratch=tmp_path,
    )
    assert shared == dict(arms=arms, shards=2, batch=64, owner_weights=[400, 500], segment_rows=200)
    assert calls == ([(control, 1, None)] + [(arm, 2, None) for arm in arms]
                     + [(arm, 2, 64) for arm in arms if arm != COMPACT_CAROUSEL_ARM])
    recorded = {"rank_plans": [{"capacity": 900}, {"capacity": 600}]}
    pinned = _pin_segmented_owner_weights(recorded, shared["owner_weights"])
    assert pinned["owner_cuts"] == [0, 1_908_874_354, 1 << 32]
    assert pinned["rank_plans"] == recorded["rank_plans"]


@pytest.mark.parametrize("candidate", ["ranked_dense_adaptive", "ranked_dense_xor_pull"])
@pytest.mark.parametrize("depth", [None, 1, 2, 3, 4])
def test_production_adaptation_must_occur_in_measured_window(candidate, depth):
    production = _prefix_report(6, 1.0)
    selection = {"selected": candidate, "status": "MEASURED", "scope": "MATCHED_PREFIX",
                 "matched_layer_sizes": _layers(4), "heavy_window_checkpoints": [2, 4]}
    if candidate == "ranked_dense_adaptive":
        pairs = [] if depth is None else [[0, 1]]
        ranks = [{"dense_owner_migrated_at": depth, "dense_owner_migration_pairs": pairs}] * 2
        selection.update(selected_dense_owner_migration_depths=[] if depth is None else [depth],
                         selected_dense_owner_migration_pairs=pairs)
    else:
        ranks = [{"dense_pull_layers": 1, "dense_first_pull_depth": depth}] * 2
    production["segment_memory_by_rank"] = ranks

    confirmed = depth in (2, 3)
    assert confirms_execution(selection, production) is confirmed
    assert selection["production_adaptation_confirmed"] is confirmed


@pytest.mark.parametrize(("preset", "proof", "rejection"), [
    ("balanced", "matched", None),
    ("balanced", "different-batch", "CONTROL_GEOMETRY_UNVERIFIED"),
    ("maxmemory", "matched", None),
    ("maxmemory", "no-migration", "MIGRATION_NOT_EXERCISED"),
    ("maxmemory", "no-control", "MATCHED_CONTROL_UNAVAILABLE"),
])
def test_materialized_dense_owner_pilot_needs_a_committed_matched_migration(preset, proof, rejection):
    arm, control = "ranked_dense_adaptive", "ranked_dense_adaptive_control"
    plan = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=32768, state_bytes=8)

    def launch(candidate, target, depth, phase_end):
        if candidate == control and proof == "no-control":
            raise ProfileBudgetExpired("control deadline")
        adaptive = candidate == arm
        seconds = 2.1 if candidate == control else 2.0
        peak = (700 if adaptive else 1400) << 20
        rank = {"admitted_batch": 256 if candidate == control and proof == "different-batch" else 512}
        if adaptive:
            seconds = 1.0 if preset == "balanced" else 4.0
            rank["dense_owner_adaptation_enabled"] = True
            if proof != "no-migration":
                rank.update(dense_owner_migrated_at=2, dense_owner_migration_depths=[2],
                            dense_owner_migration_pairs=[[0, 1]])
        return dict(_prefix_report(depth, seconds, [peak, peak]), world=2, rank_plans=[plan] * 2,
                    physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                    physical_baseline_bytes_by_rank=[100 << 20] * 2, segment_memory_by_rank=[rank] * 2)

    winner, evidence = choose_execution(
        _binary_graph(), ("current", arm, control), preset, monotonic() + 2, launch,
    )
    if rejection is None:
        assert winner == arm
        assert evidence["dense_owner_adaptation_comparison"]["depth"] == 2
        assert evidence["selected_dense_owner_migration_pairs"] == [[0, 1]]
    else:
        assert winner == "current"
        assert evidence["dense_owner_adaptation_comparison"] == rejection


def test_hash_generation_uses_bilateral_evidence_and_affected_layer_timing():
    control, adaptive = "hash_generation_control", "hash_generation_adaptive"
    plan = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=32768, state_bytes=8)
    row_bytes, moved = 16, 512
    proof = "measured"

    def launch(candidate, _output, depth, _deadline):
        active = candidate == adaptive
        report = _prefix_report(depth, 1.0 if active else 2.0)
        durations = [1 / 16] * (depth - 1) + [0.25 if active else 1.0]
        report["layer_committed_seconds"] = list(accumulate(durations, initial=0))
        ranks = [dict(admitted_batch=512, exact_exchange=True,
                      packet_transport={"protocol": "nccl_compact_credit_v2"}) for _ in range(2)]
        source_depth = 10 if proof == "startup-only" else depth - 1
        if active:
            for rank, row in enumerate(ranks):
                sent, received = (moved, 0) if rank == 0 else (0, moved)
                row.update(
                    generation_transfer_depth_limit=65, generation_parent_format="state-soa",
                    generation_parent_row_bytes=row_bytes, generation_staging_rows=512,
                    generation_staging_bytes=512 * row_bytes, generation_delegated_parents_sent=sent,
                    generation_delegated_parents_received=received,
                    generation_parent_payload_bytes_sent=sent * row_bytes,
                    generation_parent_payload_bytes_received=received * row_bytes,
                    generation_first_delegated_depth=source_depth if received else None,
                    generation_committed_transfers=[[source_depth, dict(source=0, helper=1, rows=moved)]],
                )
            if proof == "unilateral":
                ranks[1]["generation_committed_transfers"].clear()
        return dict(report, world=2, rank_plans=[plan] * 2, segment_memory_by_rank=ranks)

    def choose():
        return choose_execution(
            _binary_graph(), (control, adaptive), "balanced", monotonic() + 3, launch, pilot_depth=16,
        )

    winner, receipt = choose()
    assert winner == adaptive
    assert receipt["hash_generation_comparison"]["transferred_source_depths"] == [15]
    assert confirms_execution(receipt, launch(adaptive, None, 16, None))
    assert receipt["production_hash_generation_parents"] == moved
    proof = "startup-only"
    selected, evidence = choose()
    assert selected == control
    assert evidence["hash_generation_comparison"] == "DELEGATION_NOT_VERIFIED_IN_REPRESENTATIVE_WORK"
    assert not confirms_execution(receipt, launch(adaptive, None, 16, None))
    proof = "unilateral"
    selected, evidence = choose()
    assert selected == control
    assert evidence["attempts"][1]["comparison_excluded"] == "HASH_GENERATION_PLAN_NOT_VERIFIED"


@pytest.mark.parametrize(("other", "measured", "measured_pairs", "confirmed"), [
    ([2, 4], [2, 4], [[0, 1], [0, 1]], True),
    ([2, 4], [2, 4], [[0, 1], [0, 2]], False),
    ([2, 4], [2, 4], None, False),
    ([2, 4], [2, 3], [[0, 1], [0, 1]], False),
    ([2, 3], [2, 4], [[0, 1], [0, 1]], False),
    # Last checkpoint does not include expansion of depth 5.
    ([2, 4], [2, 4, 5], [[0, 1], [0, 1], [0, 2]], True),
])
def test_production_dense_migrations_match_the_measured_sequence(other, measured, measured_pairs, confirmed):
    production = _prefix_report(7, 1.0)
    production["segment_memory_by_rank"] = [{"dense_owner_migrated_at": 2, "dense_owner_migration_depths": depths,
                                             "dense_owner_migration_pairs": [[0, 1], [0, 1]]}
                                            for depths in ([2, 4], other, [2, 4])]
    selection = {"selected": "ranked_dense_adaptive", "status": "MEASURED", "scope": "MATCHED_PREFIX",
                 "matched_layer_sizes": _layers(5), "heavy_window_checkpoints": [2, 5],
                 "selected_dense_owner_migration_depths": measured,
                 "selected_dense_owner_migration_pairs": measured_pairs}
    assert confirms_execution(selection, production) is confirmed
    assert selection["production_adaptation_confirmed"] is confirmed


def test_xor_pull_without_comparable_push_cannot_win_balanced():
    pull = "ranked_dense_xor_pull"
    push = "ranked_dense_xor_push"

    def launch(candidate, target, depth, phase_end):
        if candidate == push:
            raise ProfileBudgetExpired("push deadline")
        report = _prefix_report(depth, 1.0 if candidate == pull else 2.0)
        if candidate == pull:
            report["segment_memory_by_rank"] = [{"dense_pull_layers": 2}] * 2
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", pull, push), "balanced", monotonic() + 3, launch,
    )
    assert selected == "baseline"
    assert evidence["xor_pull_comparison"] == "MATCHED_PUSH_UNAVAILABLE"


def test_maxmemory_prefers_completed_arm_after_capacity_refusal_without_nvml():
    geometry = dict(world=2, shards=1, batch=64, queue_capacity=128, capacity=1024, state_bytes=4)

    def launch(candidate, target, depth, phase_end):
        if candidate == "generic":
            raise NativeGraphAdmissionError("does not fit", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        seconds = 2.0 if candidate == "packed" else 1.0
        return dict(_prefix_report(19, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    rank_plans=[geometry, geometry] if candidate == "dense" else [])

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "packed", "dense"), "maxmemory", monotonic() + 2,
        launch, fallback="packed",
    )
    assert selected == "dense"
    assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
    assert evidence["unmeasured_baseline"]["reason"] == "GENERIC_DISTRIBUTED_NO_CAPACITY"
    assert evidence["completed_candidate_geometry"] == [geometry, geometry]


@pytest.mark.parametrize("missing", [None, "admitted_batch", "actual_queue_capacity"])
def test_sparse_prefix_does_not_discard_measured_dense_winner(missing):
    geometry = dict(world=2, shards=4, batch=64, queue_capacity=128, capacity=1024, state_bytes=4)

    def launch(candidate, target, depth, phase_end):
        report = _prefix_report(depth, 1.0 if candidate == "dense" else 2.0)
        if candidate == "dense":
            report["rank_plans"] = [geometry, geometry]
            report["segment_memory_by_rank"] = [
                {"bitmap_domain": 1 << 40, "bitmap_bytes": 1 << 36, "admitted_batch": 64, "actual_queue_capacity": 96},
                {"bitmap_domain": 1 << 40, "bitmap_bytes": 1 << 36, "admitted_batch": 32, "actual_queue_capacity": 80},
            ]
            if missing:
                report["segment_memory_by_rank"][1].pop(missing)
        return report

    selected, evidence = choose_execution(_binary_graph(), ("generic", "dense"), "balanced",
                                          monotonic() + 2, launch, pilot_depth=23, dense_domains={"dense": 1 << 40})
    if missing:
        assert selected == "generic"
        assert evidence["attempts"][1]["comparison_excluded"] == "PARTIAL_RANK_ADMISSION"
        return
    assert selected == "dense"
    measured = evidence["attempts"][1]
    assert measured["density_estimate"] == "SPARSE_PREFIX"
    assert measured["bitmap_domain_by_rank"] == [1 << 40, 1 << 40]
    assert measured["bitmap_plane_bytes_by_rank"] == [1 << 36, 1 << 36]
    assert evidence["selected_rank_geometry"] == [geometry, geometry]
    production = launch("dense", None, 23, None)
    assert confirms_execution(evidence, production)
    assert evidence["production_geometry_confirmed"] is True
    assert evidence["selected_admitted_queue_capacities"] == [96, 80]
    production["segment_memory_by_rank"][1]["actual_queue_capacity"] = 64
    assert not confirms_execution(evidence, production)
    assert evidence["production_admitted_queue_capacities"] == [96, 64]
    assert evidence["production_geometry_confirmed"] is False
    production["segment_memory_by_rank"][1]["actual_queue_capacity"] = 80
    production["segment_memory_by_rank"][1]["admitted_batch"] = 48
    assert not confirms_execution(evidence, production)
    assert evidence["production_geometry_confirmed"] is False
    assert evidence["production_performance_status"] == "UNVERIFIED_GEOMETRY"


@pytest.mark.parametrize("bad_pilot", [False, True])
def test_hash_owner_cuts_scope_binds_actual_winner_map(bad_pilot):
    geometry = dict(world=2, shards=4, batch=128, queue_capacity=256, capacity=4096, state_bytes=8)
    control_cuts = [0, 1 << 31, 1 << 32]
    packed_cuts = [0, 1 << 30, 1 << 32]

    def report_for(depth, seconds, cuts, *, peer_cuts=None):
        return dict(
            _prefix_report(depth, seconds), world=2, owner_cuts=list(cuts),
            rank_plans=[geometry.copy() for _ in range(2)],
            segment_memory_by_rank=[
                dict(admitted_batch=128, admitted_owner_cuts=list(cuts)),
                dict(admitted_batch=128, admitted_owner_cuts=list(cuts if peer_cuts is None else peer_cuts)),
            ],
        )

    def launch(candidate, _target, depth, _deadline):
        if candidate == "current":
            return dict(report_for(depth, 2.0, control_cuts), external_trial=0)
        return dict(report_for(depth, 1.0, packed_cuts, peer_cuts=control_cuts if bad_pilot else None),
                    external_trial=1)

    selected, evidence = choose_execution(
        _binary_graph(), ("current", "packed"), "balanced", monotonic() + 3, launch, pilot_depth=16,
    )
    if bad_pilot:
        assert selected == "current"
        assert evidence["attempts"][1]["comparison_excluded"] == "HASH_OWNER_CUTS_NOT_VERIFIED"
        return

    assert selected == "packed"
    assert evidence["status"] == "MEASURED"
    assert evidence["selected_admitted_hash_owner_cuts"] == packed_cuts
    assert confirms_execution(evidence, report_for(16, 1.0, packed_cuts))
    assert evidence["production_hash_owner_cuts_confirmed"] is True
    assert not confirms_execution(evidence, report_for(16, 1.0, control_cuts))
    assert evidence["production_hash_owner_cuts_confirmed"] is False
    assert evidence["production_admitted_hash_owner_cuts"] == control_cuts
    assert evidence["production_performance_status"] == "UNVERIFIED_OWNER_CUTS"


@pytest.mark.parametrize("refused", [False, True])
def test_admitted_alternative_replaces_refusal_but_not_baseline_timeout(refused):
    def launch(candidate, target, depth, phase_end):
        if candidate == "generic":
            if refused:
                raise NativeGraphAdmissionError("does not fit", "GENERIC_DISTRIBUTED_NO_CAPACITY")
            raise ProfileBudgetExpired("pilot deadline")
        return dict(_prefix_report(1, 1.0), reason="TIME_LIMIT")

    selected, evidence = choose_execution(_binary_graph(), ("generic", "orbit"), "maxmemory",
                                          monotonic() + 2, launch)
    assert selected == ("orbit" if refused else "generic")
    assert evidence["status"] == ("ADMISSION_ONLY_UNVERIFIED" if refused else "INCONCLUSIVE")
    assert not confirms_execution(evidence, _prefix_report(2, 5.0))


@pytest.mark.parametrize("preset,status,scope,compared,attempts,selected", [
    ("balanced", "INCONCLUSIVE", None, (), (), "generic"),
    ("balanced", "MEASURED", "MATCHED_PREFIX", ("generic", "ranked_dense"), (), "generic"),
    ("balanced", "MEASURED", "FULL_BFS", ("generic", "ranked_dense"), (), "generic"),
    ("balanced", "MEASURED", "MATCHED_PREFIX", ("generic", "dihedral_dense"), (), "dihedral_dense"),
    ("balanced", "INCONCLUSIVE", None, (),
     ({"candidate": "dihedral_dense", "capacity_stop": "SEGMENT_MEMORY_BUDGET"},), "generic"),
    ("maxmemory", "INCONCLUSIVE", None, (), (), "generic"),
])
def test_certified_local_orbit_does_not_replace_the_pilot_decision(
    monkeypatch, preset, status, scope, compared, attempts, selected,
):
    from multigpubfs import _topspin

    n, repeat = 17, 6
    generators = []
    for swaps in ((0,), range(0, n - 1, 2), range(1, n - 1, 2)):
        row = list(range(n))
        for position in swaps:
            row[position], row[position + 1] = position + 1, position
        generators.append(row)
    graph = GraphDefinition.permutation(generators, [*range(n - repeat), *([n - repeat] * repeat)])
    request = _topspin.dihedral_request(graph, None)
    inventory = [{"free_bytes": 34_070_331_392, "additional_reserve_bytes": 2 << 30}] * 8
    monkeypatch.setattr(_topspin, "_invoke", lambda *_: pytest.fail("redundant ABI probe"))
    plan = _topspin.admit_frontier(graph, "native", {}, tuple(range(8)), request, inventory, v2_available=True)
    assert plan["max_seconds"] is None
    assert plan["allocated_rank_domain"] == 494_010_316_800
    assert max(plan["guarded_minimum_bytes_by_rank"]) == 23_223_877_624

    assert plan["orbit_local_generators"] == 2
    evidence = {"status": status, "scope": scope, "selected": selected,
                "compared_candidates": compared, "attempts": attempts}
    before = dict(evidence)
    assert prefer_admitted_orbit(preset, evidence, plan, 8) == selected
    assert evidence == before


def test_execution_selection_rejects_wrong_layers_beyond_cpu_prefix():
    def launch(candidate, target, depth, phase_end):
        report = _prefix_report(depth, 10.0)
        if candidate == "bad":
            report["layer_sizes"][-1] += 1
        return report

    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        choose_execution(_binary_graph(), ("generic", "bad"), "balanced", monotonic() + 2, launch)


@pytest.mark.parametrize("missing", [None, "physical_peak_bytes_by_rank", "physical_peak_scope",
                                    "physical_devices_by_rank", "physical_baseline_bytes_by_rank",
                                    "physical_work_identity", "work-contract", "work-boundary", "unfinished-work",
                                    "truncated-ranks"])
def test_maxmemory_requires_physical_peaks_and_reports_time_independently(missing):
    settings = {
        "generic": (1.0, [1200, 1100]),
        "partial_saving": (5.0, [700, 650]),
        "half_peak": (8.0, [560, 600]),
    }

    def launch(candidate, target, depth, phase_end):
        seconds, peaks = settings[candidate]
        report = _prefix_report(depth, seconds, peaks)
        if missing == "truncated-ranks":
            report["world"] = 3
        elif missing == "work-contract":
            report["physical_work_identity"]["result_contract"] = "STATE_ARCHIVE" if candidate == "half_peak" else "LAYER_COUNTS"
        elif missing == "work-boundary":
            report["physical_work_identity"]["layer_sizes"] = report["layer_sizes"][:-1]
        elif missing == "unfinished-work":
            report["reason"] = report["physical_work_identity"]["reason"] = "TIME_LIMIT"
        elif missing is not None:
            report.pop(missing)
        return report

    selected, evidence = choose_execution(
        _binary_graph(), settings, "maxmemory", monotonic() + 2, launch
    )
    if missing is None:
        assert selected == "half_peak"
        assert evidence["status"] == "MEASURED"
        assert [row["slowdown_limit"] for row in evidence["attempts"]] == [None, None, None]
    elif missing == "work-contract":
        # The absolute minimum has a different output contract. Only the
        # intermediate saving is comparable with the generic reference.
        assert selected == "partial_saving"
        assert evidence["status"] == "MEASURED"
    else:
        assert selected == "generic"
        if missing == "unfinished-work":
            from multigpubfs.execution_selection import _observed_memory

            assert evidence["status"] == "INCONCLUSIVE"
            assert _observed_memory(launch("half_peak", None, 16, None))["physical_work_identity"] is None
        else:
            assert evidence["status"] in ("PHYSICAL_PEAK_UNAVAILABLE", "NO_ADMISSIBLE_MEMORY_GAIN")
        assert all(row.get("slowdown_limit") is None for row in evidence["attempts"])


def test_equal_full_timings_after_an_orbit_probe_retain_the_reference():
    from multigpubfs.production_selection import require_native_selection

    def launch(key, target, depth, end):
        return dict(_prefix_report(11, .01), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, receipt = choose_execution(
        _binary_graph(11), ("current", "dihedral_dense"), "balanced", monotonic() + 20, launch,
        first_probe="dihedral_dense", reference_prefix={"layer_sizes": [1, 1], "stop": "WORK_LIMIT"})
    assert selected == "current" and receipt["status"] == "MEASURED"
    assert receipt["scope"] == "FULL_BFS" and len(set(receipt["compared_seconds"].values())) == 1
    require_native_selection(receipt, {"current": True, "dihedral_dense": True})


def test_small_complete_graph_uses_baseline_without_gpu_pilots():
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])

    def launch(*args):
        pytest.fail("GPU pilot on a tiny graph")

    selected, evidence = choose_execution(graph, ("generic", "orbit"), "balanced", monotonic() + 2, launch)
    assert selected == "generic"
    assert evidence["status"] == "SMALL_EXACT_GRAPH"
    assert evidence["cpu_prefix"]["layer_sizes"] == [1, 1]


def test_enumerated_single_export_reuses_prefix_and_publishes_only_matching_work(monkeypatch):
    from multigpubfs import execution_selection

    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    prefix = dict(stop="EXHAUSTED", checked_edges=3, layer_sizes=[1, 1, 1])
    monkeypatch.setattr(execution_selection, "_cpu_prefix", lambda *_: pytest.fail("second CPU pass"))
    calls = []

    def probe(key, target, depth, end):
        calls.append((key, depth))
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1, 1], bfs_seconds=.001,
                    state_archive=dict(archive_status="COMPLETE", layer_sizes=[1, 1, 1], completed_through_depth=2))

    def select(edges):
        return choose_execution(graph, ("current",), "balanced", monotonic()+30, probe,
                                reference_prefix=dict(prefix, checked_edges=edges), direct_enumerated=True,
                                save_all_states=True, capture_archive=lambda *_: True)

    assert not select(0)[1]["attempts"]
    assert not select(2)[1]["attempts"]
    selected, proof = select(3)
    assert calls == [("current", 3)]
    assert selected == "current" and proof["status"] == "SMALL_NATIVE_COMPLETE"
    assert proof["cpu_prefix"] == prefix and proof["speed_status"] == "UNVERIFIED"
    assert proof["final_round_skipped"] == "STARTUP_EDGE_SET_EXHAUSTED"


def test_exhausted_startup_enumeration_skips_timing_only_for_the_original_work(monkeypatch):
    from multigpubfs import execution_selection

    graph = GraphDefinition.permutation([[1, 2, 3, 4, 5, 6, 0], [1, 0, 2, 3, 4, 5, 6]], list(range(7)))
    # Avoid binding eligibility to the CI host's wall clock.
    monkeypatch.setattr(execution_selection, "monotonic", lambda: 0.0)
    # The independent oracle has already paid for closure. Reuse that
    # evidence regardless of how much a fresh startup prefix would cost.
    from math import factorial
    known = [len(layer) for layer in graph.exact_layers(factorial(7))]
    receipt = dict(stop="EXHAUSTED", layer_sizes=known, checked_edges=graph.generator_count * sum(known))
    selected, proof = choose_execution(graph, ("current", "other"), "balanced", 110,
                                       lambda *_: pytest.fail("unnecessary pilot"),
                                       reference_prefix=receipt, direct_enumerated=True, save_all_states=True)
    assert selected == "current" and proof["enumerated_reference"] and not proof["attempts"]
    sizes = proof["cpu_prefix"]["layer_sizes"]
    assert sum(sizes) == 5040 and proof["cpu_prefix"]["checked_edges"] == 10080
    proof.update(requested_result_contract="STATE_ARCHIVE")
    report = dict(layer_sizes=sizes, status="COMPLETE", reason="FRONTIER_EXHAUSTED")
    assert not confirms_execution(proof, report)
    report["state_archive"] = dict(archive_status="COMPLETE", layer_sizes=sizes,
                                   completed_through_depth=len(sizes) - 1)
    assert confirms_execution(proof, report) and proof["archive_performance_status"] == "UNVERIFIED"
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(proof, dict(report, layer_sizes=sizes[:-1]))


@pytest.mark.parametrize("states,reason", [
    (3_750, "LAUNCH_DOMINATES_SMALL_BFS"),
    (15_625, "LAUNCH_DOMINATES_SMALL_BFS"),
])
def test_balanced_stops_after_a_verified_small_native_completion(monkeypatch, states, reason):
    from multigpubfs import execution_selection

    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], states), ([2, 1, 0, 1], states)], [0, 1])
    sizes = _layers(states.bit_length() - 1)
    sizes.append(states - sum(sizes))
    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=states, state_bytes=8)
    report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", world=2, layer_sizes=sizes,
                  bfs_seconds=0.06, external_trial=0, rank_plans=[geometry] * 2,
                  segment_memory_by_rank=[dict(admitted_batch=512, actual_queue_capacity=4096)] * 2)
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        clock[0] += 3.0
        return report

    candidates = ("balanced_default", *(f"other{i}" for i in range(18)))
    selected, evidence = choose_execution(graph, candidates, "balanced", clock[0] + 110, launch)
    assert calls == [selected] == ["balanced_default"]
    assert evidence["status"] == "SMALL_NATIVE_COMPLETE"
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["final_round_skipped"] == reason
    assert evidence["matched_layer_sizes"] == evidence["completed_candidate_layer_sizes"] == sizes
    assert evidence["selected_external_trial"] == 0
    assert evidence["selected_rank_geometry"] == [geometry] * 2
    assert evidence["speed_status"] == "UNVERIFIED" and "compared_seconds" not in evidence
    assert confirms_execution(evidence, report)
    assert not confirms_execution(evidence, dict(report, status="INCOMPLETE", reason="TIME_LIMIT",
                                                layer_sizes=sizes[:-1]))
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(evidence, dict(report, layer_sizes=[*sizes[:-1], sizes[-1] + 1]))


@pytest.mark.parametrize("preset,bits,archive,seconds", [
    ("maxmemory", 14, False, 0.06),
    ("balanced", 14, True, 0.06),
    ("balanced", 17, False, 0.06),
    ("balanced", 14, False, 1.0),
])
def test_balanced_small_completion_preserves_required_comparisons(monkeypatch, preset, bits, archive, seconds):
    from multigpubfs import execution_selection

    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        clock[0] += 3.0
        return dict(_prefix_report(bits, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    _, evidence = choose_execution(_binary_graph(bits), ("generic", "other"), preset, clock[0] + 110,
                                   launch, save_all_states=archive)
    assert calls == ["generic", "other"]
    assert evidence["status"] != "SMALL_NATIVE_COMPLETE"


@pytest.mark.parametrize("mapped,installations,mapped_peak,used", [
    ("hash_index_mapped", 0, None, False),
    ("hash_index_mapped", 2, None, True),
    ("hash_index_mapped", 0, 32 << 20, False),
    ("hash_index_hybrid", 0, 0, False),
    ("hash_index_hybrid", 0, 32 << 20, True),
])
def test_maxmemory_requires_mapped_index_usage(mapped, installations, mapped_peak, used):
    def launch(candidate, target, depth, phase_end):
        if candidate == mapped:
            report = _prefix_report(depth, 2.0, [500 << 20])
            rank = {
                "hash_snapshot_mapped_host_installations": installations,
                "hash_snapshot_mapped_host_bytes": 0,
                "hash_index_mapped_host_limit_bytes": 64 << 20,
            }
            if mapped_peak is not None:
                rank["hash_snapshot_mapped_peak_bytes"] = mapped_peak
            report["segment_memory_by_rank"] = [rank]
            return report
        return _prefix_report(depth, 1.0, [1200 << 20])

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", mapped), "maxmemory", monotonic() + 2, launch,
    )
    attempt = next(row for row in evidence["attempts"] if row["candidate"] == mapped)
    if used:
        assert selected == mapped
        assert attempt["mapped_hash_index_installations_by_rank"] == [installations]
        if mapped_peak is not None:
            assert attempt["mapped_hash_index_peak_bytes_by_rank"] == [mapped_peak]
        production = launch(mapped, None, evidence["matched_depth"], None)
        assert confirms_execution(evidence, production)
        assert evidence["production_mapped_hash_index_installations_by_rank"] == [installations]
        assert evidence["production_mapped_hash_index_peak_bytes_by_rank"] == (
            [mapped_peak] if mapped_peak is not None else None
        )
        production["segment_memory_by_rank"][0].update(
            hash_snapshot_mapped_host_installations=0, hash_snapshot_mapped_peak_bytes=0,
        )
        assert not confirms_execution(evidence, production)
        assert evidence["production_mapped_hash_index_installations_by_rank"] is None
    else:
        assert selected == "generic"
        assert attempt["comparison_excluded"] == "MAPPED_HASH_INDEX_NOT_EXERCISED"


@pytest.mark.parametrize("later_layer_failed", [False, True])
def test_archived_production_must_cover_matched_pilot_prefix(later_layer_failed):
    matched = [1, 4, 6]
    computed = [*matched, 4] if later_layer_failed else matched
    archived = computed[:-1]
    evidence = dict(selected="hash_index_hybrid", status="MEASURED", scope="MATCHED_PREFIX",
                    matched_layer_sizes=matched, pilot_result_contract="STATE_ARCHIVE")
    production = dict(
        status="INCOMPLETE", reason="STATE_ARCHIVE_DISK_BUDGET", layer_sizes=computed,
        state_archive_failed_depth=len(archived), state_archive={"layer_sizes": archived},
        segment_memory_by_rank=[{"hash_snapshot_mapped_host_installations": 0,
                                 "hash_snapshot_mapped_peak_bytes": 32 << 20}],
    )
    assert confirms_execution(evidence, production) is later_layer_failed
    assert evidence["production_archive_prefix_confirmed"] is later_layer_failed
    assert evidence["archive_performance_status"] == ("MATCHED_PREFIX" if later_layer_failed else "UNVERIFIED")


@pytest.mark.parametrize("drift", [0, 65 << 20, 110 << 20])
def test_maxmemory_retains_measured_balanced_if_no_compatible_lower_peak(drift):
    def launch(candidate, target, depth, phase_end):
        fastest = candidate == "orbit"
        report = _prefix_report(depth, 1.0 if fastest else 2.0, [1200 << 20, 1100 << 20])
        report.update(physical_devices_by_rank=["GPU-a", "GPU-b"],
                      physical_peak_scope="device_wide",
                      physical_baseline_bytes_by_rank=[100 << 20, (100 << 20) + (drift if fastest else 0)])
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit"), "maxmemory", monotonic() + 2, launch
    )
    assert selected == "orbit"
    assert evidence["status"] == "NO_ADMISSIBLE_MEMORY_GAIN"
    other = next(row for row in evidence["attempts"] if row["candidate"] == "generic")
    assert other["guarded_peak_bytes"] == max(1200 << 20, (1100 << 20) + drift)


@pytest.mark.parametrize(("compact_peak", "winner", "slowdown_limit", "status"), [
    (1600, "current", None, "MEASURED"),
    (700, "compact", None, "MEASURED"),
])
def test_maxmemory_uses_balanced_prefix_winner_for_slowdown(compact_peak, winner, slowdown_limit, status):
    measurements = {"current": (10.0, 1400), "marginally_faster": (9.5, 3000), "compact": (60.0, compact_peak)}

    def launch(candidate, target, depth, phase_end):
        seconds, peak = measurements[candidate]
        return dict(_prefix_report(depth, seconds, [peak << 20, (peak - 20) << 20]),
                    physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                    physical_baseline_bytes_by_rank=[100 << 20, 100 << 20])

    def choose(preset):
        return choose_execution(_binary_graph(), measurements, preset, monotonic() + 2, launch)

    balanced, baseline = choose("balanced")
    selected, evidence = choose("maxmemory")
    assert balanced == "marginally_faster"
    assert evidence["scope"] == baseline["scope"] == "MATCHED_PREFIX"
    assert evidence["compared_seconds"] == baseline["compared_seconds"]
    assert evidence["balanced_reference"] == balanced
    assert selected == winner
    assert evidence["status"] == status
    compact = next(row for row in evidence["attempts"] if row["candidate"] == "compact")
    assert compact["slowdown_vs_balanced"] == pytest.approx(60 / 9.5)
    assert compact["slowdown_limit"] == slowdown_limit


def test_maxmemory_uses_heavy_balanced_winner_but_compares_whole_prefix_peaks_and_time():
    depth = 18
    measurements = {
        "current": (10.0, 8.0, 1400),
        "ranked": (11.0, 2.0, 900),
        "compact": (60.0, 55.0, 700),
    }

    def launch(candidate, target, checkpoint, phase_end):
        assert checkpoint == depth
        whole, heavy, peak = measurements[candidate]
        early = whole - heavy
        stamps = [early * layer / (depth - 2) for layer in range(depth - 1)]
        stamps += [early + heavy / 2, whole]
        return dict(_prefix_report(checkpoint, whole, [peak << 20, (peak - 20) << 20]),
                    layer_committed_seconds=stamps, physical_devices_by_rank=["GPU-a", "GPU-b"],
                    physical_peak_scope="device_wide", physical_baseline_bytes_by_rank=[100 << 20, 100 << 20])

    def choose(preset):
        return choose_execution(_binary_graph(), measurements, preset, monotonic() + 2, launch, pilot_depth=depth)

    balanced, baseline = choose("balanced")
    selected, evidence = choose("maxmemory")
    assert balanced == evidence["balanced_reference"] == "ranked"
    assert selected == "compact"
    assert baseline["heavy_window_checkpoints"] == [depth - 2, depth]
    assert evidence["scope"] == baseline["scope"] == "MATCHED_PREFIX"
    assert evidence["balanced_reference_work"] == {
        "candidate": balanced, "timing_basis": "heavy_commit_seconds",
        "expansion_checkpoints": baseline["heavy_window_checkpoints"],
    }
    assert evidence["timing_basis"] == "commit_seconds"
    assert evidence["status"] == "MEASURED"
    compact = next(row for row in evidence["attempts"] if row["candidate"] == "compact")
    assert compact["slowdown_vs_balanced"] == pytest.approx(60.0 / 11.0)
    assert compact["slowdown_limit"] is None


@pytest.mark.parametrize("stamped, depth_gap", [(False, 0), (True, 0), (True, 2)])
def test_time_limited_prefix_compares_only_at_same_commit_boundary(stamped, depth_gap):
    def launch(candidate, target, depth, phase_end):
        faster = candidate == "orbit"
        depth -= depth_gap if faster else 0
        report = _prefix_report(depth, 10.0)
        if faster:
            report["reason"] = "TIME_LIMIT"
        if stamped:
            report["layer_committed_seconds"] = [
                layer * (0.1 if faster else 0.2) for layer in range(depth + 1)
            ]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit"), "balanced", monotonic() + 2, launch
    )
    assert selected == ("orbit" if stamped else "generic")
    if stamped:
        assert evidence["timing_basis"] == "heavy_commit_seconds"
        first, last = evidence["heavy_window_checkpoints"]
        assert 0 < first < last == evidence["matched_depth"]
        assert evidence["matched_depth"] == evidence["pilot_depth"] - depth_gap

@pytest.mark.parametrize("candidate,seconds,winner", [
    ("direct", 2.0, "direct"),
    ("direct", 3.0, "baseline"),
    ("direct", 6.0, "baseline"),
    ("ranked_dense_grouped", 2.0, "baseline"),
])
def test_full_bfs_must_beat_the_timed_reference_committed_lower_bound(candidate, seconds, winner):
    def launch(arm, target, depth, phase_end):
        if arm == "baseline":
            return dict(_prefix_report(12, 12.0), reason="TIME_LIMIT",
                        layer_committed_seconds=[3 + layer * 0.25 for layer in range(13)])
        report = dict(_prefix_report(13, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if arm == "ranked_dense_grouped":
            index = dict(prefix_layout="grouped", capacity_tiles=16, prefix_bytes=64,
                         scan_workspace_bytes=64, sequential_layers=1)
            report["segment_memory_by_rank"] = [{"frontier_tile_index": index}]
        return report

    selected, evidence = choose_execution(
        _binary_graph(13), ("baseline", candidate), "balanced", monotonic() + 2, launch, pilot_depth=16,
    )
    assert selected == winner
    if winner == candidate:
        assert evidence["unmeasured_baseline"] == {"candidate": "baseline", "reason": "TIME_LIMIT"}
        assert evidence["completed_faster_than_reference"] == {
            "reference_committed_depth": 12, "reference_seconds_lower_bound": 3.0,
            "completed_native_seconds": 2.0,
        }
        assert evidence["speed_status"] == "UNVERIFIED"
        with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
            confirms_execution(evidence, dict(_prefix_report(12, 2.0), status="COMPLETE"))
    else:
        assert "completed_faster_than_reference" not in evidence


def test_dense_exhaustion_only_charges_expanded_sources():
    from multigpubfs.transport_evidence import _generation_samples

    ranks = [dict(dense_rank_domain_exhausted=True, bitmap_domain=4,
                  generation_samples=[dict(source_depth=0, source_parents=n)]) for n in (1, 0)]
    report = dict(segment_memory_by_rank=ranks)
    assert _generation_samples(report, [1, 3], True) == [r["generation_samples"] for r in ranks]
    ranks[0]["dense_rank_domain_exhausted"] = False
    assert _generation_samples(report, [1, 3], True) is None
    ranks[1]["dense_rank_domain_exhausted"] = False
    assert _generation_samples(report, [1, 3], True) is None
    for r, n in zip(ranks, (1, 2)):
        r["generation_samples"].append(dict(source_depth=1, source_parents=n))
    assert _generation_samples(report, [1, 3], True) is not None


def test_timed_balanced_reference_keeps_full_product_and_prefilter_comparison():
    baseline = "balanced_default"
    control = "ranked_dense_product"
    filtered = "ranked_dense_product_prefilter"
    domain = 1 << 13
    plan = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=domain, state_bytes=1)
    times = {control: 4.211, filtered: 3.583}

    def launch(candidate, target, depth, phase_end):
        if candidate == baseline:
            # The last committed prefix alone took longer than both complete runs.
            return dict(_prefix_report(12, 6.1), reason="DEADLINE",
                        layer_committed_seconds=[0.5 * i for i in range(13)])
        packet = {"rank_prefilter_policy": "off", "destination_local_rank_bytes": 4}
        if candidate == filtered:
            packet.update(rank_prefilter_policy="auto", rank_prefilter_removed_remote_rows=256,
                          rank_prefilter_auto=dict(first_committed_policy_depth=10,
                                                   first_committed_policy_removal_depth=11,
                                                   committed_policy_removed_rows=64))
        ranks = [dict(bitmap_domain=domain, bitmap_owner_page=0, product_route_generators=2,
                      admitted_batch=plan["batch"], actual_queue_capacity=plan["queue_capacity"],
                      packet_transport=dict(packet)) for _ in range(2)]
        return dict(_prefix_report(13, times[candidate]), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    world=2, rank_plans=[plan, plan], segment_memory_by_rank=ranks)

    selected, evidence = choose_execution(
        _binary_graph(13), (baseline, control, filtered), "balanced", monotonic() + 20, launch,
        pilot_depth=16, dense_domains={control: domain, filtered: domain},
    )
    assert selected == filtered
    assert evidence["status"] == "MEASURED"
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["unmeasured_baseline"] == {"candidate": baseline, "reason": "DEADLINE"}
    assert evidence["compared_seconds"] == times
    assert evidence["rank_prefilter_comparisons"][filtered]["first_filtered_depth"] == 11
    assert confirms_execution(evidence, launch(selected, None, 13, None))


@pytest.mark.parametrize("budget,stamped", [(True, True), (False, True), (True, False)])
def test_resident_cancel_scores_only_supervised_commits(budget, stamped):
    def launch(candidate, target, depth, phase_end):
        if candidate == "baseline":
            return _prefix_report(depth, 9.0) | dict(
                layer_committed_seconds=[i * .3 for i in range(depth + 1)])
        return dict(_prefix_report(depth, 50.0), reason="CANCELLED",
                    pilot_launch_mode="resident", pilot_cancel_at_budget=budget,
                    layer_committed_seconds=[i * .1 for i in range(depth + 1)] if stamped else [])

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", "direct"), "balanced", monotonic()+2, launch, pilot_depth=24)
    assert selected == ("direct" if budget and stamped else "baseline")
    if budget and stamped:
        assert evidence["scope"] == "MATCHED_PREFIX"
        row = next(x for x in evidence["attempts"] if x["candidate"] == "direct")
        assert row["native_stop_reason"] == "CANCELLED"
        assert row["native_seconds"] is None


def test_timed_reference_win_survives_a_final_round_without_a_speed_comparison():
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        if candidate == "baseline" and calls.count(candidate) == 1:
            return dict(_prefix_report(12, 12.0), reason="DEADLINE",
                        layer_committed_seconds=[layer * 0.25 for layer in range(13)])
        if candidate == "late" or (candidate == "direct" and calls.count(candidate) == 1):
            return dict(_prefix_report(13, 2.0 if candidate == "direct" else 8.0),
                        status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        raise ProfileBudgetExpired("pilot deadline")

    selected, evidence = choose_execution(
        _binary_graph(13), ("baseline", "direct", "late", "other"), "balanced",
        monotonic() + 15, launch, pilot_depth=48,
    )
    assert selected == "direct"
    assert evidence["completed_faster_than_reference"]["reference_seconds_lower_bound"] == 3.0
    assert evidence["final_round"]["selected"] == "late"


@pytest.mark.parametrize("migrated", [False, True])
def test_full_candidate_shares_prefix_with_two_capped_candidates(migrated):
    def launch(candidate, target, depth, phase_end):
        complete = candidate == "direct"
        report = _prefix_report(depth + int(complete), 20.0 if complete else 10.0)
        if complete:
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
            if migrated:
                report["segment_memory_by_rank"] = [{"dense_owner_migrated_at": 2}] * 2
        step = {"baseline": 0.2, "other": 0.15, "direct": 0.1}[candidate]
        report["layer_committed_seconds"] = [i * step for i in range(len(report["layer_sizes"]))]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", "other", "direct"), "balanced",
        monotonic() + 2, launch, pilot_depth=24,
    )
    assert selected == "direct"
    assert evidence["matched_depth"] == 24
    assert evidence["timing_basis"] == ("commit_seconds" if migrated else "heavy_commit_seconds")
    if migrated:
        assert evidence["heavy_window_excluded"] == "DENSE_OWNER_MIGRATION_BEFORE_WINDOW"
    assert evidence["compared_candidates"] == ["baseline", "other", "direct"]


@pytest.mark.parametrize(("pull_depth", "push_gap"), [(None, 0), (23, 0), (24, 0), (None, 1)])
def test_pull_comparison_requires_evidence_for_heavy_window(pull_depth, push_gap):
    push = "ranked_dense_xor_push"
    pull = "ranked_dense_xor_pull"

    def launch(candidate, target, depth, phase_end):
        step = 0.1 if candidate == pull else 0.2
        if candidate == push:
            depth -= push_gap
        report = _prefix_report(depth, 10.0)
        if candidate == push and push_gap:
            report["reason"] = "TIME_LIMIT"
        report["layer_committed_seconds"] = [i * step for i in range(depth + 1)]
        if candidate == pull:
            report["segment_memory_by_rank"] = [{"dense_pull_layers": 1, "dense_first_pull_depth": pull_depth}] * 2
        return report

    selected, evidence = choose_execution(
        _binary_graph(), (push, pull), "balanced", monotonic() + 2, launch, pilot_depth=24,
    )
    if pull_depth == 24 or push_gap:
        assert selected == push
        assert evidence["xor_pull_comparison"] == "PULL_NOT_EXERCISED_IN_PREFIX"
        return
    assert selected == pull
    if pull_depth is None:
        assert evidence["timing_basis"] == "commit_seconds"
        assert evidence["heavy_window_excluded"] == "PULL_NOT_VERIFIED_IN_HEAVY_WINDOW"
    else:
        assert evidence["timing_basis"] == "heavy_commit_seconds"
        first, last = evidence["heavy_window_checkpoints"]
        assert first <= pull_depth < last


def test_heavy_window_uses_expanded_frontiers_and_excludes_the_fading_tail():
    from multigpubfs.execution_selection import _heavy_prefix_window

    sizes = [1, 80, 4000, 7000, 2500, 800, 90, 10, 1]
    assert _heavy_prefix_window(sizes) == (2, 4)
    # The next frontier is not part of the observed work.
    assert _heavy_prefix_window([1, 1, 8, 64, 100_000]) == _heavy_prefix_window([1, 1, 8, 64, 1]) == (2, 4)


def test_full_candidate_without_total_time_does_not_discard_timed_prefix():
    def launch(candidate, target, depth, phase_end):
        capped = candidate == "capped"
        report = _prefix_report(depth if capped else depth + 1,
                                None if candidate == "unstamped_total" else 10.0)
        if not capped:
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        step = 0.1 if capped else 0.2
        report["layer_committed_seconds"] = [i * step for i in range(len(report["layer_sizes"]))]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", "unstamped_total", "capped"), "balanced",
        monotonic() + 2, launch, pilot_depth=24,
    )
    assert selected == "capped"
    assert evidence["scope"] == "MATCHED_PREFIX"
    assert evidence["matched_depth"] == 24


def test_extended_budget_leaves_time_for_all_three_candidates(monkeypatch):
    from multigpubfs import execution_selection

    clock = [0.0]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    stops = []

    def launch(candidate, target, depth, phase_end):
        stops.append(phase_end - clock[0])
        clock[0] = phase_end
        return _prefix_report(depth, 1.0)

    arms = ("generic", "dense", "orbit")
    assert execution_selection.automatic_selection_seconds(None) is None
    budget = execution_selection.portfolio_response_deadline(None, arms, "balanced", {})
    choose_execution(_binary_graph(), arms, "balanced", budget, launch, pilot_depth=23)
    assert stops == pytest.approx([budget / len(arms)] * len(arms))
    assert execution_selection.automatic_selection_seconds(30) == 30

def test_screening_can_promote_a_candidate_beyond_the_first_three():
    candidates = ("generic", "dense", "packed2", "packed5", "packed7")
    durations = dict(zip(candidates, (4.0, 3.0, 2.0, 1.0, 5.0)))

    def launch(candidate, target, depth, phase_end):
        return _prefix_report(depth, durations[candidate])

    selected, evidence = choose_execution(_binary_graph(), candidates, "balanced", monotonic() + 110, launch)
    assert selected == "packed5"
    assert set(evidence["screening"]["compared_candidates"]) == set(candidates)
    assert evidence["final_round"]["matched_depth"] > evidence["screening"]["matched_depth"]
    assert "packed5" in evidence["final_round"]["candidates"]


@pytest.mark.parametrize("price", [.25, 1.5])
def test_same_short_deadline_prices_the_complete_catalogue_at_observed_wall(monkeypatch, price):
    from multigpubfs import execution_selection as selection

    pool = ("anchor", "rival", "another", "later", "fifth", "sixth")
    clock, calls = [0.], []
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])

    def launch(key, _target, depth, end):
        assert clock[0] + price <= end <= 8.
        calls.append((key, depth))
        clock[0] += price
        return _prefix_report(depth, price / 2 if key == "rival" else price)

    winner, result = choose_execution(_binary_graph(None), pool, "balanced", 8., launch)
    assert winner == "rival" and clock[0] <= 8.
    if price == 1.5:
        assert result["final_round_skipped"] == "EXTENSION_OUTSIDE_REMAINING_WALL"
        cost = result["prefix_extension"]
        assert cost["next_cohort_seconds"] + cost["production_prefix_seconds"] >= 8. - clock[0]
        assert result["screening_deferred_candidates"]
        assert len(set(d for _, d in calls)) == 1
        return
    screen, final = result["screening"], result["final_round"]
    plan = screen["followup_budget"]
    assert plan["cold_price_seconds"] == pytest.approx(price)
    assert len(final["candidates"]) == min(len(pool), int(plan["remaining_seconds"] // price))
    assert {"anchor", winner} <= set(final["candidates"])
    assert len(calls) <= selection.execution_trial_bound(pool, "balanced", pool)
    assert set(final["candidates"]) == set(pool)


def test_capped_comparison_accounts_for_censoring_before_the_next_decision():
    from math import log
    from multigpubfs.pilot_value import _challenger_value

    # One second remains after replay. At unit relative cost every
    # completed observation is actionable. For one block the predictive
    # survival is 1/(1+y). For two it is 4/(2+y)^2. Integrate on [0,1].
    assert _challenger_value(1, 1., 1., 1., 2., 2.) == pytest.approx(-2 * log(2))
    assert _challenger_value(2, 2., 1., 1., 2., 2.) == pytest.approx(-11 / 9)


def test_balanced_collects_two_intervals_at_first_identifiable_depth():
    from multigpubfs.execution_selection import _compare_execution

    def launch(candidate, target, depth, phase_end):
        duration = 1. if candidate == "a" else 2.
        return dict(_prefix_report(depth, duration),
                    layer_committed_seconds=[duration * i / depth for i in range(depth + 1)])

    _, result = _compare_execution(_binary_graph(), ("a", "b"), "balanced",
                                   monotonic() + 30, launch, pilot_depth=2)
    assert result["matched_depth"] == 2
    assert {row["candidate"]: row["matched_commit_blocks"] for row in result["attempts"]} == {
        "a": [.5, .5], "b": [1., 1.]}


def test_challenger_censoring_depends_on_probe_not_production():
    from math import log
    from multigpubfs.pilot_value import _challenger_value, rank_challengers

    # With one second for a single wave the completion cutoff remains 1.
    # Two seconds of production doubles the integral of (1-y) on [0,1]
    # against the predictive law, leaving the charge 1 + log(2) unchanged.
    value = _challenger_value(1, 1., 2., 1., 3., 2., probe_work=1.)
    assert value == pytest.approx(1 - 3 * log(2))

    sizes = [1, 2, 4]
    rows = [dict(candidate=k, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                 layer_sizes=sizes, matched_commit_blocks=[1., 2.], wall_seconds=3.)
            for k in ("a", "b")]

    def score(domain):
        return rank_challengers(rows, "a", ["b"], sizes, 10., domain=domain)["b"]

    short, long = score(sum(sizes)), score(None)
    assert short["probe_anchor_seconds"] == long["probe_anchor_seconds"] == 4.
    assert set(short["remaining_inputs"].values()) == {4.}
    assert set(long["remaining_inputs"].values()) == {12.}
    assert rank_challengers(rows, "a", ["b"], sizes, 10., domain=6) == {}


def test_matched_challenger_charges_launch_once_and_keeps_reference(monkeypatch):
    from multigpubfs import execution_selection

    clock = [0.]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    candidates = ("reference", "leader", "expensive", "cheap")
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append((candidate, depth))
        duration = {"reference": 3., "leader": 1., "expensive": 1.5, "cheap": 1.5}[candidate]
        clock[0] += duration + (2. if candidate == "expensive" else .25)
        return dict(_prefix_report(depth, duration),
                    layer_committed_seconds=[duration * i / depth for i in range(depth + 1)])

    # The screen and a replay have the same four measured walls.
    # Reserve both anchors and the more costly alternative with room
    # to finish, but less slack than the cheaper alternative costs.
    reference, leader, expensive, cheap = 3.25, 1.25, 3.5, 1.75
    screen = reference + leader + expensive + cheap
    budget = screen + reference + leader + expensive + cheap / 2
    _, result = choose_execution(_binary_graph(), candidates, "balanced", budget, launch)
    assert result["final_round_skipped"] == "EXTENSION_OUTSIDE_REMAINING_WALL"
    comparison = result["bayesian_challengers"]
    assert comparison["order"] == ["cheap", "expensive"]
    assert comparison["model"] == "paired_rate_v4"
    # Both challengers observed the same pair. Their observation laws
    # agree even though replay costs differ. A reset keeps only block two.
    from math import exp
    for name in comparison["order"]:
        row = comparison["scores"][name]
        assert row["block_ratios"] == pytest.approx([1.5, 1.5])
        assert row["win_probability"] == pytest.approx([4 * exp(-3), exp(-1.5)])
    assert len(set(d for _, d in calls)) == 1
    assert set(result["prefix_extension"]["cohort"]) == {"reference", "leader", "cheap"}
    assert result["prefix_extension"]["next_cohort_seconds"] > budget - clock[0]


def test_no_optional_replay_when_even_full_domain_saving_cannot_cover_it(monkeypatch):
    from multigpubfs import execution_selection

    clock, calls = [0.], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    candidates = ("reference", "a", "b", "c")

    def launch(key, target, depth, end):
        calls.append(key)
        duration = 1. if key == "reference" else 3.
        clock[0] += duration + .25
        return dict(_prefix_report(depth, duration),
                    layer_committed_seconds=[duration * i / depth for i in range(depth + 1)])

    selected, result = choose_execution(_binary_graph(27), candidates, "balanced", 110., launch,
                                         dense_domains={"reference": 1 << 27})
    assert selected == "reference" and calls == list(candidates)
    assert result["final_round_skipped"] == "NO_POSITIVE_CHALLENGER_VALUE"
    assert result["bayesian_challengers"]["deferred"] == list(candidates[1:])


@pytest.mark.parametrize("bits,late_ratio,stop", [
    (33, .95, "PROFILE_LAYER_LIMIT"),  # A reversal on the measured late block.
    (48, 1.1, "PROFILE_LAYER_LIMIT"),  # A reversal is still possible on the larger suffix.
    (33, 3., "TIME_LIMIT"),            # Partial-layer wall cost cannot price a replay.
])
def test_optional_pilots_allow_late_reversals_and_keep_censored_evidence(monkeypatch, bits, late_ratio, stop):
    from multigpubfs import execution_selection

    clock, final, seen = [0.], [], set()
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(key, target, depth, end):
        if key in seen:
            final.append(key)
            seconds = 1. if key == "challenger" else 2.
            clock[0] += seconds + .25
            return dict(_prefix_report(bits, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        seen.add(key)
        first, last = (.5, .5) if key == "reference" else (1.5, 1.5)
        reason = "PROFILE_LAYER_LIMIT"
        if key == "challenger":
            last = .5 * late_ratio
            reason = stop
        clock[0] += first + last + .25
        mid = depth // 2
        stamps = [first * min(i, mid) / mid + last * max(i - mid, 0) / (depth - mid)
                  for i in range(depth + 1)]
        return dict(_prefix_report(depth, first + last), layer_committed_seconds=stamps, reason=reason)

    selected, evidence = choose_execution(
        _binary_graph(bits), ("reference", "challenger", "a", "b"), "balanced", 110., launch,
        dense_domains={"reference": 1 << bits},
    )
    screen = evidence["screening"]
    assert "challenger" in screen["compared_seconds"]
    scores = screen["bayesian_challengers"]["scores"]
    if late_ratio < 1:
        # A late reversal wins the heavy window but does not pay for
        # restart in the robust replay model. Still buy the comparison.
        assert screen["production_replay"]["prefix_leader"] == "challenger"
        assert screen["selected"] == screen["production_replay"]["selected"] == "reference"
        assert scores["challenger"]["late_reversal"] and not scores["challenger"]["defer"]
    elif stop == "TIME_LIMIT":
        assert screen["selected"] == "reference" and "challenger" not in scores
    else:
        forecast = scores["challenger"]
        assert min(forecast["win_probability"]) > 0
        assert forecast["late_reversal"] == (late_ratio < 1)
        assert not forecast["defer"]
    assert {"reference", "challenger"} <= set(final)
    assert selected == "challenger"


def test_screening_ranks_finalists_using_aligned_commit_times():
    candidates = ("generic", "slow", "other", "runner_up", "winner")
    rates = dict(zip(candidates, (4.0, 5.0, 6.0, 2.0, 1.0)))

    seen = set()

    def launch(candidate, target, depth, phase_end):
        if candidate in seen:
            return _prefix_report(depth, 1.0 if candidate == "runner_up" else 4.0)
        seen.add(candidate)
        committed = depth if candidate == "generic" else depth - 1
        report = _prefix_report(committed, 100.0)
        report["reason"] = "TIME_LIMIT"
        report["layer_committed_seconds"] = [rates[candidate] * d for d in range(committed + 1)]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), candidates, "balanced", monotonic() + 110, launch,
    )
    assert evidence["screening"]["selected"] == "winner"
    matched = evidence["screening"]["matched_depth"]
    assert matched == evidence["screening"]["pilot_depth"] - 1
    anchor = next(a for a in evidence["screening"]["attempts"] if a["candidate"] == "generic")
    assert anchor["matched_commit_blocks"] == [4 * (matched // 2), 4 * (matched - matched // 2)]
    assert evidence["final_round"]["candidates"][:3] == ["generic", "winner", "runner_up"]
    assert selected == "runner_up"


@pytest.mark.parametrize("deeper,expected", [(False, "middle"), (True, "outer")])
def test_timed_out_finalists_cannot_replace_a_deeper_matched_screen(monkeypatch, deeper, expected):
    from multigpubfs import execution_selection

    candidates = ("baseline", "middle", "outer", "other")
    default_rates = {"baseline": 0.08, "middle": 0.10, "outer": 0.10, "other": 0.14}
    # Construct a reversal on either side of the actual observation.
    # Neither the change in rate nor a final deadline defines the
    # selector's cold-start depth.
    target = execution_selection._PILOT_DEPTH
    screening = None
    clock = [0.0]
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _target, depth, cutoff):
        nonlocal screening
        clock[0] += 4.0
        assert clock[0] < cutoff
        if screening is None:
            assert depth < target
            screening = depth
        early = screening // 2
        late = (screening + target) // 2
        committed = depth if depth < target else (late if deeper else early)
        stamps = [0.0]
        for source in range(committed):
            winner = "middle" if early <= source < screening else "outer"
            rate = 0.02 if candidate == winner else default_rates[candidate]
            stamps.append(stamps[-1] + rate)
        report = _prefix_report(committed, stamps[-1])
        report["layer_committed_seconds"] = stamps
        if depth == target:
            report["reason"] = "TIME_LIMIT"
        return report

    selected, evidence = choose_execution(
        _binary_graph(None), candidates, "balanced", 60.0, launch, pilot_depth=target,
    )
    screen, final = evidence["screening"], evidence["final_round"]
    final_commit = (screening + target) // 2 if deeper else screening // 2
    assert screen["matched_depth"] == screening
    assert (final_commit > screening if deeper else final_commit < screening)
    assert (screen["status"], screen["selected"]) == ("MEASURED", "middle")
    assert (final["status"], final["selected"], final["matched_depth"]) == ("MEASURED", "outer", final_commit)
    assert selected == expected
    assert evidence["matched_layer_sizes"] == _layers(max(screen["matched_depth"], final_commit))


def test_transposition_paths_certify_layers_beyond_oracle_capacity():
    from multigpubfs.execution_selection import _cpu_prefix

    paths = ((4, 0, 5, 2), (3, 1, 6))
    start = [21, -10, 13, 7, 1, 5, 0]
    moves = []
    for path in paths:
        for left, right in zip(path, path[1:]):
            move = list(range(len(start)))
            move[left], move[right] = right, left
            moves.append(move)
    # Duplicates and identity leave distances unchanged.
    graph = GraphDefinition.permutation([*moves, moves[0], list(range(len(start)))], start)
    expected = tuple(map(len, graph.exact_layers(144)))
    assert sum(expected) == 144
    assert graph.exact_layer_sizes(1) == expected
    receipt = _cpu_prefix(graph, monotonic() + 2)
    assert tuple(receipt["layer_sizes"]) == expected
    assert receipt["method"] == "CERTIFIED_TRANSPOSITION_PATHS"
    assert receipt["checked_edges"] == 0


@pytest.mark.parametrize("start,other", [
    ([9, 9, 1, 1, 7, 7, 7], [4, 4, -5]),
    ([9, 1, 9, 1, 7, 7, 7], [4, 4, -5]),
    ([9, 1, 9, 1, 7, 7, 7], [4, -5, 4]),
])
def test_multiset_path_layer_certificate_and_enumeration_handle_interleaving(start, other):
    from multigpubfs.workload_geometry import TranspositionPathLayers, transposition_geometry

    split = len(start)
    start = start + other
    moves = []
    for left in (*range(split - 1), *range(split, len(start) - 1)):
        move = list(range(len(start)))
        move[left], move[left + 1] = left + 1, left
        moves.append(move)
    graph = GraphDefinition.permutation([*moves, moves[0], list(range(len(start)))], start)
    geometry = transposition_geometry(graph, include_layers=True)
    layers = graph.exact_layers(630)
    expected = tuple(map(len, layers))
    assert sum(expected) == geometry["rank_domain"] == 630
    assert graph.exact_layer_sizes(1) == geometry["layer_sizes"] == expected
    assert geometry["diameter_upper_bound"] == len(expected) - 1
    assert geometry["maximum_frontier"] == max(expected)
    plan = TranspositionPathLayers.compile(graph)
    assert plan.layer_sizes() == expected
    for depth, layer in enumerate(layers):
        actual = list(plan.iter_layer_states(depth))
        assert len(actual) == len(layer)
        assert set(actual) == set(map(tuple, layer))


def test_adjacent_path_histogram_factors_local_interleaving_at_large_domain():
    from itertools import combinations
    from math import factorial

    from multigpubfs.workload_geometry import (
        TranspositionPathLayers, transposition_path_components, transposition_path_distance,
    )

    singleton_count = 12
    start = [99, -1, 99, *range(singleton_count), -9, 60, -9]
    generators = []
    for left in range(len(start) - 1):
        move = list(range(len(start)))
        move[left], move[left + 1] = left + 1, left
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)

    # Independently count arrangements of two three-token region IDs.
    # Inserting each new distinct ID contributes any inversion count up
    # to the length of the previous word. The two ABA regions each have
    # one internal arrangement at distance zero and two at distance one.
    expected = [0] * 10
    for positions in combinations(range(6), 3):
        expected[sum(position - index for index, position in enumerate(positions))] += 1
    factors = [[1] * (6 + inserted + 1) for inserted in range(singleton_count)] + [[1, 2], [1, 2]]
    for factor in factors:
        next_sizes = [0] * (len(expected) + len(factor) - 1)
        for i, count in enumerate(expected):
            for j, ways in enumerate(factor):
                next_sizes[i + j] += count * ways
        expected = next_sizes

    plan = TranspositionPathLayers.compile(graph)
    assert plan.domain == sum(expected) == factorial(len(start)) // 4
    assert plan.layer_sizes() == graph.exact_layer_sizes(1) == tuple(expected)
    paths = transposition_path_components(graph)
    check = lambda: None
    assert list(plan.iter_layer_states(0)) == [tuple(start)]
    for depth in (len(expected) - 2, len(expected) - 1):
        actual = list(plan.iter_layer_states(depth))
        assert len(actual) == len(set(actual)) == expected[depth]
        assert all(transposition_path_distance(paths, start, state, check) == depth for state in actual)


def test_interleaved_path_work_budget_declines_before_allocating_histograms(monkeypatch):
    from collections import Counter
    from math import factorial, prod

    from multigpubfs import structural_storage, workload_geometry

    def unexpected(*args, **kwargs):
        pytest.fail("unbounded interleaved path DP allocation")

    monkeypatch.setattr(workload_geometry, "_interleaved_suffix_histograms", unexpected)
    start = [*range(15), 0]
    # Every count vector has a suffix histogram. Leave space for the
    # index alone, but none of the lists to which those entries point.
    slots = prod(count + 1 for count in Counter(start).values())
    available = slots * structural_storage.ProofStorage.pointer
    monkeypatch.setattr(structural_storage, "inventory", lambda: {"available_bytes": available})
    generators = []
    for left in range(len(start) - 1):
        move = list(range(len(start)))
        move[left:left + 2] = [left + 1, left]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)

    geometry = workload_geometry.transposition_geometry(graph, include_layers=True)
    assert geometry["rank_domain"] == factorial(16) // 2
    assert geometry["minimum_peak_frontier"] > 0 and geometry["maximum_frontier"] is None
    assert "layer_sizes" not in geometry
    assert workload_geometry.TranspositionPathLayers.compile(graph) is None
    with pytest.raises(ValueError, match="ORACLE_CAPACITY"):
        graph.exact_layer_sizes(1)


def test_independent_permutation_layers_reject_coupling_and_enforce_cumulative_state_budget(monkeypatch):
    from multigpubfs import workload_geometry

    start = [0, 1, 2, 3, 4, 5, 7, 7]
    first = [1, 2, 0, 3, 4, 5, 7, 6]
    second = [0, 1, 2, 4, 5, 3, 6, 7]
    coupled = [1, 2, 0, 4, 5, 3, 7, 6]
    compile_layers = workload_geometry.IndependentPermutationLayers.compile

    # The fixed last block is harmless, but a single simultaneous move in
    # the two changing blocks would be a shortest-distance shortcut.
    graph = GraphDefinition.permutation([first, second], start)
    plan = compile_layers(graph)
    assert plan.layer_sizes() == (1, 2, 3, 2, 1) and plan.domain == 9
    assert compile_layers(GraphDefinition.permutation([first, second, coupled], start)) is None

    # Each block has three states. Individually both fit, jointly they don't.
    monkeypatch.setattr(workload_geometry, "_INDEPENDENT_LOCAL_STATES", 5)
    assert compile_layers(graph) is None


def test_complete_transpositions_count_and_stream_a_single_certified_component():
    from itertools import combinations, islice
    from math import factorial
    from multigpubfs.workload_geometry import IndependentPermutationLayers

    def graph_for(width):
        start = list(range(-width, 0))
        swaps = []
        for left, right in combinations(range(width), 2):
            move = list(range(width))
            move[left], move[right] = right, left
            swaps.append(move)
        return start, swaps, GraphDefinition.permutation(swaps + [swaps[-1]], start)

    start, swaps, graph = graph_for(5)
    plan = IndependentPermutationLayers.compile(graph)
    for depth, layer in enumerate(graph.exact_layers(factorial(5))):
        streamed = list(plan.iter_layer_states(depth))
        assert len(streamed) == len(layer)
        assert set(streamed) == set(map(tuple, layer))
    assert graph.exact_layer_sizes(1) == (1, 10, 35, 50, 24)
    wrong_action = [1, 2, 0, 3, 4]
    for wrong in (GraphDefinition.permutation(swaps[:-1], start),
                  GraphDefinition.permutation([*swaps[:-1], wrong_action], start),
                  GraphDefinition.permutation(swaps, [-5, -5, -3, -2, -1])):
        assert IndependentPermutationLayers.compile(wrong) is None

    start, _, graph = graph_for(11)
    sizes = graph.exact_layer_sizes(1)
    assert sum(sizes) == factorial(11)
    assert sizes[0] == 1 and sizes[1] == 55 and sizes[-1] == factorial(10)
    plan = IndependentPermutationLayers.compile(graph)
    samples = list(islice(plan.iter_layer_states(10), 4))
    assert len(set(samples)) == 4
    check = lambda: None
    for state in samples:
        distance, _, _, witness = plan.nearest([(0, state)], check)
        actual = start
        for step, label in enumerate(witness, 1):
            actual = graph.successor(actual, label)
        assert distance == step == 10 and tuple(actual) == state


def test_certified_exhaustion_respects_screen_depth_then_compares_full_runs():
    start = list(range(10))
    moves = []
    for left in range(len(start) - 1):
        move = start.copy()
        move[left], move[left + 1] = left + 1, left
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    expected = graph.exact_layer_sizes(1)
    assert len(expected) == 46
    candidates = ("generic", "dense", "orbit", "compact")

    def launch(candidate, target, depth, phase_end):
        exhausted = depth == len(expected)
        return {
            "status": "COMPLETE" if exhausted else "INCOMPLETE",
            "reason": "FRONTIER_EXHAUSTED" if exhausted else "PROFILE_LAYER_LIMIT",
            "layer_sizes": expected[:depth + 1],
            "bfs_seconds": 1.0 if candidate == "dense" else 2.0,
        }

    selected, evidence = choose_execution(graph, candidates, "balanced", monotonic() + 110, launch)
    assert selected == "dense"
    first = evidence["screening"]["pilot_depth"]
    assert first < len(expected)
    assert sum(expected[:first - 1]) < sum(expected) / 2 <= sum(expected[:first])
    assert evidence["screening"]["scope"] == "MATCHED_PREFIX"
    assert evidence["final_round"]["pilot_depth"] == 46
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["matched_layer_sizes"] == list(expected)


def test_final_prefix_does_not_replace_a_measured_full_traversal():
    launched = set()

    def launch(candidate, target, depth, phase_end):
        if candidate not in launched:
            launched.add(candidate)
            return dict(_prefix_report(30, 1.0 if candidate == "dense" else 1.4),
                        status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        interval = 2.0 if candidate == "dense" else 1.0
        return dict(_prefix_report(16, 1.0), reason="TIME_LIMIT",
                    layer_committed_seconds=[i * interval for i in range(17)])

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "dense", "orbit", "compact"),
        "balanced", monotonic() + 15, launch,
    )
    assert selected == "dense"
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["final_round"]["scope"] == "MATCHED_PREFIX"
    assert evidence["final_round"]["selected"] == "generic"


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
@pytest.mark.parametrize("capacity_stop,contender_depth,stamps", [
    (True, 44, True), (True, 44, False), (True, 38, True), (False, 44, True),
])
def test_final_capacity_refusal_requires_deeper_exact_recovery(preset, capacity_stop, contender_depth, stamps):
    # Below depth 63, wraparound is unreachable and each layer doubles.
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 0), ([2, 1, 0, 1], 0)], [0, 1])
    candidates = ("reference", "packed", "dense", "other")
    geometry = dict(world=1, shards=8, batch=512, queue_capacity=4096, capacity=32768, state_bytes=16)

    def launch(candidate, target, depth, phase_end):
        if depth < 50:
            seconds, peak = (1.0, 400) if candidate == "packed" else (2.0, 1000)
            return _prefix_report(depth, seconds, [peak << 20])
        if candidate == "packed" and capacity_stop:
            return dict(_prefix_report(40, 1.0), reason="RESOURCE_10", segment_memory_by_rank=[
                {"resource_detail": {"reason": "segment_budget", "completed_depth": 40}},
            ])
        if candidate == "reference":
            return dict(_prefix_report(contender_depth, 2.0), reason="TIME_LIMIT",
                        rank_plans=[geometry], segment_memory_by_rank=[{"admitted_batch": 384}],
                        layer_committed_seconds=list(range(contender_depth + 1)) if stamps else None)
        raise ProfileBudgetExpired("pilot deadline")

    chosen, report = choose_execution(
        graph, candidates, preset, monotonic() + 15, launch, pilot_depth=50,
    )
    assert report["screening"]["selected"] == "packed"
    if not capacity_stop or contender_depth <= 40:
        assert chosen == "packed"
        assert "capacity_recovery" not in report
        return
    assert chosen == "reference"
    assert report["status"] == "CAPACITY_FALLBACK_UNVERIFIED"
    assert report["speed_status"] == "UNVERIFIED"
    assert report["selected_rank_geometry"] == [geometry]
    assert report["selected_admitted_batches"] == [384]
    assert report["capacity_recovery"] == {
        "failed_candidate": "packed", "reason": "SEGMENT_MEMORY_BUDGET", "failed_depth": 40,
        "candidate": "reference", "layer_sizes": _layers(44), "complete": False,
    }
    wrong = _prefix_report(44, 1.0)
    wrong["layer_sizes"][-1] -= 1
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(report, wrong)


def test_production_checks_certified_layers_beyond_the_timing_window():
    selection = {
        "status": "MEASURED", "scope": "MATCHED_PREFIX", "matched_layer_sizes": [1, 2],
        "cpu_prefix": {"stop": "EXHAUSTED", "layer_sizes": [1, 2, 2, 1]},
    }
    assert confirms_execution(selection, {"status": "INCOMPLETE", "layer_sizes": [1, 2, 2]})
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(selection, {"status": "INCOMPLETE", "layer_sizes": [1, 2, 3]})
    fallback = dict(selection, status="INCONCLUSIVE")
    assert not confirms_execution(fallback, {"status": "COMPLETE", "layer_sizes": [1, 2, 2, 1]})
    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        confirms_execution(fallback, {"status": "COMPLETE", "layer_sizes": [1, 2, 2]})

@pytest.mark.parametrize("preset,failed", [("balanced", "baseline"), ("maxmemory", "challenger")])
def test_failed_archive_layer_stops_selection_even_with_another_complete_plan(preset, failed):
    from multigpubfs.production_selection import NativeSelectionError

    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        if candidate == failed:
            return dict(_prefix_report(depth - 1, 1.0), reason="STATE_ARCHIVE_LAYER")
        return dict(_prefix_report(depth, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    plans = ("baseline", "challenger", "other")
    with pytest.raises(NativeSelectionError, match="STATE_ARCHIVE_LAYER failed_depth=23") as failure:
        choose_execution(_binary_graph(24), plans, preset, monotonic() + 2, launch,
                         pilot_depth=24, save_all_states=True)
    assert calls == list(plans[:plans.index(failed) + 1])
    evidence = failure.value.selection
    assert evidence["status"] == "PILOT_FAILED" and evidence["selected"] == failed
    attempt = evidence["attempts"][-1]
    assert attempt["archive_stop"] == "STATE_ARCHIVE_WRITE_FAILED" and attempt["archive_failed_depth"] == 23
    assert "capacity_stop" not in attempt


@pytest.mark.parametrize("stop,timed_out", [
    ("PILOT_DEADLINE", "profile"),
    ("PILOT_DEADLINE", "subprocess"),
    ("PILOT_DEADLINE", "native"),
    ("HASH_SERIES_LIMIT", None),
    ("STATE_ARCHIVE_DISK_BUDGET", None),
])
def test_completed_alternatives_remain_comparable_when_baseline_stops(stop, timed_out):
    def launch(candidate, target, depth, phase_end):
        if candidate == "baseline":
            if stop == "STATE_ARCHIVE_DISK_BUDGET" or timed_out == "native":
                reason = "TIME_LIMIT" if timed_out == "native" else stop
                return dict(_prefix_report(depth - 1, 1.0), reason=reason)
            if stop == "HASH_SERIES_LIMIT":
                return dict(_prefix_report(depth - 1, 1.0), reason="RESOURCE_10",
                            segment_memory_by_rank=[
                                {"resource_detail": {"reason": "hash_lookup_series_limit",
                                                     "completed_depth": depth - 1}},
                            ])
            if timed_out == "subprocess":
                from subprocess import TimeoutExpired

                raise TimeoutExpired("native pilot", 1)
            raise ProfileBudgetExpired("pilot deadline")
        report = _prefix_report(depth, 2.0 if candidate == "compressed" else 20.0)
        return dict(report, status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", "dense", "compressed"), "balanced",
        monotonic() + 2, launch, pilot_depth=24,
    )
    assert selected == "compressed"
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["compared_candidates"] == ["dense", "compressed"]
    assert evidence["unmeasured_baseline"] == {"candidate": "baseline", "reason": stop}
    if stop.startswith("STATE_ARCHIVE_"):
        failed = next(row for row in evidence["attempts"] if row["candidate"] == "baseline")
        assert failed["archive_stop"] == stop and "capacity_stop" not in failed

def test_screening_keeps_a_completed_late_candidate_without_comparable_baseline():
    candidates = ("baseline", "capacity", "dense", "xor")

    def launch(candidate, target, depth, phase_end):
        if candidate != "xor":
            raise ProfileBudgetExpired("pilot deadline")
        if depth <= 20:
            return _prefix_report(depth, 1.0)
        return dict(_prefix_report(20, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, evidence = choose_execution(
        _binary_graph(), candidates, "maxmemory", monotonic() + 12, launch, fallback="capacity",
    )
    assert selected == "xor"
    assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
    assert evidence["final_round"]["candidates"][:3] == ["baseline", "xor", "capacity"]


def test_capacity_refusal_preserves_completed_screening_arm_over_prefix():
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        if candidate == "baseline":
            raise NativeGraphAdmissionError("does not fit", "GENERIC_DISTRIBUTED_NO_CAPACITY")
        if depth < 48:
            if candidate == "packed":
                return dict(_prefix_report(20, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
            raise ProfileBudgetExpired("pilot deadline")
        return _prefix_report(depth, 1.0, [600 << 20])

    selected, evidence = choose_execution(
        _binary_graph(), ("baseline", "packed", "dense", "other"), "maxmemory",
        monotonic() + 30, launch, pilot_depth=48,
    )
    assert calls.count("baseline") == 1
    assert selected == "packed"
    assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"


@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.parametrize("baseline_times_out", [True, False])
def test_maxmemory_remeasures_peaks_at_the_shared_committed_checkpoint(completed, baseline_times_out):
    candidates = ("baseline", "capacity", "dense", "xor")

    def launch(candidate, target, depth, phase_end):
        if depth != 16:
            if not baseline_times_out:
                if candidate == "xor":
                    # The value covers work after the last commit and cannot
                    # compete with the peaks from the shorter, capped replay.
                    return dict(_prefix_report(16, 0.5, [50 << 20]), reason="TIME_LIMIT")
                if candidate == "baseline":
                    if completed:
                        return dict(_prefix_report(25, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
                    return _prefix_report(depth, 1.0)
                raise ProfileBudgetExpired("other arm")
            if candidate == "xor":
                if completed:
                    return dict(_prefix_report(25, 1.0), status="COMPLETE", reason="FRONTIER_EXHAUSTED")
                return _prefix_report(depth, 1.0)
            return dict(_prefix_report(16, 2.0), reason="TIME_LIMIT")
        assert depth == 16
        faster = candidate != "xor"
        report = _prefix_report(depth, 1.0 if faster else 2.0, [(1000 if faster else 400) << 20])
        return dict(report, physical_devices_by_rank=["GPU-a"], physical_peak_scope="device_wide",
                    physical_baseline_bytes_by_rank=[100 << 20])

    selected, evidence = choose_execution(_binary_graph(), candidates, "maxmemory", monotonic() + 12, launch)
    assert selected == "xor"
    assert evidence["status"] == "MEASURED"
    assert evidence["matched_depth"] == evidence["screening"]["memory_retry_checkpoint"] == 16
    assert evidence["scope"] == "MATCHED_PREFIX"


@pytest.mark.parametrize("timeout", [False, True])
def test_maxmemory_does_not_repeat_fully_capacity_stopped_screen(timeout):
    candidates = ("baseline", "fast", "other", "low_peak")
    launches = []

    def launch(candidate, target, depth, phase_end):
        launches.append(candidate)
        if timeout and candidate == "fast":
            raise ProfileBudgetExpired("no committed capacity evidence")
        return dict(_prefix_report(16, 1.0), reason="RESOURCE_10",
                    segment_memory_by_rank=[{"resource_detail": {
                        "reason": "hash_lookup_series_limit", "completed_depth": 16}}])

    _, evidence = choose_execution(_binary_graph(), candidates, "maxmemory", monotonic() + 30, launch)
    if timeout:
        assert len(launches) > len(candidates)
        assert evidence.get("final_round_skipped") != "ALL_PILOTS_CAPACITY_STOPPED"
    else:
        assert sorted(launches) == sorted(candidates)
        assert evidence["final_round_skipped"] == "ALL_PILOTS_CAPACITY_STOPPED"
        assert evidence["speed_status"] == "UNVERIFIED"
        assert all(row["capacity_stop_depth"] == 16 for row in evidence["attempts"])


def test_maxmemory_keeps_low_peak_candidate_for_heavier_final_round():
    candidates = ("baseline", "fast", "other", "low_peak")

    observed = set()

    def launch(candidate, target, depth, phase_end):
        seconds = {"baseline": 2.0, "fast": 1.0, "other": 1.5,
                   "low_peak": 12.0 if candidate not in observed else 2.0}
        observed.add(candidate)
        peak = (400 if candidate == "low_peak" else 1000) << 20
        return _prefix_report(depth, seconds[candidate], [peak])

    selected, evidence = choose_execution(
        _binary_graph(), candidates, "maxmemory", monotonic() + 110, launch,
    )

    assert evidence["screening"]["selected"] == "low_peak"
    assert "low_peak" in evidence["final_round"]["compared_candidates"]
    assert selected == "low_peak"

@pytest.mark.parametrize("preset,archive", [
    ("balanced", False), ("maxmemory", False), ("balanced", True),
])
def test_single_finished_screen_keeps_trial_and_gives_others_the_final_budget(preset, archive):
    calls = []

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        if depth < 48 and candidate != "baseline":
            raise ProfileBudgetExpired("pilot deadline")
        peak = [128 if candidate == "baseline" else 256] if preset == "maxmemory" else None
        report = dict(_prefix_report(20, 1.0 if candidate == "baseline" else 2.0, peak),
                    status="COMPLETE", reason="FRONTIER_EXHAUSTED", external_trial=len(calls) - 1)
        if archive:
            report["state_archive"] = {"layer_sizes": list(report["layer_sizes"])}
        return _bind_physical_work(report) if peak else report

    winner, evidence = choose_execution(
        _binary_graph(20), ("baseline", "second", "third", "fourth"),
        preset, monotonic() + 30, launch, pilot_depth=48, save_all_states=archive)
    assert winner == "baseline" and calls.count(winner) == 1
    assert evidence["selected_external_trial"] == calls.index(winner)
    assert evidence["scope"] == "FULL_BFS" and len(evidence["compared_seconds"]) > 1
    assert [r["candidate"] for r in evidence["final_round"]["attempts"]
            if r.get("reused_full_pilot")] == [winner]


def test_balanced_finished_cohort_leaves_room_for_late_winner():
    calls = []
    seconds = {"baseline": 4.0, "winner": 1.0, "third": 2.0, "late": 0.5}

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        if candidate == "late" and depth < 48:
            raise ProfileBudgetExpired("pilot deadline")
        return dict(_prefix_report(20, seconds[candidate]), status="COMPLETE",
                    reason="FRONTIER_EXHAUSTED", external_trial=len(calls) - 1)

    winner, evidence = choose_execution(
        _binary_graph(20), tuple(seconds), "balanced", monotonic() + 30, launch, pilot_depth=48)
    assert calls == [*seconds, "late"]
    assert winner == "late" and evidence["selected_external_trial"] == 4
    assert evidence["scope"] == "FULL_BFS"
    assert {row["candidate"] for row in evidence["final_round"]["attempts"]
            if row.get("reused_full_pilot")} == {"baseline", "winner", "third"}


@pytest.mark.parametrize("changed_context", [None, "geometry", "communicator"])
def test_balanced_full_bfs_finalists_use_both_samples(changed_context):
    candidates = ("baseline", "late_fast", "steady", "other")
    samples = {"baseline": (4.0, 4.0), "steady": (1.0, 1.0),
               "late_fast": (1.4, 0.9), "other": (5.0, 5.0)}
    trials = []

    def launch(candidate, target, depth, phase_end):
        final_round = any(key == candidate for key, _ in trials)
        seconds = samples[candidate][final_round]
        batch = 96 if final_round and changed_context == "geometry" and candidate == "late_fast" else 64
        geometry = dict(world=2, shards=4, batch=batch, queue_capacity=128, capacity=1024, state_bytes=4)
        trials.append((candidate, final_round))
        report = dict(_prefix_report(20, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                      rank_plans=[geometry, geometry.copy()], external_trial=len(trials) - 1)
        if changed_context == "communicator" and candidate in ("late_fast", "steady"):
            warmed = final_round or candidate == "steady"
            report.update(pilot_launch_mode="resident", pilot_communicator_reused_by_rank=[warmed, warmed])
        return report

    selected, evidence = choose_execution(
        _binary_graph(), candidates, "balanced", monotonic() + 30, launch,
    )
    assert evidence["final_round"]["selected"] == "late_fast"
    assert trials[evidence["selected_external_trial"]] == (selected, True)
    if changed_context:
        assert selected == evidence["selected"] == "late_fast"
        assert evidence["compared_seconds"]["late_fast"] == pytest.approx(0.9)
        assert evidence["timing_basis"] == "native_seconds"
        assert evidence["selected_rank_geometry"][0]["batch"] == (96 if changed_context == "geometry" else 64)
    else:
        assert selected == evidence["selected"] == "steady"
        assert evidence["compared_seconds"]["late_fast"] == pytest.approx(1.15)
        assert evidence["timing_basis"] == "two_round_mean_native_seconds"


def test_full_portfolio_skips_unprofitable_precision_pair(monkeypatch):
    from multigpubfs import execution_selection as selection

    clock, trials = [0.0], []
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])
    pool = ("current", "early", "later", *(f"extra-{i}" for i in range(19)))

    def launch(candidate, target, depth, phase_end):
        assert candidate not in trials
        trials.append(candidate)
        clock[0] += 1.0
        duration = {"early": 0.368, "later": 0.369}.get(candidate, 0.6)
        commit = {"early": 0.338, "later": 0.336}.get(candidate, 0.55)
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=_layers(14),
                    bfs_seconds=duration, layer_committed_seconds=[commit*i/14 for i in range(15)],
                    external_trial=len(trials) - 1,
                    pilot_communicator_reused_by_rank=[False] * 2)

    selected, result = choose_execution(_binary_graph(14), pool, "balanced", 110.0, launch)
    assert len(trials) <= selection.execution_trial_bound(pool, "balanced", pool)
    assert {"early", "later"} <= set(trials)
    assert selected == "early"
    assert result["selected_external_trial"] == trials.index(selected)
    assert result["compared_seconds"]["early"] == pytest.approx(0.368)
    assert result["compared_seconds"]["later"] == pytest.approx(0.369)


@pytest.mark.parametrize("extra", ["slow", "ranked_dense_adaptive"])
def test_balanced_does_not_replay_full_portfolio_with_clear_leader(extra, monkeypatch):
    from multigpubfs import execution_selection as es
    clock = [0.]
    monkeypatch.setattr(es, "monotonic", lambda: clock[0])
    calls = []
    seconds = {"baseline": 5.0, "fast": 1.0, "other": 1.8, extra: 3.0}

    def launch(candidate, target, depth, phase_end):
        calls.append(candidate)
        clock[0] += seconds[candidate]
        return dict(_prefix_report(20, seconds[candidate]),
                    status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, evidence = choose_execution(
        _binary_graph(), seconds, "balanced", 30., launch,
    )

    assert calls[:2] == ["baseline", "fast"]
    assert len(calls) == len(set(calls))
    assert (extra in calls) == (extra == "slow")
    assert selected == "fast"
    assert evidence["scope"] == "FULL_BFS"
    assert all(call in evidence["candidates"] for call in calls)


def test_balanced_skips_close_reprobe_only_for_owned_complete_result(tmp_path):
    from contextlib import ExitStack
    from hashlib import sha256
    from multigpubfs.production_selection import LocalPilotResult

    graph = _binary_graph()
    times = {"current": 1.1, "fast": 1., "other": 1.2, "fourth": 1.3}
    calls = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")

        def launch(key, target, depth, end):
            calls.append(key)
            target.mkdir()
            (target / "states.json").write_bytes(b"[]")
            report = dict(_prefix_report(32, times[key]), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                          graph_digest=graph.digest(), states_sha256=sha256(b"[]").hexdigest())
            pilot.capture(key, target, report, layout_graph=graph)
            return report

        key, evidence = choose_execution(graph, times, "balanced", monotonic() + 110, launch,
                                         retained_counts=pilot.can_publish_counts)
        assert key == "fast" and calls == ["current", "fast"]
        assert evidence["screening_deferred_candidates"] == ["other", "fourth"]
        assert evidence["final_round_skipped"] == "RETAINED_EXACT_COUNTS"
        assert pilot.publish(evidence)["bfs_seconds"] == times[key]


def test_balanced_skips_full_reprobe_when_worker_launch_dominates(monkeypatch):
    from multigpubfs import execution_selection

    now = monotonic()
    calls = []
    times = {"baseline": 0.40, "dense": 0.05, "product": 0.06, "other": 0.17}
    monkeypatch.setattr(execution_selection, "monotonic", lambda: now)

    def launch(candidate, target, depth, phase_end):
        nonlocal now
        calls.append(candidate)
        # Setup covers the winner, but costs less than a second runner-up BFS.
        now += times[candidate] + 0.055
        return dict(_prefix_report(32, times[candidate]),
                    status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, evidence = choose_execution(
        _binary_graph(), times, "balanced", now + 60, launch,
    )
    assert calls == list(times)
    assert selected == "dense"
    assert evidence["scope"] == "FULL_BFS"
    # All observations are unique. The priced second cohort only reuses
    # completed reports and budgets the remaining new alternatives.
    screen = evidence["screening"]
    assert screen["finalist_budget"]["max_seconds_per_new_trial"] == pytest.approx(times["dense"] + .055)
    assert {r["candidate"] for r in evidence["final_round"]["attempts"] if r.get("reused_full_pilot")} == {
        "baseline", "dense"}
    assert "finalist_confirmation" not in evidence


@pytest.mark.parametrize("push", ["ranked_dense_xor_push", "ranked_dense_product"])
def test_xor_pull_finalist_keeps_geometry_control_in_final_round(push):
    pull = "ranked_dense_xor_pull"
    seconds = {"baseline": 10.0, pull: 1.4, "other": 1.0, push: 3.0}

    def launch(candidate, target, depth, phase_end):
        report = _prefix_report(32, seconds[candidate])
        report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if candidate == pull:
            report["segment_memory_by_rank"] = [{"dense_pull_layers": 2}] * 2
        return report

    selected, evidence = choose_execution(
        _binary_graph(), tuple(seconds), "balanced", monotonic() + 30, launch,
    )
    assert selected == "other"
    assert evidence["final_round"]["compared_candidates"] == ["baseline", "other", pull, push]


def _mixed_pull_ranks(domain, *, installed=False, swapped=False, batch=512, moves=2):
    ranks = []
    for owner in range(2):
        logical = 1 - owner if swapped else owner
        packet = dict(protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                      wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                      tx_exchange_slots=3, rx_exchange_slots=3, producer_slots=2, producer_rows=512,
                      tx_pack_stream_separate=True, rx_unpack_stream_separate=True,
                      adjacent_rank_action=False, product_rank_action=True, mixed_rank_action=True,
                      rank_prefilter_policy="off", rank_prefilter_enabled=False,
                      destination_rank_logical_owner=logical)
        rank = dict(exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                    bitmap_domain=domain, bitmap_owner_page=0, bitmap_logical_owner=logical,
                    bitmap_owner_rows=domain // 2, product_route_generators=moves,
                    admitted_batch=batch, frontier_tile_index={"prefix_layout": "flat"}, packet_transport=packet)
        if installed:
            rank["dense_mixed_tail_policy"] = {"exchange": "sparse_peers",
                                               "workspace_bytes_per_rank": 8 * ((domain // 2 + 63) // 64)}
        ranks.append(rank)
    return ranks


def test_phase_interval_matches_only_the_installed_owner_pair(monkeypatch):
    from dataclasses import replace
    from multigpubfs.memory_admission import (
        DENSE_CYCLIC_PHASE_ARM as control, DENSE_PHASE_INTERVAL_ARM as interval, DENSE_COORDINATE_RECIPES,
    )

    domain = 1 << 24
    plans = {key: replace(DENSE_COORDINATE_RECIPES[key], generation="direct", logical_owners=order).evidence()
             for key, order in ((control, (0, 1)), (interval, (1, 0)))}

    def launch(key, _target, depth, _deadline):
        changed = key == interval
        ranks = _mixed_pull_ranks(domain, swapped=changed)
        for r in ranks:
            r.update(bitmap_coordinate_codec="cyclic-phase-product-v1", bitmap_storage_bits_per_state=3,
                     bitmap_storage_bytes=24 * (domain // 128),
                     bitmap_owner_layout="mixed-rank-interval" if changed else "cyclic")
        sec = 1.0 if changed else 1.5
        return dict(_prefix_report(depth, sec), world=2, segment_memory_by_rank=ranks,
                    rank_plans=[dict(world=2, shards=1, batch=512, queue_capacity=16384,
                                     capacity=domain, state_bytes=1)] * 2,
                    layer_committed_seconds=[sec * i / depth for i in range(depth + 1)])

    winner, evidence = choose_execution(
        _binary_graph(), (control, interval), "balanced", monotonic() + 3, launch,
        dense_domains={key: domain for key in plans}, dense_recipes=plans, pilot_depth=18,
    )
    assert winner == interval
    assert evidence["coordinate_layout_comparisons"][interval]["control"] == control
    report = launch(interval, None, 18, None)
    assert confirms_execution(evidence, report)
    report["segment_memory_by_rank"][1]["bitmap_owner_layout"] = "cyclic"
    assert not confirms_execution(evidence, report)

    from multigpubfs import execution_selection as es
    clock = [0.]
    calls = []
    monkeypatch.setattr(es, "monotonic", lambda: clock[0])
    plans[interval]["coordinate_proposal"] = {"model_target": "MIXED_RANK_OWNER_CUT"}

    def complete(key, out, depth, end):
        assert key in plans
        calls.append(key)
        result = launch(key, out, 24, end)
        clock[0] += 1.25 + result["bfs_seconds"]
        return dict(result, status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    selected, bounded = choose_execution(
        _binary_graph(24), ("balanced_default", control, interval, "other"), "balanced", 110, complete,
        dense_domains={key: domain for key in plans}, dense_recipes=plans,
        adaptive_layout_screen=True, capture_counts=lambda *_: False,
    )
    assert calls == [control, interval] and selected == interval
    assert bounded["completed_layout_screen"]["reference_scope"] == "DEFERRED"
    assert bounded["unmeasured_baseline"]["reason"] == "DEFERRED_BY_LAYOUT_COST"
    assert bounded["screening_deferred_candidates"] == ["balanced_default", "other"]
    assert es._first_layout_pair(tuple(plans), plans, {k:domain for k in plans}, domain // 2) is None
    paths = {control: ("worker", (0, 1)), interval: ("worker", (1, 0))}
    assert es._first_layout_pair(tuple(plans), plans, dict.fromkeys(plans, domain), domain,
                                 cost_groups=paths, reference=control) is None

    # The standalone control takes longer than the committed lower bound.
    # Only its measured dependent can resolve the reference comparison.
    calls.clear()

    def timed_reference(key, out, depth, end):
        if key != "reference":
            return complete(key, out, depth, end)
        calls.append(key)
        clock[0] += 2.5
        return dict(_prefix_report(10, 1.4), reason="DEADLINE",
                    layer_committed_seconds=[i / 8 for i in range(11)])

    selected, bounded = choose_execution(
        _binary_graph(24), ("reference", control, interval, "other"), "balanced", 110, timed_reference,
        dense_domains={key: domain for key in plans}, dense_recipes=plans,
        adaptive_layout_screen=True, capture_counts=lambda *_: False,
    )
    assert calls == ["reference", control, interval] and selected == interval
    assert bounded["completed_faster_than_reference"]["reference_seconds_lower_bound"] == 1.25
    assert bounded["completed_layout_screen"]["maximum_recoverable_native_seconds"] == 1.
    assert bounded["final_round_skipped"] == "COMPLETE_LAYOUT_LAUNCH_OVERHEAD"
    assert bounded["screening_deferred_candidates"] == ["other"]


def test_direct_counts_first_probe_preserves_pinned_probe_and_smaller_rank_program():
    from multigpubfs import execution_selection as selection

    push, pull = selection._MIXED_PUSH_ARM, selection._MIXED_PULL_ARM
    plans = ("balanced_default", "ranked_dense_product", push, pull)

    class FirstProbe(Exception):
        pass

    def first(key, *_):
        raise FirstProbe(key)

    def probe(smaller=False, **kwargs):
        domains = {push: 1 << 22, pull: 1 << 22, plans[1]: 1 << (20 if smaller else 22)}
        with pytest.raises(FirstProbe) as sent:
            selection._compare_execution(
                _binary_graph(), plans, "balanced", monotonic() + 10, first, dense_domains=domains,
                reference_prefix=dict(layer_sizes=(1, 1, 2), stop="LIMIT"), **kwargs,
            )
        return sent.value.args[0]

    assert probe(capture_counts=object()) == push
    assert probe(capture_counts=object(), first_probe=plans[1]) == plans[1]
    assert probe(capture_counts=object(), smaller=True) == plans[0]
    assert probe(capture_counts=object(), portfolio_domain_floor=1 << 20) == plans[0]
    assert probe() == plans[0]
    for native, wall in ((0.3, 0.6), (0.6, 3.0)):
        assert selection._completion_reason("balanced", push, (1, 9), native, wall, "LAYER_COUNTS", 0) == (
            selection._SHORT_EXTERNAL_DIRECT_COUNTS)
    assert selection._completion_reason("balanced", push, (1, 9), .3, .59, "LAYER_COUNTS", 0) is None


def test_capacity_counts_shortcut_requires_all_resident_ranks():
    import multigpubfs.execution_selection as module

    def reason(flags):
        return module._completion_reason(
            "maxmemory", "current", (1, 1048604), .1, .15, "LAYER_COUNTS",
            evidence={"pilot_launch_mode": "resident", "pilot_communicator_reused_by_rank": flags})

    # Reuse flags alone do not prove the admission geometry.
    assert reason([True, True]) is None
    assert reason([True, False]) is None


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
@pytest.mark.parametrize("fault", [None, "different-owner", "different-batch", "wrong-action"])
def test_compiled_xor_pull_requires_the_same_push_geometry_and_committed_policy(preset, fault):
    push, pull = "ranked_dense_product", "ranked_dense_xor_pull"
    domain = 1 << 22
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)

    def launch(candidate, _target, depth, _deadline):
        is_pull = candidate == pull
        seconds = 2.5 if candidate == "current" else 1.0
        if is_pull:
            seconds = 0.5 if preset == "balanced" else 2.0
        report = _prefix_report(depth, seconds, [(2 if is_pull else 4) << 30] * 2)
        if candidate == "current":
            return report
        ranks = _mixed_pull_ranks(domain, swapped=is_pull and fault == "different-owner",
                                  batch=256 if is_pull and fault == "different-batch" else 512)
        for rank in ranks:
            rank["bitmap_storage_bits_per_state"] = 3
            rank["packet_transport"]["mixed_rank_action"] = False
            if is_pull:
                rank.update(dense_first_pull_depth=1, dense_pull_layers=2, dense_pull_exchange="all_gather",
                            dense_pull_action="mixed-radix" if fault == "wrong-action" else "xor",
                            dense_pull_peer_planes_per_rank=1, dense_pull_exchange_workspace_bytes_per_rank=domain // 8)
        return dict(report, world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)

    selected, evidence = choose_execution(
        _binary_graph(), ("current", push, pull), preset, monotonic() + 3, launch,
        dense_domains={push: domain, pull: domain},
    )
    if fault:
        assert selected == push
        assert evidence["xor_pull_comparison"] == "CONTROL_GEOMETRY_UNVERIFIED"
        return

    assert selected == pull and evidence["xor_pull_comparison"]["control"] == push
    production = launch(pull, None, evidence["matched_depth"] + 1, None)
    assert confirms_execution(evidence, production)
    for rank in production["segment_memory_by_rank"]:
        rank.update(dense_pull_exchange="sparse_peers", dense_pull_exchange_workspace_bytes_per_rank=domain // 16)
    assert not confirms_execution(evidence, production)
    assert not evidence["production_adaptation_confirmed"]


@pytest.mark.parametrize("timeout", [True, False])
def test_isolated_current_records_bound_phases_without_scoring(monkeypatch, tmp_path, timeout):
    import json
    from pathlib import Path
    from subprocess import CompletedProcess
    from types import SimpleNamespace
    from multigpubfs import execution_selection, launch

    graph = _binary_graph(20)
    clock, children = [0.0], []
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launch, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 1000.0 + clock[0]))
    monkeypatch.setattr(launch, "native_runtime", lambda *args, **kwargs: ("fixture-native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *args: {"graph_profile_soft_deadline_v1": True})
    admission = {"graph_digest": graph.digest(), "devices": [0, 1], "plan": {"world": 2}}
    control = 0.125

    def query(*args, **kwargs):
        clock[0] += control
        return CompletedProcess(args, 0, json.dumps(admission), "")

    monkeypatch.setattr(launch, "native_query", query)

    class Child:
        returncode = None

        def __init__(self, rank):
            self.pid = 11 + rank

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    def probe(candidate, target, depth, end):
        if candidate != "current":
            return _prefix_report(depth, 2.0)

        def spawn(argv, *, env, **_):
            rank = int(env["RANK"])
            child = Child(rank)
            children.append(child)
            expected = int((end - clock[0] - control) * 1000)
            assert env["MGBFS_PROFILE_SOFT_DEADLINE_MS"] == str(expected)
            assert argv[-1] == "0"
            Path(env["MGBFS_JOB_PHASE_PATH"]).write_text(json.dumps(dict(
                schema=1, pid=child.pid + rank, rank=rank, device=rank, phase="bfs",
                entered={"bfs": 1000.25 + control}, last_completed_layer=7,
            )), encoding="utf-8")
            if timeout and rank == 1:
                clock[0] = end
            if not timeout:
                import hashlib
                folder = Path(argv[-2])
                folder.mkdir()
                (folder / "states.json").write_text("{}")
                row = dict(_prefix_report(depth, .25), graph_digest=graph.digest(), setup_seconds=0.,
                           states_sha256=hashlib.sha256(b"{}").hexdigest())
                (folder / "report.json").write_text(json.dumps(row))
                child.returncode = 0
                clock[0] += .125
            return child

        if not timeout:
            def joined(*args, **kwargs):
                clock[0] += .5
                return False

            def merge(parts, *_a, **_kw):
                clock[0] += .25
                return parts[0], {}

            monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *_: {})
            monkeypatch.setattr(launch, "_supervise_rank_jobs", joined)
            monkeypatch.setattr("multigpubfs.traversal_receipt.merge_rank_traversal", merge)
            monkeypatch.setattr(launch, "_check_memory_backend_receipt", lambda *_: None)

        monkeypatch.setattr(launch, "subprocess", SimpleNamespace(Popen=spawn, STDOUT=-2))
        return launch.run_graph(graph, target, devices=[0, 1], shards=1, autotune=False,
                                backend="generic", memory_backend="segmented24",
                                _profile_layers=depth, _profile_isolated=True,
                                _profile_deadline=end, _profile_soft_deadline=True)

    _, evidence = choose_execution(graph, ("current", "alternative"), "balanced", 15.0, probe,
                                   pilot_depth=10, pilot_directory=tmp_path)
    attempt = evidence["attempts"][0]
    if not timeout:
        phases = attempt["pilot_launch_phases"]
        assert phases["submit_seconds"] == .25 and phases["supervise_seconds"] == .5
        assert phases["merge_seconds"] == .25 and phases["cleanup_seconds"] == 0.
        assert attempt["launch_wall_seconds"] == 1.
        assert phases["rank_milestones"][1]["phase"] is None
        return
    assert attempt["candidate"] == "current" and attempt["reason"] == "PILOT_DEADLINE"
    assert "last_depth" not in attempt
    assert attempt["pilot_deadline_diagnostics"]["pilot_timing"]["return_seconds"] == control
    assert attempt["pilot_deadline_diagnostics"]["rank_phases"] == [
        {"rank": 0, "phase": "bfs", "last_reported_completed_depth": 7, "bfs_ready_seconds": 0.25},
        {"rank": 1, "phase": None},
    ]
    assert [child.returncode for child in children] == [-15, -15]


def test_completed_balanced_screen_bounds_slow_new_finalists(monkeypatch):
    from multigpubfs import execution_selection as es

    clock = [0.]
    calls = []
    monkeypatch.setattr(es, "monotonic", lambda: clock[0])
    candidates = ["current", *[f"cold{i}" for i in range(16)]]
    def launch(key, _out, depth, cutoff):
        calls.append((key, cutoff - clock[0]))
        native = 2.8 if key == "cold0" else 4.
        clock[0] += native + 0.4
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=_layers(13),
                    bfs_seconds=native)

    winner, proof = choose_execution(_binary_graph(13), candidates, "balanced", 110, launch)
    plan = proof["screening"]["finalist_budget"]
    assert plan["reference"] == winner == "cold0"
    assert plan["max_seconds_per_new_trial"] == pytest.approx(2.8 + 0.4)
    new = [seconds for arm, seconds in calls if arm in proof["screening"]["screening_deferred_candidates"]]
    assert new and max(new) <= 3.2 + 1e-9
    assert sum(key == winner for key, _ in calls) == 1
    assert proof["scope"] == "FULL_BFS"


@pytest.mark.parametrize("budget", [25.0, 42.0])
def test_wide_balanced_screen_budgets_a_complete_comparison_and_reuses_full_reports(monkeypatch, budget):
    from multigpubfs import execution_selection
    from multigpubfs.memory_admission import DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL

    interval, control = DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL
    current = "current"
    others = [f"plan_{index}" for index in range(23)]
    candidates = (current, *others[:4], control, interval, *others[4:])
    domain = 1 << 14
    sizes = _layers(14)
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)
    clock, calls = [0.0], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _target, depth, cutoff):
        calls.append((candidate, depth))
        cost = 20.0 if candidate == current else 5.15
        if clock[0] + cost >= cutoff:
            clock[0] = cutoff
            raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
        clock[0] += cost
        report = dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                      bfs_seconds={control: 1.0, interval: 0.7}.get(candidate, 2.0))
        if candidate in (control, interval):
            ranks = _mixed_pull_ranks(domain)
            if candidate == interval:
                for rank in ranks:
                    rank["bitmap_owner_layout"] = "mixed-rank-interval"
            report.update(world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)
        return report

    selected, evidence = choose_execution(
        _binary_graph(14), candidates, "balanced", budget, launch, dense_domains={control: domain, interval: domain},
    )
    assert [key for key, _ in calls[:3]] == [current, control, interval]
    assert clock[0] <= budget and len(calls) < len(candidates)
    assert selected == interval and evidence["status"] == "MEASURED"
    assert evidence["scope"] == "FULL_BFS" and evidence["matched_layer_sizes"] == sizes
    assert evidence["compared_seconds"][interval] < evidence["compared_seconds"][control]
    screen = evidence.get("screening", evidence)
    assert others[-1] in screen["screening_deferred_candidates"]
    assert [key for key, _ in calls].count(interval) == [key for key, _ in calls].count(control) == 1
    if "final_round" in evidence:
        assert {row["candidate"] for row in evidence["final_round"]["attempts"] if row.get("reused_full_pilot")} >= {
            control, interval,
        }


def test_wide_balanced_prefix_gives_a_deferred_plan_a_final_slot(monkeypatch):
    from multigpubfs import execution_selection

    baseline, winner, challenger = "current", "early_winner", "untried"
    pull, push = "ranked_dense_xor_pull", "ranked_dense_xor_push"
    # The opening pair already supports repricing. The two independent
    # challengers fit at full depth. A dependent pair must stay intact.
    candidates = (baseline, winner, "early_runner_up", pull, challenger, push, "last")
    clock, calls = [0.0], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _target, depth, cutoff):
        calls.append(candidate)
        clock[0] += 4.3
        assert clock[0] < cutoff
        seconds = {winner: 2.0, "early_runner_up": 3.0, challenger: 1.0}.get(candidate, 4.0)
        return _prefix_report(depth, seconds)

    selected, evidence = choose_execution(
        _binary_graph(None), candidates, "balanced", 6 * 4.3 + .5, launch, pilot_depth=39,
    )
    assert calls == [baseline, winner, baseline, winner, "early_runner_up", challenger]
    assert evidence["screening"]["screen_plan"]["first_comparison"] == 2
    assert evidence["screening"]["deferred_final_probes"] == ["early_runner_up", challenger]
    assert selected == challenger
    assert evidence["screening"]["selected"] == winner
    assert evidence["scope"] == "MATCHED_PREFIX" and evidence["matched_depth"] == 39
    assert evidence["compared_seconds"] == {baseline: 4.0, winner: 2.0, "early_runner_up": 3.0, challenger: 1.0}


@pytest.mark.parametrize("budget,full,challenger_peak", [
    (25.0, True, 450), (42.0, True, 450), (42.0, False, 450), (42.0, False, 451),
])
def test_wide_maxmemory_keeps_matched_references_and_gives_a_deferred_arm_a_slot(
        monkeypatch, budget, full, challenger_peak):
    from multigpubfs import execution_selection

    baseline, fastest, memory, challenger = "current", "fastest", "memory", "deferred"
    candidates = (baseline, fastest, memory, challenger, *(f"other_{i}" for i in range(20)))
    measurements = {baseline: (0.30, 1000), fastest: (0.25, 900), memory: (0.675, 620),
                    challenger: (2.25, challenger_peak)}
    clock, calls = [0.0], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _target, depth, cutoff):
        calls.append((candidate, depth))
        if clock[0] + 5.15 >= cutoff:
            clock[0] = cutoff
            raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
        clock[0] += 5.15
        native, peak = measurements.get(candidate, (1.0, 900))
        report = _prefix_report(19 if full else depth, native, [peak << 20, (peak - 20) << 20])
        report.update(physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                      physical_baseline_bytes_by_rank=[100 << 20, 100 << 20])
        if full:
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        return _bind_physical_work(report)

    selected, evidence = choose_execution(
        _binary_graph(19 if full else None), candidates, "maxmemory", budget, launch, pilot_depth=39,
    )
    assert clock[0] <= budget and evidence["status"] == "MEASURED"
    assert evidence["balanced_reference"] == fastest
    assert evidence["scope"] == ("FULL_BFS" if full else "MATCHED_PREFIX")
    assert selected == challenger
    observed = [key for key, _ in calls]
    if budget == 25.0:
        assert observed == list(candidates[:4])
        assert len(set(observed)) == len(observed)
        assert clock[0] <= budget
        return
    assert observed[:3] == list(candidates[:3])
    assert observed.count(challenger) == 1
    screen, final = evidence["screening"], evidence["final_round"]
    assert screen["selected"] == memory and screen["deferred_final_probe"] == challenger
    assert {baseline, fastest, memory, challenger} <= set(final["compared_candidates"])
    assert {row["candidate"] for row in final["attempts"] if row.get("reused_full_pilot")} == (
        {baseline, fastest, memory} if full else set()
    )
    challenger_report = next(row for row in final["attempts"] if row["candidate"] == challenger)
    assert challenger_report["slowdown_limit"] is None


@pytest.mark.parametrize("peak,win,compare_tmpfs", [(450, True, False), (451, True, False), (450, True, True)])
def test_maxmemory_uses_spare_final_slots_for_distinct_cold_placements(monkeypatch, peak, win, compare_tmpfs):
    from multigpubfs import execution_selection
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, COLD_HISTORY_REDUCED_ARMS, TMPFS_HISTORY_ARM

    baseline, fastest, memory = "current", "fastest", "memory"
    folded = COLD_HISTORY_REDUCED_ARMS[COLD_HISTORY_ARM]
    ram = COLD_HISTORY_REDUCED_ARMS[TMPFS_HISTORY_ARM]
    candidates = (baseline, fastest, memory, "deferred", *(f"other_{i}" for i in range(8)),
                  COLD_HISTORY_ARM, folded)
    budget = 55.0 if compare_tmpfs else 42.0
    if compare_tmpfs:
        candidates = (*candidates, TMPFS_HISTORY_ARM, ram)
    measurements = {baseline: (0.3, 1000), fastest: (0.25, 900), memory: (0.675, 620),
                    folded: (2.25, peak), ram: (1.75, 350)}
    clock, calls = [0.0], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _target, depth, cutoff):
        calls.append((candidate, depth))
        clock[0] += 5.15
        assert clock[0] < cutoff
        native, peak_mib = measurements.get(candidate, (1.0, 900))
        complete = depth > 34
        report = _prefix_report(34 if complete else depth, native, [peak_mib << 20] * 2)
        report.update(physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                      physical_baseline_bytes_by_rank=[100 << 20] * 2)
        if complete:
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if candidate in (folded, ram):
            cold_history = (dict(rows=1024, disk_bytes=8192, peak_disk_bytes_upper_bound=16384,
                                 ram_budget_bytes=1 << 20, disk_budget_bytes=4 << 20)
                            if candidate == folded else
                            dict(rows=1024, storage_bytes=8192, peak_storage_bytes_upper_bound=16384,
                                 ram_budget_bytes=1 << 20, tmpfs_budget_bytes=4 << 20,
                                 storage_medium="tmpfs", tmpfs_page_reserve_bytes=4096))
            report.update(world=2, segment_memory_by_rank=[{
                "banks": 3, "segment_strategy": "batch", "exact_exchange": True, "packet_transport": None,
                "traversal_input_generators": 12, "traversal_active_generators": 4,
                "exact_cold_history": cold_history,
            }] * 2)
        return _bind_physical_work(report)

    selected, evidence = choose_execution(
        _binary_graph(None), candidates, "maxmemory", budget, launch, pilot_depth=39,
    )
    assert clock[0] < budget
    finalists = {baseline, fastest, memory, folded}
    screened = 3
    if compare_tmpfs:
        screened = 4
        finalists.add(ram)
        assert evidence["screening"]["deferred_final_probes"] == [folded, ram]
    screened = len(evidence["screening"]["attempts"])
    first_depth = evidence["screening"]["pilot_depth"]
    assert first_depth < 39
    assert calls[:screened] == [(key, first_depth) for key in candidates[:screened]]
    later = calls[screened:]
    assert len(later) == len(set(later)) == evidence["screening"]["followup_budget"]["fresh_slots"]
    assert {(key, 39) for key in finalists} <= set(later)
    assert all(depth == 39 for _, depth in later)
    assert evidence["screening"]["deferred_final_probe"] == folded
    assert evidence["scope"] == "FULL_BFS" and evidence["balanced_reference"] == fastest
    attempt = next(row for row in evidence["final_round"]["attempts"] if row["candidate"] == folded)
    assert attempt["generator_counts"] == [12, 4] and all(row["rows"] for row in attempt["cold_history_by_rank"])
    assert attempt["slowdown_limit"] is None
    assert selected == (ram if compare_tmpfs else folded if win else memory)


@pytest.mark.parametrize("peak_mib", [450, 451])
def test_short_maxmemory_portfolio_compares_an_admitted_cold_tier(monkeypatch, peak_mib):
    from multigpubfs import execution_selection
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, COLD_HISTORY_REDUCED_ARMS

    folded = COLD_HISTORY_REDUCED_ARMS[COLD_HISTORY_ARM]
    candidates = ("reference", "resident", *(f"other_{i}" for i in range(8)), COLD_HISTORY_ARM, folded)
    clock, attempts = [0.0], []
    monkeypatch.setattr(execution_selection, "monotonic", lambda: clock[0])

    def launch(candidate, _path, _depth, cutoff):
        clock[0] += 5.15
        assert clock[0] < cutoff
        attempts.append(candidate)
        seconds, peak = {
            "reference": (0.25, 900),
            "resident": (0.65, 620),
            folded: (2.25, peak_mib),
        }.get(candidate, (1.0, 900))
        report = dict(_prefix_report(19, seconds, [peak << 20] * 2),
                      status="COMPLETE", reason="FRONTIER_EXHAUSTED", world=2,
                      physical_devices_by_rank=["GPU-a", "GPU-b"], physical_peak_scope="device_wide",
                      physical_baseline_bytes_by_rank=[100 << 20] * 2)
        if candidate == folded:
            report["segment_memory_by_rank"] = [{
                "banks": 3, "segment_strategy": "batch", "exact_exchange": True, "packet_transport": None,
                "traversal_input_generators": 12, "traversal_active_generators": 4,
                "exact_cold_history": dict(rows=1024, disk_bytes=8192, peak_disk_bytes_upper_bound=16384,
                                           ram_budget_bytes=1 << 20, disk_budget_bytes=4 << 20),
            }] * 2
        return _bind_physical_work(report)

    selected, evidence = choose_execution(_binary_graph(19), candidates, "maxmemory", 25.0, launch)

    assert attempts == [*candidates[:3], folded]
    assert COLD_HISTORY_ARM in evidence.get("screening", evidence)["screening_deferred_candidates"]
    assert COLD_HISTORY_ARM not in attempts
    assert evidence["scope"] == "FULL_BFS" and evidence["balanced_reference"] == "reference"
    assert selected == folded


@pytest.mark.parametrize("proof", ["matched", "screening", "not-installed", "different-owner", "different-batch",
                                   "slower", "full", "maxmemory"])
def test_balanced_keeps_only_the_dormant_mixed_policy_of_its_matched_push(proof):
    push, pull = "ranked_dense_mixed_push", "ranked_dense_mixed_pull"
    domain = 1 << 22
    plans = ("current", push, "other", pull) if proof == "screening" else ("current", push, pull)
    preset = "maxmemory" if proof == "maxmemory" else "balanced"
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)

    def launch(candidate, _target, depth, _deadline):
        seconds = {"current": 4.0, push: 1.0, pull: 1.02 if proof == "slower" else 1., "other": 2.0}[candidate]
        report = _prefix_report(depth, seconds, [3 << 30] * 2)
        if depth > 16:
            report["layer_sizes"] = _layers(16) + [1 << 16] * (depth - 16)
        report["layer_committed_seconds"] = [seconds * at / depth for at in range(depth + 1)]
        report["external_trial"] = plans.index(candidate)
        if proof == "full":
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if candidate not in (push, pull):
            return report
        ranks = _mixed_pull_ranks(
            domain, installed=candidate == pull and proof != "not-installed",
            swapped=candidate == pull and proof == "different-owner",
            batch=256 if candidate == pull and proof == "different-batch" else 512,
        )
        return dict(report, world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)

    selected, evidence = choose_execution(
        _binary_graph(), plans, preset, monotonic() + (30 if proof == "screening" else 3), launch,
        pilot_depth=36, dense_domains={push: domain, pull: domain},
    )
    if proof not in ("matched", "screening"):
        assert selected != pull
        assert "mixed_pull_dormant_prefix" not in evidence
        return
    assert selected == pull and evidence["status"] == "DORMANT_POLICY_UNVERIFIED"
    assert evidence["speed_status"] == "UNVERIFIED"
    assert evidence["selected_external_trial"] == plans.index(pull)
    assert evidence["product_rank_domains"][pull] == domain
    assert evidence["mixed_pull_dormant_prefix"]["committed_depth"] == evidence["matched_depth"] <= 36
    assert evidence["balanced_reference"] == push
    assert pull not in evidence["compared_seconds"]
    depth = evidence["matched_depth"]
    production = launch(pull, None, depth + 1, None)
    for rank in production["segment_memory_by_rank"]:
        rank.update(dense_pull_layers=1, dense_pull_action="mixed-radix", dense_first_pull_depth=depth + 1)
    assert confirms_execution(evidence, production)
    assert evidence["production_mixed_tail_policy_confirmed"]
    assert not evidence["production_pull_committed"]
    for rank in production["segment_memory_by_rank"]:
        rank["dense_first_pull_depth"] -= 1
    assert confirms_execution(evidence, production)
    assert evidence["production_pull_committed"]
    assert evidence["production_performance_status"] == "UNVERIFIED_DORMANT_POLICY"
    production["segment_memory_by_rank"][1].pop("dense_mixed_tail_policy")
    assert not confirms_execution(evidence, production)


@pytest.mark.parametrize("final_pull", ["matching", "not-exercised", "different-owner", "early-cutoff"])
def test_balanced_reserves_a_final_slot_for_a_late_mixed_pull(final_pull):
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    # K3^4 × K2^8. Each independent component costs one move to change,
    # so coefficients of (1 + 2x)^4 (1 + x)^8 give every exact BFS layer.
    start = [value for radix in [3] * 4 + [2] * 8 for value in ([1] + [0] * (radix - 1))]
    generators, sizes, offset = [], [1], 0
    for radix in [3] * 4 + [2] * 8:
        positions = list(range(offset, offset + radix))
        for shift in range(1, radix):
            move = list(range(len(start)))
            move[offset:offset + radix] = positions[shift:] + positions[:shift]
            generators.append(move)
        offset += radix
        sizes = [unchanged + (radix - 1) * changed
                 for unchanged, changed in zip([*sizes, 0], [0, *sizes])]
    graph = GraphDefinition.permutation(generators, start)
    domain = PermutationCoordinates.compile(graph).domain
    assert domain == sum(sizes) == 20_736
    assert sizes[-3:] == [728, 160, 16]
    push, pull = "ranked_dense_mixed_push", "ranked_dense_mixed_pull"
    plans = ("current", push, "other", pull)
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=1)
    calls = []
    boundary = 10 if final_pull == "early-cutoff" else 11

    def launch(candidate, _target, depth, _deadline):
        screening = not any(key == candidate for key, _ in calls) and depth < 64
        calls.append((candidate, screening))
        layers = sizes[:boundary + 1] if screening else sizes
        seconds = {"current": 4.0, push: 1.0, "other": 2.0, pull: 1.02 if screening else 0.7}[candidate]
        report = dict(status="INCOMPLETE" if screening else "COMPLETE",
                      reason="TIME_LIMIT" if screening else "FRONTIER_EXHAUSTED",
                      layer_sizes=list(layers), bfs_seconds=seconds,
                      layer_committed_seconds=[seconds * i / (len(layers) - 1) for i in range(len(layers))])
        if candidate in (push, pull):
            ranks = _mixed_pull_ranks(domain, installed=candidate == pull, moves=len(generators),
                                      swapped=not screening and candidate == pull and final_pull == "different-owner")
            if screening and candidate == pull:
                for rank in ranks:
                    rank["dense_mixed_next_request"] = final_pull != "early-cutoff"
            if not screening and candidate == pull and final_pull != "not-exercised":
                for rank in ranks:
                    rank.update(dense_pull_action="mixed-radix", dense_first_pull_depth=11, dense_pull_layers=1)
            report.update(world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)
        return report

    selected, evidence = choose_execution(
        graph, plans, "balanced", monotonic() + 30, launch, dense_domains={push: domain, pull: domain},
    )
    assert calls[:4] == [(key, True) for key in plans]
    if final_pull == "early-cutoff":
        assert calls[4:7] == [(key, False) for key in ("current", push, "other")]
        assert "mixed_pull_late_probe" not in evidence["screening"]
    else:
        assert calls[4:7] == [(key, False) for key in ("current", push, pull)]
        assert evidence["screening"]["mixed_pull_late_probe"] == {
            "source_depth": 11, "frontier": 160, "remaining": 16,
        }
    assert evidence["matched_layer_sizes"] == sizes
    # A wider budget can admit the matched hybrid even without priority.
    # An executed and aligned Pull still has to beat the actual Push.
    if final_pull in ("matching", "early-cutoff"):
        assert selected == pull and evidence["mixed_pull_comparison"]["control"] == push
        assert evidence["compared_seconds"][pull] < evidence["compared_seconds"][push]
        row = next(a for a in evidence["final_round"]["attempts"] if a["candidate"] == pull)
        assert row["dense_pull_layers_by_rank"] == [1, 1]
    else:
        assert selected == push
    if final_pull == "matching":
        production = launch(pull, None, 64, None)
        assert confirms_execution(evidence, production)
        for rank in production["segment_memory_by_rank"]:
            rank["bitmap_logical_owner"] = 1 - rank["bitmap_logical_owner"]
            rank["packet_transport"]["destination_rank_logical_owner"] = rank["bitmap_logical_owner"]
        assert not confirms_execution(evidence, production)
        # A wide cold portfolio previously spent nearly the entire deadline
        # on unrelated variants even after the direct family finished.
        product = "ranked_dense_product"
        wide = ("current", "ranked_dense", product, *(f"extra{i}" for i in range(8)), push, pull)
        seen = []

        def cold(key, target, depth, end):
            seen.append(key)
            if key == "current":
                # The reference may take one share of the matched cohort.
                assert end - monotonic() <= 110 / len({"current", "ranked_dense", product, push, pull})
            return launch({product: push, "ranked_dense": "other"}.get(key, key), target, 64, end)

        winner, measured = choose_execution(
            graph, wide, "balanced", monotonic() + 110, cold,
            dense_domains=dict.fromkeys((product, push, pull), domain),
        )
        assert seen == ["current", "ranked_dense", product, push, pull]
        assert measured["screening_stop"] == "COMPLETE_MIXED_FAMILY"
        assert winner == pull

        # The reference expires before the first pull layer. Its 0.9s
        # committed prefix beats complete Push (1s) but loses to Pull (0.7s).
        def timed_reference(key, target, depth, end):
            if key != "current":
                return cold(key, target, depth, end)
            return dict(status="INCOMPLETE", reason="DEADLINE", layer_sizes=sizes[:11],
                        bfs_seconds=1.4, layer_committed_seconds=[0.09*i for i in range(11)])

        winner, measured = choose_execution(
            graph, wide, "balanced", monotonic() + 110, timed_reference,
            dense_domains=dict.fromkeys((product, push, pull), domain),
        )
        assert winner == pull and measured["scope"] == "FULL_BFS"
        assert measured["completed_faster_than_reference"]["completed_native_seconds"] == 0.7
    elif final_pull == "different-owner":
        assert evidence["mixed_pull_comparison"] == "CONTROL_GEOMETRY_UNVERIFIED"


@pytest.mark.parametrize(("issue", "interval"), [
    (None, False), ("same-physical-peak", False), ("different-geometry", False), ("wrong-storage", False),
    (None, True), ("wrong-decoder-owner", True), ("no-matching-control", True),
    ("control-capacity-refused", False), ("control-unverified", False),
    ("control-capacity-refused", True), ("control-capacity-refused-slow", True),
    ("control-capacity-refused-half", True), ("control-capacity-refused-half-slow", True),
    ("control-capacity-refused-grouped", True), ("wrong-grouped-prefix", True),
])
def test_maxmemory_checks_two_bit_storage_against_the_same_rank_plan(issue, interval):
    compact = "ranked_dense_product_interval_colors" if interval else "ranked_dense_colors"
    control = f"{compact}_control"
    domain = (1 << 16) + int(interval)
    owners = (1, 0) if interval else (0, 1)
    missing_control = issue == "no-matching-control"
    refused_control = issue in (
        "control-capacity-refused", "control-capacity-refused-slow",
        "control-capacity-refused-half", "control-capacity-refused-half-slow",
        "control-capacity-refused-grouped",
    )
    compact_seconds, compact_peak = {
        "control-capacity-refused-slow": (4.1, 768),
        "control-capacity-refused-half": (9.5, 512),
        "control-capacity-refused-half-slow": (10.1, 512),
    }.get(issue, (1.5, 768))
    unverified_control = issue == "control-unverified"
    plans = (("base", compact, "other") if missing_control or refused_control or unverified_control
             else ("base", control, compact))
    excluded = None
    if refused_control or unverified_control:
        from multigpubfs.execution_selection import _screening_cohort

    if refused_control:
        excluded = {control: {
            "status": "CAPACITY_SCREEN_REFUSED", "reason": "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM",
        }}
        assert _screening_cohort(plans, 2, "maxmemory", excluded=excluded) == ("base", compact)
        assert _screening_cohort(("base", compact, control), 2, "maxmemory") == ("base", control)
    elif unverified_control:
        excluded = {control: {"status": "ADMISSION_UNVERIFIED", "reason": "pilot deadline"}}
        assert _screening_cohort(plans, 2, "maxmemory", excluded=excluded) == ("base", "other")

    def rows(owner):
        return domain // 2 + int(owner < domain % 2)

    def bytes_by_owner(owner, bits):
        count = rows(owner)
        return 8 * ((count + 31) // 32 if bits == 2 else 3 * ((count + 63) // 64))

    def launch(key, _target, depth, _deadline):
        compact_arm = key == compact
        peak = compact_peak if compact_arm and issue != "same-physical-peak" else 1024
        if key == "base" and missing_control:
            raise ProfileBudgetExpired("pilot deadline")
        seconds = compact_seconds if compact_arm else 1.0
        if missing_control:
            seconds = 1.0 if compact_arm else 2.0
        report = _prefix_report(depth, seconds, [peak << 20] * 2)
        if missing_control:
            report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if key in ("base", "other"):
            return report
        color_bits = 2 if compact_arm else 3
        batch = 256 if compact_arm and issue == "different-geometry" else 512
        layout = dict(world=2, shards=1, batch=batch, queue_capacity=16384, capacity=domain, state_bytes=1)
        ranks = []
        for owner in owners:
            packet = dict(protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                          wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                          tx_exchange_slots=3, rx_exchange_slots=3, producer_slots=2, producer_rows=batch,
                          tx_pack_stream_separate=True, rx_unpack_stream_separate=True,
                          adjacent_rank_action=not interval, product_rank_action=interval, mixed_rank_action=interval,
                          rank_prefilter_policy="off", rank_prefilter_enabled=False,
                          destination_rank_logical_owner=owner)
            storage = bytes_by_owner(owner, color_bits)
            if compact_arm and issue == "wrong-storage":
                storage += 8
            if compact_arm and issue == "wrong-decoder-owner":
                packet["destination_rank_logical_owner"] ^= 1
            index = {"prefix_layout": "flat", "capacity_tiles": 0}
            if compact_arm and issue in ("control-capacity-refused-grouped", "wrong-grouped-prefix"):
                tiles = (rows(owner) + 511) // 512
                index = {"prefix_layout": "grouped", "capacity_tiles": 0,
                         "prefix_bytes": 2 * tiles + 8 * ((tiles + 127) // 128 + 1)}
                if issue == "wrong-grouped-prefix":
                    index["prefix_bytes"] += 8
            ranks.append(dict(exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                              bitmap_domain=domain, bitmap_owner_page=0, bitmap_logical_owner=owner,
                              bitmap_owner_layout="mixed-rank-interval" if interval else "cyclic",
                              bitmap_owner_rows=rows(owner), admitted_batch=batch,
                              product_route_generators=2 if interval else None,
                              frontier_tile_index=index,
                              frontier_workspace_bytes=4096, bitmap_storage_bits_per_state=color_bits,
                              bitmap_storage_bytes=storage, packet_transport=packet))
        return dict(report, world=2, rank_plans=[layout] * 2, segment_memory_by_rank=ranks)

    selected, evidence = choose_execution(
        _binary_graph(), plans, "maxmemory", monotonic() + 3, launch, pilot_depth=14,
        dense_domains={compact: domain, control: domain}, excluded=excluded,
    )
    if missing_control:
        assert selected == compact and evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        assert evidence["speed_status"] == "UNVERIFIED"
        assert evidence["dense_mixed_interval_color_comparison"] == "MATCHED_CONTROL_UNAVAILABLE"
        return
    if refused_control:
        accepted = compact_peak < 1024
        assert selected == (compact if accepted else "base")
        assert evidence["status"] == ("MEASURED" if accepted else "NO_ADMISSIBLE_MEMORY_GAIN")
        assert evidence["balanced_reference"] == "base"
        assert evidence["compared_seconds"] == {"base": 1.0, compact: compact_seconds, "other": 1.0}
        key = "dense_mixed_interval_color_comparison" if interval else "dense_color_comparison"
        assert evidence[key] == {
            "status": "CONTROL_CAPACITY_REFUSED",
            "control": control,
            "candidate_bytes_by_rank": [bytes_by_owner(owner, 2) for owner in owners],
        }
        assert confirms_execution(evidence, launch(selected, None, evidence["matched_depth"], None))
        return
    if unverified_control:
        assert selected == "base"
        assert evidence["dense_color_comparison"] == "MATCHED_CONTROL_UNAVAILABLE"
        assert compact not in evidence["compared_candidates"]
        return
    if issue is not None:
        assert selected != compact
        return
    assert selected == compact and evidence["status"] == "MEASURED"
    comparison = "dense_mixed_interval_color_comparison" if interval else "dense_color_comparison"
    assert evidence[comparison] == {
        "control_bytes_by_rank": [bytes_by_owner(owner, 3) for owner in owners],
        "candidate_bytes_by_rank": [bytes_by_owner(owner, 2) for owner in owners],
    }
    production = launch(compact, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    production["segment_memory_by_rank"][1]["bitmap_storage_bits_per_state"] = 3
    assert not confirms_execution(evidence, production)


def test_maxmemory_does_not_replay_a_fully_measured_portfolio():
    plans = {"base": (1.0, 1000), "packed": (2.0, 400),
             "other": (2.0, 800), "alternate": (3.0, 900)}
    launched = []

    def launch(candidate, target, depth, phase_end):
        launched.append(candidate)
        seconds, peak = plans[candidate]
        return _bind_physical_work(dict(_prefix_report(19, seconds, [peak << 20]),
                                        status="COMPLETE", reason="FRONTIER_EXHAUSTED"))

    selected, evidence = choose_execution(
        _binary_graph(), plans, "maxmemory", monotonic() + 110, launch,
    )

    assert launched == list(plans)
    assert selected == "packed"
    assert evidence["scope"] == "FULL_BFS"
    assert evidence["final_round_skipped"] == "FULL_PORTFOLIO_MEASURED"


def test_resident_maxmemory_keeps_long_complete_reference(monkeypatch):
    from multigpubfs import execution_selection as selector

    now = [monotonic()]
    monkeypatch.setattr(selector, "monotonic", lambda: now[0])
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=1 << 21, state_bytes=8)
    report = dict(_prefix_report(20, 1.86), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                  world=2, rank_plans=[geometry] * 2, pilot_launch_mode="resident",
                  pilot_communicator_reused_by_rank=[True, True],
                  segment_memory_by_rank=[dict(admitted_batch=512, actual_queue_capacity=4096)] * 2)

    def launch(key, target, depth, phase_end):
        assert key == "current"
        now[0] += 2.05
        return report

    selected, evidence = choose_execution(_binary_graph(20), ("current", "second", "third", "fourth"),
                                          "maxmemory", now[0] + 110, launch, capture_counts=lambda *args: True)
    assert selected == "current" and evidence["final_round_skipped"] == "CAPACITY_RESIDENT_REFERENCE_COMPLETE"
    assert selector.confirms_execution(evidence, report)
    assert not selector.confirms_execution(evidence, dict(report, pilot_communicator_reused_by_rank=[True, False]))
    production = {k: v for k, v in report.items() if not k.startswith("pilot_")}
    replay = dict(evidence, reused=True)
    assert not selector.confirms_execution(replay, production)
    replay["live_admission"] = dict(status="EXACT_SELECTED_PLAN_READMITTED")
    assert selector.confirms_execution(replay, production)
    assert replay["production_performance_status"] == "UNVERIFIED"
    changed = [dict(row, actual_queue_capacity=2048) for row in production["segment_memory_by_rank"]]
    assert not selector.confirms_execution(replay, dict(production, segment_memory_by_rank=changed))


@pytest.mark.parametrize("drift", [False, True])
def test_local_capacity_bounds_tuning_after_comparable_full_traversals(monkeypatch, drift):
    from multigpubfs import execution_selection as selector

    now = [0.0]
    monkeypatch.setattr(selector, "monotonic", lambda: now[0])
    plans = ("current", "packed", "other", "retry")
    calls = []

    def launch(key, target, depth, phase_end):
        calls.append(key)
        now[0] += 2.5
        if key == "retry":
            raise ProfileBudgetExpired("pilot deadline")
        peak = 512 if key == "packed" else 1024
        report = _bind_physical_work(dict(_prefix_report(20, 2.0 if key == "current" else 2.2, [peak << 20]),
                                        status="COMPLETE", reason="FRONTIER_EXHAUSTED"))

        if drift and key != "current":
            report["physical_baseline_bytes_by_rank"] = [256 << 20]
        return report

    selected, evidence = choose_execution(_binary_graph(20), plans, "maxmemory", 110.0, launch,
                                          pilot_depth=48, capture_counts=lambda *args: True)
    assert selected == "packed" and calls == list(plans)
    assert evidence["status"] == "MEASURED"
    row = next(item for item in evidence["attempts"] if item["candidate"] == "packed")
    assert row["guarded_peak_bytes"] == (512 + (256 if drift else 0)) << 20
    assert evidence["final_round_skipped"] == "COMPLETE_CAPACITY_SCREEN_COST"
    assert evidence["scope"] == "FULL_BFS" and "retry" not in evidence["compared_seconds"]


def test_maxmemory_reuses_finished_reference_while_retrying_a_timeout():
    from multigpubfs.process_control import ProfileBudgetExpired

    plans = ("base", "packed", "retry", "other")
    launched = []

    def launch(candidate, target, depth, phase_end):
        launched.append(candidate)
        if candidate == "retry" and launched.count(candidate) == 1:
            raise ProfileBudgetExpired()
        peak = {"base": 1000, "packed": 500, "retry": 400, "other": 800}[candidate]
        return _bind_physical_work(dict(_prefix_report(19, 1.0 if candidate == "base" else 2.0, [peak << 20]),
                                        status="COMPLETE", reason="FRONTIER_EXHAUSTED"))

    selected, evidence = choose_execution(
        _binary_graph(), plans, "maxmemory", monotonic() + 110, launch,
    )

    assert launched == [*plans, "retry"]
    assert selected == "retry"
    assert evidence["scope"] == "FULL_BFS"
    assert [row["candidate"] for row in evidence["final_round"]["attempts"]
            if row.get("reused_full_pilot")] == ["base", "packed", "other"]


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
def test_catalogue_only_moves_required_controls_ahead_of_dependents(preset):
    from multigpubfs.execution_selection import order_execution_candidates

    pair = ("hash_generation_adaptive", "hash_generation_control")
    rotations = {"second": {"coordinates": "b"}, "first": {"coordinates": "a"}}
    for independent in (("first", "second"), ("second", "first")):
        candidates = ("current", *independent, *pair, "capacity_default")
        expected = ["current", *independent, *reversed(pair), "capacity_default"]
        assert order_execution_candidates(candidates, rotations, preset=preset) == expected


def test_maxmemory_catalogue_preserves_both_coordinate_color_comparisons():
    from multigpubfs.execution_selection import order_execution_candidates
    from multigpubfs.memory_admission import AFFINE_COORDINATES, DENSE_COLOR_CONTROLS

    codec = next(codec for codec in AFFINE_COORDINATES if codec.worker_value == "matrix")
    color = f"{codec.candidate}_sparse_colors"
    normal = color + "_normal_geometry"
    control, normal_control = DENSE_COLOR_CONTROLS[color], DENSE_COLOR_CONTROLS[normal]
    candidates = ("current", control, color, normal_control, normal, "capacity_default")
    ordered = order_execution_candidates(candidates, {}, preset="maxmemory")
    assert ordered[0] == "current"
    assert ordered.index(normal_control) < ordered.index(normal)
    assert ordered.index(control) < ordered.index(color)
    assert set(ordered) == set(candidates)
    # Balanced's existing available candidates retain their previous ordering.
    assert order_execution_candidates(candidates[:3], {}, preset="balanced") == list(candidates[:3])


def test_short_maxmemory_screens_the_ordinary_direct_program_and_its_storage_pair(monkeypatch):
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import AFFINE_COORDINATES, COLD_HISTORY_ARM, DENSE_COLOR_CONTROLS

    codec = next(codec for codec in AFFINE_COORDINATES if codec.worker_value == "cyclic")
    direct = f"{codec.candidate}_sparse_normal_geometry"
    other = f"{codec.candidate}_normal_geometry"
    candidates = ["balanced_default", "capacity_default", COLD_HISTORY_ARM, other, direct]
    for suffix in ("", "_sparse"):
        for route in ("", "_normal_geometry"):
            color = f"{codec.candidate}{suffix}_colors{route}"
            candidates.extend((DENSE_COLOR_CONTROLS[color], color))
    ordered = selection.order_execution_candidates(candidates, {}, preset="maxmemory")
    clock, calls = [0.0], []
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])

    def launch(key, _target, _depth, cutoff):
        calls.append(key)
        clock[0] += 5.15
        assert clock[0] < cutoff
        raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")

    choose_execution(_binary_graph(), ordered, "maxmemory", 25.0, launch,
                     dense_domains={direct: 15625, other: 15625}, dense_recipes={other: {"generation": "direct"}})
    # Both direct programs have the same certified domain. No observed
    # timings distinguish them. The storage pair must isolate the selected
    # operator, whichever eligible reference the cold design picked.
    assert len(calls) == 4 and calls[0] == "balanced_default"
    assert calls[1] in {direct, other}
    suffix = "_sparse" if calls[1] == direct else ""
    color = f"{codec.candidate}{suffix}_colors_normal_geometry"
    assert calls[2:] == [DENSE_COLOR_CONTROLS[color], color]


def test_maxmemory_retries_timed_out_direct_control_before_cold_history(monkeypatch):
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, DENSE_COORDINATE_RECIPES, DENSE_CYCLIC_PHASE_ARM

    direct = DENSE_CYCLIC_PHASE_ARM + "_normal_geometry"
    candidates = ("current", "resident", *(f"other_{i}" for i in range(8)), COLD_HISTORY_ARM, direct)
    recipe = dict(DENSE_COORDINATE_RECIPES[direct].evidence(), generation="direct")
    domain = 1 << 24
    clock, calls = [0.0], []
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])

    def launch(key, _target, _depth, cutoff):
        calls.append(key)
        clock[0] += 5.15
        assert clock[0] < cutoff
        if key == direct and calls.count(key) == 1:
            raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
        seconds, peak = {"current": (0.3, 1000), direct: (0.05, 800)}.get(key, (0.6, 600))
        report = dict(_prefix_report(19, seconds, [peak << 20] * 2), world=2,
                      status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if key == direct:
            ranks = _mixed_pull_ranks(domain)
            for rank in ranks:
                rank["bitmap_coordinate_codec"] = recipe["coordinate_codec"]
            report["segment_memory_by_rank"] = ranks
        if key == COLD_HISTORY_ARM:
            report["segment_memory_by_rank"] = [dict(
                banks=3, segment_strategy="batch", exact_exchange=True, packet_transport=None,
                exact_cold_history=dict(rows=1024, disk_bytes=8192, peak_disk_bytes_upper_bound=16384,
                                        ram_budget_bytes=1 << 20, disk_budget_bytes=4 << 20),
            )] * 2
        return _bind_physical_work(report)

    selected, evidence = choose_execution(
        _binary_graph(19), candidates, "maxmemory", 42.0, launch,
        dense_domains={direct: domain}, dense_recipes={direct: recipe},
    )
    assert calls[:3] == ["current", direct, "resident"]
    assert calls.count("current") == calls.count("resident") == 1
    assert calls[3] == direct
    assert calls.count(direct) == 2 and calls.count(COLD_HISTORY_ARM) == 1
    assert evidence["scope"] == "FULL_BFS" and evidence["balanced_reference"] == direct
    assert selected in ("resident", COLD_HISTORY_ARM)  # equal time and peak


@pytest.mark.parametrize("current_admitted,capacity_admitted,expected,safe", [
    (True, True, "current", False),
    (False, True, "capacity_default", False),
    (None, True, "capacity_default", False),
    (True, False, "current", True),
])
@pytest.mark.parametrize("balanced_key", ["current", "balanced_default"])
def test_inconclusive_maxmemory_retains_normal_admitted_route_without_inventing_gain(
    current_admitted, capacity_admitted, expected, safe, balanced_key,
):
    from multigpubfs.memory_admission import choose_traversal_fallback

    expected = balanced_key if expected == "current" else expected
    admitted = {balanced_key: current_admitted, "capacity_default": capacity_admitted}
    arms = dict.fromkeys(admitted)
    candidates = [key for key, value in admitted.items() if value is True]
    fallback, capacity_recovery = choose_traversal_fallback(
        arms, admitted, candidates, {}, default="capacity_default", balanced_key=balanced_key, certified_dense=False,
    )
    assert (fallback, capacity_recovery) == (expected, safe)

    def launch(*args):
        raise ProfileBudgetExpired("pilot deadline")

    selected, evidence = choose_execution(
        _binary_graph(), (balanced_key, "capacity_default"), "maxmemory", monotonic() + 2,
        launch, fallback=fallback,
    )
    assert selected == expected
    assert evidence["status"] == "INCONCLUSIVE"
    assert not evidence.get("physical_peak_verified", False)


def test_external_trial_bound_includes_finalist_controls_only_on_external_ranks():
    from multigpubfs.execution_selection import execution_trial_bound

    candidates = (
        "dihedral_dense", "ranked_dense_xor_pull", "ranked_dense_xor_push",
        "ranked_dense_adaptive", "ranked_dense_adaptive_control",
        "hash_generation_adaptive", "hash_generation_control",
    )
    external = candidates[1:]
    assert execution_trial_bound(candidates, "balanced", external) == 12
    assert execution_trial_bound(candidates, "maxmemory", external) == 12
    assert execution_trial_bound(candidates[:3], "balanced", external) == 2

def test_direct_rank_timing_requires_observed_domain_and_program():
    product = "ranked_dense_product"
    domain = 1 << 24

    def choose(reported_domain):
        def launch(candidate, target, depth, phase_end):
            report = _prefix_report(depth, 1.0 if candidate == product else 2.0)
            if candidate == product:
                report["segment_memory_by_rank"] = [
                    {"bitmap_domain": reported_domain, "product_route_generators": 2}
                ] * 2
            return report

        return choose_execution(
            _binary_graph(), ("baseline", product), "balanced", monotonic() + 3, launch,
            dense_domains={product: domain},
        )

    winner, evidence = choose(domain * 2)
    assert winner == "baseline"
    assert evidence["attempts"][1]["comparison_excluded"] == "DIRECT_RANK_PLAN_NOT_VERIFIED"

    winner, evidence = choose(domain)
    assert winner == product
    assert evidence["attempts"][1]["product_route_generators_by_rank"] == [2, 2]
    production = _prefix_report(evidence["matched_depth"], 1.0)
    assert not confirms_execution(evidence, production)
    assert evidence["production_direct_rank_confirmed"] is False
    production["segment_memory_by_rank"] = [
        {"bitmap_domain": domain, "product_route_generators": 2}
    ] * 2
    assert confirms_execution(evidence, production)
    assert evidence["production_direct_rank_confirmed"] is True

def test_final_round_can_disqualify_direct_rank_screening_winner():
    product = "ranked_dense_product"
    domain = 1 << 30
    times = {"baseline": 10.0, product: 1.0, "other": 1.4, "extra": 4.0}
    calls = dict.fromkeys(times, 0)

    def launch(candidate, target, depth, phase_end):
        calls[candidate] += 1
        if candidate != product and calls[candidate] > 1:
            return _prefix_report(0, times[candidate])
        report = dict(_prefix_report(32, times[candidate]),
                      status="COMPLETE", reason="FRONTIER_EXHAUSTED")
        if candidate == product:
            report["segment_memory_by_rank"] = [{"bitmap_domain": domain, "product_route_generators": 2}]
            if calls[candidate] > 1:
                report["segment_memory_by_rank"][0]["bitmap_domain"] *= 2
        return report

    winner, evidence = choose_execution(
        _binary_graph(), times, "balanced", monotonic() + 30, launch,
        dense_domains={product: domain},
    )

    assert evidence["screening"]["selected"] == product
    assert winner == evidence["selected"] == "baseline"
    assert evidence["status"] == "INCONCLUSIVE"
    assert evidence["speed_status"] == "UNVERIFIED"


@pytest.mark.parametrize("final_schedule", ["unchanged", "different", "missing", "dormant"])
def test_balanced_full_dense_owner_finalists_bind_the_actual_schedule(final_schedule):
    adaptive, control = "ranked_dense_adaptive", "ranked_dense_adaptive_control"
    times = {"baseline": (1.2, 1.0), adaptive: (1.0, 0.85), control: (1.4, 1.35), "other": (5.0, 5.0)}
    calls = dict.fromkeys(times, 0)
    geometry = dict(world=3, shards=1, batch=512, queue_capacity=4096, capacity=32768, state_bytes=8)

    def launch(candidate, target, depth, phase_end):
        final = calls[candidate] > 0
        calls[candidate] += 1
        seconds = times[candidate][final]
        if candidate != adaptive and final and final_schedule in ("missing", "dormant"):
            return _prefix_report(0, seconds)
        rank = {"admitted_batch": 512}
        if candidate == adaptive:
            rank["dense_owner_adaptation_enabled"] = True
            if not final or final_schedule != "dormant":
                rank.update(dense_owner_migrated_at=2, dense_owner_migration_depths=[2])
                if not final or final_schedule != "missing":
                    rank["dense_owner_migration_pairs"] = [[0, 2 if final and final_schedule == "different" else 1]]
        return dict(_prefix_report(32, seconds), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                    world=3, rank_plans=[geometry] * 3, segment_memory_by_rank=[rank] * 3)

    winner, evidence = choose_execution(_binary_graph(), times, "balanced", monotonic() + 30, launch)
    assert evidence["screening"]["selected"] == adaptive
    if final_schedule in ("missing", "dormant"):
        assert winner == evidence["selected"] == "baseline"
        assert evidence["speed_status"] == "UNVERIFIED"
        attempt = next(row for row in evidence["final_round"]["attempts"] if row["candidate"] == adaptive)
        if final_schedule == "missing":
            assert attempt["comparison_excluded"] == "DENSE_OWNER_SCHEDULE_NOT_VERIFIED"
        else:
            assert attempt.get("comparison_excluded") is None
            assert attempt["dense_owner_migration_pairs"] == []
    else:
        assert winner == evidence["selected"] == adaptive
        if final_schedule == "unchanged":
            assert evidence["timing_basis"] == "two_round_mean_native_seconds"
            assert evidence["selected_dense_owner_migration_pairs"] == [[0, 1]]
        else:
            assert evidence["compared_seconds"][adaptive] == pytest.approx(0.85)
            assert evidence["selected_dense_owner_migration_pairs"] == [[0, 2]]


def test_singleton_direct_rank_measurement_requires_local_owner_and_no_peer_exchange():
    from multigpubfs.memory_admission import LOCAL_DIRECT_RANK_ARM

    domain = 1 << 24
    rank = {
        "dense_local_direct_rank": True, "dense_local_direct_action": "mixed",
        "bitmap_frontier": "dense", "resident_codec": "dense-ranked-v1",
        "bitmap_logical_owner": 0, "bitmap_owner_page": 0, "bitmap_domain": domain,
        "bitmap_owner_rows": domain, "remote_records_sent": 0,
    }

    def launch(candidate, target, depth, deadline):
        local = candidate == LOCAL_DIRECT_RANK_ARM
        return dict(_prefix_report(depth, 1.0 if local else 2.0), world=1,
                    segment_memory_by_rank=[rank.copy()] if local else [{}])

    winner, evidence = choose_execution(
        _binary_graph(), ("ranked_dense", LOCAL_DIRECT_RANK_ARM), "balanced", monotonic() + 3, launch,
        dense_domains={LOCAL_DIRECT_RANK_ARM: domain},
    )
    assert winner == LOCAL_DIRECT_RANK_ARM
    production = launch(winner, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    production["segment_memory_by_rank"][0]["packet_transport"] = {"protocol": "hubs"}
    assert not confirms_execution(evidence, production)
    assert evidence["production_direct_rank_confirmed"] is False


@pytest.mark.parametrize("world,direct", [(1, False), (1, True), (2, False), (2, True)])
def test_cyclic_phase_measurement_binds_codec_and_available_generation(world, direct):
    from multigpubfs.memory_admission import DENSE_CYCLIC_PHASE_ARM

    domain = 1 << 24

    def launch(candidate, _target, depth, _deadline):
        phase = candidate == DENSE_CYCLIC_PHASE_ARM
        ranks = [dict(bitmap_domain=domain, bitmap_coordinate_codec="cyclic-phase-product-v1")
                 for _ in range(world)]
        if direct and world == 1:
            ranks[0].update(
                product_route_generators=2, dense_local_direct_rank=True, dense_local_direct_action="mixed",
                bitmap_frontier="dense", resident_codec="dense-ranked-v1", bitmap_logical_owner=0,
                bitmap_owner_page=0, bitmap_owner_rows=domain, remote_records_sent=0,
            )
        elif direct:
            ranks = [dict(rank, bitmap_coordinate_codec="cyclic-phase-product-v1")
                     for rank in _mixed_pull_ranks(domain)]
        return dict(_prefix_report(depth, 1.0 if phase else 2.0), world=world,
                    segment_memory_by_rank=ranks if phase else [{} for _ in range(world)])

    winner, evidence = choose_execution(
        _binary_graph(), ("ranked_dense", DENSE_CYCLIC_PHASE_ARM), "balanced", monotonic() + 3, launch,
        dense_domains={DENSE_CYCLIC_PHASE_ARM: domain},
        dense_recipes={DENSE_CYCLIC_PHASE_ARM: {
            "coordinate_codec": "cyclic-phase-product-v1",
            "generation": "direct" if direct else "materialized", "frontier_bits": 3,
        }},
    )
    assert winner == DENSE_CYCLIC_PHASE_ARM
    expected_generation = "local-mixed" if world == 1 else "compact-mixed"
    assert evidence["selected_cyclic_phase_rank"]["generation"] == (
        expected_generation if direct else "materialized"
    )
    production = launch(winner, None, evidence["matched_depth"], None)
    evidence["production_direct_rank_confirmed"] = True  # stale cached evidence must be replaced
    assert confirms_execution(evidence, production)
    assert evidence["production_cyclic_phase_rank_confirmed"] is True
    assert evidence.get("production_direct_rank_confirmed") is (True if direct else None)
    requested = evidence["dense_plan_recipes"][winner]
    requested["generation"] = "materialized" if direct else "direct"
    assert not confirms_execution(evidence, production)
    requested["generation"] = "direct" if direct else "materialized"
    assert confirms_execution(evidence, production)
    evidence["pilot_result_contract"] = "STATE_ARCHIVE"
    production["state_archive"] = {"layer_sizes": production["layer_sizes"]}
    assert confirms_execution(evidence, production)
    production["state_archive"]["layer_sizes"] = production["layer_sizes"][:-1]
    assert not confirms_execution(evidence, production)
    assert evidence["production_archive_prefix_confirmed"] is False
    evidence.pop("pilot_result_contract")
    production["segment_memory_by_rank"][-1].pop("bitmap_coordinate_codec")
    assert not confirms_execution(evidence, production)
    assert evidence["production_cyclic_phase_rank_confirmed"] is False
    production = launch(winner, None, evidence["matched_depth"], None)
    production["segment_memory_by_rank"][-1]["bitmap_domain"] += 1
    assert not confirms_execution(evidence, production)
    if direct:
        production = launch(winner, None, evidence["matched_depth"], None)
        if world == 1:
            production["segment_memory_by_rank"][0]["packet_transport"] = {"protocol": "unexpected-peer"}
        else:
            production["segment_memory_by_rank"][-1]["packet_transport"]["mixed_rank_action"] = False
        assert not confirms_execution(evidence, production)


@pytest.mark.parametrize("action", ("xor", "mixed-radix"))
def test_singleton_pull_needs_an_exercised_local_path_and_same_push_geometry(action):
    from multigpubfs.memory_admission import LOCAL_DIRECT_RANK_ARM, LOCAL_MIXED_PULL_ARM, LOCAL_XOR_PULL_ARM

    pull = LOCAL_XOR_PULL_ARM if action == "xor" else LOCAL_MIXED_PULL_ARM
    domain = 1 << 24
    geometry = dict(world=1, shards=1, batch=512, queue_capacity=4096, capacity=4096, state_bytes=8)
    rank = dict(dense_local_direct_rank=True, dense_local_direct_action="product" if action == "xor" else "mixed",
                bitmap_frontier="dense", resident_codec="dense-ranked-v1", bitmap_logical_owner=0,
                bitmap_owner_page=0, bitmap_domain=domain, bitmap_owner_rows=domain,
                remote_records_sent=0, admitted_batch=512)

    def launch(candidate, _target, depth, _deadline, *, changed_batch=False):
        active = candidate == pull
        observed = rank.copy()
        if active:
            observed.update(dense_pull_layers=2, dense_first_pull_depth=5, dense_pull_action=action,
                            dense_pull_exchange="local", dense_pull_peer_planes_per_rank=0,
                            dense_pull_peer_payload_received_bytes=0, dense_pull_exchange_workspace_bytes_per_rank=0)
            if changed_batch:
                observed["admitted_batch"] = 256
        return dict(_prefix_report(depth, 1.0 if active else 2.0), world=1,
                    rank_plans=[geometry], segment_memory_by_rank=[observed])

    def select(launch_arm):
        return choose_execution(
            _binary_graph(24), (LOCAL_DIRECT_RANK_ARM, pull), "balanced", monotonic() + 3,
            launch_arm, dense_domains={LOCAL_DIRECT_RANK_ARM: domain, pull: domain}, pilot_depth=14,
        )

    winner, evidence = select(launch)
    assert winner == pull and evidence["local_pull_comparison"] == {"control": LOCAL_DIRECT_RANK_ARM, "action": action}
    result = launch(pull, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, result)
    result["segment_memory_by_rank"][0]["dense_pull_peer_planes_per_rank"] = 1
    assert not confirms_execution(evidence, result)
    chosen, mismatched = select(lambda *args: launch(*args, changed_batch=True))
    assert chosen == LOCAL_DIRECT_RANK_ARM
    assert mismatched["local_pull_comparison"] == "CONTROL_GEOMETRY_UNVERIFIED"


@pytest.mark.parametrize("archive", [False, True])
def test_singleton_two_bit_receipt_confirms_storage_without_measured_speed(archive):
    from multigpubfs.memory_admission import DENSE_COLOR_ARM, dense_archive_layout

    domain = 3 ** 12
    plan = {"selected": DENSE_COLOR_ARM, "status": "ADMISSION_ONLY_UNVERIFIED",
            "speed_status": "UNVERIFIED", "dense_color_rank_domain": domain}
    rank = {
        "dense_local_direct_rank": True, "dense_local_direct_action": "mixed",
        "bitmap_frontier": "dense", "resident_codec": "dense-ranked-v1",
        "bitmap_logical_owner": 0, "bitmap_owner_page": 0, "bitmap_domain": domain,
        "bitmap_owner_rows": domain, "packet_transport": None, "remote_records_sent": 0,
        "remote_payload_transfers": 0, "frontier_workspace_bytes": 4096,
        "frontier_tile_index": {"prefix_layout": "flat", "capacity_tiles": 0},
        "bitmap_storage_bits_per_state": 2, "bitmap_storage_bytes": 8 * ((domain + 31) // 32),
    }
    report = {"status": "INCOMPLETE", "reason": "TIME_LIMIT", "layer_sizes": [1, 2, 3],
              "world": 1, "segment_memory_by_rank": [rank]}
    if archive:
        plan["requested_result_contract"] = "STATE_ARCHIVE"
        rank["dense_archive"] = dense_archive_layout(2, [domain])[0]
        report["graph_digest"] = "a" * 64
        identity = dict(schema=1, world=1, graph_digest=report["graph_digest"], state_width=2,
                        state_encoding="signed_int64_le_vectors", archive_status="INCOMPLETE",
                        completed_through_depth=2)
        locator = dict(identity, rank=0, rows=6, path="rank-0/states-all/manifest.json",
                       manifest="states-all/manifest.json", manifest_sha256="b" * 64,
                       states=dict(file="states.bin", bytes=96, sha256="c" * 64),
                       layers=dict(file="layers.jsonl", bytes=64, sha256="d" * 64))
        report["state_archive"] = dict(identity, manifest="state-archive.json", manifest_sha256="e" * 64,
                                       rows=6, layer_sizes=[1, 2, 3], ranks=[locator])

    assert not confirms_execution(plan, report)
    assert plan["production_dense_color_confirmed"] is True
    assert plan["speed_status"] == "UNVERIFIED"
    if archive:
        assert plan["production_archive_prefix_confirmed"] is True
        allocation = rank.pop("dense_archive")
        assert not confirms_execution(plan, report)
        assert plan["production_archive_prefix_confirmed"] is False
        rank["dense_archive"] = allocation

    rank["remote_payload_transfers"] = 1
    assert not confirms_execution(plan, report)
    assert plan["production_dense_color_confirmed"] is False


def test_direct_owner_adaptation_requires_matching_decoder_and_exercised_swap():
    from multigpubfs.memory_admission import DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL

    domain = 1 << 20
    geometry = dict(world=3, shards=1, batch=512, capacity=8192, queue_capacity=2048, state_bytes=8)

    def launch(candidate, target, depth, deadline, *, migrate=True, pair=(0, 1)):
        adaptive = candidate == DENSE_DIRECT_OWNER_ARM
        migrated = adaptive and migrate
        owners = [1, 0, 2]
        if migrated:
            left, right = pair
            owners[left], owners[right] = owners[right], owners[left]
        owner_map = sorted(range(len(owners)), key=owners.__getitem__)
        ranks = []
        for owner in owners:
            packet = dict(protocol="nccl_compact_credit_v2", destination_rank_logical_owner=owner,
                          destination_local_rank_bytes=4, wire_record_bytes_per_row=4,
                          wire_state_bytes_per_row=0, product_rank_action=True, mixed_rank_action=True,
                          rank_prefilter_policy="off", rank_route_candidates=1000)
            rank = dict(bitmap_domain=domain, bitmap_logical_owner=owner, bitmap_owner_page=0,
                        product_route_generators=2, exact_exchange=True, packet_transport=packet,
                        bitmap_frontier="dense", resident_codec="dense-ranked-v1", admitted_batch=512,
                        dense_owner_adaptation_enabled=adaptive)
            if migrated:
                rank.update(dense_owner_migration_depths=[4], dense_owner_migrated_at=4,
                            dense_owner_map=owner_map, dense_owner_migration_pairs=[list(pair)])
            ranks.append(rank)
        return dict(_prefix_report(depth, 1.0 if adaptive else 2.0), world=len(owners),
                    rank_plans=[geometry] * len(owners), segment_memory_by_rank=ranks)

    def choose(launch_arm):
        pair = (DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_OWNER_ARM)
        return choose_execution(_binary_graph(), pair, "balanced", monotonic() + 3, launch_arm,
                                dense_domains=dict.fromkeys(pair, domain), pilot_depth=32)

    chosen, evidence = choose(launch)
    assert chosen == DENSE_DIRECT_OWNER_ARM
    assert evidence["dense_direct_owner_comparison"]["depths"] == [4]
    assert evidence["dense_direct_owner_comparison"]["pairs"] == [[0, 1]]
    production = launch(chosen, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    production["segment_memory_by_rank"][0]["packet_transport"]["destination_rank_logical_owner"] = 1
    assert not confirms_execution(evidence, production)
    assert evidence["production_direct_rank_confirmed"] is False
    different_pair = launch(chosen, None, evidence["matched_depth"], None, pair=(0, 2))
    assert not confirms_execution(evidence, different_pair)
    assert evidence["production_direct_rank_confirmed"] is True
    assert evidence["production_adaptation_confirmed"] is False
    selected, no_migration = choose(lambda *args: launch(*args, migrate=False))
    assert selected == DENSE_DIRECT_OWNER_CONTROL
    assert no_migration["dense_direct_owner_comparison"] == "MIGRATION_NOT_EXERCISED"


def _joint_dense_report(candidate, depth=16, proof="active"):
    from multigpubfs.memory_admission import DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL

    active = candidate == DENSE_DIRECT_JOINT_ARM
    delegated = candidate in (DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL)
    migrated = active and proof != "dormant"
    domain, world = 3**11, 2
    durations = [1 / 16] * (depth - 1) + [0.25 if active else 0.5 if delegated else 1.0]
    if active and proof == "whole-loss":
        durations[0] += 3
    report = _prefix_report(depth, sum(durations))
    report["layer_committed_seconds"] = list(accumulate(durations, initial=0))
    plans = [dict(world=world, shards=1, batch=512, queue_capacity=16384,
                  capacity=8192, state_bytes=1) for _ in range(world)]
    owners = [1, 0] if migrated else [0, 1]
    ranks = []
    for physical, owner in enumerate(owners):
        packet = dict(protocol="nccl_compact_credit_v2", wire_record_bytes_per_row=4,
                      wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                      destination_rank_logical_owner=owner, tx_exchange_slots=3, rx_exchange_slots=3,
                      producer_slots=2, producer_rows=512, tx_pack_stream_separate=True,
                      rx_unpack_stream_separate=True, adjacent_rank_action=False,
                      product_rank_action=True, mixed_rank_action=True, rank_prefilter_policy="off",
                      rank_prefilter_enabled=False, rank_route_candidates=1000)
        rank = dict(exact_exchange=True, resident_codec="dense-ranked-v1", bitmap_frontier="dense",
                    bitmap_domain=domain, bitmap_owner_page=0, bitmap_owner_layout="cyclic",
                    bitmap_logical_owner=owner, bitmap_owner_rows=(domain + world - 1 - owner) // world,
                    admitted_batch=512, product_route_generators=2,
                    frontier_tile_index={"prefix_layout": "flat"}, packet_transport=packet,
                    dense_owner_adaptation_enabled=active)
        if delegated:
            sent, received = (8, 0) if physical == 0 else (0, 8)
            rank.update(generation_parent_format="dense-local-rank-u64", generation_parent_row_bytes=8,
                        generation_staging_rows=16, generation_staging_bytes=136,
                        generation_transfer_depth_limit=65, generation_delegated_parents_sent=sent,
                        generation_delegated_parents_received=received,
                        generation_parent_payload_bytes_sent=sent * 8,
                        generation_parent_payload_bytes_received=received * 8,
                        generation_first_delegated_depth=depth - 1 if received else None,
                        generation_committed_transfers=[[depth - 1, dict(source=0, helper=1, rows=8)]])
        if active:
            rank.update(dense_owner_adaptation_cost_model="exposed-source-tail-v1",
                        dense_joint_adaptation_model="one-layer-whole-owner-heuristic-v1",
                        dense_joint_adaptation_status="OWNER_MIGRATION_SELECTED" if migrated else "FIXED_VISITED_RETAINED",
                        dense_joint_adaptation_depth=depth - 1, dense_joint_delegation_max_model_saving_ns=100)
            if migrated:
                rank.update(dense_owner_migrated_at=depth - 1, dense_owner_migration_depths=[depth - 1],
                            dense_owner_migration_pairs=[[0, 1]], dense_owner_map=[1, 0])
        ranks.append(rank)
    if active:
        if proof == "foreign-geometry":
            plans[-1]["shards"] = 2
        elif proof == "wrong-decoder":
            ranks[-1]["packet_transport"]["destination_rank_logical_owner"] = 1 - owners[-1]
        elif proof == "missing-peer":
            ranks[-1]["generation_committed_transfers"] = []
        elif proof == "missing-model":
            ranks[-1].pop("dense_joint_adaptation_model")
        elif proof in ("incomplete", "forced"):
            ranks[-1]["dense_joint_adaptation_status"] = (
                "INCOMPLETE_OBSERVATIONS" if proof == "incomplete" else "FORCED_OWNER_MIGRATION")
        elif proof == "producer-policy":
            ranks[-1]["dense_owner_adaptation_cost_model"] = "producer-eight-layer-v1"
    return dict(report, world=world, rank_plans=plans, segment_memory_by_rank=ranks)


@pytest.mark.parametrize("blocked", [None, "archive", "capability", "capacity", "pull", "map", "xor",
                                     "owner-override", "generation-override", "producer-override"])
def test_joint_catalog_keeps_supported_direct_controls_and_explicit_settings(blocked):
    from dataclasses import replace
    from multigpubfs.memory_admission import (
        DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_OWNER_ARM,
        DENSE_DIRECT_OWNER_CONTROL, TraversalMemory, ranked_dense_arms,
    )

    graph = (GraphDefinition.permutation([[1, 0]], [0, 1]) if blocked == "xor" else
             GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2]))
    domain = 2 if blocked == "xor" else 6
    capabilities = dict.fromkeys(("bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
                                 "bitmap_dense_owner_adaptation_v1", "bitmap_dense_direct_owner_adaptation_v1",
                                 "bitmap_dense_generation_transfer_v1", "segmented_packet_transport_v1"), True)
    memory = TraversalMemory("permutation_bitmap", "atomic", "DENSE", {
        "bitmap_frontier": "dense", "bitmap_pack4": False, "bitmap_owner_layout": "cyclic",
        "transport": "compact",
    })
    env = {}
    if blocked == "capability":
        capabilities["bitmap_dense_generation_transfer_v1"] = False
    elif blocked == "capacity":
        memory = replace(memory, launch_options=dict(memory.launch_options, capacity=8192))
    elif blocked == "map":
        memory = replace(memory, launch_options=dict(memory.launch_options, _owner_layout_plan={"layout": "cyclic"}))
    elif blocked == "pull":
        env["MGBFS_DENSE_XOR_PULL"] = "auto"
    elif blocked in ("owner-override", "generation-override", "producer-override"):
        key, value = {"owner-override": ("MGBFS_SEGMENT_DENSE_OWNER_ADAPT", "0"),
                      "generation-override": ("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS", "0"),
                      "producer-override": ("MGBFS_SEGMENT_DENSE_OWNER_POLICY", "producer")}[blocked]
        env[key] = value
    arms = ranked_dense_arms(graph, memory, domain, capabilities, env, compact_allowed=True,
                             save_all_states=blocked == "archive", world=2)
    if blocked is not None:
        assert DENSE_DIRECT_JOINT_ARM not in arms and DENSE_DIRECT_JOINT_CONTROL not in arms
        return
    assert {DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL} <= set(arms)
    control, adaptive = (arms[key] for key in (DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_JOINT_ARM))
    options, settings = control.memory.compile_launch({})
    assert options == adaptive.memory.launch_options == dict(memory.launch_options, shards=1)
    assert control.domain == adaptive.domain == domain
    assert settings == {"MGBFS_DENSE_PRODUCT_RANK": "1", "MGBFS_DENSE_XOR_PULL": "0",
                        "MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "0", "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto"}
    assert adaptive.memory.compile_launch({}) == (
        options, dict(settings, MGBFS_SEGMENT_DENSE_OWNER_ADAPT="1"))


@pytest.mark.parametrize("case", ["clear", "saturated", "small-gain", "high-startup", "whole-loss", "gain-elsewhere",
                                   "close", "unmatched-queue", "no-removal"])
def test_external_product_screen_preserves_filter_and_saturated_delegation_controls(monkeypatch, case):
    from multigpubfs import execution_selection as es
    from multigpubfs.distributed_launch import _measured_counts_trial

    default, plain = "balanced_default", "ranked_dense"
    control, filtered = "ranked_dense_product", "ranked_dense_product_prefilter"
    push, pull, delegation = es._MIXED_PUSH_ARM, es._MIXED_PULL_ARM, es.DENSE_GENERATION_ARM
    joint = [es.DENSE_DIRECT_OWNER_CONTROL, es.DENSE_DIRECT_JOINT_CONTROL, es.DENSE_DIRECT_JOINT_ARM]
    candidates = [default, plain, control, delegation, filtered, push, pull, *joint]
    domains = dict.fromkeys(candidates[1:], 3 ** 11)
    times = {push: 4.14, control: 4.16, delegation: 4.17 if case == "whole-loss" else 3.92 if case == "saturated" else 4.07, pull: 4.13,
             filtered: 4.06 if case == "close" else 3.67}
    calls = []
    clock = [0.]
    monkeypatch.setattr(es, "monotonic", lambda: clock[0])

    class OrdinaryReference(Exception):
        pass

    def launch(key, target, depth, end):
        calls.append(key)
        if key == default:
            raise OrdinaryReference
        seconds = times.get(key, 4.2)
        clock[0] += (1.5 if case == "high-startup" else 0.45) + seconds
        report = _joint_dense_report(es.DENSE_DIRECT_JOINT_CONTROL if key == delegation else key, proof="dormant")
        report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED", bfs_seconds=seconds,
                      external_trial=len(calls) - 1, layer_committed_seconds=[seconds * i / 16 for i in range(17)])
        if key == delegation and case == "gain-elsewhere":
            # The full run is faster, but both saturated layers are slower.
            report["layer_committed_seconds"][14:16] = [seconds - 0.60, seconds - 0.30]
        for owner, rank in enumerate(report["segment_memory_by_rank"]):
            rank["actual_queue_capacity"] = 16384
            if key == filtered:
                removed = 0 if case == "no-removal" else 64
                if case == "unmatched-queue" and owner:
                    rank["actual_queue_capacity"] //= 2
                rank["packet_transport"].update(
                    rank_prefilter_policy="auto", rank_prefilter_removed_remote_rows=removed,
                    rank_prefilter_auto=dict(first_committed_policy_depth=6, committed_policy_removed_rows=removed,
                                             first_committed_policy_removal_depth=7 if removed else None))
            if key == delegation and case in ("saturated", "small-gain", "high-startup", "whole-loss", "gain-elsewhere"):
                sent, received = (32, 0) if not owner else (0, 32)
                rank.update(generation_first_delegated_depth=14 if owner else None,
                            generation_delegated_parents_sent=sent, generation_delegated_parents_received=received,
                            generation_parent_payload_bytes_sent=8 * sent, generation_parent_payload_bytes_received=8 * received,
                            generation_committed_transfers=[[i, dict(source=0, helper=1, rows=16)] for i in (14, 15)])
        return report

    def choose():
        return choose_execution(_binary_graph(16), candidates, "balanced", 110, launch,
                                dense_domains=domains, adaptive_layout_screen=True, capture_counts=lambda *_: False)

    group = [push, control, delegation, pull, filtered]
    if case not in ("clear", "saturated", "small-gain", "high-startup", "whole-loss", "gain-elsewhere"):
        with pytest.raises(OrdinaryReference):
            choose()
        assert calls == [*group, default]
        return
    winner, evidence = choose()
    assert winner == filtered and evidence["status"] == "MEASURED" and evidence["scope"] == "FULL_BFS"
    assert evidence["rank_prefilter_comparison"]["first_filtered_depth"] == 7
    assert evidence["unmeasured_baseline"] == dict(candidate=default, reason="DEFERRED_BY_DIRECT_COMPARISON")
    assert _measured_counts_trial(evidence, filtered, calls.index(filtered)) is not None
    if case in ("saturated", "small-gain"):
        assert calls == [*group, *joint]
        assert evidence["screening"]["joint_delegation_probe"]["source_depths"] == [14, 15]
    else:
        assert calls == group and evidence["final_round_skipped"] == "COMPLETE_DIRECT_FILTER_LEAD"
        assert evidence["screening_deferred_candidates"] == [default, plain, *joint]
        if case != "clear":
            deferred = evidence["joint_delegation_deferred"]
            assert deferred["reason"] == ("JOINT_STARTUP_EXCEEDS_REMAINING_WORK" if case == "high-startup" else "MATCHED_CONTROL_FASTER_OR_EQUAL" if case == "whole-loss"
                                          else "DELEGATION_LAYER_GAIN_UNVERIFIED")
            assert deferred["trigger"]["source_depths"] == [14, 15]
            assert "joint_delegation_probe" not in evidence


def test_joint_probe_needs_persistent_saturation_and_room_for_both_controls():
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import (
        DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_OWNER_CONTROL, DENSE_GENERATION_ARM,
    )

    group = [DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_JOINT_ARM]
    finalists = ["current", "ranked_dense_product", "late"]
    order = [*finalists, DENSE_GENERATION_ARM, *group]
    controls = selection._comparison_controls(order)
    attempt = dict(candidate=DENSE_GENERATION_ARM, scope="FULL_BFS", layer_sizes=[1, 2, 5000, 5000, 1],
                   dense_generation_shape=[dict(layout="cyclic", action="mixed-radix")] * 2,
                   generation_staging_rows_by_rank=[512, 1024])
    screening = dict(attempts=[attempt], screening_deferred_candidates=["late", *group])

    def probe(rows, slots=4, available=order):
        attempt["generation_transfers"] = dict(limit=65, rows=rows)
        return selection._joint_delegation_probe(screening, available, finalists, controls, set(finalists[:2]), slots)

    rows = [[2, 0, 1, 512], [3, 0, 1, 512]]
    scheduled, evidence = probe(rows)
    assert scheduled == [*finalists[:2], *group, "late"]
    assert evidence["source_depths"] == [2, 3] and evidence["model_status"] == "SCHEDULING_ONLY"
    assert probe(rows, slots=3) is None
    assert probe(rows, available=[k for k in order if k != DENSE_DIRECT_OWNER_CONTROL]) is None
    assert probe([rows[0], [3, 1, 0, 512]]) is None
    assert probe([rows[0], [3, 0, 1, 511]]) is None
    assert probe([]) is None


@pytest.mark.parametrize("proof", ["active", "dormant", "foreign-geometry", "wrong-decoder", "missing-peer",
                                   "missing-model", "incomplete", "forced", "producer-policy", "whole-loss"])
@pytest.mark.parametrize("model", ["one-layer-whole-owner-heuristic-v1", "one-layer-whole-owner-bottleneck-bound-v2"])
def test_joint_public_selection_requires_actual_joint_work_and_matched_delegation(proof, model):
    from copy import deepcopy
    from multigpubfs.memory_admission import (
        DENSE_DIRECT_JOINT_ARM, DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_OWNER_CONTROL,
    )

    candidates = (DENSE_DIRECT_OWNER_CONTROL, DENSE_DIRECT_JOINT_CONTROL, DENSE_DIRECT_JOINT_ARM)
    def report(candidate, depth=16, proof="active"):
        result = _joint_dense_report(candidate, depth, proof)
        for rank in result["segment_memory_by_rank"]:
            if "dense_joint_adaptation_model" in rank:
                rank["dense_joint_adaptation_model"] = model
        return result

    chosen, evidence = choose_execution(
        _binary_graph(), candidates, "balanced", monotonic() + 3,
        lambda candidate, _target, depth, _deadline: report(candidate, depth, proof),
        dense_domains=dict.fromkeys(candidates, 3**11), pilot_depth=16,
    )
    assert chosen == (DENSE_DIRECT_JOINT_ARM if proof == "active" else DENSE_DIRECT_JOINT_CONTROL)
    assert isinstance(evidence["dense_direct_joint_delegation_comparison"], dict)
    if proof != "active":
        assert not isinstance(evidence.get("dense_direct_joint_comparison"), dict)
        return
    assert evidence["dense_direct_joint_comparison"]["pairs"] == [[0, 1]]
    assert evidence["dense_direct_joint_comparison"]["policy"]["dense_joint_adaptation_depth"] == 15
    assert confirms_execution(evidence, report(chosen))
    assert evidence["production_adaptation_confirmed"] is True
    for mismatch in ("dormant", "foreign-geometry", "wrong-decoder", "missing-peer", "incomplete"):
        changed = deepcopy(evidence)
        assert not confirms_execution(changed, report(chosen, proof=mismatch))
        assert changed["production_adaptation_confirmed"] is False
    changed = deepcopy(evidence)
    different = report(chosen)
    alternate = "one-layer-whole-owner-bottleneck-bound-v2" if model.endswith("v1") else "one-layer-whole-owner-heuristic-v1"
    for rank in different["segment_memory_by_rank"]:
        rank["dense_joint_adaptation_model"] = alternate
    assert not confirms_execution(changed, different)
    assert changed["production_adaptation_confirmed"] is False


@pytest.mark.parametrize("control_layout,sequential,expected", [
    ("flat", 4, "ranked_dense_grouped"),
    ("flat", 0, "ranked_dense"),
    ("grouped", 4, "ranked_dense"),
])
def test_grouped_dense_prefix_requires_distinct_realized_layout_and_scan(control_layout, sequential, expected):
    def index(layout):
        return {"prefix_layout": layout, "capacity_tiles": 2048,
                "prefix_bytes": 2_000_000 if layout == "flat" else 500_000,
                "scan_workspace_bytes": 1024, "sequential_layers": sequential}

    def launch(candidate, target, depth, phase_end):
        grouped = candidate == "ranked_dense_grouped"
        report = _prefix_report(depth, 1.0 if grouped else 2.0)
        report["segment_memory_by_rank"] = [{
            "admitted_batch": 64, "frontier_tile_index": index("grouped" if grouped else control_layout),
        }]
        report["rank_plans"] = [{
            "world": 1, "shards": 1, "batch": 64, "queue_capacity": 64, "capacity": 0, "state_bytes": 16,
        }]
        return report

    candidates = ("ranked_dense", "ranked_dense_grouped")
    winner, evidence = choose_execution(_binary_graph(), candidates, "balanced", monotonic() + 3, launch)
    assert winner == expected
    if winner == "ranked_dense_grouped":
        production = launch(winner, None, evidence["matched_depth"], None)
        assert confirms_execution(evidence, production)
        production["segment_memory_by_rank"][0]["frontier_tile_index"] = index("flat")
        assert not confirms_execution(evidence, production)
        assert evidence["production_dense_prefix_confirmed"] is False



def test_cyclic_phase_two_bit_capacity_recipe_binds_all_axes_and_preserves_unverified_speed():
    from multigpubfs.memory_admission import DENSE_COORDINATE_RECIPES, DENSE_CYCLIC_PHASE_ARM

    color = f"{DENSE_CYCLIC_PHASE_ARM}_colors"
    control = DENSE_COORDINATE_RECIPES[color].control
    domain = 1 << 24
    recipe = dict(DENSE_COORDINATE_RECIPES[color].evidence(), logical_owners=[0, 1])
    excluded = {control: {"status": "CAPACITY_SCREEN_REFUSED",
                          "reason": "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM"}}

    def launch(key, _target, depth, _deadline):
        report = _prefix_report(depth, 1.0 if key == color else 2.0)
        if key != color:
            return report
        ranks = _mixed_pull_ranks(domain)
        for rank in ranks:
            rows = rank["bitmap_owner_rows"]
            rank.update(bitmap_coordinate_codec=recipe["coordinate_codec"], bitmap_storage_bits_per_state=2,
                        bitmap_storage_bytes=8 * ((rows + 31) // 32), frontier_workspace_bytes=4096,
                        remote_payload_transfers=0)
            rank["frontier_tile_index"]["capacity_tiles"] = 0
        report.update(world=2, segment_memory_by_rank=ranks)
        return report

    winner, evidence = choose_execution(
        _binary_graph(), ("base", color), "balanced", monotonic() + 3, launch,
        dense_domains={color: domain}, dense_recipes={color: recipe}, excluded=excluded,
    )
    assert winner == color and evidence["status"] == "MEASURED", evidence
    comparison = f"{DENSE_CYCLIC_PHASE_ARM}_color_comparison"
    assert evidence[comparison]["status"] == "CONTROL_CAPACITY_REFUSED"
    production = launch(color, None, evidence["matched_depth"], None)
    assert confirms_execution(evidence, production)
    assert evidence["production_dense_color_confirmed"] is True
    production["segment_memory_by_rank"][1]["bitmap_storage_bits_per_state"] = 3
    assert not confirms_execution(evidence, production)
    assert evidence["production_cyclic_phase_rank_confirmed"] is False
    production = launch(color, None, evidence["matched_depth"], None)
    evidence.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    assert not confirms_execution(evidence, production)  # No timing certificate from admission.
    assert evidence["production_cyclic_phase_rank_confirmed"] is True
    assert evidence["speed_status"] == "UNVERIFIED"


@pytest.mark.parametrize("issue", [None, "no-stamps", "different-batch", "different-generation",
                                   "different-canonical", "contradictory-native", "no-control"])
def test_affine_layout_requires_actual_same_generation_canonical_measurement(issue):
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import AFFINE_COORDINATES, AFFINE_LAYOUT_COORDINATES

    canonical = next(codec.candidate for codec in AFFINE_COORDINATES if codec.worker_value == "matrix")
    changed = next(codec.candidate for codec in AFFINE_LAYOUT_COORDINATES if codec.worker_value == "matrix")
    certificate = {"domain": 1 << 24, "adapter": "matrix-left-gx"}
    geometry = [dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=4096, state_bytes=8)] * 2
    sizes = _layers(18)
    rows = [dict(candidate=key, scope="MATCHED_PREFIX", last_depth=18, layer_sizes=sizes,
                 states=sum(sizes), rank_geometry=geometry, admitted_batches=[512, 512],
                 native_seconds=seconds, commit_seconds=seconds,
                 cyclic_phase_rank={"generation": "materialized", "certificate": proof})
            for key, seconds, proof in (
                (canonical, 4.0, certificate), (changed, 2.0, {"layout": {"canonical": certificate}}))]
    recipes = {key: dict(generation="materialized", frontier_bits=3, logical_owners=[0, 1])
               for key in (canonical, changed)}
    evidence = {"status": "INCONCLUSIVE", "candidates": [canonical, changed], "dense_plan_recipes": recipes}
    stamps = {canonical: [i * 4.0 / 18 for i in range(19)], changed: [i * 2.0 / 18 for i in range(19)]}
    if issue == "no-stamps":
        stamps = {}
    elif issue == "different-batch":
        rows[1]["admitted_batches"] = [256, 256]
    elif issue == "different-generation":
        recipes[changed]["generation"] = "direct"
    elif issue == "different-canonical":
        rows[1]["cyclic_phase_rank"]["certificate"]["layout"]["canonical"] = {"domain": 123}
    elif issue == "contradictory-native":
        rows[1]["native_seconds"] = 5.0
    elif issue == "no-control":
        rows[0]["candidate"] = "unrelated"
    # A single cheap observation or a mismatched pair cannot cut off the screen.
    full = {row["candidate"]: dict(row, scope="FULL_BFS", wall_seconds=100.) for row in rows}
    full["base"] = dict(scope="FULL_BFS", layer_sizes=sizes, native_seconds=12., wall_seconds=100.)
    cost = selection._launch_dominated_layout(full, "base", changed, evidence, stamps)
    assert bool(cost) == (issue in (None, "contradictory-native"))
    if cost:
        assert cost["layout_timing_eligible"] == (issue is None)
    if issue is None:
        for field, value in (("scope", "MATCHED_PREFIX"), ("reused_full_pilot", True),
                             ("wall_seconds", 4.1), ("layer_sizes", sizes[:-1])):
            bad = dict(full, **{canonical: dict(full[canonical], **{field: value})})
            assert selection._launch_dominated_layout(bad, "base", changed, evidence, stamps) is None
    # An unfinished generic traversal can justify a bounded screen only
    # after an eligible complete run beats the measured lower bound.
    timed = dict(full, base=dict(scope="MATCHED_PREFIX", reason="DEADLINE",
                                 layer_sizes=sizes[:-2], commit_seconds=9.))
    dom = certificate["domain"]
    screened = dict(evidence, coordinate_rank_domains={canonical: dom, changed: dom})
    def stop(rows, floor=dom):
        return selection._launch_dominated_layout(rows, "base", changed, screened, stamps, domain_floor=floor)

    assert bool(stop(timed)) == (issue is None)
    if issue is None:
        assert not stop(timed, dom // 2)
        assert stop(dict(timed, base=dict(timed["base"], commit_seconds=2.5)))
        assert not stop(dict(timed, base=dict(timed["base"], commit_seconds=2.)))
        assert not stop(dict(timed, base=dict(timed["base"], commit_seconds=1.5)))
        # Even a small lead can justify a stop. A cheap launch in the same
        # cohort or a better existing option invalidates this argument.
        modest = dict(full, base=dict(full["base"], native_seconds=2.25, wall_seconds=4.25))
        assert stop(modest)["minimum_launch_seconds"] == 2.
        assert not stop(dict(modest, base=dict(modest["base"], wall_seconds=4.)))
        assert not stop(dict(modest, base=dict(modest["base"], native_seconds=1.75)))
        assert not stop(dict(timed, base=dict(timed["base"], commit_seconds=None)))
        assert not stop(dict(timed, base=dict(timed["base"], layer_sizes=[1, 99])))
        assert not stop(dict(timed, **{changed: dict(timed[changed], wall_seconds=2.1)}))
    winner, result = selection._choose_measured("balanced", rows, evidence, stamps)
    assert winner == (changed if issue is None else rows[0]["candidate"])
    comparison = result["coordinate_layout_comparisons"][changed]
    if issue is None:
        assert comparison["control"] == canonical
        assert comparison["actual_generation"] == "MATERIALIZED_AFFINE_PUSH"
        assert comparison["model_target"] == "XOR_PULL_SOURCE_GROUPS"
        assert comparison["timing_basis"] == "post_start_commit_seconds"
    else:
        assert isinstance(comparison, str)
    assert not selection.admission_only_execution_eligible(changed)


def test_affine_layout_production_binds_all_rank_certificate_request_and_generation():
    from dataclasses import replace
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import AFFINE_LAYOUT_COORDINATES, coordinate_dense_recipes

    codec = next(codec for codec in AFFINE_LAYOUT_COORDINATES if codec.worker_value == "matrix")
    domain = 1 << 24
    certificate = {"prime": 2, "domain": domain, "layout": {"schema": 1, "canonical_digest": "c" * 64}}
    recipe = replace(coordinate_dense_recipes(codec)[f"{codec.candidate}_materialized"],
                     certificate=certificate, request="{\"schema\":1}", logical_owners=(0, 1)).evidence()
    rows = domain // 2
    ranks = [dict(bitmap_domain=domain, bitmap_coordinate_codec=codec.receipt_codec,
                  bitmap_affine_coordinates=certificate, bitmap_logical_owner=owner,
                  bitmap_owner_rows=rows, bitmap_storage_bits_per_state=3,
                  bitmap_storage_bytes=24 * ((rows + 63) // 64)) for owner in range(2)]
    report = dict(world=2, segment_memory_by_rank=ranks)
    assert selection._coordinate_recipe_evidence(report, domain, recipe) is not None
    ranks[-1] = dict(ranks[-1], bitmap_affine_coordinates=dict(certificate, prime=True))
    assert selection._coordinate_recipe_evidence(report, domain, recipe) is None
    ranks[-1] = dict(ranks[0], bitmap_logical_owner=1)
    assert selection._coordinate_recipe_evidence(report, domain, dict(recipe, coordinate_request_digest=None)) is None
    assert selection._coordinate_recipe_evidence(report, domain, dict(recipe, coordinate_control="unrelated")) is None
    assert selection._coordinate_recipe_evidence(report, domain, dict(recipe, generation="direct")) is None


@pytest.mark.parametrize("prime", [3, 5])
def test_coordinate_sparse_recipe_binds_executed_program_on_every_rank(prime):
    from copy import deepcopy
    from dataclasses import replace
    from multigpubfs import execution_selection as selection
    from multigpubfs import memory_admission as policy

    width = 3
    identity = [[int(i == j) for j in range(width)] for i in range(width)]
    matrix = deepcopy(identity)
    matrix[0][1] = prime - 1
    domain = prime ** width
    certificate = dict(prime=prime, basis=identity, move_linear=[matrix],
                       move_deltas=[[1, 0, 0]], domain=domain)
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    recipe = replace(policy.coordinate_dense_recipes(codec)[f"{codec.candidate}_sparse"],
                     certificate=certificate, operator_certificate=policy.affine_sparse_program(certificate),
                     logical_owners=(0, 1)).evidence()
    ranks = _mixed_pull_ranks(domain, moves=1)
    for owner, rank in enumerate(ranks):
        rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=certificate,
                    bitmap_affine_sparse_generation=recipe["generation_operator"]["certificate"],
                    bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24,
                    bitmap_owner_rows=domain // 2 + int(owner < domain % 2))
    report = dict(world=2, segment_memory_by_rank=ranks)
    observed = selection._coordinate_recipe_evidence(report, domain, recipe)
    assert observed is not None and observed["generation"] == "compact-mixed"
    assert observed["generation_operator"]["certificate"]["mode"] == "prime-delta-rows-v1"
    for issue in ("missing", "wrong-mode", "boolean-schema", "wrong-action", "wrong-label-count"):
        changed = deepcopy(report)
        last = changed["segment_memory_by_rank"][-1]
        if issue == "missing":
            last.pop("bitmap_affine_sparse_generation")
        elif issue == "wrong-mode":
            last["bitmap_affine_sparse_generation"]["mode"] = "tagged-affine-v1"
        elif issue == "boolean-schema":
            last["bitmap_affine_sparse_generation"]["schema"] = True
        elif issue == "wrong-action":
            last["packet_transport"]["mixed_rank_action"] = False
        else:
            last["product_route_generators"] = 2
        assert selection._coordinate_recipe_evidence(changed, domain, recipe) is None, issue
    assert selection._coordinate_recipe_evidence(report, domain, dict(recipe, generation="materialized")) is None
    forged = deepcopy(recipe)
    forged["generation_operator"]["receipt_field"] = "bitmap_affine_binary_generation"
    assert selection._coordinate_recipe_evidence(report, domain, forged) is None


@pytest.mark.parametrize("mode", ["xor", "sparse", "tagged"])
def test_coordinate_binary_recipe_binds_actual_generation_on_every_rank(mode):
    from copy import deepcopy
    from dataclasses import replace
    from multigpubfs import execution_selection as selection
    from multigpubfs import memory_admission as policy

    width = 1 if mode == "tagged" else 3
    matrix = [[int(i == j) for j in range(width)] for i in range(width)]
    if mode == "sparse":
        matrix[0][1] = 1
    elif mode == "tagged":
        matrix[0][0] = 0
    domain = 1 << width
    certificate = dict(prime=2, basis=[[int(i == j) for j in range(width)] for i in range(width)],
                       move_linear=[matrix], move_deltas=[[1] + [0] * (width - 1)], domain=domain)
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    recipe = replace(policy.coordinate_dense_recipes(codec)[f"{codec.candidate}_binary"],
                     certificate=certificate, operator_certificate=policy.affine_binary_program(certificate),
                     logical_owners=(0, 1)).evidence()
    ranks = _mixed_pull_ranks(domain, moves=1)
    for rank in ranks:
        rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=certificate,
                    bitmap_affine_binary_generation=recipe["generation_operator"]["certificate"],
                    bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24)
        rank["packet_transport"]["mixed_rank_action"] = mode != "xor"
    report = dict(world=2, segment_memory_by_rank=ranks)
    observed = selection._coordinate_recipe_evidence(report, domain, recipe)
    assert observed is not None
    assert observed["generation"] == ("compact-xor" if mode == "xor" else "compact-mixed")
    assert observed["generation_operator"]["certificate"]["mode"] == {
        "xor": "xor-masks-v1", "sparse": "binary-delta-rows-v1", "tagged": "tagged-affine-v1"}[mode]
    for issue in ("different-mode", "boolean-schema", "wrong-action", "wrong-label-count"):
        changed = deepcopy(report)
        last = changed["segment_memory_by_rank"][-1]
        if issue == "different-mode":
            last["bitmap_affine_binary_generation"]["mode"] = "not-the-executed-program"
        elif issue == "boolean-schema":
            last["bitmap_affine_binary_generation"]["schema"] = True
        elif issue == "wrong-action":
            last["packet_transport"]["mixed_rank_action"] = mode == "xor"
        else:
            last["product_route_generators"] = 2
        assert selection._coordinate_recipe_evidence(changed, domain, recipe) is None, issue
    assert selection._coordinate_recipe_evidence(report, domain, dict(recipe, generation="materialized")) is None
    altered = deepcopy(recipe)
    altered["generation_operator"]["certificate"]["schema"] = True
    assert selection._coordinate_recipe_evidence(report, domain, altered) is None


@pytest.mark.parametrize("preset,fault", [("balanced", None), ("maxmemory", None),
                                           ("balanced", "no-pull"), ("balanced", "different-batch")])
def test_compiled_coordinate_binary_pull_requires_executed_policy_and_its_push_control(preset, fault):
    from dataclasses import replace
    from multigpubfs import memory_admission as policy

    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    push, pull = f"{codec.candidate}_binary", f"{codec.candidate}_binary_pull"
    domain, width = 1 << 22, 22
    matrix = [[int(i == j) for j in range(width)] for i in range(width)]
    certificate = dict(prime=2, basis=matrix, move_linear=[matrix, matrix],
                       move_deltas=[[int(j == i) for j in range(width)] for i in range(2)], domain=domain)
    program = policy.affine_binary_program(certificate)
    recipes = {key: replace(template, certificate=certificate, operator_certificate=program,
                            logical_owners=(0, 1)).evidence()
               for key, template in policy.coordinate_dense_recipes(codec).items() if key in (push, pull)}
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=8)

    def launch(candidate, _target, depth, _deadline):
        is_pull = candidate == pull
        seconds = 2.5 if candidate == "current" else (2.0 if preset == "maxmemory" else 0.5) if is_pull else 1.0
        report = _prefix_report(depth, seconds, [(2 if is_pull else 4) << 30] * 2)
        if candidate == "current":
            return report
        ranks = _mixed_pull_ranks(domain, batch=256 if is_pull and fault == "different-batch" else 512)
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=certificate,
                        bitmap_affine_binary_generation=program, bitmap_storage_bits_per_state=3,
                        bitmap_storage_bytes=24 * ((domain // 2 + 63) // 64))
            rank["packet_transport"]["mixed_rank_action"] = False
            if is_pull and fault != "no-pull":
                rank.update(dense_first_pull_depth=1, dense_pull_layers=2, dense_pull_exchange="all_gather",
                            dense_pull_action="xor", dense_pull_peer_planes_per_rank=1,
                            dense_pull_exchange_workspace_bytes_per_rank=domain // 8)
        return dict(report, world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)

    selected, evidence = choose_execution(
        _binary_graph(), ("current", push, pull), preset, monotonic() + 3, launch,
        dense_domains={push: domain, pull: domain}, dense_recipes=recipes,
    )
    assert selected == (push if fault else pull)
    if fault:
        assert not isinstance(evidence.get("coordinate_pull_comparisons", {}).get(pull), dict)
    else:
        assert evidence["coordinate_pull_comparisons"][pull]["control"] == push
        production = launch(pull, None, evidence["matched_depth"] + 1, None)
        assert confirms_execution(evidence, production)
        production["segment_memory_by_rank"][-1]["bitmap_affine_binary_generation"] = dict(program, mode="tagged-affine-v1")
        assert not confirms_execution(evidence, production)


@pytest.mark.parametrize("fault", [None, "timed-prefix", "partial", "missing-push", "wrong-program"])
def test_completed_coordinate_pull_can_recover_timeout_without_a_speed_claim(fault):
    from dataclasses import replace
    from math import comb
    from multigpubfs import memory_admission as policy

    width = 16
    domain = 1 << width
    graph = GraphDefinition.permutation(
        [[i ^ int(i // 2 == bit) for i in range(2 * width)] for bit in range(width)], [0, 1] * width,
    )
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "cyclic")
    push, pull = f"{codec.candidate}_binary", f"{codec.candidate}_binary_pull"
    identity = [[int(i == j) for j in range(width)] for i in range(width)]
    certificate = dict(prime=2, basis=identity, move_linear=[identity] * width,
                       move_deltas=identity, domain=domain, full_reachable_orbit_certified=True)
    program = policy.affine_binary_program(certificate)
    recipes = {key: replace(template, certificate=certificate, operator_certificate=program,
                            logical_owners=(0, 1)).evidence()
               for key, template in policy.coordinate_dense_recipes(codec).items() if key in (push, pull)}
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=domain, state_bytes=8)
    sizes = [comb(width, depth) for depth in range(width + 1)]

    def launch(key, _target, depth, _deadline):
        if key == "current" and fault == "timed-prefix":
            return dict(status="INCOMPLETE", reason="DEADLINE", layer_sizes=sizes[:8],
                        layer_committed_seconds=list(range(8)))
        if key != pull:
            raise ProfileBudgetExpired("pilot deadline")
        ranks = _mixed_pull_ranks(domain, moves=width)
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=certificate,
                        bitmap_affine_binary_generation=program, bitmap_storage_bits_per_state=3,
                        bitmap_storage_bytes=24 * (domain // 128), actual_queue_capacity=4096,
                        dense_first_pull_depth=4, dense_pull_layers=2, dense_pull_exchange="all_gather",
                        dense_pull_action="xor", dense_pull_peer_planes_per_rank=1,
                        dense_pull_exchange_workspace_bytes_per_rank=domain // 8)
            rank["packet_transport"]["mixed_rank_action"] = False
        if fault == "wrong-program":
            ranks[-1].pop("bitmap_affine_binary_generation")
        partial = fault == "partial"
        return dict(status="INCOMPLETE" if partial else "COMPLETE",
                    reason="PROFILE_LAYER_LIMIT" if partial else "FRONTIER_EXHAUSTED",
                    layer_sizes=sizes[:depth + 1], bfs_seconds=1.0, world=2,
                    rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)

    candidates = ("current", pull) if fault == "missing-push" else ("current", push, pull)
    winner, evidence = choose_execution(
        graph, candidates, "balanced", monotonic() + 3, launch,
        dense_domains={push: domain, pull: domain}, dense_recipes=recipes,
        pilot_depth=10 if fault == "partial" else width + 1,
    )
    if fault not in (None, "timed-prefix"):
        assert winner == "current"
        return
    assert winner == pull and evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
    assert evidence["speed_status"] == "UNVERIFIED" and "compared_seconds" not in evidence
    assert evidence["unmeasured_pull_control"] == dict(candidate=push, reason="ProfileBudgetExpired")
    assert evidence["completed_candidate_layer_sizes"] == sizes
    production = launch(pull, None, width + 1, None)
    assert confirms_execution(evidence, production)
    assert evidence["production_direct_rank_confirmed"] and evidence["production_geometry_confirmed"]
    assert evidence["production_performance_status"] == "UNVERIFIED"
    production["segment_memory_by_rank"][-1]["actual_queue_capacity"] //= 2
    assert not confirms_execution(evidence, production)
    production["segment_memory_by_rank"][-1]["actual_queue_capacity"] *= 2
    production["segment_memory_by_rank"][-1].pop("bitmap_affine_binary_generation")
    assert not confirms_execution(evidence, production)


@pytest.mark.parametrize("canonical_grouped", [False, True])
def test_composed_layout_pull_preserves_both_controls_and_transitive_dependencies(canonical_grouped):
    from multigpubfs import execution_selection as selection
    from multigpubfs.memory_admission import AFFINE_LAYOUT_COORDINATES

    layout = AFFINE_LAYOUT_COORDINATES[0]
    original, changed = layout.canonical_candidate + "_binary", layout.candidate + "_binary"
    scalar, scalar_q = original + "_pull", changed + "_pull"
    grouped, grouped_q = scalar + "_grouped", scalar_q + "_grouped"
    plans = [original, scalar, changed, scalar_q, grouped_q]
    if canonical_grouped:
        plans.append(grouped)
    pool = ("current", *(f"filler{i}" for i in range(8)), *plans)
    deps = selection._comparison_controls(pool)
    assert set(deps[grouped_q]) == {scalar_q, grouped if canonical_grouped else scalar}
    assert set(selection._comparison_group(grouped_q, deps)) == set(plans)
    cohort = selection._screening_cohort(pool, len(plans) + 1, "balanced")
    assert set(cohort) == {"current", *plans}
    assert cohort[-1] == grouped_q
    assert selection.execution_trial_bound(pool, "balanced", set(plans)) >= 2 * len(plans)


@pytest.mark.parametrize("fastest", ["canonical", "layout", "grouped", "wrong-policy"])
def test_wide_binary_pull_completes_a_basis_comparison_when_push_times_out(monkeypatch, fastest):
    from dataclasses import replace
    from math import comb
    from multigpubfs import execution_selection as selection, memory_admission as policy

    # Independent involutions. The high tag makes each original (peer,tile)
    # distinct. Undoing that invertible shear creates shared source tiles.
    bits = 16
    domain = 1 << bits
    tags = [0, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14]
    masks = [(1 << i) ^ (tags[i - 1] << 12 if 1 <= i < 12 else 0) for i in range(bits)]
    graph = GraphDefinition.permutation(
        [[i ^ ((mask >> (i // 2)) & 1) for i in range(2 * bits)] for mask in masks], [0, 1] * bits,
    )
    sizes = [comb(bits, i) for i in range(bits + 1)]
    identity = [[int(i == j) for j in range(bits)] for i in range(bits)]
    moves = [[(mask >> i) & 1 for i in range(bits)] for mask in masks]
    certificate = dict(prime=2, basis=identity, move_linear=[identity] * bits, move_deltas=moves,
                       domain=domain, full_reachable_orbit_certified=True)
    changed = dict(certificate, basis=moves, move_deltas=identity, layout={"schema": 1, "canonical": certificate})
    assert policy.affine_binary_pull_groups(certificate, 2) is None
    grouping = policy.affine_binary_pull_groups(changed, 2)
    assert grouping[0] < grouping[1]
    codec = next(c for c in policy.AFFINE_LAYOUT_COORDINATES if c.worker_value == "cyclic")
    push, push_q = codec.canonical_candidate + "_binary", codec.candidate + "_binary"
    scalar, scalar_q, grouped = push + "_pull", push_q + "_pull", push_q + "_pull_grouped"
    recipes = {}
    for key in (push, scalar, push_q, scalar_q, grouped):
        proof = changed if key in (push_q, scalar_q, grouped) else certificate
        program = policy.affine_binary_program(proof)
        recipes[key] = replace(policy.DENSE_COORDINATE_RECIPES[key], certificate=proof, request="bound",
                               operator_certificate=program, logical_owners=(0, 1),
                               pull_grouping=grouping if key == grouped else None).evidence()

    geometry = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=domain, state_bytes=8)
    clock, calls = [0.0], []
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])
    seconds = {scalar: 10., scalar_q: 11. if fastest == "canonical" else 9.,
               grouped: 8. if fastest in ("grouped", "wrong-policy") else 12.}

    def report(key):
        ranks = _mixed_pull_ranks(domain, moves=bits)
        recipe = recipes[key]
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=recipe["coordinate_codec"],
                        bitmap_affine_coordinates=recipe["coordinate_certificate"],
                        bitmap_affine_binary_generation=recipe["generation_operator"]["certificate"],
                        bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24 * (domain // 128),
                        legacy_plan_capacity_is_not_the_segment_limit=True, capacity_limit_is_hard=True,
                        capacity_limit_per_rank=None, segment_strategy="atomic", batch_recoveries=0,
                        device_total_bytes=12 << 30, reserve_bytes=2 << 30, storage_budget_bytes=8 << 30,
                        rows_per_bank=domain // 2, bitmap_bytes=domain // 16, frontier_bitmap_bytes=domain // 8,
                        frontier_workspace_bytes=16384, queues_allocated_bytes=1 << 20,
                        transport_allocated_bytes=2 << 20, transport_device_peak_bytes=(2 << 20) + 24,
                        segment_counter_allocated_bytes=24, storage_allocated_bytes=24, owner_lanes=1,
                        owner_spill_allocated_bytes=65536, owner_control_allocated_bytes=16,
                        batch_route_scratch_bytes=131072,
                        actual_queue_capacity=4096, dense_first_pull_depth=5, dense_pull_layers=3,
                        dense_pull_exchange="all_gather", dense_pull_action="xor",
                        dense_pull_peer_planes_per_rank=1, dense_pull_exchange_workspace_bytes_per_rank=domain // 8)
            rank["packet_transport"]["mixed_rank_action"] = False
            if key == grouped:
                rank.update(dense_xor_pull_grouped_active=True, dense_xor_pull_grouping=list(grouping))
                if fastest == "wrong-policy":
                    rank["dense_pull_layers"] = 2
        return dict(status="COMPLETE", reason="FRONTIER_EXHAUSTED", layer_sizes=sizes,
                    bfs_seconds=seconds[key], world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks,
                    layer_committed_seconds=[i * seconds[key] / bits for i in range(bits + 1)])

    def launch(key, _target, _depth, end):
        calls.append(key)
        assert end <= 110
        if key not in seconds or clock[0] + seconds[key] + 2.5 > end:
            clock[0] = end
            raise ProfileBudgetExpired("pilot deadline")
        clock[0] += seconds[key] + 2.5
        return report(key)

    candidates = ("current", *(f"other{i}" for i in range(9)), *recipes)
    winner, evidence = choose_execution(graph, candidates, "balanced", 110, launch, dense_recipes=recipes,
                                        dense_domains=dict.fromkeys(recipes, domain))
    assert winner == {"canonical": scalar, "layout": scalar_q, "grouped": grouped, "wrong-policy": scalar_q}[fastest]
    assert calls[:6] == evidence["binary_pull_schedule"]["candidates"]
    assert set(calls[:6]) == {"current", *recipes} and len(set(calls)) == len(calls)
    assert evidence["comparison_reference_scope"] == "COMPLETED_PULL_ONLY"
    assert evidence["unmeasured_baseline"]["candidate"] == "current"
    assert set(evidence["unmeasured_push_controls"]) == {scalar, scalar_q}
    if winner == grouped:
        assert evidence["status"] == "MEASURED"
        assert evidence["coordinate_layout_comparisons"][grouped]["control"] == scalar
        assert evidence["coordinate_pull_comparisons"][grouped]["control"] == scalar_q
    else:
        assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        assert evidence["speed_status"] == "UNVERIFIED"
    assert confirms_execution(evidence, report(winner))
    assert evidence["production_pull_layers_by_rank"] == [3, 3]
    if winner == grouped:
        from copy import deepcopy
        from types import SimpleNamespace
        from multigpubfs import api

        # A warm context changes the planner's hash row estimate only on rank 1.
        production = report(winner)
        production["rank_plans"] = [geometry, dict(geometry, capacity=domain + 11782)]
        replay = deepcopy(evidence)
        assert confirms_execution(replay, production)
        assert replay["selected_rank_geometry"] == [geometry, geometry]
        assert replay["production_dense_allocation_confirmed"] and replay["production_geometry_confirmed"]
        assert replay["production_legacy_capacity_by_rank"] == [domain, domain + 11782]
        assert replay["live_admission"]["comparison_scope"] == "ORIGINAL_PILOT_ONLY"
        assert replay["speed_status"] == "UNVERIFIED"
        arm = SimpleNamespace(memory=SimpleNamespace(backend="permutation_bitmap"))
        cached = api._cached_launch_geometry(production, arm, replay)
        assert cached["dense_xor_pilot_geometry"] == [geometry, geometry]
        from multigpubfs.execution_cache import bind_dense_xor_reserve

        warm = deepcopy(production)
        inventory = [dict(nccl_warmed=True, additional_reserve_bytes=256 << 20,
                          cold_additional_reserve_bytes=2 << 30) for _ in range(2)]
        for row in warm["segment_memory_by_rank"]:
            row["reserve_bytes"] = 256 << 20
        hit = dict(deepcopy(evidence), reused=True, cache_decision={"status": "HIT"},
                   live_admission={"status": "EXACT_SELECTED_PLAN_READMITTED"})
        assert not confirms_execution(deepcopy(hit), warm)
        bind_dense_xor_reserve(hit, inventory)
        assert confirms_execution(hit, warm)
        assert hit["live_admission"]["reserve_changed"] and hit["production_dense_allocation_confirmed"]
        assert hit["speed_status"] == hit["public_balanced_slowdown_status"] == "UNVERIFIED"
        assert hit["selected_dense_xor_allocation"][0]["reserve_bytes"] == 2 << 30
        for change in (dict(reserve_bytes=1), dict(transport_allocated_bytes=1)):
            mismatch = deepcopy(warm)
            mismatch["segment_memory_by_rank"][1].update(change)
            assert not confirms_execution(deepcopy(hit), mismatch)
        for change in (dict(capacity_limit_per_rank=1024), dict(legacy_plan_capacity_is_not_the_segment_limit=False),
                       dict(bitmap_storage_bytes=1), dict(transport_device_peak_bytes=1), dict(owner_lanes=2),
                       dict(admitted_batch=511), dict(actual_queue_capacity=4095), dict(reserve_bytes=0),
                       dict(bitmap_coordinate_codec="different"), dict(rows_per_bank=1)):
            changed = deepcopy(production)
            changed["segment_memory_by_rank"][1].update(change)
            assert not confirms_execution(deepcopy(evidence), changed)
        legacy = deepcopy(evidence)
        del legacy["selected_dense_xor_allocation"]
        assert not confirms_execution(legacy, production)
        production["rank_plans"][1]["queue_capacity"] += 1
        assert not confirms_execution(deepcopy(evidence), production)
    other_policy = report(winner)
    for rank in other_policy["segment_memory_by_rank"]:
        rank["dense_pull_layers"] = 2
    assert not confirms_execution(evidence, other_policy)


def test_dense_xor_live_readmission_requires_bound_storage_and_same_launch(monkeypatch):
    from multigpubfs import api, distributed_launch
    from multigpubfs.segmented_profile import batch_profile_geometry

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    rank = dict(world=2, shards=1, batch=512, queue_capacity=4096, capacity=65536, state_bytes=8)
    profile = dict(shards=1, batch=512, bitmap=True, rank_geometry=[rank, rank],
                   admission=batch_profile_geometry(dict(rank_plans=[rank, rank], owner_cuts=None)))
    inventory = [dict(free_bytes=8 << 30, additional_reserve_bytes=0)] * 2
    live = dict(rank_plans=[rank, dict(rank, capacity=60000)])
    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", lambda *a, **kw: live)

    def readmit():
        decision = {}
        result = api._readmit_cached_execution(graph, "mock", dict, inventory, monotonic() + 10, profile, decision)
        return result, decision

    assert readmit()[0] is None
    profile["dense_xor_pilot_geometry"] = [rank, rank]
    result, decision = readmit()
    assert result is not None and decision["reason"] == "DENSE_XOR_SHAPE_READMITTED"
    for change in (dict(capacity=511), dict(shards=2), dict(queue_capacity=4095), dict(state_bytes=4)):
        live["rank_plans"][1] = dict(rank, **change)
        assert readmit()[0] is None


@pytest.mark.parametrize("fault", [None, "inactive", "wrong-program", "no-scalar-control", "contradictory-native"])
def test_compiled_grouped_binary_pull_needs_actual_grouped_kernel_and_scalar_control(fault):
    from dataclasses import replace
    from multigpubfs import memory_admission as policy

    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    push = f"{codec.candidate}_binary"
    scalar, grouped = f"{push}_pull", f"{push}_pull_grouped"
    domain, width = 1 << 22, 22
    matrix = [[int(i == j) for j in range(width)] for i in range(width)]
    certificate = dict(prime=2, basis=matrix, move_linear=[matrix] * 3,
                       move_deltas=[[int(j == i) for j in range(width)] for i in range(3)], domain=domain)
    program = policy.affine_binary_program(certificate)
    grouping = policy.affine_binary_pull_groups(certificate, 2)
    assert grouping == (2, 3, 120)
    recipes = {key: replace(template, certificate=certificate, operator_certificate=program,
                            pull_grouping=grouping if key == grouped else None,
                            logical_owners=(0, 1)).evidence()
               for key, template in policy.coordinate_dense_recipes(codec).items() if key in (push, scalar, grouped)}
    geometry = dict(world=2, shards=1, batch=512, queue_capacity=16384, capacity=domain, state_bytes=8)

    def launch(candidate, _target, depth, _deadline):
        seconds = {"current": 2.5, push: 1.2, scalar: 1.0, grouped: 0.5}[candidate]
        native = 2.0 if candidate == grouped and fault == "contradictory-native" else seconds
        report = _prefix_report(depth, native)
        report["layer_committed_seconds"] = [i * seconds / depth for i in range(depth + 1)]
        if candidate == "current":
            return report
        ranks = _mixed_pull_ranks(domain, moves=3)
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=certificate,
                        bitmap_affine_binary_generation=program, bitmap_storage_bits_per_state=3,
                        bitmap_storage_bytes=24 * ((domain // 2 + 63) // 64))
            rank["packet_transport"]["mixed_rank_action"] = False
            if candidate != push:
                rank.update(dense_first_pull_depth=1, dense_pull_layers=2, dense_pull_exchange="all_gather",
                            dense_pull_action="xor", dense_pull_peer_planes_per_rank=1,
                            dense_pull_exchange_workspace_bytes_per_rank=domain // 8)
            if candidate == grouped:
                rank.update(dense_xor_pull_grouped_active=fault != "inactive",
                            dense_xor_pull_grouping=list(grouping if fault != "wrong-program" else (2, 3, 128)))
        return dict(report, world=2, rank_plans=[geometry] * 2, segment_memory_by_rank=ranks)

    candidates = ("current", push, grouped) if fault == "no-scalar-control" else ("current", push, scalar, grouped)
    selected, evidence = choose_execution(
        _binary_graph(), candidates, "balanced", monotonic() + 3, launch,
        dense_domains={key: domain for key in recipes}, dense_recipes=recipes,
    )
    assert selected == (grouped if fault is None else push if fault == "no-scalar-control" else scalar)
    if fault is None:
        assert evidence["coordinate_pull_comparisons"][grouped]["control"] == scalar
        assert evidence["selected_cyclic_phase_rank"]["pull"]["grouping"] == grouping
        production = launch(grouped, None, evidence["matched_depth"] + 1, None)
        assert confirms_execution(evidence, production)
        production["segment_memory_by_rank"][-1]["dense_xor_pull_grouped_active"] = False
        assert not confirms_execution(evidence, production)
    else:
        assert not isinstance(evidence.get("coordinate_pull_comparisons", {}).get(grouped), dict)


@pytest.mark.parametrize("active", [2, 3])
def test_maxmemory_retains_complete_local_archive_after_capacity_stop(active):
    from multigpubfs.execution_selection import confirms_execution

    calls = []
    modulus = 1 << 18
    graph = GraphDefinition.matrix(2, 1, [([2, h, 0, 1], modulus) for h in (0, 1, 1)], [0, 1])
    reduced = "hash_generator_reduced"
    full = dict(_prefix_report(18, 2.), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                state_archive=dict(archive_status="COMPLETE", layer_sizes=_layers(18), completed_through_depth=18))

    def probe(key, target, depth, end):
        calls.append(key)
        if key == "current":
            detail = dict(reason="segment_budget", completed_depth=16)
            return dict(_prefix_report(16, 1.), reason="RESOURCE_10",
                        segment_memory_by_rank=[dict(resource_detail=detail)])
        if key == reduced:
            full.update(world=2, segment_memory_by_rank=[
                dict(traversal_input_generators=3, traversal_active_generators=n) for n in (2, active)])
            return full
        full.pop("segment_memory_by_rank", None)
        full.pop("world", None)
        return full

    key, proof = choose_execution(graph, ("current", reduced, "capacity_default"),
                                  "maxmemory", monotonic()+60, probe, save_all_states=True,
                                  capture_archive=lambda *_: True, pilot_depth=32)
    assert calls == (["current", reduced] if active == 2 else ["current", reduced, "capacity_default"])
    assert key == calls[-1]
    if active == 2:
        assert proof["selected_generator_counts"] == [3, 2]
    assert proof["final_round_skipped"] == "CAPACITY_COMPLETED_LOCAL_ARCHIVE"
    assert proof["speed_status"] == "UNVERIFIED" and confirms_execution(proof, full)
    proof["attempts"][0]["capacity_prefix_layer_sizes"][-1] += 1
    assert not confirms_execution(proof, full)


@pytest.mark.parametrize("stopped", [True, False])
def test_external_recovery_share_requires_observed_capacity_stop(monkeypatch, stopped):
    from multigpubfs import execution_selection as selection

    now = [monotonic()]
    monkeypatch.setattr(selection, "monotonic", lambda: now[0])
    deadline = now[0] + 30.5
    arms = ("balanced_default", "capacity_default", "other", "fast", "low_peak")

    class Observed(Exception):
        pass

    def probe(key, target, depth, cutoff):
        if key == "balanced_default":
            now[0] += 6
            report = dict(_prefix_report(16, 1.), external_trial=0)
            if stopped:
                report.update(reason="RESOURCE_10", segment_memory_by_rank=[
                    dict(resource_detail=dict(reason="segment_budget", completed_depth=16))])
            return report
        assert key == "capacity_default"
        # A typed stop reserves the measured prefix once. Split all
        # remaining time across the four unmeasured launches.
        replay = 6 if stopped else 0
        assert cutoff - now[0] == pytest.approx(replay + (deadline - now[0] - replay) / (len(arms) - 1))
        raise Observed

    with pytest.raises(Observed):
        selection._compare_execution(_binary_graph(), arms, "maxmemory", deadline, probe,
                                     pilot_depth=16, capture_counts=lambda *args: False)


def test_observation_uses_available_layers_not_a_parent_count_gate():
    from multigpubfs.execution_selection import _observation_depth
    a = dict(stop="EDGE_LIMIT", layer_sizes=[1, 4094, 4096, 4096])
    b = dict(stop="EDGE_LIMIT", layer_sizes=[1, 4095, 4096, 4096])
    assert _observation_depth(a, 64) == _observation_depth(b, 64) == 6
    assert _observation_depth(a, 3) == 3


@pytest.mark.parametrize("seconds,winner", [(1. - 1e-10, "current"), (.99, "other")])
def test_prefix_rank_uses_recording_precision_and_matches_the_reported_work(seconds, winner):
    def launch(key, target, depth, end):
        return _prefix_report(depth, 1. if key == "current" else seconds)

    key, report = choose_execution(_binary_graph(), ["current", "other"], "balanced", monotonic() + 30,
                                   launch, pilot_depth=4)
    assert key == winner
    assert report["matched_layer_sizes"] == _layers(4)
    assert report["prefix_timing_support"]["other"]["recording_error_seconds"] > 0


def test_price_certified_extension_charges_control_and_respects_phase_drift():
    from multigpubfs.pilot_value import certified_replay

    # Identical observations can be useful on a long suffix and too
    # expensive to replay if the curve is almost exhausted.
    screen = [1, 2, 4, 8, 16]
    def receipt(key, parts, setup):
        return dict(candidate=key, scope="MATCHED_PREFIX", layer_sizes=screen,
                    matched_commit_blocks=parts, native_seconds=sum(parts),
                    wall_seconds=sum(parts)+setup, reason="PROFILE_LAYER_LIMIT")
    a = receipt("leader", [.3, .7], .2)
    b = receipt("alternative", [.6, .5], .2)
    def quote(curve, *arms, seconds=100.):
        return certified_replay(curve, 4, 5, "leader",
                                [r["candidate"] for r in arms], list(arms), seconds)
    short = quote(screen+[1], a, b)
    long = quote(screen+[4096], a, b)
    assert not short["probe"] and long["probe"]
    assert long["expanded_inputs"] == screen[-1] and long["remaining_inputs"] == screen[-1]+4096
    assert min(v["charged_seconds"] for v in long["scenarios"].values()) > a["wall_seconds"] + b["wall_seconds"]
    flat = quote(screen+[4096], receipt("leader", [.5, .5], .2),
                 receipt("alternative", [.55, .55], .2))
    assert flat["scenarios"]["pooled"]["net_seconds"] > 0
    assert flat["scenarios"]["barrier_and_input"]["net_seconds"] < 0
    assert not flat["probe"]
    timed = receipt("control", [3., 7.], 1.)
    costly = quote(screen+[4096], a, b, timed)
    assert costly["replay_wall_seconds"] == a["wall_seconds"] + b["wall_seconds"] + timed["wall_seconds"]
    assert costly["net_seconds"] < long["net_seconds"]
    assert quote(screen+[4096], a, dict(b, reason="PROFILE_SOFT_DEADLINE")) is None
    assert quote(screen+[4096], a, dict(b, layer_sizes=screen[:-1])) is None
    assert quote(screen+[4096], a, b, seconds=2.) is None


def test_optional_basis_uses_committed_progress_and_paid_startup():
    from multigpubfs.execution_selection import _basis_replay_value

    proposal = dict(construction="moves")
    sizes = [1, 2, 100, 400, 10_000]
    control = dict(scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                   layer_sizes=sizes, wall_seconds=503.)
    domain = dict(new=1 << 15, original=1 << 15)

    def offer():
        return _basis_replay_value("new", "original", proposal, {"original": control},
                                   {"original": [0., 1., 3., 103., 503.]}, domain, 50_000.)

    assert offer()["probe"]
    # The same committed work with a large cold setup changes the decision.
    control["wall_seconds"] = 40_000.
    assert not offer()["probe"]
    control["reason"] = "TIME_LIMIT"
    assert offer() is None
    control["reason"] = "PROFILE_LAYER_LIMIT"
    proposal["owner_reassignment_possible"] = True
    assert offer() is None


def test_memory_headroom_alone_does_not_extend_a_cold_screen(monkeypatch):
    from multigpubfs import execution_selection as selection

    graph = _binary_graph()
    prefix = dict(layer_sizes=[1, 1, 2, 4], stop="LIMIT")
    domain = 1 << 30
    cap = selection._PILOT_DEPTH
    expected = selection._observation_depth(prefix, cap, degree=graph.generator_count, domain=domain)
    assert expected < cap

    class FirstScreen(Exception):
        pass

    def observe(*args, **kwargs):
        raise FirstScreen(kwargs["pilot_depth"])

    monkeypatch.setattr(selection, "_compare_execution", observe)
    for free in (1 << 30, 1 << 40):
        with pytest.raises(FirstScreen) as first:
            choose_execution(graph, ("a", "b", "c", "d"), "balanced", monotonic() + 30, None,
                             reference_prefix=prefix, dense_domains={"a": domain},
                             capture_counts=lambda *args: None,
                             capacity_inventory=[dict(free_bytes=free, additional_reserve_bytes=0)])
        assert first.value.args == (expected,)


def test_unknown_work_exposure_follows_reachable_work_and_receipt_cap():
    from multigpubfs.execution_selection import _uncertain_work_depth, _PAIRED_OBSERVATIONS

    # A chain has exactly one new state per unexhausted layer. With no
    # rank ceiling, the two multiplicative cost ratios meet at sqrt(lo*hi).
    lo = _PAIRED_OBSERVATIONS
    # Even a one-state prefix constrains the numerator and denominator
    # together. Knowing more of the same chain must not change the choice.
    for prefix in range(1, lo + 2):
        assert _uncertain_work_depth([1]*prefix, 1, lo*9) == lo*3
        assert _uncertain_work_depth([1]*prefix, 1, lo*2, horizon=lo*9) == lo*2
    # With no binding domain ceiling, the largest ratio occurs on the
    # fully branching tree for both subintervals of the observation.
    for degree in (2, 3):
        curve = [degree**i for i in range(lo*4)]
        expected = _uncertain_work_depth(curve, degree, len(curve))
        for prefix in range(1, lo + 1):
            assert _uncertain_work_depth(curve[:prefix], degree, len(curve)) == expected
    assert _uncertain_work_depth([1], 2, lo-1) == lo-1
    # The same prefix permits radically different scheduling exposure.
    sizes = [1, 2, 4, 8, 16]
    ceiling = sum(sizes)
    shallow = _uncertain_work_depth(sizes, 2, 64, ceiling)
    open_domain = _uncertain_work_depth(sizes, 2, 64)
    assert lo <= shallow < open_domain <= 64
    # A restriction on the first probe is independent of the work to solve.
    for allowed in (lo, open_domain - 1, open_domain, 64):
        assert _uncertain_work_depth(sizes, 2, allowed, horizon=64) == min(allowed, open_domain)


@pytest.mark.parametrize("fixed_completion", [False, True])
def test_one_shot_stops_on_retained_completion_after_partial_controls(tmp_path, fixed_completion):
    """The second round need not relaunch peers to price an answer we own."""
    from contextlib import ExitStack
    from hashlib import sha256
    from multigpubfs import execution_selection
    from multigpubfs.production_selection import LocalPilotResult

    cap = execution_selection._PILOT_DEPTH
    graph = _binary_graph(cap - 1)
    calls = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")

        def launch(key, target, depth, end):
            calls.append((key, depth))
            target.mkdir()
            if depth < cap:
                report = _prefix_report(depth, 0.25 if key == "ready" else 0.5)
            elif key == "current":
                raise ProfileBudgetExpired("pilot deadline")
            else:
                assert key == "ready"
                data = b'{"terminal":[]}'
                (target / "states.json").write_bytes(data)
                report = dict(_prefix_report(cap-1, 0.75), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                              graph_digest=graph.digest(), states_sha256=sha256(data).hexdigest())
            if fixed_completion and report['status'] == 'COMPLETE':
                pilot.capture_capacity(graph, key, target, report, fixed_completion=True)
            else:
                pilot.capture(key, target, report, layout_graph=graph)
            return report

        key, proof = choose_execution(
            graph, ("current", "ready", "alternative"), "balanced", monotonic() + 100, launch,
            capture_counts=pilot.confirm_direct_counts, retained_counts=pilot.can_publish_counts)
        assert calls[-1] == (key, cap) == ("ready", cap)
        assert proof["pilot_value"]["remaining_bfs_seconds"] == 0.
        assert proof["status"] == "COMPLETION_FALLBACK_UNVERIFIED"
        assert proof["speed_status"] == "UNVERIFIED"
        assert "compared_seconds" not in proof
        assert pilot.can_publish_counts(proof)
        assert pilot.publish(proof)["layer_sizes"] == _layers(cap-1)
        assert proof["production_result_source"] == "COMPLETED_UNRATED_LOCAL_PILOT"


def test_storage_proof_can_change_bit_layout_after_a_real_device_refusal():
    from multigpubfs.memory_admission import DENSE_COORDINATE_RECIPES
    from multigpubfs.production_selection import require_native_selection

    graph = _binary_graph()
    direct = "ranked_dense_affine_matrix"
    color = direct + "_colors"
    domain = 1 << 30
    bound = dict(minimum_bytes_per_row=28, total_bytes_by_rank=[28 * (1 << 14)] * 2, optimistic_rows=1 << 15)
    certificate = {"domain": domain}
    arms = ("current", direct, "other", direct + "_colors_control", color, "another", "fallback")
    recipes = {key: dict(DENSE_COORDINATE_RECIPES[key].evidence(), generation="direct",
                         logical_owners=[0, 1], coordinate_certificate=certificate)
               for key in arms if key in DENSE_COORDINATE_RECIPES}
    calls = []

    def launch(key, output, depth, cutoff, *, hash_row_ceiling=None):
        calls.append((key, hash_row_ceiling))
        if key == direct:
            raise NativeGraphAdmissionError("bitmap refused", "BITMAP_DOMAIN_NO_VRAM")
        assert key == color, calls
        ranks = _mixed_pull_ranks(domain)
        for rank in ranks:
            rank.update(bitmap_coordinate_codec=recipes[key]["coordinate_codec"],
                        bitmap_affine_coordinates=certificate, rows_per_bank=domain // 2,
                        bitmap_storage_bits_per_state=2, bitmap_storage_bytes=domain // 8,
                        frontier_workspace_bytes=4096, remote_payload_transfers=0,
                        actual_queue_capacity=1024, capacity_limit_per_rank=None)
            rank["frontier_tile_index"]["capacity_tiles"] = 0
        plan = dict(world=2, shards=1, batch=512, queue_capacity=1024, capacity=1024, state_bytes=8)
        return dict(_prefix_report(16, .5), reason="PROFILE_HASH_FOOTPRINT", world=2,
                    graph_digest=graph.digest(), segment_memory_by_rank=ranks, rank_plans=[plan]*2)

    chosen, decision = choose_execution(graph, arms, "balanced", monotonic() + 90, launch,
        dense_domains=dict.fromkeys(recipes, domain), dense_recipes=recipes, capture_counts=lambda *args: False,
        reference_storage=bound, hash_stop_supported=True)
    require_native_selection(decision, dict.fromkeys(arms, True))
    assert calls == [(direct, bound["optimistic_rows"]), (color, bound["optimistic_rows"])]
    assert chosen == color and decision["status"] == "FIXED_DOMAIN_CAPACITY"
    assert decision["selected_fixed_domain"]["bits"] == 2 and decision["speed_status"] == "UNVERIFIED"
    assert decision["hash_storage_proof"]["required_rows"] > bound["optimistic_rows"]
    assert decision["capacity_replans"][0]["owner_bytes_after"] == (domain // 8,)
    production = launch(chosen, None, 20, None)
    assert confirms_execution(decision, production)
    production["segment_memory_by_rank"][0]["capacity_limit_per_rank"] = 1
    assert not confirms_execution(decision, production)


@pytest.mark.parametrize("suffix", ["binary_delta", "sparse_delta"])
def test_delta_request_is_bound_to_key_and_every_rank_even_for_tagged_legacy(suffix):
    from copy import deepcopy
    from dataclasses import replace
    from multigpubfs import execution_selection as selection
    from multigpubfs import memory_admission as policy
    from multigpubfs.launch import _check_affine_delta_receipt

    proof = dict(prime=2, basis=[[1]], move_linear=[[[0]]], move_deltas=[[1]], domain=2)
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    plans = policy.coordinate_dense_recipes(codec)
    key = codec.candidate + "_" + suffix
    op = plans[key].operator
    program = policy.coordinate_generation_program(op, proof)
    recipe = replace(plans[key], certificate=proof, operator_certificate=program, logical_owners=(0, 1)).evidence()
    env = {op.environment: "1", policy.DENSE_AFFINE_PROGRAM_ENV: "delta"}
    ranks = _mixed_pull_ranks(2, moves=1)
    for rank in ranks:
        rank.update(bitmap_coordinate_codec=codec.receipt_codec, bitmap_affine_coordinates=proof,
                    bitmap_storage_bits_per_state=3, bitmap_storage_bytes=24)
        rank[op.receipt_field] = program
    report = dict(world=2, segment_memory_by_rank=ranks)
    check = selection._coordinate_recipe_evidence
    assert check(report, 2, recipe, candidate=key)["generation_operator"] == recipe["generation_operator"]
    _check_affine_delta_receipt(report, env, 1)
    assert check(report, 2, recipe, candidate=key.removesuffix("_delta")) is None
    control = replace(plans[codec.candidate], certificate=proof, generation="direct", logical_owners=(0, 1)).evidence()
    assert check(report, 2, control, candidate=codec.candidate) is None
    another = next(item.receipt_field for item in codec.generation_operators if item.receipt_field != op.receipt_field)
    for issue in ("both", "legacy", "missing", "boolean-count"):
        changed = deepcopy(report)
        last = changed["segment_memory_by_rank"][-1]
        if issue == "both":
            last[another] = program
        elif issue == "legacy":
            last[op.receipt_field] = policy.coordinate_generation_program(plans[key.removesuffix("_delta")].operator, proof)
        elif issue == "missing":
            del last[op.receipt_field]
        else:
            last["product_route_generators"] = True
        assert check(changed, 2, recipe, candidate=key) is None
        with pytest.raises(RuntimeError, match="BITMAP_AFFINE_DELTA_RECEIPT_MISMATCH"):
            _check_affine_delta_receipt(changed, env, 1)


def test_one_shot_prices_replay_from_committed_work_without_pricing_unseen_speed(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from hashlib import sha256
    from multigpubfs import execution_selection as selector
    from multigpubfs.production_selection import LocalPilotResult

    cap = selector._PILOT_DEPTH
    graph = _binary_graph(cap - 1)
    clock = [0.]
    monkeypatch.setattr(selector, "monotonic", lambda: clock[0])
    calls = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "result")

        def launch(key, target, depth, end):
            calls.append((key, depth))
            target.mkdir()
            count = min(cap-1, depth)
            elapsed = .02 * (1 + (key == "current"))
            clock[0] += 4 + elapsed
            report = _prefix_report(count, elapsed)
            report.update(layer_committed_seconds=[elapsed*i/count for i in range(count+1)])
            if depth == cap:
                data = b'{"terminal":[]}'
                (target / "states.json").write_bytes(data)
                report.update(status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                              graph_digest=graph.digest(), states_sha256=sha256(data).hexdigest())
            pilot.capture(key, target, report, layout_graph=graph)
            return report

        arms = ("current", "control", "unknown", "unreached")
        key, evidence = choose_execution(graph, arms, "balanced", 180., launch,
            reference_prefix={"layer_sizes": _layers(2), "stop": "EXPOSURE"},
            capture_counts=pilot.confirm_direct_counts, retained_counts=pilot.can_publish_counts)
        depth = calls[0][1]
        assert depth < cap
        assert calls == [("current", depth), ("control", depth), ("control", cap)]
        purchase = evidence["screening"]["deepen_decision"]
        assert key == purchase["scheduled"] == "control"
        # Both prefix launches used the same worker group. Charge their
        # predictive mean, without using the unseen candidate's own timing.
        measured = [4 + .02 * (1 + (name == "current")) for name, _ in calls[:-1]]
        assert purchase["price_seconds"] == pytest.approx(sum(measured) / len(measured))
        assert purchase["replay_regret_seconds"]["control"] < purchase["replay_regret_seconds"]["current"]
        assert "unknown" not in purchase["replay_regret_seconds"]
        assert purchase["input_scenarios"]["frontier"] == _layers(depth)[-1]
        assert pilot.can_publish_counts(evidence)
        assert evidence["status"] == "COMPLETION_FALLBACK_UNVERIFIED"


def test_purchase_reverses_with_startup_price_and_rejects_a_censored_arm():
    from multigpubfs.experiment_design import depth_purchase

    times = {k: [0., .5, 1.] for k in ("p", "q")}
    rows = {k: dict(_prefix_report(2, 1.), scope="MATCHED_PREFIX", wall_seconds=1.) for k in times}
    def value():
        return depth_purchase(rows, times, list(rows), ("next",), 1000., domain=10**8)

    assert value()["decision"] == "KEEP_SCREEN"
    for r in rows.values():
        r["wall_seconds"] += 100.
    priced = value()
    assert priced["decision"] == "PRODUCTIVE_PROBE"
    assert max(x["net_if_free_kernel"] for x in priced["forecasts"]["box"].values()) > 0
    rows["p"]["reason"] = "TIME_LIMIT"
    assert value() is None


def test_repeat_timing_cannot_translate_memory_drift_to_seconds():
    from multigpubfs.execution_selection import _same_trial_context
    row = dict(physical_baseline_bytes_by_rank=[100, 200])
    assert _same_trial_context(row, dict(row))
    assert not _same_trial_context(dict(row, orbit_execution={"devices": [0, 1]}),
                                   dict(row, orbit_execution={"devices": [1, 0]}))
    assert not _same_trial_context(row, dict(physical_baseline_bytes_by_rank=[100, 201]))


def test_resident_probe_needs_reachability_and_each_rank_floor():
    from multigpubfs.execution_selection import _resident_probe

    spec = dict(mode="dense", rotation_full_domain=True, rank_domain=105, n=5,
                rotation_moves=[(), (), ()], rotation_shifts=1)
    requests = {"a": spec, "b": dict(spec, rotation_shifts=2)}
    live = [{"free_bytes": 10000}, {"free_bytes": 10000}]

    def propose(ceiling=104, controls=None):
        return _resident_probe(requests, requests, live, {"optimistic_rows": ceiling}, controls or {})

    winner = propose()
    assert winner["candidate"] == "a" and winner["isolatable_axes"] == []
    # Reversing the edge count alone cannot reverse a cold design.
    spec["rotation_shifts"] = 3
    assert propose()["candidate"] == "a"
    spec["rotation_shifts"] = 1
    assert propose(controls={"b": ["a"]})["candidate"] == "a"
    assert propose(105) is None
    requests["b"]["rotation_full_domain"] = False
    assert propose()["candidate"] == "a"
    live[1]["free_bytes"] = winner["arena_floor_bytes_by_rank"][1] - 1
    assert propose() is None


def test_cold_design_isolates_independent_interventions():
    from multigpubfs.execution_selection import _resident_probe
    base = dict(mode="dense", rotation_full_domain=True, rank_domain=120, n=5,
                rotation_moves=[(), (), ()], rotation_shifts=1, rank_layout="layout",
                coordinates=[0, 1], orbit_storage_bits=3)
    requests = {"bits": dict(base, orbit_storage_bits=8),
                "basis": dict(base, coordinates=[1, 0]), "joint": base}
    def open_design():
        return _resident_probe(requests, requests, [dict(free_bytes=10000)],
                               {"optimistic_rows": 100}, {})
    assert open_design()["isolatable_axes"] == ["basis", "bits"]
    assert open_design()["candidate"] == "joint"
    del requests["basis"]
    assert open_design()["candidate"] == "joint"
    assert open_design()["isolatable_axes"] == ["bits"]


def test_internal_resident_opener_keeps_adaptive_screen_and_retained_result(monkeypatch):
    from multigpubfs import execution_selection as selection

    graph = _binary_graph()
    def launch(*args, **kwargs):
        raise AssertionError("unexpected native launch")
    launch.rotation_choices = {"a": dict(mode="dense", rotation_full_domain=True, rank_domain=120,
        n=5, rotation_moves=[(), ()], rotation_shifts=1)}
    class Screen(Exception):
        pass
    def compare(*args, **kw):
        raise Screen(kw)
    monkeypatch.setattr(selection, "_compare_execution", compare)
    for pinned in (None, "b"):
        with pytest.raises(Screen) as caught:
            choose_execution(graph, ("current", "a", "b", "c", "d"), "balanced",
                             monotonic()+30, launch, first_probe=pinned, fixed_orbits=("a",),
                             reference_prefix=dict(layer_sizes=[1, 1, 2, 4], stop="LIMIT"),
                             reference_storage={"optimistic_rows": 100},
                             capacity_inventory=[dict(free_bytes=10000)],
                             dense_domains={"b": 120}, capture_counts=object(), retained_counts=object())
        options = caught.value.args[0]
        assert options["first_probe"] == (pinned or "a")
        assert options["adaptive_cold_screen"] is (pinned is None)
        assert options["ready_counts"] is not None


def test_fresh_completion_after_prior_layers_is_not_a_reused_pilot():
    from multigpubfs.execution_selection import _compare_execution

    calls = []
    def launch(key, target, depth, end):
        calls.append(key)
        return dict(_prefix_report(2, 0.5), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    chosen, proof = _compare_execution(
        _binary_graph(2), ("current", "ready", "extra"), "balanced", monotonic()+30, launch,
        reference_prefix=dict(layer_sizes=[1, 1], stop="LIMIT"), allow_small_completion=False,
        ready_counts=lambda receipt: receipt["completed_candidate"] == "ready")
    assert calls == ["current", "ready"]
    assert chosen == "ready"
    assert proof["final_round_skipped"] == "RETAINED_EXACT_COUNTS"


def test_matched_opening_uses_only_actual_comparison_obligations():
    from multigpubfs.execution_selection import _matched_opening
    controls = {"later": ("x", "y"), "y": ("x",)}
    row = dict(scope="MATCHED_PREFIX", layer_sizes=[1, 2, 4])
    reports = {"base": row, "probe": row}
    assert _matched_opening("base", tuple(reports), controls, reports)
    reports["later"] = row
    assert not _matched_opening("base", tuple(reports), controls, reports)
    reports["x"] = row
    reports["y"] = dict(row, layer_sizes=[1, 2])
    assert not _matched_opening("base", tuple(reports), controls, reports)
    reports["y"] = row
    assert _matched_opening("base", tuple(reports), controls, reports)


def test_route_width_opportunity_preserves_skew_at_equal_wave_floors():
    from multigpubfs.resident_route import _can_reduce_source_waves, _wave_count

    layers = [1, 7, 19]
    live, wider = [4, 8], [8, 16]
    assert _wave_count(layers, live) == _wave_count(layers, wider)
    # A split of 5 + 2 needs two waves before widening and one after.
    assert _can_reduce_source_waves(layers, live, wider)
    assert not _can_reduce_source_waves(layers, live, [4, 16])
    assert not _can_reduce_source_waves([1, 4, 19], live, wider)


def test_coordinate_opening_uses_independent_contrasts_not_catalogue_votes(monkeypatch):
    from types import SimpleNamespace
    from multigpubfs import execution_selection as selection

    base = dict(coordinate_codec="a", generation="direct", frontier_bits=3)
    recipes = dict(start=base, middle=dict(base, frontier_bits=2),
                   end=dict(base, frontier_bits=2, owner_layout="interval"),
                   alias=base)
    monkeypatch.setattr(selection, "DENSE_COORDINATE_RECIPES",
                        {k: SimpleNamespace(color_control=False) for k in recipes})
    controls = {}
    monkeypatch.setattr(selection, "_comparison_controls", lambda _: controls)
    domains = dict.fromkeys(recipes, 100)
    for order in (list(recipes), list(reversed(recipes))):
        trace = {}
        assert selection._coordinate_opening(order, order, domains, recipes, trace=trace) == "middle"
        assert trace["opening_contrasts"]["middle"] == ["bits", "placement"]
    controls["end"] = ["unavailable"]
    assert selection._coordinate_opening(["start", "middle"], list(recipes), domains, recipes) == "start"


def test_opening_counts_only_reusable_interventions_on_the_same_path(monkeypatch):
    from types import SimpleNamespace
    from multigpubfs import execution_selection as selection

    recipes = {}
    for codec, width in (("a", 2), ("b", 2), ("c", 4)):
        for bits in (3, width):
            recipes[codec + str(bits)] = dict(coordinate_codec=codec, generation="direct",
                                              frontier_bits=bits, owner_layout=codec)
    monkeypatch.setattr(selection, "DENSE_COORDINATE_RECIPES",
                        {k: SimpleNamespace(color_control=False) for k in recipes})
    monkeypatch.setattr(selection, "_comparison_controls", lambda _: {})
    groups = dict.fromkeys(recipes, ("worker", (1, 0)))
    domains = dict.fromkeys(recipes, 100)
    for order in (list(recipes), list(reversed(recipes))):
        trace = {}
        assert selection._coordinate_opening(["c3", "a3", "b3"], order, domains, recipes,
                                             trace=trace, cost_groups=groups) in {"a3", "b3"}
        assert trace["opening_transferable_contrasts"] == {"a3": ["bits"], "b3": ["bits"], "c3": []}
    groups["a2"] = ("worker", (0, 1))
    groups["b2"] = ("coordinator", (1, 0))
    assert selection._coordinate_opening(["a3", "b3", "c3"], order, domains, recipes,
                                         trace=trace, cost_groups=groups) == "c3"
    assert trace["opening_contrasts"] == {"a3": [], "b3": [], "c3": ["bits"]}


def test_cold_price_does_not_cross_ordered_gpu_groups():
    from multigpubfs.execution_selection import _screen_offer

    row = dict(candidate="first", scope="MATCHED_PREFIX", wall_seconds=12.)
    first = ("library", (0, 1))
    for path in (("library", (1,)), ("library", (1, 0)), ("rank_workers", (0, 1)), first):
        offer, stop = _screen_offer(["first", "next"], 1, [row], {}, 1, 10., set(), "balanced",
                                    cost_groups={"first": first, "next": path})
        if path == first:
            assert not offer and stop["reason"] == "RESERVE_MEASURED_FINAL_ROUND"
        else:
            assert offer == 10. and stop is None


def test_optional_placement_preserves_measured_control_complete_replay():
    from multigpubfs.execution_selection import _placement_window

    rows = {k: dict(scope="MATCHED_PREFIX", layer_sizes=[1, 5], wall_seconds=w)
            for k, w in (("base", 3.), ("control", 2.), ("treatment", 7.))}
    controls = {"treatment": ("control",)}
    assert _placement_window("base", "control", ["base", "treatment"], controls,
                             {k: rows[k] for k in ("base", "treatment")}, 4.) is None
    window = _placement_window("base", "new", list(rows), controls, rows, 8.)
    assert window["replay_candidates"] == ["base", "control"]
    assert window["available_seconds"] == 3.
    assert _placement_window("base", "new", list(rows), controls, rows, 5.)["available_seconds"] == 0.


def test_exchange_contrast_prices_only_measured_work_and_requires_real_traffic():
    from multigpubfs.execution_selection import _exchange_contrast

    row = dict(candidate="source", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
               layer_sizes=[1, 3, 6], wall_seconds=5., orbit_execution={"devices": [7, 2]},
               fixed_domain={"domain": 10, "owner_ends": [5, 10]}, sent_bytes=12)
    reports = {"source": row}
    def quote(attempts):
        return _exchange_contrast(["one", "other"], {"one": "source", "other": "source"},
                                  {"one": ("library", (7,)), "other": ("library", (2,))},
                                  attempts, reports, {"source": [0., 1., 4.]}, {}, None, 20.)
    # Two past layer durations sum to 4s. All ten states are known.
    # The last frontier needs one expansion with predictive scale 4s, censored at 20 - 5 seconds after startup.
    offer = quote([row])
    low, high = offer["replay_range_seconds"]
    assert low == pytest.approx(5. + 15. * 4. / (15. + 4.))
    assert offer["budget_seconds"] == low / 2 < high / 2
    assert quote([row, {"candidate": "one"}])["candidate"] == "other"
    reports["one"] = dict(row, candidate="one", fixed_domain={"domain": 10, "owner_ends": [10]})
    assert quote([row, reports["one"]]) is None
    row["sent_bytes"] = 0
    assert quote([row]) is None


def test_capacity_replay_preserves_own_posterior_until_measurement_changes():
    from multigpubfs.execution_selection import _retain_fixed_capacity
    sizes = [1, 2, 3]
    attempts = [dict(candidate=k, wall_seconds=w, layer_sizes=sizes, scope="MATCHED_PREFIX",
                     fixed_domain={"domain": 32}) for k, w in (("slow_start", 7.), ("fast_start", 3.))]
    replay = dict(selected="fast_start", replay_regret_seconds={"fast_start": 0., "slow_start": 2.},
                  prefix_wall_seconds={"slow_start": 7., "fast_start": 3.})
    screen = dict(attempts=attempts, matched_layer_sizes=sizes, allocated_replay=replay,
                  compared_seconds={"fast_start": 2., "slow_start": 1.})
    assert _retain_fixed_capacity("growing", screen, {})[0] == "fast_start"
    attempts[1]["admission"] = "DENSE_BITMAP_NO_VRAM"
    assert _retain_fixed_capacity("growing", screen, {})[0] == "slow_start"


def test_exchange_coarsening_keeps_every_local_transition_local():
    from multigpubfs.execution_selection import _coarser_owners

    owners = (3, 6, 9, 12)
    spec = dict(rotation_full_domain=True, rank_domain=60, n=5)
    assert _coarser_owners(owners, 2, spec) == (6, 12)
    assert _coarser_owners(owners, 3, spec) is None
    assert _coarser_owners(owners, 2, {"owner_ends": [9, 12]}) == (9, 12)
    assert _coarser_owners(owners, 2, {"owner_ends": [7, 12]}) is None


def test_measured_subset_can_anchor_a_further_owner_merge():
    from multigpubfs.execution_selection import _exchange_contrast

    sizes = [1, 3, 6]
    row = dict(candidate="subset", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
               layer_sizes=sizes, wall_seconds=5., orbit_execution={"devices": [9, 7, 2, 1]},
               fixed_domain={"domain": 12, "owner_ends": [3, 6, 9, 12]}, sent_bytes=12)
    offer = _exchange_contrast(
        ["pair"], {"subset": "original", "pair": "original"}, {"pair": ("library", (7, 2))},
        [row], {"subset": row}, {"subset": [0., 1., 4.]}, {}, None, 20.,
        programs={"pair": {"owner_ends": [6, 12]}}, matched=sizes)
    assert offer["source"] == "subset"
    assert offer["proposed_owner_ends"] == [6, 12]


def test_unobserved_device_group_cannot_spend_the_entire_post_reserve_budget():
    from multigpubfs.execution_selection import _placement_window

    rows = {k: dict(candidate=k, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                    layer_sizes=[1, 3, 6], wall_seconds=5.) for k in ("base", "other")}
    stamps = {k: [0., 1., 4.] for k in rows}
    paths = {k: ("library", (7, 2)) for k in rows}
    paths["new"] = ("library", (2, 7))
    def window(elapsed=0.):
        return _placement_window("base", "new", list(rows), {}, rows, 20.,
                                 stamps=stamps, domain=10, cost_groups=paths, search_elapsed=elapsed)
    result = window()
    assert result["target_rate"] == "UNOBSERVED"
    assert result["available_seconds"] == pytest.approx((5. + 15. * 4. / 19.) / 2)
    spent = result["available_seconds"]
    assert window(spent)["available_seconds"] == 0.
    assert window(spent/2)["available_seconds"] == pytest.approx(spent/2)
    paths["new"] = paths["base"]
    assert window(spent)["available_seconds"] == 10.


def test_measured_merge_does_not_hide_other_logical_cuts():
    from multigpubfs.execution_selection import _exchange_contrast

    source = dict(candidate="source", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                  layer_sizes=[1, 3, 6], wall_seconds=5., orbit_execution={"devices": [9, 7, 2, 1]},
                  fixed_domain={"domain": 12, "owner_ends": [3, 6, 9, 12]}, sent_bytes=12)
    seen = dict(source, candidate="one", fixed_domain={"domain": 12, "owner_ends": [12]},
                orbit_execution={"devices": [9]}, sent_bytes=0, wall_seconds=10.)
    offer = _exchange_contrast(
        ["other_one", "pair"], dict(one="source", other_one="source", pair="source"),
        {"other_one": ("library", (7,)), "pair": ("library", (7, 2))},
        [source, seen], {"source": source, "one": seen},
        {"source": [0., 1., 4.], "one": [0., 2., 8.]}, {}, None, 30.,
        programs={"pair": {"owner_ends": [6, 12]}})
    assert offer["candidate"] == "pair"


@pytest.mark.parametrize("order", [("single", "pair"), ("pair", "single")])
def test_exchange_probe_uses_load_and_crossing_uncertainty(order):
    from multigpubfs.execution_selection import _exchange_contrast

    row = dict(candidate="source", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
               layer_sizes=[1, 3, 6], wall_seconds=5., orbit_execution={"devices": [9, 7, 2, 1]},
               fixed_domain={"domain": 12, "owner_ends": [3, 6, 9, 12]}, sent_bytes=12)
    def propose(cut):
        row["fixed_domain"]["owner_ends"] = cut
        return _exchange_contrast(
            ("reversed_pair", *order), dict(single="source", pair="source", reversed_pair="source"),
            {"single": ("library", (9,)), "pair": ("library", (7, 2)),
             "reversed_pair": ("library", (2, 7))}, [row],
            {"source": row}, {"source": [0., 1., 4.]}, {}, None, 30.,
            programs={key: {"owner_ends": [cut[1], 12]} for key in ("pair", "reversed_pair")})

    # Equal source spans. Giving up the pair costs two original peak
    # spans, while retaining a cut can cost at most all original crossings.
    balanced = propose([3, 6, 9, 12])
    assert balanced["candidate"] == "pair"
    assert balanced["proposed_owner_ends"] == [6, 12]
    assert {tuple(x["ends"]): x["worst_relative_regret"]
            for x in balanced["merge_design"]["options"]} == {(6, 12): 1., (12,): 2.}
    # Same devices and candidate widths. Concentrated work reverses the
    # ordering without using any trial time from the new worker sets.
    skewed = propose([8, 9, 10, 12])
    assert skewed["candidate"] == "single"
    assert skewed["budget_seconds"] == balanced["budget_seconds"]


def test_exchange_design_uses_directed_payload_only_when_reconciled():
    from multigpubfs.execution_selection import _merge_design

    before = (8, 9, 10, 12)
    options = {(12,): (8, "single"), (9, 12): (10, "pair")}
    matrix = [[0, 7, 1, 0], [3, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    def choose(total):
        return _merge_design(before, options, peer_bytes=matrix, sent_bytes=total)

    ends, evidence = choose(12)
    assert ends == (9, 12)
    assert evidence["crossing_model"] == "OBSERVED_PAIR_MIX"
    assert evidence["options"][1]["reclassified_remote_bytes"] == 1
    assert choose(13)[0] == (12,)
    matrix[0][1], matrix[0][2] = 1, 7
    assert choose(12)[0] == (12,)


def test_exchange_design_guards_against_a_late_change_of_traffic():
    from multigpubfs.execution_selection import _merge_design

    before = (8, 9, 10, 12)
    options = {(12,): (8, "single"), (9, 12): (10, "pair")}
    matrix = [[0, 7, 1, 0], [3, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    last = [[0]*4 for _ in before]
    def design():
        return _merge_design(before, options, peer_bytes=matrix, sent_bytes=12, last_peer_bytes=last)
    assert design()[0] == (9, 12)
    last[0][2] = 1
    ends, evidence = design()
    assert ends == (12,)
    assert evidence["last_expansion_bytes"] == 1
    assert evidence["options"][1]["last_reclassified_remote_bytes"] == 1
    last[0][2] = 2  # Impossible for this cumulative counter.
    assert design()[0] == (9, 12)


@pytest.mark.parametrize("setup, expected", [(0., "fast"), (30., "current")])
def test_restart_selection_prices_setup_even_without_placement_alternatives(monkeypatch, setup, expected):
    from multigpubfs import execution_selection as selection

    clock = [0.]
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])

    def launch(key, target, depth, end):
        duration = 1. if key == "current" else .9
        clock[0] += duration + (setup if key == "fast" else 0.)
        row = _prefix_report(depth, duration)
        row["layer_committed_seconds"] = [duration*i/depth for i in range(depth+1)]
        return row

    key, report = choose_execution(_binary_graph(), ["current", "fast"], "balanced",
                                   100., launch, pilot_depth=4)
    assert report["production_replay"]["prefix_leader"] == "fast"
    assert key == report["production_replay"]["selected"] == expected
    assert report["production_replay"]["prefix_wall_seconds"]["fast"] == pytest.approx(.9 + setup)


def test_cold_observation_uses_proven_work_before_any_gpu_timing():
    from multigpubfs.execution_selection import _cold_horizon, _observation_depth, _uncertain_work_depth
    from multigpubfs.transport_evidence import _PILOT_DEPTH

    prefix = dict(layer_sizes=[1, 3, 5], stop="LIMIT", certified_reachable_states=20,
                  certified_diameter_bound=6)
    assert _cold_horizon(prefix, 1000) == (7, 20)
    assert _observation_depth(prefix, _PILOT_DEPTH, degree=3, domain=1000) == (
        _uncertain_work_depth([1, 3, 5], 3, 7, 20, horizon=7))
    del prefix["certified_diameter_bound"]
    assert _cold_horizon(prefix, 1000) == (14, 20)
    del prefix["certified_reachable_states"]
    assert _cold_horizon(prefix, 10) == (4, 10)
    assert _observation_depth(prefix, 2, degree=3, domain=10) == 2
    assert _cold_horizon(prefix, None) == (_PILOT_DEPTH, None)


def test_extension_separates_possible_completion_from_encoding_capacity():
    from multigpubfs.execution_selection import _priced_prefix_extension

    sizes = [1, 2, 4]
    rows = [dict(candidate=k, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                 layer_sizes=sizes, wall_seconds=2., native_seconds=1.,
                 matched_commit_blocks=[.5, .5]) for k in ("a", "b")]
    screen = dict(matched_layer_sizes=sizes, attempts=rows)

    def quote(cap):
        return _priced_prefix_extension(screen, "a", ["a", "b"], 2, 1000, cap,
                                        10000., can_retain=True)

    # The rank space might be mostly unreachable. No lower bound yet.
    assert quote(3)["information"]["completion_credit_possible"]
    # A binary tree through depth four has 31 states. After a single
    # additional expansion at most 7 + 2*4 distinct states are visible.
    rows[1].update(certified_reachable_states=31, certified_diameter_bound=4)
    short = quote(3)
    assert not short["information"]["completion_credit_possible"]
    assert short["information"]["remaining_layer_ceiling"] == 3
    long = quote(64)
    assert long["depth"] == 5
    assert long["extra_parents_ceiling"] == 28
    assert long["information"]["completion_credit_possible"]
    rows[0]["certified_reachable_states"] = 30
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_REACHABILITY"):
        quote(3)


def test_challenger_uses_proof_from_unpriced_arm_and_layer_clock():
    from multigpubfs.pilot_value import rank_challengers

    sizes = [1, 1000, 1]
    rows = [dict(candidate=key, scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                 layer_sizes=sizes, matched_commit_blocks=[time, time], wall_seconds=2.)
            for key, time in (("leader", 1.), ("rival", .1))]
    # The preceding launch cannot be bought in the slot. It still
    # supplied a graph proof. The last hundred states form a chain.
    rows.append(dict(candidate="proof", layer_sizes=sizes, wall_seconds=100.,
                     certified_reachable_states=1101, certified_layer_count=102))

    def quote():
        return rank_challengers(rows, "leader", ["rival"], sizes, 10., domain=10000)["rival"]

    score = quote()
    assert set(score["remaining_inputs"].values()) == {100}
    assert set(score["remaining_layers"].values()) == {100}
    assert max(score["net_seconds"][:4]) < 0 < min(score["net_seconds"][4:])
    assert not score["defer"]
    # Same cardinality, only one more newly discovered layer.
    rows[-1]["certified_layer_count"] = 4
    assert quote()["defer"]


@pytest.mark.parametrize("second_cost, purchase", [(.25, True), (32., False)])
def test_remote_schedule_reprices_optional_fourth_corner(monkeypatch, second_cost, purchase):
    from multigpubfs import execution_selection as selector

    # Isolate the scheduler from the native certificate decoder. The
    # ordinary intervention model still consumes the measured prefix.
    recipes = {key: dict(coordinate_codec="one", generation=op, frontier_bits=bits,
                         route_geometry="requested")
               for key, op, bits in (("p", "scalar", 3), ("q", "scalar", 2),
                                     ("r", "packed", 3), ("s", "packed", 2))}
    template = selector.DENSE_COORDINATE_RECIPES["ranked_dense_affine_cyclic_sparse"]
    monkeypatch.setattr(selector, "DENSE_COORDINATE_RECIPES", dict.fromkeys(recipes, template))
    monkeypatch.setattr(selector, "_coordinate_recipe_evidence", lambda *a, **kw: {"domain": 1 << 30})
    monkeypatch.setattr(selector, "_fixed_coordinate_planes", lambda *a: None)
    monkeypatch.setattr(selector, "_dense_xor_allocation", lambda *a: None)
    monkeypatch.setattr(selector, "_rank_geometry", lambda report: [{"rank": 0}, {"rank": 1}])
    clock, calls = [0.], []
    monkeypatch.setattr(selector, "monotonic", lambda: clock[0])

    def launch(key, target, depth, end):
        calls.append(key)
        cost = dict(p=1., q=second_cost, r=.25, s=.01)[key]
        clock[0] += 4 * cost
        return dict(_prefix_report(depth, 4 * cost), layer_sizes=[1, 4, 16, 64, 256],
                    external_trial=len(calls)-1, layer_committed_seconds=[cost*i for i in range(5)])

    _, evidence = selector._compare_execution(
        _binary_graph(), list(recipes), "balanced", 1000., launch, pilot_depth=4,
        dense_domains=dict.fromkeys(recipes, 1 << 30), dense_recipes=recipes,
        reference_prefix=dict(layer_sizes=[1], stop="LIMIT"),
        pull_cohort=dict(evidence_key="external_launch_schedule", candidates=["p", "q"]))
    assert calls[:3] == ["p", "q", "r"]
    assert ("s" in calls) == purchase
    assert evidence["probe_decisions"][0]["offers"]["s"]["probe"] == purchase



def test_bitmap_shortfall_can_price_arenas_without_hash_ceiling():
    from multigpubfs.execution_selection import _resident_probe
    spec = dict(mode="dense", rotation_full_domain=True, rank_domain=120, n=5,
                rotation_moves=[(), ()], rotation_shifts=1, rank_layout="layout",
                coordinates=[0, 1])
    choices = {"wide": dict(spec, orbit_storage_bits=8), "compact": dict(spec, orbit_storage_bits=2)}
    live = [dict(free_bytes=10000)]
    assert _resident_probe(choices, choices, live, None, {}) is None
    for order in (list(choices), list(reversed(choices))):
        proposal = _resident_probe(order, choices, live, None, {}, bitmap_pressure=True)
        assert proposal["candidate"] == "compact"
        assert proposal["append_only_row_ceiling"] is None


@pytest.mark.parametrize("extra_layer", [False, True])
def test_capped_exact_counts_stop_only_with_consistent_certificate(tmp_path, extra_layer):
    from contextlib import ExitStack
    from hashlib import sha256
    from multigpubfs.production_selection import LocalPilotResult

    graph = _binary_graph(3)
    calls = []
    with ExitStack() as stack:
        pilot = LocalPilotResult(stack, tmp_path / "out")

        def launch(key, target, depth, end):
            calls.append(key)
            target.mkdir()
            data = b'{"terminal":[]}'
            (target / "states.json").write_bytes(data)
            report = dict(_prefix_report(3, .25), status="COMPLETE", reason="FRONTIER_EXHAUSTED",
                          graph_digest=graph.digest(), states_sha256=sha256(data).hexdigest())
            pilot.capture(key, target, report, layout_graph=graph)
            return report

        def run():
            return choose_execution(graph, ("current", "other"), "balanced", monotonic()+100, launch,
                                    pilot_depth=4, pilot_layer_sizes=_layers(3 + extra_layer),
                                    reference_prefix=dict(layer_sizes=_layers(1), stop="EXPOSURE"),
                                    capture_counts=pilot.confirm_direct_counts,
                                    retained_counts=pilot.can_publish_counts)
        if extra_layer:
            with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
                run()
        else:
            key, proof = run()
            assert calls == [key]
            assert proof["speed_status"] == "UNVERIFIED"
            assert pilot.publish(proof)["layer_sizes"] == _layers(3)


def test_equal_crossing_bytes_distinguish_concentrated_ports():
    from multigpubfs.execution_selection import _merge_design

    before = (1, 2, 3, 4, 5)
    options = {(2, 3, 5): (4, "joined"), (1, 3, 5): (3, "split")}
    matrix = [[0]*5 for _ in before]
    matrix[0][3] = matrix[1][3] = 1
    for traffic, port in ((matrix, "prefix_tx"), (list(map(list, zip(*matrix))), "prefix_rx")):
        chosen, design = _merge_design(before, options, peer_bytes=traffic, sent_bytes=2)
        assert chosen == (1, 3, 5)
        rows = design["options"]
        assert [r["reclassified_remote_bytes"] for r in rows] == [2, 2]
        assert [r["peak_port_bytes"][port] for r in rows] == [2, 1]


def test_graph_proof_constrains_other_launchers_and_final_output():
    from multigpubfs.execution_selection import _compare_execution, confirms_execution
    proof = dict(certified_reachable_states=8, certified_diameter_bound=3)
    oracle = dict(proof, layer_sizes=[1], stop="LIMIT")

    def launch(*args):
        return dict(_prefix_report(2, .01), status="COMPLETE", reason="FRONTIER_EXHAUSTED")

    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_REACHABILITY"):
        _compare_execution(_binary_graph(3), ["current", "other"], "balanced", monotonic()+100,
                           launch, reference_prefix=oracle, pilot_depth=4)
    selection = dict(selected="other", screening=dict(graph_bounds=proof))
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_REACHABILITY"):
        confirms_execution(selection, launch())
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_LAYER_BOUND"):
        confirms_execution(selection, dict(_prefix_report(3, .01), layer_sizes=[1, 1, 2, 3]))


@pytest.mark.parametrize("width", [2, 3])
def test_exchange_witness_respects_native_peer_direction_and_tile_mode(width):
    from multigpubfs.execution_selection import _exchange_contrast

    matrix = [[0]*6 for _ in range(6)]
    matrix[0][-1] = 42
    source = dict(candidate="source", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                  layer_sizes=[1, 3, 6], wall_seconds=5., orbit_execution={"devices": list(range(6))},
                  fixed_domain={"domain": 12, "owner_ends": [2, 4, 6, 8, 10, 12]},
                  sent_bytes=42, peer_bytes=matrix)
    groups = {"kept": ("library", (0, 5) if width == 2 else (0, 2, 5)),
              "other": ("library", (1, 4) if width == 2 else (1, 3, 4))}
    programs = dict.fromkeys(groups, dict(owner_ends=list(range(12//width, 13, 12//width))))
    edges = {(i, j): 0 for i in range(6) for j in range(6) if i != j}
    edges[4, 1] = 1

    def offer():
        return _exchange_contrast(list(groups), dict.fromkeys(groups, "source"), groups,
                                  [source], {"source": source}, {"source": [0., 1., 4.]},
                                  {}, None, 20., programs=programs, peer_snapshot=lambda: edges)

    assert offer()["candidate"] == ("kept" if width == 2 else "other")
    edges[1, 4] = 1
    result = offer()
    assert result["candidate"] == "other"
    assert result["merge_design"]["physical_witness"]["staged_payload_bytes"]["peer_bytes"] == 0


def test_exchange_search_cannot_reuse_one_replay_saving_after_a_timeout():
    from multigpubfs.execution_selection import _charge_merge_search

    def price(ceiling, elapsed):
        offer = dict(budget_seconds=ceiling)
        allowed = _charge_merge_search(offer, elapsed)
        return allowed, offer["budget_seconds"]

    assert price(4, 1) == (True, 3)
    assert price(4, 4) == (False, 0)
    assert price(4, 5) == (False, 0)
    assert price(7, 5) == (True, 2)


def test_isolated_timeout_records_committed_depth_without_buying_a_speed_sample(monkeypatch):
    from multigpubfs import _topspin, execution_selection

    def timeout(*args, **kwargs):
        raise _topspin.subprocess.TimeoutExpired("worker", 1., stderr=(
            b"noise\nMGBFS_PROGRESS READY 0.2 0\nMGBFS_PROGRESS LAYER 0.4 1\n"
            b"MGBFS_PROGRESS LAYER 0.7 4\nMGBFS_PROGRESS LAYER 0.8 5"))

    monkeypatch.setattr(_topspin.subprocess, "run", timeout)
    def launch(key, target, depth, end):
        return _topspin._invoke({"max_seconds": None}, {}, end)
    _, evidence = execution_selection._compare_execution(
        _binary_graph(), ["current", "other"], "balanced", monotonic()+100, launch,
        reference_prefix=dict(layer_sizes=[1], stop="LIMIT"))
    row = evidence["attempts"][0]
    assert row["reason"] == "ProfileBudgetExpired"
    assert row["pilot_last_event"] == "LAYER" and row["pilot_observed_depth"] == 3
    assert row["pilot_first_commit_seconds"] == .4 and row["pilot_layer_seconds"] == .7
    assert "scope" not in row and "native_seconds" not in row


@pytest.mark.parametrize("placements", [{}, {"unrelated": "other"}])
def test_live_checkpoint_does_not_require_an_alternate_device_group(placements):
    from multigpubfs.execution_selection import _compare_execution

    class Observed(Exception):
        pass

    def launch(key, target, depth, end, *, live_budget=None):
        assert key == "fixed" and depth == 4
        assert live_budget["commit_layers"] == depth + 1
        assert live_budget["domain"] == 1024
        assert live_budget["observe"] == end
        raise Observed

    launch.live_domains = {"fixed": 1024}
    launch.launch_paths = {"fixed": "library"}
    launch.placement_sources = placements
    with pytest.raises(Observed):
        _compare_execution(_binary_graph(10), ["current", "fixed"], "balanced", monotonic()+100,
                           launch, first_probe="fixed", pilot_depth=4, early_arenas=("fixed",),
                           adaptive_cold_screen=True, capture_counts=lambda *args: False,
                           ready_counts=lambda *args: False, reference_prefix=dict(layer_sizes=[1], stop="LIMIT"))


def test_live_pace_uses_width_changes_and_certified_diameter():
    from multigpubfs.pilot_value import completion_retry

    def estimate(bound):
        details = {}
        decision = completion_retry([1, 8, 2, 1, 4], [0., 1., 2., 3., 4.],
                                    32, 5., 100., 0., live=True, diagnostics=details,
                                    diameter_bound=bound)
        return decision or details

    paths = estimate(None)["layer_scenarios"]
    assert min(paths) < 5 < max(paths)
    assert estimate(5)["layer_scenarios"] == [2]
    assert estimate(4)["decision"] == "INSUFFICIENT_EVIDENCE"


def test_orbit_certificate_finds_a_hidden_common_flag():
    from multigpubfs.physical_coordinates import triangular_orbit_size

    # N has equal rows (1,-1), hence N^2=0. Neither diagonal
    # entry of I+N is one. Translates of e0 span both dimensions.
    cert = dict(domain_kind="invariant-affine-hull", prime=3, domain=9,
                move_linear=[[[2, 2], [1, 0]], [[1, 0], [0, 1]]],
                move_deltas=[[0, 0], [1, 0]])
    assert triangular_orbit_size(cert) == 9
    # Translation along ker N stays on a line despite the same flag.
    cert["move_deltas"][1] = [1, 1]
    assert triangular_orbit_size(cert) == 3
    # A reflection has no unitriangular flag in characteristic three.
    cert["move_linear"][0] = [[2, 0], [0, 1]]
    assert triangular_orbit_size(cert) is None


def test_triangular_orbit_can_span_the_hull_without_filling_it():
    from multigpubfs.physical_coordinates import triangular_orbit_size

    # (x,y,z) -> (x+1,y+x,z) traces a parabola. An independent
    # translation in z gives p^2 states whose affine span is all of F_p^3.
    shear = [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for prime in (3, 5):
        cert = dict(domain_kind="invariant-affine-hull", prime=prime, domain=prime**3,
                    move_linear=[shear, identity], move_deltas=[[1, 0, 0], [0, 0, 1]])
        assert triangular_orbit_size(cert) == prime**2
        # An independent shear fixes zero, but its commutator with
        # the first generator restores translation in y.
        cert["move_linear"].append(shear)
        cert["move_deltas"].append([0, 0, 0])
        assert triangular_orbit_size(cert) == prime**3


def test_equal_logical_cuts_are_priced_before_device_selection(monkeypatch):
    from multigpubfs import experiment_design
    from multigpubfs.execution_selection import _exchange_contrast
    source = dict(candidate="source", scope="MATCHED_PREFIX", reason="PROFILE_LAYER_LIMIT",
                  layer_sizes=[1, 3, 6], wall_seconds=5., orbit_execution={"devices": [7, 2]},
                  fixed_domain={"domain": 10, "owner_ends": [5, 10]}, sent_bytes=12)
    reports = {"source": source}
    for k in ("left", "right"):
        reports[k] = dict(source, candidate=k, wall_seconds=6., sent_bytes=0)
    groups = {"one": ("library", (7,)), "other": ("library", (2,))}
    prices = []
    def quote(anchor, key, ends, *args):
        gain = -1. if key == "one" else 1.
        return dict(probe=gain > 0, model="fixture", budget_seconds=1., net_range_seconds=[gain, gain])
    monkeypatch.setattr(experiment_design, "placement_value", quote)
    offer = _exchange_contrast(
        list(groups), dict.fromkeys(groups, "source"), groups, list(reports.values()), reports,
        dict.fromkeys(reports, [0., 1., 4.]), {}, None, 20., prices=prices)
    assert {v["candidate"] for v in prices} == set(groups)
    assert offer["candidate"] == "other" and offer["budget_seconds"] == 1.


def test_first_measured_exchange_can_precede_cold_baseline(monkeypatch):
    from multigpubfs import execution_selection as selection
    clock = [0.]
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])
    calls = []
    class SecondLaunch(Exception):
        pass
    def launch(key, target, depth, end, **kwargs):
        calls.append(key)
        if len(calls) == 2:
            raise SecondLaunch
        clock[0] += 1.
        allocation = dict(scope="FIXED_DEVICE_ARENAS", domain=1 << 30, bits=2,
                          owner_ends=[1 << 24, 1 << 25], allocated_bytes_by_rank=[150000000]*2)
        return dict(_prefix_report(depth, .5), orbit_full_domain_allocation=allocation,
                    devices=[7, 2], topspin_rank_layout="permutations", sent_bytes=12,
                    layer_committed_seconds=[.5*i/depth for i in range(depth+1)],
                    topspin_rank_domain=1 << 30, orbit_full_domain_certified=True)
    launch.placement_sources = {"merged": "fixed"}
    launch.cost_groups = {"fixed": ("library", (7, 2)), "merged": ("library", (7,))}
    with pytest.raises(SecondLaunch):
        selection._compare_execution(
            _binary_graph(), ("current", "fixed", "merged"), "balanced", 100., launch,
            first_probe="fixed", pilot_depth=4, screen_width=2, adaptive_cold_screen=True,
            reference_prefix=dict(layer_sizes=[1], stop="LIMIT"))
    assert calls == ["fixed", "merged"]


def test_joint_basis_ownership_prices_only_compatible_prefixes(monkeypatch):
    from multigpubfs import execution_selection as selection

    sizes = [1, 2, 100, 400, 10_000]
    domain = 1 << 15
    keys = ("control", "candidate", "peer", "other")
    monkeypatch.setattr(selection, "DENSE_LAYOUT_CONTROLS", dict.fromkeys(keys[1:], "control"))
    outcome = "CANONICAL_FASTER_OR_CONTRADICTORY_TIMING"
    monkeypatch.setattr(selection, "_coordinate_layout_comparison", lambda *_: outcome)
    measure = dict(total=domain, exact=True, cut_envelope=((1, domain),))
    proposal = dict(construction="interval_busiest", owner_reassignment_possible=True,
                    basis_proof=dict(proposed_measure=measure))
    recipes = {k: dict(coordinate_proposal=proposal, generation="direct") for k in keys[1:]}
    rows = {k: dict(candidate=k, layer_sizes=sizes, wall_seconds=503., scope="MATCHED_PREFIX",
                    reason="PROFILE_LAYER_LIMIT", certified_reachable_states=domain,
                    rank_geometry=[dict(batch=32)], admitted_batches=[32], admitted_queue_capacities=[64],
                    pilot_launch_mode="isolated") for k in ("control", "peer", "other")}
    rows["other"]["admitted_batches"] = [16]
    times = dict.fromkeys(rows, [0., 1., 3., 103., 503.])

    def offer():
        return selection._basis_replay_value("candidate", "control", proposal, rows, times,
                                             dict.fromkeys(keys, domain), 50_000., recipes=recipes)

    price = offer()
    assert price["observations"] == ["control", "peer"] and price["probe"]
    assert price["replay_cut_bounds"]["rank_cut"] == (503, 503)
    assert price["eligible_incumbents"] == ["control"]
    outcome = "MATCHED_CANONICAL_CONTROL_UNAVAILABLE"
    assert offer()["observations"] == ["control"]
    outcome = dict(control="control")
    assert offer()["eligible_incumbents"] == ["control", "peer"]
    rows["peer"]["wall_seconds"] = 50_000.
    assert not offer()["probe"]
    rows["peer"]["pilot_launch_mode"] = "resident"
    assert offer()["observations"] == ["control"] and offer()["probe"]


@pytest.mark.parametrize("p,width,nodes", [(2, 4, (0, 1, 0)), (7, 2, (0, 1, 0, 2, 1)),
                                         (11, 2, (0, 1, 1, 0))])
def test_uneven_cyclic_translation_traffic(p, width, nodes):
    from types import SimpleNamespace
    from multigpubfs.affine_owner_coordinates import cyclic_measure

    world = len(nodes)
    identity = tuple(tuple(int(i == j) for i in range(width)) for j in range(width))
    biases = ((0,)*width, (p-1,)*width, tuple(i % p for i in range(width)), (p-1,)*width)
    chart = SimpleNamespace(domain=p**width, prime=p, M=(identity,)*len(biases), c=biases)
    result = cyclic_measure(chart, world, rank_nodes=nodes)
    sent, received, network = [0]*world, [0]*world, [0]*len(set(nodes))
    labels = []
    for bias in biases:
        cut = 0
        for x in range(chart.domain):
            y = sum(((x // p**i + b) % p) * p**i for i, b in enumerate(bias))
            a, b = x % world, y % world
            cut += a != b
            sent[a] += a != b
            received[b] += a != b
            network[nodes[a]] += nodes[a] != nodes[b]
        labels.append(cut)
    assert result["by_label"] == tuple(labels)
    assert result["by_source"] == tuple(sent) and result["by_destination"] == tuple(received)
    assert result["inter_node"]["by_source"] == result["inter_node"]["by_destination"] == tuple(network)
    for scope in result, result["inter_node"]:
        assert sum(n for _, n in scope["cut_envelope"]) == chart.domain
        assert sum(d*n for d, n in scope["cut_envelope"]) == scope["total"]


def test_matched_route_can_widen_only_the_unsaturated_source():
    from multigpubfs.execution_selection import _cohort_comparison

    layers = [1, 16, 24, 32]
    offer = dict(kind="route", proposed_batch=16, alternatives={"arm": dict(replacement="arm")})

    def cohort(batch, limits, times):
        plans = [dict(world=2, shards=1, state_bytes=8, capacity=64, batch=batch) for _ in limits]
        row = dict(candidate="arm", layer_sizes=layers, reason="PROFILE_HASH_FOOTPRINT",
                   rank_geometry=plans, admitted_batches=list(limits), admitted_queue_capacities=list(limits),
                   native_seconds=times[-1], wall_seconds=times[-1]+1,
                   cyclic_phase_rank=dict(shape=[dict(producer_rows=n) for n in limits]),
                   committed_route=dict(stamps=times, ranks=[dict(queue_batch_ceiling=n) for n in limits]))
        return dict(attempts=[row], selected="arm", status="FIXED_DOMAIN_CAPACITY",
                    matched_layer_sizes=layers, hash_storage_proof={"minimum": 1},
                    selected_fixed_domain={"domain": 128}, final_round_skipped="HASH_STORAGE_LOWER_BOUND")

    original = cohort(8, (4, 4), [0., 1., 3., 6.])
    def compare(limits, times=(0., 1., 2., 3.5)):
        record = {}
        result = _cohort_comparison(original, cohort(16, limits, times), offer, record)
        return result, record

    result, proof = compare((4, 8))
    assert result == "PROJECTED_MATCHED_CONTINUATION"
    assert proof["widened_ranks"] == {"arm": [1]}
    assert proof["continuation"]["arm"]["admitted_parent_limits"] == [8, 12]
    assert compare((4, 4))[0] == "WIDER_ROUTE_NOT_INSTALLED"
    assert compare((3, 8))[0] == "ROUTE_RECEIPT_UNAVAILABLE"
    assert compare((4, 8), (0., 1., 4., 8.))[0] == "UNCONFIRMED_PHASE_GAIN"

    # A slower restart pays back on a proved orbit, but not necessarily
    # if only the pending frontier remains. Never infer this from capacity.
    costly = cohort(16, (4, 8), [0., 1., 2., 3.5])
    costly["attempts"][0]["wall_seconds"] = 10.
    assert _cohort_comparison(original, costly, offer, {}) == "UNCONFIRMED_PHASE_GAIN"
    original["attempts"][0]["certified_reachable_states"] = 120
    assert _cohort_comparison(original, costly, offer, {}) == "PROJECTED_MATCHED_CONTINUATION"
    costly["attempts"][0]["certified_reachable_states"] = 121
    with pytest.raises(RuntimeError, match="INCONSISTENT_PREFIX_REACHABILITY"):
        _cohort_comparison(original, costly, offer, {})


@pytest.mark.parametrize("capacity", [47, 100])
def test_resident_offer_inverts_actual_admission_before_pricing(capacity):
    from multigpubfs.resident_route import resident_offers, _projected_width

    layers = [1, 4, 12, 50]
    plans = [dict(batch=16, capacity=capacity, world=2, shards=1, queue_capacity=32)] * 2
    ranks = [dict(queue_batch_ceiling=q, actual_queue_capacity=32, reserve_bytes=0,
                  product_route_generators=1, bitmap_storage_bytes=32, storage_allocated_bytes=0,
                  owner_control_allocated_bytes=0, transport_device_peak_bytes=32,
                  transport_allocated_bytes=32, frontier_workspace_bytes=0,
                  batch_route_scratch_bytes=0, queues_allocated_bytes=32,
                  owner_spill_allocated_bytes=0) for q in (3, 8)]
    row = dict(candidate="arm", rank_geometry=plans, admitted_batches=[8, 16],
               layer_sizes=layers, reason="PROFILE_HASH_FOOTPRINT", native_seconds=3.,
               pilot_launch_mode="resident", wall_seconds=4.,
               committed_route=dict(stamps=[0., 1., 2., 3.], ranks=ranks))
    evidence = dict(status="FIXED_DOMAIN_CAPACITY", selected="arm", attempts=[row],
                    final_round_skipped="HASH_STORAGE_LOWER_BOUND",
                    matched_layer_sizes=layers, selected_fixed_domain=dict(domain=512))
    inventory = [dict(free_bytes=4096, additional_reserve_bytes=0)] * 2
    offer, = resident_offers(evidence, inventory, 60.)
    limits = offer["alternatives"]["arm"]["by_rank"]
    assert [_projected_width(rank, 16) for rank in limits] == [3, 8]

    def useful(request):
        return [min(max(layers[:-1]), q*request//16) for q in (3, 8)]

    target = offer["proposed_batch"]
    assert 16 < target <= capacity
    assert [r["projected_live_batch"] for r in limits] == useful(capacity) == useful(target)
    assert useful(target-1) != useful(target)


def test_external_opening_counts_dependent_contrasts_without_launching_them(monkeypatch):
    from types import SimpleNamespace
    from multigpubfs import execution_selection as selection
    from multigpubfs.distributed_launch import _external_launch_schedule

    plans = ("isolated", "anchor", "change")
    specs = dict(route_geometry="requested", expansion="push", color_control=False, control=None,
                 execution_control=None, generation="direct")
    monkeypatch.setattr(selection, "DENSE_COORDINATE_RECIPES", {
        key: SimpleNamespace(**specs, coordinate_control="anchor" if key == "change" else None)
        for key in plans})
    monkeypatch.setattr(selection, "_comparison_controls", lambda *a, **kw: {"change": ["anchor"]})
    monkeypatch.setattr(selection, "admission_only_execution_eligible", lambda key: key == "reference")
    arm = dict(coordinate_codec="a", generation="direct", frontier_bits=3)
    recipes = dict(anchor=arm, change=dict(arm, frontier_bits=2),
                   isolated=dict(arm, coordinate_codec="b", owner_layout="interval"))
    for order in (plans, plans[::-1]):
        schedule = _external_launch_schedule([{}, {}], ("reference", *order), dict.fromkeys(plans, 100),
                                             recipes, {}, rank_nodes=(0, 1))
        assert schedule["candidates"] == ["reference", "anchor"]


def test_cold_screen_charges_dormant_controls_without_counting_them_as_contrasts(monkeypatch):
    from multigpubfs import execution_selection as selection

    controls = {"layout": ("control",), "conditional": ("layout",),
                "conditional2": ("conditional",), "joint": ("first", "second"),
                "second": ("first",)}
    monkeypatch.setattr(selection, "_comparison_controls", lambda *args, **kw: controls)
    monkeypatch.setattr(selection, "_contingent_arms", lambda: {"conditional", "conditional2"})
    alternatives = ("control", "layout", "conditional", "conditional2", "joint", "first", "second")
    for tail in (alternatives, alternatives[::-1]):
        pool = ("current", *tail)
        chosen = selection._screening_cohort(pool, len(pool), "balanced")
        # The triangle identifies two differences. Adding two dormant
        # treatments to the layout gives only one unconditional difference.
        assert chosen[:4] == ("current", "first", "second", "joint")
        assert set(chosen) == set(pool)
        assert chosen.index("layout") < chosen.index("conditional") < chosen.index("conditional2")


def test_heterogeneous_screen_prices_each_replay_and_tail_on_its_own_devices():
    from multigpubfs.execution_selection import _screen_offer

    slow, fast = ("library", (0, 1)), ("library", (1, 0))
    paths = {"base": slow, "peer": fast, "a": fast, "b": slow}
    rows = [dict(candidate=k, scope="MATCHED_PREFIX", wall_seconds=w, layer_sizes=[1, 4])
            for k, w in (("base", 9.), ("peer", 1.))]

    def quote(tail, seconds):
        return _screen_offer(["base", "peer", *tail], 2, rows, {}, 2, seconds, set(),
                             "balanced", cost_groups=paths)

    # One more visit to both placements costs ten seconds, as does
    # repeating the matched comparison. The order cannot change that.
    for tail in (["a", "b"], ["b", "a"]):
        offer, stop = quote(tail, 19.)
        assert offer == 0 and stop["expected_known_seconds"] == 10.
        assert stop["measured_prefix_seconds"] == 10.
        assert stop["available_seconds"] == 9.
    assert quote(["a", "b"], 20.) == (1., None)
    assert quote(["b", "a"], 20.) == (9., None)
    assert quote(["unknown"], 13.) == (3., None)

    # A second matched observation on the same ordered group updates
    # its posterior expectation. A censored wall does not enter it.
    paths.update(other=fast, censored=fast)
    rows.extend([dict(candidate="other", scope="MATCHED_PREFIX", wall_seconds=3., layer_sizes=[1, 4]),
                 dict(candidate="censored", wall_seconds=200., reason="PILOT_DEADLINE")])
    _, stop = _screen_offer(["base", "peer", "other", "censored", "a", "b"],
                            4, rows, {}, 2, 20., set(), "balanced", cost_groups=paths)
    assert stop["expected_known_seconds"] == 11.
