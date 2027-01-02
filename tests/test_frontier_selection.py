import pytest

from multigpubfs import GraphDefinition
from multigpubfs.memory_admission import (TraversalMemory, automatic_dense, dense_product_candidate, ranked_dense_arms,
                                         compile_traversal_arms, reduced_hash_generators, resolve_traversal_memory)


@pytest.mark.parametrize("env,options,expected", [
    ({"MGBFS_SEGMENT_STRATEGY": "warp"}, {}, "warp"),
    ({"MGBFS_SEGMENT_STRATEGY": "warp"}, {"segment_strategy": "atomic"}, "atomic"),
    ({"MGBFS_SEGMENT_STRATEGY": "batch", "MGBFS_SEGMENT_HASH_SERIES": "0"}, {}, "batch"),
    ({"MGBFS_SEGMENT_HASH_SERIES": "0"}, {}, "warp"),
    ({}, {}, "batch"),
])
def test_shared_traversal_strategy_precedence(env, options, expected):
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    capabilities = {"segmented_strategies_v1": {"batch": True},
                    "segmented_hash_series_v1": True, "segmented_warp_hash_safe_v1": True}
    memory = resolve_traversal_memory(graph, "maxmemory", capabilities, env, options, lambda: [])
    assert memory.strategy == expected
    assert "segment_strategy" not in memory.launch_options


@pytest.mark.parametrize("value,capability,error", [
    ("0", False, None), ("1", True, None),
    ("1", False, "BITMAP_AFFINE_BINARY_NATIVE_ABI_MISSING"),
    ("unsupported", True, "BITMAP_AFFINE_BINARY_OPTION"),
])
def test_explicit_affine_binary_request_never_silently_uses_old_runtime(value, capability, error):
    from multigpubfs import memory_admission as policy

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    features = {policy.BITMAP_AFFINE_BINARY_ABI: capability}
    env = {policy.DENSE_AFFINE_BINARY_ENV: value}
    if error is not None:
        with pytest.raises((ValueError, RuntimeError), match=error):
            resolve_traversal_memory(graph, "balanced", features, env, {}, lambda: [])
    else:
        assert resolve_traversal_memory(graph, "balanced", features, env, {}, lambda: []).backend == "segmented24"
    assert policy.explicit_frontier_environment(env) is (value != "0")


def test_dense_traversal_validates_resolved_strategy():
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    env = {"MGBFS_SEGMENT_STRATEGY": "warp"}
    options = {"bitmap_frontier": "dense"}
    with pytest.raises(ValueError, match="DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP"):
        resolve_traversal_memory(graph, "balanced", {}, env, options, lambda: [])
    memory = resolve_traversal_memory(graph, "balanced", {}, env, dict(options, segment_strategy="atomic"),
                                     lambda: [])
    assert (memory.backend, memory.strategy) == ("permutation_bitmap", "atomic")


@pytest.mark.parametrize("archive", [False, True])
def test_shared_semantic_request_pins_nested_inputs_and_physical_rank_order(archive, monkeypatch):
    from dataclasses import FrozenInstanceError

    from multigpubfs import memory_admission as policy

    monkeypatch.setattr(policy, "monotonic", lambda: 100.0)
    graph = GraphDefinition.permutation([[1, 2, 3, 0]], list(range(4)))
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_CYCLIC_PHASE_ABI, "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        "segmented_packet_transport_v1", "bitmap_dense_product_archive_v1", "graph_save_all_states_v1",
    ), True)
    caps["segmented_strategies_v1"] = {"batch": True}
    ranks = [dict(device=device, free_bytes=1 << 20) for device in (7, 3)]
    env, nodes = {"policy_note": ["original"]}, ["node-b", "node-a"]
    request = policy.TraversalRequest.build(
        graph, "maxmemory", "auto", policy.TraversalOutput.requested(archive), caps, env, {},
        world=2, compact_allowed=True, rank_nodes=nodes, max_seconds=300, deadline=12345.0, inventory=ranks,
    )
    caps[policy.BITMAP_CYCLIC_PHASE_ABI] = False
    caps["segmented_strategies_v1"]["batch"] = False
    ranks[0]["free_bytes"] = 0
    ranks.reverse()
    env["policy_note"][0] = "changed"
    nodes.reverse()
    with pytest.raises(FrozenInstanceError):
        request.deadline = 54321.0
    assert request.capabilities["segmented_strategies_v1"] == {"batch": True}
    assert request.environment["policy_note"] == ["original"]
    assert request.rank_nodes == ("node-b", "node-a")
    prepared = policy.preliminary_traversal_candidates(
        request, lambda: pytest.fail("a frozen inventory must not be reacquired"),
    )
    baseline = TraversalMemory("segmented24", "batch", "BASELINE", {})
    arms = prepared.compile(baseline, lambda _: baseline, balanced_key="control")
    key = policy.DENSE_CYCLIC_PHASE_ARM
    assert key in arms and f"{key}_materialized" in arms
    assert {arm.recipe.frontier_bits for arm in arms.values() if arm.recipe is not None} == {3}
    assert prepared.request.inventory == [dict(device=device, free_bytes=1 << 20) for device in (7, 3)]
    assert prepared.request.deadline == 12345.0 and prepared.request.max_seconds == 300
    assert prepared.request.output is policy.TraversalOutput.requested(archive)
    assert prepared.excluded[policy.DENSE_PRIME_PHASE_ARM]["reason"] == "PRIME_PHASE_NATIVE_ABI_UNAVAILABLE"
    from dataclasses import replace
    from multigpubfs.traversal_catalog import TraversalCatalog

    context = {"native": "same-native-sha", "cuda": "same-cuda-sha"}
    catalog = TraversalCatalog.freeze(
        prepared.request, prepared.dense, prepared.dense_geometry, arms, prepared.excluded,
        baseline=baseline, portfolio=True, resources={}, context=context,
    )
    peer_request = replace(prepared.request, deadline=54321.0)  # A peer's monotonic clock is not portable.
    received = TraversalCatalog.receive(catalog.wire(), peer_request, context=context)
    restored_baseline, restored_dense, geometry, restored, exclusions, enabled = received.plans({})
    assert enabled and restored_baseline == baseline and restored_dense == prepared.dense
    assert geometry == prepared.dense_geometry and restored == arms and exclusions == prepared.excluded
    with pytest.raises(ValueError, match="TRAVERSAL_CATALOG_DIGEST"):
        TraversalCatalog.receive(dict(catalog.wire(), payload=catalog.payload_json + " "), peer_request, context=context)
    with pytest.raises(ValueError, match="TRAVERSAL_CATALOG_REQUEST_BINDING"):
        TraversalCatalog.receive(catalog.wire(), replace(peer_request, output=policy.TraversalOutput.requested(not archive)),
                                 context=context)
    with pytest.raises(ValueError, match="TRAVERSAL_CATALOG_REQUEST_BINDING"):
        TraversalCatalog.receive(catalog.wire(), peer_request, context=dict(context, cuda="other-cuda-sha"))
    unsupported = policy.TraversalRequest.build(
        graph, "balanced", "auto", request.output, {}, {}, {}, world=2, compact_allowed=True,
    )
    empty = policy.preliminary_traversal_candidates(
        unsupported, lambda: pytest.fail("unsupported codecs must retain the lazy exact fallback"),
    )
    assert empty.dense is None and not empty.coordinate_arms and empty.request.inventory is None


@pytest.mark.parametrize("expiry", ["never", "before", "during"])
def test_shared_phase_catalog_uses_absolute_deadline_before_compilers_and_inventory(expiry, monkeypatch):
    from dataclasses import replace

    from multigpubfs import memory_admission as policy, workload_geometry
    from multigpubfs.permutation_coordinates import PermutationCoordinates, PrimePhaseCoordinates

    # Ambient29! cannot be a scalar bitmap domain; both exact phase codecs have
    # domain29. This exercises the real shared consumer without a Dense probe
    # acquiring inventory before the coordinate analysis under test.
    graph = GraphDefinition.permutation([list(range(1, 29)) + [0]], list(range(29)))
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_CYCLIC_PHASE_ABI, policy.BITMAP_PRIME_PHASE_ABI,
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1",
    ), True)
    clock = [100.0]
    monkeypatch.setattr(policy, "monotonic", lambda: clock[0])
    if expiry == "before":
        def unexpected_compile(*args, **kwargs):
            pytest.fail("an expired shared deadline must precede phase compilation")

        monkeypatch.setattr(PermutationCoordinates, "compile", unexpected_compile)
        monkeypatch.setattr(PrimePhaseCoordinates, "compile", unexpected_compile)
    elif expiry == "during":
        original_recover = workload_geometry._recover_cyclic_order

        def recover(block, generators, check):
            clock[0] = 110.0
            return original_recover(block, generators, check)

        monkeypatch.setattr(workload_geometry, "_recover_cyclic_order", recover)
    inventory_calls = []

    def inventory():
        inventory_calls.append(True)
        return [dict(device=device, free_bytes=1 << 20) for device in (7, 3)]

    request = policy.TraversalRequest.build(
        graph, "balanced", "auto", policy.TraversalOutput.LAYER_COUNTS, features, {}, {},
        world=2, compact_allowed=True, deadline=100.0 if expiry == "before" else 110.0,
    )
    prepared = policy.preliminary_traversal_candidates(request, inventory)
    assert prepared.dense is None
    baseline = TraversalMemory("segmented24", "batch", "BASELINE", {})
    plans = prepared.compile(baseline, lambda _: baseline, balanced_key="current")
    # Only a completed certificate bounds the fallback. One labelled
    # generator acts on the 29 possible phases, with arbitrary rank skew.
    expected = {"queue_capacity": 29} if expiry == "never" else {}
    assert plans["current"].memory == replace(baseline, launch_options=expected)
    assert prepared.request.deadline == request.deadline
    phase_keys = (policy.DENSE_CYCLIC_PHASE_ARM, policy.DENSE_PRIME_PHASE_ARM)
    if expiry != "never":
        assert not prepared.coordinate_arms and not inventory_calls
        assert prepared.request.inventory is None
        for key, prefix in zip(phase_keys, ("CYCLIC", "PRIME")):
            assert prepared.excluded[key] == {
                "status": "ANALYSIS_UNVERIFIED", "reason": f"{prefix}_PHASE_COMPILE_DEADLINE",
            }
    else:
        assert inventory_calls == [True]
        assert {arm.recipe.candidate for arm in prepared.coordinate_arms} == set(phase_keys)
        for key in phase_keys:
            assert plans[key].rank_domain == 29
            assert prepared.excluded.get(key) is None


@pytest.mark.parametrize("preset,expected", [("balanced", "compact"), ("maxmemory", "exact")])
def test_shared_portfolio_can_change_only_the_segmented_exchange(preset, expected):
    from multigpubfs.api import _traversal_exchange_env

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    baseline = TraversalMemory("segmented24", "warp", "DEFAULT", {"shards": 8})
    caps = {"segmented_exact_exchange_v1": True, "segmented_packet_transport_v1": True}

    def compile_arms(world=2, env=None, endpoint=True, features=None):
        return compile_traversal_arms(
            graph, preset, baseline, lambda _: baseline, caps if features is None else features, env or {},
            balanced_key="current", automatic=True, compact_allowed=endpoint, save_all_states=True, world=world,
        )

    key = f"segmented_exchange_{expected}"
    arm = compile_arms()[key]
    assert arm.preset == preset
    assert (arm.memory.backend, arm.memory.strategy, arm.memory.workers) == (
        baseline.backend, baseline.strategy, baseline.workers,
    )
    assert arm.memory.launch_options == dict(baseline.launch_options, transport=expected)
    for external in (False, True):
        packet_key = "MGBFS_SEGMENT_PACKET_CONTROL_ADDR"
        settings = _traversal_exchange_env({}, caps, 2, expected, preset, False,
                                           lambda: "127.0.0.1:12345", external=external)
        assert settings["MGBFS_SEGMENT_EXACT_EXCHANGE"] == "1"
        assert (packet_key in settings) == (expected == "compact")
    assert key not in compile_arms(world=1)
    assert key not in compile_arms(endpoint=False)
    assert key not in compile_arms(features={"segmented_exact_exchange_v1": True})
    assert key not in compile_arms(env={"MGBFS_SEGMENT_EXACT_EXCHANGE": "1"})
    if preset == "balanced":
        plans = compile_traversal_arms(
            graph, preset, baseline, lambda _: baseline,
            dict(caps, segmented_generation_transfer_v1=True), {},
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=False, world=2,
        )
        assert key not in plans
        assert plans["hash_generation_control"].memory.launch_options == arm.memory.launch_options
        assert "hash_generation_adaptive" not in plans
        plans = compile_traversal_arms(
            graph, preset, baseline, lambda _: baseline,
            dict(caps, segmented_generation_transfer_v1=True, segmented_hash_generation_receipt_v1=True), {},
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=False, world=2,
        )
        assert plans["hash_generation_adaptive"].memory.workers.generation_transfer == "auto"


@pytest.mark.parametrize("preset,transport", [("balanced", "compact"), ("maxmemory", "exact")])
def test_shared_portfolio_combines_alternate_hash_dedup_and_transport(preset, transport):
    from multigpubfs.memory_admission import HASH_DEDUP_ALTERNATE, HASH_DEDUP_EXCHANGES

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})
    caps = {"segmented_exact_exchange_v1": True, "segmented_packet_transport_v1": True,
            "segmented_hash_series_v1": True, "segmented_warp_hash_safe_v1": True,
            "segmented_strategies_v1": {"batch": True, "warp": True}}

    def compile_arms(env=None, *, endpoint=True, archive=False, memory=baseline):
        return compile_traversal_arms(
            graph, preset, memory, lambda _: memory, caps, env or {}, balanced_key="current",
            automatic=True, compact_allowed=endpoint, save_all_states=archive, world=2,
        )

    arms = compile_arms()
    joint_key = f"{HASH_DEDUP_ALTERNATE}_{transport}"
    assert set(arms).intersection(HASH_DEDUP_EXCHANGES) == {joint_key}
    baseline_exchange = arms[f"segmented_exchange_{transport}"]
    alternate = arms[HASH_DEDUP_ALTERNATE]
    joint = arms[joint_key]
    assert joint.preset == alternate.preset == baseline_exchange.preset == preset
    assert baseline_exchange.memory.strategy == "batch"
    assert joint.memory.strategy == alternate.memory.strategy == "warp"
    assert joint.memory.launch_options == baseline_exchange.memory.launch_options
    assert alternate.memory.launch_options == baseline.launch_options
    assert joint.memory.workers == baseline.workers
    assert joint_key not in compile_arms({"MGBFS_SEGMENT_STRATEGY": "batch"})
    assert joint_key not in compile_arms({"MGBFS_SEGMENT_EXACT_EXCHANGE": "1"})
    assert joint_key not in compile_arms(memory=TraversalMemory("segmented24", "batch", "PINNED",
                                                              {"transport": transport}))
    assert joint_key not in compile_arms(endpoint=False)
    assert joint_key not in compile_arms(archive=True)


@pytest.mark.parametrize("preset", ["balanced", "maxmemory"])
def test_hash_retention_compiles_only_when_reversible_and_unpinned(preset):
    graph = GraphDefinition.permutation([[1, 2, 0], [2, 0, 1]], [0, 1, 2])
    directed = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})
    caps = {"segmented_hash_history_retention_v1": True}
    key = "MGBFS_SEGMENT_FULL_HISTORY"

    def compile_arms(definition=graph, env=None, features=caps, archive=False):
        return compile_traversal_arms(
            definition, preset, baseline, lambda _: baseline, features, env or {},
            balanced_key="current", automatic=True, compact_allowed=False, save_all_states=archive, world=2,
        )

    alternative = compile_arms()["hash_full_history"]
    assert alternative.preset == preset
    assert alternative.memory.compile_launch({"existing": "value"}) == (
        baseline.launch_options, {"existing": "value", key: "1"},
    )
    assert key not in compile_arms()["current"].memory.compile_launch({})[1]
    assert "hash_full_history" not in compile_arms(directed)
    assert "hash_full_history" not in compile_arms(env={key: "0"})
    assert "hash_full_history" not in compile_arms(features={})
    assert "hash_full_history" not in compile_arms(archive=True)


def test_generic_loop_filter_uses_a_matched_batch_exact_recipe():
    graph = GraphDefinition.permutation([[1, 2, 0, 3], [0, 1, 3, 2]], [0, 0, 0, 1])
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})
    caps = {"segmented_loop_free_route_v1": True}
    setting = "MGBFS_SEGMENT_LOOP_FREE_ROUTE"

    def plans(world=2, env=None, features=caps, archive=False):
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, features, env or {},
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=archive, world=world,
        )

    assert plans()["hash_loop_free"].memory.compile_launch({}) == (
        {"shards": 8, "transport": "exact"}, {setting: "1"},
    )
    assert plans()["current"].memory.compile_launch({}) == ({"shards": 8}, {})
    assert "hash_loop_free" not in plans(world=1)
    assert "hash_loop_free" not in plans(env={setting: "0"})
    assert "hash_loop_free" not in plans(features={})
    assert "hash_loop_free" not in plans(archive=True)


def test_wide_sender_filter_reuses_an_identical_compact_control():
    from multigpubfs.memory_admission import (
        REDUCED_WIDE_FILTER_ARM, REDUCED_WIDE_FILTER_CONTROL,
        WIDE_SENDER_FILTER_ARM, WIDE_SENDER_FILTER_AUTO_ABI, WIDE_SENDER_FILTER_CONTROL, WIDE_SENDER_FILTER_ENV,
        compact_hash_pilot_group,
    )

    wide = GraphDefinition.permutation([[1, 2, 0]], [-2, 0, 1])
    narrow = GraphDefinition.permutation([[1, 2, 0]], [2, 0, 1])
    caps = dict.fromkeys(("segmented_packet_transport_v1", "segmented_generation_transfer_v1",
                          "segmented_wide_sender_filter_v1", WIDE_SENDER_FILTER_AUTO_ABI), True)
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})

    def plans(graph=wide, *, memory=baseline, preset="balanced", features=caps, env=None, world=2,
              compact=True, archive=False):
        return compile_traversal_arms(
            graph, preset, memory, lambda _: memory, features, env or {},
            balanced_key="current", automatic=True, compact_allowed=compact, save_all_states=archive, world=world,
        )

    for preset in ("balanced", "maxmemory"):
        compiled = plans(preset=preset)
        control, candidate = [compiled[key] for key in (WIDE_SENDER_FILTER_CONTROL, WIDE_SENDER_FILTER_ARM)]
        assert control.preset == candidate.preset == preset
        off, on = [arm.memory.compile_launch({}) for arm in (control, candidate)]
        assert on[0] == off[0] == {"shards": 8, "transport": "compact"}
        assert off[1].pop(WIDE_SENDER_FILTER_ENV) == "0"
        assert on[1].pop(WIDE_SENDER_FILTER_ENV) == "auto"
        assert on[1] == off[1] == {"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "0"}
    folded_graph = GraphDefinition.permutation([[1, 2, 0], [1, 2, 0], [0, 1, 2]], wide.start)
    for preset in ("balanced", "maxmemory"):
        compiled = plans(graph=folded_graph, preset=preset, features=dict(caps, segmented_generator_reduction_v1=True))
        assert WIDE_SENDER_FILTER_ARM not in compiled
        assert compact_hash_pilot_group(compiled)[-2:] == (REDUCED_WIDE_FILTER_CONTROL, REDUCED_WIDE_FILTER_ARM)
        assert compiled["current"].memory.workers.reduce_generators is None
        assert compiled["hash_generator_reduced"].memory.workers.reduce_generators == "1"
        off, on = [compiled[key].memory.compile_launch({}) for key in
                   (REDUCED_WIDE_FILTER_CONTROL, REDUCED_WIDE_FILTER_ARM)]
        assert on[0] == off[0] == {"shards": 8, "transport": "compact"}
        assert off[1].pop(WIDE_SENDER_FILTER_ENV) == "0"
        assert on[1].pop(WIDE_SENDER_FILTER_ENV) == "auto"
        assert on[1] == off[1] == {
            "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "0", "MGBFS_SEGMENT_REDUCE_GENERATORS": "1",
        }
    assert REDUCED_WIDE_FILTER_ARM not in plans(graph=folded_graph)
    assert WIDE_SENDER_FILTER_ARM in plans(graph=folded_graph)
    for options in (dict(graph=narrow), dict(world=1), dict(compact=False), dict(archive=True),
                    dict(features=dict(caps, **{WIDE_SENDER_FILTER_AUTO_ABI: False})),
                    dict(env={WIDE_SENDER_FILTER_ENV: "0"}), dict(memory=TraversalMemory(
                        "segmented24", "batch", "DEFAULT", {"resident_alphabet8": True},
                    ))):
        assert WIDE_SENDER_FILTER_ARM not in plans(**options)


def test_wide_sender_filter_compiles_matched_certified_boundary_route():
    from multigpubfs.memory_admission import (
        BOUNDARY_WIDE_FILTER_ABI, BOUNDARY_WIDE_FILTER_ARM, BOUNDARY_WIDE_FILTER_CONTROL, WIDE_SENDER_FILTER_ARM,
        WIDE_SENDER_FILTER_AUTO_ABI, WIDE_SENDER_FILTER_ENV, compact_hash_pilot_group,
    )

    degree = 8
    generators = [list(range(degree)) for _ in range(degree - 1)]
    for edge, generator in enumerate(generators):
        generator[edge], generator[edge + 1] = generator[edge + 1], generator[edge]
    graph = GraphDefinition.permutation(generators[::-1], [-300] * (degree - 1) + [70_000])
    caps = dict.fromkeys(("segmented_packet_transport_v1", "segmented_generation_transfer_v1",
                          "segmented_hash_generation_receipt_v1", "segmented_wide_sender_filter_v1",
                          WIDE_SENDER_FILTER_AUTO_ABI, BOUNDARY_WIDE_FILTER_ABI), True)
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})

    def plans(features):
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, features, {},
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=False, world=2,
        )

    compiled = plans(caps)
    assert WIDE_SENDER_FILTER_ARM not in compiled
    assert compact_hash_pilot_group(compiled) == (BOUNDARY_WIDE_FILTER_CONTROL, BOUNDARY_WIDE_FILTER_ARM)
    off, on = (compiled[key].memory.compile_launch({}) for key in
               (BOUNDARY_WIDE_FILTER_CONTROL, BOUNDARY_WIDE_FILTER_ARM))
    assert off[0] == on[0] == {"shards": 8, "transport": "compact"}
    assert off[1].pop(WIDE_SENDER_FILTER_ENV) == "0"
    assert on[1].pop(WIDE_SENDER_FILTER_ENV) == "auto"
    assert off[1] == on[1] == {"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "0", "MGBFS_SEGMENT_LOOP_FREE_ROUTE": "1"}
    assert compiled["hash_generation_adaptive"].memory.workers.loop_free_route is None
    stale = plans(dict(caps, **{BOUNDARY_WIDE_FILTER_ABI: False}))
    assert BOUNDARY_WIDE_FILTER_ARM not in stale and WIDE_SENDER_FILTER_ARM in stale


def test_compact_boundary_route_is_distinct_from_the_delegation_control():
    width = 6
    generators = []
    for edge in reversed(range(width - 1)):
        generator = list(range(width))
        generator[edge:edge + 2] = [edge + 1, edge]
        generators.append(generator)
    sparse = GraphDefinition.permutation(generators, [0] * (width - 1) + [1])
    dense = GraphDefinition.permutation(generators, [0, 1] * (width // 2))
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 8})
    capabilities = {
        "segmented_exact_exchange_v1": True,
        "segmented_packet_transport_v1": True,
        "segmented_generation_transfer_v1": True,
        "segmented_hash_generation_receipt_v1": True,
    }
    compact_key = "segmented_exchange_compact"
    transfer = "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS"

    def plans(graph, *, route_abi):
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline,
            dict(capabilities, segmented_compact_loop_free_route_v1=route_abi), {},
            balanced_key="current", automatic=True, compact_allowed=True,
            save_all_states=False, world=2,
        )

    assert compact_key not in plans(sparse, route_abi=False)
    assert compact_key not in plans(dense, route_abi=True)
    compiled = plans(sparse, route_abi=True)
    options = {"shards": 8, "transport": "compact"}
    assert compiled[compact_key].memory.compile_launch({}) == (options, {})
    assert compiled["hash_generation_control"].memory.compile_launch({}) == (options, {transfer: "0"})
    assert compiled["hash_generation_adaptive"].memory.compile_launch({}) == (options, {transfer: "auto"})


def test_generator_projection_requires_native_support_for_invariant_components():
    graph = GraphDefinition.permutation(
        [[1, 0, 2, 3, 4], [1, 0, 2, 4, 3], [0, 1, 2, 4, 3], [1, 2, 0, 3, 4]],
        [0, -5, 2, 3, 3],
    )
    memory = TraversalMemory("segmented24", "batch", "DEFAULT", {})
    caps = {"segmented_generator_reduction_v1": True}
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=False) is None
    caps["segmented_generator_constant_components_v1"] = True
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=False).workers.reduce_generators == "1"
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=True) is None
    caps["graph_save_all_states_v1"] = True
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=True) is None
    caps["graph_profile_state_archive_v1"] = True
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=True).workers.reduce_generators == "1"


def test_matrix_reduction_requires_matching_native_capability_and_wrapping_semantics():
    memory = TraversalMemory("segmented24", "batch", "DEFAULT", {})
    old = {"segmented_generator_reduction_v1": True}
    caps = dict(old, segmented_matrix_generator_reduction_v1=True)
    graph = GraphDefinition.matrix(2, 1, [
        ([0, 1, 1, 0], 4), ([0, -3, 5, 0], 4), ([5, 0, 0, -3], 4),
    ], [1, 3])
    assert reduced_hash_generators(graph, memory, old, {}, save_all_states=False) is None
    assert reduced_hash_generators(graph, memory, caps, {}, save_all_states=False).workers.reduce_generators == "1"
    for generators, start in [
        ([([2], 3), ([-((1 << 63) - 1)], 3)], [2]),  # wrap makes both start edges different
        ([([1], 2), ([2], 5)], [1]),                # mixed moduli
        ([([1], 2), ([0], 2)], [3]),                # noncanonical root
    ]:
        other = GraphDefinition.matrix(1, 1, generators, start)
        assert reduced_hash_generators(other, memory, caps, {}, save_all_states=False) is None

    identity = [int(i % 5 == 0) for i in range(16)]
    actions = []
    for positions in [(2,), (3,), (2, 3), (7,)]:
        matrix = identity.copy()
        for position in positions:
            matrix[position] ^= 1
        actions.append((matrix, 2))
    affine = GraphDefinition.matrix(4, 1, actions, [0, 0, 0, 1])
    assert reduced_hash_generators(affine, memory, caps, {}, save_all_states=False) is None
    caps["segmented_binary_orbit_generator_reduction_v1"] = True
    selected = reduced_hash_generators(affine, memory, caps, {}, save_all_states=False)
    assert selected.workers.reduce_generators == "1"


@pytest.mark.parametrize("byte_abi,state_bytes", [(True, 1), (False, 8)])
def test_disk_recipe_uses_the_same_exact_codec_for_quotas_and_worker(byte_abi, state_bytes):
    from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV, cold_history_budgets
    from multigpubfs.memory_admission import COLD_HISTORY_ARM, cold_history_coordinate_bytes

    graph = GraphDefinition.permutation([list(range(1, 25)) + [0]], list(range(-12, 13)))
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {})
    features = dict.fromkeys(("segmented_exact_cold_history_v1", "segmented_exact_exchange_v1",
                              "graph_save_all_states_v1", "graph_profile_state_archive_v1",
                              "graph_state_archive_rank_budget_v1"), True)
    features.update(segmented_resident_alphabet8_v1=byte_abi, segmented_strategies_v1={"batch": True})
    width = cold_history_coordinate_bytes(graph, features)
    assert width == state_bytes
    observation = {"node": "host", "directory": "/scratch", "ram_bytes": 32 << 20, "disk_bytes": 16 << 20}
    (budget,) = cold_history_budgets(
        [observation], archive_state_elements=graph.state_elements, history_coordinate_bytes=width,
    )
    plans = compile_traversal_arms(
        graph, "balanced", baseline, lambda _: baseline, features, {},
        balanced_key="current", automatic=True, compact_allowed=True, save_all_states=True, world=1,
        cold_budget=budget,
    )
    options, env = plans[COLD_HISTORY_ARM].memory.compile_launch({})
    assert options.get("resident_alphabet8", False) is byte_abi
    assert options["transport"] == "exact"
    assert env[STATE_ARCHIVE_DISK_ENV] == str(budget.archive_disk_bytes)
    assert env["MGBFS_SEGMENT_HISTORY_DISK_BYTES"] == str(budget.disk_bytes)


@pytest.mark.parametrize("preset,archive,reference", [
    ("balanced", False, "segmented24"),
    ("maxmemory", True, "permutation_bitmap"),
])
def test_certified_folding_composes_with_admitted_cold_history(preset, archive, reference):
    from dataclasses import replace

    from multigpubfs.host_memory import ColdHistoryBudget
    from multigpubfs.memory_admission import (COLD_HISTORY_ARM, COLD_HISTORY_REDUCED_ARMS,
                                              COLD_HISTORY_TMPFS_ABI, TMPFS_HISTORY_ARM)

    shift = [*range(1, 25), 0]
    graph = GraphDefinition.permutation([shift, shift], list(range(-12, 13)))
    baseline = TraversalMemory(reference, "batch", "DEFAULT", {})
    capabilities = dict.fromkeys((
        "segmented_exact_cold_history_v1", "segmented_exact_exchange_v1", "segmented_generator_reduction_v1",
        "segmented_resident_alphabet8_v1", "graph_save_all_states_v1", "graph_profile_state_archive_v1",
        "graph_state_archive_rank_budget_v1", COLD_HISTORY_TMPFS_ABI,
    ), True)
    capabilities["segmented_strategies_v1"] = {"batch": True}
    disk = ColdHistoryBudget("/scratch", 4 << 20, 28 << 20, (8 << 20) if archive else None)
    tmpfs = ColdHistoryBudget("/dev/shm", 6 << 20, 0, tmpfs_bytes=12 << 20)

    def compile_arms(env):
        return compile_traversal_arms(
            graph, preset, baseline, lambda _: baseline, capabilities, env,
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=archive, world=2,
            cold_budget=disk, tmpfs_budget=tmpfs,
        )

    arms = compile_arms({})
    allowed = {COLD_HISTORY_ARM: disk}
    if not archive:
        allowed[TMPFS_HISTORY_ARM] = tmpfs
    assert set(arms).intersection(COLD_HISTORY_REDUCED_ARMS.values()) == {
        COLD_HISTORY_REDUCED_ARMS[key] for key in allowed
    }
    for key, budget in allowed.items():
        base = arms[key]
        folded = arms[COLD_HISTORY_REDUCED_ARMS[key]]
        assert folded.preset == base.preset == preset
        assert folded.memory.workers == replace(base.memory.workers, reduce_generators="1")
        assert folded.memory.workers.cold_history == budget
        assert folded.memory.launch_options == base.memory.launch_options == {
            "transport": "exact", "resident_alphabet8": True,
        }
    assert not set(compile_arms({"MGBFS_SEGMENT_REDUCE_GENERATORS": "0"})).intersection(
        COLD_HISTORY_REDUCED_ARMS.values(),
    )


@pytest.mark.parametrize("missing_feature", [None, "graph_save_all_states_v1", "graph_profile_state_archive_v1"])
def test_full_archive_can_use_mapped_batch_when_pilots_also_archive(missing_feature):
    from multigpubfs.memory_admission import mapped_hash_index_budget

    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 4, "transport": "exact"})
    capabilities = {"segmented_strategies_v1": {"batch": True}, "segmented_hash_series_v1": True,
                    "graph_save_all_states_v1": True, "graph_profile_state_archive_v1": True}
    if missing_feature is not None:
        del capabilities[missing_feature]

    def compile_arms(env):
        return compile_traversal_arms(
            graph, "maxmemory", baseline, lambda _: baseline, capabilities, env,
            balanced_key="current", automatic=True, compact_allowed=False, save_all_states=True, world=3,
            host_budget=lambda: mapped_hash_index_budget([("first", 8 << 30), ("first", 2 << 30), ("second", 4 << 30)]),
        )

    candidates = compile_arms({})
    keys = {"hash_index_mapped", "hash_index_hybrid"}
    assert not keys.intersection(compile_arms({"MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES": "1"}))
    assert candidates["capacity_default"].memory.compile_launch({})[1]["MGBFS_SEGMENT_HASH_HOST_BYTES"] == "0"
    if missing_feature is not None:
        assert not keys.intersection(candidates)
        return

    for key in keys:
        recipe = candidates[key].memory
        assert (recipe.backend, recipe.strategy) == (baseline.backend, baseline.strategy)
        options, env = recipe.compile_launch({})
        assert options == baseline.launch_options
        assert env["MGBFS_SEGMENT_HASH_HOST_BYTES"] == str(256 << 20)
        assert env.get("MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES") == ("0" if key == "hash_index_mapped" else None)


@pytest.mark.parametrize("preset,base_transport", [("balanced", "compact"), ("maxmemory", "exact")])
@pytest.mark.parametrize("kind", ["permutation", "matrix"])
def test_reduced_hash_can_use_the_other_exchange(preset, base_transport, kind):
    from multigpubfs.memory_admission import (
        HASH_DEDUP_ALTERNATE, HASH_DEDUP_ARMS, HASH_DEDUP_REDUCED, HASH_RECIPE_EXCHANGES,
        HASH_REDUCED_GENERATOR_ARMS, HASH_TRAVERSAL_RECIPES, HashTraversalRecipe,
    )

    graph = (GraphDefinition.permutation([[1, 2, 0], [1, 2, 0], [2, 0, 1]], [0, 1, 2])
             if kind == "permutation" else GraphDefinition.matrix(1, 1, [([-1], 4), ([3], 4)], [1]))
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {"shards": 4})
    features = dict.fromkeys(("segmented_generator_reduction_v1", "segmented_exact_exchange_v1",
                              "segmented_matrix_generator_reduction_v1", "segmented_packet_transport_v1"), True)
    features.update(segmented_hash_series_v1=True, segmented_warp_hash_safe_v1=True,
                    segmented_strategies_v1={"batch": True, "warp": True})

    def plans(world=2, archive=False, env=None, *, compact=True, capabilities=features):
        return compile_traversal_arms(
            graph, preset, baseline, lambda _: baseline, capabilities, env or {},
            balanced_key="current", automatic=True, compact_allowed=compact, save_all_states=archive, world=world,
        )

    key = f"hash_generator_reduced_{base_transport}"
    candidates = plans()
    control = candidates["hash_generator_reduced"]
    alternate = candidates[key]
    assert alternate.memory.workers == control.memory.workers
    assert alternate.preset == control.preset == preset
    assert alternate.memory.launch_options == dict(control.memory.launch_options, transport=base_transport)
    assert alternate.memory.compile_launch({})[1]["MGBFS_SEGMENT_REDUCE_GENERATORS"] == "1"
    combined = candidates[HASH_DEDUP_REDUCED]
    assert combined.preset == control.preset == preset
    assert combined.memory.strategy == candidates[HASH_DEDUP_ALTERNATE].memory.strategy == "warp"
    assert combined.memory.launch_options == control.memory.launch_options == baseline.launch_options
    assert combined.memory.compile_launch({})[1] == {"MGBFS_SEGMENT_REDUCE_GENERATORS": "1"}
    recipe = HashTraversalRecipe(dedup="alternate", generators="reduced", transport=base_transport)
    joint = candidates[recipe.candidate]
    assert HASH_TRAVERSAL_RECIPES[recipe.candidate] == recipe
    assert recipe.candidate in HASH_DEDUP_ARMS & HASH_REDUCED_GENERATOR_ARMS
    assert HASH_RECIPE_EXCHANGES[recipe.candidate] == base_transport
    assert joint.preset == preset
    assert joint.memory.strategy == combined.memory.strategy
    assert joint.memory.workers == combined.memory.workers
    assert joint.memory.compile_launch({}) == (
        dict(baseline.launch_options, transport=base_transport), {"MGBFS_SEGMENT_REDUCE_GENERATORS": "1"},
    )
    # One default plus one supported alternate exchange per owner/generation
    # choice: seven non-baseline recipes, not an unbounded switch product.
    assert len(set(candidates).intersection(HASH_TRAVERSAL_RECIPES)) == 7
    assert key not in plans(world=1)
    assert key not in plans(archive=True)
    assert key not in plans(env={"MGBFS_SEGMENT_EXACT_EXCHANGE": "1"})
    assert HASH_DEDUP_REDUCED not in plans(archive=True)
    assert HASH_DEDUP_REDUCED not in plans(env={"MGBFS_SEGMENT_STRATEGY": "batch"})
    assert HASH_DEDUP_REDUCED not in plans(env={"MGBFS_SEGMENT_REDUCE_GENERATORS": "0"})
    assert recipe.candidate not in plans(world=1)
    assert recipe.candidate not in plans(archive=True)
    assert recipe.candidate not in plans(compact=False)
    for setting, value in (("MGBFS_SEGMENT_EXACT_EXCHANGE", "1"),
                           ("MGBFS_SEGMENT_STRATEGY", "batch"),
                           ("MGBFS_SEGMENT_REDUCE_GENERATORS", "0")):
        assert recipe.candidate not in plans(env={setting: value})
    for capability in ("segmented_generator_reduction_v1", "segmented_packet_transport_v1",
                       "segmented_exact_exchange_v1", "segmented_hash_series_v1"):
        assert recipe.candidate not in plans(capabilities=dict(features, **{capability: False}))


def test_phase_interval_uses_compressed_seed_and_respects_the_abi_and_output():
    from multigpubfs import memory_admission as policy

    # Rank 6 of 12 is even and in the upper half. The low bit always flips.
    graph = GraphDefinition.permutation([
        [0, 1, 2, 3, 4, 6, 5], [1, 0, 2, 3, 4, 6, 5], [0, 1, 3, 4, 2, 6, 5],
    ], [1, 0, 2, 3, 4, 5, 6])
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_CYCLIC_PHASE_ABI, "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", "bitmap_dense_product_archive_v1", policy.BITMAP_MIXED_INTERVAL_ABI,
    ), True)

    def compile_pair(archive=False):
        arm = policy.automatic_cyclic_phase(
            graph, "balanced", capabilities, {}, {}, lambda: [dict(free_bytes=1 << 30)] * 2,
            compact_allowed=True, save_all_states=archive,
        )
        assert arm.rank_domain == 12 and arm.recipe.logical_owners == (0, 1)
        return {a.recipe.candidate: a for a in arm.alternatives}

    interval = compile_pair()[policy.DENSE_PHASE_INTERVAL_ARM]
    assert interval.recipe.logical_owners == (1, 0)
    options, env = interval.memory.compile_launch({})
    assert "bitmap_owner_layout" not in options
    assert env[policy.MIXED_INTERVAL_ENV] == env[policy.DENSE_CYCLIC_PHASE_ENV] == "1"
    assert policy.DENSE_PHASE_INTERVAL_ARM not in compile_pair(archive=True)
    del capabilities[policy.BITMAP_MIXED_INTERVAL_ABI]
    assert policy.DENSE_PHASE_INTERVAL_ARM not in compile_pair()


def test_cyclic_phase_compiles_when_ambient_dense_overflows_and_keeps_native_admission():
    from multigpubfs.memory_admission import (
        BITMAP_CYCLIC_PHASE_ABI, DENSE_CYCLIC_PHASE_ARM, DENSE_CYCLIC_PHASE_ENV,
        LOCAL_DIRECT_RANK_ABI, automatic_cyclic_phase, bitmap_domain,
    )

    graph = GraphDefinition.permutation([list(range(1, 64)) + [0]], list(range(64)))
    assert bitmap_domain(graph, position_orbits=True) is None
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        BITMAP_CYCLIC_PHASE_ABI, "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", "bitmap_dense_mixed_wide_states_v1", LOCAL_DIRECT_RANK_ABI,
    ), True)
    diagnostics = {}

    def candidate(*, features=capabilities, env=None, options=None, available=24):
        return automatic_cyclic_phase(
            graph, "balanced", features, env or {}, options or {},
            lambda: [dict(free_bytes=available + 1, additional_reserve_bytes=1)] * 2,
            compact_allowed=True, diagnostics=diagnostics,
        )

    phase = candidate()
    assert phase.rank_domain == 64
    assert diagnostics["plane_bytes_by_rank"] == [24, 24]
    assert diagnostics["native_admission_required"] is True
    assert diagnostics["reachability"] == "CLOSED_PRODUCT_NOT_FULL_ORBIT_CERTIFICATE"
    options, env = phase.memory.compile_launch({})
    assert options["transport"] == "compact" and options["bitmap_pack4"] is False
    assert env[DENSE_CYCLIC_PHASE_ENV] == "1" and env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    baseline = TraversalMemory("legacy", "atomic", "DEFAULT", {})

    def compile_arms(automatic):
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, capabilities, {}, balanced_key="current",
            automatic=automatic, compact_allowed=True, save_all_states=False, world=2,
            dense=None, cyclic_phase_arm=phase,
        )

    assert compile_arms(True)[DENSE_CYCLIC_PHASE_ARM] is phase
    assert DENSE_CYCLIC_PHASE_ARM not in compile_arms(False)
    assert candidate(available=23) is None
    assert diagnostics["reason"] == "CYCLIC_PHASE_PLANES_EXCEED_RANK_VRAM"
    assert candidate(features=dict(capabilities, **{BITMAP_CYCLIC_PHASE_ABI: False})) is None
    assert diagnostics["reason"] == "CYCLIC_PHASE_NATIVE_ABI_UNAVAILABLE"
    assert candidate(env={DENSE_CYCLIC_PHASE_ENV: "0"}) is None
    assert candidate(options={"shards": 1}) is None


def test_cyclic_phase_signed_periodic_product_retains_materialized_fallback(monkeypatch):
    from multigpubfs.memory_admission import (
        BITMAP_CYCLIC_PHASE_ABI, BITMAP_MIXED_WIDE_ABI, LOCAL_DIRECT_RANK_ABI, automatic_cyclic_phase,
    )
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    # One period-three rotation of six signed/repeated symbols and one
    # noncyclic S3 component share generators; the closed domain has 3*6 ranks.
    graph = GraphDefinition.permutation(
        [[1, 2, 3, 4, 5, 0, 7, 8, 6], [0, 1, 2, 3, 4, 5, 7, 6, 8]],
        [-7, 256, 11, -7, 256, 11, -9, 0, 9],
    )
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        BITMAP_CYCLIC_PHASE_ABI, "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", BITMAP_MIXED_WIDE_ABI, LOCAL_DIRECT_RANK_ABI,
    ), True)
    diagnostics = {}

    def candidate(*, features=capabilities, env=None, world=2, archive=False):
        return automatic_cyclic_phase(
            graph, "maxmemory", features, env or {}, {}, lambda: [dict(free_bytes=1 << 20)] * world,
            compact_allowed=True, save_all_states=archive, diagnostics=diagnostics,
        )

    direct = candidate()
    assert direct.rank_domain == 18 and direct.preset == "maxmemory"
    assert direct.memory.workers.direct_rank == "1"
    assert candidate(world=1).memory.workers.local_direct_rank == "1"
    local_colors = candidate(world=1, features=dict(capabilities, bitmap_dense_ranked_colors_v1=True,
                                                    bitmap_dense_local_ranked_colors_v1=True))
    assert any(arm.recipe.frontier_bits == 2 and arm.memory.workers.local_direct_rank == "1"
               for arm in local_colors.alternatives)
    local_archive_features = dict(capabilities, bitmap_dense_ranked_colors_v1=True,
                                 bitmap_dense_local_ranked_colors_v1=True,
                                 bitmap_dense_local_direct_archive_v1=True,
                                 bitmap_dense_ranked_colors_archive_v1=True)
    local_archive = candidate(world=1, archive=True, features=local_archive_features)
    assert any(arm.recipe.frontier_bits == 2 and arm.memory.workers.local_direct_rank == "1"
               for arm in local_archive.alternatives)
    old_local = candidate(world=1, archive=True, features=dict(local_archive_features,
                                                            bitmap_dense_ranked_colors_archive_v1=False))
    assert all(arm.recipe.frontier_bits == 3 and not arm.recipe.color_control
               for arm in (old_local, *old_local.alternatives))
    for features, env in ((dict(capabilities, bitmap_dense_mixed_rank_v1=False), {}),
                          (capabilities, {"MGBFS_DENSE_PRODUCT_RANK": "0"})):
        materialized = candidate(features=features, env=env)
        assert materialized.rank_domain == 18 and materialized.memory.workers.direct_rank == "0"
        assert candidate(features=features, env=env, world=1) is None
        assert diagnostics["reason"] == "CYCLIC_PHASE_LOCAL_DIRECT_UNAVAILABLE"
    assert candidate(archive=True) is None
    assert diagnostics["reason"] == "CYCLIC_PHASE_STATE_ARCHIVE_UNAVAILABLE"
    monkeypatch.setattr(PermutationCoordinates, "rank_transition_words", lambda _: None)
    assert candidate().memory.workers.direct_rank == "0"
    assert candidate(world=1) is None
    assert candidate(env={"MGBFS_DENSE_PRODUCT_RANK": "1"}) is None
    assert diagnostics["reason"] == "EXPLICIT_CYCLIC_PHASE_DIRECT_UNAVAILABLE"



def test_cyclic_phase_composes_generation_and_frontier_without_ambient_dense():
    from multigpubfs.memory_admission import (
        BITMAP_CYCLIC_PHASE_ABI, DENSE_COLOR_ABI, DENSE_COLOR_ARCHIVE_ABI,
        DENSE_COLOR_CONTROLS, DENSE_COORDINATE_RECIPES,
        DENSE_CYCLIC_PHASE_ARM, automatic_cyclic_phase,
    )

    graph = GraphDefinition.permutation([[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], list(range(6)))
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        BITMAP_CYCLIC_PHASE_ABI, "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", DENSE_COLOR_ABI,
    ), True)
    baseline = TraversalMemory("legacy", "atomic", "DEFAULT", {})

    def catalog(*, env=None, archive=False, features=features):
        env = env or {}
        diagnostics = {}
        phase = automatic_cyclic_phase(
            graph, "balanced", features, env, {}, lambda: [dict(free_bytes=1 << 20)] * 2,
            compact_allowed=True, save_all_states=archive, diagnostics=diagnostics,
        )
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, features, env, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=archive, world=2,
            cyclic_phase_arm=phase,
        )

    plans = catalog()
    phase_plans = {key: arm for key, arm in plans.items() if arm.recipe is not None}
    assert set(phase_plans) == {key for key, recipe in DENSE_COORDINATE_RECIPES.items()
                                if recipe.coordinates.candidate == DENSE_CYCLIC_PHASE_ARM
                                and recipe.owner_layout == "cyclic"
                                and recipe.route_geometry == "requested"}
    assert len(phase_plans) == 4
    assert phase_plans[DENSE_CYCLIC_PHASE_ARM].recipe.generation == "direct"
    materialized = f"{DENSE_CYCLIC_PHASE_ARM}_materialized"
    assert phase_plans[materialized].memory.workers.direct_rank == "0"
    assert phase_plans[materialized].recipe.generation == "materialized"
    color = f"{DENSE_CYCLIC_PHASE_ARM}_colors"
    control = DENSE_COLOR_CONTROLS[color]
    plain_options, plain_env = phase_plans[control].memory.compile_launch({})
    color_options, color_env = phase_plans[color].memory.compile_launch({})
    assert plain_options == color_options
    assert color_env == dict(plain_env, MGBFS_DENSE_COLOR_BITS="2")
    assert plain_env["MGBFS_DENSE_COLOR_BITS"] == "3"
    assert materialized not in catalog(env={"MGBFS_DENSE_PRODUCT_RANK": "1"})
    no_direct = catalog(features=dict(features, bitmap_dense_mixed_rank_v1=False))
    assert no_direct[DENSE_CYCLIC_PHASE_ARM].recipe.generation == "materialized"
    assert color not in no_direct and control not in no_direct
    archived = catalog(archive=True, features=dict(features, bitmap_dense_product_archive_v1=True))
    assert color not in archived and control not in archived
    assert materialized in archived
    archive_features = dict(features, bitmap_dense_product_archive_v1=True,
                            **{DENSE_COLOR_ARCHIVE_ABI: True})
    archived = catalog(archive=True, features=archive_features)
    assert color in archived and control in archived and materialized in archived
    assert archived[color].memory.workers.dense_color_bits == "2"
    assert color not in catalog(archive=True, features=dict(archive_features,
                                                          bitmap_dense_product_archive_v1=False))


@pytest.mark.parametrize("archive", [False, True])
def test_cyclic_phase_per_physical_owner_screen_keeps_two_bit_only_fit(archive):
    from multigpubfs.memory_admission import (
        BITMAP_CYCLIC_PHASE_ABI, BITMAP_MIXED_WIDE_ABI, DENSE_COLOR_ABI, DENSE_COLOR_ARCHIVE_ABI,
        DENSE_CYCLIC_PHASE_ARM, automatic_cyclic_phase, dense_archive_layout,
    )
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    # Eight noncyclic binary S3 components and one cyclic component. The
    # lexicographic multiset rank of the start is 33; the phase digit is 0.
    # Global seed 99 belongs to the first short owner at world=102.
    identity = list(range(27))
    digits = [0, 0, 0, 0, 1, 0, 2, 0]
    states = ((0, 0, 1), (0, 1, 0), (1, 0, 0))
    start = [v for digit in digits for v in states[digit]] + [2, 3, 4]
    moves = []
    for i in range(0, 24, 3):
        swap, rotate = identity.copy(), identity.copy()
        swap[i:i + 2] = [i + 1, i]
        rotate[i:i + 3] = [i + 1, i + 2, i]
        moves.extend((swap, rotate))
    rotate = identity.copy()
    rotate[24:] = [25, 26, 24]
    moves.append(rotate)
    graph = GraphDefinition.permutation(moves, start)
    coordinates = PermutationCoordinates.compile(graph, cyclic_phases=True)
    assert (coordinates.domain, coordinates.encode(start)) == (19683, 99)
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        BITMAP_CYCLIC_PHASE_ABI, BITMAP_MIXED_WIDE_ABI, "segmented_packet_transport_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", DENSE_COLOR_ABI,
        DENSE_COLOR_ARCHIVE_ABI, "bitmap_dense_product_archive_v1",
    ), True)
    owners = list(range(102))
    owners[0], owners[99] = owners[99], owners[0]
    export = ([item["scratch_bytes"] for item in dense_archive_layout(
        graph.state_elements, [192 + (owner < 99) for owner in owners])] if archive else [0] * 102)
    planes = [24 * ((192 + (owner < 99) + 63) // 64) + output for owner, output in zip(owners, export)]

    def catalog(budgets):
        diagnostics = {}
        phase = automatic_cyclic_phase(
            graph, "maxmemory", features, {}, {},
            lambda: [dict(free_bytes=size + 7, additional_reserve_bytes=7) for size in budgets],
            compact_allowed=True, save_all_states=archive, diagnostics=diagnostics,
        )
        baseline = TraversalMemory("legacy", "atomic", "DEFAULT", {})
        excluded = dict(diagnostics.get("plans_excluded", {}))
        plans = compile_traversal_arms(
            graph, "maxmemory", baseline, lambda _: baseline, features, {}, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=archive, world=102,
            cyclic_phase_arm=phase, excluded=excluded,
        )
        return plans, diagnostics, excluded

    plans, diagnostics, _ = catalog(planes)
    assert diagnostics["plane_bytes_by_rank"] == [size - output for size, output in zip(planes, export)]
    assert planes[0] - export[0] == 72 and planes[1] - export[1] == 96
    assert plans[DENSE_CYCLIC_PHASE_ARM].recipe.logical_owners == tuple(owners)
    assert diagnostics["native_admission_required"] is True
    tight = [72 + output for output in export]  # The output tile is charged on every physical owner.
    plans, diagnostics, excluded = catalog(tight)
    color = f"{DENSE_CYCLIC_PHASE_ARM}_colors"
    control = f"{color}_control"
    assert color in plans and control not in plans and DENSE_CYCLIC_PHASE_ARM not in plans
    assert excluded[control]["status"] == "CAPACITY_SCREEN_REFUSED"
    assert excluded[control]["reason"] == "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM"
    assert plans[color].recipe.frontier_bits == 2
    assert plans[color].memory.workers.direct_rank == "1"
    if archive:
        short = list(tight)
        short[1] -= 1  # A 193-row owner needs all 72 storage/index bytes.
        plans, _, excluded = catalog(short)
        assert color not in plans
        assert excluded[color]["status"] == "CAPACITY_SCREEN_REFUSED"

def test_prime_phase_catalog_composes_reachable_coordinates_and_independent_generation(monkeypatch):
    from multigpubfs import memory_admission as policy

    graph = GraphDefinition.permutation(
        [[1, 2, 0, 4, 5, 3, 6, 7, 8], [0, 1, 2, 4, 5, 3, 7, 8, 6],
         [1, 2, 0, 4, 5, 3, 6, 7, 8], list(range(9))], list(range(9)),
    )
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_CYCLIC_PHASE_ABI, policy.BITMAP_PRIME_PHASE_ABI, "segmented_packet_transport_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", policy.DENSE_COLOR_ABI,
        policy.LOCAL_DIRECT_RANK_ABI,
    ), True)
    diagnostics = {}

    def compile(*, env=None, features=features, world=2, options=None, archive=False):
        diagnostics.clear()
        return policy.automatic_prime_phase(
            graph, "maxmemory", features, env or {}, options or {},
            lambda: [dict(free_bytes=1 << 20)] * world, compact_allowed=True,
            save_all_states=archive, diagnostics=diagnostics,
        )

    arm = compile()
    plans = {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}
    requested = {key: plan for key, plan in plans.items() if plan.recipe.route_geometry == "requested"}
    normal = {key: plan for key, plan in plans.items() if plan.recipe.route_geometry == "balanced"}
    assert len(requested) == len(normal) == 4 and arm.rank_domain == 9
    assert {key + "_normal_geometry" for key in requested} == set(normal)
    assert all(plan.preset == "maxmemory" for plan in requested.values())
    assert all(plan.preset == "balanced" for plan in normal.values())
    assert diagnostics["ambient_phase_domain"] == 27
    assert diagnostics["reachability"] == "FULL_PRIME_TRANSLATION_ORBIT_CERTIFICATE"
    expected = dict(prime=3, rank=2, component_indices=[0, 1, 2], pivot_columns=[0, 1],
                    basis=[[1, 0, 2], [0, 1, 1]], move_deltas=[[1, 1], [0, 1], [1, 1], [0, 0]],
                    domain=9, full_reachable_orbit_certified=True)
    for plan in plans.values():
        assert plan.recipe.evidence()["coordinate_certificate"] == expected
        _, env = plan.memory.compile_launch({})
        assert env[policy.DENSE_PRIME_PHASE_ENV] == "1"
        assert policy.DENSE_CYCLIC_PHASE_ENV not in env
    materialized = plans[f"{policy.DENSE_PRIME_PHASE_ARM}_materialized"]
    assert materialized.recipe.generation == "materialized"
    assert materialized.memory.workers.direct_rank == "0"
    assert any(plan.recipe.frontier_bits == 2 for plan in plans.values())
    assert compile(world=1).memory.workers.local_direct_rank == "1"
    baseline = TraversalMemory("legacy", "atomic", "DEFAULT", {})
    all_arms = policy.automatic_coordinate_arms(
        graph, "balanced", features, {}, {}, lambda: [dict(free_bytes=1 << 20)] * 2,
        compact_allowed=True,
    )
    compiled = compile_traversal_arms(
        graph, "balanced", baseline, lambda _: baseline, features, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=False, world=2,
        coordinate_arms=all_arms,
    )
    assert set(requested) <= set(compiled) and policy.DENSE_CYCLIC_PHASE_ARM in compiled
    assert not set(normal).intersection(compiled)  # Ordinary balanced portfolio is unchanged.
    assert compile(features=dict(features, **{policy.BITMAP_PRIME_PHASE_ABI: False})) is None
    assert diagnostics["reason"] == "PRIME_PHASE_NATIVE_ABI_UNAVAILABLE"
    for env in ({policy.DENSE_PRIME_PHASE_ENV: "0"}, {policy.DENSE_CYCLIC_PHASE_ENV: "1"}):
        assert compile(env=env) is None
    assert compile(options={"shards": 1}) is None
    assert compile(archive=True) is None
    monkeypatch.setattr(policy, "_prime_phase_transition_words", lambda *_: None)
    assert compile().memory.workers.direct_rank == "0"
    assert compile(world=1) is None
    assert diagnostics["reason"] == "PRIME_PHASE_LOCAL_DIRECT_UNAVAILABLE"
    assert compile(env={"MGBFS_DENSE_PRODUCT_RANK": "1"}) is None
    assert diagnostics["reason"] == "EXPLICIT_PRIME_PHASE_DIRECT_UNAVAILABLE"


def test_prime_phase_word_bound_retains_labels_and_equal_multiset_phase_certificate():
    from multigpubfs.memory_admission import _prime_phase_transition_words
    from multigpubfs.permutation_coordinates import PrimePhaseCoordinates

    # Equal-size multiset/phase components are admitted by the new span ABI,
    # even when the ordinary cyclic-product recognizer keeps its old codec.
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 4, 5, 3], [0, 1, 2, 4, 5, 3], [1, 2, 0, 4, 5, 3], list(range(6))],
        [0, 0, 1, 0, 0, 1],
    )
    coordinates = PrimePhaseCoordinates.compile(graph)
    # Five label headers + five nonzero pivot deltas*3 + one shared period3 table.
    words = 5 + 5 * 3 + 3
    assert _prime_phase_transition_words(coordinates) == words
    assert _prime_phase_transition_words(coordinates, limit=words) == words
    assert _prime_phase_transition_words(coordinates, limit=words - 1) is None


def test_affine_catalog_binds_full_physical_matrix_hull_and_keeps_materialized(monkeypatch):
    from time import monotonic
    from multigpubfs import affine_coordinates, memory_admission as policy

    graph = GraphDefinition.matrix(1, 1, [([2], 3)], [1])
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_MIXED_WIDE_ABI, "segmented_packet_transport_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", policy.DENSE_COLOR_ABI,
        policy.LOCAL_DIRECT_RANK_ABI,
    ), True)
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    diagnostics = {}
    # Other acquisition modules use the real monotonic clock. Keep this
    # fixture future on every host, not at a fixed uptime.
    deadline = monotonic() + 60.0
    original = affine_coordinates.compile_matrix_coordinates
    compiler_options = []

    def compile_matrix(actual, **options):
        compiler_options.append(options)
        return original(actual, **options)

    monkeypatch.setattr(affine_coordinates, "compile_matrix_coordinates", compile_matrix)

    def catalog(*, env=None, features=features, world=2, archive=False):
        diagnostics.clear()
        return policy.automatic_affine_coordinates(
            graph, "balanced", features, env or {}, {}, lambda: [dict(free_bytes=1 << 20)] * world,
            adapter="matrix", compact_allowed=True, save_all_states=archive, diagnostics=diagnostics,
            deadline=deadline,
        )

    # Supply a future monotonic deadline without running any separate pilot.
    monkeypatch.setattr(affine_coordinates, "monotonic", lambda: 100.0)
    arm = catalog()
    plans = {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}
    assert len(plans) == 4 and arm.rank_domain == 3
    certificate = arm.recipe.evidence()["coordinate_certificate"]
    assert certificate == dict(prime=3, origin=[1], pivot_columns=[0], basis=[[1]], move_linear=[[[2]]],
                               move_deltas=[[1]], domain=3, adapter="matrix-left-gx",
                               domain_kind="invariant-affine-hull", full_reachable_orbit_certified=False)
    assert sum(map(len, graph.exact_layers(3))) == 2  # Hull3 does not certify three reachable vertices.
    assert diagnostics["reachability"] == "INVARIANT_HULL_NOT_FULL_ORBIT_CERTIFICATE"
    assert compiler_options[-1]["precompress"] is False and compiler_options[-1]["deadline"] == deadline
    for plan in plans.values():
        _, env = plan.memory.compile_launch({})
        assert env[policy.DENSE_AFFINE_ENV] == "matrix"
        assert plan.recipe.certificate == certificate
    assert plans[f"{codec.candidate}_materialized"].memory.workers.direct_rank == "0"
    assert catalog(world=1).memory.workers.local_direct_rank == "1"
    assert catalog(features=dict(features, **{policy.BITMAP_AFFINE_ABI: False})) is None
    assert diagnostics["reason"] == "AFFINE_NATIVE_ABI_UNAVAILABLE"
    for env in ({policy.DENSE_AFFINE_ENV: "0"}, {policy.DENSE_AFFINE_ENV: "cyclic"},
                {policy.DENSE_CYCLIC_PHASE_ENV: "1"}):
        assert catalog(env=env) is None
    assert catalog(env={policy.DENSE_AFFINE_ENV: "matrix"}) is not None
    assert catalog(archive=True) is None
    archived = catalog(archive=True, features=dict(features, bitmap_dense_product_archive_v1=True))
    assert {plan.recipe.frontier_bits for plan in (archived, *archived.alternatives)} == {3}
    assert any(plan.recipe.generation == "materialized" for plan in archived.alternatives)
    monkeypatch.setattr(policy, "_affine_transition_words", lambda *_: None)
    assert catalog().memory.workers.direct_rank == "0"
    assert catalog(world=1) is None
    assert catalog(env={"MGBFS_DENSE_PRODUCT_RANK": "1"}) is None
    monkeypatch.setattr(affine_coordinates, "monotonic", lambda: deadline + 1)
    assert catalog() is None
    assert diagnostics["status"] == "ANALYSIS_UNVERIFIED"
    assert diagnostics["reason"] == "AFFINE_COMPILE_DEADLINE"


def test_affine_layout_catalog_binds_exact_request_control_and_live_memory(monkeypatch):
    from dataclasses import replace
    from hashlib import sha256
    import json

    from time import monotonic
    from multigpubfs import affine_coordinates, memory_admission as policy
    from multigpubfs.physical_coordinates import certify_affine_basis

    moves = []
    for axis in range(3):
        matrix = [int(i == j) for i in range(4) for j in range(4)]
        matrix[4 * axis + 3] = 1
        moves.append((matrix, 2))
    graph = GraphDefinition.matrix(4, 1, moves, [0, 0, 0, 1])
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_LAYOUT_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        policy.DENSE_COLOR_ABI,
    ), True)
    original = affine_coordinates.AffineCoordinates.compile_layout
    checked = []

    def proposal(source, hardware, **options):
        checked.append((hardware.owner_axes, options.get("deadline")))
        plan = original(source, hardware, **options)
        changed = certify_affine_basis(source, ((1, 0, 0), (0, 1, 1), (0, 0, 1)))
        # A deterministic exact proposal tests the executable boundary; its
        # model score is not asserted to predict Push performance.
        return replace(plan, coordinates=changed, transform=changed.transform,
                       inverse_transform=changed.inverse_transform)

    monkeypatch.setattr(affine_coordinates.AffineCoordinates, "compile_layout", proposal)
    monkeypatch.setattr(affine_coordinates, "monotonic", lambda: 100.0)
    diagnostics = {}
    # Other acquisition modules use the real monotonic clock. Keep this
    # fixture future on every host, not at a fixed uptime.
    deadline = monotonic() + 60.0

    def catalog(*, capabilities=features, world=2, env=None, free=1 << 20):
        diagnostics.clear()
        return policy.automatic_affine_coordinates(
            graph, "balanced", capabilities, env or {}, {}, lambda: [dict(free_bytes=free)] * world,
            adapter="matrix", compact_allowed=True, diagnostics=diagnostics, deadline=deadline,
            topology=(True, (0,) * world),
        )

    arm = catalog()
    plans = {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}
    canonical = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    codec = next(codec for codec in policy.AFFINE_LAYOUT_COORDINATES if codec.worker_value == "matrix")
    assert len(plans) == 8 and checked[-1] == ((0,), deadline)
    for key, plan in plans.items():
        if plan.recipe.coordinates != codec:
            continue
        recipe = plan.recipe.evidence()
        request = plan.memory.compile_launch({})[1][policy.DENSE_AFFINE_LAYOUT_ENV]
        payload = json.loads(request)
        assert payload["owner_axes"] == [0] and len(request.encode("utf-8")) <= 24 << 10
        assert recipe["coordinate_request_digest"] == sha256(request.encode()).hexdigest()
        assert recipe["coordinate_certificate"]["layout"]["canonical"] == arm.recipe.certificate
        assert recipe["coordinate_control"] == policy.DENSE_LAYOUT_CONTROLS[key]
        assert recipe["coordinate_control"] in plans
        proposal_evidence = recipe["coordinate_proposal"]
        assert proposal_evidence["status"] == "MODEL_PROPOSAL_ONLY"
        assert proposal_evidence["model_target"] == "XOR_PULL_SOURCE_GROUPS"
        assert proposal_evidence["actual_generation"] == (
            "MIXED_AFFINE_PUSH" if recipe["generation"] == "direct" else "MATERIALIZED_AFFINE_PUSH")
    assert plans[f"{codec.candidate}_materialized"].memory.workers.direct_rank == "0"
    no_layout = catalog(capabilities=dict(features, **{policy.BITMAP_AFFINE_LAYOUT_ABI: False}))
    assert all(plan.recipe.coordinates == canonical for plan in (no_layout, *no_layout.alternatives))
    assert diagnostics["layout_proposal"]["reason"] == "AFFINE_LAYOUT_NATIVE_ABI_UNAVAILABLE"
    assert catalog(world=3) is not None
    assert diagnostics["layout_proposal"]["reason"] == "AFFINE_LAYOUT_OWNER_GEOMETRY_UNSUPPORTED"
    assert catalog(env={policy.DENSE_AFFINE_LAYOUT_ENV: "{}"}) is None
    assert diagnostics["reason"] == "EXPLICIT_CONFIGURATION"
    # Q owns 4*r*r additional bytes. A materialized transition has no
    # resident direct program, whereas the tagged control owns 4 + G*(r+r²) words.
    assert catalog(free=24) is not None
    assert diagnostics["layout_proposal"]["status"] == "EXCLUDED"
    refused = diagnostics["layout_proposal"]["plans_excluded"]
    assert refused[codec.candidate + "_materialized"]["minimum_storage_bytes_by_rank"] == [60, 60]
    tagged = 8 * (4 + len(moves) * (3 + 3 ** 2))
    assert refused[codec.candidate]["minimum_storage_bytes_by_rank"] == [60 + tagged] * 2
    monkeypatch.setattr(policy, "AFFINE_LAYOUT_REQUEST_BYTES", 1)
    assert catalog() is not None
    assert diagnostics["layout_proposal"]["reason"] == "AFFINE_LAYOUT_NATIVE_REQUEST_LIMIT"


def test_structural_matrix_catalog_uses_native_bridge_not_full_ambient_coordinates(monkeypatch):
    from multigpubfs import affine_coordinates, matrix_native_bridge, memory_admission as policy
    from multigpubfs.execution_selection import admission_only_execution_eligible

    graph = GraphDefinition.matrix(3, 3, [([1, 1, 0, 0, 1, 0, 0, 0, 1], 2),
                                        ([1, 0, 0, 0, 1, 1, 0, 0, 1], 2)],
                                   [1, 0, 0, 0, 1, 0, 0, 0, 1])
    codec = policy.MATRIX_STRUCTURAL_COORDINATES
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, codec.capability, policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        policy.DENSE_COLOR_ABI,
    ), True)
    bridge = matrix_native_bridge.compile_matrix_structural_bridge(graph, features)
    diagnostics = {}

    def catalog(*, capabilities=features, env=None, free=1 << 20):
        diagnostics.clear()
        return policy.automatic_affine_coordinates(
            graph, "balanced", capabilities, env or {}, {}, lambda: [dict(free_bytes=free)] * 2,
            adapter="matrix-structural", compact_allowed=True, diagnostics=diagnostics,
        )

    arm = catalog()
    plans = {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}
    assert len(plans) == 4 and arm.rank_domain == bridge.coordinates.domain == 8
    for plan in plans.values():
        proof = plan.recipe.evidence()
        assert proof["coordinate_certificate"] == bridge.certificate()
        assert proof["coordinate_compilation"]["canonical_certificate"] == bridge.canonical_certificate()
        assert proof["coordinate_compilation"]["metadata_floor_bytes"] == bridge.metadata_floor_bytes
        assert proof["coordinate_compilation"]["measured_speed_status"] == "UNVERIFIED"
        assert plan.memory.compile_launch({})[1][policy.DENSE_AFFINE_ENV] == "matrix-structural"
    assert plans[f"{codec.candidate}_materialized"].memory.workers.direct_rank == "0"
    assert admission_only_execution_eligible(codec.candidate)
    assert catalog(capabilities=dict(features, **{codec.capability: False})) is None
    assert diagnostics["reason"] == "AFFINE_NATIVE_ABI_UNAVAILABLE"
    assert catalog(env={policy.DENSE_AFFINE_ENV: "matrix"}) is None
    assert catalog(env={policy.DENSE_AFFINE_LAYOUT_ENV: "{}"}) is None
    assert catalog(free=bridge.metadata_floor_bytes + 23) is None
    refused = diagnostics["plans_excluded"]
    assert refused[codec.candidate + "_materialized"]["minimum_storage_bytes_by_rank"] == [
        bridge.metadata_floor_bytes + 24] * 2
    assert refused[codec.candidate]["minimum_storage_bytes_by_rank"] == [
        bridge.metadata_floor_bytes + bridge.transition_program_bytes + 24] * 2
    assert catalog(free=bridge.metadata_floor_bytes + 24).recipe.generation == "materialized"

    def work_limit(*_args, **_options):
        raise affine_coordinates.AffineBudgetExceeded("AFFINE_COMPILE_WORK_LIMIT")

    monkeypatch.setattr(matrix_native_bridge, "compile_matrix_coordinates", work_limit)
    arm = catalog()
    assert arm is not None  # Canonical analysis failure is no memory/compatibility proof.
    compilation = arm.recipe.evidence()["coordinate_compilation"]
    assert compilation["canonical_certificate"] is None
    assert compilation["canonical_analysis_exclusion"] == "AFFINE_COMPILE_WORK_LIMIT"
    assert diagnostics["native_admission_required"] is True


def test_affine_catalog_discovers_cyclic_and_symbol_adapters_without_graph_names():
    from multigpubfs import memory_admission as policy
    from multigpubfs.affine_coordinates import compile_permutation_coordinates

    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_MIXED_WIDE_ABI, "segmented_packet_transport_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
    ), True)
    # Reflection fixes the start but acts nontrivially after the rotation.
    graph = GraphDefinition.permutation([[1, 2, 0], [0, 2, 1]], [0, 1, 1], name="unlisted-fixture")
    diagnostics = {}
    arms = policy.automatic_coordinate_arms(
        graph, "maxmemory", features, {}, {}, lambda: [dict(free_bytes=1 << 20)] * 2,
        compact_allowed=True, diagnostics=diagnostics,
    )
    assert {arm.recipe.coordinates.worker_value for arm in arms} == {"cyclic", "permutation"}
    for arm in arms:
        assert arm.recipe.certificate["domain_kind"] == "invariant-affine-hull"
        assert arm.recipe.certificate["full_reachable_orbit_certified"] is False
        assert diagnostics[arm.recipe.candidate]["native_admission_required"] is True
    coordinate = compile_permutation_coordinates(graph)
    words = 4 + graph.generator_count * (len(coordinate.basis) + len(coordinate.basis) ** 2)
    assert policy._affine_transition_words(coordinate, limit=words) == words
    assert policy._affine_transition_words(coordinate, limit=words - 1) is None


def test_certified_ranked_dense_checks_weakest_rank_and_keeps_overrides():
    path = (4, 8, 2, 1, 7, 3, 5, 0, 6)
    start = list(range(len(path)))
    moves = []
    for left, right in zip(path, path[1:]):
        move = start.copy()
        move[left], move[right] = right, left
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    capabilities = dict.fromkeys(("permutation_bitmap_v1", "bitmap_dense_frontier_v1",
                                  "bitmap_pack4_experimental_v1", "bitmap_dense_rank_interval_v1",
                                  "segmented_packet_transport_v1"), True)
    inventory = [{"free_bytes": 3 << 30} for _ in range(8)]
    candidate, evidence = automatic_dense(graph, capabilities, {}, {}, lambda: inventory, compact_allowed=True)
    assert evidence == (362880, True)
    assert candidate.reason == "CERTIFIED_DENSE_LAYER"
    assert candidate.launch_options == {"bitmap_frontier": "dense", "bitmap_pack4": True, "transport": "compact"}
    infrastructure = {"MGBFS_GENERIC_SESSION_LOG_ROOT": "logs",
                      "MGBFS_SEGMENT_PACKET_BIND_ADDR": "127.0.0.1:30784",
                      "MGBFS_GENERIC_VRAM_RESERVE_BYTES": str(256 << 20),
                      "MGBFS_SEGMENT_LAYER_STATS": "1",
                      "MGBFS_SEGMENT_LAYER_STATS_MIN_DEPTH": "8",
                      "MGBFS_SEGMENT_LAYER_STATS_MAX_DEPTH": "40"}
    assert automatic_dense(graph, capabilities, infrastructure, {}, lambda: inventory, compact_allowed=True) == (
        candidate, evidence,
    )
    inventory[-1]["additional_reserve_bytes"] = (3 << 30) - 1
    assert automatic_dense(graph, capabilities, infrastructure, {}, lambda: inventory) == (None, None)
    explicit = dict(infrastructure, MGBFS_BITMAP_FRONTIER="queue")
    assert automatic_dense(graph, capabilities, explicit, {},
                           lambda: pytest.fail("explicit queue must win")) == (None, None)


def test_certified_relative_owner_arm_binds_native_launch(monkeypatch):
    from time import monotonic
    from types import SimpleNamespace

    from multigpubfs import cluster, distributed_launch, launch, owner_layout
    from multigpubfs.memory_admission import (
        BITMAP_OWNER_LAYOUT_ENV, BITMAP_RELATIVE_ADJACENT_ABI, CYCLIC_ADJACENT_PREFILTER_ARM,
        ranked_dense_owner_arms,
    )

    moves = [[1, 0, 2], [0, 2, 1]]
    graph = GraphDefinition.permutation(moves, [0, 2, 1])
    inventory = [{"free_bytes": 1 << 30}] * 2
    caps = dict.fromkeys(("permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_pack4_experimental_v1",
                          "bitmap_dense_rank_interval_v1", "segmented_packet_transport_v1",
                          "segmented_network_agreement_v1"), True)
    candidate, (domain, _) = automatic_dense(graph, caps, {}, {}, lambda: inventory, compact_allowed=True)

    def screen(*_, relative_order, **__):
        layouts = [owner_layout.RELATIVE_ORDER] if relative_order else ["lex-rank-interval"]
        return layouts[0], {"ranked_alternatives": layouts}

    monkeypatch.setattr(owner_layout, "rank_layout_candidates", screen)

    def owner_arms(definition=graph, **kwargs):
        arms, _ = ranked_dense_owner_arms(definition, candidate, domain, caps, inventory, [0, 0],
                                         deadline=monotonic() + 1, **kwargs)
        return arms

    assert owner_arms()["ranked_dense_owner"].memory.launch_options["bitmap_owner_layout"] == "lex-rank-interval"
    explicit = owner_arms(relative_env={"MGBFS_DENSE_ADJACENT_RANK": "1"})
    assert explicit["ranked_dense_owner"].memory.launch_options["bitmap_owner_layout"] == "lex-rank-interval"
    assert "ranked_dense_owner_adjacent" not in owner_arms(relative_env={})
    caps[BITMAP_RELATIVE_ADJACENT_ABI] = True
    layouts = owner_arms(relative_env={})
    direct = layouts["ranked_dense_owner_adjacent"]
    materialized = layouts["ranked_dense_owner"]
    assert direct.domain == materialized.domain
    assert direct.memory.launch_options == materialized.memory.launch_options
    duplicate_moves = GraphDefinition.permutation([*moves, moves[0]], graph.start)
    duplicate_owner = owner_arms(duplicate_moves, relative_env={})
    assert duplicate_owner["ranked_dense_owner"].domain == domain
    assert "ranked_dense_owner_adjacent" not in duplicate_owner
    assert "ranked_dense_owner_adjacent" not in owner_arms(relative_env={"MGBFS_DENSE_ADJACENT_RANK": "0"})
    assert "ranked_dense_owner_adjacent" not in owner_arms(relative_env={"MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "1"})
    arm = dict(materialized.memory.launch_options)
    assert arm.pop("transport") == "compact"
    plan = arm["_owner_layout_plan"]["plan"]
    assert plan["graph_digest"] == graph.digest()
    assert plan["owner_rows_by_rank"] == [3, 3] and plan["logical_to_physical_owner"] == [1, 0]

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(launch, "native_runtime", lambda *_, **__: ("native", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_, **__: caps)
    packet = {"MGBFS_SEGMENT_PACKET_CONTROL_ADDR": "127.0.0.1:10000"}
    settings = dict(devices=[0, 1], autotune=False, _prepare_execution_env=True, _native_env=packet, **arm)

    lowered = launch.run_graph(graph, None, **settings)
    assert tuple(lowered.get(key) for key in BITMAP_OWNER_LAYOUT_ENV) == ("0", "1", None)
    assert set(packet).isdisjoint(BITMAP_OWNER_LAYOUT_ENV)
    _, direct_env = direct.memory.compile_launch(packet)
    lowered_direct = launch.run_graph(graph, None, **dict(settings, _native_env=direct_env))
    assert lowered_direct == dict(lowered, MGBFS_DENSE_ADJACENT_RANK="1")

    other_start = GraphDefinition.permutation(moves, [0, 1, 2])
    prefilter_key = "MGBFS_SEGMENT_DENSE_RANK_PREFILTER"

    def traversal_arms(definition=graph, env=None):
        return ranked_dense_arms(definition, candidate, domain, caps, env or {},
                                 compact_allowed=True, save_all_states=False, world=2)

    assert CYCLIC_ADJACENT_PREFILTER_ARM not in traversal_arms()
    caps["bitmap_dense_rank_prefilter_auto_v1"] = True
    assert CYCLIC_ADJACENT_PREFILTER_ARM not in traversal_arms(other_start)
    assert CYCLIC_ADJACENT_PREFILTER_ARM not in traversal_arms(duplicate_moves)
    assert CYCLIC_ADJACENT_PREFILTER_ARM not in traversal_arms(env={prefilter_key: "0"})
    assert CYCLIC_ADJACENT_PREFILTER_ARM not in owner_arms(relative_env={})
    traversal = traversal_arms()
    filtered = traversal[CYCLIC_ADJACENT_PREFILTER_ARM]
    control = traversal["ranked_dense"]
    assert filtered.domain == control.domain
    filtered_options, filtered_env = filtered.memory.compile_launch(packet)
    control_options, control_env = control.memory.compile_launch(packet)
    assert filtered_options == control_options
    assert filtered_env == dict(control_env, MGBFS_DENSE_ADJACENT_RANK="1", **{prefilter_key: "auto"})
    filtered_options.pop("transport")
    filtered_settings = dict(settings, _native_env=filtered_env)
    filtered_settings.pop("_owner_layout_plan")
    filtered_settings.update(filtered_options)
    assert launch.run_graph(graph, None, **filtered_settings)[prefilter_key] == "auto"

    with pytest.raises(ValueError, match="BITMAP_OWNER_RELATIVE_ORDER_PLAN_IDENTITY"):
        launch.run_graph(other_start, None, **settings)

    # Each external worker sees one local device but verifies the full two-rank plan.
    monkeypatch.setenv("WORLD_SIZE", "2")
    placement = SimpleNamespace(world=2)
    monkeypatch.setattr(cluster, "current_cluster", lambda: SimpleNamespace(placement=placement))
    external = dict(settings, devices=[0], _prepare_execution_env=False, _prepare_external_env=True)
    lowered = launch.run_graph(graph, None, **external)
    assert lowered["MGBFS_SEGMENT_EXTERNAL_LINK"] == "1"
    assert tuple(lowered.get(key) for key in BITMAP_OWNER_LAYOUT_ENV) == ("0", "1", None)
    selection = external["_owner_layout_plan"]
    assert distributed_launch._checked_owner_environment(graph, lowered, selection, 2) == lowered
    with pytest.raises(RuntimeError, match="EXTERNAL_OWNER_LAYOUT_PLAN_IDENTITY"):
        distributed_launch._checked_owner_environment(other_start, lowered, selection, 2)
    placement.world = 3
    with pytest.raises(ValueError, match="SEGMENTED_EXTERNAL_RANK_NOT_VERIFIED"):
        launch.run_graph(graph, None, **external)
    placement.world = 2
    lowered_direct = launch.run_graph(graph, None, **dict(external, _native_env=direct_env))
    assert lowered_direct == dict(lowered, MGBFS_DENSE_ADJACENT_RANK="1")
    assert distributed_launch._checked_owner_environment(graph, lowered_direct, selection, 2) == lowered_direct
    external_filtered = launch.run_graph(graph, None, **dict(
        filtered_settings, devices=[0], _prepare_execution_env=False, _prepare_external_env=True,
    ))
    assert external_filtered["MGBFS_SEGMENT_EXTERNAL_LINK"] == "1"
    assert external_filtered[prefilter_key] == "auto" and external_filtered["MGBFS_DENSE_ADJACENT_RANK"] == "1"
    with pytest.raises(ValueError, match="INVALID_BITMAP_OWNER_RELATIVE_ORDER_ARM"):
        launch.run_graph(graph, None, **dict(external, _native_env=dict(direct_env, MGBFS_SEGMENT_DENSE_OWNER_ADAPT="1")))
    caps[BITMAP_RELATIVE_ADJACENT_ABI] = False
    with pytest.raises(RuntimeError, match="BITMAP_OWNER_RELATIVE_ADJACENT_RANK_NATIVE_ABI_MISSING"):
        launch.run_graph(graph, None, **dict(external, _native_env=direct_env))

    memory = {"resident_codec": "dense-ranked-v1", "bitmap_owner_page": 0,
              "bitmap_owner_layout": owner_layout.RELATIVE_ORDER, "bitmap_domain": 6, "bitmap_owner_rows": 3}
    rank_plan = {"capacity": 3}
    config = {"owner_layout_selection": selection, "devices": [0, 0],
              "rank_plans": [rank_plan, rank_plan], "graph_digest": graph.digest()}
    for rank in range(2):
        receipt = {"rank": rank, "world": 2, "device": 0, "plan": rank_plan, "graph_digest": graph.digest(),
                   "backend": "EXPERIMENTAL_PERMUTATION_BITMAP",
                   "segment_memory": dict(memory, bitmap_logical_owner=1-rank)}
        distributed_launch._check_owner_rank_receipt(config, receipt, rank)
        assert receipt["owner_layout_selection"] == selection
        with pytest.raises(RuntimeError, match="EXTERNAL_OWNER_LAYOUT_RANK_RECEIPT_MISMATCH"):
            distributed_launch._check_owner_rank_receipt(config, receipt, rank, direct_adjacent=True)
        receipt["segment_memory"]["packet_transport"] = {
            "adjacent_rank_action": True, "destination_local_rank_bytes": 4,
        }
        distributed_launch._check_owner_rank_receipt(config, receipt, rank, direct_adjacent=True)
    receipt["segment_memory"] = dict(memory, bitmap_logical_owner=1)
    with pytest.raises(RuntimeError, match="EXTERNAL_OWNER_LAYOUT_RANK_RECEIPT_MISMATCH"):
        distributed_launch._check_owner_rank_receipt(config, receipt, 1)


def test_multiset_owner_interval_prices_full_domain_and_uses_suffix_coordinate_order(monkeypatch):
    from collections import Counter
    from itertools import permutations
    from time import monotonic

    from multigpubfs import owner_layout
    from multigpubfs.memory_admission import BITMAP_MULTISET_INTERVAL_ABI, ranked_dense_owner_arms
    from multigpubfs.owner_layout_evidence import collect_owner_layout_evidence

    start = (2, 0, 2, 1, 0, 0)
    moves = [[1, 0, 2, 3, 4, 5], [0, 2, 1, 3, 4, 5],
             [0, 1, 2, 4, 3, 5], [0, 1, 2, 3, 5, 4]]
    graph = GraphDefinition.permutation(moves, list(start))
    evidence = collect_owner_layout_evidence(graph, 2, deadline=monotonic() + 2, multiset_interval=True)
    assert evidence["support_bounds"] == {}
    assert evidence["layouts"]["cyclic"]["domain"] == 9
    for suffix, coordinates in ((0, (0, 1, 2, 3, 4, 5)), (2, (5, 4, 0, 1, 2, 3))):
        name = "lex-rank-interval" if suffix == 0 else f"suffix-{suffix}"
        exact = sorted(set(permutations(start)), key=lambda state: tuple(state[i] for i in coordinates))
        root = exact.index(start) // 30
        row = evidence["layouts"][name]
        assert row["domain"] == len(exact) == 60
        assert row["owner_rows_by_rank"] == [30, 30] and row["root_logical_owner"] == root
        destinations = Counter((exact.index(tuple(start[i] for i in move)) // 30) ^ root for move in moves)
        first = evidence["prefix"]["layers"][0]["layouts"][name]
        assert first["owner_candidates_by_rank"] == [destinations[0], destinations[1]]

    inventory = [{"free_bytes": 1 << 30}] * 2
    caps = dict.fromkeys(("permutation_bitmap_v1", "permutation_bitmap_position_orbits_v1",
                          "bitmap_dense_frontier_v1", "bitmap_pack4_experimental_v1",
                          "bitmap_dense_rank_interval_v1", "segmented_packet_transport_v1"), True)
    candidate, (domain, _) = automatic_dense(graph, caps, {}, {}, lambda: inventory, compact_allowed=True)
    assert domain == 9
    option = {"suffix_length": 2}

    def screen(*_, cyclic_position_orbits, multiset_interval, **__):
        assert cyclic_position_orbits and multiset_interval
        return option, {"ranked_alternatives": [option], "forecasts": [{"option": option, "rank_domain": 60}]}

    monkeypatch.setattr(owner_layout, "rank_layout_candidates", screen)
    args = (graph, candidate, domain, caps, inventory, [0, 0])
    assert ranked_dense_owner_arms(*args, deadline=monotonic() + 1) == ({}, None)
    caps[BITMAP_MULTISET_INTERVAL_ABI] = True
    arms, _ = ranked_dense_owner_arms(*args, deadline=monotonic() + 1)
    arm = arms["ranked_dense_owner"]
    assert arm.domain == 60 and arm.memory.launch_options["bitmap_owner_layout"] == option

    receipt = {"resident_codec": "dense-ranked-v1", "bitmap_owner_layout": "suffix-interval",
               "bitmap_owner_suffix": 2, "bitmap_domain": 60}
    owner_layout.check_multiset_interval_receipts(graph, [receipt] * 2, 2)
    with pytest.raises(RuntimeError, match="BITMAP_OWNER_MULTISET_INTERVAL_RECEIPT_MISMATCH"):
        owner_layout.check_multiset_interval_receipts(graph, [receipt, dict(receipt, bitmap_domain=9)], 2)


def test_xor_span_admits_dense_when_ambient_planes_do_not_fit():
    from multigpubfs.memory_admission import DENSE_COLOR_ABI, DENSE_COLOR_ARM, dense_archive_layout

    start = list(range(24))
    generators = []
    for pair in range(1, 12):
        move = start.copy()
        move[0], move[1] = 1, 0
        a = pair * 2
        move[a], move[a + 1] = a + 1, a
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", "bitmap_dense_xor_span_v1",
        "bitmap_dense_product_rank_v1", "segmented_packet_transport_v1",
    ), True)

    def inventory():
        return [{"free_bytes": 512}, {"free_bytes": 512}]

    diagnostics = {}
    candidate, geometry = automatic_dense(
        graph, capabilities, {}, {}, inventory, compact_allowed=True, diagnostics=diagnostics,
    )
    assert geometry == (2048, False)
    assert candidate.reason == "CERTIFIED_XOR_SPAN_STORAGE"
    assert candidate.launch_options == {
        "bitmap_frontier": "dense", "bitmap_pack4": False,
        "transport": "compact", "bitmap_owner_layout": "cyclic",
    }
    assert candidate.workers.direct_rank == "1"
    for required_abi in ("bitmap_dense_product_rank_v1", "segmented_packet_transport_v1"):
        assert automatic_dense(graph, {**capabilities, required_abi: False}, {}, {}, inventory,
                               compact_allowed=True) == (None, None)
    assert diagnostics["ambient_domain"] == 4096
    assert diagnostics["plane_bytes_by_rank"] == [384, 384]
    assert automatic_dense(graph, capabilities, {}, {}, inventory) == (None, None)
    assert automatic_dense(graph, capabilities, {"MGBFS_DENSE_XOR_SPAN": "0"}, {}, inventory,
                           compact_allowed=True) == (None, None)
    assert automatic_dense(graph, capabilities, {}, {}, inventory, compact_allowed=True,
                           save_all_states=True) == (None, None)
    archive_inventory = [dict(free_bytes=row["free_bytes"] + layout["scratch_bytes"])
                         for row, layout in zip(inventory(), dense_archive_layout(graph.state_elements, [1024] * 2))]
    archived, archived_geometry = automatic_dense(
        graph, dict(capabilities, bitmap_dense_product_archive_v1=True), {}, {},
        lambda: archive_inventory,
        compact_allowed=True, save_all_states=True,
    )
    assert archived == candidate
    assert archived_geometry == geometry
    assert automatic_dense(graph, dict(capabilities, bitmap_dense_xor_span_v1=False), {}, {}, inventory,
                           compact_allowed=True) == (None, None)
    colors_caps = dict(capabilities, **{DENSE_COLOR_ABI: True})
    assert automatic_dense(graph, colors_caps, {}, {}, inventory, compact_allowed=True) == (candidate, geometry)
    colors, color_geometry = automatic_dense(
        graph, colors_caps, {}, {}, lambda: [{"free_bytes": 300}] * 2, compact_allowed=True,
    )
    assert color_geometry == geometry
    arms = ranked_dense_arms(graph, colors, color_geometry[0], colors_caps, {}, world=2,
                            compact_allowed=True, save_all_states=False)
    assert list(arms) == [DENSE_COLOR_ARM]
    assert colors.workers.dense_color_bits == "2" and colors.workers.direct_rank == "1"


def test_xor_constant_cycle_preserves_ranked_dense_and_old_wheel_control():
    start = list(range(16)) + [200, 200, 200]
    identity = list(range(len(start)))
    moves = []
    for pair in range(1, 8):
        move = identity.copy()
        move[:2] = [1, 0]
        move[2 * pair:2 * pair + 2] = [2 * pair + 1, 2 * pair]
        if pair == 1:
            move[-3:] = [17, 18, 16]
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "bitmap_dense_xor_span_v1",
        "segmented_packet_transport_v1",
    ), True)
    current = dict(capabilities, bitmap_dense_xor_constant_orbits_v1=True)

    def prepare(caps, budget):
        return automatic_dense(graph, caps, {}, {}, lambda: [{"free_bytes": budget}] * 2, compact_allowed=True)

    assert graph.xor_orbit().domain == 128
    assert prepare(capabilities, 40) == (None, None)
    candidate, geometry = prepare(current, 40)
    assert geometry == (128, False) and candidate.reason == "CERTIFIED_XOR_SPAN_STORAGE"
    candidate, geometry = prepare(capabilities, 128)
    arms = ranked_dense_arms(graph, candidate, geometry[0], capabilities, {}, world=2,
                            compact_allowed=True, save_all_states=False)
    assert arms["ranked_dense_product"].domain == 256


def test_singleton_direct_rank_uses_native_local_geometry_and_compressed_domain():
    from multigpubfs.memory_admission import (
        LOCAL_DIRECT_ARCHIVE_ABI, LOCAL_DIRECT_RANK_ABI, LOCAL_DIRECT_RANK_ARM, LOCAL_DIRECT_RANK_ENV,
        LOCAL_XOR_PULL_ARM, dense_archive_layout,
    )

    start = list(range(24))
    generators = []
    for left in range(2, len(start), 2):
        move = start.copy()
        move[0], move[1] = 1, 0
        move[left], move[left + 1] = left + 1, left
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_xor_span_v1", LOCAL_DIRECT_RANK_ABI,
    ), True)

    def compile_arms(free_bytes, env=None, *, features=capabilities, archive=False):
        env = {} if env is None else env
        if archive:
            # free_bytes names the graph-storage budget; export scratch is
            # compulsory for either exact archived representation.
            free_bytes += dense_archive_layout(graph.state_elements, [2048])[0]["scratch_bytes"]
        candidate, geometry = automatic_dense(
            graph, features, env, {}, lambda: [{"free_bytes": free_bytes}], save_all_states=archive,
        )
        if candidate is None:
            return {}
        return ranked_dense_arms(
            graph, candidate, geometry[0], features, env, compact_allowed=False, save_all_states=archive,
        )

    normal = compile_arms(1 << 20)
    compressed = compile_arms(1024)
    assert normal["ranked_dense"].domain == 4096
    assert normal[LOCAL_DIRECT_RANK_ARM].domain == compressed[LOCAL_DIRECT_RANK_ARM].domain == 2048
    assert list(compressed) == [LOCAL_DIRECT_RANK_ARM]
    options, env = compressed[LOCAL_DIRECT_RANK_ARM].memory.compile_launch({})
    assert options == {"bitmap_frontier": "dense", "bitmap_pack4": False, "bitmap_owner_layout": "cyclic"}
    assert env == {"MGBFS_DENSE_PRODUCT_RANK": "1", LOCAL_DIRECT_RANK_ENV: "1"}
    assert not compile_arms(1024, features={**capabilities, LOCAL_DIRECT_RANK_ABI: False})
    assert not compile_arms(1024, archive=True)
    archive_features = {**capabilities, LOCAL_DIRECT_ARCHIVE_ABI: True}
    assert compile_arms(1024, archive=True, features=archive_features) == compressed
    assert compile_arms(1 << 20, archive=True, features=archive_features) == normal
    assert LOCAL_DIRECT_RANK_ARM not in compile_arms(1 << 20, {"MGBFS_DENSE_PRODUCT_RANK": "0"})
    pull_features = {**archive_features, "bitmap_dense_local_direct_xor_pull_v1": True}
    for bytes_free in (1024, 1 << 20):
        arms = compile_arms(bytes_free, features=pull_features)
        push, pull = arms[LOCAL_DIRECT_RANK_ARM], arms[LOCAL_XOR_PULL_ARM]
        assert push.domain == pull.domain == 2048
        options, env = push.memory.compile_launch({})
        assert pull.memory.compile_launch({}) == (options, dict(env, MGBFS_DENSE_XOR_PULL="auto"))
        assert LOCAL_XOR_PULL_ARM not in compile_arms(bytes_free, features=pull_features, archive=True)


def test_signed_xor_rank_and_single_gpu_colors_use_independent_abis():
    from multigpubfs.memory_admission import (
        BITMAP_XOR_I64_ABI, DENSE_COLOR_ABI, DENSE_COLOR_ARM, DENSE_COLOR_CONTROL,
        DENSE_LOCAL_COLOR_ABI, LOCAL_DIRECT_ARCHIVE_ABI, LOCAL_DIRECT_RANK_ABI,
        LOCAL_DIRECT_RANK_ARM, LOCAL_DIRECT_RANK_ENV, dense_archive_layout,
    )

    identity = list(range(24))
    generators = []
    for left in range(2, len(identity), 2):
        move = identity.copy()
        move[:2] = [1, 0]
        move[left:left + 2] = [left + 1, left]
        generators.append(move)
    graph = GraphDefinition.permutation(generators, [-500 + 83 * i for i in identity])
    old = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_xor_span_v1", DENSE_COLOR_ABI,
        LOCAL_DIRECT_RANK_ABI, "segmented_packet_transport_v1",
    ), True)
    signed = {**old, BITMAP_XOR_I64_ABI: True}
    colored = {**signed, DENSE_LOCAL_COLOR_ABI: True}

    def compile_arms(caps, budget, *, world=1, archive=False):
        launch = dict(compact_allowed=world > 1, save_all_states=archive)
        if archive:
            budget += dense_archive_layout(graph.state_elements, [(2048 + world - 1) // world])[0]["scratch_bytes"]
        candidate, geometry = automatic_dense(
            graph, caps, {}, {}, lambda: [{"free_bytes": budget}] * world, **launch,
        )
        return {} if candidate is None else ranked_dense_arms(
            graph, candidate, geometry[0], caps, {}, world=world, **launch,
        )

    assert graph.xor_orbit().domain == 2048
    assert list(compile_arms(old, 4096)) == ["ranked_dense"]
    assert compile_arms(old, 1024) == {}
    assert compile_arms(signed, 1024)[LOCAL_DIRECT_RANK_ARM].domain == 2048
    assert compile_arms(signed, 512, world=2)["ranked_dense_product"].domain == 2048
    assert compile_arms(signed, 600) == {}
    assert compile_arms(colored, 600, archive=True) == {}

    pair = compile_arms(colored, 4096)
    control, compact = [pair[name] for name in (DENSE_COLOR_CONTROL, DENSE_COLOR_ARM)]
    control_args, control_env = control.memory.compile_launch({})
    compact_args, compact_env = compact.memory.compile_launch({})
    assert control.domain == compact.domain == 2048
    assert control_args == compact_args == {
        "bitmap_frontier": "dense", "bitmap_pack4": False, "bitmap_owner_layout": "cyclic", "shards": 1,
    }
    assert control_env[LOCAL_DIRECT_RANK_ENV] == "1"
    assert compact_env == {**control_env, "MGBFS_DENSE_COLOR_BITS": "2"}
    assert control_env["MGBFS_DENSE_COLOR_BITS"] == "3"

    compressed = compile_arms(colored, 1024)
    assert list(compressed) == [LOCAL_DIRECT_RANK_ARM, DENSE_COLOR_CONTROL, DENSE_COLOR_ARM]
    assert compressed[LOCAL_DIRECT_RANK_ARM].memory.workers.dense_color_bits is None
    assert compressed[DENSE_COLOR_CONTROL].memory.compile_launch({}) == (control_args, control_env)
    assert compressed[DENSE_COLOR_ARM].memory.compile_launch({}) == (compact_args, compact_env)

    archive_caps = {**colored, LOCAL_DIRECT_ARCHIVE_ABI: True}
    assert list(compile_arms(archive_caps, 1024, archive=True)) == [LOCAL_DIRECT_RANK_ARM]
    distributed = compile_arms(colored, 512, world=2)
    assert all(distributed[key].domain == compact.domain
               for key in ("ranked_dense_product", DENSE_COLOR_CONTROL, DENSE_COLOR_ARM))

    tight = compile_arms(colored, 600)
    assert list(tight) == [DENSE_COLOR_ARM]
    assert tight[DENSE_COLOR_ARM].domain == compact.domain


def test_wide_xor_candidate_keeps_ordinary_dense_and_checks_runtime_support():
    start = list(range(32))
    generators = []
    for left in range(2, len(start), 2):
        move = start.copy()
        move[0], move[1] = 1, 0
        move[left], move[left + 1] = left + 1, left
        generators.append(move)
    graph = GraphDefinition.permutation(generators, start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_xor_span_v1", "segmented_packet_transport_v1",
    ), True)
    candidate, (domain, _) = automatic_dense(
        graph, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 2, compact_allowed=True,
    )
    assert domain == 1 << 16
    assert "transport" not in candidate.launch_options

    def compile_direct(env=None, *, archive=False):
        return dense_product_candidate(
            graph, candidate, domain, capabilities, env or {}, compact_allowed=True, save_all_states=archive,
        )

    assert compile_direct() is None
    capabilities["bitmap_dense_xor_wide_states_v1"] = True
    direct, compressed_domain = compile_direct()
    assert compressed_domain == 1 << 15
    assert direct.launch_options == {
        "bitmap_frontier": "dense", "bitmap_pack4": False, "transport": "compact",
        "bitmap_owner_layout": "cyclic",
    }
    assert direct.workers.direct_rank == "1"
    uncompressed, uncompressed_domain = compile_direct({"MGBFS_DENSE_XOR_SPAN": "0"})
    assert uncompressed == direct
    assert uncompressed_domain == domain
    assert compile_direct({"MGBFS_DENSE_PRODUCT_RANK": "0"}) is None
    assert compile_direct(archive=True) is None
    capabilities["bitmap_dense_product_archive_v1"] = True
    assert compile_direct(archive=True) == (direct, compressed_domain)

    from multigpubfs.memory_admission import DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL, DENSE_GENERATION_ARM

    arms = ranked_dense_arms(
        graph, candidate, domain, {**capabilities, "bitmap_dense_xor_pull_v1": True,
                                   "bitmap_dense_rank_prefilter_auto_v1": True,
                                   "bitmap_dense_generation_transfer_v1": True,
                                   "bitmap_dense_owner_adaptation_v1": True,
                                   "bitmap_dense_direct_owner_adaptation_v1": True}, {},
        compact_allowed=True, save_all_states=False, world=2,
    )
    assert arms["ranked_dense_product"].memory == direct
    owner_swap = arms[DENSE_DIRECT_OWNER_ARM]
    owner_control = arms[DENSE_DIRECT_OWNER_CONTROL]
    assert owner_swap.domain == owner_control.domain == compressed_domain
    assert owner_swap.memory.launch_options == owner_control.memory.launch_options == {
        **direct.launch_options, "shards": 1, "bitmap_pack4": False,
    }
    assert owner_swap.memory.workers.dense_owner_adaptation == "1"
    assert owner_control.memory.workers.dense_owner_adaptation == "0"
    push = arms["ranked_dense_xor_push"]
    pull = arms["ranked_dense_xor_pull"]
    assert push.domain == pull.domain == compressed_domain
    assert push.memory.launch_options == {**direct.launch_options, "shards": 1}
    options, env = pull.memory.compile_launch({})
    assert options == push.memory.launch_options
    assert env == {"MGBFS_DENSE_PRODUCT_RANK": "1", "MGBFS_DENSE_XOR_PULL": "auto"}
    prefilter = arms["ranked_dense_product_prefilter"]
    assert prefilter.domain == compressed_domain
    assert prefilter.memory.compile_launch({}) == (
        direct.launch_options, {"MGBFS_DENSE_PRODUCT_RANK": "1", "MGBFS_SEGMENT_DENSE_RANK_PREFILTER": "auto"},
    )
    assert arms[DENSE_GENERATION_ARM].domain == compressed_domain
    assert arms[DENSE_GENERATION_ARM].memory.compile_launch({}) == (
        direct.launch_options, {"MGBFS_DENSE_PRODUCT_RANK": "1", "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto"},
    )


def test_dense_delegation_reuses_the_certified_adjacent_control():
    from dataclasses import replace

    from multigpubfs.memory_admission import BITMAP_RELATIVE_ADJACENT_ABI, DENSE_GENERATION_ARM

    graph = GraphDefinition.permutation([[1, 0, 2], [0, 2, 1]], [0, 1, 2])
    capabilities = dict.fromkeys((
        "bitmap_dense_generation_transfer_v1", "bitmap_dense_rank_interval_v1",
        "segmented_packet_transport_v1", BITMAP_RELATIVE_ADJACENT_ABI,
    ), True)
    options = dict(transport="compact", bitmap_frontier="dense", bitmap_pack4=True,
                   bitmap_owner_layout="lex-rank-interval")
    dense = TraversalMemory("permutation_bitmap", "atomic", "MEASURED_DENSE_PREFIX", options)

    def compile_arms(env=None, *, save=False, candidate=dense):
        return ranked_dense_arms(
            graph, candidate, 6, capabilities, env or {}, compact_allowed=True, save_all_states=save, world=2,
        )

    arms = compile_arms()
    assert set(arms) == {"ranked_dense", DENSE_GENERATION_ARM}
    assert arms[DENSE_GENERATION_ARM].memory.compile_launch({}) == (
        options, {"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto"},
    )
    assert arms[DENSE_GENERATION_ARM].domain == arms["ranked_dense"].domain == 6
    assert DENSE_GENERATION_ARM not in compile_arms(save=True)
    assert DENSE_GENERATION_ARM not in compile_arms(candidate=replace(
        dense, launch_options=dict(options, bitmap_owner_layout={"suffix_length": 1}),
    ))
    for override in (
        {"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "0"},
        {"MGBFS_DENSE_XOR_PULL": "auto"},
        {"MGBFS_DENSE_ADJACENT_RANK": "0"},
        {"MGBFS_SEGMENT_DENSE_RANK_PREFILTER": "auto"},
        {"MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "1"},
    ):
        assert DENSE_GENERATION_ARM not in compile_arms(override)
    capabilities["bitmap_dense_generation_transfer_v1"] = False
    assert DENSE_GENERATION_ARM not in compile_arms()


def test_mixed_interval_generation_compiles_supported_schedule_only_on_one_host():
    from multigpubfs.memory_admission import (
        BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_GENERATION_ABI,
        BITMAP_MIXED_INTERVAL_GENERATION_OVERLAP_ABI, DENSE_INTERVAL_GENERATION_ARM,
        DENSE_MIXED_INTERVAL_ARM, RankedDenseArm, TraversalMemory, WorkerPlan, _dense_mixed_interval_arms,
    )

    graph = GraphDefinition.permutation(
        [[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], [10, 11, 11, 20, 21, 21],
    )
    capabilities = dict.fromkeys((BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_GENERATION_ABI,
                                  BITMAP_MIXED_INTERVAL_GENERATION_OVERLAP_ABI), True)
    product = RankedDenseArm(TraversalMemory(
        "permutation_bitmap", "atomic", "TEST", {"transport": "compact"}, WorkerPlan(direct_rank="1"),
    ), 9)
    flags = "MGBFS_SEGMENT_GENERATION_OVERLAP"

    def arms(on_one_host, env=None):
        return _dense_mixed_interval_arms(graph, product, capabilities, env or {}, 2, on_one_host, None)

    built = arms(True)
    control_options, control_env = built[DENSE_MIXED_INTERVAL_ARM].memory.compile_launch({})
    delegated_options, delegated_env = built[DENSE_INTERVAL_GENERATION_ARM].memory.compile_launch({})
    assert delegated_options == control_options
    assert delegated_env == {**control_env, "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto", flags: "1"}
    assert DENSE_INTERVAL_GENERATION_ARM not in arms(False)
    assert DENSE_INTERVAL_GENERATION_ARM not in arms(True, {flags: "0"})
    capabilities.pop(BITMAP_MIXED_INTERVAL_GENERATION_OVERLAP_ABI)
    older = arms(True)[DENSE_INTERVAL_GENERATION_ARM]
    assert flags not in older.memory.compile_launch({})[1]


def test_sparse_pull_admits_a_domain_that_cannot_gather_full_frontiers():
    start = list(range(58))
    moves = []
    for left in range(0, len(start), 2):
        move = start.copy()
        move[left], move[left + 1] = left + 1, left
        moves.append(move)
    graph = GraphDefinition.permutation(moves, start)
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_xor_span_v1",
        "bitmap_dense_xor_wide_states_v1", "bitmap_dense_xor_pull_v1", "segmented_packet_transport_v1",
    ), True)
    baseline, (domain, _) = automatic_dense(
        graph, caps, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 8, compact_allowed=True,
    )
    assert domain == 1 << 29

    def arms(features, env):
        return ranked_dense_arms(
            graph, baseline, domain, features, env, compact_allowed=True, save_all_states=False, world=8,
        )

    assert "ranked_dense_xor_pull" not in arms(caps, {})
    sparse = dict(caps, bitmap_dense_xor_sparse_pull_v1=True)
    assert "ranked_dense_xor_pull" in arms(sparse, {})
    assert "ranked_dense_xor_pull" not in arms(sparse, {"MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE": "0"})


def test_binary_matrix_sparse_pull_uses_native_pivot_peers_for_workspace():
    from math import comb

    from multigpubfs.permutation_coordinates import XorOrbit
    from multigpubfs.workload_geometry import CyclicTranslationLayers, XorRelationLayers

    dimensions, world = 29, 8
    width = dimensions + 1
    identity = [int(row == column) for row in range(width) for column in range(width)]
    # The lower-axis relations share one support. Even when an analytic
    # proof exists, the native candidate must quote its own descending
    # pivot coordinates, where the three highest axes own peers.
    masks = [1 << axis for axis in range(dimensions)] + [3 | (1 << axis) for axis in range(2, 9)]

    def graph_with(extra=()):
        matrices = []
        for mask in [*masks, *extra]:
            matrix = identity.copy()
            for row in range(dimensions):
                matrix[row * width + dimensions] = -((mask >> row) & 1)
            matrices.append((matrix, 2))
        return GraphDefinition.matrix(width, 1, matrices, [0] * dimensions + [1])

    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_binary_matrix_v1", "bitmap_dense_xor_pull_v1", "segmented_packet_transport_v1",
    ), True)
    sparse = dict(caps, bitmap_dense_xor_sparse_pull_v1=True)
    graph = graph_with()
    orbit = XorOrbit.compile_binary_matrix(graph)
    assert not orbit.has_analytic_distance
    layers = XorRelationLayers.compile(orbit, lambda: None)
    # Flipping any related axis lets us complement both low bits for
    # free. Thus the low pair contributes 2+2t for every nonempty
    # related subset and (1+t)^2 for the empty one. Unrelated axes
    # each contribute 1+t, giving the following exact coefficients.
    related = len(masks) - dimensions
    independent = dimensions - related - 2
    expected = tuple(2 * comb(dimensions - 1, d)
                     + (comb(independent + 1, d - 1) if d else 0)
                     - comb(independent + 1, d) for d in range(dimensions))
    assert layers.layer_sizes() == expected
    assert CyclicTranslationLayers.compile(graph) is None

    def portfolio(definition, features, env):
        inventory = [{"free_bytes": 1 << 30}] * world
        dense, geometry = automatic_dense(definition, features, env, {}, lambda: inventory, compact_allowed=True)
        assert geometry == (1 << dimensions, False)
        baseline = TraversalMemory("segmented24", "atomic", "DEFAULT", {})
        return compile_traversal_arms(
            definition, "balanced", baseline, lambda _: baseline, features, env, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=False, world=world,
            dense=dense, dense_geometry=geometry, dense_inventory=inventory,
        )

    # At eight ranks the all-gather takes 64 MiB while three peer
    # planes take 24 MiB. The native transport limit is 32 MiB.
    arms = portfolio(graph, sparse, {})
    assert arms["ranked_dense_xor_pull"].rank_domain == 1 << dimensions
    push = arms["ranked_dense_xor_push"].memory.compile_launch({})
    assert arms["ranked_dense_xor_pull"].memory.compile_launch({}) == (
        push[0], {**push[1], "MGBFS_DENSE_XOR_PULL": "auto"},
    )
    assert "ranked_dense_xor_pull" not in portfolio(graph, caps, {})
    assert "ranked_dense_xor_pull" not in portfolio(graph, sparse, {"MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE": "0"})
    five_peers = graph_with(((1 << 28) | (1 << 27), (1 << 27) | (1 << 26)))
    assert "ranked_dense_xor_pull" not in portfolio(
        five_peers, sparse, {"MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE": "1"},
    )


def test_mixed_pull_pins_sparse_exchange_when_only_peer_workspace_fits():
    from itertools import zip_longest

    from multigpubfs.memory_admission import (
        DENSE_PULL_SPARSE_ENV, MAX_DENSE_PULL_WORKSPACE_BYTES, TraversalMemory, compile_traversal_arms,
    )
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    world, factors = 16, 18
    identity = list(range(3 * factors))
    start = [0, 0, 1] * factors

    def swap(*left):
        move = identity.copy()
        for index in left:
            move[index], move[index + 1] = move[index + 1], move[index]
        return move

    # Local adjacent swaps have delta +/-1 in each ternary factor. Couple
    # the nine factors with weights +/-3 and +/-5 mod 16. Their joint moves
    # add precisely the peer offsets +/-2 and 8 to the eight odd offsets.
    moves = [swap(index) for index in identity if index % 3 != 2]
    weights = [pow(3, factors - index - 1, world) for index in range(factors)]
    thirds = [3 * index for index, value in enumerate(weights) if value in (3, 13)]
    fifths = [3 * index for index, value in enumerate(weights) if value in (5, 11)]
    connected = [index for pair in zip_longest(thirds, fifths) for index in pair if index is not None]
    moves.extend(swap(left, right) for left, right in zip(connected, connected[1:]))
    graph = GraphDefinition.permutation(moves, start)
    wide = GraphDefinition.permutation(moves + [swap(*thirds[:2])], start)
    coordinates = PermutationCoordinates.compile(graph)
    domain = coordinates.domain
    slice_bytes = 8 * ((domain // world + 63) // 64)
    peers = coordinates.predecessor_owner_peers(world)
    assert domain == 3 ** factors and len(peers) == 11
    assert slice_bytes * len(peers) <= MAX_DENSE_PULL_WORKSPACE_BYTES < slice_bytes * world
    assert len(PermutationCoordinates.compile(wide).predecessor_owner_peers(world)) == 13

    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "bitmap_dense_mixed_wide_states_v1",
        "bitmap_dense_mixed_pull_v1", "bitmap_dense_mixed_uneven_pull_v1", "bitmap_dense_mixed_sparse_pull_v1",
        "segmented_packet_transport_v1",
    ), True)
    inventory = [{"free_bytes": 1 << 30}] * world
    baseline = TraversalMemory("segmented24", "atomic", "DEFAULT", {})

    def portfolio(definition, features, env, *, archive=False):
        dense, geometry = automatic_dense(definition, features, env, {}, lambda: inventory, compact_allowed=True)
        assert geometry == (domain, False)
        return compile_traversal_arms(
            definition, "balanced", baseline, lambda _: baseline, features, env, balanced_key="current",
            automatic=True, compact_allowed=True, save_all_states=archive, world=world,
            dense=dense, dense_geometry=geometry, dense_inventory=inventory,
        )

    arms = portfolio(graph, capabilities, {})
    push = arms["ranked_dense_mixed_push"].memory.compile_launch({})
    assert push[0]["shards"] == 1
    assert arms["ranked_dense_mixed_pull"].memory.compile_launch({}) == (
        push[0], {**push[1], "MGBFS_DENSE_XOR_PULL": "mixed-auto", DENSE_PULL_SPARSE_ENV: "1"},
    )
    explicit = {DENSE_PULL_SPARSE_ENV: "1"}
    pinned = portfolio(graph, capabilities, explicit)["ranked_dense_mixed_pull"]
    assert pinned.memory.workers.xor_pull_sparse_exchange is None
    assert pinned.memory.compile_launch(explicit)[1][DENSE_PULL_SPARSE_ENV] == "1"
    for policy in ("0", "auto"):
        assert "ranked_dense_mixed_pull" not in portfolio(graph, capabilities, {DENSE_PULL_SPARSE_ENV: policy})
    assert "ranked_dense_mixed_pull" not in portfolio(wide, capabilities, {})
    assert "ranked_dense_mixed_pull" not in portfolio(
        graph, dict(capabilities, bitmap_dense_mixed_sparse_pull_v1=False), {},
    )
    assert "ranked_dense_mixed_pull" not in portfolio(graph, capabilities, {}, archive=True)


def test_wide_mixed_rank_offers_live_candidates_only_with_matching_abi():
    cycles = 15
    start = [1, 0, 0] * cycles + [0, 1]
    identity = list(range(len(start)))
    moves = []
    for left in range(0, 3 * cycles, 3):
        a, b, c = identity[left:left + 3]
        for cycle in ([b, c, a], [c, a, b]):
            move = identity.copy()
            move[left:left + 3] = cycle
            moves.append(move)
    moves.append(identity[:-2] + identity[-2:][::-1])
    graph = GraphDefinition.permutation(moves, start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", "bitmap_dense_mixed_pull_v1",
        "segmented_packet_transport_v1", "bitmap_dense_local_direct_rank_v1",
        "bitmap_dense_xor_wide_states_v1",
    ), True)
    inventory = lambda: [{"free_bytes": 1 << 30}] * 2
    candidate, (domain, _) = automatic_dense(graph, capabilities, {}, {}, inventory)
    assert domain == 2 * 3 ** cycles

    def compile_arms(caps, world):
        return ranked_dense_arms(
            graph, candidate, domain, caps, {}, world=world, compact_allowed=world > 1, save_all_states=False,
        )

    assert set(compile_arms(capabilities, 2)) == {"ranked_dense"}
    assert set(compile_arms(capabilities, 1)) == {"ranked_dense"}
    capabilities.pop("bitmap_dense_xor_wide_states_v1")
    capabilities["bitmap_dense_mixed_wide_states_v1"] = True
    arms = compile_arms(capabilities, 2)
    for name in ("ranked_dense_product", "ranked_dense_mixed_pull"):
        assert arms[name].domain == domain
        options, env = arms[name].memory.compile_launch({})
        assert options["bitmap_pack4"] is False and options["bitmap_owner_layout"] == "cyclic"
        assert options["transport"] == "compact" and env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    singleton = compile_arms(capabilities, 1)["ranked_dense_local_rank"]
    assert singleton.domain == domain and singleton.memory.workers.local_direct_rank == "1"
    assert "ranked_dense_local_mixed_pull" not in compile_arms(capabilities, 1)
    capabilities["bitmap_dense_local_direct_mixed_pull_v1"] = True
    pull = compile_arms(capabilities, 1)["ranked_dense_local_mixed_pull"]
    options, env = singleton.memory.compile_launch({})
    assert pull.domain == singleton.domain
    assert pull.memory.compile_launch({}) == (options, dict(env, MGBFS_DENSE_XOR_PULL="mixed-auto"))


def test_signed_mixed_rank_uses_unpacked_capability_and_keeps_materialized_control():
    graph = GraphDefinition.permutation(
        [[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]],
        [256, -7, 1, -(1 << 63), 0, (1 << 63) - 1],
    )
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        "bitmap_dense_local_direct_rank_v1",
    ), True)
    candidate, (domain, _) = automatic_dense(
        graph, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 2,
    )

    def compile_arms(caps, world, *, archive=False, env=None):
        return ranked_dense_arms(
            graph, candidate, domain, caps, env or {},
            world=world, compact_allowed=world > 1, save_all_states=archive,
        )

    assert domain == 36
    assert set(compile_arms(capabilities, 2)) == {"ranked_dense"}
    assert set(compile_arms(capabilities, 1)) == {"ranked_dense"}
    capable = dict(capabilities, bitmap_dense_mixed_wide_states_v1=True)
    arms = compile_arms(capable, 2)
    assert arms["ranked_dense"].memory.workers.direct_rank == "0"
    options, env = arms["ranked_dense_product"].memory.compile_launch({})
    assert options == {"bitmap_frontier": "dense", "bitmap_pack4": False,
                       "bitmap_owner_layout": "cyclic", "transport": "compact"}
    assert env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    assert compile_arms(capable, 1)["ranked_dense_local_rank"].domain == domain
    assert set(compile_arms(capable, 2, archive=True)) == {"ranked_dense"}
    assert "ranked_dense_product" in compile_arms(dict(capable, bitmap_dense_product_archive_v1=True), 2, archive=True)
    assert "ranked_dense_product" not in compile_arms(capable, 2, env={"MGBFS_DENSE_PRODUCT_RANK": "0"})


@pytest.mark.parametrize("adjacent", [False, True])
def test_ranked_dense_colors_uses_matched_push_control(adjacent):
    from multigpubfs.memory_admission import (DENSE_COLOR_ABI, DENSE_COLOR_ARM, DENSE_COLOR_BITS_ENV,
                                             DENSE_COLOR_CONTROL, ranked_dense_owner_arms)

    def adjacent_graph(width):
        order = list(range(width))
        generators = []
        for i in range(len(order) - 1):
            move = order.copy()
            move[i], move[i + 1] = move[i + 1], move[i]
            generators.append(move)
        return GraphDefinition.permutation(generators, order)

    graph = (adjacent_graph(8) if adjacent else
             GraphDefinition.permutation([[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], list(range(6))))
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_pack4_experimental_v1", "bitmap_dense_rank_interval_v1", "bitmap_dense_relative_adjacent_rank_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        DENSE_COLOR_ABI,
    ), True)
    candidate, geometry = automatic_dense(
        graph, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 2, compact_allowed=True,
    )
    baseline = TraversalMemory("legacy", "atomic", "DEFAULT", {})

    def compile_arms(caps, *, env=None, world=2, archive=False):
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, caps, env or {},
            balanced_key="current", automatic=True, world=world, compact_allowed=world > 1,
            save_all_states=archive, dense=candidate, dense_geometry=geometry,
        )

    arms = compile_arms(capabilities)
    control, colors = arms[DENSE_COLOR_CONTROL], arms[DENSE_COLOR_ARM]
    assert control.rank_domain == colors.rank_domain == geometry[0]
    control_options, control_env = control.memory.compile_launch({})
    color_options, color_env = colors.memory.compile_launch({})
    assert color_options == control_options == {
        "bitmap_frontier": "dense", "bitmap_pack4": True, "bitmap_owner_layout": "cyclic",
        "transport": "compact", "shards": 1,
    }
    assert color_env == dict(control_env, **{DENSE_COLOR_BITS_ENV: "2"})
    assert control_env == {
        "MGBFS_DENSE_PRODUCT_RANK": "0" if adjacent else "1",
        "MGBFS_DENSE_ADJACENT_RANK": "1" if adjacent else "0",
        "MGBFS_DENSE_XOR_PULL": "0", "MGBFS_BITMAP_DENSE_PREFIX": "flat",
        "MGBFS_BITMAP_DENSE_ACTIVE_INDEX": "0", DENSE_COLOR_BITS_ENV: "3",
    }
    for rejected in (compile_arms(dict(capabilities, **{DENSE_COLOR_ABI: False})),
                     compile_arms(capabilities, world=1), compile_arms(capabilities, archive=True),
                     compile_arms(capabilities, env={DENSE_COLOR_BITS_ENV: "3"}),
                     compile_arms(capabilities, env={"MGBFS_DENSE_XOR_PULL": "mixed-auto"}),
                     compile_arms(capabilities, env={"MGBFS_SEGMENT_DENSE_RANK_PREFILTER": "auto"}),
                     compile_arms(capabilities, env={"MGBFS_BITMAP_DENSE_ACTIVE_INDEX": "1"}),
                     compile_arms(capabilities, env={"MGBFS_BITMAP_DENSE_PREFIX": "grouped"}),
                     compile_arms(capabilities, env={"MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "1"}),
                     compile_arms(capabilities, env={"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto"})):
        assert DENSE_COLOR_ARM not in rejected and DENSE_COLOR_CONTROL not in rejected
        assert "ranked_dense" in rejected
    if adjacent:
        inventory = [{"free_bytes": 6000}] * 2
        pinned, geometry = automatic_dense(graph, capabilities, {}, {}, lambda: inventory, compact_allowed=True)
        assert geometry == (40320, False)
        assert pinned.workers.adjacent_rank == "1" and pinned.workers.dense_color_bits == "2"
        assert ranked_dense_owner_arms(graph, pinned, geometry[0], capabilities, inventory, [0, 0],
                                       deadline=None) == ({}, None)
        large = adjacent_graph(16)
        ordinary, geometry = automatic_dense(
            large, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 60}] * 2, compact_allowed=True,
        )
        arms = ranked_dense_arms(large, ordinary, geometry[0], capabilities, {}, world=2,
                                compact_allowed=True, save_all_states=False)
        assert "ranked_dense" in arms and DENSE_COLOR_ARM not in arms and DENSE_COLOR_CONTROL not in arms
        # 3 TiB would hold the mandatory color storage but exceed the flat CUB tile ceiling.
        assert automatic_dense(large, capabilities, {}, {}, lambda: [{"free_bytes": 3 << 40}] * 2,
                               compact_allowed=True) == (None, None)


def test_ranked_dense_colors_only_uses_physical_owner_storage_floor():
    from multigpubfs.memory_admission import DENSE_COLOR_ABI, DENSE_COLOR_ARM, DENSE_COLOR_CONTROL

    # Eight radix-three components give 6561 ranks. Among 34 GPUs only
    # logical owner 33 has 192 rows. The seed in that owner swaps it to GPU 0.
    identity = list(range(24))
    digits = [(0, 0, 1)] * 4 + [(0, 1, 0), (0, 0, 1), (1, 0, 0), (0, 0, 1)]
    moves = [identity[:i] + [i + 1, i + 2, i] + identity[i + 3:] for i in range(0, len(identity), 3)]
    graph = GraphDefinition.permutation(moves, [value for digit in digits for value in digit])
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        DENSE_COLOR_ABI,
    ), True)
    tight = [64] + [72] * 33
    diagnostics = {}

    def candidate(budgets, **kwargs):
        return automatic_dense(graph, capabilities, {}, {},
                               lambda: [{"free_bytes": available + 17, "additional_reserve_bytes": 17}
                                        for available in budgets], compact_allowed=True, **kwargs)

    memory, geometry = candidate(tight, diagnostics=diagnostics)
    assert geometry == (6561, False)
    assert diagnostics["native_admission_required"] is True
    assert diagnostics["minimum_storage_bytes_by_rank"] == tight
    assert diagnostics["status"] == "CANDIDATE"
    arms = ranked_dense_arms(graph, memory, geometry[0], capabilities, {}, world=34,
                            compact_allowed=True, save_all_states=False)
    assert list(arms) == [DENSE_COLOR_ARM]
    assert (arms[DENSE_COLOR_ARM].memory.workers.dense_color_bits, arms[DENSE_COLOR_ARM].domain) == ("2", 6561)
    assert candidate([63, *tight[1:]]) == (None, None)
    assert candidate(tight[::-1]) == (None, None)
    assert candidate(tight, save_all_states=True) == (None, None)
    assert candidate(tight, certified_only=True) == (None, None)

    regular, geometry = candidate([72] + [96] * 33)
    arms = ranked_dense_arms(graph, regular, geometry[0], capabilities, {}, world=34,
                            compact_allowed=True, save_all_states=False)
    assert DENSE_COLOR_CONTROL in arms and "ranked_dense" in arms


def test_weighted_dense_is_considered_when_equal_owners_do_not_fit(monkeypatch, tmp_path):
    from multigpubfs import distributed_launch
    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_INTERVAL_ABI, DENSE_COLOR_ABI, DENSE_COLOR_ARM, DENSE_COLOR_BITS_ENV, DENSE_COLOR_CONTROL,
        DENSE_WEIGHTED_INTERVAL_ARM, WEIGHTED_INTERVAL_ENV, choose_traversal_fallback,
    )
    from multigpubfs.process_control import NativeGraphAdmissionError

    identity = list(range(24))
    moves = [identity[:i] + [i + 1, i + 2, i] + identity[i + 3:] for i in range(0, len(identity), 3)]
    graph = GraphDefinition.permutation(moves, [0, 0, 1] * 8)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        DENSE_COLOR_ABI, BITMAP_WEIGHTED_INTERVAL_ABI,
    ), True)

    def inventory(*budgets):
        return [{"free_bytes": budget + 17, "additional_reserve_bytes": 17} for budget in budgets]

    def candidate(*budgets, **options):
        return automatic_dense(graph, capabilities, {}, {}, lambda: inventory(*budgets),
                               compact_allowed=True, **options)

    diagnostics = {}
    memory, geometry = candidate(700, 2700, diagnostics=diagnostics)
    assert geometry == (3 ** 8, False)
    assert diagnostics["native_admission_required"] is True
    assert diagnostics["available_bytes_by_rank"] == [700, 2700]
    arms = ranked_dense_arms(graph, memory, geometry[0], capabilities, {}, world=2, compact_allowed=True,
                            save_all_states=False)
    assert list(arms) == [DENSE_WEIGHTED_INTERVAL_ARM]
    options, env = arms[DENSE_WEIGHTED_INTERVAL_ARM].memory.compile_launch({})
    assert options == {"bitmap_frontier": "dense", "bitmap_owner_page": 0, "bitmap_pack4": False,
                       "bitmap_owner_layout": "cyclic", "shards": 1, "transport": "compact"}
    assert env[WEIGHTED_INTERVAL_ENV] == "1" and env["MGBFS_DENSE_PRODUCT_RANK"] == "1"
    assert candidate(700, 2700, save_all_states=True) == (None, None)
    assert candidate(700, 1700) == (None, None)
    assert candidate(1500, 2700)[0].workers.dense_weighted_interval is None

    # This lower bound admits color storage while ruling out every even
    # three-plane recipe. The real native workspaces are checked separately.
    memory, geometry = candidate(900, 2700)
    assert memory.workers.dense_color_bits == "2"
    baseline = TraversalMemory("segmented24", "atomic", "DEFAULT", {})
    rows = inventory(900, 2700)
    compile_exclusions = {}
    configurations = compile_traversal_arms(
        graph, "balanced", baseline, lambda _: baseline, capabilities, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=False, world=2,
        dense=memory, dense_geometry=geometry, dense_inventory=rows, excluded=compile_exclusions,
    )
    assert DENSE_COLOR_ARM in configurations and "ranked_dense" not in configurations
    assert DENSE_COLOR_CONTROL not in configurations
    assert compile_exclusions[DENSE_COLOR_CONTROL] == {
        "status": "CAPACITY_SCREEN_REFUSED", "reason": "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM",
    }

    def graph_plan(_native, env, _definition, _directory, rank_inventory, shards, *, raise_refusal):
        assert rank_inventory == rows and shards == 1 and raise_refusal
        if env.get(WEIGHTED_INTERVAL_ENV) == "1":
            assert DENSE_COLOR_BITS_ENV not in env
            return {"weighted_dense_owner_ends": [1728, geometry[0]]}
        code = "DENSE_BITMAP_NO_VRAM" if env.get(DENSE_COLOR_BITS_ENV) == "2" else "SEGMENTED_NO_CAPACITY"
        raise NativeGraphAdmissionError(code, code)

    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", graph_plan)
    prepare = {name: lambda arm=arm: arm.memory.compile_launch({})[1] for name, arm in configurations.items()}
    admitted, excluded = distributed_launch.preflight_execution_candidates(
        graph, "native", prepare, rows, float("inf"), scratch=tmp_path,
    )
    assert admitted[DENSE_COLOR_ARM] is False and admitted[DENSE_WEIGHTED_INTERVAL_ARM] is True
    assert excluded[DENSE_COLOR_ARM]["status"] == "NATIVE_ADMISSION_REFUSED"
    assert choose_traversal_fallback(
        configurations, admitted, [name for name, ok in admitted.items() if ok], {},
        default="current", balanced_key="current", certified_dense=False,
    ) == (DENSE_WEIGHTED_INTERVAL_ARM, True)

    capabilities[BITMAP_WEIGHTED_INTERVAL_ABI] = False
    assert candidate(700, 2700) == (None, None)


@pytest.mark.parametrize("code,batch,expected,status", [
    ("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_CYCLIC_PHASE_NATIVE_ABI_MISSING", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_PRIME_PHASE_NATIVE_ABI_MISSING", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_AFFINE_NATIVE_ABI_MISSING", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_MATRIX_STRUCTURAL_NATIVE_ABI_MISSING", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_AFFINE_LAYOUT_OWNER_GEOMETRY", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_AFFINE_LAYOUT_REQUEST_LIMIT", None, False, "NATIVE_PLAN_INCOMPATIBLE"),
    ("BITMAP_AFFINE_LAYOUT_WORK_LIMIT", None, None, "ADMISSION_UNVERIFIED"),
    ("GENERIC_DISTRIBUTED_NO_CAPACITY", None, False, "NATIVE_ADMISSION_REFUSED"),
    ("REQUESTED_BATCH_EXCEEDS_ADMISSION", 8, False, "NATIVE_ADMISSION_REFUSED"),
    ("REQUESTED_BATCH_EXCEEDS_ADMISSION", None, None, "ADMISSION_UNVERIFIED"),
    ("UNKNOWN_NATIVE_ABI_MISSING", None, None, "ADMISSION_UNVERIFIED"),
    (None, None, None, "ADMISSION_UNVERIFIED"),
    ("deadline", None, None, "ADMISSION_UNVERIFIED"),
    ("process_timeout", None, None, "ADMISSION_UNVERIFIED"),
])
def test_native_plan_refusal_keeps_compatibility_distinct_from_capacity(
    monkeypatch, tmp_path, code, batch, expected, status,
):
    import subprocess

    from multigpubfs import distributed_launch
    from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])

    def plan(*_args, **_kwargs):
        if code == "deadline":
            raise ProfileBudgetExpired("deadline")
        if code == "process_timeout":
            raise subprocess.TimeoutExpired("graph-plan", 1)
        raise NativeGraphAdmissionError("native plan refused", code)

    monkeypatch.setattr(distributed_launch, "_execution_graph_plan", plan)
    admitted, excluded = distributed_launch.preflight_execution_candidates(
        graph, "native", {"current": lambda: {}}, [], float("inf"), scratch=tmp_path,
        geometry_by_arm={"current": (1, batch)},
    )
    assert admitted == {"current": expected}
    assert excluded["current"]["status"] == status
    if code not in {"deadline", "process_timeout"}:
        assert excluded["current"]["native_code"] == code


@pytest.mark.parametrize("default_status,unknown,live,expected", [
    ("NATIVE_PLAN_INCOMPATIBLE", False, "ranked_dense", ("ranked_dense", True)),
    ("NATIVE_PLAN_INCOMPATIBLE", False, None, ("current", False)),
    ("NATIVE_ADMISSION_REFUSED", False, None, ("hash_cold_history", True)),
    ("NATIVE_ADMISSION_REFUSED", True, None, ("current", False)),
])
def test_admission_fallback_does_not_turn_incompatibility_into_cold_capacity_evidence(
    default_status, unknown, live, expected,
):
    from multigpubfs.memory_admission import (
        COLD_HISTORY_ARM, DENSE_OWNER_ARM, choose_traversal_fallback,
    )
    from multigpubfs.execution_selection import _dense_color_control_capacity_refused

    arms = dict.fromkeys(("current", "ranked_dense", DENSE_OWNER_ARM, COLD_HISTORY_ARM))
    admitted = {"current": False, "ranked_dense": live is not None, DENSE_OWNER_ARM: True,
                COLD_HISTORY_ARM: True}
    if unknown:
        admitted["ranked_dense"] = None
    excluded = {"current": {"status": default_status}}
    assert _dense_color_control_capacity_refused("current", excluded) == (default_status == "NATIVE_ADMISSION_REFUSED")
    candidates = [key for key, accepted in admitted.items() if accepted is True]
    assert choose_traversal_fallback(
        arms, admitted, candidates, {}, default="current", balanced_key="current", certified_dense=False,
        excluded=excluded,
    ) == expected


def test_weighted_adjacent_uses_exact_ordinal_actions_even_without_compiled_mixed():
    from math import factorial

    from multigpubfs.memory_admission import BITMAP_WEIGHTED_ADJACENT_ABI, WEIGHTED_INTERVAL_ENV

    start = list(range(14))
    swaps = [
        start[:i] + [i + 1, i] + start[i + 2:]
        for i in reversed(range(len(start) - 1))
    ]
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "segmented_packet_transport_v1", BITMAP_WEIGHTED_ADJACENT_ABI,
    ), True)
    inventory = lambda: [{"free_bytes": gib << 30} for gib in (11, 40)]
    candidate, geometry = automatic_dense(GraphDefinition.permutation(swaps, start[::-1]),
                                          capabilities, {}, {}, inventory, compact_allowed=True)
    assert geometry == (factorial(14), False)
    options, env = candidate.compile_launch({})
    assert options["transport"] == "compact" and options["shards"] == 1
    assert env[WEIGHTED_INTERVAL_ENV] == "1"
    assert env["MGBFS_DENSE_ADJACENT_RANK"] == "1" and env["MGBFS_DENSE_PRODUCT_RANK"] == "0"

    non_adjacent = start[:]
    non_adjacent[0], non_adjacent[-1] = non_adjacent[-1], non_adjacent[0]
    assert automatic_dense(GraphDefinition.permutation([*swaps[:-1], non_adjacent], start),
                           capabilities, {}, {}, inventory, compact_allowed=True) == (None, None)


def test_weighted_dense_admits_a_certified_ordinal_domain_with_nonlocal_actions(monkeypatch, tmp_path):
    from math import factorial

    from multigpubfs import distributed_launch
    from multigpubfs.memory_admission import (
        BITMAP_WEIGHTED_ORDINAL_ABI, DENSE_WEIGHTED_INTERVAL_ARM, WEIGHTED_INTERVAL_ENV, WEIGHTED_ORDINAL_ENV,
        bitmap_bytes_by_rank,
    )

    start = list(range(14))
    swap = start.copy()
    swap[3], swap[12] = swap[12], swap[3]
    graph = GraphDefinition.permutation([start[1:] + start[:1], swap], start[::-1])
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "segmented_packet_transport_v1", BITMAP_WEIGHTED_ORDINAL_ABI,
    ), True)
    inventory = lambda: [{"free_bytes": gib << 30} for gib in (11, 40)]
    candidate, geometry = automatic_dense(graph, capabilities, {}, {}, inventory, compact_allowed=True)
    assert geometry == (factorial(14), False)
    options, env = candidate.compile_launch({})
    assert options["transport"] == "compact" and options["shards"] == 1
    assert env[WEIGHTED_INTERVAL_ENV] == env[WEIGHTED_ORDINAL_ENV] == "1"
    assert env["MGBFS_DENSE_ADJACENT_RANK"] == env["MGBFS_DENSE_PRODUCT_RANK"] == "0"

    domain = geometry[0]
    plane_floor = 3 * bitmap_bytes_by_rank(domain, 2)[0]
    near_fit = [{"free_bytes": budget} for budget in (plane_floor + 1024, 2 * plane_floor)]
    ordinary, geometry = automatic_dense(graph, capabilities, {}, {}, lambda: near_fit, compact_allowed=True)
    assert ordinary.workers.dense_weighted_interval is None
    baseline = TraversalMemory("segmented24", "atomic", "DEFAULT", {})
    arms = compile_traversal_arms(
        graph, "balanced", baseline, lambda _: baseline, capabilities, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=False, world=2,
        dense=ordinary, dense_geometry=geometry, dense_inventory=near_fit,
    )
    assert arms["ranked_dense"].memory == ordinary
    weighted = arms[DENSE_WEIGHTED_INTERVAL_ARM].memory
    assert weighted.workers.dense_weighted_ordinal == "1"
    prepare = {name: lambda arm=arms[name]: arm.memory.compile_launch({})[1]
               for name in ("ranked_dense", DENSE_WEIGHTED_INTERVAL_ARM)}

    # One fewer row in this domain leaves the same word count. A full word
    # of relief on the smallest GPU makes the weighted recipe worth a pilot.
    for rows_moved, expected in ((1, None), (64, True)):
        def graph_plan(_native, env, _definition, _directory, rows, shards, *, raise_refusal):
            assert rows == near_fit and shards == 1 and raise_refusal
            if env.get(WEIGHTED_INTERVAL_ENV) == "1":
                return {"weighted_dense_owner_ends": [domain // 2 - rows_moved, domain]}
            return {}

        monkeypatch.setattr(distributed_launch, "_execution_graph_plan", graph_plan)
        admitted, excluded = distributed_launch.preflight_execution_candidates(
            graph, "native", prepare, near_fit, float("inf"), scratch=tmp_path,
        )
        assert admitted == {"ranked_dense": True, DENSE_WEIGHTED_INTERVAL_ARM: expected}
        assert (DENSE_WEIGHTED_INTERVAL_ARM in excluded) == (expected is None)

    capabilities[BITMAP_WEIGHTED_ORDINAL_ABI] = False
    assert automatic_dense(graph, capabilities, {}, {}, inventory, compact_allowed=True) == (None, None)


def test_mixed_rank_candidate_checks_native_table_budget():
    start = list(range(6))
    graph = GraphDefinition.permutation([[1, 2, 0, 3, 4, 5], [0, 1, 2, 4, 5, 3]], start)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1",
        "permutation_bitmap_position_orbits_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
    ), True)
    inventory = lambda: [{"free_bytes": 1 << 30}] * 2
    candidate, (domain, _) = automatic_dense(graph, capabilities, {}, {}, inventory)
    direct, direct_domain = dense_product_candidate(
        graph, candidate, domain, capabilities, {}, compact_allowed=True, save_all_states=False,
    )
    assert direct_domain == 36
    assert direct.workers.direct_rank == "1"
    assert direct.launch_options["transport"] == "compact"

    def pull_arms(caps, env=None, *, world=2, archive=False):
        return ranked_dense_arms(
            graph, candidate, domain, caps, env or {},
            compact_allowed=True, save_all_states=archive, world=world,
        )

    pull_capabilities = dict(capabilities, bitmap_dense_mixed_pull_v1=True)
    arms = pull_arms(pull_capabilities, world=3)
    push, pull = arms["ranked_dense_mixed_push"], arms["ranked_dense_mixed_pull"]
    assert push.domain == pull.domain == direct_domain
    options, env = pull.memory.compile_launch({})
    assert options == push.memory.launch_options == {**direct.launch_options, "shards": 1}
    assert env == {"MGBFS_DENSE_PRODUCT_RANK": "1", "MGBFS_DENSE_XOR_PULL": "mixed-auto"}
    for rejected in (pull_arms(capabilities), pull_arms(pull_capabilities, world=8),
                     pull_arms(pull_capabilities, {"MGBFS_DENSE_XOR_PULL": "0"}),
                     pull_arms(pull_capabilities, archive=True)):
        assert "ranked_dense_mixed_pull" not in rejected

    # A rank can own one more row without requiring a longer message. Include
    # an eight-rank orbit with a partial final word and a six-rank word split.
    wide_mixed = dict(pull_capabilities, bitmap_dense_mixed_wide_states_v1=True)
    uneven = dict(wide_mixed, bitmap_dense_mixed_uneven_pull_v1=True)
    for lengths, world, expected_domain, elects_pull in (
        ((3,) * 16, 8, 43_046_721, True), ((5, 7, 11), 6, 385, False),
    ):
        start = []
        moves = []
        identity = list(range(sum(lengths)))
        for length in lengths:
            offset = len(start)
            start.extend([1] + [0] * (length - 1))
            moves.append(identity[:offset] + identity[offset + 1:offset + length] + [offset]
                         + identity[offset + length:])
        graph = GraphDefinition.permutation(moves, start)
        candidate, (domain, _) = automatic_dense(
            graph, uneven, {}, {}, lambda: [{"free_bytes": 1 << 30}] * world,
        )
        assert domain == expected_domain
        assert "ranked_dense_mixed_pull" not in pull_arms(wide_mixed, world=world)
        options = pull_arms(uneven, world=world)
        assert options["ranked_dense_product"].domain == expected_domain
        assert ("ranked_dense_mixed_pull" in options) == elects_pull
        if elects_pull:
            push, pull = options["ranked_dense_mixed_push"], options["ranked_dense_mixed_pull"]
            assert push.domain == pull.domain == domain
            assert push.memory.launch_options == pull.memory.launch_options

    # Only the last factor changes rank parity. A two-rank peer exchange needs
    # one slice while all-gather reserves two, even though the remote peer is the same.
    start = list(range(24))
    moves = []
    left = 0
    for length in (6, 4, 4, 4, 4, 2):
        right = left + length
        moves.append(start[:left] + start[left + 1:right] + start[left:left + 1] + start[right:])
        left = right
    graph = GraphDefinition.permutation(moves, start)
    candidate, (domain, _) = automatic_dense(graph, capabilities, {}, {}, inventory)
    assert domain == 477_757_440
    assert "ranked_dense_mixed_pull" not in pull_arms(pull_capabilities)
    sparse = dict(pull_capabilities, bitmap_dense_mixed_sparse_pull_v1=True)
    assert pull_arms(sparse)["ranked_dense_mixed_pull"].domain == domain
    assert "ranked_dense_mixed_pull" not in pull_arms(sparse, {"MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE": "0"})

    wide = list(range(8))
    graph = GraphDefinition.permutation([wide[1:] + wide[:1]], wide)
    candidate, (domain, _) = automatic_dense(graph, capabilities, {}, {}, inventory)
    assert domain == 40320
    assert dense_product_candidate(
        graph, candidate, domain, capabilities, {}, compact_allowed=True, save_all_states=False,
    ) is None


def test_grouped_dense_prefix_uses_live_budget_and_native_capability():
    start = list(range(12))
    graph = GraphDefinition.permutation([start[1:] + start[:1]], start)
    capabilities = {
        "permutation_bitmap_v1": True,
        "bitmap_dense_frontier_v1": True,
        "bitmap_dense_grouped_prefix_v1": True,
    }
    planes = 3 * ((479_001_600 // 2 + 63) // 64) * 8

    def compile_arms(caps, weakest):
        inventory = [{"free_bytes": 1 << 30}, {"free_bytes": weakest}]
        memory, (domain, _) = automatic_dense(graph, caps, {}, {}, lambda: inventory)
        return ranked_dense_arms(
            graph, memory, domain, caps, {}, compact_allowed=False, save_all_states=False, world=2,
        )

    arms = compile_arms(capabilities, 1 << 30)
    ordinary = arms["ranked_dense"].memory.compile_launch({})
    grouped = arms["ranked_dense_grouped"].memory.compile_launch({})
    assert ordinary == (grouped[0], {"MGBFS_BITMAP_DENSE_PREFIX": "auto"})
    assert grouped[1] == {"MGBFS_BITMAP_DENSE_PREFIX": "grouped"}
    assert "ranked_dense_grouped" not in compile_arms(capabilities, planes)
    # Native auto already tries grouped if there is no room for the flat control.
    assert "ranked_dense_grouped" not in compile_arms(capabilities, planes + (2 << 20))
    assert "ranked_dense_grouped" not in compile_arms(
        dict(capabilities, bitmap_dense_grouped_prefix_v1=False), 1 << 30,
    )
    assert automatic_dense(
        graph, capabilities, {"MGBFS_BITMAP_DENSE_PREFIX": "flat"}, {}, lambda: [],
    ) == (None, None)


def test_mixed_rank_offers_interval_independently_of_a_cut_advantage(monkeypatch):
    from multigpubfs.memory_admission import (
        BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_COLOR_ABI, DENSE_COLOR_ABI, DENSE_COLOR_BITS_ENV,
        DENSE_INTERVAL_COLOR_ARM, DENSE_INTERVAL_COLOR_CONTROL, DENSE_MIXED_INTERVAL_ARM,
        DENSE_MIXED_INTERVAL_CONTROL, MIXED_INTERVAL_ENV,
    )
    from multigpubfs.owner_layout_evidence import mixed_interval_available
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    start = [1, 0] + [1, 0, 0] * 3
    identity = list(range(len(start)))
    high = identity.copy()
    high[0], high[1] = high[1], high[0]
    coupled = identity.copy()
    moves = [high]
    for base in (2, 5, 8):
        for offset in (1, 2):
            move = identity.copy()
            move[base:base + 3] = [base + (phase + offset) % 3 for phase in range(3)]
            moves.append(move)
        coupled[base], coupled[base + 1] = coupled[base + 1], coupled[base]
    graph = GraphDefinition.permutation([*moves, coupled], start)
    coordinates = PermutationCoordinates.compile(graph)
    assert coordinates.domain == 54

    # Independent cut counts use original state transitions, not rank step.
    cyclic = interval = 0
    for rank in range(coordinates.domain):
        state = list(coordinates.decode(rank))
        for label in range(graph.generator_count):
            child = coordinates.encode(graph.successor(state, label))
            cyclic += (rank % 2) != (child % 2)
            interval += (rank // 27) != (child // 27)
    assert (cyclic, interval) == (298, 54)
    assert mixed_interval_available(coordinates, graph, 2)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        BITMAP_MIXED_INTERVAL_ABI,
    ), True)
    memory, geometry = automatic_dense(
        graph, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 2, compact_allowed=True,
    )
    for supported, archive in ((True, False), (False, False), (True, True)):
        arms = ranked_dense_arms(
            graph, memory, geometry[0], {**capabilities, BITMAP_MIXED_INTERVAL_ABI: supported}, {},
            world=2, compact_allowed=True, save_all_states=archive,
        )
        if not supported or archive:
            assert DENSE_MIXED_INTERVAL_ARM not in arms
            continue
        assert DENSE_INTERVAL_COLOR_ARM not in arms
        control = arms[DENSE_MIXED_INTERVAL_CONTROL]
        candidate = arms[DENSE_MIXED_INTERVAL_ARM]
        control_args, control_env = control.memory.compile_launch({})
        interval_args, interval_env = candidate.memory.compile_launch({})
        assert control.domain == candidate.domain == 54
        assert control_args == interval_args
        assert control_args["shards"] == 1 and control_args["bitmap_owner_page"] == 0
        assert "bitmap_owner_layout" not in control_args
        assert interval_env == {**control_env, MIXED_INTERVAL_ENV: "1"}
        capabilities.update({DENSE_COLOR_ABI: True, BITMAP_MIXED_INTERVAL_COLOR_ABI: True})
        variants = ranked_dense_arms(
            graph, memory, geometry[0], capabilities, {}, world=2, compact_allowed=True, save_all_states=False,
        )
        for key, bits in ((DENSE_INTERVAL_COLOR_ARM, "2"), (DENSE_INTERVAL_COLOR_CONTROL, "3")):
            args, env = variants[key].memory.compile_launch({})
            assert args == interval_args and variants[key].domain == 54
            assert env == {**interval_env, DENSE_COLOR_BITS_ENV: bits,
                           "MGBFS_BITMAP_DENSE_PREFIX": "flat", "MGBFS_BITMAP_DENSE_ACTIVE_INDEX": "0"}

        archive_variants = ranked_dense_arms(
            graph, memory, geometry[0], dict(capabilities, bitmap_dense_ranked_colors_archive_v1=True,
                                           bitmap_dense_product_archive_v1=True), {},
            world=2, compact_allowed=True, save_all_states=True,
        )
        assert DENSE_INTERVAL_COLOR_ARM in archive_variants
        assert DENSE_INTERVAL_COLOR_CONTROL not in archive_variants
        assert DENSE_MIXED_INTERVAL_ARM not in archive_variants

        from multigpubfs import launch

        monkeypatch.delenv("WORLD_SIZE", raising=False)
        monkeypatch.setattr(launch, "native_runtime", lambda *_, **__: ("native", {}))
        monkeypatch.setattr(launch, "_require_memory_backend", lambda *_, **__: capabilities)
        packet = "MGBFS_SEGMENT_PACKET_CONTROL_ADDR"
        settings = dict(interval_args, devices=[0, 1], autotune=False, _prepare_execution_env=True,
                        memory_backend=candidate.memory.backend, segment_strategy=candidate.memory.strategy,
                        _native_env={**interval_env, DENSE_COLOR_BITS_ENV: "2", packet: "127.0.0.1:10000"})
        settings.pop("transport")
        lowered = launch.run_graph(graph, None, **settings)
        assert lowered[MIXED_INTERVAL_ENV] == "1"
        assert lowered["MGBFS_SEGMENT_BITMAP_OWNER_PAGE"] == "0"
        grouped = dict(settings, _native_env={**settings["_native_env"], "MGBFS_BITMAP_DENSE_PREFIX": "grouped"})
        with pytest.raises(RuntimeError, match="DENSE_COLOR_GROUPED_PREFIX_ABI_MISSING"):
            launch.run_graph(graph, None, **grouped)
        capabilities["bitmap_dense_grouped_colors_v1"] = True
        assert launch.run_graph(graph, None, **grouped)["MGBFS_BITMAP_DENSE_PREFIX"] == "grouped"
        with pytest.raises(ValueError, match="BITMAP_MIXED_INTERVAL_LAYOUT_CONFLICT"):
            launch.run_graph(graph, None, **dict(settings, bitmap_owner_layout="cyclic"))
        capabilities[BITMAP_MIXED_INTERVAL_ABI] = False
        with pytest.raises(RuntimeError, match="BITMAP_MIXED_INTERVAL_NATIVE_ABI_MISSING"):
            launch.run_graph(graph, None, **settings)
        capabilities[BITMAP_MIXED_INTERVAL_ABI] = True
        capabilities[BITMAP_MIXED_INTERVAL_COLOR_ABI] = False
        with pytest.raises(RuntimeError, match="BITMAP_MIXED_INTERVAL_COLOR_NATIVE_ABI_MISSING"):
            launch.run_graph(graph, None, **settings)

    triangle = GraphDefinition.permutation([[1, 2, 0], [2, 0, 1]], [1, 0, 0])
    assert mixed_interval_available(PermutationCoordinates.compile(triangle), triangle, 2)


@pytest.mark.parametrize(("free", "interval_abi", "grouped_abi", "archive", "expected_layouts"), [
    ((400,) * 5, True, True, False, ("cyclic", "interval")),
    ((360, 400, 400, 400, 400), True, False, False, ("interval",)),
    ((400, 400, 400, 400, 360), True, False, False, ("cyclic",)),
    ((360, 400, 400, 400, 400), False, False, False, ()),
    ((400,) * 5, True, True, True, ()),
    ((358,) * 5, True, True, False, ("cyclic", "interval")),
    ((355, 358, 358, 358, 358), True, True, False, ("interval",)),
    ((358,) * 5, True, False, False, ()),
])
def test_capacity_only_color_portfolio_checks_mixed_interval_physical_owners(free, interval_abi, grouped_abi, archive,
                                                                            expected_layouts):
    from multigpubfs.memory_admission import (
        BITMAP_MIXED_INTERVAL_ABI, BITMAP_MIXED_INTERVAL_COLOR_ABI, DENSE_COLOR_ABI,
        DENSE_COLOR_ARM, DENSE_COLOR_CONTROLS, DENSE_INTERVAL_COLOR_ARM, DENSE_COLOR_BITS_ENV, MIXED_INTERVAL_ENV,
        DENSE_GROUPED_COLOR_ABI,
    )

    identity = list(range(24))
    actions = []
    for base in range(0, len(identity), 3):
        for shift in (1, 2):
            move = identity.copy()
            move[base:base + 3] = [base + (i + shift) % 3 for i in range(3)]
            actions.append(move)
    graph = GraphDefinition.permutation(actions, [1, 0, 0] * 8)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        BITMAP_MIXED_INTERVAL_ABI, DENSE_COLOR_ABI,
    ), True)
    capabilities[BITMAP_MIXED_INTERVAL_COLOR_ABI] = interval_abi
    capabilities[DENSE_GROUPED_COLOR_ABI] = grouped_abi
    inventory = [{"free_bytes": budget} for budget in free]
    diagnostics = {}
    candidate, geometry = automatic_dense(
        graph, capabilities, {}, {}, lambda: inventory, compact_allowed=True,
        save_all_states=archive, diagnostics=diagnostics,
    )
    if not expected_layouts:
        assert candidate is None and geometry is None
        assert diagnostics["reason"] == "DENSE_PLANES_EXCEED_RANK_VRAM"
        return
    assert geometry == (6561, False)
    # Rank 6560 maps to cyclic owner 0 or interval owner 4. Native swaps the
    # root's owner with physical rank 0. The extra row then costs 8 bytes on
    # physical rank 0 (cyclic) or rank 4 (interval).
    grouped = max(free) == 358
    expected_floor = [350 if grouped else 360] * 5
    expected_floor[0 if "cyclic" in expected_layouts else 4] += 8
    assert diagnostics["minimum_storage_bytes_by_rank"] == expected_floor
    assert diagnostics["native_admission_required"] is True
    baseline = TraversalMemory("segmented24", "batch", "DEFAULT", {})
    excluded = {}
    configs = compile_traversal_arms(
        graph, "maxmemory", baseline, lambda _: baseline, capabilities, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=False, world=5,
        dense=candidate, dense_geometry=geometry, dense_inventory=inventory, excluded=excluded,
    )
    color_keys = {"cyclic": DENSE_COLOR_ARM, "interval": DENSE_INTERVAL_COLOR_ARM}
    expected = [color_keys[layout] for layout in expected_layouts]
    assert [key for key in configs if key in color_keys.values()] == expected
    assert excluded == {DENSE_COLOR_CONTROLS[key]: {
        "status": "CAPACITY_SCREEN_REFUSED", "reason": "THREE_PLANE_STORAGE_EXCEEDS_RANK_VRAM",
    } for key in expected}
    for key in expected:
        options, env = configs[key].memory.compile_launch({})
        assert options["shards"] == 1 and options["transport"] == "compact"
        assert env[DENSE_COLOR_BITS_ENV] == "2"
        assert env["MGBFS_BITMAP_DENSE_PREFIX"] == ("grouped" if grouped else "flat")
        assert (env.get(MIXED_INTERVAL_ENV) == "1") == (key == DENSE_INTERVAL_COLOR_ARM)
        assert (options.get("bitmap_owner_layout") == "cyclic") == (key == DENSE_COLOR_ARM)


def test_shared_portfolio_preserves_tradeoffs_even_when_node_and_rank_cuts_disagree():
    from multigpubfs.memory_admission import (
        BITMAP_MIXED_INTERVAL_ABI, DENSE_MIXED_INTERVAL_ARM, DENSE_MIXED_INTERVAL_CONTROL, MIXED_INTERVAL_ENV,
    )

    moves = [
        [1, 0, 3, 2, 4, 5, 6, 7],
        [1, 2, 3, 0, 4, 5, 6, 7],
        [0, 1, 2, 3, 6, 7, 4, 5],
        [0, 1, 2, 3, 5, 6, 7, 4],
    ]
    states = [[int(i in (left, right)) for i in range(8)] for left in range(4) for right in range(4, 8)]
    nodes = (0, 0, 1, 1)
    capabilities = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1", "segmented_packet_transport_v1",
        BITMAP_MIXED_INTERVAL_ABI,
    ), True)
    baseline = TraversalMemory("segmented24", "warp", "DEFAULT", {})

    def compile_arms(graph, rank_nodes):
        memory, geometry = automatic_dense(
            graph, capabilities, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 4, compact_allowed=True,
        )
        return compile_traversal_arms(
            graph, "balanced", baseline, lambda _: baseline, capabilities, {},
            balanced_key="current", automatic=True, compact_allowed=True, save_all_states=False, world=4,
            dense=memory, dense_geometry=geometry, rank_nodes=rank_nodes,
        )

    def cuts(graph, coordinate):
        # Each layout's logical rank is the reverse singleton position in
        # its four-coordinate component. Count the actual labeled moves.
        def owner(state):
            return 3 - state[coordinate:coordinate + 4].index(1)

        root = owner(graph.start)
        physical_ranks = list(range(4))
        physical_ranks[root], physical_ranks[0] = physical_ranks[0], physical_ranks[root]
        cross_rank = cross_node = 0
        for state in states:
            source = physical_ranks[owner(state)]
            for label in range(graph.generator_count):
                destination = physical_ranks[owner(graph.successor(state, label))]
                cross_rank += source != destination
                cross_node += nodes[source] != nodes[destination]
        return cross_rank, cross_node

    graph = GraphDefinition.permutation(moves, states[-1])
    assert cuts(graph, 4) == (32, 24)
    assert cuts(graph, 0) == (32, 8)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(graph, None)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(graph, (0, 0, 0, 0))
    arms = compile_arms(graph, nodes)
    control = arms[DENSE_MIXED_INTERVAL_CONTROL]
    interval = arms[DENSE_MIXED_INTERVAL_ARM]
    control_args, control_env = control.memory.compile_launch({})
    interval_args, interval_env = interval.memory.compile_launch({})
    assert control.rank_domain == interval.rank_domain == 16
    assert control_args == interval_args
    assert interval_env == {**control_env, MIXED_INTERVAL_ENV: "1"}

    different_start = GraphDefinition.permutation(moves, states[3])
    assert cuts(different_start, 4) == (32, 24)
    assert cuts(different_start, 0) == (32, 32)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(different_start, nodes)

    local_swap = [1, 0, 2, 3, 4, 5, 6, 7]
    tradeoff = GraphDefinition.permutation([*moves, local_swap], states[-1])
    assert cuts(tradeoff, 4) == (32, 24)
    assert cuts(tradeoff, 0) == (40, 8)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(tradeoff, None)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(tradeoff, nodes)

    trailing_swaps = [0, 1, 2, 3, 5, 4, 7, 6]
    rank_gain = GraphDefinition.permutation([moves[1], moves[3], trailing_swaps], states[3])
    assert cuts(rank_gain, 4) == (32, 8)
    assert cuts(rank_gain, 0) == (16, 16)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(rank_gain, None)
    assert DENSE_MIXED_INTERVAL_ARM in compile_arms(rank_gain, nodes)


def test_mixed_rank_admission_needs_no_sampling_above_i64_max(monkeypatch):
    from multigpubfs.owner_layout_evidence import mixed_interval_available
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    width = 56
    start = list(range(width))
    start[1] = start[0]
    moves = []
    for base in range(0, width, 4):
        for left in range(base, base + 3):
            move = list(range(width))
            move[left], move[left + 1] = move[left + 1], move[left]
            moves.append(move)

    graph = GraphDefinition.permutation(moves, start)
    coordinates = PermutationCoordinates.compile(graph)
    assert 1 << 63 < coordinates.domain == 12 * 24**13 < 1 << 64
    step = PermutationCoordinates.step
    calls = []

    def record(self, rank, generator):
        calls.append((rank, generator))
        return step(self, rank, generator)

    monkeypatch.setattr(PermutationCoordinates, "step", record)
    assert mixed_interval_available(coordinates, graph, 2)
    assert not calls


def test_wide_binary_matrix_dense_requires_its_live_abi():
    from multigpubfs.memory_admission import (
        BITMAP_BINARY_MATRIX_WIDE_ABI, LOCAL_DIRECT_ARCHIVE_ABI, automatic_dense, dense_archive_layout,
    )
    from multigpubfs.permutation_coordinates import XorOrbit, binary_matrix_rank_domain, binary_matrix_rank_moves

    width, anchor = 65, 32
    start = [int(i in (anchor, 64)) for i in range(width)]

    def translation(positions):
        matrix = [int(row == col) for row in range(width) for col in range(width)]
        for i in positions:
            matrix[i * width + anchor] = -1
        return matrix, 2

    generators = [translation(positions) for positions in ((0, 64), (63, 64), (0, 63), (0, 64), ())]
    graph = GraphDefinition.matrix(width, 1, generators, start)
    assert binary_matrix_rank_domain(graph) == 4
    assert binary_matrix_rank_moves(graph, 4) == (1, 3, 2, 1, 0)
    orbit = XorOrbit.compile_binary_matrix(graph)
    assert [set(orbit.iter_layer_states(depth)) for depth in range(2)] == [
        set(map(tuple, layer)) for layer in graph.exact_layers(4)
    ]

    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_binary_matrix_v1", "bitmap_dense_local_direct_rank_v1",
        "segmented_packet_transport_v1", "bitmap_dense_product_archive_v1", LOCAL_DIRECT_ARCHIVE_ABI,
    ), True)
    for world in (1, 2):
        def candidate(features):
            export = dense_archive_layout(width, [4 // world])[0]["scratch_bytes"]
            return automatic_dense(graph, features, {}, {}, lambda: [{"free_bytes": 24 + export}] * world,
                                   compact_allowed=world > 1, save_all_states=True)

        assert candidate(caps) == (None, None)
        memory, geometry = candidate({**caps, BITMAP_BINARY_MATRIX_WIDE_ABI: True})
        assert geometry == (4, False) and memory.workers.direct_rank == "1"


def test_binary_matrix_dense_uses_the_affine_domain_in_both_launchers():
    from multigpubfs.memory_admission import (
        DENSE_COLOR_ABI, DENSE_COLOR_ARM, DENSE_COLOR_BITS_ENV, DENSE_COLOR_CONTROL, DENSE_GENERATION_ARM,
        DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL, DENSE_LOCAL_COLOR_ABI, LOCAL_DIRECT_ARCHIVE_ABI,
        LOCAL_XOR_PULL_ARM, automatic_dense, dense_archive_layout, ranked_dense_arms,
    )
    from multigpubfs.permutation_coordinates import binary_matrix_rank_domain

    def translation(mask):
        matrix = [int(row == col) for row in range(4) for col in range(4)]
        for row in range(3):
            matrix[row * 4 + 3] = -((mask >> row) & 1)
        return matrix

    matrices = [translation(mask) for mask in (3, 6, 5, 3, 0)]
    graph = GraphDefinition.matrix(4, 1, [(matrix, 2) for matrix in matrices], [1, 0, 0, 1])
    caps = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "bitmap_dense_binary_matrix_v1", "bitmap_dense_local_direct_rank_v1",
        "segmented_packet_transport_v1", "bitmap_dense_product_archive_v1",
    ), True)
    pull_caps = {**caps, "bitmap_dense_xor_pull_v1": True, "bitmap_dense_local_direct_xor_pull_v1": True}
    assert binary_matrix_rank_domain(graph) == 4
    for world in (1, 2, 3, 4, 8):
        diagnostics = {}
        key = "ranked_dense_local_rank" if world == 1 else "ranked_dense_product"
        inventory = [{"free_bytes": 24}] * world
        candidate, geometry = automatic_dense(
            graph, caps, {}, {}, lambda: inventory, compact_allowed=world > 1, diagnostics=diagnostics,
        )
        assert geometry == (4, False)
        assert diagnostics["plane_bytes_by_rank"] == [24] * world
        assert candidate.workers.direct_rank == "1"
        assert candidate.workers.local_direct_rank == ("1" if world == 1 else None)
        arms = ranked_dense_arms(graph, candidate, 4, caps, {}, world=world,
                                 compact_allowed=world > 1, save_all_states=False)
        assert set(arms) == {key}
        assert arms[key].domain == 4
        assert automatic_dense(graph, caps, {}, {}, lambda: [{"free_bytes": 23}] * world,
                               compact_allowed=world > 1) == (None, None)

        def pull_arms(env=None, *, archive=False):
            return ranked_dense_arms(
                graph, candidate, 4, pull_caps, env or {}, world=world,
                compact_allowed=world > 1, save_all_states=archive,
            )

        if world in (1, 2, 4):
            pull_name = LOCAL_XOR_PULL_ARM if world == 1 else "ranked_dense_xor_pull"
            push_name = key if world == 1 else "ranked_dense_xor_push"
            candidates = pull_arms()
            assert set(candidates) == {key, push_name, pull_name}
            assert candidates[push_name].domain == candidates[pull_name].domain == 4
            push_args, push_env = candidates[push_name].memory.compile_launch({})
            assert push_args["shards"] == 1 and push_args["bitmap_pack4"] is False
            assert candidates[pull_name].memory.compile_launch({}) == (
                push_args, {**push_env, "MGBFS_DENSE_XOR_PULL": "auto"},
            )
        else:
            assert set(pull_arms()) == {key}  # Uneven or empty owner slices.
        assert set(pull_arms({"MGBFS_DENSE_XOR_PULL": "0"})) == {key}
        assert set(pull_arms(archive=True)) == {key}

        def prefilter_arms(env=None, *, archive=False, compact=world > 1):
            return ranked_dense_arms(
                graph, candidate, 4, {**caps, "bitmap_dense_rank_prefilter_auto_v1": True},
                env or {}, world=world, compact_allowed=compact, save_all_states=archive,
            )

        prefilter = prefilter_arms()
        if world > 1:
            arm = prefilter["ranked_dense_product_prefilter"]
            assert set(prefilter) == {key, "ranked_dense_product_prefilter"}
            assert arm.domain == arms[key].domain
            control_args, control_env = arms[key].memory.compile_launch({})
            assert arm.memory.compile_launch({}) == (
                control_args, {**control_env, "MGBFS_SEGMENT_DENSE_RANK_PREFILTER": "auto"},
            )
        else:
            assert set(prefilter) == {key}
        assert set(prefilter_arms({"MGBFS_SEGMENT_DENSE_RANK_PREFILTER": "0"})) == {key}
        assert set(prefilter_arms({"MGBFS_DENSE_XOR_PULL": "auto"})) == {key}
        assert set(prefilter_arms(archive=True)) == {key}
        assert set(prefilter_arms(compact=False)) == {key}

        def generation_arms(env=None, *, archive=False):
            return ranked_dense_arms(
                graph, candidate, 4, {**caps, "bitmap_dense_generation_transfer_v1": True},
                env or {}, world=world, compact_allowed=world > 1, save_all_states=archive,
            )

        generation = generation_arms()
        if world > 1:
            assert set(generation) == {key, DENSE_GENERATION_ARM}
            assert generation[DENSE_GENERATION_ARM].domain == generation[key].domain == 4
            control_args, control_env = generation[key].memory.compile_launch({})
            assert generation[DENSE_GENERATION_ARM].memory.compile_launch({}) == (
                control_args, {**control_env, "MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "auto"},
            )
        else:
            assert set(generation) == {key}
        assert set(generation_arms({"MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS": "0"})) == {key}
        assert set(generation_arms(archive=True)) == {key}

        owner_caps = {**caps, "bitmap_dense_owner_adaptation_v1": True,
                      "bitmap_dense_direct_owner_adaptation_v1": True}

        def owner_arms(env=None, *, archive=False):
            return ranked_dense_arms(graph, candidate, 4, owner_caps, env or {}, world=world,
                                     compact_allowed=world > 1, save_all_states=archive)

        owners = owner_arms()
        if 2 <= world <= 4:
            adaptive, control = owners[DENSE_DIRECT_OWNER_ARM], owners[DENSE_DIRECT_OWNER_CONTROL]
            assert set(owners) == {key, DENSE_DIRECT_OWNER_ARM, DENSE_DIRECT_OWNER_CONTROL}
            assert adaptive.domain == control.domain == owners[key].domain == 4
            options, env = control.memory.compile_launch({})
            assert options == {**candidate.launch_options, "shards": 1}
            assert env["MGBFS_SEGMENT_DENSE_OWNER_ADAPT"] == "0"
            assert adaptive.memory.compile_launch({}) == (options, {**env, "MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "1"})
        else:
            assert set(owners) == {key}
        assert set(owner_arms({"MGBFS_SEGMENT_DENSE_OWNER_ADAPT": "0"})) == {key}
        assert set(owner_arms(archive=True)) == {key}

    # The last generator fixes the seed but rotates a reachable direction.
    matrices[-1][5], matrices[-1][6] = 0, 1
    matrices[-1][9], matrices[-1][10] = 1, 0
    rotating = GraphDefinition.matrix(4, 1, [(matrix, 2) for matrix in matrices], [1, 0, 0, 1])
    assert binary_matrix_rank_domain(rotating) is None
    assert automatic_dense(rotating, caps, {}, {}, lambda: [{"free_bytes": 24}]) == (None, None)
    assert automatic_dense(graph, dict(caps, bitmap_dense_binary_matrix_v1=False), {}, {},
                           lambda: [{"free_bytes": 24}]) == (None, None)

    # Cyclic ownership of 8192 ranks gives the first 64 owners one extra word
    # on a 127-rank inventory. The remaining owners need only 24 bytes each.
    def signed_flips(axes):
        width = axes + 1
        identity = [int(row == col) for row in range(width) for col in range(width)]
        generators = []
        for row in range(axes):
            move = identity.copy()
            move[row * width + axes] = -1
            generators.append((move, 2))
        return GraphDefinition.matrix(width, 1, generators, [0] * axes + [1])

    distributed = signed_flips(13)
    inventory = [{"free_bytes": 48}] * 64 + [{"free_bytes": 24}] * 63
    assert automatic_dense(distributed, caps, {}, {}, lambda: inventory,
                           compact_allowed=True)[1] == (8192, False)
    inventory[0], inventory[-1] = inventory[-1], inventory[0]
    assert automatic_dense(distributed, caps, {}, {}, lambda: inventory,
                           compact_allowed=True) == (None, None)

    # The four owners can fit their own planes, but the conservative
    # exchange bound includes all four slices and exceeds 32 MiB.
    large = signed_flips(29)
    candidate, (large_domain, _) = automatic_dense(
        large, pull_caps, {}, {}, lambda: [{"free_bytes": 1 << 30}] * 4, compact_allowed=True,
    )
    assert large_domain == 1 << 29
    assert set(ranked_dense_arms(
        large, candidate, large_domain, pull_caps, {}, world=4, compact_allowed=True, save_all_states=False,
    )) == {"ranked_dense_product"}

    colors_caps = {**caps, DENSE_COLOR_ABI: True, DENSE_LOCAL_COLOR_ABI: True, LOCAL_DIRECT_ARCHIVE_ABI: True}
    for world, key, floor in ((1, "ranked_dense_local_rank", 2184), (2, "ranked_dense_product", 1096)):
        diagnostics = {}

        def arms_at(budget, *, archive=False, capabilities=colors_caps):
            options = dict(compact_allowed=world > 1, save_all_states=archive)
            if archive:
                budget += dense_archive_layout(distributed.state_elements, [8192 // world])[0]["scratch_bytes"]
            candidate, geometry = automatic_dense(
                distributed, capabilities, {}, {}, lambda: [{"free_bytes": budget}] * world,
                diagnostics=diagnostics, **options,
            )
            return {} if candidate is None else ranked_dense_arms(
                distributed, candidate, geometry[0], capabilities, {}, world=world, **options,
            )

        assert arms_at(floor - 1) == {}
        tight = arms_at(floor)
        assert set(tight) == {DENSE_COLOR_ARM}
        assert tight[DENSE_COLOR_ARM].domain == 8192
        assert diagnostics["native_admission_required"] is True
        assert diagnostics["minimum_storage_bytes_by_rank"] == [floor] * world
        fit = arms_at(3072 // world)
        assert set(fit) == {key, DENSE_COLOR_CONTROL, DENSE_COLOR_ARM}
        control_args, control_env = fit[DENSE_COLOR_CONTROL].memory.compile_launch({})
        assert control_args["shards"] == 1 and control_env[DENSE_COLOR_BITS_ENV] == "3"
        assert tight[DENSE_COLOR_ARM].memory.compile_launch({}) == (
            control_args, {**control_env, DENSE_COLOR_BITS_ENV: "2"},
        )
        assert arms_at(floor, archive=True) == {}
        assert set(arms_at(3072 // world, archive=True)) == {key}
        assert arms_at(floor, capabilities=caps) == {}


def test_affine_binary_generation_compiler_preserves_labels_and_native_mode_bounds():
    from multigpubfs.memory_admission import affine_binary_program

    def proof(maps, deltas):
        width = len(maps[0])
        return dict(prime=2, basis=[[int(i == j) for j in range(width)] for i in range(width)],
                    move_linear=maps, move_deltas=deltas)

    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    # Zero and duplicate original actions remain separate program entries.
    xor = proof([identity] * 4, [[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]])
    observed = affine_binary_program(xor)
    assert (observed["mode"], observed["program_words"], observed["mixed_rank_action"]) == ("xor-masks-v1", 4, False)
    assert observed["original_generators"] == 4 and observed["changed_rows"] == [0] * 4
    assert observed["labels"] == "original-order-including-zero-and-duplicates"
    sparse = proof([[[1, 1, 0], [0, 1, 0], [0, 0, 1]]], [[0, 1, 0]])
    assert affine_binary_program(sparse)["mode"] == "binary-delta-rows-v1"
    assert affine_binary_program(sparse)["program_words"] == 9
    # A dense binary action can still execute the smaller historical program.
    tagged = proof([[[0]]], [[1]])
    assert affine_binary_program(tagged)["mode"] == "tagged-affine-v1"
    assert affine_binary_program(tagged)["program_words"] == 6
    assert affine_binary_program(tagged, limit=5) is None
    limit = proof([[[1]]] * 8192, [[1]] * 8192)
    assert affine_binary_program(limit)["program_words"] == 8192
    limit["move_linear"].append([[1]])
    limit["move_deltas"].append([0])
    assert affine_binary_program(limit) is None
    for malformed in (dict(xor, prime=True), dict(xor, move_linear=[None]),
                      dict(xor, move_linear=[[None]]), dict(xor, move_deltas=[None])):
        assert affine_binary_program(malformed) is None


def test_affine_binary_catalog_keeps_independent_program_and_two_bit_fit(monkeypatch):
    from multigpubfs import memory_admission as policy

    moves = []
    for axis in range(10):
        matrix = [int(i == j) for i in range(11) for j in range(11)]
        matrix[11 * axis + 10] = 1
        moves.append((matrix, 2))
    graph = GraphDefinition.matrix(11, 1, moves, [0] * 10 + [1])
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        policy.LOCAL_DIRECT_RANK_ABI, policy.DENSE_LOCAL_COLOR_ABI, policy.DENSE_COLOR_ABI,
    ), True)
    # Native binary masks have an independent program budget. A full tagged
    # table refusal cannot discard the already certified physical rank codec.
    monkeypatch.setattr(policy, "_affine_transition_words", lambda *_: None)
    diagnostics = {}

    def catalog(world=2, *, env=None, free=1 << 20, capabilities=features):
        diagnostics.clear()
        arm = policy.automatic_affine_coordinates(
            graph, "maxmemory", capabilities, env or {}, {}, lambda: [dict(free_bytes=free)] * world,
            adapter="matrix", compact_allowed=world > 1, diagnostics=diagnostics,
        )
        return {} if arm is None else {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}

    for world in (1, 2):
        plans = catalog(world)
        binaries = [plan for plan in plans.values() if plan.recipe.operator is not None]
        assert binaries and all(plan.memory.workers.direct_rank == "1" for plan in binaries)
        assert all(plan.memory.compile_launch({})[1][policy.DENSE_AFFINE_BINARY_ENV] == "1" for plan in binaries)
        assert any(plan.recipe.frontier_bits == 2 for plan in binaries)
        assert all(plan.recipe.expansion == "push" for plan in binaries)  # No actual Pull ABI.
        if world == 1:
            assert all(plan.recipe.operator is not None for plan in plans.values())
            assert catalog(world, env={policy.DENSE_AFFINE_BINARY_ENV: "0"}) == {}
        else:
            assert plans[codec.candidate].recipe.generation == "materialized"
            plain = catalog(world, env={policy.DENSE_AFFINE_BINARY_ENV: "0"})
            assert set(plain) == {codec.candidate, codec.candidate + "_normal_geometry"}
            assert all(plan.recipe.generation == "materialized" for plan in plain.values())
            plain = catalog(world, env={"MGBFS_DENSE_PRODUCT_RANK": "0"})
            assert set(plain) == {codec.candidate, codec.candidate + "_normal_geometry"}
            assert all(plan.recipe.generation == "materialized" for plan in plain.values())
        forced = catalog(world, env={"MGBFS_DENSE_PRODUCT_RANK": "1"})
        assert forced and all(plan.recipe.operator is not None for plan in forced.values())
        # Per-plan program bytes are charged before choosing the color index.
        # Only the two-bit program fits; the refused three-plane control does
        # not suppress the executable alternative before live admission.
        budget = 360 if world == 1 else 224
        tight = catalog(world, env={"MGBFS_DENSE_PRODUCT_RANK": "1"}, free=budget)
        key = f"{codec.candidate}_binary_colors"
        assert set(tight) == {key, key + "_normal_geometry"}
        assert {plan.preset for plan in tight.values()} == {"maxmemory", "balanced"}
        assert all(plan.recipe.operator_certificate["program_bytes"] == 80 for plan in tight.values())
        refused = diagnostics["plans_excluded"][f"{codec.candidate}_binary"]
        assert refused["minimum_storage_bytes_by_rank"] == [464 if world == 1 else 272] * world
        assert diagnostics["native_admission_required"] is True
        assert catalog(world, env={"MGBFS_DENSE_PRODUCT_RANK": "1"}, free=budget - 1) == {}
        assert catalog(world, env={policy.DENSE_AFFINE_BINARY_ENV: "1"}) == {}
        assert diagnostics["reason"] == "EXPLICIT_CONFIGURATION"
    with_pull = dict(features, bitmap_dense_xor_pull_v1=True)
    plans = catalog(capabilities=with_pull)
    assert f"{codec.candidate}_binary_pull" in plans
    assert f"{codec.candidate}_binary_pull" not in catalog(
        env={"MGBFS_DENSE_XOR_PULL": "0"}, capabilities=with_pull)


def test_affine_grouped_pull_catalog_charges_exact_program_and_rejects_scalar_fallback():
    from multigpubfs import memory_admission as policy

    moves = []
    for axis in range(12):
        matrix = [int(i == j) for i in range(13) for j in range(13)]
        matrix[13 * axis + 12] = 1
        moves.append((matrix, 2))
    graph = GraphDefinition.matrix(13, 1, moves, [0] * 12 + [1])
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        policy.BITMAP_AFFINE_ABI, policy.BITMAP_AFFINE_BINARY_ABI, policy.BITMAP_MIXED_WIDE_ABI,
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        "bitmap_dense_xor_pull_v1", "bitmap_dense_xor_grouped_pull_v1",
    ), True)
    codec = next(codec for codec in policy.AFFINE_COORDINATES if codec.worker_value == "matrix")
    key, scalar = f"{codec.candidate}_binary_pull_grouped", f"{codec.candidate}_binary_pull"
    diagnostics = {}

    def catalog(*, world=2, free=1 << 20, capabilities=features):
        diagnostics.clear()
        arm = policy.automatic_affine_coordinates(
            graph, "balanced", capabilities, {}, {}, lambda: [dict(free_bytes=free)] * world,
            adapter="matrix", compact_allowed=True, diagnostics=diagnostics,
        )
        return {} if arm is None else {plan.recipe.candidate: plan for plan in (arm, *arm.alternatives)}

    plans = catalog()
    plan = plans[key]
    assert plan.recipe.pull_grouping == (2, 12, 264)
    assert plan.recipe.execution_control == scalar
    assert policy.affine_binary_pull_groups(plan.recipe.certificate, 2) == (2, 12, 264)
    _, env = plan.memory.compile_launch({})
    assert env["MGBFS_DENSE_XOR_PULL"] == "auto" and env["MGBFS_DENSE_XOR_PULL_GROUPED"] == "1"
    assert plans[scalar].memory.compile_launch({})[1]["MGBFS_DENSE_XOR_PULL_GROUPED"] == "0"
    assert plans[key].recipe.evidence()["xor_pull_grouped"] is True
    import json
    from dataclasses import replace
    from multigpubfs.traversal_catalog import TraversalCatalog

    request = policy.TraversalRequest.build(graph, "balanced", "auto", policy.TraversalOutput.LAYER_COUNTS,
                                           features, {}, {}, world=2, compact_allowed=True)
    snapshot = TraversalCatalog.freeze(request, None, None, plans, {}, portfolio=True, resources={}, context={})
    restored = TraversalCatalog.receive(snapshot.wire(), request, context={}).plans({})[3]
    assert list(restored) == list(plans) and restored == plans
    assert restored[key].recipe.operator is policy.AFFINE_BINARY_GENERATION
    assert restored[key].recipe.evidence() == plans[key].recipe.evidence()
    body = json.loads(snapshot.payload_json)
    recipes = dict(body["arms"])
    certificate_reference = recipes[key]["recipe"]["certificate"]
    assert recipes[scalar]["recipe"]["certificate"] == certificate_reference
    assert body["objects"][certificate_reference] == plan.recipe.certificate
    # Stable registry IDs remain extensible; an incompatible peer must refuse
    # before admission instead of reinterpreting a known ID's changed contract.
    other = replace(policy.AFFINE_BINARY_GENERATION, receipt_field="unsupported-generation-receipt")
    original_codecs = policy.DENSE_COORDINATE_CODECS
    monkeypatch = pytest.MonkeyPatch()
    with monkeypatch.context() as patch:
        patch.setattr(policy, "DENSE_COORDINATE_CODECS", tuple(
            replace(codec, generation_operators=tuple(other if op.key == other.key else op
                                                      for op in codec.generation_operators))
            for codec in original_codecs
        ))
        with pytest.raises(ValueError, match="TRAVERSAL_CATALOG_GENERATION_ABI"):
            snapshot.plans({})
    assert key not in catalog(free=1127)  # 768B planes + 96B masks + 264B append.
    assert diagnostics["plans_excluded"][key]["minimum_storage_bytes_by_rank"] == [1128, 1128]
    assert key in catalog(free=1128)
    assert key not in catalog(world=4)  # 1024 rows per owner would execute scalar CUDA.
    assert key not in catalog(capabilities=dict(features, bitmap_dense_xor_grouped_pull_v1=False))
    assert policy.affine_binary_pull_groups(plan.recipe.certificate, 3) is None
    separate = dict(plan.recipe.certificate, move_linear=plan.recipe.certificate["move_linear"][:2],
                    move_deltas=[[0] * 12, [0] * 11 + [1]])
    # Distinct 2048-row source tiles have no shared source group.
    assert policy.affine_binary_pull_groups(separate, 1) is None


def test_traversal_catalog_hydrates_only_agreed_local_history_resources():
    from dataclasses import asdict, replace
    from multigpubfs.host_memory import ColdHistoryBudget
    from multigpubfs.memory_admission import TraversalArm, TraversalOutput, TraversalRequest, WorkerPlan
    from multigpubfs.traversal_catalog import TraversalCatalog

    graph = GraphDefinition.permutation([[1, 0]], [0, 1])
    request = TraversalRequest.build(graph, "maxmemory", "auto", TraversalOutput.STATE_ARCHIVE,
                                     {}, {}, {}, world=2, compact_allowed=True)
    budgets = [ColdHistoryBudget(f"/rank-{rank}/history", 2 << 20, (rank + 1) << 28, (rank + 1) << 26)
               for rank in range(2)]
    context = dict(cold_history_budgets=[asdict(budget) for budget in budgets])
    baseline = TraversalMemory("segmented24", "batch", "BASELINE", {})
    cold = replace(baseline, workers=WorkerPlan(cold_history=budgets[0], reduce_generators="1"))
    arms = {"history": TraversalArm(cold, "maxmemory")}
    catalog = TraversalCatalog.freeze(request, None, None, arms, {}, baseline=baseline,
                                      portfolio=True, resources={"cold": budgets[0]}, context=context)
    peer = TraversalCatalog.receive(catalog.wire(), request, context=context)
    restored = peer.plans({"cold": budgets[1]})[3]
    assert restored["history"].memory.workers == replace(cold.workers, cold_history=budgets[1])
    assert restored["history"].memory.compile_launch({})[1]["MGBFS_SEGMENT_HISTORY_DIRECTORY"] == budgets[1].directory
    assert budgets[0].directory not in catalog.payload_json  # Only the slot, never the coordinator's path.
    assert TraversalCatalog.freeze(request, None, None, restored, {}, baseline=baseline, portfolio=True,
                                   resources={"cold": budgets[1]}, context=context).digest == catalog.digest
    with pytest.raises(ValueError, match="TRAVERSAL_CATALOG_LOCAL_RESOURCE_UNAVAILABLE"):
        peer.plans({})
