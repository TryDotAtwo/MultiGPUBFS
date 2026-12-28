from itertools import combinations
from random import Random

import pytest

from multigpubfs import GraphDefinition


def test_independent_xor_blocks_with_different_move_weights():
    graph = swap_graph(4, (1, 2, 3, 4, 8))
    orbit = graph.xor_orbit()
    layers = graph.exact_layers(16)
    assert orbit.has_analytic_distance
    assert orbit.layer_sizes() == (1, 5, 7, 3)
    for depth, layer in enumerate(layers):
        assert set(orbit.iter_layer_states(depth)) == set(map(tuple, layer))
        for state in layer:
            destination = orbit.encode(state)
            word = orbit.shortest_word(destination)
            assert len(word) == depth
            rank = 0
            for generator in word:
                rank = orbit.step(rank, generator)
            assert rank == destination

def swap_graph(width, masks, start=0):
    moves = [[i ^ ((mask >> (i // 2)) & 1) for i in range(2 * width)] for mask in masks]
    initial = [(i % 2) ^ ((start >> (i // 2)) & 1) for i in range(2 * width)]
    return GraphDefinition.permutation(moves, initial)


@pytest.mark.parametrize("supported", [True, False])
def test_xor_analysis_is_reused_for_the_same_definition(monkeypatch, supported):
    from multigpubfs.permutation_coordinates import XorOrbit

    graph = (swap_graph(3, (1, 2, 5)) if supported
             else GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2]))
    updated = graph.to_dict()
    updated["start"].reverse()
    moved_start = GraphDefinition.from_dict(updated)
    compile_orbit = XorOrbit.compile
    calls = []

    def compile_once(definition):
        calls.append(definition)
        return compile_orbit(definition)

    monkeypatch.setattr(XorOrbit, "compile", compile_once)
    first = graph.xor_orbit()
    second = moved_start.xor_orbit()
    assert (first is not None) == (second is not None) == supported
    assert graph.xor_orbit() is first
    assert moved_start.xor_orbit() is second
    assert calls == [graph, moved_start]
    if supported:
        assert first.decode(0) == tuple(graph.start)
        assert second.decode(0) == tuple(moved_start.start)


def test_affine_orbit_matches_explicit_bfs():
    rng = Random(11)
    for n in range(1, 7):
        families = [[0], [1 << i for i in range(n)]]
        families.extend(rng.sample(range(1 << n), rng.randrange(1, 1 << n)) for _ in range(15))
        for masks in families:
            graph = swap_graph(n, masks, rng.randrange(1 << n))
            distances = {tuple(row): depth for depth, layer in enumerate(graph.exact_layers(1 << n))
                         for row in layer}
            orbit = graph.xor_orbit()
            assert orbit.domain == len(distances)
            assert graph.exact_layer_sizes(1 << n) == tuple(sum(d == i for d in distances.values())
                                                              for i in range(max(distances.values()) + 1))
            for rank in range(orbit.domain):
                state = orbit.decode(rank)
                assert state in distances and orbit.encode(state) == rank
                for generator in range(len(masks)):
                    assert orbit.decode(orbit.step(rank, generator)) == tuple(graph.successor(list(state), generator))
            if orbit.maximum_weight is not None:
                assert dict((state, distance) for distance, state in orbit.iter_ranked_states()) == distances


def test_even_orbit_uses_half_the_rank_domain():
    graph = swap_graph(12, [a ^ b for a, b in combinations((1 << i for i in range(12)), 2)])
    orbit = graph.xor_orbit()
    assert orbit.coordinates.domain == 4096
    assert orbit.domain == 2048
    with pytest.raises(ValueError, match="STATE_OUTSIDE_XOR_ORBIT"):
        orbit.encode([1, 0] + [0, 1] * 11)


def test_xor_multipartite_blocks_at_64_state_coordinates():
    masks = []
    for first in range(0, 30, 6):
        axes = [1 << i for i in range(first, first + 7)]
        # A path-first basis does not turn the original clique moves into
        # a complete family of weight-one and weight-two rank moves.
        path = list(zip(axes, axes[1:]))
        chords = sorted(set(combinations(axes, 2)) - set(path))
        masks.extend(a ^ b for a, b in (*path, *chords))
    masks.append((1 << 30) ^ (1 << 31))
    graph = swap_graph(32, masks, start=0x9E3779B9)
    orbit = graph.xor_orbit()
    assert graph.state_elements == 64 and orbit.domain == 2 ** 31
    assert len(orbit.pair_blocks) == 6 and len(masks) - len(orbit.basis) == 75

    expected = [1, 1]  # The bridge is independent of every clique.
    for _ in range(5):
        following = [0] * (len(expected) + 3)
        # A K7 offset with 2d toggled axes needs d moves.
        for i, count in enumerate(expected):
            for j, local in enumerate((1, 21, 35, 7)):
                following[i + j] += count * local
        expected = following
    assert graph.exact_layer_sizes(1) == tuple(expected)
    assert sum(expected) == orbit.domain


def test_nonmultipartite_xor_cycle_uses_exact_fallback():
    axes = [1 << i for i in range(5)]
    graph = swap_graph(5, [a ^ b for a, b in zip(axes, axes[1:] + axes[:1])])
    orbit = graph.xor_orbit()
    assert not orbit.has_analytic_distance
    from multigpubfs.execution_selection import startup_prefix
    prefix = startup_prefix(graph, float("inf"))
    assert prefix["certified_reachable_states"] == 16
    assert prefix["certified_diameter_bound"] == 4
    assert graph.exact_layer_sizes(16) == tuple(map(len, graph.exact_layers(16)))


def test_analytic_layers_and_original_generator_words():
    moves = [mask for mask in range(1, 64) if mask.bit_count() <= 2]
    graph = swap_graph(6, [0, *moves, moves[0]], start=9)
    orbit = graph.xor_orbit()
    assert orbit.maximum_weight == 2
    assert graph.exact_layer_sizes(1) == tuple(map(len, graph.exact_layers(64)))
    for depth, layer in enumerate(graph.exact_layers(64)):
        for state in layer:
            rank = orbit.encode(state)
            word = orbit.shortest_word(rank)
            assert len(word) == depth
            current = graph.start
            for move in word:
                current = graph.successor(current, move)
            assert current == state


def test_non_swap_actions_fall_back():
    graph = GraphDefinition.permutation([[1, 2, 0]], [0, 1, 2])
    assert graph.xor_orbit() is None
    assert graph.exact_layer_sizes(3) == (1, 1, 1)
    with pytest.raises(ValueError, match="ORACLE_CAPACITY"):
        graph.exact_layer_sizes(2)


def test_rank_pull_reconstructs_directed_layers_and_preserves_labels():
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    graph = GraphDefinition.permutation(
        [[1, 2, 0, 3, 4], [0, 1, 2, 4, 3], [1, 2, 0, 3, 4]], [-4, 2, 2, 0, 5],
    )
    xor_graph = swap_graph(5, [3, 6, 24, 0, 3])
    for graph, coordinates in ((graph, PermutationCoordinates.compile(graph)), (xor_graph, xor_graph.xor_orbit())):
        start = coordinates.encode(graph.start)
        frontier, visited = {start}, {start}
        layers = []
        generators = range(len(graph.action["generators"]))
        for rank in range(coordinates.domain):
            state = coordinates.decode(rank)
            for label in generators:
                source = coordinates.decode(coordinates.predecessor(rank, label))
                assert tuple(graph.successor(list(source), label)) == state
        while frontier:
            layers.append(sorted(coordinates.decode(rank) for rank in frontier))
            frontier = {rank for rank in range(coordinates.domain) if rank not in visited
                        and any(coordinates.predecessor(rank, label) in frontier for label in generators)}
            visited.update(frontier)
        assert layers == [sorted(map(tuple, layer)) for layer in graph.exact_layers(coordinates.domain)]


def test_cyclic_phase_product_preserves_signed_periodic_steps_and_exact_layers():
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    rotation = [1, 2, 3, 4, 5, 0, 7, 8, 6]
    graph = GraphDefinition.permutation(
        [rotation, [0, 1, 2, 3, 4, 5, 7, 6, 8], rotation],
        [-7, 256, 11, -7, 256, 11, -9, 0, 9],
    )
    coordinates = PermutationCoordinates.compile(graph, cyclic_phases=True)
    assert coordinates.has_cyclic_phases and coordinates.domain == 18
    assert PermutationCoordinates.compile(graph).domain == 540
    assert coordinates.rank_transition_words() is not None
    labels = range(graph.generator_count)
    for rank in range(coordinates.domain):
        state = coordinates.decode(rank)
        assert coordinates.encode(state) == rank
        for label in labels:
            child = coordinates.step(rank, label)
            assert coordinates.decode(child) == tuple(graph.successor(list(state), label))
            assert coordinates.predecessor(child, label) == rank
        assert coordinates.step(rank, 0) == coordinates.step(rank, 2)
    outside = list(graph.start)
    outside[0], outside[1] = outside[1], outside[0]
    with pytest.raises(ValueError, match="STATE_OUTSIDE_COORDINATE_DOMAIN"):
        coordinates.encode(outside)
    frontier = {coordinates.encode(graph.start)}
    visited = set(frontier)
    layers = []
    while frontier:
        layers.append({coordinates.decode(rank) for rank in frontier})
        frontier = {coordinates.step(rank, label) for rank in frontier for label in labels} - visited
        visited.update(frontier)
    assert layers == [set(map(tuple, layer)) for layer in graph.exact_layers(18)]

    coupled = GraphDefinition.permutation([[1, 2, 0, 4, 5, 3]], [-7, 256, 11, -9, 0, 9])
    closed = PermutationCoordinates.compile(coupled, cyclic_phases=True)
    assert closed.domain == 9
    assert sum(map(len, coupled.exact_layers(9))) == 3


def _prime_phase_graph(prime, *, repetitions=1, marker=False):
    width = prime * repetitions
    start = []
    for block in range(3):
        seed = ([-10 - block] * (prime - 1) + [100 + block] if marker
                else [(-1 if digit % 2 else 1) * (1000 + block * 100 + digit)
                      for digit in range(prime)])
        start.extend(seed * repetitions)
    # A fixed signed coordinate is part of the full-state bijection too.
    start.append(-999999)
    moves = []
    for vector in ((1, 1, 0), (0, 1, 1), (1, 1, 0), (0, 0, 0)):
        sources = list(range(len(start)))
        for block, shift in enumerate(vector):
            for digit in range(width):
                sources[block * width + digit] = block * width + (digit + shift) % width
        moves.append(sources)
    return GraphDefinition.permutation(moves, start)


@pytest.mark.parametrize("prime", [3, 5, 7])
def test_prime_phase_span_preserves_all_original_labeled_edges_and_exact_layers(prime):
    from multigpubfs.permutation_coordinates import PrimePhaseCoordinates

    graph = _prime_phase_graph(prime, repetitions=2)
    span = PrimePhaseCoordinates.compile(graph)
    assert span.prime == prime and span.coordinates.domain == prime ** 3
    assert span.domain == prime ** 2 and span.pivot_columns == (0, 1)
    assert span.basis == ((1, 0, prime - 1), (0, 1, 1))
    assert span.move_deltas == ((1, 1), (0, 1), (1, 1), (0, 0))
    from multigpubfs.affine_coordinates import compile_cyclic_phase_coordinates

    common = compile_cyclic_phase_coordinates(graph)
    assert common.full_orbit and common.domain == span.domain
    assert common.pivot_columns == span.pivot_columns and common.basis == span.basis
    assert common.move_deltas == span.move_deltas
    assert span.encode(graph.start) == 0
    for rank in range(span.domain):
        state = span.decode(rank)
        assert span.encode(state) == rank
        for label in range(graph.generator_count):
            child = span.step(rank, label)
            assert span.decode(child) == tuple(graph.successor(list(state), label))
            assert span.predecessor(child, label) == rank
        assert span.step(rank, 0) == span.step(rank, 2)
        assert span.step(rank, 3) == rank
    # Modular coordinates add by digit, without integer carries.
    assert span.step(prime - 1, 0) == prime
    with pytest.raises(ValueError, match="STATE_OUTSIDE_PRIME_PHASE_SPAN"):
        span.encode(span.coordinates.decode(1))
    with pytest.raises(ValueError, match="RANK_OUTSIDE_PRIME_PHASE_SPAN"):
        span.decode(span.domain)

    frontier, visited, layers = {0}, {0}, []
    while frontier:
        layers.append({span.decode(rank) for rank in frontier})
        frontier = {span.step(rank, label) for rank in frontier for label in range(graph.generator_count)} - visited
        visited.update(frontier)
    assert len(visited) == span.domain
    assert layers == [set(map(tuple, layer)) for layer in graph.exact_layers(span.domain)]


def test_prime_phase_span_certifies_equal_multiset_phase_domain_and_rejects_nonfield_actions():
    from multigpubfs.permutation_coordinates import PermutationCoordinates, PrimePhaseCoordinates

    marker = _prime_phase_graph(3, marker=True)
    # The ordinary compiler preserves its old metadata choice on equal sizes.
    assert not PermutationCoordinates.compile(marker, cyclic_phases=True).has_cyclic_phases
    span = PrimePhaseCoordinates.compile(marker)
    assert span.coordinates.has_cyclic_phases and span.domain == 9
    assert {span.decode(rank) for rank in range(9)} == {
        tuple(state) for layer in marker.exact_layers(9) for state in layer
    }
    assert PrimePhaseCoordinates.compile(_prime_phase_graph(4)) is None
    assert PrimePhaseCoordinates.compile(swap_graph(3, (3, 6))) is None

    # A transposition alongside the cycle has no constant-translation proof.
    data = marker.to_dict()
    reflection = list(range(marker.state_elements))
    reflection[0], reflection[1] = reflection[1], reflection[0]
    data["action"]["generators"].append(reflection)
    data["generator_names"].append("reflection")
    assert PrimePhaseCoordinates.compile(GraphDefinition.from_dict(data)) is None


@pytest.mark.parametrize("prime_span", [False, True])
def test_phase_compilers_keep_analysis_check_in_nested_order_recovery(prime_span, monkeypatch):
    from multigpubfs import workload_geometry
    from multigpubfs.permutation_coordinates import PermutationCoordinates, PrimePhaseCoordinates

    graph = _prime_phase_graph(3)
    entered_recovery = []

    def check():
        if entered_recovery:
            raise TimeoutError("analysis expired inside cyclic order recovery")

    def recover(block, generators, actual_check):
        assert actual_check is check
        entered_recovery.append(True)
        actual_check()

    monkeypatch.setattr(workload_geometry, "_recover_cyclic_order", recover)
    with pytest.raises(TimeoutError, match="analysis expired inside cyclic order recovery"):
        if prime_span:
            PrimePhaseCoordinates.compile(graph, check=check)
        else:
            PermutationCoordinates.compile(graph, cyclic_phases=True, check=check)
    assert entered_recovery == [True]


def _native_affine_certificate(coordinates):
    return dict(prime=coordinates.prime, origin=list(coordinates.origin),
                pivot_columns=list(coordinates.pivot_columns), basis=[list(row) for row in coordinates.basis],
                move_linear=[[list(row) for row in matrix] for matrix in coordinates.move_linear],
                move_deltas=[list(row) for row in coordinates.move_deltas], domain=coordinates.domain,
                adapter=coordinates.adapter_kind, domain_kind="invariant-affine-hull",
                full_reachable_orbit_certified=coordinates.full_orbit)


@pytest.mark.parametrize("bit_cost", [0.0, 0.25])
def test_host_layout_compiler_coalesces_heavy_differences_and_preserves_owners(bit_cost):
    from multigpubfs.affine_coordinates import compile_permutation_coordinates
    from multigpubfs.physical_coordinates import AffineLayoutHardware

    # Heavy moves share a nonzero offset. Their DIFFERENCES span two local
    # dimensions; simply choosing the span of individual masks misses that.
    masks = (13, 14, 11, 1, 2, 4, 8, 16, 0)
    weights = (100, 100, 100, 1, 1, 1, 1, 1, 50)
    graph = swap_graph(5, masks)
    coordinates = compile_permutation_coordinates(graph)
    hardware = AffineLayoutHardware(owner_axes=(4,), word_bits=1, lane_bits=1, tile_load_cost=10,
                                    word_load_cost=0, bit_shuffle_cost=bit_cost, lane_shuffle_cost=0)
    plan = coordinates.compile_layout(hardware, generator_weights=weights)
    assert plan.selected_cost.total < plan.baseline_cost.total
    assert plan.execution_status == "HOST_CERTIFICATE_ONLY"
    assert plan.native_lowering == "PENDING_EXPLICIT_LAYOUT_ABI"
    assert plan.measured_speed_status == "UNVERIFIED"
    assert plan.selected_cost.evidence == "COST_MODEL_ONLY"
    assert plan.selected_cost.network_bytes == plan.baseline_cost.network_bytes
    assert plan.owner_axes == (4,) and (len(plan.word_axes), len(plan.lane_axes), len(plan.tile_axes)) == (1, 1, 2)
    routes = plan.selected_cost.routes
    assert len(routes) == graph.generator_count and routes[-1].generator == len(masks) - 1
    assert len({(route.owner_delta, route.tile_delta) for route in routes[:3]}) == 1
    assert routes[0].tile_delta != 0
    assert plan.selected_cost.bit_permutation_work == sum(
        weight * route.bit_mask.bit_count() for weight, route in zip(weights, routes)
    )
    assert plan.selected_cost.distinct_source_tiles == len({(route.owner_delta, route.tile_delta) for route in routes})
    selected = plan.coordinates
    expected = [set(map(tuple, layer)) for layer in graph.exact_layers(32)]
    frontier = {selected.encode(graph.start)}
    seen, layers = set(frontier), []
    while frontier:
        states = {selected.decode(rank) for rank in frontier}
        layers.append(states)
        following = set()
        for state in states:
            old_digits, new_digits = coordinates.encode_digits(state), selected.encode_digits(state)
            assert new_digits[4] == old_digits[4]
            rank = selected.encode(state)
            for label, route in enumerate(routes):
                child = selected.step(rank, label)
                physical = tuple(graph.successor(list(state), label))
                assert selected.decode(child) == physical and selected.encode(physical) == child
                assert (new_digits[4] ^ selected.encode_digits(physical)[4]) == route.owner_delta
                following.add(child)
        frontier = following - seen
        seen.update(frontier)
    assert layers == expected and len(seen) == 32
    import hashlib
    import json

    certificate = _native_affine_certificate(coordinates)
    canonical = json.dumps(certificate, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    wire = plan.native_request(certificate)
    assert len(wire.encode("ascii")) <= 24 << 10
    assert json.loads(wire) == dict(schema=1, prime=2, r=5, owner_axes=[4],
                                   transform=[list(row) for row in plan.transform],
                                   inverse_transform=[list(row) for row in plan.inverse_transform],
                                   canonical_digest=hashlib.sha256(canonical).hexdigest())
    assert plan.execution_status == "HOST_CERTIFICATE_ONLY" and plan.measured_speed_status == "UNVERIFIED"


@pytest.mark.parametrize("boundary", ["one-candidate", "work", "deadline", "nontranslation", "singular",
                                      "owner", "weights", "binding", "inverse", "selected", "owner-transform", "request-deadline"])
def test_host_layout_compiler_has_exact_bounded_refusal_and_control(boundary):
    from dataclasses import replace
    from multigpubfs.affine_coordinates import AffineBudgetExceeded, compile_permutation_coordinates
    from multigpubfs.physical_coordinates import AffineLayoutHardware, certify_affine_basis

    graph = swap_graph(3, (1, 2, 4, 3))
    coordinates = compile_permutation_coordinates(graph)
    hardware = AffineLayoutHardware(owner_axes=(2,), word_bits=1, lane_bits=0)
    if boundary == "one-candidate":
        plan = coordinates.compile_layout(hardware, maximum_candidates=1)
        assert plan.coordinates is coordinates and plan.candidate_count == 1
        assert plan.baseline_cost == plan.selected_cost
        assert plan.search_stop_reason == "CANDIDATE_LIMIT"
    elif boundary in ("work", "deadline"):
        with pytest.raises(AffineBudgetExceeded):
            coordinates.compile_layout(hardware, **({"maximum_work": 1} if boundary == "work" else {"deadline": 0}))
    elif boundary == "nontranslation":
        cycle = compile_permutation_coordinates(GraphDefinition.permutation([[1, 2, 0]], [1, 0, 0]))
        with pytest.raises(ValueError, match="BINARY_TRANSLATIONS_REQUIRED"):
            cycle.compile_layout(hardware)
    elif boundary == "singular":
        with pytest.raises(ValueError, match="SINGULAR"):
            certify_affine_basis(coordinates, ((1, 0, 0), (1, 0, 0), (0, 0, 1)))
    elif boundary == "owner":
        with pytest.raises(ValueError, match="HARDWARE"):
            coordinates.compile_layout(AffineLayoutHardware(owner_axes=(2, 2)))
    elif boundary == "weights":
        with pytest.raises(ValueError, match="WEIGHTS"):
            coordinates.compile_layout(hardware, generator_weights=(1, float("nan"), 1, 1))
    else:
        plan = coordinates.compile_layout(hardware, maximum_candidates=1)
        certificate = _native_affine_certificate(coordinates)
        if boundary == "request-deadline":
            with pytest.raises(AffineBudgetExceeded):
                plan.native_request(certificate, deadline=0)
        elif boundary == "binding":
            for field in certificate:
                altered = dict(certificate)
                altered.pop(field)
                with pytest.raises(ValueError, match="CANONICAL_BINDING"):
                    plan.native_request(altered)
            with pytest.raises(ValueError, match="CANONICAL_BINDING"):
                plan.native_request(dict(certificate, prime=True))
        elif boundary == "inverse":
            altered = replace(plan, inverse_transform=((1, 1, 0), (0, 1, 0), (0, 0, 1)))
            with pytest.raises(ValueError, match="INVERSE_PROOF"):
                altered.native_request(certificate)
        else:
            transform = ((1, 1, 0), (0, 1, 0), (0, 0, 1)) if boundary == "selected" else (
                (1, 0, 1), (0, 1, 0), (0, 0, 1))
            changed = certify_affine_basis(coordinates, transform)
            altered = replace(plan, transform=transform, inverse_transform=changed.inverse_transform,
                              coordinates=coordinates if boundary == "selected" else changed)
            with pytest.raises(ValueError, match="SELECTED_COORDINATES_PROOF" if boundary == "selected" else "OWNER_PROOF"):
                altered.native_request(certificate)
