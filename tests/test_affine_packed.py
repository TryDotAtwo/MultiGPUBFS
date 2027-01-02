"""Consumers of the exact byte-key coordinate plan, without a scalar rank."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import struct
from time import monotonic
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition
from multigpubfs import affine_packed as packed
from multigpubfs import memory_admission as policy
from multigpubfs.affine_coordinates import (
    compile_cyclic_phase_coordinates, compile_matrix_coordinates, compile_permutation_coordinates,
)


def _features():
    features = dict.fromkeys((packed.PACKED_AFFINE_ABI, packed.PACKED_AFFINE_OUTPUT_ABI,
        "segmented_hash_series_v1", "segmented_packet_transport_v1", "segmented_network_agreement_v1"), True)
    features["segmented_strategies_v1"] = {"batch": True}
    return features


def _matrix():
    return GraphDefinition.matrix(2, 1, [([1, 1, 0, 1], 3), ([1, 0, 1, 1], 3)], [1, 0],
                                  generator_names=["first", "seed-fixing"])


def _structural_matrix():
    row = [1, 2, 0, 1, 2, 1]
    return GraphDefinition.matrix(2, 6,
        [([1, 1, 0, 1], 3), ([1, 0, 0, 1], 3), ([1, 1, 0, 1], 3)], row + row,
        generator_names=["shear", "identity", "duplicate"])


def _structural_features(*, archive=False):
    features = dict(_features(), **{packed.PACKED_AFFINE_STRUCTURAL_ABI: True})
    if archive:
        features.update({packed.PACKED_AFFINE_ARCHIVE_ABI: True, "graph_save_all_states_v1": True})
    return features


def _structural_decode(proof, digits):
    # Independent reading of the exact native kind3 h,D CSR inverse.
    metadata, prime = proof["source_metadata"], proof["prime"]
    _, ambient, _, kind, width, auxiliary = metadata[:6]
    assert kind == 3 and metadata[auxiliary:auxiliary + 2] == [1, width]
    e_nnz, d_nnz = metadata[auxiliary + 2:auxiliary + 4]
    constant = metadata[auxiliary + 4:auxiliary + 4 + width]
    at = auxiliary + 4 + width + ambient + 1 + 2 * e_nnz
    offsets = metadata[at:at + width + 1]
    entries = metadata[at + width + 1:]
    assert offsets[-1] == d_nnz and len(entries) == 2 * d_nnz
    values = [(origin + sum(row[axis] * digit for row, digit in zip(proof["basis"], digits))) % prime
              for axis, origin in enumerate(proof["origin"])]
    return tuple((constant[row] + sum(entries[2*i + 1] * values[entries[2*i]]
                                    for i in range(offsets[row], offsets[row + 1]))) % prime
                 for row in range(width))


def _proof():
    graph = _matrix()
    return graph, packed.certificate(graph, compile_matrix_coordinates(graph, precompress=False))

def _wide_key_graph():
    r=7;q=2147483647
    moves=[([(-1 if i==axis else 1) if i==j else 0 for i in range(r) for j in range(r)],q)
           for axis in range(r)]
    return GraphDefinition.matrix(r,1,moves,[1]*r,expected_max_unique_states=1<<r)



def _scalar_binary_reference(coordinates):
    """The former scalar closure/proof, independent of packed XOR operations."""
    width = len(coordinates.origin)
    work = 0

    def apply(matrix, vector):
        nonlocal work
        work += width * width
        return tuple(sum(a * b for a, b in zip(row, vector)) % 2 for row in matrix)

    rows, pending = {}, []

    def insert(vector):
        nonlocal work
        vector = list(vector)
        for pivot in sorted(rows):
            if vector[pivot]:
                work += width
                vector = [(a - b) % 2 for a, b in zip(vector, rows[pivot])]
        pivot = next((i for i, value in enumerate(vector) if value), None)
        if pivot is None:
            return
        snapshot = tuple(vector)
        for old_pivot, row in tuple(rows.items()):
            if row[pivot]:
                work += width
                rows[old_pivot] = tuple((a - b) % 2 for a, b in zip(row, snapshot))
        rows[pivot] = snapshot
        pending.append(snapshot)

    displacements = []
    for matrix, shift in zip(coordinates.linear_maps, coordinates.translations):
        displacement = tuple((a + b - origin) % 2 for a, b, origin in
                             zip(apply(matrix, coordinates.origin), shift, coordinates.origin))
        displacements.append(displacement)
        insert(displacement)
    at = 0
    while at < len(pending):
        vector = pending[at]
        at += 1
        for matrix in coordinates.linear_maps:
            insert(apply(matrix, vector))
    pivots = tuple(sorted(rows))
    basis = tuple(rows[pivot] for pivot in pivots)
    maps, deltas = [], []
    for matrix, displacement in zip(coordinates.linear_maps, displacements):
        images = tuple(apply(matrix, vector) for vector in basis)
        reduced = tuple(tuple(image[pivot] for image in images) for pivot in pivots)
        delta = tuple(displacement[pivot] for pivot in pivots)
        for target, coefficients in ((displacement, delta), *zip(images, zip(*reduced))):
            work += width * len(basis)
            recovered = tuple(sum(value * vector[column] for value, vector in
                                  zip(coefficients, basis)) % 2 for column in range(width))
            assert recovered == target
        maps.append(reduced)
        deltas.append(delta)
    return replace(coordinates, pivot_columns=pivots, basis=basis,
                   move_linear=tuple(maps), move_deltas=tuple(deltas)), work


@pytest.mark.parametrize("n", [9, 10])
def test_binary_matrix_compile_budget_keeps_the_scalar_packed_certificate(n):
    from multigpubfs.affine_coordinates import AffineBudgetExceeded

    # These are the original previously refused row actions, not a graph-name
    # hint. Their reachable orbit is n!, while the exact affine hull is larger.
    row_maps = [list(range(1, n)) + [0], [1, 0] + list(range(2, n))]
    matrices = [[int(j == move[i]) for i in range(n) for j in range(n)] for move in row_maps]
    graph = GraphDefinition.matrix(n, n, [(matrix, 2) for matrix in matrices],
        [int(i == j) for i in range(n) for j in range(n)],
        generator_names=["original:row-cycle", "original:row-transposition01"])
    coordinates = compile_matrix_coordinates(graph, precompress=False)
    reference, scalar_work = _scalar_binary_reference(coordinates)
    assert scalar_work > 2_000_000
    proof = packed.certificate(graph, coordinates)
    assert proof == packed.certificate(graph, reference)
    assert packed.validate_certificate(proof)
    assert len(coordinates.basis) == (n - 1) ** 2
    assert coordinates.domain == 1 << ((n - 1) ** 2)
    assert not coordinates.full_orbit
    assert proof["key_bytes"] == ((n - 1) ** 2 + 7) // 8
    # Check every original label on physical states, including a non-seed
    # source. This would catch an intact rank paired with a changed action.
    state = tuple(graph.start)
    for label in (0, 1, 0, 0, 1, 0):
        digits = coordinates.encode_digits(state)
        for action in range(graph.generator_count):
            assert coordinates.decode_digits(coordinates.step_digits(digits, action)) == tuple(
                graph.successor(list(state), action))
        state = tuple(graph.successor(list(state), label))
    with pytest.raises(AffineBudgetExceeded, match="AFFINE_COMPILE_WORK_LIMIT"):
        compile_matrix_coordinates(graph, precompress=False, maximum_work=1)


def _report(proof, *, archive=False, route_launches=(1, 1)):
    ranks = []
    for rank, device in enumerate((7, 3)):
        execution = dict(generation="cuda-packed-affine-delta-rows-v1", equality="all-key-bytes",
            state_bytes=1, elements=proof["key_bytes"], source_elements=proof["original_elements"],
            program_digest=proof["program_digest"], original_generators=len(proof["original_generators"]),
            original_output="gpu-original-i64-v1", route_launches=route_launches[rank])
        if archive:
            execution["archive_output"] = "gpu-original-i64-v1"
        ranks.append(dict(rank=rank, device=device, affine_packed=deepcopy(proof), affine_packed_execution=execution))
    return dict(devices=[7, 3], segment_memory_by_rank=ranks, status="COMPLETE", layer_sizes=[1, 1, 2])


def _admission(proof):
    resident = dict(codec="affine-packed-v1", source_elements=proof["original_elements"],
                    key_bytes=proof["key_bytes"], program_digest=proof["program_digest"])
    plan = dict(elements=proof["key_bytes"], state_bytes=1, resident_state=resident,
                generator_bytes=packed.native_program_geometry(proof)["native_generator_bytes"])
    return dict(affine_packed=proof, plan=plan, rank_plans=[deepcopy(plan), deepcopy(plan)])


@pytest.mark.parametrize("change", [None, "ordinary", "source-width", "key-width", "program",
                                   "codec", "certificate", "archive-width","reduced","reduced-wrong","wide","wide-wrong"])
def test_rank_archive_reader_binds_original_width_to_exact_resident_program(tmp_path, change):
    from multigpubfs.traversal_receipt import read_rank_state_archive

    graph, proof = _proof()
    if change in ("reduced","reduced-wrong"):
        graph=GraphDefinition.matrix(1,1,[([1],3),([2],3),([2],3)],[1])
        proof=packed.certificate(graph,compile_matrix_coordinates(graph,precompress=False))
    if change in ("wide","wide-wrong"):
        graph=_wide_key_graph()
        proof=packed.certificate(graph,compile_matrix_coordinates(graph,precompress=False))
        assert proof["key_bytes"]==28
    width = graph.state_elements if change != "archive-width" else 1
    states = struct.pack(f"<{width}q", *graph.start[:width])
    layer = dict(depth=0, rows=1, byte_offset=0, bytes=len(states), sha256=sha256(states).hexdigest())
    layers = (json.dumps(layer) + "\n").encode()
    identity = dict(schema=1, rank=0, world=1, graph_digest=graph.digest(),
        state_encoding="signed_int64_le_vectors", state_width=width, rows=1,
        archive_status="COMPLETE", completed_through_depth=0,
        states=dict(file="states.bin", bytes=len(states), sha256=sha256(states).hexdigest()),
        layers=dict(file="layers.jsonl", bytes=len(layers), sha256=sha256(layers).hexdigest()))
    root = tmp_path / "states-all"
    root.mkdir()
    (root / "states.bin").write_bytes(states)
    (root / "layers.jsonl").write_bytes(layers)
    manifest = json.dumps(identity).encode()
    (root / "manifest.json").write_bytes(manifest)
    report = dict(rank=0, world=1, graph_digest=graph.digest(), status="COMPLETE",
        plan=_admission(proof)["plan"], segment_memory=dict(affine_packed=proof),
        state_archive=dict(identity, manifest="states-all/manifest.json",
                           manifest_sha256=sha256(manifest).hexdigest()))
    resident = report["plan"]["resident_state"]
    if change == "ordinary":
        report["plan"] = dict(elements=graph.state_elements, state_bytes=8)
        report["segment_memory"] = {}
    elif change == "source-width":
        resident["source_elements"] -= 1
    elif change == "key-width":
        resident["key_bytes"] += 1
    elif change == "program":
        resident["program_digest"] = "0" * 64
    elif change == "codec":
        resident["codec"] = "unproved-codec"
    elif change == "certificate":
        report["segment_memory"] = {}
    if change in ("reduced","reduced-wrong"):
        resident["route_labels"]=[1] if change=="reduced" else [2]
    if change in ("wide","wide-wrong"):
        report["segment_memory"]["affine_packed_execution"]=dict(program_digest=proof["program_digest"],
            route_payload=packed.PACKED_SEPARATE_PAYLOAD,route_payload_bytes=28 if change=="wide" else 24)
    if change in (None, "ordinary","reduced","wide"):
        actual = read_rank_state_archive(tmp_path, report)
        assert actual["state_width"] == graph.state_elements
        assert actual["states"]["bytes"] == 8 * graph.state_elements
    else:
        with pytest.raises(RuntimeError, match="STATE_ARCHIVE_RANK_RECEIPT_WIDTH"):
            read_rank_state_archive(tmp_path, report)


def test_auto_retains_hash_for_exact_hull_beyond_u64_and_preserves_source_labels():
    width = 67
    graph = GraphDefinition.permutation([list(range(1, width)) + [0]], [1] + [0] * (width - 1),
                                       generator_names=["rotate-original"])
    coordinates = compile_permutation_coordinates(graph)
    assert coordinates.domain == 1 << 66 and not coordinates.full_orbit
    diagnostics = {}
    arm = policy.automatic_packed_affine_hash(
        graph, "balanced", _features(), {}, {}, lambda: [dict(free_bytes=1 << 30)] * 2,
        adapter="permutation", compact_allowed=True, diagnostics=diagnostics,
        semantic_cache={"permutation": (coordinates, None)})
    assert arm is not None and arm.rank_domain is None
    assert arm.memory.backend == "segmented24" and arm.memory.strategy == "batch"
    options, env = arm.memory.compile_launch({})
    assert options == dict(shards=1, transport="compact")
    proof = arm.recipe.certificate
    assert proof["key_bytes"] == 9 and proof["original_elements"] == 67
    assert proof["original_generators"] == ["rotate-original"]
    assert env[packed.PACKED_AFFINE_EXPECTED_ENV] == proof["program_digest"]
    assert "domain" not in proof and arm.recipe.evidence()["scalar_rank_domain"] is None
    # A change in the original labels is not covered by graph.digest().
    renamed = GraphDefinition.permutation(graph.action["generators"], graph.start, generator_names=["renamed"])
    assert graph.digest() == renamed.digest()
    assert packed.certificate(renamed, coordinates)["program_digest"] != proof["program_digest"]
    state = tuple(graph.start)
    for _ in range(width):
        digits = coordinates.encode_digits(state)
        child = tuple(state[index] for index in graph.action["generators"][0])
        assert coordinates.decode_digits(coordinates.step_digits(digits, 0)) == child
        state = child
    assert state == tuple(graph.start)


def test_dense_and_hash_share_one_bounded_semantic_compile(monkeypatch):
    import multigpubfs.affine_coordinates as coordinates

    graph = _matrix()
    calls = []
    original = coordinates.compile_matrix_coordinates

    def compile_once(actual, **limits):
        calls.append(limits)
        return original(actual, **limits)

    monkeypatch.setattr(coordinates, "compile_matrix_coordinates", compile_once)
    caps = dict(_features(), **dict.fromkeys((policy.BITMAP_AFFINE_ABI, "permutation_bitmap_v1",
        "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1", "bitmap_dense_product_rank_v1",
        "bitmap_dense_mixed_rank_v1"), True))
    cache, deadline = {}, monotonic() + 30
    inventory = lambda: [dict(free_bytes=1 << 30)] * 2
    policy.automatic_affine_coordinates(graph, "balanced", caps, {}, {}, inventory, adapter="matrix",
        compact_allowed=True, deadline=deadline, semantic_cache=cache)
    arm = policy.automatic_packed_affine_hash(graph, "balanced", caps, {}, {}, inventory, adapter="matrix",
        compact_allowed=True, deadline=deadline, semantic_cache=cache)
    assert arm is not None and len(calls) == 1 and calls[0]["deadline"] == deadline
    assert arm.recipe.certificate["move_deltas"][0] == [0] * len(cache["matrix"][0].basis)


def test_cyclic_inverse_preserves_full_repeated_seed_not_only_minimal_period():
    graph = GraphDefinition.permutation([[1, 2, 3, 4, 5, 0]], [-11, -7, -7, -11, -7, -7],
                                       generator_names=["rotate"])
    coordinates = compile_cyclic_phase_coordinates(graph)
    assert coordinates.prime == 3
    proof = packed.certificate(graph, coordinates)
    metadata, symbols = proof["source_metadata"], proof["source_symbols"]
    size, positions_at, symbols_at = metadata[metadata[5]:metadata[5] + 3]
    assert size == 6 and len(metadata[positions_at:positions_at + size]) == 6
    assert len(symbols[symbols_at:]) == 6
    assert symbols[symbols_at:] == list(coordinates.physical_components[0][1])
    state = tuple(graph.start)
    for _ in range(3):
        assert coordinates.decode_digits(coordinates.encode_digits(state)) == state
        state = tuple(state[index] for index in graph.action["generators"][0])
    assert state == tuple(graph.start)


def test_structural_hash_catalog_keeps_exact_dependent_columns_constants_labels_and_archive(monkeypatch):
    graph, features = _structural_matrix(), _structural_features(archive=True)
    compiled, diagnostics = {}, {}
    original = policy._compile_affine_semantics

    def capture(*args, **kwargs):
        value = original(*args, **kwargs)
        compiled[args[1]] = value
        return value

    monkeypatch.setattr(policy, "_compile_affine_semantics", capture)
    arms = policy.automatic_coordinate_arms(graph, "balanced", features, {}, {},
        lambda: [dict(device=device, free_bytes=1 << 30) for device in (7, 3)],
        compact_allowed=True, save_all_states=True, diagnostics=diagnostics, deadline=monotonic() + 30)
    recipes = {arm.recipe.candidate: arm for arm in arms if isinstance(arm.recipe, packed.PackedAffineHashRecipe)}
    assert "hash_affine_packed_matrix" in recipes  # Canonical control remains independent.
    arm = recipes["hash_affine_packed_matrix-structural"]
    coordinates, bridge = compiled["matrix-structural"]
    proof = arm.recipe.certificate
    assert (len(coordinates.origin), proof["original_elements"], proof["key_bytes"]) == (1, 12, 1)
    assert proof["source_symbols"] == [0] and proof["source_metadata"] == list(bridge.device_metadata)
    assert proof["original_generators"] == ["shear", "identity", "duplicate"]
    assert proof["adapter"] == "matrix-structural" and arm.recipe.archive
    assert packed.validate_certificate(proof)
    _, env = arm.memory.compile_launch({})
    assert packed.request_digest(env, features, archive=True) == proof["program_digest"]
    count = 0
    for layer in graph.exact_layers(10):
        for state in layer:
            digits = coordinates.encode_digits(state)
            assert _structural_decode(proof, digits) == tuple(state)
            for label in range(graph.generator_count):
                assert _structural_decode(proof, coordinates.step_digits(digits, label)) == tuple(
                    graph.successor(state, label))
            count += 1
    assert count == 3
    assert packed.execution_evidence(_report(proof, archive=True), proof, archive=True) is not None


def test_sparse_heisenberg_bridge_fits_default_proof_budget():
    from multigpubfs.matrix_native_bridge import CAPABILITY, compile_matrix_structural_bridge
    n = 16
    identity = [int(i == j) for i in range(n) for j in range(n)]
    moves = []
    for k in range(1, n - 1):
        for i, j in ((0, k), (k, n - 1)):
            move = identity.copy()
            move[i*n+j] = 1
            moves.append((move, 2))
    graph = GraphDefinition.matrix(n, n, moves, identity,
                                   generator_names=[str(i) for i in range(len(moves))])
    bridge = compile_matrix_structural_bridge(graph, {CAPABILITY: True})
    assert len(bridge.coordinates.origin) == 29
    assert bridge.coordinates.domain == 2**29
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "bitmap_dense_product_rank_v1",
        "permutation_bitmap_position_orbits_v1", "segmented_packet_transport_v1",
        "bitmap_dense_mixed_rank_v1", policy.BITMAP_MIXED_WIDE_ABI, policy.BITMAP_AFFINE_ABI,
        CAPABILITY, policy.BITMAP_AFFINE_BINARY_ABI,
    ), True)
    arm = policy.automatic_affine_coordinates(
        graph, "balanced", features, {}, {}, lambda: [dict(free_bytes=11 << 30)] * 2,
        adapter="matrix-structural", compact_allowed=True)
    assert arm is not None and arm.rank_domain == 2**29


def test_structural_bridge_hash_lowering_does_not_require_a_scalar_dense_domain():
    from multigpubfs.matrix_native_bridge import CAPABILITY, compile_matrix_structural_bridge

    # Five original states in a four-dimensional hull whose p^4 exceeds u64.
    prime, width = 65537, 5
    cycle = [int(column == (row + 1) % width) for row in range(width) for column in range(width)]
    graph = GraphDefinition.matrix(width, 1, [(cycle, prime)], [1, 0, 0, 0, 0], generator_names=["cycle"])
    features = dict(_structural_features(), **{CAPABILITY: True})
    with pytest.raises(ValueError, match="NATIVE_DOMAIN_LIMIT"):
        compile_matrix_structural_bridge(graph, features)
    bridge = compile_matrix_structural_bridge(graph, features, require_dense_domain=False)
    assert bridge.coordinates.domain > (1 << 64) - 1 and not bridge.coordinates.full_orbit
    arm = policy.automatic_packed_affine_hash(graph, "maxmemory", features, {}, {},
        lambda: [dict(free_bytes=1 << 30)], adapter="matrix-structural",
        semantic_cache={"matrix-structural": (bridge.coordinates, bridge)})
    assert arm is not None and arm.rank_domain is None and arm.recipe.certificate["key_bytes"] == 9
    for layer in graph.exact_layers(10):
        for state in layer:
            assert _structural_decode(arm.recipe.certificate, bridge.coordinates.encode_digits(state)) == tuple(state)


def _wide_structural_matrix(prime, columns=200):
    return GraphDefinition.matrix(2, columns,
        [([1, 1, 0, 1], prime), ([1, 0, 0, 1], prime), ([1, 1, 0, 1], prime)],
        [0] * columns + [1] * columns, generator_names=["shear", "identity", "duplicate"])


@pytest.mark.parametrize("prime", [2, 3])
def test_wide_structural_source_enters_ordinary_packed_catalog_with_original_archive(prime):
    from multigpubfs.matrix_native_bridge import CAPABILITY, compile_matrix_structural_bridge

    graph, diagnostics = _wide_structural_matrix(prime), {}
    features = dict(_structural_features(archive=True), **{CAPABILITY: True})
    with pytest.raises(ValueError, match="AFFINE_DIMENSION_LIMIT"):
        compile_matrix_coordinates(graph, precompress=False)
    with pytest.raises(ValueError, match="NATIVE_PHYSICAL_WIDTH_LIMIT"):
        compile_matrix_structural_bridge(graph, features)
    bridge = compile_matrix_structural_bridge(graph, features, require_dense_domain=False)
    assert bridge.canonical is None and bridge.canonical_exclusion == "AFFINE_DIMENSION_LIMIT"
    assert (len(bridge.coordinates.origin), bridge.coordinates.domain) == (1, prime)
    arms = policy.automatic_coordinate_arms(graph, "balanced", features, {}, {},
        lambda: [dict(device=device, free_bytes=1 << 30) for device in (7, 3)],
        compact_allowed=True, save_all_states=True, diagnostics=diagnostics, deadline=monotonic() + 30)
    recipes = {arm.recipe.candidate: arm for arm in arms if isinstance(arm.recipe, packed.PackedAffineHashRecipe)}
    assert set(recipes) == {"hash_affine_packed_matrix-structural"}
    arm = recipes["hash_affine_packed_matrix-structural"]
    proof = arm.recipe.certificate
    assert proof == packed.certificate(graph, bridge.coordinates, bridge=bridge)
    assert (proof["key_bytes"], proof["original_elements"], proof["rank_digits"]) == (1, 400, 1)
    assert proof["original_generators"] == ["shear", "identity", "duplicate"] and arm.recipe.archive
    assert diagnostics[policy.MATRIX_STRUCTURAL_COORDINATES.candidate]["reason"] == "AFFINE_DENSE_PHYSICAL_WIDTH_LIMIT"
    assert diagnostics[arm.recipe.candidate]["canonical_control_exclusion"] == "AFFINE_DIMENSION_LIMIT"
    assert diagnostics["hash_affine_packed_matrix"]["detail"] == "AFFINE_DIMENSION_LIMIT"
    options, environment = arm.memory.compile_launch({})
    assert options == {"shards": 1, "transport": "compact"}
    assert packed.request_digest(environment, features, archive=True) == proof["program_digest"]
    layers = graph.exact_layers(prime + 1)
    assert [len(layer) for layer in layers] == [1] * prime
    for phase, layer in enumerate(layers):
        state = next(iter(layer))
        assert tuple(state) == (phase,) * 200 + (1,) * 200
        digits = bridge.coordinates.encode_digits(state)
        assert _structural_decode(proof, digits) == tuple(state)
        for label in range(graph.generator_count):
            assert _structural_decode(proof, bridge.coordinates.step_digits(digits, label)) == tuple(
                graph.successor(state, label))
    assert packed.execution_evidence(_report(proof, archive=True), proof, archive=True) is not None


def test_wide_structural_source_still_obeys_source_ambient_and_shared_analysis_limits():
    from multigpubfs.affine_coordinates import AffineBudgetExceeded
    from multigpubfs.matrix_coordinates import compile_structural_matrix_coordinates
    from multigpubfs.matrix_native_bridge import compile_matrix_structural_bridge

    with pytest.raises(ValueError, match="AFFINE_DIMENSION_LIMIT"):
        compile_structural_matrix_coordinates(_wide_structural_matrix(3, columns=2049))
    # A row-cycle from I spreads all 17*17 entries; compression must not make
    # a >256-dimensional ambient program eligible for the current native ABI.
    n = 17
    cycle = [int(column == (row + 1) % n) for row in range(n) for column in range(n)]
    graph = GraphDefinition.matrix(n, n, [(cycle, 2)],
        [int(row == column) for row in range(n) for column in range(n)], generator_names=["cycle"])
    with pytest.raises(ValueError, match="AFFINE_DIMENSION_LIMIT"):
        compile_structural_matrix_coordinates(graph, maximum_basis_work=0)
    for limits in ({"maximum_work": 1}, {"deadline": 0}):
        with pytest.raises(AffineBudgetExceeded):
            compile_matrix_structural_bridge(_wide_structural_matrix(3), _structural_features(),
                                             require_dense_domain=False, **limits)


def test_structural_packed_requires_new_host_lowering_capability_before_analysis(monkeypatch):
    graph, features = _structural_matrix(), _features()
    monkeypatch.setattr(policy, "_compile_affine_semantics", lambda *_args, **_kwargs:
        pytest.fail("older packed ABI must not enter structural compilation"))
    diagnostics = {}
    assert policy.automatic_packed_affine_hash(graph, "balanced", features, {}, {},
        lambda: pytest.fail("older packed ABI must not query GPU memory"),
        adapter="matrix-structural", diagnostics=diagnostics) is None
    assert diagnostics["reason"] == "AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE"
    with pytest.raises(RuntimeError, match="AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE"):
        packed.request_digest({packed.PACKED_AFFINE_ENV: "matrix-structural",
                               packed.PACKED_AFFINE_EXPECTED_ENV: "0" * 64}, features)


@pytest.mark.parametrize("setting,value", [
    (policy.DENSE_CYCLIC_PHASE_ENV, "1"), (policy.DENSE_PRIME_PHASE_ENV, "1"),
    ("MGBFS_DENSE_ADJACENT_RANK", "1"), ("MGBFS_DENSE_XOR_PULL", "mixed-auto"),
])
def test_packed_auto_preserves_explicit_coordinate_action_before_analysis(monkeypatch, setting, value):
    graph, environment = _matrix(), {setting: value}
    monkeypatch.setattr(policy, "_compile_affine_semantics", lambda *_args, **_kwargs:
        pytest.fail("explicit coordinate action must prevent packed compilation"))
    diagnostics = {}
    assert policy.automatic_packed_affine_hash(graph, "balanced", _features(), environment, {},
        lambda: pytest.fail("explicit coordinate action must prevent GPU inventory"),
        adapter="matrix", diagnostics=diagnostics) is None
    assert diagnostics["reason"] == "EXPLICIT_CONFIGURATION" and environment == {setting: value}


def test_missing_capability_or_archive_decoder_keeps_existing_fallback():
    graph = _matrix()
    for features, archive, reason in (({}, False, "AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE"),
            (_features(), True, "AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE"),
            (dict(_features(), segmented_hash_series_v1=False), False, "AFFINE_PACKED_REQUIRES_BATCH")):
        diagnostics = {}
        assert policy.automatic_packed_affine_hash(graph, "maxmemory", features, {}, {},
            lambda: pytest.fail("unsupported candidate must not query or allocate GPU memory"),
            adapter="matrix", save_all_states=archive, diagnostics=diagnostics) is None
        assert diagnostics["reason"] == reason


@pytest.mark.parametrize("structural", [False, True])
def test_common_catalog_preserves_complete_hash_program_and_ordered_devices(structural):
    from dataclasses import replace
    from multigpubfs.traversal_catalog import TraversalCatalog

    graph = _structural_matrix() if structural else _matrix()
    caps = _structural_features() if structural else _features()
    arm = policy.automatic_packed_affine_hash(graph, "balanced", caps, {}, {},
        lambda: [dict(device=device, free_bytes=1 << 30) for device in (7, 3)],
        adapter="matrix-structural" if structural else "matrix", compact_allowed=True)
    request = policy.TraversalRequest.build(graph, "balanced", "auto", policy.TraversalOutput.LAYER_COUNTS,
        caps, {}, {}, world=2, compact_allowed=True, rank_nodes=("node-b", "node-a"))
    arms = {arm.recipe.candidate: arm}
    catalog = TraversalCatalog.freeze(request, None, None, arms, {}, portfolio=True, resources={}, context={})
    restored = TraversalCatalog.receive(catalog.wire(), replace(request, deadline=12345), context={}).plans({})[3]
    assert restored == arms and restored[arm.recipe.candidate].recipe.evidence() == arm.recipe.evidence()
    with pytest.raises(ValueError, match="REQUEST_BINDING"):
        TraversalCatalog.receive(catalog.wire(), replace(request, rank_nodes=("node-a", "node-b")), context={})


@pytest.mark.parametrize("bad", ["width", "source", "digest", "program-bytes", "missing-program-bytes"])
def test_native_plan_consumer_refuses_wrong_resident_sizing_before_workers(tmp_path, monkeypatch, bad):
    from multigpubfs import distributed_launch

    _, proof = _proof()
    admission = _admission(proof)
    if bad == "width":
        admission["rank_plans"][1]["elements"] = proof["original_elements"]
    elif bad == "source":
        admission["rank_plans"][1]["resident_state"]["source_elements"] += 1
    elif bad == "program-bytes":
        admission["rank_plans"][1]["generator_bytes"] -= 1
    elif bad == "missing-program-bytes":
        admission["rank_plans"][1].pop("generator_bytes")
    else:
        admission["affine_packed"] = dict(proof, program_digest="0" * 64)
    monkeypatch.setattr(distributed_launch, "native_query", lambda *_args, **_kwargs:
        SimpleNamespace(returncode=0, stdout=packed.canonical(admission)))
    with pytest.raises(RuntimeError, match="AFFINE_PACKED_ADMISSION"):
        distributed_launch._execution_graph_plan("native", {packed.PACKED_AFFINE_EXPECTED_ENV: proof["program_digest"]},
            tmp_path / "source.json", tmp_path,
            [dict(device=7, additional_reserve_bytes=0), dict(device=3, additional_reserve_bytes=0)], 1)


@pytest.mark.parametrize("bad", [None, "second-rank", "source-width", "output", "archive"])
def test_actual_launch_requires_every_rank_generation_equality_and_source_output(tmp_path, monkeypatch, bad):
    from multigpubfs import distributed_launch, launch, size_profiles

    graph, proof = _proof()
    env = {packed.PACKED_AFFINE_ENV: "matrix", packed.PACKED_AFFINE_EXPECTED_ENV: proof["program_digest"],
           "MGBFS_SEGMENT_PACKET_CONTROL_ADDR": "127.0.0.1:10000"}
    archive = bad == "archive"
    features = _features()
    if archive:
        features.update({packed.PACKED_AFFINE_ARCHIVE_ABI: True, "graph_save_all_states_v1": True})
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr("multigpubfs.cluster.current_cluster", lambda: object())
    monkeypatch.setattr(launch, "native_runtime", lambda *_args, **_kwargs: ("native", env.copy()))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_args: features)
    monkeypatch.setattr("multigpubfs.native_distribution.runtime_identity", lambda *_args: {})
    monkeypatch.setattr(size_profiles, "save_online_profiles", lambda *_args: None)

    def external(actual, output, **settings):
        assert actual.digest() == graph.digest() and actual.state_elements == 2
        assert settings["native_env"][packed.PACKED_AFFINE_EXPECTED_ENV] == proof["program_digest"]
        report = _report(proof, archive=archive)
        report["backend"] = "EXPERIMENTAL_SEGMENTED24"
        other = report["segment_memory_by_rank"][1]
        if bad == "second-rank":
            other.pop("affine_packed_execution")
        elif bad == "source-width":
            other["affine_packed_execution"]["source_elements"] = 1
        elif bad == "output":
            other["affine_packed_execution"]["original_output"] = "cpu-relay"
        elif bad == "archive":
            other["affine_packed_execution"].pop("archive_output")
        output.mkdir()
        return report

    monkeypatch.setattr(distributed_launch, "run_external", external)
    options = dict(backend="generic", memory_backend="segmented24", segment_strategy="batch",
                   shards=1, autotune=False, _native_env=env, save_all_states=archive)
    if bad:
        with pytest.raises(RuntimeError, match="AFFINE_PACKED_EXECUTION_RECEIPT_MISMATCH"):
            launch.run_graph(graph, tmp_path / "result", **options)
    else:
        assert launch.run_graph(graph, tmp_path / "result", **options)["backend"] == "EXPERIMENTAL_SEGMENTED24"


def test_selection_does_not_confuse_hash_coordinate_proof_with_measured_dense_rank():
    from multigpubfs.execution_selection import confirms_execution

    graph, proof = _proof()
    recipe = packed.PackedAffineHashRecipe("matrix", packed.canonical(proof))
    selection = dict(selected=recipe.candidate, status="ADMISSION_ONLY_UNVERIFIED",
                     hash_coordinate_recipes={recipe.candidate: recipe.evidence()})
    report = _report(proof)
    assert not confirms_execution(selection, report)  # No measured performance/prefix claim.
    assert selection["production_affine_packed_confirmed"] is True
    assert "production_direct_rank_confirmed" not in selection
    report["segment_memory_by_rank"][1]["affine_packed_execution"]["equality"] = "fingerprint"
    assert not confirms_execution(selection, report)
    assert selection["production_affine_packed_confirmed"] is False


def _packed_recovery_arms(budget=64 << 20, *, archive=False):
    graph = _matrix()
    caps = _features()
    if archive:
        caps.update({packed.PACKED_AFFINE_ARCHIVE_ABI: True, 'graph_save_all_states_v1': True,
                     'graph_profile_state_archive_v1': True})
    packed_arm = policy.automatic_packed_affine_hash(
        graph, "maxmemory", caps, {}, {}, lambda: [dict(free_bytes=1 << 30)] * 2,
        adapter="matrix", compact_allowed=True, save_all_states=archive)
    baseline = policy.TraversalMemory("segmented24", "batch", "ordinary", {})
    arms = policy.compile_traversal_arms(
        graph, "maxmemory", baseline, lambda _: baseline, caps, {}, balanced_key="current",
        automatic=True, compact_allowed=True, save_all_states=archive, world=2,
        host_budget=lambda: budget, coordinate_arms=(packed_arm,))
    assert packed.PACKED_AFFINE_MAPPED_ARMS.isdisjoint(arms)
    return arms


def test_local_joint_archive_checks_worker_and_node_budget_before_binding(monkeypatch):
    from multigpubfs import generic_session
    from multigpubfs.production_selection import resident_archive_choice, warm_capacity_proposal

    arms = _packed_recovery_arms(archive=True)
    names = ["hash_affine_packed_matrix", "hash_index_mapped"]
    configs = {name: arms[name] for name in names}
    admitted = dict.fromkeys(names, True)
    inventory = [dict(nccl_warmed=True, free_bytes=510 << 20, additional_reserve_bytes=256 << 20,
                      cold_additional_reserve_bytes=2048 << 20)] * 2
    proposal = warm_capacity_proposal(configs, inventory, save_all_states=True, env={}, snapshot_budget=128 << 20)
    key = proposal[0].recipe.candidate
    live = [dict(row, free_bytes=600 << 20) for row in inventory]
    available = 64 << 20
    active = False
    monkeypatch.setattr(generic_session, "owner_pilot_selection", lambda *args: active)

    def choose():
        return resident_archive_choice(configs, admitted, live, names, {}, {}, native="native",
                                       devices=(0, 1), prepare={key: dict}, proposal=proposal,
                                       host_budget=lambda *, ceiling: min(available, ceiling))

    assert choose() is None
    available = 128 << 20
    assert choose() is None and key not in configs and key not in admitted
    active = True
    available = 64 << 20
    assert choose() is None
    available = 128 << 20
    choice = choose()
    assert choice["selected"] == key and configs[key] == proposal[0]
    assert choice["evidence"]["risk_by_rank"][0]["free_bytes"] == 600 << 20


def test_warm_capacity_replan_requires_headroom_evidence_and_fresh_operand_admission():
    from multigpubfs.production_selection import select_native_plan, warm_capacity_proposal

    arms = _packed_recovery_arms()
    inventory = [dict(nccl_warmed=True, free_bytes=1280 << 20, additional_reserve_bytes=256 << 20,
                      cold_additional_reserve_bytes=2048 << 20)] * 2
    proposal = warm_capacity_proposal(arms, inventory, save_all_states=False, env={})
    assert proposal and proposal[0].recipe.mapped_index
    assert not warm_capacity_proposal(arms, [dict(row, nccl_warmed=False) for row in inventory],
                                      save_all_states=False, env={})
    assert not warm_capacity_proposal(arms, [dict(row, free_bytes=3 << 30) for row in inventory],
                                      save_all_states=False, env={})
    source = proposal[1]["source"]
    for allow in (False, True):
        choice = dict(status="INCONCLUSIVE", selected="current", candidates=list(arms),
                      attempts=[dict(candidate=k, admission="GENERIC_DISTRIBUTED_HEADROOM")
                                for k in ("current", source)])
        admitted = dict.fromkeys(arms, True)
        admitted[source] = allow
        plans = dict(arms)
        selected = select_native_plan(choice, admitted, plans, "maxmemory", warm_proposal=proposal)
        assert selected == (proposal[0].recipe.candidate if allow else "hash_index_mapped")
        assert selected in choice["candidates"] and admitted[selected]
        if allow:
            assert choice["pilot_capacity_replan"]["warm_placement"]["risk_by_rank"][0][
                "cold_reserve_shortfall_bytes"] == 768 << 20


def test_maxmemory_packed_recovery_keeps_exact_matrix_keys_and_requires_real_mapped_snapshots():
    from multigpubfs.capacity_recovery import recovery_selection
    from multigpubfs.execution_selection import confirms_execution

    budget = 64 << 20
    arms = _packed_recovery_arms(budget)
    source, mapped = arms["hash_affine_packed_matrix"], arms["hash_index_mapped"]
    assert source.memory.workers.hash_index_host_bytes == "0"
    combine = policy.mapped_packed_affine_recovery
    assert combine(source, mapped, save_all_states=True) is None
    assert combine(source, arms["hash_index_hybrid"], save_all_states=False) is None
    assert combine(replace(source, preset="balanced"), mapped, save_all_states=False) is None
    recovered = combine(source, mapped, save_all_states=False)
    key = recovered.recipe.candidate
    assert key == "hash_affine_packed_matrix_mapped" and key in packed.PACKED_AFFINE_MAPPED_ARMS
    options, env = recovered.memory.compile_launch({})
    original_options, original_env = source.memory.compile_launch({})
    assert options == original_options == {"shards": 1, "transport": "compact"}
    assert env == dict(original_env, MGBFS_SEGMENT_HASH_HOST_BYTES=str(budget),
                       MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES="0")
    assert recovered.recipe.certificate == source.recipe.certificate
    selection = recovery_selection({}, key, recovered)
    report = _report(source.recipe.certificate)
    for row in report["segment_memory_by_rank"]:
        row.update(hash_snapshot_mapped_host_installations=0, hash_snapshot_mapped_peak_bytes=1024)
    # Mapped scratch by itself provides no evidence of a mapped index.
    assert not confirms_execution(selection, report)
    assert selection["production_affine_packed_confirmed"] is True
    assert selection["production_mapped_hash_index_installations_by_rank"] is None
    report["segment_memory_by_rank"][0]["hash_snapshot_mapped_host_installations"] = 2
    confirms_execution(selection, report)
    assert selection["production_mapped_hash_index_installations_by_rank"] == [2, 0]
    assert selection["speed_status"] == "UNVERIFIED"
    report["segment_memory_by_rank"][1]["affine_packed_execution"]["equality"] = "fingerprint"
    assert not confirms_execution(selection, report)
    assert selection["production_affine_packed_confirmed"] is False
    assert selection["production_mapped_hash_index_installations_by_rank"] == [2, 0]


@pytest.mark.parametrize("first", ["hash_affine_packed_matrix", "hash_index_mapped", "current"])
def test_packed_mapped_is_only_proposed_for_live_readmission_after_vram_stop(first):
    from multigpubfs.capacity_recovery import recovery_portfolio

    key = "hash_affine_packed_matrix_mapped"
    arms = _packed_recovery_arms()
    admitted = dict.fromkeys(arms, True)
    detail = dict(reason="hash_lookup_series_limit", completed_depth=1)
    report = dict(status="INCOMPLETE", reason="RESOURCE_10", layer_sizes=[1, 1],
                  segment_memory_by_rank=[dict(resource_detail=detail)])

    def choices(**env):
        return recovery_portfolio(report, dict(selected=first), arms, admitted, save_all_states=False,
                                  generators=2, env=env)[0]

    assert key not in choices()
    detail["reason"] = "segment_budget"
    assert key not in choices(MGBFS_SEGMENT_HASH_INDEX_VRAM_BYTES="1024")
    admitted["hash_index_mapped"] = False
    assert key not in choices() and key not in arms
    admitted["hash_index_mapped"] = True
    pending = choices()
    assert pending.count(key) == 1 and first not in pending
    assert key not in admitted
    assert arms[key].recipe.mapped_index
    assert arms[key].memory.workers.affine_packed == "matrix"
    if first == "current":
        assert pending.index(key) > max(pending.index("hash_affine_packed_matrix"),
                                        pending.index("hash_index_mapped"))
    else:
        assert pending[0] == key


@pytest.mark.parametrize("archive,direct", [(False, False), (True, False), (True, True)])
def test_packed_mapped_recovery_profile_needs_both_live_inputs_and_both_physical_proofs(archive, direct):
    from multigpubfs.capacity_recovery import annotate_recovery, attempt_record, recovery_selection
    from multigpubfs.execution_selection import confirms_execution
    from multigpubfs.recovery_profile import recovery_arm, recovery_profile

    graph = _matrix()
    arms = _packed_recovery_arms(archive=archive)
    source, mapped = "hash_affine_packed_matrix", "hash_index_mapped"
    arm = policy.mapped_packed_affine_recovery(arms[source], arms[mapped], save_all_states=archive)
    key = arm.recipe.candidate
    selection = recovery_selection({}, key, arm)
    report = dict(_report(arm.recipe.certificate, archive=archive), world=2, graph_digest=graph.digest(),
                  backend="EXPERIMENTAL_SEGMENTED24", segment_strategy="batch",
                  reason="FRONTIER_EXHAUSTED", layer_sizes=[1, 1, 2, 3, 1],
                  owner_cuts=[0, 1 << 31, 1 << 32],
                  rank_plans=[dict(world=2, capacity=256, shards=1, batch=16, queue_capacity=64,
                                   state_bytes=1, history_algorithm="HASH") for _ in range(2)])
    if archive:
        selection["requested_result_contract"] = "STATE_ARCHIVE"
        report["state_archive"] = dict(archive_status="COMPLETE", completed_through_depth=4,
            graph_digest=graph.digest(), state_encoding="signed_int64_le_vectors",
            layer_sizes=report["layer_sizes"], state_width=graph.state_elements)
        for plan in report["rank_plans"]:
            plan.update(_admission(arm.recipe.certificate)["plan"])
    rows = report["segment_memory_by_rank"]
    for row in rows:
        row.update(admitted_batch=16, actual_queue_capacity=64, segment_strategy="batch",
                   resident_codec="packed", hash_snapshot_mapped_host_installations=0)
    first = dict(candidate=source, status="INCOMPLETE", capacity_stop="SEGMENT_MEMORY_BUDGET",
                 completed_depth=2, states=4)
    if direct:
        from multigpubfs.production_selection import warm_archive_choice, warm_capacity_proposal

        inventory = [dict(nccl_warmed=True, free_bytes=510 << 20, additional_reserve_bytes=256 << 20,
                          cold_additional_reserve_bytes=2048 << 20)] * 2
        proposal = warm_capacity_proposal(arms, inventory, save_all_states=True, env={}, snapshot_budget=128 << 20)
        catalog = {k: arms[k] for k in (source, mapped)}
        choice = warm_archive_choice(catalog, dict.fromkeys(catalog, True), inventory, list(catalog),
                                     {}, {}, admitted_joint=proposal)
        selection = dict(choice["evidence"], requested_result_contract="STATE_ARCHIVE")
        assert choice["selected"] == key and not selection["attempts"]
        arm = catalog[key]
        for row in rows:
            row["hash_index_mapped_host_limit_bytes"] = 128 << 20
    else:
        annotate_recovery(report, [first, attempt_record(key, report)]).update(selected=key)

    def save():
        return recovery_profile(graph, report, selection, {**arms, key: arm}, preset="maxmemory",
                                save_all_states=archive, pressure=((1000, 20, True, 950),) * 2)

    assert save() is None
    rows[1]["hash_snapshot_mapped_host_installations"] = 2
    profile = json.loads(json.dumps(save()))
    admitted = dict.fromkeys(arms, True)
    replay = dict(world=2, env={}, cluster_budget=128 << 20) if direct else {}
    assert recovery_arm(profile, arms, admitted, save_all_states=archive, **replay) == arm
    if direct:
        assert recovery_arm(profile, arms, admitted, save_all_states=True, world=2,
                            env={}, cluster_budget=64 << 20) is None
    assert recovery_arm(profile, _packed_recovery_arms(32 << 20, archive=archive), admitted, save_all_states=archive) is None
    for dependency in (source, mapped):
        assert recovery_arm(profile, arms, {**admitted, dependency: False}, save_all_states=archive) is None
    warm = dict(deepcopy(profile["evidence"]), reused=True, recovery_profile=profile)
    report.pop("capacity_recovery", None)
    assert confirms_execution(warm, report) and warm["speed_status"] == "UNVERIFIED"
    rows[1]["hash_snapshot_mapped_host_installations"] = 0
    assert not confirms_execution(warm, report)
    assert not warm["production_recovery_confirmed"] and warm["production_affine_packed_confirmed"]
    rows[1]["hash_snapshot_mapped_host_installations"] = 2
    rows[0]["affine_packed_execution"]["equality"] = "fingerprint"
    assert not confirms_execution(warm, report) and not warm["production_affine_packed_confirmed"]


@pytest.mark.parametrize("bad", [None, "codec", "output"])
def test_selected_pilot_binds_identity_without_requiring_equal_route_launch_counts(bad):
    from multigpubfs.execution_selection import _bind_selected_pilot, confirms_execution

    _, proof = _proof()
    recipe = packed.PackedAffineHashRecipe("matrix", packed.canonical(proof))
    pilot = dict(_report(proof, route_launches=(1, 0)), status="INCOMPLETE", layer_sizes=[1, 1])
    selection = dict(selected=recipe.candidate, status="MEASURED", scope="MATCHED_PREFIX",
        matched_layer_sizes=[1, 1], hash_coordinate_recipes={recipe.candidate: recipe.evidence()})
    _bind_selected_pilot(selection, {"affine_packed": packed.execution_evidence(pilot, proof)})
    production = _report(proof, route_launches=(17, 0))
    other = production["segment_memory_by_rank"][1]["affine_packed_execution"]
    if bad == "codec":
        other["generation"] = "cuda-materialized-original-state"
    elif bad == "output":
        other["original_output"] = "cpu-relay"
    assert confirms_execution(selection, production) is (bad is None)
    assert selection["production_affine_packed_confirmed"] is (bad is None)
    assert "route_launches" not in selection["selected_affine_packed"]["shape"][0]
    assert [rank["affine_packed_execution"]["route_launches"]
            for rank in production["segment_memory_by_rank"]] == [17, 0]


@pytest.mark.parametrize("counter", [None, -1, True, 1 << 64])
def test_packed_execution_requires_real_u64_route_counters(counter):
    _, proof = _proof()
    assert packed.execution_evidence(_report(proof, route_launches=(1, counter)), proof) is None


@pytest.mark.parametrize("status", ["COMPLETE", "INCOMPLETE"])
def test_zero_work_and_canceled_prefix_allow_zero_route_counters(status):
    _, proof = _proof()
    report = dict(_report(proof, route_launches=(0, 0)), status=status, layer_sizes=[1])
    assert packed.execution_evidence(report, proof) is not None
    report["layer_sizes"].append(1)
    assert packed.execution_evidence(report, proof) is None


def test_packed_modular_box_requires_the_cuda_residue_validator():
    q = 15_900_003
    graph = GraphDefinition.matrix(4, 1, [
        ([5, 0, -6, 1+2*b, 4*b, 4, -4*b, b*b, 3, 0, -4, 1+b, 0, 0, 0, 1], q)
        for b in (0, 5)], [0, 0, 0, 1])
    features = _features()
    for enabled in (False, True):
        if enabled:
            features[packed.PACKED_RESIDUE_ABI] = True
        diagnostics = {}
        arms = policy.automatic_coordinate_arms(graph, "maxmemory", features, {}, {},
            lambda: [dict(device=i, free_bytes=510 << 20) for i in (0, 1)],
            compact_allowed=True, diagnostics=diagnostics, deadline=monotonic() + 30)
        name = "hash_affine_packed_matrix-residue"
        plans = [a.recipe for a in arms if isinstance(a.recipe, packed.PackedAffineHashRecipe)
                 and a.recipe.candidate == name]
        if not enabled:
            assert not plans and diagnostics[name]["reason"] == "AFFINE_PACKED_NATIVE_ABI_UNAVAILABLE"
            continue
        plan, = plans
        assert plan.certificate["key_bytes"] == 9
        assert plan.certificate["pivot_columns"] == [0, 1, 2]
        assert not plan.certificate["full_reachable_orbit_certified"]
        from multigpubfs.traversal_catalog import TraversalCatalog
        request = policy.TraversalRequest.build(graph, "maxmemory", "auto", policy.TraversalOutput.LAYER_COUNTS,
            features, {}, {}, world=2, compact_allowed=True, rank_nodes=("a", "b"))
        chosen = {name: next(a for a in arms if a.recipe == plan)}
        catalog = TraversalCatalog.freeze(request, None, None, chosen, {}, portfolio=True, resources={}, context={})
        assert TraversalCatalog.receive(catalog.wire(), request, context={}).plans({})[3] == chosen


@pytest.mark.parametrize("prime", [2, 3])
def test_left_action_proof_keeps_columns_factored(monkeypatch, prime):
    from multigpubfs.affine_coordinates import _LeftMap, _identity
    from multigpubfs.physical_coordinates import certify_affine_basis

    def forbidden(*args):
        pytest.fail("materialized an ambient Kronecker row")

    monkeypatch.setattr(_LeftMap, "__getitem__", forbidden)
    graph = _wide_structural_matrix(prime)
    source = compile_matrix_coordinates(graph, precompress=False, maximum_dimension=graph.state_elements)
    assert source.domain == prime
    proved = certify_affine_basis(source, _identity(len(source.basis)))
    assert proved.M == source.M and proved.c == source.c
    for j in range(graph.generator_count):
        state = graph.successor(graph.start, j)
        assert source.decode_digits(source.encode_digits(state)) == tuple(state)
        assert source.encode_digits(state) == source.c[j]


def test_native_program_exact_byte_boundary_and_duplicate_labels():
    # All repeated labels are physically generated; the runtime stores one
    # sparse delta row per label, even when their action is identical.
    # ABI formula in this actual one-digit one-output case: 216 + 20 G.
    limit=packed.NATIVE_PACKED_PROGRAM_LIMIT
    gmax=(limit-216)//20
    for count,allowed in ((gmax-1,True),(gmax,True),(gmax+1,False)):
        graph=GraphDefinition.matrix(1,1,[([2],3)]*count,[1])
        d={}
        arm=policy.automatic_packed_affine_hash(graph,"maxmemory",_features(),{}, {},
            lambda:[{"free_bytes":1<<30}],adapter="matrix",diagnostics=d)
        assert (arm is not None)==allowed
        assert d["native_program_bytes"]==216+20*count
        assert d["native_generator_bytes"]==216+20*count+8192+8
        if not allowed:
            assert d["reason"]=="AFFINE_PACKED_PROGRAM_LIMIT" and d["supported_program_bytes"]==limit
        else:
            assert packed.native_program_geometry(arm.recipe.certificate)["transition_nnz"]==count


def test_native_program_geometry_charges_physical_decoders_not_hull_rank():
    from multigpubfs.matrix_native_bridge import CAPABILITY,compile_matrix_structural_bridge
    graph=_wide_structural_matrix(3)
    bridge=compile_matrix_structural_bridge(graph,{CAPABILITY:True},require_dense_domain=False)
    proof=packed.certificate(graph,bridge.coordinates,bridge=bridge)
    d=packed.native_program_geometry(proof)
    assert d["decode_nnz"]==200 and d["transition_nnz"]==0 and d["table_entries"]==0
    assert d["native_program_bytes"]==11428 and d["native_generator_bytes"]==3288236
    compact=packed.native_program_geometry(proof,shared_output=True)
    assert compact["native_program_bytes"]==11428 and compact["output_chunk_rows"]==40
    assert compact["native_generator_bytes"]==139436
    # Cyclic physical output: one length-3 phase factor and one fixed slot.
    graph=GraphDefinition.permutation([[1,2,0,3],[2,0,1,3]],[0,1,2,99])
    coordinates=compile_cyclic_phase_coordinates(graph)
    d=packed.native_program_geometry(packed.certificate(graph,coordinates))
    assert (d["decode_nnz"],d["table_entries"],d["native_program_bytes"])==(3,10,408)
    # Alphabet codec copies its complete table even for a fixed output.
    graph=GraphDefinition.permutation([[1,2,0,3],[0,2,1,3]],[0,1,2,5])
    coordinates=compile_permutation_coordinates(graph)
    d=packed.native_program_geometry(packed.certificate(graph,coordinates))
    assert (d["decode_nnz"],d["table_entries"],d["native_program_bytes"])==(4,16,528)


def test_proven_program_overflow_does_not_copy_or_hash_wire_certificate(monkeypatch):
    count=(packed.NATIVE_PACKED_PROGRAM_LIMIT-216)//20+1
    graph=GraphDefinition.matrix(1,1,[([2],3)]*count,[1])
    def forbidden(*args,**kwargs):
        pytest.fail("an excluded program must not serialize its wire certificate")
    monkeypatch.setattr(packed,"certificate",forbidden)
    d={}
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",_features(),{}, {},
        lambda:[{"free_bytes":1<<30}],adapter="matrix",diagnostics=d) is None
    assert d["reason"]=="AFFINE_PACKED_PROGRAM_LIMIT" and d["native_program_bytes"]==65556


def test_dynamic_program_negotiation_requires_actual_native_storage_receipt():
    count=(packed.NATIVE_PACKED_PROGRAM_LIMIT-216)//20+1
    graph=GraphDefinition.matrix(1,1,[([2],3)]*count,[1]);legacy=_features()
    dynamic={**legacy,packed.PACKED_DYNAMIC_PROGRAM_ABI:True,packed.PACKED_MAX_PROGRAM_BYTES:0}
    d={}
    arm=policy.automatic_packed_affine_hash(graph,"maxmemory",dynamic,{}, {},
        lambda:[{"free_bytes":1<<30}],adapter="matrix",diagnostics=d)
    assert arm is not None and d["native_program_bytes"]==65556
    proof=arm.recipe.certificate;admission=_admission(proof)
    with pytest.raises(RuntimeError,match="PROGRAM_STORAGE_MISMATCH"):
        packed.check_admission(admission,proof)
    admission["affine_packed_storage"]=dict(allocation_policy="live-host-and-native-vram-v1",
        program_bytes=d["native_program_bytes"],generator_bytes=d["native_generator_bytes"])
    packed.check_admission(admission,proof)
    admission["affine_packed_storage"]["program_bytes"]-=1
    with pytest.raises(RuntimeError,match="PROGRAM_STORAGE_MISMATCH"):
        packed.check_admission(admission,proof)
    # New large allocation is not assumed possible on a weak rank. The
    # per-rank immutable generator charge is a necessary physical floor.
    refusal={}
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",dynamic,{}, {},
        lambda:[{"free_bytes":d["native_generator_bytes"]-1}],adapter="matrix",diagnostics=refusal) is None
    assert refusal["reason"]=="AFFINE_PACKED_PROGRAM_DEVICE_MEMORY"
    # Old peer and advertised finite limits are not silently upgraded.
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",legacy,{}, {},
        lambda:[{"free_bytes":1<<30}],adapter="matrix") is None
    finite={**dynamic,packed.PACKED_MAX_PROGRAM_BYTES:65536}
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",finite,{}, {},
        lambda:[{"free_bytes":1<<30}],adapter="matrix") is None


def test_packed_limits_intersect_numeric_worker_constraints():
    key,rank,program=packed.PACKED_MAX_KEY_BYTES,packed.PACKED_MAX_RANK_DIGITS,packed.PACKED_MAX_PROGRAM_BYTES
    dynamic={key:24,rank:256,program:0}
    assert packed.intersect_packed_limit_records([dynamic,dynamic],dynamic=True)==dynamic
    assert packed.intersect_packed_limit_records([dynamic,{}],dynamic=False)[program]==65536
    assert packed.intersect_packed_limit_records([dynamic,{key:16,rank:100,program:80000}],dynamic=True)=={key:16,rank:100,program:80000}
    assert packed.packed_native_limits({packed.PACKED_DYNAMIC_PROGRAM_ABI:True,program:0})==(24,256,None)


def test_shared_output_tables_recover_admission_without_changing_wire_proof():
    # The exact same periodic physical alphabet has two repeat copies.
    # Every output row is a view; none need its own period-length array.
    p=97;n=2*p
    graph=GraphDefinition.permutation([[(i+1)%n for i in range(n)]+[n]],list(range(p))*2+[-999])
    coords=compile_cyclic_phase_coordinates(graph)
    assert coords.prime==p
    proof=packed.certificate(graph,coords)
    old=packed.native_program_geometry(proof);new=packed.native_program_geometry(proof,shared_output=True)
    assert old["table_entries"]==n*p+1 and new["table_entries"]==2*p
    assert new["native_program_bytes"]<packed.NATIVE_PACKED_PROGRAM_LIMIT<old["native_program_bytes"]
    assert new["output_chunk_rows"]==84
    assert new["native_generator_bytes"]==new["native_program_bytes"]+195*8*84+8
    assert packed.native_geometry_for_coordinates(graph,coords,shared_output=True)==new
    caps=_features();d={}
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},
        lambda:[dict(free_bytes=1<<30)],adapter="cyclic",diagnostics=d) is None
    assert d["reason"]=="AFFINE_PACKED_PROGRAM_LIMIT"
    caps=dict(caps,**{packed.PACKED_SHARED_OUTPUT_ABI:True});d={}
    arm=policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},
        lambda:[dict(free_bytes=1<<30)],adapter="cyclic",diagnostics=d)
    assert arm is not None and arm.recipe.certificate==proof
    admission=_admission(proof)
    for row in [admission["plan"],*admission["rank_plans"]]:row["generator_bytes"]=new["native_generator_bytes"]
    admission["affine_packed_storage"]=dict(allocation_policy=packed.PACKED_STORAGE_SHARED,
        program_bytes=new["native_program_bytes"],generator_bytes=new["native_generator_bytes"],
        output_chunk_rows=new["output_chunk_rows"])
    assert packed.check_admission(admission,proof)==new
    admission["affine_packed_storage"]["allocation_policy"]=packed.PACKED_STORAGE_LEGACY
    with pytest.raises(RuntimeError,match="PROGRAM_STORAGE_MISMATCH"):
        packed.check_admission(admission,proof)


def test_shared_alphabet_is_single_exact_native_buffer():
    g=GraphDefinition.permutation([[1,2,0,3],[0,2,1,3]],[0,1,2,5])
    c=compile_permutation_coordinates(g);proof=packed.certificate(g,c)
    old=packed.native_program_geometry(proof);new=packed.native_program_geometry(proof,shared_output=True)
    assert new["table_entries"]==4 and old["table_entries"]==16
    assert old["native_program_bytes"]-new["native_program_bytes"]==96
    assert new==packed.native_geometry_for_coordinates(g,c,shared_output=True)


def test_rolling_history_proof_is_bound_to_actual_rank_banks_and_agreement():
    _,proof=_proof()
    evidence="packed-affine-hull-inverse-closed-v1"
    admission=_admission(proof);admission["affine_packed_history_proof"]=evidence
    for row in [admission["plan"],*admission["rank_plans"]]:row["history_layers"]=3
    assert packed.check_admission(admission,proof)
    admission["rank_plans"][1]["history_layers"]=1
    with pytest.raises(RuntimeError,match="HISTORY_PROOF_MISMATCH"):
        packed.check_admission(admission,proof)
    report=_report(proof)
    for rank in report["segment_memory_by_rank"]:
        rank["banks"]=3;rank["affine_packed_execution"]["rolling_history_proof"]=evidence
    accepted=packed.execution_evidence(report,proof)
    assert accepted is not None
    assert all(row["rolling_history_proof"]==evidence for row in accepted["shape"])
    report["segment_memory_by_rank"][1]["banks"]=1
    assert packed.execution_evidence(report,proof) is None
    report["segment_memory_by_rank"][1]["banks"]=3
    report["segment_memory_by_rank"][1]["affine_packed_execution"]["rolling_history_proof"]="physical-inverse-closed"
    assert packed.execution_evidence(report,proof) is None


def test_positive_return_history_binds_retired_pages_to_actual_packed_program():
    _,proof=_proof();report=_report(proof)
    for rank in report["segment_memory_by_rank"]:
        rank["banks"]=1
        rank["return_radius_history"]=dict(retired_rows=7,all_time_distinct_rows=20,certificate=dict(
            model="positive-return-packed-translation-ring-v1",
            packed_program_digest=proof["program_digest"],radius=2,per_distinct_label_bounds=[1,2]))
    assert packed.execution_evidence(report,proof) is not None
    certificate=report["segment_memory_by_rank"][0]["return_radius_history"]["certificate"]
    certificate["radius"]=None
    assert packed.execution_evidence(report,proof) is None
    certificate["radius"]=2;certificate["packed_program_digest"]="a"*64
    assert packed.execution_evidence(report,proof) is None
    certificate["packed_program_digest"]=proof["program_digest"]
    certificate["per_distinct_label_bounds"]=[1,3]
    assert packed.execution_evidence(report,proof) is None


def test_reduced_packed_recovers_legacy_program_cap_and_preserves_original_labels():
    count=(packed.NATIVE_PACKED_PROGRAM_LIMIT-216)//20+1
    graph=GraphDefinition.matrix(1,1,[([2],3)]*count,[1])
    caps={**_features(),packed.PACKED_GENERATOR_REDUCTION_ABI:True,packed.PACKED_SHARED_OUTPUT_ABI:True}
    inventory=lambda:[dict(free_bytes=1<<30)]
    arm=policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},inventory,adapter="matrix")
    assert arm is not None and arm.recipe.reduced and not arm.alternatives
    proof=arm.recipe.certificate
    assert len(proof["original_generators"])==count
    assert arm.memory.workers.reduce_generators=="1"
    reduced=packed.native_program_geometry(proof,shared_output=True,reduced=True)
    assert reduced["route_labels"]==[0] and reduced["native_program_bytes"]==236
    assert packed.native_program_geometry(proof,shared_output=True)["native_program_bytes"]==65556
    admission=_admission(proof)
    for row in [admission["plan"],*admission["rank_plans"]]:
        row["resident_state"]["route_labels"]=[0]
        row["generator_bytes"]=reduced["native_generator_bytes"]
    admission["affine_packed_storage"]=dict(allocation_policy=packed.PACKED_STORAGE_SHARED,
        program_bytes=reduced["native_program_bytes"],generator_bytes=reduced["native_generator_bytes"],
        output_chunk_rows=reduced["output_chunk_rows"])
    assert packed.check_admission(admission,proof,reduced=True)==reduced
    with pytest.raises(RuntimeError,match="ROUTE_MISMATCH"):
        packed.check_admission(admission,proof,reduced=False)
    wrong=deepcopy(admission);wrong["rank_plans"][1]["resident_state"]["route_labels"]=[1]
    with pytest.raises(RuntimeError,match="RESIDENT_LAYOUT_MISMATCH"):
        packed.check_admission(wrong,proof,reduced=True)
    report=_report(proof)
    assert packed.execution_evidence(report,proof,reduced=True) is None
    for rank in report["segment_memory_by_rank"]:
        rank["affine_packed_execution"]["route_labels"]=[0]
    assert packed.execution_evidence(report,proof,reduced=True)
    assert packed.execution_evidence(report,proof,reduced=False) is None
    report["segment_memory_by_rank"][1]["affine_packed_execution"]["route_labels"]=[1]
    assert packed.execution_evidence(report,proof,reduced=True) is None


def test_ordinary_packed_generator_portfolio_shared_certificate_and_roundtrip():
    from multigpubfs.traversal_catalog import TraversalCatalog
    # Distinct ambient matrices act identically on the invariant first
    # coordinate. Identity on the invariant hull is not identity globally.
    graph=GraphDefinition.matrix(2,1,
        [([1,0,0,2],3),([2,0,0,1],3),([2,1,0,2],3),([1,2,0,1],3)],
        [1,0],generator_names=["loop","flip","other-flip","other-loop"])
    caps={**_features(),packed.PACKED_GENERATOR_REDUCTION_ABI:True,packed.PACKED_SHARED_OUTPUT_ABI:True}
    ranks=lambda:[dict(device=device,free_bytes=1<<30) for device in (7,3)]
    arm=policy.automatic_packed_affine_hash(graph,"balanced",caps,{}, {},ranks,adapter="matrix",compact_allowed=True)
    assert arm is not None and arm.recipe.reduced and len(arm.alternatives)==1
    original=arm.alternatives[0]
    assert not original.recipe.reduced and original.recipe.certificate==arm.recipe.certificate
    assert packed.reduced_route_labels(arm.recipe.certificate["move_linear"],arm.recipe.certificate["move_deltas"])==[1]
    request=policy.TraversalRequest.build(graph,"balanced","auto",policy.TraversalOutput.LAYER_COUNTS,
        caps,{}, {},world=2,compact_allowed=True,rank_nodes=("a","b"))
    arms={arm.recipe.candidate:arm,original.recipe.candidate:original}
    catalog=TraversalCatalog.freeze(request,None,None,arms,{},portfolio=True,resources={},context={})
    restored=TraversalCatalog.receive(catalog.wire(),request,context={}).plans({})[3]
    assert restored==arms
    _,env=arm.memory.compile_launch({})
    assert packed.request_digest(env,caps)==arm.recipe.certificate["program_digest"]
    del caps[packed.PACKED_GENERATOR_REDUCTION_ABI]
    with pytest.raises(RuntimeError,match="NATIVE_ABI_UNAVAILABLE"):
        packed.request_digest(env,caps)


def test_packed_future_image_is_independent_of_declined_return_radius():
    _,proof=_proof();report=_report(proof)
    for rank in report["segment_memory_by_rank"]:
        rank["banks"]=1
        rank["return_radius_history"]=dict(retired_rows=0,all_time_distinct_rows=20,retired_rows_all_methods=7,
            certificate=dict(model="positive-return-packed-affine-ring-v1",
                packed_program_digest=proof["program_digest"],radius=None,per_distinct_label_bounds=[]))
        rank["future_history"]=dict(retired_rows=7,all_time_distinct_rows=20,retired_rows_all_methods=7,
            route_labels=None,cost=dict(model="packed-homogeneous-span-v1",
                packed_program_digest=proof["program_digest"],image_retired_rows=7,
                image_retired_pages=2,completed_pages=3,cover_generation=2,cover_earliest_depth=1,
                cover_shape=[proof["rank_digits"]+1,1,proof["prime"]],cover_informative=True))
    assert packed.execution_evidence(report,proof)
    for rank in report["segment_memory_by_rank"]:
        rank["future_history"]["cost"].update(model="packed-homogeneous-image-union-v1",union_steps=2,cover_branches=3,union_payload_bytes=123)
    assert packed.execution_evidence(report,proof)
    original=deepcopy(report)
    for field,value in (("union_steps",0),("cover_branches",0),("union_payload_bytes",0),("packed_program_digest","x"*64),("cover_shape",[1,1,2]),("cover_generation",0),
                        ("image_retired_pages",4),("image_retired_rows",6),("cover_informative",False)):
        report=deepcopy(original)
        report["segment_memory_by_rank"][0]["future_history"]["cost"][field]=value
        assert packed.execution_evidence(report,proof) is None
    report=deepcopy(original)
    report["segment_memory_by_rank"][1]["return_radius_history"]["retired_rows"]=7
    assert packed.execution_evidence(report,proof) is None
    report=deepcopy(original)
    report["segment_memory_by_rank"][1]["future_history"]["route_labels"]=[0]
    assert packed.execution_evidence(report,proof) is None


def test_wide_packed_payload_uses_capability_and_exact_receipts():
    graph=_wide_key_graph()
    caps={**_features(),packed.PACKED_MAX_KEY_BYTES:1024}
    d={}
    inventory=lambda:[dict(free_bytes=1<<30)]
    assert policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},inventory,
        adapter="matrix",diagnostics=d) is None
    assert d["reason"]=="AFFINE_PACKED_KEY_BYTES_LIMIT" and d["key_bytes"]==28 and d["supported"]==24
    caps.update({packed.PACKED_WIDE_PAYLOAD_ABI:True,packed.PACKED_SHARED_OUTPUT_ABI:True})
    arm=policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},inventory,adapter="matrix")
    assert arm is not None and arm.recipe.certificate["key_bytes"]==28
    proof=arm.recipe.certificate
    assert packed.wide_key_geometry(proof)
    assert packed.packed_native_limits(caps)[:2]==(1024,256)
    record=packed.packed_limit_record(caps)
    assert packed.intersect_packed_limit_records([record,{}],dynamic=False,wide=False)[packed.PACKED_MAX_KEY_BYTES]==24
    assert packed.intersect_packed_limit_records([record,record],dynamic=False,wide=True)[packed.PACKED_MAX_KEY_BYTES]==1024
    geometry=packed.native_program_geometry(proof,shared_output=True)
    admission=_admission(proof)
    for row in [admission["plan"],*admission["rank_plans"]]:
        row.update(world=2,shards=1,compact_transport=True,generator_bytes=geometry["native_generator_bytes"])
    admission["affine_packed_storage"]=dict(allocation_policy=packed.PACKED_STORAGE_SHARED,
        program_bytes=geometry["native_program_bytes"],generator_bytes=geometry["native_generator_bytes"],
        output_chunk_rows=geometry["output_chunk_rows"],route_payload=packed.PACKED_SEPARATE_PAYLOAD,
        route_payload_bytes=28)
    assert packed.check_admission(admission,proof)==geometry
    invalid=deepcopy(admission);invalid["rank_plans"][1]["compact_transport"]=False
    with pytest.raises(RuntimeError,match="WIDE_PAYLOAD"):
        packed.check_admission(invalid,proof)
    invalid=deepcopy(admission);invalid["affine_packed_storage"]["route_payload_bytes"]=24
    with pytest.raises(RuntimeError,match="PROGRAM_STORAGE"):
        packed.check_admission(invalid,proof)
    report=_report(proof)
    assert packed.execution_evidence(report,proof) is None
    for r in report["segment_memory_by_rank"]:
        r["affine_packed_execution"].update(route_payload=packed.PACKED_SEPARATE_PAYLOAD,route_payload_bytes=28)
    assert packed.execution_evidence(report,proof)
    report["segment_memory_by_rank"][1]["affine_packed_execution"]["route_payload_bytes"]=24
    assert packed.execution_evidence(report,proof) is None


def test_changed_row_native_layout_is_selected_only_under_negotiated_smaller_geometry():
    from multigpubfs.traversal_catalog import TraversalCatalog
    r=12;q=65537;n=r+1
    ops=[]
    for i in range(r):
        a=[int(j==k or j==i and k==r) for j in range(n) for k in range(n)]
        ops.append((a,q))
    graph=GraphDefinition.matrix(n,1,ops,[0]*r+[1])
    caps={**_features(),packed.PACKED_MAX_KEY_BYTES:1024,
        packed.PACKED_WIDE_PAYLOAD_ABI:True,packed.PACKED_SHARED_OUTPUT_ABI:True}
    inventory=lambda:[dict(free_bytes=1<<30)]
    plain=policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},inventory,adapter="matrix")
    assert plain and not plain.recipe.sparse_rows
    caps[packed.PACKED_SPARSE_ROWS_ABI]=True
    d={}
    arm=policy.automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},inventory,adapter="matrix",diagnostics=d)
    assert arm and arm.recipe.sparse_rows and arm.recipe.certificate==plain.recipe.certificate
    assert len(arm.alternatives)==1 and not arm.alternatives[0].recipe.sparse_rows
    assert arm.alternatives[0].recipe.candidate==plain.recipe.candidate
    assert arm.recipe.candidate!=plain.recipe.candidate
    proof=arm.recipe.certificate
    assert d["transition_layout"]==packed.PACKED_SPARSE_ROWS_LAYOUT and d["transition_rows"]==r
    assert d["native_program_bytes"]==892 and d["proof_full_program_bytes"]==2328
    _,env=arm.memory.compile_launch({})
    assert env[packed.PACKED_SPARSE_ROWS_ENV]=="1" and packed.request_digest(env,caps)==proof["program_digest"]
    with pytest.raises(RuntimeError,match="NATIVE_ABI_UNAVAILABLE"):
        packed.request_digest(env,{k:v for k,v in caps.items() if k!=packed.PACKED_SPARSE_ROWS_ABI})
    geometry=packed.native_program_geometry(proof,shared_output=True,allow_sparse_rows=True)
    admission=_admission(proof)
    for row in [admission["plan"],*admission["rank_plans"]]:
        row.update(world=2,shards=1,compact_transport=True,generator_bytes=geometry["native_generator_bytes"])
    admission["affine_packed_storage"]=dict(allocation_policy=packed.PACKED_STORAGE_SHARED,
        program_bytes=geometry["native_program_bytes"],generator_bytes=geometry["native_generator_bytes"],
        output_chunk_rows=geometry["output_chunk_rows"],route_payload=packed.PACKED_SEPARATE_PAYLOAD,
        route_payload_bytes=26,transition_layout=packed.PACKED_SPARSE_ROWS_LAYOUT,transition_rows=r)
    assert packed.check_admission(admission,proof,sparse_rows=True)==geometry
    with pytest.raises(RuntimeError,match="TRANSITION_LAYOUT"):
        packed.check_admission(admission,proof,sparse_rows=False)
    invalid=deepcopy(admission);invalid["affine_packed_storage"]["transition_rows"]=r+1
    with pytest.raises(RuntimeError,match="PROGRAM_STORAGE"):
        packed.check_admission(invalid,proof,sparse_rows=True)
    report=_report(proof)
    for row in report["segment_memory_by_rank"]:
        row["affine_packed_execution"].update(route_payload=packed.PACKED_SEPARATE_PAYLOAD,
            route_payload_bytes=26,transition_layout=packed.PACKED_SPARSE_ROWS_LAYOUT,transition_rows=r)
    assert packed.execution_evidence(report,proof,sparse_rows=True)
    assert packed.execution_evidence(report,proof,sparse_rows=False) is None
    invalid=deepcopy(report);invalid["segment_memory_by_rank"][1]["affine_packed_execution"].pop("transition_rows")
    assert packed.execution_evidence(invalid,proof,sparse_rows=True) is None
    request=policy.TraversalRequest.build(graph,"balanced","auto",policy.TraversalOutput.LAYER_COUNTS,
        caps,{}, {},world=1,compact_allowed=False)
    # The catalog carries each candidate separately; an arm's nested
    # alternatives are flattened in the ordinary traversal catalog.
    from dataclasses import replace
    arms={v.recipe.candidate:replace(v,alternatives=()) for v in (arm,*arm.alternatives)}
    catalog=TraversalCatalog.freeze(request,None,None,arms,{},portfolio=True,resources={},context={})
    assert TraversalCatalog.receive(catalog.wire(),request,context={}).plans({})[3]==arms

    # Full changed rows plus a per-generator directory cannot repay v2's
    # additional row IDs. The ordinary selection retains the legacy route.
    one=GraphDefinition.matrix(1,1,[([2],3)],[1])
    default=policy.automatic_packed_affine_hash(one,"maxmemory",caps,{}, {},inventory,adapter="matrix")
    assert default and not default.recipe.sparse_rows
