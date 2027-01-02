from itertools import permutations
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition, _topspin


def test_packed_dihedral_survives_bounded_capacity_screen_with_reference():
    from multigpubfs.execution_selection import _screening_cohort

    plans = ["balanced_default", "ranked_dense", "capacity_default", "dihedral_dense", "dihedral_dense_3bit"]
    requests = {"dihedral_dense": {"dihedral_bits": 2, "guarded_minimum_bytes_by_rank": [200, 210]},
                "dihedral_dense_3bit": {"dihedral_bits": 3, "guarded_minimum_bytes_by_rank": [300, 310]}}
    order = _topspin.prioritize_dihedral_capacity
    scheduled = order(plans, requests, "maxmemory", {})
    assert _screening_cohort(scheduled, 3, "maxmemory") == (
        "balanced_default", "dihedral_dense", "dihedral_dense_3bit")
    assert sorted(scheduled) == sorted(plans)
    assert order(plans, requests, "balanced", {}) == plans
    assert order(plans, requests, "maxmemory", {"MGBFS_DIHEDRAL_BITS": "2"}) == plans
    assert order(plans[:-1], requests, "maxmemory", {}) == [plans[0], plans[3], *plans[1:3]]
    renamed = {"control": requests[plans[4]], "compact": requests[plans[3]]}
    assert order(["base", "control", "compact"], renamed, "maxmemory", {}) == ["base", "compact", "control"]


def test_storage_variants_share_one_antipodal_probe_and_reprice_memory(monkeypatch):
    calls = []
    monkeypatch.setattr(_topspin, "_frontier_dependency", lambda *_: (None, "cuda"))

    def probe(request, *_):
        calls.append(request["probe_abi"])
        return dict(dihedral_abi=2, dihedral_modes=16 | 32)

    monkeypatch.setattr(_topspin, "_invoke", probe)
    request = dict(n=8, start_tokens=[0, 1, 2, 3, 4, 5, 6, 6], allocated_rank_domain=20160,
                   rotation_moves=(0, 1, 2), orbit_local_generators=2)
    args = (None, None, {}, (0, 1))
    inventory = [dict(free_bytes=1 << 30)] * 2
    parent = _topspin.admit_frontier(*args, request, inventory, v2_available=True)
    variants = list(_topspin.dihedral_storage_candidates(*args, parent, inventory, 64, None))
    assert calls == [True]
    minima = {r["dihedral_bits"]: r["guarded_minimum_bytes_by_rank"] for r in [parent, *variants]}
    assert set(minima) == {2, 3, 4}
    assert minima[2] < minima[3] < minima[4]


@pytest.mark.parametrize("preset,free_gib,override,flags,expected", [
    ("balanced", 270, None, 16, 2),
    ("balanced", 500, None, 16, 3),
    ("maxmemory", 500, None, 16, 2),
    ("maxmemory", 500, None, 0, 3),
    ("balanced", 600, "4", 32, 4),
    ("balanced", 1200, "8", 64, 8),
    ("maxmemory", 270, None, 0, None),
    ("balanced", 1200, "4", 0, None),
])
def test_dihedral_width_uses_live_abi_and_packed_memory(preset, free_gib, override, flags, expected):
    request = dict(n=17, allocated_rank_domain=14_820_309_504_000, rotation_moves=(0, 1, 2),
                   orbit_local_generators=2)
    inventory = [{"free_bytes": free_gib << 30}] * 13
    env = {} if override is None else {"MGBFS_DIHEDRAL_BITS": override}

    def admit():
        return _topspin.admit_frontier(None, None, env, tuple(range(13)), request, inventory,
                                       v2_available=True, memory_preset=preset, dihedral_modes=flags)

    if expected is None:
        with pytest.raises(_topspin.FrontierUnavailable):
            admit()
        return
    plan = admit()
    assert plan["dihedral_bits"] == expected
    assert plan["owner_ends"][-1] * 34 == request["allocated_rank_domain"]
    assert max(plan["guarded_minimum_bytes_by_rank"]) <= inventory[0]["free_bytes"]


def definition(n, k):
    labels = list(range(n))
    return GraphDefinition.permutation(
        [labels[-1:] + labels[:-1], labels[:k][::-1] + labels[k:], labels[1:] + labels[:1]], labels)


@pytest.mark.parametrize("n,k,layout,domain", [
    (1, 1, "cyclic", 1), (2, 2, "cyclic", 2), (5, 5, "dihedral", 10),
    (6, 3, "alternating_parity", 72), (7, 3, "permutations", 5040),
    (9, 4, "even_permutations", 181440), (13, 2, "permutations", 6227020800),
    (16, 5, "alternating_parity", 3251404800),
])
def test_exact_rank_domain(n, k, layout, domain):
    request = _topspin.prepare(definition(n, k), None, {"topspin_frontier": "dense"})
    assert (request["k"], request["rank_layout"], request["rank_domain"]) == (k, layout, domain)
    state = _topspin._decode_ids([domain - 1], 1, list(range(n)), layout, domain)[0]
    assert sorted(state) == list(range(n))
    assert state[-1] == 0


def test_parity_partition_is_injective_and_closed_under_each_move():
    n, k = 8, 5
    request = _topspin.prepare(definition(n, k), None, {"topspin_frontier": "ring"})
    size = request["rank_domain"]
    actual = set(map(tuple, _topspin._decode_ids(list(range(size)), size, list(range(n)),
                                                request["rank_layout"], size)))
    assert len(actual) == size
    expected = {perm for perm in permutations(range(n))
                if all((pos + token) % 2 == perm[0] % 2 for pos, token in enumerate(perm))}
    assert actual == expected
    for state in actual:
        assert state[1:] + state[:1] in actual
        assert state[-1:] + state[:-1] in actual
        assert state[:k][::-1] + state[k:] in actual


def test_oversized_factorial_bitmap_rejected_explicitly():
    with pytest.raises(ValueError, match="TOPSPIN_FRONTIER_RANK_DOMAIN_TOO_LARGE"):
        _topspin.prepare(definition(14, 4), None, {"topspin_frontier": "dense"})


@pytest.mark.parametrize("n,domain", [(14, 12_700_800), (18, 65_840_947_200)])
@pytest.mark.parametrize("arena", ("three-plane", "two-bit"))
def test_explicit_parity_arena_rank_domain(n, domain, arena):
    request = _topspin.prepare(definition(n, 9), None, {
        "topspin_frontier": "dense", "topspin_arena": arena})
    assert request["rank_layout"] == "alternating_even"
    assert request["rank_domain"] == domain
    assert request["arena"] == arena
    assert _topspin._decode_ids([0], 1, list(range(n)), "alternating_even", domain) == [list(range(n))]
    state = _topspin._decode_ids([domain - 1], 1, list(range(n)), "alternating_even", domain)[0]
    assert sorted(state) == list(range(n))
    assert state[-1] == 0


def test_arena_remains_explicit():
    old = _topspin.prepare(definition(14, 9), None, {"topspin_frontier": "dense"})
    assert old["rank_layout"] == "alternating_parity"
    assert "arena" not in old
    with pytest.raises(ValueError, match="TOPSPIN_FRONTIER_UNSUPPORTED_GRAPH"):
        _topspin.prepare(definition(18, 9), None, {"topspin_frontier": "dense"})


@pytest.mark.parametrize("mode,arena,n,k,error", [
    ("dense", True, 14, 9, "INVALID_TOPSPIN_ARENA"),
    ("dense", "compact", 18, 9, "INVALID_TOPSPIN_ARENA"),
    ("ring", "two-bit", 18, 9, "TOPSPIN_ARENA_REQUIRES_DENSE_FRONTIER"),
    ("dense", "two-bit", 14, 5, "TOPSPIN_ARENA_UNSUPPORTED_GRAPH"),
])
def test_invalid_arena_requests(mode, arena, n, k, error):
    with pytest.raises(ValueError, match=error):
        _topspin.prepare(definition(n, k), None, {"topspin_frontier": mode, "topspin_arena": arena})


@pytest.mark.parametrize("older_library", [
    SimpleNamespace(mgbfs_topspin_traverse_v1=lambda *args: pytest.fail("v1 called")),
    SimpleNamespace(mgbfs_topspin_traverse_v2=lambda *args: pytest.fail("older v2 called")),
    SimpleNamespace(mgbfs_topspin_traverse_v2=lambda *args: pytest.fail("unsupported arena dispatched"),
                    mgbfs_topspin_arena_modes_v1=lambda: 4),
])
def test_explicit_arena_refuses_older_cuda_library(monkeypatch, older_library):
    monkeypatch.setattr(_topspin.ct, "CDLL", lambda _: older_library)
    request = _topspin.prepare(definition(14, 9), None, {
        "topspin_frontier": "dense", "topspin_arena": "two-bit"})
    with pytest.raises(RuntimeError, match="TOPSPIN_FRONTIER_NATIVE_ABI_UNAVAILABLE"):
        _topspin._native_call(dict(request, library="old-cuda"))


def test_session_forwards_explicit_arena(monkeypatch, tmp_path):
    from multigpubfs.api import BfsSession

    def select(self, graph, preset, output, seconds, options):
        return _topspin.prepare(graph, seconds, options)

    monkeypatch.setattr(BfsSession, "_traverse_topspin", select)
    session = BfsSession(devices=(0, 1), tune="off", output_root=tmp_path)
    request = session.bfs(definition(18, 9), native_options={
        "topspin_frontier": "dense", "topspin_arena": "two-bit"})
    assert request["arena"] == "two-bit"
    assert request["rank_domain"] == 65_840_947_200


@pytest.mark.parametrize("n,k,options,layers", [
    (13, 11, {"topspin_frontier": "ring"}, [1, 3]),
    (14, 9, {"topspin_frontier": "dense", "topspin_arena": "two-bit"}, [1, 3, 10]),
])
def test_rejects_invalid_complete_orbit(monkeypatch, tmp_path, n, k, options, layers):
    from multigpubfs import autotune

    monkeypatch.setattr(autotune, "_dependency_identity", lambda *_: {
        "resolved_dependencies": [("libmgbfs_cuda.so", "old-cuda")],
    })
    monkeypatch.setattr(_topspin, "_invoke", lambda *_: {
        "status": 0, "layers": layers, "states": sum(layers),
    })
    graph = definition(n, k)
    output = tmp_path / "traversal"
    with pytest.raises(RuntimeError, match="TOPSPIN_FRONTIER_INCOMPLETE_ROTATION_ORBIT"):
        _topspin.traverse(graph, output, None, {}, (0, 1), _topspin.prepare(graph, None, options))
    assert not output.exists()


def test_automatic_rotation_recognizes_relabeling_and_fixed_coordinates():
    n = 9
    placement = (8, 3, 11, 0, 4, 7, 5, 9, 1)
    reference = definition(n, 4)
    start = [-111] * 12
    for label, coordinate in enumerate(placement):
        start[coordinate] = -(3 * label + 2)
    generators = []
    for move in reference.action["generators"]:
        lifted = list(range(len(start)))
        for index, coordinate in enumerate(placement):
            lifted[coordinate] = placement[move[index]]
        generators.append(lifted)
    graph = GraphDefinition.permutation([generators[2], generators[1], generators[0], generators[2]], start)
    request, = _topspin.automatic_requests(graph, None, {})
    assert (request["n"], request["k"], request["rank_domain"]) == (9, 4, 181440)
    assert set(request["coordinates"]) == set(placement)
    missing_inverse = GraphDefinition.permutation(generators[1:], start)
    assert not _topspin.automatic_requests(missing_inverse, None, {})
    assert not _topspin.automatic_requests(graph, None, {"MGBFS_BITMAP_FRONTIER": "queue"})


def test_general_rotation_certificate_requires_exact_supported_actions():
    n = 10
    cycle = [*range(1, n), 0]
    jump = [*range(3, n), *range(3)]
    change = list(range(n))
    change[1], change[4] = change[4], change[1]
    graph = GraphDefinition.permutation([change, jump, cycle, change], list(range(n)))
    request, = _topspin.automatic_requests(graph, None, {})
    assert (request["rotation_shifts"], request["rank_domain"], request["rotation_full_domain"]) == (
        2, 3_628_800, True,
    )
    for original in (cycle, jump, change):
        positions = request["coordinates"]
        assert tuple(positions.index(original[position]) for position in positions) in request["rotation_moves"]
    change[1], change[4] = change[4], change[1]
    change[1], change[5] = change[5], change[1]
    uncaught_orbit = GraphDefinition.permutation([cycle, jump, change], list(range(n)))
    assert not _topspin.automatic_requests(uncaught_orbit, None, {})
    assert not _topspin.prepare(uncaught_orbit, None, {"topspin_frontier": "dense"})["rotation_full_domain"]
    repeated = GraphDefinition.permutation([cycle, jump], [0] * n)
    assert not _topspin.automatic_requests(repeated, None, {})

    n = 12
    seed = list(range(n))
    cycle, jump = seed[1:] + seed[:1], seed[3:] + seed[:3]
    first, second = seed.copy(), seed.copy()
    first[1], first[4] = first[4], first[1]
    second[0], second[4] = second[4], second[0]
    connected = GraphDefinition.permutation([cycle, jump, first, second], seed)
    request, = _topspin.automatic_requests(connected, None, {})
    assert request["rotation_full_domain"] and request["rank_domain"] == 479_001_600
    for move in (first, second):
        disconnected = GraphDefinition.permutation([cycle, jump, move], seed)
        assert not _topspin.automatic_requests(disconnected, None, {})

    seed = list(range(7))
    order = [0, 2, 1, 3, 4, 5, 6]

    def shift(offset):
        return [order[(order.index(position) + offset) % len(order)] for position in seed]

    competing_cycles = GraphDefinition.permutation([
        seed[1:] + seed[:1], shift(1), shift(2), shift(3), [1, 0, *seed[2:]],
    ], seed)
    request = _topspin.prepare(competing_cycles, None, {"topspin_frontier": "dense"})
    assert request["rotation_shifts"] == 3


def test_dihedral_rank_decodes_every_phase_without_collisions():
    labels = [-8, 1, 4, 7, 9, 19]
    moves = [[1, 0, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4], [0, 2, 1, 4, 3, 5]]
    graph = GraphDefinition.permutation(moves, labels)
    request = _topspin.prepare(graph, None, {"topspin_frontier": "dense"})
    assert request["orbit_local_generators"] == 2
    assert request["rotation_full_domain"]
    layout, domain = request["rank_layout"], request["rank_domain"]
    labels = [labels[coordinate] for coordinate in request["coordinates"]]
    assert _topspin._decode_ids([0], 1, labels, layout, domain) == [labels]
    states = _topspin._decode_ids(list(range(domain)), domain, labels, layout, domain)
    assert states == list(map(list, permutations(sorted(labels))))


def test_dihedral_owner_admission_uses_spare_vram_on_the_stronger_rank(monkeypatch):
    start = list(range(11))
    cycle = start[1:] + [0]
    reflection = [(-index) % len(start) for index in start]
    graph = GraphDefinition.permutation([cycle, reflection, [1, 0, *start[2:]]], start)
    request = _topspin.dihedral_request(graph, None)
    inventory = [{"free_bytes": 65 << 20}, {"free_bytes": 96 << 20}]
    monkeypatch.setattr(_topspin, "_frontier_dependency", lambda *_: (None, "cuda"))
    monkeypatch.setattr(_topspin, "_invoke", lambda *args: {"dihedral_abi": 1})
    with pytest.raises(_topspin.FrontierUnavailable, match="equal owner intervals"):
        _topspin.admit_frontier(graph, "native", {}, (0, 1), request, inventory)
    monkeypatch.setattr(_topspin, "_invoke", lambda *args: {"dihedral_abi": 2})
    admitted = _topspin.admit_frontier(graph, "native", {}, (0, 1), request, inventory)
    first, total = admitted["owner_ends"]
    assert 0 < first < total // 2
    assert total == request["allocated_rank_domain"] // 22
    assert all(need <= budget["free_bytes"] for need, budget in
               zip(admitted["guarded_minimum_bytes_by_rank"], inventory))


def test_native_v3_receives_and_returns_each_rank_metric(monkeypatch):
    def traverse(*arguments):
        assert list(arguments[3]) == list(range(8))
        allocated, sampled, capacity = arguments[-3:]
        assert capacity == 8
        for rank in range(capacity):
            allocated[rank] = rank + 10
            sampled[rank] = rank + 20
        arguments[7][0] = 1
        result = _topspin.ct.cast(arguments[12], _topspin.ct.POINTER(_topspin._Result)).contents
        result.layer_count = result.states = 1
        return 0

    monkeypatch.setattr(_topspin.ct, "CDLL", lambda _: SimpleNamespace(mgbfs_topspin_traverse_v3=traverse))
    request = _topspin.prepare(definition(9, 4), None, {"topspin_frontier": "dense"})
    result = _topspin._native_call(dict(request, library="cuda", devices=list(range(8))))
    assert result["allocated_bytes"] == list(range(10, 18))
    assert result["sampled_used_bytes"] == list(range(20, 28))
    assert result["layer_committed_seconds"] is None
    assert result["rank_storage"] is None


@pytest.mark.parametrize("separation,bits,certified", [(2, "packed3", False), (1, 3, True)])
def test_orbit_profile_commits_and_capacity_are_independent_of_reachability(
        monkeypatch, tmp_path, separation, bits, certified):
    # The same rank space contains both a proper orbit and the full group.
    # A cycle and its conjugates of the swap connect all positions only
    # when their separation is coprime to the cycle length.
    seed = list(range(6))
    swap = seed.copy()
    swap[0], swap[separation] = swap[separation], swap[0]
    graph = GraphDefinition.permutation([seed[1:] + seed[:1], swap], seed)
    request = dict(_topspin._rotation_actions(graph, None), pilot_layers=2, orbit_storage_bits=bits)
    assert request["rotation_full_domain"] is certified
    devices = tuple(range(7))  # force unequal intervals and partially filled final words
    rings = request["rank_domain"] // len(seed)
    ends = [(i + 1) * rings // len(devices) for i in devices]
    rows = [(b - a) * len(seed) for a, b in zip([0] + ends, ends)]
    arena = [4 * ((n + 9) // 10) if bits == "packed3" else 12 * ((n + 31) // 32) for n in rows]
    receipt = {}

    def native(*args):
        assert (args[0], args[2], args[4], args[8]) == (len(seed), _topspin._ORBIT_MODES[bits], len(devices), 2)
        assert list(args[20]) == [v for move in request["rotation_moves"] for v in move]
        assert args[21:26] == (len(request["rotation_moves"]), 0, None, None, 0)
        assert args[28] == 1
        result = args[12]._obj
        result.status, result.layer_count, result.states, result.wall_ns = 3, 2, 3, 30
        result.terminal_count = result.penultimate_count = _topspin._ABSENT
        args[7][:], args[26][:] = [1, 2], [4, 20]
        for r in devices:
            args[27][r] = _topspin._OrbitRank(ends[r], rows[r], arena[r], 3, 1 if bits == "packed3" else 3)
            args[17][r] = arena[r] + 40 + 8 * rows[r] + 4096
        return 0

    def invoke(arguments, _env):
        receipt.update(_topspin._native_call(arguments))
        return receipt

    monkeypatch.setattr(_topspin, "_frontier_dependency", lambda *_: ({"cuda_library_sha256": "fixture"}, "cuda"))
    monkeypatch.setattr(_topspin, "_invoke", invoke)
    monkeypatch.setattr(_topspin.ct, "CDLL", lambda _: SimpleNamespace(
        mgbfs_orbit_traverse_profile_v1=native,
        mgbfs_orbit_packed_modes_v1=lambda: _topspin._ORBIT_MODES["packed3"]))
    report = _topspin.traverse(graph, tmp_path / "pilot", None, {}, devices, request)
    assert report["reason"] == "PROFILE_LAYER_LIMIT" and report["layer_limit_at_commit"]
    assert report["native_stop_reason"] == "LAYER_CAPACITY_LIMIT"
    assert report["layer_sizes"] == [1, 2]
    assert report["layer_committed_seconds"] == [4e-9, 20e-9]
    assert report["bfs_seconds"] == 30e-9
    assert report["orbit_storage_capacity"] == request["rank_domain"]
    assert report["orbit_full_domain_certified"] is certified
    assert report["orbit_reachable_states"] == (request["rank_domain"] if certified else None)
    proof = report["orbit_full_domain_allocation"]
    assert proof["owner_ends"] == ends
    assert proof["state_capacity_by_rank"] == rows
    assert proof["arena_bytes_by_rank"] == arena
    assert proof["allocated_bytes_by_rank"] == report["allocated_bytes_by_device"]
    assert report["orbit_storage_slots_per_word"] == (10 if bits == "packed3" else 32)
    if not certified:
        # A sparse queue is not covered by the visited bitmap. A bad clock
        # or a missing packed word must never enter the pilot comparison.
        assert _topspin._observed_allocation(dict(request, mode="ring"), receipt, len(devices)) is None
        monkeypatch.setattr(_topspin, "_invoke", lambda *_: dict(receipt, layer_committed_seconds=[4e-9]))
        with pytest.raises(RuntimeError, match="ORBIT_INVALID_COMMIT_CLOCK"):
            _topspin.traverse(graph, tmp_path / "bad", None, {}, devices, request)
        receipt["rank_storage"][0]["arena_bytes"] -= 4
        with pytest.raises(RuntimeError, match="ORBIT_STORAGE_LAYOUT_MISMATCH"):
            _topspin._observed_allocation(request, receipt, len(devices))


def test_dense_orbit_preset_orders_storage_candidates():
    request = {"mode": "dense", "rotation_moves": ((1, 2, 0),)}
    assert list(_topspin.storage_candidates([request], "balanced", {})) == [
        request, dict(request, orbit_storage_bits=2),
    ]
    assert list(_topspin.storage_candidates([request], "maxmemory", {})) == [
        dict(request, orbit_storage_bits=2), request,
    ]
    assert list(_topspin.storage_candidates([request], "maxmemory", {"MGBFS_ORBIT_BITS": "4"})) == [request]

def test_rotation_candidate_does_not_require_a_majority_of_local_generators():
    n = 9
    cycle = [*range(1, n), 0]
    adjacent = list(range(n))
    adjacent[0], adjacent[1] = adjacent[1], adjacent[0]
    distant = list(range(n))
    distant[0], distant[2] = distant[2], distant[0]
    graph = GraphDefinition.permutation([distant, cycle, adjacent], list(range(n)), name="unseen")
    request, = _topspin.automatic_requests(graph, None, {})
    assert request["rotation_full_domain"]
    assert request["rotation_shifts"] == 1
    assert len(request["rotation_moves"]) == 3

def test_coordinate_compiler_keeps_distinct_cycle_bases():
    n = 7
    cycle = [*range(1, n), 0]
    jump = [*range(3, n), *range(3)]
    adjacent = [1, 0, *range(2, n)]
    graph = GraphDefinition.permutation([cycle, jump, adjacent], list(range(n)))
    plans = _topspin.automatic_requests(graph, None, {}, explore_coordinates=True)
    assert {plan["rotation_adjacent_moves"] for plan in plans} == {0, 1}
    assert all(plan["rotation_full_domain"] for plan in plans)


def test_product_coordinate_program_only_steps_affected_multisets():
    from multigpubfs.memory_admission import bitmap_domain
    from multigpubfs.permutation_coordinates import PermutationCoordinates

    moves = [[2, 1, 0, 3, 4], [0, 3, 2, 1, 4], [4, 1, 2, 3, 0]]
    graph = GraphDefinition.permutation(moves, [9, -1, 9, 3, 6])
    codec = PermutationCoordinates.compile(graph)
    assert codec.domain == bitmap_domain(graph, position_orbits=True) == 6
    for rank in range(codec.domain):
        state = codec.decode(rank)
        assert codec.encode(state) == rank
        for generator, move in enumerate(moves):
            expected = tuple(state[position] for position in move)
            assert codec.decode(codec.step(rank, generator)) == expected


@pytest.mark.parametrize("next_seconds,expected", [(.05, "EXTEND"), (3., "STOP")])
def test_live_worker_observes_only_new_commits(monkeypatch, next_seconds, expected):
    # Exercise the actual ctypes cancellation callback. Simulate native
    # writes to the layer buffers and an extra poll inside one tile.
    clock = [1.]
    polls = []

    def native(*args):
        layers, result, cancel, stamps = args[6], args[11]._obj, args[12], args[-1]
        for i in range(81):
            layers[i] = 1
            result.states = result.layer_count = i + 1
            stamps[i] = i * 50_000_000
            clock[0] = 1. + i / 20
            polls.append(cancel(None))
        polls.append(cancel(None))
        layers[81] = 1
        result.states = result.layer_count = 82
        stamps[81] = stamps[80] + int(next_seconds * 1e9)
        clock[0] += next_seconds
        polls.append(cancel(None))
        return 0

    monkeypatch.setattr(_topspin.ct, "CDLL", lambda _: SimpleNamespace(mgbfs_dihedral_traverse_v2=native))
    monkeypatch.setattr(_topspin, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    request = dict(library="fixture", n=3, mode="dense", devices=[0], ring_capacity=1,
                   rotation_moves=[[1, 2, 0]], orbit_kind="dihedral", max_seconds=None,
                   pilot_layers=128, rank_domain=100, orbit_reachable_states=100,
                   pilot_soft_deadline=38., pilot_dispatch=0.,
                   live_budget=dict(start=0., domain=100, screening_cost=0., observe=5.))
    result = _topspin._native_call(request)["live_decision"]
    assert result["return_reserve_seconds"] == 1.
    assert result["seconds"] == 38. - 1. - 5.
    assert result["followup"] == expected
    assert not any(polls[:-1])
    assert polls[-1] == int(expected == "STOP")


def test_reversal_does_not_hide_other_certified_expansion_programs():
    graph = definition(7, 2)
    plans = _topspin.automatic_requests(graph, None, {}, explore_coordinates=True)
    special = [p for p in plans if "k" in p]
    general = [p for p in plans if "rotation_moves" in p]
    assert special and general
    for plan in general:
        order = plan["coordinates"]
        assert plan["rotation_full_domain"]
        assert plan["rank_domain"] == special[0]["rank_domain"]
        translated = {tuple(order[i] for i in row) for row in plan["rotation_moves"]}
        assert translated == {tuple(move[i] for i in order) for move in graph.action["generators"]}


@pytest.mark.parametrize("extend", [True, False])
def test_profiled_rotation_reprices_at_requested_commit(monkeypatch, extend):
    from multigpubfs import pilot_value
    observed = []
    def price(sizes, stamps, domain, wall, remaining, cost, **kw):
        observed.append((list(sizes), domain, cost))
        if extend:
            return dict(decision="EXTEND", seconds=remaining)
        kw["diagnostics"].update(decision="NO_ROBUST_GAIN")

    def native(*args):
        layers, result, cancel, stamps = args[7], args[12]._obj, args[13], args[-3]
        assert args[8] == _topspin._LAYER_CAPACITY
        for i in range(4):
            layers[i] = 1
            stamps[i] = i * 1000
            result.states = result.layer_count = i + 1
            if cancel(None):
                result.status = 1
                break
            assert cancel(None) == 0
        return 0

    monkeypatch.setattr(pilot_value, "completion_retry", price)
    monkeypatch.setattr(_topspin.ct, "CDLL", lambda _: SimpleNamespace(mgbfs_orbit_traverse_profile_v1=native))
    monkeypatch.setattr(_topspin, "time", SimpleNamespace(monotonic=lambda: 1.))
    request = dict(library="mock", n=3, mode="dense", devices=[0], ring_capacity=1,
                   rotation_moves=[[1, 2, 0], [1, 0, 2]], max_seconds=None, pilot_layers=3,
                   rank_domain=6, rotation_full_domain=True, pilot_soft_deadline=20., pilot_dispatch=0.,
                   live_budget=dict(start=0., domain=6, screening_cost=0., observe=20., commit_layers=3))
    receipt = _topspin._native_call(request)
    assert observed == [([1, 1, 1], 6, 0.)]
    assert receipt["stopped_at_checkpoint"] == (not extend)
    assert receipt["layers"] == [1] * (4 if extend else 3)


def test_owner_capacity_can_recover_at_full_ownership():
    phases = 20
    rings = 1000
    request = dict(n=phases // 2, allocated_rank_domain=rings * phases,
                   rotation_moves=[None], orbit_local_generators=0)
    # At this size the terminal buffer is saturated. Removing the last
    # receive slot saves more than adding one ring to the bitmap costs.
    guard = _topspin._DENSE_CONTEXT_GUARD
    full = _topspin._resident_floor(12 * ((rings * phases + 31) // 32), rings * phases)
    budgets = [guard + 40, guard + full + phases * 4]
    inventory = [dict(free_bytes=b) for b in budgets]
    ends, needs = _topspin._dihedral_owner_plan(request, inventory, weighted=True)
    assert ends == (0, rings) and list(needs) == budgets
    inventory[1]["free_bytes"] -= 1
    with pytest.raises(_topspin.FrontierUnavailable):
        _topspin._dihedral_owner_plan(request, inventory, weighted=True)


def test_live_arena_opening_respects_memory_and_owner_work_without_exclusion():
    def spec(ends, sizes):
        return dict(owner_ends=ends, guarded_minimum_bytes_by_rank=sizes, rank_domain=100)

    plans = {"original": spec([3, 10], [20, 40]), "balanced": spec([5, 10], [20, 30]),
             "skewed": spec([1, 10], [10, 28])}
    domains = dict.fromkeys(plans, 100)
    ordered = _topspin.order_live_arenas(domains, plans)
    assert ordered == domains
    assert list(ordered) == ["balanced", "skewed", "original"]
    plans["balanced"]["guarded_minimum_bytes_by_rank"][0] += 1
    assert list(_topspin.order_live_arenas(domains, plans)) == list(domains)


def test_rotation_placement_charges_uniform_owner_and_exchange_storage():
    spec = dict(n=6, rank_layout="permutations", rank_domain=720, rotation_full_domain=True,
                mode="dense", rotation_moves=(0, 1, 2), rotation_shifts=1)
    size = _topspin.rotation_placement_bytes(spec, 3)
    fixed = _topspin._resident_floor(12 * ((240 + 31) // 32), 240)
    routes = 3 * _topspin._MAX_DEVICES * 4
    assert size == (fixed + 3 * 6 * 2 * 4 + routes + _topspin._DENSE_CONTEXT_GUARD,) * 3
    assert _topspin.rotation_placement_bytes(dict(spec, rotation_full_domain=False), 3) is None


def test_arena_counts_rebuild_intervals_and_respect_live_reserve():
    devices = (4, 1, 7)
    rows = [dict(device=d, free_bytes=(1 << 30) + d) for d in devices]
    spec = dict(n=6, orbit_kind="dihedral", dihedral_abi=2, allocated_rank_domain=360,
                rotation_moves=(0, 1, 2), orbit_local_generators=2, owner_ends=(10, 20, 30))
    plans = list(_topspin.arena_count_proposals(spec, devices, rows))
    assert {group: plan["owner_ends"] for group, plan in plans} == {
        (7,): (30,), (4,): (30,), (1,): (30,),
        (7, 4): (15, 30), (1, 4): (15, 30), (7, 1): (15, 30)}
    assert spec["owner_ends"] == (10, 20, 30)
    rotation = dict(n=6, rank_layout="permutations", rank_domain=720, rotation_full_domain=True,
                    mode="dense", rotation_moves=(0, 1, 2), rotation_shifts=1)
    single = _topspin.rotation_placement_bytes(rotation, 1)[0]
    for row in rows:
        row["additional_reserve_bytes"] = row["free_bytes"] - single + 1
    assert {frozenset(group) for group, _ in _topspin.arena_count_proposals(rotation, devices, rows)} == {
        frozenset((4, 1)), frozenset((4, 7)), frozenset((1, 7))}


def test_free_width_peer_group_beyond_one_exchange(monkeypatch):
    from multigpubfs import gpu_memory

    devices = (6, 1, 5, 3)
    rows = [dict(device=d, free_bytes=capacity) for d, capacity in zip(devices, (10, 9, 8, 7))]
    monkeypatch.setattr(_topspin, "rotation_placement_bytes", lambda spec, n: (spec["large"], 7) if n == 2 else None)
    # Only the last two cards have a path. Preserve CUDA ordinals in
    # both directions across the isolated discovery interface.
    monkeypatch.setattr(gpu_memory.os.path, "exists", lambda path: True)
    from multigpubfs import native_assets
    bits = [int((i, j) == (3, 5)) for i in devices for j in devices if i != j]
    monkeypatch.setattr(native_assets, "run_hardware_probe", lambda *a, **kw: {"devices": bits})

    def snapshot():
        return gpu_memory.discover_subset(len(devices), dict(arena_peers=devices))

    assert snapshot()[3, 5] and not snapshot()[5, 3]
    def options(large):
        return {group for group, _ in _topspin.arena_count_proposals(
            dict(large=large), devices, rows, peer_snapshot=snapshot)}

    assert (5, 3) in options(8)
    # Replacing the largest GPU leaves a feasible group only after rematching.
    assert (1, 3) in options(9)
    assert (5, 3) not in options(9)
    bits.pop()
    assert snapshot() is None
    assert (6, 1) in options(8)


def test_dihedral_rank_edit_contrast_uses_actual_certified_support_and_abi():
    from math import factorial
    for n in (5,8,14,17):
        # Arbitrarily relabel physical positions. Actual row geometry, not
        # graph names or degree, establishes the dihedral coordinate.
        positions=list(range(n));positions=positions[::2]+positions[1::2]
        def lift(row):
            result=list(range(n))
            for i,j in enumerate(row):result[positions[i]]=positions[j]
            return result
        cycle=[(i+1)%n for i in range(n)]
        reflection=[(-i)%n for i in range(n)]
        swap=list(range(n));swap[0],swap[-1]=swap[-1],swap[0]
        graph=GraphDefinition.permutation(list(map(lift,(cycle,reflection,swap))),list(range(n)))
        request=_topspin.dihedral_request(graph,None)
        assert request["rank_domain"]==factorial(n)
        assert request["rotation_adjacent_moves"]==1
        direct,decoded=_topspin.dihedral_rank_edit_requests(request,{"dihedral_adjacent_rank_v1":True},{})
        assert direct["rotation_direct_steps"] is True
        assert decoded["rotation_direct_steps"] is False
        assert direct["dihedral_rank_edit_phases_per_adjacent_label"]==2*(n-4)
        assert {k:v for k,v in direct.items() if k!="rotation_direct_steps"}=={k:v for k,v in decoded.items() if k!="rotation_direct_steps"}
        for flag in ("0","1"):
            one,other=_topspin.dihedral_rank_edit_requests(request,{"dihedral_adjacent_rank_v1":True},{"MGBFS_ORBIT_DIRECT_STEPS":flag})
            assert one["rotation_direct_steps"] is (flag=="1") and other is None
        assert _topspin.dihedral_rank_edit_requests(request,{}, {})==(request,None)
        repeated=dict(request,rank_layout="dihedral_multiset")
        assert _topspin.dihedral_rank_edit_requests(repeated,{"dihedral_adjacent_rank_v1":True},{})==(repeated,None)
        nonlocal_move=dict(request,rotation_adjacent_moves=0)
        assert _topspin.dihedral_rank_edit_requests(nonlocal_move,{"dihedral_adjacent_rank_v1":True},{})==(nonlocal_move,None)


def test_dihedral_direct_rank_refuses_stale_worker_capability_and_wrong_receipt(tmp_path,monkeypatch):
    request=dict(n=7,mode="dense",rank_layout="dihedral_permutations",rotation_moves=(),
                 orbit_kind="dihedral",dihedral_rank_edit_supported=True,rotation_direct_steps=True)
    monkeypatch.setattr(_topspin.ct,"CDLL",lambda _:SimpleNamespace())
    monkeypatch.setattr(_topspin,"_dihedral_function",lambda *_:(None,2))
    with pytest.raises(_topspin.FrontierUnavailable,match="DIHEDRAL_ADJACENT_RANK_ABI_CHANGED"):
        _topspin._native_call(dict(request,library="fixture"))
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *_:(None,"fixture"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:{"dihedral_rank_edit_enabled":False})
    with pytest.raises(RuntimeError,match="DIHEDRAL_ADJACENT_RANK_RECEIPT"):
        _topspin.traverse(None,tmp_path/"result",None,{},(0,),request)


def test_multiset_rank_edit_capability_is_separate_and_no_fake_uniform_geometry():
    n=15
    cycle=[(i+1)%n for i in range(n)]
    reflection=[(-i)%n for i in range(n)]
    swap=list(range(n));swap[0],swap[-1]=swap[-1],swap[0]
    graph=GraphDefinition.permutation([cycle,reflection,swap],list(range(11))+[11]*4)
    request=_topspin.dihedral_request(graph,None)
    assert request["rank_layout"]=="dihedral_multiset"
    assert request["rotation_adjacent_moves"]==1
    assert _topspin.dihedral_rank_edit_requests(request,{"dihedral_adjacent_rank_v1":True},{})==(request,None)
    caps={"dihedral_multiset_adjacent_rank_v1":True}
    direct,decoded=_topspin.dihedral_rank_edit_requests(request,caps,{})
    assert direct["dihedral_rank_edit_capability"]=="dihedral_multiset_adjacent_rank_v1"
    assert direct["rotation_direct_steps"] is True and decoded["rotation_direct_steps"] is False
    assert "dihedral_rank_edit_phases_per_adjacent_label" not in direct
    assert {k:v for k,v in direct.items() if k!="rotation_direct_steps"}=={k:v for k,v in decoded.items() if k!="rotation_direct_steps"}
    assert _topspin.dihedral_rank_edit_requests(dict(request,rank_layout="dihedral_blocks"),caps,{})[1] is None
    forced,contrast=_topspin.dihedral_rank_edit_requests(request,caps,{"MGBFS_ORBIT_DIRECT_STEPS":"0"})
    assert forced["rotation_direct_steps"] is False and contrast is None


def test_multiset_rank_edit_rejects_distinct_only_native_worker(monkeypatch):
    request=dict(n=15,mode="dense",rank_layout="dihedral_multiset",rotation_moves=(),
                 orbit_kind="dihedral",dihedral_rank_edit_supported=True,rotation_direct_steps=True,
                 dihedral_rank_edit_capability="dihedral_multiset_adjacent_rank_v1")
    monkeypatch.setattr(_topspin.ct,"CDLL",lambda _:SimpleNamespace(mgbfs_dihedral_adjacent_rank_v1=lambda:1))
    monkeypatch.setattr(_topspin,"_dihedral_function",lambda *_:(None,2))
    with pytest.raises(_topspin.FrontierUnavailable,match="DIHEDRAL_ADJACENT_RANK_ABI_CHANGED"):
        _topspin._native_call(dict(request,library="fixture"))


def test_dihedral_conjugate_same_owner_candidate_binds_actual_group_geometry_and_memory():
    n=7
    cycle=[(i+1)%n for i in range(n)]
    reflection=[(-i)%n for i in range(n)]
    swap=list(range(n));swap[0],swap[-1]=swap[-1],swap[0]
    graph=GraphDefinition.permutation([cycle,reflection,swap],list(range(n)))
    request=_topspin.dihedral_request(graph,None)
    request=dict(request,dihedral_bits=2,dihedral_abi=2)
    inv=[dict(device=i,free_bytes=1<<30,total_bytes=1<<30,additional_reserve_bytes=0) for i in range(3)]
    ends,need=_topspin._dihedral_owner_plan(request,inv,weighted=True)
    request.update(owner_ends=ends,guarded_minimum_bytes_by_rank=need)
    caps={"dihedral_conjugate_batch_v1":True}
    group=_topspin.dihedral_conjugate_candidate(request,caps,{},inv)
    assert group["dihedral_conjugate_geometry"]==dict(pair_count=14,unique_groups=7,device_bytes=1096)
    assert group["owner_ends"]==ends
    assert group["guarded_minimum_bytes_by_rank"]==tuple(x+1096 for x in need)
    assert _topspin._dihedral_owner_plan(group,inv,weighted=True)==(ends,group["guarded_minimum_bytes_by_rank"])
    tight=[dict(r,free_bytes=x+1095) for r,x in zip(inv,need)]
    assert _topspin.dihedral_conjugate_candidate(request,caps,{},tight) is None
    assert _topspin.dihedral_conjugate_candidate(request,{}, {},inv) is None
    for v in ("0","1"):
        assert _topspin.dihedral_conjugate_candidate(request,caps,{"MGBFS_ORBIT_CONJUGATE_BATCH":v},inv) is None
    assert _topspin.dihedral_conjugate_geometry(dict(request,rank_layout="dihedral_blocks")) is None
    # Repeated label or arbitrary physical alphabet doesn't introduce a
    # new assumption: the chart action rows themselves define conjugacy.
    repeated=dict(request,rank_layout="dihedral_multiset")
    assert _topspin.dihedral_conjugate_geometry(repeated)==group["dihedral_conjugate_geometry"]
    assert _topspin.dihedral_conjugate_geometry(dict(request,rotation_moves=(tuple(cycle),tuple(reflection)))) is None


def test_dihedral_conjugate_refuses_stale_worker_and_wrong_actual_receipt(tmp_path,monkeypatch):
    request=dict(n=7,mode="dense",rank_layout="dihedral_permutations",rotation_moves=(),
                 orbit_kind="dihedral",dihedral_conjugate_batch=True,
                 dihedral_conjugate_geometry=dict(pair_count=14,unique_groups=7,device_bytes=1096))
    monkeypatch.setattr(_topspin.ct,"CDLL",lambda _:SimpleNamespace())
    monkeypatch.setattr(_topspin,"_dihedral_function",lambda *_:(None,2))
    with pytest.raises(_topspin.FrontierUnavailable,match="DIHEDRAL_CONJUGATE_BATCH_ABI_CHANGED"):
        _topspin._native_call(dict(request,library="fixture"))
    monkeypatch.setattr(_topspin,"_frontier_dependency",lambda *_:(None,"fixture"))
    monkeypatch.setattr(_topspin,"_invoke",lambda *a,**k:{"dihedral_conjugate_groups":{"pair_count":14,"unique_groups":8}})
    with pytest.raises(RuntimeError,match="DIHEDRAL_CONJUGATE_BATCH_RECEIPT"):
        _topspin.traverse(None,tmp_path/"result",None,{},(0,),request)


def test_odd_label_grading_rules_out_latent_noncoactive_conjugate_aliases():
    # Actual involution rows, all odd at these odd degrees. Root
    # permutation parity is an exact BFS layer grading, not a prior.
    for n in (7,15):
        rows=[]
        for swaps in ((0,),range(0,n-1,2),range(1,n-1,2)):
            row=list(range(n))
            for j in swaps:row[j],row[j+1]=row[j+1],row[j]
            rows.append(row)
        g=GraphDefinition.permutation(rows,list(range(n)))
        request=_topspin.dihedral_request(g,None)
        assert _topspin.dihedral_conjugate_geometry(request)["unique_groups"]==n
        assert _topspin.dihedral_conjugate_geometry(request,require_coactive=True) is None
        # Repeated symbols need a separate stabilizer/character proof.
        assert _topspin.dihedral_conjugate_geometry(dict(request,rank_layout="dihedral_multiset"),require_coactive=True) is not None
