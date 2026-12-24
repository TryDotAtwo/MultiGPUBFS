from itertools import permutations
from math import factorial

import pytest

from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.orbit_actions import decode_dihedral_multiset_id, discover_dihedral_orbit


def _pair_swaps(degree, offset):
    move = list(range(degree))
    for i in range(offset, degree - 1, 2):
        move[i], move[i + 1] = move[i + 1], move[i]
    return move


def _transposition(degree, left, right):
    move = list(range(degree))
    move[left], move[right] = move[right], move[left]
    return move


def test_discovers_rapaport_pair_by_rows_and_preserves_the_original_alphabet():
    placement = (7, 3, 0, 5, 1, 10, 9, 6, 4)
    degree = len(placement)
    start = [13, -10, 17, -3, 5, 16, 1, 999, 6, 0, -56]
    identity = list(range(len(start)))

    def lift(move):
        result = identity.copy()
        for target, source in enumerate(move):
            result[placement[target]] = placement[source]
        return result

    even, odd = (lift(_pair_swaps(degree, offset)) for offset in (0, 1))
    swap = lift(_transposition(degree, 0, 1))
    graph = GraphDefinition.permutation([odd, even, identity, swap, swap], start)
    orbit = discover_dihedral_orbit(graph)

    assert orbit.rank_domain == factorial(degree) and orbit.full_domain
    assert orbit.local_generators == 2
    assert set(orbit.coordinates) == set(placement)
    position = {source: i for i, source in enumerate(orbit.coordinates)}
    expected = {tuple(position[move[source]] for source in orbit.coordinates)
                for move in (even, odd, swap)}
    assert set(orbit.moves) == expected
    first = tuple((orbit.anchor_reflection - i) % degree for i in range(degree))
    second = tuple((orbit.anchor_reflection - i - 1) % degree for i in range(degree))
    assert {first, second} <= expected
    assert all(first[second[i]] == (i + 1) % degree for i in range(degree))


def test_reachability_certificate_uses_combined_transposition_separations():
    degree = 12
    start = list(range(degree))
    first, second = [[(axis - i) % degree for i in start] for axis in (0, -1)]
    at_three, at_four = (_transposition(degree, 0, separation) for separation in (3, 4))

    for partial in (at_three, at_four):
        orbit = discover_dihedral_orbit(GraphDefinition.permutation([first, second, partial], start))
        assert orbit.rank_domain == factorial(degree)
        assert not orbit.full_domain
    orbit = discover_dihedral_orbit(GraphDefinition.permutation([first, second, at_three, at_four], start))
    assert orbit.full_domain


def test_unsupported_shapes_leave_the_other_engines_available():
    degree = 8
    start = list(range(degree))
    moves = [_pair_swaps(degree, index) for index in (0, 1)]
    repeated = GraphDefinition.permutation(moves, [0, 0, 1, 1, 2, 2, 3, 4])
    assert discover_dihedral_orbit(repeated) is None

    disjoint = [_transposition(degree, 0, 1), _transposition(degree, 6, 7)]
    assert discover_dihedral_orbit(GraphDefinition.permutation(disjoint, start)) is None

    moves = [_pair_swaps(18, index) for index in (0, 1)]
    assert discover_dihedral_orbit(GraphDefinition.permutation(moves, list(range(18)))) is None


@pytest.mark.parametrize("degree", [14, 15, 16, 17])
def test_dihedral_keeps_the_full_factorial_domain_with_wide_addresses(degree):
    moves = [_pair_swaps(degree, index) for index in (0, 1)]
    moves.append(_transposition(degree, 0, 1))
    orbit = discover_dihedral_orbit(GraphDefinition.permutation(moves, list(range(degree))))
    assert orbit.full_domain
    assert orbit.rank_domain == factorial(degree)


def test_explicit_cycle_and_reflection_generate_a_dihedral_candidate():
    degree = 9
    start = list(range(degree))
    cycle = [(position + 1) % degree for position in start]
    reflection = [(-position) % degree for position in start]
    orbit = discover_dihedral_orbit(GraphDefinition.permutation([cycle, reflection], start))
    assert orbit is not None
    assert {tuple(cycle), tuple(reflection)} == set(orbit.moves)
    assert orbit.local_generators == 2
    assert orbit.allocated_rank_domain == 2 * degree


@pytest.mark.parametrize("start", [[7, -9, 7, 84, -3, -9, (1 << 63) - 1],
                                   [7, -9, 7, 84, -3, -9, (1 << 63) - 1, 23]])
def test_multiset_codec_is_a_bijection_and_preserves_dihedral_blocks(start):
    degree = len(start)
    moves = [_pair_swaps(degree, index) for index in (0, 1)]
    moves.append(_transposition(degree, 0, 1))
    orbit = discover_dihedral_orbit(GraphDefinition.permutation(moves, start))
    assert orbit is not None and orbit.full_domain
    assert orbit.rank_domain == factorial(degree) // 4
    assert orbit.allocated_rank_domain == orbit.rank_domain

    def decode(identifier):
        return decode_dihedral_multiset_id(identifier, orbit.labels, orbit.start_tokens)

    decoded = [decode(identifier) for identifier in range(orbit.rank_domain)]
    assert set(decoded) == set(permutations(start))
    for ring_start in range(0, len(decoded), 2 * degree):
        ring = decoded[ring_start:ring_start + 2 * degree]
        assert ring == [tuple(ring[0][(direction * (position - anchor)) % degree]
                              for position in range(degree))
                        for direction in (1, -1) for anchor in range(degree)]


def test_rapaport_odd_repeated_domain_keeps_wide_orbit_addresses():
    degree = 15
    start = [0, 0, 0, *range(1, 13)]
    moves = [_pair_swaps(degree, index) for index in (0, 1)]
    moves.append(_transposition(degree, 0, 1))
    orbit = discover_dihedral_orbit(GraphDefinition.permutation(moves, start))
    assert orbit.rank_domain == 217_945_728_000
    assert orbit.rank_domain // (2 * degree) == 7_264_857_600
    assert orbit.full_domain


def test_nonfree_odd_multiset_without_two_singletons_stays_on_generic_path():
    degree = 7
    moves = [_pair_swaps(degree, index) for index in (0, 1)]
    graph = GraphDefinition.permutation(moves, [7, 7, 2, 2, 3, 3, 1])
    assert discover_dihedral_orbit(graph) is None


@pytest.mark.parametrize("start", [[0, 1, 2, 3, 4, 4], [4, 1, 4, 3, 2, 0]])
def test_reachable_blocks_match_direct_orbit_and_keep_allocation(start):
    from multigpubfs._topspin import admitted_live_domains, dihedral_request

    n = len(start)
    moves = [[(axis - i) % n for i in range(n)] for axis in (0, 1)]
    moves.append(_transposition(n, 0, 2))
    graph = GraphDefinition.permutation(moves, start)
    pending = [tuple(start)]
    seen = set(pending)
    while pending:
        state = pending.pop()
        for move in moves:
            target = tuple(state[i] for i in move)
            if target not in seen:
                seen.add(target)
                pending.append(target)
    request = dihedral_request(graph, None)
    assert request["orbit_reachable_states"] == len(seen) < request["allocated_rank_domain"]
    assert request["allocated_rank_domain"] == factorial(n) // 2
    request.update(dihedral_abi=2, owner_ends=[request["rank_domain"] // (2*n)],
                   guarded_minimum_bytes_by_rank=[1024])
    assert admitted_live_domains(["arbitrary"], {"arbitrary": request}) == {"arbitrary": len(seen)}


@pytest.mark.parametrize("start,stride", [
    ([0, 1, 2, 3, 4, 4], 2),
    ([0, 1, 2, 3, 4, 5, 6, 6], 2),
    (list(range(9)), 3),
    ([0, 1, 2, 3, 4, 4, 5, 5], 4),
])
def test_block_codec_matches_every_reachable_state(start, stride, monkeypatch):
    from multigpubfs import _topspin
    n = len(start)
    moves = [[(axis - i) % n for i in range(n)] for axis in (0, 1)]
    moves.append(_transposition(n, 0, stride))
    graph = GraphDefinition.permutation(moves, start)
    request = _topspin.dihedral_request(graph, None)
    monkeypatch.setattr(_topspin, "_frontier_dependency", lambda *_: (None, "cuda"))
    probe = dict(dihedral_abi=2, block_codec=False)
    monkeypatch.setattr(_topspin, "_invoke", lambda *_: probe)
    args = graph, None, {}, (0, 1), request, [dict(free_bytes=1 << 30)] * 2
    ordinary = _topspin.admit_frontier(*args, v2_available=True)
    assert ordinary["rank_domain"] == request["rank_domain"]
    probe["block_codec"] = True
    compact = _topspin.admit_frontier(*args, v2_available=True)
    domain = compact["rank_domain"]
    assert compact["block_codec"]["stride"] == stride
    assert compact["owner_ends"][-1] * 2*n == domain < ordinary["rank_domain"]
    assert compact["guarded_minimum_bytes_by_rank"] < ordinary["guarded_minimum_bytes_by_rank"]
    pending = [tuple(start[i] for i in request["coordinates"])]
    seen = set(pending)
    while pending:
        state = pending.pop()
        for move in request["rotation_moves"]:
            target = tuple(state[i] for i in move)
            if target not in seen:
                seen.add(target)
                pending.append(target)
    decoded = _topspin._decode_ids(list(range(domain)), domain, start,
                                   compact["rank_layout"], domain, compact)
    assert domain == len(seen)
    assert set(map(tuple, decoded)) == seen
