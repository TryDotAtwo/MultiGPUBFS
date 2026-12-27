from dataclasses import replace
from itertools import product

import pytest

from multigpubfs.affine_coordinates import AffineCoordinates, compile_matrix_coordinates
from multigpubfs.central_prime import compile_prime_central_extension
from multigpubfs.graph_definition import GraphDefinition


@pytest.mark.parametrize("p", [3, 5])
def test_left_matrix_action_preserves_every_label_and_rank(p):
    identity = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    a, b = identity.copy(), identity.copy()
    a[1], b[5] = 2, p - 1
    graph = GraphDefinition.matrix(3, 3, [(m, p) for m in (a, b, a, identity)], identity)
    coords = compile_matrix_coordinates(graph, precompress=False)
    plan = compile_prime_central_extension(coords)
    assert plan.center_generated and plan.full_orbit
    assert plan.quotient_dimension == 2 and plan.commutator_rank == plan.center_dimension == 1
    assert plan.labels == coords.labels and len(plan.rows) == 4
    for x, y, z in product(range(p), repeat=3):
        state = [1, x, z, 0, 1, y, 0, 0, 1]
        rank = coords.encode(state)
        q, phase = plan.split(rank)
        assert plan.join(q, phase) == rank
        for label in range(graph.generator_count):
            wanted = coords.encode(graph.successor(state, label))
            assert plan.child_rank(rank, label) == wanted
            assert plan.join(*plan.step(q, phase, label)) == wanted


def test_single_shear_span_is_not_the_reachable_orbit():
    # (x, z) -> (x+1, z+2x) cycles after p steps despite a p^2 hull.
    coords = AffineCoordinates.compile(5, [((1, 0), (2, 1))], [(1, 0)], (0, 0), labels=["shear"])
    plan = compile_prime_central_extension(coords)
    assert plan.labels == ("shear",) and plan.center_dimension == 1
    assert plan.commutator_rank == 0 and not plan.center_generated and not plan.full_orbit
    rank, visited = 0, set()
    for _ in range(5):
        visited.add(rank)
        rank = plan.child_rank(rank, 0)
    assert rank == 0 and len(visited) == 5 < coords.domain
    assert compile_prime_central_extension(replace(coords, prime=9)) is None


def test_nested_shear_and_expired_certificate_decline():
    coords = AffineCoordinates.compile(3, [((1, 0, 0), (1, 1, 0), (0, 1, 1))], [(1, 0, 0)], (0, 0, 0))
    assert len(coords.basis) == 3
    assert compile_prime_central_extension(coords) is None
    assert compile_prime_central_extension(coords, deadline=0) is None


def test_dependent_projection_supplies_the_entire_commutator_span():
    # The quotient basis commutes. Only the last label (zero projection)
    # witnesses the central directions, after a long repeated prefix.
    unit = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
    shear = (*unit[:2], (1, 0, 1, 0), (0, 1, 0, 1))
    shifts = [unit[0], unit[1]] * 512
    coords = AffineCoordinates.compile(3, [unit] * len(shifts) + [shear],
                                       [*shifts, (0,) * 4], (0,) * 4)
    plan = compile_prime_central_extension(coords)
    assert plan.labels == coords.labels
    assert plan.commutator_rank == plan.center_dimension == 2
    assert plan.full_orbit and plan.projections[-1] == (0, 0)
    for rank in range(coords.domain):
        for label in (0, 1, len(shifts)):
            assert plan.child_rank(rank, label) == coords.step(rank, label)
