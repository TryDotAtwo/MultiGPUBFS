"""Independent small-domain oracle for regular cyclic coordinate selection."""
from itertools import permutations

from multigpubfs import GraphDefinition
from multigpubfs.orbit_actions import discover_cyclic_orbit


def _shifts(order, moves):
    names = {pos: i for i, pos in enumerate(order)}
    return sum(len({(names[move[pos]] - names[pos]) % len(order) for pos in order}) == 1
               for move in moves)


def test_shift_basis_optimizes_label_multiplicity_and_keeps_original_edges():
    unit = tuple(range(6))
    direct = (1, 2, 3, 4, 5, 0)
    pairs = (1, 0, 3, 2, 5, 4)
    shift3 = (3, 4, 5, 0, 1, 2)
    shift2 = (2, 3, 4, 5, 0, 1)
    # The prefixes consist only of disjoint 2- and 4-cycles. They
    # cannot participate in an anchored regular cyclic shift subgroup.
    distractors = [m for m in permutations(unit) if all(m[i] != i for i in unit)
                   and sum(m[m[i]] == i for i in unit) == 2]
    for moves in ([direct, pairs, pairs], [*distractors, shift3, shift2]):
        graph = GraphDefinition.permutation(list(map(list, moves)), list(unit))
        orbit = discover_cyclic_orbit(graph)
        assert orbit is not None
        optimum = max(_shifts((0, *tail), moves) for tail in permutations(unit[1:]))
        assert _shifts(orbit.coordinates, moves) == optimum
        reverse = GraphDefinition.permutation(list(map(list, reversed(moves))), list(unit))
        assert discover_cyclic_orbit(reverse).describe() == orbit.describe()
        assert graph.generator_count == len(moves)
    assert discover_cyclic_orbit(graph, legacy=True) is None
    assert orbit.coordinates == (0, 5, 4, 3, 2, 1)
    assert orbit.coordinates not in moves
