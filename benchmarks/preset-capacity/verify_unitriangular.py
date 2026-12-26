"""Audit completed UT traversals from unitriangular.py, outside the timed call."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from unitriangular import graph, oracle


def terminal_bound(d, m, sizes, samples):
    """Project to the first superdiagonal, where each step changes one digit by ±1."""
    assert d >= 2 and m >= 2
    free = d * (d - 1) // 2
    assert sum(sizes) == m**free
    radius = (d - 1) * (m // 2)
    depth = len(sizes) - 1
    assert depth >= radius
    # All deeper entries are arbitrary. Each first-superdiagonal digit has
    # two antipodes for odd m and a single antipode for even m. These states
    # must occur in the last layer if the projection lower bound is tight.
    forced = (1 + m % 2)**(d - 1) * m**(free - d + 1)
    if depth == radius:
        assert sizes[-1] >= forced
    exact_boundary = depth == radius and sizes[-1] == forced
    states = sorted(tuple(row) for row in samples)
    assert states and len(set(states)) == len(states) <= sizes[-1]
    for row in states:
        assert len(row) == d*d
        for index, value in enumerate(row):
            i, j = divmod(index, d)
            assert type(value) is int and 0 <= value < m
            if i >= j:
                assert value == int(i == j)
            if exact_boundary and j == i + 1:
                assert min(value, m - value) == m // 2
    return dict(projection_radius=radius, antipodal_states=forced,
                terminal_equals_projection_boundary_by_count=exact_boundary,
                sampled_rows=len(states), all_rows_sampled=len(states) == sizes[-1],
                sample_sha256=sha256(json.dumps(states, separators=(",", ":")).encode()).hexdigest())


def verify(path, d, m):
    row = json.loads(path.read_text())
    sizes = row["layer_sizes"]
    assert row["graph"] == graph(d, m).digest()
    assert sizes[:6] == oracle(d, m, min(5, len(sizes)-1))
    if row["status"] != "COMPLETE":
        return dict(status=row["status"], depth=len(sizes)-1)
    reports = []
    for report in path.with_suffix("").glob("run-*/result/report.json"):
        value = json.loads(report.read_text())
        if value.get("layer_sizes") == sizes and value.get("graph_digest") == row["graph"]:
            reports.append(report)
    assert len(reports) == 1, reports
    samples = json.loads(reports[0].with_name("states.json").read_text())["current"]
    assert len(samples) == row["terminal_sample_count"]
    return dict(status="COMPLETE", depth=len(sizes)-1, **terminal_bound(d, m, sizes, samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modulus", type=int)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--dimension", type=int, default=4)
    args = parser.parse_args()
    for path in args.paths:
        print(json.dumps(dict(file=str(path), **verify(path, args.dimension, args.modulus))))
