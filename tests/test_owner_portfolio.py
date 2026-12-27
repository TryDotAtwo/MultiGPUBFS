"""Check legality, physical cuts and conditional owner measurements independently."""
from itertools import permutations, product, accumulate
from time import monotonic

from multigpubfs import GraphDefinition
from multigpubfs import memory_admission as memory
from multigpubfs import owner_layout
from multigpubfs.execution_selection import _owner_replay_value
from multigpubfs.owner_layout_evidence import has_relative_order_certificate


def test_all_intervals_reach_the_public_portfolio_and_bound_each_physical_cut():
    # Two conserved multisets. A repeated move counts twice. In this example
    # the direct product is reachable, so the envelope check is also exact.
    start = (2, 0, 2, 1, 0, 0, 1)
    moves = []
    for i in (0, 1, 3, 4, 5, 5):
        m = list(range(len(start)))
        m[i], m[i + 1] = m[i + 1], m[i]
        moves.append(m)
    graph = GraphDefinition.permutation(moves, list(start))
    nodes = ("A", "B", "A", "C", "C")
    world = len(nodes)
    ranks = [{"free_bytes": 1 << 30}] * world
    caps = dict.fromkeys(("permutation_bitmap_v1", "permutation_bitmap_position_orbits_v1",
                          "bitmap_dense_frontier_v1", "bitmap_pack4_experimental_v1",
                          "bitmap_dense_rank_interval_v1", "segmented_packet_transport_v1",
                          memory.BITMAP_MULTISET_INTERVAL_ABI), True)
    launch, (domain, _) = memory.automatic_dense(graph, caps, {}, {}, lambda: ranks, compact_allowed=True)
    arms, receipt = memory.ranked_dense_owner_arms(
        graph, launch, domain, caps, ranks, nodes, deadline=float("inf"))
    options = [arm.memory.launch_options["bitmap_owner_layout"] for arm in arms.values()]
    assert "lex-rank-interval" in options
    assert all({"suffix_length": d} in options for d in range(1, len(start) + 1))
    assert not receipt["measured"]
    reachable = [a + b for a, b in product(set(permutations(start[:3])), set(permutations(start[3:])))]
    assert domain == len(reachable)
    states = set(permutations(start))
    for row in receipt["forecasts"][1:]:
        suffix = row["option"].get("suffix_length", 0) if isinstance(row["option"], dict) else 0
        key = lambda s: tuple(reversed(s[len(s) - suffix:])) + s[:len(s) - suffix]
        ordered = sorted(states, key=key)
        each, tail = divmod(len(states), world)
        labels = [i for i in range(world) for _ in range(each + (i < tail))]
        root = labels[ordered.index(start)]
        physical = list(range(world))
        physical[0], physical[root] = physical[root], 0
        owners = {s: physical[o] for s, o in zip(ordered, labels)}
        assert row["owner_rows_by_rank"] == [sum(j == i for j in owners.values()) for i in range(world)]
        assert row["root_logical_owner"] == root
        by_rank = by_node = local = 0
        for g in moves:
            edges = [(owners[s], owners[tuple(s[i] for i in g)]) for s in reachable]
            by_rank += sum(i != j for i, j in edges)
            by_node += sum(nodes[i] != nodes[j] for i, j in edges)
            local += all(i == j for i, j in edges)
        bounds = row["generator_support_bound"]
        assert bounds["reachable_states_upper_bound"] == len(reachable)
        assert by_rank <= bounds["cross_rank_candidates_upper_bound"] <= len(reachable) * len(moves)
        assert by_node <= bounds["cross_node_candidates_upper_bound"] <= bounds["cross_rank_candidates_upper_bound"]
        assert bounds["provably_rank_local_generators"] <= local


def test_repeated_actions_and_small_resolved_measurements_are_not_size_gated():
    graph = GraphDefinition.permutation([[1, 0, 2]] * 257 + [[0, 2, 1]], [0, 1, 2])
    assert has_relative_order_certificate(graph)
    row = dict(reason="PROFILE_LAYER_LIMIT", layer_sizes=[1, 2, 2], layer_seconds=[1., 1.])
    winner, result = owner_layout.select_measured_owner(
        [row], [dict(row, layer_seconds=[.98, .98])], "lex-rank-interval", {})
    assert winner == "lex-rank-interval" and result["pilot_expanded_inputs"] == 3
    _, disputed = owner_layout.select_measured_owner(
        [row], [dict(row, layer_seconds=[.1, 1.1])], "lex-rank-interval", {})
    assert disputed["status"] == "OWNER_LAYOUT_PILOT_INCONCLUSIVE"
    assert owner_layout.owner_response_deadline(None, {}, max_seconds=0) > monotonic()


def test_owner_offers_update_only_from_comparable_commits():
    anchor, tested, new = "ranked_dense", "ranked_dense_owner", "ranked_dense_owner_1"
    sizes = [1, 5, 25, 125, 625, 3125, 15625]
    times = list(accumulate((n * 1e-6 for n in sizes[:-1]), initial=0.))
    stamps = {k: times for k in (anchor, tested)}
    row = dict(reason="PROFILE_LAYER_LIMIT", scope="MATCHED_PREFIX", layer_sizes=sizes,
               wall_seconds=times[-1], rank_geometry=[1, 1], admitted_queue_capacities=[100, 100])
    rows = {anchor: row, tested: dict(row)}
    domains = dict.fromkeys((anchor, tested, new), 10**8)
    offer = _owner_replay_value(new, anchor, rows, stamps, domains, .15)
    assert offer["probe"] and offer["observations"] == [anchor, tested]
    assert offer["posteriors"]["reset"]["observed_blocks"] == 2
    rows[tested]["rank_geometry"] = [2, 1]
    offer = _owner_replay_value(new, anchor, rows, stamps, domains, .15)
    assert offer["observations"] == [anchor]
    rows[anchor]["wall_seconds"] = 1.
    assert not _owner_replay_value(new, anchor, rows, stamps, domains, .15)["probe"]
    domains[anchor] = sum(sizes)
    assert _owner_replay_value(new, anchor, rows, stamps, domains, .15)["reason"] == "DOMAIN_ALREADY_COVERED"
