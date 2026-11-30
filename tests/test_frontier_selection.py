import pytest

from multigpubfs import GraphDefinition
from multigpubfs.memory_admission import automatic_dense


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
                      "MGBFS_SEGMENT_PACKET_BIND_ADDR": "127.0.0.1:30784"}
    assert automatic_dense(graph, capabilities, infrastructure, {}, lambda: inventory, compact_allowed=True) == (
        candidate, evidence,
    )
    inventory[-1]["additional_reserve_bytes"] = (3 << 30) - 1
    assert automatic_dense(graph, capabilities, {}, {}, lambda: inventory) == (None, None)
    assert automatic_dense(graph, capabilities, {"MGBFS_BITMAP_FRONTIER": "queue"}, {},
                           lambda: pytest.fail("explicit queue must win")) == (None, None)
