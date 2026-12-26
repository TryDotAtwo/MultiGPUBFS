"""Paired open_session.solve acceptance under ordinary auto settings."""
from collections import deque
from hashlib import sha256
import json
from operator import itemgetter
import os
from pathlib import Path
from time import perf_counter

from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak
from rapaport_auto import graph


def cases():
    # The large query uses a nontrivial permutation without a known answer.
    nearest = graph(13, 1)
    yield "nearest", nearest, nearest.start[::2] + nearest.start[1::2]
    # Noncommuting row actions, a repeated label and a loop. Forward
    # windows must preserve distinct words even at identical endpoints.
    from unitriangular import graph as triangular
    base = triangular(4, 7)
    matrices = [(g["matrix"], g["modulo"]) for g in base.action["generators"]]
    window = GraphDefinition.matrix(4, 4, matrices + [matrices[0], (base.start, 7)], base.start)
    target = base.start.copy()
    target[1], target[2], target[3] = 2, 6, 3
    target[6], target[7], target[11] = 3, 5, 2
    yield "window", window, target


def operations(case, backwards=False):
    if case.action["kind"] == "permutation":
        labels = [itemgetter(*p) for p in case.action["generators"]]
        root = tuple(case.start)
        assert all(f(f(root)) == root for f in labels) and len(set(root)) == len(root)
        return labels
    # Independent elementary row updates. The inverse of a shear just
    # negates its coefficient. Each duplicate retains its own label.
    def shear(row, sign):
        i = 4 * row
        def apply(state):
            values = tuple((state[j] + sign * state[j+4]) % 7 for j in range(i, i + 4))
            return state[:i] + values + state[i+4:]
        return apply
    labels = [shear(i, -s if backwards else s) for i in range(3) for s in (1, -1)]
    return labels + [labels[0], lambda x: x]


def independent(mode, case, target):
    start, goal = tuple(case.start), tuple(target)
    labels = operations(case)
    if mode == "nearest":
        # The two disjoint balls cover all shorter decompositions. A first
        # intersecting shell is an exact witness at the next total radius.
        seen = [{start}, {goal}]
        fronts = [{start}, {goal}]
        depth = [0, 0]
        while seen[0].isdisjoint(seen[1]):
            side = int(len(fronts[1]) < len(fronts[0]))
            nxt = {f(s) for f in labels for s in fronts[side]} - seen[side]
            if not nxt:
                raise ValueError("disconnected acceptance graph")
            fronts[side] = nxt
            seen[side].update(nxt)
            depth[side] += 1
        return dict(distance=sum(depth), split=depth, balls=list(map(len, seen)))
    reverse = operations(case, backwards=True)
    distances, todo = {goal: 0}, deque([goal])
    while todo:
        v = todo.popleft()
        for f in reverse:
            u = f(v)
            if u not in distances:
                distances[u] = distances[v] + 1
                todo.append(u)
    distance = distances[start]
    def words(v, current):
        if v == goal:
            yield current
        if len(current) < distance + 1:
            for label, f in enumerate(labels):
                u = f(v)
                if distances[u] + len(current) + 1 <= distance + 1:
                    yield from words(u, current + (label,))
    return dict(distance=distance, **digest(sorted(words(start, ()))))


def digest(words):
    return dict(count=len(words), words_sha256=sha256(json.dumps(words, separators=(",", ":")).encode()).hexdigest())


def verify(rows, proof):
    for mode, case, target in cases():
        row = rows[mode]
        assert row["graph"] == case.digest() and row["target"] == target
        if row["status"] != "COMPLETE":
            if row["status"] != "INCOMPLETE" or not row["stop_reason"]:
                raise ValueError("invalid resource stop")
            continue
        expected = proof[mode]
        if row["d_min"] != expected["distance"]:
            raise ValueError("shortest distance differs from independent BFS")
        if mode == "nearest":
            if row["count"] != 1 or not row["witness_verified"]:
                raise ValueError("no shortest witness")
        elif (row["completed_through_length"] != expected["distance"] + 1
              or row["count"] != expected["count"] or row["words_sha256"] != expected["words_sha256"]):
            raise ValueError("labelled window differs from independent enumeration")


def run(seconds, proof):
    if any(k.startswith(("MGBFS_", "_MGBFS_")) for k in os.environ):
        raise RuntimeError("unexpected native overrides")
    rows = {}
    with open_session(gpus=2, output_root=Path("session").resolve(), tune="auto") as session:
        warm = graph(7, 2)
        result = session.traverse(warm, preset="balanced", save_all_states=False, max_seconds=seconds)
        assert result.bfs_completed and sum(result.layer_sizes) == 2520
        for mode, case, target in cases():
            with sample_local_peak((0, 1), os.environ, interval=.005) as peak:
                t = perf_counter()
                result = session.solve(case, targets=[target], goal_mode=mode, preset="maxmemory",
                                       extra_steps=int(mode == "window"), max_seconds=seconds)
                elapsed = perf_counter() - t
            if peak.get("error"):
                raise ValueError("missing physical memory observation")
            peak.pop("pci_bus_ids_by_rank", None)
            rep = result.report
            labels = operations(case)
            actual = []
            for record in result.iter_paths():
                v = tuple(case.start)
                word = tuple(record["generator_ids"])
                for label in word:
                    if not 0 <= label < len(labels):
                        raise ValueError("bad generator label")
                    v = labels[label](v)
                if (v != tuple(target) or record["target_index"] != 0 or record["length"] != len(word)
                        or not rep["d_min"] <= len(word) <= rep["d_min"] + int(mode == "window")):
                    raise ValueError("wrong word in path artifact")
                actual.append(word)
            assert rep["path_count"] == len(actual)
            rows[mode] = dict(graph=case.digest(), target=target, api_s=elapsed, peak=peak,
                              witness_verified=bool(actual), **digest(sorted(actual)), **{
                              k: rep.get(k) for k in ("status", "stop_reason", "d_min", "backend",
                                  "direction", "direction_selection", "completed_through_length", "native_storage",
                                  "native_exchange", "native_search_depths", "path_packet_plans",
                                  "search_confirmed_through_depth", "elapsed_seconds", "counts")})
    verify(rows, proof)
    Path("path-maxmemory.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "oracle":
        expected = {mode: independent(mode, case, target) for mode, case, target in cases()}
        print("PATH_ORACLE", json.dumps(expected))
        Path(sys.argv[2]).write_text(json.dumps(expected))
    else:
        run(int(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
