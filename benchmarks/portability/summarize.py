"""Show end-to-end results and the device counters during the public call."""
import json
import sys
import tarfile
from statistics import mean

if __package__:
    from .evidence import rank_traffic
else:
    from evidence import rank_traffic


def emit(key, record):
    print(key, json.dumps(record, separators=(",", ":"), ensure_ascii=True, allow_nan=False))


def counters(row):
    start = (row.get("observe_started_unix_ns") or 0) / 1e9
    out = []
    # CUDA ordinals may be remapped. Report the physical inventory,
    # including idle devices, without inferring rank identity from index.
    for i in sorted({sample[1] for sample in row["monitor"] if sample[1] is not None}):
        selected = [s for s in row["monitor"] if s[1] == i
                    and row.get("bfs_start_s", 0) <= s[0]/1e9-start <= row.get("bfs_end_s", float("inf"))]
        entry = {"device": i, "scope": "NVIDIA_SMI_INDEX", "samples": len(selected)}
        for field, col in (("gpu_pct", 2), ("memory_pct", 3), ("used_mib", 4), ("power_w", 6)):
            values = [s[col] for s in selected if s[col] is not None]
            if values:
                entry[field] = {"mean": mean(values), "max": max(values)}
        out.append(entry)
    return out


def nested(value, field="product_launch"):
    if isinstance(value, list):
        for part in value:
            yield from nested(part, field)
    if isinstance(value, dict):
        for key, part in value.items():
            if key == field and part:
                yield part
            else:
                yield from nested(part, field)


def summarize(path):
    with tarfile.open(path, "r:gz") as f:
        emit("HARDWARE", json.load(f.extractfile("hardware.json")))
        for name, row in json.load(f.extractfile("comparison.json")).items():
            bulk = {"monitor", "execution_selection", "rank_plans", "plan", "memory_selection",
                    "segment_memory_by_rank", "segment_memory", "layer_seconds", "layer_committed_seconds",
                    "autotune", "capacity_recovery", "owner_layout_selection", "transport_selection",
                    "rank_layout", "live_decision", "session_policy"}
            emit("OBSERVED", {**{k: v for k, v in row.items() if k not in bulk}, **rank_traffic(row)})
            if "monitor" in row:
                emit("GPU_DURING_CALL", counters(row))
            # Keep construction, admission and execution distinct. Only
            # summarize the existing sanitized public report after the run.
            seen = set()
            for objectives in nested(row, "basis_objectives"):
                identity = json.dumps(objectives, sort_keys=True)
                if identity not in seen:
                    emit("BASIS", dict(case=name, objectives=objectives))
                    seen.add(identity)
            for scope in ("session_policy", "execution_selection", "transport_selection", "owner_layout_selection"):
                selection = row.get(scope) or {}
                if isinstance(selection, dict) and selection:
                    for branch in (None, "screening", "final_round"):
                        data = selection if branch is None else selection.get(branch)
                        if not isinstance(data, dict):
                            continue
                        if data.get("candidates"):
                            emit("CATALOGUE", dict(case=name, scope=scope, branch=branch,
                                                   candidates=data["candidates"]))
                        for trial in data.get("attempts") or ():
                            if isinstance(trial, dict) and trial.get("live_decision"):
                                emit("LIVE_DECISION", dict(case=name, scope=scope, branch=branch,
                                     candidate=trial.get("candidate"), decision=trial["live_decision"]))
                            if not isinstance(trial, dict) or trial.get("peer_bytes") is None:
                                continue
                            emit("PAIR_PAYLOAD", dict(case=name, scope=scope, branch=branch,
                                 candidate=trial.get("candidate"),
                                 devices=(trial.get("orbit_execution") or {}).get("devices"),
                                 owner_ends=(trial.get("fixed_domain") or {}).get("owner_ends"),
                                 sent_bytes=trial.get("sent_bytes"), peer_bytes=trial["peer_bytes"],
                                 last_peer_bytes=trial.get("last_peer_bytes")))
                        for offer in data.get("resident_layout_offers") or ():
                            if not isinstance(offer, dict):
                                continue
                            emit("LAYOUT_OFFER", dict(case=name, branch=branch,
                                 **{k: offer.get(k) for k in ("candidate", "control", "incumbent",
                                    "probe", "purchased", "reason", "hard_seconds")},
                                 certified_inputs=(offer.get("remaining_states") or {}).get("path_certified"),
                                 net_seconds={k: scenario.get("decision_seconds")
                                              for k, scenario in (offer.get("posteriors") or {}).items()}))
                        emit("SELECTION", dict(scope=scope, branch=branch,
                             decision={k: v for k, v in data.items() if not isinstance(v, (dict, list))},
                             evidence={k: data.get(k) for k in ("resident_probe_proposal", "compared_seconds", "screening_deferred_candidates",
                             "affine_reachability", "resident_layout_decisions", "coordinate_layout_comparisons",
                             "opening_contrasts", "opening_transferable_contrasts", "production_replay", "allocated_replay",
                             "experiment_value", "probe_decisions", "certified_replay", "capacity_replans",
                             "screen_plan", "arena_placements", "placement_sources", "placement_windows",
                             "placement_checkpoints", "exchange_contrasts", "pilot_value", "cold_cut_opening", "basis_replay_values", "deepen_decision", "hash_storage_proof") if k in data},
                             attempts=[{k: v for k, v in a.items() if not isinstance(v, (dict, list))}
                                       for a in data.get("attempts") or () if isinstance(a, dict)]))
            for rank in row.get("segment_memory_by_rank") or [row.get("segment_memory")]:
                if isinstance(rank, dict):
                    emit("RANK", {k: v for k, v in rank.items() if not isinstance(v, (dict, list))})
            for launch in nested([row.get("segment_memory_by_rank"), row.get("segment_memory"),
                                  row.get("rank_plans"), {"product_launch": row.get("product_launch")}]):
                emit("KERNEL", launch)


if __name__ == "__main__":
    summarize(sys.argv[1])
