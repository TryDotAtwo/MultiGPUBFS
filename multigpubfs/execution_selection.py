"""Select exact traversal candidates with one bounded, comparable pilot."""

from itertools import islice
from math import isfinite
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic

from ._topspin import FrontierUnavailable
from .preset_policy import maxmemory_slowdown_limit
from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget


_CPU_EDGE_LIMIT = 12_000
_CPU_RAM_BYTES = 4 << 20
_CPU_SECONDS = 0.18
_PILOT_DEPTH = 23
_MIN_WORK = 4096
_PHYSICAL_BASELINE_TOLERANCE = 64 << 20
_FULL_REASONS = {"FRONTIER_EXHAUSTED", "GRAPH_EXHAUSTED"}
_PREFIX_REASONS = {"LAYER_CAPACITY_LIMIT", "PROFILE_LAYER_LIMIT"}
_TIME_REASONS = {"TIME_LIMIT", "DEADLINE"}
EXECUTION_MEMORY_REFUSALS = frozenset({
    "GENERIC_DISTRIBUTED_HEADROOM", "GENERIC_DISTRIBUTED_NO_CAPACITY",
    "GENERIC_DISTRIBUTED_EMPTY_BOUND", "GENERIC_VRAM_CAPACITY", "REQUESTED_CAPACITY_EXCEEDS_ADMISSION",
    "DENSE_BITMAP_NO_VRAM", "DENSE_BITMAP_PARENT_NO_VRAM", "SORTED_ADMISSION_HEADROOM",
    "SORTED_ADMISSION_NO_CAPACITY", "SORTED_EMPTY_BOUND", "SORTED_OWNER_ADMISSION_NO_CAPACITY",
    "REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION", "SEGMENTED_ADMISSION_HEADROOM", "SEGMENTED_NO_CAPACITY",
})


def _cpu_prefix(graph, deadline):
    sizes = [1]
    edges = 0

    def receipt(reason):
        return {"layer_sizes": sizes, "checked_edges": edges, "stop": reason}

    width = graph.state_elements
    if width > 256:
        return receipt("WIDTH_LIMIT")
    state_limit = _CPU_RAM_BYTES // (128 + 40 * width)
    start = tuple(graph.start)
    seen = {start}
    frontier = seen.copy()
    generators = graph.generator_count
    for _ in range(_PILOT_DEPTH):
        if edges + generators * len(frontier) > _CPU_EDGE_LIMIT:
            return receipt("EDGE_LIMIT")
        following = set()
        for parent in sorted(frontier):
            parent = list(parent)
            for generator in range(generators):
                if monotonic() >= deadline:
                    return receipt("TIME_LIMIT")
                child = tuple(graph.successor(parent, generator))
                edges += 1
                if child in seen or child in following:
                    continue
                if len(seen) + len(following) >= state_limit:
                    return receipt("MEMORY_LIMIT")
                following.add(child)
        if not following:
            return receipt("EXHAUSTED")
        seen.update(following)
        frontier = following
        sizes.append(len(frontier))
    return receipt("DEPTH_LIMIT")


def _check_prefix(sizes, complete, known, known_complete):
    overlap = min(len(sizes), len(known))
    if (sizes[:overlap] != known[:overlap] or
            complete and len(sizes) < len(known) or
            known_complete and len(known) < len(sizes)):
        raise RuntimeError("EXECUTION_PILOT_PREFIX_MISMATCH")


def _observed_memory(report):
    peaks = report.get("physical_peak_bytes_by_rank")
    devices = report.get("physical_devices_by_rank")
    baseline = report.get("physical_baseline_bytes_by_rank")
    if (not isinstance(peaks, (list, tuple)) or not peaks or
            not all(type(peak) is int and peak > 0 for peak in peaks)):
        return {}
    if devices is not None and (not isinstance(devices, (list, tuple)) or len(devices) != len(peaks)):
        return {}
    if baseline is not None and (
        not isinstance(baseline, (list, tuple)) or len(baseline) != len(peaks) or
        any(type(value) is not int or not 0 <= value < peak for value, peak in zip(baseline, peaks))
    ):
        return {}
    return {
        "physical_peak_bytes_by_rank": list(peaks),
        "physical_peak_scope": report.get("physical_peak_scope"),
        "physical_devices_by_rank": None if devices is None else list(devices),
        "physical_baseline_bytes_by_rank": None if baseline is None else list(baseline),
    }


def _compatible_memory(row, reference):
    peaks = row.get("physical_peak_bytes_by_rank")
    if not peaks or len(peaks) != len(reference["physical_peak_bytes_by_rank"]):
        return False
    if (row["physical_peak_scope"] != reference["physical_peak_scope"] or
            row["physical_devices_by_rank"] != reference["physical_devices_by_rank"]):
        return False
    baseline = row["physical_baseline_bytes_by_rank"]
    reference_baseline = reference["physical_baseline_bytes_by_rank"]
    if baseline is None or reference_baseline is None:
        return baseline is reference_baseline
    return all(abs(current - previous) <= _PHYSICAL_BASELINE_TOLERANCE
               for current, previous in zip(baseline, reference_baseline))


def _choose_measured(preset, reports, evidence):
    base, *alternatives = reports
    compatible = [row for row in alternatives if row["scope"] == base["scope"]
                  and row["last_depth"] == base["last_depth"]]
    if not compatible:
        return base["candidate"], evidence
    comparable = [base, *compatible]

    # Use identical timing boundaries across arms. Some engines only expose the
    # native expansion time for the entire capped run.
    stamp_arms = sum(row["commit_seconds"] is not None for row in comparable)
    native_arms = sum(row["native_seconds"] is not None for row in comparable)
    use_stamp = base["scope"] == "MATCHED_PREFIX" and base["commit_seconds"] is not None and (
        base["native_seconds"] is None or stamp_arms >= native_arms
    )
    timing = "commit_seconds" if use_stamp else "native_seconds"
    if base[timing] is None:
        return base["candidate"], evidence
    comparable = [row for row in comparable if row[timing] is not None]
    if len(comparable) < 2:
        return base["candidate"], evidence
    fastest = min(comparable, key=lambda row: row[timing])
    margin = 0.9 if base["scope"] == "MATCHED_PREFIX" else 1.0
    balanced = fastest if preset == "maxmemory" or fastest[timing] < margin * base[timing] else base
    evidence.update(scope=base["scope"], timing_basis=timing, matched_depth=base["last_depth"],
                    matched_states=base["states"], balanced_reference=balanced["candidate"],
                    matched_layer_sizes=base["layer_sizes"], compared_candidates=[row["candidate"] for row in comparable])
    if preset == "balanced":
        return balanced["candidate"], dict(evidence, status="MEASURED")

    reference_peaks = balanced.get("physical_peak_bytes_by_rank")
    if not reference_peaks:
        return base["candidate"], dict(evidence, status="PHYSICAL_PEAK_UNAVAILABLE")
    reference = max(reference_peaks)
    admissible = []
    compared_memory = False
    for row in comparable:
        if not _compatible_memory(row, balanced):
            continue
        compared_memory |= row is not balanced
        baseline = row["physical_baseline_bytes_by_rank"]
        reference_baseline = balanced["physical_baseline_bytes_by_rank"]
        peaks = row["physical_peak_bytes_by_rank"]
        peak = (max(value + abs(idle - ref_idle) for value, idle, ref_idle in
                    zip(peaks, baseline, reference_baseline)) if baseline is not None else max(peaks))
        slowdown = row[timing] / balanced[timing]
        limit = maxmemory_slowdown_limit(reference, peak)
        row.update(slowdown_vs_balanced=slowdown, slowdown_limit=limit, guarded_peak_bytes=peak)
        if peak < reference and slowdown <= limit:
            admissible.append((peak, row[timing], row["candidate"]))
    if not admissible:
        if compared_memory:
            return balanced["candidate"], dict(evidence, status="NO_ADMISSIBLE_MEMORY_GAIN")
        return base["candidate"], dict(evidence, status="PHYSICAL_PEAK_UNAVAILABLE")
    return min(admissible)[2], dict(evidence, status="MEASURED")


def _seconds(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def _align_balanced_prefixes(reports, stamps):
    base, *alternatives = reports
    if base["scope"] == "FULL_BFS" and any(row["scope"] == "FULL_BFS" for row in alternatives):
        return reports
    base_stamps = stamps.get(base["candidate"])
    if not base_stamps:
        return reports
    depths = []
    for row in alternatives:
        if row["scope"] == base["scope"] and row["last_depth"] == base["last_depth"]:
            if ((row["commit_seconds"] is not None and base["commit_seconds"] is not None) or
                    (row["native_seconds"] is not None and base["native_seconds"] is not None)):
                return reports
        row_stamps = stamps.get(row["candidate"])
        if row_stamps:
            depth = min(row["last_depth"], base["last_depth"])
            if (_seconds(row_stamps[depth] - row_stamps[0]) is not None and
                    _seconds(base_stamps[depth] - base_stamps[0]) is not None and
                    sum(base["layer_sizes"][:depth + 1]) >= _MIN_WORK):
                depths.append(depth)
    if not depths:
        return reports
    depth = max(depths)
    sizes = base["layer_sizes"][:depth + 1]
    comparable = []
    for row in reports:
        arm = stamps.get(row["candidate"])
        if arm and len(arm) > depth:
            comparable.append(dict(row, scope="MATCHED_PREFIX", last_depth=depth, layer_sizes=sizes,
                                   states=sum(sizes), native_seconds=None,
                                   commit_seconds=_seconds(arm[depth] - arm[0])))
    return comparable


def confirms_execution(selection, report):
    """Check a production result against the recorded pilot before reuse."""
    expected = tuple(selection.get("matched_layer_sizes", ()))
    if selection["status"] not in {"MEASURED", "NO_ADMISSIBLE_MEMORY_GAIN"} or not expected:
        return False
    actual = tuple(report["layer_sizes"])
    complete = report["status"] == "COMPLETE"
    pilot_complete = selection["scope"] == "FULL_BFS"
    _check_prefix(actual, complete, expected, pilot_complete)
    return len(actual) >= len(expected) and (not pilot_complete or complete)


def prefer_admitted_orbit(preset, selection, orbit, world):
    """Use a certified local-action majority when a pilot can't rank full plans."""
    status = selection["status"]
    orbit_compared = "dihedral_dense" in selection.get("compared_candidates", ())
    if (preset != "balanced" or status not in {"INCONCLUSIVE", "ADMISSION_ONLY_UNVERIFIED", "MEASURED"}
            or orbit_compared
            or orbit is None or world < 2 or not orbit.get("rotation_full_domain")
            or orbit["allocated_rank_domain"] < _MIN_WORK):
        return selection["selected"]
    local, total = orbit["orbit_local_generators"], len(orbit["rotation_moves"])
    if 2 * local <= total:
        return selection["selected"]
    # Within-orbit actions never send state payload to another rank. This
    # is a bound on candidate traffic, not a prediction of elapsed time.
    selection.update(selected="dihedral_dense", speed_status="UNVERIFIED",
                     status="STRUCTURAL_FALLBACK_UNVERIFIED",
                     fallback_evidence={"kind": "CERTIFIED_ORBIT_LOCAL_ACTIONS", "pilot_status": status,
                                        "local_generators": local,
                                        "generator_count": total, "rank_domain": orbit["allocated_rank_domain"]})
    return selection["selected"]


def choose_execution(graph, candidates, preset, deadline, launch, *, first_probe=None, dense_domains=None,
                     fallback=None, pilot_depth=None, excluded=None, admitted_fallback=False):
    """Return an ID and evidence, with the first ID as the exact fallback.

    `launch(candidate, target, depth, phase_end)` must isolate the candidate
    and honor its absolute deadline. Any physical peaks must use the same
    hardware and sampling scope across arms. A prefix winner covers only the
    measured layers. A certified work estimate may choose a shallower common
    `pilot_depth` when the default depth would exceed the startup budget.
    """
    candidates = tuple(dict.fromkeys(islice(candidates, 3)))
    if not candidates:
        raise ValueError("EXECUTION_CANDIDATES_REQUIRED")
    if preset not in ("balanced", "maxmemory"):
        raise ValueError("EXECUTION_PRESET_INVALID")
    if pilot_depth is not None and (type(pilot_depth) is not int or not 1 <= pilot_depth <= _PILOT_DEPTH):
        raise ValueError("EXECUTION_PILOT_DEPTH_INVALID")
    base = candidates[0]
    fallback = base if fallback is None else fallback
    started = monotonic()
    evidence = {"status": "INCONCLUSIVE", "candidates": list(candidates), "attempts": []}
    if excluded is not None:
        evidence["excluded"] = excluded

    def finish(selected=None, decision=None):
        selected = fallback if selected is None else selected
        return selected, dict(evidence if decision is None else decision,
                              selected=selected, seconds=monotonic() - started)

    if admitted_fallback:
        evidence.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    if len(candidates) < 2 or deadline <= started:
        return finish()
    cpu = evidence["cpu_prefix"] = _cpu_prefix(graph, min(deadline, started + _CPU_SECONDS))
    known = tuple(cpu["layer_sizes"])
    cpu_full = cpu["stop"] == "EXHAUSTED"
    if cpu_full and sum(known) < _MIN_WORK:
        if not admitted_fallback:
            evidence["status"] = "SMALL_EXACT_GRAPH"
        return finish()
    # One extra allowed expansion observes the empty frontier when the CPU
    # proved the exhaustion depth.
    depth = evidence["pilot_depth"] = len(known) if cpu_full else (pilot_depth or _PILOT_DEPTH)
    order = candidates if first_probe not in candidates else (first_probe, *(c for c in candidates if c != first_probe))
    dense_domains = dense_domains or {}
    observed = []
    reports = {}
    stamps = {}
    runnable = set()
    baseline_refusal = None
    with TemporaryDirectory(prefix="mgbfs-execution-pilots-") as directory:
        for index, candidate in enumerate(order):
            now = monotonic()
            # Reserve time for the primary comparison. The optional third
            # arm uses what is left once the first two return.
            phase_end = now + (deadline - now - 0.5) / (2 if index == 0 else 1)
            attempt = {"candidate": candidate}
            evidence["attempts"].append(attempt)
            if phase_end - now < 0.35:
                attempt["reason"] = "STARTUP_BUDGET"
                break
            try:
                with profile_budget(phase_end):
                    report = launch(candidate, Path(directory) / str(index), depth, phase_end)
            except (NativeGraphAdmissionError, ProfileBudgetExpired, TimeoutExpired, FrontierUnavailable) as error:
                attempt.update(reason=type(error).__name__, wall_seconds=monotonic() - now)
                if isinstance(error, NativeGraphAdmissionError) and error.native_code:
                    attempt["admission"] = error.native_code
                    if candidate == base and error.native_code in EXECUTION_MEMORY_REFUSALS:
                        baseline_refusal = error.native_code
                continue
            except RuntimeError as error:
                if str(error) != "AUTOTUNE_PILOT_WALL_DEADLINE" and not str(error).startswith(
                        ("NATIVE_EXECUTION_TIMEOUT:", "NATIVE_STARTUP_QUERY_TIMEOUT:")):
                    raise
                attempt.update(reason="PILOT_DEADLINE", wall_seconds=monotonic() - now)
                continue

            sizes = tuple(report.get("layer_sizes", ()))
            reason = report.get("reason")
            complete = report.get("status") == "COMPLETE" and reason in _FULL_REASONS
            attempt.update(reason=reason, wall_seconds=monotonic() - now, last_depth=len(sizes) - 1)
            if not sizes or sizes[0] != 1 or any(type(size) is not int or size <= 0 for size in sizes):
                raise RuntimeError("EXECUTION_PILOT_INVALID_LAYERS")
            _check_prefix(sizes, complete, known, cpu_full)
            for previous, previous_complete in observed:
                _check_prefix(sizes, complete, previous, previous_complete)
            observed.append((sizes, complete))
            states = sum(sizes)
            if complete or (report.get("status") == "INCOMPLETE" and reason in _PREFIX_REASONS | _TIME_REASONS):
                runnable.add(candidate)
            if not complete and max(sizes) * 64 < dense_domains.get(candidate, 0):
                attempt["density_estimate"] = "SPARSE_PREFIX"
            if states < _MIN_WORK or monotonic() > deadline:
                continue
            committed = report.get("layer_committed_seconds") or ()
            commit = None
            if len(committed) == len(sizes) and all(
                type(value) in (int, float) and isfinite(value) for value in committed
            ) and all(previous <= following for previous, following in zip(committed, committed[1:])):
                commit = _seconds(committed[-1] - committed[0])
                if commit is not None:
                    stamps[candidate] = committed
            capped = reason in _PREFIX_REASONS and len(sizes) == depth + 1
            timed = reason in _TIME_REASONS and commit is not None and preset == "balanced"
            if not complete and (report.get("status") != "INCOMPLETE" or not (capped or timed)):
                continue
            # A time limit may include unfinished work after the final commit.
            # Only timestamps taken at the layer boundary are comparable then.
            attempt.update(scope="FULL_BFS" if complete else "MATCHED_PREFIX", states=states,
                           native_seconds=None if timed else _seconds(report.get("bfs_seconds")),
                           commit_seconds=commit, layer_sizes=list(sizes))
            attempt.update(_observed_memory(report))
            reports[candidate] = attempt
    if base not in reports:
        if baseline_refusal:
            evidence["baseline_refusal"] = baseline_refusal
            if runnable or admitted_fallback:
                evidence.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
                if fallback not in runnable and runnable:
                    fallback = next(candidate for candidate in candidates if candidate in runnable)
        return finish()
    comparable = [reports[key] for key in candidates if key in reports]
    if preset == "balanced":
        comparable = _align_balanced_prefixes(comparable, stamps)
    selected, decision = _choose_measured(preset, comparable, evidence)
    if admitted_fallback and decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE"}:
        decision.update(status="ADMISSION_ONLY_UNVERIFIED", speed_status="UNVERIFIED")
    if decision["status"] in {"INCONCLUSIVE", "PHYSICAL_PEAK_UNAVAILABLE", "ADMISSION_ONLY_UNVERIFIED"}:
        selected = fallback
    else:
        decision.pop("speed_status", None)
    return finish(selected, decision)
