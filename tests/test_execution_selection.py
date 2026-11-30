from time import monotonic

import pytest

from multigpubfs.execution_selection import choose_execution, confirms_execution, prefer_admitted_orbit
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.process_control import NativeGraphAdmissionError, ProfileBudgetExpired


def _binary_graph():
    # Its first coordinate follows x -> 2*x or 2*x+1 mod 2**30.
    modulus = 1 << 30
    return GraphDefinition.matrix(
        2, 1, [([2, 0, 0, 1], modulus), ([2, 1, 0, 1], modulus)], [0, 1]
    )


def _layers(depth):
    return [1, *(1 << index for index in range(depth))]


def _prefix_report(depth, seconds, peak=None):
    return {
        "status": "INCOMPLETE",
        "reason": "PROFILE_LAYER_LIMIT",
        "layer_sizes": _layers(depth),
        "bfs_seconds": seconds,
        "physical_peak_bytes_by_rank": peak,
    }


def test_execution_selection_compares_only_matched_prefixes():
    calls = []

    def launch(candidate, target, depth, phase_end):
        assert monotonic() < phase_end
        calls.append((candidate, target))
        if candidate == "unmatched":
            return _prefix_report(depth - 1, 1.0)
        return _prefix_report(depth, {"generic": 10.0, "orbit": 6.0}[candidate])

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit", "unmatched", "fourth"), "balanced", monotonic() + 2, launch
    )
    assert selected == "orbit"
    assert evidence["scope"] == "MATCHED_PREFIX"
    assert evidence["matched_depth"] == evidence["pilot_depth"]
    assert evidence["cpu_prefix"]["layer_sizes"][:4] == [1, 1, 2, 4]
    assert evidence["cpu_prefix"]["checked_edges"] <= 12_000
    assert [candidate for candidate, _ in calls] == ["generic", "orbit", "unmatched"]
    assert len({target for _, target in calls}) == 3
    assert confirms_execution(evidence, _prefix_report(evidence["matched_depth"] + 1, 5.0))
    assert not confirms_execution(evidence, _prefix_report(evidence["matched_depth"] - 1, 5.0))


def test_sparse_prefix_does_not_discard_measured_dense_winner():
    def launch(candidate, target, depth, phase_end):
        return _prefix_report(depth, 1.0 if candidate == "dense" else 2.0)

    selected, evidence = choose_execution(_binary_graph(), ("generic", "dense"), "balanced",
                                          monotonic() + 2, launch, dense_domains={"dense": 1 << 40})
    assert selected == "dense"
    assert evidence["attempts"][1]["density_estimate"] == "SPARSE_PREFIX"


@pytest.mark.parametrize("refused", [False, True])
def test_admitted_alternative_replaces_refusal_but_not_baseline_timeout(refused):
    def launch(candidate, target, depth, phase_end):
        if candidate == "generic":
            if refused:
                raise NativeGraphAdmissionError("does not fit", "GENERIC_DISTRIBUTED_NO_CAPACITY")
            raise ProfileBudgetExpired("pilot deadline")
        return dict(_prefix_report(1, 1.0), reason="TIME_LIMIT")

    selected, evidence = choose_execution(_binary_graph(), ("generic", "orbit"), "maxmemory",
                                          monotonic() + 2, launch)
    assert selected == ("orbit" if refused else "generic")
    assert evidence["status"] == ("ADMISSION_ONLY_UNVERIFIED" if refused else "INCONCLUSIVE")
    assert not confirms_execution(evidence, _prefix_report(2, 5.0))


@pytest.mark.parametrize("preset,status,compared,expected", [
    ("balanced", "INCONCLUSIVE", (), "dihedral_dense"),
    ("balanced", "MEASURED", ("generic", "ranked_dense"), "dihedral_dense"),
    ("balanced", "MEASURED", ("generic", "dihedral_dense"), "generic"),
    ("maxmemory", "INCONCLUSIVE", (), "generic"),
])
def test_certified_local_orbit_is_eligible_when_its_pilot_has_no_comparable_work(
    monkeypatch, preset, status, compared, expected,
):
    from multigpubfs import _topspin

    n, repeat = 17, 6
    generators = []
    for swaps in ((0,), range(0, n - 1, 2), range(1, n - 1, 2)):
        row = list(range(n))
        for position in swaps:
            row[position], row[position + 1] = position + 1, position
        generators.append(row)
    graph = GraphDefinition.permutation(generators, [*range(n - repeat), *([n - repeat] * repeat)])
    request = _topspin.dihedral_request(graph, None)
    inventory = [{"free_bytes": 34_070_331_392, "additional_reserve_bytes": 2 << 30}] * 8
    monkeypatch.setattr(_topspin, "_invoke", lambda *_: pytest.fail("redundant ABI probe"))
    plan = _topspin.admit_frontier(graph, "native", {}, tuple(range(8)), request, inventory, v2_available=True)
    assert plan["max_seconds"] is None
    assert plan["allocated_rank_domain"] == 494_010_316_800
    assert max(plan["guarded_minimum_bytes_by_rank"]) == 23_223_877_624

    evidence = {"status": status, "selected": "generic", "compared_candidates": compared}
    assert prefer_admitted_orbit(preset, evidence, plan, 8) == expected
    if expected == "dihedral_dense":
        assert evidence["status"] == "STRUCTURAL_FALLBACK_UNVERIFIED"
        assert evidence["speed_status"] == "UNVERIFIED"
        assert evidence["fallback_evidence"]["local_generators"] == 2


def test_execution_selection_rejects_wrong_layers_beyond_cpu_prefix():
    def launch(candidate, target, depth, phase_end):
        report = _prefix_report(depth, 10.0)
        if candidate == "bad":
            report["layer_sizes"][-1] += 1
        return report

    with pytest.raises(RuntimeError, match="EXECUTION_PILOT_PREFIX_MISMATCH"):
        choose_execution(_binary_graph(), ("generic", "bad"), "balanced", monotonic() + 2, launch)


@pytest.mark.parametrize("observed", [False, True])
def test_maxmemory_requires_physical_peaks_and_applies_ten_times_only_when_halved(observed):
    settings = {
        "generic": (1.0, [1200, 1100]),
        "partial_saving": (5.0, [700, 650]),
        "half_peak": (8.0, [560, 600]),
    }

    def launch(candidate, target, depth, phase_end):
        seconds, peaks = settings[candidate]
        return _prefix_report(depth, seconds, peaks if observed else None)

    selected, evidence = choose_execution(
        _binary_graph(), settings, "maxmemory", monotonic() + 2, launch
    )
    if observed:
        assert selected == "half_peak"
        assert evidence["status"] == "MEASURED"
        assert [row["slowdown_limit"] for row in evidence["attempts"]] == [4, 4, 10]
    else:
        assert selected == "generic"
        assert evidence["status"] == "PHYSICAL_PEAK_UNAVAILABLE"


def test_small_complete_graph_uses_baseline_without_gpu_pilots():
    graph = GraphDefinition.permutation([[1, 0]], [0, 1])

    def launch(*args):
        pytest.fail("GPU pilot on a tiny graph")

    selected, evidence = choose_execution(graph, ("generic", "orbit"), "balanced", monotonic() + 2, launch)
    assert selected == "generic"
    assert evidence["status"] == "SMALL_EXACT_GRAPH"
    assert evidence["cpu_prefix"]["layer_sizes"] == [1, 1]


@pytest.mark.parametrize("drift", [0, 65 << 20])
def test_maxmemory_retains_measured_balanced_if_no_compatible_lower_peak(drift):
    def launch(candidate, target, depth, phase_end):
        fastest = candidate == "orbit"
        report = _prefix_report(depth, 1.0 if fastest else 2.0, [1200 << 20, 1100 << 20])
        report.update(physical_devices_by_rank=["GPU-a", "GPU-b"],
                      physical_peak_scope="device_wide",
                      physical_baseline_bytes_by_rank=[100 << 20, (100 << 20) + (drift if fastest else 0)])
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit"), "maxmemory", monotonic() + 2, launch
    )
    assert selected == ("generic" if drift else "orbit")
    assert evidence["status"] == ("PHYSICAL_PEAK_UNAVAILABLE" if drift else "NO_ADMISSIBLE_MEMORY_GAIN")


@pytest.mark.parametrize("stamped, depth_gap", [(False, 0), (True, 0), (True, 2)])
def test_time_limited_prefix_compares_only_at_same_commit_boundary(stamped, depth_gap):
    def launch(candidate, target, depth, phase_end):
        faster = candidate == "orbit"
        depth -= depth_gap if faster else 0
        report = _prefix_report(depth, 10.0)
        if faster:
            report["reason"] = "TIME_LIMIT"
        if stamped:
            report["layer_committed_seconds"] = [
                layer * (0.1 if faster else 0.2) for layer in range(depth + 1)
            ]
        return report

    selected, evidence = choose_execution(
        _binary_graph(), ("generic", "orbit"), "balanced", monotonic() + 2, launch
    )
    assert selected == ("orbit" if stamped else "generic")
    if stamped:
        assert evidence["timing_basis"] == "commit_seconds"
        assert evidence["matched_depth"] == evidence["pilot_depth"] - depth_gap
