"""Checks for a certified owner cut, its replay price and actual installation."""
from bisect import bisect_right
from itertools import product
from time import monotonic

import pytest

from multigpubfs import GraphDefinition, execution_selection as selection, memory_admission as memory
from multigpubfs.owner_layout_evidence import affine_owner_bounds
from multigpubfs.pilot_value import layout_probe_value
from multigpubfs.production_selection import require_native_selection
from test_execution_selection import _binary_graph, _mixed_pull_ranks, _prefix_report


def test_crossing_inequalities_include_wrap_skew_dependent_rows_and_label_multiplicity():
    # Deliberately include a many-to-one generator, repeated labels, a
    # dependent high digit and low changes after a high translation.
    for q, world in ((3, 4), (4, 3), (5, 2), (4, 2)):
        linear = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        shear = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
        dependent = [[1, 0, 0], [0, 0, 0], [1, 1, 0]]
        maps = [linear, shear, dependent, linear, linear, linear]
        shifts = [[0, 1, 0], [0, 0, q-1], [0, 1, 0], [1, 0, 1], [1, 0, 1], [0, 0, q-1]]
        domain = q ** 3
        rows, extra = divmod(domain, world)
        cuts = [j * rows + min(j, extra) for j in range(1, world)]
        nodes = tuple(i // 2 for i in range(world))
        for matrix, delta in zip(maps, shifts):
            certificate = dict(prime=q, domain=domain, move_linear=[matrix], move_deltas=[delta])
            forecast = affine_owner_bounds(certificate, world, rank_nodes=nodes)
            cyclic = interval = cross = 0
            for digits in product(range(q), repeat=3):
                parent = sum(d * q**i for i, d in enumerate(digits))
                child = sum((sum(a*b for a, b in zip(row, digits)) + bias) % q * q**i
                            for i, (row, bias) in enumerate(zip(matrix, delta)))
                cyclic += parent % world != child % world
                interval += bisect_right(cuts, parent) != bisect_right(cuts, child)
                cross += nodes[parent % world] != nodes[child % world]
            assert forecast["cyclic_crossings_lower"] <= cyclic
            assert forecast["interval_crossings_upper"] >= interval
            assert (forecast["cyclic_node_crossings_lower"] or 0) <= cross
        forecast = affine_owner_bounds(dict(prime=q, domain=domain, move_linear=maps, move_deltas=shifts), world)
        assert forecast["labelled_arcs"] == domain * len(maps)


def _catalog(preset, *, interval=True, joint=False):
    d, q = 4, 53
    unit = [int(i == j) for i in range(d) for j in range(d)]
    moves = []
    for i in range(d - 1):
        for sign in (1, -1):
            matrix = unit.copy()
            matrix[d * i + i + 1] = sign % q
            moves.append((matrix, q))
    graph = GraphDefinition.matrix(d, d, moves, unit)
    features = dict.fromkeys((
        "permutation_bitmap_v1", "bitmap_dense_frontier_v1", "permutation_bitmap_position_orbits_v1",
        "segmented_packet_transport_v1", "bitmap_dense_product_rank_v1", "bitmap_dense_mixed_rank_v1",
        memory.BITMAP_MIXED_WIDE_ABI, memory.BITMAP_AFFINE_ABI, memory.BITMAP_MIXED_INTERVAL_ABI,
        memory.AFFINE_SPARSE_GENERATION.capability,
    ), True)
    if interval:
        features[memory.BITMAP_AFFINE_INTERVAL_ABI] = True
    if joint:
        features[memory.BITMAP_AFFINE_INTERVAL_LAYOUT_ABI] = True
        features[memory.BITMAP_AFFINE_LAYOUT_ABI] = True
    diagnostics = {}
    arm = memory.automatic_affine_coordinates(
        graph, preset, features, {}, {}, lambda: [dict(free_bytes=12 << 30)] * 2,
        adapter="matrix", compact_allowed=True, topology=(True, ["node", "node"]), diagnostics=diagnostics)
    assert arm, diagnostics
    return {item.recipe.candidate: item for item in (arm, *arm.alternatives)}


def test_catalog_respects_negotiated_abi_and_operator():
    old = _catalog("balanced", interval=False)
    new = _catalog("balanced")
    assert not old.keys() & memory.DENSE_LAYOUT_CONTROLS.keys()
    pairs = {key: row for key, row in new.items() if key in memory.DENSE_LAYOUT_CONTROLS}
    assert len(pairs) == 2
    for key, row in pairs.items():
        ref = new[memory.DENSE_LAYOUT_CONTROLS[key]]
        assert row.recipe.operator_certificate == ref.recipe.operator_certificate
        assert row.recipe.proposal["bounds"]["qualifies"]
        assert row.memory.workers.dense_mixed_interval == "1"
        assert "bitmap_owner_layout" not in row.memory.launch_options
        assert not selection.admission_only_execution_eligible(key)


def test_layout_value_charges_replay_and_distinguishes_domain_from_remaining_work():
    sizes = [1, 1, 2, 4, 8, 16, 32, 64, 128]
    stamps = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    assert not layout_probe_value(sizes, stamps, 1 << 32, 200, 199)["probe"]
    assert not layout_probe_value(sizes, stamps, 1 << 32, 100, 200)["probe"]
    assert not layout_probe_value(sizes, stamps, 257, 130, 300)["probe"]
    value = layout_probe_value(sizes, stamps, 1 << 32, 130, 300)
    assert value["probe"] and value["remaining_states"]["growth"] < value["remaining_states"]["full_box"]


@pytest.mark.parametrize("preset,issue", [
    ("balanced", None), ("maxmemory", None), ("balanced", "wrong_owner"),
    ("balanced", "timeout"), ("maxmemory", "unmatched_program"), ("balanced", "slower"),
    ("balanced", "different_group"), ("balanced", "route_gain"), ("balanced", "route_pressure"),
    ("balanced", "route_timeout"), ("balanced", "route_drift"), ("balanced", "route_no_resize"),
    ("balanced", "route_slow"), ("balanced", "program_both"), ("balanced", "program_tight"),
    ("balanced", "program_drift"), ("balanced", "program_reverse"), ("balanced", "program_timeout"),
    ("balanced", "program_loses"), ("balanced", "basis_recovers"), ("balanced", "basis_trails"),
    ("balanced", "basis_timeout"), ("balanced", "basis_receipt"),
])
def test_bound_reuses_canonical_prefix_and_requires_actual_matched_layout(monkeypatch, preset, issue):
    graph = _binary_graph()
    joint = str(issue).startswith("basis_")
    catalog = _catalog(preset, joint=joint)
    arithmetic = str(issue).startswith("program_")
    if str(issue).startswith("route_"):
        # Exercise the original width-only portfolio on a runtime
        # without a negotiated compact arithmetic operator.
        catalog = {k: v for k, v in catalog.items() if v.recipe.operator is None}
    control = "ranked_dense_affine_matrix"
    if preset == "maxmemory":
        control += "_sparse_normal_geometry"
    partner = next(k for k in catalog if memory.DENSE_LAYOUT_CONTROLS.get(k) == control)
    transformed = next((k for k in catalog if memory.DENSE_LAYOUT_CONTROLS.get(k) == partner), None)
    if joint:
        assert transformed
    arms = ("current", *catalog, "other")
    domain = catalog[control].rank_domain
    recipes = {key: item.recipe.evidence() for key, item in catalog.items()}
    calls, widths, clock = [], [], [monotonic()]
    adaptive = arithmetic or str(issue).startswith("route_")
    op_pair = {k: v for k,v in catalog.items() if v.recipe.operator and not v.recipe.color_control
               and v.recipe.frontier_bits == 3 and v.recipe.owner_layout == "mixed-rank-interval"}
    if arithmetic:
        alternate, = op_pair
        alternate_control = memory.DENSE_LAYOUT_CONTROLS[alternate]
    monkeypatch.setattr(selection, "monotonic", lambda: clock[0])

    def launch(key, output, depth, cutoff, *, hash_row_ceiling=None, route_batch=None):
        widths.append(route_batch)
        wide = route_batch is not None and route_batch > 512
        changed = arithmetic and key in (alternate, alternate_control)
        if changed and issue == "program_timeout":
            raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
        if wide and issue == "route_timeout":
            raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
        batch = route_batch or 512
        calls.append(key)
        assert key in (control, partner, transformed) or changed
        if hash_row_ceiling is not None:
            assert depth >= 16 and hash_row_ceiling == 1 << 15
            depth = 16
        recipe = recipes[key]
        ranks = _mixed_pull_ranks(domain, moves=6, batch=batch)
        for index, rank in enumerate(ranks):
            rows = domain // 2 + int(not index)
            rank.update(bitmap_coordinate_codec=recipe["coordinate_codec"],
                        bitmap_affine_coordinates=recipe["coordinate_certificate"],
                        bitmap_owner_layout=recipe.get("owner_layout", "cyclic"),
                        bitmap_owner_rows=rows, rows_per_bank=rows, bitmap_storage_bits_per_state=3,
                        bitmap_storage_bytes=24 * ((rows + 63) // 64), actual_queue_capacity=1024,
                        capacity_limit_per_rank=None)
            if adaptive:
                rank.update(actual_queue_capacity=batch * 3, queue_batch_ceiling=batch // 2,
                            transport_device_peak_bytes=batch * 128, transport_allocated_bytes=batch * 128,
                            storage_allocated_bytes=24, reserve_bytes=0, owner_control_allocated_bytes=0,
                            owner_spill_allocated_bytes=0, queues_allocated_bytes=0,
                            batch_route_scratch_bytes=32 * batch, frontier_workspace_bytes=4096)
                rank["packet_transport"].update(producer_rows=6 * batch)
                if issue == "route_no_resize" and wide:
                    rank["queue_batch_ceiling"] = 256
                if issue == "route_drift" and wide:
                    rank["packet_transport"]["tx_exchange_slots"] += 1
            if recipe.get("generation_operator"):
                op = recipe["generation_operator"]
                rank[op["receipt_field"]] = op["certificate"]
        seconds = 1.
        if key == partner or changed and key == alternate:
            if issue == "timeout":
                raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
            if issue == "wrong_owner":
                ranks[1]["bitmap_owner_layout"] = "cyclic"
            if issue == "unmatched_program":
                ranks[0].pop(recipe["generation_operator"]["receipt_field"])
            seconds = 1.5 if issue == "slower" else .6
        if joint and key == partner:
            # A lost parent remains a legitimate control for its descendants.
            seconds = .6 if issue == "basis_timeout" else 1.5
        if joint and key == transformed:
            if issue == "basis_timeout":
                raise RuntimeError("AUTOTUNE_PILOT_WALL_DEADLINE")
            if issue == "basis_receipt":
                ranks[-1]["bitmap_affine_coordinates"] = recipes[partner]["coordinate_certificate"]
            # 1.2 beats the immediate reference but loses to the incumbent.
            seconds = 1.2 if issue == "basis_trails" else .5
        if wide:
            seconds *= 1.1 if issue == "route_slow" else .7
        if changed:
            if issue == "program_drift":
                ranks[0]["packet_transport"]["tx_exchange_slots"] += 1
            seconds *= 1.1 if issue == "program_loses" else .7
        clock[0] += seconds + .2
        commits = [seconds * (2**i - 1) / 2**depth for i in range(depth+1)]
        if changed and issue == "program_reverse":
            commits[:-1] = [v / 4 for v in commits[:-1]]
        plan = dict(world=2, shards=1, batch=batch, queue_capacity=3 * batch if adaptive else 1024,
                    capacity=1 << 20, state_bytes=8, compact_transport=True)
        mode = "resident" if issue == "different_group" and key == partner else "isolated"
        return dict(_prefix_report(depth, seconds), world=2, graph_digest=graph.digest(), pilot_launch_mode=mode,
                    reason="PROFILE_HASH_FOOTPRINT" if hash_row_ceiling is not None else "PROFILE_LAYER_LIMIT",
                    layer_committed_seconds=commits,
                    segment_memory_by_rank=ranks, rank_plans=[plan] * 2)

    winner, result = selection.choose_execution(
        graph, arms, preset, clock[0] + 90, launch, dense_domains=dict.fromkeys(catalog, domain),
        dense_recipes=recipes, adaptive_layout_screen=True, capture_counts=lambda *args: False,
        allow_route_batch=adaptive, capacity_inventory=[
            dict(free_bytes=(4 << 30 if i and (issue == "route_pressure"
                                              or arithmetic and issue != "program_both") else 8 << 30),
                 additional_reserve_bytes=256 << 20) for i in range(2)],
        reference_storage=dict(minimum_bytes_per_row=28, total_bytes_by_rank=[28 * (1 << 14)] * 2,
                               optimistic_rows=1 << 15), hash_stop_supported=True)
    if arithmetic:
        opt = result["program_experiment"]
        assert opt["promoted"] == (issue in ("program_tight", "program_both")), opt.get("reason")
        assert widths[:2] == [None, None] and widths[2] == 512
        if issue == "program_reverse":
            assert opt["reason"] == "UNCONFIRMED_PHASE_GAIN"
        if issue == "program_both":
            assert opt["competing"][0]["kind"] == "route"
            assert result["route_batch_experiment"]["promoted"]
            assert calls[2:6] == [alternate_control, alternate, alternate_control, alternate]
            assert len(set(zip(calls, widths))) == len(calls)
            # Changing the tile does not erase the observed loss of the
            # reverse arithmetic choice under the paired response model.
            repeat = result["resident_experiments"][-1]
            assert repeat["offer"]["kind"] == "program"
            assert not repeat["offer"]["probe"]
            assert repeat["offer"]["reason"] == "NO_ROBUST_REPEAT_VALUE"
            assert len(calls) == 6
        if opt["promoted"]:
            partner = alternate
    elif adaptive and issue != "route_pressure":
        opt = result["route_batch_experiment"]
        assert opt["promoted"] == (issue == "route_gain"), opt.get("reason")
        assert widths[:2] == [None, None]
        assert widths[2:] == [1 << 14] * (1 if issue == "route_timeout" else 2)
    elif joint:
        assert calls == [control, partner, transformed], result.get("resident_layout_offers")
        assert result["resident_layout_offers"][-1]["control"] == partner
        assert result["resident_layout_offers"][-1]["incumbent"] == (
            partner if issue == "basis_timeout" else control)
    else:
        assert calls == [control, partner], result.get("resident_layout_offer")
    expected = (transformed if issue == "basis_recovers" else
                partner if issue == "basis_timeout" else control if issue and not adaptive else partner)
    assert winner == expected, result.get("coordinate_layout_comparisons")
    assert result["status"] == "FIXED_DOMAIN_CAPACITY" and result["speed_status"] == "UNVERIFIED"
    require_native_selection(result, dict.fromkeys(arms, True))
    production = launch(winner, None, 20, None, route_batch=1 << 14 if issue in ("route_gain", "program_both") else None)
    assert selection.confirms_execution(result, production)
    if issue == "basis_recovers":
        assert result["resident_layout_decisions"][winner]["matched_rates"]["improves"]
        result["dense_plan_recipes"][winner]["coordinate_request_digest"] = "0" * 64
        assert not selection.confirms_execution(result, production)
    if issue == "route_gain":
        production["segment_memory_by_rank"][0]["actual_queue_capacity"] -= 1
        assert not selection.confirms_execution(result, production)
    if not issue:
        production["segment_memory_by_rank"][1]["bitmap_owner_layout"] = "cyclic"
        assert not selection.confirms_execution(result, production)


def test_continuation_charges_restart_and_requires_two_busy_blocks():
    from math import log
    from multigpubfs.resident_route import continuation_cost, _block_share

    assert _block_share(1, 2) == pytest.approx(2 * log(2) - 1)
    assert _block_share(2, 1) + _block_share(1, 2) == pytest.approx(1)
    assert _block_share(2**60, 2**60 + 1) == pytest.approx(0.5)
    sizes = [1, 4, 8, 16]

    def row(wall, stamps, width):
        return dict(rank_geometry=[dict(batch=width)], wall_seconds=wall,
                    committed_route=dict(stamps=stamps), layer_sizes=sizes)

    baseline = row(15, [0, 1, 5, 13], 1)

    def compare(wall, width):
        return continuation_cost(baseline, row(wall, [0, 1, 3, 7], width),
                                 sizes, 100, selection._clock_error)

    # Saving half a second per parent on the pending sixteen pays up to
    # eight seconds of extra setup. A tie cannot justify switching.
    assert compare(22, 2)["improves"]
    assert not compare(23, 2)["improves"]
    assert compare(22, 4) is None
