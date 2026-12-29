"""A full external pilot can already own the public answer."""

import hashlib
import json
from math import comb
from time import monotonic
from types import SimpleNamespace

import pytest

from multigpubfs import GraphDefinition, distributed_launch, execution_selection, external_pilots
from multigpubfs.launch import _receipt
from multigpubfs.production_selection import NativeSelectionError


def test_retained_coordinate_counts_require_exact_launch_after_control_timeout():
    key = "ranked_dense_affine_cyclic_sparse"
    sizes = [1, 2, 1]
    geometry = dict(rank_geometry=[{"batch": 256}] * 2, admitted_batches=[256] * 2,
                    admitted_queue_capacities=[8192] * 2, cyclic_phase_rank={"domain": 78125})
    timeout = dict(candidate="balanced_default", reason="ProfileBudgetExpired",
                   external_trial_failure={"reason": "NATIVE_DEADLINE"})
    trial = dict(candidate=key, external_trial=0, scope="FULL_BFS", reason="FRONTIER_EXHAUSTED",
                 layer_sizes=sizes, native_seconds=0.2, **geometry)
    evidence = dict(status="VERIFIED_FULL_PILOT", scope="FULL_BFS", speed_status="UNVERIFIED",
                    selected=key, completed_candidate=key, selected_external_trial=0,
                    matched_layer_sizes=sizes, completed_candidate_layer_sizes=sizes,
                    attempts=[timeout, trial], unmeasured_baseline=dict(candidate="balanced_default",
                    reason="PILOT_DEADLINE"), **{"selected_" + k: v for k, v in geometry.items()})
    backend = "EXPERIMENTAL_PERMUTATION_BITMAP"
    report = dict(backend=backend, status="COMPLETE", reason=trial["reason"], layer_sizes=sizes)
    held = dict(candidate=key, trial=0, backend=backend, report=report)
    check = distributed_launch._direct_counts_trial
    assert check(evidence, held) == trial
    assert check(evidence, dict(held, trial=1)) is None
    assert check(evidence, dict(held, report=dict(report, layer_sizes=[1, 2]))) is None
    assert check(dict(evidence, selected_admitted_batches=[128, 256]), held) is None
    assert check(dict(evidence, attempts=[timeout, trial, trial]), held) is None


@pytest.mark.parametrize("reference", [0, 1])
def test_external_direct_after_capacity_requires_bound_resource_prefix(reference):
    key = "ranked_dense_matrix_structural"
    sizes = [1, 2, 1]
    index = 1 - reference
    proof = dict(rank_geometry=[{"batch": 256}] * 2, admitted_batches=[256] * 2,
                 admitted_queue_capacities=[8192] * 2,
                 cyclic_phase_rank=dict(domain=4, generation="compact-mixed", certificate={"domain": 4}))
    stop = dict(candidate="balanced_default", reason="RESOURCE_10", capacity_stop="SEGMENT_MEMORY_BUDGET",
                capacity_stop_depth=1, last_depth=1, capacity_prefix_layer_sizes=[1, 2], external_trial=reference)
    trial = dict(candidate=key, external_trial=index, scope="FULL_BFS", reason="FRONTIER_EXHAUSTED",
                 layer_sizes=sizes, native_seconds=0.2, **proof)
    evidence = dict(status="VERIFIED_FULL_PILOT", scope="FULL_BFS", speed_status="UNVERIFIED",
                    selected=key, completed_candidate=key, selected_external_trial=index,
                    matched_layer_sizes=sizes, completed_candidate_layer_sizes=sizes,
                    attempts=sorted([stop, trial], key=lambda row: row["external_trial"]),
                    unmeasured_baseline=dict(candidate=stop["candidate"], reason=stop["capacity_stop"]),
                    **{"selected_" + k: v for k, v in proof.items()})
    backend = "EXPERIMENTAL_PERMUTATION_BITMAP"
    held = dict(candidate=key, trial=index, backend=backend,
                report=dict(backend=backend, status="COMPLETE", reason=trial["reason"], layer_sizes=sizes))
    check = distributed_launch._direct_counts_trial
    assert check(evidence, held) == trial
    for change in (dict(capacity_prefix_layer_sizes=[1, 3]), dict(capacity_stop_depth=0),
                   dict(reason="CANCELLED"), dict(external_trial=index)):
        assert check(dict(evidence, attempts=[dict(stop, **change), trial]), held) is None
    assert check(dict(evidence, attempts=[stop, stop, trial]), held) is None


def _trial(n=131101):
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], n), ([2, 1, 0, 1], n)], [0, 1])
    plan = dict(world=2, shards=1, batch=64, queue_capacity=128, capacity=n, state_bytes=16,
                history_algorithm='HASH')
    cuts = [0, 1 << 31, 1 << 32]
    admission = dict(graph_digest=graph.digest(), devices=[0, 1], plan=plan, rank_plans=[plan] * 2,
                     owner_cuts=cuts)
    # The children of the interval [0, 2^d) fill [0, 2^(d+1)) until reduction mod n.
    begin = 1 << ((n - 1).bit_length() - 1)
    sizes = [1] + [1 << i for i in range(begin.bit_length() - 1)] + [n - begin]
    current = [[x, 1] for x in range(begin, n)]
    previous = [[x, 1] for x in range(begin // 2, begin)] if sizes[-2] < 1000 else []
    reports = []
    for rank in range(2):
        snapshot = json.dumps(dict(schema=2, state_encoding='signed_int64_vectors',
                                   current=current[rank::2], previous_small=previous[rank::2]))
        reports.append(dict(
            status='COMPLETE', reason='FRONTIER_EXHAUSTED', graph_digest=graph.digest(), plan=plan,
            backend='EXPERIMENTAL_SEGMENTED24', segment_strategy='warp', world=2, rank=rank, device=rank,
            segment_memory=dict(admitted_batch=64, actual_queue_capacity=128, admitted_owner_cuts=cuts),
            layer_sizes=sizes, layer_seconds=[0.0] + [0.002] * (len(sizes) - 1),
            layer_committed_seconds=[i * 0.002 for i in range(len(sizes))],
            setup_seconds=1.0, bfs_seconds=0.06 if not rank else 0.07,
            states_sha256=hashlib.sha256(snapshot.encode()).hexdigest(),
            _execution_counts=dict(states_json=snapshot, pid=40 + rank, hostname='node', host_memory={}),
            _execution_observation=dict(rank=rank),
            _execution_memory=dict(device=f'node:{rank}', scope='gpu', peak=128 + rank, baseline=32),
        ))
    return graph, admission, reports


def _mixed_counts_trial():
    # Each pair flips independently. A single marker moves around a directed
    # three-cycle, so the exact layer polynomial is (1+z)^16 (1+z+z^2).
    moves = [[j ^ int(j//2 == i) for j in range(35)] for i in range(16)]
    graph = GraphDefinition.permutation(moves + [[*range(32), 33, 34, 32]], [0, 1]*16 + [2, 2, 3])
    sizes = [sum(comb(16, d-t) for t in range(3) if d >= t) for d in range(19)]
    _, admission, reports = _trial(5)
    admission['graph_digest'] = graph.digest()
    admission['plan'].update(capacity=sum(sizes), state_bytes=35*8)
    last = [1, 0]*16 + [3, 2, 2]
    # id = 3*pair_mask + phase. The last pair is the low bit of pair_mask.
    previous = [[last[:2*i] + [0, 1] + last[2*i+2:] for i in range(16) if int(i != 15) == r]
                for r in range(2)]
    previous[0].append([1, 0]*16 + [2, 3, 2])
    for rank, report in enumerate(reports):
        snapshot = json.dumps(dict(schema=2, state_encoding='signed_int64_vectors',
                                   current=[last] if rank == 1 else [], previous_small=previous[rank]))
        packet = dict(protocol='nccl_compact_credit_v2', wire_record_bytes_per_row=4,
                      wire_state_bytes_per_row=0, destination_local_rank_bytes=4,
                      tx_exchange_slots=3, rx_exchange_slots=3, producer_slots=2, producer_rows=64,
                      tx_pack_stream_separate=True, rx_unpack_stream_separate=True,
                      adjacent_rank_action=False, product_rank_action=True, mixed_rank_action=True,
                      rank_prefilter_policy='off', rank_prefilter_enabled=False,
                      destination_rank_logical_owner=rank)
        memory = dict(exact_exchange=True, resident_codec='dense-ranked-v1', bitmap_frontier='dense',
                      bitmap_domain=sum(sizes), bitmap_owner_page=0, bitmap_logical_owner=rank,
                      bitmap_owner_rows=sum(sizes)//2, product_route_generators=len(moves)+1,
                      admitted_batch=64, actual_queue_capacity=128, frontier_tile_index={'prefix_layout': 'flat'},
                      packet_transport=packet)
        report.update(graph_digest=graph.digest(), backend='EXPERIMENTAL_PERMUTATION_BITMAP',
                      segment_memory=memory, states_sha256=hashlib.sha256(snapshot.encode()).hexdigest(),
                      layer_sizes=sizes, layer_seconds=[0.0] + [0.002]*18,
                      layer_committed_seconds=[i * 0.002 for i in range(19)])
        report['_execution_counts']['states_json'] = snapshot
    return graph, admission, reports


def _select_counts(tmp_path, monkeypatch, preset, n, soft, resident, *, compare=False, direct=False, remote=False):
    graph, admission, reports = _mixed_counts_trial() if direct else _trial(n)
    clock = SimpleNamespace(now=monotonic())
    clock.monotonic = clock.perf_counter = lambda: clock.now
    monkeypatch.setattr(distributed_launch, 'time', clock)
    monkeypatch.setattr(distributed_launch, '_execution_graph_plan', lambda *a, **kw: admission)
    monkeypatch.setattr(execution_selection, 'monotonic', clock.monotonic)
    output = tmp_path / 'result'
    placement = SimpleNamespace(rank=0, world=2)
    cluster = SimpleNamespace(placement=placement, scratch=tmp_path, store=None, sequence=2, _local_device=lambda: 0)
    if resident:
        cluster.launch_rank = lambda *args: pytest.fail("unexpected native launch")
    envs = dict.fromkeys(('balanced_default', 'capacity_default'), {'MGBFS_EXPERIMENTAL_SEGMENTED24': '1'})
    if compare in ('retained', 'multi_node'):
        envs['third'] = envs['balanced_default']
    domains = {}
    if compare == 'multi_node':
        domains['capacity_default'] = sum(reports[0]['layer_sizes'])
    if direct:
        del envs['capacity_default']
        for key in ('ranked_dense_mixed_push', 'ranked_dense_mixed_pull'):
            envs[key] = dict(envs['balanced_default'], MGBFS_EXPERIMENTAL_BITMAP='1')
            domains[key] = sum(reports[0]['layer_sizes'])
    inventory = [dict(hostname='node', physical_free_bytes=1000, cold_additional_reserve_bytes=0)] * 2
    # Container names collide across two physical nodes.
    rank_nodes = (0, 1) if remote or compare == 'multi_node' else None
    launches = []
    broadcast = {}

    def trials(_store, _rank, _world, end, admit, _launch, choose, **options):
        assert isinstance(options.get("resident"), external_pilots.ResidentTrials) is resident

        def probe(variant, cutoff):
            launches.append(variant[0])
            plan, request = admit(variant, cutoff)
            assert request['retain_counts'] is True and request['soft_deadline'] is soft
            # Hold timing fixed when only snapshot availability changes.
            clock.now += 0.5 if resident or (compare and preset == 'balanced') else 3
            if compare == 'recovery' and variant[0] == 'balanced_default':
                detail = dict(reason='segment_budget', completed_depth=11)
                return plan, [dict(row, status='INCOMPLETE', reason='RESOURCE_10',
                                   layer_sizes=row['layer_sizes'][:12], layer_seconds=row['layer_seconds'][:12],
                                   layer_committed_seconds=row['layer_committed_seconds'][:12],
                                   segment_memory=dict(row['segment_memory'], resource_detail=detail),
                                   _execution_counts=None) for row in reports]
            if compare:
                if preset == 'maxmemory':
                    control = variant[0] == 'balanced_default'
                    return plan, [dict(row, bfs_seconds=2.0 if control else 2.5,
                        _execution_memory=dict(row['_execution_memory'], peak=(256 if control or compare == 'equal_peak' else 128) + rank),
                        _execution_counts=dict(row['_execution_counts'], pid=10 * len(launches) + rank))
                        for rank, row in enumerate(reports)]
                if variant[0] == 'balanced_default' and compare != 'complete':
                    return plan, [dict(row, bfs_seconds=0.3,
                                       _execution_counts=row['_execution_counts'] if rank else None)
                                  for rank, row in enumerate(reports)]
                duration = 0.3 if variant[0] == 'balanced_default' else 0.07
                return plan, [dict(row, bfs_seconds=duration, _execution_counts=dict(
                    row['_execution_counts'], pid=10 * len(launches) + rank))
                              for rank, row in enumerate(reports)]
            if remote:
                return plan, [dict(row, bfs_seconds=0.4) for row in reports]
            return plan, reports

        selection = choose(end, probe)
        broadcast.update(json.loads(json.dumps(selection)))
        return selection

    monkeypatch.setattr(external_pilots, 'run_execution_trials', trials)
    choice = distributed_launch.profile_external_execution(
        graph, 'native', envs, preset, 'balanced_default', inventory, cluster,
        clock.now + 110, rank_nodes=rank_nodes, dense_domains=domains, counts_output=output, soft_deadline_capable=soft,
        geometry_by_arm=dict.fromkeys(envs, (1, 64)),
    )
    return graph, output, choice, launches, broadcast


@pytest.mark.parametrize("preset,n,soft,resident", [
    ("maxmemory", 131101, False, False),
    ("balanced", 32797, False, False),
    ("balanced", 32797, True, False),
    ("balanced", 32797, True, True),
    ("balanced", 131101, True, True),
])
def test_external_counts_publishes_only_on_coordinator_once(tmp_path, monkeypatch, preset, n, soft, resident):
    graph, output, choice, launches, broadcast = _select_counts(tmp_path, monkeypatch, preset, n, soft, resident)
    assert launches == ['balanced_default']
    proof, held = choice['evidence'], choice['completed_counts']
    assert proof['status'] == 'SMALL_NATIVE_COMPLETE' and proof['selected_external_trial'] == 0
    assert proof['completed_pilot_preset'] == preset
    assert proof['final_round_skipped'] == ('CAPACITY_COUNTS_LAUNCH_DOMINATED' if preset == 'maxmemory'
                                            else 'EXTERNAL_COUNTS_SETUP_DOMINATES')
    assert 'states_json' not in json.dumps(broadcast)
    peer = tmp_path / 'private-peer-output'
    if preset == 'maxmemory':
        # The original maxmemory-only handoff predates the explicit request field.
        broadcast['evidence'].pop('completed_pilot_preset')
    distributed_launch.publish_external_counts(graph, peer, broadcast['evidence'],
                                               broadcast['completed_counts'], rank=1, preset=preset)
    assert not peer.exists()
    publish = distributed_launch.publish_external_counts
    with pytest.raises(NativeSelectionError):
        publish(graph, output, proof, dict(held, states_json='{}'), rank=0, preset=preset)
    with pytest.raises(NativeSelectionError):
        publish(graph, output, dict(proof, requested_result_contract='STATE_ARCHIVE'), held, rank=0, preset=preset)
    other = 'maxmemory' if preset == 'balanced' else 'balanced'
    with pytest.raises(NativeSelectionError):
        publish(graph, output, proof, held, rank=0, preset=other)
    if preset == 'maxmemory':
        # A large capacity result must not become a balanced shortcut by relabelling.
        forged = dict(proof, completed_pilot_preset='balanced', final_round_skipped='LAUNCH_DOMINATES_SMALL_BFS')
        with pytest.raises(NativeSelectionError):
            publish(graph, output, forged, held, rank=0, preset='balanced')
    else:
        for change in (dict(wall_seconds=0.08), dict(external_trial=1), dict(reason='DEADLINE'),
                       dict(scope='MATCHED_PREFIX'), dict(reused_full_pilot=True)):
            forged = dict(proof, attempts=[dict(proof['attempts'][0], **change)])
            with pytest.raises(NativeSelectionError):
                publish(graph, output, forged, held, rank=0, preset=preset)
    assert not output.exists()
    report = publish(graph, output, proof, held, rank=0, preset=preset)
    assert report == _receipt(output, graph.digest())
    assert report['bfs_seconds'] == 0.07 and report['rank_worker_pids'] == [40, 41]
    assert report['production_gpu_memory']['physical_peak_bytes_by_rank'] == [128, 129]
    assert not any(key.startswith('_execution_') for key in report)
    assert sum(report['layer_sizes']) == n
    states = json.loads((output / 'states.json').read_text())
    assert sorted(states['current']) == [[x, 1] for x in range(n - 29, n)]
    assert states['previous_small'] == []
    assert proof['production_result_source'] == 'COMPLETED_EXTERNAL_PILOT'
    assert proof['speed_status'] == proof['production_performance_status'] == 'UNVERIFIED'


@pytest.mark.parametrize("remote", [False, True])
def test_external_balanced_counts_first_direct_retains_only_its_own_complete_trial(tmp_path, monkeypatch, remote):
    graph, output, choice, launches, broadcast = _select_counts(
        tmp_path, monkeypatch, 'balanced', None, True, True, direct=True, remote=remote)
    key = 'ranked_dense_mixed_push'
    proof, held = choice['evidence'], choice['completed_counts']
    assert launches == [key] and choice['selected'] == key and choice['geometry']['bitmap']
    assert proof['selected_external_trial'] == held['trial'] == 0
    if remote:
        assert proof["external_launch_schedule"]["candidates"] == [key, "balanced_default"]
        assert proof["final_round_skipped"] == "EXTERNAL_DIRECT_COUNTS_RETAINED"
    else:
        assert proof['final_round_skipped'] == 'EXTERNAL_DIRECT_COUNTS_SETUP_DOMINATES'
    assert 'states_json' not in json.dumps(broadcast)
    publish = distributed_launch.publish_external_counts
    publish(graph, output, broadcast['evidence'], broadcast['completed_counts'], rank=1, preset='balanced')
    for change in (dict(candidate='balanced_default'), dict(trial=1), dict(backend='EXPERIMENTAL_SEGMENTED24')):
        with pytest.raises(NativeSelectionError):
            publish(graph, output, proof, dict(held, **change), rank=0, preset='balanced')
    for change in (dict(selected_admitted_batches=[1, 1]), dict(scope='MATCHED_PREFIX'),
                   dict(attempts=[dict(proof['attempts'][0], wall_seconds=0.1)])):
        with pytest.raises(NativeSelectionError):
            publish(graph, output, dict(proof, **change), held, rank=0, preset='balanced')
    assert not output.exists()
    report = publish(graph, output, proof, held, rank=0, preset='balanced')
    assert report == _receipt(output, graph.digest()) and report['owner_cuts'] is None
    assert sum(report['layer_sizes']) == 3*2**16 and report['rank_worker_pids'] == [40, 41]
    states = json.loads((output / 'states.json').read_text())
    assert states['current'] == [[1, 0]*16 + [3, 2, 2]] and len(states['previous_small']) == 17
    assert proof['production_result_source'] == 'COMPLETED_EXTERNAL_PILOT'
    assert proof['speed_status'] == proof['production_performance_status'] == 'UNVERIFIED'


@pytest.mark.parametrize("resident", (False, True))
def test_local_direct_completion_reuses_the_already_moved_counts_only(tmp_path, monkeypatch, resident):
    from contextlib import ExitStack
    from multigpubfs.production_selection import LocalPilotResult

    graph, admission, ranks = _mixed_counts_trial()
    push, pull = execution_selection._MIXED_PUSH_ARM, execution_selection._MIXED_PULL_ARM
    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, 'monotonic', lambda: clock[0])
    views = [json.loads(row['_execution_counts']['states_json']) for row in ranks]
    data = json.dumps({k: views[0][k] + views[1][k] for k in ('current', 'previous_small')}).encode()
    report = dict(admission, segment_memory_by_rank=[row['segment_memory'] for row in ranks],
                  status='COMPLETE', reason='FRONTIER_EXHAUSTED', backend=ranks[0]['backend'],
                  world=2, layer_sizes=ranks[0]['layer_sizes'], states_sha256=hashlib.sha256(data).hexdigest(),
                  bfs_seconds=0.07, owner_cuts=None)
    domain = sum(report['layer_sizes'])
    if resident:
        report.update(pilot_launch_mode='resident', pilot_communicator_reused_by_rank=[True, True])
    with ExitStack() as stack:
        result = LocalPilotResult(stack, tmp_path / 'result')

        def launch(key, folder, *_):
            assert key == push and not result.started
            folder.mkdir()
            (folder / 'states.json').write_bytes(data)
            result.capture(key, folder, report, layout_graph=graph)
            clock[0] += 0.10 if resident else 0.6
            return report

        key, proof = execution_selection.choose_execution(
            graph, ('current', push, pull), 'balanced', clock[0] + 110, launch,
            dense_domains={push: domain, pull: domain}, pilot_directory=tmp_path,
            capture_counts=result.confirm_direct_counts, direct_enumerated=True)
        reason = 'LOCAL_RESIDENT_DIRECT_COUNTS_COMPLETE' if resident else 'LOCAL_DIRECT_COUNTS_SETUP_DOMINATES'
        assert key == push and proof['final_round_skipped'] == reason
        if resident:
            drift = dict(report, pilot_communicator_reused_by_rank=[True, False])
            assert not execution_selection.confirms_execution(dict(proof), drift)
        assert len(proof['attempts']) == 1 and not proof.get('selected_external_trial')
        held = result.retained[1] / 'states.json'
        held.write_bytes(b'{}')
        with pytest.raises(NativeSelectionError, match='COMPLETED_PILOT_COUNTS_INVALID'):
            result.publish(proof)
        held.write_bytes(data)
        assert result.publish(proof) is report
        assert proof['production_result_source'] == 'COMPLETED_LOCAL_PILOT'
        assert (tmp_path / 'result' / 'states.json').read_bytes() == data


@pytest.mark.parametrize("resident", (False, True))
def test_first_direct_archive_requires_a_complete_local_export(tmp_path, monkeypatch, resident):
    graph, admission, ranks = _mixed_counts_trial()
    push, pull = execution_selection._MIXED_PUSH_ARM, execution_selection._MIXED_PULL_ARM
    clock = [monotonic()]
    monkeypatch.setattr(execution_selection, 'monotonic', lambda: clock[0])
    sizes = ranks[0]['layer_sizes']
    archive = dict(archive_status='COMPLETE', layer_sizes=sizes, completed_through_depth=len(sizes) - 1)
    report = dict(admission, segment_memory_by_rank=[row['segment_memory'] for row in ranks],
                  status='COMPLETE', reason='FRONTIER_EXHAUSTED', backend=ranks[0]['backend'],
                  world=2, layer_sizes=sizes, state_archive=archive, bfs_seconds=0.07, owner_cuts=None)
    if resident:
        report.update(pilot_launch_mode='resident', pilot_communicator_reused_by_rank=[True, True])
    held = []

    def launch(key, folder, *_):
        assert key == push and not held
        clock[0] += 0.1 if resident else 0.6
        return report

    def capture(source, key, folder, actual):
        held.append((source, key, actual))
        return True

    key, proof = execution_selection.choose_execution(
        graph, ('current', push, pull), 'balanced', clock[0] + 110, launch,
        dense_domains={push: sum(sizes), pull: sum(sizes)}, pilot_directory=tmp_path,
        capture_archive=capture, save_all_states=True, direct_enumerated=True)
    assert held == [(graph, push, report)] and key == push
    reason = 'LOCAL_RESIDENT_DIRECT_ARCHIVE_COMPLETE' if resident else 'LOCAL_DIRECT_ARCHIVE_SETUP_DOMINATES'
    assert proof['final_round_skipped'] == reason
    if resident:
        drift = dict(report, pilot_communicator_reused_by_rank=[True, False])
        assert not execution_selection.confirms_execution(dict(proof), drift)
    assert proof['speed_status'] == 'UNVERIFIED' and len(proof['attempts']) == 1
    assert execution_selection.confirms_execution(dict(proof), report)
    for invalid in (None, dict(archive, layer_sizes=sizes[:-1]), dict(archive, archive_status='INCOMPLETE')):
        assert not execution_selection.confirms_execution(dict(proof), dict(report, state_archive=invalid))
    assert not execution_selection.confirms_execution(dict(proof, requested_result_contract='LAYER_COUNTS'), report)


def test_complete_external_reference_has_no_remaining_traversal(tmp_path, monkeypatch):
    graph, output, choice, launches, _ = _select_counts(
        tmp_path, monkeypatch, 'balanced', 131101, False, False, compare='complete')
    assert launches == ['balanced_default']
    proof, held = choice['evidence'], choice['completed_counts']
    assert proof['final_round_skipped'] == 'EXTERNAL_COUNTS_RETAINED'
    report = distributed_launch.publish_external_counts(graph, output, proof, held, rank=0, preset='balanced')
    assert report['rank_worker_pids'] == [10, 11] and report['bfs_seconds'] == 0.3
    assert report == _receipt(output, graph.digest())
    assert proof['speed_status'] == 'UNVERIFIED'


@pytest.mark.parametrize('compare', [True, 'retained', 'multi_node'])
def test_external_balanced_counts_uses_only_fresh_full_winner(tmp_path, monkeypatch, compare):
    graph, output, choice, launches, broadcast = _select_counts(
        tmp_path, monkeypatch, 'balanced', 131101, False, False, compare=compare)
    assert launches == ['balanced_default', 'capacity_default']
    proof, held = choice['evidence'], choice['completed_counts']
    if compare == 'multi_node':
        assert proof['external_launch_schedule']['node_count'] == 2
    if compare in ('retained', 'multi_node'):
        assert proof['final_round_skipped'] == 'RETAINED_EXACT_COUNTS'
        assert proof['screening_deferred_candidates'] == ['third']
    assert proof['status'] == 'MEASURED' and proof['scope'] == 'FULL_BFS'
    assert proof['selected'] == 'capacity_default' and proof['selected_external_trial'] == 1
    assert 'states_json' not in json.dumps(broadcast)
    publish = distributed_launch.publish_external_counts
    peer = tmp_path / 'peer'
    publish(graph, peer, broadcast['evidence'], broadcast['completed_counts'], rank=1, preset='balanced')
    assert not peer.exists()
    for change in (dict(scope='MATCHED_PREFIX'), dict(selected_external_trial=0), dict(reused=True),
                   dict(timing_basis='two_round_mean_native_seconds'), dict(selected_admitted_batches=[1, 1])):
        with pytest.raises(NativeSelectionError):
            publish(graph, output, dict(proof, **change), held, rank=0, preset='balanced')
    for change in (dict(backend='different'), dict(states_json='{}'), dict(trial=0)):
        with pytest.raises(NativeSelectionError):
            publish(graph, output, proof, dict(held, **change), rank=0, preset='balanced')
    with pytest.raises(NativeSelectionError):
        publish(graph, output, proof, held, rank=0, preset='maxmemory')
    with monkeypatch.context() as pressure:
        available = len(held['states_json'].encode())
        pressure.setattr('shutil.disk_usage', lambda _: SimpleNamespace(free=available))
        with pytest.raises(RuntimeError, match='HOST_DISK_ADMISSION_FAILED'):
            publish(graph, output, proof, held, rank=0, preset='balanced')
    assert not output.exists()
    report = publish(graph, output, proof, held, rank=0, preset='balanced')
    assert report == _receipt(output, graph.digest())
    assert report['rank_worker_pids'] == [20, 21] and report['bfs_seconds'] == 0.07
    assert report['layer_sizes'] == proof['matched_layer_sizes']
    assert sorted(json.loads((output / 'states.json').read_text())['current']) == [
        [x, 1] for x in range(131072, 131101)]
    assert proof['production_result_source'] == 'COMPLETED_EXTERNAL_MEASURED_PILOT'
    assert proof['speed_status'] == proof['production_performance_status'] == 'UNVERIFIED'


def test_external_counts_requires_every_rank_and_both_terminal_samples():
    graph, plan, reports = _trial(5)
    merge = distributed_launch._merge_external_counts
    states = json.loads(merge(graph, plan, reports)['states_json'])
    assert states['current'] == [[4, 1]] and states['previous_small'] == [[2, 1], [3, 1]]
    with pytest.raises(RuntimeError, match='RANK_GEOMETRY_MISMATCH'):
        merge(graph, plan, reports[:1])
    for change in (dict(status='INCOMPLETE'), dict(states_sha256='f' * 64), dict(graph_digest='other')):
        with pytest.raises(RuntimeError, match='COUNTS_INVALID'):
            merge(graph, plan, [reports[0], dict(reports[1], **change)])
    with pytest.raises(RuntimeError, match='LAYER_CONSENSUS_MISMATCH'):
        merge(graph, plan, [reports[0], dict(reports[1], layer_sizes=[1, 1, 1, 1])])
    snapshot = json.loads(reports[1]['_execution_counts']['states_json'])
    for bad in ([], [[2, 1]], [[4, 1]], [[3]]):
        encoded = json.dumps(dict(snapshot, previous_small=bad))
        reports[1]['_execution_counts']['states_json'] = encoded
        reports[1]['states_sha256'] = hashlib.sha256(encoded.encode()).hexdigest()
        with pytest.raises(RuntimeError, match='TERMINAL_MISMATCH'):
            merge(graph, plan, reports)


def _rank_archive(graph, directory, rank, rows, *, complete):
    from multigpubfs.traversal_receipt import write_analytic_state_archive

    directory.mkdir(parents=True)
    item, *_ = write_analytic_state_archive(
        directory, graph, SimpleNamespace(iter_layer_states=rows.__getitem__),
        list(map(len, rows)), None, count_complete=complete, sample_limit=1000)
    manifest = directory / item['manifest']
    raw = json.dumps(dict(json.loads(manifest.read_bytes()), rank=rank, world=2)).encode()
    manifest.write_bytes(raw)
    item.update(rank=rank, world=2, manifest_sha256=hashlib.sha256(raw).hexdigest())
    return item


def _private_archive(tmp_path, *, wrong_root=False):
    """The first layer belongs to the remote rank. Its locator must survive both renames."""
    graph, plan, reports = _trial(5)
    stages = [tmp_path / 'private-0', tmp_path / 'private-1']
    outputs = [tmp_path / 'answer', tmp_path / 'worker-1']
    layers = [[(8 if wrong_root else 0, 1)], [(1, 1)], [(2, 1), (3, 1)], [(4, 1)]]
    for rank, stage in enumerate(stages):
        directory = stage / f'rank-{rank}'
        rows = [layer[(rank if d else 1 - rank)::2] for d, layer in enumerate(layers)]
        item = _rank_archive(graph, directory, rank, rows, complete=True)
        manifest = directory / item['manifest']
        location = (outputs[rank] / directory.name / item['manifest']).resolve() if rank else manifest.resolve()
        reports[rank].update(state_archive=item, _execution_archive=dict(item, path=str(location)))
    held = distributed_launch._merge_external_counts(graph, plan, reports, archive_staging=stages[0])
    report = held['report']
    trial = dict(candidate='balanced_default', external_trial=0, scope='FULL_BFS', reason=report['reason'],
                 layer_sizes=report['layer_sizes'], native_seconds=report['bfs_seconds'], wall_seconds=3.0,
                 rank_geometry=execution_selection._rank_geometry(report),
                 admitted_batches=[64, 64], admitted_queue_capacities=[128, 128])
    proof = dict(status='SMALL_NATIVE_COMPLETE', selected='balanced_default', scope='FULL_BFS',
                 completed_candidate='balanced_default', completed_pilot_preset='balanced',
                 requested_result_contract='STATE_ARCHIVE', pilot_result_contract='STATE_ARCHIVE',
                 final_round_skipped='ARCHIVE_SETUP_DOMINATES', matched_layer_sizes=report['layer_sizes'],
                 completed_candidate_layer_sizes=report['layer_sizes'], attempts=[trial])
    execution_selection._bind_selected_pilot(proof, trial)
    return graph, outputs, stages, held, proof


@pytest.mark.parametrize("case", ["complete", "maxmemory", "recovery", "wrong-root", "corrupt", "stale", "counts", "occupied", "write-error"])
def test_external_archive_publishes_coordinator_last(tmp_path, case, monkeypatch):
    from multigpubfs import external_archive_pilot
    from multigpubfs.traversal_receipt import iter_archived_states

    if case == 'recovery':
        graph, outputs, stages, held, proof = _recover_archive(tmp_path, monkeypatch)
    else:
        graph, outputs, stages, held, proof = _private_archive(tmp_path, wrong_root=case == 'wrong-root')
    preset = "maxmemory" if case in ("maxmemory", "recovery") else "balanced"
    if case == "maxmemory":
        proof.update(completed_pilot_preset=preset, final_round_skipped='CAPACITY_ARCHIVE_LAUNCH_DOMINATED')
        # This archive was retained on both ranks. One launch costs as much
        # as a full traversal, below the usual 16x threshold for counts.
        proof['attempts'][0]['wall_seconds'] = 2 * held['report']['bfs_seconds']
    votes = {}
    store = SimpleNamespace(put=votes.__setitem__, get=votes.__getitem__)

    def publish(rank, choice):
        part = dict(report=held['report'], staging=stages[rank])
        if case == 'recovery':
            part.update({k: held[k] for k in ('candidate', 'trial', 'backend')})
        if not rank:
            part['states_json'] = held['states_json']
        return external_archive_pilot.publish_external_archive(
            graph, outputs[rank], choice, part, rank=rank, preset=preset, store=store, prefix='job/4/')

    if case == 'maxmemory':
        trial = proof['attempts'][0]
        for change in (dict(wall_seconds=1.99 * trial['native_seconds']), dict(reused_full_pilot=True),
                       dict(external_trial=1), dict(scope='MATCHED_PREFIX')):
            with pytest.raises(NativeSelectionError):
                publish(1, dict(proof, attempts=[dict(trial, **change)]))
        assert not votes and not outputs[1].exists()
    if case == 'recovery':
        with pytest.raises(NativeSelectionError):
            publish(1, dict(proof, selected_external_trial=0))
        assert not votes and not outputs[1].exists()
    if case == 'complete':
        for override in (dict(reused=True), dict(selected_external_trial=1),
                         dict(requested_result_contract='LAYER_COUNTS'), dict(completed_pilot_preset='maxmemory'),
                         dict(selected_rank_geometry=[{}]), dict(final_round_skipped='LAUNCH_DOMINATES_SMALL_BFS')):
            with pytest.raises(NativeSelectionError):
                publish(1, dict(proof, **override))
        assert not votes and not outputs[1].exists()
    if case in ('wrong-root', 'corrupt'):
        if case == 'corrupt':
            path = stages[1] / 'rank-1' / 'states-all' / 'states.bin'
            payload = path.read_bytes()
            path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with pytest.raises(RuntimeError, match='EXTERNAL_ARCHIVE_PILOT_(ROOT|LAYER_DIGEST)'):
            publish(1, dict(proof))
        assert not votes and not any(p.exists() for p in outputs)
        return

    publish(1, dict(proof))
    assert len(votes) == 1 and outputs[1].is_dir() and not outputs[0].exists()
    if case in ('complete', 'maxmemory', 'recovery'):
        report = publish(0, proof)
        assert report == _receipt(outputs[0], graph.digest())
        assert proof['production_result_source'] == 'COMPLETED_EXTERNAL_ARCHIVE_PILOT'
        assert proof['speed_status'] == proof['production_performance_status'] == 'UNVERIFIED'
        if case == 'recovery':
            assert report['layer_sizes'] == _trial()[2][0]['layer_sizes']
            for d in range(len(report['layer_sizes'])):
                begin = 1 << (d - 1) if d else 0
                expected = [(x, 1) for x in range(begin, min(1 << d, 131101))]
                assert sorted(iter_archived_states(outputs[0], report['state_archive'], d)) == expected
            return
        assert [list(iter_archived_states(outputs[0], report['state_archive'], d)) for d in range(4)] == [
            [(0, 1)], [(1, 1)], [(2, 1), (3, 1)], [(4, 1)]]
        return
    if case == 'occupied':
        outputs[0].mkdir()
        with pytest.raises(FileExistsError):
            publish(0, proof)
        assert not any(outputs[0].iterdir())
        return
    if case == 'write-error':
        def fail(path, data):
            raise OSError('metadata full')

        monkeypatch.setattr(external_archive_pilot, '_write_new', fail)
        with pytest.raises(OSError, match='metadata full'):
            publish(0, proof)
    else:
        ack = next(iter(votes.values()))
        if case == 'stale':
            ack['identity'] = 'old'
        else:
            ack['rows'][0] = 0
        with pytest.raises(RuntimeError, match='EXTERNAL_ARCHIVE_PILOT_(ACK_MISMATCH|LAYER_COUNTS)'):
            publish(0, proof)
    assert not outputs[0].exists()


@pytest.mark.parametrize('preset,failed', [('balanced', 0), ('maxmemory', 10)])
def test_external_quota_prefix_publishes_only_sealed_layers(tmp_path, monkeypatch, preset, failed):
    from contextlib import nullcontext
    from multigpubfs import external_archive_pilot, gpu_memory, host_memory
    from multigpubfs.traversal_receipt import iter_archived_states, read_rank_state_archive

    graph, admission, reports = _trial()
    layers = [[[0, 1]]] + [[[x, 1] for x in range(1 << i, 2 << i)] for i in range(failed)]
    budget = host_memory.archive_finalization_reserve(2) + (7000 if failed else 0)
    output, peer, remote = tmp_path / 'result', tmp_path / 'worker', tmp_path / 'private'

    def write_rank(rank, stage):
        directory = stage / f'rank-{rank}'
        item = _rank_archive(graph, directory, rank, [rows[rank::2] for rows in layers[:-1]], complete=False)
        sample = json.dumps(dict(schema=2, state_encoding='signed_int64_vectors', current=layers[-1][rank::2],
                                 previous_small=layers[-2][rank::2] if failed else []))
        report = reports[rank]
        report['segment_memory']['state_archive_disk_budget_bytes'] = budget
        report['_execution_counts']['states_json'] = sample
        report.update(status='INCOMPLETE', reason='STATE_ARCHIVE_DISK_BUDGET', state_archive=item,
                      state_archive_failed_depth=failed, layer_sizes=list(map(len, layers)),
                      layer_seconds=report['layer_seconds'][:failed],
                      layer_committed_seconds=report['layer_committed_seconds'][:failed + 1],
                      states_sha256=hashlib.sha256(sample.encode()).hexdigest())
        locator = read_rank_state_archive(directory, report, disk_budget=budget)
        if rank:
            locator['path'] = str((peer / directory.name / item['manifest']).resolve())
        report['_execution_archive'] = locator
        return report

    def launch_trial(_store, label, config, cutoff, *, temporary, **kw):
        assert config['save_all_states'] and 'counts_host_memory' in kw
        return write_rank(0, temporary / label.rsplit('/', 1)[-1])

    def trials(store, rank, world, end, admit, launch, choose, **kw):
        def probe(variant, cutoff):
            assert variant[0] == 'balanced_default'
            plan, request = admit(variant, cutoff)
            return plan, [launch('trial/0', request, cutoff), write_rank(1, remote)]
        return choose(end, probe)

    monkeypatch.setattr(distributed_launch, '_execution_graph_plan', lambda *a, **kw: admission)
    monkeypatch.setattr(external_pilots, 'run_execution_trials', trials)
    monkeypatch.setattr(external_pilots, 'launch_trial', launch_trial)
    monkeypatch.setattr(host_memory, 'admit', lambda *a: {})
    monkeypatch.setattr(gpu_memory, 'sample_local_peak', lambda *a: nullcontext({}))
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), scratch=tmp_path, store=None,
                              sequence=2, _local_device=lambda: 0)
    envs = dict.fromkeys(('balanced_default', 'capacity_default'),
                         {'MGBFS_EXPERIMENTAL_SEGMENTED24': '1', host_memory.STATE_ARCHIVE_DISK_ENV: str(budget)})
    inventory = [dict(hostname='node', physical_free_bytes=1000, cold_additional_reserve_bytes=0)] * 2
    from multigpubfs import execution_selection
    choose = execution_selection.choose_execution
    snapshots = []

    def observe(*args, **kwargs):
        snapshots.append(kwargs.get('capacity_inventory'))
        return choose(*args, **kwargs)

    monkeypatch.setattr(execution_selection, 'choose_execution', observe)
    choice = distributed_launch.profile_external_execution(
        graph, 'native', envs, preset, 'balanced_default', inventory, cluster, monotonic() + 110,
        dense_domains={}, archive_directory=tmp_path, archive_output=output,
        geometry_by_arm=dict.fromkeys(envs, (1, 64)))
    assert snapshots == [distributed_launch._cold_profile_inventory(inventory)]
    proof, held = choice['evidence'], choice['completed_counts']
    votes = {}
    store = SimpleNamespace(put=votes.__setitem__, get=votes.__getitem__)
    publish = external_archive_pilot.publish_external_archive
    with held.pop('owner'):
        assert proof['status'] == 'ARCHIVE_QUOTA_PREFIX' and len(proof['attempts']) == 1
        assert proof['scope'] == 'COMMITTED_PREFIX' and choice['geometry']
        part = dict(report=held['report'], staging=remote)
        with pytest.raises(NativeSelectionError):
            publish(graph, peer, dict(proof, archive_quota_prefix={}), part,
                    rank=1, preset=preset, store=store, prefix='job/2/')
        assert not votes and not peer.exists()
        publish(graph, peer, dict(proof), part, rank=1, preset=preset, store=store, prefix='job/2/')
        assert peer.is_dir() and not output.exists()
        report = publish(graph, output, proof, held, rank=0, preset=preset, store=store, prefix='job/2/')
    assert report == _receipt(output, graph.digest())
    assert proof['production_result_source'] == 'QUOTA_LIMITED_EXTERNAL_ARCHIVE_PILOT'
    assert proof['speed_status'] == proof['production_performance_status'] == 'UNVERIFIED'
    # A single saturated GPU cannot certify a partition-independent stop.
    # With sufficient aggregate payload space we may still change ownership.
    from multigpubfs.execution_selection import _archive_quota_prefix

    ranks = list(report['segment_memory_by_rank'])
    ranks[1] = dict(ranks[1], state_archive_disk_budget_bytes=budget + 16 * sum(report['layer_sizes']))
    assert _archive_quota_prefix(dict(report, segment_memory_by_rank=ranks)) is None
    ranks[1] = {}
    assert _archive_quota_prefix(dict(report, segment_memory_by_rank=ranks)) is None
    assert report['status'] == 'INCOMPLETE' and report['layer_sizes'] == list(map(len, layers))
    archive = report['state_archive']
    assert archive['archive_status'] == 'INCOMPLETE' and archive['layer_sizes'] == report['layer_sizes'][:-1]
    assert archive['completed_through_depth'] == (failed - 1 if failed else None)
    assert sorted(json.loads((output / 'states.json').read_bytes())['current']) == layers[-1]
    for d, layer in enumerate(layers[:-1]):
        assert sorted(iter_archived_states(output, archive, d)) == list(map(tuple, layer))
    with pytest.raises(IndexError, match='STATE_ARCHIVE_DEPTH_UNAVAILABLE'):
        list(iter_archived_states(output, archive, failed))


def test_external_capacity_publishes_slower_low_peak_trial(tmp_path, monkeypatch):
    graph, output, choice, launches, broadcast = _select_counts(
        tmp_path, monkeypatch, 'maxmemory', 131101, False, False, compare=True)
    proof = choice['evidence']
    assert launches == ['balanced_default', 'capacity_default']
    assert proof['selected'] == 'capacity_default' and proof['balanced_reference'] == 'balanced_default'
    held = choice['completed_counts']
    assert 'states_json' not in json.dumps(broadcast)
    publish = distributed_launch.publish_external_counts
    with pytest.raises(NativeSelectionError):
        publish(graph, output, proof, dict(held, trial=0), rank=0, preset='maxmemory')
    with pytest.raises(NativeSelectionError):
        publish(graph, output, dict(proof, balanced_reference_scope=None), held, rank=0, preset='maxmemory')
    report = publish(graph, output, proof, held, rank=0, preset='maxmemory')
    assert report == _receipt(output, graph.digest())
    assert report['rank_worker_pids'] == [20, 21] and report['bfs_seconds'] == 2.5
    assert report['layer_sizes'] == proof['matched_layer_sizes']


def test_external_capacity_reuses_fastest_full_launch_when_peaks_tie(tmp_path, monkeypatch):
    graph, output, choice, launches, _ = _select_counts(
        tmp_path, monkeypatch, 'maxmemory', 131101, False, False, compare='equal_peak')
    assert launches == ['balanced_default', 'capacity_default']
    proof = choice['evidence']
    assert proof['status'] == 'NO_ADMISSIBLE_MEMORY_GAIN'
    assert proof['selected'] == proof['balanced_reference'] == 'balanced_default'
    held = choice['completed_counts']
    assert held['trial'] == 0
    publish = distributed_launch.publish_external_counts
    # A different decision on the same receipts must not be published.
    with pytest.raises(NativeSelectionError):
        publish(graph, output, dict(proof, status='MEASURED'), held, rank=0, preset='maxmemory')
    with pytest.raises(NativeSelectionError):
        publish(graph, output, dict(proof, attempts=proof['attempts'][:1]), held, rank=0, preset='maxmemory')
    report = publish(graph, output, proof, held, rank=0, preset='maxmemory')
    assert report == _receipt(output, graph.digest())
    assert report['rank_worker_pids'] == [10, 11] and report['bfs_seconds'] == 2.0
    assert report['layer_sizes'] == proof['matched_layer_sizes']


def test_external_recovery_retains_complete_hash_counts(tmp_path, monkeypatch):
    graph, output, choice, launches, broadcast = _select_counts(
        tmp_path, monkeypatch, 'maxmemory', 131101, False, False, compare='recovery')
    assert launches == ['balanced_default', 'capacity_default']
    proof, held = choice['evidence'], choice['completed_counts']
    assert proof['final_round_skipped'] == 'CAPACITY_COMPLETED_EXTERNAL_COUNTS'
    assert proof['selected_external_trial'] == 1 and proof['speed_status'] == 'UNVERIFIED'
    from multigpubfs.cluster import _can_share_external_recovery

    key = proof['selected']
    assert _can_share_external_recovery(proof, key, {'optional'}, save_all_states=False)
    assert not _can_share_external_recovery(proof, key, {key}, save_all_states=False)
    assert not _can_share_external_recovery(proof, key, set(), save_all_states=True)
    for change in (dict(scope='MATCHED_PREFIX'), dict(speed_status='MEASURED'),
                   dict(pilot_result_contract='STATE_ARCHIVE'), dict(completed_pilot_preset='balanced')):
        assert not _can_share_external_recovery(dict(proof, **change), key, set(), save_all_states=False)
    assert 'states_json' not in json.dumps(broadcast)
    publish = distributed_launch.publish_external_counts
    peer = tmp_path / 'peer'
    publish(graph, peer, broadcast['evidence'], broadcast['completed_counts'], rank=1, preset='maxmemory')
    assert not peer.exists()
    forged = json.loads(json.dumps(proof))
    forged['attempts'][0]['capacity_prefix_layer_sizes'][-1] += 1
    with pytest.raises(NativeSelectionError):
        publish(graph, output, forged, held, rank=0, preset='maxmemory')
    assert not output.exists()
    result = publish(graph, output, proof, held, rank=0, preset='maxmemory')
    assert result == _receipt(output, graph.digest())
    assert sum(result['layer_sizes']) == 131101 and result['rank_worker_pids'] == [20, 21]


def _recover_archive(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from copy import deepcopy
    from multigpubfs import gpu_memory, host_memory

    graph, admission, reports = _trial()
    outputs = [tmp_path / 'answer', tmp_path / 'worker-1']
    remote = tmp_path / 'private-1'
    layers = [[(0, 1)]]
    for size in reports[0]['layer_sizes'][1:]:
        start = 1 << (len(layers) - 1)
        layers.append([(x, 1) for x in range(start, start + size)])
    launches = []

    def build(rank, stage, complete):
        row = deepcopy(reports[rank])
        if not complete:
            row.update(status='INCOMPLETE', reason='RESOURCE_10')
            row['segment_memory']['resource_detail'] = dict(reason='segment_budget', completed_depth=11)
            for field in ('layer_sizes', 'layer_seconds', 'layer_committed_seconds'):
                row[field] = row[field][:12]
            row.pop('_execution_counts')
        row['archive_layer_committed_seconds'] = row['layer_committed_seconds']
        directory = stage / f'rank-{rank}'
        item = _rank_archive(graph, directory, rank, [layer[rank::2] for layer in layers[:len(row['layer_sizes'])]],
                             complete=complete)
        root = outputs[1] / directory.name if rank and complete else directory
        row.update(state_archive=item, _execution_archive=dict(item, path=str((root / item['manifest']).resolve())))
        return row

    def launch_trial(_store, label, config, cutoff, *, temporary, **kw):
        assert config['save_all_states'] and 'counts_host_memory' in kw
        return build(0, temporary / label.rsplit('/', 1)[-1], len(launches) == 2)

    def trials(store, rank, world, end, admit, launch, choose, **kw):
        def probe(variant, cutoff):
            launches.append(variant[0])
            plan, request = admit(variant, cutoff)
            local = launch(f'trial/{len(launches)}', request, cutoff)
            other = build(1, remote if len(launches) == 2 else tmp_path / 'stopped', len(launches) == 2)
            return plan, [local, other]
        return choose(end, probe)

    monkeypatch.setattr(distributed_launch, '_execution_graph_plan', lambda *a, **kw: admission)
    monkeypatch.setattr(external_pilots, 'run_execution_trials', trials)
    monkeypatch.setattr(external_pilots, 'launch_trial', launch_trial)
    monkeypatch.setattr(host_memory, 'admit', lambda *a: {})
    monkeypatch.setattr(gpu_memory, 'sample_local_peak', lambda *a: nullcontext({}))
    cluster = SimpleNamespace(placement=SimpleNamespace(rank=0, world=2), scratch=tmp_path, store=None,
                              sequence=2, _local_device=lambda: 0)
    envs = dict.fromkeys(('balanced_default', 'capacity_default'), {'MGBFS_EXPERIMENTAL_SEGMENTED24': '1'})
    inventory = [dict(hostname='node', physical_free_bytes=1000, cold_additional_reserve_bytes=0)] * 2
    choice = distributed_launch.profile_external_execution(
        graph, 'native', envs, 'maxmemory', 'balanced_default', inventory, cluster, monotonic() + 110,
        dense_domains={}, archive_directory=tmp_path, archive_output=outputs[0],
        geometry_by_arm=dict.fromkeys(envs, (1, 64)))
    assert launches == ['balanced_default', 'capacity_default']
    assert choice['evidence']['final_round_skipped'] == 'CAPACITY_COMPLETED_EXTERNAL_ARCHIVE'
    from multigpubfs.cluster import _can_share_external_recovery

    assert _can_share_external_recovery(choice['evidence'], choice['selected'], set(), save_all_states=True)
    assert not _can_share_external_recovery(choice['evidence'], choice['selected'], set(), save_all_states=False)
    held = choice['completed_counts']
    return graph, outputs, [held['staging'], remote], held, choice['evidence']


def test_displaced_counts_use_only_admitted_space_and_exact_trial(tmp_path, monkeypatch):
    from multigpubfs import host_memory

    graph = SimpleNamespace(state_elements=1, to_json=lambda: "{}")
    monkeypatch.setattr(host_memory, "COMPACT_CONTROL_BYTES", 0)
    space = {"disk_bytes": host_memory._compact_output_reserve(graph, 2)}
    monkeypatch.setattr(host_memory, "cold_history_inventory", lambda _: space)
    answers = distributed_launch._TrialCounts(tmp_path, graph, 2)
    first, second, third = [{"pid": 1}], [{"pid": 2}], [{"pid": 3}]
    answers.keep("a", 0, first)
    answers.keep("b", 1, second)
    assert answers.get("a", 0) is None and answers.get("b", 1) is second
    space["disk_bytes"] += len(json.dumps(second, separators=(",", ":")).encode())
    answers.keep("a", 2, third)
    assert answers.get("a", 2) is third and answers.get("a", 1) is None
    assert answers.get("b", 1) == second
    next(tmp_path.iterdir()).write_bytes(b"[]")
    assert answers.get("b", 1) is None
