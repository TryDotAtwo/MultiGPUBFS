"""Public archive replay and the codec/quota boundary; mocked native, no GPU."""
from contextlib import nullcontext
from copy import deepcopy
import json
from subprocess import CompletedProcess

import pytest

from multigpubfs import GraphDefinition, open_session
from multigpubfs import api, distributed_launch, execution_selection, gpu_memory, host_memory, profile_selection, _topspin
from multigpubfs.host_memory import STATE_ARCHIVE_DISK_ENV
from multigpubfs.memory_admission import TraversalMemory
from multigpubfs.traversal_receipt import write_state_archive


@pytest.mark.parametrize('refusal', ['rank-quota', 'source-contract', 'filesystem-change', 'filesystem-unavailable'])
def test_public_archive_hash_replays_live_cuts_then_refuses_unsafe_output(tmp_path, monkeypatch, refusal):
    graph = GraphDefinition.matrix(2, 1, [([2, 0, 0, 1], 8192), ([2, 1, 0, 1], 8192)], [0, 1])
    sizes = [1, *(1 << index for index in range(13))]
    memory = TraversalMemory('segmented24', 'batch', 'DEFAULT_HASH', {})
    features = dict(graph_save_all_states_v1=True, graph_profile_state_archive_v1=True,
                    graph_state_archive_rank_budget_v1=True, segmented_warp_hash_safe_v1=True,
                    segmented_exact_cold_history_v1=True, segmented_exact_exchange_v1=True,
                    segmented_hash_series_v1=True, segmented_strategies_v1={'batch': True, 'warp': True})
    inventory = [dict(device=device, free_bytes=8 << 30, physical_free_bytes=8 << 30,
                      additional_reserve_bytes=0, cold_additional_reserve_bytes=0) for device in range(2)]
    pilots, launches, admissions, cold_directories = [], [], [], []

    def cold_inventory(directory):
        # Actual82ed default-output failure: an admitted but unselected cold
        # candidate followed each run-* parent, poisoning the request identity.
        cold_directories.append(str(directory.resolve()))
        return dict(node='node-a', directory=cold_directories[-1], ram_bytes=1 << 30,
                    disk_bytes=(8 << 30) - len(launches) * (32 << 20))

    def plan():
        phase = len(launches)
        ranks = [dict(world=2, shards=1, batch=128, queue_capacity=4096,
                      capacity=(1 << 20) - phase * 101 - rank, state_bytes=8, elements=2,
                      history_algorithm='HASH', table_layout='SHARD_HASH_REGIONS_SHARED_OVERFLOW')
                 for rank in range(2)]
        return dict(plan=ranks[0], rank_plans=ranks, owner_cuts=[0, (1 << 31) + phase * 17, 1 << 32],
                    graph_digest=graph.digest(), devices=[0, 1], world=2)

    def native_query(command, **_options):
        assert command[1] == 'graph-plan' and command[4:] == ['1', 'auto', '128']
        admissions.append(plan())
        return CompletedProcess(command, 0, json.dumps(admissions[-1]), '')

    def admit(_graph, _native, prepare, _inventory, _deadline):
        return dict.fromkeys(prepare, True), {}

    def choose(_graph, candidates, *_args, **options):
        assert options['save_all_states'] is True and 'current' in candidates
        assert 'hash_cold_history' in candidates
        pilots.append(tuple(candidates))
        geometry = [{key: row[key] for key in ('world', 'shards', 'batch', 'queue_capacity', 'capacity', 'state_bytes')}
                    for row in plan()['rank_plans']]
        return 'current', dict(selected='current', status='MEASURED', scope='FULL_BFS',
            matched_layer_sizes=sizes, selected_rank_geometry=geometry, selected_admitted_batches=[128, 128], attempts=[])

    def run_graph(actual, output, *, _native_env, **options):
        if options.get('_prepare_execution_env'):
            prepared = dict(_native_env, MGBFS_SEGMENT_STRATEGY=options['segment_strategy'])
            if refusal == 'rank-quota' and len(launches) == 2:
                # Automatic cold/output admission can shrink independently of
                # request identity. Aggregate space alone must not approve it.
                prepared[STATE_ARCHIVE_DISK_ENV] = str(1 << 20)
            return prepared
        assert options['save_all_states'] and options['segment_strategy'] == 'batch' and not options['autotune']
        report = dict(plan(), status='COMPLETE', reason='FRONTIER_EXHAUSTED', layer_sizes=sizes,
                      bfs_seconds=0.1, backend='EXPERIMENTAL_SEGMENTED24')
        quota = _native_env.get(STATE_ARCHIVE_DISK_ENV)
        launches.append(quota)
        report['segment_memory_by_rank'] = [dict(segment_strategy='batch', resident_codec='unpacked-soa',
            admitted_batch=128, **({'state_archive_disk_budget_bytes': int(quota)} if quota else {})) for _ in range(2)]
        output.mkdir()
        (output / 'states.json').write_text(json.dumps({'current': []}))
        locators = []
        rows = [sum(sizes) // 2, sum(sizes) - sum(sizes) // 2]
        for rank, count in enumerate(rows):
            locators.append(dict(schema=1, rank=rank, world=2, graph_digest=actual.digest(), state_width=2,
                state_encoding='signed_int64_le_vectors', archive_status='COMPLETE',
                completed_through_depth=len(sizes) - 1, rows=count,
                states=dict(file='states.bin', bytes=count * 16, sha256='a' * 64),
                layers=dict(file='layers.jsonl', bytes=len(sizes) * 128, sha256='b' * 64),
                path=str(output / f'rank-{rank}/states-all/manifest.json'),
                manifest='states-all/manifest.json', manifest_sha256='c' * 64))
        # Native payload writing is mocked, while the actual global archive
        # locator/prefix/capacity consumer executes, as in existing archive tests.
        write_state_archive(output, report, locators)
        for row in inventory:
            row['free_bytes'] -= 32 << 20
            row['physical_free_bytes'] -= 32 << 20
        return report

    # The analytic solver can now discharge this graph before native admission.
    # Exercise the native archive consumer and its refusal paths in isolation.
    monkeypatch.setattr(api, '_analytic_plan', lambda *_args: None)
    monkeypatch.setattr(api, 'native_runtime', lambda *_a, **_k: ('native', {}))
    monkeypatch.setattr(api, 'run_graph', run_graph)
    monkeypatch.setattr(api.BfsSession, '_live_inventory', lambda *_a: inventory)
    monkeypatch.setattr(api.BfsSession, '_memory_policy', lambda *_a, **_k: (memory, features))
    monkeypatch.setattr('multigpubfs.memory_admission.automatic_dense', lambda *_a, **_k: (None, None))
    monkeypatch.setattr(_topspin, 'dihedral_request', lambda *_a: None)
    monkeypatch.setattr(_topspin, 'rotation_execution_candidates', lambda *_a: {})
    monkeypatch.setattr(distributed_launch, 'preflight_execution_candidates', admit)
    monkeypatch.setattr(distributed_launch, 'execution_geometry_arms', lambda *_a, **_k: {})
    monkeypatch.setattr(distributed_launch, 'native_query', native_query)
    monkeypatch.setattr(execution_selection, 'choose_execution', choose)
    monkeypatch.setattr(gpu_memory, 'sample_local_peak', lambda *_a: nullcontext({}))
    monkeypatch.setattr(profile_selection, 'registry_source', lambda *_a: None)
    monkeypatch.setattr(host_memory, 'cold_history_inventory', cold_inventory)

    with open_session(devices=(0, 1), output_root=tmp_path, tune='auto') as session:
        first = session.bfs(graph, save_all_states=True)
        second = session.bfs(graph, save_all_states=True)
        assert str(first.output.parent) != str(second.output.parent)
        assert cold_directories[0] != cold_directories[1]
        replay = second.report['execution_selection']
        assert replay['reused'] and replay['production_hash_recipe_confirmed']
        assert replay['production_archive_prefix_confirmed'] and replay['production_geometry_confirmed']
        assert replay['live_admission']['pilot_owner_cuts'] == [0, 1 << 31, 1 << 32]
        assert replay['live_admission']['geometry_changed'] and replay['production_performance_status'] == 'UNVERIFIED_OWNER_CUTS'
        quotas = replay['live_admission']['archive_readmission']['quota_bytes_per_rank']
        assert quotas == [int(launches[1])] * 2 and int(launches[1]) > sum(sizes) * 16
        if refusal == 'source-contract':
            cached = next(iter(session._execution_profiles.values()))
            cached['_execution_cache_geometry']['hash_archive_recipe']['source_elements'] += 1
        elif refusal == 'filesystem-change':
            filesystem = api._archive_filesystem_identity(second.output.parent)
            monkeypatch.setattr(api, '_archive_filesystem_identity', lambda _directory: (*filesystem, 'changed'))
        elif refusal == 'filesystem-unavailable':
            monkeypatch.setattr(api, '_archive_filesystem_identity', lambda _directory: None)
        third = session.bfs(graph, save_all_states=True)

    assert first.bfs_completed and second.bfs_completed and third.bfs_completed
    assert len(pilots) == 2 and len(admissions) == (1 if refusal.startswith('filesystem-') else 2)
    refused = third.report['execution_selection']
    assert not refused.get('reused')
    assert refused['cache_decision']['reason'] == {
        'filesystem-change': 'REQUEST_IDENTITY_NOT_FOUND',
        'filesystem-unavailable': 'ARCHIVE_FILESYSTEM_IDENTITY_UNAVAILABLE',
    }.get(refusal, 'ARCHIVE_PER_RANK_RECIPE_OR_QUOTA_REFUSED')
    assert refused['production_archive_prefix_confirmed']


def test_archive_hash_readmission_requires_full_packed_program_and_actual_rank_quotas():
    from multigpubfs.affine_coordinates import compile_matrix_coordinates
    from multigpubfs.affine_packed import certificate, program_digest

    graph = GraphDefinition.matrix(1, 1, [([2], 3)], [1])
    proof = certificate(graph, compile_matrix_coordinates(graph, precompress=False))
    resident = dict(codec='affine-packed-v1', source_elements=1, key_bytes=proof['key_bytes'], program_digest=proof['program_digest'])
    ranks = [dict(world=2, shards=1, batch=128, queue_capacity=4096, capacity=4096,
                  state_bytes=1, elements=proof['key_bytes'], resident_state=resident, history_algorithm='HASH') for _ in range(2)]
    report = dict(status='COMPLETE', graph_digest=graph.digest(), layer_sizes=[1, 1], devices=[0, 1],
                  rank_plans=ranks, owner_cuts=[0, 1 << 31, 1 << 32], affine_packed=proof,
                  state_archive=dict(archive_status='COMPLETE', graph_digest=graph.digest(), layer_sizes=[1, 1],
                                     state_encoding='signed_int64_le_vectors', state_width=1))
    execution = dict(program_digest=proof['program_digest'], generation='cuda-packed-affine-delta-rows-v1',
                     equality='all-key-bytes', state_bytes=1, elements=proof['key_bytes'], source_elements=1,
                     original_generators=1, original_output='gpu-original-i64-v1',
                     archive_output='gpu-original-i64-v1', route_launches=1)
    report['segment_memory_by_rank'] = [dict(rank=rank, device=rank, affine_packed=proof,
                                             affine_packed_execution=execution) for rank in range(2)]
    recipe = distributed_launch.hash_archive_recipe(report)
    assert recipe is not None and recipe['packed_certificate'] == proof
    geometry = dict(hash_archive_recipe=recipe)
    context = dict(save_all_states=True, rank_budget_capable=True, environment={}, disk_free_bytes=16 << 20)
    admitted = distributed_launch.readmit_hash_archive(geometry, report, context)
    assert admitted is not None
    changed = deepcopy(report)
    changed['affine_packed']['origin'][0] = 0
    changed['affine_packed']['program_digest'] = program_digest(changed['affine_packed'])
    assert distributed_launch.readmit_hash_archive(geometry, changed, context) is None
    assert distributed_launch.readmit_hash_archive(geometry, report, dict(context, save_all_states=False)) is None
    assert distributed_launch.readmit_hash_archive(geometry, report, dict(context,
        environment={STATE_ARCHIVE_DISK_ENV: str(admitted['minimum_bytes_per_rank'] - 1)})) is None
    geometry['hash_archive_readmission'] = admitted
    quota = admitted['quota_bytes_per_rank'][0]
    for row in report['segment_memory_by_rank']:
        row['state_archive_disk_budget_bytes'] = quota
    assert distributed_launch._hash_archive_replay_matches(geometry, report)
    report['segment_memory_by_rank'][1]['state_archive_disk_budget_bytes'] -= 1
    assert not distributed_launch._hash_archive_replay_matches(geometry, report)
