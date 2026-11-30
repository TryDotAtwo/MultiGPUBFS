"""Exercise an installed MultiGPUBFS wheel through a real CayleyPy graph."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

from cayleypy import CayleyGraph, CayleyGraphDef
import multigpubfs
from multigpubfs import enable_native, open_session
from multigpubfs.native_distribution import native_runtime


def expected_layers(start, generators):
    """CPU oracle directly on the CayleyPy fixture inputs."""
    frontier = {tuple(start)}
    seen = set(frontier)
    layers = []
    while frontier:
        layers.append(sorted(frontier))
        frontier = {
            tuple(state[index] for index in move)
            for state in frontier
            for move in generators
        } - seen
        seen.update(frontier)
    return layers


def verify_result(result, preset, oracle, *, archived):
    assert result.bfs_completed, result.report
    assert result.layer_sizes == list(map(len, oracle)), result.layer_sizes
    for depth in (len(oracle) - 2, len(oracle) - 1):
        assert sorted(map(tuple, result.get_layer(depth))) == oracle[depth], depth
    if archived:
        for depth, expected in enumerate(oracle):
            assert sorted(result.iter_states(depth)) == expected, depth
    assert not (result.output / 'atlas-publication.json').exists(), result.output
    policy = result.report['session_policy']
    assert policy['preset'] == preset, policy
    return {'preset': preset, 'policy': policy, 'layer_sizes': result.layer_sizes,
            'backend': result.report['backend'], 'output': preset, 'full_state_archive': archived}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=2)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error('--gpus must be positive')

    distribution = importlib.metadata.distribution('multigpubfs')
    package = Path(multigpubfs.__file__).resolve().parent
    assert package == distribution.locate_file('multigpubfs').resolve(), package
    ambient_overrides = ('PYTHONPATH', 'MGBFS_EXECUTABLE', 'MGBFS_CUDA_LIB_DIR',
                         'MGBFS_CUDART_LIB_DIR', 'LD_LIBRARY_PATH', 'LD_PRELOAD')
    assert not any(os.environ.get(key) for key in ambient_overrides), ambient_overrides
    native, env = native_runtime()
    native = Path(native).resolve()
    assert native == package / '_native/bin/mgbfs', native
    manifest = json.loads((native.parents[1] / 'manifest.json').read_text())
    assert manifest['bundled_runtime'], manifest
    capabilities = json.loads(subprocess.check_output([native, 'key-info'], env=env, text=True))
    required = ('segmented_memory_presets_v1', 'segmented_packet_transport_v1',
                'bitmap_dense_frontier_v1', 'bitmap_pack4_adaptive_v2',
                'graph_save_all_states_v1')
    assert all(capabilities.get(key) is True for key in required), capabilities

    inventory = subprocess.check_output([
        'nvidia-smi', '--query-gpu=name,compute_cap,driver_version', '--format=csv,noheader',
    ], text=True).splitlines()
    start = [0, 1, 2, 3]
    generators = [[1, 2, 3, 0], [1, 0, 2, 3]]
    definition = CayleyGraphDef.create(generators, central_state=start)
    oracle = expected_layers(start, generators)
    args.output.mkdir(parents=True, exist_ok=False)
    enable_native(recovery=False)
    graph = CayleyGraph(definition, device='cpu')
    balanced = graph.bfs(gpus=args.gpus, preset='balanced', save_all_states=True,
                         output=args.output / 'balanced')
    cases = [verify_result(balanced, 'balanced', oracle, archived=True)]
    with open_session(gpus=args.gpus, tune='auto', output_root=args.output) as session:
        maxmemory = session.bfs(definition, preset='maxmemory', output=args.output / 'maxmemory')
        cases.append(verify_result(maxmemory, 'maxmemory', oracle, archived=False))
    receipt = {
        'schema': 1,
        'status': 'VERIFIED_INSTALLED_CAYLEYPY_GPU_BFS',
        'module': str(package),
        'installed_version': distribution.version,
        'gpus_requested': args.gpus,
        'physical_gpu_inventory': inventory,
        'native_manifest': manifest,
        'cases': cases,
    }
    (args.output / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'gpus_requested': args.gpus,
                      'cases': {case['preset']: case['backend'] for case in cases}}))


if __name__ == '__main__':
    main()
