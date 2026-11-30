import json, subprocess
import pytest
from multigpubfs import launch

def query_response(data, code=0):
    return subprocess.CompletedProcess(['mgbfs','key-info'],code,json.dumps(data),'old runtime' if code else '')

@pytest.mark.parametrize('backend',['segmented24','permutation_bitmap'])
def test_old_native_must_not_silently_run_legacy(tmp_path,monkeypatch,backend):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'old')
    monkeypatch.setattr(launch,'native_query',lambda *a,**kw:query_response({'schema':1}))
    with pytest.raises(RuntimeError,match='NATIVE_MEMORY_BACKEND_UNAVAILABLE'):
        launch._require_memory_backend(str(binary),{},backend)

@pytest.mark.parametrize('backend,key',[('segmented24','segmented24_v1'),('permutation_bitmap','permutation_bitmap_v1')])
def test_matching_native_capability_can_be_cached(tmp_path,monkeypatch,backend,key):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'new')
    monkeypatch.setattr('multigpubfs.autotune._dependency_identity', lambda *a,**kw: {
        'cuda_library_sha256':'verified-cuda', 'resolved_dependencies':(('libcuda','verified'),)})
    calls=[]
    def query(*a,**kw):
        calls.append((a,kw));return query_response({'schema':1,key:True,'segmented32_v2':True,'segmented_memory_presets_v1':True})
    monkeypatch.setattr(launch,'native_query',query)
    launch._require_memory_backend(str(binary),{'LD_LIBRARY_PATH':'/one'},backend)
    launch._require_memory_backend(str(binary),{'LD_LIBRARY_PATH':'/one'},backend)
    assert len(calls)==1
    launch._require_memory_backend(str(binary),{'LD_LIBRARY_PATH':'/other'},backend)
    assert len(calls)==2
    binary.write_bytes(b'newer binary')
    launch._require_memory_backend(str(binary),{'LD_LIBRARY_PATH':'/other'},backend)
    assert len(calls)==3

def test_bad_json_is_not_accepted(tmp_path,monkeypatch):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'broken')
    monkeypatch.setattr(launch,'native_query',lambda *a,**kw:subprocess.CompletedProcess([],0,'bad',''))
    with pytest.raises(RuntimeError,match='NATIVE_MEMORY_BACKEND_UNAVAILABLE'):
        launch._require_memory_backend(str(binary),{},'segmented24')

@pytest.mark.parametrize('backend,receipt',[
    ('segmented24',{'backend':'GENERIC_DISTRIBUTED_EXACT'}),
    ('permutation_bitmap',{'backend':'EXPERIMENTAL_SEGMENTED24'}),
    ('segmented24',{'backend':'EXPERIMENTAL_PERMUTATION_BITMAP'}),
])
def test_receipt_must_match_requested_backend(backend,receipt):
    with pytest.raises(RuntimeError,match='NATIVE_MEMORY_BACKEND_RECEIPT_MISMATCH'):
        launch._check_memory_backend_receipt(receipt,backend)

def test_matching_receipts_are_accepted():
    launch._check_memory_backend_receipt({'backend':'EXPERIMENTAL_SEGMENTED24'},'segmented24')
    launch._check_memory_backend_receipt({'backend':'EXPERIMENTAL_PERMUTATION_BITMAP'},'permutation_bitmap')
    launch._check_memory_backend_receipt({'backend':'GENERIC'},'legacy')

@pytest.mark.parametrize('backend,key',[('segmented24','segmented24_v1'),('permutation_bitmap','permutation_bitmap_v1')])
def test_pre_32bit_native_is_rejected(tmp_path,monkeypatch,backend,key):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'old ABI')
    monkeypatch.setattr(launch,'native_query',lambda *a,**kw:query_response({'schema':1,key:True}))
    with pytest.raises(RuntimeError,match='NATIVE_MEMORY_BACKEND_UNAVAILABLE'):
        launch._require_memory_backend(str(binary),{},backend)

@pytest.mark.parametrize('name',['segmented','segmented32','segmented24'])
def test_segmented_names_select_same_memory_backend(name):
    assert launch._normalize_memory_backend(name)=='segmented24'

def test_normalize_other_memory_backends():
    assert launch._normalize_memory_backend('legacy')=='legacy'
    assert launch._normalize_memory_backend('permutation_bitmap')=='permutation_bitmap'
    with pytest.raises(ValueError, match='INVALID_MEMORY_BACKEND'):
        launch._normalize_memory_backend('unknown')


@pytest.mark.parametrize("generator,capacity,segmented", [
    ([1, 0, 2], (2**32 - 4) // 3, False),
    ([1, 0, 2], (2**32 - 4) // 3 + 1, True),
    ([1, 2, 0], 2**31 - 2, False),
    ([1, 2, 0], 2**31 - 1, True),
])
def test_capacity_selects_segmented_before_legacy_limits(
    tmp_path, monkeypatch, generator, capacity, segmented
):
    from multigpubfs import GraphDefinition

    graph = GraphDefinition.permutation([generator], [0, 1, 2])
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(launch, "native_runtime", lambda *_, **_options: ("mgbfs", {}))
    monkeypatch.setattr(launch, "_require_memory_backend", lambda *_: {})
    monkeypatch.setattr("multigpubfs.host_memory.admit", lambda *_, **__: {})

    class ReachedPreflight(Exception):
        pass

    def prepare(_native, _devices, env, _output, _graph):
        assert (env.get("MGBFS_EXPERIMENTAL_SEGMENTED24") == "1") is segmented
        assert "MGBFS_SEGMENT_MAX_RANK_STATES" not in env
        raise ReachedPreflight

    monkeypatch.setattr("multigpubfs.nccl_preflight.prepare", prepare)
    options = {"devices": [0], "capacity": capacity, "autotune": False, "_native_env": {}}
    with pytest.raises(ReachedPreflight):
        launch.run_graph(graph, tmp_path / "auto", **options)
    if capacity > 2**31 - 2:
        with pytest.raises(ValueError, match="INVALID_CAPACITY"):
            launch.run_graph(graph, tmp_path / "legacy", memory_backend="legacy", **options)


@pytest.mark.parametrize("memory_backend,capable,promoted", [
    (None, True, True), (None, False, False), ("legacy", True, False),
])
def test_implicit_rolling_index_ceiling_uses_segmented_before_production(
    tmp_path, monkeypatch, memory_backend, capable, promoted,
):
    from multigpubfs import GraphDefinition

    start = list(range(13))
    graph = GraphDefinition.permutation([start[1:] + [0], [12] + start[:-1], [1, 0, *start[2:]]], start)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(launch, "native_runtime", lambda *_, **__: ("mgbfs", {}))
    monkeypatch.setattr(launch, "_native_key_info", lambda *_: dict.fromkeys((
        "segmented24_v1", "segmented32_v2", "segmented_memory_presets_v1"), capable))
    monkeypatch.setattr("multigpubfs.host_memory.admit", lambda *_, **__: {})
    monkeypatch.setattr(launch, "native_query", lambda *_args, **_options: query_response({
        "plan": {"history_layers": 3, "capacity": launch._LEGACY_ROLLING_CAPACITY}, "devices": [0],
    }))

    class PlanningReached(Exception):
        pass

    def prepare(_native, _devices, env, _output, _graph):
        if env.get("MGBFS_EXPERIMENTAL_SEGMENTED24") == "1":
            raise PlanningReached("segmented")
        return env, None

    def legacy_production(*_args, **_options):
        raise PlanningReached("legacy")

    monkeypatch.setattr("multigpubfs.nccl_preflight.prepare", prepare)
    monkeypatch.setattr(launch, "_rank_launch_config", legacy_production)
    with pytest.raises(PlanningReached, match="segmented" if promoted else "legacy"):
        launch.run_graph(graph, tmp_path / "result", devices=[0], autotune=False,
                         memory_backend=memory_backend, _native_env={})


def test_capability_cache_retains_exact_exchange_feature(tmp_path, monkeypatch):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'exact')
    monkeypatch.setattr('multigpubfs.autotune._dependency_identity', lambda *a,**kw: {
        'cuda_library_sha256':'verified-cuda', 'resolved_dependencies':(('libcuda','verified'),)})
    calls=[]
    def query(*args,**kwargs):
        calls.append(1);return query_response({'schema':1,'segmented24_v1':True,'segmented32_v2':True,'segmented_memory_presets_v1':True,'segmented_exact_exchange_v1':True})
    monkeypatch.setattr(launch,'native_query',query)
    assert launch._require_memory_backend(str(binary),{},'segmented24')['segmented_exact_exchange_v1'] is True
    assert launch._require_memory_backend(str(binary),{},'segmented24')['segmented_exact_exchange_v1'] is True
    assert len(calls)==1

@pytest.mark.parametrize('backend,key',[('segmented24','segmented24_v1'),('permutation_bitmap','permutation_bitmap_v1')])
def test_pre_vram_preset_binary_cannot_silently_ignore_new_options(tmp_path,monkeypatch,backend,key):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'abi2')
    monkeypatch.setattr(launch,'native_query',lambda *a,**kw:query_response({'schema':1,key:True,'segmented32_v2':True}))
    with pytest.raises(RuntimeError,match='NATIVE_MEMORY_BACKEND_UNAVAILABLE'):
        launch._require_memory_backend(str(binary),{},backend)


def test_capabilities_are_not_cached_when_dependencies_cannot_be_identified(tmp_path,monkeypatch):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'unidentified')
    monkeypatch.setattr('multigpubfs.autotune._dependency_identity',lambda *a,**kw:None)
    calls=[]
    def query(*a,**kw):
        calls.append(1)
        return query_response({'schema':1,'segmented24_v1':True,'segmented32_v2':True,'segmented_memory_presets_v1':True})
    monkeypatch.setattr(launch,'native_query',query)
    launch._require_memory_backend(str(binary),{},'segmented24')
    launch._require_memory_backend(str(binary),{},'segmented24')
    assert len(calls)==2


def test_changed_cuda_library_invalidates_capability_cache(tmp_path,monkeypatch):
    binary=tmp_path/'mgbfs';binary.write_bytes(b'identified')
    identity={'cuda_library_sha256':'first', 'resolved_dependencies':(('libcuda','first'),)}
    monkeypatch.setattr('multigpubfs.autotune._dependency_identity',lambda *a,**kw:dict(identity))
    calls=[]
    def query(*a,**kw):
        calls.append(1)
        return query_response({'schema':1,'segmented24_v1':True,'segmented32_v2':True,'segmented_memory_presets_v1':True})
    monkeypatch.setattr(launch,'native_query',query)
    launch._require_memory_backend(str(binary),{},'segmented24')
    launch._require_memory_backend(str(binary),{},'segmented24')
    assert len(calls)==1
    identity['cuda_library_sha256']='second'
    launch._require_memory_backend(str(binary),{},'segmented24')
    assert len(calls)==2
