"""External rank launch with network bootstrap and bounded collective tuning."""
import os,json,time,tempfile,subprocess,hashlib,statistics,base64,socket
from pathlib import Path
from .process_control import NativeGraphAdmissionError, query as native_query
from .network_control import ControlStore, _deadline_remaining
from .autotune import _dependency_identity,_transport_variants

_PATH_PHASES = ('production', 'path-replay', 'path-reduced', 'path-floor', 'path-mapped-floor',
                'path-device-floor', 'path-grown-floor', 'path-device-parents')

def _external_profile_choice(pilots, hardware_policy, capacity):
    if not pilots:
        return None
    longest = max(pilots, key=lambda p: len(p["layer_sizes"]))["layer_sizes"]
    for pilot in pilots:
        sizes = pilot["layer_sizes"]
        if (not sizes or sizes[0] != 1 or sizes != longest[:len(sizes)]
                or pilot["status"] == "COMPLETE" and len(sizes) != len(longest)):
            raise RuntimeError("EXTERNAL_PROFILE_PREFIX_MISMATCH")
    depth = min(min(len(p["layer_seconds"]), len(p["layer_sizes"]) - 1) for p in pilots)
    samples = [p["layer_seconds"][1:depth] for p in pilots]
    if any(type(t) not in (int, float) or not 0 <= t < float("inf") for times in samples for t in times):
        raise RuntimeError("EXTERNAL_PROFILE_INVALID_COMMIT_TIME")
    from .hardware_profiles import matched_choice
    winner, scores, evidence = matched_choice(pilots, range(1, depth))
    comparable = evidence is not None
    fields = ("generator_backend", "shards", "batch_fraction", "transport",
              "candidate_order", "history_algorithm", "owner_lanes")
    # A GEMM pilot at one shard/batch geometry does not reserve its workspace
    # for a different winning CUDA plan. Keep the winning allocation contract.
    return dict(**{key: pilots[winner][key] for key in fields},
                reserve_generator_backend=pilots[winner]["generator_backend"],
                status=("MEASURED_EQUAL_PREFIX_EXTERNAL_PROFILE" if comparable else
                        "INSUFFICIENT_PREFIX_CONSERVATIVE_PROFILE"),
                pilots=pilots, common_depth=depth, scores_seconds=scores, rate_comparison=evidence,
                hardware_policy=hardware_policy, pilot_capacity_per_rank=capacity,
                scope="bounded hardware-derived collective prefix, no global optimum claim")


def _external_variants(graph,env,allow_gemm=False,hardware_shards=None):
 history=env.get('MGBFS_GENERIC_HISTORY')
 base=[v+(history or 'hash',int(env.get('MGBFS_GENERIC_OWNER_LANES','1')) if history=='sorted' else 0) for v in _transport_variants(graph,env,hardware_shards)]
 if history in (None,'sorted') and env.get('MGBFS_GENERIC_SORT') in (None,'none'):
  packed=graph.action['kind']=='permutation' and graph.state_elements<=24 and all(0<=v<=255 for v in graph.start)
  transport=env.get('MGBFS_GENERIC_TRANSPORT') or ('full' if packed else 'parent')
  from .hardware_profiles import sorted_lane_contrast
  base += [(count,1.0,transport,'none','sorted',lane)
           for count,lane in sorted_lane_contrast(env,hardware_shards or ())]
  base=list(dict.fromkeys(base))
 from .generation import gemm_supported
 forced=env.get('MGBFS_GENERIC_GENERATOR','cuda')
 if forced not in ('cuda','gemm'):raise ValueError('INVALID_GENERIC_GENERATOR')
 if forced=='gemm' and not gemm_supported(graph):raise ValueError('GEMM_GRAPH_NOT_EXACTLY_SUPPORTED')
 base=[v+(forced,) for v in base]
 if allow_gemm and 'MGBFS_GENERIC_GENERATOR' not in env and gemm_supported(graph):base.append(base[0][:-1]+('gemm',))
 return base

def _external_profile_plans(graph,env,inventory,capacity,batch,admit,allow_gemm):
    """Admit all alternatives with the same user constraints as production."""
    from .hardware_profiles import startup_policy
    first = _transport_variants(graph,env)[0][0]
    baseline = admit('hardware-baseline',inventory,first,capacity,batch=batch)
    hardware = startup_policy(baseline['inventory'],baseline['plan'])
    variants, plans = [], []
    for i, variant in enumerate(_external_variants(graph,env,allow_gemm,hardware['shards'])):
        count, fraction, transport, order, history, lanes, generator = variant
        if batch is not None and fraction != 1.0:
            continue
        try:
            plan = admit('profile-'+str(i),inventory,count,capacity,batch=batch,
                         transport=transport,order=order,history=history,
                         lanes=lanes,generator=generator)['plan']
        except RuntimeError as error:
            if any(code in str(error) for code in (
                    'REQUESTED_CAPACITY_EXCEEDS_ADMISSION','REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION',
                    'REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION','GENERIC_DISTRIBUTED_NO_CAPACITY',
                    'GENERIC_DISTRIBUTED_HEADROOM')):
                continue
            raise
        if fraction != 1.0 and plan['batch'] == 1:
            continue
        if batch is not None and plan['batch'] != batch:
            raise RuntimeError('EXTERNAL_PROFILE_BATCH_MISMATCH')
        # A low-capacity alternative must not shrink every sorted pilot
        # below its requested batch. Preserve the pin in final admission.
        if batch is not None and plan['capacity'] < batch:
            continue
        variants.append(variant)
        plans.append(plan)
    common = min((p['capacity'] for p in plans),default=0)
    return hardware, variants, plans, common


def _phase_environment(env,transport=None,order=None,history=None,lanes=None,generator=None):
 result=dict(env)
 for key,value in [('MGBFS_GENERIC_TRANSPORT',transport),('MGBFS_GENERIC_SORT',order),('MGBFS_GENERIC_HISTORY',history),('MGBFS_GENERIC_OWNER_LANES',lanes),('MGBFS_GENERIC_GENERATOR',generator)]:
  if value is not None:result[key]=str(value)
 return result

def _match_resident_reserve(env, inventory):
 values=[item.get('additional_reserve_bytes') for item in inventory]
 if not values or any(type(value) is not int or value<0 or value!=values[0] for value in values):
  raise RuntimeError('EXTERNAL_RESIDENT_RESERVE_CONSENSUS')
 return dict(env,MGBFS_GENERIC_VRAM_RESERVE_BYTES=str(values[0]))


def _collective_path_plan(store, key, rank, plan):
    """Share a rank-zero admission stop before any peer launches a job."""
    if rank == 0:
        try:
            result = plan()
        except NativeGraphAdmissionError as error:
            from .path_search import _path_memory_refusal
            if not _path_memory_refusal(error):
                raise
            result = {"path_capacity_refusal": error.native_code}
        store.put(key, result)
    return store.get(key)


def _cold_profile_inventory(inventory):
    if not inventory or any(type(item.get('physical_free_bytes')) is not int or item['physical_free_bytes'] <= 0
                            or type(item.get('cold_additional_reserve_bytes')) is not int
                            or item['cold_additional_reserve_bytes'] < 0 for item in inventory):
        return None
    if len({item['cold_additional_reserve_bytes'] for item in inventory}) != 1:
        return None
    return [dict(item, free_bytes=item['physical_free_bytes'],
                 additional_reserve_bytes=item['cold_additional_reserve_bytes']) for item in inventory]


def _segmented_environment_identity(env, *, save_all_states=False):
    from .host_memory import HISTORY_TMPFS_CGROUP_ENV, HISTORY_TMPFS_ENV, HISTORY_TMPFS_GROUPS_ENV, STATE_ARCHIVE_DISK_ENV
    from .launch import _COLD_HISTORY_ENV, _COLD_HISTORY_RANK_BUDGET
    from .memory_admission import DENSE_AFFINE_ENV, DENSE_COLOR_BITS_ENV, DENSE_CYCLIC_PHASE_ENV, DENSE_PRIME_PHASE_ENV, LOCAL_DIRECT_RANK_ENV, coordinate_environment_keys

    identity = {key: value for key, value in env.items()
                if (key.startswith(('MGBFS_SEGMENT_', 'MGBFS_BITMAP_', '_MGBFS_PRESET_'))
                    or key in ('MGBFS_MEMORY_PRESET', 'MGBFS_EXPERIMENTAL_BITMAP',
                               'MGBFS_GENERIC_VRAM_RESERVE_BYTES', 'MGBFS_DENSE_ADJACENT_RANK',
                               'MGBFS_DENSE_PRODUCT_RANK', 'MGBFS_DENSE_XOR_SPAN', 'MGBFS_DENSE_XOR_PULL',
                               'MGBFS_DENSE_XOR_PULL_SPARSE_EXCHANGE', 'MGBFS_DENSE_XOR_PULL_GROUPED', DENSE_CYCLIC_PHASE_ENV,
                               DENSE_PRIME_PHASE_ENV, DENSE_AFFINE_ENV, DENSE_COLOR_BITS_ENV, LOCAL_DIRECT_RANK_ENV)
                 or key in coordinate_environment_keys())
                and key != 'MGBFS_SEGMENT_PACKET_BIND_ADDR'}
    directory, ram, disk = _COLD_HISTORY_ENV
    if directory in identity and env.get(_COLD_HISTORY_RANK_BUDGET) == '1':
        # The worker's readiness handshake compares the history mode. Paths
        # and budgets apply to local sorting and lookup after exact exchange.
        identity[directory] = True
        identity.pop(ram, None)
        identity.pop(disk, None)
        if HISTORY_TMPFS_GROUPS_ENV in identity:
            # The shared manifest binds each rank's quota and cgroup in native
            # configuration. The local values can differ between kernel groups.
            identity.pop(HISTORY_TMPFS_ENV, None)
            identity.pop(HISTORY_TMPFS_CGROUP_ENV, None)
    if save_all_states:
        identity[STATE_ARCHIVE_DISK_ENV] = STATE_ARCHIVE_DISK_ENV in env
    return identity


def _execution_prefix(admission, reports):
    from .external_pilots import ExternalTrialUnavailable, PILOT_ADMISSION_REFUSAL
    from .process_control import NativeGraphAdmissionError
    from .segmented_profile import _pilot_evidence
    from .traversal_receipt import _agreed_archive_failed_depth

    refusals = [report.get(PILOT_ADMISSION_REFUSAL) for report in reports]
    if any(refusals):
        # The coordinator receives these only after every trial rank has exited.
        # A partial or contradictory observation cannot prove a plan is inadmissible.
        if len(reports) == admission['plan']['world'] and refusals[0] and all(
                code == refusals[0] for code in refusals):
            raise NativeGraphAdmissionError(f'EXTERNAL_EXECUTION_ADMISSION_REFUSED: {refusals[0]}', refusals[0])
        raise ExternalTrialUnavailable('MIXED_ADMISSION')

    sizes, committed, _, (backend, _), owner_cuts = _pilot_evidence(admission, reports)
    first = reports[0]
    timing = [report.get('bfs_seconds') for report in reports]
    result = dict(backend=backend, status=first['status'], reason=first['reason'], layer_sizes=sizes, world=len(reports),
                  rank_plans=admission.get('rank_plans', [admission['plan']] * len(reports)),
                  layer_committed_seconds=[max(times) for times in zip(*committed)])
    if owner_cuts is not None:
        result['owner_cuts'] = owner_cuts
    failed_depth = _agreed_archive_failed_depth(reports)
    if failed_depth is not None:
        result['state_archive_failed_depth'] = failed_depth
    if all(type(seconds) in (int, float) and 0 < seconds < float('inf') for seconds in timing):
        result['bfs_seconds'] = max(timing)
    rank_memory = [report.get('segment_memory') for report in reports]
    if all(isinstance(row, dict) for row in rank_memory):
        result['segment_memory_by_rank'] = rank_memory
        if admission.get('affine_packed') is not None:
            result['devices'] = list(admission['devices'])
            result['segment_memory_by_rank'] = [dict(row, rank=index, device=device)
                for index, (row, device) in enumerate(zip(rank_memory, admission['devices']))]
    result.update(_physical_peak_fields([report.get('_execution_memory') for report in reports]))
    return result


def _attach_pilot_archive(directory, digest, result, reports):
    """Keep the validated export contract through selection, in pilot scratch only."""
    from .traversal_receipt import archive_commit_timestamps, write_state_archive

    # Each worker verified its own files before releasing the trial directory.
    # Aggregate only their metadata, never reopen a remote path on rank zero.
    result['graph_digest'] = digest
    write_state_archive(directory, result, [report['_execution_archive'] for report in reports])
    result['layer_committed_seconds'] = archive_commit_timestamps(reports, len(result['layer_sizes']))


def _rank_peak(sample, index=0):
    if sample.get('samples', 0) < 3 or sample.get('error'):
        return None
    return {
        'scope': sample['scope'],
        'device': f"{socket.gethostname()}:{sample['pci_bus_ids_by_rank'][index]}",
        'peak': sample['peak_bytes_by_rank'][index],
        'baseline': sample['baseline_bytes_by_rank'][index],
    }


def _record_trial_memory(report, sample):
    """Keep the rank's raw NVML observation even when the cohort cannot certify a saving."""
    from .external_pilots import _OBSERVATION

    report['_execution_memory'] = _rank_peak(sample)
    polls = sample.get('samples', 0)
    baselines = sample.get('baseline_bytes_by_rank')
    peaks = sample.get('peak_bytes_by_rank')
    baseline = baselines[0] if baselines else None
    # The sampler initializes its peak accumulator to zero before the first poll.
    peak = peaks[0] if polls and peaks else None
    if sample.get('error'):
        status = 'SAMPLER_ERROR'
    elif peak is None or baseline is None:
        status = 'NO_SAMPLE'
    elif report['_execution_memory'] is None:
        status = 'TOO_FEW_POLLS'
    elif peak <= baseline:
        status = 'NO_INCREASE'
    else:
        status = 'OBSERVED'
    report.setdefault(_OBSERVATION, {})['nvml'] = dict(
        status=status, samples=polls, baseline_bytes=baseline, peak_bytes=peak,
    )


def _physical_peak_fields(memory):
    if not memory or any(sample is None for sample in memory):
        return {}
    devices = [sample['device'] for sample in memory]
    scopes = {sample['scope'] for sample in memory}
    if len(set(devices)) != len(memory) or len(scopes) != 1:
        return {}
    return dict(physical_devices_by_rank=devices, physical_peak_scope=scopes.pop(),
                physical_peak_bytes_by_rank=[sample['peak'] for sample in memory],
                physical_baseline_bytes_by_rank=[sample['baseline'] for sample in memory])


def _with_local_path_peak(receipt, sample, world):
    """One local NVML poll group, ordered like its native path workers."""
    if not isinstance(receipt, dict) or sample.get('error'):
        return receipt
    if any(len(sample.get(key, ())) != world for key in
           ('pci_bus_ids_by_rank', 'peak_bytes_by_rank', 'baseline_bytes_by_rank')):
        return receipt
    peak = _physical_peak_fields([_rank_peak(sample, index) for index in range(world)])
    return dict(receipt, production_gpu_memory=peak) if peak else receipt


def _execution_graph_plan(native, env, graph_path, directory, inventory, shards, batch=None, *,
                          raise_refusal=False, collective_query=None):
    inventory_path = directory / 'execution-inventory.json'
    inventory_path.write_text(json.dumps(inventory), encoding='utf-8')
    command = [str(native), 'graph-plan', str(graph_path), str(inventory_path), str(shards), 'auto']
    if batch is not None:
        command.append(str(batch))
    try:
        matched = _match_resident_reserve(env, inventory)
        if collective_query is None:
            query = native_query(command, env=matched, capture_output=True, text=True, resident=False)
        else:
            query = collective_query(command, matched)
    except RuntimeError as error:
        if not str(error).startswith('NATIVE_STARTUP_QUERY_TIMEOUT: standalone query child terminated'):
            raise
        if raise_refusal:
            from .process_control import ProfileBudgetExpired

            raise ProfileBudgetExpired('EXECUTION_GRAPH_PLAN_QUERY_TIMEOUT') from error
        return None
    if raise_refusal:
        from .process_control import check_graph_admission

        check_graph_admission(query)
    result = json.loads(query.stdout) if query.returncode == 0 else None
    if result is not None and env.get('MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'):
        from .affine_packed import check_admission

        check_admission(result, env['MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'],reduced=env.get('MGBFS_SEGMENT_REDUCE_GENERATORS')=='1',sparse_rows=env.get("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS")=="1")
    return result


class _PlanCost:
    """Use completed graph-plan calls to price one more dependent query.

    The first request supplies its own reference. There is no native
    traversal rate until an actual launch returns. Reserve enough time
    for the mandatory rechecks in the observed slowest query scenario.
    The caller's deadline remains the only hard time limit.
    """

    def __init__(self, deadline):
        self.deadline = deadline
        self.slowest = 0.0

    def fits(self, calls):
        return self.deadline - time.monotonic() > calls * self.slowest

    def query(self, *args, dependents=0):
        if not self.fits(1 + dependents):
            return None
        start = time.monotonic()
        result = _execution_graph_plan(*args)
        self.slowest = max(self.slowest, time.monotonic() - start)
        return result


def _hash_work_geometries(graph, admission, inventory, sizing):
    """Propose work boundaries. Every new shape still needs its own admission.

    The producer visits one slot per labelled child. The thread limit is
    only an upper bound on a simultaneous wave. The old queue capacity
    describes *this* plan, even when a new admission changes that capacity.
    Destinations can concentrate all sources on one owner. Size an
    alternative at the L2 crossing of its raw state rows. Shards may be
    skewed and other arrays compete for cache. This predicts no speed.
    """
    ranks = admission.get('rank_plans') or ()
    degree = graph.generator_count
    shards = sizing['target_shards']
    if (not degree or not inventory or len(ranks) != len(inventory)
            or any(p.get('shards') != shards or p.get('history_algorithm', 'HASH') != 'HASH'
                   or type(p.get('batch')) is not int or p['batch'] <= 0 for p in ranks)):
        return ()
    batch = min(row['batch'] for row in ranks)
    limits = [batch]
    if all(type(p.get('queue_capacity')) is int and p['queue_capacity'] >= degree for p in ranks):
        limits.append(min(p['queue_capacity'] for p in ranks) // degree)
    if all(type(d.get(k)) is int and d[k] > 0 for d in inventory for k in ('sm_count', 'threads_per_sm')):
        limits.append(max(1, min(d['sm_count'] * d['threads_per_sm'] for d in inventory) // degree))
    cache_rows = None
    if (all(type(d.get('l2_bytes')) is int and d['l2_bytes'] > 0 for d in inventory)
            and all(type(p.get(k)) is int and p[k] > 0 for p in ranks for k in ('elements', 'state_bytes'))):
        cache_rows = min(d['l2_bytes'] // (p['elements'] * p['state_bytes']) for d, p in zip(inventory, ranks))
        if cache_rows:
            limits.append(max(1, cache_rows // degree))
    ceiling = 1 << (sizing['minimum_shard_segment_budget'].bit_length() - 1)
    shapes = {}
    for rows in sorted({min(limit, batch) for limit in limits}, reverse=True):
        if rows != batch:
            shapes[shards, rows] = None
        if cache_rows:
            live = len(ranks) * rows * degree
            if sizing.get('global_peak_bank_bound') is not None:
                live = min(live, sizing['global_peak_bank_bound'])
            required = max(1, (live + cache_rows - 1) // cache_rows)
            count = min(ceiling, 1 << (required - 1).bit_length())
            if count > shards:
                shapes[count, rows] = None
    return tuple(shapes)


def execution_geometry_arms(graph, native, baseline, env, inventory, deadline, *, scratch=None):
    """Expand a segmented hash recipe around its hardware-admitted geometry."""
    from dataclasses import replace

    from .hardware_profiles import small_matrix_workload, small_permutation_workload
    from .process_control import ProfileBudgetExpired, profile_budget
    from .shard_policy import LOCAL_SHARD_TARGET, choose_segmented_shards

    started = time.monotonic()
    options = baseline.memory.launch_options
    if (not inventory or deadline <= started or baseline.memory.backend != 'segmented24'
            or env.get('MGBFS_EXPERIMENTAL_SEGMENTED24') != '1'
            or any(key in options for key in ('shards', '_batch'))
            or small_permutation_workload(graph, inventory) or small_matrix_workload(graph, inventory)):
        return {}

    price = _PlanCost(deadline)
    default_rows = str(LOCAL_SHARD_TARGET)
    target = int(env.get('MGBFS_SEGMENT_SHARD_TARGET_ROWS', default_rows))
    segment_rows = int(env.get('MGBFS_SEGMENT_ROWS', env.get('MGBFS_SEGMENT_MAX_ROWS', default_rows)))
    rank_limit = env.get('MGBFS_SEGMENT_MAX_RANK_STATES')
    with tempfile.TemporaryDirectory(prefix='mgbfs-execution-geometry-', dir=scratch) as temporary:
        directory = Path(temporary)
        definition = directory / 'graph.json'
        definition.write_text(graph.to_json(), encoding='utf-8')
        try:
            with profile_budget(deadline):
                admission = price.query(native, env, definition, directory, inventory, 1)
                if admission is None:
                    return {}
                sizing = choose_segmented_shards(
                    graph, admission, target_rows=min(target, segment_rows),
                    rank_limit=None if rank_limit is None else int(rank_limit), env=env,
                )
                shards = sizing['target_shards']
                if shards != 1:
                    admission = price.query(native, env, definition, directory, inventory, shards, dependents=1)
                    if admission is None:
                        return {}
        except (ProfileBudgetExpired, subprocess.TimeoutExpired):
            return {}

    geometries = _hash_work_geometries(graph, admission, inventory, sizing)
    # Keep the reference and its preflight together. Count only observed
    # admission costs, never a fraction of the caller's time.
    return {
        f'hash_geometry_{count}_{rows}': replace(baseline, memory=replace(
            baseline.memory, launch_options=dict(options, shards=count, _batch=rows),
        ))
        for calls, (count, rows) in enumerate(geometries, start=2) if price.fits(calls)
    }


def _execution_geometry_matches(report, geometry, world):
    shards, batch = geometry
    plans = report.get('rank_plans') or ()
    return len(plans) == world and all(
        isinstance(plan, dict)
        and all(type(plan.get(key)) is int and plan[key] > 0
                and (value is None or plan[key] == value)
                for key, value in (('shards', shards), ('batch', batch)))
        for plan in plans
    )


def compact_hash_group_geometry(graph, native, environments, inventory, deadline, *, scratch=None):
    """Choose one cold, jointly admitted launch geometry for matched compact pilots."""
    from .memory_admission import COMPACT_CAROUSEL_ARM, compact_hash_pilot_group
    from .process_control import ProfileBudgetExpired, profile_budget
    from .shard_policy import choose_segmented_shards

    group = compact_hash_pilot_group(environments)
    if len(group) < 2 or not inventory:
        return None
    control = group[0]
    baseline = environments[control]
    started = time.monotonic()
    price = _PlanCost(deadline)
    if len(inventory) < 2 or deadline <= started:
        return None
    with tempfile.TemporaryDirectory(prefix='execution-compact-', dir=scratch) as temporary:
        directory = Path(temporary)
        definition = directory / 'graph.json'
        definition.write_text(graph.to_json(), encoding='utf-8')

        def plan(key, shards, batch=None):
            result = price.query(native, environments[key], definition, directory, inventory, shards, batch)
            slots = 3 if key == COMPACT_CAROUSEL_ARM else 1
            if result is None or len(result['rank_plans']) != len(inventory):
                return None
            if not all(row.get('compact_transport') is True and row.get('history_algorithm') == 'HASH'
                       and not row.get('compact_route_lookahead')
                       and row.get('compact_packet_slots', 1) == row.get('compact_receive_slots', 1) == slots
                       for row in result['rank_plans']):
                return None
            return result

        try:
            with profile_budget(deadline):
                seed = plan(control, 1)
                if seed is None or not price.fits(1):
                    return None
                shards = choose_segmented_shards(
                    graph, seed, bitmap=False, env=baseline,
                    target_rows=int(baseline['MGBFS_SEGMENT_MAX_ROWS']),
                )['target_shards']
                admitted = {}
                for key in group:
                    result = seed if key == control and shards == 1 else plan(key, shards)
                    if result is not None:
                        admitted[key] = result
                if control not in admitted or len(admitted) < 2:
                    return None
                batch = min(rank['batch'] for item in admitted.values() for rank in item['rank_plans'])
                common = (shards, batch)
                plans = {}
                for key, result in admitted.items():
                    if not _execution_geometry_matches(result, common, len(inventory)):
                        result = plan(key, *common)
                    if result is not None and _execution_geometry_matches(result, common, len(inventory)):
                        plans[key] = result
        except (ProfileBudgetExpired, subprocess.TimeoutExpired):
            return None
    if control not in plans or len(plans) < 2:
        return None
    weights = [min(row['capacity'] for row in ranks) for ranks in zip(*(p['rank_plans'] for p in plans.values()))]
    geometry = {'arms': list(plans), 'shards': shards, 'batch': batch, 'owner_weights': weights}
    if not any('MGBFS_SEGMENT_ROWS' in environments[key] for key in plans):
        # Native extent sizing runs after workspace allocation. Apply a shared
        # conservative ceiling, leaving native free to shrink under pressure.
        configured = min(int(environments[key]['MGBFS_SEGMENT_MAX_ROWS']) for key in plans)
        geometry['segment_rows'] = min(configured, (min(weights) + shards - 1) // shards)
    return geometry


def preflight_execution_candidates(graph, native, candidates, inventory, deadline, *, scratch=None,
                                   geometry_by_arm=None, resident_prefix_rows=None, resident_next_rows=None,
                                   reference_storage=None):
    """Check native launch plans before spending a pilot slot."""
    from .capacity_recovery import resident_prefix_refusal
    from .execution_selection import native_execution_admission
    from .memory_admission import (
        DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM,
        weighted_reduces_weak_rank_planes, weighted_rotation_admitted,
    )
    from .process_control import NativeGraphAdmissionError, ProfileBudgetExpired, profile_budget

    admitted, excluded = {}, {}
    with tempfile.TemporaryDirectory(prefix="execution-admit-", dir=scratch) as temporary:
        directory = Path(temporary)
        definition = directory / "graph.json"
        definition.write_text(graph.to_json(), encoding="utf-8")
        for name, prepare in candidates.items():
            shards, batch = (geometry_by_arm or {}).get(name, (None, None))
            requested = (1 if shards is None else shards,)
            if batch is not None:
                requested += (batch,)
            try:
                with profile_budget(deadline):
                    prepared = prepare()
                    plan = _execution_graph_plan(
                        native, prepared, definition, directory, inventory, *requested, raise_refusal=True,
                    )
                    if plan is None:
                        admitted[name] = None
                        excluded[name] = {"status": "ADMISSION_UNVERIFIED", "reason": "MISSING_GRAPH_PLAN"}
                    elif ((shards is not None or batch is not None)
                          and not _execution_geometry_matches(plan, (shards, batch), len(inventory))):
                        admitted[name] = None
                        excluded[name] = {"status": "ADMISSION_UNVERIFIED", "reason": "REQUESTED_GEOMETRY_MISMATCH"}
                    elif resident_prefix_rows and (refusal := resident_prefix_refusal(
                            plan, inventory, prepared, resident_prefix_rows, resident_next_rows)):
                        admitted[name] = False
                        excluded[name] = refusal
                    elif (name == DENSE_WEIGHTED_INTERVAL_ARM and "ranked_dense" in candidates
                            and not weighted_reduces_weak_rank_planes(plan, inventory)):
                        admitted[name] = None
                        excluded[name] = {"status": "ADMISSION_UNVERIFIED",
                                          "reason": "NO_WEIGHTED_OWNER_PLANE_SAVINGS_ON_WEAKEST_RANKS"}
                    elif name == DENSE_WEIGHTED_ROTATION_ARM and not weighted_rotation_admitted(
                            plan, len(inventory), graph):
                        admitted[name] = None
                        excluded[name] = {"status": "ADMISSION_UNVERIFIED", "reason": "ROTATION_OWNER_PLAN_UNVERIFIED"}
                    else:
                        admitted[name] = True
                        if reference_storage is not None and name == "current":
                            from .capacity_recovery import resident_hash_ceiling

                            bound = resident_hash_ceiling(graph, plan, inventory, prepared)
                            if bound is not None:
                                reference_storage.update(bound)
            except NativeGraphAdmissionError as error:
                admitted[name], excluded[name] = native_execution_admission(
                    error, requested_batch=batch is not None,
                )
            except (ProfileBudgetExpired, subprocess.TimeoutExpired) as error:
                admitted[name] = None
                excluded[name] = {"status": "ADMISSION_UNVERIFIED", "reason": str(error)}
    return admitted, excluded


def _execution_pilot_bound(prefix):
    from .execution_selection import _certified_cold_depth
    from .transport_evidence import _PILOT_DEPTH

    # Only the coordinator computes this reference. The same proof is
    # consumed by every arm. Exhaustive CPU traversals already have their
    # own direct-result policy and do not need an external extension.
    if (prefix.get("stop") != "EXHAUSTED" or prefix.get("checked_edges") != 0
            or not prefix.get("layer_sizes")):
        return None, None, None
    sizes = tuple(prefix["layer_sizes"])
    depth = _certified_cold_depth(sizes, _PILOT_DEPTH)
    # The receipt counts the destination frontier. The launch price only
    # counts its parents, including the final empty expansion if requested.
    return depth, sum(sizes[:depth+1]), sizes


def _remote_control_budget(control_seconds, remaining):
    """Price the cheapest two-arm comparison on observed peer writes.

    A participating rank sends ready and reaped in order for every
    fresh probe. Peers overlap, so use the slowest peer's faster write
    observation supplied by agree_catalog. Ignore reads, cold setup and
    native work here. This is an optimistic scenario, not a network SLA.
    """
    from math import isfinite

    if not (type(control_seconds) in (float, int) and isfinite(control_seconds) and control_seconds > 0
            and type(remaining) in (float, int) and isfinite(remaining) and remaining > 0):
        return None
    per_launch = control_seconds + control_seconds
    comparison = per_launch + per_launch
    return dict(observed_write_seconds=control_seconds, remaining_seconds=remaining,
                launch_writes_seconds=per_launch, comparison_writes_seconds=comparison,
                pair_fits=comparison < remaining)


def _execution_nodes(inventory, rank_nodes=None):
    """Prefer a complete boot identity partition to container names."""
    nodes = tuple(rank_nodes or ())
    if len(nodes) == len(inventory) and all(type(node) is int and node >= 0 for node in nodes):
        return nodes
    return tuple(row.get("hostname") or None for row in inventory)


def _external_launch_schedule(inventory, candidates, dense_domains, dense_recipes, excluded,
                              *, control_seconds=0.0, admission_candidate=None, remaining=None, rank_nodes=None):
    """Amortize cold multi-node startup over one reference and a certified Push.

    Domain size and the compiled operator only affect order. All candidates
    retain the same launch, receipt validation and measured comparison rules.
    """
    from .execution_selection import (_balanced_coordinate_probe, _comparison_controls,
                                      admission_only_execution_eligible)

    hosts = set(_execution_nodes(inventory, rank_nodes)) - {None}
    if len(hosts) < 2 or len(candidates) < 2:
        return None
    reference = next((key for key in candidates if admission_only_execution_eligible(key)), None)
    if reference is None:
        return None
    controls = _comparison_controls(candidates, excluded=excluded)
    eligible = [key for key in candidates if key != reference and key not in controls
                and type(dense_domains.get(key)) is int and dense_domains[key] > 0]
    challenger = _balanced_coordinate_probe(
        eligible, dense_domains, dense_recipes, route_geometry="requested", include_independent=True,
        design_candidates=candidates)
    # Remote control latency alone cannot price the traversal. A ranked
    # challenger can finish much earlier than its segmented reference.
    budget = _remote_control_budget(control_seconds, remaining)
    if (challenger is None and reference == admission_candidate and budget and not budget['pair_fits']):
        # Two fresh communicators can consume the entire selection budget
        # before either produces a report. Verify the requested reference
        # once, without treating a single expansion as a throughput sample.
        return {"evidence_key": "external_launch_schedule", "candidates": [reference],
                "node_count": len(hosts), "reason": "REMOTE_COMPARISON_OUTSIDE_BUDGET",
                "control_budget": budget,
                "remote_control_seconds": control_seconds, "admission_depth": 1}
    if challenger is None or len(candidates) == 2:
        return None
    return {"evidence_key": "external_launch_schedule", "candidates": [reference, challenger],
            "node_count": len(hosts), "reason": "COLD_MULTINODE_REFERENCE_AND_CERTIFIED_PUSH"}


def _merge_external_counts(graph, plan, reports, *, archive_staging=None, quota_prefix=False):
    """Merge the bounded terminal snapshots, leaving full archives with their owners."""
    from .external_pilots import quota_archive_receipt
    from .launch import _rank_launch_config
    from .preset_policy import _FULL_REASONS
    from .traversal_receipt import merge_rank_traversal

    parts, snapshots, receipts = [], [], []
    digest = graph.digest()
    archive = archive_staging is not None
    for receipt in reports:
        part = receipt.get('_execution_counts')
        valid = (archive and quota_archive_receipt(receipt) if quota_prefix else
                 receipt.get('status') == 'COMPLETE' and receipt.get('reason') in _FULL_REASONS)
        if (not part or receipt.get('graph_digest') != digest or not valid
                or (receipt.get('state_archive') is not None) != archive
                or (receipt.get('_execution_archive') is not None) != archive
                or receipt.get('terminal_states_sha256') is not None
                or hashlib.sha256(part['states_json'].encode()).hexdigest() != receipt.get('states_sha256')):
            raise RuntimeError('EXTERNAL_COMPLETED_PILOT_COUNTS_INVALID')
        snapshot = json.loads(part['states_json'])
        if (snapshot.get('schema') != 2 or snapshot.get('state_encoding') != 'signed_int64_vectors'
                or not all(isinstance(snapshot.get(k), list) for k in ('current', 'previous_small'))):
            raise RuntimeError('EXTERNAL_COMPLETED_PILOT_STATES_INVALID')
        parts.append(part)
        snapshots.append(snapshot)
        receipts.append({k: v for k, v in receipt.items() if not k.startswith('_execution_')})

    bitmap = receipts[0]['backend'] == 'EXPERIMENTAL_PERMUTATION_BITMAP'
    config = _rank_launch_config(plan, digest, bitmap=bitmap, save_all_states=archive)
    report, states = merge_rank_traversal(receipts, snapshots, config, error_prefix='EXTERNAL',
                                          segmented=True, bitmap=bitmap, require_admitted_cuts=True)
    sizes = report['layer_sizes']
    previous = sizes[-2] if len(sizes) > 1 and sizes[-2] < 1000 else 0
    rows = states['current'] + states['previous_small']
    if (len(states['current']) != min(sizes[-1], 1000) or len(states['previous_small']) != previous
            or any(not isinstance(row, list) or len(row) != graph.state_elements
                   or any(type(x) is not int or not -(1 << 63) <= x < 1 << 63 for x in row) for row in rows)
            or len({tuple(row) for row in rows}) != len(rows)):
        raise RuntimeError('EXTERNAL_COMPLETED_PILOT_TERMINAL_MISMATCH')
    report.update(host_memory=[part['host_memory'] for part in parts],
                  rank_worker_pids=[part['pid'] for part in parts],
                  rank_hostnames=[part['hostname'] for part in parts],
                  scope='network external-rank exact path; completed counts pilot')
    if archive:
        from .traversal_receipt import write_state_archive

        # Each rank has already checked its local file. Rank zero moves
        # together with its locator, while workers commit at absolute paths.
        locators = [dict(receipt['_execution_archive'], hostname=part['hostname'])
                    for receipt, part in zip(reports, parts, strict=True)]
        write_state_archive(archive_staging, report, locators)
        report['scope'] = 'network external-rank exact path; completed archive pilot'
        if quota_prefix:
            from .execution_selection import _archive_quota_prefix

            if (_archive_quota_prefix(report) is None
                    or len(sizes) == 1 and states['current'] != [list(graph.start)]
                    or len(sizes) == 2 and states['previous_small'] != [list(graph.start)]):
                raise RuntimeError('EXTERNAL_ARCHIVE_PILOT_QUOTA_PREFIX')
            report['scope'] = 'network external-rank exact path; quota-limited archive prefix'
    peak = _physical_peak_fields([receipt.get('_execution_memory') for receipt in reports])
    if peak:
        report['production_gpu_memory'] = peak
    return {'report': report, 'states_json': json.dumps(states)}


def _measured_counts_trial(selection, key, index, preset='balanced'):
    """A full native timing must identify the actual winning external launch."""
    from .execution_selection import _seconds
    from .preset_policy import _FULL_REASONS

    compared = selection.get('compared_seconds', {})
    status = selection.get('status')
    capacity_hold = preset == 'maxmemory' and status == 'NO_ADMISSIBLE_MEMORY_GAIN'
    if ((status != 'MEASURED' and not capacity_hold) or selection.get('scope') != 'FULL_BFS'
            or selection.get('timing_basis') != 'native_seconds' or selection.get('reused')
            or not key or type(index) is not int or index < 0
            or selection.get('selected') != key or preset not in ('balanced', 'maxmemory')
            or (preset == 'balanced' and selection.get('balanced_reference') != key)
            or type(selection.get('selected_external_trial')) is not int or selection['selected_external_trial'] != index
            or not isinstance(compared, dict) or len(compared) < 2 or not _seconds(compared.get(key))
            or any(not selection.get(k) for k in ('selected_rank_geometry', 'selected_admitted_batches',
                                                   'selected_admitted_queue_capacities'))):
        return None
    rows = [r for r in selection.get('attempts', ()) if r.get('external_trial') == index
            and not r.get('reused_full_pilot')]
    if len(rows) != 1:
        return None
    row = rows[0]
    if (row.get('candidate') != key or row.get('scope') != 'FULL_BFS'
            or row.get('comparison_excluded') or row.get('reason') not in _FULL_REASONS
            or row.get('native_seconds') != compared[key]
            or row.get('layer_sizes') != selection.get('matched_layer_sizes')
            or any(row.get(k) != selection['selected_' + k] for k in (
                'rank_geometry', 'admitted_batches', 'admitted_queue_capacities'))):
        return None
    if preset == 'maxmemory':
        from .execution_selection import confirmed_capacity_cohort

        if not confirmed_capacity_cohort(selection, row):
            return None
    return row


def _verified_counts_trial(selection, key, index):
    """Identify a retained full launch after a reference deadline or capacity stop."""
    from .execution_selection import _seconds, completed_external_coordinates

    if (selection.get('status') != 'VERIFIED_FULL_PILOT' or selection.get('scope') != 'FULL_BFS'
            or selection.get('reused') or key != selection.get('selected')
            or type(index) is not int or index != selection.get('selected_external_trial')
            or not completed_external_coordinates(selection)):
        return None
    rows = [row for row in selection['attempts'] if row.get('external_trial') == index
            and not row.get('reused_full_pilot')]
    if (len(rows) != 1 or rows[0].get('candidate') != key
            or rows[0].get('layer_sizes') != selection.get('matched_layer_sizes')
            or not _seconds(rows[0].get('native_seconds'))):
        return None
    return rows[0]


def _recovered_counts_trial(selection, held, *, archive=False):
    from .execution_selection import _EXTERNAL_RECOVERY, _EXTERNAL_ARCHIVE_RECOVERY, _recovery_matches

    reason = _EXTERNAL_ARCHIVE_RECOVERY if archive else _EXTERNAL_RECOVERY

    index = held.get('trial')
    key = held.get('candidate')
    report = held.get('report') or {}
    rows = selection.get('attempts') or ()
    if (selection.get('final_round_skipped') != reason
            or selection.get('status') != 'SMALL_NATIVE_COMPLETE' or selection.get('reused')
            or selection.get('completed_pilot_preset') != 'maxmemory'
            or selection.get('speed_status') != 'UNVERIFIED'
            or type(index) is not int or index <= 0 or index != selection.get('selected_external_trial')
            or key != selection.get('selected') or held.get('backend') != 'EXPERIMENTAL_SEGMENTED24'
            or report.get('backend') != held['backend'] or report.get('status') != 'COMPLETE'
            or not _recovery_matches(rows, key, report.get('layer_sizes', []), external=True)):
        return None
    row = rows[-1]
    if (row.get('external_trial') != index or row.get('candidate') != key
            or row.get('layer_sizes') != report.get('layer_sizes') or row.get('reason') != report.get('reason')
            or any(not row.get(k) or row[k] != selection.get('selected_' + k) for k in (
                'rank_geometry', 'admitted_batches', 'admitted_queue_capacities'))):
        return None
    return row


def _direct_counts_trial(selection, held):
    """A completed Push can own the answer without winning a timing comparison."""
    from .execution_selection import _EXTERNAL_DIRECT_RESULTS, _direct_counts_arm, _seconds
    from .preset_policy import _FULL_REASONS

    trials = selection.get('attempts') or ()
    trial = trials[0] if len(trials) == 1 else None
    report = held.get('report') or {}
    if selection.get('status') == 'VERIFIED_FULL_PILOT':
        trial = _verified_counts_trial(selection, held.get('candidate'), held.get('trial'))
        if (trial and held.get('backend') == report.get('backend') == 'EXPERIMENTAL_PERMUTATION_BITMAP'
                and report.get('status') == 'COMPLETE' and report.get('reason') == trial['reason']
                and report.get('layer_sizes') == trial['layer_sizes']):
            return trial
        return None
    if (not trial or selection.get('status') != 'SMALL_NATIVE_COMPLETE'
            or selection.get('final_round_skipped') not in _EXTERNAL_DIRECT_RESULTS
            or selection.get('first_direct_probe') != trial.get('candidate')
            or not _direct_counts_arm(trial.get('candidate'))
            or selection.get('scope') != 'FULL_BFS' or selection.get('reused')
            or selection.get('completed_pilot_preset') != 'balanced'
            or selection.get('speed_status') != 'UNVERIFIED'
            or selection.get('requested_result_contract') != 'LAYER_COUNTS'
            or selection.get('pilot_result_contract') != 'LAYER_COUNTS'
            or held.get('backend') != 'EXPERIMENTAL_PERMUTATION_BITMAP' or report.get('backend') != held['backend']
            or not (held.get('candidate') == selection.get('selected') == trial.get('candidate'))
            or any(type(i) is not int or i != 0 for i in (
                held.get('trial'), selection.get('selected_external_trial'), trial.get('external_trial')))
            or trial.get('scope') != 'FULL_BFS' or trial.get('reason') not in _FULL_REASONS
            or trial.get('comparison_excluded') or trial.get('reused_full_pilot')
            or report.get('status') != 'COMPLETE' or report.get('reason') != trial.get('reason')
            or not (report.get('layer_sizes') == trial.get('layer_sizes') == selection.get('matched_layer_sizes'))
            or not _seconds(trial.get('native_seconds'))
            or any(not trial.get(k) or trial[k] != selection.get('selected_' + k) for k in (
                'rank_geometry', 'admitted_batches', 'admitted_queue_capacities'))):
        return None
    return trial


def publish_external_counts(graph, output, selection, completed_counts, *, rank, preset='maxmemory'):
    """Publish the completed reference or measured winner without another traversal."""
    from copy import deepcopy
    from .execution_selection import _seconds, confirms_execution
    from .production_selection import NativeSelectionError

    report = completed_counts['report']
    # Older private handoffs only retained a maxmemory counts result.
    legacy = 'maxmemory' if selection.get('final_round_skipped') == 'CAPACITY_COUNTS_LAUNCH_DOMINATED' else None
    measured = selection.get('status') in ('MEASURED', 'NO_ADMISSIBLE_MEMORY_GAIN')
    direct = not measured and selection.get('selected') != 'balanced_default'
    if measured:
        trial = _measured_counts_trial(selection, completed_counts.get('candidate'), completed_counts.get('trial'), preset)
        if (trial is None or report.get('status') != 'COMPLETE'
                or report.get('reason') != trial['reason'] or report.get('layer_sizes') != trial['layer_sizes']
                or report.get('backend') != completed_counts.get('backend')):
            raise NativeSelectionError(selection, 'COMPLETED_PILOT_CONTRACT_MISMATCH')
    elif direct and preset == 'maxmemory':
        trial = _recovered_counts_trial(selection, completed_counts)
        if trial is None:
            raise NativeSelectionError(selection, 'COMPLETED_PILOT_CONTRACT_MISMATCH')
    elif direct:
        trial = _direct_counts_trial(selection, completed_counts)
        if preset != 'balanced' or trial is None:
            raise NativeSelectionError(selection, 'COMPLETED_PILOT_CONTRACT_MISMATCH')
    else:
        if (selection.get('status') != 'SMALL_NATIVE_COMPLETE' or selection.get('selected') != 'balanced_default'
                or selection.get('selected_external_trial') != 0 or not selection.get('attempts')
                or 'trial' in completed_counts):
            raise NativeSelectionError(selection, 'COMPLETED_PILOT_CONTRACT_MISMATCH')
        trial = selection['attempts'][0]
    if (selection.get('reused') or selection.get('pilot_result_contract') != 'LAYER_COUNTS'
            or selection.get('requested_result_contract') != 'LAYER_COUNTS'
            or preset not in ('maxmemory', 'balanced') or selection.get('completed_pilot_preset', legacy) != preset
            or not selection.get('selected_rank_geometry')
            or report.get('graph_digest') != graph.digest() or report.get('state_archive') is not None
            or not confirms_execution(deepcopy(selection), report)
            or trial.get('native_seconds') != _seconds(report.get('bfs_seconds'))):
        raise NativeSelectionError(selection, 'COMPLETED_PILOT_CONTRACT_MISMATCH')
    # Cluster.serve discards its local counts directory after each command.
    # Only the coordinator publishes files and consumes the merged snapshots.
    if rank == 0:
        raw = completed_counts['states_json'].encode()
        if report.get('states_sha256') != hashlib.sha256(raw).hexdigest():
            raise NativeSelectionError(selection, 'COMPLETED_PILOT_COUNTS_INVALID')
        output = Path(output).absolute()
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if measured or direct:
            import shutil

            # Only rank zero writes these two small JSON files. The final
            # public receipt also includes the completed selection evidence.
            required = len(raw) + len(json.dumps(dict(report, execution_selection=selection), indent=2).encode())
            if shutil.disk_usage(output.parent).free < required:
                label = 'measured' if measured else 'direct'
                raise RuntimeError(f'HOST_DISK_ADMISSION_FAILED: {label} external counts')
        with tempfile.TemporaryDirectory(dir=output.parent, prefix='.bfs-first-') as temporary:
            held = Path(temporary) / 'result'
            held.mkdir()
            (held / 'states.json').write_bytes(raw)
            (held / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            held.rename(output)
    source = 'COMPLETED_EXTERNAL_MEASURED_PILOT' if measured else 'COMPLETED_EXTERNAL_PILOT'
    selection.update(production_result_source=source, speed_status='UNVERIFIED',
                     production_performance_status='UNVERIFIED')
    return report


class _TrialCounts:
    """One current receipt, plus prior answers in admitted coordinator scratch."""

    def __init__(self, directory, graph, world):
        self.directory = directory
        self.graph = graph
        self.world = world
        self.current = None
        self.previous = {}
        from .host_memory import COMPACT_CONTROL_BYTES
        self.remaining = COMPACT_CONTROL_BYTES

    def keep(self, key, index, reports):
        old = self.current
        self.current = (key, index, reports)
        if old is None:
            return
        # A single answer needs no serialization. When another trial
        # completes, its speed alone cannot invalidate the previous one.
        from .host_memory import _compact_output_reserve, cold_history_inventory

        name, trial, rows = old
        # Use only the control allowance already included in host admission.
        # Measure the actual serialized size, never the number of states.
        encoded = bytearray()
        encoder = json.JSONEncoder(separators=(",", ":"))
        for part in encoder.iterencode(rows):
            if len(part) > self.remaining - len(encoded):
                del encoded
                break
            encoded.extend(part.encode("ascii"))
        else:
            self.remaining -= len(encoded)
            self.previous[name, trial] = encoded
            return
        space = cold_history_inventory(self.directory)
        if not space:
            return
        available = space["disk_bytes"] - _compact_output_reserve(self.graph, self.world)
        if available <= 0:
            return
        path = self.directory / f"completed-{trial}.json"
        digest = hashlib.sha256()
        try:
            with path.open("xb") as stream:
                for part in json.JSONEncoder(separators=(",", ":")).iterencode(rows):
                    chunk = part.encode()
                    available -= len(chunk)
                    if available < 0:
                        raise OSError("insufficient scratch for displaced counts")
                    stream.write(chunk)
                    digest.update(chunk)
        except FileExistsError:
            return
        except OSError:
            path.unlink(missing_ok=True)
            return
        self.previous[name, trial] = path, digest.digest()

    def get(self, key, index):
        if self.current is not None and self.current[:2] == (key, index):
            return self.current[2]
        entry = self.previous.get((key, index))
        if entry is None:
            return None
        if isinstance(entry, bytearray):
            return json.loads(entry)
        path, digest = entry
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if hashlib.sha256(data).digest() != digest:
            return None
        return json.loads(data)


def profile_external_execution(graph, native, environments, preset, fallback, inventory, cluster, deadline,
                               *, dense_domains, dense_recipes=None, candidates=None, excluded=None,
                               admitted_fallback=False, local_probe=None, archive_directory=None,
                               geometry_by_arm=None, soft_deadline_capable=False, owner_pin_capable=False,
                               remote_control_seconds=0.0, rank_nodes=None, counts_output=None, archive_output=None, orbit_bounds=None):
    """Select one real external-rank launch recipe on an exact matched prefix."""
    from .execution_selection import (DORMANT_MIXED_PULL_STATUS, _compare_execution, _direct_counts_arm,
                                      _retain_fixed_capacity, check_hash_dedup_receipt, choose_execution,
                                      execution_trial_bound, startup_prefix)
    from .external_pilots import (
        ExternalTrialUnavailable, ResidentTrials, launch_trial, quota_archive_receipt, run_execution_trials,
    )
    from .gpu_memory import sample_local_peak
    from .launch import (_check_weighted_bitmap_owner_receipt, _pin_segmented_owner_weights, _rank_launch_config,
                         _with_packet_job_token)
    from .memory_admission import (DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM,
                                   HASH_DEDUP_ARMS,
                                   bitmap_owner_interval_kind, compact_hash_pilot_group,
                                   weighted_interval_action, weighted_rotation_admitted)
    from .owner_layout import certified_relative_owner_plan, check_multiset_interval_receipts, check_relative_owner_receipts
    from .process_control import profile_budget
    from .shard_policy import choose_segmented_shards

    rank, world = cluster.placement.rank, cluster.placement.world
    store, device = cluster.store, cluster._local_device()
    cold = _cold_profile_inventory(inventory)
    if cold is None:
        return {'selected': fallback, 'evidence': {'status': 'COLD_INVENTORY_UNAVAILABLE', 'selected': fallback}}
    candidates = tuple(environments) if candidates is None else tuple(candidates)
    geometry_by_arm = geometry_by_arm or {}
    save_all_states = archive_directory is not None
    retained_output = archive_output if save_all_states else counts_output
    retain_counts = (preset in ('balanced', 'maxmemory') and retained_output is not None
                     and world > 1 and 'balanced_default' in environments
                     and 'MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH' not in environments['balanced_default'])
    retain_winner = (retain_counts and not save_all_states
                     and local_probe is None and not admitted_fallback)
    resident = None
    # Rank placement, worker startup settings and the segmented communicator
    # generation are checked independently by Cluster and by the native rank.
    # Detached jobs remain necessary for different process families and I/O.
    if (preset == 'balanced' and not save_all_states and local_probe is None
            and soft_deadline_capable and len(candidates) > 1
            and callable(getattr(cluster, 'launch_rank', None))
            and all(environments.get(key, {}).get('MGBFS_EXPERIMENTAL_SEGMENTED24') == '1'
                    for key in candidates)):
        resident = ResidentTrials(cluster, native, inventory, cold)
    if save_all_states:
        archive_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='execution-pilot-', dir=cluster.scratch) as temporary:
        directory = Path(temporary)
        definition = directory / 'graph.json'
        definition.write_text(graph.to_json(), encoding='utf-8')
        digest = graph.digest()
        trial_plans = []
        compact_geometry = None
        coordinator_states = None
        held_archive = None
        archive_recovery = False
        counts_label = None

        def admit_cold(variant, cutoff):
            key, depth, soft_deadline = variant
            env = environments[key]
            bitmap = env.get('MGBFS_EXPERIMENTAL_BITMAP') == '1'
            shards, batch = geometry_by_arm.get(key, (None, None))
            pin = compact_geometry if compact_geometry is not None and key in compact_geometry['arms'] else None
            segment_rows = None if pin is None else pin.get('segment_rows')
            if segment_rows is not None:
                env = dict(env, MGBFS_SEGMENT_MAX_ROWS=str(segment_rows))
            if pin is not None:
                shards, batch = pin['shards'], pin['batch']
            def query(count):
                available = resident.live if resident is not None else cold
                options = {}
                if resident is not None and resident.planner is not None:
                    options['collective_query'] = resident.graph_plan
                return _execution_graph_plan(native, env, definition, directory, available, count, batch,
                                             raise_refusal=True, **options)

            with profile_budget(time.monotonic() + max(0.0, cutoff - time.perf_counter())):
                if shards is None:
                    single = query(1)
                    if single is None:
                        return None
                    shards = choose_segmented_shards(
                        graph, single, bitmap=bitmap, env=env,
                        target_rows=int(env['MGBFS_SEGMENT_MAX_ROWS']),
                    )['target_shards']
                    plan = single if shards == 1 else query(shards)
                else:
                    plan = query(shards)
                if plan is not None and not _execution_geometry_matches(plan, (shards, batch), world):
                    return None
            if plan is None:
                return None
            if key == DENSE_WEIGHTED_ROTATION_ARM and not weighted_rotation_admitted(plan, world, graph):
                return None
            if pin is not None:
                plan = _pin_segmented_owner_weights(plan, pin['owner_weights'])
            if segment_rows is not None:
                plan = dict(plan, segment_rows=segment_rows)
            config = _with_packet_job_token(
                _rank_launch_config(plan, digest, bitmap=bitmap, depth=depth, save_all_states=save_all_states), env,
            )
            request = {'recipe': key, 'native_config': config, 'soft_deadline': soft_deadline}
            from .execution_selection import PACKED_AFFINE_ARMS, _RECOVERY_HASH_ARMS
            if ((archive_recovery and (key in _RECOVERY_HASH_ARMS or key in PACKED_AFFINE_ARMS) and not bitmap
                 and 'MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH' not in env)
                    or (retain_counts and not trial_plans and key == 'balanced_default')
                    or (retain_winner and 'MGBFS_PROFILE_TERMINAL_EVIDENCE_DEPTH' not in env)):
                request['retain_counts'] = True
            return plan, request

        def launch(label, request, cutoff):
            nonlocal held_archive, counts_label
            from contextlib import nullcontext

            # Never charge two archives against the same rank's disk quota.
            # A new launch retires the previous private generation first.
            if held_archive is not None:
                held_archive.cleanup()
                held_archive = None
            env = environments[request['recipe']]
            segment_rows = request['native_config'].get('segment_rows')
            if segment_rows is not None:
                env = dict(env, MGBFS_SEGMENT_MAX_ROWS=str(segment_rows))
            # Reading states.json and the receipt completes before the rank
            # ACK. Counts-only output need not occupy disk across candidates.
            if save_all_states:
                storage = tempfile.TemporaryDirectory(dir=archive_directory, prefix='archive-arm-')
            elif retain_winner:
                storage = tempfile.TemporaryDirectory(dir=directory, prefix='counts-arm-')
            else:
                storage = nullcontext(directory)
            trial_options = {'resident_launch': cluster.launch_rank} if resident is not None else {}
            if request.get('retain_counts'):
                from .host_memory import admit

                trial_options['counts_host_memory'] = admit(graph, world, True, retained_output)
                if rank == 0 and retain_winner:
                    counts_label = label
            with sample_local_peak((device,), env) as sample:
                with storage as arm_directory:
                    report = launch_trial(store, label, request['native_config'], cutoff, temporary=Path(arm_directory),
                                          native=native, definition=definition, env=env, rank=rank, world=world,
                                          device=device, native_seconds=0, soft_deadline=request['soft_deadline'],
                                          preserve_admission_refusal=True, **trial_options)
                    if (save_all_states and request.get('retain_counts') and report is not None
                            and report.get('_execution_counts')
                            and (report.get('status') == 'COMPLETE' or quota_archive_receipt(report))):
                        from .traversal_receipt import _RANK_MANIFEST

                        source = Path(arm_directory) / label.rsplit('/', 1)[-1] / f'rank-{rank}'
                        if report['_execution_archive']['path'] != str(source.resolve() / _RANK_MANIFEST):
                            raise RuntimeError('EXTERNAL_PILOT_ARCHIVE_LOCATION')
                        held_archive = tempfile.TemporaryDirectory(dir=archive_directory, prefix='.bfs-first-')
                        staging = Path(held_archive.name).resolve() / 'result'
                        staging.mkdir()
                        source.rename(staging / source.name)
                        dest = staging if rank == 0 else archive_output.parent.resolve() / archive_output.name
                        report['_execution_archive']['path'] = str(dest / source.name / _RANK_MANIFEST)
            if report is not None:
                _record_trial_memory(report, sample)
                if resident is not None:
                    resident.snapshot(report, env, device, cutoff)
            return report

        def choose(end, probe):
            nonlocal compact_geometry, coordinator_states
            first_counts = completed_counts = None
            answers = _TrialCounts(directory, graph, world)
            schedule = None
            prefix = startup_prefix(graph, time.monotonic() + max(0.0, end - time.perf_counter()))
            depth, states, certified_layers = _execution_pilot_bound(prefix)
            if preset == 'balanced' and local_probe is None and certified_layers is None:
                verify = (not save_all_states and fallback == 'balanced_default'
                          and environments.get(fallback, {}).get('MGBFS_EXPERIMENTAL_SEGMENTED24') == '1')
                schedule = _external_launch_schedule(
                    inventory, candidates, dense_domains or {}, dense_recipes or {}, excluded,
                    control_seconds=remote_control_seconds, rank_nodes=rank_nodes, admission_candidate=fallback if verify else None,
                    remaining=end - time.perf_counter(),
                )
            admission_depth = (schedule or {}).get("admission_depth")
            group = compact_hash_pilot_group(tuple(key for key in candidates if key not in geometry_by_arm))
            if preset == 'balanced' and owner_pin_capable and len(group) > 1 and admission_depth is None:
                compact_geometry = compact_hash_group_geometry(
                    graph, native, {key: environments[key] for key in group}, cold,
                    time.monotonic() + max(0.0, end - time.perf_counter()), scratch=directory,
                )
            soft_deadline = (soft_deadline_capable and preset == 'balanced' and not save_all_states
                             and certified_layers is None)

            def collect(key, target, depth, arm_end, *, live_budget=None):
                nonlocal first_counts, counts_label, archive_recovery
                if key not in environments and local_probe is not None:
                    if live_budget is not None:
                        return local_probe(key, target, depth, arm_end, live_budget=live_budget)
                    return local_probe(key, target, depth, arm_end)
                cutoff = time.perf_counter() + max(0.0, arm_end - time.monotonic())
                cooperative = (soft_deadline and depth is not None
                               and environments[key].get('MGBFS_EXPERIMENTAL_SEGMENTED24') == '1')
                counts_label = None
                trial = probe((key, depth, cooperative), cutoff)
                if trial is None:
                    raise ExternalTrialUnavailable('MISSING_RANK_REPORT')
                if counts_label is not None:
                    # Every rank's immutable ACK has been collected. Do not
                    # retain the snapshots in the store for the whole portfolio.
                    store.release_prefix(f'{counts_label}/reaped/')
                plan, reports = trial
                result = _execution_prefix(plan, reports)
                if certified_layers:
                    sizes = result["layer_sizes"]
                    if (tuple(sizes) != certified_layers[:len(sizes)]
                            or result["status"] == "COMPLETE" and len(sizes) != len(certified_layers)):
                        raise RuntimeError("EXTERNAL_EXECUTION_CERTIFIED_LAYER_MISMATCH")
                if save_all_states:
                    _attach_pilot_archive(directory, digest, result, reports)
                if result.get('physical_peak_bytes_by_rank'):
                    from .gpu_memory import physical_work_identity

                    result['physical_work_identity'] = physical_work_identity(
                        digest, result, save_all_states=save_all_states,
                    )
                if key in HASH_DEDUP_ARMS:
                    check_hash_dedup_receipt(result, environments[key]['MGBFS_SEGMENT_STRATEGY'])
                if key in (DENSE_WEIGHTED_INTERVAL_ARM, DENSE_WEIGHTED_ROTATION_ARM):
                    _check_weighted_bitmap_owner_receipt(
                        result, plan['weighted_dense_owner_ends'],
                        action=weighted_interval_action(environments[key]),
                        admitted_rotation=plan.get('bitmap_rotation_rank'),
                    )
                if environments[key].get('MGBFS_SEGMENT_BITMAP_OWNER_ORDER') == '1':
                    receipt = certified_relative_owner_plan(graph, world)
                    if receipt is None:
                        raise RuntimeError('EXTERNAL_OWNER_LAYOUT_PLAN_IDENTITY')
                    check_relative_owner_receipts(
                        result.get('segment_memory_by_rank'), receipt['plan'],
                        direct_adjacent=environments[key].get('MGBFS_DENSE_ADJACENT_RANK') == '1',
                    )
                suffix = environments[key].get('MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX')
                if suffix is not None and bitmap_owner_interval_kind(graph) == 'multiset':
                    check_multiset_interval_receipts(graph, result.get('segment_memory_by_rank'), int(suffix))
                result['external_trial'] = len(trial_plans)
                first_counts = None
                if save_all_states and retain_counts and preset == 'maxmemory' and not trial_plans:
                    from .capacity_recovery import capacity_stop
                    archive_recovery = (key == 'balanced_default' and result['status'] == 'INCOMPLETE'
                                        and capacity_stop(result) is not None)
                if archive_recovery and result['status'] == 'COMPLETE' and all(
                        row.get('_execution_counts') for row in reports):
                    # Only the current staging directory survives until the next launch.
                    first_counts = (plan, reports)
                if (retain_counts and not trial_plans and key == 'balanced_default'
                        and (result['status'] == 'COMPLETE'
                             or save_all_states and all(quota_archive_receipt(row) for row in reports))):
                    first_counts = (plan, reports)
                seconds = result.get('bfs_seconds')
                if (retain_winner and result['status'] == 'COMPLETE' and seconds is not None
                        and all(r.get('_execution_counts') for r in reports)):
                    answers.keep(key, result['external_trial'], reports)
                # All ranks proved the same backend in _pilot_evidence. A
                # bitmap launch also carries legacy HASH sizing in rank_plans.
                trial_plans.append((plan, result.get('backend')))
                return result

            def capture_counts(graph, key, target, report):
                nonlocal completed_counts
                if report.get('external_trial') != 0:
                    index = report.get('external_trial')
                    if save_all_states:
                        if (not archive_recovery or index != len(trial_plans) - 1
                                or first_counts is None or held_archive is None):
                            return False
                        staging = Path(held_archive.name).resolve() / 'result'
                        completed_counts = _merge_external_counts(graph, *first_counts, archive_staging=staging)
                        return True
                    payload = answers.get(key, index)
                    if (not payload or save_all_states or preset != 'maxmemory'
                            or trial_plans[index][1] != 'EXPERIMENTAL_SEGMENTED24'):
                        return False
                    completed_counts = _merge_external_counts(graph, trial_plans[index][0], payload)
                    return True
                if _direct_counts_arm(key):
                    # Reuse the single bounded counts buffer. If any rank did
                    # not retain the first traversal, continue the portfolio.
                    reports = answers.get(key, 0)
                    if (not retain_winner or len(trial_plans) != 1 or not reports
                            or trial_plans[0][1] != 'EXPERIMENTAL_PERMUTATION_BITMAP'):
                        return False
                    completed_counts = _merge_external_counts(graph, trial_plans[0][0], reports)
                    return True
                if key != 'balanced_default' or first_counts is None:
                    return False
                if not save_all_states and not all(row.get('_execution_counts') for row in first_counts[1]):
                    # The timing remains comparable, but no answer can be published.
                    return False
                if save_all_states and held_archive is None:
                    raise RuntimeError('EXTERNAL_PILOT_ARCHIVE_MISSING')
                staging = Path(held_archive.name).resolve() / 'result' if save_all_states else None
                completed_counts = _merge_external_counts(
                    graph, *first_counts, archive_staging=staging,
                    quota_prefix=save_all_states and report['status'] == 'INCOMPLETE',
                )
                return True

            def retained_counts(selection):
                # Only the coordinator owns the snapshots. A fast timing
                # alone cannot eliminate a production launch. Bind this
                # decision to the same trial used by publication below.
                key, index = selection.get("selected"), selection.get("selected_external_trial")
                if (_measured_counts_trial(selection, key, index, preset) is None
                        or not 0 <= index < len(trial_plans)):
                    return False
                reports = answers.get(key, index)
                if not reports or len(reports) != world:
                    return False
                plan, backend = trial_plans[index]
                return bool(plan and backend and all(
                    r.get('backend') == backend and r.get('_execution_counts') for r in reports))

            if local_probe is not None:
                # Same-host orbit trials run inside the coordinator's library.
                # The remaining arms start an external rank group. No startup
                # price from one path is evidence about the other.
                collect.launch_paths = {
                    key: "rank_workers" if key in environments else "library" for key in candidates}
                # One fixed allocation per external call, including rank order.
                collect.cost_groups = {key: (path, tuple(range(world)))
                                       for key, path in collect.launch_paths.items()}

            # The cohort path returns unused budget to the rest of the catalog
            # instead of splitting a cold startup into short screening rounds.
            collect.rank_nodes = tuple(rank_nodes or ())
            compare = _compare_execution if schedule else choose_execution
            options = (dict(pull_cohort=schedule) if schedule else
                       dict(pilot_layer_sizes=certified_layers if depth is not None else None,
                            adaptive_layout_screen=retain_winner and preset == 'balanced'))
            if orbit_bounds:
                options["inherited_bounds" if schedule else "orbit_bounds"] = orbit_bounds
            if retain_counts:
                options['capture_archive' if save_all_states else 'capture_counts'] = capture_counts
                if retain_winner and preset == 'balanced':
                    # The multi-node cohort calls _compare_execution directly.
                    # Its measured winner must own this exact set of rank outputs.
                    options['retained_screen' if schedule else 'retained_counts'] = retained_counts
                # An archive trial can start before the communicator is
                # warm. Use the same per-rank cold snapshot as admission.
                if save_all_states and not schedule and len(cold) == world:
                    options['capacity_inventory'] = cold
                if local_probe is not None and not schedule and not save_all_states:
                    options['capacity_inventory'] = inventory
                    options['local_orbits'] = tuple(k for k in candidates if k not in environments)
                    if getattr(local_probe, 'retain_live', False):
                        # Same-host orbit trials are owned by rank zero. Keep
                        # the directory on the output volume for atomic rename.
                        collect.live_domains = {k: local_probe.live_domains[k] for k in options['local_orbits']
                                                if k in local_probe.live_domains}
                        options.update(fixed_orbits=tuple(collect.live_domains), pilot_directory=counts_output.parent)
            selected, evidence = compare(
                graph, candidates, preset, time.monotonic() + max(0.0, end - time.perf_counter()), collect,
                first_probe=next(iter(getattr(local_probe, "live_domains", ())), None)
                if preset == 'balanced' else None,
                dense_domains=dense_domains, dense_recipes=dense_recipes, fallback=fallback,
                pilot_depth=admission_depth or depth, excluded=excluded, admitted_fallback=admitted_fallback,
                save_all_states=save_all_states, reference_prefix=prefix, **options,
            )
            # Scheduled cold-node cohorts call _compare_execution directly.
            # Apply the same capacity decision as choose_execution before
            # looking up the winning native trial and its admission geometry.
            if schedule and admission_depth is None and not save_all_states:
                selected, evidence = _retain_fixed_capacity(selected, evidence, dense_domains or {})
            if admission_depth is not None:
                evidence.update(pilot_bound='EXTERNAL_ADMISSION_DEPTH', pilot_target_depth=admission_depth)
            elif depth is not None:
                evidence.update(pilot_bound='CERTIFIED_PREFIX_COST_ENVELOPE', pilot_target_states=states,
                                pilot_target_expanded=sum(certified_layers[:depth]), pilot_target_depth=depth)
            geometry = None
            completion_fallback = evidence['status'] == 'COMPLETION_FALLBACK_UNVERIFIED'
            capacity_fallback = evidence['status'] == 'CAPACITY_FALLBACK_UNVERIFIED'
            selected_trial = evidence.get('selected_external_trial')
            selected_plan, backend = trial_plans[selected_trial] if selected_trial is not None else (None, None)
            if (completion_fallback and backend == 'EXPERIMENTAL_PERMUTATION_BITMAP'
                    and preset == 'balanced' and not save_all_states):
                from .execution_selection import completed_external_coordinates

                if completed_external_coordinates(evidence):
                    # The reference exhausted its time or capacity.
                    # Pin this actual full traversal. Never infer relative speed.
                    evidence.update(status='VERIFIED_FULL_PILOT', scope='FULL_BFS',
                                    matched_layer_sizes=list(evidence['completed_candidate_layer_sizes']))
                    completion_fallback = False
            if selected_plan is not None and (capacity_fallback or evidence.get("scope") == "EXTERNAL_ADMISSION_PREFIX"
                                              or evidence['status'] in {
                'MEASURED', 'SMALL_NATIVE_COMPLETE', 'ARCHIVE_QUOTA_PREFIX', 'NO_ADMISSIBLE_MEMORY_GAIN',
                'VERIFIED_FULL_PILOT', 'COMPLETION_FALLBACK_UNVERIFIED', 'FIXED_DOMAIN_CAPACITY',
                DORMANT_MIXED_PULL_STATUS,
            }):
                from .segmented_profile import batch_profile_geometry

                bitmap = backend == 'EXPERIMENTAL_PERMUTATION_BITMAP'
                if bitmap != (environments[selected].get('MGBFS_EXPERIMENTAL_BITMAP') == '1'):
                    raise RuntimeError('EXTERNAL_PROFILE_BACKEND_MISMATCH')
                if bitmap:
                    # Same partition as _rank_launch_config. Never apply the
                    # planner's hash cuts to ownership by exact rank.
                    selected_plan = dict(selected_plan, owner_cuts=None)
                weights = selected_plan.get('segmented_owner_weights')
                pin_shape = evidence.get('selected_compact_hash_pin_shape') or {}
                unverified_pin = (capacity_fallback and weights is not None
                                  and pin_shape.get('owner_weights_pinned') is not True)
                admission = None if completion_fallback or unverified_pin else batch_profile_geometry(selected_plan)
                shards = selected_plan['plan']['shards']
                batch = selected_plan['plan']['batch']
                # A batch override makes every rank use the same value. Replay
                # heterogeneous auto sizing with the per-rank receipt instead.
                if not _execution_geometry_matches(selected_plan, (shards, batch), world):
                    batch = None
                geometry = {'shards': shards, 'batch': batch, 'admission': admission, 'bitmap': bitmap}
                if 'segment_rows' in selected_plan:
                    geometry['segment_rows'] = selected_plan['segment_rows']
                if unverified_pin:
                    # These were the requested cuts, but the pilot used its live owner map.
                    evidence['capacity_recovery_replay_status'] = 'PILOT_OWNER_PIN_UNVERIFIED'
                elif weights is not None:
                    geometry['owner_weights'] = weights
                elif (backend == 'EXPERIMENTAL_SEGMENTED24' and not save_all_states
                      and _live_hash_owner_plan(selected_plan)):
                    # Preserve the selected kernel/packet recipe after fresh
                    # capacity admission; its measured owner map stays evidence.
                    geometry['live_hash_owner_map'] = True
            choice = {'selected': selected, 'geometry': geometry, 'evidence': evidence}
            quota_prefix = evidence.get('status') == 'ARCHIVE_QUOTA_PREFIX'
            if quota_prefix and (not save_all_states or evidence.get('pilot_result_contract') != 'STATE_ARCHIVE'):
                raise RuntimeError('EXTERNAL_ARCHIVE_PILOT_QUOTA_PREFIX')
            if (quota_prefix or evidence.get('status') == 'SMALL_NATIVE_COMPLETE'
                    and evidence.get('pilot_result_contract') == ('STATE_ARCHIVE' if save_all_states else 'LAYER_COUNTS')):
                from .execution_selection import _EXTERNAL_RECOVERY, _EXTERNAL_ARCHIVE_RECOVERY
                recovery = evidence.get('final_round_skipped') == (
                    _EXTERNAL_ARCHIVE_RECOVERY if save_all_states else _EXTERNAL_RECOVERY)
                if (selected_trial != 0 and not recovery) or completed_counts is None:
                    raise RuntimeError('EXTERNAL_COMPLETED_PILOT_OUTPUT_MISSING')
                # Both public presets can execute this same native recipe.
                # Bind the early-stop rule to the request, not the recipe.
                evidence['completed_pilot_preset'] = preset
                coordinator_states = completed_counts['states_json']
                choice['completed_counts'] = {'report': completed_counts['report']}
                if selected != 'balanced_default':
                    held = choice['completed_counts']
                    held.update(candidate=selected, trial=selected_trial, backend=backend)
                    if recovery:
                        if (not (archive_recovery if save_all_states else retain_winner)
                                or not geometry or geometry['bitmap']
                                or _recovered_counts_trial(evidence, held, archive=save_all_states) is None):
                            raise RuntimeError('EXTERNAL_COMPLETED_PILOT_OUTPUT_MISSING')
                    elif (not retain_winner or not geometry or not geometry['bitmap']
                            or _direct_counts_trial(evidence, held) is None):
                        raise RuntimeError('EXTERNAL_COMPLETED_PILOT_OUTPUT_MISSING')
            elif (geometry
                  and (_measured_counts_trial(evidence, selected, selected_trial, preset) is not None
                       or geometry.get('bitmap') and _verified_counts_trial(
                           evidence, selected, selected_trial) is not None)
                  and (reports := answers.get(selected, selected_trial))):
                # Merge only this exact successful trial, using the original
                # native plan (including its prelaunch owner map).
                completed_counts = _merge_external_counts(graph, trial_plans[selected_trial][0], reports)
                evidence.update(completed_pilot_preset=preset, requested_result_contract='LAYER_COUNTS',
                                pilot_result_contract='LAYER_COUNTS')
                coordinator_states = completed_counts['states_json']
                choice['completed_counts'] = dict(report=completed_counts['report'], candidate=selected,
                                                  trial=selected_trial, backend=backend)
            return choice

        context = [(key, _segmented_environment_identity(environments[key], save_all_states=save_all_states)
                    if key in environments else None, geometry_by_arm.get(key))
                   for key in candidates]
        signature = hashlib.sha256(json.dumps([preset, save_all_states, context, resident is not None,
                                               retain_counts, retain_winner],
                                              sort_keys=True).encode()).hexdigest()
        # A peer must reserve sequence IDs for a possible extension
        # before the coordinator knows whether it can certify the curve.
        max_trials = execution_trial_bound(candidates, preset, environments, may_certify=True)
        try:
            choice = run_execution_trials(store, rank, world, deadline, admit_cold, launch, choose,
                                          prefix=f'job/{cluster.sequence}/execution-portfolio', max_trials=max_trials,
                                          rank_context=signature, **({"resident": resident} if resident is not None else {}))
            if coordinator_states is not None:
                choice = dict(choice, completed_counts=dict(choice['completed_counts'], states_json=coordinator_states))
            if save_all_states and choice.get('completed_counts') is not None:
                if held_archive is None:
                    raise RuntimeError('EXTERNAL_PILOT_ARCHIVE_MISSING')
                # Add private ownership only after the collective. No folder
                # handle or payload is serialized into the execution cache.
                choice = dict(choice, completed_counts=dict(
                    choice['completed_counts'], staging=Path(held_archive.name).resolve() / 'result',
                    owner=held_archive))
                held_archive = None
            return choice
        finally:
            if held_archive is not None:
                held_archive.cleanup()


def _live_hash_owner_plan(plan, *, archive=False):
    """Only normal, unpinned HASH traversal has a capacity-derived owner map."""
    ranks = plan.get('rank_plans') or ()
    cuts = plan.get('owner_cuts')
    return (2 <= len(ranks) <= 128 and plan.get('segmented_owner_weights') is None
            and 'weighted_dense_owner_ends' not in plan
            and (archive or not plan.get('save_all_states')) and not plan.get('path_bidirectional')
            and plan.get('path_targets') is None and plan.get('path_window') is None
            and all(isinstance(row, dict) and row.get('history_algorithm') == 'HASH'
                    and row.get('world') == len(ranks) for row in ranks)
            and isinstance(cuts, list) and len(cuts) == len(ranks) + 1
            and all(type(cut) is int for cut in cuts)
            and cuts[0] == 0 and cuts[-1] == 1 << 32
            and all(left < right for left, right in zip(cuts, cuts[1:])))


def hash_archive_recipe(report):
    """The complete original output contract, including a full packed program."""
    from copy import deepcopy

    archive = report.get('state_archive')
    ranks = report.get('rank_plans') or ()
    sizes = report.get('layer_sizes')
    if (report.get('status') != 'COMPLETE' or not isinstance(archive, dict)
            or archive.get('archive_status') != 'COMPLETE'
            or archive.get('state_encoding') != 'signed_int64_le_vectors'
            or archive.get('graph_digest') != report.get('graph_digest')
            or archive.get('layer_sizes') != sizes or not isinstance(sizes, list) or not sizes
            or any(type(size) is not int or not 0 < size < 1 << 64 for size in sizes)
            or type(archive.get('state_width')) is not int or not 0 < archive['state_width'] < 1 << 32
            or not ranks or any(not isinstance(row, dict) for row in ranks)):
        return None
    width = archive['state_width']
    packed = None
    if any(row.get('resident_state') is not None for row in ranks):
        from .affine_packed import execution_evidence, validate_certificate

        memory = report.get('segment_memory_by_rank') or ()
        packed = memory[0].get('affine_packed') if memory else None
        if (not validate_certificate(packed) or packed.get('original_elements') != width
                or execution_evidence(report, packed, archive=True) is None):
            return None
    elif any(row.get('elements') != width for row in ranks):
        return None
    return dict(result_contract='STATE_ARCHIVE', graph_digest=report['graph_digest'],
                source_elements=width, state_encoding=archive['state_encoding'],
                complete_layer_sizes=list(sizes), packed_certificate=deepcopy(packed))


def readmit_hash_archive(geometry, plan, context):
    """Bound every owner by the entire previously completed original archive.

    Hash cut lengths do not prove a distribution of reachable states. Native
    quotas are logical limits, not reservations against concurrent disk users.
    """
    from .host_memory import STATE_ARCHIVE_DISK_ENV, archive_finalization_reserve, parse_archive_disk_budget

    recipe = geometry.get('hash_archive_recipe')
    if (not isinstance(recipe, dict) or not isinstance(context, dict)
            or context.get('save_all_states') is not True or context.get('rank_budget_capable') is not True
            or plan.get('graph_digest') != recipe.get('graph_digest')):
        return None
    try:
        ranks = plan['rank_plans']
        width, sizes = recipe['source_elements'], recipe['complete_layer_sizes']
        if recipe['packed_certificate'] is not None:
            from .affine_packed import check_admission

            check_admission(plan, recipe['packed_certificate'])
        elif any(row.get('resident_state') is not None or row.get('elements') != width for row in ranks):
            return None
        # A native index line has four u64 values and a fixed 64-byte digest;
        # 256 bytes bounds its complete compact JSON representation plus LF.
        minimum = sum(sizes) * width * 8 + len(sizes) * 256 + archive_finalization_reserve(width)
        if not 0 < minimum < 1 << 64:
            return None
        raw = context['environment'].get(STATE_ARCHIVE_DISK_ENV)
        quota = minimum if raw is None else parse_archive_disk_budget(raw)
        free = context.get('disk_free_bytes')
        if (quota is None or quota < minimum or type(free) is not int
                or not ranks or free < quota * len(ranks)):
            return None
    except (KeyError, TypeError, ValueError, RuntimeError):
        return None
    return dict(result_contract='STATE_ARCHIVE', source_elements=width,
                state_encoding=recipe['state_encoding'], minimum_bytes_per_rank=minimum,
                quota_bytes_per_rank=[quota] * len(ranks), disk_free_bytes=free,
                capacity_scope='LIVE_LOGICAL_PER_RANK_BOUND_NOT_RESERVED')


def _hash_archive_replay_matches(geometry, plan):
    recipe = geometry.get('hash_archive_recipe')
    proof = plan.get('hash_archive_readmission') or geometry.get('hash_archive_readmission')
    if not isinstance(recipe, dict) or not isinstance(proof, dict):
        return False
    if 'state_archive' not in plan:
        # The graph-plan ABI certifies the exact codec/program and VRAM plan;
        # readmit_hash_archive separately bound the launch's logical quotas.
        return plan.get('hash_archive_readmission') == proof
    if hash_archive_recipe(plan) != recipe:
        return False
    memory = plan.get('segment_memory_by_rank') or ()
    quotas = proof.get('quota_bytes_per_rank')
    return (isinstance(quotas, list) and len(memory) == len(quotas)
            and all(type(row.get('state_archive_disk_budget_bytes')) is int
                    and row['state_archive_disk_budget_bytes'] == quota
                    for row, quota in zip(memory, quotas)))


def _live_hash_recipe_matches(geometry, plan):
    from .segmented_profile import batch_profile_geometry

    measured = geometry.get('admission')
    if (geometry.get('live_hash_owner_map') is not True
            or geometry.get('owner_weights') is not None or geometry.get('cache_owner_pin')
            or not _live_hash_owner_plan(plan, archive='hash_archive_recipe' in geometry)
            or not isinstance(measured, list) or len(measured) != 2):
        return False
    if 'hash_archive_recipe' in geometry and not _hash_archive_replay_matches(geometry, plan):
        return False
    cuts, ranks = measured
    # Validate the original map as well; only the cut values may differ.
    return (_live_hash_owner_plan({'owner_cuts': cuts, 'rank_plans': ranks})
            and batch_profile_geometry(plan)[1] == ranks)


def _cached_hash_pin_matches(geometry, plan):
    """A cache pin fixes routing, not the headroom-derived hash extent size."""
    from .launch import _pin_segmented_owner_weights
    from .segmented_profile import batch_profile_geometry

    weights = geometry.get("owner_weights")
    ranks = plan.get("rank_plans") or ()
    if (geometry.get("cache_owner_pin") is not True
            or geometry.get("live_hash_owner_map") is not True
            or not isinstance(weights, list) or len(weights) != len(ranks)
            or "hash_archive_recipe" in geometry or plan.get("state_archive") is not None
            or not _live_hash_owner_plan(dict(plan, segmented_owner_weights=None))
            or any(row.get("compact_transport") is not True for row in ranks)
            or any(type(w) is not int or not 0 < w < 1 << 64 for w in weights)
            or batch_profile_geometry(plan) != geometry.get("admission")
            or _pin_segmented_owner_weights(plan, weights)["owner_cuts"] != plan["owner_cuts"]):
        return False
    if "segment_memory_by_rank" not in plan and "status" not in plan:
        return plan.get("segmented_owner_weights") == weights
    memory = plan.get("segment_memory_by_rank")
    return (plan.get("status") == "COMPLETE" and plan.get("world") == len(ranks)
            and isinstance(memory, list) and len(memory) == len(weights)
            and all(isinstance(row, dict) and row.get("owner_weights_pinned") is True
                    and row.get("admitted_owner_cuts") == plan["owner_cuts"]
                    and row.get("admitted_owner_weight_rows") == weight
                    for row, weight in zip(memory, weights)))


def hash_recipe_readmission(geometry, plan):
    """An exact unpinned recipe may receive fresh auto capacity and cuts.

    This is not a replay of the original physical geometry or its speed proof.
    Batch, queue, codec, history and storage fields remain exact. Explicit
    capacity/segment limits remain part of the caller's environment identity.
    """
    from .execution_selection import _rank_geometry

    ranks = _rank_geometry(plan) if isinstance(plan, dict) else None
    return (isinstance(geometry, dict) and ranks is not None
            and all(min(row.values()) > 0 for row in ranks)
            and (_live_hash_recipe_matches(geometry, plan) or _cached_hash_pin_matches(geometry, plan)))


def hash_recipe_storage(report):
    """Semantic storage identity, excluding headroom-derived extent geometry."""
    ranks = report.get('segment_memory_by_rank')
    fields = ('segment_strategy', 'resident_codec')
    if (not isinstance(ranks, list) or not ranks
            or any(not isinstance(rank, dict) or any(not isinstance(rank.get(key), str) for key in fields)
                   for rank in ranks)):
        return None
    return [{key: rank[key] for key in fields} for rank in ranks]


def bind_hash_recipe_replay(evidence, geometry, plan):
    """Bind fresh native geometry while retaining the original pilot scope."""
    from copy import deepcopy
    from .execution_selection import _rank_geometry

    if not hash_recipe_readmission(geometry, plan):
        return False
    expected_storage = geometry.get('hash_storage_recipe')
    if (expected_storage is not None and 'segment_memory_by_rank' in plan
            and hash_recipe_storage(plan) != expected_storage):
        return False
    ranks = _rank_geometry(plan)
    live = evidence.setdefault('live_admission', {})
    # Called after admission and again after production. Never overwrite the
    # original pilot with an intermediate readmission or its launch counters.
    original_ranks = live.setdefault('pilot_rank_geometry', deepcopy(evidence.get('selected_rank_geometry')))
    original_cuts = live.setdefault('pilot_owner_cuts', deepcopy(geometry['admission'][0]))
    changed = ranks != original_ranks or plan['owner_cuts'] != original_cuts
    live.update(status='HASH_RECIPE_READMITTED', recipe_preserved=True,
                comparison_scope='ORIGINAL_PILOT_ONLY', geometry_changed=changed,
                admitted_rank_geometry=deepcopy(ranks), owner_cuts=deepcopy(plan['owner_cuts']))
    if 'hash_archive_recipe' in geometry:
        proof = plan.get('hash_archive_readmission') or geometry.get('hash_archive_readmission')
        geometry['hash_archive_readmission'] = deepcopy(proof)
        live['archive_readmission'] = deepcopy(proof)
    if expected_storage is not None:
        live['storage_recipe'] = deepcopy(expected_storage)
    evidence['selected_rank_geometry'] = ranks
    if evidence.get('selected') == evidence.get('completed_candidate'):
        evidence['completed_candidate_geometry'] = deepcopy(ranks)
    if 'selected_admitted_hash_owner_cuts' in evidence:
        evidence['selected_admitted_hash_owner_cuts'] = deepcopy(plan['owner_cuts'])
    if changed:
        status = ('UNVERIFIED_OWNER_CUTS' if plan['owner_cuts'] != original_cuts
                  else 'UNVERIFIED_AUTO_CAPACITY')
        live['performance_status'] = status
        evidence.update(speed_status='UNVERIFIED', production_performance_status=status,
                        public_balanced_slowdown_status='UNVERIFIED')
    return True


def record_external_readmission(evidence, geometry, plan):
    """Keep a usable recipe without extending old timing/PIN proof to new cuts."""
    if (not _live_hash_recipe_matches(geometry, plan)
            or plan['owner_cuts'] == geometry['admission'][0]):
        return
    evidence['live_admission'] = {
        'status': 'REPARTITIONED_UNPINNED_HASH',
        'pilot_owner_cuts': geometry['admission'][0],
        'owner_cuts': plan['owner_cuts'],
        'recipe_preserved': True,
        'performance_status': 'UNVERIFIED_OWNER_CUTS',
    }
    evidence['speed_status'] = 'UNVERIFIED'
    if 'public_balanced_slowdown_status' in evidence:
        evidence['public_balanced_slowdown_status'] = 'UNVERIFIED'


def readmit_external_execution(graph, native, env, inventory, cluster, geometry, *, archive_context=None):
    """Recheck live capacity for the measured launch geometry."""
    from .launch import _pin_segmented_owner_weights
    from .segmented_profile import batch_profile_geometry

    if 'bitmap' in geometry and geometry['bitmap'] != (env.get('MGBFS_EXPERIMENTAL_BITMAP') == '1'):
        return None
    segment_rows = geometry.get('segment_rows')
    if segment_rows is not None:
        env = dict(env, MGBFS_SEGMENT_MAX_ROWS=str(segment_rows))
    with tempfile.TemporaryDirectory(prefix='execution-admit-', dir=cluster.scratch) as temp:
        directory = Path(temp)
        definition = directory / 'graph.json'
        definition.write_text(graph.to_json(), encoding='utf-8')
        plan = _execution_graph_plan(native, env, definition, directory, inventory, geometry['shards'], geometry['batch'])
    if plan is not None and geometry.get('bitmap'):
        plan = dict(plan, owner_cuts=None)
    if plan is not None and geometry.get('owner_weights') is not None:
        plan = _pin_segmented_owner_weights(plan, geometry['owner_weights'])
    if plan is not None and archive_context is not None:
        proof = readmit_hash_archive(geometry, plan, archive_context)
        if proof is None:
            return None
        plan = dict(plan, hash_archive_readmission=proof)
    if (plan is None or not _execution_geometry_matches(
            plan, (geometry['shards'], geometry['batch']), len(inventory))
            or (geometry['admission'] is not None and batch_profile_geometry(plan) != geometry['admission']
                and not _live_hash_recipe_matches(geometry, plan))):
        return None
    if segment_rows is not None:
        plan = dict(plan, segment_rows=segment_rows)
    return plan


def cache_external_execution_geometry(geometry, plan, report, evidence, env, *, owner_pin_capable):
    """Keep the original plan for unpinned runs and replay proved live cuts on cache hits."""
    from .execution_selection import _admitted_hash_owner_cuts
    from .launch import _PACKET_ADDR, _pin_segmented_owner_weights
    from .segmented_profile import batch_profile_geometry

    storage = hash_recipe_storage(report)
    if geometry.get('live_hash_owner_map') is True and storage is not None:
        geometry = dict(geometry, hash_storage_recipe=storage)
    cuts = evidence.get("selected_admitted_hash_owner_cuts")
    world = report.get("world")
    if (not owner_pin_capable or cuts is None or evidence.get("production_hash_owner_cuts_confirmed") is not True
            or geometry.get("owner_weights") is not None or evidence.get("selected_compact_carousel_shape") is not None
            or env.get("MGBFS_SEGMENT_EXTERNAL_LINK") != "1" or not env.get(_PACKET_ADDR)
            or report.get("status") != "COMPLETE" or report.get("backend") != "EXPERIMENTAL_SEGMENTED24"
            or report.get("state_archive") is not None
            or type(world) is not int or not 2 <= world <= 128 or plan is None
            or _admitted_hash_owner_cuts(report) != cuts):
        return geometry
    plans = plan.get("rank_plans", ())
    if (plan.get("save_all_states") or plan.get("path_bidirectional")
            or plan.get("path_targets") is not None or plan.get("path_window") is not None
            or not _execution_geometry_matches(plan, (geometry["shards"], geometry["batch"]), world)
            or plan.get("plan") not in plans or plans != report.get("rank_plans")
            or any(rank.get("world") != world or rank.get("history_algorithm") != "HASH"
                   or rank.get("compact_transport") is not True
                   for rank in plans)
            or batch_profile_geometry(plan) != geometry["admission"]):
        return geometry
    weights = [rank.get("admitted_owner_weight_rows") for rank in report["segment_memory_by_rank"]]
    if any(type(weight) is not int or not 0 < weight < 1 << 64 for weight in weights):
        return geometry
    pinned = _pin_segmented_owner_weights(plan, weights)
    if pinned["owner_cuts"] != cuts:
        return geometry
    return dict(geometry, admission=batch_profile_geometry(pinned), owner_weights=weights, cache_owner_pin=True)


def execution_cache_owner_pin_status(report, evidence):
    """Distinguish a live pin from the exact repartitioning fallback."""
    actual = evidence.get("production_admitted_hash_owner_cuts")
    ranks = report.get("segment_memory_by_rank") or ()
    pins = [rank.get("owner_weights_pinned") for rank in ranks if isinstance(rank, dict)]
    if (actual is None or not pins or len(pins) != len(ranks)
            or any(type(pin) is not bool or pin is not pins[0] for pin in pins)):
        return "UNVERIFIED_NATIVE_PIN_RECEIPT"
    matched = actual == evidence["selected_admitted_hash_owner_cuts"]
    if pins[0]:
        return "PIN_ACCEPTED" if matched else "UNVERIFIED_NATIVE_PIN_RECEIPT"
    return "LIVE_FALLBACK_MATCHED_CUTS" if matched else "LIVE_FALLBACK_CHANGED_CUTS"


def _checked_owner_environment(graph, env, receipt, world):
    from .owner_layout import (RELATIVE_ORDER, certified_relative_owner_plan, finalize_owner_layout,
                               owner_layout_env, relative_owner_rank_routes_compatible)
    from .memory_admission import bitmap_domain, bitmap_owner_interval_kind, bitmap_owner_interval_suffix

    if not isinstance(receipt, dict) or receipt.get('chosen') is None:
        raise RuntimeError('EXTERNAL_OWNER_LAYOUT_PLAN_MISSING')
    option = receipt['chosen']
    if option == RELATIVE_ORDER:
        if (receipt != certified_relative_owner_plan(graph, world)
                or not relative_owner_rank_routes_compatible(env, allow_direct_adjacent=True)):
            raise RuntimeError('EXTERNAL_OWNER_LAYOUT_PLAN_IDENTITY')
        return owner_layout_env(env, option)
    suffix = bitmap_owner_interval_suffix(graph, option)
    expected = finalize_owner_layout(graph, option, receipt, world)
    if receipt.get('plan_sha256') != expected['plan_sha256'] or receipt.get('plan') != expected['plan']:
        raise RuntimeError('EXTERNAL_OWNER_LAYOUT_PLAN_IDENTITY')
    if (suffix is not None and bitmap_owner_interval_kind(graph) == 'multiset'
            and (env.get('_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE') != '1'
                 or expected['plan']['rank_domain'] != bitmap_domain(graph))):
        raise RuntimeError('EXTERNAL_OWNER_MULTISET_LAYOUT_PLAN_IDENTITY')
    return owner_layout_env(env, option)


def _check_owner_rank_receipt(config, report, rank, *, direct_adjacent=False):
    from .owner_layout import RELATIVE_ORDER, relative_owner_receipt_matches
    from .memory_admission import BITMAP_MULTISET_INTERVAL_ABI

    selection = config['owner_layout_selection']
    option = selection['chosen']
    if option == 'cyclic':
        layout, suffix = None, None
    elif isinstance(option, dict):
        layout, suffix = 'suffix-interval', option['suffix_length']
    else:
        layout, suffix = option, None if option == RELATIVE_ORDER else 0
    memory = report.get('segment_memory', {})
    plan = selection['plan']
    if (report.get('rank') != rank or report.get('world') != len(config['devices'])
            or report.get('device') != config['devices'][rank] or report.get('plan') != config['rank_plans'][rank]
            or report.get('graph_digest') != config['graph_digest']
            or report.get('backend') != 'EXPERIMENTAL_PERMUTATION_BITMAP'
            or memory.get('resident_codec') != 'dense-ranked-v1' or memory.get('bitmap_owner_page') != 0
            or memory.get('bitmap_owner_layout') != layout or memory.get('bitmap_owner_suffix') != suffix
            or option == RELATIVE_ORDER and not relative_owner_receipt_matches(
                memory, rank, plan, direct_adjacent=direct_adjacent,
            )
            or plan['abi'] == BITMAP_MULTISET_INTERVAL_ABI
            and (memory.get('bitmap_domain') != plan['rank_domain']
                 or memory.get('bitmap_owner_rows') != plan['owner_rows_by_rank'][rank]
                 or memory.get('bitmap_logical_owner') != plan['logical_to_physical_owner'].index(rank))):
        raise RuntimeError(f'EXTERNAL_OWNER_LAYOUT_RANK_RECEIPT_MISMATCH {rank}')
    report['owner_layout_selection'] = selection


def _owner_node_boot_id():
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', '')
    except (OSError, UnicodeError):
        return None
    return boot if len(boot) == 32 and all(c in '0123456789abcdef' for c in boot) else None


def _owner_cache_rank(native, env, artifacts, node, device, deadline):
    from .native_distribution import runtime_identity
    from .process_control import ProfileBudgetExpired, profile_budget, profile_timeout
    from .profile_selection import cluster_rank_hardware

    if any(env.get(key) for key in ('LD_PRELOAD', 'LD_AUDIT', 'NCCL_CONF_FILE', 'MGBFS_CUDART_LIBRARY')):
        return None
    if any(env.get(key, '').lower() not in ('', 'none') for key in (
            'NCCL_NET_PLUGIN', 'NCCL_TUNER_PLUGIN', 'NCCL_PROFILER_PLUGIN')):
        return None
    try:
        with profile_budget(deadline):
            profile_timeout(float("inf"))
            if Path('/etc/nccl.conf').exists() or (Path(env.get('HOME') or Path.home()) / '.nccl.conf').exists():
                return None
            boot = _owner_node_boot_id()
            if boot is None:
                return None
            hardware = cluster_rank_hardware(env, node, device=device)
            if not hardware or 'topology_device' not in hardware:
                return None
            runtime = runtime_identity(native, env, profile_nccl=True)
            profile_timeout(float("inf"))
    except (OSError, ProfileBudgetExpired, ValueError):
        return None
    required = ('native_sha256', 'python_runtime_sha256', 'cuda_library_sha256', 'nccl_library_sha256')
    if (any(not isinstance(runtime.get(key), str) or len(runtime[key]) != 64 for key in required)
            or runtime['native_sha256'] != artifacts['native'] or runtime['cuda_library_sha256'] != artifacts['cuda']):
        return None
    settings = {key: value for key, value in env.items()
                if key.startswith(('CUDA_', 'MGBFS_GENERIC_', 'MGBFS_EXPERIMENTAL_'))
                or key in ('LD_LIBRARY_PATH', 'MGBFS_MEMORY_PRESET', 'MGBFS_PROFILE_PRESSURE_NAMESPACE')}
    return {'boot': boot, 'hardware': hardware, 'runtime': runtime,
            'settings': hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()}


def _external_owner_cache_path(graph, baseline, cold, topology, env):
    from .owner_layout import owner_cache_path
    from .profile_registry import hardware_key

    facts = [row['cache'] for row in topology]
    if len({row['node'] for row in topology}) != 1 or any(row is None for row in facts):
        return None
    first = facts[0]
    if any(row['boot'] != first['boot'] or row['runtime'] != first['runtime'] for row in facts):
        return None
    placement = {'rank_metadata': [row['hardware'] for row in facts]}
    hardware = hardware_key(cold, baseline['devices'], placement)
    if hardware is None:
        return None
    topology_key = {'scope': 'external-same-node-owner-v1', 'boot': first['boot'],
                    'hardware': hardware, 'rank_settings': [row['settings'] for row in facts]}
    path = owner_cache_path(graph, dict(baseline, inventory=cold), first['runtime'], topology_key, env)
    return None if path is None else path.with_name('external-' + path.name)


def _readmit_external_owner(selection, baseline, inventory, shards, capacity, batch, env, graph_plan):
    """Rank zero returns a plan or the same refusal for every rank."""
    from .owner_layout import matching_owner_geometry, owner_layout_env

    option = selection["chosen"]
    pinned = option != "cyclic" or selection["status"] in {
        "OWNER_LAYOUT_MEASURED_PREFIX_WINNER", "OWNER_LAYOUT_BASELINE_FASTER",
        "OWNER_LAYOUT_REUSED_MEASURED_PREFIX",
    }
    try:
        if not pinned:
            return graph_plan("owner-layout-live-baseline", inventory, shards, capacity, batch, env)
        response = graph_plan("owner-layout-live-alternative", inventory, shards, capacity,
                              baseline["plan"]["batch"], owner_layout_env(env, option))
        if "error" in response:
            return response
        if not response.get("value") or not matching_owner_geometry(baseline, response["value"]):
            return {"error": "OWNER_LAYOUT_RESIDENT_GEOMETRY_CHANGED"}
        return response
    except (KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as error:
        return {"error": f"OWNER_LAYOUT_RESIDENT_READMISSION_FAILED {error}"}


def _profile_external_owner_layout(graph, store, rank, world, inventory, baseline, startup_deadline,
                                   graph_plan, launch, env, *, native, artifacts, device):
    from .external_pilots import run_owner_trials
    from .launch import _rank_launch_config, _with_packet_job_token
    from .owner_layout import (finalize_owner_layout, matching_owner_geometry, owner_layout_env,
                               owner_observation_depth, owner_replay_value, owner_response_deadline,
                               rank_layout_candidates, read_owner_profile, select_measured_owner)
    from .process_control import ProfileBudgetExpired, profile_budget, profile_timeout
    from .segmented_profile import _pilot_evidence

    startup = owner_response_deadline(startup_deadline, env)
    node = os.environ.get('SLURMD_NODENAME') or os.environ.get('GROUP_RANK') or socket.gethostname()
    facts = _owner_cache_rank(native, env, artifacts, node, device, startup)
    topology_key = 'owner-layout-topology/'
    store.put(f'{topology_key}{rank}', {'node': node, 'cache': facts})
    cold = _cold_profile_inventory(inventory) if rank == 0 else None
    cache = None

    def choose(end, probe):
        nonlocal cache
        neutral = {'schema': 1, 'status': 'OWNER_LAYOUT_PILOT_INCONCLUSIVE',
                   'baseline': 'cyclic', 'measured': False, 'external_trial_requests': []}
        if cold is None or baseline['plan'].get('compact_transport') is not True or time.perf_counter() >= end:
            return finalize_owner_layout(graph, 'cyclic', neutral, world)
        try:
            topology = store.try_get(topology_key, ranks=world, deadline=end)
            while topology is None:
                time.sleep(max(0.0, min(0.01, end - time.perf_counter())))
                topology = store.try_get(topology_key, ranks=world, deadline=end)
        except TimeoutError:
            return finalize_owner_layout(graph, 'cyclic', neutral, world)
        deadline = time.monotonic() + max(0.0, end - time.perf_counter())
        try:
            with profile_budget(deadline):
                cache = _external_owner_cache_path(graph, baseline, cold, topology, env)
                saved = read_owner_profile(cache, graph=graph, world=world,
                                           multiset_interval=env.get('_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE') == '1')
        except ProfileBudgetExpired:
            saved = None
        if saved is not None:
            layout, receipt = saved
            batches, sizes = receipt.get('pilot_admitted_batches'), receipt.get('pilot_layer_sizes')
            if (isinstance(batches, list) and len(batches) == world
                    and all(type(batch) is int and 1 <= batch <= baseline['plan']['batch'] for batch in batches)
                    and isinstance(sizes, list) and len(sizes) >= 3 and sizes[0] == 1
                    and receipt.get('pilot_last_depth') == len(sizes) - 1
                    and all(type(size) is int and size > 0 for size in sizes)):
                return finalize_owner_layout(graph, layout, dict(receipt, external_trial_requests=[]), world)
        option, evidence = rank_layout_candidates(
            graph, inventory, [row['node'] for row in topology], deadline=deadline,
            cyclic_position_orbits=env.get('_MGBFS_BITMAP_POSITION_ORBITS_CAPABLE') == '1',
            multiset_interval=env.get('_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE') == '1')
        receipt = dict(neutral, **evidence)
        if option is None:
            return finalize_owner_layout(graph, 'cyclic', receipt, world)

        requested_batch = baseline['plan']['batch']
        depth = receipt['pilot_target_depth'] = owner_observation_depth(graph, receipt)
        arms = []
        try:
            with profile_budget(deadline):
                from .owner_layout import _admit_owner_alternative

                def query(index, layout):
                    profile_timeout(float("inf"))
                    trial_env = owner_layout_env(env, layout)
                    response = graph_plan(f'owner-cold-{index}', cold, requested_batch, trial_env)
                    plan = response.get('value')
                    return plan if plan is not None and plan['plan']['batch'] == requested_batch else None

                admission_start = time.perf_counter()
                control = query(0, 'cyclic')
                if control is not None and matching_owner_geometry(baseline, control):
                    option, candidate = _admit_owner_alternative(
                        option, receipt, baseline, lambda i, layout: query(i + 1, layout), deadline)
                    if candidate is not None:
                        evidence['proposed'] = option
                        for layout, plan in (('cyclic', control), (option, candidate)):
                            trial_env = owner_layout_env(env, layout)
                            config = _rank_launch_config(plan, graph.digest(), bitmap=True, depth=depth)
                            config['owner_layout_selection'] = finalize_owner_layout(graph, layout, evidence, world)
                            arms.append((plan, _with_packet_job_token(config, trial_env)))
        except ProfileBudgetExpired:
            pass
        if len(arms) != 2 or any(not matching_owner_geometry(baseline, arm[0]) for arm in arms):
            receipt['status'] = 'OWNER_LAYOUT_COLD_GEOMETRY_UNAVAILABLE'
            return finalize_owner_layout(graph, 'cyclic', receipt, world)

        initial_setup = time.perf_counter() - admission_start
        reports = [[], []]
        batches = []
        receipt['pilot_attempts'] = []
        for index, (layout, arm) in enumerate(zip(('cyclic', option), arms)):
            if index:
                price = owner_replay_value(reports[0], receipt, end - time.perf_counter())
                if price:
                    receipt['owner_replay_value'] = price
                    if not price['probe']:
                        receipt['status'] = 'OWNER_LAYOUT_REPLAY_DEFERRED'
                        return finalize_owner_layout(graph, 'cyclic', receipt, world)
            receipt['external_trial_requests'].append(layout)
            began = time.perf_counter()
            result = probe(arm)
            receipt['pilot_attempts'].append(dict(layout=layout, wall_seconds=time.perf_counter() - began))
            if result is None:
                break
            admission, rows = result
            _, _, effective_batch, _, _ = _pilot_evidence(admission, rows, requested_batch)
            if (rows[0]['status'], rows[0]['reason']) not in (
                    ('COMPLETE', 'FRONTIER_EXHAUSTED'), ('INCOMPLETE', 'PROFILE_LAYER_LIMIT'),
                    ('INCOMPLETE', 'DEADLINE')):
                break
            reports[index] = rows
            batches.append(effective_batch)
        if len(batches) == 2 and batches[0] != batches[1]:
            receipt.update(status='OWNER_LAYOUT_PILOT_GEOMETRY_MISMATCH',
                           external_pilot_batches=[list(rows) for rows in batches])
            return finalize_owner_layout(graph, 'cyclic', receipt, world)
        baseline_reports, candidate_reports = reports
        selected, receipt = select_measured_owner(baseline_reports, candidate_reports, option, receipt)
        if receipt['measured']:
            from .owner_layout import _continue_owner_trials

            def run_extra(layout, net):
                began = time.perf_counter()
                try:
                    with profile_budget(deadline):
                        plan = query(len(receipt['external_trial_requests']), layout)
                        if plan is None or not matching_owner_geometry(baseline, plan):
                            return None
                        trial_env = owner_layout_env(env, layout)
                        config = _rank_launch_config(plan, graph.digest(), bitmap=True, depth=depth)
                        config['owner_layout_selection'] = finalize_owner_layout(
                            graph, layout, dict(evidence, proposed=layout), world)
                        arm = (plan, _with_packet_job_token(config, trial_env))
                except ProfileBudgetExpired:
                    return None
                started = time.perf_counter()
                setup = started - began
                if setup >= net or started >= end:
                    return None
                receipt['external_trial_requests'].append(layout)
                result = probe(arm)
                wall = time.perf_counter() - started
                if result is None:
                    return None
                admission, extra = result
                _, _, batch, _, _ = _pilot_evidence(admission, extra, requested_batch)
                if batch != batches[0] or any(row['reason'] != 'PROFILE_LAYER_LIMIT' for row in extra):
                    return None
                return extra, dict(layout=layout, wall_seconds=wall), setup

            selected, receipt = _continue_owner_trials(
                receipt, selected, reports, lambda: end - time.perf_counter(), initial_setup, run_extra)
            receipt['pilot_admitted_batches'] = list(batches[0])
            receipt['pilot_layer_sizes'] = baseline_reports[0]['layer_sizes'][:receipt['pilot_last_depth'] + 1]
        return finalize_owner_layout(graph, selected, receipt, world)

    selection = run_owner_trials(store, rank, world, startup, launch, choose)
    return selection, cache


def _merge_local_sorted_plans(parts,digest,requested):
 if not parts or len(parts)>128:raise RuntimeError('EXTERNAL_LOCAL_PLAN_WORLD')
 plans=[v['plan'] for v in parts];first=plans[0]
 fields=('world','shards','elements','state_bytes','history_layers','history_algorithm','owner_lanes','batch','queue_capacity','generator_bytes','parent_transport','sort_candidates','generator_backend')
 for item in parts:
  if item['graph_digest']!=digest or item['plan']['world']!=len(parts) or item['plan']['history_algorithm']!='SORTED_RUNS':raise RuntimeError('EXTERNAL_LOCAL_PLAN_IDENTITY')
  if any(item['plan'].get(k,'cuda' if k=='generator_backend' else None)!=first.get(k,'cuda' if k=='generator_backend' else None) for k in fields):raise RuntimeError('EXTERNAL_LOCAL_PLAN_TRANSPORT_GEOMETRY')
  if requested is not None and item['plan']['capacity']!=requested:raise RuntimeError('REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION')
 cuts=None
 if requested is None:
  total=sum(p['capacity'] for p in plans)
  if total<=0:raise RuntimeError('EXTERNAL_LOCAL_PLAN_CAPACITY')
  cuts=[0];cumulative=0
  for p in plans:
   cumulative+=p['capacity'];cuts.append((cumulative*(1<<32)+total-1)//total)
 return {'size_profile_capability':1 if all(p.get('size_profile_capability')==1 for p in parts) else 0,'graph_digest':digest,'devices':[v['device'] for v in parts],'inventory':[{k:v[k] for k in ('device','free_bytes','total_bytes','sm_count','compute_major','compute_minor','l2_bytes') if k in v} for v in parts],'plan':min(plans,key=lambda p:p['capacity']),'rank_plans':plans,'owner_cuts':cuts}

from .work_limits import wire, remaining as remaining_work, phase_expired

def _native_artifact_hashes(native,env):
 from .native_distribution import _file_digest
 dependency=_dependency_identity(native,env)
 return {'native':_file_digest(native),'cuda':dependency['cuda_library_sha256'] if dependency else None}


def _native_rank_failure(code, rank, job, log_path):
    response = getattr(job, 'response', None)
    detail = response.get('error') if isinstance(response, dict) else None
    if not isinstance(detail, str) or not detail.strip():
        try:
            with Path(log_path).open('rb') as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 2048))
                detail = stream.read(2048).decode('utf-8', errors='replace')
        except OSError:
            detail = ''
    message = f'{code} {rank} (exit {job.returncode})'
    detail = detail.strip()[-2048:]
    return RuntimeError(f'{message}: {detail}' if detail else message)


def _retire_external_preseed_refusal(store, label, rank, world, job, cluster, code, output):
    deadline = time.perf_counter() + 15
    # Resident Job.wait() observes a reply before the failed worker has exited.
    worker = job.worker if cluster is not None else None
    process = worker.process if worker is not None else job
    try:
        process.wait(timeout=max(0, deadline - time.perf_counter()))
    except subprocess.TimeoutExpired as error:
        raise RuntimeError('EXTERNAL_PRESEED_WORKER_EXIT_UNCONFIRMED_NO_RESTART') from error
    if process.poll() is None:
        raise RuntimeError('EXTERNAL_PRESEED_WORKER_EXIT_UNCONFIRMED_NO_RESTART')
    if worker is not None:
        cluster._close_worker()

    prefix = f'{label}/preseed-refusal/'
    retired = prefix + 'retired/'
    verdict = prefix + 'verdict'
    consumed = prefix + 'consumed/'

    def collect(key):
        while True:
            values = store.try_get(key, ranks=world, deadline=deadline)
            if values is not None:
                return values
            time.sleep(min(.05, _deadline_remaining(deadline)))

    store.put(retired + str(rank), code, deadline=deadline)
    if rank == 0:
        refusals = collect(retired)
        store.put(verdict, code if refusals == [code] * world else False, deadline=deadline)
    accepted = store.get(verdict, deadline=deadline) == code
    store.put(consumed + str(rank), True, deadline=deadline)
    if rank == 0:
        # Rank zero owns the store. Keep it alive until all peers read the verdict.
        if not all(value is True for value in collect(consumed)):
            raise RuntimeError('EXTERNAL_PRESEED_REFUSAL_ACK_MISMATCH')
    if not accepted:
        raise RuntimeError('EXTERNAL_PRESEED_REFUSAL_CONSENSUS_MISMATCH')
    error = NativeGraphAdmissionError(f'EXTERNAL_NATIVE_ADMISSION_REFUSED: {code}', code)
    error.drained_rank_output = output
    return error


def _confirm_drained_path(store, label, rank, world, folder, code, capture, window):
    """Require a local refusal on every rank, after worker exit and evidence capture."""
    from .metadata_io import read_json
    from .path_capacity import drained_path_refusal

    # Native agreement broadcasts the first error, including to peers that
    # successfully allocated their arenas. A matching exit code is insufficient.
    local = read_json(folder / 'nccl-id.segmented-host' / f'memory-rank-{rank}.json') or {}
    phase = read_json(folder / 'failure-evidence' / f'rank-{rank}' / 'phase.json') or {}
    target = folder / f'rank-{rank}'
    clean = (capture.get('status') == 'CAPTURED'
             and local.get('schema') == 1 and local.get('phase') == 'memory'
             and local.get('rank') == rank and local.get('world') == world
             and (local.get('error') or '').partition(' ')[0] == code
             and phase.get('rank') == rank and phase.get('last_completed_layer') is None
             and (phase.get('native_error') or {}).get('phase') == 'segmented-host-memory'
             and not target.is_symlink() and target.is_dir() and not any(target.iterdir())
             and not any((folder / name).exists() for name in ('path.json', 'report.json', 'states.json')))
    deadline = time.perf_counter() + 15
    key = f'{label}/path-preseed-proof/'
    while True:
        votes = store.exchange_ranks(key, code if clean else False, ranks=world, deadline=deadline)
        if votes is not None:
            if votes != [code] * world:
                raise RuntimeError('EXTERNAL_PATH_PRESEED_PROOF_MISMATCH')
            return drained_path_refusal(code, world, window)
        time.sleep(min(.05, _deadline_remaining(deadline)))


class _ProductionAgreement:
    """Relay segmented startup and retirement votes without a fixed delay per barrier."""

    def __init__(self, store, label, bootstrap, rank, world):
        from .segmented_network import AgreementRelay

        self.relay = AgreementRelay(store, label, bootstrap, rank, world,
                                    combined=callable(getattr(store, "exchange_ranks", None)))
        self.bootstrap = bootstrap
        self.delivered = False
        self._progress = None
        self._delay = 0.0

    def poll(self, phase):
        self.delivered = self.relay.bootstrap(self.bootstrap, phase, self.delivered)
        # A visible phase can precede its local file. A peer vote may also
        # arrive much later. Only real progress restarts the short waits.
        progress = (phase, self.delivered, len(self.relay.pending), len(self.relay.finished))
        if self.delivered and phase == "bfs":
            self._delay = 0.05
        elif progress != self._progress:
            self._delay = 0.001
        else:
            limit = 0.02 if not self.delivered or phase.startswith("segmented-host-") else 0.05
            self._delay = min(limit, 2 * self._delay)
        self._progress = progress
        return self._delay


def run_external(graph,output,*,devices,capacity,max_seconds,native,native_env,shards,autotune,batch=None,path_targets=None,path_bidirectional=False,path_window=None,path_window_d_min=None,path_max_depth=None,inventory_snapshot=None,admitted_plan=None,profile_deadline=None,owner_auto=False,save_all_states=False,fixed_owner_selection=None,recover_preseed=False,attempt_token=None):
 from .host_memory import STATE_ARCHIVE_DISK_ENV
 from .launch import (_PACKET_ADDR,_PACKET_RING,_PACKET_RX,_PATH_COMPACT,_PACKET_ENV,
                      _PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW,_check_weighted_bitmap_owner_receipt,
                      _compact_path_env,_rank_launch_config,
                      _receipt,_with_packet_job_token)
 from .memory_admission import (
  WEIGHTED_INTERVAL_ENV, WEIGHTED_ROTATION_MULTISET_ENV,
  weighted_generation_requested, weighted_interval_action, weighted_rotation_admitted,
 )
 from .cluster import current_cluster
 cluster=current_cluster()
 segmented=native_env.get('MGBFS_SEGMENT_EXTERNAL_LINK')=='1'
 resident_admission=cluster is not None and (segmented or path_targets is not None)
 # Only a separate, token-bound restart can retire an archive attempt on
 # pre-seed refusal. The original published archive stays in its own folder.
 if recover_preseed and (not segmented or path_targets is not None or path_window is not None
                         or (save_all_states and attempt_token is None)):
  raise ValueError('EXTERNAL_PRESEED_RECOVERY_REQUIRES_SEGMENTED_COUNTS')
 if owner_auto:
  if (not resident_admission or not segmented or path_targets is not None or admitted_plan is not None
      or native_env.get('MGBFS_EXPERIMENTAL_BITMAP')!='1' or native_env.get('MGBFS_BITMAP_FRONTIER')!='dense'
      or native_env.get('MGBFS_SEGMENT_PACK4')!='1' or _PACKET_ADDR not in native_env):
   raise RuntimeError('EXTERNAL_OWNER_LAYOUT_UNSUPPORTED')
  from .owner_layout import owner_layout_env
  native_env=owner_layout_env(native_env,'cyclic')
 rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ.get('LOCAL_RANK','0'))
 if not 1<world<=128 or not 0<=rank<world:raise ValueError('EXTERNAL_RANK_RANGE')
 if fixed_owner_selection is not None:
  if not resident_admission or not segmented or path_targets is not None or owner_auto or autotune:
   raise RuntimeError('EXTERNAL_OWNER_LAYOUT_UNSUPPORTED')
  native_env=_checked_owner_environment(graph,native_env,fixed_owner_selection,world)
 device=local if devices is None else devices[0]
 if devices is not None and len(devices)!=1:raise ValueError('EXTERNAL_RANK_REQUIRES_ONE_LOCAL_DEVICE')
 if inventory_snapshot is not None and (
     not resident_admission or len(inventory_snapshot)!=world or inventory_snapshot[rank]['device']!=device):
  raise RuntimeError('EXTERNAL_INVENTORY_SNAPSHOT_MISMATCH')
 output=Path(output).absolute()
 if output.exists():raise FileExistsError(output)
 output.parent.mkdir(parents=True,exist_ok=True)
 digest=graph.digest();host=os.environ['MASTER_ADDR'];port=int(os.environ.get('MGBFS_CONTROL_PORT',str(int(os.environ['MASTER_PORT'])+1)))
 session=os.environ.get('MGBFS_RUN_ID','mgbfs-'+os.environ['MASTER_PORT']+'-'+str(world))
 if attempt_token is not None:
  if (not isinstance(attempt_token,str) or len(attempt_token)!=32
      or any(character not in '0123456789abcdef' for character in attempt_token)):
   raise ValueError('EXTERNAL_ATTEMPT_TOKEN_INVALID')
  session+=f'-attempt-{attempt_token}'
 store=ControlStore(host,port,rank,session,600 if max_seconds is None else max_seconds+180,os.environ.get('MGBFS_CONTROL_TOKEN',''))
 started=time.monotonic();profile=None
 try:
  segmented_nearest=path_targets is not None and native_env.get(_PATH_SEGMENTED_NEAREST)=='1'
  segmented_window=path_window is not None and native_env.get(_PATH_SEGMENTED_WINDOW)=='1'
  recover_path_rank=(segmented and cluster is not None and capacity is None and path_targets is not None
                     and (segmented_nearest if path_window is None else segmented_window)
                     and native_env.get('MGBFS_GENERIC_PATH_MAXMEMORY')=='1')
  path_compact=path_targets is not None and (segmented_nearest or segmented_window or native_env.get(_PATH_COMPACT)=='1')
  if path_compact:
   native_env=_compact_path_env(native,native_env,world,path_bidirectional,external=True)
  from contextlib import ExitStack
  from .host_memory import (HostDiskAdmissionError, HostMemoryAdmissionError,
                            admit as admit_host, private_tmpfs_history, release_private_tmpfs_history)
  keep_nearest=False
  # Preserving the completed nearest phase requires no retry or plan change.
  if path_targets is not None and path_window is not None and cluster is not None:
   from .path_search import _window_after_nearest
   keep_nearest=_window_after_nearest(path_window,path_window_d_min)
  host_refusal=None
  try:
   host_memory=admit_host(graph,world,True,output)
  except (HostDiskAdmissionError,HostMemoryAdmissionError) as error:
   if not keep_nearest or output.exists():raise
   host_refusal=error.code
  else:
   store.put(f'host-memory/{rank}',host_memory)
  with ExitStack() as staging:
   artifacts=_native_artifact_hashes(native,native_env)
   if admitted_plan is not None:
    binding=admitted_plan
    admitted_plan=binding['plan']
    if (inventory_snapshot is None or not segmented or path_targets is not None or capacity is not None
        or binding['artifacts']!=artifacts or admitted_plan['graph_digest']!=digest
        or admitted_plan['inventory']!=inventory_snapshot
        or admitted_plan['devices']!=[item['device'] for item in inventory_snapshot]
        or admitted_plan['plan']['world']!=world
         or ('segment_rows' in admitted_plan and native_env.get('MGBFS_SEGMENT_MAX_ROWS')!=str(admitted_plan['segment_rows']))
        or admitted_plan['plan']['shards']!=shards or admitted_plan['plan']['batch']!=batch):
     raise RuntimeError('EXTERNAL_ADMISSION_SNAPSHOT_MISMATCH')
   identity={'graph':digest,'world':world,'capacity':capacity,'seconds':max_seconds,'shards':shards,'autotune':autotune,'transport':native_env.get('MGBFS_GENERIC_TRANSPORT'),'candidate_order':native_env.get('MGBFS_GENERIC_SORT'),'history_algorithm':native_env.get('MGBFS_GENERIC_HISTORY','hash'),'owner_lanes':native_env.get('MGBFS_GENERIC_OWNER_LANES','1'),'generator_backend':native_env.get('MGBFS_GENERIC_GENERATOR','cuda'),'gemm_variant':native_env.get('MGBFS_GEMM_VARIANT','auto'),**artifacts}
   identity['batch']=batch
   # Unset and explicit CUDA produce different legal probe sets.
   identity['generator_pinned']='MGBFS_GENERIC_GENERATOR' in native_env
   identity['owner_auto']=owner_auto
   identity['recover_preseed']=recover_preseed
   if fixed_owner_selection is not None:identity['owner_layout_plan_sha256']=fixed_owner_selection['plan_sha256']
   if save_all_states:identity['save_all_states']=True
   if owner_auto:
    identity['owner_cyclic_position_orbits']=native_env.get('_MGBFS_BITMAP_POSITION_ORBITS_CAPABLE')=='1'
    identity['owner_multiset_interval']=native_env.get('_MGBFS_BITMAP_MULTISET_INTERVAL_CAPABLE')=='1'
   if path_targets is not None:
    identity['path_bidirectional']=path_bidirectional
    identity['path_window']=path_window
    if path_window_d_min is not None:identity['path_window_d_min']=path_window_d_min
    identity['path_maxmemory']=native_env.get('MGBFS_GENERIC_PATH_MAXMEMORY','0')
    if 'MGBFS_PATH_PARENT_HOST_BYTES' in native_env:
     identity['path_parent_host_bytes']=native_env['MGBFS_PATH_PARENT_HOST_BYTES']
    identity['path_fused_route']=native_env.get('MGBFS_GENERIC_PATH_FUSED_ROUTE','1')!='0'
    identity['path_exact_exchange']=native_env.get('MGBFS_GENERIC_PATH_EXACT_EXCHANGE')=='1'
    identity['path_targets_sha256']=hashlib.sha256(json.dumps(path_targets,separators=(',',':')).encode()).hexdigest()
    if path_compact:
     # Listen address can differ on rank 0 behind port forwarding.
     identity['path_compact']={key:native_env[key] for key in (_PACKET_ADDR,_PACKET_RING,_PACKET_RX)}
    if segmented_nearest:
     identity['path_segmented_nearest']={'max_depth':path_max_depth}
    if segmented_window:
     identity['path_segmented_window']=True
   if segmented:
    identity['segmented']=_segmented_environment_identity(native_env,save_all_states=save_all_states)
   # Piggyback the window control reservation on the existing identity
   # rendezvous. No inventory, graph plan or launch before all ranks agree.
   vote=dict(identity,window_host_refusal=host_refusal) if keep_nearest else identity
   store.put(f'identity/{rank}',vote)
   if rank==0:
    peers=[store.get(f'identity/{i}') for i in range(world)]
    refusals=[]
    if keep_nearest:
     if any(not isinstance(v,dict) or 'window_host_refusal' not in v for v in peers):
      raise RuntimeError('EXTERNAL_WINDOW_HOST_ADMISSION_MISMATCH')
     peers=[dict(v) for v in peers]
     refusals=[v.pop('window_host_refusal') for v in peers]
    if any(v!=identity for v in peers):raise RuntimeError('EXTERNAL_GRAPH_NATIVE_OR_PARAMETERS_MISMATCH')
    if identity['cuda'] is None:raise RuntimeError('EXTERNAL_NATIVE_LIBRARY_IDENTITY_UNAVAILABLE')
    store.put('identity-ready',refusals if any(code is not None for code in refusals) else True)
   decision=store.get('identity-ready')
   if keep_nearest and (decision is not True or host_refusal is not None):
    if (not isinstance(decision,list) or len(decision)!=world
        or not any(decision) or decision[rank]!=host_refusal
        or any(code not in (None,HostDiskAdmissionError.code,HostMemoryAdmissionError.code) for code in decision)):
     raise RuntimeError('EXTERNAL_WINDOW_HOST_ADMISSION_MISMATCH')
    from .path_search import _path_preflight_stop
    code=next(value for value in decision if value is not None)
    result=_path_preflight_stop(code,world,path_window,reason=code)
    result['native_path_admission']['host_refusals_by_rank']=decision
    store.put(f'finished/{rank}',True)
    if rank==0:
     for i in range(world):store.get(f'finished/{i}')
    return result
   directory=staging.enter_context(tempfile.TemporaryDirectory(prefix=f'mgbfs-rank-{rank}-',dir=output.parent))
   temporary=Path(directory);definition=temporary/'graph.json';definition.write_text(graph.to_json())
   def inventories(label,refresh=False):
    if inventory_snapshot is not None and not refresh:return inventory_snapshot
    if resident_admission:
     inventory_env=native_env
     if segmented_nearest or segmented_window:
      inventory_env=dict(inventory_env)
      inventory_env.pop(_PATH_SEGMENTED_NEAREST,None)
      inventory_env.pop(_PATH_SEGMENTED_WINDOW,None)
     inventory=cluster.inventory(native,inventory_env,device)
     store.put(label+f'/inventory/{rank}',inventory)
     if rank==0:return [store.get(label+f'/inventory/{i}') for i in range(world)]
     return None
    inventory_env=dict(native_env,MGBFS_GENERIC_HISTORY='hash')
    if path_compact:
     # This legacy one-GPU probe contributes hardware only. Rank 0 admits
     # the actual compact plan from the inventory of the entire world.
     for key in (_PATH_COMPACT,_PATH_SEGMENTED_NEAREST,_PATH_SEGMENTED_WINDOW,*_PACKET_ENV):inventory_env.pop(key,None)
    probe=native_query([str(native),'graph-info',str(definition),str(device),'1'],env=inventory_env,capture_output=True,text=True)
    if probe.returncode:raise RuntimeError('EXTERNAL_LOCAL_ADMISSION_FAILED '+probe.stderr[-2000:])
    v=json.loads(probe.stdout);store.put(label+f'/inventory/{rank}',v['inventory'][0])
    from .autotune import _gemm_hardware_available
    store.put(label+f'/gemm/{rank}',_gemm_hardware_available(v['inventory'],[device]) and 'generator_backend' in v['plan'])
    if rank==0:return [store.get(label+f'/inventory/{i}') for i in range(world)]
   def graph_plan(label,inventory,count,requested,batch,admission_env,*,resident=True):
    if resident_admission:admission_env=_match_resident_reserve(admission_env,inventory)
    path=temporary/(label.replace('/','-')+'-inventory.json');path.write_text(json.dumps(inventory))
    cmd=[str(native),'graph-plan',str(definition),str(path),str(count),str(requested) if requested is not None else 'auto']
    if batch is not None:cmd.append(str(batch))
    options={} if resident else {'resident':False}
    p=native_query(cmd,env=admission_env,capture_output=True,text=True,**options)
    if p.returncode and path_targets is not None and label in _PATH_PHASES:
     from .process_control import check_graph_admission
     check_graph_admission(p)
    if p.returncode:return {'error':'EXTERNAL_GLOBAL_ADMISSION_FAILED '+p.stderr[-2000:]}
    value=json.loads(p.stdout)
    if admission_env.get('MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'):
     from .affine_packed import check_admission
     check_admission(value,admission_env['MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'],reduced=admission_env.get('MGBFS_SEGMENT_REDUCE_GENERATORS')=='1',sparse_rows=admission_env.get("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS")=="1")
    return {'value':value}

   def admit(label,inventory,count,requested,batch=None,transport=None,order=None,history=None,lanes=None,generator=None,path_placement=None):
    admission_env=_phase_environment(native_env,transport,order,history,lanes,generator)
    if path_placement is not None:admission_env.update(path_placement['env'])
    if admission_env.get('MGBFS_GENERIC_HISTORY')=='sorted':
     from .generic_session import negotiate_sorted_plans
     def local_probe(stage,target):
      cmd=[str(native),'graph-local-plan',str(definition),str(device),str(world),str(count),str(requested) if requested is not None else 'auto',str(target)]
      p=native_query(cmd,env=admission_env,capture_output=True,text=True)
      item={'value':json.loads(p.stdout)} if p.returncode==0 else {'error':'EXTERNAL_LOCAL_ADMISSION_FAILED '+(p.stderr or p.stdout or '')[-2000:]}
      store.put(label+f'/{stage}/{rank}',item)
      if rank==0:
       parts=[store.get(label+f'/{stage}/{i}') for i in range(world)];errors=[v['error'] for v in parts if 'error' in v]
       store.put(label+'/'+stage+'-result',{'error':errors[0]} if errors else {'parts':[v['value'] for v in parts]})
      result=store.get(label+'/'+stage+'-result')
      if 'error' in result:raise RuntimeError(result['error'])
      return result['parts']
     parts=negotiate_sorted_plans(batch,local_probe)
     return _merge_local_sorted_plans(parts,digest,requested)
    if path_targets is not None and label in _PATH_PHASES:
     result=_collective_path_plan(store,label+'/admitted',rank,
               lambda:graph_plan(label,inventory,count,requested,batch,admission_env))
     if 'path_capacity_refusal' in result:return result
    else:
     if rank==0:
      store.put(label+'/admitted',graph_plan(label,inventory,count,requested,batch,admission_env))
     result=store.get(label+'/admitted')
    if 'error' in result:raise RuntimeError(result['error'])
    return result['value']
   def path_remaining():
    return None if max_seconds is None else int(max_seconds-(time.monotonic()-started))

   initial_index=None
   def phase(label,count,requested,batch_fraction,seconds,depth=None,transport=None,order=None,history=None,lanes=None,generator=None,prepared=None,owner_selection=None,path_replay=None):
    nonlocal initial_index
    phase_env=_phase_environment(native_env,transport,order,history,lanes,generator)
    phase_window=path_window
    if path_replay is not None:
     phase_env.update(path_replay['env'])
     phase_window=path_replay['window']
    if owner_selection is not None:
     phase_env=_checked_owner_environment(graph,phase_env,owner_selection,world)
    config=prepared
    if config is None:
     check_index=(label=='production' and resident_admission and requested is None
                  and (segmented_nearest or segmented_window)
                  and phase_env.get('MGBFS_GENERIC_PATH_MAXMEMORY')=='1')
     inventory=inventories(label,refresh=check_index or path_replay is not None)
     if check_index:
      from .path_capacity import preselect_path_index
      initial_index=preselect_path_index(inventory,native=native,env=phase_env,bidirectional=path_bidirectional,
                                         remaining=path_remaining,rank=rank,world=world,store=store,
                                         generator_count=graph.generator_count,state_elements=graph.state_elements,graph=graph)
      if initial_index is not None:phase_env.update(initial_index['env'])
     fixed_batch=batch if label in _PATH_PHASES or not segmented and depth is not None else None
     config=admit(label,inventory,count,requested,fixed_batch,
                  transport=transport,order=order,history=history,lanes=lanes,generator=generator,path_placement=path_replay or initial_index)
     if path_targets is not None and 'path_capacity_refusal' in config:
      from .path_search import _path_preflight_stop
      return _path_preflight_stop(config['path_capacity_refusal'],world,phase_window)
     pinned_sorted=fixed_batch is not None and phase_env.get('MGBFS_GENERIC_HISTORY')=='sorted'
     if batch_fraction!=1.0 and not pinned_sorted:config=admit(label+'-batch',inventory,count,requested,max(1,int(config['plan']['batch']*batch_fraction)),transport=transport,order=order,history=history,lanes=lanes,generator=generator)
    if (path_replay is not None or initial_index is not None) and seconds is not None:
     # Admission consumes the same query budget. Agree again before launching
     # any rank; native wire seconds==0 would mean an unlimited traversal.
     store.put(label+f'/remaining/{rank}',min(seconds,path_remaining()))
     if rank==0:store.put(label+'/work',min(store.get(label+f'/remaining/{i}') for i in range(world)))
     seconds=store.get(label+'/work')
     if seconds<=0:
      if path_replay is not None:return None
      from .path_search import _path_preflight_stop
      return _path_preflight_stop('WORK_DEADLINE',world,phase_window,reason='TIME_LIMIT')
    if rank==0:
     config=_rank_launch_config(
      config,digest,bitmap=segmented and native_env.get('MGBFS_EXPERIMENTAL_BITMAP')=='1',depth=depth,
      path_targets=path_targets,path_bidirectional=path_bidirectional,path_window=phase_window,
      path_max_depth=path_max_depth,save_all_states=save_all_states and depth is None)
     config['max_seconds']=seconds
     if owner_selection is not None:config['owner_layout_selection']=owner_selection
     if depth is None and profile and profile['online_size_tuning'] and config.get('size_profile_capability')==1:
      config['online_size_tuning']=True
      config['size_profiles']=[{'minimum_frontier':0,'batch':config['plan']['batch'],'generator_backend':profile.get('generator_backend','cuda')}]
     store.put(label+'/config',_with_packet_job_token(config,phase_env))
    config=store.get(label+'/config')
    if not segmented and path_targets is None:
     from .generation import require_generator_plan
     require_generator_plan(config['plan'],phase_env)
    if phase_env.get('MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'):
     from .affine_packed import check_admission
     check_admission(config,phase_env['MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED'],reduced=phase_env.get('MGBFS_SEGMENT_REDUCE_GENERATORS')=='1',sparse_rows=phase_env.get("MGBFS_SEGMENT_AFFINE_SPARSE_ROWS")=="1")
    if config.get('owner_layout_selection')!=owner_selection:raise RuntimeError('EXTERNAL_OWNER_LAYOUT_PHASE_MISMATCH')
    if phase_env.get(WEIGHTED_INTERVAL_ENV)=='1' and weighted_interval_action(phase_env)=='rotation':
     rotation_multiset=phase_env.get(WEIGHTED_ROTATION_MULTISET_ENV)=='1'
     if not weighted_rotation_admitted(config,world,graph,multiset=rotation_multiset):
      raise RuntimeError('BITMAP_WEIGHTED_ROTATION_ADMISSION_UNVERIFIED')
    seconds=config['max_seconds'];folder=temporary/label if depth is not None else output
    if path_replay is not None:folder=path_replay['folder']
    folder.mkdir();configuration=folder/'launch.json';configuration.write_text(json.dumps(config));bootstrap=folder/'nccl-id'
    if rank!=0 and not segmented:bootstrap.write_bytes(base64.b64decode(store.get(label+'/nccl-id')))
    if segmented:agreement=_ProductionAgreement(store,label,bootstrap,rank,world)
    from contextlib import ExitStack
    from .gpu_memory import sample_local_peak
    sampling=ExitStack()
    sample={}
    log=(folder/f'rank-{rank}.log').open('w');job=None;refusal=None;history_root=None
    try:
     command=[str(native),'graph-rank',str(definition),str(configuration),str(rank),str(bootstrap),str(folder/f'rank-{rank}'),str(wire(seconds))]
     job_env=dict(phase_env,RANK=str(rank),WORLD_SIZE=str(world),LOCAL_RANK=str(device),MGBFS_JOB_PHASE_PATH=str(folder/f'rank-{rank}.phase.json'))
     if resident_admission:job_env['MGBFS_GENERIC_VRAM_RESERVE_BYTES']=str(config['additional_reserve_bytes'])
     sample=sampling.enter_context(sample_local_peak((device,),job_env))
     job_env,history_root=private_tmpfs_history(job_env)
     job=cluster.launch_rank(command,job_env,log) if cluster is not None else subprocess.Popen(command,env=job_env,stdout=log,stderr=subprocess.STDOUT)
     if rank==0 and not segmented:
      bootstrap_deadline=time.monotonic()+600
      while not bootstrap.exists():
       if job.poll() is not None:raise _native_rank_failure('EXTERNAL_BOOTSTRAP_WORKER_EXIT',rank,job,log.name)
       if time.monotonic()>=bootstrap_deadline:raise RuntimeError('EXTERNAL_BOOTSTRAP_TIMEOUT_NO_RESTART')
       store.check_error();time.sleep(.02)
      store.put(label+'/nccl-id',base64.b64encode(bootstrap.read_bytes()).decode())
     deadline=None if seconds is None else time.monotonic()+seconds+180
     observed_start=time.monotonic()
     next_error_poll=0.
     while job.poll() is None:
      from .launch import _job_phase
      observed=_job_phase(job,folder,rank)
      now=time.monotonic()
      if now>=next_error_poll:
       store.check_error();next_error_poll=now+.2
      host_phase=(observed or {}).get('phase','')
      delay=agreement.poll(host_phase) if segmented else .05
      if segmented and not agreement.delivered and time.monotonic()-observed_start>600:
       raise RuntimeError('EXTERNAL_BOOTSTRAP_TIMEOUT_NO_RESTART')
      if (deadline is not None and time.monotonic()>deadline) or (observed is not None and phase_expired(observed,time.time(),seconds)) or (observed is None and time.monotonic()-observed_start>600):raise RuntimeError('EXTERNAL_WORKER_OBSERVATION_TIMEOUT_NO_RESTART')
      time.sleep(delay)
     if job.returncode:
      if depth is None and (recover_preseed and label=='production'
                            or recover_path_rank and label in _PATH_PHASES):
       from .external_pilots import PILOT_ADMISSION_REFUSAL, _preseed_admission_refusal
       fault=_preseed_admission_refusal(job,folder,rank)
       if fault is not None:refusal=fault[PILOT_ADMISSION_REFUSAL]
       if recover_path_rank:
        from .path_capacity import DRAINED_PATH_CODES
        if refusal not in DRAINED_PATH_CODES:refusal=None
      if refusal is None:raise _native_rank_failure('EXTERNAL_NATIVE_RANK_FAILED',rank,job,log.name)
    finally:
     try:
      if job is not None:
       if job.poll() is None:job.terminate()
       try:job.wait(timeout=10)
       except subprocess.TimeoutExpired:
        job.kill()
        try:job.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
         raise RuntimeError('EXTERNAL_NATIVE_RANK_CLEANUP_TIMEOUT_NO_RESTART') from error
      release_private_tmpfs_history(history_root)
     finally:
      sampling.close()
      log.close()
    if refusal is not None:
     error=_retire_external_preseed_refusal(store,label,rank,world,job,cluster,refusal,folder)
     from .failure_evidence import preserve_native_failure
     capture=preserve_native_failure([job],folder,error,when='after_cleanup')
     if recover_path_rank:
      return _confirm_drained_path(store,label,rank,world,folder,refusal,capture,phase_window)
     raise error
    if path_targets is not None:
     local=json.loads((folder/f'rank-{rank}'/'path.json').read_text(encoding='utf-8'))
     from .generic_session import path_workspace
     workspace=path_workspace(job)
     if workspace is not None:workspace['hostname']=socket.gethostname()
     store.put(label+f'/receipt/{rank}',{'path':local,'workspace':workspace,'production_peak':_rank_peak(sample)})
     if rank==0:
      replies=[store.get(label+f'/receipt/{i}') for i in range(world)]
      workspaces={'ranks':[reply['workspace'] for reply in replies]}
      if path_window is not None:
       from .path_search import _agree_window_receipts
       result=_agree_window_receipts([reply['path'] for reply in replies],bidirectional=path_bidirectional,
                                     max_length=path_window['max_length'])
      else:
       if any(reply['path']!=local for reply in replies):raise RuntimeError('NATIVE_DISTRIBUTED_PATH_CONSENSUS_MISMATCH')
       result=local
      # Rank-local NVML samples must not enter the witness/coverage consensus.
      peak=_physical_peak_fields([reply['production_peak'] for reply in replies])
      if peak:result=dict(result,production_gpu_memory=peak)
      from .path_capacity import with_path_packet_geometry
      result=with_path_packet_geometry(result,config,phase_env,graph.generator_count)
      store.put(label+'/result',dict(result,native_workspace=workspaces))
     result=store.get(label+'/result')
     store.put(label+f'/consumed/{rank}',True)
     if rank==0:
      for i in range(world):store.get(label+f'/consumed/{i}')
      store.release_prefix(label+'/')
     return result
    from .traversal_receipt import (merge_rank_traversal, merge_terminal_evidence,
                                   read_rank_state_archive, read_terminal_evidence,
                                   write_state_archive, write_terminal_evidence)
    rank_output=folder/f'rank-{rank}'
    report=_receipt(rank_output,digest);states=json.loads((rank_output/'states.json').read_text())
    if owner_selection is not None:
     _check_owner_rank_receipt(config,report,rank,direct_adjacent=phase_env.get('MGBFS_DENSE_ADJACENT_RANK')=='1')
    evidence=read_terminal_evidence(rank_output,report)
    payload={'report':report,'states':states,'pid':job.pid,
             'hostname':socket.gethostname(),'terminal_evidence':evidence,'production_peak':_rank_peak(sample)}
    if config.get('save_all_states'):
     archive=read_rank_state_archive(rank_output,report,disk_budget=phase_env.get(STATE_ARCHIVE_DISK_ENV))
     payload['state_archive']=dict(archive,hostname=payload['hostname'])
    store.put(label+f'/receipt/{rank}',payload)
    if rank==0:
     parts=[store.get(label+f'/receipt/{i}') for i in range(world)];reports=[v['report'] for v in parts]
     if any(report.get('owner_layout_selection')!=owner_selection for report in reports):
      raise RuntimeError('EXTERNAL_OWNER_LAYOUT_RANK_CONSENSUS_MISMATCH')
     result,states=merge_rank_traversal(reports,[part['states'] for part in parts],config,error_prefix='EXTERNAL',
         segmented=segmented,bitmap=native_env.get('MGBFS_EXPERIMENTAL_BITMAP')=='1',require_admitted_cuts=True)
     if phase_env.get(WEIGHTED_INTERVAL_ENV)=='1':
      weighted_ends=config.get('weighted_dense_owner_ends')
      if weighted_ends is None:
       raise RuntimeError('BITMAP_OWNER_WEIGHTED_INTERVAL_RECEIPT_MISMATCH')
      _check_weighted_bitmap_owner_receipt(result,weighted_ends,action=weighted_interval_action(phase_env),
                                           admitted_rotation=config.get('bitmap_rotation_rank'),
                                           require_generation=weighted_generation_requested(phase_env))
     if owner_selection is not None and owner_selection['status'] in (
             'OWNER_LAYOUT_MEASURED_PREFIX_WINNER','OWNER_LAYOUT_BASELINE_FASTER','OWNER_LAYOUT_REUSED_MEASURED_PREFIX',
             'OWNER_LAYOUT_REPLAY_FORECAST'):
      batches=[row.get('admitted_batch') for row in result['segment_memory_by_rank']]
      batch_matches=(matching_owner_geometry(owner_baseline,config) and batches==owner_selection['pilot_admitted_batches'])
      result['owner_layout_selection']=dict(owner_selection,production_matches_profile_batch=batch_matches)
     elif owner_selection is not None:
      result['owner_layout_selection']=owner_selection
     result.update(host_memory=[store.get(f'host-memory/{i}') for i in range(world)],
                   scope='network external-rank exact path; actual multi-host hardware acceptance separately required')
     peak=_physical_peak_fields([part['production_peak'] for part in parts])
     if peak:result['production_gpu_memory']=peak
     result['rank_worker_pids']=[part['pid'] for part in parts]
     result['rank_hostnames']=[part['hostname'] for part in parts]
     evidence=merge_terminal_evidence(result,[part['terminal_evidence'] for part in parts])
     if config.get('save_all_states'):
      write_state_archive(folder,result,[part['state_archive'] for part in parts])
     store.put(label+'/result',{'report':result,'states':states,'terminal_evidence':evidence})
    result=store.get(label+'/result')
    (folder/'states.json').write_bytes(json.dumps(result['states']).encode())
    write_terminal_evidence(folder,result['terminal_evidence'])
    (folder/'report.json').write_text(json.dumps(result['report'],indent=2))
    store.put(label+f'/consumed/{rank}',True)
    if rank==0:
     for i in range(world):store.get(label+f'/consumed/{i}')
     store.release_prefix(label+'/')
    return result['report']
   segmented_profile=None;profile_cache=None;profile_key=None;owner_selection=fixed_owner_selection;owner_profile_cache=None
   inventory=None
   if segmented and shards is None:
    inventory=inventories('segmented-geometry')
    baseline=admit('segmented-baseline',inventory,1,capacity)
    if rank==0:
     from .shard_policy import choose_segmented_shards
     bitmap=native_env.get('MGBFS_EXPERIMENTAL_BITMAP')=='1'
     geometry=choose_segmented_shards(graph,baseline,bitmap=bitmap,target_rows=int(native_env['MGBFS_SEGMENT_MAX_ROWS']),env=native_env)
     store.put('segmented-shards',geometry['target_shards'])
    shards=store.get('segmented-shards')
    while shards>1:
     try:admitted_plan=admit(f'segmented-admit-{shards}',inventory,shards,capacity,batch)
     except RuntimeError as error:
      if not any(code in str(error) for code in ('GENERIC_DISTRIBUTED_HEADROOM','GENERIC_DISTRIBUTED_NO_CAPACITY','GENERIC_VRAM_CAPACITY')):raise
      shards=max(1,shards//2)
     else:break
    if shards==1:admitted_plan=baseline if batch is None else admit('segmented-admit-1',inventory,1,capacity,batch)
    if not owner_auto and autotune and path_targets is None and batch is None and capacity is None and not save_all_states:
     from functools import partial
     from .external_pilots import launch_trial, run_batch_trials
     from .execution_selection import startup_prefix
     from .process_control import ProfileBudgetExpired, profile_budget, profile_timeout
     from .segmented_profile import batch_profile_geometry, batch_profile_key, remember_batch_profile

     if rank==0 and cluster is not None:
      profile_cache=cluster._segmented_batch_profiles
      profile_key=batch_profile_key(identity,native_env,inventory,admitted_plan)

     cold_inventory=_cold_profile_inventory(inventory) if rank==0 else None
     batch_deadline=profile_deadline
     if max_seconds is not None:
      # graph-rank accepts whole seconds. Zero means unlimited, so keep
      # at least the smallest finite production lease (work_limits.wire).
      work_deadline=started+max_seconds-1
      batch_deadline=work_deadline if batch_deadline is None else min(work_deadline,batch_deadline)

     def work_prefix(end):
      return startup_prefix(graph,time.monotonic()+max(0.,end-time.perf_counter()))

     def readmit(rows,requested_batch,end,label):
      if rows is None:return None
      deadline=time.monotonic()+max(0.,end-time.perf_counter())
      try:
       with profile_budget(deadline):
        profile_timeout(float("inf"))
        response=graph_plan(label,rows,shards,None,requested_batch,native_env)
        profile_timeout(float("inf"))
      except ProfileBudgetExpired:
       return None
      plan=response.get('value')
      return plan if plan is not None and plan['plan']['batch']==requested_batch else None

     def admit_cold(requested_batch,end):
      plan=readmit(cold_inventory,requested_batch,end,'cold-pilot')
      if plan is None:return None
      config=_rank_launch_config(plan,digest,bitmap=native_env.get('MGBFS_EXPERIMENTAL_BITMAP')=='1')
      return plan,_with_packet_job_token(config,native_env)

     def admit_resident(requested_batch,end):
      return readmit(inventory,requested_batch,end,'resident-pilot')

     def reuse_batch(end):
      cached=profile_cache.get(profile_key) if profile_cache is not None else None
      if cached is None:return None
      geometry,evidence=cached
      requested_batch=evidence['selected_batch']
      candidate=admitted_plan if requested_batch==admitted_plan['plan']['batch'] else admit_resident(requested_batch,end)
      if candidate is None or batch_profile_geometry(candidate)!=geometry:return None
      return candidate,dict(evidence,status='REUSED_MEASURED_EXTERNAL_BATCH_PROFILE')

     run_trial=partial(launch_trial,store,temporary=temporary,native=native,definition=definition,
                       env=native_env,rank=rank,world=world,device=device,
                       native_seconds=0)
     admitted_plan,segmented_profile=run_batch_trials(store,rank,world,admitted_plan,batch_deadline,
                                                     admit_cold,admit_resident,run_trial,reuse=reuse_batch,
                                                     work_prefix=work_prefix)
   if owner_auto:
    from .external_pilots import launch_trial
    from .owner_layout import matching_owner_geometry

    if admitted_plan is None:
     inventory=inventories('owner-layout-initial')
     admitted_plan=admit('owner-layout-baseline',inventory,shards,capacity,batch)

    def owner_cold_plan(label,rows,requested_batch,trial_env):
     return graph_plan(label,rows,shards,capacity,requested_batch,trial_env,resident=False)

    def owner_trial(label,config,deadline):
     trial_env=_checked_owner_environment(graph,native_env,config.get('owner_layout_selection'),world)
     report=launch_trial(store,label,config,deadline,temporary=temporary,native=native,definition=definition,
                         env=trial_env,rank=rank,world=world,device=device,native_seconds=0)
     if report is not None:_check_owner_rank_receipt(config,report,rank)
     return report

    owner_deadline=profile_deadline
    if max_seconds:
     work_deadline=started+max_seconds
     owner_deadline=work_deadline if owner_deadline is None else min(work_deadline,owner_deadline)
    owner_baseline=admitted_plan
    owner_selection,owner_profile_cache=_profile_external_owner_layout(
        graph,store,rank,world,inventory,owner_baseline,owner_deadline,owner_cold_plan,owner_trial,native_env,
        native=native,artifacts=artifacts,device=device)
    _checked_owner_environment(graph,native_env,owner_selection,world)

    # The profiling children have finished. Measure the normal resident ranks
    # again before applying the choice. Readmission cannot change the winner.
    live_inventory=inventories('owner-layout-live',refresh=True)
    if rank==0:
     response=_readmit_external_owner(owner_selection,admitted_plan,live_inventory,shards,capacity,
                                     batch,native_env,graph_plan)
     store.put('owner-layout-production',{'selection':owner_selection,**response})
    production=store.get('owner-layout-production')
    if 'error' in production:raise RuntimeError(production['error'])
    admitted_plan=production['value'];owner_selection=production['selection']
   tune_legacy=not segmented and shards is None and autotune
   if tune_legacy:
    from .hardware_profiles import profile_offer,trial_layout
    def profile_time_left():
     now=time.monotonic()
     left=float('inf') if max_seconds is None else max_seconds-(now-started)
     return min(left,profile_deadline-now) if profile_deadline is not None else left
    if rank==0:store.put('profile-window',profile_offer([],{},profile_time_left())['probe'])
    tune_legacy=store.get('profile-window')
   if tune_legacy:
    inventory=inventories('profile-admission')
    allow_gemm=all(store.get('profile-admission'+f'/gemm/{i}') for i in range(world))
    hardware_policy,variants,plans,common=_external_profile_plans(
      graph,native_env,inventory,capacity,batch,admit,allow_gemm)
    if rank==0:store.put('profile-plan',{'capacity':common,'run':common>0 and len(variants)>1,'variants':variants})
    proposal=store.get('profile-plan')
    if proposal['run']:
     pilots=[];decisions=[]
     for i,(count,fraction,transport,order,history,lanes,generator) in enumerate(proposal['variants']):
      if rank==0:
       layout=trial_layout(plans[i],count,max(1,int(plans[i]['batch']*fraction)),transport,order,generator)
       store.put('profile-go-'+str(i),profile_offer(pilots,layout,profile_time_left()))
      offer=store.get('profile-go-'+str(i));decisions.append(offer)
      if not offer['probe']:continue
      trial_started=time.monotonic()
      v=phase('pilot-'+str(i),count,proposal['capacity'],fraction,offer['native_seconds'],offer['depth'],
              transport=transport,order=order,history=history,lanes=lanes,generator=generator)
      # Rank zero has received the complete group result by phase return.
      # Its single wall measurement includes collective startup and return.
      if rank==0:store.put('profile-wall-'+str(i),time.monotonic()-trial_started)
      wall=store.get('profile-wall-'+str(i))
      actual=trial_layout(v['plan'],count,v['plan']['batch'],transport,order,v['plan'].get('generator_backend','cuda'))
      pilots.append(dict(actual,trial_layout=actual,wall_seconds=wall,batch_fraction=fraction,
                     layer_sizes=v['layer_sizes'],layer_seconds=v['layer_seconds'],status=v['status']))
     profile=_external_profile_choice(pilots,hardware_policy,proposal['capacity'])
     if profile:profile['trial_decisions']=decisions
   if profile:
    pinned=native_env.get('MGBFS_GENERIC_GENERATOR')
    if pinned is not None and pinned!=profile['generator_backend']:
     raise RuntimeError('NATIVE_GENERIC_GENERATOR_MISMATCH')
    # Native live tuning may toggle GEMM off whenever its context exists.
    profile['online_size_tuning']=pinned!='gemm' and batch is None
   shards=shards if shards is not None else (profile['shards'] if profile else 1)
   first_phase_started=time.perf_counter()
   remaining=remaining_work(max_seconds,time.monotonic()-started);result=phase('production',shards,capacity,profile['batch_fraction'] if profile else 1.0,remaining,transport=profile['transport'] if profile else native_env.get('MGBFS_GENERIC_TRANSPORT'),order=profile['candidate_order'] if profile else native_env.get('MGBFS_GENERIC_SORT'),history=('sorted' if profile['history_algorithm']=='SORTED_RUNS' else 'hash') if profile else native_env.get('MGBFS_GENERIC_HISTORY'),lanes=profile['owner_lanes'] if profile and profile['history_algorithm']=='SORTED_RUNS' else None,generator=profile.get('reserve_generator_backend',profile.get('generator_backend','cuda')) if profile else native_env.get('MGBFS_GENERIC_GENERATOR'),prepared=admitted_plan,owner_selection=owner_selection)
   if path_targets is not None and capacity is None and native_env.get('MGBFS_GENERIC_PATH_MAXMEMORY')=='1':
    first_phase_seconds=time.perf_counter()-first_phase_started
    from .path_capacity import recover_path

    def replay_path(folder,plan):
     label=plan.get('packet_phase','path-replay')
     return phase(label,shards,capacity,1.0,plan['seconds'],path_replay=dict(plan,folder=folder))

    result=recover_path(result,native=native,env=native_env,output=output,window=path_window,
                        first_phase_seconds=first_phase_seconds,
                        world=world,bidirectional=path_bidirectional,target_count=len(path_targets),
                        generator_count=graph.generator_count,remaining=path_remaining,launch=replay_path,
                        window_d_min=path_window_d_min,rank=rank,store=store,initial=initial_index)
   if profile:profile['online_size_tuning']=result.get('size_profile_count',0)>0;result['autotune']=profile;(output/'report.json').write_text(json.dumps(result,indent=2))
   if segmented_profile is not None:
    if profile_cache is not None:
     remember_batch_profile(profile_cache,profile_key,admitted_plan,segmented_profile,result)
    result['autotune']=segmented_profile
    (output/'report.json').write_text(json.dumps(result,indent=2))
   if (owner_profile_cache is not None and owner_selection['status'] in (
           'OWNER_LAYOUT_MEASURED_PREFIX_WINNER','OWNER_LAYOUT_BASELINE_FASTER')
       and result['owner_layout_selection']['production_matches_profile_batch']):
    pilot_sizes=owner_selection['pilot_layer_sizes']
    if result['layer_sizes'][:len(pilot_sizes)]==pilot_sizes:
     from .owner_layout import write_owner_profile
     from .process_control import profile_budget
     with profile_budget(time.monotonic()+0.10):
      write_owner_profile(owner_profile_cache,owner_selection)
   store.put(f'finished/{rank}',True)
   if rank==0:
    for i in range(world):store.get(f'finished/{i}')
   return result if path_targets is not None else _receipt(output,digest)
 except BaseException as error:
  if not (isinstance(error,NativeGraphAdmissionError) and error.drained_rank_output==output):
   try:
    store.report_error(error,world)
   except Exception:pass
  raise
 finally:store.close()
