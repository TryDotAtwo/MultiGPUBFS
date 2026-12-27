"""Select compatible GPU profiles separately by measured parent-frontier size."""


def select_size_profiles(pilots, world, *, threshold=None):
    """Use only matched observed frontiers, never an assumed size in rows/SM.

    With B admitted parents per rank, n <= B needs at most one batch on
    every rank and n > world * B needs more than one on at least one rank.
    Between those bounds the owner counts matter. These boundaries define
    comparison strata, not timing predictions. Actual live measurements in
    the native per-rank bucket still override these seeds.
    """
    from .hardware_profiles import matched_choice

    if not pilots:
        return []
    depth = min(len(p["layer_seconds"]) for p in pilots)
    sizes = pilots[0]["layer_sizes"][:depth+1]
    if any(p["layer_sizes"][:depth+1] != sizes for p in pilots):
        raise RuntimeError("AUTOTUNE_PREFIX_CORRECTNESS_MISMATCH")
    if type(world) is not int or world < 1:
        raise ValueError("INVALID_PROFILE_WORLD")
    if threshold is not None and (type(threshold) is not int or threshold < 1):
        raise ValueError("INVALID_PROFILE_THRESHOLD")
    cuts = ({threshold} if threshold is not None else
            {p["batch"] * ranks + 1 for p in pilots for ranks in (1, world)})
    # Input zero is the required default of the native lookup. The seed
    # expansion is not a steady-state frontier measurement.
    groups = {}
    for i in range(1, depth):
        groups.setdefault(sum(c <= sizes[i] for c in cuts), []).append(i)

    def entry(lower, winner=0, indices=(), scores=None, evidence=None):
        row = pilots[winner]
        return dict(minimum_frontier=lower, batch=row["batch"], generator_backend=row["generator_backend"],
                    measured=evidence is not None, scores_seconds=scores or [], depths=list(indices),
                    maximum_measured_frontier=max((sizes[i] for i in indices), default=0),
                    status="MEASURED_SIZE_PROFILE" if evidence else "UNMEASURED_CONSERVATIVE_PROFILE",
                    comparison=evidence)

    results = [entry(0)]
    for _, indices in sorted(groups.items()):
        winner, scores, evidence = matched_choice(pilots, indices)
        if evidence is None:
            continue
        lo, hi = min(sizes[i] for i in indices), max(sizes[i] for i in indices)
        if results[-1]["minimum_frontier"] == lo:
            results.pop()
        results.append(entry(lo, winner, indices, scores, evidence))
        if hi < (1 << 64) - 1:  # minimum_frontier is a native u64
            results.append(entry(hi+1))
    return results


def save_online_profiles(report):
 """Persist validated live-chunk choices separately from matched prefix evidence."""
 import hashlib,json,os
 from pathlib import Path
 from .profile_cache import write_mapping
 profile=report.get('autotune',{})
 identity=profile.get('identity');events=report.get('online_size_profile_events',[])
 if not identity or not events or profile.get('status') not in ('MEASURED_FRONTIER_SIZE_PROFILES','REUSED_COMPATIBLE_GPU_PROFILE'):return
 entries=list(profile.get('size_profiles',[]))
 for e in events:
  winner=e.get('winner');choices=e.get('choices',[])
  if type(winner) is not int or not 0<=winner<len(choices):continue
  batch,gemm=choices[winner];frontier=e.get('frontier_global',0)
  if type(batch) is not int or not 0<batch<=profile['batch'] or type(frontier) is not int or frontier<=0:continue
  maximum=e.get('frontier_max_rank');bucket=e.get('bucket')
  if type(maximum) is not int or not 0<maximum<=0xffffffff or type(bucket) is not int or bucket!=maximum.bit_length()-1:continue
  # A global fallback at this same frontier is still needed when another
  # per-rank maximum reaches it. Native lookup treats these keys separately.
  entries=[p for p in entries if p.get('frontier_max_rank_bucket')!=bucket]
  entries.append(dict(minimum_frontier=frontier,batch=batch,generator_backend='gemm' if gemm else 'cuda',measured=True,status='LIVE_CHUNK_EMPIRICAL_PROFILE',maximum_measured_frontier=frontier,frontier_max_rank_bucket=bucket))
 entries.sort(key=lambda p:p['minimum_frontier'])
 saved=dict(profile,size_profiles=entries,online_profile_evidence=events)
 root=Path(os.environ.get('MGBFS_PROFILE_CACHE',str(Path.home()/'.cache/multigpubfs/profiles')))
 key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
 return write_mapping(root/('size-'+key+'.json'),saved,prefix='size-'+key+'-')


def valid_profile_entries(profiles, maximum_batch, generators):
 if not isinstance(profiles,list) or not profiles:return False
 previous=None;buckets=set()
 for p in profiles:
  if not isinstance(p,dict) or type(p.get('minimum_frontier')) is not int or p['minimum_frontier']<0 or type(p.get('batch')) is not int or not 0<p['batch']<=maximum_batch or p.get('generator_backend') not in generators:return False
  bucket=p.get('frontier_max_rank_bucket')
  if bucket is None:
   if previous is None and p['minimum_frontier']!=0 or previous is not None and p['minimum_frontier']<=previous:return False
   previous=p['minimum_frontier']
  else:
   if type(bucket) is not int or not 0<=bucket<=31 or bucket in buckets or p.get('status') not in ('LIVE_CHUNK_EMPIRICAL_PROFILE','REUSED_SOURCE_LIVE_BUCKET'):return False
   buckets.add(bucket)
 return previous is not None
