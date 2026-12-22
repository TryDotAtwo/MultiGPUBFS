from pathlib import Path
import sys, time, json, os
from multigpubfs import GraphDefinition, open_session
from multigpubfs.gpu_memory import sample_local_peak

arm = sys.argv[1]
q = 1048578
# The two distinct active letters append a digit, toggling a hidden bit.
# The other labels add q/2 times y-x to w, zero only on a restricted domain.
ident = [int(i % 5 == 0) for i in range(16)]
ident[:3] = [1-q//2, q//2, q//2]
actions = [(ident,q)] + [([5,0,-6,1+2*b, 4*b,4,-4*b,b*b, 3,0,-4,1+b, 0,0,0,1],q)
                         for b in (0,5,5)] + [([x+q for x in ident],q)]
# A reset to the seed cannot shorten any path. It changes other
# vertices, so treating all seed stabilizers as idle would be invalid.
actions.append(([0]*15+[1],q))
graph = GraphDefinition.matrix(4,1,actions,[0,0,0,1])
warm = GraphDefinition.permutation([[1,2,3,4,5,6,7,8,0],[1,0,2,3,4,5,6,7,8]],list(range(9)))
with open_session(gpus=2,output_root=Path(arm)) as session:
    w = session.bfs(warm,preset='balanced',save_all_states=True)
    assert w.bfs_completed and w.num_vertices()==362880
    with sample_local_peak((0,1),os.environ,interval=.005) as peak:
        start=time.perf_counter()
        r=session.bfs(graph,preset='balanced',save_all_states=False)
        elapsed=time.perf_counter()-start
    assert r.bfs_completed and r.num_vertices()==2*q and not peak.get('error')
    sizes=[]
    for d in range(q.bit_length()+2):
        lo=0 if d<2 else min(q,2**(d-2))
        hi=min(q,2**d)
        if hi==lo: break
        # Each parity is first visited at its own shortest word length.
        # Values from the previous visit to that parity have already been seen.
        sizes.append(hi-lo)
    assert sizes==list(r.layer_sizes)
    snapshot=json.loads((r.output/"states.json").read_bytes())
    d=len(sizes)-1
    expected=set()
    for i in range(2**(d-2),q):
        x=5*i%q
        expected.add(((2*x+d%2)%q,x*x%q,(x+d%2)%q,1))
    assert len(snapshot["current"])==len(expected)==sizes[-1]
    assert set(map(tuple,snapshot["current"]))==expected
    assert not snapshot["previous_small"] and sizes[-2]>1000
    report=r.report
    analytic=str(report.get('backend','')).startswith('analytic')
    data=dict(terminal=sorted(expected),arm=arm,digest=graph.digest(),warm=w.report.get('backend'),backend=report.get('backend'),
              sizes=sizes,states=sum(sizes),api_s=elapsed,peak=peak,
              native_s=None if analytic else report.get('bfs_seconds'),
              select_s=(report.get('execution_selection') or {}).get('pilot_selection_seconds_this_call'))
    pick=report.get("execution_selection") or {}
    data.update(skipped=pick.get("final_round_skipped"),source=pick.get("production_result_source"),
                attempts=[{k:a.get(k) for k in ("candidate","wall_seconds","native_seconds","scope","comparison_excluded","pilot_launch_mode","archive_pilot_output_verified")} for a in pick.get("attempts",[])])
    Path(arm+'.json').write_text(json.dumps(data))
    print(data,flush=True)
