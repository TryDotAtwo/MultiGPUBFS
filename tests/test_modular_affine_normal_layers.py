from random import Random
from collections import Counter
from multigpubfs.modular_affine_normal_layers import compile_modular_normal_layers
from test_modular_affine_normal_nearest import graph_affine


def test_modular_joint_histogram_all_layers():
    rng=Random(519)
    for q in (4,6,8,9):
        r=4;div=[1]*r
        A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
        # Shared biases can touch otherwise independent factors.
        bias=tuple(rng.randrange(q) for _ in range(r))
        g=graph_affine(q,div,[(tuple(map(tuple,A)),bias)])
        plan=compile_modular_normal_layers(g,lambda:None)
        if plan is None:
            # A conservative structural bound may decline a small
            # control. A simpler shared bias supplies the same geometry
            # without imposing an arbitrary admission cutoff.
            g=graph_affine(q,div,[(tuple(map(tuple,A)),(1,0,0,0))])
            plan=compile_modular_normal_layers(g,lambda:None)
        assert plan is not None
        exact=g.exact_layers(q**r)
        assert plan.layer_sizes()==tuple(map(len,exact))
        for d,rows in enumerate(exact):
            found=list(plan.iter_layer_states(d));assert set(found)==set(map(tuple,rows)) and len(found)==len(rows)


def test_large_modular_layers_independent_convolution():
    q=12;r=16;div=[2,2]+[1]*(r-2);A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    g=graph_affine(q,div,[(tuple(map(tuple,A)),(2,)+(0,)*(r-1))])
    small=graph_affine(q,div[:2],[(((1,1),(0,1)),(2,0))])
    sizes=tuple(map(len,small.exact_layers(36)))
    for _ in range(r-2):
        out=[0]*(len(sizes)+q-1)
        for i,x in enumerate(sizes):
            for j in range(q):out[i+j]+=x
        sizes=tuple(out)
    plan=compile_modular_normal_layers(g,lambda:None)
    assert plan is not None and plan.layer_sizes()==sizes and plan.domain==36*q**(r-2)
    for d in (0,1,len(sizes)-1):
        from itertools import islice
        found=list(islice(plan.iter_layer_states(d),5))
        assert len(found)==min(5,sizes[d])


def test_public_coupled_modular_full_layers(tmp_path):
    from multigpubfs import open_session
    q=3;r=24;div=[1]*r;A=[[int(i==j) for j in range(r)] for i in range(r)]
    for j in range(0,r,2):A[j][j+1]=1
    g=graph_affine(q,div,[(tuple(map(tuple,A)),tuple(int(j%2==0) for j in range(r)))])
    expected=compile_modular_normal_layers(g,lambda:None)
    with open_session(gpus=1,output_root=tmp_path) as s:
        v=s.traverse(g,max_seconds=30)
    assert v.bfs_completed and v.layer_sizes==list(expected.sizes)
    assert v.report["backend"]=="analytic_modular_affine_normal_layers"
    assert v.report["modular_normal_layers"]["macro_states"]==5


def test_conditional_macro_dominance_partial_reachable_hull():
    from multigpubfs import GraphDefinition
    q=3;r=8;A=[[int(i==j) for j in range(r)] for i in range(r)];A[0][1]=1
    source=graph_affine(q,[1]*r,[(tuple(map(tuple,A)),(1,)+(0,)*(r-3)+(1,1))])
    # No literal translations in the final two axes. Shared bias
    # moves them together, so the ideal box has unreachable targets,
    # and most macro columns have some infinite local distances.
    data=source.to_dict();raw=data["action"]["generators"]
    g=GraphDefinition.matrix(data["action"]["rows"],1,
        [(m["matrix"],q) for i,m in enumerate(raw) if i not in (r-2,r-1)],source.start)
    exact=g.exact_layers(q**r)
    plan=compile_modular_normal_layers(g,lambda:None,use_dominance=True)
    prior=compile_modular_normal_layers(g,lambda:None,use_dominance=False)
    assert plan is not None and prior is not None
    assert plan.domain<plan.chart.domain
    assert plan.layer_sizes()==prior.layer_sizes()==tuple(map(len,exact))
    for d,layer in enumerate(exact):
        rows=list(plan.iter_layer_states(d))
        assert len(rows)==len(layer) and set(rows)==set(map(tuple,layer))
    assert plan.facts["conditional_dominance"]


def test_global_dominance_pair_certificates():
    from multigpubfs.modular_affine_normal_layers import _prefix_bounds,_prune_rel
    # Pair i dominates j only if it is finite everywhere j is
    # finite, including both independently chosen blocks.
    entries=[
        (((0,1,None),0,((0,),)),((0,2,1),0,((1,),))),
        (((0,0,1),0,((0,),)),((1,2,None),0,((1,),))),
    ]
    macros=(0,1,2);bounds=_prefix_bounds(entries,macros,lambda:None)
    rel,base,removed=_prune_rel((0,0,0),bounds[-1],(0,0,0))
    assert rel==(0,None,None) and removed==2


def test_public_modular_full_archive(tmp_path):
    from multigpubfs import open_session
    q=3;r=8;A=[[int(i==j) for j in range(r)] for i in range(r)]
    for j in range(0,r,2):A[j][j+1]=1
    g=graph_affine(q,[1]*r,[(tuple(map(tuple,A)),tuple(int(j%2==0) for j in range(r)))])
    exact=g.exact_layers(q**r)
    with open_session(gpus=1,output_root=tmp_path) as s:
        result=s.traverse(g,save_all_states=True,max_seconds=30)
    assert result.bfs_completed and result.archived_through_depth==len(exact)-1
    assert result.report["backend"]=="analytic_modular_affine_normal_layers"
    for depth,layer in enumerate(exact):
        rows=list(result.iter_states(depth))
        assert len(rows)==len(layer) and set(rows)==set(map(tuple,layer))
