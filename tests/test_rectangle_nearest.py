from itertools import product
from math import prod
from random import Random
from time import perf_counter

from multigpubfs import GraphDefinition,open_session
from multigpubfs.commuting_nearest import compile_commuting_nearest
from multigpubfs.rectangle_nearest import rectangle_nearest
from multigpubfs.structural_storage import ProofStorage,ProofUnavailable


def _joint(moves,sizes):
    root=(0,)*len(sizes);d={root:0};todo=[root]
    for x in todo:
        for move in moves:
            y=tuple(m[v] for m,v in zip(move,x))
            if y not in d:
                d[y]=d[x]+1;todo.append(y)
    return d


def _verify(moves,labels,eligible,d,best):
    expected=min(((d[codes],i,t) for i,t,codes in eligible if codes in d),default=None)
    assert (None if best is None else best[:3])==expected
    if best is not None:
        distance,i,t,word=best
        code=(0,)*len(moves[0])
        for label in word:code=tuple(m[v] for m,v in zip(moves[labels.index(label)],code))
        assert code==next(c for j,_,c in eligible if j==i)
        assert len(word)==distance


def test_arbitrary_total_maps_exact_preimages_and_target_priority():
    rng=Random(1197)
    controls=0;dominated=0;expanded=0;accepted=0;refused=0
    wins=losses=ties=mixed=0;pure_work=hybrid_work=0
    for _ in range(180):
        sizes=tuple(rng.randrange(2,6) for _ in range(rng.randrange(2,5)))
        rows=[tuple(range(s)) for s in sizes]
        moves=tuple(tuple(tuple(rng.randrange(s) for _ in range(s)) for s in sizes)
                    for _ in range(rng.randrange(2,5)))
        labels=tuple(2*g+3 for g in range(len(moves)))
        d=_joint(moves,sizes)
        domain=tuple(product(*(range(s) for s in sizes)))
        for _ in range(2):
            codes=rng.sample(domain,min(len(domain),5))
            eligible=[(i,t,t) for i,t in enumerate(codes)]
            # Reverse input order to make target-order reliance observable.
            eligible.reverse()
            best,info=rectangle_nearest(rows,moves,labels,eligible,ProofStorage(None),work_guard=False)
            _verify(moves,labels,eligible,d,best);controls+=1
            pure,pure_info=rectangle_nearest(rows,moves,labels,eligible,ProofStorage(None),
                                            work_guard=False,bidirectional=False)
            _verify(moves,labels,eligible,d,pure)
            a,b=pure_info["rectangle_work"],info["rectangle_work"]
            pure_work+=a;hybrid_work+=b
            wins+=b<a;losses+=b>a;ties+=b==a
            mixed+=info["rectangle_forward_layers"]>0
            dominated+=info["rectangle_dominated"]
            expanded+=info["rectangle_max_preimage_volume"]>1
            try:
                best,info=rectangle_nearest(rows,moves,labels,eligible,ProofStorage(None))
            except ProofUnavailable:refused+=1
            else:
                _verify(moves,labels,eligible,d,best);accepted+=1
    assert controls==360 and expanded>0 and dominated>0
    assert accepted+refused==controls and accepted>0 and refused>0
    assert mixed>0 and wins>0
    print("rectangular controls",controls,"dominances",dominated,"compressed",expanded,
          "production accepted",accepted,"refused",refused)
    print("paired hybrid",wins,losses,ties,"forward",mixed,"accounted work",pure_work,hybrid_work)


def _prime_cycle_resets(primes):
    n=sum(primes)
    root=[];target=[];maps=[]
    offsets=[];offset=0
    for p in primes:
        offsets.append(offset);offset+=p
        root.extend([1]+[0]*(p-1))
        target.extend([0]*(p-1)+[1])
    for label in range(2):
        matrix=[0]*(n*n)
        for p,o in zip(primes,offsets):
            for x in range(p):
                y=(x+1)%p if label==0 else (p-1 if x>=4 else 0)
                matrix[(o+y)*n+o+x]=1
        maps.append((matrix,2))
    return GraphDefinition.matrix(n,1,maps,root),target


def test_large_noncommuting_synchronized_physical_matrix(tmp_path):
    primes=(7,11,13,17,19,23,29,31)
    g,t=_prime_cycle_resets(primes)
    started=perf_counter()
    proof=compile_commuting_nearest(g,[(0,tuple(t))])
    assert proof is not None and proof.backend=="analytic_rectangular_reverse_path"
    d,i,target,word=proof.witness
    # For any prefix of fewer than 4 rotations the reset maps every
    # coordinate to zero; an all-rotation word of length <5 cannot
    # give the varying target p_i-1. Four rotations and reset suffice.
    assert d==5 and word==(0,0,0,0,1)
    state=g.start
    for label in word:state=g.successor(state,label)
    assert state==t
    f=proof.evidence()
    assert f["rectangle_max_preimage_volume"]>=prod(p-4 for p in primes)
    assert f["rectangle_compression_observed"]
    assert f["rectangle_forward_layers"]>0
    print("physical graph",prod(primes),"states; rectangle volume",f["rectangle_max_preimage_volume"],
          "nodes",f["rectangle_nodes"],"transitions",f["rectangle_transitions"],
          "forward",f["rectangle_forward_states"],f["rectangle_forward_transitions"],
          "accounted",f["rectangle_work"],"seconds",perf_counter()-started)
    started=perf_counter()
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.solve(g,targets=[t])
    assert r.report["backend"]=="analytic_rectangular_reverse_path"
    assert r.report["d_min"]==5 and r.report["status"]=="COMPLETE"
    assert list(r.iter_paths())[0]["generator_ids"]==list(word)
    print("public rectangle seconds",perf_counter()-started)


def test_indexed_tie_and_unreachable():
    # Two global maps send root to different targets at depth 1, and
    # every map has a noninjective factor. Earlier ID must win even
    # if the later target has a larger inverse rectangle.
    sizes=(3,3);rows=[tuple(range(3))]*2
    moves=(((1,1,2),(1,2,2)),((2,2,2),(2,1,2)))
    d=_joint(moves,sizes)
    eligible=[(8,(1,1),(1,1)),(2,(2,2),(2,2))]
    best,_=rectangle_nearest(rows,moves,(5,9),eligible,ProofStorage(None),work_guard=False)
    _verify(moves,(5,9),eligible,d,best)
    assert best[1]==2 and best[3]==(9,)
    eligible=[(i,t,t) for i,t in enumerate(product(range(3),repeat=2)) if t not in d]
    best,_=rectangle_nearest(rows,moves,(5,9),eligible,ProofStorage(None),work_guard=False)
    assert best is None
