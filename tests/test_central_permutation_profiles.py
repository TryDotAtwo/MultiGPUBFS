from math import prod
from random import Random
from multigpubfs import GraphDefinition,open_session
from multigpubfs.coupled_layers import compile_coupled_layers


def graph_for(periods, scramble=False):
    # Two noncommuting core transpositions on 3 vertices each flip a
    # shared pair as well. Every extracted label flips that same pair
    # and moves its own directed local cycle; none is a private label.
    n=5+sum(periods)+2
    core=(2,3,4)
    start=[0,1,2,3,4]
    moves=[]
    a=list(range(n)); a[0],a[1]=1,0; a[core[0]],a[core[1]]=core[1],core[0]
    moves.append(a)
    b=list(range(n)); b[0],b[1]=1,0; b[core[1]],b[core[2]]=core[2],core[1]
    moves.append(b)
    off=5
    for q in periods:
        a=list(range(n));a[0],a[1]=1,0
        a[off:off+q]=list(range(off+1,off+q))+[off]
        moves.append(a)
        start.extend([1]+[0]*(q-1))
        off+=q
    # A monochrome block, moved but fixed in every physical state.
    start.extend([7,7])
    moves[1][-2:]=[n-1,n-2]
    if scramble:
        perm=list(range(n));Random(19).shuffle(perm)
        inv={x:i for i,x in enumerate(perm)}
        moves=[[inv[m[x]] for x in perm] for m in moves]
        start=[start[x] for x in perm]
    return GraphDefinition.permutation(moves,start)


def test_permutation_central_projection_and_archive(tmp_path):
    g=graph_for([3,4,5],True)
    p=compile_coupled_layers(g,None)
    assert p is not None and p.central_labels==3
    expected=g.exact_layers(12*3*4*5)
    assert p.layer_sizes()==tuple(map(len,expected))
    for d,layer in enumerate(expected):
        rows=list(p.iter_layer_states(d))
        assert len(rows)==len(set(rows))==len(layer)
        assert set(rows)==set(map(tuple,layer))
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g,save_all_states=True)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.report["coupled_permutation_central_labels"]==3
    assert r.layer_sizes==list(map(len,expected))
    for d,layer in enumerate(expected):
        assert set(r.iter_states(d))==set(map(tuple,layer))


def test_connected_nonabelian_permutation_large(tmp_path):
    n=24
    g=graph_for([3]*n)
    expected=[1,2,2,1]  # S3 adjacent swaps, shared pair tied to parity
    def product(a,b):
        out=[0]*(len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                out[i+j]+=x*y
        return out
    for _ in range(n):
        expected=product(expected,[1,1,1])
    # Each fixed private residue assignment may flip the shared parity
    # independently only by adding three to one canonical exponent.
    expected=product(expected,[1,0,0,1])
    with open_session(gpus=1,output_root=tmp_path) as s:
        r=s.bfs(g)
    assert r.execution_backend=="analytic_coupled_permutation"
    assert r.layer_sizes==expected
    assert sum(expected)==12*3**n
    assert r.report["coupled_permutation_central_labels"]==n
    assert r.report["coupled_permutation_core_states"]==6
