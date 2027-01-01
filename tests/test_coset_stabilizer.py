from itertools import product
from math import comb
from multigpubfs.graph_definition import GraphDefinition
from multigpubfs.row_multiset_quotient import RowMultisetLayers,_matrix_blocks,_canonical
from multigpubfs.block_normalizer_extension import discover_block_cosets
from multigpubfs.coset_stabilizer import witnesses,correcting_position,anchor_swaps,generator_witnesses
from multigpubfs.operator_stabilizer import label_representatives
from multigpubfs.structural_storage import ProofStorage


def _graph(blocks,b,root=None,width=1):
    n=blocks*b
    moves=[]
    for i in range(n):
        for j in range(n):
            if i==j:
                continue
            if i//b==j//b:
                a=[int(x==y) for x in range(n) for y in range(n)]
                a[i*n+j]=1
                moves.append((a,2))
            elif i<j:
                a=[int(x==y) for x in range(n) for y in range(n)]
                a[i*n+j]=a[j*n+i]=1
                moves.append((a,2))
    return GraphDefinition.matrix(n,width,moves,[1]*n if root is None else root)


def _certificate(graph):
    action=graph.action
    n,m=action["rows"],action["cols"]
    root=tuple(tuple(graph.start[i*m:(i+1)*m]) for i in range(n))
    moves=tuple((g["modulo"],tuple(g["matrix"])) for g in action["generators"])
    blocks,stabilizer=_matrix_blocks(root,moves,n,lambda:None)
    cosets=discover_block_cosets(root,blocks,moves,"matrix",None)
    return root,moves,blocks,stabilizer,cosets


def test_captured_maps_and_nontrivial_row_corrections():
    graph=_graph(2,2,[1,0]*2+[0,1]*2,2)
    root,moves,blocks,stabilizer,cosets=_certificate(graph)
    n=4
    # Every captured map is the direct conjugation permutation.
    index={move:i for i,move in enumerate(moves)}
    for (p,q),labels in zip(cosets.maps,cosets.label_maps):
        expected=tuple(index[mod,tuple(a[p[i]*n+p[j]] for i in range(n) for j in range(n))]
                       for mod,a in moves)
        assert labels==expected
    rows=((0,1),(1,0),(0,1),(1,0))
    assert _canonical(rows,blocks)==rows
    hits=tuple(witnesses(cosets,rows,stabilizer))
    assert len(hits)==1 and hits[0][1]
    k,swaps=hits[0]
    p,q=cosets.maps[k]
    image=cosets.image(rows,cosets.maps[k])
    s=correcting_position(rows,image,blocks)
    assert tuple(image[i] for i in s)==rows
    corrected=tuple(p[i] for i in s)
    for i,(mod,a) in enumerate(moves):
        target=cosets.label_maps[k][i]
        for swap in swaps:
            target=stabilizer.anchor_maps[swap][target]
        expected=index[mod,tuple(a[corrected[u]*n+corrected[v]] for u in range(n) for v in range(n))]
        assert target==expected
        x=tuple(v for row in rows for v in row)
        b=moves[target][1]
        left=tuple(GraphDefinition._multiply(a,x,n,2,mod))
        right=tuple(GraphDefinition._multiply(b,x,n,2,mod))
        assert tuple(left[corrected[u]*2+q[v]] for u in range(n) for v in range(2))==right


def test_generating_subset_preserves_full_label_orbits():
    graph=_graph(4,2)
    root,moves,blocks,stabilizer,cosets=_certificate(graph)
    assert cosets.order==24
    # Every block has the same row multiset; all 23 nonidentity cosets stabilize.
    rows=tuple((i%2,) for i in range(8))
    extra=tuple(witnesses(cosets,rows,stabilizer))
    assert len(extra)==23
    reduced=generator_witnesses(cosets,extra,ProofStorage(None))
    assert len(reduced)<len(extra)
    schedule=stabilizer.schedule(stabilizer.pattern(rows))
    def labels(entries):
        return label_representatives(len(moves),schedule,
            additional=tuple((cosets.label_maps[k],tuple(stabilizer.anchor_maps[p] for p in swaps))
                             for k,swaps in entries))
    assert labels(reduced)==labels(extra)


def test_coset_operator_dispatch_exact_layers_and_capacity():
    graph=_graph(3,3)
    cap=comb(6,3)
    direct=RowMultisetLayers.compile(graph,None,limit=cap,coset_operator_orbits=False)
    selected=RowMultisetLayers.compile(graph,None,limit=cap)
    expected=graph.exact_layers(1000)
    assert selected.sizes==direct.sizes==tuple(map(len,expected))
    assert selected.coset_active_from==0
    assert len(selected.block_cosets.label_maps)==6
    assert "operator_grouping" in selected.coset_receipt
    for d,layer in enumerate(expected):
        found=list(selected.iter_layer_states(d))
        assert len(found)==len(layer) and set(found)==set(map(tuple,layer))
