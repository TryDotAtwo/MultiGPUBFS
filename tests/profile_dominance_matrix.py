import os,sys
from tempfile import TemporaryDirectory
from test_profile_dominance import controls
from multigpubfs import GraphDefinition,open_session
from multigpubfs.matrix_coupled_layers import compile_coupled_matrix_layers
from time import monotonic
from math import prod,factorial
from collections import deque,Counter
# This control was selected after the independent 200-case comparison
# for illustrating scalability, not for a decision rule.
d,p,s=list(controls(20270102))[143]

def independent_quotient_histogram(k):
    # Symmetric replicas of each local factor: a quotient state is its
    # multiplicity vector. Root and all labelled *sets* are invariant
    # under independent permutations of replicas. Every private step
    # changes one occupied value, every shared step pushes all counts.
    root=tuple((k,)+(0,)*(n-1) for n in d)
    layers={root:0};q=deque([root]);counts=Counter()
    while q:
        v=q.popleft();depth=layers[v]
        counts[depth]+=prod(factorial(k)//prod(factorial(x) for x in row) for row in v)
        nxt=[]
        for i,maps in enumerate(p):
            for m in maps:
                for value,c in enumerate(v[i]):
                    if not c:continue
                    row=list(v[i]);row[value]-=1;row[m[value]]+=1
                    nxt.append(v[:i]+(tuple(row),)+v[i+1:])
        for shared in s:
            result=[]
            for row,m in zip(v,shared):
                new=[0]*len(row)
                for value,c in enumerate(row):new[m[value]]+=c
                result.append(tuple(new))
            nxt.append(tuple(result))
        for w in nxt:
            if w not in layers:layers[w]=depth+1;q.append(w)
    return tuple(counts[i] for i in range(max(counts)+1)),len(layers)

def build_graph(k):
    dims=d*k;private=p*k;shared=[m*k for m in s]
    base=[];n=sum(dims);at=0
    for m in dims:base.append(at);at+=m
    identity=[int(i==j) for i in range(n) for j in range(n)]
    def matrix(maps):
        a=[0]*(n*n)
        for start,m in zip(base,maps):
            for i,v in enumerate(m):a[(start+v)*n+start+i]=1
        return a,0
    acts=[]
    ids=[tuple(range(m)) for m in dims]
    for i,maps in enumerate(private):
        for m in maps:acts.append(matrix(ids[:i]+[m]+ids[i+1:]))
    acts.extend(matrix(m) for m in shared)
    g=GraphDefinition.matrix(n,1,acts,[int(i in base) for i in range(n)])
    return g,prod(dims)


if __name__=="__main__":
  for k in tuple(map(int,sys.argv[1:])) if len(sys.argv)>1 else (1,2,4,8):
    g,ambient=build_graph(k)
    t=monotonic();plan=compile_coupled_matrix_layers(g)
    if plan is None:print(k,'declined',flush=True);continue
    print(k,'actual matrix',g.state_elements,ambient,plan.domain,plan.profile_count,monotonic()-t,flush=True)
    if k<=2:assert plan.layer_sizes()==tuple(map(len,g.exact_layers(plan.domain)))
    hist,quotient_count=independent_quotient_histogram(k)
    assert hist==plan.layer_sizes()
    print("independent multiplicity quotient",quotient_count,flush=True)
    if k>=4:
        with TemporaryDirectory() as out:
            t=monotonic()
            with open_session(gpus=1,output_root=out) as session:r=session.bfs(g)
            print('API',r.execution_backend,sum(r.layer_sizes),len(r.layer_sizes),monotonic()-t, {k:v for k,v in r.report.items() if k.startswith('coupled_matrix_group_profile_')},flush=True)
            assert tuple(r.layer_sizes)==plan.layer_sizes()
