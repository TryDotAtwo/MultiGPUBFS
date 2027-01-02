"""Fuse genuinely correlated finite factors by exact projected root orbits.

Unlike functional dependency, neither coordinate need determine the
other. The fused local state is a lossless actual pair coordinate.
"""
from dataclasses import dataclass
from itertools import combinations
from sys import getsizeof
from math import prod
from .structural_storage import ProofUnavailable
from .factor_dependencies import _classes


@dataclass
class Fusion:
    original_rows: tuple
    groups: tuple
    states: tuple
    index: tuple
    rows: tuple
    moves: tuple
    facts: dict

    def project_target(self,codes):
        output=[]
        for group,table in zip(self.groups,self.index):
            s=tuple(codes[i] for i in group)
            code=table.get(s) if table is not None else s[0]
            if code is None:return None
            output.append(code)
        return tuple(output)

    def physical_rows(self,storage):
        out=[]
        for group,states in zip(self.groups,self.states):
            if states is None:
                out.append(self.original_rows[group[0]]);continue
            width=sum(len(self.original_rows[f][0]) for f in group)
            storage.retain(len(states)*(storage.tuple_bytes(width)+storage.pointer))
            out.append(tuple(tuple(v for f,i in zip(group,x) for v in self.original_rows[f][i])
                             for x in states))
        return tuple(out)

    def decode(self,codes):
        original=[None]*len(self.original_rows)
        for group,states,code in zip(self.groups,self.states,codes):
            value=states[code] if states is not None else (code,)
            for f,i in zip(group,value):original[f]=i
        return tuple(v for r,i in zip(self.original_rows,original) for v in r[i])


def _pair_orbit(rows,moves,i,j,storage,add):
    check=storage.check
    by_pair={}
    for g,m in enumerate(moves):
        check();add(1);by_pair.setdefault((m[i],m[j]),[]).append(g)
    programs=tuple(by_pair);root=(0,0)
    states=[root];index={root:0};edges=[[] for _ in programs]
    for x,y in states:
        check()
        for k,(A,B) in enumerate(programs):
            check();add(2);z=A[x],B[y]
            v=index.get(z)
            if v is None:
                v=len(states);index[z]=v;states.append(z)
                storage.retain(getsizeof(z)+getsizeof(v)+3*storage.pointer)
            edges[k].append(v);storage.retain(storage.pointer)
        storage.refresh()
    # All original label programs are retained, even equal maps.
    maps=[None]*len(moves)
    for ids,edge in zip(by_pair.values(),edges):
        row=tuple(edge);storage.retain(getsizeof(row))
        for g in ids:maps[g]=row
    return tuple(states),index,tuple(maps)


def fuse_factors(rows,moves,storage,*,dominance_only=False):
    check=storage.check;rows=tuple(rows);moves=tuple(moves)
    f=len(rows);g=len(moves)
    if f<2 or not g:return None
    try:
        # Exact local map-class partitions determine proposals, not
        # graph names or a guessed distribution of correlations.
        signatures={};classes=[];input_reads=0
        for i,r in enumerate(rows):
            check();maps=tuple(m[i] for m in moves)
            _,by=_classes(maps)
            classes.append(by);signatures.setdefault(by,[]).append(i)
            input_reads+=len(r)*g
        lease=max(input_reads,sum(len(r)*len(r[0])*len({m[i] for m in moves})
                                  for i,r in enumerate(rows)))
        # A complete pair transition reads both source coordinates.
        lease*=2
        work=0;trials=0;full=0;deferred=False;equal_trials=0
        actual_pairs=[];used=set()
        def add(n):
            nonlocal work
            if work+n>lease:raise ProofUnavailable("FACTOR_FUSION_WORK_LEASE")
            work+=n
        def attempt(i,j,equal):
            nonlocal trials,full,deferred,equal_trials
            check()
            if i in used or j in used:return
            # Number of actual joint action classes, without scanning
            # full product states or assuming independence.
            classes_joint=set()
            for l in range(g):
                check();add(1);classes_joint.add(classes[i][l]&classes[j][l])
            capacity=len(rows[i])*len(rows[j])
            upper=g+2*capacity*len(classes_joint)
            if upper>lease-work:
                deferred=True;return
            trials+=1;equal_trials+=int(equal)
            states,index,maps=_pair_orbit(rows,moves,i,j,storage,add)
            if len(states)==capacity:
                full+=1;return
            # For the early proposal require actual reduction of both
            # Cartesian capacity and stored distinct local-map entries.
            # Equal label partitions make the joint class count equal
            # to each source's class count, so this is a strict local
            # storage dominance, not an assumed BFS runtime gain.
            if dominance_only and len(states)>=len(rows[i])+len(rows[j]):return
            actual_pairs.append((i,j,states,index,maps,capacity))
            used.update((i,j))
        # Exact identical partitions are a cheap candidate ordering.
        # Then other pairs may be tried within the same overall lease.
        try:
            for group in signatures.values():
                for i,j in combinations(group,2):attempt(i,j,True)
            if not dominance_only:
                for i,j in combinations(range(f),2):
                    if classes[i]!=classes[j]:attempt(i,j,False)
        except ProofUnavailable:deferred=True
        if not actual_pairs:return None
        owned={i:(i,j,states,index,maps) for i,j,states,index,maps,_ in actual_pairs}
        groups=[];states=[];indices=[];local=[]
        for i in range(f):
            check()
            if i in owned:
                a,b,ss,index,maps=owned[i]
                groups.append((a,b));states.append(ss);indices.append(index);local.append(maps)
            elif i not in used:
                groups.append((i,));states.append(None);indices.append(None)
                local.append(tuple(m[i] for m in moves))
        sizes=tuple(len(s) if s is not None else len(rows[group[0]])
                    for group,s in zip(groups,states))
        storage.retain(sum(n*(storage.tuple_bytes(1)+getsizeof(n)+storage.pointer) for n in sizes))
        coded=tuple(tuple((i,) for i in range(n)) for n in sizes)
        reduced=tuple(zip(*local))
        reduced_capacity=prod(sizes);original_capacity=prod(map(len,rows))
        if reduced_capacity>=original_capacity:raise RuntimeError("FACTOR_FUSION_CAPACITY")
        facts=dict(factor_fusion_original_factors=f,factor_fusion_retained_factors=len(groups),
                   factor_fusion_dominance_only=dominance_only,
                   factor_fusion_pairs=[{"factors":[i,j],"ambient":cap,"actual":len(ss)}
                                        for i,j,ss,_,_,cap in actual_pairs],
                   factor_fusion_input_reads=input_reads,factor_fusion_work=work,
                   factor_fusion_work_lease=lease,factor_fusion_pair_trials=trials,
                   factor_fusion_equal_partition_trials=equal_trials,
                   factor_fusion_full_pairs=full,factor_fusion_deferred=deferred,
                   factor_fusion_original_capacity=original_capacity,
                   factor_fusion_reduced_capacity=reduced_capacity)
        return Fusion(rows,tuple(groups),tuple(states),tuple(indices),coded,reduced,facts)
    except (ProofUnavailable,MemoryError):return None


class DecodedFusionLayers:
    def __init__(self,fusion,plan):
        self.fusion=fusion;self.plan=plan
        self.cross_orbit=dict(getattr(plan,"cross_orbit",{}) or {})
        self.cross_orbit.update(fusion.facts)
    def __getattr__(self,name):
        if name=="archive_blocks":raise AttributeError(name)
        return getattr(self.plan,name)
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for codes in self.plan.iter_layer_states(depth):yield self.fusion.decode(codes)
