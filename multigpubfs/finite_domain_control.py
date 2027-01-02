"""Exact independent coordinate controllability in a closed finite box.

Only local tables and their joint images are examined. A certificate is
a lower bound on the rooted orbit; incompleteness is never exclusion.
"""
from itertools import product
from math import prod
from collections import deque
from sys import getsizeof

from .structural_storage import optional_proof

@optional_proof
def certify_control(domains, rules, tables, by_target, lease, generators):
    return _control(domains, rules, tables, by_target, lease, generators)

def _control(domains,rules,tables,by_target,lease,generators):
    lease.storage.fits((len(domains)+generators)*8*lease.storage.pointer)
    variable={i for i,d in enumerate(domains) if len(d)>1}
    touched=[set() for _ in range(generators)];essential={}
    for i in sorted(variable):
        for key in by_target[i]:
            label,target,sources,_,_=rules[key];table=tables[key]
            pos=sources.index(i) if i in sources else None
            if pos is not None:
                identity=True
                for point,value in table.items():
                    lease.charge()
                    if value!=point[pos]:identity=False;break
                if identity:continue
            lease.retain(8*lease.storage.pointer)
            touched[label].add(i)
            dep=set()
            for j,source in enumerate(sources):
                lease.charge()
                if source not in variable:continue
                for point,value in table.items():
                    lease.charge()
                    if value!=table[point[:j]+(0,)+point[j+1:]]:
                        dep.add(source);break
            lease.storage.retain(getsizeof(dep)+getsizeof((label,i))+4*lease.storage.pointer)
            essential[label,i]=dep
    def outcome(label,i,assignment):
        key=by_target[i][label];sources=rules[key][2]
        return tables[key][tuple(assignment.get(j,0) for j in sources)]
    unary={}
    for label,support in enumerate(touched):
        if len(support)==1:
            i=next(iter(support))
            if essential[label,i]<={i}:unary.setdefault(i,[]).append(label)
    controlled=set();initial=[]
    for i,labels in unary.items():
        n=len(domains[i]);lease.storage.fits((2*n+2*n*len(labels))*8*lease.storage.pointer);out=[[] for _ in range(n)];back=[[] for _ in range(n)]
        for label in labels:
            for v in range(n):
                lease.charge();w=outcome(label,i,{i:v});out[v].append(w);back[w].append(v)
        def reachable(edges):
            seen={0};queue=deque([0])
            while queue:
                for v in edges[queue.popleft()]:
                    lease.charge()
                    if v not in seen:seen.add(v);queue.append(v)
            return len(seen)==n
        if reachable(out) and reachable(back):
            controlled.add(i);initial.append([i,labels])
    # Each unary digraph is strongly connected; a shortest path never
    # repeats vertices. Composition gives a uniform directed diameter
    # bound for the controlled fibre, preserving the exterior.
    diameter=sum(len(domains[i])-1 for i in controlled)
    steps=[]
    while controlled!=variable:
        found=False
        for label,support in enumerate(touched):
            lease.charge(1+len(support))
            new=support-controlled
            if not new or any(not essential[label,i]<=controlled for i in new):continue
            # connected components of target outputs sharing a source
            groups=[]
            for i in sorted(new):
                src=set(essential[label,i]);targets={i}
                rest=[]
                for a,b in groups:
                    lease.charge(1+len(b)+len(src))
                    if src&b:src|=b;targets|=a
                    else:rest.append((a,b))
                rest.append((targets,src));groups=rest
            good=True;receipt=[]
            for targets,sources in groups:
                targets=sorted(targets);sources=sorted(sources)
                need=prod(len(domains[i]) for i in targets)
                possible=prod(len(domains[i]) for i in sources)
                if possible<need:good=False;break
                image=set()
                for vals in product(*(range(len(domains[i])) for i in sources)):
                    lease.charge(1+len(targets)+len(sources));assignment=dict(zip(sources,vals))
                    point=tuple(outcome(label,i,assignment) for i in targets)
                    if point not in image:
                        lease.storage.fits(getsizeof(image)+4*(len(image)+1)* (getsizeof(point)+2*lease.storage.pointer))
                        image.add(point)
                    if len(image)==need:break
                if len(image)!=need:good=False;break
                receipt.append([targets,sources,need])
            if good:
                controlled|=new;steps.append([label,sorted(new),receipt])
                diameter=2*diameter+1
                found=True;break
        if not found:break
    return dict(lower_bound=prod(len(domains[i]) for i in controlled), unary=initial,promotions=steps, fibre_diameter_bound=diameter)

