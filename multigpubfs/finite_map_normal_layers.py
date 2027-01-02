"""Normal-form full layers for finite local maps with commuting conjugates."""
from collections import Counter,deque
from dataclasses import dataclass
from math import lcm,prod
from sys import getsizeof

from .modular_affine_normal_layers import ModularNormalLayers,_normalize,assemble_macro_histograms
from .structural_storage import ProofStorage,ProofProgress,optional_proof


def _inverse(p):
    out=[None]*len(p)
    for i,x in enumerate(p):
        if not 0<=x<len(p) or out[x] is not None:return None
        out[x]=i
    return tuple(out)


def _compose(a,b):return tuple(a[i] for i in b)


def _distance(n,operators,check):
    distances=[None]*n;distances[0]=0;queue=deque([0])
    while queue:
        check();x=queue.popleft()
        for op in operators:
            y=op[x]
            if distances[y] is None:distances[y]=distances[x]+1;queue.append(y)
    return tuple(distances)


def _order(p,check):
    visited=set();order=1
    for x in range(len(p)):
        check()
        if x in visited:continue
        y=x;n=0
        while y not in visited:visited.add(y);n+=1;y=p[y]
        order=lcm(order,n)
    return order


def _group_upper(shared,sizes,lower,check):
    if len(shared)==1:return lcm(*(_order(p,check) for p in shared[0]))
    signatures=set();upper=1
    for i,n in enumerate(sizes):
        check();signature=tuple(g[i] for g in shared)
        if signature in signatures:continue
        signatures.add(signature)
        # Each actual shared map preserves its joint orbit partition.
        # Identical labelled factor actions induce identical group words.
        parent=list(range(n))
        def root(j):
            while parent[j]!=j:parent[j]=parent[parent[j]];j=parent[j]
            return j
        for g in signature:
            for x,y in enumerate(g):parent[root(x)]=root(y)
        counts=Counter(root(j) for j in range(n))
        for d in counts.values():
            for k in range(2,d+1):
                check();upper*=k
                if upper>=lower:return None
    return upper


@dataclass(frozen=True)
class _FiniteRows:
    rows:tuple
    @property
    def divisors(self):return (1,)*len(self.rows)
    def decode(self,codes):
        return [v for i,x in enumerate(codes) for v in self.rows[i][x]]


@dataclass(frozen=True)
class FiniteMapNormalLayers(ModularNormalLayers):
    backend="analytic_finite_map_normal_layers"
    enumerated_states=0
    @property
    def profile_count(self):return self.facts["macro_states"]
    @property
    def profile_distance_upper_bound(self):return len(self.sizes)-1


@optional_proof
def compile_finite_map_normal_layers(rows,private,shared,check):
    storage=ProofStorage(check);check=storage.check;sizes=tuple(map(len,rows))
    if not shared or not any(private):return None
    identities=tuple(tuple(range(n)) for n in sizes)
    private=tuple(tuple(sorted(set(p))) for p in private);shared=tuple(sorted(set(shared)))
    inverses=[]
    for g in shared:
        check();inv=tuple(_inverse(p) for p in g)
        if None in inv:return None
        inverses.append(inv)
    storage.fits(sum(sizes)*(storage.pointer+getsizeof(0)))
    literal=tuple(_distance(n,p,check) for n,p in zip(sizes,private))
    lower=prod(sum(v is not None for v in d) for d in literal)
    if sum(sizes)>=lower:return None
    upper=_group_upper(shared,sizes,lower,check)
    if upper is None or upper>=lower:return None
    # Acquire group maps and all conjugate catalogues once. Pairwise
    # commutation is checked on actual finite local state sets, not
    # assumed from a source graph family or from literal maps alone.
    group={};pending=deque([identities]);seen={identities};known=[set() for _ in sizes];cats=set()
    progress=ProofProgress(check)
    while pending:
        check();T=pending.popleft();local=[]
        for i,(t,ops) in enumerate(zip(T,private)):
            ti=_inverse(t);c=frozenset(_compose(t,_compose(p,ti)) for p in ops)
            for p in c-known[i]:
                check()
                if any(any(p[v[x]]!=v[p[x]] for x in range(len(p))) for v in known[i]):return None
                storage.retain(getsizeof(p)+len(p)*getsizeof(0)+4*storage.pointer)
                known[i].add(p)
            storage.retain(getsizeof(c)+len(c)*storage.pointer)
            local.append(c)
        catalogue=tuple(local)
        if catalogue not in cats:storage.retain(getsizeof(catalogue)+len(catalogue)*storage.pointer)
        cats.add(catalogue);group[T]=catalogue
        for inv in inverses:
            child=tuple(_compose(t,p) for t,p in zip(T,inv))
            if child in seen:continue
            storage.retain(getsizeof(child)+sum(getsizeof(v)+len(v)*getsizeof(0) for v in child)+4*storage.pointer)
            seen.add(child);pending.append(child)
            if len(seen)>upper:raise RuntimeError("FINITE_MAP_GROUP_BOUND")
        progress.advance(len(inverses),len(pending)*len(inverses))
    if len(shared)==1:macro_upper=2*upper
    else:
        if len(cats)-1>=lower.bit_length():return None
        macro_upper=len(group)*(1<<(len(cats)-1))
    if macro_upper>=lower:return None
    root=(identities,group[identities]);depths={root:0};pending=deque([root])
    while pending:
        check();T,U=state=pending.popleft();h=depths[state]
        for inv in inverses:
            t=tuple(_compose(a,b) for a,b in zip(T,inv));u=tuple(a|b for a,b in zip(U,group[t]))
            child=t,u
            if child not in depths:
                storage.retain(getsizeof(child)+sum(getsizeof(v)+len(v)*storage.pointer for v in u)+5*storage.pointer)
                depths[child]=h+1;pending.append(child)
                if len(depths)>macro_upper:raise RuntimeError("FINITE_MAP_MACRO_BOUND")
    macros=tuple(depths);costs=tuple(depths[x] for x in macros)
    entries=[];hists=[]
    for i,n in enumerate(sizes):
        check();metrics={frozenset(private[i]):literal[i]};groups={}
        for t,u in macros:
            if u[i] not in metrics:
                storage.retain(storage.tuple_bytes(n)+n*getsizeof(0))
                metrics[u[i]]=_distance(n,u[i],check)
        for x in range(n):
            check();norm=_normalize(tuple(metrics[u[i]][t[i][x]] for t,u in macros))
            if norm is None:continue
            rel,base=norm;key=rel,base
            if key not in groups:storage.retain(getsizeof(rel)+getsizeof(key)+4*storage.pointer);groups[key]=[]
            storage.retain(storage.tuple_bytes(1)+storage.pointer);groups[key].append((x,))
        e=tuple((rel,base,tuple(local)) for (rel,base),local in groups.items())
        hist={}
        for rel,base,local in e:hist.setdefault(rel,Counter())[base]=len(local)
        entries.append(e);hists.append(hist)
    result=assemble_macro_histograms(entries,hists,costs,lower,prod(sizes),storage)
    if result is None:return None
    entries,suffix,costs,layers,facts=result
    facts.update(macro_states=len(macros),macro_upper=macro_upper,shared_group_elements=len(group),
                 conjugate_catalogues=len(cats),literal_private_reachable_lower=lower)
    return FiniteMapNormalLayers(_FiniteRows(tuple(rows)),tuple((i,) for i in range(len(rows))),
                                 entries,suffix,costs,layers,facts)
