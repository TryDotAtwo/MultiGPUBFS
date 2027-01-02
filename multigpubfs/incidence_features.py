"""Exact incidence features from witnessed invariant orbital set systems."""
from math import comb
from sys import getsizeof
from .intrinsic_features import Feature
from .structural_storage import ProofUnavailable

def bits(x):
    while x:
        b=x&-x;x^=b;yield b.bit_length()-1

def compile_incidence(moves,storage,*,lease,limit=None,receipt=None):
    """Find a strict-width exact binary incidence chart.

    Candidate sets are obtained from actual invariant unordered-pair
    orbitals, not supplied graph names or assumed association schemes.
    A declined probe is not a proof that no incidence chart exists.
    """
    moves=tuple(moves)
    if not moves or len(moves[0])<=1:return None
    n=len(moves[0]);remaining=lease;work=0
    limit=n if limit is None else min(n,limit)
    def add(k):
        nonlocal remaining,work
        storage.check()
        if k>remaining:raise ProofUnavailable("INCIDENCE_LEASE")
        remaining-=k;work+=k
    dm=tuple(dict.fromkeys(moves));ident=tuple(range(n))
    best=None;relations=seeds=declined=0;deferred=False
    arithmetic={}
    def possible_sizes():
        # For k<=q/2, binomial(q,k) strictly increases in q.
        # k>=2 needs 2k positions and C(2k,k)>=2^k; only
        # logarithmically many k can have C(q,k)==n.
        for k in range(2,n.bit_length()+1):
            add(1)
            if 2*k>=limit or comb(2*k,k)>n:break
            lo,hi=2*k,limit-1
            while lo<hi:
                add(1);mid=(lo+hi)//2
                if comb(mid,k)<n:lo=mid+1
                else:hi=mid
            add(1)
            if comb(lo,k)!=n:continue
            for mass in (k,lo-k):
                if n*mass%lo:continue
                size=n*mass//lo
                arithmetic.setdefault(size,[]).append(lo)
        for s in arithmetic:arithmetic[s].sort()
    try:
        possible_sizes()
        if not arithmetic:return None
        lower=min(q for qs in arithmetic.values() for q in qs)
        for m in dm:
            add(len(m));storage.fits(n*storage.pointer*4)
            if len(m)!=n or len(set(m))!=n or any(not 0<=x<n for x in m):return None
        active=tuple(m for m in dm if m!=ident)
        reached={0};todo=[0]
        for x in todo:
            for m in active:
                add(1);y=m[x]
                if y not in reached:reached.add(y);todo.append(y)
        if len(reached)!=n:return None
        storage.fits(n*(storage.pointer+getsizeof(1<<n)))
        unseen=((1<<n)-1)^1;graphs=set();root_seeds=set()
        def orbit_seed(seed):
            nonlocal best,seeds,declined,limit
            if limit<=lower or seed in root_seeds or not seed or seed==(1<<n)-1:return
            size=seed.bit_count();targets=[q for q in arithmetic.get(size,()) if q<limit]
            if not targets:return
            storage.retain(getsizeof(seed)+3*storage.pointer);root_seeds.add(seed);seeds+=1
            # A seed's full orbit has constant set size. Membership
            # gives equivariant rows on the original local states.
            idx={seed:0};sets=[seed];table=[]
            cap=max(targets)
            for S in sets:
                successors=[]
                for m in active:
                    add(1+size);T=0
                    for x in bits(S):T|=1<<m[x]
                    i=idx.get(T)
                    if i is None:
                        if len(sets)+1>cap:
                            declined+=1;return
                        storage.retain(getsizeof(T)+4*storage.pointer)
                        i=len(sets);idx[T]=i;sets.append(T)
                    successors.append(i)
                storage.retain(storage.tuple_bytes(len(successors)))
                table.append(tuple(successors))
            q=len(sets)
            if q not in targets:return
            # Row sum by orbit incidence double counting.
            mass=q*size
            if mass%n or comb(q,mass//n)!=n:return
            # Full binary ambient cardinality plus witnessed injection.
            rows=[];ids={}
            for x in range(n):
                add(q);r=tuple(int(S>>x&1) for S in sets)
                if r in ids:return
                storage.retain(getsizeof(r)+4*storage.pointer)
                ids[r]=x;rows.append(r)
            gather=[];index={m:i for i,m in enumerate(active)}
            for m in moves:
                add(q);inv=list(range(q))
                if m!=ident:
                    i=index[m]
                    for x,t in enumerate(table):inv[t[i]]=x
                storage.retain(storage.tuple_bytes(q));gather.append(tuple(inv))
            best=Feature(tuple(range(n)),tuple(rows),tuple(gather));limit=q
        def relation(adj,first):
            nonlocal relations
            if adj[0] in graphs:return
            storage.retain(getsizeof(adj[0])+3*storage.pointer);graphs.add(adj[0]);relations+=1
            if not adj[0]:return
            edge=(1|1<<first)
            # Closed neighborhoods are equivariant seeds; if they
            # have n distinct images they decline at the width bound.
            orbit_seed(adj[0]|1)
            if limit<=lower:return
            common=adj[0]&adj[first]
            rest=common
            while rest and limit>lower:
                part=rest&-rest;todo=part
                while todo:
                    z=todo&-todo;todo^=z;v=z.bit_length()-1;add(1)
                    new=adj[v]&rest&~part;part|=new;todo|=new
                rest&=~part
                # A complete common-neighbor component is a clique
                # extending the known edge; test the actual orbit.
                complete=True
                for v in bits(part):
                    add(1)
                    if (part^(1<<v))&~adj[v]:complete=False;break
                if complete:
                    orbit_seed(edge|part)
                else:
                    # Deterministic clique seeded by each actual
                    # component vertex; no global optimality claim.
                    for u in bits(part):
                        candidate=1<<u;possible=part&adj[u]
                        while possible:
                            z=possible&-possible;v=z.bit_length()-1
                            add(1);candidate|=z;possible&=adj[v]
                        orbit_seed(edge|candidate)
        while unseen and limit>lower:
            y=(unseen&-unseen).bit_length()-1
            # Diagonal unordered-pair orbital, not a Cayley edge
            # heuristic. Entire relation is invariant by construction.
            storage.fits(n*(storage.pointer+getsizeof(1<<n)))
            root=(0,y);found={root};pairs=[root];adj=[0]*n
            for a,b in pairs:
                add(1);adj[a]|=1<<b;adj[b]|=1<<a
                for m in active:
                    add(2);u,v=m[a],m[b]
                    if u>v:u,v=v,u
                    p=(u,v)
                    if p not in found:
                        storage.retain(storage.tuple_bytes(2)+3*storage.pointer)
                        found.add(p);pairs.append(p)
            unseen&=~adj[0]
            relation(adj,y)
            if limit<=lower:break
            add(n);comp=[((1<<n)-1)^(1<<x)^a for x,a in enumerate(adj)]
            if comp[0]:relation(comp,(comp[0]&-comp[0]).bit_length()-1)
            storage.refresh()
    except (ProofUnavailable,MemoryError):deferred=True
    finally:
        if receipt is not None:receipt.update(work=work,relations=relations,seeds=seeds,declined=declined,arithmetic=arithmetic,deferred=deferred)
    return best
