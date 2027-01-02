"""Exact multiset feature coordinates on quotient G-sets."""
from dataclasses import dataclass
from collections import Counter
from math import factorial,prod
from sys import getsizeof
from .intrinsic_quotients import _union_find,_canonical
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class Feature:
    partition: tuple
    rows: tuple
    gathers: tuple

    @property
    def radix(self):return len(self.rows)
    @property
    def width(self):return len(self.rows[0])


def feature_from_quotient(moves,part,storage,add,*,verified_maps=None,pending=None):
    """Finest root coloring invariant under the full point stabilizer."""
    check=storage.check;n=len(part);q=max(part)+1
    if q<=2:return None # even the full multiset permutation orbit cannot exceed q
    maps=list(verified_maps) if verified_maps is not None else []
    if verified_maps is None:
        for m in moves:
            out=[None]*q
            for x,y in enumerate(m):
                add(3);a,b=part[x],part[y]
                if out[a] is None:out[a]=b
                elif out[a]!=b:raise RuntimeError("FEATURE_QUOTIENT_NOT_INVARIANT")
            if len(set(out))!=q:return None
            maps.append(tuple(out))
    # The identity contributes neither a newly reached state nor
    # a nontrivial Schreier residual. Keep its output label below.
    local_identity=tuple(range(n));by=[]
    for m,Q in dict.fromkeys(zip(moves,maps)):
        if m==local_identity:continue
        by.append((m,Q))
    storage.fits(n*(storage.tuple_bytes(q)+6*storage.pointer))
    identity=tuple(range(q));trans={0:identity};todo=[0]
    for x in todo:
        for m,Q in by:
            add(1);y=m[x]
            if y not in trans:
                add(2*q);t=tuple(Q[z] for z in trans[x])
                storage.retain(getsizeof(t)+getsizeof(y)+4*storage.pointer)
                trans[y]=t;todo.append(y)
    if len(todo)!=n:return None
    inverse={}
    for x,t in trans.items():
        add(q);v=[0]*q
        for i,j in enumerate(t):v[j]=i
        inverse[x]=tuple(v);storage.retain(storage.tuple_bytes(q)+3*storage.pointer)
    storage.fits(2*storage.tuple_bytes(q)+q*getsizeof(q))
    parent,find,union=_union_find(q,add)
    for x in todo:
        for m,Q in by:
            add(1);y=m[x];t=trans[x];inv=inverse[y]
            add(2*q);image=tuple(Q[v] for v in t)
            # A tree edge or any exact equal transversal contributes
            # identity to the stabilizer, with no union-find work.
            if image==trans[y]:continue
            for i,v in enumerate(image):
                add(1);union(i,inv[v])
    coloring,_=_canonical(parent,find,q,add)
    # The entire root stabilizer fixes this coloring. All labelled
    # root paths therefore induce exactly the same encoded row.
    storage.fits(n*storage.pointer)
    rows=[];index={};partition=[]
    for x in range(n):
        add(q);row=tuple(coloring[i] for i in inverse[x])
        i=index.get(row)
        if i is None:
            i=len(rows);index[row]=i;rows.append(row)
            storage.retain(getsizeof(row)+getsizeof(i)+4*storage.pointer)
        partition.append(i)
    ambient=factorial(q)
    for k in Counter(coloring).values():ambient//=factorial(k)
    if len(rows)!=ambient or q>=ambient:
        # Keep only an optional witnessed orbit for later coarsening;
        # do not spend any of the legacy finest-chart work on gathers.
        if pending is not None and len(rows)>q:
            try:
                storage.retain(storage.tuple_bytes(len(partition))+storage.tuple_bytes(len(rows))
                               +storage.tuple_bytes(len(maps))+6*storage.pointer)
                pending.append((Feature(tuple(partition),tuple(rows),()),tuple(maps)))
            except (MemoryError,ProofUnavailable):pass
        return None
    gathers=[]
    storage.retain(len(maps)*storage.tuple_bytes(q))
    for Q in maps:
        add(q);v=[0]*q
        for i,j in enumerate(Q):v[j]=i
        gathers.append(tuple(v))
    # Equivariance follows from every Schreier residual preserving
    # the root coloring; all quotient label maps were certified above.
    # Independent all-state replay is retained in regression, not paid
    # twice during the live coordinate compiler.
    feature=Feature(tuple(partition),tuple(rows),tuple(gathers))
    if pending is not None:
        try:
            storage.retain(4*storage.pointer);pending.append((feature,()))
        except (MemoryError,ProofUnavailable):pass
    return feature


def coarsened_features(finest,maps,storage,add):
    """All acquired H-invariant coarsenings with full multiset orbit.

    Every descendant merges blocks of the initial finest coloring;
    its ambient orbit and actual orbit are nonincreasing. Actual
    row catalogs transform directly, no additional group traversal.
    """
    import heapq
    q=finest.width;ncolors=max(finest.rows[0])+1
    start=tuple(range(ncolors));counts=Counter(finest.rows[0])
    todo=[];seen={start}
    def extend(key):
        k=max(key)+1
        for a in range(k):
            for b in range(a+1,k):
                add(len(key))
                canonical={};row=[]
                for c in key:
                    if c==b:c=a
                    if c not in canonical:canonical[c]=len(canonical)
                    row.append(canonical[c])
                row=tuple(row)
                if row in seen:continue
                storage.retain(getsizeof(row)+3*storage.pointer);seen.add(row)
                sizes=Counter()
                for c,v in counts.items():sizes[row[c]]+=v
                add(len(counts))
                ambient=factorial(q)
                for v in sizes.values():ambient//=factorial(v)
                if ambient<=q:continue
                storage.retain(storage.tuple_bytes(2)+storage.pointer)
                heapq.heappush(todo,(-ambient,row))
    gathers=finest.gathers
    extend(start)
    while todo:
        storage.check();neg,key=heapq.heappop(todo);ambient=-neg
        if ambient<=finest.radix:
            storage.fits(finest.radix*(storage.pointer+getsizeof(finest.radix)))
            index={};rows=[];mapping=[]
            for v in finest.rows:
                add(q);out=tuple(key[i] for i in v)
                j=index.get(out)
                if j is None:
                    j=len(rows);storage.retain(getsizeof(out)+getsizeof(j)+4*storage.pointer)
                    index[out]=j;rows.append(out)
                mapping.append(j)
            if len(rows)==ambient:
                add(len(finest.partition));storage.retain(storage.tuple_bytes(len(finest.partition)))
                part=tuple(mapping[i] for i in finest.partition)
                if not gathers:
                    table=[];storage.retain(len(maps)*storage.tuple_bytes(q))
                    for Q in maps:
                        add(q);inv=[0]*q
                        for i,j in enumerate(Q):inv[j]=i
                        table.append(tuple(inv))
                    gathers=tuple(table)
                yield Feature(part,tuple(rows),gathers)
        extend(key)


def _onehot_feature(moves,part,storage,add,*,verified_maps=None):
    q=max(part)+1;gathers=[]
    if verified_maps is not None:
        for Q in verified_maps:
            add(q);inv=[0]*q
            for x,y in enumerate(Q):inv[y]=x
            gathers.append(tuple(inv))
    else:
        for m in moves:
            inv=[None]*q
            for x,y in enumerate(m):
                add(3);a,b=part[x],part[y]
                if inv[b] not in (None,a):raise RuntimeError("FEATURE_ONEHOT_QUOTIENT")
                inv[b]=a
            if any(x is None for x in inv):raise RuntimeError("FEATURE_ONEHOT_TOTALITY")
            gathers.append(tuple(inv))
    add(q*q);storage.retain(q*(storage.tuple_bytes(q)+storage.pointer))
    rows=tuple(tuple(int(i==j) for j in range(q)) for i in range(q))
    return Feature(part,rows,tuple(gathers))


@dataclass(frozen=True)
class LocalFeatures:
    factors: tuple
    lookup: dict
    work: int

    @property
    def width(self):return sum(f.width for f in self.factors)
    @property
    def radices(self):return tuple(f.radix for f in self.factors)

    def encode(self,x):return tuple(f.partition[x] for f in self.factors)
    def decode(self,codes):return self.lookup.get(tuple(codes))


def compile_local_features(moves,chart,storage,*,lease,receipt=None,coarsen=False,continuation=None):
    """Compare exact acquired feature factors by full Cartesian root intersections."""
    if chart.source_moves!=moves:raise ValueError("FEATURE_CHART_SOURCE")
    partitions=chart.partitions;verified_moves=chart.moves
    n=len(moves[0]);check=storage.check;work=0;reserved=0;deferred=False
    extra_final=lambda chosen:0
    def add(k):
        nonlocal work
        check()
        if work+k+reserved>lease:raise ProofUnavailable("FEATURE_WORK_LEASE")
        work+=k
    factors=[];masks=[];fine_orbits=[];dp={(1<<n)-1:(0,())};best=(sum(max(p)+1 for p in partitions),())
    def register(f):
        nonlocal best,reserved
        if f is None:return
        mask=0
        for x,v in enumerate(f.partition):
            add(1)
            if v==0:mask|=1<<x
        if mask.bit_count()*f.radix!=n:raise RuntimeError("FEATURE_ROOT_CLASS")
        storage.retain(getsizeof(mask)+storage.tuple_bytes(len(f.partition))+3*storage.pointer)
        i=len(factors);factors.append(f);masks.append(mask)
        storage.fits(len(dp)*(storage.tuple_bytes(2)+storage.pointer))
        for p,(cost,path) in tuple(dp.items()):
            add(1);both=p&mask
            if not both or both.bit_count()*f.radix!=p.bit_count():continue
            value=cost+f.width,path+(i,)
            old=dp.get(both)
            if old is None or value[0]<old[0]:
                storage.retain(getsizeof(both)+getsizeof(value)+storage.tuple_bytes(len(value[1]))+3*storage.pointer)
                if both==1 and value[0]<best[0]:
                    final=n*len(value[1])+extra_final(tuple(factors[j] for j in value[1]))
                    if work+final<=lease:best=value;reserved=final;dp[both]=value
                elif both!=1:dp[both]=value
    def report():
        if receipt is not None:receipt.update(work=work,deferred=deferred)

    def materialize():
        nonlocal reserved,deferred
        if not best[1]:return None
        try:
            reserved=0;selected=tuple(factors[i] for i in best[1]);lookup={}
            for x in range(n):
                add(len(selected));code=tuple(f.partition[x] for f in selected)
                if code in lookup:raise RuntimeError("FEATURE_PRODUCT_NOT_INJECTIVE")
                storage.retain(getsizeof(code)+getsizeof(x)+4*storage.pointer);lookup[code]=x
            if prod(f.radix for f in selected)!=n:raise RuntimeError("FEATURE_PRODUCT_CARDINALITY")
            return LocalFeatures(selected,lookup,work)
        except (MemoryError,ProofUnavailable):
            deferred=True;return None

    def resume(prior,additional_lease,*,wrapper_delta=lambda chosen:0):
        """Spend only genuinely uncommitted shared work after baseline."""
        nonlocal lease,reserved,extra_final,deferred
        start=work;lease=work+additional_lease;reserved=0
        extra_final=wrapper_delta
        initial_width=prior.width if prior is not None else sum(max(p)+1 for p in partitions)
        def min_width(domain):
            width=0;capacity=1
            while capacity<domain:width+=1;capacity*=width
            return width
        lower=min_width(n)
        # Even granting each proposed feature its maximum witnessed
        # image and arbitrary independent complementary factors, a
        # total physical width below this bound is impossible.
        order=sorted(enumerate(fine_orbits),
                    key=lambda x:(x[1][0].width+min_width((n+x[1][0].radix-1)//x[1][0].radix),
                                  x[1][0].width,x[0]))
        try:
            for _,(fine,maps) in order:
                optimistic=fine.width+min_width((n+fine.radix-1)//fine.radix)
                if best[0]<=lower or optimistic>=best[0]:break
                for feature in coarsened_features(fine,maps,storage,add):
                    register(feature)
                    if best[0]<=lower:break
                storage.refresh()
        except (MemoryError,ProofUnavailable):deferred=True
        result=prior
        if best[0]<initial_width:
            result=materialize() or prior
        report()
        return result,work-start

    try:
        for i,p in enumerate(partitions):
            Q=tuple(m[i] for m in verified_moves) if verified_moves is not None else None
            register(_onehot_feature(moves,p,storage,add,verified_maps=Q))
            register(feature_from_quotient(moves,p,storage,add,verified_maps=Q,
                            pending=fine_orbits if coarsen else None))
            storage.refresh()
    except (MemoryError,ProofUnavailable):deferred=True
    baseline=materialize()
    report()
    if not coarsen:return baseline
    if continuation is not None:
        # The owning portfolio first obtains every baseline. Keep
        # exact root intersections and witnessed orbits, not replays.
        if fine_orbits:
            width=baseline.width if baseline is not None else sum(max(p)+1 for p in partitions)
            lower=0;capacity=1
            while capacity<n:lower+=1;capacity*=lower
            if width>lower:
                continuation.update(resume=resume,potential=width-lower)
        return baseline
    result,_=resume(baseline,lease-work)
    return result
