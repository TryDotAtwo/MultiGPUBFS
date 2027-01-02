"""Exact reversible local tuple-orbit certificates.

Schreier generators act on tagged disjoint local domains. After fixing a
root point, restrict its full stabilizer to the remaining factors.
Shared local permutation IDs intern exact equal maps and cache proven
products. The result is membership/cardinality, never shortest distance.
"""
from dataclasses import dataclass
from collections import deque
from math import prod
from sys import getsizeof
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class TupleOrbitCertificate:
    sizes: tuple
    inverses: tuple
    forwards: tuple
    maps: tuple
    conditional_orbit_sizes: tuple
    direct_split_levels: tuple
    work: int

    @property
    def cardinality(self):return prod(self.conditional_orbit_sizes)

    def contains(self,codes,check=None):
        if len(codes)!=len(self.sizes) or any(not 0<=x<n for x,n in zip(codes,self.sizes)):
            return False
        tail=tuple(codes)
        for level in self.inverses:
            if check is not None:check()
            inverse=level.get(tail[0])
            if inverse is None:return False
            tail=tuple(self.maps[m][x] for m,x in zip(inverse,tail[1:]))
        return True


class _Algebra:
    def __init__(self,storage,add):
        self.storage=storage;self.add=add
        self.maps=[];self.index={};self.identities={};self.ids=set()
        self.products={};self.inverses={}
    def intern(self,m):
        old=self.index.get(m)
        if old is not None:return old
        i=len(self.maps);self.storage.retain(getsizeof(m)+getsizeof(i)+4*self.storage.pointer)
        self.maps.append(m);self.index[m]=i
        return i
    def identity(self,n):
        i=self.identities.get(n)
        if i is None:
            self.add(n);self.storage.fits(self.storage.tuple_bytes(n)+n*getsizeof(n))
            i=self.intern(tuple(range(n)));self.identities[n]=i;self.ids.add(i)
            self.inverses[i]=i
        return i
    def mul(self,a,b):
        self.add(1)
        if a in self.ids:return b
        if b in self.ids:return a
        key=a,b;old=self.products.get(key)
        if old is not None:return old
        A,B=self.maps[a],self.maps[b];self.add(2*len(B))
        self.storage.fits(self.storage.tuple_bytes(len(B)))
        out=self.intern(tuple(A[x] for x in B))
        self.storage.retain(getsizeof(key)+3*self.storage.pointer);self.products[key]=out
        return out
    def inv(self,a):
        self.add(1);old=self.inverses.get(a)
        if old is not None:return old
        A=self.maps[a];self.add(len(A));self.storage.fits(2*self.storage.tuple_bytes(len(A)))
        rev=[0]*len(A)
        for x,y in enumerate(A):rev[y]=x
        out=self.intern(tuple(rev))
        self.storage.retain(4*self.storage.pointer)
        self.inverses[a]=out;self.inverses[out]=a
        return out


def compile_tuple_orbit(rows,moves,storage,*,lease,geometry_unit=0,witness_floor=1,receipt=None,optimize_splits=False):
    """Exact deterministic construction under actual-read funding.

    A completed prefix transversal establishes a distinct projected
    tuple lower bound. Only if a caller supplies a comparison geometry
    unit may this witnessed lower bound extend the input-derived lease.
    Refusal is not a reachability claim. Report actual spent work even
    on refusal; only a completed chain admits exact target sifting.
    """
    check=storage.check;sizes=tuple(map(len,rows));moves=tuple(moves)
    if not sizes or any(not n for n in sizes):return None
    work=0;floor=max(1,witness_floor);counts=[];status="DEFERRED"
    def add(n):
        nonlocal work
        check()
        if lease is not None and work+n>lease+floor*geometry_unit:raise ProofUnavailable("TUPLE_STABILIZER_WORK_LEASE")
        work+=n
    def retain_tuple(x):
        storage.retain(getsizeof(x)+3*storage.pointer)
    def compose(a,b):return tuple(algebra.mul(A,B) for A,B in zip(a,b))
    def inverse(a):return tuple(algebra.inv(A) for A in a)
    def schreier(inv_y,g,t_x):
        return tuple(algebra.mul(Y,algebra.mul(G,X)) for Y,G,X in zip(inv_y,g,t_x))
    algebra=_Algebra(storage,add)
    try:
        identity=tuple(algebra.identity(n) for n in sizes);retain_tuple(identity)
        gens=set();validated=set();images={(0,)*len(sizes)}
        for move in moves:
            check()
            if len(move)!=len(sizes):status="NOT_PERMUTATIONS";return None
            coded=[]
            for m,n in zip(move,sizes):
                add(1)
                if len(m)!=n:status="NOT_PERMUTATIONS";return None
                if m not in validated:
                    add(len(m));storage.fits(n*storage.pointer*2)
                    if len(set(m))!=n or any(not 0<=v<n for v in m):
                        status="NOT_PERMUTATIONS";return None
                    storage.retain(3*storage.pointer);validated.add(m)
                coded.append(algebra.intern(m))
            code=tuple(coded)
            if code!=identity and code not in gens:
                retain_tuple(code);gens.add(code)
            root=tuple(m[0] for m in move);retain_tuple(root);images.add(root)
        # The exact root images are genuine distinct reached tuples.
        floor=max(floor,len(images));del images,validated
        # Incremental deterministic Schreier-Sims. Every new strong
        # generator is a sift residue which supplies a genuinely new
        # orbit point immediately. Existing transversals stay valid;
        # only new (point,generator) edges need to be processed.
        base=[(i,0) for i in range(len(sizes))]
        trans=[{0:identity} for _ in base];inv=[{0:identity} for _ in base]
        strong=[[] for _ in base];queue=deque();witness_product=1
        strong_count=0;edge_count=0;residue_count=0
        storage.retain(len(base)*(storage.tuple_bytes(2)+2*getsizeof({0:identity})+getsizeof([])+4*storage.pointer))
        queue_size=getsizeof(queue)
        def enqueue(level,x,g):
            nonlocal queue_size
            storage.retain(storage.tuple_bytes(3)+storage.pointer)
            queue.append((level,x,g))
            current=getsizeof(queue)
            if current>queue_size:storage.refresh()
            queue_size=current
        def point(g,level):
            f,x=base[level];return algebra.maps[g[f]][x]
        def install(level,y,representative):
            nonlocal floor,witness_product
            if y in trans[level]:return
            old=len(trans[level])
            # The transversals of every discovered prefix orbit give
            # injectively distinct full tuples by ordered composition.
            if level<len(sizes):
                witness_product=witness_product//old*(old+1)
                floor=max(floor,witness_product)
            retain_tuple(representative)
            rev=inverse(representative);retain_tuple(rev)
            storage.retain(getsizeof(y)+6*storage.pointer)
            trans[level][y]=representative;inv[level][y]=rev
            for g in strong[level]:enqueue(level,y,g)
        def add_generator(g,level):
            nonlocal strong_count
            strong_count+=1
            retain_tuple(g)
            for j in range(level+1):
                add(1);storage.retain(storage.pointer);strong[j].append(g)
                for x in trans[j]:enqueue(j,x,g)
            y=point(g,level)
            if y in trans[level]:raise RuntimeError("STABILIZER_SIFT_NONEXPANDING")
            install(level,y,g)
        def sift(g,start):
            nonlocal residue_count
            for level in range(start,len(base)):
                add(1)
                if g==identity:return
                y=point(g,level)
                u=inv[level].get(y)
                if u is None:
                    residue_count+=1;add_generator(g,level);return
                if u!=identity:g=compose(u,g)
            if g==identity:return
            # The root points are not necessarily a faithful base.
            # Extend only by an actually moved tagged local point.
            for f,m in enumerate(g):
                add(1)
                if m==identity[f]:continue
                for x,y in enumerate(algebra.maps[m]):
                    add(1)
                    if x==y:continue
                    base.append((f,x));trans.append({x:identity});inv.append({x:identity});strong.append([])
                    storage.retain(storage.tuple_bytes(2)+2*getsizeof({x:identity})+getsizeof([])+4*storage.pointer)
                    residue_count+=1;add_generator(g,len(base)-1);return
            raise RuntimeError("STABILIZER_NONIDENTITY")
        # Sift original generators first; a redundant original is
        # already a word in accepted SGS and need not add edges.
        for g in sorted(gens):sift(g,0)
        while queue:
            check();level,x,g=queue.popleft();edge_count+=1;add(1)
            f,_=base[level];y=algebra.maps[g[f]][x]
            if y not in trans[level]:
                install(level,y,compose(g,trans[level][x]))
                # Its defining Schreier element is exactly identity.
                continue
            residue=schreier(inv[level][y],g,trans[level][x])
            sift(residue,level+1)
        counts=[len(t) for t in trans[:len(sizes)]]
        split_levels=[];cyclic_levels=[]
        if optimize_splits:
            # Optional exact regular complement. H is the full next
            # stabilizer, not only labels fixing the root. A subgroup
            # K centralizing H and acting regularly on this orbit
            # gives G_i=K x H and digit-independent residual carries.
            try:
                for i,count in enumerate(counts):
                    if count<=1:continue
                    next_gens=strong[i+1] if i+1<len(strong) else ()
                    central=[];chosen=None;cyclic=False
                    for g in strong[i]:
                        check();add(1)
                        block=algebra.maps[g[i]]
                        if block[0]==0:continue
                        if any(compose(g,h)!=compose(h,g) for h in next_gens):continue
                        retain_tuple(g);central.append(g)
                        x=0;orbit={0};order=0
                        while True:
                            add(1);x=block[x];order+=1
                            if x==0 or x in orbit:break
                            orbit.add(x)
                        if x!=0 or order!=count:continue
                        powers={0:identity};current=identity
                        for k in range(1,count+1):
                            current=compose(g,current);point_i=algebra.maps[current[i]][0]
                            if k<count:
                                retain_tuple(current);powers[point_i]=current
                        if current==identity and len(powers)==count:
                            chosen=powers;cyclic=True;break
                    if chosen is None:
                        # Deterministic greedy regular-subgroup search.
                        # A collision of two different actual actions
                        # at a root refutes regularity of that trial.
                        # Reject the trial, not all possible complements.
                        accepted=[]
                        for g in central:
                            trial=tuple(accepted)+(g,);reps={0:identity};todo=[0];valid=True
                            for x in todo:
                                check()
                                for h in trial:
                                    add(1);y=algebra.maps[h[i]][x]
                                    candidate=compose(h,reps[x]);old=reps.get(y)
                                    if old is None:
                                        retain_tuple(candidate);storage.retain(getsizeof(y)+3*storage.pointer)
                                        reps[y]=candidate;todo.append(y)
                                    elif old!=candidate:
                                        valid=False;break
                                if not valid:break
                            if not valid:continue
                            accepted.append(g);storage.refresh()
                            if len(reps)==count:chosen=reps;break
                    if chosen is not None:
                        rev={x:inverse(t) for x,t in chosen.items()}
                        for t in rev.values():retain_tuple(t)
                        trans[i]=chosen;inv[i]=rev;split_levels.append(i)
                        if cyclic:cyclic_levels.append(i)
                        storage.refresh()
            except (ProofUnavailable,MemoryError):
                pass # The original exact certificate remains valid.
        levels=[];forwards=[]
        for i,(t,fwd) in enumerate(zip(inv[:len(sizes)],trans[:len(sizes)])):
            # Keep the exact forward and inverse transversal suffixes
            # for a lossless mixed-radix tuple code. Their original
            # current-root images are the dictionary keys.
            storage.retain(sum(2*storage.tuple_bytes(len(sizes)-i-1)+6*storage.pointer for _ in t))
            levels.append({x:u[i+1:] for x,u in t.items()})
            forwards.append({x:u[i+1:] for x,u in fwd.items()})
        status="CERTIFIED"
        return TupleOrbitCertificate(sizes,tuple(levels),tuple(forwards),tuple(algebra.maps),tuple(counts),tuple(split_levels),work)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:
            receipt.update(status=status,work=work,witness_floor=floor,
                           completed_conditional_orbits=tuple(counts),
                           distinct_local_maps=len(algebra.maps),
                           distinct_local_products=len(algebra.products),
                           geometry_unit=geometry_unit,input_lease=lease,
                           strong_generators=locals().get("strong_count",0),
                           schreier_edges=locals().get("edge_count",0),
                           faithful_base_size=len(locals().get("base",())),
                           discovered_root_orbits=tuple(len(t) for t in locals().get("trans",())[:len(sizes)]),
                           direct_split_levels=tuple(locals().get("split_levels",())),
                           cyclic_direct_split_levels=tuple(locals().get("cyclic_levels",())))
