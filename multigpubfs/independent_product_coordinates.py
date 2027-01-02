"""Direct full Cartesian certificates from witnessed localized words."""
from dataclasses import dataclass
from math import prod,lcm
from sys import getsizeof
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class IndependentProductCodec:
    radix: tuple
    local_words: tuple

    @property
    def domain(self):return prod(self.radix)

    def encode(self,codes,check=lambda:None):
        check()
        if len(codes)!=len(self.radix) or any(not 0<=x<n for x,n in zip(codes,self.radix)):return None
        return tuple(codes)

    def decode(self,codes,check=lambda:None):
        out=self.encode(codes,check)
        if out is None:raise ValueError("INDEPENDENT_PRODUCT_CODES")
        return out


@dataclass(frozen=True)
class TriangularProductCodec:
    radix: tuple
    stages: tuple

    @property
    def domain(self):return prod(self.radix)

    def encode(self,codes,check=lambda:None):
        check()
        if len(codes)!=len(self.radix) or any(not 0<=x<n for x,n in zip(codes,self.radix)):return None
        return tuple(codes)

    def decode(self,codes,check=lambda:None):
        out=self.encode(codes,check)
        if out is None:raise ValueError("TRIANGULAR_PRODUCT_CODES")
        return out


def compile_independent_product(rows,moves,storage,*,lease,receipt=None,triangular=False,singleton_only=False,after_singletons=None):
    """Every local factor is reachable via words fixing all others.

    Witness direct labels, arithmetic powers and actual commutators.
    Products in witness words act from right to left. Negative exponents
    are valid reachability witnesses since each finite permutation
    inverse is a positive power of the same original label.
    Localized words prove reachability only; do not add BFS edges.
    All original labels remain actual native moves. Partial closure
    or an exhausted lease never disproves a full Cartesian orbit.
    """
    sizes=tuple(map(len,rows));moves=tuple(moves)
    if not sizes or not moves or any(n<=0 for n in sizes):return None
    work=0;status="DEFERRED";f=len(sizes)
    local=[{} for _ in sizes];reached=[{0} for _ in sizes]
    powers=commutators=cancellations=0;stages=[];active=(1<<f)-1
    def add(k):
        nonlocal work
        storage.check()
        if work+k>lease:raise ProofUnavailable("INDEPENDENT_PRODUCT_LEASE")
        work+=k
    def done(i):return len(reached[i])==sizes[i]
    def all_done():return all(done(i) for i in range(f))
    try:
        identities=tuple(tuple(range(n)) for n in sizes);validated=set()
        cycle_cache={};inverses={};unique={};supports={}
        def install(i,m,word):
            if done(i) or m==identities[i] or m in local[i]:return
            storage.retain(getsizeof(word)+getsizeof(m)+3*storage.pointer)
            local[i][m]=word;seen=reached[i];todo=[]
            def reach(x):
                if x not in seen:
                    storage.retain(getsizeof(x)+3*storage.pointer);seen.add(x);todo.append(x)
            # Old closure is exact under all previously admitted
            # localized maps. Only the new map acts on old states.
            for x in tuple(seen):add(1);reach(m[x])
            for x in todo:
                for op in local[i]:
                    add(1);reach(op[x])
                if done(i):break
            storage.refresh()
        for label,move in enumerate(moves):
            add(f)
            if len(move)!=f:status="INVALID";return None
            if move in unique:continue
            unique[move]=label;support=0
            for i,(m,n) in enumerate(zip(move,sizes)):
                if len(m)!=n:status="INVALID";return None
                if m not in validated:
                    add(n);storage.fits(n*storage.pointer*2)
                    if len(set(m))!=n or any(not 0<=x<n for x in m):status="NONREVERSIBLE";return None
                    validated.add(m)
                if m!=identities[i]:support|=1<<i
            supports[label]=support
            if support.bit_count()==1:
                i=support.bit_length()-1;install(i,move[i],((label,1),))
        if not all_done():
            if singleton_only:status="DIRECT_LOCAL_ORBIT_INCOMPLETE";return None
            if after_singletons is not None and after_singletons(supports,tuple(map(len,reached))):
                status="SEPARABLE_ACCEPTED";return None
        def cycles(m):
            old=cycle_cache.get(m)
            if old is not None:return old
            n=len(m);storage.fits(n*storage.pointer*3)
            seen=set();parts=[];order=1
            for x in range(n):
                if x in seen:continue
                cycle=[];y=x
                while y not in seen:
                    add(1);seen.add(y);cycle.append(y);y=m[y]
                if y!=x:raise RuntimeError("INDEPENDENT_PERMUTATION_CYCLE")
                order=lcm(order,len(cycle));parts.append(tuple(cycle))
            result=(order,tuple(parts));storage.retain(sum(map(getsizeof,parts))+getsizeof(order)+4*storage.pointer)
            cycle_cache[m]=result;return result
        def power(m,e,parts):
            out=list(range(len(m)))
            for c in parts:
                offset=e%len(c)
                for j,x in enumerate(c):add(1);out[x]=c[(j+offset)%len(c)]
            return tuple(out)
        def localize(move,support,word):
            nonlocal powers
            if not support:return
            if support.bit_count()==1:
                i=support.bit_length()-1;install(i,move[i],word);return
            if not any(not done(i) and support>>i&1 for i in range(f)):return
            info=[cycles(m) if support>>i&1 else (1,()) for i,m in enumerate(move)]
            prefix=[1];suffix=[1]*(f+1)
            for i,(o,_) in enumerate(info):add(1);prefix.append(lcm(prefix[-1],o))
            for i in range(f-1,-1,-1):add(1);suffix[i]=lcm(suffix[i+1],info[i][0])
            for i,(o,parts) in enumerate(info):
                if done(i) or not support>>i&1:continue
                exponent=lcm(prefix[i],suffix[i+1])
                if exponent%o==0:continue
                m=power(move[i],exponent,parts);powers+=1
                # A nested word and exponent explicitly describe
                # actual group multiplication, not a new graph edge.
                install(i,m,("power",word,exponent))
        def inverse(m):
            old=inverses.get(m)
            if old is not None:return old
            add(len(m));out=[0]*len(m)
            for i,j in enumerate(m):out[j]=i
            result=tuple(out);storage.retain(getsizeof(result)+3*storage.pointer)
            inverses[m]=result;return result

        def probe_powers(mask,stop):
            for move,label in unique.items():
                if stop():break
                localize(move,supports[label]&mask,((label,1),))

        def probe_commutators(mask,stop):
            nonlocal commutators
            labels=tuple(unique.values());pairs=[]
            unfinished=sum(1<<i for i in range(f) if not done(i))&mask
            for x,a in enumerate(labels):
                for b in labels[x+1:]:
                    add(1);common=supports[a]&supports[b]&mask
                    if common&unfinished:
                        cost=sum(sizes[i] for i in range(f) if common>>i&1)
                        storage.retain(storage.tuple_bytes(3)+storage.pointer)
                        pairs.append((cost,a,b))
            for _,a,b in sorted(pairs):
                if stop():break
                common=supports[a]&supports[b]&mask
                if not any(not done(i) and common>>i&1 for i in range(f)):continue
                move=list(identities);support=0
                for i in range(f):
                    if not common>>i&1:continue
                    g,h=moves[a][i],moves[b][i];gi,hi=inverse(g),inverse(h);add(4*len(g))
                    c=tuple(g[h[gi[hi[x]]]] for x in range(len(g)))
                    if c!=identities[i]:move[i]=c;support|=1<<i
                commutators+=1
                localize(tuple(move),support,((a,1),(b,1),(a,-1),(b,-1)))

        def cancellation_pairs(mask):
            labels=tuple(unique.values());pairs=[]
            for j,a in enumerate(labels):
                for b in labels[j+1:]:
                    add(mask.bit_count());support=0
                    for i in range(f):
                        if mask>>i&1 and moves[a][i]!=moves[b][i]:support|=1<<i
                    if support:
                        cost=sum(sizes[i] for i in range(f) if support>>i&1)
                        storage.retain(storage.tuple_bytes(5)+storage.pointer)
                        pairs.append((support.bit_count(),cost,a,b,support))
            return sorted(pairs)

        def probe_cancellations(pairs,stop,single):
            nonlocal cancellations
            for count,_,a,b,support in pairs:
                if stop():break
                if (count==1)!=single:continue
                move=list(identities)
                for i in range(f):
                    if not support>>i&1:continue
                    g,h=moves[a][i],inverse(moves[b][i]);add(2*len(g))
                    move[i]=tuple(g[x] for x in h)
                cancellations+=1
                localize(tuple(move),support,((a,1),(b,-1)))

        # Preserve the historical full-localization compiler and
        # receipt. If all direct singleton labels already suffice,
        # no triangular analysis is needed and the same proof is used.
        new_kind=triangular and not all_done()
        if not new_kind:
            if not all_done():probe_powers(active,all_done)
            if not all_done():probe_commutators(active,all_done)
        else:
            # All original maps have been validated once above.
            # A localized word on the current projection may move
            # eliminated factors. Previously acquired local maps
            # on unfinished factors remain valid and are retained.
            def progress():
                return any(active>>i&1 and done(i) for i in range(f))
            while active:
                if not progress():
                    for move,label in unique.items():
                        add(1);support=supports[label]&active
                        if support.bit_count()==1:
                            i=support.bit_length()-1;install(i,move[i],((label,1),))
                        if progress():break
                if not progress():probe_powers(active,progress)
                if not progress():
                    pairs=cancellation_pairs(active)
                    # Exact equality of every other projected local
                    # map guarantees singleton support without a
                    # commutator. More costly pair words remain optional.
                    probe_cancellations(pairs,progress,True)
                    if not progress():probe_commutators(active,progress)
                    if not progress():probe_cancellations(pairs,progress,False)
                if not progress():status="PROJECTED_LOCAL_ORBIT_INCOMPLETE";return None
                present=tuple(i for i in range(f) if active>>i&1)
                finished=tuple(i for i in present if done(i))
                words=tuple(tuple(local[i].values()) for i in finished)
                storage.retain(storage.tuple_bytes(len(present))+storage.tuple_bytes(len(finished))
                               +storage.tuple_bytes(len(words))+3*storage.pointer)
                stages.append((present,finished,words))
                for i in finished:active^=1<<i
                storage.refresh()
        if not all_done():status="LOCALIZED_ORBIT_INCOMPLETE";return None
        if any(n==1 for n in sizes):status="TRIVIAL_FACTOR";return None
        add(sum(sizes));storage.retain(sum(n*(storage.tuple_bytes(1)+storage.pointer) for n in sizes))
        from .schreier_digits import DigitBlocks
        codec=(TriangularProductCodec(sizes,tuple(stages)) if new_kind else
               IndependentProductCodec(sizes,tuple(tuple(g.values()) for g in local)))
        status="CERTIFIED"
        return DigitBlocks(codec,tuple((i,i+1) for i in range(f)),
                           tuple(tuple((j,) for j in range(n)) for n in sizes),moves,work,0)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,powers=powers,commutators=commutators,
            local_orbits=tuple(map(len,reached)),local_words=tuple(tuple(g.values()) for g in local))
        if triangular and receipt is not None:receipt.update(cancellations=cancellations,stages=tuple(stages))
