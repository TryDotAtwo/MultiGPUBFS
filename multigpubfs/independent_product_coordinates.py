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


def compile_independent_product(rows,moves,storage,*,lease,receipt=None):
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
    powers=commutators=0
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
        if not all_done():
            for move,label in unique.items():
                if all_done():break
                localize(move,supports[label],((label,1),))
        def inverse(m):
            old=inverses.get(m)
            if old is not None:return old
            add(len(m));out=[0]*len(m)
            for i,j in enumerate(m):out[j]=i
            result=tuple(out);storage.retain(getsizeof(result)+3*storage.pointer)
            inverses[m]=result;return result
        if not all_done():
            # A commutator is identity outside the intersection of
            # actual moved supports. Probe only pairs capable of
            # affecting an unfinished local factor, cheapest support
            # first. Different pairs may still yield larger support;
            # localize their actual powers as above.
            labels=tuple(unique.values());pairs=[]
            unfinished=sum(1<<i for i in range(f) if not done(i))
            for x,a in enumerate(labels):
                for b in labels[x+1:]:
                    add(1);common=supports[a]&supports[b]
                    if common&unfinished:
                        cost=sum(sizes[i] for i in range(f) if common>>i&1)
                        storage.retain(storage.tuple_bytes(3)+storage.pointer)
                        pairs.append((cost,a,b))
            for _,a,b in sorted(pairs):
                if all_done():break
                common=supports[a]&supports[b]
                if not any(not done(i) and common>>i&1 for i in range(f)):continue
                move=list(identities);support=0
                for i in range(f):
                    if not common>>i&1:continue
                    g,h=moves[a][i],moves[b][i];gi,hi=inverse(g),inverse(h);add(4*len(g))
                    c=tuple(g[h[gi[hi[x]]]] for x in range(len(g)))
                    if c!=identities[i]:move[i]=c;support|=1<<i
                commutators+=1
                localize(tuple(move),support,((a,1),(b,1),(a,-1),(b,-1)))
        if not all_done():status="LOCALIZED_ORBIT_INCOMPLETE";return None
        if any(n==1 for n in sizes):status="TRIVIAL_FACTOR";return None
        add(sum(sizes));storage.retain(sum(n*(storage.tuple_bytes(1)+storage.pointer) for n in sizes))
        from .schreier_digits import DigitBlocks
        codec=IndependentProductCodec(sizes,tuple(tuple(g.values()) for g in local))
        status="CERTIFIED"
        return DigitBlocks(codec,tuple((i,i+1) for i in range(f)),
                           tuple(tuple((j,) for j in range(n)) for n in sizes),moves,work,0)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,powers=powers,commutators=commutators,
            local_orbits=tuple(map(len,reached)),local_words=tuple(tuple(g.values()) for g in local))
