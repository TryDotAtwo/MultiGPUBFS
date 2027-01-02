"""Multiple exact joint target decoders from one witnessed source product."""
from dataclasses import dataclass
from math import prod
from sys import getsizeof
from .independent_product_coordinates import compile_independent_product
from .separable_dependency_coordinates import certify_target_catalogs
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class MultiSeparableTupleCodec:
    radix: tuple
    sources: tuple
    targets: tuple
    target_catalogs: tuple
    witness_words: tuple

    @property
    def domain(self):return prod(self.radix)

    def target_values(self,x):
        out=[]
        for catalogs in self.target_catalogs:
            y=0
            for maps,v in reversed(tuple(zip(catalogs,x))):y=maps[v][y]
            out.append(y)
        return tuple(out)

    def encode(self,codes,check=lambda:None):
        check()
        if len(codes)!=len(self.sources)+len(self.targets):return None
        x=tuple(codes[i] for i in self.sources)
        if any(not 0<=v<n for v,n in zip(x,self.radix)):return None
        return x if self.target_values(x)==tuple(codes[i] for i in self.targets) else None

    def decode(self,x,check=lambda:None):
        check()
        if len(x)!=len(self.sources) or any(not 0<=v<n for v,n in zip(x,self.radix)):
            raise ValueError("MULTI_SEPARABLE_CODES")
        out=[None]*(len(self.sources)+len(self.targets))
        for i,v in zip(self.sources,x):out[i]=v
        for i,v in zip(self.targets,self.target_values(x)):out[i]=v
        return tuple(out)


def compile_multi_separable_coordinates(rows,moves,mandatory,storage,*,lease,receipt=None):
    """Propose an actual source set and certify all omitted targets.

    Any actual nonidentity singleton-support label makes its factor
    mandatory in an injective projection of the full rooted orbit.
    Augment the given witnessed mandatory set using exact projected
    label-separation constraints. This is one candidate, not a
    complete search of every possible source subset. Every accepted
    target is independently verified over the same FULL source
    product, and no joint target table is required.
    """
    rows=tuple(rows);moves=tuple(moves);f=len(rows);work=0;status="DEFERRED"
    source_receipt={};target_receipts=[];constraints=[];sources=();targets=()
    def add(k):
        nonlocal work
        storage.check()
        if work+k>lease:raise ProofUnavailable("MULTI_SEPARABLE_LEASE")
        work+=k
    try:
        if f<4 or not moves or any(not r for r in rows) or not mandatory:return None
        mandatory=tuple(sorted(set(mandatory)))
        if any(not 0<=i<f for i in mandatory):status="INVALID";return None
        if f-len(mandatory)<2:status="NO_MULTIPLE_TARGETS";return None
        distinct=tuple(dict.fromkeys(moves));by={}
        for m in distinct:
            add(len(mandatory))
            if len(m)!=f:status="INVALID";return None
            key=tuple(m[i] for i in mandatory);storage.retain(getsizeof(key)+3*storage.pointer)
            by.setdefault(key,[]).append(m)
        omitted=tuple(i for i in range(f) if i not in mandatory)
        seen=set()
        for bucket in by.values():
            for a,m in enumerate(bucket):
                for other in bucket[a+1:]:
                    add(len(omitted));mask=0
                    for i in omitted:
                        if m[i]!=other[i]:mask|=1<<i
                    if not mask:raise RuntimeError("MULTI_SEPARABLE_LABEL_PARTITION")
                    if mask not in seen:seen.add(mask);constraints.append(mask);storage.retain(getsizeof(mask)+storage.pointer)
        if constraints:
            from .factor_dependencies import _minimum_source_cover
            extra,_=_minimum_source_cover(constraints,{i:rows[i] for i in omitted},storage,add)
        else:extra=()
        sources=tuple(sorted(mandatory+extra));targets=tuple(i for i in range(f) if i not in sources)
        if len(sources)<2 or len(targets)<2:status="NO_MULTIPLE_TARGETS";return None
        projected=[]
        for m in moves:
            add(len(sources));a=tuple(m[i] for i in sources)
            storage.retain(getsizeof(a)+storage.pointer);projected.append(a)
        p=compile_independent_product(tuple(rows[i] for i in sources),tuple(projected),storage,
                    lease=lease-work,receipt=source_receipt,singleton_only=True)
        work+=source_receipt.get("work",0)
        if p is None:status="SOURCE_PRODUCT_UNCERTIFIED";return None
        catalogs=[];word_cache={}
        # Source words are identical for every dependent observable.
        # Their actual evaluated source maps are reused by exact key.
        for t in targets:
            r={};value=certify_target_catalogs(rows,moves,sources,t,p.codec.local_words,storage,add,
                                              receipt=r,word_cache=word_cache,compact_pairs=True)
            r["target"]=t;target_receipts.append(r)
            if value is None:status=r.get("status","DEFERRED");return None
            catalogs.append(value)
        codec=MultiSeparableTupleCodec(tuple(len(rows[i]) for i in sources),sources,targets,
                   tuple(catalogs),p.codec.local_words)
        from .schreier_digits import DigitBlocks
        status="CERTIFIED"
        return DigitBlocks(codec,p.boundaries,p.rows,p.moves,work,0)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,sources=sources,targets=targets,
               label_constraints=len(constraints),source_proof=source_receipt,target_proofs=tuple(target_receipts))
