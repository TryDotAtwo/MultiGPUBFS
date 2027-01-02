"""Lossless stabilizer-transversal coordinates and exact label carries.

The current digit is the image of the tagged root under a transversal.
For action g, output e=g(d), then carry t_e^-1 g t_d restricted to
the remaining tagged blocks. It fixes the just-processed root.
"""
from dataclasses import dataclass
from math import prod
from sys import getsizeof
from .factor_stabilizers import _Algebra
from .structural_storage import ProofUnavailable


@dataclass
class SchreierDigits:
    certificate: object
    values: tuple
    indices: tuple

    @classmethod
    def from_certificate(cls,certificate):
        values=tuple(tuple(sorted(t)) for t in certificate.inverses)
        if any(not v or v[0]!=0 for v in values):raise RuntimeError("SCHREIER_DIGIT_ROOT")
        return cls(certificate,values,tuple({v:i for i,v in enumerate(t)} for t in values))

    @property
    def radix(self):return tuple(map(len,self.values))
    @property
    def domain(self):return prod(self.radix)

    def encode(self,codes,check=lambda:None):
        if len(codes)!=len(self.values):return None
        tail=tuple(codes);digits=[]
        for i,level in enumerate(self.certificate.inverses):
            check();x=tail[0];inv=level.get(x)
            if inv is None:return None
            digits.append(self.indices[i][x])
            if any(not 0<=v<len(self.certificate.maps[m]) for m,v in zip(inv,tail[1:])):return None
            tail=tuple(self.certificate.maps[m][v] for m,v in zip(inv,tail[1:]))
        return tuple(digits)

    def decode(self,digits,check=lambda:None):
        if len(digits)!=len(self.values):raise ValueError("SCHREIER_DIGIT_WIDTH")
        tail=()
        for i in range(len(digits)-1,-1,-1):
            check();d=digits[i]
            if not 0<=d<len(self.values[i]):raise ValueError("SCHREIER_DIGIT_RANGE")
            x=self.values[i][d];fwd=self.certificate.forwards[i][x]
            tail=(x,)+tuple(self.certificate.maps[m][v] for m,v in zip(fwd,tail))
        return tail

    def rank(self,digits):
        value=0
        for digit,base in zip(digits,self.radix,strict=True):
            if not 0<=digit<base:raise ValueError("SCHREIER_DIGIT_RANGE")
            value=value*base+digit
        return value

    def unrank(self,value):
        if not 0<=value<self.domain:raise ValueError("SCHREIER_RANK_RANGE")
        digits=[]
        for base in reversed(self.radix):
            value,digit=divmod(value,base);digits.append(digit)
        return tuple(reversed(digits))


class DigitCarries:
    def __init__(self,codec,moves,storage,add):
        self.codec=codec;self.storage=storage;self.add=add;self.check=storage.check
        self.algebra=_Algebra(storage,add)
        # Certificate references stable map IDs; reproduce the exact
        # ID order before adding any discovered local composition.
        for i,m in enumerate(codec.certificate.maps):
            self.check();add(len(m))
            if self.algebra.intern(m)!=i:raise RuntimeError("SCHREIER_MAP_IDS")
        self.states=[()];self.state_index={():0};self.edges={};self.identity_states={0}
        self.identities=tuple(self.algebra.identity(n) for n in codec.certificate.sizes)
        self.labels=[]
        for move in moves:
            self.check();add(sum(map(len,move)))
            self.labels.append(self.intern(tuple(self.algebra.intern(m) for m in move)))
    def intern(self,carry):
        old=self.state_index.get(carry)
        if old is not None:return old
        i=len(self.states);self.storage.retain(getsizeof(carry)+getsizeof(i)+4*self.storage.pointer)
        self.states.append(carry);self.state_index[carry]=i
        if carry==self.identities[len(self.identities)-len(carry):]:
            self.storage.retain(3*self.storage.pointer);self.identity_states.add(i)
        return i
    def transition(self,action,digit):
        self.check();self.add(1);key=action,digit
        old=self.edges.get(key)
        if old is not None:return old
        g=self.states[action];level=len(self.codec.values)-len(g)
        x=self.codec.values[level][digit]
        y=self.algebra.maps[g[0]][x];e=self.codec.indices[level].get(y)
        if e is None:raise RuntimeError("SCHREIER_TRANSITION_CLOSURE")
        u=self.codec.certificate.inverses[level][y]
        t=self.codec.certificate.forwards[level][x]
        carry=tuple(self.algebra.mul(a,self.algebra.mul(b,c)) for a,b,c in zip(u,g[1:],t))
        q=self.intern(carry)
        result=e,q
        self.storage.retain(getsizeof(key)+getsizeof(result)+3*self.storage.pointer)
        self.edges[key]=result
        return result
    def successor(self,digits,action):
        output=[]
        for v in digits:
            y,action=self.transition(action,v);output.append(y)
        if action!=0:raise RuntimeError("SCHREIER_NONEMPTY_FINAL_CARRY")
        return tuple(output)


@dataclass
class DigitBlocks:
    codec: object
    boundaries: tuple
    rows: tuple
    moves: tuple
    work: int
    carry_states: int

    def decode(self,codes,check=lambda:None):
        if len(codes)!=len(self.boundaries):raise ValueError("SCHREIER_BLOCK_WIDTH")
        digits=[0]*len(self.codec.radix)
        for value,(lo,hi) in zip(codes,self.boundaries):
            check()
            if not 0<=value<prod(self.codec.radix[lo:hi]):raise ValueError("SCHREIER_BLOCK_RANGE")
            for i in range(hi-1,lo-1,-1):value,digits[i]=divmod(value,self.codec.radix[i])
        return self.codec.decode(digits,check)

    def encode(self,codes,check=lambda:None):
        digits=self.codec.encode(codes,check)
        if digits is None:return None
        out=[]
        for lo,hi in self.boundaries:
            rank=0
            for i in range(lo,hi):rank=rank*self.codec.radix[i]+digits[i]
            out.append(rank)
        return tuple(out)


def compile_digit_blocks(codec,moves,storage,*,lease):
    """Certify independent digit blocks by actual carry convergence.

    At a boundary, all prefixes of the current block have the same
    surviving carry for each original label. Thus the suffix action
    is independent of this entire block, not merely of observed states.
    Maintain complete local output maps until that boundary, or defer.
    """
    check=storage.check;work=0
    def add(n):
        nonlocal work
        check()
        if work+n>lease:raise ProofUnavailable("SCHREIER_BLOCK_WORK_LEASE")
        work+=n
    try:
        trans=DigitCarries(codec,moves,storage,add)
        labels=list(trans.labels);groups=[];local=[];rows=[]
        split=set(codec.certificate.direct_split_levels)
        if all(base==1 or i in split for i,base in enumerate(codec.radix)):
            # The group certificate proves a central regular section
            # at every nontrivial coordinate. Carry independence is
            # algebraic, so generate the actual local maps directly
            # and compute just the root-digit residual per label.
            for i,base in enumerate(codec.radix):
                check();maps=[];updated=[]
                for a in labels:
                    carry=trans.states[a];local_map=trans.algebra.maps[carry[0]]
                    add(base);m=tuple(codec.indices[i][local_map[x]] for x in codec.values[i])
                    if len(set(m))!=base:raise RuntimeError("SCHREIER_SPLIT_LOCAL_MAP")
                    maps.append(m)
                    _,b=trans.transition(a,0);updated.append(b)
                if base>1:
                    storage.retain(base*(storage.tuple_bytes(1)+storage.pointer)+sum(map(getsizeof,maps)))
                    rows.append(tuple((v,) for v in range(base)));local.append(tuple(maps));groups.append((i,i+1))
                labels=updated;storage.refresh()
            if any(labels):raise RuntimeError("SCHREIER_BLOCK_FINAL_CARRY")
            if not groups:return None
            return DigitBlocks(codec,tuple(groups),tuple(rows),tuple(zip(*local)),work,len(trans.states))
        tables=[[(0,a)] for a in labels];lo=0;capacity=1
        for i,base in enumerate(codec.radix):
            check();capacity*=base
            # Complete table construction, not sampled agreement.
            # Each table row consumes at least one read unit.
            storage.fits(len(labels)*capacity*(storage.tuple_bytes(2)+storage.pointer))
            if len(labels)*capacity>lease-work:return None
            next_tables=[];converged=True
            for table in tables:
                out=[];single=None;uniform=True
                for prefix,a in table:
                    for digit in range(base):
                        check();add(1);y,b=trans.transition(a,digit)
                        storage.retain(storage.tuple_bytes(2)+storage.pointer)
                        out.append((prefix*base+y,b))
                        if single is None:single=b
                        elif single!=b:uniform=False
                next_tables.append(out);converged &= uniform
            tables=next_tables;storage.refresh()
            if not converged:continue
            if capacity>1:
                maps=[]
                for table in tables:
                    add(capacity);m=tuple(y for y,_ in table)
                    if len(set(m))!=capacity:raise RuntimeError("SCHREIER_BLOCK_BIJECTIVITY")
                    storage.retain(getsizeof(m)+storage.pointer);maps.append(m)
                storage.retain(capacity*(storage.tuple_bytes(1)+storage.pointer))
                rows.append(tuple((v,) for v in range(capacity)));local.append(tuple(maps))
                groups.append((lo,i+1))
            labels=[table[0][1] for table in tables]
            tables=[[(0,a)] for a in labels];lo=i+1;capacity=1;storage.refresh()
        if any(labels):raise RuntimeError("SCHREIER_BLOCK_FINAL_CARRY")
        if not groups:return None
        return DigitBlocks(codec,tuple(groups),tuple(rows),tuple(zip(*local)),work,len(trans.states))
    except (ProofUnavailable,MemoryError):return None


@dataclass
class IntrinsicDigitBlocks:
    base: DigitBlocks
    charts: tuple
    rows: tuple
    moves: tuple
    facts: dict

    @property
    def codec(self):return self.base.codec

    @property
    def boundaries(self):return self.base.boundaries

    @property
    def intrinsic_partitions(self):
        return tuple(c.partitions if c is not None else None for c in self.charts)

    def encode(self,codes,check=lambda:None):
        original=self.base.encode(codes,check)
        if original is None:return None
        return tuple(v for x,c in zip(original,self.charts)
                     for v in (c.encode(x) if c is not None else (x,)))

    def decode(self,codes,check=lambda:None):
        original=[];pos=0
        for c in self.charts:
            check()
            if c is None:
                if pos>=len(codes):raise ValueError("INTRINSIC_BLOCK_WIDTH")
                original.append(codes[pos]);pos+=1
            else:
                size=len(c.radices);x=c.decode(codes[pos:pos+size])
                if x is None:raise ValueError("INTRINSIC_BLOCK_DOMAIN")
                original.append(x);pos+=size
        if pos!=len(codes):raise ValueError("INTRINSIC_BLOCK_WIDTH")
        return self.base.decode(original,check)


def refine_intrinsic_blocks(blocks,storage,*,lease,receipt=None):
    """One actual input-derived lease across all local quotient probes."""
    from .intrinsic_quotients import decompose_local_maps,_prime_sum
    check=storage.check;remaining=lease;charts=[None]*len(blocks.rows);work=0
    # The maximum possible width saving follows exactly from factoring
    # the current local domain. It is only a proposal priority.
    order=[]
    def charge(n):
        nonlocal remaining,work
        if n>remaining:raise ProofUnavailable("INTRINSIC_PORTFOLIO_LEASE")
        remaining-=n;work+=n
    try:
        for i,r in enumerate(blocks.rows):
            check();lower=_prime_sum(len(r),charge)
            if lower<len(r):order.append((lower-len(r),i))
        for _,i in sorted(order):
            check()
            if remaining<=0:break
            local_receipt={}
            local=tuple(m[i] for m in blocks.moves)
            chart=decompose_local_maps(local,storage,lease=remaining,receipt=local_receipt)
            charge(local_receipt.get("work",0))
            if chart is not None:charts[i]=chart
            storage.refresh()
    except (ProofUnavailable,MemoryError):pass
    if receipt is not None:receipt["work"]=work
    if not any(c is not None for c in charts):return blocks
    width=sum(sum(c.radices) if c is not None else len(row)
              for row,c in zip(blocks.rows,charts))
    factors=sum(len(c.radices) if c is not None else 1 for c in charts)
    try:
        storage.retain(width*(storage.tuple_bytes(1)+storage.pointer)
                       +len(blocks.moves)*storage.tuple_bytes(factors))
    except (ProofUnavailable,MemoryError):return blocks
    rows=tuple(r for row,c in zip(blocks.rows,charts)
               for r in (tuple(tuple((i,) for i in range(q)) for q in c.radices) if c is not None else (row,)))
    moves=tuple(tuple(m for i,c in enumerate(charts)
                      for m in (c.moves[g] if c is not None else (move[i],)))
                for g,move in enumerate(blocks.moves))
    if prod(map(len,rows))!=prod(map(len,blocks.rows)):raise RuntimeError("INTRINSIC_BLOCK_CARDINALITY")
    return IntrinsicDigitBlocks(blocks,tuple(charts),rows,moves,
        dict(work=work,lease=lease,original_width=sum(map(len,blocks.rows)),width=sum(map(len,rows)),
             charts=tuple(c.facts if c is not None else None for c in charts)))


@dataclass
class FeatureDigitBlocks:
    intrinsic: IntrinsicDigitBlocks
    charts: tuple
    rows: tuple
    native_catalogues: tuple
    native_indices: tuple
    gathers: tuple
    facts: dict

    @property
    def codec(self):return self.intrinsic.codec

    @property
    def boundaries(self):return self.intrinsic.boundaries

    @property
    def widths(self):
        return tuple(len(r[0]) if r is not None else len(a)
                     for r,a in zip(self.native_catalogues,self.rows))

    @property
    def intrinsic_partitions(self):return self.intrinsic.intrinsic_partitions

    def encode(self,codes,check=lambda:None):
        original=self.intrinsic.base.encode(codes,check)
        if original is None:return None
        return tuple(v for x,c,f in zip(original,self.intrinsic.charts,self.charts)
                     for v in (f.encode(x) if f is not None else c.encode(x) if c is not None else (x,)))

    def decode(self,codes,check=lambda:None):
        original=[];pos=0
        for c,f in zip(self.intrinsic.charts,self.charts):
            check();chart=f if f is not None else c
            if chart is None:
                if pos>=len(codes):raise ValueError("FEATURE_BLOCK_WIDTH")
                original.append(codes[pos]);pos+=1
            else:
                size=len(chart.radices);x=chart.decode(codes[pos:pos+size])
                if x is None:raise ValueError("FEATURE_BLOCK_DOMAIN")
                original.append(x);pos+=size
        if pos!=len(codes):raise ValueError("FEATURE_BLOCK_WIDTH")
        return self.intrinsic.base.decode(original,check)


def refine_feature_blocks(blocks,storage,*,lease,coarsen=False,portfolio_receipt=None):
    from .intrinsic_features import compile_local_features
    remaining=lease;work=0;charts=[None]*len(blocks.charts);resumes={}
    for i,c in enumerate(blocks.charts):
        if c is None or remaining<=0:continue
        receipt={};continuation={} if coarsen else None
        maps=tuple(m[i] for m in blocks.base.moves)
        f=compile_local_features(maps,c,storage,lease=remaining,receipt=receipt,coarsen=coarsen,
                                 continuation=continuation)
        if continuation and "resume" in continuation:resumes[i]=(continuation["potential"],continuation["resume"])
        spent=receipt.get("work",0);remaining-=spent;work+=spent
        if f is not None:charts[i]=f
    def wrapper_cost(i,f):
        if f is not None:return 2*sum(f.radices)
        c=blocks.charts[i]
        radices=c.radices if c is not None else (len(blocks.base.rows[i]),)
        return sum(radices)*(1+len(blocks.base.moves))
    if coarsen:
        # Preserve all already admitted finest charts and their full
        # wrapper materialization, before spending any shared work on
        # optional coarsenings. Charge only genuinely extra work.
        reserved=sum(wrapper_cost(i,f) for i,f in enumerate(charts))
        if reserved<=remaining:
            for i,(_,resume) in sorted(resumes.items(),key=lambda item:(-item[1][0],item[0])):
                baseline=charts[i];old_cost=wrapper_cost(i,baseline)
                available=remaining-reserved
                if available<=0:break
                def delta(chosen):
                    return max(0,2*sum(f.radix for f in chosen)-old_cost)
                result,spent=resume(baseline,available,wrapper_delta=delta)
                remaining-=spent;work+=spent
                new_cost=wrapper_cost(i,result)
                if reserved+new_cost-old_cost<=remaining:
                    charts[i]=result;reserved+=new_cost-old_cost
                elif reserved>remaining:
                    raise RuntimeError("FEATURE_BASELINE_RESERVATION")
    if portfolio_receipt is not None:portfolio_receipt["work"]=work
    if not any(f is not None for f in charts):return blocks
    rows=[];catalogues=[];indices=[];local=[]
    def charge(n):
        nonlocal remaining,work
        storage.check()
        if n>remaining:raise ProofUnavailable("FEATURE_FINAL_LEASE")
        remaining-=n;work+=n
    try:
        for i,(c,f) in enumerate(zip(blocks.charts,charts)):
            if f is not None:
                for factor in f.factors:
                    charge(2*factor.radix)
                    storage.retain(factor.radix*(storage.tuple_bytes(1)+4*storage.pointer))
                    rows.append(tuple((j,) for j in range(factor.radix)))
                    catalogues.append(factor.rows)
                    indices.append({row:j for j,row in enumerate(factor.rows)})
                    local.append(factor.gathers)
            else:
                radices=c.radices if c is not None else (len(blocks.base.rows[i]),)
                for q,j in zip(radices,range(len(radices))):
                    charge(q*(1+len(blocks.base.moves)))
                    storage.retain(q*(storage.tuple_bytes(1)+storage.pointer)+len(blocks.base.moves)*storage.tuple_bytes(q))
                    rows.append(tuple((k,) for k in range(q)));catalogues.append(None);indices.append(None)
                    invs=[]
                    for g,m in enumerate(blocks.base.moves):
                        move=c.moves[g][j] if c is not None else m[i]
                        inv=[0]*q
                        for a,b in enumerate(move):inv[b]=a
                        invs.append(tuple(inv))
                    local.append(tuple(invs))
        if prod(map(len,rows))!=blocks.codec.domain:raise RuntimeError("FEATURE_BLOCK_CARDINALITY")
        return FeatureDigitBlocks(blocks,tuple(charts),tuple(rows),tuple(catalogues),tuple(indices),
                    tuple(zip(*local)),dict(work=work,lease=lease,coarsening=coarsen,
                        widths=tuple(len(r[0]) if r is not None else len(a) for r,a in zip(catalogues,rows)),
                        charts=tuple(dict(work=f.work,radices=f.radices,width=f.width) if f is not None else None for f in charts)))
    except (ProofUnavailable,MemoryError):return blocks
    finally:
        if portfolio_receipt is not None:portfolio_receipt["work"]=work



def refine_incidence_blocks(blocks,storage,*,lease,intrinsic_work=0,feature_work=0,receipt=None,protect_fallback=False,reuse_incidence=False):
    """Offer invariant subset-orbit coordinates on every local block.

    Preserve the previous certified chart, including all acquired
    native rows and gathers. Spend only the residual shared lease.
    """
    from .incidence_features import compile_incidence
    from .intrinsic_features import LocalFeatures
    original=blocks;featured=isinstance(blocks,FeatureDigitBlocks)
    if featured:
        intrinsic=blocks.intrinsic;charts=list(blocks.charts)
    elif isinstance(blocks,IntrinsicDigitBlocks):
        intrinsic=blocks;charts=[None]*len(intrinsic.charts)
    else:
        intrinsic=IntrinsicDigitBlocks(blocks,(None,)*len(blocks.rows),blocks.rows,blocks.moves,
                      dict(work=intrinsic_work,original_width=sum(map(len,blocks.rows)),
                           width=sum(map(len,blocks.rows)),charts=(None,)*len(blocks.rows)))
        charts=[None]*len(intrinsic.charts)
    base=intrinsic.base;labels=len(base.moves);remaining=lease;work=0
    old_charts=tuple(charts)
    def charge(n):
        nonlocal remaining,work
        storage.check()
        if n>remaining:raise ProofUnavailable("INCIDENCE_PORTFOLIO_LEASE")
        remaining-=n;work+=n
    # Already materialized baseline factor ranges. The bare and
    # intrinsic one-hot rows exist too; only their gathers are new.
    ranges=[];offset=0;old_widths=[];old_radices=[]
    for i,(c,f) in enumerate(zip(intrinsic.charts,charts)):
        r=f.radices if f is not None else c.radices if c is not None else (len(base.rows[i]),)
        old_radices.append(r);ranges.append((offset,offset+len(r)));offset+=len(r)
        old_widths.append(f.width if f is not None else sum(r))
    changed=set();diagnostics={};cache={}
    # Exact raw action-set equality implies the same rooted local
    # incidence certificate; only original label ordering differs.
    # Cache only when another local domain could use it and even
    # the actual full-map comparison is cheaper than the witnessed
    # certificate acquisition. No guessed reuse probability.
    domain_counts={}
    if reuse_incidence:
        from collections import Counter
        domain_counts=Counter(map(len,base.rows))
    def assembly(i):
        if i in changed:return 2*len(base.rows[i])
        return 0 if featured else labels*sum(old_radices[i])
    def factorial_width(n):
        w=0;p=1
        while p<n:w+=1;p*=w
        return w
    order=sorted(range(len(charts)),key=lambda i:(factorial_width(len(base.rows[i]))-old_widths[i],i))
    for i in order:
        n=len(base.rows[i]);width=old_widths[i]
        if factorial_width(n)>=width:continue
        # Reserve the complete eventual native wrapper and the exact
        # new chart's (state ID -> coordinate) lookup before probing.
        reserve=(sum(assembly(j) for j in range(len(charts)) if j!=i)
                 +(max(assembly(i),3*n) if protect_fallback else 3*n))
        available=remaining-reserve
        if available<=0:continue
        r={};maps=tuple(m[i] for m in base.moves)
        try:
            key=None;key_work=labels*n
            if reuse_incidence and n in cache and available>=key_work*3+labels:
                # Each exact tuple hash reads the actual map entries.
                charge(2*key_work);available-=2*key_work
                key=frozenset(maps)
                cached=cache[n].get(key)
                if cached is not None:
                    owner,previous,by=cached;old=previous.factors[0]
                    if old.width<width:
                        from .intrinsic_features import Feature
                        charge(key_work+labels);storage.retain(storage.tuple_bytes(labels)+3*storage.pointer)
                        f=Feature(old.partition,old.rows,tuple(by[m] for m in maps))
                        charts[i]=LocalFeatures((f,),previous.lookup,3*key_work+labels)
                        changed.add(i);diagnostics[i]=dict(work=3*key_work+labels,reuse_from=owner)
                        continue
            f=compile_incidence(maps,storage,lease=available,limit=width,receipt=r)
            charge(r.get("work",0));diagnostics[i]=r
            if f is None:continue
            charge(n);storage.retain(n*(storage.tuple_bytes(1)+4*storage.pointer))
            lookup={(j,):j for j in range(n)}
            charts[i]=LocalFeatures((f,),lookup,r.get("work",0)+n)
            changed.add(i)
            if reuse_incidence and domain_counts.get(n,0)>1:
                # Worst full read bound: key (if absent), label map
                # indexing and one later exact lookup. A cache which
                # cannot pay even on a hit is not worth acquiring.
                store_work=key_work+(key_work if key is None else 0)+labels
                future_work=3*key_work+labels
                committed=sum(assembly(j) for j in range(len(charts)))
                if r.get("work",0)>store_work+future_work and store_work<=remaining-committed:
                    charge(store_work);storage.retain(labels*4*storage.pointer)
                    if key is None:key=frozenset(maps)
                    cache.setdefault(n,{})[key]=(i,charts[i],dict(zip(maps,f.gathers)))
        except (ProofUnavailable,MemoryError):break
    if receipt is not None:receipt.update(work=work,incidence_diagnostics=diagnostics)
    if not changed:return original
    rows=[];catalogues=[];indices=[];local=[];materialized={}
    try:
        for i,(lo,hi) in enumerate(ranges):
            if i in changed:
                f=charts[i].factors[0];q=f.radix
                old=materialized.get(id(f.rows)) if reuse_incidence else None
                if old is None:
                    charge(2*q);storage.retain(q*(storage.tuple_bytes(1)+4*storage.pointer))
                    old=(tuple((j,) for j in range(q)),{row:j for j,row in enumerate(f.rows)})
                    if reuse_incidence:materialized[id(f.rows)]=old
                else:storage.retain(3*storage.pointer)
                rows.append(old[0]);catalogues.append(f.rows);indices.append(old[1]);local.append(f.gathers)
            elif featured:
                rows.extend(blocks.rows[lo:hi]);catalogues.extend(blocks.native_catalogues[lo:hi])
                indices.extend(blocks.native_indices[lo:hi])
                local.extend(tuple(m[j] for m in blocks.gathers) for j in range(lo,hi))
            else:
                rows.extend(intrinsic.rows[lo:hi]);catalogues.extend([None]*(hi-lo));indices.extend([None]*(hi-lo))
                for j in range(lo,hi):
                    q=len(intrinsic.rows[j]);charge(labels*q);storage.retain(labels*storage.tuple_bytes(q))
                    invs=[]
                    for m in intrinsic.moves:
                        inv=[0]*q
                        for a,b in enumerate(m[j]):inv[b]=a
                        invs.append(tuple(inv))
                    local.append(tuple(invs))
        if prod(map(len,rows))!=base.codec.domain:raise RuntimeError("INCIDENCE_BLOCK_CARDINALITY")
        return FeatureDigitBlocks(intrinsic,tuple(charts),tuple(rows),tuple(catalogues),tuple(indices),
                  tuple(zip(*local)),dict(work=feature_work+work,lease=feature_work+lease,
                     incidence_work=work,incidence_blocks=tuple(sorted(changed)),incidence_diagnostics=diagnostics,
                     coarsening=featured and blocks.facts["coarsening"],
                     widths=tuple(len(r[0]) if r is not None else len(a) for r,a in zip(catalogues,rows)),
                     charts=tuple(dict(work=f.work,radices=f.radices,width=f.width) if f is not None else None for f in charts)))
    except (ProofUnavailable,MemoryError):return original
    finally:
        if receipt is not None:receipt.update(work=work,incidence_diagnostics=diagnostics)



def refine_root_function_blocks(base,storage,*,input_lease):
    """Reinvest replaced group-acquisition work, preserve old refinement."""
    from .multiset_width_bound import narrower_multiset_product
    # The original path had separate group and coordinate leases.
    # Reallocate only the former's unused source work to incidence
    # and arithmetic exclusion, keeping the full old refinement lease.
    available=max(0,input_lease-base.work);incidence_receipt={};bound={}
    best=refine_incidence_blocks(base,storage,lease=available,receipt=incidence_receipt)
    inc_work=incidence_receipt.get("work",0)
    def width(blocks):
        return sum(blocks.widths) if isinstance(blocks,FeatureDigitBlocks) else sum(map(len,blocks.rows))
    if best is not base:
        possible=narrower_multiset_product(base.codec.domain,width(best),storage,
                                           lease=available-inc_work,receipt=bound)
        if possible is False:
            return best,dict(incidence=incidence_receipt,arithmetic=bound,legacy_refinement_work=0,
                             acquisition_work=base.work+inc_work+bound.get("work",0))
    intrinsic_receipt={};feature_receipt={}
    alternative=refine_intrinsic_blocks(base,storage,lease=input_lease,receipt=intrinsic_receipt)
    old_work=intrinsic_receipt.get("work",0)
    if isinstance(alternative,IntrinsicDigitBlocks):
        alternative=refine_feature_blocks(alternative,storage,lease=input_lease-old_work,
                                             coarsen=True,portfolio_receipt=feature_receipt)
    old_work+=feature_receipt.get("work",0)
    if width(alternative)<=width(best):best=alternative
    return best,dict(incidence=incidence_receipt,arithmetic=bound,legacy_refinement_work=old_work,
                     acquisition_work=base.work+inc_work+bound.get("work",0)+old_work)



def merge_direct_charts(base,a,b,storage,*,lease,receipt=None):
    """Choose already certified local charts jointly, without replay."""
    work=0
    def charge(n):
        nonlocal work
        storage.check()
        if work+n>lease:raise ProofUnavailable("DIRECT_MERGE_LEASE")
        work+=n
    def components(plan):
        featured=isinstance(plan,FeatureDigitBlocks)
        intrinsic=plan.intrinsic if featured else plan if isinstance(plan,IntrinsicDigitBlocks) else None
        cs=intrinsic.charts if intrinsic is not None else (None,)*len(base.rows)
        fs=plan.charts if featured else (None,)*len(base.rows)
        off=ioff=0;result=[]
        for i,(c,f) in enumerate(zip(cs,fs)):
            ir=c.radices if c is not None else (len(base.rows[i]),)
            r=f.radices if f is not None else ir
            size=len(r);isize=len(ir)
            native_rows=plan.rows[off:off+size]
            if featured:
                catalogue=plan.native_catalogues[off:off+size];index=plan.native_indices[off:off+size]
                gathers=tuple(tuple(m[j] for m in plan.gathers) for j in range(off,off+size))
                width=f.width if f is not None else sum(r)
            else:
                catalogue=(None,)*size;index=(None,)*size;gathers=None;width=sum(r)
            raw=intrinsic if intrinsic is not None else base
            irows=raw.rows[ioff:ioff+isize]
            imoves=tuple(m[ioff:ioff+isize] for m in raw.moves)
            result.append((width,c,f,native_rows,catalogue,index,gathers,irows,imoves))
            off+=size;ioff+=isize
        return result
    def total_width(plan):
        return sum(plan.widths) if isinstance(plan,FeatureDigitBlocks) else sum(map(len,plan.rows))
    fallback=a if total_width(a)<=total_width(b) else b
    try:
        storage.fits((len(a.rows)+len(b.rows))*(len(base.moves)+10)*storage.pointer)
        left,right=components(a),components(b)
    except (ProofUnavailable,MemoryError):return fallback
    choose=[x if x[0]<=y[0] else y for x,y in zip(left,right)]
    if all(x is y for x,y in zip(choose,left)):return a
    if all(x is y for x,y in zip(choose,right)):return b
    try:
        cs=[];fs=[];rows=[];catalogues=[];indices=[];gathers=[];irows=[];imoves=[[] for _ in base.moves]
        for width,c,f,r,cat,index,local,ir,im in choose:
            cs.append(c);fs.append(f);rows.extend(r);catalogues.extend(cat);indices.extend(index);irows.extend(ir)
            for dst,m in zip(imoves,im):dst.extend(m)
            if local is None:
                for j,rr in enumerate(r):
                    q=len(rr);charge(q*len(im));storage.retain(len(im)*storage.tuple_bytes(q))
                    invs=[]
                    for m in im:
                        inv=[0]*q
                        for x,y in enumerate(m[j]):inv[y]=x
                        invs.append(tuple(inv))
                    gathers.append(tuple(invs))
            else:gathers.extend(local)
        storage.retain(sum(storage.tuple_bytes(len(x)) for x in (rows,catalogues,indices,gathers,irows,cs,fs))
                       +sum(storage.tuple_bytes(len(x)) for x in imoves))
        if prod(map(len,rows))!=base.codec.domain:raise RuntimeError("DIRECT_MERGE_CARDINALITY")
        intrinsic=IntrinsicDigitBlocks(base,tuple(cs),tuple(irows),tuple(map(tuple,imoves)),
                        dict(work=0,charts=tuple(c.facts if c is not None else None for c in cs),
                             original_width=sum(map(len,base.rows)),width=sum(map(len,irows))))
        return FeatureDigitBlocks(intrinsic,tuple(fs),tuple(rows),tuple(catalogues),tuple(indices),
                    tuple(zip(*gathers)),dict(work=work,lease=lease,coarsening=True,
                      merged_direct_charts=True,widths=tuple(len(cat[0]) if cat is not None else len(row)
                          for row,cat in zip(rows,catalogues)),
                      charts=tuple(dict(work=f.work,radices=f.radices,width=f.width) if f is not None else None for f in fs)))
    except (ProofUnavailable,MemoryError):return fallback
    finally:
        if receipt is not None:receipt["work"]=work


def refine_localized_product_blocks(base,storage,*,input_lease,prior_work=0,reuse_incidence=False):
    """Reallocate eliminated group and carry probes to coordinate arms."""
    from .multiset_width_bound import narrower_multiset_product
    # The previous path has source lease L for group acquisition,
    # 2L for digit carries and L for intrinsic refinement. Use at
    # most 2L total for direct acquisition/incidence/bound, leaving
    # the full original refinement lease if a smaller chart is possible.
    available=max(0,2*input_lease-prior_work-base.work)
    ir={};bound={}
    best=refine_incidence_blocks(base,storage,lease=available,receipt=ir,protect_fallback=True,
                                 reuse_incidence=reuse_incidence)
    ic=ir.get("work",0)
    def width(blocks):
        return sum(blocks.widths) if isinstance(blocks,FeatureDigitBlocks) else sum(map(len,blocks.rows))
    if best is not base:
        possible=narrower_multiset_product(base.codec.domain,width(best),storage,lease=available-ic,receipt=bound)
        if possible is False:
            return best,dict(incidence=ir,arithmetic=bound,legacy_refinement_work=0,merge_work=0,
                             acquisition_work=prior_work+base.work+ic+bound.get("work",0))
    qi={};fi={}
    alternative=refine_intrinsic_blocks(base,storage,lease=input_lease,receipt=qi)
    old_work=qi.get("work",0)
    if isinstance(alternative,IntrinsicDigitBlocks):
        alternative=refine_feature_blocks(alternative,storage,lease=input_lease-old_work,
                                           coarsen=True,portfolio_receipt=fi)
    old_work+=fi.get("work",0)
    merge={}
    result=merge_direct_charts(base,best,alternative,storage,
            lease=max(0,available-ic-bound.get("work",0)+input_lease-old_work),receipt=merge)
    return result,dict(incidence=ir,arithmetic=bound,legacy_refinement_work=old_work,
              merge_work=merge.get("work",0),
              acquisition_work=prior_work+base.work+ic+bound.get("work",0)+old_work+merge.get("work",0))



@dataclass
class SchreierProductGraph:
    source_digest: str
    graph: object
    start: tuple
    positions: tuple
    physical_rows: tuple
    physical_index: tuple
    blocks: DigitBlocks
    facts: dict

    @property
    def hull_size(self):return self.blocks.codec.domain

    def decode(self,state):
        codes=[];off=0
        features=isinstance(self.blocks,FeatureDigitBlocks)
        widths=self.blocks.widths if features else tuple(map(len,self.blocks.rows))
        for i,rows in enumerate(self.blocks.rows):
            width=widths[i]
            v=state[off:off+width];off+=width
            if features and self.blocks.native_indices[i] is not None:
                code=self.blocks.native_indices[i].get(tuple(v))
                if code is None:raise ValueError("SCHREIER_NATIVE_FEATURE")
                codes.append(code);continue
            if len(v)!=len(rows) or v.count(1)!=1 or any(x not in (0,1) for x in v):
                raise ValueError("SCHREIER_NATIVE_ONEHOT")
            codes.append(v.index(1))
        if off!=len(state):raise ValueError("SCHREIER_NATIVE_WIDTH")
        physical=self.blocks.decode(codes);out=list(self.start)
        for at,rows,i in zip(self.positions,self.physical_rows,physical):
            for j,v in zip(at,rows[i]):out[j]=v
        return out

    def encode(self,state):
        if len(state)!=len(self.start):raise ValueError("SCHREIER_SOURCE_WIDTH")
        physical=[]
        for at,lookup in zip(self.positions,self.physical_index):
            i=lookup.get(tuple(state[j] for j in at))
            if i is None:raise ValueError("SCHREIER_SOURCE_LOCAL_ORBIT")
            physical.append(i)
        codes=self.blocks.encode(physical)
        if codes is None:raise ValueError("SCHREIER_SOURCE_TUPLE_ORBIT")
        if isinstance(self.blocks,FeatureDigitBlocks):
            native=[v for r,cat,i in zip(self.blocks.rows,self.blocks.native_catalogues,codes)
                    for v in (cat[i] if cat is not None else tuple(int(j==i) for j in range(len(r))))]
        else:native=[int(j==i) for rows,i in zip(self.blocks.rows,codes) for j in range(len(rows))]
        if self.decode(native)!=list(state):raise ValueError("SCHREIER_SOURCE_FIXED_COORDINATES")
        return native

    def proof(self):
        from hashlib import sha256
        import json
        from .root_function_coordinates import RootFunctionCodec
        from .independent_product_coordinates import IndependentProductCodec,TriangularProductCodec
        from .separable_dependency_coordinates import SeparableTupleCodec
        from .multi_separable_coordinates import MultiSeparableTupleCodec
        direct=isinstance(self.blocks.codec,RootFunctionCodec)
        localized=isinstance(self.blocks.codec,IndependentProductCodec)
        triangular=isinstance(self.blocks.codec,TriangularProductCodec)
        separable=isinstance(self.blocks.codec,SeparableTupleCodec)
        multi=isinstance(self.blocks.codec,MultiSeparableTupleCodec)
        if direct:
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.representative,self.blocks.codec.table)
        elif localized:
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.radix,self.blocks.codec.local_words)
        elif triangular:
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.radix,self.blocks.codec.stages)
        elif separable:
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.radix,self.blocks.codec.sources,self.blocks.codec.target,
                     self.blocks.codec.target_maps,self.blocks.codec.witness_words)
        elif multi:
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.radix,self.blocks.codec.sources,self.blocks.codec.targets,
                     self.blocks.codec.target_catalogs,self.blocks.codec.witness_words)
        else:
            certificate=self.blocks.codec.certificate
            decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                     self.blocks.codec.values,certificate.forwards,certificate.inverses,certificate.maps)
        featured=isinstance(self.blocks,FeatureDigitBlocks)
        refined=featured or isinstance(self.blocks,IntrinsicDigitBlocks)
        if refined:decoder=decoder+(self.blocks.intrinsic_partitions,)
        if featured:decoder=decoder+(tuple(tuple(f.partition for f in c.factors) if c is not None else None
                                            for c in self.blocks.charts),self.blocks.native_catalogues)
        return dict(schema=1,kind="root-function-product-v1" if direct else "localized-product-v1" if localized else "triangular-product-v1" if triangular else ("separable-dependency-v2" if self.facts.get("separable_early_policy") else "separable-dependency-v1") if separable else "multi-separable-dependency-v1" if multi else ("schreier-product-v5" if self.blocks.facts.get("incidence_blocks") else "schreier-product-v4" if self.blocks.facts["coarsening"] else "schreier-product-v3") if featured else "schreier-product-v2" if refined else "schreier-product-v1",
                    original_graph_sha256=self.source_digest,
                    native_graph_sha256=self.graph.digest(),original_state_elements=len(self.start),
                    native_state_elements=self.graph.state_elements,reachable_states=self.hull_size,
                    decoder_sha256=sha256(json.dumps(decoder,separators=(",",":"),sort_keys=True).encode()).hexdigest())


def compile_schreier_product_graph(graph,storage,*,maximum_elements=None,intrinsic=True,features=True,coarsen=True,incidence=True,direct=True,localized=True,triangular=True,separable=True,early_separable=True,multi_separable=True):
    """Produce an ordinary native permutation graph only on a strict
    certified width reduction. Preserve source labels and physical rows.
    This is a structural candidate, not a measured GPU selection.
    """
    from .commuting_nearest import _matrix_factors,_permutation_factors
    from .factor_stabilizers import compile_tuple_orbit
    from .graph_definition import GraphDefinition
    check=storage.check
    try:
        extract=_matrix_factors if graph.action_kind=="matrix" else _permutation_factors
        factors=extract(graph,storage,allow_dense_shared=True)
        direct_enabled=direct and intrinsic and features and coarsen and incidence
        if not factors or len(factors)<2 and not direct_enabled:return None
        positions,rows,maps=zip(*factors);moves=tuple(zip(*maps));f=len(rows);g=len(moves)
        limit=graph.state_elements if maximum_elements is None else min(graph.state_elements,maximum_elements+1)
        input_lease=max(sum(len(r)*g for r in rows),
                        sum(len(r)*len(r[0])*len({m[i] for m in moves}) for i,r in enumerate(rows)))
        direct_receipt={};root_blocks=None
        if direct_enabled:
            from .root_function_coordinates import compile_root_function
            root_blocks=compile_root_function(rows,moves,storage,lease=input_lease,receipt=direct_receipt)
        localized_receipt={};localized_blocks=None;triangular_attempt=None
        separable_receipt={};separable_blocks=None;multi_receipt={}
        if direct_enabled and localized and root_blocks is None and len(factors)>1:
            from .independent_product_coordinates import compile_independent_product
            lease=max(0,input_lease-direct_receipt.get("work",0))
            def early_probe(supports,local_orbits):
                nonlocal separable_blocks,separable_receipt,multi_receipt
                if not separable or not early_separable or len(rows)<=2:return False
                if multi_separable and len(rows)>=4:
                    # An actual singleton-support nonidentity label
                    # changes this factor alone at some reachable
                    # value. It is mandatory in any injective source
                    # projection. This exact lower set proposes a
                    # joint omission of the remaining observables.
                    mandatory=set();selection=0
                    for mask in supports.values():
                        storage.check();selection+=1
                        if mask.bit_count()==1:mandatory.add(mask.bit_length()-1)
                    multi_receipt=dict(work=selection,mandatory=tuple(sorted(mandatory)),
                                       selection_work=selection,status="NO_PROPOSAL")
                    if len(mandatory)>=2 and len(rows)-len(mandatory)>=2:
                        from .multi_separable_coordinates import compile_multi_separable_coordinates
                        r={};separable_blocks=compile_multi_separable_coordinates(rows,moves,mandatory,storage,
                                          lease=max(0,2*input_lease-selection),receipt=r)
                        multi_receipt=dict(r,work=selection+r.get("work",0),mandatory=tuple(sorted(mandatory)),
                                           selection_work=selection)
                        if separable_blocks is not None:
                            separable_blocks.work+=selection
                            return True
                # Removing one target can create a new singleton
                # label on incomplete source i only from support {i,t}.
                # Intersect these necessary actual target sets.
                neighbors=[0]*len(rows);selection=0
                for mask in supports.values():
                    storage.check();selection+=1
                    if mask.bit_count()==2:
                        low=mask&-mask;high=mask^low
                        neighbors[low.bit_length()-1]|=high
                        neighbors[high.bit_length()-1]|=low
                possible=(1<<len(rows))-1
                for i,(r,n) in enumerate(zip(rows,local_orbits)):
                    if n<len(r):selection+=1;possible&=neighbors[i]|(1<<i)
                targets=tuple(i for i in range(len(rows)) if possible>>i&1)
                separable_receipt=dict(work=selection,selection_work=selection,early_targets=targets,attempts=())
                if not targets or selection>=input_lease:return False
                from .separable_dependency_coordinates import compile_separable_coordinates
                r={};separable_blocks=compile_separable_coordinates(rows,moves,storage,
                     lease=input_lease-selection,receipt=r,targets=targets,singleton_only=True)
                separable_receipt.update(work=selection+r.get("work",0),attempts=r.get("attempts",()))
                if separable_blocks is not None:separable_blocks.work+=selection
                return separable_blocks is not None
            localized_blocks=compile_independent_product(rows,moves,storage,
                    lease=lease,receipt=localized_receipt,triangular=triangular,
                    after_singletons=early_probe if separable and early_separable else None)
            # A failed full-product proof may mean that a small
            # joint observable depends on an independent product.
            # Buy a factorized equivariance certificate, not a
            # full table of that possibly exponential product.
            if separable and localized_blocks is None and separable_blocks is None and len(factors)>2:
                from .separable_dependency_coordinates import compile_separable_coordinates
                prior_sep=separable_receipt.get("work",0);r={}
                old_attempts=separable_receipt.get("attempts",())
                excluded={a["target"] for a in old_attempts if a.get("status") in
                          ("LABEL_COLLISION","EQUIVARIANCE_REFUTED","TARGET_NOT_SURJECTIVE")}
                separable_blocks=compile_separable_coordinates(rows,moves,storage,
                    lease=max(0,input_lease-prior_sep),receipt=r,
                    targets=tuple(i for i in range(len(rows)) if i not in excluded))
                separable_receipt.update(work=prior_sep+r.get("work",0),attempts=old_attempts+r.get("attempts",()))
                if separable_blocks is not None:separable_blocks.work+=prior_sep
            # A complete projected failure dominates the old proof
            # language (old localized powers are powers of the new,
            # smaller projected LCM powers; old commutators project).
            # A resource refusal does not: preserve the old candidate.
            if triangular and localized_blocks is None and separable_blocks is None and localized_receipt.get("status")=="DEFERRED":
                triangular_attempt=localized_receipt;localized_receipt={}
                localized_blocks=compile_independent_product(rows,moves,storage,
                            lease=lease,receipt=localized_receipt)
        if root_blocks is not None:
            codec=root_blocks.codec
            bound=1
            for i in range(2,limit):
                bound*=i
                if bound>=codec.domain:break
            if bound<codec.domain:return None
            blocks,portfolio=refine_root_function_blocks(root_blocks,storage,input_lease=input_lease)
            info=dict(status="CERTIFIED",input_lease=input_lease,witness_floor=codec.domain,
                      root_function=direct_receipt,root_function_portfolio=portfolio)
        elif localized_blocks is not None:
            codec=localized_blocks.codec
            bound=1
            for i in range(2,limit):
                bound*=i
                if bound>=codec.domain:break
            if bound<codec.domain:return None
            from .independent_product_coordinates import TriangularProductCodec
            blocks,portfolio=refine_localized_product_blocks(localized_blocks,storage,input_lease=input_lease,
                     prior_work=direct_receipt.get("work",0),
                     reuse_incidence=isinstance(codec,TriangularProductCodec))
            info=dict(status="CERTIFIED",input_lease=input_lease,witness_floor=codec.domain,
                      direct_root_attempt=direct_receipt,localized_product=localized_receipt,
                      localized_product_portfolio=portfolio)
            if separable_receipt:info["separable_dependency_attempt"]=separable_receipt
            if multi_receipt:info["multi_separable_dependency_attempt"]=multi_receipt
            if triangular_attempt is not None:info["triangular_attempt"]=triangular_attempt
            discarded=(separable_receipt.get("work",0)+multi_receipt.get("work",0)
                       +(triangular_attempt or {}).get("work",0))
            if discarded:info["localized_product_total_acquisition_work"]=portfolio["acquisition_work"]+discarded
        elif separable_blocks is not None:
            from .grouped_local_coordinates import refine_grouped_local_blocks
            from .multi_separable_coordinates import MultiSeparableTupleCodec
            codec=separable_blocks.codec
            bound=1
            for i in range(2,limit):
                bound*=i
                if bound>=codec.domain:break
            if bound<codec.domain:return None
            prior=direct_receipt.get("work",0)+localized_receipt.get("work",0)+separable_blocks.work
            # The historical source geometry cap includes group L,
            # carry 2L and intrinsic L. Reallocate only unused work
            # after every actual discarded/accepted direct probe.
            refinement={};blocks=refine_grouped_local_blocks(separable_blocks,storage,
                              lease=max(0,4*input_lease-prior),receipt=refinement)
            info=dict(status="CERTIFIED",input_lease=input_lease,witness_floor=codec.domain,
                      direct_root_attempt=direct_receipt,localized_product_attempt=localized_receipt,
                      separable_dependency=separable_receipt,grouped_local_refinement=refinement,
                      multi_separable_dependency=multi_receipt,
                      separable_early_policy=early_separable,
                      separable_total_acquisition_work=prior+refinement.get("work",0))
            if multi_receipt and not isinstance(codec,MultiSeparableTupleCodec):
                info["separable_total_with_discarded_work"]=info["separable_total_acquisition_work"]+multi_receipt.get("work",0)
        else:
            if len(factors)<2:return None
            info={}
            c=compile_tuple_orbit(rows,moves,storage,lease=input_lease,geometry_unit=f*g,
                                  receipt=info,optimize_splits=True)
            if c is None:return None
            codec=SchreierDigits.from_certificate(c)
            # Even perfectly independent nontrivial digits cannot use
            # fewer one-hot elements than their sum. This excludes this
            # particular representation, not other compact encodings.
            if intrinsic and features:
                # A product of local permutation orbits of total width W
                # is bounded by W!, even for colored (not onehot) rows.
                bound=1
                for i in range(2,limit):
                    bound*=i
                    if bound>=codec.domain:break
                if bound<codec.domain:return None
            elif intrinsic:
                from .intrinsic_quotients import _prime_sum
                # Any full Cartesian factorization of the digit product
                # needs at least the sum of its prime factors.
                if sum(_prime_sum(x,lambda n:check()) for x in codec.radix if x>1)>=limit:return None
            elif sum(x for x in codec.radix if x>1)>=limit:return None
            blocks=compile_digit_blocks(codec,moves,storage,lease=2*input_lease)
            if blocks is None:return None
            intrinsic_receipt={};feature_receipt={}
            if intrinsic:blocks=refine_intrinsic_blocks(blocks,storage,lease=input_lease,receipt=intrinsic_receipt)
            intrinsic_work=intrinsic_receipt.get("work",0)
            if intrinsic and features and isinstance(blocks,IntrinsicDigitBlocks):
                blocks=refine_feature_blocks(blocks,storage,lease=input_lease-intrinsic_work,
                                              coarsen=coarsen,portfolio_receipt=feature_receipt)
            feature_work=feature_receipt.get("work",0)
            if intrinsic and features and coarsen and incidence and intrinsic_work+feature_work<input_lease:
                blocks=refine_incidence_blocks(blocks,storage,lease=input_lease-intrinsic_work-feature_work,
                                               intrinsic_work=intrinsic_work,feature_work=feature_work)
            if direct_receipt:info["direct_root_attempt"]=direct_receipt
            if localized_receipt:info["localized_product_attempt"]=localized_receipt
            if triangular_attempt is not None:info["triangular_attempt"]=triangular_attempt
            if separable_receipt:info["separable_dependency_attempt"]=separable_receipt
            if multi_receipt:info["multi_separable_dependency_attempt"]=multi_receipt
            info["direct_proposal_work"]=sum(x.get("work",0) for x in
                     (direct_receipt,localized_receipt,triangular_attempt or {},separable_receipt,multi_receipt))
        featured=isinstance(blocks,FeatureDigitBlocks)
        width=sum(blocks.widths) if featured else sum(map(len,blocks.rows))
        if not width or width>=limit:return None
        start=([v for r,cat in zip(blocks.rows,blocks.native_catalogues)
                for v in (cat[0] if cat is not None else tuple(int(j==0) for j in range(len(r))))]
                if featured else [int(j==0) for r in blocks.rows for j in range(len(r))])
        generators=[]
        storage.fits(g*storage.tuple_bytes(width)+storage.tuple_bytes(width))
        for move in (blocks.gathers if featured else blocks.moves):
            check();out=[];off=0
            for m in move:
                if featured:inv=m
                else:
                    inv=[0]*len(m)
                    for x,y in enumerate(m):inv[y]=x
                out.extend(off+x for x in inv);off+=len(m)
            generators.append(out)
        native=GraphDefinition.permutation(generators,start,generator_names=graph.generator_names,
                     expected_max_unique_states=codec.domain if codec.domain<1<<64 else None)
        lookup=tuple({state:i for i,state in enumerate(r)} for r in rows)
        plan=SchreierProductGraph(graph.digest(),native,tuple(graph.start),positions,rows,lookup,blocks,
                  dict(info,block_work=blocks.intrinsic.base.work if featured else blocks.base.work if isinstance(blocks,IntrinsicDigitBlocks) else blocks.work,
                       block_boundaries=blocks.boundaries,
                       intrinsic_quotients=blocks.intrinsic.facts if featured else blocks.facts if isinstance(blocks,IntrinsicDigitBlocks) else None,
                       intrinsic_features=blocks.facts if featured else None))
        if plan.decode(native.start)!=graph.start or plan.encode(graph.start)!=native.start:
            raise RuntimeError("SCHREIER_GRAPH_ROOT")
        return plan
    except (ProofUnavailable,MemoryError,RecursionError):return None



def restore_schreier_product_graph(original,supplied):
    """Reacquire the exact decoder from the original action, never
    trust externally supplied graph dimensions or decoder hashes.
    """
    from .structural_storage import ProofStorage
    if (not isinstance(supplied,dict) or supplied.get("kind") not in ("schreier-product-v1","schreier-product-v2","schreier-product-v3","schreier-product-v4","schreier-product-v5","root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1")
            or supplied.get("schema")!=1 or supplied.get("original_graph_sha256")!=original.digest()
            or type(supplied.get("native_state_elements")) is not int
            or not 0<supplied["native_state_elements"]<original.state_elements):
        return None
    plan=compile_schreier_product_graph(original,ProofStorage(None),
                                         maximum_elements=supplied["native_state_elements"],
                                         intrinsic=supplied["kind"]!="schreier-product-v1",
                                         features=supplied["kind"] in ("schreier-product-v3","schreier-product-v4","schreier-product-v5","root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         coarsen=supplied["kind"] in ("schreier-product-v4","schreier-product-v5","root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         incidence=supplied["kind"] in ("schreier-product-v5","root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         direct=supplied["kind"] in ("root-function-product-v1","localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         localized=supplied["kind"] in ("localized-product-v1","triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         triangular=supplied["kind"] in ("triangular-product-v1","separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"),
                                         separable=supplied["kind"] in ("separable-dependency-v1","separable-dependency-v2","multi-separable-dependency-v1"), early_separable=supplied["kind"] in ("separable-dependency-v2","multi-separable-dependency-v1"),
                                         multi_separable=supplied["kind"]=="multi-separable-dependency-v1")
    if plan is None or plan.proof()!=dict(supplied):return None
    return plan
