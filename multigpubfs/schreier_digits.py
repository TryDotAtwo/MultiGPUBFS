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


def refine_intrinsic_blocks(blocks,storage,*,lease):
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
            receipt={}
            local=tuple(m[i] for m in blocks.moves)
            chart=decompose_local_maps(local,storage,lease=remaining,receipt=receipt)
            charge(receipt.get("work",0))
            if chart is not None:charts[i]=chart
            storage.refresh()
    except (ProofUnavailable,MemoryError):pass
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
        for rows in self.blocks.rows:
            v=state[off:off+len(rows)];off+=len(rows)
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
        native=[int(j==i) for rows,i in zip(self.blocks.rows,codes) for j in range(len(rows))]
        if self.decode(native)!=list(state):raise ValueError("SCHREIER_SOURCE_FIXED_COORDINATES")
        return native

    def proof(self):
        from hashlib import sha256
        import json
        certificate=self.blocks.codec.certificate
        decoder=(self.start,self.positions,self.physical_rows,self.blocks.boundaries,
                 self.blocks.codec.values,certificate.forwards,certificate.inverses,certificate.maps)
        refined=isinstance(self.blocks,IntrinsicDigitBlocks)
        if refined:decoder=decoder+(self.blocks.intrinsic_partitions,)
        return dict(schema=1,kind="schreier-product-v2" if refined else "schreier-product-v1",
                    original_graph_sha256=self.source_digest,
                    native_graph_sha256=self.graph.digest(),original_state_elements=len(self.start),
                    native_state_elements=self.graph.state_elements,reachable_states=self.hull_size,
                    decoder_sha256=sha256(json.dumps(decoder,separators=(",",":"),sort_keys=True).encode()).hexdigest())


def compile_schreier_product_graph(graph,storage,*,maximum_elements=None,intrinsic=True):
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
        if factors is None or len(factors)<2:return None
        positions,rows,maps=zip(*factors);moves=tuple(zip(*maps));f=len(rows);g=len(moves)
        limit=graph.state_elements if maximum_elements is None else min(graph.state_elements,maximum_elements+1)
        input_lease=max(sum(len(r)*g for r in rows),
                        sum(len(r)*len(r[0])*len({m[i] for m in moves}) for i,r in enumerate(rows)))
        info={}
        c=compile_tuple_orbit(rows,moves,storage,lease=input_lease,geometry_unit=f*g,
                              receipt=info,optimize_splits=True)
        if c is None:return None
        codec=SchreierDigits.from_certificate(c)
        # Even perfectly independent nontrivial digits cannot use
        # fewer one-hot elements than their sum. This excludes this
        # particular representation, not other compact encodings.
        if intrinsic:
            from .intrinsic_quotients import _prime_sum
            # Any full Cartesian factorization of the digit product
            # needs at least the sum of its prime factors.
            if sum(_prime_sum(x,lambda n:check()) for x in codec.radix if x>1)>=limit:return None
        elif sum(x for x in codec.radix if x>1)>=limit:return None
        blocks=compile_digit_blocks(codec,moves,storage,lease=2*input_lease)
        if blocks is None:return None
        if intrinsic:blocks=refine_intrinsic_blocks(blocks,storage,lease=input_lease)
        width=sum(map(len,blocks.rows))
        if not width or width>=limit:return None
        start=[int(j==0) for r in blocks.rows for j in range(len(r))]
        generators=[]
        storage.fits(g*storage.tuple_bytes(width)+storage.tuple_bytes(width))
        for move in blocks.moves:
            check();out=[];off=0
            for m in move:
                inv=[0]*len(m)
                for x,y in enumerate(m):inv[y]=x
                out.extend(off+x for x in inv);off+=len(m)
            generators.append(out)
        native=GraphDefinition.permutation(generators,start,generator_names=graph.generator_names,
                     expected_max_unique_states=codec.domain if codec.domain<1<<64 else None)
        lookup=tuple({state:i for i,state in enumerate(r)} for r in rows)
        plan=SchreierProductGraph(graph.digest(),native,tuple(graph.start),positions,rows,lookup,blocks,
                  dict(info,block_work=blocks.base.work if isinstance(blocks,IntrinsicDigitBlocks) else blocks.work,
                       block_boundaries=blocks.boundaries,
                       intrinsic_quotients=blocks.facts if isinstance(blocks,IntrinsicDigitBlocks) else None))
        if plan.decode(native.start)!=graph.start or plan.encode(graph.start)!=native.start:
            raise RuntimeError("SCHREIER_GRAPH_ROOT")
        return plan
    except (ProofUnavailable,MemoryError,RecursionError):return None



def restore_schreier_product_graph(original,supplied):
    """Reacquire the exact decoder from the original action, never
    trust externally supplied graph dimensions or decoder hashes.
    """
    from .structural_storage import ProofStorage
    if (not isinstance(supplied,dict) or supplied.get("kind") not in ("schreier-product-v1","schreier-product-v2")
            or supplied.get("schema")!=1 or supplied.get("original_graph_sha256")!=original.digest()
            or type(supplied.get("native_state_elements")) is not int
            or not 0<supplied["native_state_elements"]<original.state_elements):
        return None
    plan=compile_schreier_product_graph(original,ProofStorage(None),
                                         maximum_elements=supplied["native_state_elements"],
                                         intrinsic=supplied["kind"]=="schreier-product-v2")
    if plan is None or plan.proof()!=dict(supplied):return None
    return plan
