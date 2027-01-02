"""Exact maximal cyclic grade of a finite reversible tuple orbit.

A lifted Schreier certificate computes the phase subgroup of the actual
root stabilizer without enumerating the global physical orbit.
"""
from collections import Counter
from dataclasses import dataclass,replace
from math import gcd,lcm,prod
from sys import getsizeof

from .factor_stabilizers import compile_tuple_orbit
from .structural_storage import ProofUnavailable,optional_proof
from .rolling_graded_permutation import inverse_order


@dataclass(frozen=True)
class LiftedTupleGrade:
    certificate:object
    period:int
    modulus:int
    local_values:tuple
    local_indices:tuple
    digit_values:tuple
    digit_indices:tuple
    phase_digits:tuple
    suffix_counts:tuple
    labels:tuple
    moves:tuple
    inverse_moves:tuple
    return_bounds:tuple
    work:int
    positive_words:tuple=()

    @property
    def radices(self):return tuple(map(len,self.digit_values))
    @property
    def domain(self):return prod(self.radices)
    @property
    def class_size(self):return self.domain//self.period
    @property
    def history(self):return (max(self.return_bounds)+1)//self.period

    @optional_proof
    def shorten_to_capacity(self,history_limit,check,*,receipt=None):
        """Exact positive relations on the actual projected tuple orbit.

        Each local projection is surjective by construction. Since
        actions are componentwise, equality on all reachable tuples
        is exactly equality of the maps on these local projections.
        No global orbit or residual digit table is needed for search.
        """
        from .positive_map_words import positive_inverse_words
        if type(history_limit) is not int or not 1<=history_limit<self.history:return None
        identity=tuple(tuple(range(len(v))) for v in self.local_values)
        def compose(a,b):
            check();return tuple(tuple(x[y] for y in row) for x,row in zip(a,b))
        words=positive_inverse_words(identity,self.moves,self.inverse_moves,self.period,
            history_limit*self.period-1,compose,lambda a:a,check,receipt=receipt)
        if words is None:return None
        return replace(self,return_bounds=tuple(map(len,words)),positive_words=words)

    def encode(self,codes):
        if len(codes)!=len(self.local_values):return None
        try:tail=tuple(index[x] for index,x in zip(self.local_indices,codes))
        except KeyError:return None
        digits=[]
        for i,level in enumerate(self.certificate.inverses[:-1]):
            inv=level.get(tail[0])
            if inv is None:return None
            digits.append(self.digit_indices[i][tail[0]])
            tail=tuple(self.certificate.maps[k][x] for k,x in zip(inv[:-1],tail[1:]))
        return tuple(digits)

    def decode(self,digits):
        if len(digits)!=len(self.radices):raise ValueError("LIFTED_GRADE_DIGIT_WIDTH")
        tail=()
        for i in range(len(digits)-1,-1,-1):
            d=digits[i]
            if not 0<=d<self.radices[i]:raise ValueError("LIFTED_GRADE_DIGIT_RANGE")
            x=self.digit_values[i][d];fwd=self.certificate.forwards[i][x]
            tail=(x,)+tuple(self.certificate.maps[k][v] for k,v in zip(fwd[:-1],tail))
        return tuple(values[x] for values,x in zip(self.local_values,tail))

    def grade_rank(self,digits):
        if len(digits)!=len(self.radices) or any(type(d) is not int or not 0<=d<r for d,r in zip(digits,self.radices)):
            raise ValueError("LIFTED_GRADE_DIGIT_RANGE")
        m=self.period;grade=sum(row[d] for d,row in zip(digits,self.phase_digits))%m
        remaining=grade;rank=0
        for i,(d,row) in enumerate(zip(digits,self.phase_digits)):
            counts=self.suffix_counts[i+1]
            rank+=sum(counts[(remaining-p)%m] for p in row[:d])
            remaining=(remaining-row[d])%m
        if remaining or rank>=self.class_size:raise RuntimeError("LIFTED_GRADE_RANK")
        return grade,rank

    def unrank(self,grade,rank):
        if not 0<=grade<self.period or not 0<=rank<self.class_size:
            raise ValueError("LIFTED_GRADE_RANK")
        m=self.period;out=[]
        for i,row in enumerate(self.phase_digits):
            counts=self.suffix_counts[i+1]
            for d,p in enumerate(row):
                n=counts[(grade-p)%m]
                if rank<n:out.append(d);grade=(grade-p)%m;break
                rank-=n
            else:raise RuntimeError("LIFTED_GRADE_UNRANK")
        if grade or rank:raise RuntimeError("LIFTED_GRADE_UNRANK")
        return tuple(out)

    def apply_inverse(self,codes,label):
        return tuple(values[row[index[x]]] for values,row,index,x in
                     zip(self.local_values,self.inverse_moves[label],self.local_indices,codes))


@optional_proof
def compile_lifted_tuple_grade(sizes,moves,storage,*,lease,receipt=None):
    """Return a maximal grade >=2 of the actual rooted physical orbit.

    Each tuple factor is an explicit finite permutation domain rooted at
    local code zero. Only its actual projected orbit is needed. A work
    lease is provided by the caller, not derived from benchmark names.
    A refusal is not a theorem of nonexistence; receipt period=1 after a
    completed lift is the actual obstruction.
    """
    if lease is not None and (type(lease) is not int or lease<0):raise ValueError("LIFTED_GRADE_LEASE")
    sizes=tuple(sizes);moves=tuple(tuple(m) for m in moves)
    if not sizes or any(type(s) is not int or s<=0 for s in sizes) or not moves:return None
    work=0;status="DEFERRED";period=None;modulus=None;proof_receipt={}
    def add(n):
        nonlocal work
        storage.check()
        if lease is not None and work+n>lease:raise ProofUnavailable("LIFTED_GRADE_WORK_LEASE")
        work+=n
    def retain(value):
        storage.retain(getsizeof(value))
        return value
    try:
        # Restrict each action exactly to its actual local root orbit.
        # This discards nominal fixed points outside the reachable tuple.
        for move in moves:
            if len(move)!=len(sizes):return None
            for size,row in zip(sizes,move):
                add(size)
                storage.fits(size+getsizeof(bytearray()))
                if len(row)!=size:return None
                seen=bytearray(size)
                for x in row:
                    if type(x) is not int or not 0<=x<size or seen[x]:return None
                    seen[x]=1
        values=[];indices=[]
        for i,size in enumerate(sizes):
            storage.fits(size+getsizeof(bytearray())+size*(storage.pointer+getsizeof(size)))
            seen=bytearray(size);seen[0]=1;todo=[0]
            for x in todo:
                add(len(moves))
                for move in moves:
                    y=move[i][x]
                    if not seen[y]:seen[y]=1;todo.append(y)
            v=retain(tuple(sorted(todo)));index=retain({x:k for k,x in enumerate(v)})
            values.append(v);indices.append(index)
        restricted=[];names=[]
        for label,move in enumerate(moves):
            rows=[]
            for v,index,row in zip(values,indices,move):
                add(len(v));rows.append(retain(tuple(index[row[x]] for x in v)))
            rows=retain(tuple(rows))
            if all(all(i==x for i,x in enumerate(row)) for row in rows):continue
            restricted.append(rows);names.append(label)
        if not restricted:
            status="TRIVIAL_ROOT_ORBIT";return None
        orders=[];inverse=[]
        for move in restricted:
            order=1;rows=[]
            for row in move:
                add(len(row));inv,k=inverse_order(row);retain(inv);rows.append(inv);order=lcm(order,k)
            orders.append(order);inverse.append(retain(tuple(rows)))
        M=gcd(*orders);modulus=M
        if M<2:status="CERTIFIED_PERIOD_ONE";period=1;return None
        add(M);storage.fits(storage.tuple_bytes(M)+M*getsizeof(M))
        phase=retain(tuple((i+1)%M for i in range(M)))
        lifted=tuple(retain((*move,phase)) for move in restricted)
        # Rows need only their lengths; range keeps the phase payload
        # separate from the explicit permutation map.
        cert=compile_tuple_orbit(tuple(range(len(v)) for v in values)+(range(M),),lifted,storage,
                               lease=None if lease is None else lease-work,receipt=proof_receipt)
        work+=proof_receipt.get("work",0)
        if cert is None:return None
        # Last conditional orbit is precisely the phase subgroup in the
        # stabilizer of the physical root tuple.
        fiber=cert.conditional_orbit_sizes[-1]
        if not fiber or M%fiber:raise RuntimeError("LIFTED_GRADE_FIBER")
        m=M//fiber;period=m
        if m==1:status="CERTIFIED_PERIOD_ONE";return None
        add(fiber)
        if len(cert.inverses[-1])!=fiber or any(x%m for x in cert.inverses[-1]):
            raise RuntimeError("LIFTED_GRADE_SUBGROUP")
        dvalues=[];dindices=[];phases=[]
        for i,level in enumerate(cert.forwards[:-1]):
            v=retain(tuple(sorted(level)))
            if not v or v[0]!=0:raise RuntimeError("LIFTED_GRADE_ROOT")
            dvalues.append(v);dindices.append(retain({x:k for k,x in enumerate(v)}))
            row=[]
            for x in v:
                add(1);phase_map=cert.maps[level[x][-1]]
                # Every lifted transversal is a group word; its final
                # component is a cyclic shift by closure of shifts.
                row.append(phase_map[0]%m)
            phases.append(retain(tuple(row)))
        domain=prod(map(len,dvalues))
        if domain%m:raise RuntimeError("LIFTED_GRADE_CLASS_SIZE")
        storage.fits((len(phases)+1)*(storage.tuple_bytes(m)+m*getsizeof(domain)))
        suffix=[None]*(len(phases)+1);suffix[-1]=retain((1,)+(0,)*(m-1))
        for i in range(len(phases)-1,-1,-1):
            hist=Counter(phases[i]);following=suffix[i+1]
            add(m*len(hist))
            suffix[i]=retain(tuple(sum(count*following[(r-p)%m] for p,count in hist.items()) for r in range(m)))
        if any(x!=domain//m for x in suffix[0]):raise RuntimeError("LIFTED_GRADE_NONUNIFORM")
        support=set(restricted)
        bounds=tuple(1 if inv in support else order-1 for inv,order in zip(inverse,orders))
        status="CERTIFIED"
        return LiftedTupleGrade(cert,m,M,tuple(values),tuple(indices),tuple(dvalues),tuple(dindices),
                               tuple(phases),tuple(suffix),tuple(names),tuple(restricted),tuple(inverse),bounds,work)
    finally:
        if receipt is not None:
            receipt.update(status=status,work=work,period=period,modulus=modulus,schreier=proof_receipt)


@dataclass(frozen=True)
class GradedDigitMachine:
    """Exact finite inverse-action transducer over the physical digits."""
    grade:LiftedTupleGrade
    starts:tuple
    offsets:tuple
    levels:tuple
    shifts:tuple
    edges:tuple
    work:int
    shift:int

    def predecessor(self,digits,label):
        if len(digits)!=len(self.grade.radices):raise ValueError("GRADED_DIGIT_WIDTH")
        state=self.starts[label];result=[]
        for i,d in enumerate(digits):
            if self.levels[state]!=i or not 0<=d<self.grade.radices[i]:
                raise ValueError("GRADED_DIGIT_TRANSITION")
            out,state=self.edges[self.offsets[state]+d];result.append(out)
        if state!=0:raise RuntimeError("GRADED_DIGIT_FINAL")
        return tuple(result)

    def predecessor_rank(self,grade,rank,label):
        digits=self.grade.unrank(grade,rank)
        new_grade,index=self.grade.grade_rank(self.predecessor(digits,label))
        if new_grade!=(grade+self.shift)%self.grade.period:raise RuntimeError("GRADED_DIGIT_PHASE")
        return index

    def native_payload(self):
        """Flat device-ready arrays; no graph-sized lookup tables."""
        g=self.grade;radices=g.radices
        if g.domain>=2**64 or g.period>=2**32 or not 1<=g.history<2**32-1 or len(radices)>63:return None
        if any(r>=2**32 for r in radices) or len(self.levels)>=2**32 or len(self.edges)>=2**32:return None
        phase_offsets=[0]
        for r in radices:phase_offsets.append(phase_offsets[-1]+r)
        if phase_offsets[-1]>=2**32:return None
        return dict(domain=g.domain,period=g.period,history=g.history,
                    radices=radices,shift=self.shift,phase_offsets=tuple(phase_offsets),
                    phases=tuple(x for row in g.phase_digits for x in row),
                    suffix=tuple(x for row in g.suffix_counts for x in row),
                    starts=self.starts,offsets=self.offsets,levels=self.levels,shifts=self.shifts,
                    edges=tuple(x for row in self.edges for x in row))


@optional_proof
def compile_graded_digit_machine(grade,storage,*,lease,receipt=None,direction="inverse"):
    """Close actual inverse moves under exact Schreier carries.

    The compiler uses the already established physical chart; a finite
    transducer can be exponentially large on arbitrary charts. Refuse
    optional work at the supplied lease, never classify a refusal as
    mathematical nonexistence.
    """
    from .factor_stabilizers import TupleOrbitCertificate
    from .schreier_digits import SchreierDigits,DigitCarries
    if lease is not None and (type(lease) is not int or lease<0):raise ValueError("GRADED_DIGIT_LEASE")
    if direction not in ("inverse","forward"):raise ValueError("GRADED_DIGIT_DIRECTION")
    expected_shift=(grade.period-1) if direction=="inverse" else 1
    work=0;status="DEFERRED"
    def add(n):
        nonlocal work
        storage.check()
        if lease is not None and work+n>lease:raise ProofUnavailable("GRADED_DIGIT_WORK_LEASE")
        work+=n
    try:
        cert=grade.certificate
        # Drop only the final phase coordinate, not any physical factor.
        physical=TupleOrbitCertificate(cert.sizes[:-1],
            tuple({x:row[:-1] for x,row in level.items()} for level in cert.inverses[:-1]),
            tuple({x:row[:-1] for x,row in level.items()} for level in cert.forwards[:-1]),
            cert.maps,cert.conditional_orbit_sizes[:-1],(),cert.work)
        codec=SchreierDigits.from_certificate(physical)
        if codec.values!=grade.digit_values:raise RuntimeError("GRADED_DIGIT_CHART")
        c=DigitCarries(codec,grade.inverse_moves if direction=="inverse" else grade.moves,storage,add)
        # The terminal empty carry is a single state, id zero.
        by_level=[set(c.labels)]
        for i,radix in enumerate(codec.radix):
            next_states=set()
            for state in sorted(by_level[-1]):
                for d in range(radix):
                    add(1);_,q=c.transition(state,d);next_states.add(q)
            by_level.append(next_states)
        if by_level[-1]!={0}:raise RuntimeError("GRADED_DIGIT_FINAL")
        ids={0:0};levels=[len(codec.radix)];shifts=[0];offsets=[0];edges=[]
        # Bottom-up allocation merges semantically identical residual
        # transducers even when their nominal carry permutations differ.
        for i in range(len(codec.radix)-1,-1,-1):
            signatures={}
            for state in sorted(by_level[i]):
                add(codec.radix[i])
                row=tuple((dout,ids[q]) for d in range(codec.radix[i])
                          for dout,q in (c.transition(state,d),))
                values=grade.phase_digits[i];m=grade.period
                phases={(values[y]+shifts[q]-values[d])%m for d,(y,q) in enumerate(row)}
                if len(phases)!=1:raise RuntimeError("GRADED_DIGIT_INCONSISTENT_PHASE")
                shift=next(iter(phases))
                key=(shift,row)
                old=signatures.get(key)
                if old is not None:ids[state]=old;continue
                new=len(levels);ids[state]=new;signatures[key]=new
                offsets.append(len(edges));levels.append(i);shifts.append(shift)
                storage.retain(getsizeof(row)+sum(map(getsizeof,row))+len(row)*storage.pointer)
                edges.extend(row)
        starts=tuple(ids[q] for q in c.labels)
        if any(shifts[s]!=expected_shift for s in starts):raise RuntimeError("GRADED_DIGIT_ROOT_PHASE")
        status="CERTIFIED"
        return GradedDigitMachine(grade,starts,tuple(offsets),tuple(levels),tuple(shifts),tuple(edges),work,expected_shift)
    finally:
        if receipt is not None:
            receipt.update(status=status,work=work)


@dataclass(frozen=True)
class PermutationGradeChart:
    """Injective occupancy-tuple chart for arbitrary repeated tokens."""
    grade:LiftedTupleGrade
    start:tuple
    source_digest:str
    components:tuple
    symbols:tuple
    subsets:tuple
    factors:tuple
    omitted:tuple

    def encode(self,state):
        if len(state)!=len(self.start):return None
        codes=[]
        for (positions,token),catalog in zip(self.factors,self.subsets):
            wanted=tuple(i for i,p in enumerate(positions) if state[p]==token)
            try:codes.append(catalog.index(wanted))
            except ValueError:return None
        digits=self.grade.encode(codes)
        if digits is None:return None
        return digits if self.decode(digits)==tuple(state) else None

    def decode(self,digits):
        codes=self.grade.decode(digits)
        state=list(self.start)
        for comp,omitted in zip(self.components,self.omitted):
            for p in comp:state[p]=omitted
        for (positions,token),catalog,code in zip(self.factors,self.subsets,codes):
            for i in catalog[code]:state[positions[i]]=token
        return tuple(state)

    def raw_decode(self,ordinal):
        if not 0<=ordinal<self.grade.domain:raise ValueError("PERMUTATION_GRADE_ORDINAL")
        digits=[]
        for r in reversed(self.grade.radices):
            ordinal,d=divmod(ordinal,r);digits.append(d)
        return self.decode(tuple(reversed(digits)))


    def decoder_payload(self):
        g=self.grade;c=g.certificate
        return dict(source_digest=self.source_digest,start=self.start,components=self.components,
                    omitted=self.omitted,factors=self.factors,subsets=self.subsets,
                    local_values=g.local_values,digit_values=g.digit_values,
                    forward=tuple(tuple(c.forwards[i][x][:-1] for x in values)
                                  for i,values in enumerate(g.digit_values)),maps=c.maps)


def decode_lifted_ordinal(decoder,ordinal):
    values=decoder["digit_values"];digits=[]
    for row in reversed(values):
        ordinal,d=divmod(ordinal,len(row));digits.append(d)
    if ordinal:raise ValueError("LIFTED_GRADE_ORDINAL")
    tail=()
    for i,d in enumerate(digits):
        k=len(digits)-1-i;x=values[k][d];fwd=decoder["forward"][k][d]
        tail=(x,)+tuple(decoder["maps"][j][v] for j,v in zip(fwd,tail))
    local=tuple(values[v] for values,v in zip(decoder["local_values"],tail))
    state=list(decoder["start"])
    for comp,token in zip(decoder["components"],decoder["omitted"]):
        for p in comp:state[p]=token
    for (positions,token),catalog,code in zip(decoder["factors"],decoder["subsets"],local):
        for i in catalog[code]:state[positions[i]]=token
    return state


def machine_witnesses(machine):
    g=machine.grade
    if g.positive_words:return tuple(v for word in g.positive_words for v in (len(word),*word))
    actual={row:i for i,row in enumerate(g.moves)};out=[]
    for i,bound in enumerate(g.return_bounds):
        if bound==1 and g.inverse_moves[i] in actual:out.extend((1,actual[g.inverse_moves[i]]))
        else:out.extend((0,bound))
    return tuple(out)


@optional_proof
def compile_permutation_grade(graph,storage,*,lease,receipt=None):
    """Use occupancies of actual symbols in position components.

    Omit the most expensive redundant occupancy per component; all
    other positions determine it. No full permutation orbit is
    materialized. The local catalogue size is a binomial of actual
    multiplicities and is charged before enumeration.
    """
    from itertools import combinations
    from math import comb
    from .permutation_coordinates import position_components,_inverse_sources
    if graph.action_kind!="permutation":return None
    if lease is not None and (type(lease) is not int or lease<0):raise ValueError("PERMUTATION_GRADE_LEASE")
    start=tuple(graph.start);rows=graph.action["generators"];check=storage.check
    work=0;status="DEFERRED";inner={}
    def add(n):
        nonlocal work
        check()
        if lease is not None and work+n>lease:raise ProofUnavailable("PERMUTATION_GRADE_WORK_LEASE")
        work+=n
    try:
        add(len(start)*len(rows))
        components=position_components(len(start),rows,check=check)
        all_inverse=[_inverse_sources(row,check=check) for row in rows]
        factors=[];catalogs=[];omitted=[];active=[];factor_moves=[]
        for comp in components:
            check();groups={}
            for i,p in enumerate(comp):groups.setdefault(start[p],[]).append(i)
            if len(groups)<=1:continue
            n=len(comp);lookup={p:i for i,p in enumerate(comp)}
            local_inverse=[tuple(lookup[row[p]] for p in comp) for row in all_inverse]
            # Choose by exact number of local occupancy states, not
            # symbol value; dictionary order is original position order.
            omit=max(groups,key=lambda x:comb(n,len(groups[x])))
            active.append(comp);omitted.append(omit)
            for token,root in groups.items():
                if token==omit:continue
                k=len(root);count=comb(n,k)
                add(count*k+count*k*len(rows))
                storage.fits(count*(storage.tuple_bytes(k)+k*getsizeof(n))
                             +count*len(rows)*(storage.pointer+getsizeof(count)))
                root=tuple(root)
                catalog=(root,)+tuple(v for v in combinations(range(n),k) if v!=root)
                storage.retain(getsizeof(catalog)+sum(map(getsizeof,catalog)))
                index={v:i for i,v in enumerate(catalog)}
                maps=tuple(tuple(index[tuple(sorted(row[p] for p in v))] for v in catalog)
                           for row in local_inverse)
                storage.retain(sum(getsizeof(row)+len(row)*getsizeof(count) for row in maps))
                factors.append((comp,token));catalogs.append(catalog);factor_moves.append(maps)
        if not factors:status="TRIVIAL_ROOT_ORBIT";return None
        storage.refresh()
        grade=compile_lifted_tuple_grade(tuple(map(len,catalogs)),tuple(zip(*factor_moves)),storage,
                                    lease=None if lease is None else lease-work,receipt=inner)
        work+=inner.get("work",0)
        if grade is None:
            status=inner.get("status","DEFERRED");return None
        status="CERTIFIED"
        return PermutationGradeChart(grade,start,graph.digest(),tuple(active),
            tuple(token for _,token in factors),tuple(catalogs),tuple(factors),tuple(omitted))
    finally:
        if receipt is not None:receipt.update(status=status,work=work,grade=inner)
