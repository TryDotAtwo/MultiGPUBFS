"""Exact rooted finite-coordinate charts by closed function modules.

A physical matrix row on its invariant local Cartesian alphabet is a finite
function, even with signed wrapping and mixed moduli. Learn a small affine
index chart or a closed binary function basis; no whole-state enumeration.
"""
from collections import deque
from dataclasses import dataclass, replace
from itertools import product
from math import gcd, isqrt, lcm, prod
from sys import getsizeof
from time import monotonic

from .graph_definition import GraphDefinition, I64_MIN, I64_MAX, wrap_i64
from .structural_storage import ProofStorage, ProofUnavailable


class _Lease:
    def __init__(self, work, values, storage):
        self.work, self.values, self.storage = work, values, storage

    def charge(self, amount=1):
        self.storage.check()
        if amount > self.work:
            raise ProofUnavailable("FINITE_DOMAIN_WORK")
        self.work -= amount

    def retain(self, amount):
        if self.values <= 0:
            raise ProofUnavailable("FINITE_DOMAIN_VALUES")
        self.values -= 1
        self.storage.retain(amount)


def _geometry(graph):
    a=graph._data["action"]
    n,c=a["rows"],a["cols"]
    entries=sum(len(g["matrix"]) for g in a["generators"])
    work=2*entries*c+n*c*len(a["generators"])
    return n,c,entries,work


def _rules(graph,storage):
    a=graph._data["action"]
    n,c,entries,work=_geometry(graph)
    # Each source index and coefficient reference is retained once per
    # physical row/column dependency. Refuse before duplicating huge input.
    storage.fits((entries*c+2*n*c*len(a["generators"]))*4*storage.pointer)
    rules=[];dependents=[[] for _ in graph.start];by_target=[[] for _ in graph.start]
    for label,g in enumerate(a["generators"]):
        for i in range(n):
            terms=tuple((j,v) for j,v in enumerate(g["matrix"][i*n:(i+1)*n]) if v)
            for col in range(c):
                storage.check()
                target=i*c+col
                sources=tuple(j*c+col for j,_ in terms)
                coeff=tuple(v for _,v in terms)
                row=(label,target,sources,coeff,g["modulo"])
                key=len(rules);rules.append(row);by_target[target].append(key)
                for source in sources:dependents[source].append(key)
    return rules,dependents,by_target


def _value(row,domains,indices):
    _,_,sources,coeff,mod=row
    v=wrap_i64(sum(a*domains[j][i] for j,a,i in zip(sources,coeff,indices,strict=True)))
    return v%mod if mod else v


def _box(graph,rules,dependents,lease,supplied=None):
    """Incremental row images, with exact local tables retained for lowering."""
    if supplied is not None:
        if (not isinstance(supplied,(list,tuple)) or len(supplied)!=graph.state_elements
                or any(not isinstance(v,(list,tuple)) for v in supplied)
                or sum(map(len,supplied))>lease.values):
            raise ProofUnavailable("FINITE_DOMAIN_VALUES")
        lease.storage.fits(sum(map(len,supplied))*5*lease.storage.pointer)
    domains=[[v] for v in graph.start] if supplied is None else [list(v) for v in supplied]
    if len(domains)!=graph.state_elements or any(not row or row[0]!=root or len(set(row))!=len(row)
            or any(type(v) is not int or not I64_MIN<=v<=I64_MAX for v in row)
            for row,root in zip(domains,graph.start,strict=True)):
        raise ProofUnavailable("FINITE_DOMAIN_ROOT")
    indices=[{v:i for i,v in enumerate(row)} for row in domains]
    tables=[{} for _ in rules]
    seen=[[0]*len(row[2]) for row in rules];done=[False]*len(rules)
    queue=deque(range(len(rules)));pending=set(queue)
    for row in domains:
        for v in row:lease.retain(getsizeof(v)+5*lease.storage.pointer)
    while queue:
        key=queue.popleft();pending.remove(key)
        row=rules[key];_,target,sources,_,_=row
        old=seen[key];new=[len(domains[j]) for j in sources]
        before=len(domains[target])
        if not sources:
            pieces=[()] if not done[key] else []
        else:
            pieces=[]
            preceding=True
            for pivot,(lo,hi) in enumerate(zip(old,new,strict=True)):
                if lo<hi and preceding:
                    pieces.append(tuple(range(old[j]) if j<pivot else range(lo,hi) if j==pivot else range(new[j])
                                        for j in range(len(sources))))
                preceding=preceding and lo!=0
            # For the first changed coordinate, earlier ranges are the old
            # prefixes; every tuple in the product difference occurs once.
        for ranges in pieces:
            for digits in product(*ranges):
                lease.charge(2*len(sources)+1)
                value=_value(row,domains,digits)
                code=indices[target].get(value)
                if code is None:
                    if supplied is not None:raise ProofUnavailable("FINITE_DOMAIN_NOT_CLOSED")
                    code=len(domains[target]);lease.retain(getsizeof(value)+5*lease.storage.pointer)
                    domains[target].append(value);indices[target][value]=code
                lease.retain(getsizeof(digits)+getsizeof(code)+4*lease.storage.pointer)
                tables[key][digits]=code
        seen[key]=new;done[key]=True
        if len(domains[target])!=before:
            for neighbor in dependents[target]:
                lease.charge()
                if neighbor not in pending:pending.add(neighbor);queue.append(neighbor)
    for row,table in zip(rules,tables,strict=True):
        if len(table)!=prod(len(domains[j]) for j in row[2]):
            raise RuntimeError("FINITE_DOMAIN_INCOMPLETE_TABLE")
    return tuple(tuple(v) for v in domains),tables


def _smallest_prime(n,lease):
    n=max(2,n)
    # Only actual finite domain size is examined. No preselected field
    # dependent on original modulus or example identity.
    while n<1<<31:
        prime=True
        for d in range(2,isqrt(n)+1):
            lease.charge()
            if n%d==0:
                prime=False;break
        if prime:return n
        n+=1
    raise ProofUnavailable("FINITE_DOMAIN_FIELD")


def _index_program(domains,rules,tables,lease):
    prime=_smallest_prime(max(map(len,domains)),lease)
    features=tuple((1,) if len(d)>1 else () for d in domains)
    output=[{} for _ in features]
    for row,table in zip(rules,tables,strict=True):
        label,target,sources,_,_=row
        if not features[target]:continue
        base=(0,)*len(sources);bias=table[base]
        coeff=[]
        for j,source in enumerate(sources):
            if len(domains[source])>1:
                point=list(base);point[j]=1
                coeff.append((j,source,(table[tuple(point)]-bias)%prime))
        for point,value in table.items():
            lease.charge(1+len(coeff))
            if (bias+sum(a*point[j] for j,_,a in coeff))%prime!=value:
                return None
        output[target][label,0]=(bias,tuple((j,0,a) for _,j,a in coeff if a))
    return prime,features,output,"index"


def _cyclic_index_program(domains,rules,tables,lease):
    """Exact homomorphisms between the actual finite cyclic index domains.

    A_i = Z/m_i. Embed A_i as (Q/m_i) Z/Q, Q=lcm_i m_i.
    Affine index functions must also respect the cyclic quotient: the
    coefficient a_ij is admissible iff m_i divides a_ij*m_j.
    """
    orders=tuple(map(len,domains));q=1
    for n in orders:
        lease.charge();q=lcm(q,n)
        if q>1<<31:return None # GraphDefinition's actual modulus contract
    if q<2:return None
    # All transitions are still checked; the preceding exact bit-floor
    # gate already avoids redundant uniform prime representations.
    features=tuple((1,) if n>1 else () for n in orders)
    output=[{} for _ in features]
    for row,table in zip(rules,tables,strict=True):
        label,target,sources,_,_=row;mi=orders[target]
        if mi==1:continue
        base=(0,)*len(sources);bias=table[base];coeff=[]
        for j,source in enumerate(sources):
            mj=orders[source]
            if mj==1:continue
            point=list(base);point[j]=1
            a=(table[tuple(point)]-bias)%mi
            if a*mj%mi:return None
            c=(a*mj//mi)%mj
            # Equivalent on the admitted ideal; choose smaller signed
            # representative to minimize the worst signed-word sum.
            if 2*c>mj:c-=mj
            coeff.append((j,source,a,c))
        for point,value in table.items():
            lease.charge(1+len(coeff))
            if (bias+sum(a*point[j] for j,_,a,_ in coeff))%mi!=value:return None
        physical_bias=(q//mi)*bias
        if q&(q-1):
            lower=upper=physical_bias
            for _,source,_,c in coeff:
                extent=q-q//orders[source]
                lower+=min(0,c*extent);upper+=max(0,c*extent)
            # This bound also suffices for every intermediate partial sum:
            # all signed terms lie in intervals containing zero.
            if lower<I64_MIN or upper>I64_MAX:return None
        output[target][label,0]=(physical_bias,tuple((source,0,c) for _,source,_,c in coeff if c))
    return q,features,output,"cyclic-index"



def _composed_cycle(slices,n,lease):
    """Offer a full cyclic orbit from actual local permutation powers.

    In an abelian transitive action the image acts regularly. It is
    cyclic precisely when its exponent equals n. Prime-power parts
    of actual generators then supply a generator without enumerating
    the group. We verify the resulting full cycle even for other
    actions; failure does not exclude a different representation.
    """
    factors=[];rest=n;d=2
    while d*d<=rest:
        lease.charge()
        if rest%d==0:
            part=1
            while rest%d==0:
                lease.charge();rest//=d;part*=d
            factors.append(part)
        d+=1
    if rest>1:factors.append(rest)
    if not factors:return None
    best=[None]*len(factors)
    for m in slices:
        lease.charge(n)
        lease.storage.fits(n*(5*lease.storage.pointer+getsizeof(n)))
        if len(set(m))!=n:continue
        seen=[False]*n;order=1
        for i in range(n):
            if seen[i]:continue
            x=i;length=0
            while not seen[x]:
                lease.charge();seen[x]=True;x=m[x];length+=1
            order=lcm(order,length)
        for j,part in enumerate(factors):
            lease.charge()
            if order%part==0:
                exponent=order//part
                if best[j] is None or exponent.bit_length()<best[j][0].bit_length():
                    lease.storage.retain(getsizeof(m)+getsizeof(exponent)+2*lease.storage.pointer)
                    best[j]=(exponent,m)
    if any(x is None for x in best):return None
    identity=tuple(range(n))
    lease.storage.fits(4*lease.storage.tuple_bytes(n))
    def compose(a,b):
        lease.charge(n);return tuple(a[x] for x in b)
    result=identity
    for exponent,m in best:
        power=identity
        while exponent:
            if exponent&1:power=compose(m,power)
            exponent>>=1
            if exponent:m=compose(m,m)
        result=compose(power,result)
    seq=[];seen=set();x=0
    while x not in seen:
        lease.charge();seen.add(x);seq.append(x);x=result[x]
    return tuple(seq) if x==0 and len(seq)==n else None

def _cycle_index_order(domains,rules,tables,by_target,lease):
    """Discover coordinate order from actual rooted full-cycle slices.

    The slice need not be independent of other coordinates. It is only
    a proposed basis: the complete original local tables are checked
    after reindexing. No combinations of speculative permutations.
    """
    lease.storage.fits(sum(map(len,domains))*4*lease.storage.pointer)
    orders=[]
    for i,domain in enumerate(domains):
        n=len(domain);chosen=None
        if n>1:
            for key in by_target[i]:
                lease.charge();sources=rules[key][2]
                if i not in sources:continue
                pos=sources.index(i);point=[0]*len(sources);seen=set();seq=[];x=0
                lease.storage.fits(n*(5*lease.storage.pointer+getsizeof(n)))
                while x not in seen:
                    lease.charge(1+len(sources));seen.add(x);seq.append(x)
                    point[pos]=x;x=tables[key][tuple(point)]
                if x==0 and len(seq)==n:
                    chosen=tuple(seq);break
            if chosen is None:
                def slices():
                    for key in by_target[i]:
                        lease.charge();sources=rules[key][2]
                        if i not in sources:continue
                        pos=sources.index(i);point=[0]*len(sources);m=[]
                        lease.storage.fits(lease.storage.tuple_bytes(n))
                        for x in range(n):
                            lease.charge(1+len(sources));point[pos]=x
                            m.append(tables[key][tuple(point)])
                        yield tuple(m)
                chosen=_composed_cycle(slices(),n,lease)
        orders.append(chosen if chosen is not None else tuple(range(n)))
    if all(all(i==v for i,v in enumerate(seq)) for seq in orders):return None
    return _reindex_tables(domains,rules,tables,orders,lease)


def _reindex_tables(domains,rules,tables,orders,lease):
    """Transport original checked tables; never repeat physical expansion."""
    inverse=[None]*len(domains);changed=[];permuted=set()
    for i,(domain,seq) in enumerate(zip(domains,orders,strict=True)):
        lease.charge(len(domain))
        inv=[0]*len(seq)
        for j,k in enumerate(seq):
            inv[k]=j
            if k!=j:permuted.add(i)
        inverse[i]=tuple(inv);changed.append(tuple(domain[k] for k in seq))
    new=[]
    for row,table in zip(rules,tables,strict=True):
        _,target,sources,_,_=row
        if target not in permuted and not any(i in permuted for i in sources):
            new.append(table);continue
        mapped={}
        for point,value in table.items():
            lease.charge(1+len(sources));out=tuple(inverse[i][v] for i,v in zip(sources,point,strict=True))
            lease.retain(getsizeof(out)+getsizeof(value)+4*lease.storage.pointer)
            mapped[out]=inverse[target][value]
        if len(mapped)!=len(table):raise RuntimeError("FINITE_CYCLIC_REINDEX")
        new.append(mapped)
    return tuple(changed),tuple(new)


class _BinaryBasis:
    """Stable original feature list; reduced pivot vectors carry coefficients."""
    def __init__(self):self.features=[];self.pivots={}

    def add(self,f,charge):
        value=f;mask=0
        while value:
            charge(max(1,(value.bit_length()+63)//64))
            p=value.bit_length()-1
            if p not in self.pivots:
                i=len(self.features);self.features.append(f)
                self.pivots[p]=(value,mask^(1<<i))
                return 1<<i,i
            row,coeff=self.pivots[p];value^=row;mask^=coeff
        return mask,None


def _binary_program(domains,rules,tables,by_target,lease):
    bases=[_BinaryBasis() for _ in domains];queue=deque();output=[{} for _ in domains]
    def add(source,f):
        lease.charge()
        mask,new=bases[source].add(f,lease.charge)
        if new is not None:
            lease.retain(getsizeof(f)+getsizeof(mask)+6*lease.storage.pointer)
            queue.append((source,new))
        return mask
    for source,domain in enumerate(domains):
        for bit in range((len(domain)-1).bit_length()):
            lease.charge(len(domain))
            add(source,sum(((i>>bit)&1)<<i for i in range(len(domain))))
    while queue:
        target,feature=queue.popleft();f=bases[target].features[feature]
        for key in by_target[target]:
            label,_,sources,_,_=rules[key];table=tables[key]
            base=(0,)*len(sources);bias=(f>>table[base])&1
            components=[]
            for j,source in enumerate(sources):
                h=0
                for v in range(1,len(domains[source])):
                    lease.charge()
                    point=list(base);point[j]=v
                    h|=(((f>>table[tuple(point)])&1)^bias)<<v
                if h:components.append((j,source,h))
            for point,value in table.items():
                lease.charge(1+len(components))
                observed=bias
                for j,_,h in components:observed^=(h>>point[j])&1
                if observed!=((f>>value)&1):return None
            coeff=[]
            for _,source,h in components:
                mask=add(source,h)
                while mask:
                    bit=(mask&-mask).bit_length()-1
                    coeff.append((source,bit,1));mask&=mask-1
            output[target][label,feature]=(bias,tuple(coeff))
    return 2,tuple(tuple(b.features) for b in bases),output,"binary-function"


@dataclass(frozen=True)
class FiniteDomainGraph:
    source_digest:str
    graph:GraphDefinition
    domains:tuple
    features:tuple
    prime:int
    mode:str
    anchor:bool
    translation_rank:int=0
    joint_features:tuple=()
    control_certificate:dict|None=None
    cyclic_translation_lower:int=1

    @property
    def lower_bound(self):
        return max(self.prime**self.translation_rank,self.cyclic_translation_lower,
                   self.control_certificate["lower_bound"] if self.control_certificate else 1)

    @property
    def hull_size(self):return prod(map(len,self.domains))

    @property
    def bits(self):
        if self.mode=="cyclic-index":return sum((len(d)-1).bit_length() for d in self.domains)
        return (len(self.joint_features) if self.mode in ("binary-polynomial","field-polynomial") else sum(map(len,self.features)))*(self.prime-1).bit_length()

    def encode(self,state):
        if len(state)!=len(self.domains) or any(type(v) is not int for v in state):
            raise ValueError("FINITE_DOMAIN_PHYSICAL")
        out=[];indices=[]
        for x,d,features in zip(state,self.domains,self.features,strict=True):
            if x not in d:raise ValueError("FINITE_DOMAIN_PHYSICAL")
            index=d.index(x);indices.append(index)
            if self.mode in ("binary-polynomial","field-polynomial"):continue
            if self.mode in ("index","cyclic-index"):
                if features:out.append(index*(self.prime//len(d) if self.mode=="cyclic-index" else 1))
            else:out.extend((f>>index)&1 for f in features)
        if self.mode=="binary-polynomial":
            from .finite_domain_polynomial import evaluate
            out=[evaluate(f,indices) for f in self.joint_features]
        elif self.mode=="field-polynomial":
            from .finite_domain_polynomial import field_evaluate
            out=[field_evaluate(f,indices,self.prime) for f in self.joint_features]
        return out+[1] if self.anchor else out

    def decode(self,state):
        if len(state)!=self.graph.state_elements or any(type(x) is not int or not 0<=x<self.prime for x in state):
            raise ValueError("FINITE_DOMAIN_NATIVE")
        if self.anchor and state[-1]!=1:raise ValueError("FINITE_DOMAIN_ANCHOR")
        out=[];at=0;indices=[]
        for d,features in zip(self.domains,self.features,strict=True):
            k=len(features)
            if self.mode in ("index","field-polynomial","cyclic-index"):
                index=state[at] if k else 0
                if self.mode=="cyclic-index" and k:
                    divisor=self.prime//len(d)
                    if index%divisor:raise ValueError("FINITE_DOMAIN_NATIVE_IDEAL")
                    index//=divisor
                if index>=len(d):raise ValueError("FINITE_DOMAIN_NATIVE")
            elif self.mode=="binary-polynomial":
                index=sum(state[at+i]<<i for i in range(k))
                if index>=len(d):raise ValueError("FINITE_DOMAIN_NATIVE")
            else:
                indices=[i for i in range(len(d)) if tuple((f>>i)&1 for f in features)==tuple(state[at:at+k])]
                if len(indices)!=1:raise ValueError("FINITE_DOMAIN_NATIVE")
                index=indices[0]
            out.append(d[index]);indices.append(index);at+=k
        if self.mode=="binary-polynomial":
            from .finite_domain_polynomial import evaluate
            if [evaluate(f,indices) for f in self.joint_features]!=list(state[:len(self.joint_features)]):
                raise ValueError("FINITE_DOMAIN_JOINT_FEATURE")
        elif self.mode=="field-polynomial":
            from .finite_domain_polynomial import field_evaluate
            if [field_evaluate(f,indices,self.prime) for f in self.joint_features]!=list(state[:len(self.joint_features)]):
                raise ValueError("FINITE_DOMAIN_JOINT_FEATURE")
        return out

    def proof(self):
        value=dict(schema=1,kind="matrix-finite-domain-v1",original_graph_sha256=self.source_digest,
            native_graph_sha256=self.graph.digest(),original_state_elements=len(self.domains),
            native_state_elements=self.graph.state_elements,hull_states=self.hull_size if self.hull_size<1<<64 else None,
            mode=self.mode,prime=self.prime,anchor=self.anchor,domains=[list(v) for v in self.domains],
            feature_basis=[[hex(f) for f in fs] for fs in self.features],key_bits=self.bits,
            translation_rank=self.translation_rank,reachable_lower_bound=self.lower_bound)
        if self.mode=="cyclic-index":
            value["cyclic_orders"]=list(map(len,self.domains))
            value["cyclic_translation_lower"]=self.cyclic_translation_lower
        if self.control_certificate is not None:value["control"]=self.control_certificate
        if self.lower_bound==self.hull_size:
            value["reachable_states"]=self.hull_size
            if self.control_certificate is not None and self.control_certificate["lower_bound"]==self.hull_size:
                value["diameter_bound"]=self.control_certificate["fibre_diameter_bound"]
        if self.mode=="binary-polynomial":
            value["joint_feature_basis"]=[[list(map(list,m)) for m in sorted(f)] for f in self.joint_features]
        elif self.mode=="field-polynomial":
            value["joint_feature_basis"]=[[[list(map(list,m)),c] for m,c in f] for f in self.joint_features]
        return value


def _lower(graph,domains,program,storage,work,*,cyclic_claim=None):
    prime,features,output,mode=program
    k=sum(map(len,features))
    # The affine anchor is needed only if some actual pullback has bias.
    anchor=any(b for rows in output for b,_ in rows.values())
    width=k+int(anchor)
    if not width:return None
    generators=graph.generator_count
    if width*width*generators>work:return None
    matrix_payload=width*width*generators*storage.pointer
    # GraphDefinition constructs and copies the matrix lists. Count the
    # simultaneous references before the allocation; retain the final graph
    # when a second exact representation remains to be considered.
    storage.fits(3*matrix_payload)
    storage.retain(matrix_payload)
    offsets=[];at=0
    for f in features:offsets.append(at);at+=len(f)
    matrices=[];translation_basis={};rank_work=work;cyclic_vectors=[]
    for label in range(generators):
        storage.check()
        a=[0]*(width*width);pure=True;delta=[0]*k
        for target,rows in enumerate(output):
            for i in range(len(features[target])):
                bias,coeff=rows[label,i];row=offsets[target]+i
                pure=pure and coeff==((target,i,1),)
                delta[row]=bias
                for source,j,value in coeff:a[row*width+offsets[source]+j]=value
                if anchor:a[row*width+width-1]=bias
        if anchor:a[-1]=1
        matrices.append((a,prime))
        if pure and mode=="cyclic-index":
            if any(delta):cyclic_vectors.append(tuple(delta))
        elif pure:
            # The positive semigroup of pure translations contains every
            # vector in their F_p span. A partially processed basis is
            # still a sound lower bound if this optional work is exhausted.
            while rank_work>=k and any(delta):
                storage.check();rank_work-=k
                at=next(i for i,v in enumerate(delta) if v)
                known=translation_basis.get(at)
                if known is None:
                    scale=pow(delta[at],-1,prime)
                    translation_basis[at]=tuple(v*scale%prime for v in delta)
                    break
                scale=delta[at];delta=[(x-scale*y)%prime for x,y in zip(delta,known,strict=True)]
    bound=prod(map(len,domains));hint=graph._data["expected_max_unique_states"]
    expected=min(hint,bound) if hint is not None else bound
    native=GraphDefinition.matrix(width,1,matrices,[0]*k+([1] if anchor else []),
        name=graph._data["name"],generator_names=graph.generator_names,expected_max_unique_states=expected if expected<1<<64 else None)
    lower=1
    if mode=="cyclic-index" and cyclic_vectors:
        from .incoming_credit import _modular_reduce
        # A positive semigroup of translations over a finite ring is
        # the subgroup they generate. Exact module diagonalization,
        # not field rank, gives its cardinality.
        from .structural_storage import ProofUnavailable
        # Independent literal axis shifts already yield an exact cheap
        # subgroup and remain a sound lower bound if the more general
        # reduction cannot earn its actual input-sized work lease.
        divisors=[prime]*k
        for v in cyclic_vectors:
            support=[i for i,a in enumerate(v) if a]
            if len(support)==1:
                i=support[0];divisors[i]=gcd(divisors[i],v[i])
        lower=prod(prime//d for d in divisors)
        # If all generators are axial, this is the full translation
        # subgroup. Otherwise use exact modular elimination when admitted.
        if (cyclic_claim!=lower and any(sum(bool(a) for a in v)>1 for v in cyclic_vectors)):
            remaining=work
            def tick():
                nonlocal remaining
                storage.check();remaining-=max(k,len(cyclic_vectors))
                if remaining<0:raise ProofUnavailable("FINITE_CYCLIC_TRANSLATION_WORK")
            try:
                matrix=tuple(v[i] for i in range(k) for v in cyclic_vectors)
                _,diag,_,_=_modular_reduce(matrix,k,prime,tick,columns=len(cyclic_vectors))
                lower=prod(prime//gcd(prime,d) for d in diag)
            except (ProofUnavailable,MemoryError):pass
        storage.check()
    if mode=="cyclic-index" and cyclic_claim is not None and lower!=cyclic_claim:return None
    plan=FiniteDomainGraph(graph.digest(),native,domains,features,prime,mode,anchor,len(translation_basis),
                           cyclic_translation_lower=lower)
    if plan.lower_bound>plan.hull_size:raise RuntimeError("FINITE_DOMAIN_TRANSLATION_BOUND")
    if plan.decode(native.start)!=graph.start or plan.encode(graph.start)!=native.start:raise RuntimeError("FINITE_DOMAIN_ROOT")
    return plan


def _lower_polynomial(graph,domains,program,storage,work):
    seed_features,features,output=program
    k=len(features);anchor=any(b for rows in output for b,_ in rows.values())
    width=k+int(anchor);generators=graph.generator_count
    if not width or width*width*generators>work:return None
    payload=width*width*generators*storage.pointer
    storage.fits(3*payload);storage.retain(payload)
    matrices=[];basis={};rank_work=work
    for label in range(generators):
        storage.check()
        a=[0]*(width*width);delta=0;pure=True
        for i,rows in enumerate(output):
            bias,mask=rows[label]
            pure=pure and mask==1<<i
            if bias:delta|=1<<i
            while mask:
                j=(mask&-mask).bit_length()-1;mask&=mask-1
                a[i*width+j]=1
            if anchor:a[i*width+width-1]=bias
        if anchor:a[-1]=1
        matrices.append((a,2))
        if pure:
            while delta and rank_work>=k:
                storage.check();rank_work-=k
                j=delta.bit_length()-1
                if j not in basis:basis[j]=delta;break
                delta^=basis[j]
    bound=prod(map(len,domains));hint=graph._data["expected_max_unique_states"]
    expected=min(hint,bound) if hint is not None else bound
    native=GraphDefinition.matrix(width,1,matrices,[0]*k+([1] if anchor else []),
        name=graph._data["name"],generator_names=graph.generator_names,expected_max_unique_states=expected if expected<1<<64 else None)
    plan=FiniteDomainGraph(graph.digest(),native,domains,seed_features,2,"binary-polynomial",anchor,len(basis),features)
    if plan.lower_bound>plan.hull_size or plan.decode(native.start)!=graph.start or plan.encode(graph.start)!=native.start:
        raise RuntimeError("FINITE_DOMAIN_POLYNOMIAL_ROOT")
    return plan


def _lower_field_polynomial(graph,domains,program,prime,storage,work):
    seed_features,features,output=program
    k=len(features);anchor=any(b for rows in output for b,_ in rows.values())
    width=k+int(anchor);generators=graph.generator_count
    if not width or width*width*generators>work:return None
    payload=width*width*generators*storage.pointer
    storage.fits(3*payload);storage.retain(payload)
    matrices=[];basis={};rank_work=work
    for label in range(generators):
        storage.check();a=[0]*(width*width);delta=[0]*k;pure=True
        for i,rows in enumerate(output):
            bias,coeff=rows[label];delta[i]=bias
            pure=pure and coeff==((i,1),)
            for j,v in coeff:a[i*width+j]=v
            if anchor:a[i*width+width-1]=bias
        if anchor:a[-1]=1
        matrices.append((a,prime))
        if pure:
            while rank_work>=k and any(delta):
                storage.check();rank_work-=k
                j=next(i for i,v in enumerate(delta) if v)
                if j not in basis:
                    inv=pow(delta[j],-1,prime);basis[j]=tuple(v*inv%prime for v in delta);break
                scale=delta[j];delta=[(x-scale*y)%prime for x,y in zip(delta,basis[j],strict=True)]
    bound=prod(map(len,domains));hint=graph._data["expected_max_unique_states"]
    expected=min(hint,bound) if hint is not None else bound
    native=GraphDefinition.matrix(width,1,matrices,[0]*k+([1] if anchor else []),
        name=graph._data["name"],generator_names=graph.generator_names,expected_max_unique_states=expected if expected<1<<64 else None)
    plan=FiniteDomainGraph(graph.digest(),native,domains,seed_features,prime,"field-polynomial",anchor,len(basis),features)
    if plan.lower_bound>plan.hull_size or plan.decode(native.start)!=graph.start or plan.encode(graph.start)!=native.start:
        raise RuntimeError("FINITE_DOMAIN_POLYNOMIAL_ROOT")
    return plan


@dataclass(frozen=True)
class FiniteDomainPortfolio:
    charts:tuple
    attempts:tuple


def _compile(graph,deadline=None,supplied=None,*,portfolio=False):
    if graph.action_kind!="matrix":return None
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("FINITE_DOMAIN_DEADLINE")
    storage=ProofStorage(check);_,_,entries,work=_geometry(graph)
    rules,dependents,by_target=_rules(graph,storage)
    # At most the original input scalar storage in newly retained domain
    # and local table entries; tables are reused for every representation.
    domains,tables=_box(graph,rules,dependents,_Lease(work,entries+graph.state_elements,storage),
        supplied.get("domains") if supplied is not None else None)
    # Either lowering is bounded by the same actual root expansion. The
    # product tables have already been computed; never re-enumerate them.
    choices=[];attempts=[];table_context={}
    requested=supplied.get("mode") if supplied is not None else None
    for mode in ("index","cyclic-index","binary-function","binary-polynomial","field-polynomial"):
        if requested is not None and mode!=requested:continue
        lease=_Lease(work,entries+graph.state_elements,storage)
        selected_domains,selected_tables=domains,tables
        try:
            if mode=="binary-polynomial":
                from .finite_domain_polynomial import compile_polynomial_program
                program=compile_polynomial_program(domains,rules,tables,by_target,lease,graph.generator_count)
                plan=_lower_polynomial(graph,domains,program,storage,work)
            elif mode=="field-polynomial":
                from .finite_domain_polynomial import compile_field_polynomial_program
                prime=_smallest_prime(max(map(len,domains)),lease)
                program=compile_field_polynomial_program(domains,rules,tables,by_target,lease,graph.generator_count,prime)
                if program is None:
                    attempts.append(dict(mode=mode,status="NO_CERTIFICATE"));continue
                plan=_lower_field_polynomial(graph,domains,program,prime,storage,work)
            else:
                program=(_index_program(domains,rules,tables,lease) if mode=="index" else
                         _cyclic_index_program(domains,rules,tables,lease) if mode=="cyclic-index" else
                         _binary_program(domains,rules,tables,by_target,lease))
                if program is None and mode=="cyclic-index" and supplied is None:
                    reordered=_cycle_index_order(domains,rules,tables,by_target,lease)
                    if reordered is not None:
                        selected_domains,selected_tables=reordered
                        program=_cyclic_index_program(selected_domains,rules,selected_tables,lease)
                if program is None:
                    attempts.append(dict(mode=mode,status="NO_CERTIFICATE"));continue
                plan=_lower(graph,selected_domains,program,storage,work,
                            cyclic_claim=supplied.get("cyclic_translation_lower") if supplied is not None and mode=="cyclic-index" else None)
            if plan is not None:
                choices.append(plan);attempts.append(dict(mode=mode,status="CERTIFIED",bits=plan.bits))
                if selected_domains!=domains:table_context[plan.graph.digest()]=selected_tables
            else:attempts.append(dict(mode=mode,status="NO_CERTIFICATE"))
            # Exact injectivity on the full box gives this information lower
            # bound. When index reaches it, no binary chart has a smaller
            # complete-domain bit count. Avoid an unnecessary second proof.
            if requested is None and plan is not None and plan.bits==(plan.hull_size-1).bit_length():
                # This ends the bit-width acquisition, not a proof of
                # native capacity/throughput dominance. Later modes have
                # not been acquired.
                break
        except ProofUnavailable:
            attempts.append(dict(mode=mode,status="PROOF_DEFERRED"));continue
    if not choices:return None
    selected=min(choices,key=lambda p:(p.bits,p.graph.state_elements))
    # A box alone establishes only an upper bound. Independently controllable
    # coordinates and joint surjective assignments can certify the lower.
    # Historical receipts must retain their original proof semantics.
    control_cache={}
    def with_control(plan):
        if not ((supplied is None and plan.lower_bound<plan.hull_size)
                or (supplied is not None and "control" in supplied)):
            return plan
        if plan.domains not in control_cache:
            from .finite_domain_control import certify_control
            rows=table_context.get(plan.graph.digest(),tables)
            control_cache[plan.domains]=certify_control(plan.domains,rules,rows,by_target,
                                _Lease(work,entries+graph.state_elements,storage),graph.generator_count)
        control=control_cache[plan.domains]
        if control is not None and control["lower_bound"]>plan.lower_bound:
            return replace(plan,control_certificate=control)
        return plan
    selected=with_control(selected)
    if not portfolio:return selected
    # Reuse physical controllability proof for the same coordinate
    # order. A different certified indexing has its own replay context
    # (including deterministic acquisition budget), not a guessed proof.
    offered={}
    for plan in sorted(choices,key=lambda p:(p.bits,p.graph.state_elements)):
        control=control_cache.get(plan.domains)
        if control is not None and control["lower_bound"]>plan.lower_bound:
            plan=replace(plan,control_certificate=control)
        offered.setdefault(plan.graph.digest(),plan)
    seen={r["mode"] for r in attempts}
    for mode in ("index","cyclic-index","binary-function","binary-polynomial","field-polynomial"):
        if mode not in seen:attempts.append(dict(mode=mode,status="UNACQUIRED_AFTER_BIT_FLOOR"))
    return FiniteDomainPortfolio(tuple(offered.values()),tuple(attempts))


def compile_finite_domain_graph(graph,*,deadline=None):
    try:return _compile(graph,deadline)
    except (ProofUnavailable,MemoryError):return None


def compile_finite_domain_portfolio(graph,*,deadline=None):
    try:return _compile(graph,deadline,portfolio=True)
    except (ProofUnavailable,MemoryError):return None


def restore_finite_domain_graph(graph,supplied):
    if (not isinstance(supplied,dict) or supplied.get("kind")!="matrix-finite-domain-v1"
            or supplied.get("original_graph_sha256")!=graph.digest() or not isinstance(supplied.get("domains"),list)
            or supplied.get("mode") not in ("index","cyclic-index","binary-function","binary-polynomial","field-polynomial")):return None
    if supplied.get("mode")=="cyclic-index":
        lower=supplied.get("cyclic_translation_lower");orders=supplied.get("cyclic_orders")
        if (type(lower) is not int or lower<1 or not isinstance(orders,list)
                or any(type(n) is not int or n<1 for n in orders)
                or orders!=[len(d) if isinstance(d,list) else -1 for d in supplied["domains"]]):
            return None
    try:
        plan=_compile(graph,supplied=supplied)
        return plan if plan is not None and plan.proof()==supplied else None
    except (ProofUnavailable,MemoryError,TypeError,ValueError):return None
