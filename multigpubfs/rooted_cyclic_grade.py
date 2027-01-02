"""Exact cyclic grading of a checked rooted affine ideal chart.

Only count-only BFS is considered here. A grade and a short positive
return witness are separate proofs. Neither alone asserts full orbit,
GPU availability, or runtime.
"""
from dataclasses import dataclass
from math import gcd,prod,isqrt
from sys import getsizeof
from time import monotonic
from struct import unpack_from

from .incoming_credit import _modular_reduce,_bezout
from .structural_storage import ProofStorage,ProofUnavailable,optional_proof


def _columns(q,ds,labels,check):
    """Effective affine differences on the actual admitted ideal box."""
    n=len(ds)
    if type(q) is not int or q<2 or any(type(d) is not int or d<1 or q%d for d in ds):
        raise ValueError("CYCLIC_GRADE_SHAPE")
    storage=ProofStorage(check);biases=[];columns=set();active=[]
    for label,rows in enumerate(labels):
        check();b=[0]*n;d={};last=-1
        for i,bi,terms in rows:
            if not last<i<n or not 0<=bi<q or bi%ds[i]:raise ValueError("CYCLIC_GRADE_ROW")
            last=i;b[i]=bi;old=-1
            for j,a in terms:
                if not old<j<n or not 0<a<q or (a*ds[j])%ds[i]:
                    raise ValueError("CYCLIC_GRADE_ROW")
                old=j
                if (v:=a*ds[j]%q):d.setdefault(j,{})[i]=v
        if not any(b) and not d:continue # globally identical on the ideal box
        storage.retain(storage.tuple_bytes(n)+n*getsizeof(q))
        biases.append(tuple(b));active.append(label)
        for col in d.values():
            value=tuple(sorted(col.items()))
            if value not in columns:
                storage.retain(storage.tuple_bytes(len(value))+len(value)*(storage.tuple_bytes(2)+2*getsizeof(q)))
                columns.add(value)
    if biases:
        b0=biases[0]
        for b in biases[1:]:
            col=tuple((i,v) for i,(x,y) in enumerate(zip(b,b0)) if (v:=(x-y)%q))
            if col and col not in columns:
                storage.retain(storage.tuple_bytes(len(col))+len(col)*(storage.tuple_bytes(2)+2*getsizeof(q)))
                columns.add(col)
    return tuple(active),tuple(biases),tuple(sorted(columns))


@dataclass(frozen=True)
class CyclicGrade:
    ring:int
    divisors:tuple
    character:tuple
    step:int
    labels:tuple
    coefficients:tuple
    quotient_steps:tuple
    gcd_prefix:tuple
    inverse_units:tuple
    free_radices:tuple

    @property
    def period(self):return self.ring//self.step
    @property
    def domain(self):return prod(self.ring//d for d in self.divisors)
    @property
    def class_size(self):return prod(self.free_radices)
    @property
    def plane_words(self):return (self.class_size+31)//32
    @property
    def bitmap_bytes(self):return 4*self.period*self.plane_words

    @classmethod
    def from_character(cls,q,ds,c,step,labels):
        if type(step) is not int or step<=0 or q%step or q//step<2:return None
        if len(c)!=len(ds) or any(type(x) is not int or not 0<=x<q for x in c):
            raise ValueError("CYCLIC_GRADE_CHARACTER")
        vals=tuple(x*d%q for x,d in zip(c,ds))
        if any(v%step for v in vals):return None
        m=q//step;coeff=tuple(v//step for v in vals)
        h=[m];ratios=[];inv=[];radices=[]
        for a,d in zip(coeff,ds):
            g=gcd(h[-1],a);r=h[-1]//g
            if (q//d)%r or a*(q//d)%m:raise ValueError("CYCLIC_GRADE_ORDER")
            ratios.append(r);inv.append(pow(a//g,-1,r) if r>1 else 0)
            radices.append((q//d)//r);h.append(g)
        if h[-1]!=1:return None
        out=cls(q,tuple(ds),tuple(c),step,tuple(labels),coeff,tuple(ratios),tuple(h),tuple(inv),tuple(radices))
        if out.class_size*m!=out.domain:raise ValueError("CYCLIC_GRADE_DOMAIN")
        return out

    def rank(self,z):
        """Grade and exact mixed-radix rank in that class."""
        if len(z)!=len(self.divisors):raise ValueError("CYCLIC_GRADE_STATE")
        rank=0;place=1;grade=0
        for v,d,a,r,n in zip(z,self.divisors,self.coefficients,self.quotient_steps,self.free_radices):
            if type(v) is not int or not 0<=v<self.ring or v%d:raise ValueError("CYCLIC_GRADE_STATE")
            x=v//d;grade=(grade+a*x)%self.period
            rank+=place*(x//r);place*=n
        return grade,rank

    def unrank(self,grade,rank):
        if type(grade) is not int or not 0<=grade<self.period or type(rank) is not int or not 0<=rank<self.class_size:
            raise ValueError("CYCLIC_GRADE_RANK")
        free=[]
        for radix in self.free_radices:
            rank,t=divmod(rank,radix);free.append(t)
        z=[0]*len(free);a=grade
        for i in range(len(z)-1,-1,-1):
            h=self.gcd_prefix[i+1];r=self.quotient_steps[i]
            if a%h:raise ValueError("CYCLIC_GRADE_CONGRUENCE")
            residue=((a//h)*self.inverse_units[i])%r if r>1 else 0
            x=residue+r*free[i]
            z[i]=self.divisors[i]*x
            a=(a-self.coefficients[i]*x)%self.period
        if a:raise ValueError("CYCLIC_GRADE_ROOT")
        return tuple(z)


def maximal_character(q,ds,labels,check=lambda:None):
    """Maximum order of the common increment among additive characters."""
    active,biases,columns=_columns(q,ds,labels,check)
    if not active:return None
    n=len(ds);storage=ProofStorage(check)
    storage.fits(n*len(columns)*(storage.pointer+getsizeof(q)))
    sparse=[dict(col) for col in columns]
    matrix=tuple(col.get(i,0) for i in range(n) for col in sparse)
    _,diagonal,u,_=_modular_reduce(matrix,n,q,check,columns=len(columns),transform=True)
    c=[0]*n;step=q;b0=biases[0]
    for d,row in zip(diagonal,u):
        check();mult=q//gcd(d,q);char=[mult*x%q for x in row]
        v=sum(x*y for x,y in zip(char,b0))%q
        new,s,t=_bezout(step,v)
        c=[(s*x+t*y)%q for x,y in zip(c,char)];step=new
    # Independent character verification from the actual effective columns.
    if any(sum(c[i]*v for i,v in col)%q for col in columns) or any(
            sum(x*y for x,y in zip(c,b))%q!=step%q for b in biases):
        raise ValueError("CYCLIC_GRADE_CERTIFICATE")
    return step,tuple(c),active


@optional_proof
def compile_grade(q,ds,labels,check=lambda:None):
    """Refusal is not proof that no nonlinear grade exists."""
    result=maximal_character(q,ds,labels,check)
    if result is None:return None
    step,c,active=result
    return CyclicGrade.from_character(q,ds,c,step,active)


def _matrix(q,n,rows):
    w=n+1;a=[int(i==j) for i in range(w) for j in range(w)]
    for i,b,terms in rows:
        a[i*w+n]=b
        for j,v in terms:a[i*w+j]=(a[i*w+j]+v)%q
    return tuple(a)


def _compose(q,n,a,b,check):
    w=n+1;out=[0]*(w*w)
    for i in range(w):
        check()
        for k in range(w):
            x=a[i*w+k]
            if x:
                for j in range(w):
                    out[i*w+j]=(out[i*w+j]+x*b[k*w+j])%q
    return tuple(out)


def _power(q,n,a,k,check):
    w=n+1;out=tuple(int(i==j) for i in range(w) for j in range(w))
    while k:
        check()
        if k&1:out=_compose(q,n,a,out,check)
        k//=2
        if k:a=_compose(q,n,a,a,check)
    return out


def _identity_on_box(q,ds,a):
    n=len(ds);w=n+1
    return all(a[i*w+n]%q==0 and all((a[i*w+j]-int(i==j))*d%q==0
                for j,d in enumerate(ds)) for i in range(n))


@dataclass(frozen=True)
class GradeReturns:
    grade:CyclicGrade
    inverse_matrices:tuple
    witnesses:tuple
    forward_matrices:tuple

    @property
    def radius(self):
        return max(w[2] if w[0]=="power" else len(w[1]) for w in self.witnesses)

    @property
    def history(self):return (self.radius+1)//self.grade.period


@optional_proof
def compile_short_returns(grade,labels,check=lambda:None,*,words=None):
    """Verify actual positive return words of exactly period-1.

    A repeated same-label power and, for period two, directly offered
    inverse labels are inexpensive sufficient candidates. An optional
    supplied positive word is independently composed and checked.
    Missing evidence is not exclusion of a shorter inverse word.
    """
    q,ds=grade.ring,grade.divisors;n=len(ds);w=n+1;m=grade.period
    storage=ProofStorage(check)
    storage.fits((len(grade.labels)*2+5)*w*w*(storage.pointer+getsizeof(q)))
    matrices={i:_matrix(q,n,labels[i]) for i in grade.labels}
    result=[];witnesses=[]
    for i,a in matrices.items():
        check();witness=None
        if m==2:
            for j,b in matrices.items():
                if _identity_on_box(q,ds,_compose(q,n,a,b,check)):
                    inverse=b;witness=("word",(j,));break
        if witness is None and words is not None and i in words:
            word=tuple(words[i])
            if len(word)!=m-1 or any(j not in matrices for j in word):
                raise ValueError("CYCLIC_GRADE_RETURN_WORD")
            inverse=tuple(int(k==j) for k in range(w) for j in range(w))
            for j in word:inverse=_compose(q,n,matrices[j],inverse,check)
            witness=("word",word)
        if witness is None:
            inverse=_power(q,n,a,m-1,check);witness=("power",i,m-1)
        if (not _identity_on_box(q,ds,_compose(q,n,a,inverse,check))
                or not _identity_on_box(q,ds,_compose(q,n,inverse,a,check))):return None
        result.append(inverse);witnesses.append(witness)
    return GradeReturns(grade,tuple(result),tuple(witnesses),tuple(matrices.values()))


def _effective_map(q,ds,a):
    """Canonical affine action on the ideal box, not nominal matrix bytes."""
    n=len(ds);w=n+1
    return tuple(v for i in range(n) for v in
        (*((a[i*w+j]*d)%q for j,d in enumerate(ds)),a[i*w+n]))


def _bounded_relative_order(q,ds,a,limit,check):
    """Find the exact order <=limit, if one exists, via bounded power collisions.

    The caller supplies the capacity-derived limit. Expand the search
    geometrically to avoid paying for a large bound when the actual order
    is small; no probabilities or universal order assumption are used.
    """
    n=len(ds);w=n+1;identity=tuple(int(i==j) for i in range(w) for j in range(w))
    if _identity_on_box(q,ds,a):return 1
    horizon=1
    while horizon<limit:
        check();horizon=min(limit,2*horizon)
        stride=isqrt(horizon-1)+1
        storage=ProofStorage(check)
        key_bytes=storage.tuple_bytes(n*w)+n*w*getsizeof(q)
        # Key/index storage is necessary; actual dict growth is charged
        # from its observed object size rather than a guessed multiplier.
        storage.fits(stride*(key_bytes+getsizeof(stride)))
        baby={};storage.retain(getsizeof(baby));power=identity
        for j in range(stride):
            check();key=_effective_map(q,ds,power)
            if key in baby:
                k=j-baby[key]
                return k if _identity_on_box(q,ds,_power(q,n,a,k,check)) else None
            old_size=getsizeof(baby)
            storage.fits(key_bytes+getsizeof(j))
            baby[key]=j
            storage.retain(getsizeof(key)+sum(map(getsizeof,key))+getsizeof(j)
                           +getsizeof(baby)-old_size)
            power=_compose(q,n,a,power,check)
        giant=power
        for i in range(1,(horizon+stride-1)//stride+1):
            check();key=_effective_map(q,ds,giant)
            if key in baby:
                k=i*stride-baby[key]
                if not _identity_on_box(q,ds,_power(q,n,a,k,check)):
                    # A collision without identity proves noninvertibility
                    # on the box: no positive power can yield identity.
                    return None
                if k<=horizon:return k
                break
            if i*stride<horizon:giant=_compose(q,n,power,giant,check)
    return None


@optional_proof
def compile_rolling_returns(grade,labels,history_limit,check=lambda:None):
    """Certified positive inverses admitting a finite rolling history.

    Search bounded same-label powers and actual one-step inverses, never
    claim these exhaust all possible positive words. Require J>1 here;
    the previous one-bit backend remains the smaller exact arm.
    """
    if type(history_limit) is not int or not 2<=history_limit<2**32:return None
    q,ds=grade.ring,grade.divisors;n=len(ds);w=n+1;m=grade.period
    storage=ProofStorage(check)
    storage.fits((len(grade.labels)*2+5)*w*w*(storage.pointer+getsizeof(q)))
    matrices={i:_matrix(q,n,labels[i]) for i in grade.labels}
    result=[];witnesses=[]
    for i,a in matrices.items():
        check();inverse=None;witness=None
        # In grade two a direct inverse gives J=1 regardless of order.
        if m==2:
            for j,b in matrices.items():
                if _identity_on_box(q,ds,_compose(q,n,a,b,check)):
                    inverse=b;witness=("word",(j,));break
        if inverse is None:
            relative=_power(q,n,a,m,check)
            k=_bounded_relative_order(q,ds,relative,history_limit,check)
            if k is None:return None
            exponent=k*m-1
            inverse=_power(q,n,a,exponent,check);witness=("power",i,exponent)
        if (not _identity_on_box(q,ds,_compose(q,n,a,inverse,check)) or
            not _identity_on_box(q,ds,_compose(q,n,inverse,a,check))):return None
        result.append(inverse);witnesses.append(witness)
    cert=GradeReturns(grade,tuple(result),tuple(witnesses),tuple(matrices.values()))
    return cert if cert.history>1 and cert.history<=history_limit else None


def rolling_history_limit(grade,aggregate_word_capacity,*,allow_one=False,min_slots=1):
    """Maximum representable J from actual total word capacity, before
    topology/owner cuts. No search if even a radix-3 arena cannot fit."""
    if aggregate_word_capacity<=0:return 0
    width=max(min_slots,(grade.class_size+aggregate_word_capacity-1)//aggregate_word_capacity)
    if width>(32 if allow_one else 20):return 0
    lo,hi=(2 if allow_one else 3),2**32-1
    while lo<hi:
        mid=(lo+hi+1)//2
        if mid**width<=2**32:lo=mid
        else:hi=mid-1
    return lo-1


@optional_proof
def packed_grade(proof,deadline=None,*,rolling_limit=None,positive_limit=None):
    """Reuse the verified rooted packed certificate, not a graph-family tag."""
    from .affine_packed import validate_certificate
    def check():
        if deadline is not None and monotonic()>=deadline:raise ProofUnavailable("CYCLIC_GRADE_DEADLINE")
    if deadline is not None:check.remaining_seconds=lambda:deadline-monotonic()
    if not isinstance(proof,dict) or proof.get("schema") not in (1,2,3,4,5) or not validate_certificate(proof):
        return None
    q,r=proof["prime"],proof["rank_digits"]
    ds=tuple(proof.get("digit_divisors",[1]*r));storage=ProofStorage(check)
    if proof["schema"] in (2,3,4,5):
        raw_hex=proof["rooted_program"];w=proof["original_elements"]
        storage.fits(len(raw_hex)*2+len(raw_hex)//8*(getsizeof(q)+storage.pointer))
        raw=bytes.fromhex(raw_hex);at=4*(w+(w if proof["schema"] in (3,5) else r))
        def read():
            nonlocal at
            x=unpack_from("<I",raw,at)[0];at+=4;return x
        labels=[]
        for _ in proof["original_generators"]:
            check();rows=[]
            for _ in range(read()):
                i,b,k=read(),read(),read()
                rows.append((i,b,tuple((read(),read()) for _ in range(k))))
            labels.append(tuple(rows))
        if at!=len(raw):return None
    else:
        maps,biases=proof["move_linear"],proof["move_deltas"]
        storage.fits(len(maps)*r*(r+1)*(getsizeof(q)+storage.pointer))
        labels=[]
        for a,b in zip(maps,biases):
            check();rows=[]
            for i,row in enumerate(a):
                terms=tuple((j,(v-int(i==j))%q) for j,v in enumerate(row) if (v-int(i==j))%q)
                if b[i] or terms:rows.append((i,b[i],terms))
            labels.append(tuple(rows))
    if "digit_divisors" not in proof:
        from .rooted_ideal_key import least_ideal_key
        ds=least_ideal_key(q,r,labels,check).divisors
    grade=compile_grade(q,ds,labels,check)
    if grade is None:return None
    short=compile_short_returns(grade,labels,check)
    if short is not None:return short
    rolling=compile_rolling_returns(grade,labels,rolling_limit(grade),check) if rolling_limit is not None else None
    if rolling is not None:return rolling
    if positive_limit is not None and deadline is not None:
        # Only buy this search when the inexpensive positive-power arm
        # could not establish a capacity-admitting inverse witness.
        from .affine_positive_returns import compile_positive_returns
        return compile_positive_returns(grade,labels,positive_limit(grade),check)
    return None

def native_payload(cert,proof):
    """Compact nonfixed digits, retain the exact physical decoder."""
    g=cert.grade;q=g.ring;r=len(g.divisors);w=r+1
    active=tuple(i for i,d in enumerate(g.divisors) if d<q)
    n=len(active)
    if not n or g.domain>=2**64 or q>=2**31:return None
    index={label:i for i,label in enumerate(g.labels)}
    witnesses=[]
    rolling=cert.history>1
    positive=any(w[0]=="word" and len(w[1])>1 for w in cert.witnesses)
    for witness in cert.witnesses:
        if positive:
            if witness[0]!="word":return None
            witnesses.extend((len(witness[1]),*(index[k] for k in witness[1])))
            continue
        if witness[0]=="power":
            if rolling:witnesses.extend((0,witness[2]))
            else:witnesses.append(2**32-1)
        elif g.period==2 and len(witness[1])==1:
            if rolling:witnesses.extend((1,index[witness[1][0]]))
            else:witnesses.append(index[witness[1][0]])
        else:return None
    moves=tuple(tuple(a[i*w+j] for i in active for j in (*active,r)) for a in cert.forward_matrices)
    if proof["schema"] in (2,3,4,5):
        raw=bytes.fromhex(proof["rooted_program"]);width=proof["original_elements"]
        origin=tuple(unpack_from("<I",raw,4*i)[0] for i in range(width))
        if proof["schema"] in (2,4):
            mapping=[r]*width
            for i in range(r):mapping[unpack_from("<I",raw,4*(width+i))[0]]=i
        else:mapping=[unpack_from("<I",raw,4*(width+i))[0] for i in range(width)]
        lookup={i:k for k,i in enumerate(active)}
        decoder=tuple(((lookup[i],1),) if i in lookup else () for i in mapping)
    else:
        origin=tuple(proof["origin"])
        decoder=tuple(tuple((k,proof["basis"][i][j]) for k,i in enumerate(active) if proof["basis"][i][j])
                     for j in range(len(origin)))
    return dict(affine_modulus=q,affine_period=g.period,
                affine_divisors=tuple(g.divisors[i] for i in active),
                affine_coefficients=tuple(g.coefficients[i] for i in active),
                affine_witnesses=tuple(witnesses),affine_word_witnesses=positive,affine_origin=origin,
                affine_decoder=decoder,rotation_moves=moves,n=n,
                affine_grade_program_digest=proof["program_digest"])
