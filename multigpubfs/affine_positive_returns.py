"""Exact positive inverse words on finite affine ideal boxes.

Matrix maps, not graph vertices, are the search states. A failed
resource-limited proposal is not a claim of nonexistence.
"""
from math import gcd
from sys import getsizeof
from .incoming_credit import _modular_reduce
from .structural_storage import ProofStorage,ProofUnavailable,ProofProgress,optional_proof


def inverse_on_box(q,ds,a,check=lambda:None):
    """Solve A D x = y (mod q) for the actual ideal generators and bias.

    The preimage of d_j e_j has order dividing q/d_j, so its actual
    coordinates are divisible by d_j. This gives an ordinary affine
    representative on the ideal box even with noninvertible nominal A.
    Both compositions are checked independently on the box.
    """
    from .rooted_cyclic_grade import _compose,_identity_on_box
    n=len(ds);w=n+1
    if type(q) is not int or q<2 or any(type(d) is not int or d<1 or q%d for d in ds):return None
    if (len(a)!=w*w or tuple(a[-w:])!=(0,)*n+(1,) or
            any(type(v) is not int or not 0<=v<q for v in a) or
            any(a[i*w+n]%ds[i] or any(a[i*w+j]*ds[j]%ds[i] for j in range(n)) for i in range(n))):
        return None
    storage=ProofStorage(check)
    storage.fits((n*n+2*w*w)*(storage.pointer+getsizeof(q)))
    actual=tuple(a[i*w+j]*ds[j]%q for i in range(n) for j in range(n))
    _,diag,u,_,v=_modular_reduce(actual,n,q,check,transform=True,column_transform=True)
    def preimage(y):
        rhs=[sum(x*z for x,z in zip(row,y))%q for row in u]
        t=[]
        for d,r in zip(diag,rhs):
            g=gcd(d,q)
            if r%g:return None
            mod=q//g;t.append(r//g*pow(d//g,-1,mod)%mod if mod>1 else 0)
        return tuple(ds[i]*(sum(x*z for x,z in zip(row,t))%q)%q for i,row in enumerate(v))
    b=preimage(tuple(-a[i*w+n]%q for i in range(n)))
    if b is None:return None
    out=[0]*(w*w);out[-1]=1
    for i,z in enumerate(b):out[i*w+n]=z
    for j,d in enumerate(ds):
        check();rhs=[0]*n;rhs[j]=d%q;col=preimage(rhs)
        if col is None or any(x%d for x in col):return None
        for i,z in enumerate(col):out[i*w+j]=z//d
    out=tuple(out)
    if not (_identity_on_box(q,ds,_compose(q,n,a,out,check)) and
            _identity_on_box(q,ds,_compose(q,n,out,a,check))):return None
    return out


def _meet(q,ds,matrices,inverses,target,limit,check,storage):
    """Shortest positive word, using complete bidirectional map layers."""
    from .rooted_cyclic_grade import _compose,_effective_map
    n=len(ds);w=n+1;identity=tuple(int(i==j) for i in range(w) for j in range(w))
    ik=_effective_map(q,ds,identity);tk=_effective_map(q,ds,target)
    if ik==tk:return ()
    seen=[{ik:(identity,())},{tk:(target,())}]
    storage.retain(sum(getsizeof(t) for t in seen)+sum(getsizeof(k)+getsizeof(a) for k,a in ((ik,identity),(tk,target))))
    front=[(ik,),(tk,)];depth=[0,0]
    while sum(depth)<limit and all(front):
        check()
        # Each expansion has the same label count. Choose fewer actual
        # pending maps; tie by forward progress. No guessed growth rate.
        side=int(len(front[1])<len(front[0]));rows=inverses if side else matrices
        next_front=[];progress=ProofProgress(check)
        for pos,key in enumerate(front[side]):
            a,path=seen[side][key]
            for j,b in enumerate(rows):
                check()
                m=_compose(q,n,b,a,check);k=_effective_map(q,ds,m)
                if k in seen[side]:continue
                new=(j,)+path if side else path+(j,)
                old=seen[1-side].get(k)
                if old is not None:return old[1]+new if side else new+old[1]
                before=getsizeof(seen[side])
                storage.fits(getsizeof(k)+getsizeof(m)+getsizeof(new)+sum(map(getsizeof,k))+sum(map(getsizeof,m)))
                seen[side][k]=(m,new);next_front.append(k)
                storage.retain(getsizeof(k)+getsizeof(m)+getsizeof(new)+sum(map(getsizeof,k))+sum(map(getsizeof,m))
                               +getsizeof(seen[side])-before+storage.pointer)
            progress.advance(len(rows),(len(front[side])-pos-1)*len(rows))
        depth[side]+=1;front[side]=tuple(next_front)
    return None


@optional_proof
def compile_positive_returns(grade,labels,history_limit,check=lambda:None,*,receipt=None):
    """Find a capacity-admitting positive reverse word for every label.

    Reuse every cyclic rotation of a discovered identity word. The
    resulting witnesses are then composed again on the original ideal
    box; the search table is not itself trusted as a certificate.
    """
    from .rooted_cyclic_grade import _matrix,_compose,_identity_on_box,GradeReturns
    if type(history_limit) is not int or history_limit<1:return None
    q,ds=grade.ring,grade.divisors;n=len(ds);w=n+1
    m=grade.period;limit=history_limit*m-1
    storage=ProofStorage(check)
    storage.fits(2*len(grade.labels)*(storage.tuple_bytes(w*w)+w*w*getsizeof(q)))
    matrices=tuple(_matrix(q,n,labels[i]) for i in grade.labels)
    inverses=tuple(inverse_on_box(q,ds,a,check) for a in matrices)
    if any(a is None for a in inverses):return None
    words={};attempts=0
    for i,target in enumerate(inverses):
        check()
        if i in words:continue
        # Large maps and search tables are charged to the caller's live
        # proof lease. Release the previous target's scratch first.
        storage.refresh();attempts+=1
        word=_meet(q,ds,matrices,inverses,target,limit,check,storage)
        if word is None:return None
        cycle=(i,*word)
        if len(cycle)%m:raise RuntimeError("CYCLIC_RETURN_GRADE")
        # A cycle can repeat a label; any rotation omitting that
        # occurrence suffices. At most one new path per distinct label.
        storage.refresh()
        for p,k in enumerate(cycle):
            check()
            if k in words and len(words[k])<=len(cycle)-1:continue
            storage.fits(2*storage.tuple_bytes(len(cycle)-1))
            candidate=cycle[p+1:]+cycle[:p]
            before=getsizeof(words);words[k]=candidate
            storage.retain(getsizeof(candidate)+getsizeof(words)-before+storage.pointer)
    identity=tuple(int(i==j) for i in range(w) for j in range(w))
    result=[];witnesses=[]
    for i,a in enumerate(matrices):
        word=words[i];v=identity
        if not 0<len(word)<=limit or (len(word)+1)%m:raise RuntimeError("CYCLIC_RETURN_LENGTH")
        for k in word:v=_compose(q,n,matrices[k],v,check)
        if not (_identity_on_box(q,ds,_compose(q,n,a,v,check)) and
                _identity_on_box(q,ds,_compose(q,n,v,a,check))):
            raise RuntimeError("CYCLIC_RETURN_WORD_COMPOSITION")
        result.append(v);witnesses.append(("word",tuple(grade.labels[k] for k in word)))
    cert=GradeReturns(grade,tuple(result),tuple(witnesses),matrices)
    if receipt is not None:receipt.update(target_searches=attempts,labels=len(matrices),history=cert.history)
    return cert
