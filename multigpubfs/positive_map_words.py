"""Resource-priced exact positive inverse words in finite map groups."""
from sys import getsizeof
from .structural_storage import ProofStorage,ProofProgress


def object_bytes(value):
    return getsizeof(value)+(sum(map(object_bytes,value)) if isinstance(value,tuple) else 0)


def shortest_positive_word(identity,matrices,inverses,target,limit,compose,key_of,check,storage):
    """Shortest positive word, using complete bidirectional map layers."""
    ik=key_of(identity);tk=key_of(target)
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
                m=compose(b,a);k=key_of(m)
                if k in seen[side]:continue
                new=(j,)+path if side else path+(j,)
                old=seen[1-side].get(k)
                if old is not None:return old[1]+new if side else new+old[1]
                before=getsizeof(seen[side])
                storage.fits(object_bytes(k)+object_bytes(m)+getsizeof(new))
                seen[side][k]=(m,new);next_front.append(k)
                storage.retain(object_bytes(k)+object_bytes(m)+getsizeof(new)
                               +getsizeof(seen[side])-before+storage.pointer)
            progress.advance(len(rows),(len(front[side])-pos-1)*len(rows))
        depth[side]+=1;front[side]=tuple(next_front)
    return None



def positive_inverse_words(identity,matrices,inverses,period,limit,compose,key_of,check,*,receipt=None):
    """Reuse cyclic relations, then independently verify both compositions."""
    if not matrices or len(matrices)!=len(inverses) or period<2 or limit<1:return None
    storage=ProofStorage(check)
    words={};attempts=0
    for i,target in enumerate(inverses):
        check()
        if i in words:continue
        # Large maps and search tables are charged to the caller's live
        # proof lease. Release the previous target's scratch first.
        storage.refresh();attempts+=1
        word=shortest_positive_word(identity,matrices,inverses,target,limit,compose,key_of,check,storage)
        if word is None:return None
        cycle=(i,*word)
        if len(cycle)%period:raise RuntimeError("CYCLIC_RETURN_GRADE")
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
    result=[]
    for i,a in enumerate(matrices):
        word=words[i];v=identity
        if not 0<len(word)<=limit or (len(word)+1)%period:raise RuntimeError("CYCLIC_RETURN_LENGTH")
        for k in word:v=compose(matrices[k],v)
        if key_of(compose(a,v))!=key_of(identity) or key_of(compose(v,a))!=key_of(identity):
            raise RuntimeError("CYCLIC_RETURN_WORD_COMPOSITION")
        result.append(tuple(word))
    if receipt is not None:receipt.update(target_searches=attempts,labels=len(matrices),history=(max(map(len,result))+1)//period)
    return tuple(result)
