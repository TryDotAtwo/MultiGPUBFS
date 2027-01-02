"""Certified factorized joint decoders using finite pair-state checks."""
from dataclasses import dataclass
from math import prod
from sys import getsizeof
from .independent_product_coordinates import compile_independent_product
from .structural_storage import ProofUnavailable

@dataclass(frozen=True)
class SeparableTupleCodec:
    radix: tuple
    sources: tuple
    target: int
    target_maps: tuple
    witness_words: tuple

    @property
    def domain(self):return prod(self.radix)

    def target_value(self,x):
        y=0
        for maps,v in reversed(tuple(zip(self.target_maps,x))):y=maps[v][y]
        return y

    def encode(self,codes,check=lambda:None):
        check()
        if len(codes)!=len(self.sources)+1:return None
        x=tuple(codes[i] for i in self.sources)
        if any(not 0<=v<n for v,n in zip(x,self.radix)):return None
        return x if self.target_value(x)==codes[self.target] else None

    def decode(self,x,check=lambda:None):
        check()
        if len(x)!=len(self.sources) or any(not 0<=v<n for v,n in zip(x,self.radix)):
            raise ValueError("SEPARABLE_DEPENDENCY_CODES")
        out=[None]*(len(self.sources)+1)
        for i,v in zip(self.sources,x):out[i]=v
        out[self.target]=self.target_value(x)
        return tuple(out)


def certify_target_catalogs(rows,moves,sources,target,words_by_source,storage,add,*,receipt=None,word_cache=None,compact_pairs=False):
    """Same finite all-tuples target proof, shared by one or many targets."""
    q=len(rows[target]);status="DEFERRED";peak=0;groups_checked=0;constant_layers=0;pair_actions=0
    try:
        for m in {m[target] for m in moves}:
            add(q);storage.fits(q*storage.pointer*2)
            if len(m)!=q or len(set(m))!=q or any(not 0<=x<q for x in m):status="NONREVERSIBLE_TARGET";return None
        def mul(a,b):
            add(len(b));storage.fits(storage.tuple_bytes(len(b)));return tuple(a[x] for x in b)
        def power(m,e):
            n=len(m);storage.fits(n*storage.pointer*3);out=list(range(n));seen=set()
            for x in range(n):
                if x in seen:continue
                cycle=[];y=x
                while y not in seen:
                    add(1);seen.add(y);cycle.append(y);y=m[y]
                for j,v in enumerate(cycle):add(1);out[v]=cycle[(j+e)%len(cycle)]
            return tuple(out)
        if word_cache is None:word_cache={}
        def evaluate(word,i):
            key=word,i
            if key in word_cache:return word_cache[key]
            if word and word[0]=="power":result=power(evaluate(word[1],i),word[2])
            else:
                result=tuple(range(len(rows[i])))
                for label,e in reversed(word):
                    m=moves[label][i]
                    result=mul(m if e==1 else power(m,e),result)
            storage.retain(getsizeof(result)+4*storage.pointer);word_cache[key]=result
            return result
        catalogs=[];ident=tuple(range(q));constant=set()
        for i,words in zip(sources,words_by_source):
            n=len(rows[i]);local=[(evaluate(w,i),evaluate(w,target)) for w in words]
            if compact_pairs and all(t==ident for _,t in local):
                # The independently certified local words reach
                # every source value and act identically on the
                # target. No separate source traversal is needed.
                add(n);storage.retain(storage.tuple_bytes(n))
                catalogs.append((ident,)*n);constant.add(i);constant_layers+=1
                continue
            storage.fits(n*(storage.tuple_bytes(q)+2*storage.pointer))
            table=[None]*n;table[0]=ident;todo=[0]
            for x in todo:
                for m,t in local:
                    add(1);y=m[x]
                    if table[y] is None:
                        table[y]=mul(t,table[x]);storage.retain(storage.tuple_bytes(q)+storage.pointer);todo.append(y)
            if len(todo)!=n:raise RuntimeError("SEPARABLE_SOURCE_ORBIT")
            storage.retain(storage.tuple_bytes(n));catalogs.append(tuple(table));storage.refresh()
        # Each source tuple is represented by a product of actual
        # transversal target maps. Verify the induced target label
        # identity for ALL tuples using a finite pair automaton.
        distinct=tuple(dict.fromkeys(moves))
        pair_states=[frozenset({(0,0)})]*len(distinct)
        for i,table in reversed(tuple(zip(sources,catalogs))):
            if i in constant:continue
            groups={};actions={}
            compact=compact_pairs and len(set(table))<len(table)
            for label,m in enumerate(distinct):
                add(1)
                # Object identity already certifies equal actual
                # local maps; extracted source aliases share it.
                # Different equal objects may be checked separately,
                # never accidentally identified by a hash.
                key=(id(m[i]),pair_states[label]);groups.setdefault(key,[]).append(label)
            for (map_id,pairs),labels in groups.items():
                m=distinct[labels[0]][i];nxt=set();groups_checked+=1
                if compact:
                    # Equal pairs of actual target maps induce
                    # identical transitions on every pair state.
                    # Materialize only distinct map pairs once.
                    ops=actions.get(map_id)
                    if ops is None:
                        aset={}
                        for x,t in enumerate(table):
                            add(1);op=(table[m[x]],t)
                            if op not in aset:storage.retain(storage.tuple_bytes(2)+3*storage.pointer);aset[op]=None
                        ops=tuple(aset);actions[map_id]=ops;pair_actions+=len(ops)
                    for a,b in pairs:
                        for u,v in ops:
                            add(1);pair=(u[a],v[b])
                            if pair not in nxt:
                                storage.retain(storage.tuple_bytes(2)+3*storage.pointer);nxt.add(pair)
                else:
                    for a,b in pairs:
                        for x,t in enumerate(table):
                            add(1);pair=(table[m[x]][a],t[b])
                            if pair not in nxt:
                                storage.retain(storage.tuple_bytes(2)+3*storage.pointer);nxt.add(pair)
                value=frozenset(nxt);peak=max(peak,len(value))
                storage.retain(getsizeof(value))
                for label in labels:pair_states[label]=value
            storage.refresh()
        for label,(m,pairs) in enumerate(zip(distinct,pair_states)):
            add(len(pairs))
            if any(a!=m[target][b] for a,b in pairs):status="EQUIVARIANCE_REFUTED";return None
        # The right-hand image is independent of the label.
        if len({b for a,b in pair_states[0]})!=q:status="TARGET_NOT_SURJECTIVE";return None
        status="CERTIFIED"
        return tuple(catalogs)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(status=status,pair_peak=peak,pair_groups=groups_checked,
                    constant_layers=constant_layers,distinct_pair_actions=pair_actions)


def compile_separable_dependency(rows,moves,target,storage,*,lease,receipt=None,singleton_only=False):
    """Certify a proposed dependent factor over a full localized source product."""
    rows=tuple(rows);moves=tuple(moves)
    if not 0<=target<len(rows) or not moves or any(not r for r in rows):return None
    sources=tuple(i for i in range(len(rows)) if i!=target);q=len(rows[target]);work=0
    status="DEFERRED";proof_receipt={};peak=0;groups_checked=0
    def add(k):
        nonlocal work
        storage.check()
        if work+k>lease:raise ProofUnavailable("SEPARABLE_DEPENDENCY_LEASE")
        work+=k
    try:
        if len(sources)<2 or q<=1:return None
        projected=[];seen_labels={}
        for m in moves:
            add(len(sources))
            if len(m)!=len(rows):status="INVALID";return None
            a=tuple(m[i] for i in sources)
            storage.retain(getsizeof(a)+4*storage.pointer)
            if a in seen_labels and seen_labels[a]!=m[target]:status="LABEL_COLLISION";return None
            seen_labels[a]=m[target];projected.append(a)
        projected=tuple(projected)
        p=compile_independent_product(tuple(rows[i] for i in sources),projected,storage,
                                      lease=lease-work,receipt=proof_receipt,singleton_only=singleton_only)
        work+=proof_receipt.get("work",0)
        if p is None:status="SOURCE_PRODUCT_UNCERTIFIED";return None
        target_receipt={}
        catalogs=certify_target_catalogs(rows,moves,sources,target,p.codec.local_words,storage,add,
                                       receipt=target_receipt)
        peak=target_receipt.get("pair_peak",0);groups_checked=target_receipt.get("pair_groups",0)
        if catalogs is None:status=target_receipt.get("status","DEFERRED");return None
        codec=SeparableTupleCodec(tuple(len(rows[i]) for i in sources),sources,target,
                                      tuple(catalogs),p.codec.local_words)
        from .schreier_digits import DigitBlocks
        status="CERTIFIED"
        return DigitBlocks(codec,p.boundaries,p.rows,p.moves,work,0)
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,status=status,source_proof=proof_receipt,
                                             pair_peak=peak,target=target,pair_groups=groups_checked)


def compile_separable_coordinates(rows,moves,storage,*,lease,receipt=None,targets=None,singleton_only=False):
    """Select a witnessed single joint dependent factor, not a guessed one."""
    work=0;attempts=[]
    # The finite pair-state proof has target-domain-squared upper
    # state count. Try the cheaper actual target geometry first.
    order=sorted(range(len(rows)) if targets is None else targets,key=lambda i:(len(rows[i])**2*sum(len(r) for j,r in enumerate(rows) if j!=i),
                                              -len(rows[i]),i))
    try:
        for target in order:
            storage.check()
            if work>=lease:break
            r={};plan=compile_separable_dependency(rows,moves,target,storage,
                                               lease=lease-work,receipt=r,singleton_only=singleton_only)
            work+=r.get("work",0);attempts.append(r)
            if plan is not None:
                # Include all actually purchased earlier proposals.
                plan.work=work
                return plan
        return None
    except (ProofUnavailable,MemoryError):return None
    finally:
        if receipt is not None:receipt.update(work=work,attempts=tuple(attempts))
