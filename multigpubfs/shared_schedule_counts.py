"""Exact counts of labelled windows via ordered common shared schedules.

No private interleaving is enumerated globally. For each possible shared
map-class subsequence, a local private length vector describes a
multivariate coefficient. Merge factors by binomial shuffle. Identities
can be inserted anywhere after counting the effective word.
"""
from collections import Counter
from math import comb,inf
from sys import getsizeof
from dataclasses import dataclass

from .coupled_layers import _close
from .fitting_shared_paths import _seed,_child,_cost,_GroupedSuffixProfiles
from .structural_storage import ProofStorage,ProofUnavailable


@dataclass
class _Lease:
    check:object
    maximum:int
    work:int=0
    local_polynomials:int=0
    polynomial_hits:int=0

    def tick(self,n=1):
        self.check()
        self.work+=n
        if self.work>self.maximum:
            raise ProofUnavailable("SHARED_COUNT_LOCAL_SCAN_ALLOWANCE")


def _suffix_feasible(prefix,depth,suffix,maximum,lease):
    for d,rows in suffix.rows:
        lease.tick()
        value=depth+d
        if value>maximum:break
        for a,b in zip(prefix,rows):
            lease.tick(len(a))
            value+=min(x+y for x,y in zip(a,b))
            if value>maximum:break
        if value<=maximum:return True
    return False


def _fixed_reverse(alphabet,i,word,target,lease):
    """Exact private suffix lengths at each specified shared phase."""
    n=alphabet.sizes[i];reverse=alphabet.reverse[i]
    tail=_close([0 if x==target else inf for x in range(n)],reverse,lease.tick)
    out=[tail]
    for g in reversed(word):
        lease.tick(n)
        tail=_close([tail[x] for x in alphabet.moves[g][i]],reverse,lease.tick)
        out.append(tail)
    return tuple(reversed(out))


def _add(table,key,count,storage):
    old=table.get(key)
    if old is None:
        storage.retain(getsizeof(key)+getsizeof(count)+4*storage.pointer)
        table[key]=count
    else:
        value=old+count
        storage.retain(max(0,getsizeof(value)-getsizeof(old)))
        table[key]=value


def _local_polynomial(alphabet,i,word,target,budget,lease,storage):
    """Counts by private lengths in every gap, conditional on common word."""
    storage.refresh();check=storage.check
    n=alphabet.sizes[i];phases=len(word)+1
    storage.fits(phases*(storage.tuple_bytes(n)+n*getsizeof(budget)))
    tail=_fixed_reverse(alphabet,i,word,target,lease)
    if tail[0][0]>budget:return {}
    # Class aliases can share one local transition evaluation, but every
    # original private label contributes its multiplicity.
    private=tuple((alphabet.moves[g][i],len(alphabet.aliases[g])) for g in alphabet.private[i])
    before={((),0):1};result={}
    for phase in range(phases):
        lease.tick();following={};frontier=before
        length=0
        while frontier:
            check();next_frontier={}
            for (prefix,state),count in frontier.items():
                lease.tick();used=sum(prefix)+length
                if used+tail[phase][state]>budget:continue
                vector=prefix+(length,)
                if phase+1==phases:
                    if state==target:_add(result,vector,count,storage)
                else:
                    child=alphabet.moves[word[phase]][i][state]
                    if used+tail[phase+1][child]<=budget:
                        _add(following,(vector,child),count,storage)
                if used<budget:
                    for move,mult in private:
                        lease.tick();child=move[state]
                        if used+1+tail[phase][child]<=budget:
                            _add(next_frontier,(prefix,child),count*mult,storage)
            frontier=next_frontier;length+=1
            storage.refresh()
        before=following
    return result


def _convolve(polynomials,minimums,budget,lease,storage):
    """Binomial convolution is an integer divided-power product."""
    if any(not p for p in polynomials):return {}
    # A smaller actual polynomial first reduces retained intermediate
    # geometry. This is a work ordering, not an optimality assumption.
    order=sorted(range(len(polynomials)),key=lambda i:len(polynomials[i]))
    width=len(next(iter(polynomials[order[0]])))
    combined={(0,)*width:1};remaining=sum(minimums)
    for i in order:
        storage.refresh();remaining-=minimums[i];following={}
        for a,x in combined.items():
            lease.tick()
            for b,y in polynomials[i].items():
                lease.tick(width)
                degree=tuple(v+w for v,w in zip(a,b))
                if sum(degree)+remaining>budget:continue
                ways=x*y
                for u,v,c in zip(a,b,degree):
                    if u and v:ways*=comb(c,v)
                _add(following,degree,ways,storage)
        combined=following
    return combined


def _count_schedule(alphabet,word,profile,target,maximum,lease,storage):
    depth=len(word);budget=maximum-depth
    minima=tuple(row[t] for row,t in zip(profile,target))
    if inf in minima:return {}
    slack=budget-sum(minima)
    if slack<0:return {}
    local=[];memo={}
    for i,(minimum,t) in enumerate(zip(minima,target)):
        lease.tick()
        # Equal actual local map catalogues and requested target yield
        # the same polynomial even though their original label IDs differ.
        # Multiplicity is part of the key; no graph-name equivalence.
        private=tuple(sorted((alphabet.moves[g][i],len(alphabet.aliases[g])) for g in alphabet.private[i]))
        shared=tuple(alphabet.moves[g][i] for g in word)
        lease.tick(sum(len(m) for m,_ in private)+sum(map(len,shared)))
        key=(alphabet.sizes[i],private,shared,t,minimum+slack)
        p=memo.get(key)
        if p is None:
            p=_local_polynomial(alphabet,i,word,t,minimum+slack,lease,storage)
            if not p:raise RuntimeError("SHARED_COUNT_MINIMUM")
            if min(map(sum,p))!=minimum:raise RuntimeError("SHARED_COUNT_PRIVATE_COST")
            lease.local_polynomials+=1
            storage.retain(getsizeof(key)+getsizeof(private)+getsizeof(shared)+4*storage.pointer)
            memo[key]=p
        else:lease.polynomial_hits+=1
        local.append(p)
    counts=_convolve(local,minima,budget,lease,storage)
    factor=1
    for g in word:
        lease.tick();factor*=len(alphabet.aliases[g])
    histogram=Counter()
    for lengths,n in counts.items():
        lease.tick();length=depth+sum(lengths);histogram[length]+=n*factor
    return histogram


def _schedule_histogram(alphabet,target,suffix,maximum,lease,storage):
    """Visit feasible *distinct* common map words, never quotient their count."""
    root=_seed(alphabet,(0,)*len(alphabet.sizes),False,lease.tick)
    def children(word,p):
        if len(word)>=maximum:return
        cap=maximum-len(word)-1
        for g in alphabet.shared:
            lease.tick(sum(alphabet.sizes))
            child=_child(alphabet,p,g,False,cap,lease.tick)
            if child is not None and _suffix_feasible(child,len(word)+1,suffix,maximum,lease):
                yield word+(g,),child
    hist=Counter();schedules=0
    if not _suffix_feasible(root,0,suffix,maximum,lease):return hist,schedules
    # Iterative depth-first search retains only active common-word
    # prefixes. Profile dominance is used only in the suffix feasibility
    # predicate, never to identify different counted words.
    stack=[iter((((),root),))]
    while stack:
        lease.tick();item=next(stack[-1],None)
        if item is None:
            stack.pop();continue
        word,p=item
        if _cost(p,target,len(word),maximum)!=inf:
            counts=_count_schedule(alphabet,word,p,target,maximum,lease,storage)
            for length,n in counts.items():
                lease.tick();hist[length]+=n
            schedules+=1
        # Every active prefix holds a complete local profile and word.
        storage.fits((len(word)+1)*(sum(storage.tuple_bytes(n) for n in alphabet.sizes)
                                    +storage.tuple_bytes(len(word))+storage.pointer))
        stack.append(children(word,p))
    return hist,schedules


def _identity_count(alphabet):
    identities=tuple(tuple(range(n)) for n in alphabet.sizes)
    return sum(len(a) for m,a in zip(alphabet.moves,alphabet.aliases) if m==identities)


def count_shared_window(alphabet,targets,minimum,maximum,check,*,work_allowance=None,output_bounded=False):
    """Return exact histogram or a priced optional-proof refusal.

    Default allowance = one complete local map-table scan per
    requested length from zero to the upper limit. If output is
    explicitly bounded, optional counting is instead priced only to
    the compulsory shortest length, not arbitrarily distant window
    lengths that the writer may never reach. This is a structural
    work budget, not a measured speed claim. The streaming
    window remains the exact fallback if count geometry exceeds it.
    """
    storage=ProofStorage(check);check=storage.check
    geometry=sum(len(local) for move in alphabet.moves for local in move)
    extent=minimum if output_bounded else maximum
    allowance=geometry*(extent+1) if work_allowance is None else work_allowance
    lease=_Lease(check,allowance);effective=Counter();schedules=0;grouped=False
    try:
        for _,target,suffix in targets:
            lease.tick();storage.refresh()
            if isinstance(suffix,_GroupedSuffixProfiles):
                grouped=True
                # Distinct connected alphabets interleave freely. Count
                # only local shared schedules, then shuffle full local
                # words via the ordinary binomial convolution.
                remaining=sum(suffix.minima);hist={0:1};num=0
                slack=maximum-remaining
                if slack<0:continue
                for (_,sub,t,table),m in zip(suffix.components,suffix.minima):
                    lease.tick();remaining-=m
                    local,n=_schedule_histogram(sub,t,table,m+slack,lease,storage)
                    num+=n;following={}
                    for a,x in hist.items():
                        for b,y in local.items():
                            lease.tick()
                            if a+b+remaining<=maximum:
                                _add(following,a+b,x*y*comb(a+b,b),storage)
                    hist=following;storage.refresh()
            else:
                hist,num=_schedule_histogram(alphabet,target,suffix,maximum,lease,storage)
            schedules+=num
            for length,value in hist.items():
                lease.tick();effective[length]+=value
        identities=_identity_count(alphabet);hist=Counter()
        for k,n in effective.items():
            lease.tick()
            if identities:
                for length in range(k,maximum+1):
                    lease.tick()
                    hist[length]+=n*comb(length,k)*identities**(length-k)
            else:hist[k]+=n
        if not hist or min(hist)!=minimum:raise RuntimeError("SHARED_COUNT_GLOBAL_MINIMUM")
        if any(n<=0 or not minimum<=d<=maximum for d,n in hist.items()):
            raise RuntimeError("SHARED_COUNT_LENGTH")
        return tuple(sorted(hist.items())),dict(shared_window_count_status="EXACT",
                    shared_count_work=lease.work,shared_count_allowance=allowance,
                    shared_count_effective_schedules=schedules,shared_count_identity_labels=identities,
                    shared_count_schedule_scope="sum_independent_components" if grouped else "global",
                    shared_count_local_polynomials=lease.local_polynomials,
                    shared_count_polynomial_hits=lease.polynomial_hits)
    except (ProofUnavailable,MemoryError) as exc:
        return None,dict(shared_window_count_status="DEFERRED_RESOURCE_OR_WORK",
                         shared_count_work=lease.work,shared_count_allowance=allowance,
                         shared_count_local_polynomials=lease.local_polynomials,
                         shared_count_polynomial_hits=lease.polynomial_hits)
