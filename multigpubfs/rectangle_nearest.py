"""Exact nearest via inverse images of Cartesian rectangles.

A deterministic componentwise map preserves rectangles under inverse
image. The reverse search is in the finite space of local subsets,
not in the product of physical predecessor combinations.
"""
from math import prod
from sys import getsizeof,int_info
from .structural_storage import ProofUnavailable,ProofProgress

_DIGIT=int_info.bits_per_digit


def _bits(mask):
    while mask:
        bit=mask&-mask;mask^=bit
        yield bit.bit_length()-1


def _digits(mask):
    return max(1,(mask.bit_length()+_DIGIT-1)//_DIGIT)


class _Work:
    def __init__(self,limit):
        self.limit=limit
        self.done=0
        self.cold=None
        self.compressed=False

    def spend(self,n):
        self.done+=n
        if self.limit is not None and self.done>self.limit:
            raise ProofUnavailable("RECTANGLE_FORWARD_GEOMETRY_LEASE")
    def next_proposal(self):
        # An atomic predecessor proposal may provide compression evidence.
        # Complete it before declining at the cold lease; the global
        # operation-geometry cap still applies inside that proposal.
        if not self.compressed and self.cold is not None and self.done>self.cold:
            raise ProofUnavailable("RECTANGLE_NO_OBSERVED_COMPRESSION")


class _Inverse:
    def __init__(self,m,storage,work):
        check=storage.check
        self.n=len(m)
        storage.fits(((len(m)+_DIGIT-1)//_DIGIT)*int_info.sizeof_digit+getsizeof(0))
        self.full=(1<<self.n)-1
        self.identity=True
        for i,x in enumerate(m):
            check();work.spend(1)
            if x!=i:self.identity=False
        if self.identity:
            self.fibres=None
            return
        storage.fits(storage.tuple_bytes(len(m))+len(m)*(getsizeof([])+storage.pointer+getsizeof(len(m)-1)))
        pred=[[] for _ in m]
        for i,x in enumerate(m):
            check();work.spend(1);pred[x].append(i)
        storage.fits(sum(storage.tuple_bytes(len(x)) for x in pred)+storage.tuple_bytes(len(m)))
        self.fibres=tuple(tuple(x) for x in pred)
        storage.retain(getsizeof(self.fibres)+sum(map(getsizeof,self.fibres))
                       +sum(getsizeof(x) for fibre in self.fibres for x in fibre))

    def preimage(self,mask,check,work):
        if self.identity or mask==0 or mask==self.full:return mask
        # A total map satisfies preimage(complement)=complement(preimage).
        # Choose exactly by the number of destinations and their incoming
        # sources. No density threshold or estimated inverse branching.
        other=self.full^mask
        complement=mask.bit_count()>other.bit_count()
        selected=other if complement else mask
        count=0
        for t in _bits(selected):
            check();work.spend(_digits(selected)+1);count+=len(self.fibres[t])
        if selected.bit_count()+count > self.n-selected.bit_count()+self.n-count:
            selected=self.full^selected;complement=not complement
        out=0
        for t in _bits(selected):
            check();work.spend(_digits(selected)+1)
            for s in self.fibres[t]:
                check();work.spend(max(_digits(out),s//_DIGIT+1))
                out|=1<<s
        return self.full^out if complement else out


class _Containment:
    """Posting bitsets: bit i means rectangle i contains local value v.

    Intersect the postings for every required local value. A remaining
    bit is an exact coordinatewise superset, not a heuristic match.
    All inserted nodes have priority (depth,target ID) no greater than
    the current candidate, so any such node safely dominates it.
    """
    def __init__(self,sizes,storage,work):
        storage.fits(sum(storage.tuple_bytes(n) for n in sizes))
        self.posts=[[0]*n for n in sizes]
        storage.retain(sum(map(getsizeof,self.posts))+getsizeof(self.posts))
        self.storage=storage;self.work=work

    def contains(self,rect):
        candidates=None
        for mask,post in zip(rect,self.posts):
            for v in _bits(mask):
                self.storage.check()
                p=post[v]
                self.work.spend(_digits(mask)+_digits(p)+(0 if candidates is None else _digits(candidates)))
                candidates=p if candidates is None else candidates&p
                if not candidates:return False
        return bool(candidates)

    def add(self,rect,index):
        self.storage.fits(index//8+getsizeof(0))
        flag=1<<index
        for mask,post in zip(rect,self.posts):
            for v in _bits(mask):
                self.storage.check()
                old=post[v]
                self.work.spend(_digits(mask)+max(_digits(old),_digits(flag)))
                self.storage.fits(getsizeof(flag))
                new=old|flag
                self.storage.retain(max(0,getsizeof(new)-getsizeof(old)))
                post[v]=new


def rectangle_nearest(rows,moves,labels,eligible,storage,*,work_guard=True):
    """Complete exact result, or ProofUnavailable for optional selection.

    work_guard=False is the unbounded finite CPU oracle route used to
    test the same solver independently of the admission policy.
    """
    check=storage.check
    info=dict(rectangle_nodes=0,rectangle_transitions=0,rectangle_dominated=0,
              rectangle_exact_duplicates=0,rectangle_empty_preimages=0,
              rectangle_max_preimage_volume=1,rectangle_peak_frontier=0)
    if not eligible:return None,info
    sizes=tuple(map(len,rows));width=len(sizes)
    # One ordinary projected forward BFS visits at most this many
    # Cartesian states. It needs at most domain*labels*width map reads.
    # Use this as a *work geometry* cap, not a wall-time prediction.
    limit=prod(sizes)*len(moves)*width if work_guard else None
    work=_Work(limit)
    cache={};inverse=[]
    for move in moves:
        tables=[]
        for m in move:
            check()
            if id(m) not in cache:
                cache[id(m)]=_Inverse(m,storage,work)
                storage.retain(getsizeof(id(m))+3*storage.pointer)
            tables.append(cache[id(m)])
        inverse.append(tuple(tables))
    catalogue_entries=sum(t.n for t in cache.values())
    storage.refresh()
    index=_Containment(sizes,storage,work)
    nodes=[];seen={}
    targets={i:t for i,t,_ in eligible}
    def add(rect,depth,target,parent,label):
        check()
        if rect in seen:
            info["rectangle_exact_duplicates"]+=1
            return None
        if index.contains(rect):
            info["rectangle_dominated"]+=1
            return None
        k=len(nodes)
        storage.retain(getsizeof(rect)+sum(map(getsizeof,rect))+storage.tuple_bytes(5)+4*storage.pointer)
        nodes.append((rect,depth,target,parent,label));seen[rect]=k
        index.add(rect,k)
        return k
    frontier=[]
    # Later target IDs never dominate an earlier one at equal depth.
    for i,_,codes in sorted(eligible,key=lambda x:x[0]):
        rect=tuple(1<<x for x in codes)
        k=add(rect,0,i,None,None)
        if k is not None:frontier.append(k)
    if work_guard:
        # One further pass over the actual inverse table entries buys
        # evidence of compression or a complete short proof. Without
        # either, the ordinary fallback is not delayed by an unbounded
        # search of singleton rectangles.
        work.cold=work.done+catalogue_entries
    progress=ProofProgress(check)
    def witness(k):
        rect,d,i,parent,label=nodes[k]
        storage.fits(storage.tuple_bytes(d)*2)
        word=[]
        while parent is not None:
            check();word.append(labels[label])
            _,_,_,parent,label=nodes[parent]
        if len(word)!=d:raise RuntimeError("RECTANGLE_WITNESS_LENGTH")
        return d,i,targets[i],tuple(word)
    def finish(result):
        info.update(rectangle_nodes=len(nodes),rectangle_work=work.done,
                    rectangle_work_cap=limit,rectangle_cold_lease=work.cold,
                    rectangle_compression_observed=work.compressed,
                    rectangle_unique_local_inverse_tables=len(cache))
        return result,info
    while frontier:
        check()
        info["rectangle_peak_frontier"]=max(info["rectangle_peak_frontier"],len(frontier))
        after=[]
        # Test the entire current depth before looking one step deeper.
        # Within a depth the origin IDs are sorted; the first successful
        # child in the ensuing order already gives the exact tie winner.
        for k in frontier:
            check();rect=nodes[k][0]
            if all(mask&1 for mask in rect):return finish(witness(k))
        for position,k in enumerate(frontier):
            rect,depth,i,parent,old_label=nodes[k]
            for g,tables in enumerate(inverse):
                check();work.next_proposal()
                masks=[];volume=1
                for table,mask in zip(tables,rect):
                    check();work.spend(1)
                    child=table.preimage(mask,check,work)
                    if not child:break
                    masks.append(child);volume*=child.bit_count()
                info["rectangle_transitions"]+=1
                if len(masks)!=width:
                    info["rectangle_empty_preimages"]+=1;continue
                if volume>1:work.compressed=True
                info["rectangle_max_preimage_volume"]=max(info["rectangle_max_preimage_volume"],volume)
                child=tuple(masks)
                if all(mask&1 for mask in child):
                    d,i,target,word=witness(k)
                    return finish((d+1,i,target,(labels[g],)+word))
                node=add(child,depth+1,i,k,g)
                if node is not None:after.append(node)
            progress.advance(len(moves),(len(frontier)-position-1)*len(moves))
        # Frontiers are already in increasing origin order: each
        # expansion appends children of one parent, and earlier
        # equal-depth/ID entries can only be removed by dominance.
        frontier=after
        storage.refresh()
    return finish(None)
