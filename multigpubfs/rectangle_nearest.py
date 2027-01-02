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

    def point(self,code):
        """Least prior rectangle ID containing a concrete point."""
        candidates=None
        for v,post in zip(code,self.posts):
            self.storage.check();p=post[v]
            self.work.spend(_digits(p)+(0 if candidates is None else _digits(candidates)))
            candidates=p if candidates is None else candidates&p
            if not candidates:return None
        return (candidates&-candidates).bit_length()-1

    def region_mask(self,rect,n):
        """All prior POINT IDs in this rectangle (one value per factor)."""
        candidates=(1<<n)-1
        for mask,post in zip(rect,self.posts):
            self.storage.check()
            full=(1<<len(post))-1
            if mask==full:continue
            other=full^mask
            complement=other.bit_count()<mask.bit_count()
            selected=other if complement else mask
            allowed=0
            for v in _bits(selected):
                self.storage.check();p=post[v]
                self.work.spend(_digits(selected)+max(_digits(allowed),_digits(p)))
                allowed|=p
            self.work.spend(_digits(candidates)+_digits(allowed))
            candidates &= ~allowed if complement else allowed
            if not candidates:return 0
        return candidates

    def region(self,rect,n):
        candidates=self.region_mask(rect,n)
        return (candidates&-candidates).bit_length()-1 if candidates else None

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


def rectangle_nearest(rows,moves,labels,eligible,storage,*,work_guard=True,bidirectional=True,capture=None):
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
    if capture is not None:
        capture["inverse"]=tuple(inverse)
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
    root=(0,)*width
    points=[(root,0,None,None)];point_seen={root:0}
    forward=[0];forward_depth=reverse_depth=0
    point_index=None
    best=None
    reverse_sample=None
    forward_transitions=0
    forward_layers=reverse_layers=0
    def root_in(rect):return all(mask&1 for mask in rect)
    def meet(p,k):
        nonlocal best
        candidate=(points[p][1]+nodes[k][1],nodes[k][2],p,k)
        if best is None or candidate[:2]<best[:2]:best=candidate
    def witness(pair):
        if pair is None:return None
        d,i,p,k=pair
        storage.fits(storage.tuple_bytes(d)*2)
        a=[]
        while points[p][2] is not None:
            check();_,_,p,g=points[p];a.append(labels[g])
        b=[]
        _,_,_,parent,label=nodes[k]
        while parent is not None:
            check();b.append(labels[label])
            _,_,_,parent,label=nodes[parent]
        word=tuple(reversed(a))+tuple(b)
        if len(word)!=d:raise RuntimeError("RECTANGLE_WITNESS_LENGTH")
        return d,i,targets[i],word
    def finish():
        info.update(rectangle_nodes=len(seen),rectangle_work=work.done,
                    rectangle_work_cap=limit,rectangle_cold_lease=work.cold,
                    rectangle_compression_observed=work.compressed,
                    rectangle_unique_local_inverse_tables=len(cache),
                    rectangle_forward_states=len(points),
                    rectangle_forward_transitions=forward_transitions,
                    rectangle_forward_layers=forward_layers,
                    rectangle_reverse_layers=reverse_layers)
        return witness(best),info
    for k in frontier:
        if root_in(nodes[k][0]):meet(0,k)
    def start_forward():
        nonlocal point_index
        if point_index is None:
            point_index=_Containment(sizes,storage,work)
            point_index.add((1,)*width,0)
            storage.retain(getsizeof(root)+getsizeof(points[0])+getsizeof(points)+getsizeof(point_seen))
    def choose_forward():
        if not bidirectional or not work.compressed or reverse_sample is None:
            return False
        # Compare an explicit next-forward-layer upper geometry with
        # the actually observed inverse/posting work per reverse
        # proposal on this same query. No transfer across graphs.
        fp=len(forward)*len(moves);rp=len(frontier)*len(moves)
        fd=max(1,(len(points)+fp+_DIGIT-1)//_DIGIT)
        rd=max(1,(len(nodes)+_DIGIT-1)//_DIGIT)
        # One physical map lookup, membership intersection, retained
        # posting update per factor; price the worst new point ID.
        # Local posting update also reads a singleton bitset of
        # physical domain width, which need not fit in one digit.
        local_digits=sum(max(1,(n+_DIGIT-1)//_DIGIT) for n in sizes)
        upper=fp*(local_digits+width*(fd+2*rd+1))
        if point_index is None:upper+=width*2
        saved_work,sampled=reverse_sample
        return upper*sampled < rp*saved_work
    while frontier and forward:
        check()
        if best is not None and forward_depth+reverse_depth>=best[0]:return finish()
        if choose_forward():
            start_forward()
            after=[]
            for position,p in enumerate(forward):
                code,depth,_,_=points[p]
                for g,move in enumerate(moves):
                    check();work.spend(width);forward_transitions+=1
                    y=tuple(m[v] for m,v in zip(move,code))
                    if y in point_seen:continue
                    j=len(points)
                    storage.retain(getsizeof(y)+storage.tuple_bytes(4)+4*storage.pointer)
                    points.append((y,depth+1,p,g));point_seen[y]=j
                    point_index.add(tuple(1<<v for v in y),j)
                    k=index.point(y)
                    if k is not None:meet(j,k)
                    after.append(j)
                progress.advance(len(moves),(len(forward)-position-1)*len(moves))
            forward=after;forward_depth+=1;forward_layers+=1
            storage.refresh()
            continue
        info["rectangle_peak_frontier"]=max(info["rectangle_peak_frontier"],len(frontier))
        after=[];before=work.done;proposals=0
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
                info["rectangle_transitions"]+=1;proposals+=1
                if len(masks)!=width:
                    info["rectangle_empty_preimages"]+=1;continue
                if volume>1:work.compressed=True
                info["rectangle_max_preimage_volume"]=max(info["rectangle_max_preimage_volume"],volume)
                child=tuple(masks)
                # Before any forward expansion, BFS origin order
                # makes the first root child an exact distance/tie
                # winner. Avoid unnecessary remaining reverse work.
                if forward_depth==0 and root_in(child):
                    node=len(nodes)
                    storage.fits(getsizeof(child)+sum(map(getsizeof,child))+storage.tuple_bytes(5)+storage.pointer)
                    nodes.append((child,depth+1,i,k,g));meet(0,node)
                    return finish()
                node=add(child,depth+1,i,k,g)
                if node is not None:
                    after.append(node)
                    p=point_index.region(child,len(points)) if point_index is not None else (0 if root_in(child) else None)
                    if p is not None:meet(p,node)
            progress.advance(len(moves),(len(frontier)-position-1)*len(moves))
        reverse_sample=(work.done-before,proposals) if proposals else reverse_sample
        # Every retained node is ordered by (depth, origin ID), and
        # containment replaces only by an earlier-priority witness.
        frontier=after;reverse_depth+=1;reverse_layers+=1
        storage.refresh()
    # A fully exhausted forward closure covers all reachable points;
    # an exhausted reverse closure covers all suffixes up to exact
    # dominance. Neither can hide a better path.
    return finish()
