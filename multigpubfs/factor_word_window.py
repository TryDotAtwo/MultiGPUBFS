"""Multiplicity-preserving bounded words on closed componentwise maps.

For arbitrary actions, a fixed length cut separates prefix and suffix.
For cross-commuting alphabets, each word has unique A/B subsequences
and a shuffle. Equal suffix rectangles may aggregate counts; contained
but unequal rectangles must NEVER be dominated in this contract.
"""
from dataclasses import dataclass
from math import comb,prod
from sys import getsizeof

from .commuting_nearest import CommutingSplitNearest,RectangularNearest
from .rectangle_nearest import rectangle_nearest,_Inverse,_Containment,_Work,_bits,_digits,_DIGIT
from .commuting_split import split_nearest
from .graph_definition import I64_MAX
from .structural_storage import ProofProgress


@dataclass
class _Layer:
    counts: dict
    links: dict
    keys: tuple | None=None
    index: object=None

    def key_list(self,storage):
        if self.keys is None:
            storage.fits(storage.tuple_bytes(len(self.counts)))
            self.keys=tuple(self.counts)
            storage.retain(getsizeof(self.keys))
        return self.keys


def _inc(dst,key,value,storage):
    prior=dst.get(key)
    if prior is None:
        storage.retain(getsizeof(key)+getsizeof(value)+3*storage.pointer)
        dst[key]=value
    else:
        new=prior+value
        storage.retain(max(0,getsizeof(new)-getsizeof(prior)))
        dst[key]=new


def _edge(links,dest,source,g,storage):
    if dest not in links:
        storage.retain(getsizeof([])+3*storage.pointer)
        links[dest]=[]
    edge=(source,g)
    storage.retain(getsizeof(edge)+storage.pointer)
    links[dest].append(edge)


class _WordTables:
    def __init__(self,rows,moves,aliases,eligible,A,B,mode,capture,storage,maximum):
        self.storage=storage;self.check=storage.check
        self.rows=rows;self.sizes=tuple(map(len,rows));self.width=len(rows)
        self.moves=moves;self.aliases=aliases
        self.A=A;self.B=B;self.mode=mode;self.capture=capture
        self.identity=len(moves)
        # Geometry of an ordinary bounded forward product DP. The
        # optional two-sided proof is capped in accounted operations,
        # not predicted seconds or a theorem of optimality.
        self.work=_Work((maximum+1)*prod(self.sizes)*len(aliases)*self.width)
        self.inverse_cache={}
        root=(0,)*self.width
        self.F=[_Layer({root:1},{})]
        reverse={}
        for i,_,codes in eligible:
            rect=tuple(1<<v for v in codes)
            if rect not in reverse:
                storage.retain(getsizeof(rect)+sum(map(getsizeof,rect))+getsizeof({})+3*storage.pointer)
                reverse[rect]={}
            _inc(reverse[rect],i,1,storage)
        self.R=[_Layer(reverse,{})]
        self.forward_edges=self.reverse_edges=0
        self.forward_rate=None;self.reverse_rate=None
        self.join_pairs=self.join_indexes=0

    def preimage(self,rect,g):
        if g==self.identity:return rect
        if self.mode=="split":
            inv=self.capture["inverse"][g]
            # A bijective map sends a singleton preimage to a singleton.
            self.work.spend(self.width)
            if any(mask&(mask-1) for mask in rect):
                raise RuntimeError("WORD_WINDOW_SPLIT_NONPOINT")
            return tuple(1<<m[mask.bit_length()-1] for m,mask in zip(inv,rect))
        inv=self.capture.get("inverse")
        if inv is None:
            # The exact distance may be zero without buying inverse
            # preparation. In that case construct only used fibres.
            tables=[]
            for m in self.moves[g]:
                self.check()
                if id(m) not in self.inverse_cache:
                    self.inverse_cache[id(m)]=_Inverse(m,self.storage,self.work)
                tables.append(self.inverse_cache[id(m)])
        else:tables=inv[g]
        out=[]
        for table,mask in zip(tables,rect):
            self.check();self.work.spend(1)
            child=table.preimage(mask,self.check,self.work)
            if not child:return None
            out.append(child)
        return tuple(out)

    def forward(self):
        c=self.F[-1].counts;out={};links={}
        before=self.work.done;edges=0
        progress=ProofProgress(self.check)
        for k,(x,count) in enumerate(c.items()):
            self.check()
            for g in self.A:
                self.check();self.work.spend(self.width);edges+=1
                y=x if g==self.identity else tuple(m[v] for m,v in zip(self.moves[g],x))
                _inc(out,y,count*len(self.aliases[g]),self.storage)
                _edge(links,y,x,g,self.storage)
            progress.advance(len(self.A),(len(c)-k-1)*len(self.A))
        self.F.append(_Layer(out,links))
        self.forward_edges+=edges
        if edges:self.forward_rate=(self.work.done-before,edges)
        self.storage.refresh()

    def reverse(self):
        c=self.R[-1].counts;out={};links={}
        before=self.work.done;edges=0
        progress=ProofProgress(self.check)
        for k,(rect,counts) in enumerate(c.items()):
            self.check()
            for g in self.B:
                self.check();edges+=1
                child=self.preimage(rect,g)
                if child is None:continue
                if child not in out:
                    self.storage.retain(getsizeof(child)+sum(map(getsizeof,child))+getsizeof({})+3*self.storage.pointer)
                    out[child]={}
                for i,count in counts.items():
                    self.check();self.work.spend(1)
                    _inc(out[child],i,count*len(self.aliases[g]),self.storage)
                # Different suffix words can overlap. Only exact
                # rectangle equality shares a node, and this DAG edge
                # retains all distinct original aliases.
                _edge(links,child,rect,g,self.storage)
            progress.advance(len(self.B),(len(c)-k-1)*len(self.B))
        self.R.append(_Layer(out,links))
        self.reverse_edges+=edges
        if edges:self.reverse_rate=(self.work.done-before,edges)
        self.storage.refresh()

    def cuts(self,maximum):
        if self.mode=="split":
            # A closed opposite orbit supplies an exact lower bound
            # on this side's length for any meeting. Do not construct
            # levels which cannot fit any requested total length.
            self.min_A=self.capture.get("minimum_A",0)
            self.min_B=self.capture.get("minimum_B",0)
            for _ in range(maximum-self.min_B):
                self.check();self.forward()
            for _ in range(maximum-self.min_A):
                self.check();self.reverse()
            return None
        # One exact cut per total length. Price the next actual table
        # rather than forcing a half-length split when reverse fibres
        # merge much faster (or much slower) than forward points.
        cuts=[(0,0)]
        for length in range(1,maximum+1):
            self.check()
            f,r=len(self.F[-1].counts)*len(self.A),len(self.R[-1].counts)*len(self.B)
            if not r:
                # A completely empty reverse layer proves every longer
                # suffix empty as well. Retain its cut without buying
                # additional impossible tables.
                cuts.extend([None]*(maximum+1-length));break
            fw,fn=self.forward_rate or (self.width,1)
            rw,rn=self.reverse_rate or (self.width,1)
            if f*fw*rn<=r*rw*fn:self.forward()
            else:self.reverse()
            cut=(len(self.F)-1,len(self.R)-1)
            self.storage.retain(getsizeof(cut)+self.storage.pointer)
            cuts.append(cut)
        return cuts

    def _posting(self,layer):
        if layer.index is None:
            index=_Containment(self.sizes,self.storage,self.work)
            for j,x in enumerate(layer.key_list(self.storage)):
                self.check();index.add(tuple(1<<v for v in x),j)
            layer.index=index;self.join_indexes+=1

    def join(self,k,s,shuffles):
        F,R=self.F[k],self.R[s]
        if not F.counts or not R.counts:return (),0
        keys=F.key_list(self.storage)
        n=len(keys);m=len(R.counts)
        digit=max(1,(n+_DIGIT-1)//_DIGIT)
        local_digits=sum(max(1,(d+_DIGIT-1)//_DIGIT) for d in self.sizes)
        # Upper accounted work for concrete scans vs building/reusing
        # postings and union/intersection on actual rectangle masks.
        scan=n*m*(local_digits+digit)
        index_cost=0 if F.index is not None else n*(local_digits+self.width*digit)
        for rect in R.counts:
            self.check()
            for mask,d in zip(rect,self.sizes):
                selected=min(mask.bit_count(),d-mask.bit_count())
                index_cost+=selected*(max(1,(d+_DIGIT-1)//_DIGIT)+digit)+2*digit
        use_index=index_cost<scan
        if use_index:self._posting(F)
        entries=[];total=0
        for rect,counts in R.counts.items():
            self.check()
            if use_index:mask=F.index.region_mask(rect,n)
            else:
                mask=0
                for j,x in enumerate(keys):
                    self.check();self.join_pairs+=1
                    self.work.spend(local_digits)
                    if all((r>>v)&1 for r,v in zip(rect,x)):
                        self.work.spend(digit);mask|=1<<j
            if not mask:continue
            prefix=0
            for j in _bits(mask):
                self.check();self.work.spend(1)
                prefix+=F.counts[keys[j]]
            count=prefix*sum(counts.values())*shuffles
            total+=count
            entry=(k,s,rect,mask)
            self.storage.retain(getsizeof(entry)+getsizeof(mask)+self.storage.pointer)
            entries.append(entry)
        return tuple(entries),total

    def words(self,table,key,depth,target,check,*,reverse):
        if not depth:
            if key in table[0].counts and (target is None or target in table[0].counts[key]):
                yield ()
            return
        def choices(state,length):
            for previous,g in table[length].links[state]:
                if target is not None and target not in table[length-1].counts[previous]:
                    continue
                for label in self.aliases[g]:
                    yield previous,label
        stack=[choices(key,depth)]
        path=[]
        while stack:
            check()
            item=next(stack[-1],None)
            if item is None:
                stack.pop()
                if path:path.pop()
                continue
            previous,label=item
            remaining=depth-len(stack)+1
            if remaining==1:
                word=tuple(path+[label])
                yield word if reverse else tuple(reversed(word))
            else:
                path.append(label)
                stack.append(choices(previous,remaining-1))


@dataclass
class FactorWordWindow:
    proof:object
    tables:object
    plans:dict
    exact_count:int|None
    facts:dict
    backend:str

    @property
    def count(self):return self.exact_count

    def evidence(self):return dict(self.facts)

    def candidates(self,length,check):
        if self.tables is None:return
        tables=self.tables
        for k,s,rect,mask in self.plans.get(length,()):
            check()
            F,R=tables.F[k],tables.R[s]
            for j in _bits(mask):
                check();point=F.keys[j]
                for i in R.counts[rect]:
                    for a in tables.words(tables.F,point,k,None,check,reverse=False):
                        for b in tables.words(tables.R,rect,s,i,check,reverse=True):
                            if tables.mode=="rectangle":yield a+b,i
                            else:
                                from .commuting_window import _shuffles
                                for word in _shuffles((a,b),check):yield word,i


def compile_factor_word_window(rows,moves,labels,aliases,identity_labels,
                               schedule,eligible,facts,extra,storage):
    check=storage.check
    mode=schedule[0]
    backend="analytic_commuting_split_window" if mode=="split" else "analytic_rectangular_word_window"
    capture={}
    proof_type=CommutingSplitNearest if mode=="split" else RectangularNearest
    if not eligible:
        return FactorWordWindow(proof_type(None,facts),None,{},0,{},backend)
    if mode=="split":
        best,details=split_nearest(rows,moves,labels,schedule[1],schedule[2],eligible,storage,capture=capture)
    else:
        root=(0,)*len(rows)
        hit=min(((i,t) for i,t,codes in eligible if codes==root),default=None)
        if hit is not None:
            best=(0,hit[0],hit[1],());details={"rectangle_root_target":True}
        else:
            best,details=rectangle_nearest(rows,moves,labels,eligible,storage,capture=capture)
    facts.update(details);proof=proof_type(best,facts)
    if best is None:return FactorWordWindow(proof,None,{},0,{},backend)
    minimum=best[0];maximum=minimum+extra
    if maximum>I64_MAX:
        return FactorWordWindow(proof,None,{},None,{"commuting_window_length_range":False},backend)
    if mode=="split":
        A,B=capture["A"],capture["B"]
        if identity_labels:A=tuple(A)+(len(moves),)
    else:
        A=B=tuple(range(len(moves)+bool(identity_labels)))
    if identity_labels:aliases=tuple(aliases)+(tuple(identity_labels),)
    # This implementation retains an explicit per-length cut/DP catalog.
    # Check the compulsory list references before walking a huge interval.
    storage.fits((maximum+1)*storage.pointer)
    tables=_WordTables(rows,moves,aliases,eligible,A,B,mode,capture,storage,maximum)
    cuts=tables.cuts(maximum)
    plans={};hist={}
    for length in range(minimum,maximum+1):
        check()
        if mode=="split":
            options=((k,length-k,comb(length,k))
                     for k in range(tables.min_A,length-tables.min_B+1))
        elif cuts[length] is None:continue
        else:options=((*cuts[length],1),)
        entries=[];count=0
        for k,s,factor in options:
            check()
            part,n=tables.join(k,s,factor)
            entries.extend(part);count+=n
        if count:
            storage.retain(storage.tuple_bytes(len(entries))+getsizeof(count)+3*storage.pointer)
            plans[length]=tuple(entries)
            hist[length]=count
        storage.refresh()
    if not hist or min(hist)!=minimum:
        raise RuntimeError("FACTOR_WORD_WINDOW_DISTANCE_PARITY")
    info=dict(commuting_window_components=2,
              commuting_window_identity_labels=len(identity_labels),
              commuting_window_lengths=[{"length":d,"count":n} for d,n in hist.items()],
              factor_window_forward_layers=len(tables.F)-1,
              factor_window_reverse_layers=len(tables.R)-1,
              factor_window_forward_entries=sum(len(layer.counts) for layer in tables.F),
              factor_window_reverse_rectangles=sum(len(layer.counts) for layer in tables.R),
              factor_window_forward_transitions=tables.forward_edges,
              factor_window_reverse_transitions=tables.reverse_edges,
              factor_window_join_pairs=tables.join_pairs,
              factor_window_posting_indexes=tables.join_indexes,
              factor_window_counted_work=tables.work.done,
              factor_window_mode="alphabet_shuffle" if mode=="split" else "fixed_time_cut")
    if mode=="split":
        info.update(factor_window_minimum_A=tables.min_A,
                    factor_window_minimum_B=tables.min_B,
                    factor_window_A_closed=capture.get("A_closed",False),
                    factor_window_B_closed=capture.get("B_closed",False))
    return FactorWordWindow(proof,tables,plans,sum(hist.values()),info,backend)
