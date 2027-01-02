"""Exact distance quotient by certified interchangeable local factors.

The underlying one-step graph, not its label multiplicities, is invariant
under independent swaps of factors with the same rooted distance operator
type. Each quotient edge lifts from every tuple in its source orbit.
"""
from math import comb, prod
from sys import getsizeof
from time import perf_counter,get_clock_info

from .structural_storage import ProofStorageExceeded


def _multinomial(counts):
    n=0;value=1
    for c in counts:
        value*=comb(n+c,c);n+=c
    return value


class MultiplicityLayers:
    def __init__(self,start,blocks,states,types,layers,sizes,applications,upper,rank_decoder=None):
        self.start=tuple(start)
        self.layers=layers;self.sizes=tuple(sizes);self.domain=sum(sizes)
        self.rank_decoder=rank_decoder
        self.enumerated_states=sum(map(len,layers))
        self.profile_count=0;self.profile_distance_upper_bound=len(sizes)-1
        self.factor_state_counts=tuple(map(len,states))
        self.label_applications=applications
        self.profile_factor_types=len(types.edges)
        self.profile_quotient=dict(selected=True,representatives=self.enumerated_states,
            ambient_representatives=upper,multiplicities=list(types.multiplicities),
            transitions=applications)
        groups=[[] for _ in types.edges]
        for i,f in enumerate(types.factor_types):
            mapping=types.indices[i]
            decoder=states[i] if mapping is None else tuple(
                states[i][j] for j in sorted(range(len(mapping)),key=mapping.__getitem__))
            groups[f].append((blocks[i],decoder))
        self.groups=tuple(map(tuple,groups))

    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if not 0<=depth<len(self.layers):return
        state=list(self.start)

        def assignments(count):
            seq=[i for i,n in enumerate(count) for _ in range(n)]
            while True:
                yield seq
                i=len(seq)-2
                while i>=0 and seq[i]>=seq[i+1]:i-=1
                if i<0:break
                j=len(seq)-1
                while seq[j]<=seq[i]:j-=1
                seq[i],seq[j]=seq[j],seq[i]
                seq[i+1:]=reversed(seq[i+1:])

        for q in self.layers[depth]:
            if self.rank_decoder is not None:q=self.rank_decoder(q)
            stack=[iter(assignments(q[0]))]
            while stack:
                f=len(stack)-1;a=next(stack[-1],None)
                if a is None:stack.pop();continue
                for code,(pos,decoder) in zip(a,self.groups[f],strict=True):
                    for i,v in zip(pos,decoder[code],strict=True):state[i]=v
                if f+1==len(self.groups):yield tuple(state)
                else:stack.append(iter(assignments(q[f+1])))


class TupleMultiplicitySearch:
    """Resumable exact traversal; a work/deadline stop publishes no layers."""
    def __init__(self,start,blocks,states,types,storage):
        self.start=start;self.blocks=blocks;self.states=states;self.types=types
        self.storage=storage
        root=tuple((m,)+(0,)*(len(e)-1) for m,e in
                   zip(types.multiplicities,types.edges,strict=True))
        self.upper=prod(comb(m+len(e)-1,len(e)-1) for m,e in
                        zip(types.multiplicities,types.edges,strict=True))
        storage.retain(getsizeof(root)+sum(getsizeof(row) for row in root)+
                       getsizeof({root})+getsizeof([root])+getsizeof([]))
        self.seen={root};self.layers=[[root]];self.sizes=[]
        self.depth=0;self.index=0;self.count=0;self.following=[]
        self.applications=0;self.processed=0
        self.edges=tuple(tuple(tuple(dict.fromkeys(row)) for row in edge)
                         for edge in types.edges)
        self.shared=tuple(dict.fromkeys(zip(*types.actions)))
        # Cache the orbit-size evaluation per local count vector. This is
        # reusable across all quotient states at no semantic loss.
        self.weights=[{} for _ in types.edges]
        self.done=False

    def _weight(self,x):
        count=1
        for row,cache in zip(x,self.weights,strict=True):
            w=cache.get(row)
            if w is None:
                w=_multinomial(row)
                self.storage.retain(getsizeof(w)+3*self.storage.pointer)
                cache[row]=w
            count*=w
        return count

    def _add(self,y):
        self.applications+=1
        if y in self.seen:return
        storage=self.storage
        # Untouched immutable count rows are shared, but the conservative
        # charge also covers all tuple references and retained count ints.
        storage.retain(getsizeof(y)+sum(getsizeof(row)+sum(map(getsizeof,row))
                        for row in y)+2*storage.pointer)
        before=getsizeof(self.seen)
        self.seen.add(y);self.following.append(y)
        if getsizeof(self.seen)!=before:storage.refresh()

    def step(self):
        """Complete one actual quotient vertex, retaining resumable state."""
        if self.done:return
        check=self.storage.check;check()
        x=self.layers[self.depth][self.index]
        self.count+=self._weight(x)
        for f,(count,edges) in enumerate(zip(x,self.edges,strict=True)):
            for s,c in enumerate(count):
                if not c:continue
                for t in edges[s]:
                    check()
                    if t==s:continue
                    row=list(count);row[s]-=1;row[t]+=1
                    self._add(x[:f]+(tuple(row),)+x[f+1:])
        for label in self.shared:
            check();y=[]
            for count,m in zip(x,label,strict=True):
                row=[0]*len(count)
                for c,t in zip(count,m,strict=True):row[t]+=c
                y.append(tuple(row))
            self._add(tuple(y))
        self.index+=1;self.processed+=1
        if self.index==len(self.layers[self.depth]):
            self.sizes.append(self.count)
            if not self.following:
                self.done=True
                # Only quotient layers are needed by the final iterator.
                self.seen.clear();self.weights.clear()
            else:
                self.layers.append(self.following);self.following=[]
                self.depth+=1;self.index=self.count=0

    def result(self):
        if not self.done:return None
        return MultiplicityLayers(self.start,self.blocks,self.states,self.types,
                                  self.layers,self.sizes,self.applications,self.upper)


class _LocalOccupancy:
    """Lazy exact local count IDs and cached rank-stride transitions."""
    def __init__(self,multiplicity,edges,shared,stride,storage):
        self.storage=storage;self.stride=stride
        self.edges=tuple(tuple(dict.fromkeys(row)) for row in edges)
        self.shared=shared
        self.radix=comb(multiplicity+len(edges)-1,len(edges)-1)
        self.rows=[];self.index={};self.weights=[];self.programs=[]
        self.intern((multiplicity,)+(0,)*(len(edges)-1))

    def intern(self,row):
        known=self.index.get(row)
        if known is not None:return known
        storage=self.storage;storage.check()
        code=len(self.rows)
        if code>=self.radix:raise RuntimeError("MULTIPLICITY_LOCAL_RADIX_EXCEEDED")
        weight=_multinomial(row)
        storage.retain(getsizeof(row)+sum(map(getsizeof,row))+getsizeof(code)+
                       getsizeof(weight)+6*storage.pointer)
        self.index[row]=code;self.rows.append(row)
        self.weights.append(weight);self.programs.append(None)
        return code

    def program(self,code):
        prior=self.programs[code]
        if prior is not None:return prior
        check=self.storage.check;row=self.rows[code];private=[];shared=[]
        for s,c in enumerate(row):
            if not c:continue
            for t in self.edges[s]:
                check()
                if s==t:continue
                child=list(row);child[s]-=1;child[t]+=1
                private.append((self.intern(tuple(child))-code)*self.stride)
        for move in self.shared:
            check();child=[0]*len(row)
            for c,t in zip(row,move,strict=True):child[t]+=c
            shared.append(self.intern(tuple(child))*self.stride)
        result=(tuple(private),tuple(shared))
        self.storage.retain(getsizeof(result)+sum(getsizeof(v)+sum(map(getsizeof,v)) for v in result))
        self.programs[code]=result
        return result


class MultiplicitySearch:
    """Exact mixed-radix traversal with a lazy local program bank.

    A digit range is the exact occupancy alphabet size, not a guessed
    number of reached local states. New local IDs are injectively allocated
    in that range. No full local or global Cartesian bank is required.
    """
    def __init__(self,start,blocks,states,types,storage):
        self.start=start;self.blocks=blocks;self.states=states;self.types=types
        self.storage=storage
        shared=tuple(dict.fromkeys(zip(*types.actions)))
        self.banks=[];self.shared_count=len(shared)
        stride=1
        for f,(m,e) in enumerate(zip(types.multiplicities,types.edges,strict=True)):
            storage.check()
            bank=_LocalOccupancy(m,e,tuple(label[f] for label in shared),stride,storage)
            self.banks.append(bank);stride*=bank.radix
        self.upper=stride
        storage.retain(getsizeof({0})+getsizeof([0])+getsizeof([]))
        self.seen={0};self.layers=[[0]];self.sizes=[]
        self.depth=self.index=self.count=0
        self.following=[];self.applications=self.processed=0;self.done=False

    def _add(self,y):
        self.applications+=1
        if y in self.seen:return
        storage=self.storage
        storage.retain(getsizeof(y)+2*storage.pointer)
        before=getsizeof(self.seen);self.seen.add(y);self.following.append(y)
        if getsizeof(self.seen)!=before:storage.refresh()

    def step(self):
        if self.done:return
        storage=self.storage;check=storage.check;check()
        x=self.layers[self.depth][self.index]
        shared=[0]*self.shared_count;weight=1
        for bank in self.banks:
            code=(x//bank.stride)%bank.radix
            weight*=bank.weights[code]
            private,outputs=bank.program(code)
            for delta in private:
                check();self._add(x+delta)
            for i,y in enumerate(outputs):shared[i]+=y
        self.count+=weight
        for y in shared:
            check();self._add(y)
        self.index+=1;self.processed+=1
        if self.index==len(self.layers[self.depth]):
            self.sizes.append(self.count)
            if not self.following:
                self.done=True;self.seen.clear()
            else:
                self.layers.append(self.following);self.following=[]
                self.depth+=1;self.index=self.count=0

    def result(self):
        if not self.done:return None
        # Keep only the immutable local ID decoder, not program/index
        # tables, in the completed exact iterator.
        banks=tuple((b.stride,b.radix,tuple(b.rows)) for b in self.banks)
        def decode(rank):return tuple(rows[(rank//stride)%radix] for stride,radix,rows in banks)
        plan=MultiplicityLayers(self.start,self.blocks,self.states,self.types,
            self.layers,self.sizes,self.applications,self.upper,rank_decoder=decode)
        plan.profile_quotient.update(representation="lazy_mixed_radix",
            local_occupancies=[len(rows) for _,_,rows in banks],
            local_programs=sum(sum(v is not None for v in b.programs) for b in self.banks),
            rank_bits=(self.upper-1).bit_length())
        return plan


class MultiplicityRace:
    """Dovetail two exact algorithms without inventing success priors.

    Debit every quotient burst (including initialization) against actual
    elapsed time in the other arm. One vertex is the indivisible quantum.
    At service boundaries the total paid quotient time cannot exceed
    profile time by more than the last vertex and initialization. This
    is a robust two-arm bound, not a forecast of speedup. Both use the
    same live memory admission and outer deadline. A storage refusal
    drops only the alternative.
    """
    def __init__(self,start,blocks,states,types,storage):
        self.args=(start,blocks,states,types,storage)
        self.search=None
        self.enabled=(types.shared and all(row[0]==0 and
            all(v!=0 for v in row[1:]) for row in types.root))
        self.clock=perf_counter
        self.started=self.clock()
        self.spent=0.0;self.next_due=self.started
        self.quantum=0.0;self.pulses=0
        self.certificate=None;self.quotient_rate_max=None
        self.profile_fastest=None;self.commit_receipt=None
        self.q_seconds=self.q_vertices=0
        self.profile_seconds=self.profile_pairs=0
        self.stage_priority_used=False;self.priority_attempts=[]
        self.resolution=get_clock_info("perf_counter").resolution

    def certify(self,profiles,local_advances,force=False):
        if not self.enabled and not force:return
        from .profile_quotient_support import quotient_support_count
        # The optional proof is bounded by actual acquired profile-bank
        # reads or the paid quotient transitions, whichever is larger.
        storage=self.args[-1];types=self.args[3]
        local_width=sum(map(len,types.edges))
        reads=(len(profiles)+local_advances//len(types.edges))*local_width
        lease=max(reads,self.search.applications if self.search else 0)
        self.certificate=quotient_support_count(tuple(profiles),types,storage,lease)
        if self.certificate and self.search:
            if (len(self.search.seen)>self.certificate["representatives"]
                    or self.search.applications>self.certificate["transitions"]):
                raise RuntimeError("MULTIPLICITY_SUPPORT_CONTRADICTION")

    def _finish(self,began,processed_before):
        self.args[-1].check()
        result=self.search.result()
        end=self.clock();self.spent+=end-began
        result.profile_quotient.update(race_seconds=self.spent,
            race_pulses=self.pulses+1,profile_seconds_before_selection=end-self.started-self.spent)
        if self.certificate:
            if (result.enumerated_states!=self.certificate["representatives"]
                    or result.label_applications!=self.certificate["transitions"]
                    or result.domain!=self.certificate["physical_reachable"]):
                raise RuntimeError("MULTIPLICITY_SUPPORT_COUNT_MISMATCH")
            result.profile_quotient["support_certificate"]=self.certificate
        if self.commit_receipt:result.profile_quotient["decision"]=self.commit_receipt
        if self.priority_attempts:result.profile_quotient["priority_attempts"]=self.priority_attempts
        return result

    def begin_profile_stage(self):
        # Only comparable pair batches in the current contraction are
        # exchanged; do not transfer timings from a different stage.
        self.profile_fastest=None
        self.profile_seconds=self.profile_pairs=0
        self.stage_priority_used=False

    def _priority_budget(self,remaining_pairs):
        if (self.stage_priority_used or not self.certificate or not self.search
                or self.quotient_rate_max is None or self.profile_fastest is None
                or not self.q_vertices or not self.profile_pairs):
            return None
        remaining=self.certificate["representatives"]-self.search.processed
        if remaining<0:raise RuntimeError("MULTIPLICITY_SUPPORT_COUNT_MISMATCH")
        q_high=remaining*self.quotient_rate_max
        p_low=remaining_pairs*self.profile_fastest
        # Empirical linear-loss expectation under an observational
        # bootstrap of completed vertex/pair work. This presumes comparable
        # remaining units, not a fabricated success probability.
        q_mean=remaining*self.q_seconds/self.q_vertices
        p_mean=remaining_pairs*self.profile_seconds/self.profile_pairs
        if q_high<p_low:
            method,budget="OBSERVED_RANGE_DOMINANCE",p_low
        elif q_mean<p_mean:
            method,budget="OBSERVED_MEAN_PRIORITY",p_mean
        else:return None
        check=self.args[-1].check
        limit=getattr(check,"remaining_seconds",None)
        if limit is not None:
            remaining_seconds=limit()
            if q_mean>=remaining_seconds:return None
            budget=min(budget,remaining_seconds)
        if budget<=0:return None
        self.stage_priority_used=True
        self.commit_receipt=dict(method=method,quotient_remaining=remaining,
            profile_remaining_pairs=remaining_pairs,quotient_high_seconds=q_high,
            profile_low_seconds=p_low,quotient_mean_seconds=q_mean,
            profile_mean_seconds=p_mean,priority_budget_seconds=budget)
        return budget

    def service(self,profile_pairs=0,remaining_pairs=0,profile_elapsed=0.0):
        if not self.enabled:return None
        now=self.clock()
        if profile_pairs and profile_elapsed>self.resolution:
            rate=(profile_elapsed-self.resolution)/profile_pairs
            self.profile_fastest=rate if self.profile_fastest is None else min(self.profile_fastest,rate)
            self.profile_seconds+=profile_elapsed
            self.profile_pairs+=profile_pairs
        priority=self._priority_budget(remaining_pairs)
        if now<self.next_due and priority is None:return None
        # Elapsed time includes both routes. The unpaid credit is
        # actual profile time minus previous quotient time.
        credit=now-self.started-2*self.spent
        if credit<self.quantum and priority is None:
            self.next_due=now+(self.quantum-credit)
            return None
        burst=max(credit,priority) if priority is not None else credit
        began=now
        try:
            if self.search is None:
                self.search=MultiplicitySearch(*self.args)
            processed_before=self.search.processed
            rate_began=self.clock()
            while True:
                t=self.clock();self.search.step()
                self.quantum=self.clock()-t
                if self.search.done:
                    return self._finish(began,processed_before)
                if self.clock()-began>=burst:break
            self.pulses+=1
            end=self.clock();elapsed=end-began
            completed=self.search.processed-processed_before
            measured=end-rate_began
            if completed and measured>self.resolution:
                rate=measured/completed
                self.quotient_rate_max=rate if self.quotient_rate_max is None else max(self.quotient_rate_max,rate)
                self.q_seconds+=measured;self.q_vertices+=completed
            if priority is not None:
                self.priority_attempts.append(dict(self.commit_receipt,actual_seconds=elapsed,outcome="INCOMPLETE"))
                self.commit_receipt=None
            self.spent+=elapsed
            self.next_due=self.started+2*self.spent+self.quantum
        except (ProofStorageExceeded,MemoryError):
            self.search=None;self.enabled=False
            self.args[-1].refresh()
            self.spent+=self.clock()-began
        return None

    def release(self):
        observed=dict(selected=False,race_seconds=self.spent,race_pulses=self.pulses,
            searched_representatives=len(self.search.seen) if self.search else 0)
        if self.certificate:observed["support_certificate"]=self.certificate
        if self.priority_attempts:observed["priority_attempts"]=self.priority_attempts
        began=self.clock()
        self.search=None;self.enabled=False
        self.args[-1].refresh()
        self.spent+=self.clock()-began
        observed["race_seconds"]=self.spent
        return observed
