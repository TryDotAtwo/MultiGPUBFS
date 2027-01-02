"""Exact distance histograms for two commuting reversible orbit alphabets.

The root intersection acts freely on each side. Product fibers are its
paired transports, with a finite group law computed from actual maps.
"""
from collections import Counter,defaultdict
from math import prod
from sys import getsizeof
from .commuting_layers import alias_independence,ClassCommutation
from .commuting_profiles import _commuting_components
from .commuting_split import _split
from .structural_storage import ProofProgress,ProofUnavailable


def _apply(move,state):
    return tuple(m[v] for m,v in zip(move,state))


class _Orbit:
    def __init__(self,moves,labels,width,storage):
        check=storage.check
        root=(0,)*width
        self.states=[root]
        self.index={root:0}
        self.distance=[0]
        self.parents=[None]
        self.labels=tuple(labels)
        self.moves=moves
        storage.retain(getsizeof(root)+getsizeof(self.states)+getsizeof(self.index)
                       +getsizeof(self.distance)+getsizeof(self.parents))
        progress=ProofProgress(check)
        prior=getsizeof(self.index)
        for i,x in enumerate(self.states):
            check()
            for g in labels:
                check()
                y=_apply(moves[g],x)
                if y not in self.index:
                    storage.retain(getsizeof(y)+storage.tuple_bytes(2)+getsizeof(self.distance[i]+1)+5*storage.pointer)
                    self.index[y]=len(self.states)
                    self.states.append(y);self.distance.append(self.distance[i]+1)
                    self.parents.append((i,g))
                    if prior!=getsizeof(self.index):
                        storage.refresh();prior=getsizeof(self.index)
            progress.advance(len(labels),(len(self.states)-i-1)*len(labels))
        self.applications=len(self.states)*len(labels)
        storage.refresh()

    def transport(self,root_image,storage):
        # An opposite alphabet word commutes with every edge. Its
        # action on the orbit is determined by the image of the root;
        # propagate once along actual shortest parent edges.
        check=storage.check
        values=[self.index[root_image]]
        storage.fits(2*storage.tuple_bytes(len(self.states))+len(self.states)*getsizeof(len(self.states)))
        for p,g in self.parents[1:]:
            check()
            y=_apply(self.moves[g],self.states[values[p]])
            j=self.index.get(y)
            if j is None:raise RuntimeError("CROSS_ORBIT_TRANSPORT_OUTSIDE")
            values.append(j)
        values=tuple(values)
        storage.retain(getsizeof(values)+sum(map(getsizeof,values)))
        return values

    def word(self,index):
        word=[]
        while index:
            index,g=self.parents[index];word.append(g)
        return tuple(reversed(word))


def _profiles(orbit,transports,storage):
    check=storage.check
    K=len(transports) if transports else 1
    storage.fits(len(orbit.states)+getsizeof(bytearray()))
    seen=bytearray(len(orbit.states))
    groups={}
    for i in range(len(orbit.states)):
        check()
        if seen[i]:continue
        ids=tuple(t[i] for t in transports) if transports else (i,)
        if len(set(ids))!=K or any(seen[j] for j in ids):
            raise RuntimeError("CROSS_ORBIT_TRANSPORT_NOT_FREE")
        for j in ids:seen[j]=1
        key=tuple(orbit.distance[j] for j in ids)
        if key not in groups:
            storage.retain(getsizeof(key)+getsizeof([])+3*storage.pointer)
            groups[key]=[]
        storage.retain(getsizeof(i)+storage.pointer);groups[key].append(i)
    if sum(map(len,groups.values()))*K!=len(orbit.states):
        raise RuntimeError("CROSS_ORBIT_PROFILE_COUNT")
    storage.refresh()
    return groups


class CrossOrbitLayers:
    central_labels=0
    label_applications=0
    separator_peak_factors=0
    separator_peak_domain=0
    separator_profile_entries=0

    def __init__(self,rows,moves,U,V,transports_v,groups_u,groups_v,plans,sizes,facts):
        self.rows=rows;self.moves=moves;self.U=U;self.V=V
        self.transports_v=transports_v
        self.groups_u=groups_u;self.groups_v=groups_v;self.plans=plans
        self.sizes=sizes;self.domain=sum(sizes)
        self.profile_distance_upper_bound=len(sizes)-1
        self.profile_count=len(groups_u)+len(groups_v)
        self.enumerated_states=len(U.states)+len(V.states)
        self.component_count=2;self.component_states=self.enumerated_states
        self.component_applications=U.applications+V.applications
        self.core_states=facts["intersection"]
        self.exponent_transitions=facts["minplus_comparisons"]
        self.cross_orbit=facts

    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if depth not in self.plans:return
        for uprofile,vprofile,h in self.plans[depth]:
            for u in self.groups_u[uprofile]:
                for v in self.groups_v[vprofile]:
                    j=self.transports_v[h][v] if self.transports_v else v
                    # Decode the unique represented physical state from
                    # the shorter actual orbit representative word.
                    if self.U.distance[u]<=self.V.distance[j]:
                        state=self.V.states[j];word=self.U.word(u)
                    else:
                        state=self.U.states[u];word=self.V.word(j)
                    for g in word:state=_apply(self.moves[g],state)
                    yield tuple(x for f,i in enumerate(state) for x in self.rows[f][i])


def _projection_lease(rows,moves,required,storage,exact_local_orbits):
    """Buy additional proof reads only from a certified direct-work floor.

    Distinct reachable projected tuples witness distinct full tuples.
    Partial closure is sufficient; no graph-size prediction is used.
    """
    check=storage.check;f=len(rows);g=len(moves);unit=f*g
    if exact_local_orbits and max(map(len,rows))*unit>=required:
        return required,0,max(map(len,rows))
    # A proper subset is strictly cheaper per expanded tuple than
    # full joined traversal. Choose the smallest largest-domain
    # prefix whose capacity could justify the remaining proof.
    order=sorted(range(f),key=lambda i:(-len(rows[i]),i))
    subset=[];capacity=1
    for i in order[:-1]:
        check();subset.append(i);capacity*=len(rows[i])
        if capacity*unit>=required:break
    if not subset or capacity*unit<required:
        return None,0,0
    projected=tuple(tuple(move[i] for i in subset) for move in moves)
    root=(0,)*len(subset)
    seen={root};todo=[root];reads=0
    storage.retain(getsizeof(root)+getsizeof(seen)+getsizeof(todo))
    progress=ProofProgress(check)
    for p,x in enumerate(todo):
        for move in projected:
            check();reads+=len(subset)
            y=_apply(move,x)
            if y not in seen:
                storage.retain(getsizeof(y)+3*storage.pointer)
                seen.add(y);todo.append(y)
            floor=len(seen)*unit
            if floor>=required+reads:
                return floor-reads,reads,len(seen)
        progress.advance(g,(len(todo)-p-1)*g)
    return None,reads,len(seen)

def compile_cross_orbit_layers(rows,moves,storage,*,exact_local_orbits=False,initial_certificate=None):
    """Select the exact quotient only after certified, useful work geometry."""
    try:return _compile(rows,moves,storage,exact_local_orbits,initial_certificate)
    except (ProofUnavailable,MemoryError):return None


def _compile(rows,moves,storage,exact_local_orbits,initial_certificate):
    check=storage.check;f=len(rows);g=len(moves)
    base=alias_independence(moves,storage) if initial_certificate is None else initial_certificate
    groups=_commuting_components(base,check)
    proof_reads=projection_reads=projection_states=0
    if len(groups)<2:
        proof=ClassCommutation(moves,storage,base,bounded_catalogue=True)
        # One pass geometry of the actual physical local catalogue
        # outputs. No assumed success probability or graph-family ID.
        allowance=max(proof.input_reads,sum(len(r)*len(r[0])*len({m[i] for m in moves})
                                            for i,r in enumerate(rows)))
        cert=proof.refine(max_reads=allowance,accept=lambda c:len(_commuting_components(c,check))>=2)
        groups=_commuting_components(cert,check);proof_reads=proof.reads
        if len(groups)<2 and proof.remaining_read_bound():
            need=proof.reads+proof.remaining_read_bound()
            lease,projection_reads,projection_states=_projection_lease(
                rows,moves,need,storage,exact_local_orbits)
            if lease is not None:
                storage.refresh()
                cert=proof.refine(max_reads=lease,accept=lambda c:len(_commuting_components(c,check))>=2)
                groups=_commuting_components(cert,check);proof_reads=proof.reads
    if len(groups)<2:return None
    # Recoverability under quotient signatures does not require
    # reversible maps when every component is certified. Check the
    # inverse condition only for partial cancellation or two-orbit
    # overlap, and retain that evidence across the two candidates.
    verified={};rev_cache=None
    def reversible():
        nonlocal rev_cache
        if rev_cache is not None:return rev_cache
        reads=0;flags=[]
        for move in moves:
            valid=True
            for local in move:
                check();key=id(local)
                if key not in verified:
                    storage.fits(len(local)+getsizeof(bytearray()))
                    seen=bytearray(len(local));bijective=True
                    for x in local:
                        check();reads+=1
                        if seen[x]:bijective=False;break
                        seen[x]=1
                    verified[key]=bijective
                if not verified[key]:valid=False;break
            flags.append(valid)
        rev_cache=(tuple(flags),reads)
        return rev_cache
    multi_work=0
    if len(groups)>2:
        from .multi_quotient_layers import compile_multi_quotient
        plan,multi_work=compile_multi_quotient(rows,moves,groups,storage,
                                               proof_reads+projection_reads,reversible)
        if plan is not None:return plan
        storage.refresh()
    rev,reversibility_reads=reversible()
    if not all(rev):
        if len(groups)==2:
            from .multi_quotient_layers import compile_multi_quotient
            plan,_=compile_multi_quotient(rows,moves,groups,storage,
                                         proof_reads+projection_reads+reversibility_reads,
                                         lambda:(rev,0))
            return plan
        return None
    A,B,_,_=_split(rows,moves,groups,(True,)*g,1,storage)
    U=_Orbit(moves,A,f,storage);V=_Orbit(moves,B,f,storage)
    storage.fits(storage.tuple_bytes(min(len(U.states),len(V.states))))
    K=tuple(x for x in U.states if x in V.index)
    if not K or K[0]!=U.states[0]:
        raise RuntimeError("CROSS_ORBIT_ROOT_INTERSECTION")
    n,m,k=len(U.states),len(V.states),len(K)
    if n*m%k:raise RuntimeError("CROSS_ORBIT_FIBER_SIZE")
    domain=n*m//k
    # Count the actual generic explicit closure's map-read geometry
    # for comparison. No blanket CPU/GPU speed claim.
    direct=domain*g*f
    subwork=(U.applications+V.applications)*f
    transport_work=(n+m-2)*k*f if k>1 else 0
    # Price actual invertibility entries and an upper scan of the
    # support geometry/order used by the split itself.
    split_reads=sum(len(t) for move in moves for t in move)+sum(
        sum(map(len,moves[group[0]])) for group in groups if len(group)==1)
    cost=proof_reads+projection_reads+multi_work+reversibility_reads+split_reads+subwork+transport_work+n+m+(k*k if k>1 else 0)
    if cost>=direct:return None
    if k>1:
        tu=tuple(U.transport(x,storage) for x in K)
        tv=tuple(V.transport(x,storage) for x in K)
        # K law is the B-induced left action on the actual intersection.
        ordinal={U.index[x]:i for i,x in enumerate(K)}
        storage.fits(k*storage.tuple_bytes(k)+storage.tuple_bytes(k)+k*k*getsizeof(k))
        prod_table=tuple(tuple(ordinal[t[U.index[x]]] for x in K) for t in tu)
        storage.retain(sum(map(getsizeof,prod_table))+getsizeof(prod_table))
    else:
        tu=tv=()
        prod_table=((0,),)
    pu=_profiles(U,tu,storage);pv=_profiles(V,tv,storage)
    # The actual distinct profiles, not the Cartesian orbit pairs,
    # determine the remaining min-plus work.
    comparisons=len(pu)*len(pv)*k*k
    if cost+comparisons>=direct:return None
    hist=Counter();plans=defaultdict(list);archive_replay=0
    progress=ProofProgress(check)
    for i,(a,aa) in enumerate(pu.items()):
        check()
        for b,bb in pv.items():
            check()
            distances=[None]*k
            for p,da in enumerate(a):
                check()
                for q,db in enumerate(b):
                    # The A-induced action on V is the opposite K law.
                    # Reduce (b_p u, a_q v) to (u, a_(q*p) v).
                    h=prod_table[q][p];d=da+db
                    if distances[h] is None or d<distances[h]:distances[h]=d
            for h,d in enumerate(distances):
                if d is None:raise RuntimeError("CROSS_ORBIT_MINPLUS_MISSING")
                multiplicity=len(aa)*len(bb)
                hist[d]+=multiplicity
                # Actual decoder chooses between these two representative
                # word lengths. Output itself is compulsory, replay is not.
                archive_replay+=multiplicity*min(a[0],b[h])*f
                entry=(a,b,h)
                storage.retain(getsizeof(entry)+storage.pointer)
                plans[d].append(entry)
        progress.advance(len(pv)*k*k,(len(pu)-i-1)*len(pv)*k*k)
    if sum(hist.values())!=domain or hist[0]!=1:
        raise RuntimeError("CROSS_ORBIT_HISTOGRAM_COUNT")
    sizes=tuple(hist[d] for d in range(max(hist)+1))
    if not all(sizes):raise RuntimeError("CROSS_ORBIT_HISTOGRAM_GAP")
    facts=dict(orbit_A=n,orbit_B=m,intersection=k,domain=domain,
               profiles_A=len(pu),profiles_B=len(pv),
               subgroup_label_applications=U.applications+V.applications,
               commutation_proof_reads=proof_reads,projection_map_reads=projection_reads,
               reversible_map_reads=reversibility_reads,split_geometry_reads=split_reads,
               refused_multi_quotient_work=multi_work,
               projection_distinct_witnesses=projection_states,
               transport_map_reads=transport_work,minplus_comparisons=comparisons,
               explicit_map_read_geometry=direct,accounted_candidate_geometry=cost+comparisons,
               full_archive_replay_map_reads=archive_replay)
    return CrossOrbitLayers(rows,moves,U,V,tv,pu,pv,dict(plans),sizes,facts)
