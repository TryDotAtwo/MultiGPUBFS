"""Exact min-plus distance profiles for partially synchronized matrix factors.

Row dependency partitions and frozen root rows are certified directly in
the physical signed-word semantics. Local maps can be noninvertible and
each label may use its own modulus. No global Cartesian orbit is built.
"""
from collections import deque
from math import lcm, prod
from sys import getsizeof

from .coupled_layers import _close, _profile_product
from .commuting_layers import alias_independence, exact_joined_layers
from .commuting_profiles import compile_commuting_profiles
from .graph_definition import wrap_i64
from .structural_storage import ProofStorage, ProofProgress, optional_proof


class _MeasuredCoupledStorage(ProofStorage):
    """Receipt for compatible replay; never bypass future live checks."""
    def __init__(self,check):
        self.start_available=None;self.minimum_available=None
        self.total_charge=0
        super().__init__(check)

    def refresh(self):
        super().refresh()
        if self.remaining is not None:
            if self.start_available is None:self.start_available=self.remaining
            self.minimum_available=self.remaining if self.minimum_available is None else min(
                self.minimum_available,self.remaining)

    def retain(self,size):
        super().retain(size)
        self.total_charge+=max(0,size)
        if self.remaining is not None:
            self.minimum_available=self.remaining if self.minimum_available is None else min(
                self.minimum_available,self.remaining)

    def receipt(self):
        measured=None if self.start_available is None or self.minimum_available is None else max(
            0,self.start_available-self.minimum_available)
        # All charged allocations are counted even if scratch was released.
        # This is a conservative replay admission estimate, not a physical
        # peak guarantee; actual allocations still check the live host.
        required=None if measured is None else max(measured,self.total_charge)
        return dict(start_available_bytes=self.start_available,
                    minimum_available_bytes=self.minimum_available,
                    cumulative_charge_bytes=self.total_charge,
                    required_replay_bytes=required)


def _support_groups(n, supports, check):
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for support in supports:
        check()
        if support:
            for i in support[1:]:
                parent[root(i)] = root(support[0])
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return tuple(tuple(group) for group in groups.values())


def _partition(graph, storage, *, allow_dense_shared=False):
    a = graph._data["action"]
    n, cols, seed = a["rows"], a["cols"], tuple(graph.start)
    check = storage.check
    matrices = []
    root_changed = []
    root_images = []
    fixed = set(range(n))
    for gen in a["generators"]:
        check()
        mx, mod = gen["matrix"], gen["modulo"]
        rows = []
        for i in range(n):
            check()
            terms = tuple((j,w) for j,w in enumerate(mx[i*n:(i+1)*n]) if w)
            storage.retain(getsizeof(terms) + sum(getsizeof(term)+getsizeof(term[0])
                                                  for term in terms))
            rows.append(terms)
        storage.retain(storage.tuple_bytes(n))
        rows = tuple(rows)
        matrices.append((rows, mod))
        changed = set()
        image = []
        for i in range(n):
            check()
            value = tuple(_residue(sum(w*seed[j*cols+c] for j,w in rows[i]), mod)
                          for c in range(cols))
            if value != seed[i*cols:(i+1)*cols]:
                changed.add(i)
                image.append((i,value))
        fixed.difference_update(changed)
        root_changed.append(changed)
        image=tuple(image)
        storage.retain(getsizeof(image)+sum(getsizeof(pair)+getsizeof(pair[1])+sum(map(getsizeof,pair[1])) for pair in image))
        root_images.append(image)
    # A fixed row must read only fixed rows. Conservative support is safe
    # even when a nonzero coefficient happens to vanish modulo a label.
    readers = [set() for _ in range(n)]
    for rows, _ in matrices:
        for i in fixed:
            check()
            for j, _ in rows[i]:
                readers[j].add(i)
    queue = deque(i for i in range(n) if i not in fixed)
    while queue:
        check()
        for i in readers[queue.popleft()]:
            if i in fixed:
                fixed.remove(i)
                queue.append(i)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for rows, _ in matrices:
        for i, terms in enumerate(rows):
            check()
            if i not in fixed:
                for j, _ in terms:
                    if j not in fixed:
                        parent[root(j)] = root(i)
    grouped = {}
    for i in range(n):
        if i not in fixed:
            grouped.setdefault(root(i), []).append(i)
    blocks = tuple(tuple(b) for b in grouped.values())
    if len(blocks) < 2:
        return None
    # Uniform canonical residue domains already have a cheap independent
    # block route. Word-only identity rows also really preserve any word.
    # A mixed final modulus is never ignored merely for a diagonal row.
    modulus = matrices[0][1]
    identity_domain = (all(q == modulus for _, q in matrices)
                       and (not modulus or all(0 <= x < modulus for x in seed)))
    possible_private = False
    active, witnesses = [], []
    for (rows, _), changed in zip(matrices, root_changed):
        check()
        written = sum(any(rows[i] != ((i,1),) for i in block) for block in blocks)
        witnessed = tuple(j for j,block in enumerate(blocks) if any(i in changed for i in block))
        active.append(written)
        witnesses.append(witnessed)
        # Two actual root changes already witness a shared label. A true
        # identity is useless. Everything else is unresolved until local
        # maps are closed; no estimated probability of a private move.
        if len(witnessed) < 2 and (not identity_domain or written != 0):
            possible_private = True
    # Count distinct effective actions using distinct root images.
    # Duplicate labels are coalesced for the distance-only contract;
    # repeated identical images cannot certify two distinct active maps.
    if not possible_private and len(_support_groups(len(blocks),witnesses,check)) == 1:
        distinct = set()
        root_degree=[0]*len(blocks)
        for image,witnessed in zip(root_images,witnesses):
            check()
            if image not in distinct:
                storage.retain(getsizeof(image)+storage.pointer)
                distinct.add(image)
                for i in witnessed:
                    root_degree[i] += 1
        if (not allow_dense_shared and all(d >= 2 for d in root_degree)
                and all(not w or len(w)==len(blocks) for w in witnesses)):
            # Every effective nonidentity label is witnessed on every
            # factor (root-static unresolved maps were excluded above).
            # No proper commutation component can own a factor.
            return None
    if modulus and identity_domain and max(active) <= 1:
        return None
    storage.refresh()
    return seed, cols, fixed, blocks, matrices


def _residue(value, mod):
    value = wrap_i64(value)
    return value % mod if mod else value


def _local_programs(seed, cols, fixed, block, matrices, storage):
    """Canonical physical programs in block-relative coordinates."""
    check = storage.check
    positions = tuple(i*cols+c for i in block for c in range(cols))
    local = {i:j for j,i in enumerate(block)}
    programs = []
    for rows, mod in matrices:
        check()
        ops = []
        for i in block:
            terms = rows[i]
            variable = tuple((local[j], w) for j,w in terms if j not in fixed)
            constants = tuple(sum(w*seed[j*cols+c] for j,w in terms if j in fixed)
                              for c in range(cols))
            ops.append((variable, constants))
        programs.append((tuple(ops), mod))

    return positions,tuple(programs)


def _local_maps(seed, cols, fixed, block, matrices, storage, *, prepared=None):
    """Enumerate only the exact local projected orbit, with original labels."""
    check=storage.check
    positions,programs=(_local_programs(seed,cols,fixed,block,matrices,storage)
                        if prepared is None else prepared)
    # Equal physical programs share local successor evaluation only.
    # Keep the full label-to-program map; no loss of label semantics.
    unique = tuple(dict.fromkeys(programs))
    ids = {p:i for i,p in enumerate(unique)}
    labels = tuple(ids[p] for p in programs)
    def apply(state, program):
        ops, mod = program
        return tuple(_residue(const[c]+sum(w*state[j*cols+c] for j,w in terms),mod)
                     for terms,const in ops for c in range(cols))
    root = tuple(seed[i] for i in positions)
    states = [root]
    seen = {root:0}
    maps = [[] for _ in unique]
    storage.retain(getsizeof(root)+sum(map(getsizeof,root))+storage.pointer)
    progress = ProofProgress(check)
    previous_footprint = getsizeof(seen) + getsizeof(states) + len(maps)*getsizeof(maps[0])
    for i, state in enumerate(states):
        check()
        for g, program in enumerate(unique):
            check()
            child = apply(state, program)
            j = seen.get(child)
            if j is None:
                storage.retain(getsizeof(child)+sum(map(getsizeof,child))+2*storage.pointer+getsizeof(i))
                j = seen[child] = len(states)
                states.append(child)
            storage.retain(storage.pointer)
            maps[g].append(j)
        progress.advance(len(unique),(len(states)-i-1)*len(unique))
        # Recheck actual remaining headroom at a concrete container growth.
        # This covers the index slack as well as retained rows and map IDs.
        footprint = getsizeof(seen) + getsizeof(states) + len(maps)*getsizeof(maps[0])
        if footprint != previous_footprint:
            storage.refresh()
            previous_footprint = footprint
    storage.refresh()
    storage.fits(len(unique)*storage.tuple_bytes(len(states)))
    maps = tuple(tuple(m) for m in maps)
    return positions, states, tuple(maps[g] for g in labels)


@optional_proof
def compile_coupled_matrix_layers(graph, check=None, *, evidence=None,preferred_routes=None):
    if graph.action_kind != "matrix":
        return None
    storage = _MeasuredCoupledStorage(check)
    check = storage.check
    partition = _partition(graph, storage, allow_dense_shared=True)
    if partition is None:
        return None
    seed, cols, fixed, blocks, matrices = partition
    # If all independent blocks have the same root and physical labeled
    # programs after renaming coordinates, their states remain identical
    # under every word. There is only one effective factor, not a product.
    # Defer to the ordinary exact coordinate/one-factor portfolio before
    # paying for repeated local closure. This is not a rejection of dense
    # shared labels: nonidentical factors may have a useful cross orbit.
    first=None
    distinct=False
    prepared={}
    for block in blocks:
        check()
        pos,programs=_local_programs(seed,cols,fixed,block,matrices,storage)
        signature=(tuple(seed[i] for i in pos),programs)
        if first is None:
            first=signature
            prepared[block]=(pos,programs)
        elif signature!=first:
            prepared[block]=(pos,programs)
            distinct=True
            break
    if not distinct:return None
    positions, states, maps = [], [], []
    for block in blocks:
        check()
        pos, rows, transitions = _local_maps(seed,cols,fixed,block,matrices,storage,prepared=prepared.pop(block,None))
        if len(rows) > 1:
            positions.append(pos)
            states.append(rows)
            maps.append(transitions)
    return compile_projected_factor_maps(seed,positions,states,maps,storage,
                                         evidence=evidence,preferred_routes=preferred_routes)


def compile_projected_factor_maps(seed,positions,states,maps,storage,*,evidence=None,preferred_routes=None):
    """Exact synchronized product from independently certified local maps."""
    if len(states) < 2:
        return None
    check=storage.check
    identities = tuple(tuple(range(len(rows))) for rows in states)
    by_label = []
    for label in range(len(maps[0])):
        check()
        active = tuple(i for i,m in enumerate(maps) if m[label] != identities[i])
        by_label.append(active)

    # A label is one unit step. Join every factor that it actually changes
    # on its closed local orbit, not only the written row dependencies.
    # Different support components can concatenate their shortest words.
    groups = _support_groups(len(states),by_label,check)
    owner = {factor:g for g,group in enumerate(groups) for factor in group}
    group_labels = [[] for _ in groups]
    for label, active in enumerate(by_label):
        if active:
            group_labels[owner[active[0]]].append(label)
    components = []
    for g,(factors, labels) in enumerate(zip(groups,group_labels,strict=True)):
        check()
        # Only when all previous independent components are complete
        # may a count from the last group certify the whole graph, even
        # if its layer proof subsequently exhausts the deadline.
        callback=None
        if evidence is not None and g+1==len(groups):
            prior_count=prod(plan.domain for _,plan in components)
            prior_diameter=sum(plan.profile_distance_upper_bound for _,plan in components)
            def callback(count,diameter):
                from .execution_selection import _merge_graph_bounds
                evidence.update(_merge_graph_bounds(evidence,dict(
                    certified_reachable_states=prior_count*count,
                    certified_diameter_bound=prior_diameter+diameter)))
        component = _compile_group(factors, labels, positions, states, maps,
                                   identities, by_label, storage, allow_joined=len(groups)>1,
                                   count_evidence=callback,
                                   preferred=preferred_routes[g] if preferred_routes is not None and
                                   len(preferred_routes)==len(groups) else None)
        if component is None:
            return None
        components.append(component)
    plan=_IndependentCoupledLayers(seed,components,tuple(map(len,states)),storage)
    plan.profile_storage_receipt=storage.receipt()
    return plan


def _compile_group(factors,labels,positions,states,maps,identities,by_label,storage, *, allow_joined,count_evidence=None,preferred=None):
    check = storage.check
    local = {factor:i for i,factor in enumerate(factors)}
    rows = [states[f] for f in factors]
    group_positions = tuple(p for f in factors for p in positions[f])
    blocks, offset = [], 0
    for f in factors:
        width = len(positions[f])
        blocks.append(tuple(range(offset,offset+width)))
        offset += width
    seed = tuple(v for row in rows for v in row[0])
    private = [set() for _ in factors]
    shared = set()
    for label in labels:
        check()
        active = by_label[label]
        if len(active)==1:
            f = active[0]
            private[local[f]].add(maps[f][label])
        else:
            shared.add(tuple(maps[f][label] for f in factors))
    if not any(private) or len(factors)==1:
        # A pure synchronized group can be traversed directly, but only
        # inside this independent component. It does not multiply the
        # other components' profile search.
        moves = tuple(dict.fromkeys(tuple(maps[f][label] for f in factors)
                                    for label in labels))
        if len(moves)==1:
            plan=_SynchronizedSingleMapLayers(rows,moves[0],storage,count_evidence=count_evidence)
            return group_positions,plan
        independence = alias_independence(moves,storage)
        plan = compile_commuting_profiles(rows,moves,check,independence,exact_local_orbits=True)
        if plan is None:
            if not allow_joined:
                # A single joined closure offers no structural
                # compression. Let the ordinary exact portfolio decide.
                return None
            storage.refresh()
            plan = _JoinedLocalLayers(rows,moves,storage,independence)
    else:
        shared = tuple(sorted(shared))
        from .finite_map_normal_layers import compile_finite_map_normal_layers
        plan=None if preferred is not None else compile_finite_map_normal_layers(tuple(rows),tuple(private),shared,check)
        if plan is not None:
            if count_evidence is not None:count_evidence(plan.domain,plan.profile_distance_upper_bound)
            return group_positions,plan
        edges, actions, root = [], [], []
        for i, state_rows in enumerate(rows):
            check()
            own = tuple(sorted(private[i]))
            edges.append(tuple(tuple(m[j] for m in own) for j in range(len(state_rows))))
            actions.append(tuple(p[i] for p in shared))
            root.append(_close([0]+[float("inf")]*(len(state_rows)-1),edges[-1],check))
        plan = _profile_product(seed, blocks, rows, edges, actions, tuple(root), storage,len(shared),
                                count_evidence=count_evidence,preferred=preferred)
        if not hasattr(plan,"enumerated_states"):plan.enumerated_states = 0
    return group_positions, plan


class _SynchronizedSingleMapLayers:
    """Exact tail/cycle product, with no joint state enumeration."""
    profile_count=0
    enumerated_states=0
    label_applications=0

    def __init__(self,rows,move,storage,*,count_evidence=None):
        self.rows=rows
        check=storage.check
        sequences=[]
        tails=[]
        periods=[]
        for row,m in zip(rows,move,strict=True):
            n=len(row)
            # The normal local BFS numbering already is chronological for
            # one effective map. Verify that fact directly; arbitrary
            # finite factor maps can still use a complete local walk.
            chronological=True
            for i in range(n-1):
                check()
                if m[i]!=i+1:
                    chronological=False
                    break
            if chronological and 0<=m[-1]<n:
                tails.append(m[-1])
                periods.append(n-m[-1])
                sequences.append(range(n))
                continue
            storage.fits(storage.tuple_bytes(n)+n*(2*storage.pointer+getsizeof(n)))
            seen={}
            sequence=[]
            x=0
            footprint=getsizeof(seen)+getsizeof(sequence)
            while x not in seen:
                check()
                seen[x]=len(sequence)
                storage.retain(storage.pointer+getsizeof(x))
                sequence.append(x)
                x=m[x]
                new_footprint=getsizeof(seen)+getsizeof(sequence)
                if new_footprint!=footprint:
                    storage.refresh()
                    footprint=new_footprint
            if len(sequence)!=n:
                raise RuntimeError("SYNCHRONIZED_LOCAL_ORBIT_CLOSURE")
            tails.append(seen[x])
            periods.append(n-seen[x])
            storage.retain(storage.tuple_bytes(n))
            sequences.append(tuple(sequence))
            del seen,sequence
            storage.refresh()
        self.sequences=tuple(sequences)
        self.tails=tuple(tails)
        self.periods=tuple(periods)
        self.mu=max(tails)
        self.period=lcm(*periods)
        self.domain=self.mu+self.period
        self.profile_distance_upper_bound=self.domain-1
        if count_evidence is not None:count_evidence(self.domain,self.profile_distance_upper_bound)
        # Public layer vector is required even if the orbit is symbolic.
        # Refuse before allocation when the mandatory output will not fit.
        storage.retain(storage.tuple_bytes(self.domain))
        self.sizes=(1,)*self.domain
        self.cross_orbit={"method":"synchronized_single_map_tail_cycle",
                          "local_tails":list(tails),"local_periods":list(periods),
                          "global_tail":self.mu,"global_period":self.period,
                          "local_state_visits":sum(map(len,sequences))}

    def layer_sizes(self):return self.sizes

    def iter_layer_states(self,depth):
        if 0<=depth<self.domain:
            yield tuple(v for rows,seq,mu,period in zip(self.rows,self.sequences,self.tails,self.periods)
                        for v in rows[seq[depth if depth<mu else mu+(depth-mu)%period]])


class _JoinedLocalLayers:
    """Direct exact local closure when other disjoint groups still compress."""
    def __init__(self,rows,maps,storage,independence=None):
        self.rows = rows
        check = storage.check
        moves = tuple(dict.fromkeys(maps))
        root = (0,)*len(rows)
        # Existing exact map classes yield a cheap partial commutation
        # certificate. No pairwise compositions are bought by default.
        # This route already has to materialize this independent component.
        # Keep ordinary closure if no label can be skipped.
        if independence is None:
            independence = alias_independence(moves,storage)
        if any(independence):
            self.layers,self.label_applications = exact_joined_layers(moves,root,storage,independence)
            self.sizes = tuple(map(len,self.layers))
            self.domain = self.enumerated_states = sum(self.sizes)
            self.profile_count = 0
            self.profile_distance_upper_bound = len(self.layers)-1
            return
        seen = {root}
        layers = [(root,)]
        storage.retain(getsizeof(root)+storage.pointer)
        progress = ProofProgress(check)
        while True:
            following = []
            previous_size = getsizeof(seen)
            for index, state in enumerate(layers[-1]):
                check()
                for move in moves:
                    check()
                    child = tuple(m[x] for m,x in zip(move,state))
                    if child not in seen:
                        storage.retain(getsizeof(child)+2*storage.pointer)
                        seen.add(child)
                        following.append(child)
                        if getsizeof(seen) != previous_size:
                            storage.refresh()
                            previous_size = getsizeof(seen)
                progress.advance(len(moves),(len(layers[-1])-index-1+len(following))*len(moves))
            if not following:
                break
            storage.fits(storage.tuple_bytes(len(following)))
            layers.append(tuple(following))
        self.layers = tuple(layers)
        self.sizes = tuple(map(len,layers))
        self.domain = self.enumerated_states = len(seen)
        self.label_applications = len(moves)*len(seen)
        self.profile_count = 0
        self.profile_distance_upper_bound = len(layers)-1

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self, depth):
        if 0 <= depth < len(self.layers):
            for state in self.layers[depth]:
                yield tuple(v for rows,x in zip(self.rows,state) for v in rows[x])


class _IndependentCoupledLayers:
    backend = "analytic_coupled_matrix"

    def __init__(self,seed,components,factor_sizes,storage):
        self.start, self.components = seed, tuple(components)
        self.factor_state_counts = factor_sizes
        self.group_profile_counts = tuple(plan.profile_count for _,plan in components)
        self.group_normal_form_evidence=tuple(plan.facts if getattr(plan,"backend",None)=="analytic_finite_map_normal_layers" else None
                                              for _,plan in components)
        self.group_profile_types = tuple(getattr(plan,"profile_factor_types",0) for _,plan in components)
        self.group_profile_quotient = tuple(getattr(plan,"profile_quotient",None) for _,plan in components)
        self.group_profile_local_advances = tuple(getattr(plan,"profile_local_advances",0) for _,plan in components)
        self.group_profile_unshared_advances = tuple(getattr(plan,"profile_unshared_local_advances",0) for _,plan in components)
        self.group_profile_column_values = tuple(getattr(plan,"profile_column_values",0) for _,plan in components)
        self.group_profile_suffix_removed = tuple(getattr(plan,"profile_suffix_removed",0) for _,plan in components)
        self.group_enumerated_state_counts = tuple(plan.enumerated_states for _,plan in components)
        self.group_state_counts = tuple(plan.domain for _,plan in components)
        self.group_label_applications = tuple(getattr(plan,"label_applications",0) for _,plan in components)
        self.group_exponent_transitions = tuple(getattr(plan,"exponent_transitions",0) for _,plan in components)
        self.group_core_states = tuple(getattr(plan,"core_states",0) for _,plan in components)
        self.group_central_labels = tuple(getattr(plan,"central_labels",0) for _,plan in components)
        self.group_commutation_components = tuple(getattr(plan,"component_count",0) for _,plan in components)
        self.group_component_states = tuple(getattr(plan,"component_states",0) for _,plan in components)
        self.group_component_applications = tuple(getattr(plan,"component_applications",0) for _,plan in components)
        self.group_separator_peak_factors = tuple(getattr(plan,"separator_peak_factors",0) for _,plan in components)
        self.group_separator_peak_domain = tuple(getattr(plan,"separator_peak_domain",0) for _,plan in components)
        self.group_separator_profile_entries = tuple(getattr(plan,"separator_profile_entries",0) for _,plan in components)
        self.group_cross_orbit = tuple(getattr(plan,"cross_orbit",None) for _,plan in components)
        self.profile_count = sum(self.group_profile_counts)
        self.profile_distance_upper_bound = sum(plan.profile_distance_upper_bound for _,plan in components)
        self.domain = prod(self.group_state_counts)
        sizes = (1,)
        storage.refresh()
        check = storage.check
        from .workload_geometry import _convolve_layers
        for _,plan in components:
            counts = plan.layer_sizes()
            width = len(sizes)+len(counts)-1
            # Each coefficient is bounded by the certified whole product
            # domain. Price list/tuple plus integer storage before allocation.
            storage.fits(2*storage.tuple_bytes(width)+width*getsizeof(self.domain))
            sizes = tuple(_convolve_layers(sizes,counts,check))
            storage.refresh()
        self.sizes = sizes
        if sum(sizes) != self.domain:
            raise RuntimeError("COUPLED_MATRIX_PRODUCT_COUNT")
        self.suffix = [0]*(len(components)+1)
        for i in range(len(components)-1,-1,-1):
            self.suffix[i] = self.suffix[i+1]+len(components[i][1].layer_sizes())-1

    def layer_sizes(self):
        return self.sizes

    def iter_layer_states(self,depth):
        if not 0 <= depth < len(self.sizes):
            return
        state = list(self.start)
        def choices(i,remaining):
            positions,plan = self.components[i]
            lo = max(0,remaining-self.suffix[i+1])
            hi = min(remaining,len(plan.layer_sizes())-1)
            for d in range(lo,hi+1):
                for row in plan.iter_layer_states(d):
                    yield remaining-d,positions,row
        stack = [choices(0,depth)]
        while stack:
            item = next(stack[-1],None)
            if item is None:
                stack.pop()
                continue
            remaining,positions,row = item
            for p,v in zip(positions,row):
                state[p] = v
            if len(stack)==len(self.components):
                yield tuple(state)
            else:
                stack.append(choices(len(stack),remaining))
