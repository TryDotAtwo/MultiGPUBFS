"""Fuse genuinely correlated finite factors by exact projected root orbits.

Unlike functional dependency, neither coordinate need determine the
other. The fused local state is a lossless actual tuple coordinate at any arity.
"""
from dataclasses import dataclass
from sys import getsizeof
from math import prod
from .structural_storage import ProofUnavailable
from .factor_dependencies import _classes


@dataclass
class Fusion:
    original_rows: tuple
    groups: tuple
    states: tuple
    index: tuple
    rows: tuple
    moves: tuple
    facts: dict

    def project_target(self,codes):
        output=[]
        for group,table in zip(self.groups,self.index):
            s=tuple(codes[i] for i in group)
            code=table.get(s) if table is not None else s[0]
            if code is None:return None
            output.append(code)
        return tuple(output)

    def physical_rows(self,storage):
        out=[]
        for group,states in zip(self.groups,self.states):
            if states is None:
                out.append(self.original_rows[group[0]]);continue
            width=sum(len(self.original_rows[f][0]) for f in group)
            storage.retain(len(states)*(storage.tuple_bytes(width)+storage.pointer))
            out.append(tuple(tuple(v for f,i in zip(group,x) for v in self.original_rows[f][i])
                             for x in states))
        return tuple(out)

    def decode(self,codes):
        original=[None]*len(self.original_rows)
        for group,states,code in zip(self.groups,self.states,codes):
            value=states[code] if states is not None else (code,)
            for f,i in zip(group,value):original[f]=i
        return tuple(v for r,i in zip(self.original_rows,original) for v in r[i])


def _pair_orbit(rows,moves,i,j,storage,add,*,reject_at):
    return _group_orbit(moves,(i,j),storage,add,reject_at=reject_at)


def _group_orbit(moves,group,storage,add,*,reject_at):
    check=storage.check;arity=len(group)
    by_pair={}
    for g,m in enumerate(moves):
        check();add(1 if arity==2 else arity);key=tuple(m[f] for f in group)
        if key not in by_pair:
            storage.retain(getsizeof(key)+getsizeof([])+3*storage.pointer)
            by_pair[key]=[]
        storage.retain(getsizeof(g)+storage.pointer)
        by_pair[key].append(g)
    programs=tuple(by_pair);root=(0,)*arity
    storage.retain(getsizeof(programs)+getsizeof(root)+getsizeof([root])+getsizeof({root:0})
                   +len(programs)*(getsizeof([])+storage.pointer))
    states=[root];index={root:0};edges=[[] for _ in programs]
    # Recheck live host memory at actual allocator growth, not at
    # every state regardless of allocation. New object storage is
    # still reserved before insertion; there is no fixed row threshold.
    def allocated():
        return getsizeof(index)+getsizeof(states)+sum(map(getsizeof,edges))
    previous=allocated()
    for state in states:
        check()
        for k,program in enumerate(programs):
            check();add(arity)
            z=(program[0][state[0]],program[1][state[1]]) if arity==2 else tuple(m[x] for m,x in zip(program,state))
            v=index.get(z)
            if v is None:
                # Distinct reachable states are a monotone lower
                # bound; the proposed capacity/storage certificate
                # cannot pass once this many have actually appeared.
                if len(states)+1>=reject_at:return None
                v=len(states)
                storage.retain(getsizeof(z)+getsizeof(v)+3*storage.pointer)
                index[z]=v;states.append(z)
            storage.retain(storage.pointer);edges[k].append(v)
        current=allocated()
        if current!=previous:
            storage.refresh();previous=current
    storage.refresh()
    # All original label programs are retained, even equal maps.
    storage.retain(storage.tuple_bytes(len(moves))+storage.tuple_bytes(len(states)))
    maps=[None]*len(moves)
    for ids,edge in zip(by_pair.values(),edges):
        storage.retain(storage.tuple_bytes(len(edge)));row=tuple(edge)
        for g in ids:maps[g]=row
    return tuple(states),index,tuple(maps)


def fuse_factors(rows,moves,storage,*,dominance_only=False):
    check=storage.check;rows=tuple(rows);moves=tuple(moves)
    f=len(rows);g=len(moves)
    if f<2 or not g:return None
    try:
        # Exact local map-class partitions determine proposals, not
        # graph names or a guessed distribution of correlations.
        signatures={};classes=[];class_masks=[];class_counts=[];input_reads=0
        for i,r in enumerate(rows):
            check();maps=tuple(m[i] for m in moves)
            masks,by=_classes(maps)
            classes.append(by);class_masks.append(masks);class_counts.append(len(masks));signatures.setdefault(by,[]).append(i)
            input_reads+=len(r)*g
        lease=max(input_reads,sum(len(r)*len(r[0])*len({m[i] for m in moves})
                                  for i,r in enumerate(rows)))
        # A complete pair transition reads both source coordinates.
        lease*=2
        work=0;trials=0;full=0;deferred=False;equal_trials=0;rejected=0
        actual_groups=[];used=set();wide=[];wide_trials=0;multi_trials=0;multi_refused=0
        def add(n):
            nonlocal work
            if work+n>lease:raise ProofUnavailable("FACTOR_FUSION_WORK_LEASE")
            work+=n
        def acquire(i,j,equal,capacity,joint_classes,original_entries,reject_at):
            nonlocal trials,full,equal_trials,rejected
            check()
            if i in used or j in used:return
            trials+=1;equal_trials+=int(equal)
            pair=_pair_orbit(rows,moves,i,j,storage,add,reject_at=reject_at)
            if pair is None:
                rejected+=1
                if reject_at==capacity:full+=1
                return
            states,index,maps=pair
            if dominance_only and len(states)*joint_classes>=original_entries:
                raise RuntimeError("FACTOR_FUSION_DOMINANCE")
            actual_groups.append(((i,j),states,index,maps,capacity))
            used.update((i,j))
        def attempt(i,j,equal):
            nonlocal rejected
            check()
            if i in used or j in used:return
            # The common refinement counts distinct fused programs.
            classes_joint=set()
            for l in range(g):
                check();add(1);classes_joint.add(classes[i][l]&classes[j][l])
            capacity=len(rows[i])*len(rows[j])
            original_entries=len(rows[i])*class_counts[i]+len(rows[j])*class_counts[j]
            joint_classes=len(classes_joint)
            # A monotone lower bound on reachable pair count suffices
            # to reject the proposed strict storage/capacity certificate.
            # This only rejects the certificate, never general search.
            reject_at=capacity
            if dominance_only:
                reject_at=min(reject_at,(original_entries+joint_classes-1)//joint_classes)
            if reject_at<=1:
                rejected+=1;return
            args=(i,j,equal,capacity,joint_classes,original_entries,reject_at)
            upper=g+2*(reject_at-1)*joint_classes
            if upper>lease-work:
                # Preserve cheaper complete proposals first. The
                # real observed orbit may be much smaller, so this
                # is only a defer, not a permanent exclusion.
                storage.retain(storage.tuple_bytes(len(args)+1)+storage.pointer)
                wide.append((upper,*args));return
            acquire(*args)
        def group_attempt(group,joint_classes,*,wide_ok=False):
            nonlocal multi_trials,multi_refused
            check();group=tuple(group);arity=len(group)
            if arity<3 or any(f in used for f in group):return
            capacity=prod(len(rows[f]) for f in group)
            original_entries=sum(len(rows[f])*class_counts[f] for f in group)
            reject_at=capacity
            if dominance_only:
                reject_at=min(reject_at,(original_entries+joint_classes-1)//joint_classes)
            if reject_at<=1:return
            upper=arity*(g+(reject_at-1)*joint_classes)
            if upper>lease-work and not wide_ok:return
            multi_trials+=1
            result=_group_orbit(moves,group,storage,add,reject_at=reject_at)
            if result is None:multi_refused+=1;return
            states,index,maps=result
            if dominance_only and len(states)*joint_classes>=original_entries:
                raise RuntimeError("FACTOR_FUSION_GROUP_DOMINANCE")
            actual_groups.append((group,states,index,maps,capacity));used.update(group)
        # Exact identical partitions are a cheap candidate ordering.
        # Then other pairs may be tried within the same overall lease.
        try:
            for group in signatures.values():
                # Equal action partitions need no extra distinct
                # joint programs at any arity. A complete group
                # certificate is proposed only if its strict upper
                # work fits the existing lease; pairs stay available.
                if len(group)>2:
                    group_attempt(group,class_counts[group[0]])
                for p,i in enumerate(group):
                    if i in used:continue
                    for j in group[p+1:]:
                        if i in used:break
                        if j not in used:attempt(i,j,True)
            # Unequal nested partitions have no extra joint class
            # overhead beyond the finer coordinate. Propose them
            # ahead of crossing partitions; all other candidates
            # remain eligible within the same acquisition lease.
            crossing=[]
            for i in range(f):
                if i in used:continue
                for j in range(i+1,f):
                    if i in used:break
                    if j in used or classes[i]==classes[j]:continue
                    if class_counts[i]<class_counts[j]:a,b=j,i
                    else:a,b=i,j
                    add(1)
                    nested=True
                    for mask in class_masks[a]:
                        add(1);k=(mask&-mask).bit_length()-1
                        if mask&classes[b][k]!=mask:
                            nested=False;break
                    if nested:attempt(i,j,False)
                    else:
                        storage.retain(storage.tuple_bytes(2)+storage.pointer)
                        crossing.append((i,j))
            for i,j in crossing:attempt(i,j,False)
            # Use the remaining actual read lease for wide candidates.
            # Sort by certified upper acquisition work, not hardware,
            # dimensions alone, or an assumed correlation probability.
            for _,i,j,*args in sorted(wide):
                if i in used or j in used:continue
                wide_trials+=1
                acquire(i,j,*args)
            # A genuinely nonfunctional higher-order correlation can
            # have full pair projections. After ordinary pair proofs
            # and symbolic refusal, offer the entire remaining group
            # under actual residual lease, with no fixed arity.
            if not dominance_only:
                remaining=tuple(f for f in range(len(rows)) if f not in used)
                if len(remaining)>2 and work<lease:
                    masks=set()
                    for l in range(g):
                        check();mask=(1<<g)-1
                        for f in remaining:add(1);mask&=classes[f][l]
                        masks.add(mask)
                    group_attempt(remaining,len(masks),wide_ok=True)
        except ProofUnavailable:deferred=True
        if not actual_groups:return None
        owned={group[0]:(group,states,index,maps)
               for group,states,index,maps,_ in actual_groups}
        groups=[];states=[];indices=[];local=[]
        for i in range(f):
            check()
            if i in owned:
                group,ss,index,maps=owned[i]
                groups.append(group);states.append(ss);indices.append(index);local.append(maps)
            elif i not in used:
                groups.append((i,));states.append(None);indices.append(None)
                local.append(tuple(m[i] for m in moves))
        sizes=tuple(len(s) if s is not None else len(rows[group[0]])
                    for group,s in zip(groups,states))
        storage.retain(sum(n*(storage.tuple_bytes(1)+getsizeof(n)+storage.pointer) for n in sizes))
        coded=tuple(tuple((i,) for i in range(n)) for n in sizes)
        reduced=tuple(zip(*local))
        reduced_capacity=prod(sizes);original_capacity=prod(map(len,rows))
        if reduced_capacity>=original_capacity:raise RuntimeError("FACTOR_FUSION_CAPACITY")
        facts=dict(factor_fusion_original_factors=f,factor_fusion_retained_factors=len(groups),
                   factor_fusion_dominance_only=dominance_only,
                   factor_fusion_pairs=[{"factors":list(group),"ambient":cap,"actual":len(ss)}
                                        for group,ss,_,_,cap in actual_groups if len(group)==2],
                   factor_fusion_groups=[{"factors":list(group),"ambient":cap,"actual":len(ss)}
                                         for group,ss,_,_,cap in actual_groups],
                   factor_fusion_multi_trials=multi_trials,
                   factor_fusion_multi_refused=multi_refused,
                   factor_fusion_input_reads=input_reads,factor_fusion_work=work,
                   factor_fusion_work_lease=lease,factor_fusion_pair_trials=trials,
                   factor_fusion_monotone_certificate_refusals=rejected,
                   factor_fusion_wide_trials=wide_trials,
                   factor_fusion_equal_partition_trials=equal_trials,
                   factor_fusion_full_pairs=full,factor_fusion_deferred=deferred,
                   factor_fusion_original_capacity=original_capacity,
                   factor_fusion_reduced_capacity=reduced_capacity)
        return Fusion(rows,tuple(groups),tuple(states),tuple(indices),coded,reduced,facts)
    except (ProofUnavailable,MemoryError):return None


class DecodedFusionLayers:
    def __init__(self,fusion,plan):
        self.fusion=fusion;self.plan=plan
        self.cross_orbit=dict(getattr(plan,"cross_orbit",{}) or {})
        self.cross_orbit.update(fusion.facts)
    def __getattr__(self,name):
        if name=="archive_blocks":raise AttributeError(name)
        return getattr(self.plan,name)
    def layer_sizes(self):return self.plan.layer_sizes()
    def iter_layer_states(self,depth):
        for codes in self.plan.iter_layer_states(depth):yield self.fusion.decode(codes)
