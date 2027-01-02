"""Exact local chart acquisition shared across identical rooted actions."""
from dataclasses import replace
from math import prod
from sys import getsizeof
from .structural_storage import ProofUnavailable


def refine_grouped_local_blocks(base,storage,*,lease,receipt=None):
    """Acquire on distinct actual maps once, remap all original labels.

    Equality of the entire raw permutation-map set on the same
    rooted index domain is an exact reuse certificate. No graph
    names, domain-only signatures or guessed conjugacies. Preserve
    each complete chart and reserve its full wrapper before probing.
    """
    from .intrinsic_quotients import decompose_local_maps
    from .intrinsic_features import compile_local_features,LocalFeatures,Feature
    from .incidence_features import compile_incidence
    from .multiset_width_bound import narrower_multiset_product
    from .schreier_digits import IntrinsicDigitBlocks,FeatureDigitBlocks
    work=0;groups={};objects={};values={};maps=[];member_data=[]
    diagnostics={};labels=len(base.moves);remaining=lease
    def charge(k):
        nonlocal work,remaining
        storage.check()
        if k>remaining:raise ProofUnavailable("GROUPED_COORDINATE_LEASE")
        work+=k;remaining-=k
    def intern(m):
        # Original aliases share actual map objects after extraction.
        # Only distinct objects need exact raw-map lookup.
        obj=id(m);old=objects.get(obj)
        if old is not None:return old
        charge(2*len(m));old=values.get(m)
        if old is None:
            charge(len(m));old=len(maps);maps.append(m);values[m]=old
        storage.retain(5*storage.pointer);objects[obj]=old
        return old
    def min_width(n):
        p=1;w=0
        while p<n:w+=1;p*=w
        return w
    def radices(group,c,f):
        ir=c.radices if c is not None else (group["n"],)
        return ir,f.radices if f is not None else ir
    def final_cost(group,c,f):
        ir,nr=radices(group,c,f);count=len(group["members"]);g=labels
        # Distinct local catalogue materialization and inverse maps.
        cost=(sum(ir) if c is not None else 0)
        cost+=2*sum(nr) if f is not None else len(group["unique"])*sum(nr)
        # Per member: original label -> representative map index,
        # exact chart remapping, and final flattened label vectors.
        cost+=count*g*(1+(c is not None)+(len(nr) if f is not None else 0)+len(ir)+len(nr))
        return cost
    try:
        for i,row in enumerate(base.rows):
            local=tuple(m[i] for m in base.moves)
            charge(labels);ids=tuple(intern(m) for m in local)
            unique=tuple(dict.fromkeys(ids));key=frozenset(unique)
            group=groups.get(key)
            if group is None:
                group=dict(n=len(row),unique=unique,members=[],c=None,f=None)
                groups[key]=group;storage.retain(getsizeof(key)+4*storage.pointer)
            group["members"].append(i);member_data.append((key,ids,local))
            storage.retain(storage.tuple_bytes(labels)+4*storage.pointer)
        final=sum(final_cost(g,None,None) for g in groups.values())
        if final>remaining:return base
        order=sorted(groups,key=lambda k:(
            -len(groups[k]["members"])*(groups[k]["n"]-min_width(groups[k]["n"])),
            groups[k]["n"],groups[k]["members"][0]))
        def accept(group,c,f):
            nonlocal final
            old=final_cost(group,group["c"],group["f"]);new=final_cost(group,c,f)
            if final+new-old>remaining:return False
            final+=new-old;group["c"]=c;group["f"]=f
            return True
        for key in order:
            group=groups[key];n=group["n"];unique=tuple(maps[j] for j in group["unique"])
            if remaining<=final or min_width(n)>=n:continue
            before=work;r={};owner=group["members"][0]
            f=compile_incidence(unique,storage,lease=max(0,remaining-final-n),limit=n,receipt=r)
            charge(r.get("work",0));diag=dict(incidence=r)
            if f is not None:
                charge(n);storage.retain(n*(storage.tuple_bytes(1)+4*storage.pointer))
                cf=LocalFeatures((f,),{(j,):j for j in range(n)},r.get("work",0)+n)
                accept(group,None,cf)
            incumbent=group["f"].width if group["f"] is not None else n
            exact_lower=False
            if incumbent<n:
                ar={};possible=narrower_multiset_product(n,incumbent,storage,
                                        lease=remaining-final,receipt=ar)
                charge(ar.get("work",0));diag["arithmetic"]=ar
                exact_lower=possible is False
            if not exact_lower and remaining>final:
                qrec={};c=decompose_local_maps(unique,storage,lease=remaining-final,receipt=qrec)
                charge(qrec.get("work",0));diag["quotient"]=qrec
                if c is not None:
                    # Probe on the exact acquired quotient, even if
                    # its one-hot width alone is not yet better.
                    if sum(c.radices)<incumbent and accept(group,c,None):incumbent=sum(c.radices)
                    frec={};cf=compile_local_features(unique,c,storage,lease=max(0,remaining-final),
                                                  receipt=frec,coarsen=True)
                    charge(frec.get("work",0));diag["features"]=frec
                    if cf is not None and cf.width<incumbent:accept(group,c,cf)
            diag.update(work=work-before,members=tuple(group["members"]))
            diagnostics[owner]=diag;storage.refresh()
        if not any(g["c"] is not None or g["f"] is not None for g in groups.values()):return base
        # Prepare exactly once per group; share row arrays/indices
        # and all actual distinct transition tables across members.
        prepared={}
        def inverse(m):
            charge(len(m));v=[0]*len(m)
            for x,y in enumerate(m):v[y]=x
            storage.retain(storage.tuple_bytes(len(m)));return tuple(v)
        for key,group in groups.items():
            c,f=group["c"],group["f"];ir,nr=radices(group,c,f)
            unique=tuple(maps[j] for j in group["unique"])
            if c is not None:
                charge(sum(ir));storage.retain(sum(q*(storage.tuple_bytes(1)+storage.pointer) for q in ir))
                irows=tuple(tuple((j,) for j in range(q)) for q in ir);imoves=c.moves
            else:irows=(base.rows[group["members"][0]],);imoves=tuple((m,) for m in unique)
            if f is not None:
                charge(2*sum(nr));storage.retain(sum(q*(storage.tuple_bytes(1)+4*storage.pointer) for q in nr))
                rows=tuple(tuple((j,) for j in range(q)) for q in nr)
                catalogues=tuple(x.rows for x in f.factors);indices=tuple({r:j for j,r in enumerate(x.rows)} for x in f.factors)
                gathers=tuple(x.gathers for x in f.factors)
            else:
                rows=irows;catalogues=(None,)*len(nr);indices=(None,)*len(nr)
                gathers=tuple(tuple(inverse(m[j]) for m in imoves) for j in range(len(nr)))
            prepared[key]=(c,f,irows,imoves,rows,catalogues,indices,gathers,
                           {m:j for j,m in enumerate(group["unique"])})
        cs=[];fs=[];irows=[];rows=[];cats=[];indices=[];native=[[] for _ in base.moves];intrinsic=[[] for _ in base.moves]
        for key,ids,actual in member_data:
            c,f,ir,im,r,cat,index,gather,by=prepared[key]
            charge(labels);storage.retain(storage.tuple_bytes(labels));label_map=tuple(by[j] for j in ids)
            if c is not None:
                charge(labels);storage.retain(storage.tuple_bytes(labels)+4*storage.pointer)
                local_c=replace(c,moves=tuple(im[j] for j in label_map),source_moves=actual)
            else:local_c=None
            if f is not None:
                charge(labels*len(f.factors))
                storage.retain(len(f.factors)*(storage.tuple_bytes(labels)+4*storage.pointer))
                factors=tuple(Feature(x.partition,x.rows,tuple(x.gathers[j] for j in label_map)) for x in f.factors)
                local_f=LocalFeatures(factors,f.lookup,f.work)
            else:local_f=None
            cs.append(local_c);fs.append(local_f);irows.extend(ir);rows.extend(r);cats.extend(cat);indices.extend(index)
            charge(labels*(len(ir)+len(r)))
            for g,j in enumerate(label_map):
                intrinsic[g].extend(im[j]);native[g].extend(x[j] for x in gather)
        storage.retain(sum(storage.tuple_bytes(len(x)) for x in (cs,fs,irows,rows,cats,indices))
                       +sum(storage.tuple_bytes(len(x)) for x in native+intrinsic))
        if prod(map(len,rows))!=base.codec.domain:raise RuntimeError("GROUPED_LOCAL_CARDINALITY")
        original=IntrinsicDigitBlocks(base,tuple(cs),tuple(irows),tuple(map(tuple,intrinsic)),
                      dict(work=work,original_width=sum(map(len,base.rows)),width=sum(map(len,irows)),
                           charts=tuple(c.facts if c is not None else None for c in cs)))
        return FeatureDigitBlocks(original,tuple(fs),tuple(rows),tuple(cats),tuple(indices),
                tuple(map(tuple,native)),dict(work=work,lease=lease,coarsening=True,
                    grouped_local_actions=len(groups),grouped_diagnostics=diagnostics,
                    widths=tuple(len(cat[0]) if cat is not None else len(row) for row,cat in zip(rows,cats)),
                    charts=tuple(dict(work=f.work,radices=f.radices,width=f.width) if f is not None else None for f in fs)))
    except (ProofUnavailable,MemoryError):return base
    finally:
        if receipt is not None:receipt.update(work=work,groups=len(groups),diagnostics=diagnostics)
