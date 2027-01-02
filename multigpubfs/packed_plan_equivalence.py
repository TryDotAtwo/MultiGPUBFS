"""Capacity-only equivalence of independently certified packed affine plans.

Do not transfer throughput, worker admission, future-history digests or
archive receipts. This comparison concerns the default one-bank planner.
"""
from dataclasses import replace
from itertools import zip_longest
from time import monotonic
from sys import getsizeof

from .structural_storage import ProofStorage,ProofUnavailable,optional_proof


def same_planner_options(a,b):
    return (a.preset==b.preset and a.memory.backend==b.memory.backend
            and a.memory.strategy==b.memory.strategy
            and a.memory.launch_options==b.memory.launch_options
            and replace(a.memory.workers,affine_packed=None,affine_packed_expected=None)
                ==replace(b.memory.workers,affine_packed=None,affine_packed_expected=None)
            and a.recipe.reduced==b.recipe.reduced
            and a.recipe.sparse_rows==b.recipe.sparse_rows
            and a.recipe.archive==b.recipe.archive
            and a.recipe.mapped_index==b.recipe.mapped_index)


def _output_rows(proof,check):
    # These are exactly the native no-table physical_output affine rows.
    # Structural E,D,h stores a sparse decoder D and constant h; the
    # device receives D*B and D*origin+h, not its internal coordinate map.
    q,r,w=(proof[k] for k in ("prime","rank_digits","original_elements"))
    origin,basis,meta=proof["origin"],proof["basis"],proof["source_metadata"]
    p,n,digits,kind,count,at=meta[:6]
    if (p!=q or digits!=r or len(origin)!=n or len(basis)!=r
            or any(len(v)!=n for v in basis)
            or meta[6:6+n]!=origin or meta[6+n:6+n+r]!=proof["pivot_columns"]
            or at!=6+n+r+n*r):
        raise ValueError("PACKED_ALIAS_METADATA")
    for i,row in enumerate(basis):
        check()
        if meta[6+n+r+i*n:6+n+r+(i+1)*n]!=row:
            raise ValueError("PACKED_ALIAS_METADATA")
    if kind==0:
        if w!=n or len(meta)!=at:raise ValueError("PACKED_ALIAS_METADATA")
        for i,b in enumerate(origin):
            check();yield b,tuple(row[i] for row in basis)
        return
    if kind!=3 or count!=w or meta[at:at+2]!=[1,w]:
        raise ValueError("PACKED_ALIAS_METADATA")
    en,dn=meta[at+2:at+4]
    if en<0 or dn<0:raise ValueError("PACKED_ALIAS_METADATA")
    constants=meta[at+4:at+4+w];start=at+4+w+n+1+2*en
    offsets=meta[start:start+w+1];entries=meta[start+w+1:]
    if (len(constants)!=w or len(offsets)!=w+1 or offsets[0]!=0
            or offsets[-1]!=dn or len(entries)!=2*dn
            or any(a>b for a,b in zip(offsets,offsets[1:]))):
        raise ValueError("PACKED_ALIAS_METADATA")
    for h,a,b in zip(constants,offsets[:-1],offsets[1:],strict=True):
        check();terms=tuple((entries[2*j],entries[2*j+1]) for j in range(a,b))
        if any(not 0<=i<n or not 0<=v<q for i,v in terms):
            raise ValueError("PACKED_ALIAS_METADATA")
        yield (h+sum(origin[i]*v for i,v in terms))%q,tuple(
            sum(row[i]*v for i,v in terms)%q for row in basis)


def _negative_inverse(proof,storage):
    """Find a mathematical negative witness, not a resource refusal.

    A label is missing its inverse on the certified hull. Reuse the
    exact modular inversion routine; the optional lease may stop early.
    """
    from .graph_definition import _inverse_action_key
    check=storage.check;p=proof["prime"];r=proof["rank_digits"]
    if not r:return None
    maps,deltas=proof["move_linear"],proof["move_deltas"]
    if len(maps)!=len(deltas) or not maps:return None
    # Translations have an immediate inverse. For other labels reuse
    # each distinct linear inverse; do not repeat cubic work for biases.
    storage.fits((len(maps)*(r*r+r)+2*r*r)*(storage.pointer+getsizeof(p)))
    keys={}
    for i,(m,b) in enumerate(zip(maps,deltas,strict=True)):
        check()
        if (len(m)!=r or len(b)!=r or any(len(v)!=r or any(not 0<=x<p for x in v) for v in m)
                or any(not 0<=x<p for x in b)):return None
        key=tuple(x for row in m for x in row);delta=tuple(b)
        keys.setdefault(key,{})[delta]=i
    identity=tuple(int(i==j) for i in range(r) for j in range(r))
    if identity in keys:
        for b,i in keys[identity].items():
            check()
            if tuple(-v%p for v in b) not in keys[identity]:
                return dict(label=i,witness="MISSING_INVERSE_TRANSLATION")
    for m,labels in keys.items():
        check()
        if m==identity:continue
        inv=_inverse_action_key(m,r,p,check)
        if inv is None:return dict(label=next(iter(labels.values())),witness="SINGULAR_LINEAR_MAP")
        if inv not in keys:return dict(label=next(iter(labels.values())),witness="MISSING_INVERSE_LINEAR_MAP")
        for b,i in labels.items():
            check();ib=tuple(-sum(a*v for a,v in zip(inv[j*r:(j+1)*r],b))%p for j in range(r))
            if ib not in keys[inv]:return dict(label=i,witness="MISSING_INVERSE_AFFINE_MAP")
    return None


@optional_proof
def exact_schema_one_alias(arm,proof,other,previous,evidence,capabilities,deadline,previous_seconds):
    """Skip one redundant capacity-only query only when every program
    array, original full label map and the one-bank history agree.

    Use a completed comparable native query as the maximum optional
    information price. An interrupted witness is not an exclusion.
    """
    if not previous_seconds>0 or not same_planner_options(arm,other):return None
    if proof.get("schema")!=1 or previous.get("schema")!=1:return None
    fields=("prime","rank_digits","digit_bits","key_bytes","original_elements",
            "original_generators","source_graph_digest","packing")
    if any(proof.get(k)!=previous.get(k) for k in fields):return None
    if proof["source_metadata"][3] not in (0,3) or previous["source_metadata"][3] not in (0,3):return None
    ranks=evidence["geometry"]["ranks"]
    if not ranks or any(v["history_layers"]!=1 for v in ranks):return None
    stop=monotonic()+previous_seconds
    if deadline is not None:stop=min(stop,deadline)
    def check():
        if monotonic()>=stop:raise ProofUnavailable("PACKED_ALIAS_PRICE")
    try:
        from .affine_packed import validate_certificate
        if not validate_certificate(proof) or not validate_certificate(previous):return None
        check()
        # Exact full original maps, not reduced-route aliases only.
        for a,b in zip_longest(proof["move_linear"],previous["move_linear"]):
            check()
            if a!=b:return None
        for a,b in zip_longest(proof["move_deltas"],previous["move_deltas"]):
            check()
            if a!=b:return None
        for a,b in zip_longest(_output_rows(proof,check),_output_rows(previous,check)):
            check()
            if a!=b:return None
        negative=_negative_inverse(proof,ProofStorage(check))
        if negative is None:return None
        from .affine_packed import native_program_geometry,PACKED_SHARED_OUTPUT_ABI
        from .affine_coordinates import AffineBudgetExceeded
        try:
            geometry=native_program_geometry(proof,deadline=stop,
                shared_output=capabilities.get(PACKED_SHARED_OUTPUT_ABI) is True,
                reduced=arm.recipe.reduced,allow_sparse_rows=arm.recipe.sparse_rows)
        except AffineBudgetExceeded:return None
        if any(v["generator_bytes"]!=geometry["native_generator_bytes"] for v in ranks):return None
        check()
        return dict(candidate=arm.recipe.candidate,
                    reason="EXACT_ONE_BANK_AFFINE_PROGRAM_EQUIVALENCE",
                    equivalent_admitted_device_program=other.recipe.candidate,
                    history_nonclosure=negative,admission="NOT_ACQUIRED",
                    comparison_scope="CAPACITY_ONLY")
    except (ValueError,TypeError,KeyError,IndexError,OverflowError):return None
