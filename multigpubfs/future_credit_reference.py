"""Executable capacity control for future-only credit tightening.

This is a CPU reference of detector capacity, not a native GPU memory
or speed model. Arrival buffers, frontier state storage and archival
leases remain separate and unpriced here.
"""
from dataclasses import dataclass
from time import perf_counter
from .graph_definition import GraphDefinition
from .incoming_credit import incoming_credit_cap
from .future_image_credit import NestedImageCover,LinearModuleEnvelope
from .structural_storage import ProofUnavailable


@dataclass(frozen=True)
class CreditTraversal:
    layers: tuple
    peak_detector: int
    retired_by_certificate: int
    cover_steps: int
    products: int
    certificate_seconds: float
    query_seconds: float
    wall_seconds: float
    complete: bool
    cover_decisions: tuple


def traverse_credit_reference(graph,check=None,*,capacity=None,future=False,fibers=False,
                              evaluate_every_layer=False,cover="auto"):
    """Actual capacity-based exploration of future cover certificates.

    Before admitting a generated layer's exact new keys, compare the
    known detector count plus those keys with the declared limit.
    If it cannot fit, try successive still-valid cover refinements.
    Stop as soon as the exact required capacity fits. No speculation
    about future graph size, and no preemptively discarded live key.
    For research, evaluate_every_layer also allows an unconditional
    comparison without a capacity constraint.
    """
    began=perf_counter()
    tick=check if check is not None else lambda:None
    cap=incoming_credit_cap(graph,check)
    if cap.upper is None:
        raise ProofUnavailable("CREDIT_REFERENCE_COUNTER")
    if capacity is not None and capacity<1:
        raise ValueError("CREDIT_REFERENCE_CAPACITY")
    action=graph._data["action"]
    if action["kind"]!="matrix":
        raise ValueError("CREDIT_REFERENCE_MATRIX")
    n,m=action["rows"],action["cols"]
    moves=tuple((tuple(g["matrix"]),g["modulo"]) for g in action["generators"])
    frontier=(tuple(graph.start),)
    remaining={frontier[0]:cap.upper}
    layers=[];peak=1;retired=steps=products=0
    prep=query=0.0
    if cover not in ("auto","span","union"):
        raise ValueError("CREDIT_COVER_KIND")
    # With one distinct operator, every union cover contains exactly
    # one image module, so span compression adds no expressivity.
    if cover=="auto" and len(set(moves))==1:
        cover="union"
    builders={};certificates={};unavailable=set();decisions=[]

    def result(complete):
        return CreditTraversal(tuple(layers),peak,retired,steps,products,prep,query,
                               perf_counter()-began,complete,tuple(decisions))

    while frontier:
        tick()
        depth=len(layers)
        layers.append(frozenset(frontier))
        occurrences=[]
        for state in frontier:
            for matrix,mod in moves:
                tick()
                occurrences.append(tuple(GraphDefinition._multiply(matrix,state,n,m,mod)))
        # Materialization must reserve this exact set of new destinations.
        # The original occurrence vector stays intact for the credit pass.
        new=tuple(dict.fromkeys(x for x in occurrences if x not in remaining))
        required=len(remaining)+len(new)
        pressure=capacity is not None and required>capacity
        if depth and future and (pressure or evaluate_every_layer):
            def apply(certificate,kind):
                nonlocal retired,query
                t=perf_counter()
                updated={x:certificate.cap(x,c,depth,check) for x,c in remaining.items()}
                query+=perf_counter()-t
                gone=[x for x,c in updated.items() if not c]
                # A future incoming key must not be retired by a
                # zero-future proof. This check is a reference oracle
                # guard, not a production detector fallback.
                if set(gone).intersection(occurrences):
                    raise RuntimeError("CREDIT_FUTURE_UNSOUND_DEBIT")
                retired+=len(gone)
                remaining.clear()
                remaining.update((x,c) for x,c in updated.items() if c)
                if gone:
                    decisions.append((kind,depth,"retired",len(gone)))

            # The single-module span is a weaker but bounded-width
            # certificate. Only buy the more expensive union if the
            # exact storage shortage persists. When measuring every
            # layer without a capacity contract, choose one explicitly.
            kinds=(("span","union") if cover=="auto" and capacity is not None
                   else ("span",) if cover=="auto" else (cover,))
            for kind in kinds:
                still_short=capacity is not None and len(remaining)+len(new)>capacity
                if not still_short and not evaluate_every_layer:
                    break
                if kind in unavailable:
                    continue
                builder=builders.get(kind)
                if builder is None:
                    try:
                        t=perf_counter()
                        cls=LinearModuleEnvelope if kind=="span" else NestedImageCover
                        builder=cls(graph,check)
                        prep+=perf_counter()-t
                        builders[kind]=builder
                        decisions.append((kind,depth,"begin",0))
                    except (ProofUnavailable,MemoryError):
                        unavailable.add(kind)
                        continue
                step=certificates.get(kind)
                if step is not None and step.earliest_next_depth<=depth:
                    apply(step,kind)
                while (not builder.fixed and builder.level+builder.offset<=depth and
                       (evaluate_every_layer or (capacity is not None and len(remaining)+len(new)>capacity))):
                    try:
                        t=perf_counter()
                        candidate=builder.advance(fibers=fibers)
                        prep+=perf_counter()-t
                    except (ProofUnavailable,MemoryError):
                        unavailable.add(kind)
                        break
                    step=candidate
                    certificates[kind]=step
                    steps+=1;products+=step.products
                    decisions.append((kind,depth,"step",step.target_level))
                    if step.earliest_next_depth<=depth:
                        apply(step,kind)
        if capacity is not None and len(remaining)+len(new)>capacity:
            return result(False)
        # A newly materialized key has no previously committed arrival.
        # A valid current future-fiber cap can initialize it directly.
        # Zero-only mode uses the conservative initial uniform cap.
        for x in new:
            initial=cap.upper
            if fibers:
                t=perf_counter()
                for certificate in certificates.values():
                    if certificate.earliest_next_depth<=depth:
                        initial=certificate.cap(x,initial,depth,check)
                query+=perf_counter()-t
            remaining[x]=initial
        peak=max(peak,len(remaining))
        for x in occurrences:
            remaining[x]-=1
            if remaining[x]<0:
                raise RuntimeError("CREDIT_REFERENCE_OVERDRAW")
        remaining={x:c for x,c in remaining.items() if c}
        frontier=new
    return result(True)
