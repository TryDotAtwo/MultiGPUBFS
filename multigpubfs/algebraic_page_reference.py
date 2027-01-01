"""Portable page-capacity BFS using only algebraic future exclusion.

No per-edge credit debit is needed: exact future membership alone can
exclude every old key on a page. No claim of GPU physical memory or
performance. Independent frontier and archive leases are modeled.
"""
from dataclasses import dataclass,field
from time import perf_counter
from .graph_definition import GraphDefinition
from .future_image_credit import NestedImageCover,LinearModuleEnvelope
from .incoming_image_credit import _uniform_ring
from .label_lift_cover import LabelLiftCover
from .credit_page_envelope import MonotonePageProof
from .structural_storage import ProofUnavailable


@dataclass
class _Page:
    rows: list=field(default_factory=list)
    frontier: int=0
    archive: int=0
    sealed: bool=False
    detector_live: bool=True
    proof: MonotonePageProof|None=None


@dataclass(frozen=True)
class AlgebraicPageResult:
    layers: tuple
    complete: bool
    peak_detector_rows: int
    peak_reserved_rows: int
    retired_pages: int
    reclaimed_pages: int
    row_queries: int
    witness_reuses: int
    summary_queries: int
    summary_seconds: float
    certificate_seconds: float
    query_seconds: float
    wall_seconds: float
    cover_steps: int
    products: int
    decisions: tuple


def traverse_algebraic_pages(graph,check=None,*,page_extent,max_pages=None,
                             future=True,cover="auto",seal="layer",
                             archive_lag=1,proof_strategy="scan",evaluate_every_layer=False):
    """Reserve exact page capacity before materializing each next layer.

    Pages with physical leases cannot free capacity now even if their
    detector keys are certified dead. The candidate buffer needed to
    know exact new destinations is external to this reference budget.
    """
    if page_extent<1 or max_pages is not None and max_pages<1 or archive_lag<0:
        raise ValueError("ALGEBRAIC_PAGE_CAPACITY")
    if seal not in ("layer","fill") or cover not in ("auto","span","union","lift"):
        raise ValueError("ALGEBRAIC_PAGE_POLICY")
    if proof_strategy not in ("scan","gcd","affine"):
        raise ValueError("ALGEBRAIC_PAGE_PROOF")
    action=graph._data["action"]
    if action["kind"]!="matrix":raise ValueError("ALGEBRAIC_PAGE_MATRIX")
    n,m=action["rows"],action["cols"]
    moves=tuple((tuple(g["matrix"]),g["modulo"]) for g in action["generators"])
    if cover=="auto" and _uniform_ring(graph) is None:cover="lift"
    elif cover=="auto" and len(set(moves))==1:cover="union"
    tick=check if check is not None else lambda:None
    began=perf_counter()
    pages={};detector={};active=None;next_page=0
    peak_detector=peak_reserved=retired=reclaimed=0
    row_queries=witnesses=summary_queries=0
    summary_seconds=prep=query=0.0
    steps=products=0;decisions=[]
    layers=[];archives={};builders={};certificates={};unavailable=set()

    def seal_active():
        nonlocal active
        if active is not None:
            pages[active].sealed=True
            pages[active].rows=tuple(pages[active].rows)
            active=None

    def insert(x):
        nonlocal active,next_page,peak_detector,peak_reserved
        if active is None or len(pages[active].rows)==page_extent:
            seal_active()
            active=next_page;next_page+=1
            pages[active]=_Page()
            peak_reserved=max(peak_reserved,len(pages)*page_extent)
        p=pages[active]
        ref=active,len(p.rows)
        p.rows.append(x);p.frontier+=1;p.archive+=1
        detector[x]=ref
        peak_detector=max(peak_detector,len(detector))
        if len(p.rows)==page_extent:seal_active()
        return ref

    def value(ref):
        return pages[ref[0]].rows[ref[1]]

    def release(ref,kind):
        p=pages[ref[0]]
        old=getattr(p,kind)
        if old<1:raise RuntimeError("ALGEBRAIC_PAGE_LEASE")
        setattr(p,kind,old-1)

    def reclaim():
        nonlocal reclaimed
        dead=[k for k,p in pages.items()
              if p.sealed and not p.detector_live and not p.frontier and not p.archive]
        for k in dead:
            del pages[k];reclaimed+=1

    def needed(new_count):
        free=0 if active is None else page_extent-len(pages[active].rows)
        return max(0,(max(0,new_count-free)+page_extent-1)//page_extent)

    def short(new_count):
        return max_pages is not None and len(pages)+needed(new_count)>max_pages

    def inspect(step,depth,occurrences,new_count,kind):
        nonlocal retired,row_queries,witnesses,summary_queries,summary_seconds,query
        t=perf_counter()
        for k,p in tuple(pages.items()):
            tick()
            if not p.sealed or not p.detector_live:
                continue
            # Under physical capacity pressure, inspecting a leased page
            # cannot create currently usable allocation capacity.
            if not evaluate_every_layer and (p.frontier or p.archive):
                continue
            if p.proof is None:p.proof=MonotonePageProof(p.rows)
            proof=p.proof
            before=(proof.row_queries,proof.reused_witnesses,proof.summary_queries,proof.summary_seconds)
            dead=proof.check(step,depth,check,strategy=proof_strategy)
            row_queries+=proof.row_queries-before[0]
            witnesses+=proof.reused_witnesses-before[1]
            summary_queries+=proof.summary_queries-before[2]
            summary_seconds+=proof.summary_seconds-before[3]
            if dead:
                # Reference oracle guard: there must not be a current
                # incoming occurrence to a certified dead page.
                if set(p.rows).intersection(occurrences):
                    raise RuntimeError("ALGEBRAIC_PAGE_UNSOUND_RETIREMENT")
                for x in p.rows:
                    if detector.pop(x,None) is None:
                        raise RuntimeError("ALGEBRAIC_PAGE_DETECTOR")
                p.detector_live=False;retired+=1
                decisions.append((kind,depth,"retired",k))
                reclaim()
            if not evaluate_every_layer and not short(new_count):
                break
        query+=perf_counter()-t

    def result(complete):
        return AlgebraicPageResult(tuple(layers),complete,peak_detector,peak_reserved,
            retired,reclaimed,row_queries,witnesses,summary_queries,summary_seconds,
            prep,query,perf_counter()-began,steps,products,tuple(decisions))

    frontier=tuple([insert(tuple(graph.start))])
    while frontier:
        tick()
        depth=len(layers)
        layer=tuple(value(ref) for ref in frontier)
        layers.append(frozenset(layer))
        archives[depth]=frontier
        # The already-produced archive is durable under this explicit
        # reference lag. This release is separate from expansion lease.
        durable=depth-archive_lag
        if durable in archives:
            for ref in archives.pop(durable):release(ref,"archive")
        reclaim()
        occurrences=tuple(tuple(GraphDefinition._multiply(a,x,n,m,q))
                            for x in layer for a,q in moves)
        new=tuple(dict.fromkeys(x for x in occurrences if x not in detector))
        if depth and future and (short(len(new)) or evaluate_every_layer):
            kinds=("span","union") if cover=="auto" else (cover,)
            for kind in kinds:
                if not evaluate_every_layer and not short(len(new)):
                    break
                if kind in unavailable:continue
                builder=builders.get(kind)
                if builder is None:
                    try:
                        t=perf_counter()
                        builder=({"span":LinearModuleEnvelope,"union":NestedImageCover,"lift":LabelLiftCover}[kind])(graph,check)
                        prep+=perf_counter()-t;builders[kind]=builder
                    except (ProofUnavailable,MemoryError):
                        unavailable.add(kind);continue
                cert=certificates.get(kind)
                if cert is not None and cert.earliest_next_depth<=depth:
                    inspect(cert,depth,occurrences,len(new),kind)
                while (not builder.fixed and builder.level+builder.offset<=depth and
                       (evaluate_every_layer or short(len(new)))):
                    # If every old page remains physically leased, no
                    # algebraic query can release a page for this request.
                    if not evaluate_every_layer and not any(
                        p.sealed and p.detector_live and not p.frontier and not p.archive
                        for p in pages.values()):break
                    try:
                        t=perf_counter();cert=builder.advance(fibers=False)
                        prep+=perf_counter()-t
                    except (ProofUnavailable,MemoryError):
                        unavailable.add(kind);break
                    certificates[kind]=cert;steps+=1;products+=cert.products
                    decisions.append((kind,depth,"step",cert.target_level))
                    if cert.earliest_next_depth<=depth:
                        inspect(cert,depth,occurrences,len(new),kind)
        if short(len(new)):
            return result(False)
        next_frontier=tuple(insert(x) for x in new)
        if seal=="layer":seal_active()
        for ref in frontier:release(ref,"frontier")
        reclaim()
        frontier=next_frontier
    seal_active()
    for refs in archives.values():
        for ref in refs:release(ref,"archive")
    reclaim()
    return result(True)
