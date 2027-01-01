"""Exact little-endian descriptor payloads for experimental CUDA lookup."""
from dataclasses import dataclass
from struct import Struct
from .structural_storage import ProofUnavailable,ProofStorage

_TERM=Struct("<IIQ")
_CONSTRAINT=Struct("<QII")
_IMAGE=Struct("<II")
_U32=(1<<32)-1
_WORD=1<<64


@dataclass(frozen=True)
class FutureCoverWire:
    modulus: int
    rows: int
    columns: int
    image_count: int
    constraint_count: int
    term_count: int
    image_bytes: bytes
    constraint_bytes: bytes
    term_bytes: bytes
    earliest_next_depth: int
    source_level: int
    target_level: int

    @property
    def payload_bytes(self):
        return len(self.image_bytes)+len(self.constraint_bytes)+len(self.term_bytes)


def compile_future_wire(step,check=None):
    q=step.ring
    if step.word_ring:
        if q!=_WORD:
            raise ValueError("FUTURE_WIRE_WORD_RING")
        wire_q=0
    else:
        if not 1<=q<=_U32:
            raise ProofUnavailable("FUTURE_WIRE_MODULUS_WIDTH")
        wire_q=q
    if not (step.rows and step.columns and step.rows*step.columns<=_U32):
        raise ProofUnavailable("FUTURE_WIRE_STATE_WIDTH")
    storage=ProofStorage(check)
    # Count exact nonzero wire terms before reserving. During conversion
    # the mutable payload and immutable return bytes can coexist.
    ni=len(step.target_images)
    nc=sum(len(im.constraints) for im in step.target_images)
    nt=sum(sum(bool(v) for v in values) for im in step.target_images
           for _,_,values in im.constraints)
    if max(ni,nc,nt)>_U32:
        raise ProofUnavailable("FUTURE_WIRE_DESCRIPTOR_LIMIT")
    total=ni*_IMAGE.size+nc*_CONSTRAINT.size+nt*_TERM.size
    storage.fits(2*total)
    images=bytearray();constraints=bytearray();terms=bytearray()
    image_count=constraint_count=term_count=0
    for image in step.target_images:
        if check:check()
        if image.q!=q or image.rows!=step.rows:
            raise ValueError("FUTURE_WIRE_IMAGE_RING")
        begin=constraint_count
        for d,indices,values in image.constraints:
            if d<=1 or q%d:
                raise ValueError("FUTURE_WIRE_CONSTRAINT_DIVISOR")
            tbegin=term_count
            sequence=enumerate(values) if indices is None else zip(indices,values)
            for i,a in sequence:
                if not 0<=i<step.rows or not 0<=a<d:
                    raise ValueError("FUTURE_WIRE_TERM")
                if not a:continue
                if term_count==_U32:
                    raise ProofUnavailable("FUTURE_WIRE_TERM_LIMIT")
                terms.extend(_TERM.pack(i,0,a));term_count+=1
            if constraint_count==_U32:
                raise ProofUnavailable("FUTURE_WIRE_CONSTRAINT_LIMIT")
            constraints.extend(_CONSTRAINT.pack(0 if d==_WORD else d,tbegin,term_count-tbegin))
            constraint_count+=1
        if image_count==_U32:
            raise ProofUnavailable("FUTURE_WIRE_IMAGE_LIMIT")
        images.extend(_IMAGE.pack(begin,constraint_count-begin));image_count+=1
    if not image_count:raise ValueError("FUTURE_WIRE_EMPTY_COVER")
    return FutureCoverWire(wire_q,step.rows,step.columns,image_count,constraint_count,term_count,
                           bytes(images),bytes(constraints),bytes(terms),
                           step.earliest_next_depth,step.source_level,step.target_level)
