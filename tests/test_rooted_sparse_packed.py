from struct import unpack_from
from multigpubfs import GraphDefinition
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate,compact_shape
from multigpubfs.affine_packed import validate_certificate,native_program_geometry,program_digest
from copy import deepcopy


def translation_box(r):
    n=r+1;ops=[]
    for i in range(r):
        a=[int(j==k) for j in range(n) for k in range(n)];a[i*n+n-1]=1
        ops.append((a,2))
    return GraphDefinition.matrix(n,1,ops,[0]*r+[1])


def test_compact_wire_matches_all_original_labels():
    g=translation_box(128);proof=compile_rooted_sparse_certificate(g)
    assert proof["schema"]==2 and proof["key_bytes"]==16
    assert validate_certificate(proof)
    labels,nnz,changed,n=compact_shape(proof)
    assert (len(labels),nnz,changed,n)==(128,0,128,3076)
    shape=native_program_geometry(proof,shared_output=True,allow_sparse_rows=True)
    assert shape["native_program_bytes"]<65536<shape["proof_full_program_bytes"]
    raw=bytes.fromhex(proof["rooted_program"]);at=0
    def read():
        nonlocal at
        x=unpack_from("<I",raw,at)[0];at+=4;return x
    origin=[read() for _ in range(129)];pivots=[read() for _ in range(128)]
    rows=[]
    for _ in labels:
        changed=[]
        for _ in range(read()):
            i,b,k=read(),read(),read()
            changed.append((i,b,[(read(),read()) for _ in range(k)]))
        rows.append(changed)
    assert at==len(raw)
    for seed in (0,1,2):
        digits=[(i+seed)%2 for i in range(128)]
        def decode(d):
            x=origin.copy()
            for i,v in zip(pivots,d,strict=True):x[i]=(x[i]+v)%2
            return x
        x=decode(digits)
        for label,program in enumerate(rows):
            child=digits.copy()
            for i,b,terms in program:child[i]=(digits[i]+b+sum(v*digits[j] for j,v in terms))%2
            assert decode(child)==g.successor(x,label)
    invalid=deepcopy(proof);invalid["rooted_program"]=invalid["rooted_program"][:-2]
    invalid["program_digest"]=program_digest(invalid)
    assert not validate_certificate(invalid)


def test_sparse_return_receipt_exact_label_coverage():
    from test_affine_packed import _report
    from multigpubfs.affine_packed import execution_evidence
    p=compile_rooted_sparse_certificate(translation_box(4))
    report=_report(p)
    for rank in report['segment_memory_by_rank']:
        rank['banks']=1
        rank['return_radius_history']=dict(retired_rows=7,all_time_distinct_rows=20,certificate=dict(
          model='positive-return-packed-sparse-ring-v1', packed_program_digest=p['program_digest'],
          radius=1,per_distinct_label_bounds=[1]*4))
    assert execution_evidence(report,p) is not None
    c=report['segment_memory_by_rank'][0]['return_radius_history']['certificate']
    c['per_distinct_label_bounds']=[1]*3
    assert execution_evidence(report,p) is None
    c['per_distinct_label_bounds']=[1]*4;c['packed_program_digest']='a'*64
    assert execution_evidence(report,p) is None
