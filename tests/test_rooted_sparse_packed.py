from struct import unpack_from
from multigpubfs import GraphDefinition
from multigpubfs.rooted_sparse_packed import compile_rooted_sparse_certificate,compact_shape,synchronize_rooted_sparse_certificate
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


def test_product_coset_retirement_receipt_requires_compact_single_cover():
    from test_affine_packed import _report, _proof
    from multigpubfs.affine_packed import execution_evidence
    p=compile_rooted_sparse_certificate(translation_box(4))
    def report_for(p):
        report=_report(p)
        for rank in report['segment_memory_by_rank']:
            rank['banks']=1
            rank['future_history']=dict(retired_rows=7,all_time_distinct_rows=20,retired_rows_all_methods=7,
                route_labels=None,cost=dict(model='packed-product-coset-v1',packed_program_digest=p['program_digest'],
                image_retired_rows=7,image_retired_pages=2,completed_pages=3,cover_generation=2,
                cover_earliest_depth=1,cover_shape=[p['rank_digits']+1,1,p['prime']],cover_informative=True,cover_branches=1))
        return report
    report=report_for(p)
    assert execution_evidence(report,p) is not None
    report['segment_memory_by_rank'][0]['future_history']['cost']['cover_branches']=2
    assert execution_evidence(report,p) is None
    report=report_for(p);report['segment_memory_by_rank'][0]['future_history']['cost']['packed_program_digest']='x'*64
    assert execution_evidence(report,p) is None
    _,old=_proof()
    assert execution_evidence(report_for(old),old) is None
    union=report_for(p)
    for rank in union['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-product-coset-union-v1',union_steps=1,
             cover_branches=4,union_payload_bytes=1234)
    assert execution_evidence(union,p) is not None
    union['segment_memory_by_rank'][0]['future_history']['cost']['cover_branches']=5
    assert execution_evidence(union,p) is None
    stream=report_for(p)
    for rank in stream['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-stream-homogeneous-span-v1',stream_attempts=1)
    assert execution_evidence(stream,p) is not None
    stream['segment_memory_by_rank'][0]['future_history']['cost']['stream_attempts']=0
    assert execution_evidence(stream,p) is None
    correlated=report_for(p)
    for rank in correlated['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-stream-homogeneous-union-v1',stream_attempts=1,
            union_steps=2,stream_union_steps=1,stream_union_local_labels=3,stream_union_dense_labels=1,cover_branches=4,union_payload_bytes=1234)
    assert execution_evidence(correlated,p) is not None
    correlated['segment_memory_by_rank'][0]['future_history']['cost']['stream_union_steps']=2
    assert execution_evidence(correlated,p) is None
    direct=report_for(p)
    for rank in direct['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-local-homogeneous-union-v1',union_steps=1,
            local_union_steps=1,local_union_attempts=1,local_union_max_changed=1,local_union_labels=4,local_union_scratch_bytes=1234,
            cover_branches=4,union_payload_bytes=1234)
    assert execution_evidence(direct,p) is not None
    direct['segment_memory_by_rank'][0]['future_history']['cost']['local_union_max_changed']=2
    assert execution_evidence(direct,p) is None
    rooted=report_for(p)
    for rank in rooted['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-root-homogeneous-span-v1',packed_root_attempts=1,packed_root_growth=2,packed_root_columns=3)
    assert execution_evidence(rooted,p) is not None
    for rank in rooted['segment_memory_by_rank']:
        rank['future_history']['cost'].update(model='packed-root-homogeneous-union-v1',packed_root_union_steps=1,
            stream_union_local_labels=0,stream_union_dense_labels=4,union_steps=2,cover_branches=3,union_payload_bytes=1234)
    assert execution_evidence(rooted,p) is not None
    rooted['segment_memory_by_rank'][0]['future_history']['cost']['stream_union_dense_labels']=3
    assert execution_evidence(rooted,p) is None


def synchrony_graph(groups=3,copies=3,q=5,columns=1):
    # Every physical row varies, but copies have different physical roots.
    # Arbitrary labelled linear update uses different physical inputs in a
    # class; only the rooted affine deviations agree.
    r=groups*copies;n=r+1;root=[(i+2*j)%q for i in range(r) for j in range(columns)]+[1]*columns
    moves=[]
    for group in range(groups):
        a=[int(i==j) for i in range(n) for j in range(n)]
        for copy in range(copies):a[(group*copies+copy)*n+n-1]=1
        moves.append((a,q))
    if columns==1 and groups>1:
        for group in range(groups):
            a=[int(i==j) for i in range(n) for j in range(n)]
            source=(group+1)%groups
            for copy in range(copies):
                row=group*copies+copy;src=source*copies+(copy+1)%copies
                a[row*n+src]=1;a[row*n+n-1]=(1-root[src])%q
            moves.append((a,q))
    return GraphDefinition.matrix(n,columns,moves,root)


def _decode_synchrony(proof):
    from struct import unpack_from
    raw=bytes.fromhex(proof['rooted_program']);at=0;r=proof['rank_digits'];w=proof['original_elements'];q=proof['prime']
    def read():
        nonlocal at
        v=unpack_from('<I',raw,at)[0];at+=4;return v
    root=[read() for _ in range(w)];mapping=[read() for _ in range(w)]
    programs=[]
    for _ in proof['original_generators']:
        rows=[]
        for _ in range(read()):
            i,b,k=read(),read(),read();rows.append((i,b,[(read(),read()) for _ in range(k)]))
        programs.append(rows)
    assert at==len(raw)
    def decode(z):return [(x+(z[b] if b<r else 0))%q for x,b in zip(root,mapping)]
    def step(z,label):
        out=list(z)
        for i,b,terms in programs[label]:out[i]=(z[i]+b+sum(a*z[j] for j,a in terms))%q
        return out
    return decode,step,mapping


def test_root_relative_synchrony_exact_label_actions_and_geometry():
    from itertools import product
    from multigpubfs.affine_packed import native_program_geometry
    for q in range(2,8):
        for columns in (1,2):
            g=synchrony_graph(3,3,q,columns)
            plain=compile_rooted_sparse_certificate(g)
            p=compile_rooted_sparse_certificate(g,synchronize=True)
            assert synchronize_rooted_sparse_certificate(plain)==p
            assert p['schema']==3 and p['rank_digits']==3 and p['rank_digits']<plain['rank_digits']
            assert validate_certificate(p)
            decode,step,mapping=_decode_synchrony(p)
            assert decode([0]*3)==list(g.start)
            assert len(set(mapping))==4
            for z in product(range(q),repeat=3):
                for label in range(g.generator_count):assert decode(step(z,label))==g.successor(decode(z),label)
            shape=native_program_geometry(p,shared_output=True,allow_sparse_rows=True)
            assert shape['decode_nnz']==9*columns
            assert shape['native_program_bytes']<native_program_geometry(plain,shared_output=True,allow_sparse_rows=True)['native_program_bytes']
    independent=translation_box(8)
    assert compile_rooted_sparse_certificate(independent,synchronize=True) is None
    assert synchronize_rooted_sparse_certificate(compile_rooted_sparse_certificate(independent)) is None


def test_synchrony_wire_rejects_noncanonical_class_mapping():
    from struct import pack_into
    p=compile_rooted_sparse_certificate(synchrony_graph(),synchronize=True)
    raw=bytearray.fromhex(p['rooted_program']);pack_into('<I',raw,p['original_elements']*4,1)
    bad=deepcopy(p);bad['rooted_program']=raw.hex();bad['program_digest']=program_digest(bad)
    assert not validate_certificate(bad)


def test_synchrony_zero_class_cancellation():
    g=GraphDefinition.matrix(4,1,[([1,0,0,1,0,1,0,1,0,0,1,0,0,0,0,1],5),
        ([1,0,0,0,0,1,0,0,1,-1,1,1,0,0,0,1],5)],[0,1,2,1])
    plain=compile_rooted_sparse_certificate(g);p=compile_rooted_sparse_certificate(g,synchronize=True)
    assert synchronize_rooted_sparse_certificate(plain)==p
    assert plain['rank_digits']==3 and p['rank_digits']==1
    decode,step,mapping=_decode_synchrony(p);assert mapping==[0,0,1,1]
    for z in range(5):
        for label in range(g.generator_count):assert decode(step([z],label))==g.successor(decode([z]),label)


def test_row_cache_refusal_keeps_exact_direct_program(monkeypatch):
    from multigpubfs.structural_storage import ProofStorage,ProofStorageExceeded
    import random
    rng=random.Random(247)
    q=7;n=48
    graph=GraphDefinition.matrix(n,1,[(list(rng.randrange(q) for _ in range(n*n)),q)
                                      for _ in range(2)],[rng.randrange(q) for _ in range(n)])
    expected=compile_rooted_sparse_certificate(graph)
    # The original wire and closure fit; the optional dense-like row
    # cache does not. Derive the lease from mandatory proof geometry.
    wire=len(expected["rooted_program"])//2
    limit=4*wire+n*n*ProofStorage.pointer
    monkeypatch.setattr("multigpubfs.structural_storage.inventory",
                       lambda:{"available_bytes":limit})
    orig=ProofStorage.fits;declined=[]
    def track(self,size):
        try:return orig(self,size)
        except ProofStorageExceeded:declined.append(size);raise
    monkeypatch.setattr(ProofStorage,"fits",track)
    actual=compile_rooted_sparse_certificate(graph)
    assert declined and actual==expected


def test_arbitrary_mixed_column_programs_match_every_label():
    from multigpubfs.rooted_crt_coordinates import _chart
    import random
    rng=random.Random(13);certified=0
    for case in range(120):
        q=rng.randrange(2,13);n=rng.randrange(1,6);c=rng.randrange(1,4)
        graph=GraphDefinition.matrix(n,c,[(list(rng.randrange(-q,q) for _ in range(n*n)),q)
                  for _ in range(3)],[rng.randrange(q) for _ in range(n*c)])
        for sync in (False,True):
            proof=compile_rooted_sparse_certificate(graph,synchronize=sync)
            if proof is None:continue
            certified+=1
            _,r,origin,mapping,labels=_chart(proof)
            def decode(z):
                return [(v+(z[j] if j<r else 0))%q for v,j in zip(origin,mapping)]
            for _ in range(3):
                z=[rng.randrange(q) for _ in range(r)]
                for g,label in enumerate(labels):
                    y=z.copy()
                    for i,b,terms in label:y[i]=(z[i]+b+sum(a*z[j] for j,a in terms))%q
                    assert decode(y)==graph.successor(decode(z),g)
    assert certified>=120
