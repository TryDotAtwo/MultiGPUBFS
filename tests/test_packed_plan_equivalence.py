from copy import deepcopy
from dataclasses import replace
from itertools import product
from random import Random
from time import monotonic

from multigpubfs.affine_packed import (PACKED_ROOTED_SPARSE_ABI,PACKED_IDEAL_ABI,PACKED_RESIDUE_ABI,
    PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,PACKED_WIDE_PAYLOAD_ABI,PACKED_AFFINE_STRUCTURAL_ABI,
    PACKED_MAX_KEY_BYTES,native_program_geometry,program_digest)
from multigpubfs.memory_admission import automatic_packed_affine_hash
from multigpubfs.packed_plan_equivalence import _output_rows,_negative_inverse,exact_schema_one_alias
from multigpubfs.structural_storage import ProofStorage
from test_affine_packed import _features
from test_rooted_flat_module import flat_row_correlation_graph


def fixture():
    graph=flat_row_correlation_graph(7,8)
    caps=dict(_features(),**{v:True for v in (PACKED_ROOTED_SPARSE_ABI,PACKED_IDEAL_ABI,PACKED_RESIDUE_ABI,
        PACKED_SHARED_OUTPUT_ABI,PACKED_SPARSE_ROWS_ABI,PACKED_WIDE_PAYLOAD_ABI,PACKED_AFFINE_STRUCTURAL_ABI)})
    caps[PACKED_MAX_KEY_BYTES]=1024
    inv=[dict(device=0,free_bytes=4<<30,total_bytes=4<<30,additional_reserve_bytes=2<<30)]
    a,b=(automatic_packed_affine_hash(graph,"maxmemory",caps,{}, {},lambda:inv,adapter=x)
         for x in ("matrix","matrix-structural"))
    assert a and b
    p=a.recipe.certificate
    geo=native_program_geometry(p,shared_output=True,reduced=a.recipe.reduced,allow_sparse_rows=a.recipe.sparse_rows)
    e={"geometry":{"ranks":[dict(history_layers=1,generator_bytes=geo["native_generator_bytes"])]}}
    return a,b,e,caps


def resign(p):
    p["program_digest"]=program_digest(p)
    return p


def test_alias_composes_actual_decoder_and_checks_all_labels_and_worker_options():
    a,b,e,caps=fixture();p=a.recipe.certificate;q=b.recipe.certificate
    assert list(_output_rows(p,lambda:None))==list(_output_rows(q,lambda:None))
    result=exact_schema_one_alias(b,q,a,p,e,caps,None,2)
    assert result["history_nonclosure"]["witness"]=="MISSING_INVERSE_TRANSLATION"
    assert result["admission"]=="NOT_ACQUIRED" and result["comparison_scope"]=="CAPACITY_ONLY"
    changes=["source_graph_digest","move_delta","move_linear","decode_constant","labels","bits","geometry","history","worker","layout","deadline"]
    for change in changes:
        candidate=b;proof=deepcopy(q);evidence=deepcopy(e);deadline=None
        if change=="source_graph_digest":proof["source_graph_digest"]="a"*64
        if change=="move_delta":proof["move_deltas"][0][0]=(proof["move_deltas"][0][0]+1)%7
        if change=="move_linear":proof["move_linear"][0][0][0]=(proof["move_linear"][0][0][0]+1)%7
        if change=="decode_constant":
            at=proof["source_metadata"][5]
            proof["source_metadata"][at+4]=(proof["source_metadata"][at+4]+1)%7
        if change=="labels":proof["original_generators"][0]="changed"
        if change=="bits":proof["digit_bits"]+=1
        if change=="geometry":evidence["geometry"]["ranks"][0]["generator_bytes"]+=1
        if change=="history":evidence["geometry"]["ranks"][0]["history_layers"]=3
        if change=="worker":candidate=replace(b,memory=replace(b.memory,workers=replace(b.memory.workers,hash_full_history="1")))
        if change=="layout":candidate=replace(b,recipe=replace(b.recipe,sparse_rows=not b.recipe.sparse_rows))
        if change=="deadline":deadline=monotonic()-1
        assert exact_schema_one_alias(candidate,resign(proof),a,p,evidence,caps,deadline,2) is None,change


def test_nonclosure_witness_matches_small_independent_oracle():
    rng=Random(61)
    for modulus in (2,3,4,6,8):
        for _ in range(30):
            r=2;g=rng.randrange(1,5);states=list(product(range(modulus),repeat=r))
            matrices=[[[rng.randrange(modulus) for _ in range(r)] for _ in range(r)] for _ in range(g)]
            biases=[[rng.randrange(modulus) for _ in range(r)] for _ in range(g)]
            # Independent exact finite action composition on every input.
            def action(m,b,x):return tuple((sum(a*t for a,t in zip(row,x))+h)%modulus for row,h in zip(m,b))
            functions=[tuple(action(m,b,x) for x in states) for m,b in zip(matrices,biases)]
            index={x:i for i,x in enumerate(states)}
            missing=[i for i,f in enumerate(functions) if all(tuple(f[index[y]] for y in h)!=tuple(states) for h in functions)]
            proof=dict(prime=modulus,rank_digits=r,move_linear=matrices,move_deltas=biases)
            witness=_negative_inverse(proof,ProofStorage(None))
            assert bool(witness)==bool(missing)
            if witness:assert witness["label"] in missing


def test_inverse_closed_maps_never_get_one_bank_alias():
    # Exact inverse labels with one-bank receipt caused by a hypothetical
    # resource/explicit policy choice must NOT be equated to other plans.
    a,b,e,caps=fixture();p=deepcopy(a.recipe.certificate);q=deepcopy(b.recipe.certificate)
    for proof in (p,q):
        # Construct full identity maps, logically inverse closed.
        r=proof["rank_digits"]
        proof["move_linear"]=[[[int(i==j) for j in range(r)] for i in range(r)] for _ in proof["move_linear"]]
        proof["move_deltas"]=[[0]*r for _ in proof["move_deltas"]]
        resign(proof)
    assert exact_schema_one_alias(b,q,a,p,e,caps,None,2) is None
