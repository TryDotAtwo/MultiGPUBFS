import ctypes as ct
from types import SimpleNamespace
import pytest
from multigpubfs.ternary_layer_cost import FIELDS,validate_phase_rows
from multigpubfs.graded_permutation_native import native_call
from multigpubfs import _topspin


def payload():
    req=dict(ternary_permutation=True,n=3,start_tokens=[0,1,2],rotation_moves=[[1,0,2]],
             ternary_sparse_entries=5,ternary_sparse_rank=0,ternary_sparse_headroom=0,ternary_sparse_id_bytes=4,
             devices=[0],owner_word_ends=[1],rank_domain=6)
    row=dict.fromkeys(FIELDS,0)
    row.update(total_ns=1500,prepare_ns=100,sample_ns=10,pull_ns=1000,pull_words=1,
               pull_neutral=5,previous=0,current=1,following=2,pull_owners=1,pull_mask_lo=1)
    return req,row


def flatten(row):
    return [0]*len(FIELDS)+[row[k] for k in FIELDS]


def test_dynamic_phase_abi_and_native_commit_binding():
    req,row=payload()
    def old(*_):raise AssertionError("old ABI selected")
    def cost(*a):
        commits,modes,budget,stop,phases=a[-5:]
        assert budget==2**64-1 and len(phases)==8*len(FIELDS)
        layers=a[7];layers[0]=1;layers[1]=2
        result=ct.cast(a[12],ct.POINTER(_topspin._Result)).contents
        result.layer_count=2;result.states=3;result.wall_ns=3000;result.status=1
        result.terminal_count=result.penultimate_count=2**32-1
        commits[0]=100;commits[1]=2300;modes[1]=1
        ct.cast(stop,ct.POINTER(ct.c_uint32))[0]=1
        stats=a[-10];actual=a[-11]
        stats[1]=1;stats[5]=5;actual[0]=5
        for i,v in enumerate(flatten(row)):phases[i]=v
        return 0
    lib=SimpleNamespace(mgbfs_ternary_permutation_pull_v1=lambda:1,mgbfs_ternary_permutation_traverse_v1=old,
        mgbfs_ternary_permutation_clock_v1=lambda:1,mgbfs_ternary_permutation_traverse_clock_v1=old,
        mgbfs_ternary_permutation_cost_v1=lambda:len(FIELDS),mgbfs_ternary_permutation_traverse_cost_v1=cost)
    out=native_call(req,lib,_topspin._Result,_topspin._Cancel,8,8)
    assert out["ternary_layer_phase_costs"]==[row]
    assert out["layer_commit_modes"]==[0,1]
    assert out["ternary_sparse"]["actual_entries"]==5


@pytest.mark.parametrize("key,value",[("total_ns",5000),("pull_ns",2000),("current",2),("following",3),
    ("pull_words",0),("pull_neutral",4),("push_edges",1),("push_owners",1),("pull_mask_lo",2),
    ("snapshot_payload_bytes",1),("source_scan_words",1),("prepare_words",1),("decision",2)])
def test_phase_receipt_rejects_unobserved_work(key,value):
    req,row=payload();row[key]=value
    with pytest.raises(RuntimeError,match="TERNARY_PHASE_COST_RECEIPT"):
        validate_phase_rows(flatten(row),[1,2],[100,2300],[0,1],req,dict(actual_entries=5))


def test_mixed_owner_masks_and_compression_payload():
    req,_=payload()
    req.update(owner_word_ends=[1,1,4],rank_domain=73,rotation_moves=[[1,0,2]],
               ternary_sparse_id_bytes=8)
    # Synthetic receipt arithmetic only; actual graph size is supplied
    # by separately verified request. Zero-owner interval is excluded.
    row=dict.fromkeys(FIELDS,0)
    row.update(total_ns=100,prepare_ns=10,push_ns=20,clear_ns=10,pull_ns=30,
               prepare_words=1,snapshot_payload_bytes=20,source_scan_words=3,push_edges=1,
               pull_words=3,pull_neutral=53,previous=0,current=1,following=1,
               push_owners=1,pull_owners=1,push_mask_lo=1,pull_mask_lo=4,scan_mask_lo=4)
    assert validate_phase_rows(flatten(row),[1,1],[0,1000],[0,47],req,
           dict(actual_entries_by_rank=[4,0,0]))==[row]
    row["scan_mask_lo"]=2
    with pytest.raises(RuntimeError,match="TERNARY_PHASE_COST_RECEIPT"):
        validate_phase_rows(flatten(row),[1,1],[0,1000],[0,47],req,
           dict(actual_entries_by_rank=[4,0,0]))

def test_empirical_range_is_recomputed_from_preceding_actual_rows():
    # Synthetic arithmetic fixture for the receipt verifier, not a claim
    # of any measured GPU timings. The source counts are the contract.
    req,_=payload();req.update(rank_domain=1000,owner_word_ends=[50],ternary_sparse_entries=100)
    sizes=[1,20,30,10,20,30,25,15,22,18]
    modes=[0,2,2,2,2,1,18,1,18,2]
    durations=[0,60,100,300,200,1000,400,900,400,200]
    commits=[0]
    flat=[0]*len(FIELDS);rows=[]
    for i,m in enumerate(modes[1:],1):
        p=sizes[i-2] if i>=2 else 0;f=sizes[i-1];g=sizes[i]
        r=dict.fromkeys(FIELDS,0);r.update(total_ns=durations[i],previous=p,current=f,following=g)
        if m&2:
            r.update(push_owners=1,push_mask_lo=1,push_edges=f,clear_previous=p)
            if m&16:r["prepare_words"]=50
        else:r.update(pull_owners=1,pull_mask_lo=1,pull_words=50,pull_neutral=1000-p-f)
        if i==len(modes)-1:r.update(decision=1,push_lo=100,push_hi=300,pull_lo=900,pull_hi=1000)
        rows.append(r);flat.extend(r[k] for k in FIELDS);commits.append(commits[-1]+durations[i]+100)
    out=validate_phase_rows(flat,sizes,commits,modes,req,dict(actual_entries=100),sample_capacity=1)
    assert out[-1]["decision"]==1
    flat[-len(FIELDS)+FIELDS.index("push_hi")]=299
    with pytest.raises(RuntimeError,match="TERNARY_PHASE_COST_RECEIPT"):
        validate_phase_rows(flat,sizes,commits,modes,req,dict(actual_entries=100),sample_capacity=1)
