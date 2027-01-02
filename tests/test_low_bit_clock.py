import ctypes as ct
from types import SimpleNamespace
import pytest
from multigpubfs import _topspin
from multigpubfs.graded_permutation_native import native_call


def fixture(kind,*,finite=False):
    if kind=="lifted_tuple_grade":
        from multigpubfs import GraphDefinition
        import time
        g=GraphDefinition.permutation([[1,2,0,3],[3,0,2,1]],list(range(4)))
        req=_topspin.lifted_tuple_grade_capacity_request(g,None,{"lifted_tuple_grade_pull_v1":True},{},[0],
            [dict(free_bytes=1<<30)],deadline=time.monotonic()+10,witnessed_capacity_stop=True)
    elif kind=="ternary_permutation":
        req=dict(ternary_permutation=True,n=3,start_tokens=[0,1,2],rotation_moves=[[1,0,2]],
                 ternary_sparse_entries=5,ternary_sparse_rank=0,ternary_sparse_headroom=0,
                 ternary_sparse_id_bytes=4)
    elif kind=="graded_affine":
        req=dict(graded_affine=True,n=1,affine_modulus=3,affine_period=3,affine_divisors=[1],
                 affine_coefficients=[1],affine_witnesses=[2**32-1],rotation_moves=[[1,1]])
    elif kind=="rolling_graded_affine":req=dict(graded_affine=True,rolling_graded=True,rolling_history=2,n=2,affine_modulus=4,affine_period=4,affine_divisors=[1,1],affine_coefficients=[1,0],affine_witnesses=[0,7],rotation_moves=[[1,0,1,1,1,0]])
    elif kind=="rolling_graded_permutation":req=dict(graded_permutation=True,rolling_graded=True,rolling_history=2,n=4,rotation_moves=[[1,2,3,0],[1,0,2,3]])
    else:req=dict(graded_permutation=True,n=3,rotation_moves=[[1,0,2]])
    return dict(req,devices=[0],owner_word_ends=[1],low_bit_bounded_finite=finite)


@pytest.mark.parametrize("kind",["graded_permutation","graded_affine","ternary_permutation","rolling_graded_permutation","rolling_graded_affine","lifted_tuple_grade"])
@pytest.mark.parametrize("finite",[False,True])
def test_commit_clock_and_native_budget_identity(kind,finite):
    req=fixture(kind,finite=finite);captured={}
    # Pilot soft deadline alone must not alter an unbounded production
    # mode. Original finite production identity survives pilot override.
    import time
    req["pilot_soft_deadline"]=time.monotonic()+100
    def old(*_):raise AssertionError("old ABI selected")
    def timed(*a):
        if kind.startswith("rolling_graded_") or kind=="lifted_tuple_grade":
            assert a[-1]==(1 if kind=="lifted_tuple_grade" else 2);commits,modes,budget,stop=a[-5:-1]
        else:commits,modes,budget,stop=a[-4:]
        captured["budget"]=budget
        pos=15 if kind=="lifted_tuple_grade" else 8 if kind in ("graded_affine","rolling_graded_affine") else 4 if kind=="ternary_permutation" else 3
        layers=a[pos+3];layers[0]=1;layers[1]=2
        result=ct.cast(a[pos+8],ct.POINTER(_topspin._Result)).contents
        result.layer_count=2;result.states=3;result.wall_ns=3000;result.status=1
        result.terminal_count=result.penultimate_count=2**32-1
        commits[0]=100;commits[1]=2300;modes[1]=1;ct.cast(stop,ct.POINTER(ct.c_uint32))[0]=2 if finite else 1
        if kind=="ternary_permutation":
            stats=a[-9];actual=a[-10]
            stats[1]=1;stats[5]=5
            actual[0]=0 if finite else 5
        return 0
    prefix="mgbfs_"+kind
    lib=SimpleNamespace(**{prefix+"_pull_v1":lambda:1,prefix+"_traverse_v1":timed if kind.startswith("rolling_graded_") or kind=="lifted_tuple_grade" else old,
                           prefix+"_clock_v1":lambda:1,prefix+"_traverse_clock_v1":timed})
    out=native_call(req,lib,_topspin._Result,_topspin._Cancel,8,8)
    assert out["layer_committed_seconds"]==[1e-7,2.3e-6]
    assert out["layer_commit_modes"]==[0,1]
    assert out["layer_commit_clock"]=="NATIVE_STEADY_INCLUDING_PRIOR_ID_EXTRACTION"
    assert (captured["budget"]!=2**64-1)==finite
    assert out["low_bit_scan_budget"]["stop"]==("OBSERVED_CHUNK_DEFERRED" if finite else "EXPIRED_OR_CANCELLED")
    assert out["low_bit_scan_budget"]["sparse_deferred"]==(finite and kind=="ternary_permutation")

@pytest.mark.parametrize("bad",["time","mode","stop"])
def test_clock_receipt_rejects_unproved_commit(bad):
    req=fixture("graded_permutation")
    def wrong(*a):
        commits,modes,budget,stop=a[-4:]
        layers=a[6];layers[0]=1;layers[1]=1
        result=ct.cast(a[11],ct.POINTER(_topspin._Result)).contents
        result.layer_count=2;result.states=2;result.wall_ns=200
        result.terminal_count=result.penultimate_count=2**32-1
        commits[0]=10;commits[1]=300 if bad=="time" else 100
        modes[1]=2 if bad=="mode" else 1
        ct.cast(stop,ct.POINTER(ct.c_uint32))[0]=2 if bad=="stop" else 0
        return 0
    lib=SimpleNamespace(mgbfs_graded_permutation_pull_v1=lambda:1,
        mgbfs_graded_permutation_traverse_v1=wrong,mgbfs_graded_permutation_clock_v1=lambda:1,
        mgbfs_graded_permutation_traverse_clock_v1=wrong)
    with pytest.raises(RuntimeError,match="LOW_BIT_NATIVE_COMMIT_"):
        native_call(req,lib,_topspin._Result,_topspin._Cancel,8,8)
