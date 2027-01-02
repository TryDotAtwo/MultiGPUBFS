import pytest
from multigpubfs.graded_layer_cost import FIELDS,validate_phase_rows
from multigpubfs.graded_plane_push import validate_compact_receipt


def _row(**kw):
    r=dict.fromkeys(FIELDS,0);r.update(kw);return r


def _fixture():
    # Synthetic timing evidence for the arithmetic verifier only.
    # No GPU measurement is claimed.
    req=dict(owner_word_ends=[32],rank_domain=2000,n=3,
             rotation_moves=[[1,0,2],[0,2,1]],graded_push_core=[0],
             graded_push_snapshot=[128],graded_push_auxiliary=[128])
    sizes=[1,10,600,20,300];modes=[0,2,2,1,1];commits=[0,1000,12000,13000,14000]
    owners=[[0,0,0,1],[2,0,1,10],[3,1,10,600],[1,10,600,20],[1,600,20,300]]
    receipt=validate_compact_receipt(req,[0],[128],1,[x for row in owners for x in row],
                                    sizes,modes,3,sum(sizes),False,0)
    rows=[
        _row(total_ns=500,push_ns=300,old=0,current=1,following=10,mode=2,kind=2,
             source_scan_words=32,push_edges=2),
        _row(total_ns=10000,push_ns=8000,prepare_ns=1000,old=1,current=10,following=600,mode=2,kind=3,
             copied_old_words=32,source_scan_words=32,push_edges=20),
        _row(total_ns=100,pull_ns=80,old=10,current=600,following=20,mode=1,pull_words=32,pull_neutral=990),
        _row(total_ns=100,pull_ns=80,old=600,current=20,following=300,mode=1,pull_words=32,pull_neutral=400,
             decision=1,push_lo=10000,push_hi=20000,pull_lo=20,pull_hi=100),
    ]
    flat=[0]*len(FIELDS)+[row[k] for row in rows for k in FIELDS]
    return req,sizes,commits,modes,receipt,rows,flat


def test_same_invocation_scaled_envelope_can_choose_pull():
    req,layers,commits,modes,receipt,rows,flat=_fixture()
    assert validate_phase_rows(flat,layers,commits,modes,req,receipt,15000,1)==rows


@pytest.mark.parametrize("key,value",[("total_ns",1001),("pull_ns",200),("old",599),("following",301),
    ("pull_neutral",399),("source_scan_words",1),("push_lo",9999),("decision",0),
    ("prepare_mask_lo",1),("kind",2),("snapshot_payload_bytes",1),("prepare_failed",2)])
def test_receipt_rejects_false_phase_work_or_prediction(key,value):
    req,layers,commits,modes,receipt,rows,flat=_fixture()
    flat[-len(FIELDS)+FIELDS.index(key)]=value
    with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
        validate_phase_rows(flat,layers,commits,modes,req,receipt,15000,1)


def test_real_owner_geometry_includes_snapshots_and_mixed_phases():
    req=dict(owner_word_ends=[32,64],rank_domain=4096,n=3,
        rotation_moves=[[1,0,2],[0,2,1]],graded_push_core=[64,64],
        graded_push_snapshot=[0,0],graded_push_auxiliary=[24,0])
    layers=[1,10,20,10];modes=[0,2,6,3];commits=[0,1000,2000,3000]
    # At layer2 the root old member lives on owner0: EF compression
    # hits exactly one old state, owner1 has zero old. Layer3 old target
    # memberships on both ranks; owner0 candidate refuses compression.
    # Use separate valid fixture just for mixed zero-old/full owner work.
    req["graded_push_auxiliary"]=[128,0]
    rows=[[[0,0,0,1],[0,0,0,0]],
          [[2,0,1,5],[2,0,0,5]],
          [[3,1,5,10],[2,0,5,10]],
          [[3,5,10,5],[1,5,10,5]]]
    modes=[0,2,2,3]
    receipt=validate_compact_receipt(req,[64,64],[128,0],1,
        [x for layer in rows for rank in layer for x in rank],layers,modes,3,sum(layers),False,0)
    phase=[
        _row(total_ns=100,push_ns=40,old=0,current=1,following=10,mode=2,source_scan_words=32,push_edges=2),
        _row(total_ns=100,push_ns=40,old=1,current=10,following=20,mode=2,source_scan_words=64,push_edges=20,copied_old_words=32),
        _row(total_ns=100,push_ns=30,pull_ns=40,old=10,current=20,following=10,mode=3,source_scan_words=64,push_edges=40,
             copied_old_words=32,pull_words=32,pull_neutral=1019)]
    flat=[0]*len(FIELDS)+[row[k] for row in phase for k in FIELDS]
    assert validate_phase_rows(flat,layers,commits,modes,req,receipt,4000,1)==phase


def test_completed_but_discarded_snapshot_cost_is_not_erased():
    from multigpubfs.graded_plane_push import compact_geometry_bytes
    req=dict(owner_word_ends=[64,128],rank_domain=8192,n=3,
        rotation_moves=[[1,0,2],[0,2,1]],graded_push_core=[64,64],
        graded_push_snapshot=[0,0],graded_push_auxiliary=[64,64])
    layers=[1,10,20,10];modes=[0,2,6,1];commits=[0,1000,2000,3000]
    owners=[[[0,0,0,1],[0,0,0,0]],
            [[2,0,1,5],[2,0,0,5]],
            [[4,1,5,10],[2,0,5,10]],
            [[1,5,10,5],[1,5,10,5]]]
    receipt=validate_compact_receipt(req,[64,64],[64,64],1,
      [x for layer in owners for rank in layer for x in rank],layers,modes,3,sum(layers),False,0)
    rows=[
      _row(total_ns=100,push_ns=40,old=0,current=1,following=10,mode=2,source_scan_words=64,push_edges=2),
      _row(total_ns=200,prepare_ns=60,push_ns=40,clear_ns=40,old=1,current=10,following=20,mode=6,
           source_scan_words=128,push_edges=20,prepare_mask_lo=1,prepare_words=128,
           snapshot_payload_bytes=compact_geometry_bytes(2048,1),clear_old=1),
      _row(total_ns=200,prepare_ns=90,pull_ns=80,old=10,current=20,following=10,mode=1,
           pull_words=128,pull_neutral=4086,prepare_mask_lo=1,prepare_words=128,
           snapshot_payload_bytes=compact_geometry_bytes(2048,5),prepare_failed=1)]
    flat=[0]*len(FIELDS)+[row[k] for row in rows for k in FIELDS]
    assert validate_phase_rows(flat,layers,commits,modes,req,receipt,4000,1)==rows
    flat[-len(FIELDS)+FIELDS.index("prepare_failed")]=0
    with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
        validate_phase_rows(flat,layers,commits,modes,req,receipt,4000,1)


def test_rolling_snapshot_only_retires_reused_age_but_all_ages_block():
    # Independent synthetic receipt: history two, radix three, 20 slots
    # per word. Layer 2 has an old blocker but no reused age.
    req=dict(owner_word_ends=[100],rank_domain=4000,rolling_history=2,rolling_slots=20,
        lifted_tuple_grade=True,lifted_period=2,lifted_labels=2,
        graded_push_core=[0],graded_push_snapshot=[400],graded_push_auxiliary=[400])
    layers=[1,10,20,15,30,40];modes=[0,2,2,2,2,2];commits=[0,1000,2000,3000,4000,5000]
    owners=[[0,0,0,1],[2,0,1,10],[2,1,10,20],[2,10,20,15],[3,21,15,30],[3,25,30,40]]
    flat=[x for row in owners for x in row]
    receipt=validate_compact_receipt(req,[0],[400],1,flat,layers,modes,3,sum(layers),False,0)
    rows=[_row(total_ns=100,push_ns=40,old=p,current=f,following=g,mode=2,kind=k,
        source_scan_words=100,push_edges=2*f,copied_old_words=100 if k==3 else 0,
        clear_old=layers[i-4] if i>=4 else 0) for i,(k,p,f,g) in enumerate(owners[1:],1)]
    phases=[0]*len(FIELDS)+[row[k] for row in rows for k in FIELDS]
    assert validate_phase_rows(phases,layers,commits,modes,req,receipt,6000,1)==rows
    flat[4*4+1]=20 # false total old count omits root
    with pytest.raises(RuntimeError,match="GRADED_COMPACT_PUSH_RECEIPT"):
        validate_compact_receipt(req,[0],[400],1,flat,layers,modes,3,sum(layers),False,0)
    phases[4*len(FIELDS)+FIELDS.index("clear_old")]=21 # wrong retirement of all old ages
    with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
        validate_phase_rows(phases,layers,commits,modes,req,receipt,6000,1)


def test_multi_age_phase_cost_override_and_unknown_support():
    from multigpubfs.graded_layer_cost import _rolling_bounds
    req=dict(owner_word_ends=[50],rank_domain=2000,rolling_history=2,rolling_slots=20,
        lifted_tuple_grade=True,lifted_period=2,lifted_labels=2,
        graded_push_core=[0],graded_push_snapshot=[200],graded_push_auxiliary=[200])
    layers=[1,10,20,30,40,30,10];modes=[0,2,2,2,2,1,1]
    commits=[0,1000,2000,3000,14000,15000,16000]
    owners=[[0,0,0,1],[2,0,1,10],[2,1,10,20],[2,10,20,30],[3,21,30,40],[1,40,40,30],[1,60,30,10]]
    receipt=validate_compact_receipt(req,[0],[200],1,[v for row in owners for v in row],layers,modes,3,sum(layers),False,0)
    rows=[
        _row(total_ns=100,push_ns=50,old=0,current=1,following=10,mode=2,kind=2,source_scan_words=50,push_edges=2),
        _row(total_ns=100,push_ns=50,old=1,current=10,following=20,mode=2,kind=2,source_scan_words=50,push_edges=20),
        _row(total_ns=100,push_ns=50,old=10,current=20,following=30,mode=2,kind=2,source_scan_words=50,push_edges=40),
        _row(total_ns=10000,push_ns=500,clear_ns=100,prepare_ns=9000,old=21,current=30,following=40,
             mode=2,kind=3,source_scan_words=50,push_edges=60,copied_old_words=50,clear_old=1),
        _row(total_ns=100,pull_ns=80,old=40,current=40,following=30,mode=1,pull_words=50,pull_neutral=960),
        _row(total_ns=100,pull_ns=80,old=60,current=30,following=10,mode=1,pull_words=50,pull_neutral=940,
            decision=1,push_lo=9500,push_hi=12900,pull_lo=20,pull_hi=180)]
    flat=[0]*len(FIELDS)+[row[k] for row in rows for k in FIELDS]
    assert validate_phase_rows(flat,layers,commits,modes,req,receipt,17000,1)==rows
    for key,value in (("push_hi",12899),("pull_hi",179),("decision",0)):
        bad=flat.copy();bad[-len(FIELDS)+FIELDS.index(key)]=value
        with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
            validate_phase_rows(bad,layers,commits,modes,req,receipt,17000,1)
    # A prior pull with no reused-age work cannot establish the upper
    # rate for newly possible retirement work. Keep that uncertainty.
    other=rows[:5]
    other[1]=dict(other[1],mode=1,kind=0,pull_ns=70,pull_neutral=999)
    assert _rolling_bounds(other,layers,6,60,20,30,1000,2,2,2,3,1)[-1]==2**64-1


def test_multi_age_phase_cost_can_override_logical_pull_only_with_v3():
    from multigpubfs.graded_layer_cost import _rolling_bounds
    req=dict(owner_word_ends=[50],rank_domain=2000,rolling_history=2,rolling_slots=20,
        lifted_tuple_grade=True,lifted_period=2,lifted_labels=8,
        graded_push_core=[0],graded_push_snapshot=[200],graded_push_auxiliary=[200])
    layers=[1,8,50,100,200,150,100];modes=[0,2,2,2,2,1,2]
    commits=[0,1000,2000,3000,4000,105000,106000]
    owners=[[0,0,0,1],[2,0,1,8],[2,1,8,50],[2,8,50,100],
            [3,51,100,200],[1,108,200,150],[3,250,150,100]]
    flat_owners=[v for row in owners for v in row]
    with pytest.raises(RuntimeError,match="GRADED_COMPACT_PUSH_RECEIPT"):
        validate_compact_receipt(req,[0],[200],1,flat_owners,layers,modes,3,sum(layers),False,0)
    receipt=validate_compact_receipt(req,[0],[200],1,flat_owners,layers,modes,3,sum(layers),False,0,
                                    empirical_push_layers=(6,))
    rows=[
        _row(total_ns=100,push_ns=30,old=0,current=1,following=8,mode=2,kind=2,source_scan_words=50,push_edges=8),
        _row(total_ns=100,push_ns=30,old=1,current=8,following=50,mode=2,kind=2,source_scan_words=50,push_edges=64),
        _row(total_ns=100,push_ns=30,old=8,current=50,following=100,mode=2,kind=2,source_scan_words=50,push_edges=400),
        _row(total_ns=100,push_ns=20,clear_ns=2,old=51,current=100,following=200,mode=2,kind=3,
             source_scan_words=50,push_edges=800,copied_old_words=50,clear_old=1),
        _row(total_ns=100000,pull_ns=1000,old=108,current=200,following=150,mode=1,pull_words=50,pull_neutral=892),
    ]
    bounds=_rolling_bounds(rows,layers,6,250,50,150,1000,8,2,2,3,1)
    assert bounds is not None and bounds[1]<bounds[2]
    rows.append(_row(total_ns=200,push_ns=20,clear_ns=50,old=250,current=150,following=100,
        mode=2,kind=3,source_scan_words=50,push_edges=1200,copied_old_words=50,clear_old=50,
        decision=2,**dict(zip(("push_lo","push_hi","pull_lo","pull_hi"),bounds))))
    flat=[0]*len(FIELDS)+[row[k] for row in rows for k in FIELDS]
    assert validate_phase_rows(flat,layers,commits,modes,req,receipt,107000,1,cost_version=3)==rows
    for version in (1,2):
        with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
            validate_phase_rows(flat,layers,commits,modes,req,receipt,107000,1,cost_version=version)
    for key,value in (("decision",0),("push_hi",bounds[1]+1),("pull_lo",bounds[2]+1)):
        bad=flat.copy();bad[-len(FIELDS)+FIELDS.index(key)]=value
        with pytest.raises(RuntimeError,match="GRADED_PHASE_COST_RECEIPT"):
            validate_phase_rows(bad,layers,commits,modes,req,receipt,107000,1,cost_version=3)
