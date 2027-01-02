//! Host-side physical page reclamation contract for private one-bank tables.
//! Logical visited counts remain cumulative; only storage and resident
//! detector occupancy decrease. This logic runs after a drained exact scan.
#[derive(Clone, Copy, Debug)]
pub(super) struct PageScan {
    pub shard: usize,
    pub segment: usize,
    pub initialized: u64,
    pub cursor: u64,
    pub bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PageId(pub usize, pub usize);
#[derive(Debug)]
pub(super) struct RetirementPlan {
    pub remove: Vec<PageId>,
    pub rows: u64,
    pub bytes: u64,
}

/// A scan cursor equal to the immutable initialized count is evidence
/// that every occupied row is excluded from all future target states.
/// A lease still makes storage unreclaimable. No partial or future-depth
/// certificate is accepted. Duplicate or malformed receipt is an error.
pub(super) fn plan(
    scans: &[PageScan],
    leases: &[PageId],
    current_depth: u64,
    certificate_depth: u64,
    committed: bool,
) -> Result<RetirementPlan, &'static str> {
    if !committed || current_depth < certificate_depth {
        return Err("FUTURE_RETIRE_UNCOMMITTED");
    }
    // Native scan produces a monotone shard/segment sequence; strict
    // order detects all duplicates without a separate tree allocation.
    if leases.windows(2).any(|w| w[0] >= w[1]) {
        return Err("FUTURE_RETIRE_LEASE_ORDER");
    }
    let mut previous = None;
    let mut remove = Vec::new();
    remove
        .try_reserve_exact(scans.len())
        .map_err(|_| "FUTURE_RETIRE_PLAN_MEMORY")?;
    let mut rows = 0u64;
    let mut bytes = 0u64;
    for p in scans {
        let id = PageId(p.shard, p.segment);
        if previous.is_some_and(|v| v >= id)
            || p.cursor > p.initialized
            || p.initialized == 0
            || p.bytes == 0
        {
            return Err("FUTURE_RETIRE_SCAN_RECEIPT");
        }
        previous = Some(id);
        if p.cursor != p.initialized || leases.binary_search(&id).is_ok() {
            continue;
        }
        rows = rows
            .checked_add(p.initialized)
            .ok_or("FUTURE_RETIRE_ROWS_OVERFLOW")?;
        bytes = bytes
            .checked_add(p.bytes)
            .ok_or("FUTURE_RETIRE_BYTES_OVERFLOW")?;
        remove.push(id);
    }
    Ok(RetirementPlan {
        remove,
        rows,
        bytes,
    })
}

/// A completed page is eligible only if its newest birth is strictly
/// earlier than the lowest depth any present/future edge may reach.
pub(super) fn age_plan(
    pages:&[(u64,PageScan)],leases:&[PageId],depth:u64,radius:u64,committed:bool,
)->Result<RetirementPlan,&'static str>{
    if !committed{return Err("RETURN_HISTORY_UNCOMMITTED");}
    let cutoff=depth.saturating_sub(radius);
    let mut scans=Vec::new();
    scans.try_reserve_exact(pages.len()).map_err(|_|"RETURN_HISTORY_PLAN_MEMORY")?;
    for &(birth,p) in pages{
        if birth>depth{return Err("RETURN_HISTORY_FUTURE_BIRTH");}
        scans.push(PageScan{cursor:if birth<cutoff{p.initialized}else{0},..p});
    }
    plan(&scans,leases,depth,depth,true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_scan_and_frontier_lease_are_independent() {
        let scans = [
            PageScan {
                shard: 0,
                segment: 0,
                initialized: 9,
                cursor: 9,
                bytes: 100,
            },
            PageScan {
                shard: 0,
                segment: 1,
                initialized: 10,
                cursor: 10,
                bytes: 110,
            },
            PageScan {
                shard: 1,
                segment: 0,
                initialized: 3,
                cursor: 2,
                bytes: 50,
            },
        ];
        let r = plan(&scans, &[PageId(0, 1)], 5, 5, true).unwrap();
        assert_eq!(r.remove, vec![PageId(0, 0)]);
        assert_eq!((r.rows, r.bytes), (9, 100));
        assert_eq!(plan(&scans, &[], 5, 5, true).unwrap().remove.len(), 2);
        assert!(plan(&scans, &[], 4, 5, true).is_err());
        assert!(plan(&scans, &[], 5, 5, false).is_err());
        assert!(plan(&[scans[0], scans[0]], &[], 5, 5, true).is_err());
    }
}

#[cfg(test)]
mod native_cover_contract {
    use super::*;
    use crate::future_cover_certificate::{LiftVerifier, WireCoverV3};
    use crate::segmented_history::segment_remap;
    use std::collections::BTreeSet;

    // Independent consumer of the exact v3 wire emitted by the Rust
    // verifier. No CUDA run is implied. Use wide integer arithmetic
    // rather than the device add implementation.
    fn member(w: &WireCoverV3, x: &[i64]) -> bool {
        w.images.iter().any(|b| {
            if b.physical_bound != 0 && x.iter().any(|&v| v < 0 || v as u64 >= b.physical_bound) {
                return false;
            }
            w.constraints[b.begin as usize..(b.begin + b.count) as usize]
                .iter()
                .all(|c| {
                    let d = if c.divisor == 0 {
                        1u128 << 64
                    } else {
                        u128::from(c.divisor)
                    };
                    (0..w.cols as usize).all(|col| {
                        let mut s = 0u128;
                        for t in &w.terms[c.begin as usize..(c.begin + c.count) as usize] {
                            let v = i128::from(x[t.row as usize * w.cols as usize + col])
                                .rem_euclid(d as i128) as u128;
                            s = (s + v * u128::from(t.coefficient)) % d;
                        }
                        s == 0
                    })
                })
        })
    }
    #[test]
    fn packed_homogeneous_future_images_retire_transient_pages_without_return_radius(){
        use mgbfs_core::graph_definition::{GraphAction,GraphDefinitionV2,MatrixGeneratorV2};
        use crate::future_cover_certificate::CoverVerifier;
        use crate::return_radius::ReturnVerifier;
        // Independent physical oracle: transient delay tag plus an
        // arbitrary payload shift register. Every generator is singular.
        let tag=20usize;let payload=8usize;let n=tag+payload+1;
        let mut root=vec![0i64;n];root[0]=1;root[n-1]=1;
        let maps=(0..2).map(|bit|{
            let mut a=vec![0i64;n*n];
            for i in 1..tag{a[i*n+i-1]=1;}
            for i in tag+1..tag+payload{a[i*n+i-1]=1;}
            a[tag*n+n-1]=bit;a[n*n-1]=1;
            a
        }).collect::<Vec<_>>();
        let ops=maps.iter().map(|a|(2,a.as_slice())).collect::<Vec<_>>();
        let graph=GraphDefinitionV2{schema:2,name:"packed transient delay tags".into(),start:root.clone(),
            generator_names:vec!["zero".into(),"one".into()],expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators:maps.iter().map(|matrix|
                MatrixGeneratorV2{matrix:matrix.clone(),modulo:2}).collect()}};
        let codec=crate::permutation_bitmap::PackedAffine::compile(&graph,"matrix").unwrap();
        let mut return_proof=ReturnVerifier::PackedPending;
        return_proof.prepare_packed(&codec,usize::MAX,&||true);
        assert!(return_proof.bound().is_none()&&!return_proof.may_refine());
        let original=baseline(&root,n,1,&ops);
        let oracle=original.iter().map(|layer|layer.iter().map(|x|codec.pack(&codec.coordinates.as_ref().unwrap().encode_digits(x).unwrap()).unwrap())
            .collect::<BTreeSet<_>>()).collect::<Vec<_>>();
        let total=oracle.iter().map(BTreeSet::len).sum::<usize>();
        assert_eq!(total,(1<<payload)-1+(tag-payload+1)*(1<<payload));
        let c=codec.coordinates.as_ref().unwrap();
        let children=|key:&Vec<u8>|{
            let z=codec.unpack(key).unwrap();let q=u64::from(c.prime);
            c.move_linear.iter().zip(&c.move_deltas).map(|(a,b)|{
                let target=a.iter().zip(b).map(|(row,&bias)|row.iter().zip(&z)
                    .fold(u64::from(bias),|s,(&x,&y)|(s+u64::from(x)*u64::from(y))%q) as u32).collect::<Vec<_>>();
                codec.pack(&target).unwrap()
            }).collect::<Vec<_>>()
        };
        let mut v=CoverVerifier::packed_homogeneous(c.basis.len(),c.prime,&c.move_linear,&c.move_deltas,None,&||true).unwrap();
        // Independent host wire consumer, nested image chain. Compute once
        // per committed boundary and reuse exactly across owner layouts.
        let mut covers=Vec::new();let mut fixed=false;
        for depth in 0..oracle.len(){
            if depth==0{covers.push(None);continue;}
            let mut next=None;
            if !fixed{
                while v.next_earliest_depth().is_some_and(|d|d<=depth as u64){
                    let checked=v.advance_span_with(&||true).unwrap();
                    fixed=checked.fixed_span();
                    next=Some(checked.wire_v3(depth as u64,usize::MAX).unwrap());
                    if fixed{break;}
                }
            }
            covers.push(next);
        }
        assert!(fixed);
        let seed=codec.seed();
        for width in [7usize,31,128]{for ranks in [1usize,2,3,5]{
            let mut pages:Vec<Vec<(usize,Vec<Vec<u8>>)>>=vec![Vec::new();ranks];
            pages[0].push((0,vec![seed.clone()]));
            let mut resident=BTreeSet::from([seed.clone()]);let mut frontier=resident.clone();
            let mut peak=1usize;let mut retired=0usize;let mut active=None;
            for (depth,want) in oracle.iter().enumerate(){
                assert_eq!(&frontier,want);
                if covers[depth].is_some(){active=covers[depth].as_ref();}
                if let Some(wire)=active{
                    let member_key=|key:&Vec<u8>|{
                        let mut x=codec.unpack(key).unwrap().into_iter().map(i64::from).collect::<Vec<_>>();
                        x.push(1);member(wire,&x)
                    };
                    let mut leases=Vec::new();let mut scans=Vec::new();
                    for (s,bucket) in pages.iter().enumerate(){for (j,(birth,rows)) in bucket.iter().enumerate(){
                        if *birth>=depth.saturating_sub(1){leases.push(PageId(s,j));}
                        if rows.len()==width{
                            scans.push(PageScan{shard:s,segment:j,initialized:width as u64,
                                cursor:rows.iter().position(member_key).unwrap_or(width) as u64,
                                bytes:(width*codec.key_bytes as usize) as u64});
                        }
                    }}
                    let plan=plan(&scans,&leases,depth as u64,depth as u64,true).unwrap();
                    for PageId(s,j) in plan.remove.into_iter().rev(){
                        let (_,rows)=pages[s].remove(j);retired+=rows.len();
                        for key in rows{assert!(resident.remove(&key));}
                    }
                }
                let mut next=BTreeSet::new();
                for key in &frontier{for child in children(key){
                    if resident.insert(child.clone()){
                        let owner=child.iter().fold(0usize,|h,&a|h.wrapping_mul(31).wrapping_add(a as usize))%ranks;
                        let bucket=&mut pages[owner];
                        if bucket.last().map_or(true,|(_,rows)|rows.len()==width){bucket.push((depth+1,vec![]));}
                        let (birth,rows)=bucket.last_mut().unwrap();*birth=depth+1;rows.push(child.clone());next.insert(child);
                    }
                }}
                peak=peak.max(resident.len());frontier=next;
            }
            assert!(frontier.is_empty()&&retired>0&&peak<total);
            assert_eq!(resident.len()+retired,total);
            eprintln!("packed-image owners={ranks} page={width} total={total} peak={peak} retired={retired}");
        }}
    }
    #[test]
    fn packed_exact_image_union_retires_when_common_span_is_blind(){
        use mgbfs_core::graph_definition::{GraphAction,GraphDefinitionV2,MatrixGeneratorV2};
        use crate::future_cover_certificate::CoverVerifier;
        // Commuting nilpotent shifts, each preserving the other full
        // coordinate block. The common image span is full at every step.
        // Every word's image nevertheless loses coordinates in one/both
        // blocks. Independent invertible payload updates multiply the
        // orbit without inflating the ambient image antichain.
        let tag=8usize;let payload=5usize;let n=2*tag+payload+1;
        let mut root=vec![0i64;n];root[0]=1;root[tag]=1;root[n-1]=1;
        let mut maps=Vec::new();
        for block in 0..2{for bit in 0..2{
            let mut a=vec![0i64;n*n];
            for j in 0..2{
                for i in 0..tag{
                    if j!=block{a[(j*tag+i)*n+j*tag+i]=1;}
                    else if i>0{a[(j*tag+i)*n+j*tag+i-1]=1;}
                }
            }
            for i in 0..payload{a[(2*tag+i)*n+2*tag+(i+payload-1)%payload]=1;}
            a[2*tag*n+n-1]=bit;a[n*n-1]=1;maps.push(a);
        }}
        let ops=maps.iter().map(|a|(2,a.as_slice())).collect::<Vec<_>>();
        let graph=GraphDefinitionV2{schema:2,name:"packed commuting singular image union".into(),start:root.clone(),
            generator_names:(0..maps.len()).map(|i|i.to_string()).collect(),expected_max_unique_states:None,
            action:GraphAction::Matrix{rows:n as u32,cols:1,generators:maps.iter().map(|a|
                MatrixGeneratorV2{matrix:a.clone(),modulo:2}).collect()}};
        let codec=crate::permutation_bitmap::PackedAffine::compile(&graph,"matrix").unwrap();
        let c=codec.coordinates.as_ref().unwrap();
        let original=baseline(&root,n,1,&ops);
        let oracle=original.iter().map(|layer|layer.iter().map(|x|codec.pack(&c.encode_digits(x).unwrap()).unwrap())
            .collect::<BTreeSet<_>>()).collect::<Vec<_>>();
        let total=oracle.iter().map(BTreeSet::len).sum::<usize>();
        let mut v=CoverVerifier::packed_homogeneous(c.basis.len(),c.prime,&c.move_linear,&c.move_deltas,None,&||true).unwrap();
        let blind=v.advance_span_with(&||true).unwrap();assert!(blind.fixed_span()&&!blind.informative());
        // Budget rejection and cancellation do not mutate the certified
        // source level or force fallback to a weaker space.
        let due=v.next_union_earliest_depth();
        assert!(v.advance_union_with(0,&||true).is_none());
        assert!(v.advance_union_with(usize::MAX,&||false).is_none());
        assert_eq!(v.next_union_earliest_depth(),due);
        let mut covers=Vec::new();let mut fixed=false;let mut max_branches=0usize;let mut max_charge=0usize;
        for depth in 0..oracle.len(){
            if depth==0{covers.push(None);continue;}
            let mut next=None;
            while !fixed&&v.next_union_earliest_depth().is_some_and(|d|d<=depth as u64){
                let (checked,charge)=v.advance_union_with(usize::MAX,&||true).unwrap();
                fixed=checked.fixed_span();
                max_branches=max_branches.max(checked.at_depth(depth as u64).unwrap().len());
                max_charge=max_charge.max(charge);
                next=Some(checked.wire_v3(depth as u64,usize::MAX).unwrap());
            }
            covers.push(next);
        }
        assert!(max_branches>1&&fixed);
        assert!(v.advance_span_with(&||true).is_none());
        let seed=codec.seed();
        let children=|key:&Vec<u8>|{
            let z=codec.unpack(key).unwrap();let q=u64::from(c.prime);
            c.move_linear.iter().zip(&c.move_deltas).map(|(a,b)|{
                let target=a.iter().zip(b).map(|(row,&bias)|row.iter().zip(&z)
                    .fold(u64::from(bias),|s,(&x,&y)|(s+u64::from(x)*u64::from(y))%q) as u32).collect::<Vec<_>>();
                codec.pack(&target).unwrap()
            }).collect::<Vec<_>>()
        };
        for width in [7usize,31,128]{for ranks in [1usize,2,3,5]{
            let mut pages:Vec<Vec<(usize,Vec<Vec<u8>>)>>=vec![Vec::new();ranks];
            pages[0].push((0,vec![seed.clone()]));
            let mut resident=BTreeSet::from([seed.clone()]);let mut frontier=resident.clone();
            let mut peak=1usize;let mut retired=0usize;let mut active=None;
            for (depth,want) in oracle.iter().enumerate(){
                assert_eq!(&frontier,want);
                if covers[depth].is_some(){active=covers[depth].as_ref();}
                if let Some(wire)=active{
                    let member_key=|key:&Vec<u8>|{
                        let mut x=codec.unpack(key).unwrap().into_iter().map(i64::from).collect::<Vec<_>>();
                        x.push(1);member(wire,&x)
                    };
                    let mut leases=Vec::new();let mut scans=Vec::new();
                    for (s,bucket) in pages.iter().enumerate(){for (j,(birth,rows)) in bucket.iter().enumerate(){
                        if *birth>=depth.saturating_sub(1){leases.push(PageId(s,j));}
                        if rows.len()==width{scans.push(PageScan{shard:s,segment:j,initialized:width as u64,
                            cursor:rows.iter().position(member_key).unwrap_or(width) as u64,
                            bytes:(width*codec.key_bytes as usize) as u64});}
                    }}
                    let plan=plan(&scans,&leases,depth as u64,depth as u64,true).unwrap();
                    for PageId(s,j) in plan.remove.into_iter().rev(){
                        let (_,rows)=pages[s].remove(j);retired+=rows.len();
                        for key in rows{assert!(resident.remove(&key));}
                    }
                }
                let mut next=BTreeSet::new();
                for key in &frontier{for child in children(key){
                    if resident.insert(child.clone()){
                        let owner=child.iter().fold(0usize,|h,&a|h.wrapping_mul(31).wrapping_add(a as usize))%ranks;
                        let bucket=&mut pages[owner];
                        if bucket.last().map_or(true,|(_,rows)|rows.len()==width){bucket.push((depth+1,vec![]));}
                        let (birth,rows)=bucket.last_mut().unwrap();*birth=depth+1;rows.push(child.clone());next.insert(child);
                    }
                }}
                peak=peak.max(resident.len());frontier=next;
            }
            assert!(frontier.is_empty()&&retired>0&&peak<total);
            assert_eq!(resident.len()+retired,total);
            eprintln!("packed-exact-union owners={ranks} page={width} total={total} peak={peak} retired={retired} branches={max_branches} max_receipt_payload={max_charge}");
        }}
    }
    fn successors(x: &[i64], n: usize, m: usize, ops: &[(u32, &[i64])]) -> Vec<Vec<i64>> {
        ops.iter()
            .map(|&(q, a)| {
                (0..n)
                    .flat_map(|i| {
                        (0..m).map(move |j| {
                            let s = (0..n).fold(0i64, |s, k| {
                                s.wrapping_add(a[i * n + k].wrapping_mul(x[k * m + j]))
                            });
                            if q == 0 {
                                s
                            } else {
                                s.rem_euclid(i64::from(q))
                            }
                        })
                    })
                    .collect()
            })
            .collect()
    }
    fn baseline(
        root: &[i64],
        n: usize,
        m: usize,
        ops: &[(u32, &[i64])],
    ) -> Vec<BTreeSet<Vec<i64>>> {
        let mut seen = BTreeSet::from([root.to_vec()]);
        let mut frontier = seen.clone();
        let mut layers = vec![];
        while !frontier.is_empty() {
            let next = frontier
                .iter()
                .flat_map(|x| successors(x, n, m, ops))
                .filter(|x| seen.insert(x.clone()))
                .collect();
            layers.push(frontier);
            frontier = next;
        }
        layers
    }
    struct Run {
        layers: Vec<BTreeSet<Vec<i64>>>,
        peak: usize,
        retired: u64,
        logical: u64,
        complete: bool,
    }
    fn run(
        root: &[i64],
        n: usize,
        m: usize,
        ops: &[(u32, &[i64])],
        capacity: usize,
        logical_limit: u64,
    ) -> Run {
        let mut v = LiftVerifier::new(n, m, root, ops).unwrap();
        let mut pages = vec![root.to_vec()];
        let (mut current, mut previous) = (vec![0usize], vec![]);
        let mut out = Run {
            layers: vec![],
            peak: 1,
            retired: 0,
            logical: 1,
            complete: false,
        };
        let mut cover = None;
        while !current.is_empty() {
            let layer: BTreeSet<_> = current.iter().map(|&i| pages[i].clone()).collect();
            let depth = out.layers.len() as u64;
            out.layers.push(layer.clone());
            let next: BTreeSet<_> = layer
                .iter()
                .flat_map(|x| successors(x, n, m, ops))
                .filter(|x| !pages.contains(x))
                .collect();
            if depth != 0 && pages.len() + next.len() > capacity {
                if !cover
                    .as_ref()
                    .is_some_and(crate::future_cover_certificate::CheckedCover::fixed_span)
                {
                    cover = v.advance_with(usize::MAX, &|| true);
                }
                if let Some(c) = cover.as_ref() {
                    let wire = c.wire_v3(depth, usize::MAX).unwrap();
                    let mut leases: Vec<_> = current
                        .iter()
                        .chain(&previous)
                        .map(|&i| PageId(0, i))
                        .collect();
                    leases.sort_unstable();
                    leases.dedup();
                    let scans: Vec<_> = pages
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| leases.binary_search(&PageId(0, *i)).is_err())
                        .map(|(i, x)| PageScan {
                            shard: 0,
                            segment: i,
                            initialized: 1,
                            cursor: u64::from(!member(&wire, x)),
                            bytes: 1,
                        })
                        .collect();
                    let p = plan(&scans, &leases, depth, c.earliest_depth(), true).unwrap();
                    let mut banks = vec![[1, 0, 0]; pages.len()];
                    for id in p.remove {
                        banks[id.1] = [0; 3]
                    }
                    let remap = segment_remap(&banks, false);
                    for index in current.iter_mut().chain(previous.iter_mut()) {
                        assert_ne!(remap[*index], u32::MAX);
                        *index = remap[*index] as usize;
                    }
                    let mut k = 0usize;
                    pages.retain(|_| {
                        let keep = remap[k] != u32::MAX;
                        k += 1;
                        keep
                    });
                    out.retired += p.rows;
                    assert_eq!(out.logical, pages.len() as u64 + out.retired);
                    // Removing old keys must not admit another occurrence
                    // within the next layer, even across label collisions.
                    let after: BTreeSet<_> = layer
                        .iter()
                        .flat_map(|x| successors(x, n, m, ops))
                        .filter(|x| !pages.contains(x))
                        .collect();
                    assert_eq!(after, next);
                }
            }
            if pages.len() + next.len() > capacity
                || out.logical + next.len() as u64 > logical_limit
            {
                return out;
            }
            previous = current;
            current = (pages.len()..pages.len() + next.len()).collect();
            out.logical += next.len() as u64;
            pages.extend(next);
            out.peak = out.peak.max(pages.len());
        }
        out.complete = true;
        out
    }
    #[test]
    fn late_rank_pressure_catches_up_only_to_committed_expansion() {
        let n = 16;
        let a: Vec<i64> = (0..n)
            .flat_map(|i| (0..n).map(move |j| i64::from(i == j + 1)))
            .collect();
        let root: Vec<_> = (0..n).map(|i| i64::from(i == 0)).collect();
        let mut v = LiftVerifier::new(n, 1, &root, &[(2, &a), (3, &a)]).unwrap();
        // A rank first hits its local limit after global depth 12.
        // It never owned earlier keys; a one-step proof cannot help.
        let pages: Vec<Vec<i64>> = (8..=12)
            .map(|j| (0..n).map(|i| i64::from(i == j)).collect())
            .collect();
        let leases = [PageId(0, 3), PageId(0, 4)];
        let mut steps = 0;
        while v.next_earliest_depth().is_some_and(|d| d <= 12) {
            let c = v.advance_with(usize::MAX, &|| true).unwrap();
            steps += 1;
            let wire = c.wire_v3(12, usize::MAX).unwrap();
            let scans: Vec<_> = pages
                .iter()
                .enumerate()
                .map(|(i, x)| PageScan {
                    shard: 0,
                    segment: i,
                    initialized: 1,
                    cursor: u64::from(!member(&wire, x)),
                    bytes: 1,
                })
                .collect();
            let p = plan(&scans, &leases, 12, c.earliest_depth(), true).unwrap();
            if p.rows != 0 {
                assert_eq!(p.remove, vec![PageId(0, 0)]);
                break;
            }
        }
        assert_eq!(steps, 9);
        let mut v = LiftVerifier::new(1, 1, &[-1], &[(2, &[1]), (3, &[1])]).unwrap();
        assert_eq!(v.next_earliest_depth(), Some(1));
        let _ = v.advance_with(usize::MAX, &|| true).unwrap();
        assert_eq!(v.next_earliest_depth(), Some(2));
    }
    #[test]
    fn native_receipt_remap_and_cumulative_limit() {
        let n = 32;
        let a: Vec<i64> = (0..n)
            .flat_map(|i| (0..n).map(move |j| i64::from(i == j + 1)))
            .collect();
        let ops = [(2, a.as_slice()), (3, a.as_slice())];
        let mut root = vec![0; n];
        root[0] = 1;
        let expected = baseline(&root, n, 1, &ops);
        let result = run(&root, n, 1, &ops, 3, u64::MAX);
        assert!(result.complete);
        assert_eq!(result.layers, expected);
        assert_eq!((result.peak, result.retired, result.logical), (3, 30, 33));
        let capped = run(&root, n, 1, &ops, 3, 10);
        assert!(!capped.complete);
        assert_eq!(capped.layers, expected[..10]);
        assert_eq!(capped.logical, 10);
    }
    #[test]
    fn remap_contract_on_mixed_branching_prefixes() {
        let mut seed = 31u64;
        let mut rng = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as i64
        };
        for _ in 0..100 {
            let a: Vec<_> = (0..4).map(|_| rng() % 7 - 3).collect();
            let b: Vec<_> = (0..4).map(|_| rng() % 7 - 3).collect();
            let root = vec![rng() % 3, rng() % 3, rng() % 3, rng() % 3];
            let ops = [(2, a.as_slice()), (3, b.as_slice())];
            let expected = baseline(&root, 2, 2, &ops);
            for cap in [3, 7, 13] {
                let r = run(&root, 2, 2, &ops, cap, u64::MAX);
                assert_eq!(r.layers, expected[..r.layers.len()]);
                assert_eq!(
                    r.complete,
                    r.layers.len() == expected.len()
                        && r.logical == expected.iter().map(|x| x.len() as u64).sum::<u64>()
                );
                assert!(r.peak <= cap);
            }
        }
    }
}

#[cfg(test)]
mod return_age_tests{
    use super::*;
    use crate::return_radius::ReturnRadius;
    use std::collections::BTreeSet;

    #[test]
    fn age_plan_strict_boundary_and_latest_birth_contract(){
        let pages=[
            (1,PageScan{shard:0,segment:0,initialized:6,cursor:0,bytes:100}),
            (2,PageScan{shard:0,segment:1,initialized:6,cursor:6,bytes:100}),
            (0,PageScan{shard:0,segment:2,initialized:6,cursor:0,bytes:100}),
        ];
        // A depth-2 hit from depth4 is possible with radius2.
        let p=age_plan(&pages,&[PageId(0,2)],4,2,true).unwrap();
        assert_eq!(p.remove,vec![PageId(0,0)]);
        assert_eq!(age_plan(&pages,&[],4,4,true).unwrap().rows,0);
        assert!(age_plan(&pages,&[],4,2,false).is_err());
        assert!(age_plan(&[(5,pages[0].1)],&[],4,2,true).is_err());
    }

    #[test]
    fn return_age_page_contract_matches_full_directed_bfs_on_mixed_pages(){
        let n=8usize;
        let root:Vec<u32>=(0..(3*n) as u32).collect();
        let mut moves=Vec::new();
        for i in 0..n{
            let mut g=root.clone();
            let x=3*i;g[x]=root[x+1];g[x+1]=root[x+2];g[x+2]=root[x];
            moves.push(g);
        }
        let radius=ReturnRadius::new(&moves,usize::MAX).unwrap().bound().unwrap();
        assert_eq!(radius,2);
        let children=|x:&Vec<u32>|moves.iter().map(|g|g.iter().map(|&i|x[i as usize]).collect::<Vec<_>>()).collect::<Vec<_>>();
        let mut full_seen=BTreeSet::from([root.clone()]);
        let mut frontier=BTreeSet::from([root.clone()]);
        let mut exact=Vec::new();
        while !frontier.is_empty(){
            let mut new=BTreeSet::new();
            for x in &frontier{for y in children(x){if full_seen.insert(y.clone()){new.insert(y);}}}
            exact.push(frontier);frontier=new;
        }
        assert_eq!(full_seen.len(),6561);
        for width in [7usize,31,128]{
            for ranks in [1usize,2,3,5]{
                // Page birth is updated whenever a committed new layer
                // appends into a partial physical extent.
                let mut pages:Vec<Vec<(u64,Vec<Vec<u32>>)>>=vec![Vec::new();ranks];
                pages[0].push((0,vec![root.clone()]));
                let mut resident=BTreeSet::from([root.clone()]);
                let mut frontier=BTreeSet::from([root.clone()]);
                let mut peak=1usize;
                let mut retired=0usize;
                for (depth,expected) in exact.iter().enumerate(){
                    assert_eq!(&frontier,expected);
                    let depth=depth as u64;
                    let mut scans=Vec::new();
                    let mut leases=Vec::new();
                    for (s,bucket) in pages.iter().enumerate(){
                        for (j,(birth,rows)) in bucket.iter().enumerate(){
                            if rows.len()==width{
                                scans.push((*birth,PageScan{shard:s,segment:j,initialized:width as u64,cursor:0,bytes:width as u64}));
                            }
                            if *birth>=depth.saturating_sub(1){leases.push(PageId(s,j));}
                        }
                    }
                    let plan=age_plan(&scans,&leases,depth,radius,true).unwrap();
                    for PageId(s,j) in plan.remove.into_iter().rev(){
                        let (_,rows)=pages[s].remove(j);retired+=rows.len();
                        for x in rows{assert!(resident.remove(&x));}
                    }
                    let mut new=BTreeSet::new();
                    for x in &frontier{for y in children(x){
                        if resident.insert(y.clone()){
                            let h=y.iter().fold(0usize,|v,&a|v.wrapping_mul(31).wrapping_add(a as usize))%ranks;
                            let bucket=&mut pages[h];
                            if bucket.last().map_or(true,|(_,r)|r.len()==width){bucket.push((depth+1,Vec::new()));}
                            let (birth,rows)=bucket.last_mut().unwrap();
                            *birth=depth+1;rows.push(y.clone());new.insert(y);
                        }
                    }}
                    peak=peak.max(resident.len());
                    frontier=new;
                }
                assert!(frontier.is_empty());
                assert!(retired>0 && peak<full_seen.len());
                eprintln!("return-age model ranks={ranks} page={width} peak={peak} retired={retired}");
            }
        }
    }
    #[test]
    fn packed_return_age_pages_match_independent_physical_bfs_across_owners(){
        use mgbfs_core::graph_definition::{GraphAction,GraphDefinitionV2};
        use crate::return_radius::ReturnVerifier;
        let components=8usize;
        let root=(0..(3*components) as i64).collect::<Vec<_>>();
        let mut moves=Vec::new();
        for i in 0..components{
            let mut g=(0..root.len() as u32).collect::<Vec<_>>();let x=3*i;
            g[x]=x as u32+1;g[x+1]=x as u32+2;g[x+2]=x as u32;moves.push(g);
        }
        let graph=GraphDefinitionV2{schema:2,name:"packed age pages".into(),start:root.clone(),
            generator_names:(0..components).map(|i|i.to_string()).collect(),
            expected_max_unique_states:None,action:GraphAction::Permutation{degree:root.len() as u32,generators:moves.clone()}};
        let codec=crate::permutation_bitmap::PackedAffine::compile(&graph,"cyclic").unwrap();
        let mut proof=ReturnVerifier::PackedPending;
        assert!(proof.prepare_packed(&codec,usize::MAX,&||true)>0);
        let radius=proof.bound().unwrap();assert_eq!(radius,2);
        let mut seen=BTreeSet::from([root.clone()]);let mut frontier=BTreeSet::from([root]);
        let mut exact=Vec::new();
        while !frontier.is_empty(){
            exact.push(frontier.iter().map(|row|codec.pack(&codec.coordinates.as_ref().unwrap().encode_digits(row).unwrap()).unwrap()).collect::<BTreeSet<_>>());
            let mut next=BTreeSet::new();
            for row in &frontier{for g in &moves{
                let child=g.iter().map(|&j|row[j as usize]).collect::<Vec<_>>();
                if seen.insert(child.clone()){next.insert(child);}
            }}
            frontier=next;
        }
        assert_eq!(seen.len(),6561);
        let children=|key:&Vec<u8>|{
            let z=codec.unpack(key).unwrap();let q=u64::from(codec.prime);
            codec.coordinates.as_ref().unwrap().move_linear.iter().zip(&codec.coordinates.as_ref().unwrap().move_deltas).map(|(a,b)|{
                let y=a.iter().zip(b).map(|(row,&bias)|row.iter().zip(&z).fold(u64::from(bias),
                    |s,(&x,&y)|(s+u64::from(x)*u64::from(y))%q) as u32).collect::<Vec<_>>();
                codec.pack(&y).unwrap()
            }).collect::<Vec<_>>()
        };
        let seed=codec.seed();
        for width in [7usize,31,128]{for ranks in [1usize,2,3,5]{
            let mut pages:Vec<Vec<(u64,Vec<Vec<u8>>)>>=vec![Vec::new();ranks];
            pages[0].push((0,vec![seed.clone()]));
            let mut resident=BTreeSet::from([seed.clone()]);let mut frontier=BTreeSet::from([seed.clone()]);
            let mut peak=1usize;let mut retired=0usize;
            for (depth,want) in exact.iter().enumerate(){
                assert_eq!(&frontier,want);
                let depth=depth as u64;let mut scans=Vec::new();let mut leases=Vec::new();
                for (s,bucket) in pages.iter().enumerate(){for (j,(birth,rows)) in bucket.iter().enumerate(){
                    if rows.len()==width{scans.push((*birth,PageScan{shard:s,segment:j,initialized:width as u64,cursor:0,bytes:(width*codec.key_bytes as usize) as u64}));}
                    if *birth>=depth.saturating_sub(1){leases.push(PageId(s,j));}
                }}
                let plan=age_plan(&scans,&leases,depth,radius,true).unwrap();
                for PageId(s,j) in plan.remove.into_iter().rev(){
                    let (_,rows)=pages[s].remove(j);retired+=rows.len();
                    for key in rows{assert!(resident.remove(&key));}
                }
                let mut next=BTreeSet::new();
                for key in &frontier{for child in children(key){
                    if resident.insert(child.clone()){
                        let owner=child.iter().fold(0usize,|h,&v|h.wrapping_mul(31).wrapping_add(v as usize))%ranks;
                        let bucket=&mut pages[owner];
                        if bucket.last().map_or(true,|(_,rows)|rows.len()==width){bucket.push((depth+1,Vec::new()));}
                        let (birth,rows)=bucket.last_mut().unwrap();*birth=depth+1;rows.push(child.clone());next.insert(child);
                    }
                }}
                peak=peak.max(resident.len());frontier=next;
            }
            assert!(frontier.is_empty()&&retired>0&&peak<seen.len());
            eprintln!("packed-return age owners={ranks} page={width} peak={peak} retired={retired}");
        }}
    }

}
