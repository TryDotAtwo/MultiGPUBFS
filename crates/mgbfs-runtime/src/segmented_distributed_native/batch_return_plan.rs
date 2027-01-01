//! Exact retirement of old one-bank pages in the sorted-run directory.
//! A snapshot is a prefix index over authoritative raw runs, not history
//! itself. Never leave an index referencing a removed page.
#[derive(Clone,Copy,Debug)]
pub(super) struct Page {
    pub rows:u64,
    pub bytes:u64,
    pub eligible:bool,
}
#[derive(Clone,Copy,Debug)]
pub(super) struct Run {
    pub segment:usize,
    pub bank:u32,
    pub begin:u64,
    pub length:u64,
}
#[derive(Clone,Copy,Debug)]
pub(super) struct Snapshot {
    pub runs:usize,
    pub rows:u64,
    pub device_bytes:u64,
}
#[derive(Debug)]
pub(super) struct Plan {
    pub remove:Vec<usize>,
    pub keep_runs:Vec<bool>,
    pub keep_snapshots:Vec<bool>,
    pub rows:u64,
    pub extent_bytes:u64,
    pub snapshot_bytes:u64,
    pub series:usize,
}

fn validate(pages:&[Page],runs:&[Run],snapshots:&[Snapshot])->Result<(),&'static str>{
    if snapshots.len()>3{return Err("RETURN_BATCH_SNAPSHOT_COUNT");}
    let mut ranges=Vec::new();
    ranges.try_reserve_exact(runs.len()).map_err(|_|"RETURN_BATCH_HOST_MEMORY")?;
    for r in runs{
        let p=pages.get(r.segment).ok_or("RETURN_BATCH_RUN_SEGMENT")?;
        let end=r.begin.checked_add(r.length).ok_or("RETURN_BATCH_RUN_END")?;
        if r.bank!=0||r.length==0||end>p.rows{return Err("RETURN_BATCH_RUN_RANGE");}
        ranges.push((r.segment,r.begin,end));
    }
    ranges.sort_unstable();
    let mut cursor=0;
    for (i,p) in pages.iter().enumerate(){
        let mut end=0;
        while cursor<ranges.len() && ranges[cursor].0==i{
            let (_,begin,next)=ranges[cursor];
            if begin!=end{return Err("RETURN_BATCH_RUN_COVERAGE");}
            end=next;cursor+=1;
        }
        if end!=p.rows{return Err("RETURN_BATCH_RUN_COVERAGE");}
    }
    let mut prefix=0usize;
    for snap in snapshots{
        let end=prefix.checked_add(snap.runs).ok_or("RETURN_BATCH_SNAPSHOT_RANGE")?;
        if snap.runs==0||end>runs.len(){return Err("RETURN_BATCH_SNAPSHOT_RANGE");}
        let rows=runs[prefix..end].iter().try_fold(0u64,|n,r|n.checked_add(r.length))
            .ok_or("RETURN_BATCH_SNAPSHOT_ROWS")?;
        if rows!=snap.rows{return Err("RETURN_BATCH_SNAPSHOT_ROWS");}
        prefix=end;
    }
    Ok(())
}

/// For each subset of old snapshots to preserve, maximally remove every
/// eligible page not touched by that subset. Any feasible removal with
/// the same preserved snapshots is dominated in retired page bytes by
/// this maximal removal: more deletions outside them cannot create a
/// prefix gap or increase the number of surviving raw lookup runs.
/// This is exact for page bytes under the existing lookup-series cap,
/// not a claim about global time optimality.
pub(super) fn select(pages:&[Page],runs:&[Run],snapshots:&[Snapshot],limit:Option<u32>)
    ->Result<Option<Plan>,&'static str>{
    validate(pages,runs,snapshots)?;
    let mut best:Option<Plan>=None;
    for mask in 0..(1usize<<snapshots.len()){
        let mut remove:Vec<_>=pages.iter().map(|p|p.eligible&&p.rows!=0&&p.bytes!=0).collect();
        let mut prefix=0;
        for (i,snap) in snapshots.iter().enumerate(){
            let end=prefix+snap.runs;
            if mask&(1<<i)!=0{
                for run in &runs[prefix..end]{remove[run.segment]=false;}
            }
            prefix=end;
        }
        if !remove.iter().any(|&v|v){continue;}
        let keep_runs:Vec<_>=runs.iter().map(|r|!remove[r.segment]).collect();
        let mut series=keep_runs.iter().filter(|&&v|v).count();
        let mut keep_snapshots=Vec::new();
        let mut gap=false;let mut prefix=0;let mut snapshot_bytes=0u64;
        for snap in snapshots{
            let end=prefix+snap.runs;
            let live=keep_runs[prefix..end].iter().filter(|&&v|v).count();
            let keep=!gap&&live==snap.runs;
            if keep{
                series=series.checked_sub(snap.runs-1).ok_or("RETURN_BATCH_SERIES")?;
            }else{
                snapshot_bytes=snapshot_bytes.checked_add(snap.device_bytes).ok_or("RETURN_BATCH_BYTES")?;
                gap|=live!=0;
            }
            keep_snapshots.push(keep);
            prefix=end;
        }
        if limit.is_some_and(|l|series>l as usize){continue;}
        let mut rows=0u64;let mut extent_bytes=0u64;let mut indices=Vec::new();
        for (i,&yes) in remove.iter().enumerate(){
            if yes{
                rows=rows.checked_add(pages[i].rows).ok_or("RETURN_BATCH_ROWS")?;
                extent_bytes=extent_bytes.checked_add(pages[i].bytes).ok_or("RETURN_BATCH_BYTES")?;
                indices.push(i);
            }
        }
        let score=(extent_bytes, std::cmp::Reverse(series),snapshot_bytes);
        if best.as_ref().map_or(true,|p|score>(p.extent_bytes,std::cmp::Reverse(p.series),p.snapshot_bytes)){
            best=Some(Plan{remove:indices,keep_runs,keep_snapshots,rows,extent_bytes,snapshot_bytes,series});
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn complete_snapshot_removed_partial_snapshot_dropped_and_prefix_preserved(){
        let pages=[Page{rows:2,bytes:10,eligible:true},Page{rows:2,bytes:10,eligible:false},
                   Page{rows:2,bytes:10,eligible:true},Page{rows:2,bytes:10,eligible:false}];
        let runs:Vec<_>=(0..4).map(|segment|Run{segment,bank:0,begin:0,length:2}).collect();
        let snaps=[Snapshot{runs:1,rows:2,device_bytes:3},Snapshot{runs:1,rows:2,device_bytes:5},
                   Snapshot{runs:2,rows:4,device_bytes:7}];
        let plan=select(&pages,&runs,&snaps,Some(2)).unwrap().unwrap();
        assert_eq!(plan.remove,vec![0,2]);
        assert_eq!(plan.keep_snapshots,vec![false,true,false]);
        assert_eq!(plan.keep_runs,vec![false,true,false,true]);
        assert_eq!(plan.series,2);assert_eq!(plan.snapshot_bytes,10);
    }
    #[test]
    fn lookup_budget_can_require_preserving_an_old_page(){
        let pages=[Page{rows:1,bytes:4,eligible:true},Page{rows:3,bytes:8,eligible:false},
                   Page{rows:1,bytes:3,eligible:true}];
        let runs=[Run{segment:0,bank:0,begin:0,length:1},
                  Run{segment:1,bank:0,begin:0,length:1},Run{segment:1,bank:0,begin:1,length:1},
                  Run{segment:1,bank:0,begin:2,length:1},Run{segment:2,bank:0,begin:0,length:1}];
        let snap=[Snapshot{runs:4,rows:4,device_bytes:8}];
        let p=select(&pages,&runs,&snap,Some(1)).unwrap().unwrap();
        assert_eq!(p.remove,vec![2]);assert_eq!(p.keep_snapshots,vec![true]);assert_eq!(p.series,1);
        assert!(select(&pages,&runs,&snap,Some(0)).unwrap().is_none());
    }
    #[test]
    fn malformed_directory_or_snapshot_cannot_retire(){
        let p=[Page{rows:2,bytes:4,eligible:true}];
        assert!(select(&p,&[Run{segment:0,bank:0,begin:1,length:1}],&[],None).is_err());
        assert!(select(&p,&[Run{segment:0,bank:1,begin:0,length:2}],&[],None).is_err());
        assert!(select(&p,&[Run{segment:0,bank:0,begin:0,length:2}],
                       &[Snapshot{runs:1,rows:1,device_bytes:1}],None).is_err());
    }
    #[test]
    fn batch_return_plan_matches_exhaustive_page_choices(){
        let mut seed=113u64;let mut rng=||{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);(seed>>32) as usize};
        for n in 2..=7{
            for _ in 0..120{
                let pages:Vec<_>=(0..n).map(|_|Page{rows:1+(rng()%4) as u64,bytes:1+(rng()%30) as u64,eligible:rng()%2==0}).collect();
                let mut runs:Vec<_>=pages.iter().enumerate().flat_map(|(segment,p)|(0..p.rows).map(move|begin|Run{segment,bank:0,begin,length:1})).collect();
                for j in (1..runs.len()).rev(){runs.swap(j,rng()%(j+1));}
                let mut used=0;let mut snaps=Vec::new();
                for _ in 0..3{
                    if used==runs.len(){break;}
                    let take=1+rng()%(runs.len()-used);snaps.push(Snapshot{runs:take,rows:take as u64,device_bytes:take as u64});
                    used+=take;
                }
                let limit=rng()%(runs.len()+1);
                let mut expected=0;
                for mask in 1..1usize<<n{
                    if pages.iter().enumerate().any(|(i,p)|mask&(1<<i)!=0&&!p.eligible){continue;}
                    let kept:Vec<_>=runs.iter().map(|r|mask&(1<<r.segment)==0).collect();
                    let mut cost=kept.iter().filter(|&&v|v).count();let mut pos=0;let mut open=true;
                    for s in &snaps{
                        let part=&kept[pos..pos+s.runs];
                        if open&&part.iter().all(|&v|v){cost-=s.runs-1;}
                        else if part.iter().any(|&v|v){open=false;}
                        pos+=s.runs;
                    }
                    if cost<=limit{
                        expected=expected.max(pages.iter().enumerate().filter(|(i,_)|mask&(1<<i)!=0).map(|(_,p)|p.bytes).sum());
                    }
                }
                let selected=select(&pages,&runs,&snaps,Some(limit as u32)).unwrap();
                assert_eq!(selected.as_ref().map_or(0,|p|p.extent_bytes),expected);
                if let Some(p)=selected{
                    // Simulate the actual snapshot prefix after physical
                    // page remap, preserving each run's original identity.
                    let live:Vec<_>=runs.iter().enumerate().filter_map(|(i,r)|
                        (!p.remove.contains(&r.segment)).then_some(i)).collect();
                    assert_eq!(live,runs.iter().enumerate().filter_map(|(i,_)|p.keep_runs[i].then_some(i)).collect::<Vec<_>>());
                    let mut old_pos=0;let mut new_pos=0;
                    for (snap,&keep) in snaps.iter().zip(&p.keep_snapshots){
                        if keep{
                            assert_eq!(&live[new_pos..new_pos+snap.runs],
                                &(old_pos..old_pos+snap.runs).collect::<Vec<_>>());
                            new_pos+=snap.runs;
                        }
                        old_pos+=snap.runs;
                    }
                    for (seg,page) in pages.iter().enumerate(){
                        let count=live.iter().map(|&i|runs[i]).filter(|r|r.segment==seg)
                            .map(|r|r.length).sum::<u64>();
                        assert_eq!(count,if p.remove.contains(&seg){0}else{page.rows});
                    }
                }
            }
        }
    }
}
