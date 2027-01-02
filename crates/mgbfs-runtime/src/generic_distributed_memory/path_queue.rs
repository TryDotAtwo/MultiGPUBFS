//! Shared cold admission for HASH, rolling history and compact path searches.
//!
//! H_i(b) is admitted history on rank i at common parent batch b.
//! E(b) is the producer's actual edge capacity in complete label sets.
//! H is nonincreasing while E is nondecreasing. Maximize the smaller
//! retained fraction of H_i(1) and the useful issue width. This is the
//! minimax relative loss over all nonnegative prices on those resource
//! fractions, including either extreme. No probability of completion,
//! throughput or model of eventual graph size is inferred here.
use super::{
    compact_producer_factor, owner_cuts_for_plans, GenericDistributedMemoryPlan as Plan,
    HistoryMemory,
};
use mgbfs_core::Result;
use serde_json::{json, Value};
use std::cmp::Ordering;

fn compare(a: (u32, u32), b: (u32, u32)) -> Ordering {
    (u64::from(a.0) * u64::from(b.1)).cmp(&(u64::from(b.0) * u64::from(a.1)))
}

// Monotone predicate, true at the lower endpoint.
fn last_true(
    mut lo: u32,
    mut hi: u32,
    mut predicate: impl FnMut(u32) -> Result<bool>,
) -> Result<u32> {
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if predicate(mid)? {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Ok(lo)
}

// PacketRuntime::new limits its producer independently of the shared
// transmission windows. Neither partial parents nor padded rows issue.
fn edges(p: &Plan, generators: u32) -> u32 {
    if !p.compact_transport && !p.dense_local_direct_rank {
        return p.batch * generators;
    }
    let banks = if p.dense_local_direct_rank {
        1
    } else {
        compact_producer_factor(p.world)
    };
    let rows = p.queue_capacity.saturating_mul(banks).min(0x7fff_fffe);
    p.batch.min((rows / generators).max(1)) * generators
}

fn history(plans: &[Plan], baseline: &[Plan]) -> (u32, u32) {
    plans
        .iter()
        .zip(baseline)
        .map(|(p, q)| (p.capacity, q.capacity))
        .min_by(|a, b| compare(*a, *b))
        .unwrap()
}

/// The registration of one rank with a larger logical world is also
/// supported by the single-rank admission API. It supplies no peer data.
pub(crate) fn admit(
    world: u32,
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
    layers: u32,
    memory: HistoryMemory,
    inventory: Option<&[Value]>,
    requested_batch: Option<u32>,
    parent_kernel: bool,
    segmented_path: bool,
) -> Result<(Vec<Plan>, Vec<u64>, Value)> {
    if !(1..=128).contains(&world)
        || free.is_empty()
        || free.len() > world as usize
        || inventory.is_some_and(|items| items.len() != free.len())
    {
        return Err("GENERIC_HETEROGENEOUS_WORLD".into());
    }
    if generators == 0 || generators >= 0x7fff_ffff {
        return Err("SEGMENT_PACKET_GENERATOR_RANGE".into());
    }
    let at = |batch| -> Result<Vec<Plan>> {
        free.iter()
            .map(|&bytes| {
                Plan::automatic_storage_fixed_batch_with_history_memory(
                    elements,
                    world,
                    shards,
                    generators,
                    generator_bytes,
                    bytes,
                    upper,
                    state_bytes,
                    batch,
                    layers,
                    memory,
                )
            })
            .collect()
    };
    // Price a trial's actual tile, including smaller tiles. Do not carry
    // forward the history size or the owner cuts of a different tile.
    if let Some(batch) = requested_batch {
        let plans = at(batch)?;
        if plans.iter().any(|p| p.batch != batch) {
            return Err("REQUESTED_BATCH_EXCEEDS_ADMISSION".into());
        }
        let cuts = owner_cuts_for_plans(&plans);
        return Ok((plans, cuts, Value::Null));
    }
    let floor = at(1)?;
    let limit = floor
        .iter()
        .map(|p| p.capacity)
        .min()
        .unwrap()
        .min(0x7fff_fffe / generators);
    let limit = floor[0].path_batch_ceiling(limit, generators, |key| std::env::var(key).ok())?;
    // One whole-domain arena per rank is a sufficient storage witness
    // even under extreme skew. Never exchange that witness for a wider tile.
    let preserve = upper.is_some_and(|n| floor.iter().all(|p| u64::from(p.capacity) >= n));
    // Aggregate storage is necessary, not sufficient, for a domain split
    // across owners. Do not lose even this weaker witness due to batching.
    let aggregate = |plans: &[Plan]| plans.iter().map(|p| u64::from(p.capacity)).sum::<u64>();
    let cover = upper.is_some_and(|n| free.len() == world as usize && aggregate(&floor) >= n);
    let feasible = last_true(1, limit, |b| {
        let plans = at(b)?;
        Ok((!cover || aggregate(&plans) >= upper.unwrap())
            && plans
                .iter()
                .zip(&floor)
                .all(|(p, q)| p.batch == b && (!preserve || p.capacity == q.capacity)))
    })?;
    let max_edges = edges(&at(feasible)?[0], generators);
    // Some segmented kernels traverse all labels per parent. A single
    // wave of distinct parents also exposes at least one wave for the
    // split kernels. This is a cold resource objective, never a restriction
    // on the tile a measured execution may request.
    let rows_per_thread = if parent_kernel { generators } else { 1 };
    let threads = inventory.and_then(|items| {
        items
            .iter()
            .map(|item| {
                item["sm_count"]
                    .as_u64()?
                    .checked_mul(item["threads_per_sm"].as_u64()?)
                    .filter(|&n| n > 0)
            })
            .collect::<Option<Vec<_>>>()
    });
    let target = threads
        .as_ref()
        .and_then(|v| v.iter().max().copied())
        .map_or(max_edges, |n| {
            n.saturating_mul(u64::from(rows_per_thread))
                .min(u64::from(max_edges)) as u32
        });
    let issue = |p: &Plan| (edges(p, generators).min(target), target);
    let left = last_true(1, feasible, |b| {
        let plans = at(b)?;
        Ok(compare(issue(&plans[0]), history(&plans, &floor)) != Ordering::Greater)
    })?;
    // The maximum of the lower envelope is at the crossing or one
    // integer before it. Ties keep the wider history.
    let left_score = issue(&at(left)?[0]);
    let right = (left + 1).min(feasible);
    let best = if compare(history(&at(right)?, &floor), left_score) == Ordering::Greater {
        right
    } else {
        left
    };
    let chosen_issue = issue(&at(best)?[0]).0;
    // At a plateau, the earliest plan with this useful producer width
    // holds at least as much history and pays for no unused extra windows.
    let first = if issue(&floor[0]).0 == chosen_issue {
        1
    } else {
        1 + last_true(1, best, |b| Ok(issue(&at(b)?[0]).0 < chosen_issue))?
    };
    let plans = at(first)?;
    let cuts = owner_cuts_for_plans(&plans);
    let note = json!({
        "method": if segmented_path {
            "SEGMENTED_PATH_RESOURCE_ENVELOPE_V1"
        } else {
            "COMMON_RESOURCE_ENVELOPE_V1"
        },
        "scope": "PLAN_ONLY",
        "domain_fits_each_minimum_queue_plan": preserve,
        "domain_fits_total_minimum_queue_storage": cover,
        "producer_rows_per_thread": rows_per_thread,
        "max_history_rows_by_rank": floor.iter().map(|p| p.capacity).collect::<Vec<_>>(),
        "resident_thread_limits": threads,
        "largest_common_batch": feasible,
        "producer_target_rows": target,
        "producer_rows": edges(&plans[0], generators),
        "batch": first,
        "queue_rows": plans[0].queue_capacity,
    });
    Ok((plans, cuts, note))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactive_orbit_upper_does_not_change_cold_default_geometry(){
        let reserve=crate::generic_memory::admission_reserve_bytes().unwrap();
        // Construct varied feasible byte budgets from actual layouts.
        // The orbit upper is greater than the maximum aggregate
        // capacity of *any* rank plan, independently of free memory.
        for world in [1u32,2,3,5]{
            for elements in [1u32,16,25,56]{
                let generators=7;
                let generator_bytes=8192;
                let free=(0..world).map(|i|
                    Plan::with_storage_history(elements,world,1,100+i*37,11,generators,
                        generator_bytes,1,1).unwrap().device_bytes+reserve).collect::<Vec<_>>();
                let inventory=(0..world).map(|i|json!({"sm_count":3+i,"threads_per_sm":16})).collect::<Vec<_>>();
                let solve=|upper|admit(world,elements,1,generators,generator_bytes,&free,
                    upper,1,1,HistoryMemory::one_history(0),Some(&inventory),None,true,false).unwrap();
                let a=solve(None);
                for upper in [Some(u64::from(world)*u64::from(crate::generic_memory::MAX_ARENA_CAPACITY)+1),Some(u64::MAX)]{
                    let b=solve(upper);
                    assert_eq!(serde_json::to_value(&a.0).unwrap(),serde_json::to_value(&b.0).unwrap());
                    assert_eq!(a.1,b.1);assert_eq!(a.2,b.2);
                }
            }
        }
    }

    #[test]
    fn crossing_matches_exhaustive_heterogeneous_frontier() {
        // Independent oracle over integer pairs, including hash-table steps
        // and complete-parent rounding. Free bytes come from valid plans.
        let reserve = crate::generic_memory::admission_reserve_bytes().unwrap();
        let plan = |capacity, batch| {
            Plan::with_storage_history(7, 2, 1, capacity, batch, 3, 0, 1, 1).unwrap()
        };
        let memory = HistoryMemory::one_history(5);
        let bytes = |p: &Plan| memory.required_bytes(p).unwrap();
        let budgets = [bytes(&plan(37, 7)), bytes(&plan(55, 12))];
        let free = budgets.map(|n| n + reserve);
        let inventory = [
            json!({"sm_count": 2, "threads_per_sm": 6}),
            json!({"sm_count": 3, "threads_per_sm": 5}),
        ];
        let solve = |batch, upper| {
            admit(
                2,
                7,
                1,
                3,
                0,
                &free,
                upper,
                1,
                1,
                memory,
                Some(&inventory),
                batch,
                true,
                false,
            )
        };
        let (chosen, cuts, note) = solve(None, None).unwrap();
        let mut points = Vec::new();
        for b in 1..=budgets[0] as u32 / 8 {
            let cs = budgets.map(|budget| {
                (b..=budget as u32 / 8)
                    .take_while(|&c| bytes(&plan(c, b)) <= budget)
                    .last()
                    .unwrap_or(0)
            });
            if cs.contains(&0) {
                break;
            }
            points.push((b, cs));
        }
        let target = 15.min(points.last().unwrap().0);
        let score = |b: u32, c: [u32; 2]| {
            [
                (b.min(target), target),
                (c[0], points[0].1[0]),
                (c[1], points[0].1[1]),
            ]
            .into_iter()
            .min_by(|x, y| compare(*x, *y))
            .unwrap()
        };
        let best = score(chosen[0].batch, [chosen[0].capacity, chosen[1].capacity]);
        assert!(points
            .iter()
            .all(|&(b, c)| compare(best, score(b, c)) != Ordering::Less));
        assert_eq!(note["largest_common_batch"], points.last().unwrap().0);
        assert_eq!(chosen[0].batch, chosen[1].batch);
        assert_eq!(cuts, owner_cuts_for_plans(&chosen));
        for (b, c) in [points[0], *points.last().unwrap()] {
            let (trial, _, _) = solve(Some(b), None).unwrap();
            assert_eq!(trial.iter().map(|p| p.capacity).collect::<Vec<_>>(), c);
            assert!(trial.iter().all(|p| p.batch == b));
        }
        let width = points.last().unwrap().0;
        assert!(solve(Some(width + 1), None).is_err());
        let n = u64::from(points[0].1[0]);
        let (full, _, _) = solve(None, Some(n)).unwrap();
        assert!(full.iter().all(|p| u64::from(p.capacity) == n));
        let total = points[0].1.into_iter().map(u64::from).sum();
        let (covered, _, _) = solve(None, Some(total)).unwrap();
        assert_eq!(
            covered.iter().map(|p| u64::from(p.capacity)).sum::<u64>(),
            total
        );
    }

    #[test]
    fn queue_index_overflow_is_an_upper_bound_not_a_planner_error() {
        let p = Plan::automatic_storage(7, 2, 7, 19, 0, 96u64 << 30, None, 1).unwrap();
        assert!(u64::from(p.batch) * 19 > (1 << 20));
        assert!(u64::from(p.queue_capacity) * 14 < 0x7fff_ffff);
        p.validate(19).unwrap();
    }
}
