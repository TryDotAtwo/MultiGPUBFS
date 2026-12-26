//! Cold admission for implicit compact segmented path searches.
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
    let rows = p
        .queue_capacity
        .saturating_mul(compact_producer_factor(p.world))
        .min(0x7fff_fffe);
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

pub(crate) fn plan(
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
    memory: HistoryMemory,
    inventory: &[Value],
) -> Result<(Vec<Plan>, Vec<u64>, Value)> {
    if free.len() != inventory.len()
        || !(2..=128).contains(&free.len())
        || generators == 0
        || generators >= 0x7fff_ffff
    {
        return Err("SEGMENT_PACKET_GENERATOR_RANGE".into());
    }
    let world = free.len() as u32;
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
                    1,
                    memory,
                )
            })
            .collect()
    };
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
    let feasible = last_true(1, limit, |b| {
        let plans = at(b)?;
        Ok(plans
            .iter()
            .zip(&floor)
            .all(|(p, q)| p.batch == b && (!preserve || p.capacity == q.capacity)))
    })?;
    let max_edges = edges(&at(feasible)?[0], generators);
    // One producer slot is one thread of prepare(). This is a hardware
    // upper bound on simultaneous threads, not achieved occupancy. With
    // incomplete inventory the only supported ceiling is feasible work.
    let threads = inventory
        .iter()
        .map(|item| {
            item["sm_count"]
                .as_u64()?
                .checked_mul(item["threads_per_sm"].as_u64()?)
                .filter(|&n| n > 0)
        })
        .collect::<Option<Vec<_>>>();
    let target = threads
        .as_ref()
        .and_then(|v| v.iter().max().copied())
        .map_or(max_edges, |n| n.min(u64::from(max_edges)) as u32);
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
        "method": "SEGMENTED_PATH_RESOURCE_ENVELOPE_V1",
        "scope": "PLAN_ONLY",
        "domain_fits_each_minimum_queue_plan": preserve,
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
