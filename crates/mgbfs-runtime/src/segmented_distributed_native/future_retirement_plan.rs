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
