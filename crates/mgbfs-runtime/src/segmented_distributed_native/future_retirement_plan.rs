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
