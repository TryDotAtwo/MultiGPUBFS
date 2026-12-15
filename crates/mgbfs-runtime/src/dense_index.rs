//! Layer-local index choice. Both valid summaries cover exactly the same
//! committed frontier. Neither summary is a visited set.

pub(crate) const ACTIVE_PAGE_TILES: u64 = 128;

/// Use a grouped scan instead of sorting an unsaturated tile list only when
/// the pages are sufficiently clustered. Traffic model for prefix building:
/// * each tile reads eight u64s; grouped scan writes a u16 tile offset;
/// * list mode also reads a u32 id, sorts u32 keys (at least two passes)
///   and writes/counts/scans u64 offsets;
/// * even empty pages pay a group entry and scan. Charge the entire last
///   page and require 20% headroom for dispatch and scatter uncertainty.
/// All inputs come from the preceding frontier, with no speculative scan.
pub(crate) fn prefer_pages(tiles: u64, count: u32, pages: u32, page_capacity: u32) -> bool {
    if count <= 128 || pages == 0 || pages >= page_capacity {
        return false;
    }
    let listed = u64::from(count);
    let occupied = u64::from(pages) * ACTIVE_PAGE_TILES;
    if listed > occupied || listed > tiles {
        return false;
    }
    let list_bytes = listed * (64 + 4 + 2 * 8 + 3 * 8);
    let scan_bytes = occupied * (64 + 2);
    // A page header and the global inclusive scan touch all groups.
    let groups = tiles.div_ceil(ACTIVE_PAGE_TILES);
    let group_bytes = groups.saturating_mul(32);
    scan_bytes.saturating_add(group_bytes) <= list_bytes * 4 / 5
}

#[cfg(test)]
mod tests {
    use super::prefer_pages;

    #[test]
    fn clustering_and_complete_summaries_are_required() {
        let tiles = 1 << 20;
        assert!(prefer_pages(tiles, 32768, 256, 4096));
        assert!(!prefer_pages(tiles, 32768, 1024, 4096));
        assert!(!prefer_pages(tiles, 32768, 256, 256));
        assert!(!prefer_pages(tiles, 32768, 0, 4096));
        assert!(!prefer_pages(tiles, 32769, 256, 4096));
        assert!(!prefer_pages(tiles, 128, 1, 4096));
        assert!(!prefer_pages(u64::MAX, 32768, 256, 4096));
    }
}
