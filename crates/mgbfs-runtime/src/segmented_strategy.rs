//! Strategy selection and wave-level retry decisions shared by CPU tests
//! and the native segmented execution path.
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) const DENSE_ARCHIVE_MODE: &str = "ranked-materialize-v1";

// Shared by live admission and the one bounded GPU export allocation. This
// layout is independent of the two-bit or three-plane frontier representation.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[derive(Debug)]
pub(crate) struct DenseArchiveLayout {
    pub(crate) rows: u32,
    pub(crate) bytes: usize,
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
impl DenseArchiveLayout {
    pub(crate) fn new(elements: u32, owner_len: u64) -> mgbfs_core::Result<Self> {
        let row_bytes = (elements as usize)
            .checked_mul(std::mem::size_of::<i64>())
            .filter(|&bytes| bytes != 0)
            .ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        let chunk_rows = (crate::state_archive::CHUNK_BYTES / row_bytes).max(1);
        let rows = u32::try_from(owner_len.min(chunk_rows as u64))
            .map_err(|_| "DENSE_BITMAP_SAMPLE_SIZE")?;
        let bytes = (rows as usize)
            .checked_mul(row_bytes)
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<u32>()))
            .ok_or("DENSE_BITMAP_SAMPLE_SIZE")?;
        Ok(Self { rows, bytes })
    }
}

/// Preserve the compact packet convention `local * world + owner` while
/// assigning contiguous ordinal ranges to logical owners.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn balanced_interval_owner_id(
    rank: u64,
    world: u32,
    total: u64,
) -> mgbfs_core::Result<u64> {
    if world == 0 || rank >= total {
        return Err("BITMAP_OWNER_INTERVAL_RANK_RANGE".into());
    }
    let world = u64::from(world);
    let rows = total / world;
    let extra = total % world;
    let wide = rows * extra + extra;
    let (owner, local) = if rank < wide {
        (rank / (rows + 1), rank % (rows + 1))
    } else {
        (extra + (rank - wide) / rows, (rank - wide) % rows)
    };
    local
        .checked_mul(world)
        .and_then(|offset| offset.checked_add(owner))
        .filter(|&id| id < total)
        .ok_or_else(|| "BITMAP_OWNER_INTERVAL_ID_RANGE".into())
}

/// Invert the same balanced partition for a decoded terminal sample.
/// Local range validation is essential: a stale local ID must never
/// spill into the following owner's interval, even for a partial bin.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn balanced_interval_ordinal(
    owner: u32,
    local: u64,
    world: u32,
    total: u64,
) -> mgbfs_core::Result<u64> {
    if owner >= world {
        return Err("BITMAP_OWNER_INTERVAL_OWNER_RANGE".into());
    }
    let (owner, world) = (u64::from(owner), u64::from(world));
    let (rows, extra) = (total / world, total % world);
    if local >= rows + u64::from(owner < extra) {
        return Err("BITMAP_OWNER_INTERVAL_LOCAL_RANGE".into());
    }
    // These nonnegative terms sum to a value below total.
    Ok(owner * rows + owner.min(extra) + local)
}

#[cfg(test)]
mod dense_archive_tests {
    use super::{balanced_interval_ordinal, balanced_interval_owner_id, DenseArchiveLayout};

    #[test]
    fn dense_archive_layout_bounds_actual_export_without_frontier_sized_storage() {
        let short = DenseArchiveLayout::new(3, 5).unwrap();
        assert_eq!((short.rows, short.bytes), (5, 5 * 3 * 8 + 4));
        let large = DenseArchiveLayout::new(3, u64::MAX).unwrap();
        assert_eq!(large.rows, (128 * 1024 / (3 * 8)) as u32);
        assert_eq!(large.bytes, large.rows as usize * 3 * 8 + 4);
        assert!(large.bytes <= 128 * 1024 + 4);
        // An original state wider than the target chunk still needs one exact
        // row; an empty owner never allocates this layout in live admission.
        let wide = DenseArchiveLayout::new(20_000, u64::MAX).unwrap();
        assert_eq!((wide.rows, wide.bytes), (1, 20_000 * 8 + 4));
        assert_eq!(
            DenseArchiveLayout::new(0, 1).unwrap_err(),
            "DENSE_BITMAP_SAMPLE_SIZE"
        );
    }

    #[test]
    fn dense_archive_interval_mapping_preserves_each_original_rank() {
        // These are the production mapper's interval endpoints, including
        // unequal owners, empty owners and a domain beyond 32-bit IDs. The
        // exporter restores begin+local before decoding the original state.
        for (total, world) in [
            (27u64, 1u32),
            (27, 2),
            (27, 8),
            (3, 8),
            ((1u64 << 32) + 17, 128),
            (u64::MAX, 3),
        ] {
            let mut begin = 0;
            for owner in 0..world {
                let rows = total / u64::from(world)
                    + u64::from(u64::from(owner) < total % u64::from(world));
                if rows != 0 {
                    for local in [0, rows / 2, rows - 1] {
                        let ordinal = begin + local;
                        let packet = balanced_interval_owner_id(ordinal, world, total).unwrap();
                        assert_eq!(packet % u64::from(world), u64::from(owner));
                        assert_eq!(packet / u64::from(world), local);
                        assert_eq!(
                            balanced_interval_ordinal(
                                owner,
                                packet / u64::from(world),
                                world,
                                total
                            )
                            .unwrap(),
                            ordinal
                        );
                    }
                }
                assert!(balanced_interval_ordinal(owner, rows, world, total).is_err());
                begin += rows;
            }
            assert!(balanced_interval_ordinal(world, 0, world, total).is_err());
            assert_eq!(begin, total);
            assert!(balanced_interval_owner_id(total, world, total).is_err());
        }
        assert!(balanced_interval_owner_id(0, 0, 1).is_err());
    }

    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    #[test]
    fn dense_archive_capability_never_claims_an_unavailable_native_consumer() {
        assert!(!super::bitmap_dense_ranked_colors_archive_abi_ready());
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn same_node_distinct_devices<'a>(
    devices: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> bool {
    let mut devices = devices.into_iter();
    let Some((boot, pci)) = devices.next() else {
        return false;
    };
    let mut seen = std::collections::BTreeSet::from([pci]);
    !boot.is_empty()
        && !pci.is_empty()
        && devices
            .all(|(node, address)| node == boot && !address.is_empty() && seen.insert(address))
}

#[test]
fn multi_rank_generation_requires_one_node_and_distinct_gpus() {
    let devices = [
        ("node-a", "1"),
        ("node-a", "2"),
        ("node-a", "3"),
        ("node-a", "4"),
    ];
    assert!(same_node_distinct_devices(devices));
    assert!(!same_node_distinct_devices([devices[0], ("node-b", "2")]));
    assert!(!same_node_distinct_devices([
        devices[0], devices[1], devices[0]
    ]));
    assert!(!same_node_distinct_devices([devices[0], ("node-a", "")]));
    assert!(!same_node_distinct_devices([("", "1")]));
    assert!(!same_node_distinct_devices([]));
}

/// Copy the same exact ranks in every bitmap plane. Offsets are in u64 words
/// relative to each rank's plane, independent of its padding and GPU rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitmapOwnerCopy {
    pub source: usize,
    pub destination: usize,
    pub source_word: u64,
    pub destination_word: u64,
    pub words: u64,
}

// Tiny tiles mostly measure fixed launch/setup cost. Avoid extrapolating
// their apparent per-parent time into the next layer's larger frontier.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) const MIN_GENERATION_TIMED_PARENTS: u64 = 32;

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn generation_rate_sample(elapsed_ns: u64, parents: u64) -> u32 {
    if parents < MIN_GENERATION_TIMED_PARENTS {
        return 0;
    }
    elapsed_ns.div_ceil(parents).min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
#[test]
fn compact_generation_feedback_rejects_fixed_cost_micro_samples() {
    let elapsed = 64_000;
    for parents in [1, 10, MIN_GENERATION_TIMED_PARENTS - 1] {
        let word = encode_boundary_generation_rate(generation_rate_sample(elapsed, parents), true);
        assert_eq!(decode_boundary_generation_rate(word, true), 0);
    }
    assert_eq!(
        generation_rate_sample(elapsed, MIN_GENERATION_TIMED_PARENTS),
        2_000
    );
    assert_eq!(generation_rate_sample(0, MIN_GENERATION_TIMED_PARENTS), 0);
}

/// Bit 15 belongs to the stop portion in both ordinary and staged words.
/// Only an agreed owner-capacity stop may discard a drained packet layer.
pub(crate) const PACKET_DISCARD_RESOURCE: u64 = 1 << 15;

pub(crate) fn packet_discard_stop(
    words: &[u64],
    stride: usize,
    staged: bool,
) -> Result<Option<u32>, String> {
    if !words
        .chunks_exact(stride)
        .any(|rank| rank[1] & PACKET_DISCARD_RESOURCE != 0)
    {
        return Ok(None);
    }
    let mut stop = 0;
    let mask = if staged {
        u16::MAX as u64
    } else {
        u32::MAX as u64
    };
    for rank in words.chunks_exact(stride) {
        match rank[1] & mask & !PACKET_DISCARD_RESOURCE {
            0 | 3 => {} // A profile depth cap applies only to a committed layer.
            1 => stop = stop.max(1),
            2 => stop = 2,
            _ => return Err("SEGMENTED_PACKET_CAPACITY_STOP".into()),
        }
    }
    Ok(Some(stop))
}

#[test]
fn packet_capacity_discards_before_counts_and_keeps_real_stops() {
    let discarded = PACKET_DISCARD_RESOURCE;
    let rate = encode_boundary_generation_rate(u32::MAX, false);
    assert_eq!(packet_discard_stop(&[5, rate, 0, 3], 2, false), Ok(None));
    let mut ranks = [5, rate, 0, discarded | 3];
    assert_eq!(packet_discard_stop(&ranks, 2, false), Ok(Some(0)));
    ranks[1] |= 1;
    assert_eq!(packet_discard_stop(&ranks, 2, false), Ok(Some(1)));
    let staged = [0, discarded | (31 << 16), 9, 0, 3, 2, 0, 1];
    assert_eq!(packet_discard_stop(&staged, 4, true), Ok(Some(2)));
    assert!(packet_discard_stop(&[0, discarded | 4], 2, false).is_err());
}

/// The second packet boundary word has a 32-bit status and a 32-bit rate.
/// Parent delegation shares the upper half with its 16-bit locality sample.
pub(crate) fn encode_boundary_generation_rate(rate: u32, staged: bool) -> u64 {
    let rate = if staged {
        rate.div_ceil(16).min(u32::from(u16::MAX))
    } else {
        rate
    };
    u64::from(rate) << 32
}

pub(crate) fn decode_boundary_generation_rate(word: u64, staged: bool) -> u32 {
    let rate = (word >> 32) as u32;
    if staged {
        u32::from(rate as u16) * 16
    } else {
        rate
    }
}

/// Logical bitmap references on the hottest source and destination. Push
/// assigns one visited decision to every unfiltered transition. Pull reads
/// visited and writes visited and next for each word, plus at most one
/// frontier reference per inverse label per unit. In the scalar mixed kernel
/// each unit is an unseen bit. In a word-permutation kernel it is a word.
/// These are logical contacts, never a byte count at DRAM or a time bound.
pub(crate) fn dense_pull_contacts_favor_inverse(
    owner_words: u64,
    inverse_units: u64,
    max_frontier: u64,
    moves: u32,
) -> bool {
    let moves = u128::from(moves);
    let scan = u128::from(owner_words);
    let pull = scan + scan + scan + u128::from(inverse_units) * moves;
    let push = u128::from(max_frontier) * moves;
    inverse_units != 0 && pull < push
}

#[test]
fn dense_pull_contacts_charge_scan_and_keep_push_on_equality() {
    // One read and two writes plus two inverse probes per label.
    assert!(dense_pull_contacts_favor_inverse(1, 2, 3, 4));
    assert!(!dense_pull_contacts_favor_inverse(1, 2, 3, 3));
    assert!(!dense_pull_contacts_favor_inverse(2, 2, 3, 4));
    assert!(!dense_pull_contacts_favor_inverse(1, 0, 3, 4));
    assert!(!dense_pull_contacts_favor_inverse(
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u32::MAX
    ));
}

/// Count the current expansion and at most one more per unseen rank, subject
/// to the pilot cutoff and the forecast horizon of eight layers.
pub(crate) fn dense_owner_swap_horizon(
    domain: u64,
    visited_count: u64,
    depth: u64,
    profile_max_layers: Option<u32>,
) -> u64 {
    let max_expansions = domain.saturating_sub(visited_count).min(7) + 1;
    profile_max_layers.map_or(max_expansions, |limit| {
        u64::from(limit).saturating_sub(depth).min(max_expansions)
    })
}

#[test]
fn dense_owner_swap_horizon_respects_both_bounds() {
    assert_eq!(dense_owner_swap_horizon(100, 10, 6, None), 8);
    assert_eq!(dense_owner_swap_horizon(100, 98, 6, None), 3);
    assert_eq!(dense_owner_swap_horizon(100, 100, 6, None), 1);
    assert_eq!(dense_owner_swap_horizon(100, 98, 6, Some(8)), 2);
    assert_eq!(dense_owner_swap_horizon(100, 98, 6, Some(6)), 0);
}

/// Require both recent frontiers to favor the same physical owner permutation.
/// Returns the conservative estimated saving per layer, before migration.
pub fn dense_owner_swap_saving(
    current: &[u64],
    previous: &[u64],
    rank_ns_per_parent: &[u32],
    pair: (usize, usize),
) -> u128 {
    let (left, right) = pair;
    if current.len() != previous.len()
        || current.len() != rank_ns_per_parent.len()
        || left >= current.len()
        || right >= current.len()
        || left == right
    {
        return 0;
    }
    // An idle rank outside the pair contributes zero in both assignments.
    // Both swapped workers still need rates for their prospective work.
    if rank_ns_per_parent.iter().enumerate().any(|(rank, &rate)| {
        rate == 0 && (rank == left || rank == right || current[rank] != 0 || previous[rank] != 0)
    }) {
        return 0;
    }
    let layer_saving = |counts: &[u64]| {
        let time = |owner: usize, rank: usize| {
            u128::from(counts[owner]) * u128::from(rank_ns_per_parent[rank])
        };
        let other = (0..counts.len())
            .filter(|&rank| rank != left && rank != right)
            .map(|rank| time(rank, rank))
            .max()
            .unwrap_or(0);
        other
            .max(time(left, left))
            .max(time(right, right))
            .saturating_sub(other.max(time(left, right)).max(time(right, left)))
    };
    layer_saving(current).min(layer_saving(previous))
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[derive(Default)]
pub(crate) struct DenseOwnerGenerationRates {
    latest: Vec<u32>,
    previous: Vec<u32>,
}

/// Local monotonic intervals, gathered only at an already drained boundary.
/// The estimate discounts the source tail by the observed post-source drain.
/// It is a conservative heuristic, not a certificate of future layer cost.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[derive(Default)]
pub(crate) struct DenseOwnerPipelineTimes {
    latest: Vec<[u64; 2]>,
    previous: Vec<[u64; 2]>,
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
impl DenseOwnerPipelineTimes {
    pub(crate) fn record(&mut self, times: Vec<[u64; 2]>) {
        self.previous = std::mem::replace(&mut self.latest, times);
    }

    pub(crate) fn saving_cap(&self, pair: (usize, usize)) -> u128 {
        let exposure = |times: &[[u64; 2]]| {
            let (left, right) = pair;
            if times.len() < 2
                || left >= times.len()
                || right >= times.len()
                || left == right
                || times
                    .iter()
                    .any(|&[source, committed]| source == 0 || committed < source)
            {
                return 0;
            }
            let critical = (0..times.len()).max_by_key(|&rank| times[rank][0]).unwrap();
            if critical != left {
                return 0;
            }
            let source_end = times[critical][0];
            let other_end = times
                .iter()
                .enumerate()
                .filter(|&(rank, _)| rank != critical)
                .map(|(_, time)| time[0])
                .max()
                .unwrap_or(source_end);
            let drain = times
                .iter()
                .map(|time| time[1])
                .max()
                .unwrap_or(source_end)
                .saturating_sub(source_end);
            source_end.saturating_sub(other_end).saturating_sub(drain)
        };
        u128::from(exposure(&self.latest).min(exposure(&self.previous)))
    }

    pub(crate) fn invalidate(&mut self) {
        self.latest.clear();
        self.previous.clear();
    }
}

#[test]
fn dense_owner_pipeline_rejects_drain_dominated_and_unobserved_payoff() {
    let mut times = DenseOwnerPipelineTimes::default();
    assert_eq!(times.saving_cap((0, 1)), 0);
    times.record(vec![[8_000_000, 40_000_000], [2_000_000, 40_000_000]]);
    times.record(vec![[9_000_000, 40_000_000], [2_000_000, 40_000_000]]);
    assert_eq!(times.saving_cap((0, 1)), 0);
    times.record(vec![[20_000_000, 21_000_000], [2_000_000, 21_000_000]]);
    assert_eq!(times.saving_cap((0, 1)), 0);
    times.record(vec![[18_000_000, 20_000_000], [3_000_000, 20_000_000]]);
    assert_eq!(times.saving_cap((0, 1)), 13_000_000);
    assert_eq!(times.saving_cap((0, 2)), 0);
    times.invalidate();
    assert_eq!(times.saving_cap((0, 1)), 0);
}

#[test]
fn dense_owner_pipeline_does_not_credit_an_unmoved_or_equal_source() {
    let mut times = DenseOwnerPipelineTimes::default();
    times.record(vec![[10, 21], [10, 21], [20, 21]]);
    times.record(vec![[10, 21], [10, 21], [20, 21]]);
    assert_eq!(times.saving_cap((0, 1)), 0);
    assert_eq!(times.saving_cap((0, 2)), 0);
    assert_eq!(times.saving_cap((2, 0)), 9);
    times.record(vec![[10, 10], [10, 10], [10, 10]]);
    assert_eq!(times.saving_cap((0, 2)), 0);
    times.record(vec![[20, 19], [10, 21], [10, 21]]);
    assert_eq!(times.saving_cap((0, 2)), 0);
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
impl DenseOwnerGenerationRates {
    pub(crate) fn record(&mut self, rates: Vec<u32>) {
        self.previous = std::mem::replace(&mut self.latest, rates);
    }

    pub(crate) fn latest(&self) -> &[u32] {
        &self.latest
    }

    pub(crate) fn estimate(
        &self,
        current: &[u64],
        previous: &[u64],
        pair: (usize, usize),
    ) -> (u128, u32) {
        // Missing or reversed evidence in either source layer prevents a
        // swap. Cost the projected frontiers under both recent observations.
        let saving = dense_owner_swap_saving(current, previous, &self.latest, pair).min(
            dense_owner_swap_saving(current, previous, &self.previous, pair),
        );
        if saving == 0 {
            return (0, 0);
        }
        let (left, right) = pair;
        let rate_difference = self.latest[left]
            .abs_diff(self.latest[right])
            .min(self.previous[left].abs_diff(self.previous[right]));
        (saving, rate_difference)
    }

    pub(crate) fn invalidate_moved_ranks(&mut self, left: usize, right: usize) {
        for rates in [&mut self.latest, &mut self.previous] {
            for rank in [left, right] {
                if let Some(rate) = rates.get_mut(rank) {
                    *rate = 0;
                }
            }
        }
    }
}

#[test]
fn dense_owner_swap_requires_recent_rates_in_both_source_layers() {
    let current = [5_000, 500];
    let previous = [4_500, 500];
    let pair = (0, 1);
    let mut rates = DenseOwnerGenerationRates::default();
    rates.record(vec![14, 5]);
    assert_eq!(rates.estimate(&current, &previous, pair), (0, 0));
    rates.record(vec![12, 5]);
    assert_eq!(rates.latest(), &[12, 5]);
    assert_eq!(rates.estimate(&current, &previous, pair), (31_500, 7));

    // This helper could previously retain its old fast rate while idle or
    // undersampled. Require recovery in two layers before moving history.
    rates.record(vec![14, 0]);
    assert_eq!(rates.estimate(&current, &previous, pair), (0, 0));
    rates.record(vec![14, 5]);
    assert_eq!(rates.estimate(&current, &previous, pair), (0, 0));
    rates.record(vec![14, 5]);
    assert_eq!(rates.estimate(&current, &previous, pair), (40_500, 9));
    rates.record(vec![5, 14]);
    assert_eq!(rates.estimate(&current, &previous, pair), (0, 0));
    rates.record(vec![14, 5]);
    rates.record(vec![14, 5]);
    rates.invalidate_moved_ranks(0, 1);
    assert_eq!(rates.latest(), &[0, 0]);
    assert_eq!(rates.estimate(&current, &previous, pair), (0, 0));
}

#[test]
fn dense_owner_swap_requires_persistent_skew_and_different_rank_costs() {
    assert_eq!(
        dense_owner_swap_saving(&[100, 10], &[90, 20], &[10, 1], (0, 1)),
        700
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10], &[10, 100], &[10, 1], (0, 1)),
        0
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10], &[90, 20], &[10, 10], (0, 1)),
        0
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10], &[90, 20], &[10, 0], (0, 1)),
        0
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10, 0], &[90, 20, 0], &[10, 1, 0], (0, 1)),
        700
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10, 0], &[90, 20, 1], &[10, 1, 0], (0, 1)),
        0
    );
    assert_eq!(
        dense_owner_swap_saving(&[100, 10, 100], &[90, 20, 95], &[10, 1, 10], (0, 1)),
        0
    );
}

#[test]
fn dense_owner_forecast_preserves_distinct_fast_generation_rates() {
    let current = [5_000, 500];
    let previous = [4_500, 500];
    let observed = [14, 5];
    let rates = observed.map(|rate| {
        let word = 2 | encode_boundary_generation_rate(rate, false);
        assert_eq!(word as u32, 2);
        decode_boundary_generation_rate(word, false)
    });
    assert_eq!(rates, observed);
    assert_eq!(
        dense_owner_swap_saving(&current, &previous, &rates, (0, 1)),
        40_500
    );

    let staged_rates = observed.map(|rate| {
        let word = (947 << 48) | encode_boundary_generation_rate(rate, true);
        assert_eq!(word >> 48, 947);
        decode_boundary_generation_rate(word, true)
    });
    assert_eq!(staged_rates, [16, 16]);
    assert_eq!(
        decode_boundary_generation_rate(encode_boundary_generation_rate(u32::MAX, false), false),
        u32::MAX
    );
}

/// Build migration against separate destination planes so local compaction
/// can never overwrite a source still needed by a peer.
pub fn bitmap_owner_copies(
    owner_before: &[usize],
    owner_after: &[usize],
    shard_words: &[u64],
    source_words: &[u64],
    destination_words: &[u64],
) -> Result<Vec<BitmapOwnerCopy>, &'static str> {
    if owner_before.len() != shard_words.len()
        || owner_after.len() != shard_words.len()
        || source_words.len() != destination_words.len()
        || source_words.is_empty()
    {
        return Err("BITMAP_MIGRATION_SHAPE");
    }
    let mut source_end = vec![0u64; source_words.len()];
    let mut destination_end = vec![0u64; source_words.len()];
    let mut copies = Vec::<BitmapOwnerCopy>::new();
    for ((&source, &destination), &words) in owner_before.iter().zip(owner_after).zip(shard_words) {
        if source >= source_words.len() || destination >= destination_words.len() {
            return Err("BITMAP_MIGRATION_RANK");
        }
        if words == 0 {
            continue;
        }
        let source_word = source_end[source];
        let destination_word = destination_end[destination];
        source_end[source] = source_word
            .checked_add(words)
            .filter(|&end| end <= source_words[source])
            .ok_or("BITMAP_MIGRATION_SOURCE")?;
        destination_end[destination] = destination_word
            .checked_add(words)
            .filter(|&end| end <= destination_words[destination])
            .ok_or("BITMAP_MIGRATION_CAPACITY")?;
        if let Some(last) = copies.last_mut().filter(|last| {
            last.source == source
                && last.destination == destination
                && last.source_word + last.words == source_word
                && last.destination_word + last.words == destination_word
        }) {
            last.words += words;
        } else {
            copies.push(BitmapOwnerCopy {
                source,
                destination,
                source_word,
                destination_word,
                words,
            });
        }
    }
    Ok(copies)
}

#[test]
fn bitmap_migration_copies_every_plane_without_overlap() {
    let before = [0, 0, 1, 1, 0];
    let after = [0, 1, 1, 0, 0];
    let widths = [2, 1, 1, 2, 1];
    let copies = bitmap_owner_copies(&before, &after, &widths, &[4, 3], &[5, 2]).unwrap();
    for plane in 0..3 {
        let source = [[1, 2, 3, 7], [4, 5, 6, 0]].map(|words| words.map(|w| w + 10 * plane));
        let mut dest = [vec![0; 5], vec![0; 2]];
        for copy in &copies {
            let src = copy.source_word as usize;
            let dst = copy.destination_word as usize;
            let len = copy.words as usize;
            dest[copy.destination][dst..dst + len]
                .copy_from_slice(&source[copy.source][src..src + len]);
        }
        assert_eq!(dest[0], [1, 2, 5, 6, 7].map(|w| w + 10 * plane));
        assert_eq!(dest[1], [3, 4].map(|w| w + 10 * plane));
    }
    assert_eq!(
        bitmap_owner_copies(&before, &after, &widths, &[4, 3], &[4, 3]),
        Err("BITMAP_MIGRATION_CAPACITY")
    );
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrontierRange {
    pub shard: usize,
    pub segment: usize,
    pub bank: u32,
    pub begin: u64,
    pub end: u64,
    pub logical_start: u64,
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
impl FrontierRange {
    /// Detach exactly `rows` from the end of the current frontier in its
    /// original order. Errors leave the donor's frontier available for retry.
    pub(crate) fn split_suffix(
        ranges: &mut Vec<Self>,
        mut rows: u64,
    ) -> Result<Vec<Self>, &'static str> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        for (index, range) in ranges.iter().copied().enumerate().rev() {
            let len = range
                .end
                .checked_sub(range.begin)
                .ok_or("FRONTIER_RANGE_INVALID")?;
            if rows > len {
                rows -= len;
                continue;
            }
            if rows == len {
                return Ok(ranges.split_off(index));
            }
            let offset = len - rows;
            let logical_start = range
                .logical_start
                .checked_add(offset)
                .ok_or("FRONTIER_LOGICAL_ROW_OVERFLOW")?;
            let boundary = range.end - rows;
            let mut suffix = ranges.split_off(index);
            ranges.push(Self {
                end: boundary,
                ..range
            });
            suffix[0] = Self {
                begin: boundary,
                logical_start,
                ..range
            };
            return Ok(suffix);
        }
        Err("FRONTIER_TRANSFER_TOO_LARGE")
    }
}

#[cfg(test)]
#[test]
fn frontier_transfer_preserves_bounds_and_identity() {
    let first = FrontierRange {
        shard: 2,
        segment: 3,
        bank: 1,
        begin: 7,
        end: 12,
        logical_start: 90,
    };
    let last = FrontierRange {
        segment: 4,
        begin: 0,
        end: 2,
        logical_start: 95,
        ..first
    };
    let mut ranges = vec![first, last];
    assert!(FrontierRange::split_suffix(&mut ranges, 8).is_err());
    assert_eq!(ranges, [first, last]);
    let suffix = FrontierRange::split_suffix(&mut ranges, 4).unwrap();
    assert_eq!(ranges, [FrontierRange { end: 10, ..first }]);
    assert_eq!(
        suffix,
        [
            FrontierRange {
                begin: 10,
                logical_start: 93,
                ..first
            },
            last
        ]
    );
}

/// Fit a directed startup + rows * slope quote using completed transfers.
/// The timer spans staging, a rank vote and the send. A startup-dominated
/// observation alone cannot identify a per-row bandwidth penalty.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn generation_link_quote(
    startup: u64,
    row_floor: u64,
    latest: (u32, u64),
    previous: Option<(u32, u64)>,
) -> (u64, u64) {
    let (mut small, mut large) = (previous.unwrap_or(latest), latest);
    if small.0 > large.0 {
        std::mem::swap(&mut small, &mut large);
    }
    if small.0 == 0 || small.1 == u64::MAX || large.1 == u64::MAX {
        return (u64::MAX, u64::MAX);
    }
    let gap = u64::from(large.0 - small.0);
    let variable = |rows: u32| u64::from(rows).saturating_mul(row_floor);
    let slope = if gap >= u64::from(small.0) && gap.saturating_mul(row_floor) >= startup {
        // At least a doubling and one startup's worth of expected traffic
        // separates the observations. Charge only the incremental time.
        large.1.saturating_sub(small.1).div_ceil(gap)
    } else if variable(large.0) >= startup {
        // A substantial payload is informative even without a second size.
        large.1.saturating_sub(startup).div_ceil(u64::from(large.0))
    } else {
        row_floor
    }
    .max(row_floor);
    // The estimate covers both observations, including a slow small send
    // or two equally sized sends with different transfer times.
    let base = [small, large].into_iter().fold(startup, |base, (n, ns)| {
        base.max(ns.saturating_sub(slope.saturating_mul(u64::from(n))))
    });
    (base, slope)
}

#[cfg(test)]
#[test]
fn generation_link_separates_launch_delay_from_payload() {
    let quote = |new, old| generation_link_quote(100_000, 8, new, old);
    let tiny = (139, 200_000);
    assert_eq!(quote(tiny, None), (198_888, 8));
    let (base, slope) = quote(tiny, None);
    assert!(generation_transfer_rows(50_000, 140, 0, 100, base, slope, 32_768).is_some());
    assert!(generation_transfer_rows(500, 140, 0, 100, base, slope, 500).is_none());
    let small = (1_000, 191_000);
    let large = (32_000, 532_000);
    assert_eq!(quote(large, Some(small)), (180_000, 11));
    assert_eq!(quote(small, Some(large)), (180_000, 11));
    assert_eq!(quote((20_000, 500_000), None), (100_000, 20));
    assert_eq!(quote((139, 165_000), Some(tiny)), (198_888, 8));
    assert_eq!(quote((2, u64::MAX), None), (u64::MAX, u64::MAX));
}

/// Estimate a bounded transfer of frontier rows. Both route streams wait for
/// the parent transfer before generation. Returns pair time, transfer time
/// and row count in minimization order.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn generation_transfer_rows(
    donor_rows: u64,
    donor_row_ns: u64,
    worker_ns: u128,
    worker_row_ns: u64,
    startup_ns: u64,
    wire_row_ns: u64,
    receive_rows: u64,
) -> Option<(u128, u128, u64)> {
    let limit = donor_rows.min(receive_rows);
    if donor_row_ns <= wire_row_ns || worker_row_ns == 0 || limit == 0 {
        return None;
    }
    let original = u128::from(donor_rows) * u128::from(donor_row_ns);
    if original <= worker_ns.saturating_add(u128::from(startup_ns)) {
        return None;
    }
    // The common transfer delay cancels at the crossing. On either side,
    // the maximum is monotone because the wire slope is below the donor's.
    let crossing = (original - worker_ns) / (u128::from(donor_row_ns) + u128::from(worker_row_ns));
    let floor = crossing.min(u128::from(limit)) as u64;
    [floor, floor.saturating_add(1).min(limit)]
        .into_iter()
        .filter(|&rows| rows != 0)
        .filter_map(|rows| {
            let donor = u128::from(donor_rows - rows) * u128::from(donor_row_ns);
            let worker = worker_ns.saturating_add(u128::from(rows) * u128::from(worker_row_ns));
            let wire = u128::from(startup_ns) + u128::from(rows) * u128::from(wire_row_ns);
            let time = donor.max(worker).saturating_add(wire);
            (time < original).then_some((time, wire, rows))
        })
        .min()
}

#[cfg(test)]
#[test]
fn generation_transfer_accounts_for_link_cost_on_both_streams() {
    assert_eq!(
        generation_transfer_rows(100, 10, 0, 10, 0, 0, 100),
        Some((500, 0, 50))
    );
    assert_eq!(
        generation_transfer_rows(100, 10, 0, 10, 0, 0, 12),
        Some((880, 0, 12))
    );
    assert_eq!(generation_transfer_rows(100, 10, 0, 10, 0, 10, 100), None);
    assert_eq!(generation_transfer_rows(100, 10, 0, 10, 480, 1, 100), None);
    assert_eq!(
        generation_transfer_rows(100, 10, 0, 10, 100, 1, 100),
        Some((650, 150, 50))
    );
    assert_eq!(
        generation_transfer_rows(u64::MAX, u64::MAX, 0, u64::MAX, 0, 0, 1),
        Some((u128::from(u64::MAX) * u128::from(u64::MAX - 1), 0, 1)),
    );
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) const SENDER_PREFILTER_MIN_REMOTE_ROWS: u64 = 1024;

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
#[derive(Clone, Copy, Default)]
pub(crate) struct SenderPrefilterBatch {
    pub(crate) accepted: Option<u32>,
    attempted_scales: u32,
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
impl SenderPrefilterBatch {
    pub(crate) fn applies(self, batch: u32) -> bool {
        self.accepted == Some(batch)
    }

    pub(crate) fn can_probe(
        self,
        batch: u32,
        trials: u32,
        highest_volume: u32,
        remote: u64,
    ) -> bool {
        const INITIAL_TRIALS: u32 = 6;
        const RETRY_VOLUME_LOG2_GAP: u32 = 2;
        remote >= SENDER_PREFILTER_MIN_REMOTE_ROWS
            && (trials < INITIAL_TRIALS
                || remote.ilog2() >= highest_volume + RETRY_VOLUME_LOG2_GAP
                // Changing the route shape can change the CUDA cost at the
                // same layer volume. Allow one extra trial per size class.
                || self.attempted_scales & (1 << batch.ilog2()) == 0)
    }

    pub(crate) fn record_attempt(&mut self, batch: u32) {
        self.attempted_scales |= 1 << batch.ilog2();
    }
}

#[cfg(test)]
#[test]
fn sender_prefilter_does_not_reuse_a_trial_after_batch_resize() {
    let full = 1024;
    let retry = full / 2;
    let mut policy = SenderPrefilterBatch {
        accepted: Some(full),
        ..Default::default()
    };
    policy.record_attempt(full);
    assert!(policy.applies(full));
    assert!(!policy.applies(retry));
    assert!(!policy.can_probe(retry, 6, 12, SENDER_PREFILTER_MIN_REMOTE_ROWS - 1));
    assert!(!policy.can_probe(full, 6, 12, 1 << 12));
    assert!(policy.can_probe(retry, 6, 12, 1 << 12));
    policy.record_attempt(retry);
    assert!(!policy.can_probe(retry, 7, 12, 1 << 12));
    assert!(!policy.can_probe(retry + 1, 7, 12, 1 << 12));
    assert!(policy.can_probe(retry, 5, 12, 1 << 12));
    assert!(!policy.can_probe(retry, 7, 12, (1 << 14) - 1));
    assert!(policy.can_probe(retry, 7, 12, 1 << 14));
    assert!(!policy.can_probe(retry, 32, 63, u64::MAX));
    policy.accepted = Some(retry);
    assert!(policy.applies(retry) && !policy.applies(full));
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) fn sender_prefilter_comparable_volume(
    unfiltered_rows: u64,
    filtered_raw_rows: u64,
    minimum_rows: u64,
) -> bool {
    let small = unfiltered_rows.min(filtered_raw_rows);
    let big = unfiltered_rows.max(filtered_raw_rows);
    small >= minimum_rows && 5 * u128::from(small) >= 4 * u128::from(big)
}

#[cfg(test)]
#[test]
fn sender_prefilter_requires_a_comparable_unfiltered_remote_volume() {
    assert!(sender_prefilter_comparable_volume(4096, 5120, 1024));
    assert!(!sender_prefilter_comparable_volume(4096, 5121, 1024));
    assert!(!sender_prefilter_comparable_volume(1023, 1023, 1024));
    assert!(!sender_prefilter_comparable_volume(
        u64::MAX / 2,
        u64::MAX,
        1024
    ));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentStrategy {
    Atomic,
    Warp,
    Batch,
}
impl SegmentStrategy {
    pub fn parse(value: Option<&str>) -> Result<Self, &'static str> {
        match value.unwrap_or("atomic") {
            "atomic" => Ok(Self::Atomic),
            "warp" => Ok(Self::Warp),
            "batch" => Ok(Self::Batch),
            _ => Err("SEGMENT_STRATEGY_INVALID"),
        }
    }
    pub fn code(self) -> u64 {
        match self {
            Self::Atomic => 0,
            Self::Warp => 1,
            Self::Batch => 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Atomic => "atomic",
            Self::Warp => "warp",
            Self::Batch => "batch",
        }
    }
}
pub fn agree(codes: &[u64]) -> Result<SegmentStrategy, &'static str> {
    let first = *codes.first().ok_or("SEGMENT_STRATEGY_RANK_MISMATCH")?;
    if codes.iter().any(|&x| x != first) {
        return Err("SEGMENT_STRATEGY_RANK_MISMATCH");
    }
    match first {
        0 => Ok(SegmentStrategy::Atomic),
        1 => Ok(SegmentStrategy::Warp),
        2 => Ok(SegmentStrategy::Batch),
        _ => Err("SEGMENT_STRATEGY_INVALID"),
    }
}
/// Every rank advertises both the selected strategy and the native batch ABI.
/// Capability differences are harmless for Atomic/Warp; Batch fails on all ranks
/// before routing if even one library is missing the required entry points.
pub fn agree_capabilities(advertisements: &[u64]) -> Result<SegmentStrategy, &'static str> {
    if advertisements.iter().any(|&v| v & !0x1ff != 0) {
        return Err("SEGMENT_STRATEGY_INVALID");
    }
    let codes = advertisements.iter().map(|v| v & 0xff).collect::<Vec<_>>();
    let strategy = agree(&codes)?;
    if strategy == SegmentStrategy::Batch && advertisements.iter().any(|v| v & 0x100 == 0) {
        return Err("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING");
    }
    Ok(strategy)
}

/// One pre-data collective advertises both recovery policy and native strategy.
/// No rank may switch policy independently.
pub fn agree_recovery_capabilities(
    advertisements: &[u64],
) -> Result<(SegmentStrategy, bool), &'static str> {
    if advertisements.is_empty() {
        return Err("SEGMENT_BATCH_RECOVERY_RANK_MISMATCH");
    }
    if advertisements.iter().any(|&v| v >> 9 > 1) {
        return Err("SEGMENT_BATCH_RECOVERY_INVALID");
    }
    let first = advertisements[0] >> 9;
    if advertisements.iter().any(|&v| v >> 9 != first) {
        return Err("SEGMENT_BATCH_RECOVERY_RANK_MISMATCH");
    }
    let base = advertisements.iter().map(|v| v & 0x1ff).collect::<Vec<_>>();
    Ok((agree_capabilities(&base)?, first == 1))
}

// Queue capacities determine peer offsets and message layout. Agreement must
// precede all graph data, even when the optional recovery policy is disabled.
pub fn agree_recovery_geometry(
    advertisements: &[u64],
) -> Result<(SegmentStrategy, bool), &'static str> {
    let first = *advertisements
        .first()
        .ok_or("SEGMENT_BATCH_RECOVERY_RANK_MISMATCH")?;
    let queue = first >> 32;
    if queue == 0 {
        return Err("SEGMENTED_QUEUE_CAPACITY_INVALID");
    }
    if advertisements.iter().any(|v| v >> 32 != queue) {
        return Err("SEGMENTED_QUEUE_CAPACITY_RANK_MISMATCH");
    }
    let strategy = advertisements
        .iter()
        .map(|v| v & 0xffff_ffff)
        .collect::<Vec<_>>();
    agree_recovery_capabilities(&strategy)
}

/// The optional exact-ID permutation must be uniform across ranks; old native
/// bundles remain valid for the default cyclic layout.
pub fn agree_owner_page_geometry(
    advertisements: &[u64],
) -> Result<(SegmentStrategy, bool, u32), &'static str> {
    let first = *advertisements
        .first()
        .ok_or("BITMAP_OWNER_PAGE_RANK_MISMATCH")?;
    let code = (first >> 11) & 0x3f;
    let bitmap = (first >> 18) & 1;
    if advertisements.iter().any(|v| (v >> 18) & 1 != bitmap) {
        return Err("BITMAP_MODE_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 19) & 1 != (first >> 19) & 1)
    {
        return Err("BITMAP_ORBIT_CAPABILITY_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 21) & 1 != (first >> 21) & 1)
    {
        return Err("BITMAP_IMMUTABLE_ABI_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 22) & 1 != (first >> 22) & 1)
    {
        return Err("BITMAP_CYCLIC_PHASE_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 23) & 1 != (first >> 23) & 1)
    {
        return Err("BITMAP_PRIME_PHASE_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 24) & 3 != (first >> 24) & 3)
    {
        return Err("BITMAP_AFFINE_COORDINATES_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 26) & 1 != (first >> 26) & 1)
    {
        return Err("BITMAP_AFFINE_LAYOUT_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 27) & 1 != (first >> 27) & 1)
    {
        return Err("BITMAP_MATRIX_STRUCTURAL_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 28) & 1 != (first >> 28) & 1)
    {
        return Err("BITMAP_AFFINE_BINARY_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 30) & 1 != (first >> 30) & 1)
    {
        return Err("BITMAP_MATRIX_RESIDUE_RANK_MISMATCH");
    }
    if bitmap != 0
        && advertisements
            .iter()
            .any(|v| (v >> 31) & 1 != (first >> 31) & 1)
    {
        return Err("BITMAP_MATRIX_RESIDUE_SPAN_RANK_MISMATCH");
    }
    if advertisements.iter().any(|v| (v >> 11) & 0x3f != code) {
        return Err("BITMAP_OWNER_PAGE_RANK_MISMATCH");
    }
    if code > 21 || (code != 0 && bitmap == 0) {
        return Err("BITMAP_OWNER_PAGE_INVALID");
    }
    if code != 0 && advertisements.iter().any(|v| (v >> 21) & 1 == 0) {
        return Err("BITMAP_OWNER_PAGE_NATIVE_ABI_MISSING");
    }
    let base = advertisements
        .iter()
        .map(|v| v & 0xffff_ffff_0000_07ff)
        .collect::<Vec<_>>();
    let (strategy, recovery) = agree_recovery_geometry(&base)?;
    if strategy == SegmentStrategy::Warp
        && bitmap == 0
        && advertisements.iter().any(|v| (v >> 20) & 1 == 0)
    {
        return Err("SEGMENT_WARP_SAFE_NATIVE_ABI_MISSING");
    }
    Ok((
        strategy,
        recovery,
        if code == 0 { 0 } else { 1u32 << (code - 1) },
    ))
}

/// Experimental packed bitmap ABI availability is only a compatibility
/// statement; it is not GPU acceptance or an automatic profile choice.
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_pack4_abi_ready() -> bool {
    crate::segmented_distributed_native::pack4_capability()
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn bitmap_pack4_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_dense_frontier_abi_ready() -> bool {
    crate::segmented_distributed_native::dense_bitmap_capability()
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn bitmap_dense_frontier_abi_ready() -> bool {
    false
}

pub fn bitmap_dense_generation_transfer_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let loaded = |symbol: &[u8]| unsafe {
            !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
        };
        let required: &[&[u8]] = &[
            b"mgbfs_dense_bitmap_select_local_v1\0",
            b"mgbfs_segmented_dense_rank_packet_v1\0",
            b"mgbfs_bitmap_accept_packet_v1\0",
        ];
        let routes: &[&[u8]] = &[
            b"mgbfs_segmented_compact_adjacent_rank_v1\0",
            b"mgbfs_segmented_compact_relative_adjacent_rank_v1\0",
            b"mgbfs_segmented_compact_product_rank_v1\0",
            b"mgbfs_segmented_compact_mixed_rank_v1\0",
        ];
        bitmap_dense_frontier_abi_ready()
            && packet_transport_abi_ready()
            && required.iter().all(|&symbol| loaded(symbol))
            && routes.iter().any(|&symbol| loaded(symbol))
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn affine_packed_residue_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        batch_abi_ready() && crate::segmented_distributed_native::affine_packed_residue_capability()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn affine_packed_output_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        batch_abi_ready() && crate::segmented_distributed_native::affine_packed_capability()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}
pub fn affine_packed_abi_ready() -> bool {
    affine_packed_output_abi_ready()
}
pub fn affine_packed_archive_abi_ready() -> bool {
    affine_packed_output_abi_ready()
}

pub fn bitmap_dense_ranked_colors_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        crate::segmented_distributed_native::dense_colors_capability()
            && packet_transport_abi_ready()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

/// The Rust archive consumer, not just CUDA color kernels, supports exact
/// committed-layer export. Older CLIs intentionally do not advertise this key.
pub fn bitmap_dense_ranked_colors_archive_abi_ready() -> bool {
    // DenseColorFns loads prefix, select, materialize and retire together.
    // The existing bounded archive reader uses the selected color bank.
    bitmap_dense_ranked_colors_abi_ready()
}

pub fn bitmap_dense_grouped_colors_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        crate::segmented_distributed_native::dense_grouped_colors_capability()
            && bitmap_dense_grouped_prefix_abi_ready()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_local_direct_rank_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let loaded = |symbol: &[u8]| unsafe {
            !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
        };
        let required: &[&[u8]] = &[
            b"mgbfs_dense_bitmap_select_local_v1\0",
            b"mgbfs_bitmap_accept_packet_v1\0",
        ];
        let routes: &[&[u8]] = &[
            b"mgbfs_segmented_compact_adjacent_rank_v1\0",
            b"mgbfs_segmented_compact_product_rank_v1\0",
            b"mgbfs_segmented_compact_mixed_rank_v1\0",
        ];
        bitmap_dense_frontier_abi_ready()
            && required.iter().all(|&symbol| loaded(symbol))
            && routes.iter().any(|&symbol| loaded(symbol))
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_local_direct_pull_abi_ready(mixed: bool) -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = if mixed {
            &[
                b"mgbfs_segmented_compact_mixed_rank_v1\0",
                b"mgbfs_dense_bitmap_mixed_pull_v1\0",
            ]
        } else {
            &[
                b"mgbfs_segmented_compact_product_rank_v1\0",
                b"mgbfs_dense_bitmap_xor_pull_v1\0",
            ]
        };
        bitmap_dense_local_direct_rank_abi_ready()
            && bitmap_orbit_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        let _ = mixed;
        false
    }
}

pub fn bitmap_dense_grouped_prefix_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: [&[u8]; 4] = [
            b"mgbfs_dense_bitmap_grouped_prefix_scratch_v1\0",
            b"mgbfs_dense_bitmap_grouped_prefix_v1\0",
            b"mgbfs_dense_bitmap_grouped_materialize_v1\0",
            b"mgbfs_dense_bitmap_grouped_select_local_v1\0",
        ];
        bitmap_dense_frontier_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_wide_index_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let marker = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_dense_bitmap_wide_index_abi_v1\0".as_ptr().cast(),
            )
        };
        bitmap_dense_frontier_abi_ready() && !marker.is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn dihedral_frontier_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let traverse = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_dihedral_traverse_v2\0".as_ptr().cast(),
            )
        };
        !traverse.is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn dihedral_frontier_arena_modes() -> u32 {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        if !dihedral_frontier_abi_ready() {
            return 0;
        }
        let symbol = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_topspin_arena_modes_v1\0".as_ptr().cast(),
            )
        };
        if symbol.is_null() {
            return 0;
        }
        let modes: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(symbol) };
        return unsafe { modes() } & (16 | 32 | 64 | 128 | 256 | 512 | 1024);
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    0
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_dense_rank_interval_abi_ready() -> bool {
    let symbols: &[&[u8]] = &[
        b"mgbfs_pack4_compact_rank_interval_abi_v1\0",
        b"mgbfs_dense_bitmap_rank_interval_abi_v1\0",
    ];
    bitmap_pack4_abi_ready()
        && bitmap_dense_frontier_abi_ready()
        && symbols.iter().all(|symbol| unsafe {
            !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
        })
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn bitmap_dense_rank_interval_abi_ready() -> bool {
    false
}

pub fn bitmap_dense_multiset_rank_interval_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_pack4_compact_multiset_rank_interval_abi_v1\0",
            b"mgbfs_dense_bitmap_multiset_rank_interval_abi_v1\0",
        ];
        bitmap_dense_rank_interval_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_relative_adjacent_rank_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_segmented_compact_relative_adjacent_rank_v1\0",
            b"mgbfs_segmented_dense_rank_packet_v1\0",
            b"mgbfs_dense_bitmap_select_local_v1\0",
        ];
        bitmap_pack4_abi_ready()
            && bitmap_dense_frontier_abi_ready()
            && packet_transport_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_product_rank_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_segmented_compact_product_rank_v1\0",
            b"mgbfs_segmented_dense_rank_packet_v1\0",
            b"mgbfs_bitmap_accept_packet_v1\0",
            b"mgbfs_dense_bitmap_select_local_v1\0",
        ];
        bitmap_dense_frontier_abi_ready()
            && bitmap_orbit_abi_ready()
            && packet_transport_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub fn bitmap_dense_rank_prefilter_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_segmented_compact_rank_prefilter_v1\0",
            b"mgbfs_segmented_dense_prefilter_scratch_v2\0",
        ];
        bitmap_dense_product_rank_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_mixed_rank_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_product_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_segmented_compact_mixed_rank_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_mixed_rank_interval_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_mixed_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_mixed_rank_interval_abi_v1\0"
                        .as_ptr()
                        .cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub(crate) fn bitmap_dense_weighted_interval_requested() -> Result<bool, &'static str> {
    match std::env::var("MGBFS_SEGMENT_DENSE_WEIGHTED_INTERVAL").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => {
            if bitmap_dense_weighted_rotation_multiset_requested()? {
                return Err("BITMAP_WEIGHTED_ROTATION_MULTISET_REQUIRES_WEIGHTED_INTERVAL");
            }
            Ok(false)
        }
        Ok("1") => Ok(true),
        _ => Err("BITMAP_WEIGHTED_INTERVAL_OPTION_INVALID"),
    }
}

fn bitmap_dense_weighted_rotation_multiset_requested() -> Result<bool, &'static str> {
    match std::env::var("MGBFS_SEGMENT_DENSE_WEIGHTED_ROTATION_MULTISET").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err("BITMAP_WEIGHTED_ROTATION_MULTISET_OPTION_INVALID"),
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightedDenseAction {
    Mixed,
    Adjacent,
    Ordinal,
    Rotation { multiset: bool },
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) fn bitmap_dense_weighted_action() -> Result<WeightedDenseAction, &'static str> {
    let ordinal = match std::env::var("MGBFS_SEGMENT_DENSE_WEIGHTED_ORDINAL").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => true,
        _ => return Err("BITMAP_WEIGHTED_ORDINAL_OPTION_INVALID"),
    };
    let adjacent = std::env::var("MGBFS_DENSE_ADJACENT_RANK").as_deref() == Ok("1");
    let rotation = match std::env::var("MGBFS_SEGMENT_DENSE_WEIGHTED_ROTATION").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => true,
        _ => return Err("BITMAP_WEIGHTED_ROTATION_OPTION_INVALID"),
    };
    let multiset = bitmap_dense_weighted_rotation_multiset_requested()?;
    if multiset && !rotation {
        return Err("BITMAP_WEIGHTED_ROTATION_MULTISET_REQUIRES_ROTATION");
    }
    match (
        ordinal,
        adjacent,
        rotation,
        std::env::var("MGBFS_DENSE_PRODUCT_RANK").as_deref(),
    ) {
        (false, false, false, Ok("1")) => Ok(WeightedDenseAction::Mixed),
        (false, true, false, Ok("0")) => Ok(WeightedDenseAction::Adjacent),
        (true, false, false, Ok("0")) => Ok(WeightedDenseAction::Ordinal),
        (false, false, true, Ok("0")) => Ok(WeightedDenseAction::Rotation { multiset }),
        _ => Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_ONE_EXACT_RANK_ACTION"),
    }
}

fn bitmap_dense_weighted_rank_wire_abi_ready(route: &[u8]) -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_dense_bitmap_weighted_rank_abi_v1\0",
            route,
            b"mgbfs_segmented_dense_global_rank_packet_v1\0",
            b"mgbfs_bitmap_accept_weighted_packet_v1\0",
            b"mgbfs_dense_bitmap_select_local_v1\0",
        ];
        bitmap_dense_frontier_abi_ready()
            && bitmap_orbit_abi_ready()
            && packet_transport_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        let _ = route;
        false
    }
}

pub fn bitmap_dense_weighted_interval_abi_ready() -> bool {
    bitmap_dense_mixed_rank_abi_ready()
        && bitmap_dense_weighted_rank_wire_abi_ready(
            b"mgbfs_segmented_compact_mixed_weighted_rank_v1\0",
        )
}

pub fn bitmap_dense_weighted_adjacent_abi_ready() -> bool {
    bitmap_dense_weighted_rank_wire_abi_ready(
        b"mgbfs_segmented_compact_adjacent_weighted_rank_v1\0",
    )
}

pub fn bitmap_dense_weighted_ordinal_abi_ready() -> bool {
    bitmap_dense_weighted_rank_wire_abi_ready(b"mgbfs_segmented_compact_ordinal_weighted_rank_v1\0")
}

pub fn bitmap_dense_weighted_rotation_abi_ready() -> bool {
    bitmap_dense_weighted_rotation_max_degree() != 0
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(crate) const BITMAP_ROTATION_RANK_MAX_DEGREE: u32 = 16;

pub fn bitmap_dense_weighted_rotation_max_degree() -> u32 {
    bitmap_dense_rotation_degree_for_abi(
        b"mgbfs_segmented_compact_rotation_weighted_rank_v1\0",
        b"mgbfs_segmented_compact_rotation_rank_max_degree_v1\0",
        13,
    )
}

pub fn bitmap_dense_weighted_rotation_multiset_max_degree() -> u32 {
    bitmap_dense_rotation_degree_for_abi(
        b"mgbfs_segmented_compact_rotation_multiset_rank_route_v1\0",
        b"mgbfs_segmented_compact_rotation_multiset_rank_max_degree_v1\0",
        0,
    )
}

fn bitmap_dense_rotation_degree_for_abi(route: &[u8], marker: &[u8], legacy_degree: u32) -> u32 {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        if !bitmap_dense_weighted_rank_wire_abi_ready(route) {
            return 0;
        }
        let query = unsafe { libc::dlsym(libc::RTLD_DEFAULT, marker.as_ptr().cast()) };
        if query.is_null() {
            return legacy_degree;
        }
        let query = unsafe {
            std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn() -> i32>(query)
        };
        let degree = unsafe { query() };
        if degree < 3 {
            return 0;
        }
        (degree as u32).min(BITMAP_ROTATION_RANK_MAX_DEGREE)
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        let _ = (route, marker, legacy_degree);
        0
    }
}

pub fn bitmap_dense_mixed_interval_generation_abi_ready() -> bool {
    bitmap_dense_mixed_rank_interval_abi_ready() && bitmap_dense_generation_transfer_abi_ready()
}

pub fn bitmap_dense_mixed_interval_colors_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_mixed_rank_interval_abi_ready()
            && bitmap_dense_ranked_colors_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_color_mixed_interval_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_xor_span_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_product_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_xor_span_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub fn bitmap_dense_xor_pull_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_dense_bitmap_xor_pull_v1\0",
            b"mgbfs_nccl_all_gather_words_v1\0",
        ];
        bitmap_dense_xor_span_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub fn bitmap_dense_xor_grouped_pull_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_xor_pull_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_xor_grouped_pull_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn dense_pull_peer_exchange_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        !unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_nccl_exchange_peer_words_v1\0".as_ptr().cast(),
            )
        }
        .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub fn bitmap_dense_xor_sparse_pull_abi_ready() -> bool {
    bitmap_dense_xor_pull_abi_ready() && dense_pull_peer_exchange_abi_ready()
}

pub fn bitmap_dense_mixed_pull_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let symbols: &[&[u8]] = &[
            b"mgbfs_dense_bitmap_mixed_pull_v1\0",
            b"mgbfs_nccl_all_gather_words_v1\0",
        ];
        bitmap_dense_mixed_rank_abi_ready()
            && symbols.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub fn bitmap_dense_mixed_sparse_pull_abi_ready() -> bool {
    bitmap_dense_mixed_pull_abi_ready() && dense_pull_peer_exchange_abi_ready()
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn packet_transport_abi_ready() -> bool {
    let symbols: &[&[u8]] = &[
        b"mgbfs_nccl_segment_packet_v1\0",
        b"mgbfs_segmented_compact_route_v1\0",
        b"mgbfs_bitmap_accept_packet_v1\0",
        b"mgbfs_bitmap_accept_batch_packet_v1\0",
    ];
    symbols
        .iter()
        .all(|symbol| unsafe { !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null() })
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn packet_transport_abi_ready() -> bool {
    false
}

pub fn bitmap_dense_binary_matrix_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_xor_span_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_binary_matrix_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

/// A metadata codec capability, not a measured performance certificate.
pub fn bitmap_dense_cyclic_phase_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_orbit_abi_ready()
            && bitmap_dense_mixed_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_cyclic_phase_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

/// Exact prime-field phase span metadata, independent of performance policy.
pub fn bitmap_dense_prime_phase_span_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_cyclic_phase_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_prime_phase_span_abi_v1\0"
                        .as_ptr()
                        .cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_affine_coordinates_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_orbit_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_affine_coordinates_abi_v1\0"
                        .as_ptr()
                        .cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_affine_layout_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_affine_coordinates_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_affine_layout_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_affine_binary_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_affine_coordinates_abi_ready()
            && bitmap_dense_mixed_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_affine_binary_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_affine_sparse_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_affine_coordinates_abi_ready()
            && bitmap_dense_mixed_rank_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_affine_sparse_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn segmented_compact_csr_split_local_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        !unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_csr_split_local_v1\0"
                    .as_ptr()
                    .cast(),
            )
        }
        .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn segmented_compact_csr_remote_only_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        !unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_csr_remote_only_v1\0"
                    .as_ptr()
                    .cast(),
            )
        }
        .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

/// The optional route needs the full device CSR and locality ABI. Older
/// runtimes only expose a strict remote-only switch which cannot fall back.
pub fn segmented_compact_csr_remote_only_auto_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let required: &[&[u8]] = &[
            b"mgbfs_csr_frontier_prefix_v1\0",
            b"mgbfs_csr_gather_v1\0",
            b"mgbfs_csr_mark_remote_rows_v1\0",
            b"mgbfs_csr_frontier_locality_v1\0",
            b"mgbfs_csr_claim_local_v1\0",
        ];
        segmented_compact_csr_remote_only_abi_ready()
            && required.iter().all(|symbol| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

/// The checked Z/qZ box uses the existing tagged mixed push and canonical
/// i64 affine decoder. No new device symbol or field arithmetic is needed.
pub fn bitmap_dense_matrix_residue_abi_ready() -> bool {
    bitmap_dense_affine_coordinates_abi_ready() && bitmap_dense_mixed_rank_abi_ready()
}

/// Independent host certificate, same direct push and i64 decoder.
pub fn bitmap_dense_matrix_residue_span_abi_ready() -> bool {
    bitmap_dense_matrix_residue_abi_ready()
}

pub fn bitmap_dense_matrix_quadratic_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_matrix_residue_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_matrix_quadratic_abi_v1\0"
                        .as_ptr()
                        .cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_matrix_structural_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_affine_coordinates_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_bitmap_matrix_structural_abi_v1\0"
                        .as_ptr()
                        .cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn bitmap_dense_binary_matrix_wide_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        bitmap_dense_binary_matrix_abi_ready()
            && !unsafe {
                libc::dlsym(
                    libc::RTLD_DEFAULT,
                    b"mgbfs_dense_binary_matrix_wide_abi_v1\0".as_ptr().cast(),
                )
            }
            .is_null()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    false
}

pub fn segmented_wide_sender_filter_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        packet_transport_abi_ready()
            && crate::segmented_distributed_native::wide_sender_filter_abi_ready()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn segmented_nearest_abi_ready() -> bool {
    batch_abi_ready()
        && hash_series_abi_ready()
        && packet_transport_abi_ready()
        && crate::segmented_distributed_native::nearest_abi_ready()
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn segmented_nearest_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn segmented_bidirectional_nearest_abi_ready() -> bool {
    segmented_nearest_abi_ready()
        && crate::segmented_distributed_native::bidirectional_nearest_abi_ready()
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn segmented_bidirectional_nearest_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn segmented_window_abi_ready(bidirectional: bool) -> bool {
    batch_abi_ready()
        && hash_series_abi_ready()
        && packet_transport_abi_ready()
        && crate::segmented_distributed_native::SegmentedDistributedBfs::segmented_window_available(
            bidirectional,
        )
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn segmented_window_abi_ready(_: bool) -> bool {
    false
}

/// The hash warp path must never silently run a library with reusable
/// pending slots; atomic and batch remain compatible with earlier bundles.
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn warp_safe_abi_ready() -> bool {
    unsafe {
        if std::env::var("MGBFS_SEGMENT_TEST_BATCH").as_deref() == Ok("1")
            && std::env::var("MGBFS_SEGMENT_TEST_WARP_SAFE_ABI_MISSING").as_deref() == Ok("1")
        {
            return false;
        }
        let p = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_segmented_warp_safe_abi_version\0".as_ptr().cast(),
        );
        if p.is_null() {
            return false;
        }
        let version: unsafe extern "C" fn() -> u32 = std::mem::transmute(p);
        version() == 1
    }
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn warp_safe_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_orbit_abi_ready() -> bool {
    unsafe {
        let p = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_bitmap_orbit_domain_abi_version\0".as_ptr().cast(),
        );
        if p.is_null() {
            return false;
        }
        let version: unsafe extern "C" fn() -> u32 = std::mem::transmute(p);
        version() == 1
    }
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn bitmap_orbit_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_immutable_abi_ready() -> bool {
    unsafe {
        let p = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_bitmap_immutable_layout_abi_version\0"
                .as_ptr()
                .cast(),
        );
        if p.is_null() {
            return false;
        }
        let version: unsafe extern "C" fn() -> u32 = std::mem::transmute(p);
        if version() != 1 {
            return false;
        }
        [
            b"mgbfs_bitmap_route_v2\0".as_slice(),
            b"mgbfs_bitmap_route_grouped_v2\0".as_slice(),
            b"mgbfs_segmented_batch_route_v2\0".as_slice(),
        ]
        .iter()
        .all(|name| !libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()).is_null())
    }
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn bitmap_immutable_abi_ready() -> bool {
    false
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub type BitmapOwnerPageSetter = unsafe extern "C" fn(u32, u64) -> i32;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn bitmap_owner_page_setter() -> Option<BitmapOwnerPageSetter> {
    let p = unsafe {
        libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_bitmap_set_owner_page\0".as_ptr().cast(),
        )
    };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute::<*mut libc::c_void, BitmapOwnerPageSetter>(p) })
    }
}

/// Restore the route batch only after two consecutive drained, retry-free
/// layers with at least half of every destination queue left unused.
#[derive(Default)]
pub struct QueueBatchRecovery {
    quiet_layers: u8,
}
impl QueueBatchRecovery {
    pub fn observe(
        &mut self,
        current: u32,
        admitted: u32,
        peak: u32,
        capacity: u32,
        had_work: bool,
        retried: bool,
    ) -> u32 {
        if current >= admitted
            || capacity == 0
            || !had_work
            || retried
            || u64::from(peak) * 2 > u64::from(capacity)
        {
            self.quiet_layers = 0;
            return current;
        }
        self.quiet_layers = self.quiet_layers.saturating_add(1);
        if self.quiet_layers < 2 {
            return current;
        }
        self.quiet_layers = 0;
        current.saturating_mul(2).min(admitted)
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn batch_abi_ready() -> bool {
    if std::env::var("MGBFS_SEGMENT_TEST_BATCH").as_deref() == Ok("1")
        && std::env::var("MGBFS_SEGMENT_TEST_BATCH_ABI_MISSING").as_deref() == Ok("1")
    {
        return false;
    }
    unsafe {
        let marker = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_segmented_batch_strategy_abi_version\0"
                .as_ptr()
                .cast(),
        );
        if marker.is_null() {
            return false;
        }
        let version: unsafe extern "C" fn() -> u32 = std::mem::transmute(marker);
        if version() != 1 {
            return false;
        }
        let names: [&[u8]; 5] = [
            b"mgbfs_segmented_batch_route\0",
            b"mgbfs_bitmap_accept_batch\0",
            b"mgbfs_hash_batch_accept_profiled_v3\0",
            b"mgbfs_hash_batch_compact_tail_v2\0",
            b"mgbfs_segmented_dense_origins\0",
        ];
        names
            .iter()
            .all(|name| !libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()).is_null())
    }
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn batch_abi_ready() -> bool {
    false
}

pub fn segmented_loop_free_route_abi_ready() -> bool {
    loop_free_route_abi_ready(b"mgbfs_segmented_loop_free_route_v1\0")
}

pub fn segmented_compact_loop_free_route_abi_ready() -> bool {
    loop_free_route_abi_ready(b"mgbfs_segmented_compact_loop_free_route_v1\0")
}

pub fn segmented_compact_boundary_wide_filter_abi_ready() -> bool {
    segmented_wide_sender_filter_abi_ready()
        && segmented_compact_loop_free_route_abi_ready()
        && loop_free_route_abi_ready(b"mgbfs_segmented_compact_boundary_wide_filter_v1\0")
}

fn loop_free_route_abi_ready(_route: &[u8]) -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let kernels: [&[u8]; 2] = [_route, b"mgbfs_segmented_loop_free_scratch_v1\0"];
        batch_abi_ready()
            && kernels.iter().all(|name| unsafe {
                !libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast()).is_null()
            })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

pub type DenseOriginsFn =
    unsafe extern "C" fn(*const u32, u32, u32, u32, u32, *mut u32, *mut std::ffi::c_void) -> i32;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn dense_origins() -> Option<DenseOriginsFn> {
    unsafe {
        let p = libc::dlsym(
            libc::RTLD_DEFAULT,
            b"mgbfs_segmented_dense_origins\0".as_ptr().cast(),
        );
        if p.is_null() {
            None
        } else {
            Some(std::mem::transmute(p))
        }
    }
}
#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn dense_origins() -> Option<DenseOriginsFn> {
    None
}

/// Cursor over unfiltered origins. A filtered spill is tracked separately and
/// must drain before asking this cursor for another raw tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawTileCursor {
    next: u32,
    total: u32,
    tile: u32,
}
impl RawTileCursor {
    pub fn new(total: u32, tile: u32) -> Result<Self, &'static str> {
        if tile == 0 {
            return Err("SEGMENT_TILE_ZERO");
        }
        Ok(Self {
            next: 0,
            total,
            tile,
        })
    }
    pub fn next_tile(&mut self) -> Option<(u32, u32)> {
        if self.next == self.total {
            return None;
        }
        let begin = self.next;
        let count = (self.total - self.next).min(self.tile);
        self.next += count;
        Some((begin, count))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerDecision {
    Done,
    Same(bool),
    Next,
    Exhausted,
}
// Called only after *every* owner lane in the wave has drained, so observed
// cap reflects committed rows and no transient reservation from that wave.
pub fn owner_decision(
    spill: u32,
    cap: Option<u64>,
    observed: u64,
    segment_full: bool,
    cap_retry: bool,
    cap_probe: bool,
    accepted_progress: bool,
) -> Result<OwnerDecision, &'static str> {
    if cap_retry && cap.is_none() {
        return Err("SEGMENT_CAP_RETRY_WITHOUT_LIMIT");
    }
    if spill == 0 {
        return Ok(OwnerDecision::Done);
    }
    if let Some(limit) = cap {
        if observed > limit {
            return Err("SEGMENT_CAP_COUNTER_OVERFLOW");
        }
        if observed == limit {
            return if cap_probe && !accepted_progress {
                Ok(OwnerDecision::Exhausted)
            } else {
                Ok(OwnerDecision::Same(true))
            };
        }
        if cap_retry && !segment_full {
            return Ok(OwnerDecision::Same(false));
        }
    }
    Ok(OwnerDecision::Next)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strategy_values_and_rank_agreement() {
        assert_eq!(
            SegmentStrategy::parse(None).unwrap(),
            SegmentStrategy::Atomic
        );
        assert_eq!(
            SegmentStrategy::parse(Some("warp")).unwrap(),
            SegmentStrategy::Warp
        );
        assert_eq!(
            SegmentStrategy::parse(Some("batch")).unwrap(),
            SegmentStrategy::Batch
        );
        assert!(SegmentStrategy::parse(Some("wArp")).is_err());
        assert_eq!(agree(&[1, 1]).unwrap(), SegmentStrategy::Warp);
        assert!(agree(&[0, 1]).is_err());
        assert!(agree(&[3, 3]).is_err());
        assert!(agree(&[]).is_err());
    }
    #[test]
    fn capability_agreement_checks_batch_on_every_rank() {
        assert_eq!(
            agree_capabilities(&[0, 0x100]).unwrap(),
            SegmentStrategy::Atomic
        );
        assert_eq!(
            agree_capabilities(&[0x101, 1]).unwrap(),
            SegmentStrategy::Warp
        );
        assert_eq!(
            agree_capabilities(&[0x102, 0x102]).unwrap(),
            SegmentStrategy::Batch
        );
        assert_eq!(
            agree_capabilities(&[0x102, 2]),
            Err("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")
        );
        assert_eq!(
            agree_capabilities(&[2, 2]),
            Err("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")
        );
        assert_eq!(
            agree_capabilities(&[0x102, 0x101]),
            Err("SEGMENT_STRATEGY_RANK_MISMATCH")
        );
        assert_eq!(
            agree_capabilities(&[0x203]),
            Err("SEGMENT_STRATEGY_INVALID")
        );
    }
    #[test]
    fn raw_tile_cursor_preserves_unprocessed_tail() {
        let mut raw = RawTileCursor::new(6, 2).unwrap();
        assert_eq!(raw.next_tile(), Some((0, 2)));
        // Filtered spill belongs to this tile: the cursor does not advance while
        // the owner replays it, including a retry in the same bank after cap drain.
        let pending_spill = vec![1u32];
        assert_eq!(pending_spill, vec![1]);
        assert_eq!(raw.next_tile(), Some((2, 2)));
        assert_eq!(raw.next_tile(), Some((4, 2)));
        assert_eq!(raw.next_tile(), None);
        assert_eq!(RawTileCursor::new(1, 0).unwrap_err(), "SEGMENT_TILE_ZERO");
        assert_eq!(RawTileCursor::new(0, 1).unwrap().next_tile(), None);
    }
    #[test]
    fn cap_retry_waits_for_wave_drain_and_reuses_bank() {
        assert_eq!(
            owner_decision(3, Some(100), 97, false, true, false, false).unwrap(),
            OwnerDecision::Same(false)
        );
        assert_eq!(
            owner_decision(3, Some(100), 97, true, true, false, false).unwrap(),
            OwnerDecision::Next
        );
        assert_eq!(
            owner_decision(3, Some(100), 100, false, true, false, false).unwrap(),
            OwnerDecision::Same(true)
        );
        assert_eq!(
            owner_decision(3, Some(100), 100, false, true, true, false).unwrap(),
            OwnerDecision::Exhausted
        );
        assert_eq!(
            owner_decision(3, Some(100), 100, false, true, true, true).unwrap(),
            OwnerDecision::Same(true)
        );
        assert_eq!(
            owner_decision(0, Some(100), 100, true, true, true, false).unwrap(),
            OwnerDecision::Done
        );
        assert!(owner_decision(3, Some(100), 101, false, true, false, false).is_err());
        assert!(owner_decision(3, None, 0, false, true, false, false).is_err());
        assert_eq!(
            owner_decision(3, None, 0, true, false, false, false).unwrap(),
            OwnerDecision::Next
        );
    }
}

#[cfg(test)]
mod batch_recovery_policy_tests {
    use super::QueueBatchRecovery;
    #[test]
    fn grows_after_two_quiet_complete_layers_and_never_exceeds_admission() {
        let mut p = QueueBatchRecovery::default();
        assert_eq!(p.observe(2048, 8192, 1024, 4096, true, false), 2048);
        assert_eq!(p.observe(2048, 8192, 1024, 4096, true, false), 4096);
        assert_eq!(p.observe(4096, 8192, 1024, 4096, true, false), 4096);
        assert_eq!(p.observe(4096, 8192, 1024, 4096, true, false), 8192);
        assert_eq!(p.observe(8192, 8192, 100, 4096, true, false), 8192);
    }
    #[test]
    fn retry_busy_or_empty_layer_breaks_the_streak() {
        let mut p = QueueBatchRecovery::default();
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, false), 1024);
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, true), 1024);
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, false), 1024);
        assert_eq!(p.observe(1024, 8192, 3000, 4096, true, false), 1024);
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, false), 1024);
        assert_eq!(p.observe(1024, 8192, 0, 4096, false, false), 1024);
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, false), 1024);
        assert_eq!(p.observe(1024, 8192, 1, 4096, true, false), 2048);
    }
    #[test]
    fn saturating_growth_obeys_non_power_of_two_limits() {
        let mut p = QueueBatchRecovery::default();
        assert_eq!(p.observe(3000, 5000, 10, 4096, true, false), 3000);
        assert_eq!(p.observe(3000, 5000, 10, 4096, true, false), 5000);
        assert_eq!(
            p.observe(u32::MAX - 1, u32::MAX, 0, u32::MAX, true, false),
            u32::MAX - 1
        );
        assert_eq!(
            p.observe(u32::MAX - 1, u32::MAX, 0, u32::MAX, true, false),
            u32::MAX
        );
    }
}

#[cfg(test)]
mod batch_recovery_agreement_tests {
    use super::agree_recovery_capabilities;
    #[test]
    fn every_rank_agrees_on_opt_in_and_bad_values_fail_together() {
        assert_eq!(
            agree_recovery_capabilities(&[0x100, 0x100]),
            Ok((super::SegmentStrategy::Atomic, false))
        );
        assert_eq!(
            agree_recovery_capabilities(&[0x300, 0x300]),
            Ok((super::SegmentStrategy::Atomic, true))
        );
        assert_eq!(
            agree_recovery_capabilities(&[0x100, 0x300]),
            Err("SEGMENT_BATCH_RECOVERY_RANK_MISMATCH")
        );
        assert_eq!(
            agree_recovery_capabilities(&[0x500, 0x500]),
            Err("SEGMENT_BATCH_RECOVERY_INVALID")
        );
        assert_eq!(
            agree_recovery_capabilities(&[]),
            Err("SEGMENT_BATCH_RECOVERY_RANK_MISMATCH")
        );
        assert_eq!(
            agree_recovery_capabilities(&[0x302, 0x302]),
            Ok((super::SegmentStrategy::Batch, true))
        );
        assert_eq!(
            agree_recovery_capabilities(&[0x302, 0x202]),
            Err("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")
        );
    }
}

#[cfg(test)]
mod batch_queue_agreement_tests {
    use super::agree_recovery_geometry;
    #[test]
    fn mismatched_or_zero_queue_capacity_is_collectively_rejected() {
        let ad = |q: u64, v: u64| (q << 32) | v;
        assert_eq!(
            agree_recovery_geometry(&[ad(8, 0x100), ad(8, 0x100)]),
            Ok((super::SegmentStrategy::Atomic, false))
        );
        assert_eq!(
            agree_recovery_geometry(&[ad(8, 0x300), ad(8, 0x300)]),
            Ok((super::SegmentStrategy::Atomic, true))
        );
        assert_eq!(
            agree_recovery_geometry(&[ad(8, 0x100), ad(4, 0x100)]),
            Err("SEGMENTED_QUEUE_CAPACITY_RANK_MISMATCH")
        );
        assert_eq!(
            agree_recovery_geometry(&[ad(0, 0x100), ad(0, 0x100)]),
            Err("SEGMENTED_QUEUE_CAPACITY_INVALID")
        );
    }
}

#[cfg(test)]
mod bitmap_owner_page_agreement_tests {
    use super::{agree_owner_page_geometry, SegmentStrategy};
    fn ad(queue: u64, bitmap: u64, page_code: u64, cap: u64) -> u64 {
        (queue << 32) | (bitmap << 18) | (cap << 17) | (page_code << 11) | 0x100
    }
    #[test]
    fn owner_page_requires_identical_bitmap_mode_mapping_and_native_capability() {
        let v2 = 1 << 21;
        let residue = ad(8, 1, 0, 1) | (1 << 24) | (1 << 30);
        assert_eq!(
            agree_owner_page_geometry(&[residue | (1 << 31), residue]),
            Err("BITMAP_MATRIX_RESIDUE_SPAN_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 30), ad(8, 1, 0, 1)]),
            Err("BITMAP_MATRIX_RESIDUE_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 28), ad(8, 1, 0, 1)]),
            Err("BITMAP_AFFINE_BINARY_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 27), ad(8, 1, 0, 1)]),
            Err("BITMAP_MATRIX_STRUCTURAL_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 26), ad(8, 1, 0, 1)]),
            Err("BITMAP_AFFINE_LAYOUT_RANK_MISMATCH")
        );
        for (left, right) in [(0, 1), (1, 2), (2, 3)] {
            assert_eq!(
                agree_owner_page_geometry(&[
                    ad(8, 1, 0, 1) | (left << 24),
                    ad(8, 1, 0, 1) | (right << 24)
                ]),
                Err("BITMAP_AFFINE_COORDINATES_RANK_MISMATCH")
            );
        }
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 23), ad(8, 1, 0, 1)]),
            Err("BITMAP_PRIME_PHASE_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 22), ad(8, 1, 0, 1)]),
            Err("BITMAP_CYCLIC_PHASE_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 7, 1) | v2, ad(8, 1, 7, 1) | v2]),
            Ok((SegmentStrategy::Atomic, false, 64))
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 0), ad(8, 1, 0, 1)]),
            Ok((SegmentStrategy::Atomic, false, 0))
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 7, 1) | v2, ad(8, 1, 8, 1) | v2]),
            Err("BITMAP_OWNER_PAGE_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 63, 1) | v2, ad(8, 1, 63, 1) | v2]),
            Err("BITMAP_OWNER_PAGE_INVALID")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 7, 1), ad(8, 1, 7, 1)]),
            Err("BITMAP_OWNER_PAGE_NATIVE_ABI_MISSING")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | v2, ad(8, 1, 0, 1)]),
            Err("BITMAP_IMMUTABLE_ABI_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 0, 0, 1), ad(8, 1, 0, 1)]),
            Err("BITMAP_MODE_RANK_MISMATCH")
        );
        assert_eq!(
            agree_owner_page_geometry(&[ad(8, 1, 0, 1) | (1 << 19), ad(8, 1, 0, 1)]),
            Err("BITMAP_ORBIT_CAPABILITY_RANK_MISMATCH")
        );
    }
}

#[cfg(test)]
mod safe_warp_abi_tests {
    use super::{agree_owner_page_geometry, SegmentStrategy};
    #[test]
    fn all_hash_warp_ranks_require_safe_abi() {
        let queue = 8u64 << 32;
        let safe = 1u64 << 20;
        let bitmap = 1u64 << 18;
        assert_eq!(
            agree_owner_page_geometry(&[queue | safe | 1, queue | safe | 1]),
            Ok((SegmentStrategy::Warp, false, 0))
        );
        assert_eq!(
            agree_owner_page_geometry(&[queue | safe | 1, queue | 1]),
            Err("SEGMENT_WARP_SAFE_NATIVE_ABI_MISSING")
        );
        assert_eq!(
            agree_owner_page_geometry(&[queue | bitmap | 1, queue | bitmap | 1]),
            Ok((SegmentStrategy::Warp, false, 0))
        );
        assert_eq!(
            agree_owner_page_geometry(&[queue, queue]),
            Ok((SegmentStrategy::Atomic, false, 0))
        );
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub fn hash_series_abi_ready() -> bool {
    let symbols: &[&[u8]] = &[
        b"mgbfs_hash_batch_accept_profiled_v6\0",
        b"mgbfs_hash_extent_bank_summary_v1\0",
        b"mgbfs_hash_extent_gather_v1\0",
        b"mgbfs_hash_extent_sort_scratch_v1\0",
        b"mgbfs_hash_extent_sort_v1\0",
        b"mgbfs_hash_extent_prefixes_v1\0",
        b"mgbfs_hash_extent_remap_v1\0",
    ];
    symbols
        .iter()
        .all(|symbol| unsafe { !libc::dlsym(libc::RTLD_DEFAULT, symbol.as_ptr().cast()).is_null() })
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
pub fn hash_series_abi_ready() -> bool {
    false
}
