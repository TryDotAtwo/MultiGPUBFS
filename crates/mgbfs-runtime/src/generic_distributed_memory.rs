//! Byte-exact admission for retained-history routing. This is admission,
//! not a measured throughput tuner. Skew is handled by immutable-source batch retry before owner mutation.
use crate::generic_memory::MAX_ARENA_CAPACITY;
use mgbfs_core::Result;
const MAX_ROLLING_CAPACITY: u32 = (u32::MAX - 3) / 3;

/// Same-plan CSR construction evidence. Logical owner extents and observed
/// physical consumption are separate because CUDA pools can round reserves.
/// A lost or ambiguous ownership observation invalidates reuse admission.
#[derive(Default)]
pub(crate) struct CsrConstructionMemory {
    live: std::collections::BTreeMap<usize, u64>,
    live_bytes: u64,
    logical_peak: u64,
    physical_peak: u64,
    initial_free: u64,
    invalid: bool,
}

impl CsrConstructionMemory {
    pub(crate) fn new(initial_free: u64) -> Self {
        Self {
            initial_free,
            ..Self::default()
        }
    }

    pub(crate) fn allocated(&mut self, pointer: usize, bytes: usize, free: u64) {
        // This is a bounded diagnostic, never a new allocation limit. If a
        // constructor grows beyond it, the next request drops the snapshot.
        if self.invalid {
            return;
        }
        if pointer == 0 || self.live.len() >= 4096 || self.live.contains_key(&pointer) {
            self.invalid = true;
            self.live.clear();
            return;
        }
        let Some(live) = self.live_bytes.checked_add(bytes.max(1) as u64) else {
            self.invalid = true;
            self.live.clear();
            return;
        };
        self.live.insert(pointer, bytes.max(1) as u64);
        self.live_bytes = live;
        self.logical_peak = self.logical_peak.max(live);
        self.observe_free(free);
    }

    pub(crate) fn observe_free(&mut self, free: u64) {
        self.physical_peak = self
            .physical_peak
            .max(self.initial_free.saturating_sub(free));
    }

    pub(crate) fn released(&mut self, pointer: usize) {
        if let Some(bytes) = self.live.remove(&pointer) {
            self.live_bytes -= bytes;
        }
    }

    pub(crate) fn peak(&self) -> Option<u64> {
        (!self.invalid).then_some(self.logical_peak.max(self.physical_peak))
    }
}

pub(crate) fn csr_snapshot_fits(free: u64, construction: Option<u64>, reserve: u64) -> bool {
    construction
        .and_then(|bytes| bytes.checked_add(reserve))
        .is_some_and(|required| free >= required)
}

#[cfg(test)]
mod csr_resident_admission_tests {
    #[test]
    fn ownership_peak_and_physical_rounding_guard_reuse_before_allocation() {
        use super::{csr_snapshot_fits, CsrConstructionMemory};
        let mut memory = CsrConstructionMemory::new(1000);
        memory.allocated(1, 64, 936);
        memory.allocated(2, 32, 880);
        memory.released(1);
        memory.allocated(1, 8, 920);
        assert_eq!(memory.peak(), Some(120));
        memory.observe_free(872);
        assert_eq!(memory.peak(), Some(128));
        assert!(csr_snapshot_fits(148, memory.peak(), 20));
        assert!(!csr_snapshot_fits(147, memory.peak(), 20));
        assert!(csr_snapshot_fits(147 + 64, memory.peak(), 20));
        assert!(!csr_snapshot_fits(140, None, 20));
        assert!(!csr_snapshot_fits(u64::MAX, Some(u64::MAX), 1));
        memory.allocated(2, 32, 900);
        assert_eq!(memory.peak(), None);
        let mut overflow = CsrConstructionMemory::new(0);
        overflow.allocated(1, usize::MAX, 0);
        overflow.allocated(2, 1, 0);
        assert_eq!(overflow.peak(), None);
    }
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidentStateSpec {
    pub codec: String,
    pub source_elements: u32,
    pub key_bytes: u32,
    pub program_digest: String,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GenericDistributedMemoryPlan {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_state: Option<ResidentStateSpec>,
    #[serde(default = "cuda_generator")]
    pub generator_backend: String,
    #[serde(default = "hash_history_algorithm")]
    pub history_algorithm: String,
    #[serde(default)]
    pub owner_lanes: u32,
    #[serde(default)]
    pub sorted_owner_bytes: u64,
    #[serde(default)]
    pub driver_graph_reserve_bytes: u64,
    #[serde(default)]
    pub parent_transport: bool,
    #[serde(default)]
    pub sort_candidates: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub compact_transport: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub dense_local_direct_rank: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub compact_route_lookahead: bool,
    #[serde(
        default = "one_packet_slot",
        skip_serializing_if = "uses_one_packet_slot"
    )]
    pub compact_packet_slots: u32,
    #[serde(
        default = "one_packet_slot",
        skip_serializing_if = "uses_one_packet_slot"
    )]
    pub compact_receive_slots: u32,
    #[serde(default = "retained_history_layers")]
    pub history_layers: u32,
    pub state_bytes: u32,
    pub elements: u32,
    pub world: u32,
    pub shards: u32,
    pub capacity: u32,
    pub batch: u32,
    pub table_layout: String,
    pub queue_capacity: u32,
    pub table_slots: u64,
    pub generator_bytes: u64,
    pub device_bytes: u64,
}
fn retained_history_layers() -> u32 {
    1
}
fn is_false(value: &bool) -> bool {
    !*value
}
fn one_packet_slot() -> u32 {
    1
}
fn uses_one_packet_slot(value: &u32) -> bool {
    *value == 1
}
fn compact_transport_requested(world: u32) -> bool {
    world > 1
        && std::env::var_os("MGBFS_SEGMENT_PACKET_CONTROL_ADDR").is_some()
        && (std::env::var("MGBFS_EXPERIMENTAL_SEGMENTED24").as_deref() == Ok("1")
            || compact_path_requested())
}
pub(crate) fn compact_path_requested() -> bool {
    std::env::var("MGBFS_GENERIC_PATH_COMPACT").as_deref() == Ok("1")
        && std::env::var("MGBFS_GENERIC_PATH_APPEND_ONLY").as_deref() == Ok("1")
}
pub(crate) fn dense_local_direct_rank_requested() -> Result<bool> {
    match std::env::var("MGBFS_DENSE_LOCAL_DIRECT_RANK").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err("DENSE_LOCAL_DIRECT_RANK_OPTION".into()),
    }
}
pub(crate) fn compact_producer_factor(world: u32) -> u32 {
    world.clamp(2, 4)
}
fn dense_queue_bank_count(world: u32) -> usize {
    if world == 1 {
        2
    } else {
        3
    }
}
fn compact_exchange_bytes(
    shards: u32,
    rows: u64,
    row_bytes: u64,
    tx_slots: u32,
    rx_slots: u32,
) -> Option<u64> {
    // Charge full wire widths and reserve decoded rows for each additional RX
    // window. Some codecs use the wire payload directly and need less memory.
    let wire_windows = u64::from(tx_slots) + u64::from(rx_slots);
    let extra_decode_windows = u64::from(rx_slots.checked_sub(1)?);
    let wire_headers = 8 * wire_windows * u64::from(shards).min(rows);
    (wire_windows + extra_decode_windows)
        .checked_mul(rows)?
        .checked_mul(row_bytes)?
        .checked_add(wire_headers)
}
fn compact_producer_bytes(world: u32, shards: u32, rows: u64, row_bytes: u64) -> Option<u64> {
    let counts_and_status = 4 * u64::from(world) * u64::from(shards) + 8;
    rows.checked_mul(u64::from(compact_producer_factor(world)))?
        .checked_mul(row_bytes)?
        .checked_add(counts_and_status)
}
fn transport_queue_bytes(
    world: u32,
    shards: u32,
    rows: u32,
    payload: u64,
    compact: bool,
    local_rank: bool,
    tx_slots: u32,
    rx_slots: u32,
) -> Option<u64> {
    let boxes = u64::from(world) * u64::from(shards);
    let row_bytes = 32 + payload;
    let rows = u64::from(rows);
    if local_rank {
        // One producer of compact rank records, one status entry per shard,
        // and no exchange windows. Empty buffers still allocate one byte.
        rows.checked_mul(32)?.checked_add(4 * boxes + 8 + 7)
    } else if compact {
        compact_exchange_bytes(shards, rows, row_bytes, tx_slots, rx_slots)?
            .checked_add(compact_producer_bytes(world, shards, rows, row_bytes)?)?
            .checked_add(4 * u64::from(world))
    } else {
        let banks = dense_queue_bank_count(world) as u64;
        (banks * boxes).checked_mul(rows.checked_mul(row_bytes)?.checked_add(4)?)
    }
}
fn cuda_generator() -> String {
    "cuda".into()
}
fn hash_history_algorithm() -> String {
    "HASH".into()
}

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
pub(crate) mod segmented_path_workspace {
    use mgbfs_core::Result;
    use std::mem::size_of;

    const QUERY_BYTES: usize = 256 << 10;
    pub(crate) const STATUS_BYTES: usize = size_of::<u32>();
    pub(crate) const TARGET_HIT_BYTES: usize = 4 * size_of::<u32>();
    pub(crate) const MEETING_BYTES: usize = 6 * size_of::<u32>();
    pub(crate) type Reply = [u64; 4];

    pub(crate) struct TargetLookupLayout {
        pub(crate) rows: usize,
        pub(crate) coordinates: usize,
        pub(crate) hashes: usize,
        pub(crate) hits: usize,
    }

    impl TargetLookupLayout {
        pub(crate) fn new(elements: usize) -> Result<Self> {
            let coordinates = elements
                .checked_mul(size_of::<i64>())
                .filter(|&bytes| bytes != 0)
                .ok_or("SEGMENTED_NEAREST_TARGET_BYTES")?;
            let row = coordinates
                .checked_add(size_of::<u64>() + TARGET_HIT_BYTES)
                .ok_or("SEGMENTED_NEAREST_TARGET_BYTES")?;
            let rows = (QUERY_BYTES / row).max(1);
            Ok(Self {
                rows,
                coordinates: rows * coordinates,
                hashes: rows * size_of::<u64>(),
                hits: rows * TARGET_HIT_BYTES,
            })
        }

        pub(crate) fn device_bytes(&self) -> Result<u64> {
            (self.coordinates as u64)
                .checked_add(self.hashes as u64 + self.hits as u64 + STATUS_BYTES as u64)
                .ok_or_else(|| "SEGMENTED_NEAREST_TARGET_BYTES".into())
        }
    }

    pub(crate) fn reply_bytes(world: usize) -> Result<[usize; 2]> {
        let tx = size_of::<Reply>();
        let rx = tx
            .checked_mul(world)
            .ok_or("SEGMENTED_NEAREST_REPLY_BYTES")?;
        Ok([tx, rx])
    }

    pub(crate) fn nearest_bytes(elements: usize, world: usize, bidirectional: bool) -> Result<u64> {
        let [tx, rx] = reply_bytes(world)?;
        let meeting = if bidirectional {
            MEETING_BYTES + STATUS_BYTES
        } else {
            0
        };
        TargetLookupLayout::new(elements)?
            .device_bytes()?
            .checked_add(tx as u64 + meeting as u64)
            .and_then(|bytes| bytes.checked_add(rx as u64))
            .ok_or_else(|| "SEGMENTED_NEAREST_TARGET_BYTES".into())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct HistoryMemory {
    pub(crate) extra_row_bytes: u64,
    pub(crate) shared_path_queues: bool,
}
impl HistoryMemory {
    fn one_history(extra_row_bytes: u64) -> Self {
        Self {
            extra_row_bytes,
            shared_path_queues: false,
        }
    }

    pub(crate) fn required_bytes(self, plan: &GenericDistributedMemoryPlan) -> Result<u64> {
        let one = plan
            .device_bytes
            .checked_add(
                u64::from(plan.capacity)
                    .checked_mul(self.extra_row_bytes)
                    .ok_or("GENERIC_HISTORY_ADMISSION_BYTES")?,
            )
            .ok_or("GENERIC_HISTORY_ADMISSION_BYTES")?;
        if !self.shared_path_queues {
            return Ok(one);
        }
        let queues = plan.shared_path_queue_bytes()?;
        one.checked_sub(queues)
            .and_then(|other| one.checked_add(other))
            .ok_or_else(|| "NATIVE_PATH_DUAL_ARENA_BYTES".into())
    }
}

impl GenericDistributedMemoryPlan {
    pub fn new(
        elements: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        batch: u32,
        generators: u32,
        generator_bytes: u64,
    ) -> Result<Self> {
        Self::with_storage(
            elements,
            world,
            shards,
            capacity,
            batch,
            generators,
            generator_bytes,
            8,
        )
    }
    pub fn with_storage(
        elements: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        batch: u32,
        generators: u32,
        generator_bytes: u64,
        state_bytes: u32,
    ) -> Result<Self> {
        Self::with_storage_layout(
            elements,
            world,
            shards,
            capacity,
            batch,
            generators,
            generator_bytes,
            state_bytes,
            compact_transport_requested(world),
            dense_local_direct_rank_requested()?,
        )?
        .with_requested_compact_pipeline()
    }
    fn with_storage_layout(
        elements: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        batch: u32,
        generators: u32,
        generator_bytes: u64,
        state_bytes: u32,
        compact_transport: bool,
        dense_local_direct_rank: bool,
    ) -> Result<Self> {
        if dense_local_direct_rank && (world != 1 || compact_transport) {
            return Err("DENSE_LOCAL_DIRECT_RANK_REQUIRES_SINGLE_RANK".into());
        }
        if ![1, 8].contains(&state_bytes)
            || elements == 0
            || !(1..=128).contains(&world)
            || !(1..=4096).contains(&shards)
            || capacity == 0
            || capacity > MAX_ARENA_CAPACITY
            || batch == 0
            || batch > capacity
            || generators == 0
        {
            return Err("GENERIC_DISTRIBUTED_SHAPE".into());
        }
        if crate::generic_gemm::requested()?
            && u64::from(batch) * u64::from(if state_bytes == 1 { 1 } else { elements }) > 1048576
        {
            return Err("GEMM_BATCH_EXCEEDS_ADMISSION".into());
        }
        let full = batch
            .checked_mul(generators)
            .filter(|v| *v < 0x80000000)
            .ok_or("GENERIC_QUEUE_INDEX_RANGE")?;
        let boxes = u64::from(world) * u64::from(shards);
        let full = u64::from(full);
        // Compact queues hold a recipient's complete packet. Shards occupy
        // ranges inside that packet and do not divide its row capacity.
        let queue_target = if compact_transport || dense_local_direct_rank {
            (full + u64::from(world) - 1) / u64::from(world)
        } else {
            ((full + boxes - 1) / boxes) * 4
        };
        let queue_capacity = full.min(queue_target.max(u64::from(generators))) as u32;
        if !compact_transport
            && !dense_local_direct_rank
            && u64::from(queue_capacity) * boxes >= 0x7fffffff
        {
            return Err("GENERIC_QUEUE_INDEX_RANGE".into());
        }
        // Logical shard hash regions share one exact table and overflow reserve.
        // Immutable pending origins include the source queue AND shard.
        let table_slots = u64::from(capacity)
            .checked_mul(2)
            .and_then(u64::checked_next_power_of_two)
            .ok_or("GENERIC_SHARD_SLOTS")?;
        let checked = || -> Option<u64> {
            let gather_rows = if crate::generic_memory::nearest_direct_rows() {
                1
            } else {
                capacity
            };
            let arena = u64::from(elements)
                .checked_mul(u64::from(capacity) + u64::from(gather_rows))?
                .checked_mul(u64::from(state_bytes))?
                .checked_add(u64::from(capacity) * 8)?;
            let tables = u64::from(table_slots).checked_mul(8)?;
            let payload = if state_bytes == 1 && elements <= 24 {
                0
            } else {
                u64::from(elements) * u64::from(state_bytes)
            };
            let queues = transport_queue_bytes(
                world,
                shards,
                queue_capacity,
                payload,
                compact_transport,
                dense_local_direct_rank,
                1,
                1,
            )?;
            arena
                .checked_add(tables)?
                .checked_add(queues)?
                .checked_add(generator_bytes)?
                .checked_add(
                    98 + u64::from(world) * 20
                        + if !dense_local_direct_rank && state_bytes == 1 && elements <= 24 {
                            if world == 1 {
                                2
                            } else {
                                3
                            }
                        } else {
                            0
                        },
                )
        };
        let device_bytes = checked()
            .ok_or("GENERIC_DISTRIBUTED_BYTES_OVERFLOW")?
            .checked_add(crate::generic_gemm::workspace(elements, generators, batch)?)
            .ok_or("GEMM_WORKSPACE_OVERFLOW")?;
        Self {
            resident_state: None,
            generator_backend: if crate::generic_gemm::requested()? {
                "gemm".into()
            } else {
                cuda_generator()
            },
            history_algorithm: hash_history_algorithm(),
            owner_lanes: 0,
            sorted_owner_bytes: 0,
            driver_graph_reserve_bytes: 0,
            parent_transport: false,
            sort_candidates: false,
            compact_transport,
            dense_local_direct_rank,
            compact_route_lookahead: false,
            compact_packet_slots: 1,
            compact_receive_slots: 1,
            history_layers: 1,
            table_layout: "SHARD_HASH_REGIONS_SHARED_OVERFLOW".into(),
            state_bytes,
            elements,
            world,
            shards,
            capacity,
            batch,
            queue_capacity,
            table_slots,
            generator_bytes,
            device_bytes,
        }
        .with_parent_transport(match std::env::var("MGBFS_GENERIC_TRANSPORT").as_deref() {
            Ok("parent") => true,
            Ok("full") | Err(_) => false,
            _ => return Err("GENERIC_TRANSPORT_MODE".into()),
        })?
        .with_sort_candidates(match std::env::var("MGBFS_GENERIC_SORT").as_deref() {
            Ok("radix") => true,
            Ok("none") | Err(_) => false,
            _ => return Err("GENERIC_SORT_MODE".into()),
        })
    }
    pub fn automatic(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
    ) -> Result<Self> {
        Self::automatic_storage(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            8,
        )
    }
    pub fn automatic_storage(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
    ) -> Result<Self> {
        let reserve = crate::generic_memory::admission_reserve_bytes()?;
        let budget = free_bytes
            .checked_sub(reserve)
            .ok_or("GENERIC_DISTRIBUTED_HEADROOM")?;
        let ceiling = upper_bound
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(MAX_ARENA_CAPACITY)) as u32;
        if ceiling == 0 {
            return Err("GENERIC_DISTRIBUTED_EMPTY_BOUND".into());
        }
        // Reserve at most a quarter for predictable transport, then admit the
        // largest history arena with the actual bounded queues included.
        let ceiling_batch = ceiling
            .min((1 << 20) / generators.max(1))
            .min(if crate::generic_gemm::requested()? {
                (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
            } else {
                u32::MAX
            })
            .max(1);
        let minimum = Self::with_storage(
            elements,
            world,
            shards,
            1,
            1,
            generators,
            generator_bytes,
            state_bytes,
        )?;
        if minimum.device_bytes > budget {
            return Err("GENERIC_DISTRIBUTED_NO_CAPACITY".into());
        }
        let queue_budget = (budget / 4).max(minimum.transport_bytes());
        let mut lo = 1;
        let mut hi = ceiling_batch;
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            let p = Self::with_storage(
                elements,
                world,
                shards,
                mid,
                mid,
                generators,
                generator_bytes,
                state_bytes,
            )?;
            if p.transport_bytes() <= queue_budget {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Self::automatic_storage_fixed_batch(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            lo,
        )
    }
    pub fn automatic_storage_fixed_batch(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        batch_target: u32,
    ) -> Result<Self> {
        if batch_target == 0 {
            return Err("GENERIC_BATCH_TARGET".into());
        }
        let reserve = crate::generic_memory::admission_reserve_bytes()?;
        let budget = free_bytes
            .checked_sub(reserve)
            .ok_or("GENERIC_DISTRIBUTED_HEADROOM")?;
        let ceiling = upper_bound
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(MAX_ARENA_CAPACITY)) as u32;
        if ceiling == 0 {
            return Err("GENERIC_DISTRIBUTED_EMPTY_BOUND".into());
        }
        if Self::with_storage(
            elements,
            world,
            shards,
            1,
            1,
            generators,
            generator_bytes,
            state_bytes,
        )?
        .device_bytes
            > budget
        {
            return Err("GENERIC_DISTRIBUTED_NO_CAPACITY".into());
        }
        let mut low = 1;
        let mut high = ceiling;
        while low < high {
            let mid = low + (high - low + 1) / 2;
            let p = Self::with_storage(
                elements,
                world,
                shards,
                mid,
                mid.min(batch_target)
                    .min(if crate::generic_gemm::requested()? {
                        (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
                    } else {
                        u32::MAX
                    }),
                generators,
                generator_bytes,
                state_bytes,
            )?;
            if p.device_bytes <= budget {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Self::with_storage(
            elements,
            world,
            shards,
            low,
            low.min(batch_target)
                .min(if crate::generic_gemm::requested()? {
                    (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
                } else {
                    u32::MAX
                }),
            generators,
            generator_bytes,
            state_bytes,
        )
    }
    fn with_requested_compact_pipeline(self) -> Result<Self> {
        if self.dense_local_direct_rank {
            return Ok(self);
        }
        let enabled = self.compact_transport
            && std::env::var("MGBFS_SEGMENT_PACKET_ROUTE_LOOKAHEAD").as_deref() == Ok("1");
        let slots = match std::env::var("MGBFS_SEGMENT_PACKET_RING_SLOTS") {
            Err(std::env::VarError::NotPresent) => 1,
            Ok(value) if value == "1" => 1,
            Ok(value) if value == "3" => 3,
            _ => return Err("MGBFS_SEGMENT_PACKET_RING_SLOTS_REQUIRES_1_OR_3".into()),
        };
        let receive_slots = match std::env::var("MGBFS_SEGMENT_PACKET_RX_SLOTS") {
            Err(std::env::VarError::NotPresent) => 1,
            Ok(value) if value == "1" => 1,
            Ok(value) if value == "3" => 3,
            _ => return Err("MGBFS_SEGMENT_PACKET_RX_SLOTS_REQUIRES_1_OR_3".into()),
        };
        self.with_compact_lookahead(enabled)?
            .with_compact_packet_slots(slots)?
            .with_compact_receive_slots(receive_slots)
    }
    fn with_compact_packet_slots(mut self, slots: u32) -> Result<Self> {
        if !matches!(slots, 1 | 3) {
            return Err("MGBFS_SEGMENT_PACKET_RING_SLOTS_REQUIRES_1_OR_3".into());
        }
        if slots == 3 && (!self.compact_transport || self.world < 2) {
            return Err("SEGMENT_PACKET_RING_REQUIRES_COMPACT_TRANSPORT".into());
        }
        if slots == self.compact_packet_slots {
            return Ok(self);
        }
        let old = self.transport_bytes();
        self.compact_packet_slots = slots;
        self.device_bytes = self
            .device_bytes
            .checked_sub(old)
            .and_then(|other| other.checked_add(self.transport_bytes()))
            .ok_or("SEGMENT_PACKET_RING_TRANSPORT_BYTES")?;
        Ok(self)
    }
    fn with_compact_receive_slots(mut self, slots: u32) -> Result<Self> {
        if !matches!(slots, 1 | 3) {
            return Err("MGBFS_SEGMENT_PACKET_RX_SLOTS_REQUIRES_1_OR_3".into());
        }
        if slots == 3 && self.compact_packet_slots != 3 {
            return Err("SEGMENT_PACKET_RX_RING_REQUIRES_TX_RING".into());
        }
        if slots == self.compact_receive_slots {
            return Ok(self);
        }
        let old = self.transport_bytes();
        self.compact_receive_slots = slots;
        self.device_bytes = self
            .device_bytes
            .checked_sub(old)
            .and_then(|other| other.checked_add(self.transport_bytes()))
            .ok_or("SEGMENT_PACKET_RX_RING_TRANSPORT_BYTES")?;
        Ok(self)
    }
    fn with_compact_lookahead(mut self, enabled: bool) -> Result<Self> {
        if enabled && !self.compact_transport {
            return Err("GENERIC_LOOKAHEAD_REQUIRES_COMPACT_TRANSPORT".into());
        }
        if enabled == self.compact_route_lookahead {
            return Ok(self);
        }
        let old = self.transport_bytes();
        self.compact_route_lookahead = enabled;
        self.device_bytes = self
            .device_bytes
            .checked_sub(old)
            .and_then(|bytes| bytes.checked_add(self.transport_bytes()))
            .ok_or("GENERIC_LOOKAHEAD_TRANSPORT_BYTES")?;
        Ok(self)
    }
    fn alternate_producer_bytes(&self) -> u64 {
        if !self.compact_route_lookahead {
            return 0;
        }
        compact_producer_bytes(
            self.world,
            self.shards,
            u64::from(self.queue_capacity),
            32 + self.queue_payload_bytes() as u64,
        )
        .unwrap_or(u64::MAX)
    }
    pub fn transport_bytes(&self) -> u64 {
        transport_queue_bytes(
            self.world,
            self.shards,
            self.queue_capacity,
            self.queue_payload_bytes() as u64,
            self.compact_transport,
            self.dense_local_direct_rank,
            self.compact_packet_slots,
            self.compact_receive_slots,
        )
        .unwrap_or(u64::MAX)
        .saturating_add(
            if !self.dense_local_direct_rank && (self.packed_candidates() || self.parent_transport)
            {
                if self.world == 1 {
                    2
                } else {
                    3
                }
            } else {
                0
            },
        )
        .saturating_add(self.parent_cache_bytes())
        .saturating_add(self.sort_cache_bytes())
        .saturating_add(self.alternate_producer_bytes())
    }
    pub fn packed_candidates(&self) -> bool {
        self.state_bytes == 1 && self.elements <= 24
    }
    pub fn queue_payload_bytes(&self) -> usize {
        if self.packed_candidates() || self.parent_transport {
            0
        } else {
            self.elements as usize * self.state_bytes as usize
        }
    }
    pub(crate) fn dense_queue_bank_count(&self) -> usize {
        dense_queue_bank_count(self.world)
    }
    pub(crate) fn dense_queue_bank_extents(&self) -> [usize; 3] {
        let boxes = self.world as usize * self.shards as usize;
        let rows = boxes * self.queue_capacity as usize;
        [
            rows * 32,
            boxes * 4,
            (rows * self.queue_payload_bytes()).max(1),
        ]
    }
    pub(crate) fn shared_path_queue_bytes(&self) -> Result<u64> {
        if self.history_layers != 1
            || self.history_algorithm != "HASH"
            || self.parent_transport
            || self.sort_candidates
            || self.packed_candidates()
        {
            return Err("NATIVE_PATH_SHARED_QUEUE_LAYOUT".into());
        }
        if self.compact_transport {
            // Both sides own their route producers and receive counters. Only
            // the packet exchange windows move when the search switches sides.
            return compact_exchange_bytes(
                self.shards,
                u64::from(self.queue_capacity),
                32 + self.queue_payload_bytes() as u64,
                self.compact_packet_slots,
                self.compact_receive_slots,
            )
            .ok_or_else(|| "NATIVE_PATH_DUAL_ARENA_BYTES".into());
        }
        Ok(self.dense_queue_bank_count() as u64
            * self
                .dense_queue_bank_extents()
                .into_iter()
                .map(|extent| extent as u64)
                .sum::<u64>())
    }
    pub fn parent_cache_bytes(&self) -> u64 {
        if self.parent_transport {
            u64::from(self.world + 2)
                * u64::from(self.batch)
                * u64::from(self.elements)
                * u64::from(self.state_bytes)
                + u64::from(self.world) * 12
        } else {
            0
        }
    }
    pub fn sort_cache_bytes(&self) -> u64 {
        if self.sort_candidates {
            u64::from(self.shards)
                * (u64::from(self.world) * u64::from(self.queue_capacity) * 88 + 65536)
        } else {
            0
        }
    }
    pub fn with_sort_candidates(mut self, enabled: bool) -> Result<Self> {
        if enabled == self.sort_candidates {
            return Ok(self);
        }
        let old = self.transport_bytes();
        self.sort_candidates = enabled;
        let new = self.transport_bytes();
        self.device_bytes = self
            .device_bytes
            .checked_sub(old)
            .and_then(|b| b.checked_add(new))
            .ok_or("GENERIC_SORT_TRANSPORT_BYTES")?;
        Ok(self)
    }
    pub fn with_parent_transport(mut self, enabled: bool) -> Result<Self> {
        let enabled = enabled && !self.packed_candidates();
        if enabled == self.parent_transport {
            return Ok(self);
        }
        let old = self.transport_bytes();
        self.parent_transport = enabled;
        let new = self.transport_bytes();
        self.device_bytes = self
            .device_bytes
            .checked_sub(old)
            .and_then(|b| b.checked_add(new))
            .ok_or("GENERIC_PARENT_TRANSPORT_BYTES")?;
        Ok(self)
    }

    pub(crate) fn explicit_csr(world: u32, batch: u32) -> Result<Self> {
        if world == 1 {
            Self::with_storage_history_layout(1, 1, 1, batch, batch, 1, 0, 8, 1, false, true)
        } else {
            Self::with_storage_history(1, world, 1, batch, batch, 1, 0, 8, 1)
        }
    }

    pub fn with_storage_history(
        elements: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        batch: u32,
        generators: u32,
        generator_bytes: u64,
        state_bytes: u32,
        history_layers: u32,
    ) -> Result<Self> {
        Self::with_storage_history_layout(
            elements,
            world,
            shards,
            capacity,
            batch,
            generators,
            generator_bytes,
            state_bytes,
            history_layers,
            compact_transport_requested(world),
            dense_local_direct_rank_requested()?,
        )?
        .with_requested_compact_pipeline()
    }
    fn with_storage_history_layout(
        elements: u32,
        world: u32,
        shards: u32,
        capacity: u32,
        batch: u32,
        generators: u32,
        generator_bytes: u64,
        state_bytes: u32,
        history_layers: u32,
        compact_transport: bool,
        dense_local_direct_rank: bool,
    ) -> Result<Self> {
        if history_layers == 3 && capacity > MAX_ROLLING_CAPACITY {
            return Err("GENERIC_ROLLING_ROW_RANGE".into());
        }
        if ![1, 3].contains(&history_layers) {
            return Err("GENERIC_HISTORY_GEOMETRY".into());
        }
        let mut p = Self::with_storage_layout(
            elements,
            world,
            shards,
            capacity,
            batch,
            generators,
            generator_bytes,
            state_bytes,
            compact_transport,
            dense_local_direct_rank,
        )?;
        if history_layers == 3 {
            let old = p.table_slots;
            let slots = u64::from(capacity)
                .checked_mul(6)
                .and_then(u64::checked_next_power_of_two)
                .ok_or("GENERIC_ROLLING_TABLE")?;
            p.device_bytes = p
                .device_bytes
                .checked_add(
                    u64::from(elements)
                        * u64::from(capacity + capacity.min(1000))
                        * u64::from(state_bytes)
                        + u64::from(capacity) * 24
                        + u64::from(slots - old) * 8,
                )
                .ok_or("GENERIC_ROLLING_BYTES")?;
            p.table_slots = slots;
            p.table_layout = "THREE_BANK_SHARED_TOMBSTONE_HISTORY".into();
        }
        p.history_layers = history_layers;
        Ok(p)
    }
    pub fn automatic_storage_history(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        history_layers: u32,
    ) -> Result<Self> {
        Self::automatic_storage_history_with_row_bytes(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            history_layers,
            0,
        )
    }
    pub fn automatic_storage_history_with_row_bytes(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        history_layers: u32,
        extra_row_bytes: u64,
    ) -> Result<Self> {
        Self::automatic_storage_with_history_memory(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            history_layers,
            HistoryMemory::one_history(extra_row_bytes),
        )
    }
    /// Bound the automatic parent batch before sizing history. A compact
    /// path packet holds max(G, ceil(B*G/P)) rows for one recipient (all
    /// shards). Invert that bound instead of editing a validated queue size.
    /// Thus producers, TX/RX, both histories and worker validation all use
    /// the same geometry. Explicit batch requests retain their own admission.
    fn path_batch_ceiling(
        &self,
        ceiling: u32,
        generators: u32,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<u32> {
        if !self.compact_transport
            || self.world < 2
            || self.compact_packet_slots != 3
            || self.compact_receive_slots != 3
            || self.history_layers != 1
            || self.history_algorithm != "HASH"
            || self.generator_backend != "cuda"
            || self.parent_transport
            || self.sort_candidates
            || self.packed_candidates()
        {
            return Ok(ceiling);
        }
        let Some(value) = get("MGBFS_SEGMENT_QUEUE_CAP") else {
            return Ok(ceiling);
        };
        let enabled = |name: &str| get(name).as_deref() == Some("1");
        let mode = if enabled("MGBFS_GENERIC_PATH_WINDOW") {
            "MGBFS_SEGMENT_WINDOW_V1"
        } else {
            "MGBFS_SEGMENT_NEAREST_V1"
        };
        if !enabled("MGBFS_GENERIC_PATH_MAXMEMORY")
            || !enabled(mode)
            || !enabled("MGBFS_EXPERIMENTAL_SEGMENTED24")
            || get("MGBFS_SEGMENT_STRATEGY").as_deref() != Some("batch")
            || get("MGBFS_SEGMENT_HASH_SERIES").as_deref() == Some("0")
            || enabled("MGBFS_EXPERIMENTAL_BITMAP")
            || enabled("MGBFS_SEGMENT_RESIDENT_ALPHABET8")
            || enabled("MGBFS_SEGMENT_EXACT_EXCHANGE")
            || enabled("MGBFS_GENERIC_PATH_COMPACT")
            || get("MGBFS_SEGMENT_TEST_QUEUE_CAP").is_some()
        {
            return Ok(ceiling);
        }
        let cap = value.parse::<u32>().map_err(|_| "SEGMENTED_QUEUE_CAP")?;
        if cap == 0 {
            return Err("SEGMENTED_QUEUE_CAP".into());
        }
        // A sub-parent explicit limit cannot certify this reduction. Keep
        // full admission for it and leave the original runtime guard intact.
        if generators == 0 || cap < generators {
            return Ok(ceiling);
        }
        let parents = u64::from(cap) * u64::from(self.world) / u64::from(generators);
        Ok(parents.min(u64::from(ceiling)) as u32)
    }

    pub(crate) fn automatic_storage_with_history_memory(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        history_layers: u32,
        memory: HistoryMemory,
    ) -> Result<Self> {
        let reserve = crate::generic_memory::admission_reserve_bytes()?;
        let budget = free_bytes
            .checked_sub(reserve)
            .ok_or("GENERIC_DISTRIBUTED_HEADROOM")?;
        let ceiling = upper_bound
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(if history_layers == 3 {
                MAX_ROLLING_CAPACITY
            } else {
                MAX_ARENA_CAPACITY
            })) as u32;
        if ceiling == 0 {
            return Err("GENERIC_DISTRIBUTED_EMPTY_BOUND".into());
        }
        // Reserve at most a quarter for predictable transport, then admit the
        // largest history arena with the actual bounded queues included.
        let ceiling_batch = ceiling
            .min((1 << 20) / generators.max(1))
            .min(if crate::generic_gemm::requested()? {
                (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
            } else {
                u32::MAX
            })
            .max(1);
        let minimum = Self::with_storage_history(
            elements,
            world,
            shards,
            1,
            1,
            generators,
            generator_bytes,
            state_bytes,
            history_layers,
        )?;
        if memory.required_bytes(&minimum)? > budget {
            return Err("GENERIC_DISTRIBUTED_NO_CAPACITY".into());
        }
        // Keep the prior per-direction queue budget; reclaim the removed copy
        // for visited and frontier storage instead of increasing the batch.
        let queue_budget =
            (budget / if memory.shared_path_queues { 8 } else { 4 }).max(minimum.transport_bytes());
        let mut lo = 1;
        let mut hi =
            minimum.path_batch_ceiling(ceiling_batch, generators, |key| std::env::var(key).ok())?;
        while lo < hi {
            let mid = lo + (hi - lo + 1) / 2;
            let p = Self::with_storage_history(
                elements,
                world,
                shards,
                mid,
                mid,
                generators,
                generator_bytes,
                state_bytes,
                history_layers,
            )?;
            if p.transport_bytes() <= queue_budget {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Self::automatic_storage_fixed_batch_with_history_memory(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            lo,
            history_layers,
            memory,
        )
    }
    pub fn automatic_storage_fixed_batch_history(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        batch_target: u32,
        history_layers: u32,
    ) -> Result<Self> {
        Self::automatic_storage_fixed_batch_history_with_row_bytes(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            batch_target,
            history_layers,
            0,
        )
    }
    pub fn automatic_storage_fixed_batch_history_with_row_bytes(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        batch_target: u32,
        history_layers: u32,
        extra_row_bytes: u64,
    ) -> Result<Self> {
        Self::automatic_storage_fixed_batch_with_history_memory(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            free_bytes,
            upper_bound,
            state_bytes,
            batch_target,
            history_layers,
            HistoryMemory::one_history(extra_row_bytes),
        )
    }
    fn automatic_storage_fixed_batch_with_history_memory(
        elements: u32,
        world: u32,
        shards: u32,
        generators: u32,
        generator_bytes: u64,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
        batch_target: u32,
        history_layers: u32,
        memory: HistoryMemory,
    ) -> Result<Self> {
        if batch_target == 0 {
            return Err("GENERIC_BATCH_TARGET".into());
        }
        let reserve = crate::generic_memory::admission_reserve_bytes()?;
        let budget = free_bytes
            .checked_sub(reserve)
            .ok_or("GENERIC_DISTRIBUTED_HEADROOM")?;
        let ceiling = upper_bound
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(if history_layers == 3 {
                MAX_ROLLING_CAPACITY
            } else {
                MAX_ARENA_CAPACITY
            })) as u32;
        if ceiling == 0 {
            return Err("GENERIC_DISTRIBUTED_EMPTY_BOUND".into());
        }
        if memory.required_bytes(&Self::with_storage_history(
            elements,
            world,
            shards,
            1,
            1,
            generators,
            generator_bytes,
            state_bytes,
            history_layers,
        )?)? > budget
        {
            return Err("GENERIC_DISTRIBUTED_NO_CAPACITY".into());
        }
        let mut low = 1;
        let mut high = ceiling;
        while low < high {
            let mid = low + (high - low + 1) / 2;
            let p = Self::with_storage_history(
                elements,
                world,
                shards,
                mid,
                mid.min(batch_target)
                    .min(if crate::generic_gemm::requested()? {
                        (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
                    } else {
                        u32::MAX
                    }),
                generators,
                generator_bytes,
                state_bytes,
                history_layers,
            )?;
            if memory.required_bytes(&p)? <= budget {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Self::with_storage_history(
            elements,
            world,
            shards,
            low,
            low.min(batch_target)
                .min(if crate::generic_gemm::requested()? {
                    (1 << 20) / if state_bytes == 1 { 1 } else { elements.max(1) }
                } else {
                    u32::MAX
                }),
            generators,
            generator_bytes,
            state_bytes,
            history_layers,
        )
    }
    pub fn with_sorted_admission(
        mut self,
        lanes: u32,
        owner_bytes: u64,
        driver_bytes: u64,
    ) -> Result<Self> {
        if self.history_algorithm != "HASH"
            || lanes == 0
            || lanes > self.shards
            || owner_bytes == 0
            || driver_bytes
                < (128u64 << 20)
                    .max(u64::from(self.shards) * u64::from(self.history_layers) * 65536)
        {
            return Err("SORTED_PLAN_ADMISSION".into());
        }
        self = self.with_sort_candidates(false)?;
        let obsolete = u64::from(self.table_slots) * 8
            + if self.history_layers == 3 {
                u64::from(self.capacity) * 24
            } else {
                0
            };
        // Buffer::new(0) has a one-byte allocation for the unused table handle.
        self.device_bytes = self
            .device_bytes
            .checked_sub(obsolete)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_add(owner_bytes))
            .and_then(|v| v.checked_add(driver_bytes))
            .ok_or("SORTED_PLAN_BYTES")?;
        self.table_slots = 0;
        self.table_layout = "SORTED_EPOCH_RUNS_SHARED_CREDITS".into();
        self.history_algorithm = "SORTED_RUNS".into();
        self.owner_lanes = lanes;
        self.sorted_owner_bytes = owner_bytes;
        self.driver_graph_reserve_bytes = driver_bytes;
        Ok(self)
    }
    #[cfg(feature = "cuda")]
    pub fn with_sorted_for_graph(
        self,
        graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
        device: i32,
        lanes: u32,
    ) -> Result<Self> {
        self.priced_sorted_for_graph(graph, device, lanes)
            .map(|(plan, _)| plan)
    }

    #[cfg(feature = "cuda")]
    fn priced_sorted_for_graph(
        self,
        graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
        device: i32,
        lanes: u32,
    ) -> Result<(Self, u64)> {
        use crate::generic_sorted_native::{Input, OwnerShape};
        use mgbfs_core::graph_definition::GraphAction;
        if graph.start.len() != self.elements as usize {
            return Err("SORTED_GRAPH_SHAPE".into());
        }
        let (kind, rows, cols) = match &graph.action {
            GraphAction::Permutation { degree, .. } => (0, *degree, 1),
            GraphAction::Matrix { rows, cols, .. } => (1, *rows, *cols),
        };
        let input = Input {
            elements: self.elements,
            world: self.world,
            shards: self.shards,
            queue_capacity: self.queue_capacity,
            state_bytes: self.state_bytes,
            transport: if self.packed_candidates() {
                1
            } else if self.parent_transport {
                2
            } else {
                0
            },
            kind,
            rows,
            cols,
            generators: graph.generator_count() as u32,
            parent_stride: self.batch,
            hash_bits: 64,
            ..Default::default()
        };
        let shape = OwnerShape::query(&input, self.capacity, self.history_layers, lanes, device)?;
        let reserve =
            (128u64 << 20).max(u64::from(self.shards) * u64::from(self.history_layers) * 65536);
        let plan = self.with_sorted_admission(lanes, shape.allocated_bytes as u64, reserve)?;
        Ok((plan, shape.lane_bytes))
    }
    #[cfg(feature = "cuda")]
    pub fn automatic_sorted_for_graph(
        graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
        device: i32,
        world: u32,
        shards: u32,
        generator_bytes: u64,
        free: u64,
        upper: Option<u64>,
        bytes: u32,
        batch_target: u32,
        banks: u32,
        lanes: u32,
    ) -> Result<Self> {
        Self::sorted_for_inventory(
            graph,
            device,
            world,
            shards,
            generator_bytes,
            free,
            upper,
            bytes,
            Some(batch_target),
            banks,
            Some(lanes),
            None,
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn sorted_for_inventory(
        graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
        device: i32,
        world: u32,
        shards: u32,
        generator_bytes: u64,
        free: u64,
        upper: Option<u64>,
        bytes: u32,
        batch: Option<u32>,
        banks: u32,
        requested_lanes: Option<u32>,
        thread_slots: Option<u64>,
    ) -> Result<Self> {
        let budget = free
            .checked_sub(crate::generic_memory::admission_reserve_bytes()?)
            .ok_or("SORTED_ADMISSION_HEADROOM")?;
        let ceiling = upper
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(if banks == 3 {
                MAX_ROLLING_CAPACITY
            } else {
                MAX_ARENA_CAPACITY
            })) as u32;
        let generators = graph.generator_count() as u32;
        // Only one lane is mandatory. Protect an explicit lane count, or
        // choose history and parent width before spending memory on overlap.
        let lanes = requested_lanes.unwrap_or(1);
        let candidate = |capacity: u32, width: u32, count: u32| -> Result<(Self, u64)> {
            let base = Self::with_storage_history(
                graph.start.len() as u32,
                world,
                shards,
                capacity,
                width,
                generators,
                generator_bytes,
                bytes,
                banks,
            )?;
            // generic_sorted_native.cu checks the entire shard address
            // space, even when a compact packet shares capacity.
            if u64::from(world) * u64::from(shards) * u64::from(base.queue_capacity)
                >= i32::MAX as u64
            {
                return Err("GENERIC_QUEUE_INDEX_RANGE".into());
            }
            base.priced_sorted_for_graph(graph, device, count)
        };
        // One nominal generation wave is an ordering hint, never a limit.
        // Actual occupancy and skew need a running kernel to be observed.
        let pivot = thread_slots
            .filter(|&n| n > 0 && generators > 0)
            .and_then(|n| u32::try_from(n.div_ceil(u64::from(generators))).ok());
        let fits = |capacity: u32, width: u32| -> Result<bool> {
            // OwnerShape asks for the carry graph before validating its
            // shared pool. For a power-of-two page the carry span is twice
            // max(page, next_power_of_two(capacity)). Reject a provably
            // oversized span before CUDA would return InvalidValue from
            // generic_sorted_disjoint_carry_shape, obscuring smaller fits.
            if 2 * u64::from(capacity).next_power_of_two() > i32::MAX as u64 {
                return Ok(false);
            }
            match candidate(capacity, width, lanes) {
                Ok((plan, _)) => Ok(plan.device_bytes <= budget),
                Err(error)
                    if matches!(
                        error.as_str(),
                        "GENERIC_QUEUE_INDEX_RANGE"
                            | "SORTED_POOL_INDEX_RANGE"
                            | "GEMM_BATCH_EXCEEDS_ADMISSION"
                            | "GENERIC_DISTRIBUTED_BYTES_OVERFLOW"
                            | "GEMM_WORKSPACE_OVERFLOW"
                            | "SORTED_PLAN_BYTES"
                    ) =>
                {
                    Ok(false)
                }
                // A CUDA query or ABI failure is not evidence that a smaller
                // request would work. Preserve the original error.
                Err(error) => Err(error),
            }
        };
        let (capacity, width) = sorted_admission::choose(
            ceiling,
            upper == Some(u64::from(ceiling)),
            batch,
            pivot,
            fits,
        )?;
        // Re-price the selected, integer shape. Never interpolate across
        // queue rounding, power-of-two run pools or an opaque CUB workspace.
        let (mut plan, lane_bytes) = candidate(capacity, width, lanes)?;
        let spare = budget
            .checked_sub(plan.device_bytes)
            .ok_or("SORTED_ADMISSION_NO_CAPACITY")?;
        if requested_lanes.is_none() {
            let count = sorted_admission::seed_lanes(
                shards,
                u64::from(world) * u64::from(plan.queue_capacity),
                thread_slots,
                lane_bytes,
                spare,
            )?;
            if count != lanes {
                plan = candidate(capacity, width, count)?.0;
                if plan.device_bytes > budget {
                    return Err("SORTED_ADMISSION_NO_CAPACITY".into());
                }
            }
        }
        Ok(plan)
    }
    pub(crate) fn with_generator_count(&self, generators: u32) -> Result<Self> {
        let mut expected = Self::with_storage_history_layout(
            self.elements,
            self.world,
            self.shards,
            self.capacity,
            self.batch,
            generators,
            self.generator_bytes,
            self.state_bytes,
            self.history_layers,
            self.compact_transport,
            self.dense_local_direct_rank,
        )?
        .with_parent_transport(self.parent_transport)?
        .with_sort_candidates(self.sort_candidates)?
        .with_compact_lookahead(self.compact_route_lookahead)?
        .with_compact_packet_slots(self.compact_packet_slots)?
        .with_compact_receive_slots(self.compact_receive_slots)?;
        if self.history_algorithm == "SORTED_RUNS" {
            expected = expected.with_sorted_admission(
                self.owner_lanes,
                self.sorted_owner_bytes,
                self.driver_graph_reserve_bytes,
            )?;
        }
        expected.resident_state = self.resident_state.clone();
        Ok(expected)
    }

    pub fn source_elements(&self) -> u32 {
        self.resident_state
            .as_ref()
            .map_or(self.elements, |spec| spec.source_elements)
    }

    pub fn validate(&self, generators: u32) -> Result<()> {
        if let Some(spec) = &self.resident_state {
            if spec.codec != "affine-packed-v1"
                || spec.source_elements == 0
                || !(1..=24).contains(&spec.key_bytes)
                || self.state_bytes != 1
                || self.elements != spec.key_bytes
                || spec.program_digest.len() != 64
                || !spec
                    .program_digest
                    .bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                || self.history_algorithm != "HASH"
                || self.parent_transport
                || self.sort_candidates
            {
                return Err("AFFINE_PACKED_RESIDENT_PLAN".into());
            }
        }
        if *self != self.with_generator_count(generators)? {
            return Err("GENERIC_DISTRIBUTED_PLAN_MUTATED".into());
        }
        Ok(())
    }
}

/// Independent per-rank admission with matched transport geometry and exact
/// weighted hash intervals. No runtime state crosses the host planner.
pub fn heterogeneous_plans(
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
) -> Result<(Vec<GenericDistributedMemoryPlan>, Vec<u64>)> {
    if free.is_empty() || free.len() > 128 {
        return Err("GENERIC_HETEROGENEOUS_WORLD".into());
    }
    let world = free.len() as u32;
    let mut admitted = Vec::new();
    for &bytes in free {
        admitted.push(GenericDistributedMemoryPlan::automatic_storage(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            bytes,
            upper,
            state_bytes,
        )?);
    }
    let batch = admitted.iter().map(|p| p.batch).min().unwrap();
    let mut plans = Vec::new();
    for &bytes in free {
        plans.push(GenericDistributedMemoryPlan::automatic_storage_fixed_batch(
            elements,
            world,
            shards,
            generators,
            generator_bytes,
            bytes,
            upper,
            state_bytes,
            batch,
        )?);
    }
    let total: u64 = plans.iter().map(|p| u64::from(p.capacity)).sum();
    let mut cuts = vec![0];
    let mut cumulative = 0u64;
    for p in &plans {
        cumulative += u64::from(p.capacity);
        cuts.push(
            ((u128::from(cumulative) * (1u128 << 32) + u128::from(total) - 1) / u128::from(total))
                as u64,
        );
    }
    Ok((plans, cuts))
}

pub fn heterogeneous_plans_history(
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
    history_layers: u32,
) -> Result<(Vec<GenericDistributedMemoryPlan>, Vec<u64>)> {
    heterogeneous_plans_history_with_row_bytes(
        elements,
        shards,
        generators,
        generator_bytes,
        free,
        upper,
        state_bytes,
        history_layers,
        0,
    )
}
pub fn heterogeneous_plans_history_with_row_bytes(
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
    history_layers: u32,
    extra_row_bytes: u64,
) -> Result<(Vec<GenericDistributedMemoryPlan>, Vec<u64>)> {
    heterogeneous_plans_with_history_memory(
        elements,
        shards,
        generators,
        generator_bytes,
        free,
        upper,
        state_bytes,
        history_layers,
        HistoryMemory::one_history(extra_row_bytes),
        None,
    )
}
pub(crate) fn heterogeneous_plans_with_history_memory(
    elements: u32,
    shards: u32,
    generators: u32,
    generator_bytes: u64,
    free: &[u64],
    upper: Option<u64>,
    state_bytes: u32,
    history_layers: u32,
    memory: HistoryMemory,
    dense_batch: Option<u32>,
) -> Result<(Vec<GenericDistributedMemoryPlan>, Vec<u64>)> {
    if free.is_empty() || free.len() > 128 {
        return Err("GENERIC_HETEROGENEOUS_WORLD".into());
    }
    let world = free.len() as u32;
    let mut admitted = Vec::new();
    for &bytes in free {
        admitted.push(
            GenericDistributedMemoryPlan::automatic_storage_with_history_memory(
                elements,
                world,
                shards,
                generators,
                generator_bytes,
                bytes,
                upper,
                state_bytes,
                history_layers,
                memory,
            )?,
        );
    }
    // A fixed dense frontier uses its own resident planes. The provisional
    // HASH arena is an output of admission, not a user capacity request.
    // For a larger tile, pay for all queues first and re-solve that arena
    // for every rank. Compute owner cuts from these final capacities.
    let automatic = admitted.iter().map(|p| p.batch).min().unwrap();
    let batch = dense_batch.map_or(automatic, |wanted| automatic.max(wanted));
    let mut plans = Vec::new();
    for &bytes in free {
        plans.push(
            GenericDistributedMemoryPlan::automatic_storage_fixed_batch_with_history_memory(
                elements,
                world,
                shards,
                generators,
                generator_bytes,
                bytes,
                upper,
                state_bytes,
                batch,
                history_layers,
                memory,
            )?,
        );
    }
    if batch > automatic && plans.iter().any(|p| p.batch != batch) {
        return Err("REQUESTED_BATCH_EXCEEDS_ADMISSION".into());
    }
    let cuts = owner_cuts_for_plans(&plans);
    Ok((plans, cuts))
}

fn owner_cuts_for_plans(plans: &[GenericDistributedMemoryPlan]) -> Vec<u64> {
    let total: u64 = plans.iter().map(|p| u64::from(p.capacity)).sum();
    let mut cuts = vec![0];
    let mut cumulative = 0u64;
    for p in plans {
        cumulative += u64::from(p.capacity);
        cuts.push(
            ((u128::from(cumulative) * (1u128 << 32) + u128::from(total) - 1) / u128::from(total))
                as u64,
        );
    }
    cuts
}

#[cfg(any(feature = "cuda", test))]
mod sorted_admission;

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
pub(crate) mod path_queue;

#[cfg(test)]
mod packet_plan_tests {
    use super::{GenericDistributedMemoryPlan as Plan, HistoryMemory};

    #[test]
    fn compact_payload_does_not_require_dense_queue_indices() {
        let legacy = Plan::with_storage_layout(12, 128, 4096, 1, 1, 4096, 0, 1, false, false);
        assert_eq!(legacy.unwrap_err(), "GENERIC_QUEUE_INDEX_RANGE");
        let compact =
            Plan::with_storage_layout(12, 128, 4096, 1, 1, 4096, 0, 1, true, false).unwrap();
        assert_eq!(compact.queue_capacity, 4096);
        assert_eq!(
            compact.transport_bytes(),
            6 * 4096 * 32 + 16 * 4096 + 4 * 128 * 4096 + 8 + 4 * 128 + 3
        );
        compact.validate(4096).unwrap();
    }

    #[test]
    fn singleton_direct_route_charges_only_the_local_rank_producer() {
        let local = Plan::with_storage_layout(64, 1, 4, 4096, 1024, 16, 0, 8, false, true).unwrap();
        assert_eq!(local.queue_capacity, 1024 * 16);
        assert_eq!(local.transport_bytes(), 32 * 1024 * 16 + 4 * 4 + 8 + 7);
        assert!(!local.compact_transport);
        let wire = serde_json::to_value(&local).unwrap();
        assert_eq!(wire["dense_local_direct_rank"], true);
        serde_json::from_value::<Plan>(wire)
            .unwrap()
            .validate(16)
            .unwrap();
        assert!(Plan::with_storage_layout(64, 2, 4, 4096, 1024, 16, 0, 8, false, true).is_err());
    }

    #[test]
    fn lookahead_reserves_an_alternate_producer_at_the_same_batch() {
        let single =
            Plan::with_storage_layout(12, 8, 16, 65536, 8192, 11, 0, 1, true, false).unwrap();
        let double = single.clone().with_compact_lookahead(true).unwrap();
        let slot_bytes =
            4 * u64::from(single.queue_capacity) * (32 + single.queue_payload_bytes() as u64)
                + 4 * 8 * 16
                + 8;
        assert_eq!(double.queue_capacity, single.queue_capacity);
        assert_eq!(double.device_bytes - single.device_bytes, slot_bytes);
        let serialized = serde_json::to_string(&double).unwrap();
        serde_json::from_str::<Plan>(&serialized)
            .unwrap()
            .validate(11)
            .unwrap();
    }

    #[test]
    fn packet_ring_reserves_two_additional_tx_windows() {
        let single =
            Plan::with_storage_layout(40, 8, 16, 65_536, 8_192, 11, 0, 8, true, false).unwrap();
        let ring = single.clone().with_compact_packet_slots(3).unwrap();
        let window_bytes = u64::from(single.queue_capacity)
            * (32 + single.queue_payload_bytes() as u64)
            + 8 * u64::from(single.shards.min(single.queue_capacity));
        assert_eq!(ring.device_bytes - single.device_bytes, 2 * window_bytes);
        assert_eq!(
            ring.transport_bytes() - single.transport_bytes(),
            2 * window_bytes
        );
        assert_eq!(ring.batch, single.batch);
        assert_eq!(ring.queue_capacity, single.queue_capacity);

        let old_wire = serde_json::to_value(&single).unwrap();
        assert!(!old_wire
            .as_object()
            .unwrap()
            .contains_key("compact_packet_slots"));
        assert_eq!(serde_json::from_value::<Plan>(old_wire).unwrap(), single);
        let new_wire = serde_json::to_value(&ring).unwrap();
        let decoded = serde_json::from_value::<Plan>(new_wire).unwrap();
        assert_eq!(decoded, ring);
        decoded.validate(11).unwrap();

        let mut undercharged = decoded;
        undercharged.device_bytes = single.device_bytes;
        assert!(undercharged.validate(11).is_err());
        assert!(single.clone().with_compact_packet_slots(2).is_err());
        let dense =
            Plan::with_storage_layout(40, 8, 16, 65_536, 8_192, 11, 0, 8, false, false).unwrap();
        assert!(dense.with_compact_packet_slots(3).is_err());
    }

    #[test]
    fn packet_row_capacity_uses_recipient_count() {
        let one_shard =
            Plan::with_storage_layout(12, 8, 1, 65536, 65536, 11, 0, 1, true, false).unwrap();
        let many_shards =
            Plan::with_storage_layout(12, 8, 64, 65536, 65536, 11, 0, 1, true, false).unwrap();
        assert_eq!(one_shard.queue_capacity, 90112);
        assert_eq!(many_shards.queue_capacity, one_shard.queue_capacity);
        assert!(many_shards.transport_bytes() - one_shard.transport_bytes() < 4096);
    }

    #[test]
    fn bidirectional_paths_reserve_one_queue_workspace_and_two_histories() {
        let memory = HistoryMemory {
            extra_row_bytes: 8,
            shared_path_queues: true,
        };
        for world in [1, 2, 8] {
            let plan =
                Plan::with_storage_layout(16, world, 8, 4096, 1024, 3, 4096, 8, false, false)
                    .unwrap();
            let [records, counts, states] = plan.dense_queue_bank_extents();
            let banks = if world == 1 { 2 } else { 3 };
            let queues = ((records + counts + states) * banks) as u64;
            assert_eq!(queues, plan.transport_bytes());
            let required = 2 * (plan.device_bytes + 8 * u64::from(plan.capacity)) - queues;
            assert_eq!(memory.required_bytes(&plan).unwrap(), required);

            let reserve = crate::generic_memory::admission_reserve_bytes().unwrap();
            let admitted = Plan::automatic_storage_fixed_batch_with_history_memory(
                plan.elements,
                world,
                plan.shards,
                3,
                plan.generator_bytes,
                reserve + required,
                Some(u64::from(plan.capacity) + 1),
                plan.state_bytes,
                plan.batch,
                1,
                memory,
            )
            .unwrap();
            assert_eq!(admitted, plan);
            let duplicate = Plan::automatic_storage_fixed_batch_history_with_row_bytes(
                plan.elements,
                world,
                plan.shards,
                3,
                plan.generator_bytes,
                reserve + required / 2,
                Some(u64::from(plan.capacity)),
                plan.state_bytes,
                plan.batch,
                1,
                8,
            )
            .unwrap();
            assert!(duplicate.capacity < plan.capacity);
        }
    }

    #[test]
    fn segmented_path_cap_bounds_automatic_batch_before_history_admission() {
        let path_env = |key: &str| match key {
            "MGBFS_GENERIC_PATH_MAXMEMORY"
            | "MGBFS_EXPERIMENTAL_SEGMENTED24"
            | "MGBFS_SEGMENT_NEAREST_V1" => Some("1".to_owned()),
            "MGBFS_SEGMENT_STRATEGY" => Some("batch".to_owned()),
            "MGBFS_SEGMENT_QUEUE_CAP" => Some("512".to_owned()),
            _ => None,
        };
        let plan = |batch| {
            Plan::with_storage_layout(512, 2, 1, 16384, batch, 2, 4096, 8, true, false)
                .unwrap()
                .with_compact_packet_slots(3)
                .unwrap()
                .with_compact_receive_slots(3)
                .unwrap()
        };
        let old = plan(8192);
        let batch = old.path_batch_ceiling(8192, 2, path_env).unwrap();
        let new = plan(batch);
        assert_eq!((batch, new.queue_capacity), (512, 512));
        new.validate(2).unwrap();
        // TX3, RX3 and two conservative decode windows are shared. Each
        // direction allocates its own bounded two-packet producer.
        for shared_path_queues in [false, true] {
            let memory = HistoryMemory {
                extra_row_bytes: 16,
                shared_path_queues,
            };
            let copies: u64 = if shared_path_queues { 12 } else { 10 };
            assert_eq!(
                memory.required_bytes(&old).unwrap() - memory.required_bytes(&new).unwrap(),
                copies * (8192 - 512) * (32 + 512 * 8)
            );
        }
        // A smaller live bound stays smaller. The queue is per recipient,
        // not per shard. Floor parent count before rounding packet rows up.
        assert_eq!(old.path_batch_ceiling(64, 2, path_env).unwrap(), 64);
        let window_env = |key: &str| match key {
            "MGBFS_GENERIC_PATH_WINDOW" | "MGBFS_SEGMENT_WINDOW_V1" => Some("1".to_owned()),
            "MGBFS_SEGMENT_NEAREST_V1" => None,
            _ => path_env(key),
        };
        let window = Plan::with_storage_layout(40, 3, 8, 8192, 1, 5, 0, 1, true, false)
            .unwrap()
            .with_compact_packet_slots(3)
            .unwrap()
            .with_compact_receive_slots(3)
            .unwrap();
        assert_eq!(window.path_batch_ceiling(8192, 5, window_env).unwrap(), 307);
        for ignored in [
            "MGBFS_GENERIC_PATH_MAXMEMORY",
            "MGBFS_SEGMENT_NEAREST_V1",
            "MGBFS_SEGMENT_STRATEGY",
        ] {
            let get = |key: &str| if key == ignored { None } else { path_env(key) };
            assert_eq!(old.path_batch_ceiling(8192, 2, get).unwrap(), 8192);
        }
        let explicit = |key: &str| match key {
            "MGBFS_SEGMENT_TEST_QUEUE_CAP" => Some("64".to_owned()),
            _ => path_env(key),
        };
        assert_eq!(old.path_batch_ceiling(8192, 2, explicit).unwrap(), 8192);
        assert_eq!(old.path_batch_ceiling(8192, 513, path_env).unwrap(), 8192);
    }

    #[test]
    fn bidirectional_compact_paths_reserve_producers_for_both_sides() {
        let plan = Plan::with_storage_layout(64, 2, 16, 16384, 8192, 16, 4096, 8, true, false)
            .unwrap()
            .with_compact_packet_slots(3)
            .unwrap()
            .with_compact_receive_slots(3)
            .unwrap();
        assert_eq!(plan.queue_capacity, 65536);
        let memory = HistoryMemory {
            extra_row_bytes: 8,
            shared_path_queues: true,
        };
        for lookahead in [false, true] {
            let plan = plan.clone().with_compact_lookahead(lookahead).unwrap();
            // Each side routes 8192 inputs times 16 generators into its own producer.
            let producer = 8192 * 16 * (32 + 64 * 8) + 2 * 16 * 4 + 8;
            let per_side = producer * (1 + u64::from(lookahead)) + 2 * 4;
            let exchange = plan.transport_bytes() - per_side;
            assert_eq!(plan.shared_path_queue_bytes().unwrap(), exchange);
            assert_eq!(
                memory.required_bytes(&plan).unwrap(),
                2 * (plan.device_bytes + 8 * u64::from(plan.capacity)) - exchange
            );
        }
    }

    #[test]
    fn segmented_path_workspace_reserves_the_allocated_target_tile_and_replies() {
        use super::segmented_path_workspace::{nearest_bytes, TargetLookupLayout};

        let s13 = TargetLookupLayout::new(13).unwrap();
        assert_eq!(s13.rows, 2048);
        assert_eq!(
            [s13.coordinates, s13.hashes, s13.hits],
            [212992, 16384, 32768]
        );
        assert_eq!(s13.device_bytes().unwrap(), 262148);
        assert_eq!(nearest_bytes(13, 2, false).unwrap(), 262244);
        assert_eq!(nearest_bytes(13, 2, true).unwrap(), 262272);

        let wide = TargetLookupLayout::new(32768).unwrap();
        assert_eq!(wide.rows, 1);
        assert_eq!(wide.device_bytes().unwrap(), 262172);
    }

    #[test]
    fn affine_resident_geometry_keeps_source_width_and_checks_exact_key_identity() {
        let mut plan =
            Plan::with_storage_layout(9, 2, 1, 128, 32, 1, 65536, 1, true, false).unwrap();
        plan.resident_state = Some(super::ResidentStateSpec {
            codec: "affine-packed-v1".into(),
            source_elements: 67,
            key_bytes: 9,
            program_digest: "a".repeat(64),
        });
        plan.validate(1).unwrap();
        assert_eq!(
            (plan.elements, plan.state_bytes, plan.source_elements()),
            (9, 1, 67)
        );
        assert_eq!(plan.with_generator_count(1).unwrap(), plan);
        let mut malformed = plan.clone();
        malformed.resident_state.as_mut().unwrap().key_bytes = 8;
        assert_eq!(
            malformed.validate(1).unwrap_err(),
            "AFFINE_PACKED_RESIDENT_PLAN"
        );
        malformed = plan;
        malformed
            .resident_state
            .as_mut()
            .unwrap()
            .program_digest
            .clear();
        assert_eq!(
            malformed.validate(1).unwrap_err(),
            "AFFINE_PACKED_RESIDENT_PLAN"
        );
    }
}
