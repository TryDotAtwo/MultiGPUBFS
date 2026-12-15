//! Rank construction, memory accounting and collective admission before the first layer.

use super::*;

fn admit_device_group(
    rank: u32,
    pool_bytes: Option<u64>,
    comm: *mut c_void,
    stream: *mut c_void,
    required: u64,
    reserve: u64,
    cancelled: Option<&std::sync::atomic::AtomicBool>,
) -> Result<()> {
    let send = Buffer::new(4, stream)?;
    let recv = Buffer::new(4, stream)?;
    let vote = |value: u32| -> Result<u32> {
        send.put_u32(value)?;
        check(unsafe {
            mgbfs_nccl_all_reduce_max_u32(comm, send.ptr.cast(), recv.ptr.cast(), stream)
        })?;
        wait_nccl_stream(comm, stream, cancelled)?;
        recv.one()
    };
    vote(0)?; // Initialize the actual collective before querying free VRAM.
    let (mut free, mut total) = (0usize, 0usize);
    if std::env::var("MGBFS_MEMORY_QUERY").ok().as_deref() == Some("1") {
        let status = check(unsafe { cudaMemGetInfo(&mut free, &mut total) });
        if vote(u32::from(status.is_err()))? != 0 {
            return Err("MEMORY_QUERY_GROUP_FAILED".into());
        }
        println!(
            "MGBFS_MEMORY_QUERY {}",
            serde_json::json!({
                "schema": 1, "rank": rank, "required_bytes": required, "reserve_bytes": reserve,
                "free_after_nccl_warmup_bytes": (free as u64 + crate::session_cache::reusable_bytes()+crate::generic_pool::available()?).min(total as u64), "total_bytes": total,
                "session_reusable_bytes": crate::session_cache::reusable_bytes(),
                "scope": "explicit_device_allocations_including_fixed_library_pool",
                "library_pool_bytes": pool_bytes,
            })
        );
        std::io::Write::flush(&mut std::io::stdout()).map_err(|e| e.to_string())?;
        // Every rank must publish its record before any constructor unwinds
        // and aborts NCCL or notifies the search-cancellation sideband. Without
        // this rendezvous a fast query rank can cancel a peer still returning
        // from the preceding collective, losing that peer's memory record.
        vote(0)?;
        if crate::session_cache::enabled() {
            let ready = unsafe { mgbfs_nccl_session_park(comm) } == 0;
            crate::session_cache::permit_comm(vote(u32::from(!ready))? == 0);
        }
        // Query subprocesses intentionally stop before large allocations and
        // before BFS. No capacity failure or completed layer is claimed.
        return Err("MEMORY_QUERY_DONE".into());
    }
    let local = check(unsafe { cudaMemGetInfo(&mut free, &mut total) }).and_then(|_| {
        crate::distributed_memory::device_admission(
            required,
            reserve,
            (free as u64
                + crate::session_cache::reusable_bytes()
                + crate::generic_pool::available()?)
            .min(total as u64),
        )
    });
    if vote(u32::from(local.is_err()))? != 0 {
        return Err(format!(
            "VRAM_PREFLIGHT_GROUP: {}",
            local
                .err()
                .unwrap_or_else(|| "peer rejected admission".into())
        ));
    }
    Ok(())
}
fn setup_failure_vote(
    comm: *mut c_void,
    stream: *mut c_void,
    send: &Buffer,
    recv: &Buffer,
    failed: bool,
    cancelled: Option<&std::sync::atomic::AtomicBool>,
) -> Result<bool> {
    let _native_scope = NativeCallMarker::enter(line!());
    send.put_u32(u32::from(failed))?;
    check(observed_native!(unsafe {
        mgbfs_nccl_all_reduce_max_u32(comm, send.ptr.cast(), recv.ptr.cast(), stream)
    }))?;
    wait_nccl_stream(comm, stream, cancelled)?;
    Ok(recv.one::<u32>()? != 0)
}

impl DistributedNativeBfs {
    /// Explicit library owner policy. Pool reservation is fixed before depth 0;
    /// no fallback to the existing bounded owner is permitted.
    #[cfg(feature = "library-owner")]
    pub fn new_library_reference(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        pool_bytes: u64,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_library_reference_with_generation(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            pool_bytes,
            false,
        )
    }
    /// Same fixed library owner with an explicit experimental HASH_FIRST
    /// Tensor Core generator. No scalar substitution is performed.
    #[cfg(feature = "library-owner")]
    pub fn new_library_reference_with_generation(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        pool_bytes: u64,
        tensor_generation: bool,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_library_reference_with_owner(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            pool_bytes,
            tensor_generation,
            ReferenceOwner::CudfRelational,
        )
    }

    /// Explicit reference library selection; no substitution on pool/capacity
    /// failure. All variants share the native route/materialization/archive path.
    #[cfg(feature = "library-owner")]
    pub fn new_library_reference_with_owner(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        pool_bytes: u64,
        tensor_generation: bool,
        library_owner: ReferenceOwner,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_library_reference_with_owner_and_cancel(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            pool_bytes,
            tensor_generation,
            library_owner,
            None,
            None,
        )
    }
    #[cfg(feature = "library-owner")]
    pub fn new_library_reference_with_owner_and_cancel(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        pool_bytes: u64,
        tensor_generation: bool,
        library_owner: ReferenceOwner,
        startup_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        startup_failure: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        if matches!(library_owner, ReferenceOwner::Native(_)) {
            return Err("REFERENCE_LIBRARY_OWNER".into());
        }
        // CUCO_RANK HASH_FIRST uses the same preallocated device request and
        // extent protocol for both transports. HOST retains exact NCCL sizing;
        // transport-specific admission must not reject the integrated owner.
        if tensor_generation && materialization_capacity.is_none() {
            return Err("REFERENCE_HASH_FIRST_GENERATION".into());
        }
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            OwnerBackend::CubSortMerge,
            256,
            tensor_generation,
            Some((pool_bytes, library_owner)),
            None,
            startup_cancel,
            startup_failure,
            None,
        )
    }
    /// The 29 shared Buffer allocations, excluding library/profile/transport
    /// allocations. This is not the complete rank memory budget.
    pub fn shared_memory(&self) -> &mgbfs_core::memory::AllocationLedger {
        let _native_scope = NativeCallMarker::enter(line!());
        &self.shared_memory
    }
    /// All explicit runtime/library device allocations. Excludes CUDA/NCCL
    /// internal residency, pinned archive and disk; not full hardware preflight.
    pub fn owned_memory(&self) -> &mgbfs_core::memory::AllocationLedger {
        let _native_scope = NativeCallMarker::enter(line!());
        &self.owned_memory
    }
    /// Additional profile storage, not total rank VRAM. Includes CUB query
    /// results captured before allocation; reserved bytes use 256B alignment.
    pub fn hash_first_memory(&self) -> Option<&mgbfs_core::memory::AllocationLedger> {
        let _native_scope = NativeCallMarker::enter(line!());
        self.hash_first.as_ref().map(|h| &h.ledger)
    }
    pub fn new(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            None,
            OwnerBackend::CubSortMerge,
            256,
            false,
            None,
            None,
            None,
            None,
            None,
        )
    }
    /// Explicit scalar CUDA HASH_FIRST reference; never silently uses DENSE.
    pub fn new_hash_first_reference(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: u32,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            Some(materialization_capacity),
            OwnerBackend::CubSortMerge,
            256,
            false,
            None,
            None,
            None,
            None,
            None,
        )
    }
    /// Explicit fixed owner policy; HASH_FIRST is selected by a nonzero
    /// materialization capacity. No backend/profile change after allocation.
    pub fn new_reference_with_owner(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        owner: OwnerBackend,
        tile_limit: u32,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_reference_with_owner_and_cancel(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            owner,
            tile_limit,
            false,
            None,
            None,
        )
    }
    pub fn new_reference_with_owner_and_cancel(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        owner: OwnerBackend,
        tile_limit: u32,
        tensor_generation: bool,
        startup_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        startup_failure: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        if tensor_generation && materialization_capacity.is_none() {
            return Err("REFERENCE_HASH_FIRST_GENERATION".into());
        }
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            materialization_capacity,
            owner,
            tile_limit,
            tensor_generation,
            None,
            None,
            startup_cancel,
            startup_failure,
            None,
        )
    }
    /// Explicit experimental Tensor Core generation; hash projection still
    /// uses register reductions. No profile change or extra state allocation.
    pub fn new_hash_first_tc_with_owner(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        materialization_capacity: u32,
        owner: OwnerBackend,
        tile_limit: u32,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            Some(materialization_capacity),
            owner,
            tile_limit,
            true,
            None,
            None,
            None,
            None,
            None,
        )
    }
    /// Explicit DENSE position-action graph with a repeated-symbol start.
    /// Ordinary MatrixGroup constructors retain their invertibility checks.
    pub fn new_lrx_multiset_reference(
        word_graph: &mgbfs_core::lrx_multiset::LrxMultiset,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        owner: ReferenceOwner,
        pool_bytes: Option<u64>,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        Self::new_lrx_multiset_reference_and_cancel(
            word_graph, seed, id, cfg, owner, pool_bytes, None, None,
        )
    }
    pub fn new_lrx_multiset_reference_and_cancel(
        word_graph: &mgbfs_core::lrx_multiset::LrxMultiset,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        owner: ReferenceOwner,
        pool_bytes: Option<u64>,
        startup_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        startup_failure: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
    ) -> Result<Self> {
        if cfg.generation_variant != 5 {
            return Err("LRX_MULTISET_REQUIRES_COMPACT_DENSE".into());
        }
        let (native, library) = match (owner, pool_bytes) {
            (
                ReferenceOwner::Native(
                    native @ (OwnerBackend::CubSortMerge | OwnerBackend::ShardAb),
                ),
                None,
            ) => (native, None),
            (ReferenceOwner::CucoIndexed, Some(bytes)) => {
                (OwnerBackend::CubSortMerge, Some((bytes, owner)))
            }
            (ReferenceOwner::CucoRank, Some(bytes)) => {
                (OwnerBackend::CubSortMerge, Some((bytes, owner)))
            }
            _ => return Err("LRX_MULTISET_OWNER_CONFIG".into()),
        };
        let graph = word_graph.position_action()?;
        Self::new_profile(
            &graph,
            seed,
            id,
            cfg,
            None,
            native,
            256,
            false,
            library,
            Some(word_graph.start()),
            startup_cancel,
            startup_failure,
            None,
        )
    }
    pub(crate) fn new_weighted_with_owner_and_cancel(
        graph: &MatrixGroup,
        schedule: &mgbfs_core::macro_generators::MacroGeneratorSet,
        seed: [u8; 16],
        id: [u8; 128],
        cfg: DistributedConfig,
        owner: ReferenceOwner,
        pool_bytes: Option<u64>,
        tile_limit: u32,
        startup_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        startup_failure: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
    ) -> Result<Self> {
        let (native, library) = match (owner, pool_bytes) {
            (ReferenceOwner::Native(native), None) => (native, None),
            (ReferenceOwner::CucoRank, Some(bytes)) => {
                (OwnerBackend::CubSortMerge, Some((bytes, owner)))
            }
            _ => return Err("WEIGHTED_OWNER_CONFIG".into()),
        };
        Self::new_profile(
            graph,
            seed,
            id,
            cfg,
            None,
            native,
            tile_limit,
            false,
            library,
            None,
            startup_cancel,
            startup_failure,
            Some(schedule),
        )
    }
    fn new_profile(
        graph: &MatrixGroup,
        seed: [u8; 16],
        id: [u8; 128],
        mut cfg: DistributedConfig,
        materialization_capacity: Option<u32>,
        owner_backend: OwnerBackend,
        tile_limit: u32,
        hash_first_tensor_generation: bool,
        library_options: Option<(u64, ReferenceOwner)>,
        compact_start: Option<&[u8]>,
        startup_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        startup_failure: Option<std::sync::Arc<std::sync::atomic::AtomicU8>>,
        macro_operators: Option<&mgbfs_core::macro_generators::MacroGeneratorSet>,
    ) -> Result<Self> {
        let _native_scope = NativeCallMarker::enter(line!());
        let shard_key_first_enabled =
            std::env::var("MGBFS_SHARD_AB_KEY_FIRST").ok().as_deref() == Some("1");
        if shard_key_first_enabled
            && (owner_backend != OwnerBackend::ShardAb
                || cfg.generation_variant != 5
                || cfg.world > 8)
        {
            return Err("SHARD_KEY_FIRST_REQUIRES_COMPACT_NATIVE".into());
        }
        let compact_direct_enabled =
            std::env::var("MGBFS_COMPACT_DIRECT_HASH").ok().as_deref() == Some("1");
        if compact_direct_enabled && !shard_key_first_enabled {
            return Err("COMPACT_DIRECT_REQUIRES_KEY_FIRST".into());
        }
        let ab_shape = if owner_backend == OwnerBackend::ShardAb {
            if library_options.is_some()
                || materialization_capacity.is_some()
                || macro_operators.is_some()
            {
                return Err("SHARD_AB_REQUIRES_DENSE_NATIVE".into());
            }
            Some(ShardAbShape::new(cfg.layer_capacity)?)
        } else {
            None
        };

        if macro_operators.is_some() && materialization_capacity.is_some() {
            return Err("WEIGHTED_HASH_FIRST_NOT_READY".into());
        }
        let mut library_pool_bytes = library_options.map(|(bytes, _)| bytes);
        if ab_shape.is_none() && !(2..=4).contains(&cfg.route_banks) {
            return Err("ROUTE_BANK_CONFIG".into());
        }
        if cfg.epoch_window < 2 {
            return Err("EPOCH_WINDOW_CONFIG".into());
        }
        if cfg.state_descriptor_capacity == 0 {
            return Err("STATE_DESCRIPTOR_CAPACITY".into());
        }
        let epoch_window = if ab_shape.is_some() {
            crate::reference_launch::inflight_batches(
                std::env::var("MGBFS_INFLIGHT_BATCHES").ok().as_deref(),
            )?
        } else {
            cfg.epoch_window
        };
        if ab_shape.is_some() {
            cfg.route_banks = 1;
        }
        if cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa
            && (cfg.world == 0
                || matches!(library_options, Some((_, owner)) if owner != ReferenceOwner::CucoRank))
        {
            return Err("LSA_REQUIRES_DEVICE_COUNT_RANK_OWNER".into());
        }
        if let Some(bytes) = library_pool_bytes {
            if !cfg!(feature = "library-owner")
                || bytes == 0
                || bytes % 256 != 0
                || cfg.untouched_vram_reserve < 1 << 30
            {
                return Err("LIBRARY_POOL_CONFIG".into());
            }
        }
        graph.validate()?;
        if let Some(capacity) = materialization_capacity {
            if capacity == 0
                || capacity > i32::MAX as u32
                || cfg.generation_variant != 1
                || graph.generators.len() > 65536
                || graph.modulus > 256
            {
                return Err("HASH_FIRST_REFERENCE_CONFIG".into());
            }
        }
        if owner_backend == OwnerBackend::BmmaBucket && !(1..=256).contains(&tile_limit) {
            return Err("BMMA_TILE_LIMIT".into());
        }
        let (local_buckets, local_shards) = crate::topology::reference_owner_geometry(
            cfg.world,
            cfg.rank,
            &cfg.logical_owner_to_rank,
            cfg.buckets,
            cfg.shards,
        )?;
        if cfg.batch == 0
            || cfg.layer_capacity == 0
            || cfg.state_ring_capacity == 0
            || !cfg.buckets.is_power_of_two()
            || !cfg.shards.is_power_of_two()
            || cfg.shards < cfg.world
            || cfg.shards > cfg.buckets
            || cfg.job_buckets == 0
            || cfg.job_buckets > cfg.buckets / cfg.shards
            || cfg.bucket_capacity == 0
        {
            return Err("DISTRIBUTED_CONFIG".into());
        }
        // Public config retains global prefix geometry. Persistent storage and
        // owner jobs use the local contiguous hash-prefix partition.
        cfg.buckets = local_buckets;
        cfg.shards = local_shards;
        let requested_local = match std::env::var("LOCAL_RANK") {
            Ok(value) => Some(
                value
                    .parse::<u32>()
                    .map_err(|_| "DEVICE_PLACEMENT_ORDINAL")?,
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => return Err("DEVICE_PLACEMENT_ORDINAL".into()),
        };
        let local_device =
            crate::topology::reference_local_device(cfg.rank, cfg.world, requested_local)?;
        check(observed_native!(unsafe {
            cudaSetDevice(local_device as i32)
        }))?;
        #[cfg(target_os = "linux")]
        crate::cuda_loading::verify_driver_before_allocations()?;
        if hash_first_tensor_generation {
            match unsafe { mgbfs_hash_first_tc_validate_device() } {
                0 => (),
                3 => return Err("HASH_FIRST_TC_DEVICE_UNSUPPORTED".into()),
                status => return Err(format!("HASH_FIRST_TC_DEVICE_QUERY_{status}")),
            }
        }
        let permutation_n = encode_permutation_matrix(&graph.start, graph.rows)
            .ok()
            .filter(|_| {
                graph
                    .generators
                    .iter()
                    .all(|g| encode_permutation_matrix(g, graph.rows).is_ok())
            })
            .map(|_| graph.rows as u32);
        let start_state = if cfg.generation_variant == 5 {
            if permutation_n.is_none() {
                return Err("COMPACT_REQUIRES_PERMUTATION_GROUP".into());
            }
            if let Some(start) = compact_start {
                if start.len() != graph.rows || start.iter().any(|&x| usize::from(x) >= graph.rows)
                {
                    return Err("LRX_MULTISET_STATE".into());
                }
                start.to_vec()
            } else {
                encode_permutation_matrix(&graph.start, graph.rows)?
            }
        } else {
            graph.start.clone()
        };
        let width = start_state.len();
        let lossless_bits = if std::env::var("MGBFS_EXACT_PACKED_KEYS").ok().as_deref() == Some("1")
        {
            if !compact_direct_enabled
                || owner_backend != OwnerBackend::ShardAb
                || permutation_n.is_none()
            {
                return Err("LOSSLESS_KEYS_REQUIRE_COMPACT_PERMUTATION_SHARD_AB".into());
            }
            let maximum = *start_state.iter().max().ok_or("LOSSLESS_KEY_DOMAIN")?;
            let bits = (8 - maximum.leading_zeros()).max(1);
            mgbfs_core::lossless_key::pack(&start_state, bits)?;
            Some(bits)
        } else {
            None
        };
        let stride = (width + 15) & !15;
        let moves = u32::try_from(macro_operators.map_or(graph.generators.len(), |schedule| {
            schedule.transitions.len()
        }))
        .map_err(|_| "CANDIDATE_OVERFLOW")?;
        if moves == 0 {
            return Err("WEIGHTED_GENERATORS_EMPTY".into());
        }
        let weighted_runs = macro_operators.map(|schedule| {
            let mut runs: Vec<(u32, u32, u32)> = Vec::new();
            for (index, transition) in schedule.transitions.iter().enumerate() {
                if let Some(last) = runs.last_mut() {
                    if last.0 == transition.weight {
                        last.2 += 1;
                        continue;
                    }
                }
                runs.push((transition.weight, index as u32, 1));
            }
            runs
        });
        let candidates = cfg.batch.checked_mul(moves).ok_or("CANDIDATE_OVERFLOW")?;
        if candidates > i32::MAX as u32 {
            return Err("CANDIDATE_CAPACITY".into());
        }
        let packet_stride = if materialization_capacity.is_some() {
            16
        } else {
            stride
        };
        #[cfg(feature = "library-owner")]
        if std::env::var("MGBFS_LIBRARY_POOL_AUTOSIZE").ok().as_deref() == Some("1") {
            if macro_operators.is_some()
                || !matches!(library_options, Some((_, ReferenceOwner::CucoRank)))
            {
                return Err("POOL_AUTOSIZE_REQUIRES_CUCO_RANK".into());
            }
            let capacity = (u64::from(cfg.buckets / cfg.shards) * u64::from(cfg.bucket_capacity))
                .min(cfg.layer_capacity.into());
            let mut rounded = 0u64;
            check(unsafe {
                mgbfs_library_rank_pool_query_v1(
                    cfg.layer_capacity,
                    capacity as u32,
                    cfg.shards,
                    candidates,
                    &mut rounded,
                )
            })?;
            // Fragmentation remains explicitly reserved until hardware peak
            // measurements justify tightening it. No allocation growth in BFS.
            let slack = (64u64 << 20).max(rounded / 20);
            let bytes = rounded
                .checked_add(slack)
                .and_then(|x| x.checked_add(255))
                .ok_or("POOL_AUTOSIZE_OVERFLOW")?
                & !255;
            library_pool_bytes = Some(bytes);
        }
        let shared_shape = crate::distributed_memory::SharedBufferShape {
            state_stride: stride as u64,
            packet_stride: packet_stride as u64,
            batch: cfg.batch.into(),
            candidates: candidates.into(),
            layer_capacity: cfg.layer_capacity.into(),
            state_ring_capacity: cfg.state_ring_capacity.into(),
            buckets: cfg.buckets.into(),
            bucket_capacity: cfg.bucket_capacity.into(),
            job_buckets: cfg.job_buckets.into(),
            archive_width: permutation_n.unwrap_or(1).into(),
        };
        // Owner publication is transport-independent for both profiles. HOST
        // retains only the exact-payload sizing boundary, not host owner spans.
        let native_rank_mode = library_pool_bytes.is_none() && ab_shape.is_none();
        let weighted_target_slots = if macro_operators.is_some() {
            weighted_runs
                .as_ref()
                .and_then(|runs| runs.iter().map(|run| run.0).max())
                .filter(|&slots| slots != 0)
                .ok_or("WEIGHTED_TARGET_DEPTH_ZERO")?
        } else {
            0
        };
        let shared_memory = if ab_shape.is_some() {
            crate::distributed_memory::shard_ab_shared_buffers(
                shared_shape,
                cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa,
            )?
        } else if library_pool_bytes.is_some() {
            crate::distributed_memory::library_shared_buffers_for_transport(
                shared_shape,
                cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa,
            )?
        } else if native_rank_mode {
            crate::distributed_memory::native_rank_shared_buffers_for_transport(
                shared_shape,
                cfg.shards,
                cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa,
            )?
        } else {
            crate::distributed_memory::shared_buffers(shared_shape)?
        };
        let mut shared_memory = if ab_shape.is_some() {
            crate::distributed_memory::with_compact_route_bank(&shared_memory)?
        } else {
            crate::distributed_memory::with_route_banks(&shared_memory, cfg.route_banks)?
        };
        if weighted_target_slots != 0 {
            // Reuse the admitted owner buffers as flat K-target arrays. There
            // is still one StateRing and one owner scratch, not K state arenas.
            let mut expanded = mgbfs_core::memory::AllocationLedger::new(u64::MAX, 0)?;
            for allocation in &shared_memory.allocations {
                let factor = if matches!(
                    allocation.name.as_str(),
                    "accepted" | "lengths" | "layer_count"
                ) {
                    u64::from(weighted_target_slots)
                } else {
                    1
                };
                let bytes = allocation
                    .payload_bytes
                    .checked_mul(factor)
                    .ok_or("WEIGHTED_TARGET_BYTES")?;
                expanded.add(&allocation.name, bytes, 1, 256)?;
            }
            shared_memory = expanded;
        }
        if macro_operators.is_some() {
            shared_memory.add(
                "weighted_extents",
                u64::from(cfg.state_descriptor_capacity),
                std::mem::size_of::<WeightedExtent>() as u64,
                256,
            )?;
            if native_rank_mode {
                shared_memory.add(
                    "weighted_owner_refs",
                    u64::from(cfg.buckets)
                        .checked_mul(u64::from(cfg.bucket_capacity))
                        .and_then(|records| records.checked_mul(u64::from(weighted_target_slots)))
                        .ok_or("WEIGHTED_TARGET_RECORDS")?,
                    8,
                    256,
                )?;
                shared_memory.add(
                    "weighted_merge_refs",
                    u64::from(cfg.job_buckets) * u64::from(cfg.bucket_capacity),
                    8,
                    256,
                )?;
            } else {
                // Native merge planes are not used by CUCO. Charge the stable
                // placeholder handles explicitly; no unaccounted allocations.
                shared_memory.add("weighted_owner_refs", 1, 1, 256)?;
                shared_memory.add("weighted_merge_refs", 1, 1, 256)?;
            }
        }
        if weighted_target_slots != 0 {
            let history_layers = weighted_target_slots
                .checked_mul(2)
                .ok_or("WEIGHTED_HISTORY_LAYERS")?;
            let mut query = MacroSettleBytes::default();
            check(observed_native!(unsafe {
                mgbfs_macro_settle_query(
                    cfg.layer_capacity,
                    history_layers,
                    cfg.layer_capacity,
                    &mut query,
                )
            }))?;
            for (name, bytes) in [
                ("indices", query.indices),
                ("selected", query.selected),
                ("flags", query.flags),
                ("count", query.count),
                ("scratch", query.scratch),
            ] {
                // These allocations belong to the existing CUDA settle Plan,
                // not to additional Buffer objects. Charge each exactly once.
                shared_memory.add(&format!("weighted_settle_plan.{name}"), bytes, 1, 256)?;
            }
            let mut materialize_query = MaterializeBytes::default();
            check(observed_native!(unsafe {
                mgbfs_materialize_query(
                    stride as u32,
                    cfg.layer_capacity,
                    cfg.layer_capacity,
                    &mut materialize_query,
                )
            }))?;
            for (name, bytes) in [
                ("keys", materialize_query.keys),
                ("sorted", materialize_query.sorted),
                ("indices", materialize_query.indices),
                ("order", materialize_query.order),
                ("scratch", materialize_query.scratch),
            ] {
                shared_memory.add(&format!("weighted_materialize_plan.{name}"), bytes, 1, 256)?;
            }
            shared_memory.add("weighted_promotion_count", 1, 4, 256)?;
            for (name, records, width) in [
                ("weighted_compact_hashes", u64::from(cfg.layer_capacity), 16),
                ("weighted_compact_refs", u64::from(cfg.layer_capacity), 8),
                ("weighted_compact_count", 1, 4),
                (
                    "weighted_survivor_hashes",
                    u64::from(cfg.layer_capacity),
                    16,
                ),
                ("weighted_survivor_refs", u64::from(cfg.layer_capacity), 8),
                ("weighted_survivor_count", 1, 4),
                (
                    "weighted_settle_state",
                    1,
                    std::mem::size_of::<MacroSettleState>() as u64,
                ),
                (
                    "weighted_history",
                    u64::from(history_layers) * u64::from(cfg.layer_capacity),
                    16,
                ),
                ("weighted_history_counts", u64::from(history_layers), 4),
            ] {
                shared_memory.add(name, records, width, 256)?;
            }
        }
        let mut owned_memory = mgbfs_core::memory::AllocationLedger::new(u64::MAX, 0)?;
        for a in &shared_memory.allocations {
            owned_memory.add(&format!("shared.{}", a.name), a.payload_bytes, 1, 256)?;
        }
        if shard_key_first_enabled {
            owned_memory.add("shard_key_first.requests", u64::from(candidates), 4, 256)?;
            owned_memory.add("shard_key_first.received", u64::from(candidates), 4, 256)?;
            owned_memory.add("shard_key_first.count", 1, 4, 256)?;
            owned_memory.add(
                "shard_key_first.device_counts",
                u64::from(cfg.world),
                4,
                256,
            )?;
            owned_memory.add("shard_key_first.source_begin", 1, 4, 256)?;
            owned_memory.add("shard_key_first.peer_metadata", 4, 4, 256)?;
        }
        use crate::distributed_memory::append_query;
        use mgbfs_cuda::allocation::{query_generation, query_hash, query_route};
        let hash_first_ledger = if let Some(capacity) = materialization_capacity {
            let mut q = MaterializeBytes::default();
            check(observed_native!(unsafe {
                mgbfs_materialize_query(stride as u32, capacity, cfg.layer_capacity, &mut q)
            }))?;
            let mut l = mgbfs_core::memory::hash_first_reference_ledger(
                width as u64,
                moves.into(),
                capacity.into(),
                stride as u64,
                [q.keys, q.sorted, q.indices, q.order, q.scratch],
            )?;
            if native_rank_mode || matches!(library_options, Some((_, ReferenceOwner::CucoRank))) {
                l.add("device_counts", 2, 4, 256)?;
                l.add(
                    "device_extents",
                    2,
                    std::mem::size_of::<Extent>() as u64,
                    256,
                )?;
                l.add(
                    "device_controls",
                    2,
                    std::mem::size_of::<Control>() as u64,
                    256,
                )?;
                l.add("device_exchange_counts", cfg.world.into(), 4, 256)?;
            }
            for a in &l.allocations {
                owned_memory.add(&format!("hash_first.{}", a.name), a.payload_bytes, 1, 256)?;
            }
            Some(l)
        } else {
            if compact_direct_enabled {
                let mut bytes = 0;
                check(unsafe {
                    mgbfs_compact_map_query(width as u32, moves, cfg.batch, &mut bytes)
                })?;
                owned_memory.add("generation.compact_map", bytes, 1, 256)?;
            } else {
                append_query(
                    &mut owned_memory,
                    "generation",
                    &query_generation(
                        graph.rows as u32,
                        moves,
                        graph.modulus as u32,
                        cfg.batch,
                        cfg.generation_variant,
                    )?,
                )?;
            }
            if compact_direct_enabled {
                if lossless_bits.is_some() {
                    owned_memory.add(
                        "compact_direct.lossless_permutation",
                        width as u64 * u64::from(moves),
                        1,
                        256,
                    )?;
                } else {
                    let mut bytes = 0;
                    check(unsafe {
                        mgbfs_compact_hash_query(width as u32, moves, cfg.batch, &mut bytes)
                    })?;
                    let weights = u64::from(moves) * 16 * stride as u64;
                    let partials = u64::from(cfg.batch) * u64::from(moves) * 64;
                    if bytes != weights + 16 + partials {
                        return Err("COMPACT_DIRECT_LEDGER".into());
                    }
                    owned_memory.add("compact_direct.weights", weights, 1, 256)?;
                    owned_memory.add("compact_direct.offsets", 16, 1, 256)?;
                    owned_memory.add("compact_direct.partials", partials, 1, 256)?;
                }
            } else {
                append_query(
                    &mut owned_memory,
                    "hash",
                    &query_hash(width as u32, candidates)?,
                )?;
            }
            None
        };
        if lossless_bits.is_none() {
            append_query(
                &mut owned_memory,
                "archive_hash",
                &query_hash(width as u32, cfg.batch)?,
            )?;
        }
        append_query(&mut owned_memory, "route", &query_route(candidates)?)?;
        if let Some(shape) = ab_shape {
            let mut bytes = 0;
            check(unsafe {
                mgbfs_shard_ab_indexed_query(
                    shape.maximum,
                    shape.capacity,
                    stride as u32,
                    shape.slots,
                    &mut bytes,
                )
            })?;
            owned_memory.add("owner.shard_ab.fixed_payload", bytes, 1, 256)?;
        } else if let Some(bytes) = library_pool_bytes {
            owned_memory.add("library.fixed_pool", bytes, 1, 256)?;
        } else {
            let backend = u32::from(owner_backend == OwnerBackend::BmmaBucket);
            let mut oq = BoundedOwnerBytes::default();
            check(unsafe {
                mgbfs_bounded_owner_query(
                    candidates,
                    cfg.job_buckets,
                    cfg.bucket_capacity,
                    backend,
                    candidates,
                    tile_limit,
                    &mut oq,
                )
            })?;
            append_query(
                &mut owned_memory,
                "owner",
                &oq.report(candidates, cfg.job_buckets, cfg.bucket_capacity, backend)?,
            )?;
        }
        if cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa {
            let slot =
                crate::distributed_memory::lsa_symmetric_slot_bytes(candidates, stride as u32)?;
            owned_memory.add("transport.lsa_symmetric_slot", slot, 1, 256)?;
        }
        crate::session_cache::begin(format!("n={};stride={stride};cfg={cfg:?};pool={library_pool_bytes:?};owner={library_options:?};materialize={materialization_capacity:?}", graph.rows));
        let mut raw = std::ptr::null_mut();
        check(observed_native!(unsafe {
            cudaStreamCreateWithFlags(&mut raw, 1)
        }))?;
        let stream = Stream(raw);
        let mut raw_generation = std::ptr::null_mut();
        check(observed_native!(unsafe {
            cudaStreamCreateWithFlags(&mut raw_generation, 1)
        }))?;
        let generation_stream = Stream(raw_generation);
        let pack_done = Event::new()?;
        let mut raw_exchange = std::ptr::null_mut();
        check(observed_native!(unsafe {
            cudaStreamCreateWithFlags(&mut raw_exchange, 1)
        }))?;
        let exchange_stream = Stream(raw_exchange);
        let exchange_done = Event::new()?;
        let mut epoch_completed = Vec::new();
        epoch_completed
            .try_reserve_exact(epoch_window)
            .map_err(|_| "EPOCH_EVENT_CAPACITY")?;
        for _ in 0..epoch_window {
            epoch_completed.push(Event::new()?);
        }
        let mut epoch_outstanding = std::collections::VecDeque::new();
        epoch_outstanding
            .try_reserve_exact(epoch_window)
            .map_err(|_| "EPOCH_CREDIT_CAPACITY")?;
        let mut raw_archive = std::ptr::null_mut();
        check(observed_native!(unsafe {
            cudaStreamCreateWithFlags(&mut raw_archive, 1)
        }))?;
        let archive_stream = Stream(raw_archive);
        let mut comm = if cfg.transport != mgbfs_core::config::ReferenceTransport::Lsa {
            crate::session_cache::comm_take().unwrap_or(std::ptr::null_mut())
        } else {
            std::ptr::null_mut()
        };
        let mut error = [0i8; 512];
        if !comm.is_null() {
            if let Some(token) = &startup_cancel {
                check(unsafe {
                    mgbfs_nccl_bind_cancel(
                        comm,
                        Some(nccl_cancel_probe),
                        std::sync::Arc::as_ptr(token).cast_mut().cast(),
                    )
                })?;
            }
        } else if unsafe {
            mgbfs_nccl_create_with_cancel(
                cfg.rank,
                cfg.world,
                local_device,
                id.as_ptr().cast(),
                &mut comm,
                error.as_mut_ptr(),
                512,
                startup_cancel
                    .as_ref()
                    .map(|_| nccl_cancel_probe as extern "C" fn(*mut c_void) -> i32),
                startup_cancel
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |token| {
                        std::sync::Arc::as_ptr(token).cast_mut().cast()
                    }),
            )
        } != 0
        {
            return Err(unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned());
        }
        let mut comm = Comm(comm, true);
        // Declared after Comm: on a constructor error the sideband learns
        // failure before communicator cleanup can wait for a peer.
        let mut startup_report = crate::failure::FailureReportGuard::new(startup_failure);
        let mut terminal_host = std::ptr::null_mut();
        let mut terminal_device = std::ptr::null_mut();
        check(observed_native!(unsafe {
            mgbfs_nccl_cancel_words(comm.0, &mut terminal_host, &mut terminal_device)
        }))?;
        #[cfg(debug_assertions)]
        if std::env::var("MGBFS_TEST_CONSTRUCTOR_FAULT_RANK")
            .ok()
            .and_then(|rank| rank.parse::<u32>().ok())
            == Some(cfg.rank)
        {
            return Err("TEST_INJECTED_CONSTRUCTOR_ERROR".into());
        }
        admit_device_group(
            cfg.rank,
            library_pool_bytes,
            comm.0,
            raw,
            owned_memory.total(),
            cfg.untouched_vram_reserve,
            startup_cancel.as_deref(),
        )
        .map_err(|error| {
            if error == "MEMORY_QUERY_DONE" {
                // Admission completed its all-rank query rendezvous. Suppress
                // the constructor failure guard for this intentional exit.
                startup_report.disarm();
                comm.1 = false;
            }
            error
        })?;
        let setup_send = Buffer::new(4, raw)?;
        let setup_recv = Buffer::new(4, raw)?;
        let lsa_view = if cfg.transport == mgbfs_core::config::ReferenceTransport::Lsa {
            // Reserve the control words before the potentially large symmetric
            // allocation, so an OOM in prepare can still be voted by all ranks.
            error.fill(0);
            let prepared = check(observed_native!(unsafe {
                mgbfs_nccl_lsa_prepare(
                    comm.0,
                    candidates,
                    stride as u32,
                    error.as_mut_ptr(),
                    error.len(),
                )
            }));
            vote_group_error(
                prepared.map_err(|status| {
                    format!(
                        "LSA_PREPARE_GROUP: {}",
                        crate::failure::attach_native_detail(status, &error)
                    )
                }),
                |failed| {
                    setup_failure_vote(
                        comm.0,
                        raw,
                        &setup_send,
                        &setup_recv,
                        failed,
                        startup_cancel.as_deref(),
                    )
                },
                "LSA_PREPARE_GROUP: peer rejected LSA prepare".into(),
            )
            .map_err(|error| {
                startup_report.publish();
                error
            })?;
            error.fill(0);
            let activated = check(observed_native!(unsafe {
                mgbfs_nccl_lsa_activate(comm.0, error.as_mut_ptr(), error.len())
            }));
            vote_group_error(
                activated.map_err(|status| {
                    format!(
                        "LSA_ACTIVATE_GROUP: {}",
                        crate::failure::attach_native_detail(status, &error)
                    )
                }),
                |failed| {
                    setup_failure_vote(
                        comm.0,
                        raw,
                        &setup_send,
                        &setup_recv,
                        failed,
                        startup_cancel.as_deref(),
                    )
                },
                "LSA_ACTIVATE_GROUP: peer rejected LSA activation".into(),
            )
            .map_err(|error| {
                startup_report.publish();
                error
            })?;
            let (mut count, mut fatal, mut hashes, mut states) = (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            );
            check(observed_native!(unsafe {
                mgbfs_nccl_lsa_view(comm.0, &mut count, &mut fatal, &mut hashes, &mut states)
            }))?;
            let mut terminal = std::ptr::null_mut();
            check(observed_native!(unsafe {
                mgbfs_nccl_lsa_cancel_word(comm.0, &mut terminal)
            }))?;
            if terminal.is_null()
                || terminal as usize % std::mem::align_of::<std::sync::atomic::AtomicU32>() != 0
            {
                return Err("LSA_CANCEL_WORD_ALIGNMENT".into());
            }
            Some(LsaView {
                count,
                fatal,
                hashes,
                states: states.cast(),
                terminal: terminal.cast(),
            })
        } else {
            None
        };
        let local_result = (|| -> Result<Self> {
            let contract = GemmHash::from_seed(width, seed)?;
            let limbs = contract.limbs();
            let matrices: Vec<u8> = macro_operators.map_or_else(
                || graph.generators.iter().flatten().copied().collect(),
                |schedule| {
                    schedule
                        .transitions
                        .iter()
                        .flat_map(|transition| transition.matrix.iter().copied())
                        .collect()
                },
            );
            let weights = macro_operators.map_or_else(
                || vec![1u32; moves as usize],
                |schedule| {
                    schedule
                        .transitions
                        .iter()
                        .map(|transition| transition.weight)
                        .collect()
                },
            );
            let generate = if materialization_capacity.is_some() {
                None
            } else if compact_direct_enabled {
                let mut permutation = Vec::new();
                for generator in &graph.generators {
                    permutation.extend(encode_permutation_matrix(generator, graph.rows)?);
                }
                Some(Plan::new(mgbfs_generate_destroy, |out, e| unsafe {
                    mgbfs_compact_map_create(
                        width as u32,
                        moves,
                        cfg.batch,
                        permutation.as_ptr(),
                        out,
                        e,
                        512,
                    )
                })?)
            } else {
                Some(Plan::new(mgbfs_generate_destroy, |out, e| unsafe {
                    mgbfs_generate_create_macro_variant(
                        graph.rows as u32,
                        moves,
                        graph.modulus as u32,
                        cfg.batch,
                        matrices.as_ptr(),
                        weights.as_ptr(),
                        cfg.generation_variant,
                        out,
                        e,
                        512,
                    )
                })?)
            };
            let compact_direct_hash = if compact_direct_enabled {
                let mut permutation = Vec::new();
                for generator in &graph.generators {
                    permutation.extend(encode_permutation_matrix(generator, graph.rows)?);
                }
                Some(Plan::new(mgbfs_compact_hash_destroy, |out, e| unsafe {
                    if let Some(bits) = lossless_bits {
                        mgbfs_lossless_compact_hash_create(
                            width as u32,
                            moves,
                            cfg.batch,
                            permutation.as_ptr(),
                            bits,
                            1,
                            out,
                            e,
                            512,
                        )
                    } else {
                        mgbfs_compact_hash_create(
                            width as u32,
                            moves,
                            cfg.batch,
                            permutation.as_ptr(),
                            limbs.as_ptr(),
                            contract.offsets.as_ptr(),
                            1,
                            out,
                            e,
                            512,
                        )
                    }
                })?)
            } else {
                None
            };
            let hash = if materialization_capacity.is_some() || compact_direct_enabled {
                None
            } else {
                Some(Plan::new(mgbfs_hash_destroy, |out, e| unsafe {
                    mgbfs_hash_create(
                        width as u32,
                        candidates,
                        limbs.as_ptr(),
                        contract.offsets.as_ptr(),
                        out,
                        e,
                        512,
                    )
                })?)
            };
            let hash_first = materialization_capacity
                .zip(hash_first_ledger)
                .map(|(capacity, ledger)| {
                    HashFirstStorage::new(
                        graph,
                        &contract,
                        capacity,
                        stride,
                        cfg.layer_capacity,
                        raw,
                        ledger,
                    )
                })
                .transpose()?;
            let route = Plan::new(mgbfs_route_destroy, |out, e| unsafe {
                mgbfs_route_create(candidates, out, e, 512)
            })?;
            let archive_hash = Plan::new(mgbfs_hash_destroy, |out, e| unsafe {
                if let Some(bits) = lossless_bits {
                    mgbfs_lossless_hash_create(width as u32, cfg.batch, bits, out, e, 512)
                } else {
                    mgbfs_hash_create(
                        width as u32,
                        cfg.batch,
                        limbs.as_ptr(),
                        contract.offsets.as_ptr(),
                        out,
                        e,
                        512,
                    )
                }
            })?;
            let owner = if library_pool_bytes.is_some() || ab_shape.is_some() {
                None
            } else {
                Some(Plan::new(mgbfs_bounded_owner_destroy, |out, _| unsafe {
                    match owner_backend {
                        OwnerBackend::CubSortMerge => mgbfs_bounded_owner_create(
                            candidates,
                            cfg.job_buckets,
                            cfg.bucket_capacity,
                            out,
                        ),
                        OwnerBackend::ShardAb => return 1,
                        OwnerBackend::BmmaBucket => mgbfs_bounded_owner_create_backend(
                            candidates,
                            cfg.job_buckets,
                            cfg.bucket_capacity,
                            1,
                            candidates,
                            tile_limit,
                            out,
                        ),
                    }
                })?)
            };
            let b = |name: &str| {
                let entry = shared_memory
                    .allocations
                    .iter()
                    .find(|a| a.name == name)
                    .ok_or("MISSING_SHARED_ALLOCATION")?;
                Buffer::new(
                    usize::try_from(entry.payload_bytes).map_err(|_| "BYTE_OVERFLOW")?,
                    raw,
                )
            };
            let (next_extents, next_extent_count) =
                if library_pool_bytes.is_some() || native_rank_mode || ab_shape.is_some() {
                    (Some(b("next_extents")?), Some(b("next_extent_count")?))
                } else {
                    (None, None)
                };
            let shard_ab = if let Some(shape) = ab_shape {
                let mut handle = std::ptr::null_mut();
                check(unsafe {
                    mgbfs_shard_ab_indexed_create(
                        shape.maximum,
                        shape.capacity,
                        stride as u32,
                        shape.slots,
                        raw,
                        &mut handle,
                    )
                })?;
                if handle.is_null() {
                    return Err("SHARD_AB_CREATE_NULL".into());
                }
                Some(ShardAbStorage {
                    handle,
                    shape,
                    input_bound: candidates,
                    sorted_merge: std::env::var("MGBFS_SHARD_AB_DEDUP").ok().as_deref()
                        == Some("SORT_MERGE"),
                })
            } else {
                None
            };
            let states = b("states")?;
            let prev = b("prev")?;
            let curr = b("curr")?;
            let start_hash = if let Some(bits) = lossless_bits {
                mgbfs_core::lossless_key::pack(&start_state, bits)?
            } else {
                contract.hash(&start_state)?
            };
            let start_owner = crate::topology::hash_owner(cfg.world, start_hash.0[3])?;
            let start_rank = cfg.logical_owner_to_rank[start_owner];
            let current_count = (start_rank == cfg.rank) as u32;
            if current_count == 1 {
                let mut start = vec![0u8; stride];
                start[..width].copy_from_slice(&start_state);
                states.put(&start)?;
                curr.put(&[start_hash.to_le_bytes()])?;
            }
            let identity_refs = b("identity_refs")?;
            identity_refs.put(&(0..u64::from(candidates)).collect::<Vec<_>>())?;
            let archive_done = [Event::new()?, Event::new()?];
            check(observed_native!(unsafe {
                cudaEventRecord(archive_done[0].0, raw)
            }))?;
            check(observed_native!(unsafe {
                cudaEventRecord(archive_done[1].0, raw)
            }))?;
            check(observed_native!(unsafe { traced_stream_synchronize(raw) }))?;
            let buckets = cfg.buckets as usize;
            let slots = buckets + 1;
            let directory = b("directory")?;
            let fatal = b("fatal")?;
            let route_count = b("route_count")?;
            route_count.put_u32(current_count)?;
            check(observed_native!(unsafe {
                rank_directory(
                    cfg.world,
                    curr.ptr,
                    route_count.ptr.cast(),
                    cfg.layer_capacity,
                    cfg.buckets,
                    cfg.logical_owner_to_rank
                        .iter()
                        .position(|&r| r == cfg.rank)
                        .ok_or("OWNER_MAP")? as u32,
                    directory.ptr.cast(),
                    fatal.ptr.cast(),
                    raw,
                )
            }))?;
            check(observed_native!(unsafe { traced_stream_synchronize(raw) }))?;
            if fatal.one::<u32>()? != 0 {
                return Err("INITIAL_DIRECTORY_FATAL".into());
            }
            let mut curr_dir = vec![Range::default(); buckets];
            directory.read(&mut curr_dir)?;
            let mut front = Vec::with_capacity(2);
            if current_count != 0 {
                front.push(Extent {
                    count: 1,
                    granted_rows: 1,
                    ready: 1,
                    padding: [0, 0, 0],
                    ..Extent::default()
                });
            }
            let ring = b("ring")?;
            ring.put(&[Ring {
                tail: u64::from(current_count),
                descriptor_tail: u64::from(current_count),
                capacity: u64::from(cfg.state_ring_capacity),
                descriptor_capacity: u64::from(cfg.state_descriptor_capacity),
                ..Ring::default()
            }])?;
            let weighted_extents = if macro_operators.is_some() {
                let records = b("weighted_extents")?;
                if current_count != 0 {
                    records.put(&[WeightedExtent {
                        count: 1,
                        phase: 1,
                        ..WeightedExtent::default()
                    }])?;
                }
                Some(records)
            } else {
                None
            };
            let weighted_owner_refs = if macro_operators.is_some() {
                let mut targets = Vec::new();
                targets
                    .try_reserve_exact(weighted_target_slots as usize)
                    .map_err(|_| "WEIGHTED_TARGET_HOST_CAPACITY")?;
                targets.resize(weighted_target_slots as usize, None);
                let mut counts_host = Vec::new();
                counts_host
                    .try_reserve_exact(weighted_target_slots as usize)
                    .map_err(|_| "WEIGHTED_COUNTS_HOST_CAPACITY")?;
                counts_host.resize(weighted_target_slots as usize, 0);
                Some(WeightedOwnerRefs {
                    accepted: b("weighted_owner_refs")?,
                    merged: b("weighted_merge_refs")?,
                    targets,
                    counts_host,
                    settle: Plan::new(mgbfs_macro_settle_destroy, |out, error| unsafe {
                        mgbfs_macro_settle_create(
                            cfg.layer_capacity,
                            weighted_target_slots * 2,
                            cfg.layer_capacity,
                            out,
                            error,
                            512,
                        )
                    })?,
                    materialize: Plan::new(mgbfs_materialize_destroy, |out, error| unsafe {
                        mgbfs_materialize_create(
                            stride as u32,
                            cfg.layer_capacity,
                            cfg.layer_capacity,
                            out,
                            error,
                            512,
                        )
                    })?,
                    promotion_count: b("weighted_promotion_count")?,
                    compact_hashes: b("weighted_compact_hashes")?,
                    compact_refs: b("weighted_compact_refs")?,
                    compact_count: b("weighted_compact_count")?,
                    survivor_hashes: b("weighted_survivor_hashes")?,
                    survivor_refs: b("weighted_survivor_refs")?,
                    survivor_count: b("weighted_survivor_count")?,
                    settle_state: b("weighted_settle_state")?,
                    history: b("weighted_history")?,
                    history_counts: b("weighted_history_counts")?,
                })
            } else {
                None
            };
            if let Some(refs) = weighted_owner_refs.as_ref() {
                // Depth zero is already settled, including on empty ranks.
                check(observed_native!(unsafe {
                    cudaMemcpyAsync(
                        refs.history.ptr,
                        curr.ptr,
                        current_count as usize * 16,
                        3,
                        raw,
                    )
                }))?;
                check(observed_native!(unsafe {
                    mgbfs_device_store_u32(refs.history_counts.ptr.cast(), current_count, raw)
                }))?;
            }
            let mut route_banks = Vec::new();
            route_banks
                .try_reserve_exact(cfg.route_banks)
                .map_err(|_| "ROUTE_BANK_HOST_CAPACITY")?;
            let mut initial_count = Some(route_count);
            for index in 0..cfg.route_banks {
                let name = |field: &str| {
                    if index == 0 {
                        field.to_owned()
                    } else {
                        format!("route_bank_{index}.{field}")
                    }
                };
                route_banks.push(RouteBank {
                    children: b(&name("children"))?,
                    child_hashes: b(&name("child_hashes"))?,
                    sorted_hashes: b(&name("sorted_hashes"))?,
                    sorted_refs: b(&name("sorted_refs"))?,
                    route_count: if index == 0 {
                        initial_count.take().ok_or("ROUTE_INITIAL_COUNT")?
                    } else {
                        b(&name("route_count"))?
                    },
                    packed_states: b(&name("packed_states"))?,
                    owner_counts: b(&name("owner_counts"))?,
                    generation_control: b(&name("generation_control"))?,
                    generation_done: NativeEvent::new()?,
                    last_reader: Event::new()?,
                    weighted_cursor: None,
                });
            }
            let mut prefetched = std::collections::VecDeque::new();
            prefetched
                .try_reserve_exact(cfg.route_banks)
                .map_err(|_| "ROUTE_PREFETCH_HOST_CAPACITY")?;
            let mut result = Self {
                owner_graph_replay: None,
                shard_key_first: if shard_key_first_enabled {
                    Some(ShardKeyFirst {
                        requests: Buffer::new(candidates as usize * 4, raw)?,
                        received: Buffer::new(candidates as usize * 4, raw)?,
                        count: Buffer::new(4, raw)?,
                        device_counts: Buffer::new(cfg.world as usize * 4, raw)?,
                        source_begin: Buffer::new(4, raw)?,
                        peer_metadata: Buffer::new(16, raw)?,
                        peer_metadata_enabled: std::env::var("MGBFS_SHARD_AB_PEER_METADATA")
                            .ok()
                            .as_deref()
                            == Some("1"),
                        combined_status: cfg.world == 2
                            && std::env::var("MGBFS_SHARD_AB_COMBINED_STATUS")
                                .ok()
                                .as_deref()
                                == Some("1"),
                        reuse_preowner_status: cfg.world == 2
                            && std::env::var("MGBFS_SHARD_AB_PEER_METADATA")
                                .ok()
                                .as_deref()
                                == Some("1")
                            && std::env::var("MGBFS_SHARD_AB_REUSE_PREOWNER_STATUS")
                                .ok()
                                .as_deref()
                                == Some("1"),
                    })
                } else {
                    None
                },

                shard_ab,
                batch_graph: (crate::reference_launch::graph_batches(
                    std::env::var("MGBFS_CUDA_GRAPH_BATCHES").ok().as_deref(),
                )? != 0)
                    .then(crate::batch_graph::BatchGraph::new)
                    .transpose()?,
                #[cfg(feature = "library-owner")]
                library_owner: None,
                cfg: cfg.clone(),
                width,
                stride,
                permutation_n,
                moves,
                candidates,
                weighted_runs,
                weighted_extents,
                weighted_owner_refs,
                depth: 0,
                current_count,
                prev_count: 0,
                failed: false,
                cancel_requested: startup_cancel.clone(),
                cancel_mirror: None,
                terminal: terminal_host.cast(),
                failure_report: None,
                retirement: None,
                // Keep the setup-vote stream alive outside the fallible local
                // result. An error here must not destroy it before peers vote.
                stream: Stream(std::ptr::null_mut()),
                generation_stream,
                pack_done,
                generation_sequence: 0,
                dense_lookahead: 0,
                route_bank_reuses: 0,
                exchange_stream,
                exchange_done,
                owner_consumed: Some(Event::new()?),
                epoch_completed,
                epoch_outstanding,
                archive_stream,
                archive_done,
                archived_depth: None,
                // NCCL ownership transfers only after every rank accepts the
                // complete local allocation/owner setup below.
                comm: Comm(std::ptr::null_mut(), false),
                lsa_view,
                generate,
                hash,
                hash_first,
                hash_first_tensor_generation,
                compact_direct_hash,
                archive_hash,
                route,
                owner: owner
                    .map(|plan| -> Result<BoundedOwnerStorage> {
                        Ok(BoundedOwnerStorage {
                            plan,
                            accepted: b("accepted")?,
                            lengths: b("lengths")?,
                            counts: b("counts")?,
                            selected: b("selected")?,
                        })
                    })
                    .transpose()?,
                states,
                prev,
                curr,
                route_banks,
                active_route_bank: 0,
                prefetched,
                archive_hashes: b("archive_hashes")?,
                archive_states: b("archive_states")?,
                owner_window: if library_pool_bytes.is_some()
                    || native_rank_mode
                    || ab_shape.is_some()
                {
                    Some(b("owner_window")?)
                } else {
                    None
                },
                native_rank: if native_rank_mode {
                    Some(NativeRankStorage {
                        previous: b("rank_prev_directory")?,
                        current: b("rank_curr_directory")?,
                        survivors: b("rank_shard_counts")?,
                        accepted: b("rank_shard_accepted")?,
                        capacities: b("rank_shard_capacities")?,
                        offsets: b("rank_shard_offsets")?,
                    })
                } else {
                    None
                },
                recv_states: (cfg.transport != mgbfs_core::config::ReferenceTransport::Lsa)
                    .then(|| b("recv_states"))
                    .transpose()?,
                recv_hashes: (cfg.transport != mgbfs_core::config::ReferenceTransport::Lsa)
                    .then(|| b("recv_hashes"))
                    .transpose()?,
                recv_count: (cfg.transport != mgbfs_core::config::ReferenceTransport::Lsa)
                    .then(|| b("recv_count"))
                    .transpose()?,
                identity_refs,
                directory,
                fatal,
                jobs_gpu: b("jobs_gpu")?,
                control: b("control")?,
                ring,
                extent: b("extent")?,
                next_extents,
                next_extent_count,
                layer_count: b("layer_count")?,
                incoming_dir: vec![Range::default(); buckets],
                prev_dir: vec![Range::default(); buckets],
                curr_dir,
                descriptors: vec![BucketJob::default(); slots],
                spans: vec![JobSpan::default(); slots],
                dense_results: vec![Extent::default(); slots],
                front,
                next: Vec::with_capacity(2),
                collective_send: b("collective_send")?,
                collective_recv: b("collective_recv")?,
                shared_memory,
                owned_memory,
            };
            #[cfg(feature = "library-owner")]
            if let Some(pool_bytes) = library_pool_bytes {
                let plane_words = (mgbfs_core::library_memory::CandidateSoaLayout::plan(
                    cfg.layer_capacity.into(),
                )?
                .plane_stride_bytes
                    / 4) as usize;
                // Initial directory was built from the one AoS start key. Rewrite
                // it in-place as SoA before any library view starts borrowing it.
                if current_count != 0 && weighted_target_slots == 0 {
                    for plane in 0..4 {
                        unsafe {
                            check(observed_native!(cudaMemcpyAsync(
                                result.curr.at(plane * plane_words * 4),
                                (&start_hash.0[plane] as *const u32).cast(),
                                4,
                                1,
                                raw,
                            )))?;
                        }
                    }
                    check(observed_native!(unsafe { traced_stream_synchronize(raw) }))?;
                }
                let scratch = Buffer::new(
                    mgbfs_core::library_memory::CandidateSoaLayout::plan(candidates.into())?
                        .allocation_bytes as usize,
                    raw,
                )?;
                let control_transfer = unsafe { ControlTransfer::new(raw)? };
                let mut pool =
                    crate::session_cache::pool_take(pool_bytes).unwrap_or(std::ptr::null_mut());
                if pool.is_null() {
                    check(observed_native!(unsafe {
                        mgbfs_library_pool_create_v1(
                            pool_bytes,
                            cfg.untouched_vram_reserve,
                            &mut pool,
                        )
                    }))?;
                }
                let per_shard = cfg.buckets / cfg.shards;
                let capacity = u32::try_from(
                    (u64::from(per_shard) * u64::from(cfg.bucket_capacity))
                        .min(cfg.layer_capacity.into()),
                )
                .map_err(|_| "LIBRARY_SHARD_CAPACITY")?;
                let mut library = LibraryOwnerStorage {
                    control_transfer,
                    shards: Vec::with_capacity(cfg.shards as usize),
                    scratch,
                    previous: vec![0..0; cfg.shards as usize],
                    current: Vec::with_capacity(cfg.shards as usize),
                    capacity,
                    plane_words,
                    epoch: 0,
                    closed: false,
                    pool,
                    cuco_workspace: std::ptr::null_mut(),
                    rank: std::ptr::null_mut(),
                    weighted_ranks: Vec::new(),
                    rank_mode: matches!(library_options, Some((_, ReferenceOwner::CucoRank))),
                    rank_accepted: std::ptr::null(),
                    logical_owner: cfg
                        .logical_owner_to_rank
                        .iter()
                        .position(|&r| r == cfg.rank)
                        .ok_or("OWNER_MAP")? as u32,
                };
                if matches!(library_options, Some((_, ReferenceOwner::CucoIndexed))) {
                    check(observed_native!(unsafe {
                        mgbfs_library_cuco_workspace_create_v1(
                            candidates,
                            raw,
                            &mut library.cuco_workspace,
                        )
                    }))?;
                }
                for directories in result.curr_dir.chunks(per_shard as usize) {
                    let first = directories[0].begin as u32;
                    let last = directories.last().unwrap();
                    library
                        .current
                        .push(first..(last.begin + last.count) as u32);
                }
                if weighted_target_slots != 0 {
                    if !library.rank_mode {
                        return Err("WEIGHTED_REQUIRES_CUCO_RANK".into());
                    }
                    library
                        .weighted_ranks
                        .try_reserve_exact(weighted_target_slots as usize)
                        .map_err(|_| "WEIGHTED_LIBRARY_HOST_CAPACITY")?;
                    let capacities = vec![capacity; cfg.shards as usize];
                    // Install the owner before fallible target creation so startup
                    // group failure unwinds all completed handles and the fixed pool.
                    result.library_owner = Some(library);
                    let library = result
                        .library_owner
                        .as_mut()
                        .ok_or("LIBRARY_OWNER_MISSING")?;
                    for _ in 0..weighted_target_slots {
                        let mut handle = std::ptr::null_mut();
                        check(observed_native!(unsafe {
                            mgbfs_library_rank_create_weighted_cuco_v1(
                                capacities.as_ptr(),
                                cfg.shards,
                                candidates,
                                library.logical_owner,
                                cfg.world,
                                cfg.layer_capacity,
                                raw,
                                &mut handle,
                            )
                        }))?;
                        if handle.is_null() {
                            return Err("WEIGHTED_LIBRARY_CREATE_NULL".into());
                        }
                        library.weighted_ranks.push(handle);
                    }
                } else if library.rank_mode {
                    library.rank = unsafe {
                        create_rank_owner(
                            &library,
                            &result.prev,
                            &result.curr,
                            cfg.shards,
                            candidates,
                            cfg.world,
                            raw,
                        )?
                    };
                    result.library_owner = Some(library);
                } else {
                    for shard in 0..cfg.shards as usize {
                        unsafe {
                            library.shards.push(LibraryShard::new_window_with_workspace(
                                history_view(&result.prev, plane_words, &library.previous[shard]),
                                history_view(&result.curr, plane_words, &library.current[shard]),
                                capacity,
                                if matches!(library_options, Some((_, ReferenceOwner::CucoIndexed)))
                                {
                                    Some(candidates)
                                } else {
                                    None
                                },
                                library.cuco_workspace,
                                raw,
                            )?);
                        }
                    }
                    result.library_owner = Some(library);
                }
            }
            #[cfg(debug_assertions)]
            if std::env::var("MGBFS_TEST_OWNER_CAPACITY_RANK")
                .ok()
                .and_then(|rank| rank.parse::<u32>().ok())
                == Some(result.cfg.rank)
            {
                // This reservation limit is a captured launch argument.
                result.cfg.layer_capacity = result.cfg.layer_capacity.min(2);
            }
            result.prepare_owner_graph_replay(raw)?;
            Ok(result)
        })();
        let group_failed = match setup_failure_vote(
            comm.0,
            raw,
            &setup_send,
            &setup_recv,
            local_result.is_err(),
            startup_cancel.as_deref(),
        ) {
            Ok(failed) => failed,
            Err(error) => {
                // Notify peers before dropping any resources held by local_result.
                startup_report.publish();
                return Err(local_result.err().unwrap_or(error));
            }
        };
        if group_failed {
            startup_report.publish();
            return Err(local_result
                .err()
                .unwrap_or_else(|| "REMOTE_CONSTRUCTOR_FATAL".into()));
        }
        let mut result = local_result?;
        result.stream = stream;
        result.comm = comm;
        result.comm.1 = false;
        #[cfg(debug_assertions)]
        if std::env::var("MGBFS_TEST_CONSTRUCTOR_LATE_FAULT_RANK")
            .ok()
            .and_then(|rank| rank.parse::<u32>().ok())
            == Some(result.cfg.rank)
        {
            startup_report.publish();
            return Err("TEST_INJECTED_CONSTRUCTOR_LATE_ERROR".into());
        }
        if let Some(token) = startup_cancel {
            result.set_cancel_token(token).map_err(|error| {
                startup_report.publish();
                error
            })?;
        }
        startup_report.disarm();
        #[cfg(debug_assertions)]
        if std::env::var("MGBFS_TEST_OWNER_CAPACITY_RANK")
            .ok()
            .and_then(|rank| rank.parse::<u32>().ok())
            == Some(result.cfg.rank)
        {
            // Test the real device reservation limit after common bootstrap
            // and preallocation. No environment lookup in the batch hot path.
            result.cfg.layer_capacity = result.cfg.layer_capacity.min(2);
            eprintln!(
                "MGBFS_TEST_CAPACITY_ARMED rank={} layer_capacity={}",
                result.cfg.rank, result.cfg.layer_capacity
            );
        }
        Ok(result)
    }
}
