//! Joint admission, allocation and seed publication for implicit, CSR and path arenas.
use super::*;

enum ArenaInput<'a> {
    Implicit(&'a GraphDefinitionV2),
    Csr {
        shard: CsrShard,
        root: u64,
        sender_filter: CsrSenderFilter,
    },
}

impl SegmentedDistributedBfs {
    pub(crate) fn new_csr(
        shard: CsrShard,
        owner_ends: &[u64],
        root: u64,
        device: u32,
        rank: u32,
        plan: Plan,
        id: &[u8; 128],
        packet_job_token: PacketJobToken,
        sender_filter: CsrSenderFilter,
        ready: &crate::segmented_host_ready::HostAgreement,
    ) -> Result<Self> {
        let capture = crate::session_cache::enabled()
            .then(crate::session_cache::CsrConstructionCapture::start)
            .transpose()?;
        let mut bfs = Self::new_arena_input(
            ArenaInput::Csr {
                shard,
                root,
                sender_filter,
            },
            device,
            rank,
            plan,
            id,
            Some(packet_job_token),
            0,
            64,
            None,
            ready,
            ArenaPurpose::Traversal,
            None,
            RootSpec::Single,
            false,
            None,
            None,
            Some(owner_ends),
        )?;
        let construction_peak = capture
            .map(crate::session_cache::CsrConstructionCapture::finish)
            .transpose()
            .map(Option::flatten);
        // All mandatory graph, frontier and transport allocations are live.
        // Each rank may keep a different CSR tier without changing the owner map.
        let local_claim_supported = bfs.capacity_limit.is_none()
            && bfs
                .bitmap
                .as_ref()
                .and_then(|bitmap| bitmap.dense.as_ref())
                .is_some_and(|dense| !dense.colored());
        let configured = bfs
            .packet
            .as_mut()
            .ok_or_else(|| "CSR_PACKET_PRODUCER_MISSING".to_owned())
            .and_then(|packet| {
                packet.record_csr_construction(construction_peak?);
                packet.configure_csr_adjacency(
                    device as i32,
                    bfs.reserve_bytes,
                    local_claim_supported,
                )
            });
        ready.agree("csr-adjacency", &configured, None)?;
        configured?;
        Ok(bfs)
    }

    pub fn new(
        g: &GraphDefinitionV2,
        device: u32,
        rank: u32,
        p: Plan,
        id: &[u8; 128],
        packet_job_token: Option<PacketJobToken>,
        seed: u64,
        bits: u32,
        cuts: Option<&[u64]>,
        ready: &crate::segmented_host_ready::HostAgreement,
        path: bool,
        archive_output: Option<&Path>,
        owner_weights: Option<&[u64]>,
        weighted_dense_owner_ends: Option<&[u64]>,
    ) -> Result<Self> {
        let purpose = if path {
            ArenaPurpose::Nearest
        } else {
            ArenaPurpose::Traversal
        };
        Self::new_arena(
            g,
            device,
            rank,
            p,
            id,
            packet_job_token,
            seed,
            bits,
            cuts,
            ready,
            purpose,
            archive_output,
            RootSpec::Single,
            false,
            None,
            owner_weights,
            weighted_dense_owner_ends,
        )
    }
    pub(crate) fn new_paired(
        graph: &GraphDefinitionV2,
        inverse: &GraphDefinitionV2,
        targets: &[Vec<i64>],
        device: u32,
        rank: u32,
        plan: Plan,
        id: &[u8; 128],
        packet_job_token: Option<PacketJobToken>,
        seed: u64,
        bits: u32,
        cuts: Option<&[u64]>,
        ready: &crate::segmented_host_ready::HostAgreement,
    ) -> Result<(Self, Self)> {
        Self::new_path_pair(
            graph,
            inverse,
            targets,
            device,
            rank,
            plan,
            id,
            packet_job_token,
            seed,
            bits,
            cuts,
            ready,
            ArenaPurpose::Nearest,
        )
    }
    pub(super) fn new_path_pair(
        graph: &GraphDefinitionV2,
        inverse: &GraphDefinitionV2,
        targets: &[Vec<i64>],
        device: u32,
        rank: u32,
        plan: Plan,
        id: &[u8; 128],
        packet_job_token: Option<PacketJobToken>,
        seed: u64,
        bits: u32,
        cuts: Option<&[u64]>,
        ready: &crate::segmented_host_ready::HostAgreement,
        purpose: ArenaPurpose,
    ) -> Result<(Self, Self)> {
        let uniform;
        let cuts = match cuts {
            Some(cuts) => cuts,
            None => {
                uniform =
                    crate::segmented_history::weighted_owner_cuts(&vec![1; plan.world as usize])
                        .map_err(str::to_owned)?;
                &uniform
            }
        };
        let forward = Self::new_arena(
            graph,
            device,
            rank,
            plan.clone(),
            id,
            packet_job_token,
            seed,
            bits,
            Some(cuts),
            ready,
            purpose,
            None,
            RootSpec::Single,
            true,
            None,
            None,
            None,
        )?;
        let cuts = forward.admitted_owner_cuts.as_deref().unwrap_or(cuts);
        let reverse = Self::new_arena(
            inverse,
            device,
            rank,
            plan,
            id,
            packet_job_token,
            seed,
            bits,
            Some(cuts),
            &ready.reverse(),
            purpose,
            None,
            RootSpec::Targets(targets),
            true,
            Some(&forward),
            None,
            None,
        )?;
        Ok((forward, reverse))
    }
    pub(super) fn new_arena(
        g: &GraphDefinitionV2,
        device: u32,
        rank: u32,
        p: Plan,
        id: &[u8; 128],
        packet_job_token: Option<PacketJobToken>,
        seed: u64,
        bits: u32,
        cuts: Option<&[u64]>,
        ready: &crate::segmented_host_ready::HostAgreement,
        purpose: ArenaPurpose,
        archive_output: Option<&Path>,
        roots: RootSpec<'_>,
        paired: bool,
        primary: Option<&Self>,
        owner_weights: Option<&[u64]>,
        weighted_dense_owner_ends: Option<&[u64]>,
    ) -> Result<Self> {
        Self::new_arena_input(
            ArenaInput::Implicit(g),
            device,
            rank,
            p,
            id,
            packet_job_token,
            seed,
            bits,
            cuts,
            ready,
            purpose,
            archive_output,
            roots,
            paired,
            primary,
            owner_weights,
            weighted_dense_owner_ends,
        )
    }

    fn new_arena_input(
        input: ArenaInput<'_>,
        device: u32,
        rank: u32,
        p: Plan,
        id: &[u8; 128],
        packet_job_token: Option<PacketJobToken>,
        seed: u64,
        bits: u32,
        cuts: Option<&[u64]>,
        ready: &crate::segmented_host_ready::HostAgreement,
        purpose: ArenaPurpose,
        archive_output: Option<&Path>,
        roots: RootSpec<'_>,
        paired: bool,
        primary: Option<&Self>,
        owner_weights: Option<&[u64]>,
        weighted_dense_owner_ends: Option<&[u64]>,
    ) -> Result<Self> {
        let save_all_states = archive_output.is_some();
        let (g, csr_shard, csr_root, csr_sender_filter) = match input {
            ArenaInput::Implicit(graph) => (Some(graph), None, None, CsrSenderFilter::Off),
            ArenaInput::Csr {
                shard,
                root,
                sender_filter,
            } => (None, Some(shard), Some(root), sender_filter),
        };
        let csr = csr_shard.as_ref().map(CsrShard::spec);
        let local_csr = csr.is_some() && p.world == 1;
        let graph = || g.ok_or("SEGMENTED_IMPLICIT_ACTION_REQUIRED".to_owned());
        let action_option = |name: &str| {
            if csr.is_some() {
                Err(std::env::VarError::NotPresent)
            } else {
                std::env::var(name)
            }
        };
        let path = purpose == ArenaPurpose::Nearest;
        let window = purpose == ArenaPurpose::Window;
        let route_provenance = purpose != ArenaPurpose::Traversal;
        let terminal_samples = if route_provenance || csr.is_some() {
            TerminalSamples::Omitted
        } else {
            TerminalSamples::SignedVectors
        };
        let target_roots = matches!(roots, RootSpec::Targets(_));
        let parent_host_limit = if path {
            super::path_parent_host_limit()?
        } else {
            0
        };
        let metadata_bytes = if path && parent_host_limit == 0 {
            PATH_PARENT_BYTES
        } else {
            0
        };
        let requested_path_cuts = if route_provenance {
            cuts.map(<[u64]>::to_vec)
        } else {
            None
        };
        let pinned_owner_cuts = cuts.filter(|_| owner_weights.is_some());
        let mut packed_host: Result<_> = match g {
            Some(graph) => {
                crate::permutation_bitmap::PackedAffine::from_env(graph).map_err(str::to_owned)
            }
            None => Ok(None),
        };
        let packed_history_proof=std::cell::Cell::new(None);
        let mut config: Result<_> = (|| {
            p.validate(packed_host.as_ref().map_err(Clone::clone)?.as_ref().map_or(g.map_or(1, |graph| graph.generator_count() as u32),|codec|codec.route_generators()))?;
            if let Some(g) = g {
                g.validate()?;
            }
            let packed = packed_host.as_ref().map_err(Clone::clone)?;
            if packed.is_some() != p.resident_state.is_some() {
                return Err("AFFINE_PACKED_RESIDENT_IDENTITY".into());
            }
            if let Some(codec) = packed {
                let spec = p
                    .resident_state
                    .as_ref()
                    .ok_or("AFFINE_PACKED_RESIDENT_IDENTITY")?;
                if route_provenance
                    || csr.is_some()
                    || p.state_bytes != 1
                    || p.elements != codec.key_bytes
                    || spec.source_elements != codec.output_elements
                    || spec.key_bytes != codec.key_bytes
                    || spec.program_digest != codec.digest
                    || spec.route_labels != codec.route_labels
                    || spec.codec != "affine-packed-v1"
                    || p.generator_bytes < codec.generator_bytes().map_err(str::to_owned)?
                    || (p.world == 1 && p.shards != 1)
                    || (p.world > 1 && !p.compact_transport)
                    || !affine_packed::ready()
                    || (!p.packed_candidates()&&!affine_packed::wide_ready())
                {
                    return Err("AFFINE_PACKED_RESIDENT_IDENTITY".into());
                }
            }
            if csr.is_some()
                && (p.world > 128
                    || p.shards != 1
                    || p.elements != 1
                    || p.state_bytes != 8
                    || p.history_layers != 1
                    || p.compact_transport != (p.world > 1)
                    || p.dense_local_direct_rank != local_csr)
            {
                return Err("SEGMENTED_CSR_ARENA_SHAPE".into());
            }
            if local_csr && !explicit_csr_local_abi_ready() {
                return Err("SEGMENTED_CSR_LOCAL_NATIVE_ABI_MISSING".into());
            }
            if csr.is_some() && !local_csr && !explicit_csr_abi_ready() {
                return Err("SEGMENTED_CSR_NATIVE_ABI_MISSING".into());
            }
            if unsafe { mgbfs_segmented_abi_version() } != 3 {
                return Err("SEGMENTED_ABI_MISMATCH: expected 3".into());
            }
            let mut p = p;
            // Invalid values still participate in rank agreement so that one invalid
            // rank cannot leave its peers waiting inside the first data exchange.
            let strategy_code = match (csr.is_some(), std::env::var("MGBFS_SEGMENT_STRATEGY")) {
                (false, Ok(v)) => SegmentStrategy::parse(Some(&v))
                    .map(|v| v.code())
                    .unwrap_or(3),
                (false, Err(std::env::VarError::NotUnicode(_))) => 3,
                _ => SegmentStrategy::Atomic.code(),
            };
            let recovery_code = match std::env::var("MGBFS_SEGMENT_BATCH_RECOVERY") {
                Err(std::env::VarError::NotPresent) => u64::from(p.compact_transport),
                Ok(v) if v == "0" => 0,
                Ok(v) if v == "1" => 1,
                _ => 2,
            };
            let bitmap_mode =
                csr.is_some() || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1");
            if packed.is_some() && (bitmap_mode || strategy_code != SegmentStrategy::Batch.code()) {
                return Err("AFFINE_PACKED_REQUIRES_SEGMENTED_BATCH_TRAVERSAL".into());
            }
            if packed.is_some()
                && (p.dense_local_direct_rank
                    || std::env::var("MGBFS_SEGMENT_WIDE_SENDER_FILTER")
                        .is_ok_and(|value| value != "0")
                    || packet::generation_transfer_cap() != 0)
            {
                return Err("AFFINE_PACKED_UNSUPPORTED_CONTROL".into());
            }
            if target_roots && !route_provenance {
                return Err("SEGMENTED_PATH_ROOT_LAYOUT".into());
            }
            if route_provenance
                && (bitmap_mode
                    || strategy_code != SegmentStrategy::Batch.code()
                    || p.packed_candidates()
                    || p.history_layers != 1
                    || !p.compact_transport
                    || std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() == Ok("1"))
            {
                return Err("SEGMENTED_PATH_OWNER_LAYOUT".into());
            }
            if window
                && (p.world < 2
                    || p.compact_packet_slots != 3
                    || p.compact_receive_slots != 3
                    || !WindowState::abi_ready())
            {
                return Err("SEGMENTED_WINDOW_REQUIRES_RAW_CAROUSEL_AND_LINEAGE_ABI".into());
            }
            let pack4_requested = match (csr.is_some(), std::env::var("MGBFS_SEGMENT_PACK4")) {
                (true, _) | (false, Err(std::env::VarError::NotPresent)) => false,
                (false, Ok(v)) if v == "0" => false,
                (false, Ok(v)) if v == "1" => true,
                _ => return Err("BITMAP_PACK4_INVALID".into()),
            };
            let pack4 = if pack4_requested {
                if !bitmap_mode {
                    return Err("BITMAP_PACK4_REQUIRES_BITMAP".into());
                }
                if strategy_code != SegmentStrategy::Atomic.code() {
                    return Err("BITMAP_PACK4_STRATEGY_UNSUPPORTED".into());
                }
                let dictionary =
                    BitmapPack4Dictionary::from_root(&graph()?.start).map_err(str::to_owned)?;
                let fns = unsafe { Pack4Fns::load() }.ok_or("BITMAP_PACK4_NATIVE_ABI_MISSING")?;
                Some(Pack4State { dictionary, fns })
            } else {
                None
            };
            let page_code = if !bitmap_mode || csr.is_some() {
                0
            } else {
                match std::env::var("MGBFS_SEGMENT_BITMAP_OWNER_PAGE") {
                    Err(std::env::VarError::NotPresent) => 0u64,
                    Ok(v) if v == "0" => 0,
                    Ok(v) => match v.parse::<u32>() {
                        Ok(page) if page.is_power_of_two() && page <= (1 << 20) => {
                            u64::from(page.trailing_zeros() + 1)
                        }
                        _ => 63,
                    },
                    Err(std::env::VarError::NotUnicode(_)) => 63,
                }
            };
            let page_setter = crate::segmented_strategy::bitmap_owner_page_setter();
            let bitmap_orbit_abi =
                bitmap_mode && crate::segmented_strategy::bitmap_orbit_abi_ready();
            let immutable_routes =
                if bitmap_mode && crate::segmented_strategy::bitmap_immutable_abi_ready() {
                    unsafe { BitmapRouteFns::load() }
                } else {
                    None
                };
            let affine_adapter = AffineRank::requested()?;
            let affine_layout = AffineRank::requested_layout()?;
            // Use one snapshot for the layout proof and the actual wire protocol.
            let mixed_rank_interval =
                match action_option("MGBFS_SEGMENT_DENSE_MIXED_INTERVAL").as_deref() {
                    Err(std::env::VarError::NotPresent) | Ok("0") => false,
                    Ok("1") => true,
                    _ => return Err("BITMAP_MIXED_INTERVAL_OPTION_INVALID".into()),
                };
            let affine_binary = AffineRank::binary_requested()?;
            let affine_sparse = AffineRank::sparse_requested()?;
            let residue_span = affine_adapter == Some("matrix-residue-span");
            let quadratic = affine_adapter == Some("matrix-quadratic");
            if quadratic && !crate::segmented_strategy::bitmap_dense_matrix_quadratic_abi_ready() {
                return Err("BITMAP_MATRIX_QUADRATIC_NATIVE_ABI_MISSING".into());
            }
            let residue = affine_adapter == Some("matrix-residue") || residue_span || quadratic;
            if residue {
                if residue_span
                    && !crate::segmented_strategy::bitmap_dense_matrix_residue_span_abi_ready()
                {
                    return Err("BITMAP_MATRIX_RESIDUE_SPAN_NATIVE_ABI_MISSING".into());
                }
                if !crate::segmented_strategy::bitmap_dense_matrix_residue_abi_ready() {
                    return Err("BITMAP_MATRIX_RESIDUE_NATIVE_ABI_MISSING".into());
                }
                if affine_layout.is_some()
                    || affine_binary
                    || affine_sparse
                    || packed.is_some()
                    || dense::adaptive_owner_swap()
                    || !dense::owner_swap_depths().is_empty()
                    || packet::generation_transfer_cap() != 0
                    || !matches!(
                        action_option("MGBFS_DENSE_XOR_PULL").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                    || !matches!(
                        action_option("MGBFS_DENSE_COLOR_BITS").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("3")
                    )
                    || !matches!(
                        action_option("MGBFS_SEGMENT_DENSE_RANK_PREFILTER").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                {
                    return Err("BITMAP_MATRIX_RESIDUE_REQUIRES_DIRECT_PUSH".into());
                }
            }
            let affine_program = AffineRank::program_mode(
                std::env::var_os("MGBFS_DENSE_AFFINE_PROGRAM").as_deref(),
                affine_binary,
                affine_sparse,
            )?;
            if affine_sparse && affine_adapter.is_none() {
                return Err("BITMAP_AFFINE_SPARSE_REQUIRES_AFFINE_CODEC".into());
            }
            if affine_binary && affine_adapter.is_none() {
                return Err("BITMAP_AFFINE_BINARY_REQUIRES_AFFINE_CODEC".into());
            }
            if affine_layout.is_some() && affine_adapter.is_none() {
                return Err("BITMAP_AFFINE_LAYOUT_REQUIRES_AFFINE_CODEC".into());
            }
            let affine_code = match affine_adapter {
                None => 0u64,
                Some("matrix" | "matrix-residue" | "matrix-residue-span") => 1,
                Some("matrix-structural" | "matrix-quadratic") => 1,
                Some("cyclic") => 2,
                Some("permutation") => 3,
                _ => unreachable!(),
            };
            let strategy_advertisement = strategy_code
                | (u64::from(crate::segmented_strategy::batch_abi_ready()) << 8)
                | (recovery_code << 9)
                | (page_code << 11)
                | (u64::from(page_setter.is_some()) << 17)
                | (u64::from(bitmap_mode) << 18)
                | (u64::from(bitmap_orbit_abi) << 19)
                | (u64::from(crate::segmented_strategy::warp_safe_abi_ready()) << 20)
                | (u64::from(immutable_routes.is_some()) << 21)
                | (u64::from(std::env::var("MGBFS_DENSE_CYCLIC_PHASE").as_deref() == Ok("1"))
                    << 22)
                | (u64::from(std::env::var("MGBFS_DENSE_PRIME_PHASE_SPAN").as_deref() == Ok("1"))
                    << 23)
                | (affine_code << 24)
                | (u64::from(affine_layout.is_some()) << 26)
                // Bits 27 and 30 together identify the quadratic residue decoder.
                | (u64::from(affine_adapter == Some("matrix-structural") || quadratic) << 27)
                | (u64::from(affine_binary) << 28)
                | (u64::from(affine_sparse) << 29)
                | (u64::from(residue) << 30)
                | (u64::from(residue_span) << 31);
            let compact_positions =
                !bitmap_mode && std::env::var("MGBFS_SEGMENT_COMPACT_POS").as_deref() == Ok("1");
            let dense_fns = match (
                csr.is_some(),
                std::env::var("MGBFS_BITMAP_FRONTIER").as_deref(),
            ) {
                (false, Err(std::env::VarError::NotPresent) | Ok("queue")) => None,
                (true, _) | (false, Ok("dense"))
                    if bitmap_mode && strategy_code == SegmentStrategy::Atomic.code() =>
                {
                    if let Some(codec) = pack4 {
                        let symbols =
                            &codec.dictionary.symbols[..codec.dictionary.distinct as usize];
                        if p.elements > 16 || !symbols.iter().copied().eq(0..symbols.len() as i64) {
                            return Err("DENSE_BITMAP_PACK4_REQUIRES_NIBBLE_ORDINALS".into());
                        }
                    }
                    Some(DenseFns::load().ok_or("DENSE_BITMAP_NATIVE_ABI_MISSING")?)
                }
                (_, Ok("dense")) => return Err("DENSE_BITMAP_REQUIRES_ATOMIC_BITMAP".into()),
                _ => return Err("BITMAP_FRONTIER_INVALID".into()),
            };
            let local_rank = p.dense_local_direct_rank;
            if local_rank
                && (p.world != 1
                    || route_provenance
                    || dense_fns.is_none()
                    || matches!(
                        action_option("MGBFS_SEGMENT_DENSE_RANK_PREFILTER").as_deref(),
                        Ok("1" | "auto")
                    ))
            {
                return Err("DENSE_LOCAL_DIRECT_RANK_REQUIRES_SINGLE_RANK_DENSE".into());
            }
            let local_pull_mode = if local_rank {
                action_option("MGBFS_DENSE_XOR_PULL").ok()
            } else {
                None
            };
            if matches!(
                local_pull_mode.as_deref(),
                Some("1" | "auto" | "mixed" | "mixed-density" | "mixed-auto")
            ) && (p.shards != 1
                || save_all_states
                || std::env::var("MGBFS_DENSE_COLOR_BITS").as_deref() == Ok("2")
                || dense::adaptive_owner_swap()
                || !dense::owner_swap_depths().is_empty()
                || packet::generation_transfer_cap() != 0)
            {
                return Err("DENSE_LOCAL_DIRECT_PULL_REQUIRES_SINGLE_SHARD_TRAVERSAL".into());
            }
            let bitmap_banks = if dense_fns.is_some() {
                2
            } else if bitmap_mode {
                match std::env::var("MGBFS_BITMAP_BANKS").as_deref() {
                    Ok("2") => 2,
                    Ok("3") | Err(_) => 3,
                    _ => return Err("BITMAP_BANK_COUNT".into()),
                }
            } else {
                3
            };
            let mut matrix_bitmap = None;
            let affine_bitmap = if let Some(adapter) = affine_adapter {
                if !bitmap_mode
                    || dense_fns.is_none()
                    || csr.is_some()
                    || !bitmap_orbit_abi
                    || pack4.is_some()
                    || p.state_bytes != 8
                {
                    return Err("BITMAP_AFFINE_REQUIRES_DENSE_EXACT_STATE_LAYOUT".into());
                }
                if !crate::segmented_strategy::bitmap_dense_affine_coordinates_abi_ready() {
                    return Err("BITMAP_AFFINE_NATIVE_ABI_MISSING".into());
                }
                if adapter == "matrix-structural"
                    && !crate::segmented_strategy::bitmap_dense_matrix_structural_abi_ready()
                {
                    return Err("BITMAP_MATRIX_STRUCTURAL_NATIVE_ABI_MISSING".into());
                }
                if (residue || matches!(adapter, "matrix" | "matrix-structural"))
                    && !p.compact_transport
                    && !local_rank
                {
                    // The legacy unbatched bitmap router accepts only permutations.
                    return Err("BITMAP_AFFINE_MATRIX_REQUIRES_COMPACT_OR_LOCAL_RANK".into());
                }
                let mut affine = AffineRank::compile(graph()?, adapter)?;
                if residue && (affine.size() < 2 || u64::from(p.world) > affine.size()) {
                    return Err("BITMAP_MATRIX_RESIDUE_DOMAIN_GEOMETRY".into());
                }
                if let Some(layout) = affine_layout.as_deref() {
                    if !crate::segmented_strategy::bitmap_dense_affine_layout_abi_ready() {
                        return Err("BITMAP_AFFINE_LAYOUT_NATIVE_ABI_MISSING".into());
                    }
                    affine = affine.with_route_layout(layout, p.world, mixed_rank_interval)?;
                }
                if affine.rank(&graph()?.start)? != 0 {
                    return Err("BITMAP_AFFINE_ORIGIN_PROOF".into());
                }
                Some(affine)
            } else {
                None
            };
            let affine_binary_program = if affine_binary {
                if !crate::segmented_strategy::bitmap_dense_affine_binary_abi_ready() {
                    return Err("BITMAP_AFFINE_BINARY_NATIVE_ABI_MISSING".into());
                }
                Some(
                    affine_bitmap
                        .as_ref()
                        .ok_or("BITMAP_AFFINE_BINARY_REQUIRES_AFFINE_CODEC")?
                        .compile_binary(affine_program)?,
                )
            } else {
                None
            };
            let affine_sparse_program = if affine_sparse {
                if !crate::segmented_strategy::bitmap_dense_affine_sparse_abi_ready() {
                    return Err("BITMAP_AFFINE_SPARSE_NATIVE_ABI_MISSING".into());
                }
                if std::env::var("MGBFS_DENSE_XOR_PULL_GROUPED").as_deref() == Ok("1") {
                    return Err("BITMAP_AFFINE_SPARSE_GROUPED_PULL_UNSUPPORTED".into());
                }
                if matches!(
                    action_option("MGBFS_DENSE_XOR_PULL").as_deref(),
                    Ok("1" | "auto" | "mixed" | "mixed-density" | "mixed-auto")
                ) {
                    return Err("BITMAP_AFFINE_SPARSE_PULL_UNSUPPORTED".into());
                }
                Some(
                    affine_bitmap
                        .as_ref()
                        .ok_or("BITMAP_AFFINE_SPARSE_REQUIRES_AFFINE_CODEC")?
                        .compile_sparse(affine_program)?,
                )
            } else {
                None
            };
            if bitmap_mode {
                if affine_bitmap.is_none()
                    && csr.is_none()
                    && !matches!(
                        &graph()?.action,
                        mgbfs_core::graph_definition::GraphAction::Permutation { .. }
                    )
                {
                    if dense_fns.is_none()
                        || pack4.is_some()
                        || !bitmap_orbit_abi
                        || p.state_bytes != 8
                        || !crate::segmented_strategy::bitmap_dense_binary_matrix_abi_ready()
                        || std::env::var("MGBFS_DENSE_PRODUCT_RANK").as_deref() != Ok("1")
                        || std::env::var("MGBFS_DENSE_XOR_SPAN").as_deref() == Ok("0")
                    {
                        return Err("BITMAP_MATRIX_REQUIRES_BINARY_DENSE_RANK_ABI".into());
                    }
                    if p.elements > 64
                        && !crate::segmented_strategy::bitmap_dense_binary_matrix_wide_abi_ready()
                    {
                        return Err("BITMAP_MATRIX_REQUIRES_WIDE_BINARY_DENSE_RANK_ABI".into());
                    }
                    matrix_bitmap = Some(
                        BinaryMatrixRank::compile(graph()?).ok_or("BITMAP_MATRIX_AFFINE_PROOF")?,
                    );
                }
                if cuts.is_some() {
                    return Err("BITMAP_CUSTOM_OWNER_CUTS_UNSUPPORTED".into());
                }
                p.history_layers = 3;
            }
            if let Ok(v) = std::env::var("MGBFS_SEGMENT_QUEUE_CAP") {
                let n = v.parse::<u32>().map_err(|_| "SEGMENTED_QUEUE_CAP")?;
                if n == 0 {
                    return Err("SEGMENTED_QUEUE_CAP".into());
                }
                p.queue_capacity = p.queue_capacity.min(n);
            }
            if let Ok(v) = std::env::var("MGBFS_SEGMENT_TEST_QUEUE_CAP") {
                let n = v.parse::<u32>().map_err(|_| "SEGMENTED_TEST_QUEUE_CAP")?;
                if n == 0 || n > p.queue_capacity {
                    return Err("SEGMENTED_TEST_QUEUE_CAP".into());
                }
                p.queue_capacity = n;
            }
            if p.history_algorithm != "HASH"
                || p.sort_candidates
                || p.parent_transport
                || p.generator_backend != "cuda"
            {
                return Err("SEGMENTED_UNSUPPORTED_PROFILE".into());
            }
            if rank >= p.world
                || bits > 64
                || g.is_some_and(|graph| p.source_elements() as usize != graph.start.len())
            {
                return Err("SEGMENTED_PLAN_SHAPE".into());
            }
            let mut cold = if csr.is_some() {
                None
            } else {
                ColdHistorySpec::from_env(rank, p.world)?
            };
            if let Some(spec) = &mut cold {
                if route_provenance
                    || bitmap_mode
                    || p.compact_transport
                    || strategy_code != SegmentStrategy::Batch.code()
                    || std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() != Ok("1")
                    || std::env::var("MGBFS_SEGMENT_TEST_RECTANGULAR").as_deref() == Ok("1")
                {
                    return Err("EXACT_HISTORY_REQUIRES_BATCH_EXACT_TRAVERSAL".into());
                }
                if let Some(output) = archive_output.filter(|_| spec.is_tmpfs()) {
                    spec.admit_split_archive(output, p.world)?;
                }
                p.history_layers = 3;
            }
            if cold.is_none() && !bitmap_mode && p.history_layers == 3 {
                // Revalidate the same proof on this rank before it can
                // retire a history bank. No coordinator claim is trusted.
                let reversible=if let Some(codec)=packed {
                    if std::env::var("MGBFS_SEGMENT_FULL_HISTORY").as_deref()==Ok("1"){
                        return Err("AFFINE_PACKED_FULL_HISTORY_PLAN_MISMATCH".into());
                    }
                    let proof=codec.rolling_history_proof(graph()?)?;
                    packed_history_proof.set(proof);
                    proof.is_some()
                }else{graph()?.inverse_closed()?};
                if !reversible {
                    return Err("SEGMENTED_ROLLING_REQUIRES_INVERSE_CLOSED".into());
                }
            }
            if let Some(c) = cuts {
                if c.len() != p.world as usize + 1
                    || c[0] != 0
                    || c[c.len() - 1] != (1u64 << 32)
                    || c.windows(2).any(|x| x[0] >= x[1])
                {
                    return Err("SEGMENTED_OWNER_CUTS".into());
                }
            }
            let tiny = GenericMemoryPlan::with_storage(p.elements, 1, p.state_bytes)?;
            // Permutations preserve the root alphabet. Encode only a proven domain
            // and keep the entire state for the owner's collision comparison.
            let byte_packet_bits = if packed.is_none() && !route_provenance
                && std::env::var("MGBFS_SEGMENT_PACKET_BINARY").as_deref() == Ok("1")
                && !bitmap_mode
                && p.state_bytes == 1
                && (25..=64).contains(&p.elements)
                && matches!(
                    &graph()?.action,
                    mgbfs_core::graph_definition::GraphAction::Permutation { .. }
                ) {
                let start = &graph()?.start;
                if start.iter().all(|&value| (0..=1).contains(&value)) {
                    Some(1)
                } else if p.elements <= 32 && start.iter().all(|&value| (0..=3).contains(&value)) {
                    Some(2)
                } else {
                    None
                }
            } else {
                None
            };
            let range_base = if !route_provenance
                && std::env::var("MGBFS_SEGMENT_PACKET_RANGE16").as_deref() != Ok("0")
                && !bitmap_mode
                && p.state_bytes == 8
                && matches!(
                    &graph()?.action,
                    mgbfs_core::graph_definition::GraphAction::Permutation { .. }
                ) {
                let start = &graph()?.start;
                let low = *start.iter().min().ok_or("SEGMENTED_PLAN_SHAPE")?;
                let high = *start.iter().max().ok_or("SEGMENTED_PLAN_SHAPE")?;
                (high.abs_diff(low) <= u64::from(u16::MAX)).then_some(low)
            } else {
                None
            };
            let pack4_wire = pack4.is_some()
                && p.elements <= 16
                && p.packed_candidates()
                && graph()?
                    .start
                    .iter()
                    .all(|&value| (0..=15).contains(&value));
            let byte_wire_requested = strategy_code <= SegmentStrategy::Warp.code()
                && match std::env::var("MGBFS_SEGMENT_PACKET_BYTE_DIRECT").as_deref() {
                    Ok("1") => true,
                    Ok("0") => false,
                    _ => byte_packet_bits == Some(1),
                };
            let packet_config = if local_rank {
                Some(PacketConfig::local_rank())
            } else {
                PacketConfig::load(
                    p.world,
                    rank,
                    bitmap_mode,
                    pack4.is_some(),
                    byte_packet_bits,
                    byte_wire_requested,
                    range_base,
                    pack4_wire,
                    packet_job_token,
                )?
            };
            if p.compact_transport && packet_config.is_none() {
                return Err("SEGMENT_PACKET_PLAN_REQUIRES_COMPACT_TRANSPORT".into());
            }
            let exact_loop_free = packet_config.is_none()
                && std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() == Ok("1");
            let loop_free_mode = std::env::var("MGBFS_SEGMENT_LOOP_FREE_ROUTE");
            let wide_filter_mode = std::env::var_os("MGBFS_SEGMENT_WIDE_SENDER_FILTER");
            let delegation_mode = std::env::var_os("MGBFS_SEGMENT_GENERATION_TRANSFER_ROWS");
            let compact_count = packet_config.is_some() && p.compact_transport && !save_all_states;
            let loop_free_eligible = packed.is_none()
                && !route_provenance
                && !bitmap_mode
                && strategy_code == SegmentStrategy::Batch.code();
            let compact_boundary_pair = loop_free_eligible
                && compact_count
                && p.world > 1
                && p.state_bytes == 8
                && loop_free_mode.as_deref() == Ok("1")
                && wide_filter_mode.is_some()
                && delegation_mode
                    .as_deref()
                    .map_or(true, |value| value == "0");
            // Ordinary filter and delegation controls retain their ordinary producer.
            let compact_loop_free = compact_count
                && (compact_boundary_pair
                    || (wide_filter_mode.is_none() && delegation_mode.is_none()));
            let mut loop_free = if loop_free_eligible && (exact_loop_free || compact_loop_free) {
                match loop_free_mode.as_deref() {
                    Ok("0") => None,
                    Ok("1") => LoopFreeRouteSpec::for_repeated_permutation(
                        graph()?,
                        true,
                        compact_loop_free,
                    )?,
                    Ok("auto") | Err(std::env::VarError::NotPresent) => {
                        LoopFreeRouteSpec::for_repeated_permutation(
                            graph()?,
                            false,
                            compact_loop_free,
                        )?
                    }
                    _ => return Err("SEGMENTED_LOOP_FREE_ROUTE_OPTION".into()),
                }
            } else {
                None
            };
            if compact_boundary_pair
                && loop_free
                    .as_ref()
                    .and_then(LoopFreeRouteSpec::moves)
                    .is_none()
            {
                return Err("SEGMENT_COMPACT_BOUNDARY_WIDE_FILTER_REQUIRES_ADJACENT".into());
            }
            if exact_loop_free {
                if let Some(moves) = loop_free.as_ref().and_then(LoopFreeRouteSpec::moves) {
                    // No receiver or shard can get more rows than one source tile emits.
                    p.queue_capacity = p.queue_capacity.min(p.batch.saturating_mul(moves));
                }
            }
            let strategy_advertisement =
                strategy_advertisement | (u64::from(p.queue_capacity) << 32);
            let relative_order = match action_option("MGBFS_SEGMENT_BITMAP_OWNER_ORDER").as_deref()
            {
                Err(std::env::VarError::NotPresent) | Ok("0") => false,
                Ok("1") => {
                    if !bitmap_mode
                        || strategy_code != SegmentStrategy::Atomic.code()
                        || pack4.is_none()
                        || !p.compact_transport
                        || p.world != 2
                        || page_code != 0
                        || !adjacent_transpositions(graph()?)
                    {
                        return Err("BITMAP_OWNER_ORDER_REQUIRES_TWO_RANK_COMPACT_PACK4_ADJACENT_TRANSPOSITIONS".into());
                    }
                    true
                }
                _ => return Err("BITMAP_OWNER_ORDER_INVALID".into()),
            };
            let owner_suffix = match action_option("MGBFS_SEGMENT_BITMAP_OWNER_SUFFIX") {
                Err(std::env::VarError::NotPresent) => None,
                Ok(value) => {
                    let suffix = value
                        .parse::<u32>()
                        .map_err(|_| "BITMAP_OWNER_SUFFIX_INVALID")?;
                    if !crate::segmented_strategy::bitmap_dense_rank_interval_abi_ready() {
                        return Err("BITMAP_OWNER_INTERVAL_NATIVE_ABI_MISSING".into());
                    }
                    if !bitmap_mode
                        || dense_fns.is_none()
                        || strategy_code != SegmentStrategy::Atomic.code()
                        || pack4.is_none()
                        || (!p.compact_transport && !local_rank)
                        || (!local_rank && p.world < 2)
                        || (local_rank && suffix != 0)
                        || page_code != 0
                        || relative_order
                        || p.elements < 2
                        || suffix > p.elements
                    {
                        return Err("BITMAP_OWNER_SUFFIX_REQUIRES_COMPACT_DENSE_PACK4".into());
                    }
                    // Dense Pack4 above already requires at most sixteen
                    // positions and dictionary symbols equal to their ordinals.
                    if !ordinal_permutation(graph()?)
                        && !crate::segmented_strategy::bitmap_dense_multiset_rank_interval_abi_ready(
                        )
                    {
                        return Err("BITMAP_OWNER_MULTISET_INTERVAL_NATIVE_ABI_MISSING".into());
                    }
                    Some(suffix)
                }
                Err(_) => return Err("BITMAP_OWNER_SUFFIX_INVALID".into()),
            };
            let generation_transfer_rows = if csr.is_some() {
                0
            } else {
                packet::generation_transfer_cap()
            };
            let interval_generation_v2 =
                match action_option("MGBFS_SEGMENT_DENSE_MIXED_INTERVAL_GENERATION").as_deref() {
                    Err(std::env::VarError::NotPresent) | Ok("0") => false,
                    Ok("2") if (3..=128).contains(&p.world) && generation_transfer_rows != 0 => {
                        true
                    }
                    Ok("2") => return Err("BITMAP_MIXED_INTERVAL_GENERATION_V2_GEOMETRY".into()),
                    _ => return Err("BITMAP_MIXED_INTERVAL_GENERATION_VERSION".into()),
                };
            if mixed_rank_interval {
                if !crate::segmented_strategy::bitmap_dense_mixed_rank_interval_abi_ready() {
                    return Err("BITMAP_MIXED_INTERVAL_NATIVE_ABI_MISSING".into());
                }
                // V1 is the two-rank policy. V2 uses the existing multi-peer
                // scheduler after same-node agreement.
                let generation_supported = generation_transfer_rows == 0
                    || ((p.world == 2 || interval_generation_v2)
                        && crate::segmented_strategy::bitmap_dense_mixed_interval_generation_abi_ready());
                if !bitmap_mode
                    || dense_fns.is_none()
                    || strategy_code != SegmentStrategy::Atomic.code()
                    || !p.compact_transport
                    || !(2..=128).contains(&p.world)
                    || local_rank
                    || route_provenance
                    || (save_all_states
                        && (action_option("MGBFS_DENSE_COLOR_BITS").as_deref() != Ok("2")
                            || !bitmap_dense_ranked_colors_archive_abi_ready()))
                    || relative_order
                    || owner_suffix.is_some()
                    || page_code != 0
                    || dense::adaptive_owner_swap()
                    || !dense::owner_swap_depths().is_empty()
                    || !generation_supported
                    || !matches!(
                        std::env::var("MGBFS_SEGMENT_DENSE_RANK_PREFILTER").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                    || !matches!(
                        std::env::var("MGBFS_DENSE_XOR_PULL").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                {
                    return Err("BITMAP_MIXED_INTERVAL_REQUIRES_COMPACT_DENSE_MIXED_PUSH".into());
                }
            }
            if interval_generation_v2 && !mixed_rank_interval {
                return Err("BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_MIXED_INTERVAL".into());
            }
            let rank_route_requested = match action_option("MGBFS_DENSE_ADJACENT_RANK").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("auto") => None,
                Ok("0") => Some(false),
                Ok("1") => Some(true),
                _ => return Err("BITMAP_ADJACENT_RANK_INVALID".into()),
            };
            let weighted_requested = csr.is_none()
                && crate::segmented_strategy::bitmap_dense_weighted_interval_requested()?;
            let weighted_action = weighted_requested
                .then(crate::segmented_strategy::bitmap_dense_weighted_action)
                .transpose()?;
            let weighted_generation = weighted_requested && generation_transfer_rows != 0;
            if csr.is_none() && weighted_requested != weighted_dense_owner_ends.is_some() {
                return Err("BITMAP_WEIGHTED_INTERVAL_OWNER_ENDS_REQUIRED".into());
            }
            if let Some(action) = weighted_action {
                if weighted_generation && (p.world != 2 || action != WeightedDenseAction::Mixed) {
                    return Err("BITMAP_WEIGHTED_GENERATION_REQUIRES_TWO_RANK_MIXED_PUSH".into());
                }
                let abi_ready = match action {
                    WeightedDenseAction::Mixed => {
                        crate::segmented_strategy::bitmap_dense_weighted_interval_abi_ready()
                    }
                    WeightedDenseAction::Adjacent => {
                        crate::segmented_strategy::bitmap_dense_weighted_adjacent_abi_ready()
                    }
                    WeightedDenseAction::Ordinal => {
                        crate::segmented_strategy::bitmap_dense_weighted_ordinal_abi_ready()
                    }
                    WeightedDenseAction::Rotation { multiset: false } => {
                        crate::segmented_strategy::bitmap_dense_weighted_rotation_abi_ready()
                    }
                    WeightedDenseAction::Rotation { multiset: true } => {
                        crate::segmented_strategy::bitmap_dense_weighted_rotation_multiset_max_degree() != 0
                    }
                };
                if !abi_ready {
                    return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
                }
                if !bitmap_mode
                    || dense_fns.is_none()
                    || strategy_code != SegmentStrategy::Atomic.code()
                    || !p.compact_transport
                    || !(2..=128).contains(&p.world)
                    || p.shards != 1
                    || local_rank
                    || route_provenance
                    || (save_all_states && !matches!(action, WeightedDenseAction::Rotation { .. }))
                    || cold.is_some()
                    || pack4.is_some()
                    || relative_order
                    || owner_suffix.is_some()
                    || page_code != 0
                    || mixed_rank_interval
                    || owner_weights.is_some()
                    || dense::adaptive_owner_swap()
                    || !dense::owner_swap_depths().is_empty()
                    || std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() != Ok("1")
                    || std::env::var_os("MGBFS_SEGMENT_MAX_RANK_STATES").is_some()
                    || !matches!(
                        std::env::var("MGBFS_DENSE_COLOR_BITS").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("3")
                    )
                    || !matches!(
                        std::env::var("MGBFS_SEGMENT_DENSE_RANK_PREFILTER").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                    || !matches!(
                        std::env::var("MGBFS_DENSE_XOR_PULL").as_deref(),
                        Err(std::env::VarError::NotPresent) | Ok("0")
                    )
                {
                    return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPACT_DENSE_RANK_PUSH".into());
                }
            }
            let mut rank_packet = None;
            let mut weighted_owners = None;
            let mut rotation = None;
            if let Some(spec) = csr {
                let ends = weighted_dense_owner_ends
                    .filter(|ends| ends.len() == p.world as usize)
                    .ok_or("SEGMENTED_CSR_OWNER_ENDS")?;
                let owners = BitmapOwnerIntervals::from_ends(spec.vertex_count, ends.to_vec())?;
                if owners.range(rank)? != (spec.source_begin..spec.source_end)
                    || csr_root.is_some_and(|root| root >= spec.vertex_count)
                {
                    return Err("SEGMENTED_CSR_OWNER_OR_ROOT".into());
                }
                rank_packet = Some(
                    packet_config
                        .and_then(|config| {
                            if local_csr {
                                config.enable_local_csr_ranks()
                            } else {
                                config.enable_csr_ranks(spec.vertex_count, p.world, rank)
                            }
                        })
                        .ok_or("SEGMENTED_CSR_COMPACT_NATIVE_ABI_MISSING")?
                        .configure_csr_rank_wire(&p)?,
                );
                weighted_owners = Some(owners);
            } else if let Some(
                action @ (WeightedDenseAction::Adjacent
                | WeightedDenseAction::Ordinal
                | WeightedDenseAction::Rotation { .. }),
            ) = weighted_action
            {
                let ends = weighted_dense_owner_ends
                    .filter(|ends| ends.len() == p.world as usize)
                    .ok_or("BITMAP_WEIGHTED_INTERVAL_OWNER_ENDS_REQUIRED")?;
                match action {
                    WeightedDenseAction::Rotation { multiset } => {
                        let codec = RotationRank::compile_for_native(graph()?, multiset)?;
                        weighted_owners = Some(BitmapOwnerIntervals::from_orbit_aligned_ends(
                            codec.rings(),
                            codec.phases(),
                            ends.to_vec(),
                        )?);
                        rank_packet = packet_config.and_then(|config| {
                            config.enable_weighted_rotation_ranks(
                                codec.total(),
                                p.world,
                                rank,
                                multiset,
                            )
                        });
                        rotation = Some(codec);
                    }
                    WeightedDenseAction::Ordinal => {
                        let mgbfs_core::graph_definition::GraphAction::Permutation {
                            generators,
                            ..
                        } = &graph()?.action
                        else {
                            return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_PERMUTATIONS".into());
                        };
                        let domain =
                            crate::permutation_bitmap::PositionOrbitDomain::weighted_ordinal(
                                &graph()?.start,
                                generators,
                            )?;
                        weighted_owners =
                            Some(BitmapOwnerIntervals::from_ends(domain, ends.to_vec())?);
                        rank_packet = packet_config.and_then(|config| {
                            config.enable_weighted_ordinal_ranks(domain, p.world, rank)
                        });
                    }
                    WeightedDenseAction::Adjacent => {
                        let domain = weighted_adjacent_domain(graph()?)
                            .ok_or("BITMAP_WEIGHTED_INTERVAL_REQUIRES_ORDINAL_ADJACENT_SWAPS")?;
                        weighted_owners =
                            Some(BitmapOwnerIntervals::from_ends(domain, ends.to_vec())?);
                        rank_packet = packet_config.and_then(|config| {
                            config.enable_weighted_adjacent_ranks(domain, p.world, rank)
                        });
                    }
                    WeightedDenseAction::Mixed => unreachable!(),
                }
                if rank_packet.is_none() {
                    return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
                }
            } else if !mixed_rank_interval
                && affine_bitmap.is_none()
                && !weighted_requested
                && rank_route_requested != Some(false)
                && !route_provenance
                && dense_fns.is_some()
                && (p.compact_transport || local_rank)
                && p.packed_candidates()
                && page_code == 0
                && (!relative_order || rank_route_requested == Some(true))
                && owner_suffix.map_or(true, |suffix| suffix == 0)
                && adjacent_transpositions(graph()?)
                && graph()?.generator_count() == (p.elements - 1) as usize
            {
                let domain: u64 = (2..=p.elements).map(u64::from).product();
                let world = p.world;
                let root_id = interval_owner_id(
                    &graph()?.start,
                    0,
                    if owner_suffix.is_some() { world } else { 1 },
                    domain,
                )?;
                let root_id = if relative_order {
                    relative_order_id(root_id, &graph()?.start)?
                } else {
                    root_id
                };
                let root_owner = (root_id % u64::from(world)) as u32;
                // Bitmap setup swaps the root's logical owner with physical rank 0.
                let logical_owner = if rank == 0 {
                    root_owner
                } else if rank == root_owner {
                    0
                } else {
                    rank
                };
                rank_packet = packet_config.and_then(|config| {
                    config.enable_adjacent_ranks(domain, world, logical_owner, relative_order)
                });
            }
            if rank_route_requested == Some(true) && rank_packet.is_none() {
                if relative_order {
                    return Err("BITMAP_RELATIVE_ADJACENT_RANK_REQUIRES_DENSE_COMPACT_ORDINAL_SWAPS_AND_NATIVE_ABI".into());
                }
                return Err(
                    "BITMAP_ADJACENT_RANK_REQUIRES_DENSE_COMPACT_ORDINAL_SWAPS_AND_NATIVE_ABI"
                        .into(),
                );
            }
            let product_requested = match action_option("MGBFS_DENSE_PRODUCT_RANK").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("auto") => None,
                Ok("0") => Some(false),
                Ok("1") => Some(true),
                _ => return Err("BITMAP_PRODUCT_RANK_INVALID".into()),
            };
            if product_requested == Some(true) && rank_route_requested == Some(true) {
                return Err("BITMAP_RANK_ROUTES_MUTUALLY_EXCLUSIVE".into());
            }
            let prime_phase_requested =
                std::env::var("MGBFS_DENSE_PRIME_PHASE_SPAN").as_deref() == Ok("1");
            if affine_bitmap.is_some() {
                if prime_phase_requested
                    || std::env::var("MGBFS_DENSE_CYCLIC_PHASE").as_deref() == Ok("1")
                    || relative_order
                    || owner_suffix.is_some()
                    || page_code != 0
                    || rank_packet.is_some()
                    || rank_route_requested == Some(true)
                    || weighted_requested
                    || route_provenance
                {
                    return Err("BITMAP_AFFINE_REQUIRES_CYCLIC_COMPONENT_OWNERS".into());
                }
                // The direct mixed kernel maps logical interval IDs back
                // to global ranks before applying the certified program.
                // Archive and delegated parents use other materializers.
                if mixed_rank_interval
                    && (save_all_states
                        || generation_transfer_rows != 0
                        || affine_bitmap
                            .as_ref()
                            .is_some_and(|codec| codec.size() < u64::from(p.world)))
                {
                    return Err("BITMAP_AFFINE_INTERVAL_REQUIRES_DIRECT_COUNTS".into());
                }
                let requested_pull = action_option("MGBFS_DENSE_XOR_PULL").ok();
                if matches!(
                    requested_pull.as_deref(),
                    Some("1" | "auto" | "mixed" | "mixed-density" | "mixed-auto")
                ) && !(affine_binary_program
                    .as_ref()
                    .is_some_and(|program| !program.mixed)
                    && matches!(requested_pull.as_deref(), Some("1" | "auto")))
                {
                    return Err("BITMAP_AFFINE_PULL_UNSUPPORTED".into());
                }
            }
            if prime_phase_requested
                && !crate::segmented_strategy::bitmap_dense_prime_phase_span_abi_ready()
            {
                return Err("BITMAP_PRIME_PHASE_NATIVE_ABI_MISSING".into());
            }
            if prime_phase_requested
                || std::env::var("MGBFS_DENSE_CYCLIC_PHASE").as_deref() == Ok("1")
            {
                if !crate::segmented_strategy::bitmap_dense_cyclic_phase_abi_ready() {
                    return Err("BITMAP_CYCLIC_PHASE_NATIVE_ABI_MISSING".into());
                }
                // Component phase IDs are valid both for compiled digit
                // programs and materialized candidates ranked by bitmap_rank.
                // Ordinal/suffix/relative/page layouts use a different ID
                // interpretation and must not silently share this metadata.
                if !bitmap_mode
                    || dense_fns.is_none()
                    || !bitmap_orbit_abi
                    || csr.is_some()
                    || matrix_bitmap.is_some()
                    || route_provenance
                    || relative_order
                    || owner_suffix.is_some()
                    || page_code != 0
                    || rank_packet.is_some()
                    || !matches!(
                        &graph()?.action,
                        mgbfs_core::graph_definition::GraphAction::Permutation { .. }
                    )
                {
                    return Err("BITMAP_CYCLIC_PHASE_REQUIRES_DENSE_COMPONENT_LAYOUT".into());
                }
            }
            let mut product_program = None;
            let mut dense_pull = None;
            let mut mixed_rank_action = false;
            let mut affine_binary_generation = None;
            let mut affine_sparse_generation = None;
            let mut certified_xor_domain = None;
            let mut xor_span_layout = None;
            let span_available = std::env::var("MGBFS_DENSE_XOR_SPAN").as_deref() != Ok("0")
                && !unsafe {
                    libc::dlsym(
                        libc::RTLD_DEFAULT,
                        b"mgbfs_dense_bitmap_xor_span_abi_v1\0".as_ptr().cast(),
                    )
                }
                .is_null();
            if csr.is_none()
                && product_requested != Some(false)
                && (rank_packet.is_none() || product_requested == Some(true))
                && bitmap_orbit_abi
                && !route_provenance
                && dense_fns.is_some()
                && (p.compact_transport || local_rank)
                && page_code == 0
                && !relative_order
                && owner_suffix.is_none()
            {
                if let Some(affine) = &affine_bitmap {
                    let program = affine_binary_program
                        .as_ref()
                        .map(|binary| (binary.words.clone(), binary.mixed))
                        .or_else(|| {
                            affine_sparse_program
                                .as_ref()
                                .map(|sparse| (sparse.words.clone(), true))
                        })
                        .or_else(|| {
                            if affine_binary || affine_sparse {
                                None
                            } else {
                                affine.transition_program().map(|program| (program, true))
                            }
                        });
                    if let Some((program, mixed)) = program {
                        if let Some(config) = packet_config.and_then(|config| {
                            config.enable_product_ranks(affine.size(), p.world, rank, mixed)
                        }) {
                            rank_packet = Some(config);
                            product_program = Some((program, affine.move_linear.len() as u32));
                            mixed_rank_action = mixed;
                            if !mixed {
                                certified_xor_domain = Some(affine.size());
                            }
                            affine_binary_generation = affine_binary_program
                                .as_ref()
                                .map(|program| program.describe(affine));
                            affine_sparse_generation = affine_sparse_program
                                .as_ref()
                                .map(|program| program.describe(affine));
                        }
                    }
                } else if let Some(matrix) = &matrix_bitmap {
                    if weighted_requested || mixed_rank_interval {
                        return Err("BITMAP_MATRIX_REQUIRES_CYCLIC_OWNERS".into());
                    }
                    if let Some(config) = packet_config.and_then(|config| {
                        config.enable_product_ranks(matrix.size(), p.world, rank, false)
                    }) {
                        let moves = u32::try_from(matrix.program.len())
                            .map_err(|_| "BITMAP_PRODUCT_RANK_MOVE_COUNT")?;
                        rank_packet = Some(config);
                        certified_xor_domain = Some(matrix.size());
                        product_program = Some((matrix.program.clone(), moves));
                    }
                } else if let mgbfs_core::graph_definition::GraphAction::Permutation {
                    generators,
                    ..
                } = &graph()?.action
                {
                    let domain = crate::permutation_bitmap::PositionOrbitDomain::for_native(
                        &graph()?.start,
                        generators,
                    )?;
                    let origin = domain.rank(&graph()?.start)?;
                    let mut span_layout = None;
                    let compiled = domain
                        .xor_generator_masks(generators)
                        .map(|mut masks| {
                            let basis = crate::permutation_bitmap::xor_span(&masks);
                            certified_xor_domain = 1u64.checked_shl(basis.len() as u32);
                            if span_available
                                && certified_xor_domain.is_some_and(|size| size < domain.size())
                            {
                                for mask in &mut masks {
                                    let mut delta = *mask;
                                    let mut code = 0;
                                    for (i, &row) in basis.iter().enumerate() {
                                        if delta & (1u64 << (63 - row.leading_zeros())) != 0 {
                                            delta ^= row;
                                            code |= 1u64 << i;
                                        }
                                    }
                                    debug_assert_eq!(delta, 0);
                                    *mask = code;
                                }
                                let mut meta = Vec::with_capacity(5 + basis.len() * 2);
                                for word in [origin, domain.size()] {
                                    meta.extend([word as u32, (word >> 32) as u32]);
                                }
                                meta.push(basis.len() as u32);
                                for row in basis {
                                    meta.extend([row as u32, (row >> 32) as u32]);
                                }
                                span_layout = Some(meta);
                            }
                            // This rank transport is used only by unlabelled traversal.
                            // Equal XOR masks emit the same edge from every parent.
                            let mut seen = std::collections::HashSet::new();
                            masks.retain(|mask| *mask != 0 && seen.insert(*mask));
                            if masks.is_empty() {
                                // The route ABI requires a nonempty program.
                                masks.push(0);
                            }
                            (masks, false)
                        })
                        .or_else(|| {
                            domain
                                .rank_transition_program(generators)
                                .map(|table| (table, true))
                        });
                    if let Some((mut program, mixed)) = compiled {
                        let world = p.world;
                        let (storage_domain, root) = if span_layout.is_some() {
                            (certified_xor_domain.ok_or("BITMAP_XOR_SPAN_DOMAIN")?, 0)
                        } else {
                            (domain.size(), origin)
                        };
                        if let Some(ends) = weighted_dense_owner_ends {
                            if !mixed || ends.len() != world as usize {
                                return Err(
                                    "BITMAP_WEIGHTED_INTERVAL_REQUIRES_NONEMPTY_MIXED_OWNERS"
                                        .into(),
                                );
                            }
                            weighted_owners = Some(BitmapOwnerIntervals::from_ends(
                                storage_domain,
                                ends.to_vec(),
                            )?);
                        }
                        let root = if mixed_rank_interval {
                            if !mixed || storage_domain < u64::from(world) {
                                return Err(
                                    "BITMAP_MIXED_INTERVAL_REQUIRES_NONEMPTY_MIXED_OWNERS".into()
                                );
                            }
                            balanced_interval_owner_id(root, world, storage_domain)?
                        } else {
                            root
                        };
                        let root_owner = (root % u64::from(world)) as u32;
                        let logical_owner = if rank == 0 {
                            root_owner
                        } else if rank == root_owner {
                            0
                        } else {
                            rank
                        };
                        if let Some(config) = packet_config.and_then(|config| {
                            if weighted_requested {
                                config.enable_weighted_product_ranks(storage_domain, world, rank)
                            } else {
                                config.enable_product_ranks(
                                    storage_domain,
                                    world,
                                    logical_owner,
                                    mixed,
                                )
                            }
                        }) {
                            rank_packet = Some(config);
                            if mixed
                                && !mixed_rank_interval
                                && !weighted_requested
                                && crate::permutation_bitmap::BitmapPartition::new(
                                    storage_domain,
                                    world,
                                )?
                                .has_equal_nonempty_word_slices()
                            {
                                dense_pull = dense::DensePullPlan::load_mixed(
                                    &mut program,
                                    world,
                                    &domain,
                                    generators,
                                )?;
                            }
                            let generators = if mixed {
                                generators.len() as u32
                            } else {
                                program.len() as u32
                            };
                            product_program = Some((program, generators));
                            mixed_rank_action = mixed;
                            xor_span_layout = span_layout.map(|layout| (storage_domain, layout));
                        }
                    }
                }
            }
            if mixed_rank_interval && !mixed_rank_action {
                return Err("BITMAP_MIXED_INTERVAL_REQUIRES_COMPILED_MIXED_ACTION".into());
            }
            if affine_binary && affine_binary_generation.is_none() {
                return Err("BITMAP_AFFINE_BINARY_REQUIRES_DIRECT_RANK".into());
            }
            if affine_sparse && affine_sparse_generation.is_none() {
                return Err("BITMAP_AFFINE_SPARSE_REQUIRES_DIRECT_RANK".into());
            }
            if residue && (!mixed_rank_action || product_program.is_none() || rank_packet.is_none())
            {
                return Err("BITMAP_MATRIX_RESIDUE_REQUIRES_DIRECT_PUSH".into());
            }
            if product_requested == Some(true) && product_program.is_none() {
                return Err(
                    "BITMAP_PRODUCT_RANK_REQUIRES_DENSE_COMPACT_BOUNDED_COMPONENTS_AND_NATIVE_ABI"
                        .into(),
                );
            }
            if local_rank && rank_packet.is_none() {
                return Err(
                    "DENSE_LOCAL_DIRECT_RANK_REQUIRES_CERTIFIED_ACTION_AND_NATIVE_ABI".into(),
                );
            }
            let packet_config = rank_packet.or(packet_config);
            let mut packet_config = if csr.is_some() {
                packet_config
            } else {
                PacketConfig::configure_wide_sender_filter(
                    PacketConfig::configure_rank_prefilter(packet_config, route_provenance)?,
                    !route_provenance
                        && !bitmap_mode
                        && p.world > 1
                        && p.state_bytes == 8
                        && generation_transfer_rows == 0
                        && matches!(
                            &graph()?.action,
                            mgbfs_core::graph_definition::GraphAction::Permutation { .. }
                        ),
                )?
            };
            if compact_boundary_pair
                && packet_config.is_some_and(PacketConfig::wide_sender_filter_enabled)
            {
                if let Some(route) = &mut loop_free {
                    route.enable_wide_filter()?;
                }
            }
            if !mixed_rank_action {
                if affine_binary
                    && std::env::var("MGBFS_DENSE_XOR_PULL_GROUPED").as_deref() == Ok("1")
                    && !crate::segmented_strategy::bitmap_dense_xor_grouped_pull_abi_ready()
                {
                    return Err("BITMAP_AFFINE_BINARY_GROUPED_PULL_NATIVE_ABI_MISSING".into());
                }
                dense_pull = product_program
                    .as_mut()
                    .map(|(masks, _)| dense::DensePullPlan::load_xor(masks, p.world))
                    .transpose()?
                    .flatten();
            }
            if affine_binary {
                let pull = action_option("MGBFS_DENSE_XOR_PULL").ok();
                if matches!(pull.as_deref(), Some("1" | "auto")) && dense_pull.is_none() {
                    return Err("BITMAP_AFFINE_BINARY_XOR_PULL_UNAVAILABLE".into());
                }
                if std::env::var("MGBFS_DENSE_XOR_PULL_GROUPED").as_deref() == Ok("1")
                    && !dense_pull
                        .as_ref()
                        .is_some_and(|plan| plan.xor_grouping().is_some())
                {
                    return Err("BITMAP_AFFINE_BINARY_GROUPED_PULL_UNAVAILABLE".into());
                }
            }
            if matches!(local_pull_mode.as_deref(), Some("1" | "mixed")) && dense_pull.is_none() {
                return Err(
                    "DENSE_LOCAL_DIRECT_PULL_REQUIRES_CERTIFIED_ACTION_AND_NATIVE_ABI".into(),
                );
            }
            let color_fns = match action_option("MGBFS_DENSE_COLOR_BITS").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("3") => None,
                Ok("2") => {
                    if mixed_rank_interval
                        && !crate::segmented_strategy::bitmap_dense_mixed_interval_colors_abi_ready(
                        )
                    {
                        return Err("DENSE_COLOR_MIXED_INTERVAL_NATIVE_ABI_MISSING".into());
                    }
                    if dense_fns.is_none()
                        || route_provenance
                        || cold.is_some()
                        || p.shards != 1
                        || strategy_code != SegmentStrategy::Atomic.code()
                        || relative_order
                        || owner_suffix.is_some()
                        || page_code != 0
                        || dense_pull.is_some()
                        || dense::adaptive_owner_swap()
                        || !dense::owner_swap_depths().is_empty()
                        || packet::generation_transfer_cap() != 0
                        || std::env::var_os("MGBFS_SEGMENT_MAX_RANK_STATES").is_some()
                    {
                        return Err("DENSE_COLOR_REQUIRES_DIRECT_RANK_PUSH".into());
                    }
                    // Archive readers finish this committed color bank before
                    // advance may retire it. Negotiate the Rust consumer in
                    // addition to the pre-existing CUDA materializer ABI.
                    if save_all_states && !bitmap_dense_ranked_colors_archive_abi_ready() {
                        return Err("DENSE_COLOR_ARCHIVE_NATIVE_ABI_MISSING".into());
                    }
                    let fns = match std::env::var("MGBFS_BITMAP_DENSE_PREFIX").as_deref() {
                        Ok("grouped") => dense::DenseColorFns::load(true)
                            .ok_or("DENSE_COLOR_GROUPED_PREFIX_ABI_MISSING")?,
                        Ok("flat" | "auto") | Err(std::env::VarError::NotPresent) => {
                            dense::DenseColorFns::load(false)
                                .ok_or("DENSE_COLOR_NATIVE_ABI_MISSING")?
                        }
                        _ => return Err("DENSE_BITMAP_PREFIX_OPTION".into()),
                    };
                    let config = packet_config
                        .as_mut()
                        .filter(|config| {
                            // Local rank records already carry the full ID. Only peer
                            // delivery needs the compact destination-local wire codec.
                            let ranked_delivery = if local_rank {
                                p.world == 1
                                    && config.is_local_rank()
                                    && config.direct_rank_action().is_some()
                            } else {
                                p.world >= 2
                                    && p.compact_transport
                                    && config.rank_id_bytes().is_some()
                            };
                            ranked_delivery && config.rank_prefilter_policy().0 == "off"
                        })
                        .ok_or("DENSE_COLOR_REQUIRES_DIRECT_RANK_PUSH")?;
                    config.bitmap_owner = Some(fns.owner);
                    Some(fns)
                }
                _ => return Err("DENSE_COLOR_BITS_OPTION".into()),
            };
            let nearest_fns = if path {
                Some(NearestFns::load().ok_or("SEGMENTED_NEAREST_CUDA_ABI_UNAVAILABLE")?)
            } else {
                None
            };
            let descriptor = serde_json::json!({"path_parent_abi":nearest_fns.is_some(),"window_abi":window,"target_roots":target_roots,"world":p.world,"shards":p.shards,"elements":p.elements,"state_bytes":p.state_bytes,"batch":p.batch,"queue_capacity":p.queue_capacity,"bitmap":bitmap_mode,"bitmap_banks":bitmap_banks,"bitmap_dense":dense_fns.is_some(),"bitmap_relative_order":relative_order,"bitmap_owner_suffix":owner_suffix,"bitmap_pack4_symbols":pack4.map(|v|v.dictionary.symbols[..v.dictionary.distinct as usize].to_vec()),"strategy":strategy_advertisement,"compact_positions":compact_positions,"hash_bits":bits,"owner_cuts":cuts,"packet_route_lookahead":p.compact_route_lookahead,"packet_ring_slots":p.compact_packet_slots,"packet_receive_slots":p.compact_receive_slots,"packet_control":packet_config.and_then(|config|config.endpoint).map(|endpoint|endpoint.advertised.to_string()),"packet_pack4":packet_config.is_some_and(|config|matches!(config.codec,Some(PacketCodec::Pack4(_)))),"packet_pack4_direct":packet_config.is_some_and(|config|config.pack4_wire_owner.is_some()),"packet_binary":packet_config.and_then(|config|match config.codec{Some(PacketCodec::Binary(bits,_))=>Some(bits+1),_=>None}),"packet_range16_base":packet_config.and_then(|config|match config.codec{Some(PacketCodec::Range16(base,_))=>Some(base),_=>None}),"loop_free_route":loop_free.as_ref().map(LoopFreeRouteSpec::kind),"boundary_moves":loop_free.as_ref().and_then(LoopFreeRouteSpec::moves)});
            let mut descriptor = descriptor;
            if let Some(codec) = packed {
                descriptor["affine_packed_route_labels"]=serde_json::json!(codec.route_labels);
            }
            if local_rank {
                descriptor["dense_local_direct_action"] = packet_config
                    .and_then(PacketConfig::direct_rank_action)
                    .into();
            }
            descriptor["wide_sender_filter"] = packet_config
                .is_some_and(PacketConfig::wide_sender_filter_enabled)
                .into();
            descriptor["wide_sender_filter_policy"] = packet_config
                .map_or("off", PacketConfig::wide_sender_filter_policy)
                .into();
            let generation_parent_format = packet_config
                .filter(|_| p.world > 1 && !route_provenance && generation_transfer_rows != 0)
                .and_then(|config| {
                    if !bitmap_mode {
                        Some(packet::GenerationParentFormat::StateRows)
                    } else if dense_fns.is_some()
                        && config.rank_id_bytes().is_some()
                        && !config.rank_prefilter_enabled()
                        && dense_pull.is_none()
                        && !save_all_states
                        && dense::owner_swap_depths().is_empty()
                    {
                        Some(packet::GenerationParentFormat::DenseLocalRanks)
                    } else {
                        None
                    }
                });
            if (interval_generation_v2 || weighted_generation)
                && !matches!(
                    generation_parent_format,
                    Some(packet::GenerationParentFormat::DenseLocalRanks)
                )
            {
                return Err(if weighted_generation {
                    "BITMAP_WEIGHTED_GENERATION_REQUIRES_RANK_PACKETS"
                } else {
                    "BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_RANK_PACKETS"
                }
                .into());
            }
            let generation_parent_overlap =
                match action_option("MGBFS_SEGMENT_GENERATION_OVERLAP").as_deref() {
                    Err(std::env::VarError::NotPresent) | Ok("0") => false,
                    Ok("1") => true,
                    _ => return Err("SEGMENTED_GENERATION_OVERLAP_INVALID".into()),
                };
            if generation_parent_overlap
                && !matches!(
                    generation_parent_format,
                    Some(packet::GenerationParentFormat::DenseLocalRanks)
                )
            {
                return Err("SEGMENTED_GENERATION_OVERLAP_REQUIRES_DENSE_DELEGATION".into());
            }
            descriptor["generation_transfer_rows"] = serde_json::json!(generation_transfer_rows);
            descriptor["generation_parent_format"] = generation_parent_format
                .map(packet::GenerationParentFormat::name)
                .into();
            descriptor["generation_link_ns"] = serde_json::json!(packet::generation_link_cost());
            if generation_transfer_rows != 0 {
                descriptor["generation_cost_model"] = packet::generation_cost_model()?.into();
                if p.world>=3 && packet::generation_serialized_mode()?==2 && dense::owner_boundary_gather().is_none(){
                    return Err("GENERATION_BUDGET_GATHER_UNAVAILABLE".into());
                }
                descriptor["generation_parent_overlap"] = generation_parent_overlap.into();
            }
            descriptor["dense_owner_swap_depths"] = serde_json::json!(dense::owner_swap_depths());
            descriptor["dense_owner_link_ns"] = serde_json::json!(dense::owner_swap_link_cost());
            descriptor["dense_owner_adapt"] = serde_json::json!(dense::adaptive_owner_swap());
            if dense::adaptive_owner_swap() {
                if generation_transfer_rows != 0 {
                    descriptor["dense_joint_adaptation_model"] =
                        "one-layer-whole-owner-bottleneck-bound-v2".into();
                }
                descriptor["dense_owner_pipeline_policy"] = dense::owner_pipeline_policy().into();
                descriptor["dense_owner_pipeline_gather"] =
                    dense::owner_boundary_gather().is_some().into();
            }
            descriptor["dense_active_index"] = serde_json::json!(dense_fns
                .is_some()
                .then(|| color_fns.is_none() && dense::active_index_requested()));
            descriptor["dense_color_bits"] = serde_json::json!(color_fns.is_some().then_some(2));
            descriptor["dense_archive_mode"] = serde_json::json!((save_all_states
                && dense_fns.is_some())
            .then_some(DENSE_ARCHIVE_MODE));
            descriptor["packet_rank_id_bytes"] =
                serde_json::json!(packet_config.and_then(PacketConfig::rank_id_bytes));
            descriptor["packet_rank_prefilter"] =
                serde_json::json!(packet_config.is_some_and(PacketConfig::rank_prefilter_enabled));
            descriptor["packet_rank_prefilter_policy"] =
                serde_json::json!(packet_config.map(PacketConfig::rank_prefilter_policy));
            descriptor["packet_product_rank_action"] = serde_json::json!(product_program.is_some());
            descriptor["bitmap_cyclic_phase_requested"] =
                serde_json::json!(std::env::var("MGBFS_DENSE_CYCLIC_PHASE").as_deref() == Ok("1"));
            descriptor["bitmap_prime_phase_span_requested"] =
                serde_json::json!(prime_phase_requested);
            if let Some(affine) = &affine_bitmap {
                descriptor["bitmap_coordinate_codec"] = affine.codec_name().into();
                descriptor["bitmap_affine_coordinates"] = affine.describe();
            }
            descriptor["bitmap_affine_binary_generation"] =
                serde_json::json!(affine_binary_generation);
            descriptor["bitmap_affine_sparse_generation"] =
                serde_json::json!(affine_sparse_generation);
            descriptor["dense_xor_pull"] =
                serde_json::json!(std::env::var("MGBFS_DENSE_XOR_PULL").ok());
            descriptor["dense_pull_exchange"] = serde_json::json!(dense_pull
                .as_ref()
                .map(|plan| (plan.mixed(), plan.exchange_name(), &plan.peer_deltas)));
            descriptor["dense_xor_pull_grouped_requested"] = serde_json::json!(
                std::env::var("MGBFS_DENSE_XOR_PULL_GROUPED").as_deref() == Ok("1")
            );
            descriptor["dense_xor_pull_grouping"] =
                serde_json::json!(dense_pull.as_ref().and_then(|plan| plan.xor_grouping()));
            descriptor["dense_pull_capacity_limited"] = serde_json::json!(dense_pull
                .as_ref()
                .map(|_| std::env::var("MGBFS_SEGMENT_MAX_RANK_STATES").is_ok()));
            descriptor["xor_span_storage_domain"] =
                serde_json::json!(xor_span_layout.as_ref().map(|(size, _)| size));
            descriptor["certified_xor_domain"] = serde_json::json!(certified_xor_domain);
            if let Some(codec) = matrix_bitmap
                .as_ref()
                .and_then(|matrix| BinaryMatrixRank::device_codec_name(matrix.device_codec()))
            {
                descriptor["bitmap_coordinate_codec"] = codec.into();
            }
            // Cold history changes the next-bank retirement contract. Its
            // quota and lookup tile affect only the owner after exact exchange.
            descriptor["exact_cold_history"] = serde_json::json!(cold.is_some());
            if let Some(cold) = &cold {
                cold.describe_tmpfs(&mut descriptor);
            }
            descriptor["packet_mixed_rank_action"] = serde_json::json!(mixed_rank_action);
            descriptor["bitmap_mixed_rank_interval"] = serde_json::json!(mixed_rank_interval);
            if interval_generation_v2 {
                descriptor["bitmap_mixed_interval_generation_version"] = 2.into();
            }
            if let Some(owners) = &weighted_owners {
                descriptor["weighted_dense_owner_ends"] = serde_json::json!(owners.ends());
                descriptor["bitmap_weighted_owner_digest"] = owners.digest().into();
                descriptor["bitmap_weighted_adjacent_rank"] =
                    (weighted_action == Some(WeightedDenseAction::Adjacent)).into();
                descriptor["bitmap_weighted_ordinal_rank"] =
                    (weighted_action == Some(WeightedDenseAction::Ordinal)).into();
            }
            if let Some(codec) = &rotation {
                descriptor["bitmap_rotation_rank"] = codec.describe();
            }
            if let Some(root) = csr_root {
                descriptor["explicit_csr_root"] = root.into();
                if let Some(wire) = packet_config.and_then(PacketConfig::csr_rank_wire) {
                    descriptor["csr_rank_wire"] = wire.into();
                }
            }
            Ok((
                p,
                strategy_advertisement,
                bitmap_mode,
                page_code,
                page_setter,
                bitmap_orbit_abi,
                compact_positions,
                bitmap_banks,
                tiny,
                immutable_routes,
                pack4,
                packet_config,
                descriptor,
                nearest_fns,
                dense_fns,
                relative_order,
                owner_suffix,
                loop_free,
                product_program,
                xor_span_layout,
                dense_pull,
                cold,
                generation_parent_format,
                generation_parent_overlap,
                color_fns,
                mixed_rank_interval,
                interval_generation_v2,
                weighted_owners,
                matrix_bitmap,
                rotation,
                affine_bitmap,
                affine_binary_generation,
                affine_sparse_generation,
            ))
        })();
        // The readiness descriptor needs the exact receipt, but the
        // host program is not used during agreement. Move the Value
        // into the descriptor and restore it after the collective.
        if let (Ok(Some(codec)),Ok(ref mut configured))=(&mut packed_host,&mut config){
            configured.12["affine_packed"]=std::mem::take(&mut codec.receipt);
        }
        let descriptor = config.as_ref().ok().map(|x| &x.12);
        let agreement=ready.agree("configuration", &config, descriptor);
        if let (Ok(Some(codec)),Ok(ref mut configured))=(&mut packed_host,&mut config){
            codec.receipt=std::mem::take(&mut configured.12["affine_packed"]);
        }
        agreement?;
        let (
            p,
            strategy_advertisement,
            bitmap_mode,
            page_code,
            page_setter,
            bitmap_orbit_abi,
            compact_positions,
            bitmap_banks,
            tiny,
            immutable_routes,
            pack4,
            packet_config,
            configuration_descriptor,
            nearest_fns,
            dense_fns,
            relative_order,
            owner_suffix,
            loop_free,
            product_program,
            xor_span_layout,
            dense_pull,
            cold,
            generation_parent_format,
            generation_parent_overlap,
            color_fns,
            mixed_rank_interval,
            interval_generation_v2,
            weighted_owners,
            matrix_bitmap,
            rotation,
            affine_bitmap,
            affine_binary_generation,
            affine_sparse_generation,
        ) = config?;
        drop(configuration_descriptor);
        let generation_topology_error = if interval_generation_v2 {
            Some("BITMAP_MIXED_INTERVAL_GENERATION_V2_REQUIRES_ONE_NODE_DISTINCT_GPUS")
        } else if weighted_owners.is_some() && generation_parent_format.is_some() {
            Some("BITMAP_WEIGHTED_GENERATION_REQUIRES_ONE_NODE_DISTINCT_GPUS")
        } else {
            None
        };
        if let Some(geometry_error) = generation_topology_error {
            ready.agree_same_node_devices(&generation_device_identity(device), geometry_error)?;
        }
        let prepared: Result<_> = (|| {
            crate::segmented_host_ready::injected("base")?;
            let packed_host=packed_host?;
            let base = match (packed_host.as_ref(), g) {
                (Some(codec), Some(_)) => GenericNativeBfs::new_coordinate_buffer_base(
                    device,
                    tiny,
                    codec.route_generators(),
                )?,
                (None, Some(graph)) => {
                    GenericNativeBfs::new_unseeded(graph, device, tiny, seed, bits)?
                }
                (_, None) => GenericNativeBfs::new_rank_buffer_base(device, tiny)?,
            };
            // The checked host program has no consumer after this
            // constructor. Transfer ownership, rather than cloning all
            // primitive arrays and the receipt during ideal upload.
            let packed_device = packed_host.map(|host| {
                affine_packed::Device::new(
                    host,
                    base.device,
                    base.stream.ptr,
                    save_all_states,
                    packed_history_proof.get(),
                )
            }).transpose()?;
            let cold = cold
                .as_ref()
                .map(|spec| ColdHistory::new(spec, rank, p.elements, p.state_bytes))
                .transpose()?;
            Ok((base, cold, packed_device))
        })();
        ready.agree("base", &prepared, None)?;
        let (base, cold_history, affine_packed) = prepared?;
        let d = base.device;
        let stream = base.stream.ptr;
        let (comm, reused_communicator) = if let Some(primary) = primary {
            (Rc::clone(&primary.comm), false)
        } else {
            // The rank launcher has agreed on the parked NCCL generation.
            // Taking the communicator clears the cached pointer used by inventory.
            let mut raw = crate::session_cache::comm_take().unwrap_or(ptr::null_mut());
            let reused = !raw.is_null();
            if !reused {
                let mut error = [0i8; 512];
                crate::generic_native::checked!(mgbfs_nccl_create, unsafe {
                    mgbfs_nccl_create(
                        rank,
                        p.world,
                        device,
                        id.as_ptr().cast(),
                        &mut raw,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                })?;
            }
            (
                Rc::new(Comm {
                    ptr: raw,
                    healthy: Cell::new(false),
                    aborted: Cell::new(false),
                }),
                reused,
            )
        };
        let using_packet = packet_config.is_some();
        let prepared: Result<_> = (|| {
            crate::segmented_host_ready::injected("queue")?;
            let mut packet = if primary.is_some() {
                None
            } else {
                packet_config
                    .map(|config| PacketRuntime::new(config, id, &p, d, base.generators))
                    .transpose()?
            };
            if let Some(shard) = csr_shard {
                packet
                    .as_mut()
                    .ok_or("SEGMENTED_CSR_COMPACT_TRANSPORT_REQUIRED")?
                    .install_csr(shard, p.queue_capacity, d, csr_sender_filter)?;
            }
            let transport = packet
                .as_ref()
                .or_else(|| primary.and_then(|side| side.packet.as_ref()));
            let (send, recv) = if let Some(transport) = transport {
                let alternate = if transport.route_lookahead {
                    Queue::compact(&p, transport.producer_rows, transport.prefilter_peer_words(p.world), d)?
                } else {
                    Queue::control_only(0, d)?
                };
                let receive_counts = if p.dense_local_direct_rank {
                    0
                } else {
                    p.world as usize * 4
                };
                (
                    [Queue::compact(&p, transport.producer_rows, transport.prefilter_peer_words(p.world), d)?, alternate],
                    Queue::control_only(receive_counts, d)?,
                )
            } else {
                let receive = if p.world == 1 {
                    Queue::control_only(0, d)?
                } else {
                    Queue::new(&p, d)?
                };
                ([Queue::new(&p, d)?, Queue::new(&p, d)?], receive)
            };
            let route_stream = Stream::new(d)?;
            let route_errors = [Buffer::new(12, d)?, Buffer::new(12, d)?];
            let staged = generation_parent_format.is_some();
            let boundary_words = if staged && p.world>=3 && packet::generation_serialized_mode()?==2 {
                super::layer::GENERATION_BUDGET_BOUNDARY_WORDS
            } else if dense::adaptive_owner_swap() || staged {
                super::layer::OWNER_BOUNDARY_WORDS
            } else {
                2
            };
            let control = Buffer::new(128 + p.world as usize * boundary_words * 8, d)?;
            let producer_rows = transport.map(|transport| transport.producer_rows);
            let loop_free_route = loop_free.as_ref().map(|spec| spec.upload(d)).transpose()?;
            Ok((
                send,
                recv,
                route_stream,
                route_errors,
                control,
                packet,
                producer_rows,
                loop_free_route,
            ))
        })();
        ready.agree("queues", &prepared, None)?;
        let (
            send,
            recv,
            route_stream,
            route_errors,
            control,
            packet,
            producer_rows,
            loop_free_route,
        ) = prepared?;
        // Agree before seed materialization or the first graph-data exchange.
        let copied: Result<_> = (|| {
            crate::segmented_host_ready::injected("strategy-copy")?;
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    control.at::<c_void>(32),
                    (&strategy_advertisement as *const u64).cast(),
                    8,
                    1,
                    stream,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            })?;
            Ok(())
        })();
        ready.agree("strategy-copy", &copied, None)?;
        copied?;
        crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
            mgbfs_nccl_all_gather_u64(comm.ptr, control.at(32), control.at(64), stream)
        })?;
        let mut strategy_codes = vec![0u64; p.world as usize];
        crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
            cudaMemcpyAsync(
                strategy_codes.as_mut_ptr().cast(),
                control.at::<c_void>(64),
                strategy_codes.len() * 8,
                2,
                stream,
            )
        })?;
        crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
            cudaStreamSynchronize(stream)
        })?;
        let (strategy, batch_recovery, owner_page) =
            crate::segmented_strategy::agree_owner_page_geometry(&strategy_codes)
                .map_err(str::to_owned)?;
        let bitmap_plan: Result<_> = (|| {
            let bitmap_domain = if bitmap_mode
                && affine_bitmap.is_none()
                && matrix_bitmap.is_none()
                && csr.is_none()
            {
                let g = graph()?;
                let generators = if let mgbfs_core::graph_definition::GraphAction::Permutation {
                    generators,
                    ..
                } = &g.action
                {
                    generators
                } else {
                    return Err("BITMAP_REQUIRES_PERMUTATION_ACTION".into());
                };
                Some(
                    if bitmap_orbit_abi && owner_suffix.is_none() {
                        crate::permutation_bitmap::PositionOrbitDomain::for_native(
                            &g.start, generators,
                        )
                    } else {
                        crate::permutation_bitmap::PositionOrbitDomain::full(&g.start)
                    }
                    .map_err(str::to_owned)?,
                )
            } else {
                None
            };
            let bitmap_size = affine_bitmap
                .as_ref()
                .map(AffineRank::size)
                .or_else(|| rotation.as_ref().map(RotationRank::total))
                .or_else(|| {
                    matrix_bitmap
                        .as_ref()
                        .map(BinaryMatrixRank::size)
                        .or_else(|| {
                            bitmap_domain.as_ref().map(|domain| {
                                xor_span_layout
                                    .as_ref()
                                    .map_or(domain.size(), |(size, _)| *size)
                            })
                        })
                });
            let page_map = if let Some(size) = bitmap_size {
                Some(
                    crate::permutation_bitmap::BitmapPageMap::new(size, p.world, owner_page)
                        .map_err(str::to_owned)?,
                )
            } else {
                None
            };
            Ok((bitmap_domain, page_map))
        })();
        ready.agree("bitmap-plan", &bitmap_plan, None)?;
        let (bitmap_domain, page_map) = bitmap_plan?;
        if let Some(map) = page_map {
            if immutable_routes.is_none() {
                let setter_result: Result<_> = (|| {
                    let status = if let Some(set) = page_setter {
                        unsafe { set(owner_page, map.boundary()) }
                    } else {
                        0
                    };
                    if status != 0 {
                        return Err(format!(
                            "BITMAP_OWNER_PAGE_CONFIGURATION_FAILED rank={rank} code={status}"
                        ));
                    }
                    Ok(())
                })();
                ready.agree("bitmap-setter", &setter_result, None)?;
                setter_result?;
            }
        }
        let prepared: Result<_> = (|| {
            crate::segmented_host_ready::injected("map")?;
            let sorted_hash = strategy == SegmentStrategy::Batch && !bitmap_mode;
            let hash_series_setting = std::env::var("MGBFS_SEGMENT_HASH_SERIES");
            // Keep the explicitly requested unbounded path for historical A/B runs.
            // Regular sorted hash must never silently lose its lookup bound.
            let bounded_hash = sorted_hash && hash_series_setting.as_deref() != Ok("0");
            if route_provenance && !bounded_hash {
                return Err("SEGMENTED_PATH_LOOKUP_BOUND".into());
            }
            if bounded_hash && !crate::segmented_strategy::hash_series_abi_ready() {
                return Err("SEGMENT_HASH_SERIES_CUDA_ABI_UNAVAILABLE".into());
            }
            let hash_lookup_limit = if bounded_hash {
                let limit = if std::env::var("MGBFS_SEGMENT_TEST_BATCH").as_deref() == Ok("1") {
                    std::env::var("MGBFS_SEGMENT_TEST_MAX_LOOKUP_SERIES")
                        .ok()
                        .map(|v| {
                            v.parse::<u32>()
                                .ok()
                                .filter(|&n| (4..=64).contains(&n))
                                .ok_or("SEGMENTED_TEST_HASH_LOOKUP_LIMIT")
                        })
                        .transpose()?
                        .unwrap_or(64)
                } else {
                    64
                };
                Some(limit)
            } else {
                None
            };
            let hash_index_placement = if bounded_hash {
                hash_index::HashIndexPlacement::from_env()?
            } else {
                Default::default()
            };
            let hash_eager_tail = if let Some(limit) = hash_lookup_limit {
                let threshold = std::env::var("MGBFS_SEGMENT_HASH_EAGER_TAIL")
                    .ok()
                    .map(|value| {
                        value
                            .parse::<u32>()
                            .ok()
                            .filter(|&rows| rows == 0 || (2..=limit).contains(&rows))
                            .ok_or("SEGMENTED_HASH_EAGER_TAIL")
                    })
                    .transpose()?;
                match threshold {
                    Some(0) => None,
                    Some(rows) => Some(rows),
                    None if p.history_layers == 1 => Some((limit / 2).max(2)),
                    None => Some(16.min(limit)),
                }
            } else {
                None
            };
            // Allocate compact source offsets before measuring segment capacity. The
            // host table is reused across waves and is copied only after count exchange.
            let dense_input = !using_packet
                && strategy == SegmentStrategy::Batch
                && std::env::var("MGBFS_SEGMENT_TEST_RECTANGULAR").as_deref() != Ok("1");
            let offset_count = (p.shards as usize)
                .checked_mul(p.world as usize + 1)
                .ok_or("SEGMENTED_OFFSET_SIZE")?;
            let batch_offsets_host = if dense_input {
                vec![0u32; offset_count]
            } else {
                Vec::new()
            };
            let batch_offsets = if dense_input {
                Some(Buffer::new(
                    offset_count.checked_mul(4).ok_or("SEGMENTED_OFFSET_SIZE")?,
                    d,
                )?)
            } else {
                None
            };
            let batch_dense_origins = if dense_input {
                Some(
                    crate::segmented_strategy::dense_origins()
                        .ok_or("SEGMENT_STRATEGY_BATCH_NATIVE_ABI_MISSING")?,
                )
            } else {
                None
            };
            let spill_sources = if using_packet { 1 } else { p.world };
            let bound = usize::try_from(u64::from(spill_sources) * u64::from(p.queue_capacity))
                .map_err(|_| "SEGMENTED_SPILL_SIZE")?;
            if bound >= 0x80000000usize {
                return Err("SEGMENTED_SPILL_SIZE".into());
            }
            let mut h = match csr_root {
                Some(root) => root,
                None => {
                    if let Some(codec) = &affine_packed {
                        state_hash(
                            &codec
                                .host
                                .seed()
                                .into_iter()
                                .map(i64::from)
                                .collect::<Vec<_>>(),
                            seed,
                            bits,
                        )
                    } else {
                        state_hash(&graph()?.start, seed, bits)
                    }
                }
            };
            if let Some(codec) = &rotation {
                h = codec.encode(&graph()?.start)?;
            } else if affine_bitmap.is_some() || matrix_bitmap.is_some() {
                h = 0;
            } else if let Some(domain) = &bitmap_domain {
                let g = graph()?;
                h = if let Some(suffix) = owner_suffix {
                    interval_owner_id(&g.start, suffix, p.world, domain.size())?
                } else {
                    let ordinal = if xor_span_layout.is_some() {
                        0
                    } else {
                        domain.rank(&g.start).map_err(str::to_owned)?
                    };
                    if relative_order {
                        relative_order_id(ordinal, &g.start)?
                    } else if mixed_rank_interval {
                        balanced_interval_owner_id(ordinal, p.world, domain.size())?
                    } else if weighted_owners.is_some() {
                        ordinal
                    } else {
                        page_map
                            .ok_or("BITMAP_PAGE_MAP_MISSING")?
                            .map(ordinal)
                            .map_err(str::to_owned)?
                    }
                };
            }
            // A graph plan with an explicit legacy capacity need not have hash cuts.
            // Stage a cuts buffer anyway so external admission can replace its contents
            // with actual post-layout owner weights before any state is seeded.
            let provisional_cuts = if cuts.is_none()
                && !bitmap_mode
                && std::env::var("MGBFS_SEGMENT_EXTERNAL_LINK").as_deref() == Ok("1")
            {
                Some(
                    crate::segmented_history::weighted_owner_cuts(&vec![1; p.world as usize])
                        .map_err(str::to_owned)?,
                )
            } else {
                None
            };
            let cuts = cuts.or(provisional_cuts.as_deref());
            let owner = if let Some(owners) = &weighted_owners {
                owners.locate(h)?.0
            } else if bitmap_mode {
                (h % u64::from(p.world)) as u32
            } else if let Some(c) = cuts {
                c.windows(2)
                    .position(|v| v[0] <= h >> 32 && h >> 32 < v[1])
                    .ok_or("SEGMENTED_ROOT_OWNER")? as u32
            } else {
                (((h >> 32) * u64::from(p.world)) >> 32) as u32
            };
            let mut owner_map = (0..p.world).collect::<Vec<_>>();
            if cuts.is_none() && weighted_owners.is_none() {
                owner_map.swap(0, owner as usize);
            }
            let root = owner_map[owner as usize];
            let map = Buffer::new(owner_map.len() * 4, d)?;
            map.upload(&owner_map)?;
            let cuts = if let Some(c) = cuts {
                let b = Buffer::new(c.len() * 8, d)?;
                b.upload(c)?;
                Some(b)
            } else {
                None
            };
            // Configured segment rows are a maximum, not a demand to allocate
            // 2^32 entries even when the graph or GPU is smaller.
            let configured_rows = std::env::var("MGBFS_SEGMENT_MAX_ROWS")
                .ok()
                .map(|v| {
                    v.parse::<u64>()
                        .map_err(|_| "SEGMENTED_MAX_ROWS".to_owned())
                })
                .transpose()?
                .unwrap_or(LOCAL_ROWS);
            if configured_rows == 0 || configured_rows > LOCAL_ROWS {
                return Err("SEGMENTED_MAX_ROWS".into());
            }
            let explicit_rows = std::env::var("MGBFS_SEGMENT_ROWS")
                .ok()
                .map(|v| v.parse::<u64>().map_err(|_| "SEGMENTED_ROWS".to_owned()))
                .transpose()?;
            if explicit_rows.map_or(false, |x| x == 0 || x > configured_rows) {
                return Err("SEGMENTED_ROWS".into());
            }
            let orbit = csr.map_or_else(
                || {
                    g.and_then(crate::generic_memory::state_space_bound)
                        .unwrap_or(LOCAL_ROWS)
                },
                |spec| spec.vertex_count,
            );
            let divisor = u64::from(p.world) * u64::from(p.shards);
            let estimated = std::env::var("MGBFS_SEGMENT_EXPECTED_ROWS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|&x| x > 0)
                .unwrap_or_else(|| orbit.saturating_add(divisor - 1) / divisor)
                .max(32);
            Ok((
                sorted_hash,
                hash_lookup_limit,
                hash_index_placement,
                hash_eager_tail,
                batch_offsets_host,
                batch_offsets,
                batch_dense_origins,
                bound,
                h,
                owner_map,
                root,
                map,
                cuts,
                configured_rows,
                explicit_rows,
                estimated,
            ))
        })();
        ready.agree("map", &prepared, None)?;
        let (
            sorted_hash,
            hash_lookup_limit,
            hash_index_placement,
            hash_eager_tail,
            batch_offsets_host,
            batch_offsets,
            batch_dense_origins,
            bound,
            h,
            owner_map,
            mut root,
            map,
            cuts,
            configured_rows,
            explicit_rows,
            estimated,
        ) = prepared?;
        // Exercise actual peer communication before measuring free memory. NCCL
        // can lazily allocate transport state on its first collective/exchange.
        // Compact traffic needs one warmup word per peer, independent of shards.
        if primary.is_none() {
            let warmup_peer_bytes = if using_packet {
                4
            } else {
                u64::from(p.shards) * 4
            };
            let cleared: Result<_> = (|| {
                crate::segmented_host_ready::injected("warmup-clear")?;
                crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                    cudaMemsetAsync(
                        send[0].counts.ptr,
                        0,
                        p.world as usize * warmup_peer_bytes as usize,
                        stream,
                    )
                })?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })?;
                Ok(())
            })();
            ready.agree("warmup-clear", &cleared, None)?;
            cleared?;
            if p.world > 1 {
                crate::generic_native::checked!(mgbfs_nccl_exchange_triplets, unsafe {
                    mgbfs_nccl_exchange_triplets(
                        comm.ptr,
                        rank,
                        p.world,
                        send[0].counts.ptr,
                        warmup_peer_bytes,
                        ptr::null(),
                        0,
                        ptr::null(),
                        0,
                        recv.counts.ptr,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        stream,
                    )
                })?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })?;
            }
        }
        let prepared: Result<_> = (|| {
            let reserve = match primary {
                Some(primary) => primary.reserve_bytes,
                None => {
                    crate::generic_memory::admission_reserve_for_communicator(reused_communicator)?
                }
            };
            let storage_banks = if bitmap_mode {
                bitmap_banks
            } else {
                p.history_layers
            };
            let fit_layout = |rows, budget| {
                if sorted_hash {
                    fit_sorted_segment_layout_with_row_metadata(
                        p.elements,
                        p.state_bytes,
                        storage_banks,
                        rows,
                        budget,
                        metadata_bytes,
                    )
                } else if pack4.is_some() {
                    fit_packed_bitmap_segment_layout(p.elements, storage_banks, rows, budget)
                } else {
                    fit_segment_layout_compact(
                        bitmap_mode,
                        p.elements,
                        p.state_bytes,
                        storage_banks,
                        rows,
                        budget,
                        compact_positions,
                    )
                }
            };
            let min_layout = if dense_fns.is_some() {
                DenseBitmap::counter_layout(1)
            } else {
                fit_layout(1, u64::MAX)
                    .map_err(str::to_owned)?
                    .ok_or("SEGMENTED_NO_CAPACITY")?
            };
            let hash_timing_bounds = if sorted_hash
                && std::env::var("MGBFS_SEGMENT_HASH_TIMING").as_deref() == Ok("1")
            {
                let low = std::env::var("MGBFS_SEGMENT_HASH_TIMING_MIN_DEPTH")
                    .ok()
                    .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_HASH_TIMING_DEPTH"))
                    .transpose()?
                    .unwrap_or(0);
                let high = std::env::var("MGBFS_SEGMENT_HASH_TIMING_MAX_DEPTH")
                    .ok()
                    .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_HASH_TIMING_DEPTH"))
                    .transpose()?
                    .unwrap_or(u64::MAX);
                if low > high {
                    return Err("SEGMENTED_HASH_TIMING_DEPTH".into());
                }
                Some((low, high))
            } else {
                None
            };
            let exact_hash_misses =
                if std::env::var("MGBFS_SEGMENT_HASH_EXACT_MISSES").as_deref() == Ok("1") {
                    if hash_timing_bounds.is_none()
                        || !hash_lookup_limit
                            .is_some_and(|limit| limit as usize <= HASH_EXACT_MISS_LIMIT)
                    {
                        return Err("SEGMENTED_HASH_EXACT_MISS_REQUIRES_BOUNDED_TIMING".into());
                    }
                    Some(exact_hash_miss_kernel()?)
                } else {
                    None
                };
            let diagnostic_bytes = if exact_hash_misses.is_some() {
                (HASH_EXACT_MISS_BUCKETS * size_of::<u64>()) as u64
            } else if hash_timing_bounds.is_some() {
                (HASH_MISS_BUCKETS * size_of::<u64>()) as u64
            } else {
                0
            };
            let lane_fixed_bytes = 16 + diagnostic_bytes;
            let mut min_owner_scratch = 0usize;
            if strategy == SegmentStrategy::Batch {
                if bitmap_mode {
                    crate::generic_native::checked!(
                        mgbfs_bitmap_accept_batch_scratch_bytes,
                        unsafe {
                            mgbfs_bitmap_accept_batch_scratch_bytes(1, &mut min_owner_scratch)
                        }
                    )?;
                } else {
                    crate::generic_native::checked!(mgbfs_hash_batch_scratch_bytes, unsafe {
                        mgbfs_hash_batch_scratch_bytes(
                            1,
                            p.state_bytes,
                            u32::from(p.packed_candidates()),
                            &mut min_owner_scratch,
                        )
                    })?;
                }
            }
            let lane_bytes = (if strategy == SegmentStrategy::Batch {
                1
            } else {
                bound
            } as u64)
                .checked_mul(8)
                .and_then(|v| v.checked_add(lane_fixed_bytes))
                .and_then(|v| v.checked_add(min_owner_scratch as u64))
                .ok_or("SEGMENTED_SPILL_SIZE")?;
            let mut bitmap = if let Some((domain_size, layout)) = affine_bitmap
                .as_ref()
                .map(|affine| (affine.size(), affine.device_layout()))
                .or_else(|| {
                    matrix_bitmap.as_ref().map(|matrix| {
                        (
                            matrix.size(),
                            (vec![0], matrix.device_counts(), matrix.device_codec()),
                        )
                    })
                })
                .or_else(|| {
                    bitmap_domain
                        .as_ref()
                        .map(|domain| (domain.size(), domain.device_layout()))
                })
                .or_else(|| csr.map(|spec| (spec.vertex_count, (Vec::new(), Vec::new(), 0))))
            {
                let logical = owner_map
                    .iter()
                    .position(|&physical| physical == rank)
                    .ok_or("BITMAP_OWNER_MAP")? as u32;
                let storage_domain =
                    rotation
                        .as_ref()
                        .map(RotationRank::total)
                        .unwrap_or_else(|| {
                            xor_span_layout
                                .as_ref()
                                .map_or(domain_size, |(size, _)| *size)
                        });
                let (owner_len, bytes, owner_boundary, weighted_owners) = if let Some(intervals) =
                    &weighted_owners
                {
                    let range = intervals.range(logical)?;
                    let ends = intervals.ends();
                    let device_ends = Buffer::new(size_of_val(ends), d)?;
                    device_ends.upload(ends)?;
                    (
                        range.end - range.start,
                        intervals.owner_bytes(logical)?,
                        range.start,
                        Some(WeightedBitmapOwners {
                            intervals: intervals.clone(),
                            device_ends,
                        }),
                    )
                } else {
                    let partition =
                        crate::permutation_bitmap::BitmapPartition::new(storage_domain, p.world)?;
                    (
                        partition.owner_len(logical)?,
                        partition.owner_bytes(logical)?,
                        page_map.ok_or("BITMAP_PAGE_MAP_MISSING")?.boundary(),
                        None,
                    )
                };
                let bytes = bytes.max(8);
                let bank_bytes = usize::try_from(bytes).map_err(|_| "BITMAP_SIZE_OVERFLOW")?;
                let archive_layout = (save_all_states && dense_fns.is_some() && owner_len > 0)
                    .then(|| DenseArchiveLayout::new(p.elements, owner_len))
                    .transpose()?;
                let archive_bytes = archive_layout.as_ref().map_or(0, |layout| layout.bytes);
                let affine_metadata_bytes = if affine_bitmap.is_some() {
                    layout
                        .0
                        .len()
                        .checked_mul(8)
                        .and_then(|v| layout.1.len().checked_mul(4).and_then(|n| v.checked_add(n)))
                        .and_then(|v| {
                            product_program.as_ref().map_or(Some(v), |(program, _)| {
                                program.len().checked_mul(8).and_then(|n| v.checked_add(n))
                            })
                        })
                        .ok_or("BITMAP_AFFINE_METADATA_SIZE")? as u64
                } else {
                    0
                };
                let (free, _) = segment_sizing_memory_info()?;
                let available = u128::from(
                    (free as u64)
                        .saturating_sub(reserve)
                        .saturating_sub(min_layout.device_bytes)
                        .saturating_sub(lane_bytes)
                        .saturating_sub(affine_metadata_bytes)
                        .saturating_sub(archive_bytes as u64),
                );
                let active_index = dense::active_index_requested();
                let dense_workspace = dense_fns
                    .map(|fns| {
                        if let Some(colors) = color_fns {
                            fns.color_workspace(owner_len, colors)
                        } else {
                            fns.admitted_workspace(owner_len, active_index, bytes, available)
                        }
                    })
                    .transpose()?;
                let color_bytes = owner_len.div_ceil(32).max(1) * 8;
                let required = dense_workspace.map_or(u128::from(bytes), |workspace| {
                    if color_fns.is_some() {
                        workspace.required_with_storage(u128::from(color_bytes))
                    } else {
                        workspace.required(bytes)
                    }
                });
                let no_vram = if weighted_owners.is_some() {
                    "DENSE_BITMAP_NO_VRAM"
                } else {
                    "BITMAP_DOMAIN_NO_VRAM"
                };
                if required > available {
                    return Err(no_vram.into());
                }
                let dense = if let (Some(fns), Some(workspace)) = (dense_fns, dense_workspace) {
                    let bank_bytes = if color_fns.is_some() {
                        usize::try_from(color_bytes).map_err(|_| "BITMAP_SIZE_OVERFLOW")?
                    } else {
                        bank_bytes
                    };
                    Some(DenseBitmap::new(
                        fns,
                        bank_bytes,
                        workspace,
                        color_fns,
                        archive_layout,
                        d,
                        stream,
                    )?)
                } else {
                    None
                };
                let bit_storage = if color_fns.is_some() {
                    RawBuffer::empty(d)
                } else {
                    let storage = RawBuffer::try_new(bank_bytes, d)?.ok_or(no_vram)?;
                    crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                        cudaMemsetAsync(storage.ptr, 0, storage.bytes, stream)
                    })?;
                    storage
                };
                let xor = if csr.is_none()
                    && !p.dense_local_direct_rank
                    && xor_span_layout.is_none()
                    && packet_config.is_some()
                    && pack4.is_none()
                    && matrix_bitmap.is_none()
                    && affine_bitmap.is_none()
                    && rotation.is_none()
                    && domain_size <= 1u64 << 32
                    && std::env::var("MGBFS_SEGMENT_BITMAP_XOR_ROUTE").as_deref() == Ok("1")
                {
                    let mgbfs_core::graph_definition::GraphAction::Permutation {
                        generators, ..
                    } = &graph()?.action
                    else {
                        return Err("BITMAP_REQUIRES_PERMUTATION_ACTION".into());
                    };
                    let domain = bitmap_domain.as_ref().ok_or("BITMAP_PERMUTATION_DOMAIN")?;
                    if let Some(masks) = domain.xor_generator_masks(generators) {
                        let symbol = unsafe {
                            libc::dlsym(
                                libc::RTLD_DEFAULT,
                                b"mgbfs_segmented_compact_route_xor_v1\0".as_ptr().cast(),
                            )
                        };
                        if symbol.is_null() {
                            return Err("SEGMENT_PACKET_BITMAP_XOR_ABI_UNAVAILABLE".into());
                        }
                        let mask_storage = Buffer::new(masks.len() * 8, d)?;
                        mask_storage.upload(&masks)?;
                        Some((
                            unsafe {
                                std::mem::transmute::<*mut c_void, CompactXorRouteFn>(symbol)
                            },
                            mask_storage,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (host_symbols, mut host_counts, mut distinct) = layout;
                if let Some((_, header)) = &xor_span_layout {
                    let mut combined = header.clone();
                    combined.append(&mut host_counts);
                    host_counts = combined;
                    distinct |= 0x40000000;
                }
                let symbols = Buffer::new(host_symbols.len() * 8, d)?;
                symbols.upload(&host_symbols)?;
                let counts = Buffer::new(host_counts.len() * 4, d)?;
                counts.upload(&host_counts)?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })?;
                let product_program = product_program
                    .as_ref()
                    .map(|(masks, generators)| -> Result<_> {
                        let storage = Buffer::new(std::mem::size_of_val(masks.as_slice()), d)?;
                        storage.upload(masks)?;
                        Ok((storage, *generators))
                    })
                    .transpose()?;
                let rotation = rotation
                    .map(|codec| -> Result<_> {
                        let device_program = Buffer::new(size_of_val(codec.program()), d)?;
                        device_program.upload(codec.program())?;
                        let tail_counts = codec
                            .tail_counts()
                            .map(|counts| -> Result<_> {
                                // The compiled degree bounds every count and the list length.
                                let counts: Vec<u32> =
                                    counts.iter().map(|&count| count as u32).collect();
                                let storage = Buffer::new(size_of_val(counts.as_slice()), d)?;
                                storage.upload(&counts)?;
                                Ok((storage, counts.len() as u32))
                            })
                            .transpose()?;
                        Ok(RotationBitmap {
                            codec,
                            program: device_program,
                            tail_counts,
                        })
                    })
                    .transpose()?;
                Some(BitmapState {
                    dense,
                    affine_coordinates: affine_bitmap.as_ref().map(AffineRank::describe),
                    interval_affine: if mixed_rank_interval {
                        affine_bitmap
                    } else {
                        None
                    },
                    affine_binary_generation,
                    affine_sparse_generation,
                    prime_phase_span: bitmap_domain.as_ref().and_then(|domain| domain.prime_phase_span()).map(|span| {
                        serde_json::json!({"prime":span.prime,"rank":span.basis.len(),
                            "component_indices":span.component_indices,"pivot_columns":span.pivot_columns,
                            "basis":span.basis,"move_deltas":span.move_deltas,"domain":span.size(),
                            "full_reachable_orbit_certified":true})
                    }),
                    cyclic_phases: bitmap_domain
                        .as_ref()
                        .is_some_and(|domain| domain.has_cyclic_phases()),
                    domain: BitmapDeviceDomain {
                        symbols: symbols.ptr.cast(),
                        counts: counts.ptr.cast(),
                        distinct,
                        elements: p.elements,
                        total: storage_domain,
                    },
                    _symbols: symbols,
                    _counts: counts,
                    bits: bit_storage,
                    owner: logical,
                    owner_len,
                    owner_page: if weighted_owners.is_some() {
                        WEIGHTED_RANK_INTERVAL_LAYOUT
                    } else if mixed_rank_interval {
                        MIXED_RANK_INTERVAL_LAYOUT
                    } else if let Some(suffix) = owner_suffix {
                        RANK_INTERVAL_LAYOUT | suffix
                    } else if relative_order {
                        RELATIVE_ORDER_LAYOUT
                    } else {
                        owner_page
                    },
                    owner_boundary,
                    immutable_routes,
                    xor,
                    product_program,
                    rotation,
                    dense_pull,
                    weighted_owners,
                })
            } else {
                None
            };
            // Preserve only the previous layer when its global size is <1000; the
            // next bank would otherwise overwrite it before a resource stop. This
            // bounded device snapshot is admitted before segment sizing.
            let previous_snapshot = if terminal_samples == TerminalSamples::SignedVectors
                && bitmap_mode
                && bitmap_banks == 2
                && dense_fns.is_none()
            {
                let row_bytes = if pack4.is_some() {
                    8
                } else {
                    (p.elements as usize)
                        .checked_mul(p.state_bytes as usize)
                        .ok_or("BITMAP_SNAPSHOT_SIZE")?
                };
                let bytes = 1000usize
                    .checked_mul(row_bytes)
                    .ok_or("BITMAP_SNAPSHOT_SIZE")?;
                Some(Buffer::new(bytes, d)?)
            } else {
                None
            };
            // One serial route workspace is separate from owner scratch, allowing the
            // next send slot to route while the previous slot is accepted.
            let route_moves = loop_free
                .as_ref()
                .and_then(LoopFreeRouteSpec::moves)
                .unwrap_or(base.generators);
            // Keep the compact tile and output window identical to the ordinary
            // producer. The certified bound shrinks only its route workspace.
            let mut admitted_batch = producer_rows.map_or(p.batch, |rows| rows / base.generators);
            let mut route_scratch = None;
            if !local_csr && (strategy == SegmentStrategy::Batch || using_packet) {
                admitted_batch = admitted_batch
                    .min((0x7fff_fffeu32) / route_moves)
                    .min(u32::MAX / base.generators)
                    .max(1);
                loop {
                    let children = admitted_batch
                        .checked_mul(route_moves)
                        .ok_or("SEGMENTED_BATCH_ROUTE_RANGE")?;
                    let buckets = p
                        .world
                        .checked_mul(p.shards)
                        .ok_or("SEGMENTED_QUEUE_EXTENT")?;
                    let bytes = if let Some(spec) = &loop_free {
                        spec.scratch_bytes(children, buckets)?
                    } else if csr_sender_filter == CsrSenderFilter::DeviceLayer
                        || (csr.is_some() && packet::csr_mixed_local_claim_requested())
                    {
                        packet::csr_layer_prefilter_scratch_bytes(children, buckets)?
                    } else if let Some(bytes) = packet_config
                        .map(|config| config.prefilter_scratch_bytes(children, buckets))
                        .transpose()?
                        .flatten()
                    {
                        bytes
                    } else {
                        let mut bytes = 0usize;
                        crate::generic_native::checked!(
                            mgbfs_segmented_batch_route_scratch_bytes,
                            unsafe {
                                mgbfs_segmented_batch_route_scratch_bytes(
                                    children, buckets, &mut bytes,
                                )
                            }
                        )?;
                        bytes
                    };
                    let (free, _) = segment_sizing_memory_info()?;
                    let available = (free as u64)
                        .saturating_sub(reserve)
                        .saturating_sub(min_layout.device_bytes)
                        .saturating_sub(lane_bytes);
                    if bytes as u64 <= available {
                        if let Some(buf) = RawBuffer::try_new(bytes, d)? {
                            route_scratch = Some(buf);
                            break;
                        }
                    }
                    if admitted_batch == 1 {
                        return Err(format!("SEGMENTED_BATCH_ROUTE_ADMISSION required_bytes={bytes} available_bytes={available} reserve_bytes={reserve} min_segment_bytes={}",min_layout.device_bytes));
                    }
                    admitted_batch = (admitted_batch / 2).max(1);
                }
            }
            // Size each lane's complete scratch and spill before admitting segments.
            // Under pressure shrink the tile and then use as many requested lanes as fit.
            let requested = std::env::var("MGBFS_SEGMENT_OWNER_LANES")
                .or_else(|_| std::env::var("MGBFS_SEGMENT_TEST_LANES"))
                .ok()
                .map(|v| {
                    v.parse::<u32>()
                        .map_err(|_| "SEGMENTED_OWNER_LANES".to_owned())
                })
                .transpose()?
                .unwrap_or(4);
            if !(1..=64).contains(&requested) {
                return Err("SEGMENTED_OWNER_LANES".into());
            }
            let mut batch_tile = if strategy == SegmentStrategy::Batch {
                std::env::var("MGBFS_SEGMENT_BATCH_TILE")
                    .ok()
                    .map(|v| {
                        v.parse::<u32>()
                            .map_err(|_| "SEGMENTED_BATCH_TILE".to_owned())
                    })
                    .transpose()?
                    .unwrap_or(65536)
                    .min(bound as u32)
            } else {
                bound as u32
            };
            if batch_tile == 0 {
                return Err("SEGMENTED_BATCH_TILE".into());
            }
            if let Some(cold) = &cold_history {
                batch_tile = batch_tile.min(cold.chunk_rows() as u32);
            }
            let (lane_count, owner_scratch) = loop {
                let mut scratch = 0usize;
                if strategy == SegmentStrategy::Batch {
                    if bitmap_mode {
                        crate::generic_native::checked!(
                            mgbfs_bitmap_accept_batch_scratch_bytes,
                            unsafe {
                                mgbfs_bitmap_accept_batch_scratch_bytes(batch_tile, &mut scratch)
                            }
                        )?;
                    } else {
                        crate::generic_native::checked!(mgbfs_hash_batch_scratch_bytes, unsafe {
                            mgbfs_hash_batch_scratch_bytes(
                                batch_tile,
                                p.state_bytes,
                                u32::from(p.packed_candidates()),
                                &mut scratch,
                            )
                        })?;
                    }
                }
                let lane_need = u64::from(batch_tile)
                    .checked_mul(8)
                    .and_then(|v| v.checked_add(lane_fixed_bytes))
                    .and_then(|v| v.checked_add(scratch as u64))
                    .ok_or("SEGMENTED_SPILL_SIZE")?;
                let (free, _) = segment_sizing_memory_info()?;
                let affordable = (free as u64)
                    .saturating_sub(reserve)
                    .saturating_sub(min_layout.device_bytes)
                    / lane_need;
                let count = (requested as u64).min(u64::from(p.shards)).min(affordable) as usize;
                if count > 0 {
                    break (count, scratch);
                }
                if strategy != SegmentStrategy::Batch || batch_tile == 1 {
                    return Err(format!("SEGMENTED_LANE_ADMISSION_FAILED required_bytes={lane_need} free_bytes={free} reserve_bytes={reserve} min_segment_bytes={}",min_layout.device_bytes));
                }
                batch_tile = (batch_tile / 2).max(1);
            };
            let (mut batch_merge_rows, mut batch_merge_enabled) = (0u32, false);
            if sorted_hash {
                let mut minimum = 0usize;
                crate::generic_native::checked!(mgbfs_hash_batch_compact_scratch_bytes, unsafe {
                    mgbfs_hash_batch_compact_scratch_bytes(0, &mut minimum)
                })?;
                if minimum <= owner_scratch {
                    batch_merge_enabled = true;
                    let (mut lo, mut hi) =
                        (0u32, ((owner_scratch / 12).min(0x7fff_fffeusize)) as u32);
                    while lo < hi {
                        let mid = lo + (hi - lo + 1) / 2;
                        let mut bytes = 0usize;
                        crate::generic_native::checked!(
                            mgbfs_hash_batch_compact_scratch_bytes,
                            unsafe { mgbfs_hash_batch_compact_scratch_bytes(mid, &mut bytes) }
                        )?;
                        if bytes <= owner_scratch {
                            lo = mid
                        } else {
                            hi = mid - 1
                        }
                    }
                    batch_merge_rows = lo;
                    if let Ok(v) = std::env::var("MGBFS_SEGMENT_TEST_MERGE_ROWS") {
                        let limit = v.parse::<u32>().map_err(|_| "SEGMENTED_TEST_MERGE_ROWS")?;
                        batch_merge_rows = batch_merge_rows.min(limit);
                    }
                }
            }
            let input_stats_bounds = if strategy == SegmentStrategy::Batch
                && std::env::var("MGBFS_SEGMENT_TEST_INPUT_STATS").as_deref() == Ok("1")
            {
                let low = std::env::var("MGBFS_SEGMENT_TEST_INPUT_MIN_DEPTH")
                    .ok()
                    .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_INPUT_STATS_DEPTH"))
                    .transpose()?
                    .unwrap_or(0);
                let high = std::env::var("MGBFS_SEGMENT_TEST_INPUT_MAX_DEPTH")
                    .ok()
                    .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_INPUT_STATS_DEPTH"))
                    .transpose()?
                    .unwrap_or(u64::MAX);
                if low > high {
                    return Err("SEGMENTED_INPUT_STATS_DEPTH".into());
                }
                Some((low, high))
            } else {
                None
            };
            let overlap_bounds =
                if std::env::var("MGBFS_SEGMENT_TEST_OVERLAP").as_deref() == Ok("1") {
                    let low = std::env::var("MGBFS_SEGMENT_TEST_OVERLAP_MIN_DEPTH")
                        .ok()
                        .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_OVERLAP_DEPTH"))
                        .transpose()?
                        .unwrap_or(11);
                    let high = std::env::var("MGBFS_SEGMENT_TEST_OVERLAP_MAX_DEPTH")
                        .ok()
                        .map(|x| x.parse::<u64>().map_err(|_| "SEGMENTED_OVERLAP_DEPTH"))
                        .transpose()?
                        .unwrap_or(u64::MAX);
                    if low > high {
                        return Err("SEGMENTED_OVERLAP_DEPTH".into());
                    }
                    Some((low, high))
                } else {
                    None
                };
            let mut lanes = Vec::with_capacity(lane_count);
            for _ in 0..lane_count {
                lanes.push(Lane::new(
                    d,
                    batch_tile as usize,
                    owner_scratch,
                    hash_timing_bounds.is_some(),
                    exact_hash_misses,
                )?);
            }
            if let Some(dense) = bitmap.as_mut().and_then(|state| state.dense.as_mut()) {
                let rank_parents = packet_config
                    .and_then(PacketConfig::direct_rank_action)
                    .is_some();
                let row_bytes = if rank_parents || pack4.is_some() {
                    8
                } else {
                    p.elements * p.state_bytes
                };
                let bytes = (admitted_batch as usize)
                    .checked_mul(row_bytes as usize)
                    .ok_or("DENSE_BITMAP_PARENT_SIZE")?;
                let (free, _) = segment_sizing_memory_info()?;
                if bytes as u64 > (free as u64).saturating_sub(reserve) {
                    return Err("DENSE_BITMAP_PARENT_NO_VRAM".into());
                }
                dense.allocate_parents(bytes, d)?;
            }
            eprintln!("SEGMENTED_OWNER_LANES rank={rank} lanes={lane_count} tile={batch_tile} owner_scratch={owner_scratch} route_scratch={}",route_scratch.as_ref().map_or(0,|x|x.bytes));
            Ok((
                reserve,
                storage_banks,
                bitmap,
                previous_snapshot,
                admitted_batch,
                route_scratch,
                batch_tile,
                batch_merge_rows,
                batch_merge_enabled,
                hash_timing_bounds,
                input_stats_bounds,
                overlap_bounds,
                lanes,
            ))
        })();
        ready.agree("memory", &prepared, None)?;
        let (
            reserve,
            storage_banks,
            bitmap,
            previous_snapshot,
            mut admitted_batch,
            route_scratch,
            batch_tile,
            batch_merge_rows,
            batch_merge_enabled,
            hash_timing_bounds,
            input_stats_bounds,
            overlap_bounds,
            lanes,
        ) = prepared?;
        let fit_layout = |rows, budget| {
            if sorted_hash {
                fit_sorted_segment_layout_with_row_metadata(
                    p.elements,
                    p.state_bytes,
                    storage_banks,
                    rows,
                    budget,
                    metadata_bytes,
                )
            } else if pack4.is_some() {
                fit_packed_bitmap_segment_layout(p.elements, storage_banks, rows, budget)
            } else {
                fit_segment_layout_compact(
                    bitmap_mode,
                    p.elements,
                    p.state_bytes,
                    storage_banks,
                    rows,
                    budget,
                    compact_positions,
                )
            }
        };
        if strategy == SegmentStrategy::Batch && !using_packet {
            // Only the legacy transport requires lockstep source rounds.
            // Compact receivers grant bytes independently of the sender's route tile.
            let proposed = u64::from(admitted_batch);
            let copied: Result<_> = (|| {
                crate::segmented_host_ready::injected("batch-copy")?;
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        control.at::<c_void>(32),
                        (&proposed as *const u64).cast(),
                        8,
                        1,
                        stream,
                    )
                })?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })?;
                Ok(())
            })();
            ready.agree("batch-copy", &copied, None)?;
            copied?;
            crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
                mgbfs_nccl_all_gather_u64(comm.ptr, control.at(32), control.at(64), stream)
            })?;
            let mut sizes = vec![0u64; p.world as usize];
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    sizes.as_mut_ptr().cast(),
                    control.at::<c_void>(64),
                    sizes.len() * 8,
                    2,
                    stream,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(stream)
            })?;
            admitted_batch = u32::try_from(*sizes.iter().min().ok_or("SEGMENTED_BATCH_AGREEMENT")?)
                .map_err(|_| "SEGMENTED_BATCH_AGREEMENT")?;
            if admitted_batch == 0 {
                return Err("SEGMENTED_BATCH_AGREEMENT".into());
            }
        }
        let prepared: Result<_> = (|| {
            let window_state = window
                .then(|| WindowState::new(p.shards as usize, p.elements, d))
                .transpose()?;
            let path_workspace = if primary.is_none() {
                nearest_fns
                    .map(|_| nearest::Workspace::new(p.elements, p.world, d))
                    .transpose()?
            } else {
                None
            };
            let (free, _) = segment_sizing_memory_info()?;
            let mut remaining_bytes = (free as u64).saturating_sub(reserve);
            let capacity_limit = std::env::var("MGBFS_SEGMENT_MAX_RANK_STATES")
                .ok()
                .map(|v| {
                    v.parse::<u64>()
                        .map_err(|_| "SEGMENTED_CAPACITY_LIMIT".to_owned())
                })
                .transpose()?;
            if capacity_limit == Some(0) {
                return Err("SEGMENTED_CAPACITY_LIMIT".into());
            }
            let make_layout = |rows| {
                if sorted_hash {
                    SegmentLayout::sorted_with_row_metadata(
                        p.elements,
                        p.state_bytes,
                        rows,
                        storage_banks,
                        metadata_bytes,
                    )
                } else if pack4.is_some() {
                    SegmentLayout::bitmap_banks_pack4(p.elements, rows, storage_banks)
                } else if bitmap_mode {
                    SegmentLayout::bitmap_banks(p.elements, p.state_bytes, rows, storage_banks)
                } else if compact_positions {
                    SegmentLayout::new_compact(p.elements, p.state_bytes, rows, p.history_layers)
                } else {
                    SegmentLayout::new(p.elements, p.state_bytes, rows, p.history_layers)
                }
            };
            let layout = if let Some(state) = bitmap.as_ref().filter(|state| state.dense.is_some())
            {
                DenseBitmap::counter_layout(state.owner_len)
            } else if let Some(exact) = explicit_rows {
                make_layout(exact).map_err(str::to_owned)?
            } else {
                // The preferred segment is one allocation quantum. A skewed shard can
                // grow by taking additional segments from the rank's shared budget.
                let shards = u64::from(p.shards);
                let capacity_rows =
                    capacity_limit.map_or(LOCAL_ROWS, |limit| limit.div_ceil(shards));
                let upper = configured_rows.min(estimated).min(capacity_rows);
                // Path queries grow lazily. Window needs room for the next frontier
                // while the current frontier is still routed. Each extent allocation
                // consults live headroom, including memory used by the opposite side.
                let per_shard = remaining_bytes / u64::from(p.shards);
                let per_shard = if route_provenance {
                    per_shard.min(64 << 20)
                } else {
                    per_shard
                };
                match fit_layout(upper, per_shard).map_err(str::to_owned)? {
                    Some(v) => v,
                    None => fit_layout(upper, remaining_bytes)
                        .map_err(str::to_owned)?
                        .ok_or("SEGMENTED_NO_CAPACITY")?,
                }
            };
            let generation_staging = if let Some(format) = generation_parent_format {
                let staging = packet::GenerationStaging::admit(
                    &p,
                    format,
                    admitted_batch,
                    d,
                    remaining_bytes.saturating_sub(layout.device_bytes),
                    generation_parent_overlap,
                )?;
                remaining_bytes = remaining_bytes.saturating_sub(staging.bytes());
                let advertisement = staging.advertisement();
                let upload = crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        control.at::<c_void>(32),
                        (&advertisement as *const u64).cast(),
                        8,
                        1,
                        stream,
                    )
                })
                .and_then(|()| {
                    crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(stream)
                    })
                });
                // This value is stack-owned here. Complete the transfer before
                // agreeing admission and entering the NCCL gather on all ranks.
                if let Err(error) = upload {
                    comm.abort_and_drain(stream);
                    return Err(error);
                }
                Some(staging)
            } else {
                None
            };
            if let Ok(v) = std::env::var("MGBFS_SEGMENT_TEST_LIMIT") {
                let count = v.parse::<u64>().map_err(|_| "SEGMENTED_TEST_LIMIT")?;
                remaining_bytes = remaining_bytes.min(count.saturating_mul(layout.device_bytes));
            }
            if let Ok(v) = std::env::var("MGBFS_SEGMENT_TEST_BYTES") {
                let bytes = v.parse::<u64>().map_err(|_| "SEGMENTED_TEST_BYTES")?;
                remaining_bytes = remaining_bytes.min(bytes);
            }
            let layer_stats = std::env::var("MGBFS_SEGMENT_LAYER_STATS").as_deref() == Ok("1");
            let layer_stats_low = std::env::var("MGBFS_SEGMENT_LAYER_STATS_MIN_DEPTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let layer_stats_high = std::env::var("MGBFS_SEGMENT_LAYER_STATS_MAX_DEPTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(u64::MAX);
            Ok((
                remaining_bytes,
                layout,
                capacity_limit,
                layer_stats,
                layer_stats_low,
                layer_stats_high,
                path_workspace,
                window_state,
                generation_staging,
            ))
        })();
        ready.agree("layout", &prepared, None)?;
        let (
            remaining_bytes,
            layout,
            capacity_limit,
            layer_stats,
            layer_stats_low,
            layer_stats_high,
            path_workspace,
            window_state,
            mut generation_staging,
        ) = prepared?;
        if let Some(staging) = generation_staging.as_mut() {
            let mut advertisements = vec![0u64; p.world as usize];
            let gather = (|| -> Result<()> {
                crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
                    mgbfs_nccl_all_gather_u64(comm.ptr, control.at(32), control.at(64), stream)
                })?;
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        advertisements.as_mut_ptr().cast(),
                        control.at::<c_void>(64),
                        advertisements.len() * 8,
                        2,
                        stream,
                    )
                })?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })
            })();
            if let Err(error) = gather {
                comm.abort_and_drain(stream);
                return Err(error);
            }
            staging.set_peers(advertisements);
        }
        // The admitted maximum can be a GiB-sized extent even when only a few
        // rows reach a shard. Batch uses exact variable-capacity descriptors and
        // its run index bounds lookup independently of physical extents; grow
        // it, and the wide unsorted paths, from a small allocation. Explicit
        // segment-row overrides retain their requested allocation quantum.
        let wide_hash_rows = p.state_bytes == 8
            || p.queue_payload_bytes() > 64
            || (p.elements > 24
                && std::env::var("MGBFS_SEGMENT_RESIDENT_ALPHABET8").as_deref() == Ok("1"));
        let initial_hash_extent_rows = if !bitmap_mode
            && (sorted_hash || wide_hash_rows)
            && explicit_rows.is_none()
            && layout.device_bytes > 64 << 20
        {
            let bytes_per_row = layout.device_bytes.div_ceil(layout.rows_per_bank);
            Some(((8 << 20) / bytes_per_row).max(1))
        } else {
            None
        };
        let owner_weight_rows = (remaining_bytes / layout.device_bytes)
            .saturating_mul(layout.rows_per_bank)
            .min(capacity_limit.unwrap_or(u64::MAX));
        let (admitted_owner_cuts, owner_weights_pinned) = if owner_weights.is_some()
            || (primary.is_none()
                && std::env::var("MGBFS_SEGMENT_EXTERNAL_LINK").as_deref() == Ok("1")
                && !bitmap_mode)
        {
            let copied: Result<_> = (|| {
                if owner_weight_rows == 0 || cuts.is_none() {
                    return Err("SEGMENTED_OWNER_ADMISSION_ROWS".into());
                }
                crate::generic_native::checked!(cudaMemcpy, unsafe {
                    cudaMemcpy(
                        control.at::<c_void>(32),
                        (&owner_weight_rows as *const u64).cast(),
                        8,
                        1,
                    )
                })?;
                Ok(())
            })();
            ready.agree("owner-weight-copy", &copied, None)?;
            copied?;
            crate::generic_native::checked!(mgbfs_nccl_all_gather_u64, unsafe {
                mgbfs_nccl_all_gather_u64(comm.ptr, control.at(32), control.at(64), stream)
            })?;
            let ownership: Result<_> = (|| {
                let mut weights = vec![0u64; p.world as usize];
                crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                    cudaMemcpyAsync(
                        weights.as_mut_ptr().cast(),
                        control.at::<c_void>(64),
                        weights.len() * 8,
                        2,
                        stream,
                    )
                })?;
                crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                    cudaStreamSynchronize(stream)
                })?;
                // The launch agreed the requested weights and uploaded their
                // cuts. Keep them only if every rank can still afford its weight.
                let pinned = owner_weights.map(|requested| {
                    requested
                        .iter()
                        .zip(&weights)
                        .all(|(requested, available)| requested <= available)
                });
                let selected = if pinned == Some(true) {
                    pinned_owner_cuts
                        .ok_or("SEGMENTED_OWNER_PIN_CUTS")?
                        .to_vec()
                } else {
                    let selected = crate::segmented_history::weighted_owner_cuts(&weights)
                        .map_err(str::to_owned)?;
                    cuts.as_ref()
                        .ok_or("SEGMENTED_OWNER_CUTS")?
                        .upload(&selected)?;
                    selected
                };
                let owner = selected
                    .windows(2)
                    .position(|bounds| bounds[0] <= h >> 32 && h >> 32 < bounds[1])
                    .ok_or("SEGMENTED_ROOT_OWNER")?;
                Ok((selected, owner_map[owner], pinned))
            })();
            let descriptor = ownership
                .as_ref()
                .ok()
                .map(|(selected, _, pinned)| match pinned {
                    Some(pinned) => serde_json::json!({"cuts":selected,"pinned":pinned}),
                    None => serde_json::json!(selected),
                });
            ready.agree("owner-weights", &ownership, descriptor.as_ref())?;
            let (selected, owner, pinned) = ownership?;
            root = owner;
            (Some(selected), pinned)
        } else {
            (None, None)
        };
        let ownership = route_provenance.then(|| {
            PathOwnership::new(
                owner_map.clone(),
                admitted_owner_cuts.clone().or(requested_path_cuts),
            )
        });
        let nearest = nearest_fns.map(|fns| NearestState::new(fns, path_workspace));
        let measure_dense_owner = csr.is_none()
            && dense::adaptive_owner_swap()
            && p.world > 1
            && p.shards == 1
            && ownership.is_none()
            && capacity_limit.is_none()
            && pack4.is_none()
            && bitmap.as_ref().is_some_and(|bitmap| {
                bitmap.dense.is_some()
                    && bitmap.owner_page == 0
                    && bitmap.xor.is_none()
                    && bitmap.dense_pull.is_none()
            })
            && packet_config.is_some_and(PacketConfig::supports_dense_owner_swap);
        let counts = (0..p.world)
            .map(|rank| u64::from(rank == root))
            .collect::<Vec<_>>();
        let dense_pull_unseen_by_rank = bitmap
            .as_ref()
            .filter(|bitmap| {
                capacity_limit.is_none()
                    && bitmap
                        .dense_pull
                        .as_ref()
                        .is_some_and(dense::DensePullPlan::uses_tail_policy)
            })
            .map(|bitmap| {
                crate::permutation_bitmap::BitmapPartition::new(bitmap.domain.total, p.world)?
                    .unseen_by_rank(&owner_map, &counts)
            })
            .transpose()?;
        // Ordinary one-bank hash traversal only. The image scan remains
        // private; positive return ages may also edit an admitted Batch
        // run directory. Path/window/checkpoint and resident-codec
        // contracts remain unchanged.
        let private_history = !save_all_states && !route_provenance &&
            matches!(roots, RootSpec::Single) &&
            layout.banks == 1 && bitmap.is_none() && pack4.is_none() &&
            cold_history.is_none() &&
            generation_staging.is_none() && !p.parent_transport &&
            std::env::var("MGBFS_SEGMENT_FULL_HISTORY").as_deref()!=Ok("1");
        let future_history = if private_history {
            match (&affine_packed,strategy){
                (Some(codec),SegmentStrategy::Batch)=>g.and_then(|graph|super::future_retirement::FutureHistory::new_packed(graph,&p,&codec.host)),
                (None,strategy) if strategy!=SegmentStrategy::Batch=>g.and_then(|graph|super::future_retirement::FutureHistory::new(graph,&p)),
                _=>None,
            }
        } else {None};
        let return_history = if private_history && (strategy!=SegmentStrategy::Batch
            || super::future_retirement::batch_return_abi_ready()) {
            g.and_then(|graph| super::future_retirement::ReturnHistory::new(graph,&p,affine_packed.as_ref().map(|v|&v.host)))
        } else {None};
        let mut result = Self {
            nearest,
            parent_host_limit,
            parent_host_peak: 0,
            ownership,
            window: window_state,
            packet,
            packet_pipeline_timing: None,
            global_sync: Default::default(),
            last_layer_sync: Default::default(),
            remote_payload_transfers: 0,
            hash_reclaimed_segments: 0,
            hash_reclaimed_device_bytes: 0,
            admitted_owner_cuts,
            admitted_owner_weight_rows: (!route_provenance
                && !bitmap_mode
                && p.world > 1
                && p.compact_transport)
                .then_some(owner_weight_rows),
            owner_weights_pinned,
            initial_hash_extent_rows,
            strategy,
            compact_positions,
            pack4,
            terminal_samples,
            previous_snapshot,
            previous_snapshot_rows: 0,
            dense_previous_snapshot: None,
            previous_snapshot_valid: false,
            previous_global: 0,
            base,
            affine_packed,
            plan: p.clone(),
            rank,
            seed,
            bits,
            layout,
            bitmap,
            segments: (0..p.shards).map(|_| Vec::new()).collect(),
            reuse_hash_segments: std::env::var("MGBFS_SEGMENT_HASH_REUSE").as_deref() != Ok("0"),
            spare_hash_segment: None,
            hash_segment_reuses: 0,
            descriptor_cache: (0..p.shards).map(|_| None).collect(),
            hash_shards: (0..p.shards).map(|_| None).collect(),
            cold_history,
            remaining_bytes,
            storage_budget: remaining_bytes,
            storage_peak_requested: 0,
            reserve_bytes: reserve,
            configured_rows,
            bank_totals: [0; 3],
            future_history,
            return_history,
            future_retired_rows: 0,
            future_retired_extent_bytes: 0,
            future_scan_peak_bytes: 0,
            peak_live_rows: 0,
            last_resource: None,
            packet_resource: false,
            capacity_limit,
            current: vec![],
            previous: vec![],
            counts,
            generation_rates: if packet_config.is_some()
                && p.world > 1
                && !path
                && !window
                && (generation_staging
                    .as_ref()
                    .is_some_and(packet::GenerationStaging::can_transfer)
                    || measure_dense_owner)
            {
                vec![0; p.world as usize]
            } else {
                Vec::new()
            },
            generation_staging,
            interval_generation_v2,
            depth: 0,
            source_retries: 0,
            active_batch: admitted_batch,
            queue_batch_ceiling: admitted_batch,
            admitted_batch,
            batch_recovery,
            batch_recovery_policy: Default::default(),
            batch_recoveries: 0,
            layer_stats,
            layer_stats_low,
            layer_stats_high,
            profile_spill: 0,
            profile_owner_passes: 0,
            peak_owner_lanes: 0,
            prefetched_chunks: 0,
            overlap_samples: 0,
            send,
            recv,
            route_stream,
            route_scratch,
            loop_free_route,
            exact_batch_routed_candidates: 0,
            compact_batch_routed_candidates: 0,
            batch_offsets,
            batch_offsets_host,
            batch_dense_origins,
            batch_tile,
            batch_merge_rows,
            batch_merge_enabled,
            hash_lookup_limit,
            hash_index_placement,
            hash_eager_tail,
            hash_timing_bounds,
            hash_owner_ms: 0.,
            hash_lookup_ms: 0.,
            hash_merge_ms: 0.,
            hash_lookup_directory_runs: Default::default(),
            hash_snapshot_timed_lookups: 0,
            hash_snapshot_installations: 0,
            hash_snapshot_suffix_rebuilds: 0,
            hash_snapshot_reused_prefix_rows: 0,
            hash_snapshot_reused_prefix_rebuilds: 0,
            hash_snapshot_mapped_host_installations: 0,
            hash_snapshot_device_migrations: 0,
            hash_snapshot_migrated_device_bytes: 0,
            hash_snapshot_rebuild_peak_bytes: 0,
            hash_snapshot_mapped_peak_bytes: 0,
            hash_snapshot_storage_evictions: 0,
            input_stats_bounds,
            input_valid: 0,
            input_raw_elements: 0,
            input_raw_tiles: 0,
            input_spill_elements: 0,
            input_spill_tiles: 0,
            input_empty_self: 0,
            input_empty_peer: 0,
            route_errors,
            control,
            map,
            host_owner_map: owner_map,
            dense_owner_migrations: dense::OwnerMigrations::new(),
            dense_pull_layers: 0,
            dense_pull_workspace: None,
            reuse_dense_pull_workspace: !save_all_states,
            dense_pull_workspace_reused_layers: 0,
            dense_pull_frontier_clear_bytes_avoided: 0,
            dense_first_pull_depth: None,
            dense_pull_unseen_by_rank,
            dense_tail_pull_layers: 0,
            dense_first_tail_pull_depth: None,
            dense_owner_adaptation_enabled: measure_dense_owner && packet_config.is_some(),
            dense_owner_previous_counts: Vec::new(),
            cuts,
            lanes,
            comm,
            test_oom_done: false,
            bounds_trace: std::env::var("MGBFS_SEGMENT_TEST_BOUNDS_TRACE").as_deref() == Ok("1"),
            overlap_bounds,
            exact_exchange: std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() == Ok("1"),
            transport_trace: std::env::var("MGBFS_SEGMENT_TRANSPORT_TRACE").as_deref() == Ok("1"),
            remote_records_sent: 0,
            remote_padded_records: 0,
            test_count_payload: std::env::var("MGBFS_SEGMENT_TEST_BATCH").as_deref() == Ok("1")
                && std::env::var("MGBFS_SEGMENT_TEST_HOST_FAIL").as_deref() == Ok("count-payload"),
        };
        let seed_result: Result<u32> = (|| {
            if let RootSpec::Targets(targets) = roots {
                result.install_target_roots(targets)?;
                return Ok(0);
            }
            let mut failed = 0;
            if rank == root {
                let shard_hash = if bitmap_mode {
                    if strategy == SegmentStrategy::Batch {
                        mix((h / u64::from(p.world)) >> 6)
                    } else {
                        mix(h)
                    }
                } else {
                    h
                };
                let shard = (((shard_hash as u32 as u64) * u64::from(p.shards)) >> 32) as usize;
                let seed_extent = if window {
                    result.make_segment_prepared_bounded(shard, false, 0, 1)?
                } else {
                    result.make_segment_prepared(shard, false, 0)?
                };
                if seed_extent.is_none() {
                    failed = 1
                } else {
                    let input_bytes = (p.elements as usize)
                        .checked_mul(if pack4.is_some() {
                            8
                        } else {
                            p.state_bytes as usize
                        })
                        .ok_or("BITMAP_SEED_SIZE")?;
                    let input = Buffer::new(input_bytes, d)?;
                    if let Some(codec) = &result.affine_packed {
                        input.upload(&codec.host.seed())?;
                    } else if let Some(g) = g {
                        if p.state_bytes == 1 && pack4.is_none() {
                            input.upload(&g.start.iter().map(|&v| v as u8).collect::<Vec<_>>())?;
                        } else {
                            input.upload(&g.start)?;
                        }
                    }
                    let hashes = Buffer::new(8, d)?;
                    hashes.upload(&[h])?;
                    let seg = &result.segments[shard][0];
                    crate::generic_native::checked!(cudaMemsetAsync, unsafe {
                        cudaMemsetAsync(result.control.at::<c_void>(0), 0, 4, stream)
                    })?;
                    let status = unsafe {
                        if let Some(b) = &result.bitmap {
                            if let Some(dense) = &b.dense {
                                let local = if let Some(owners) = &b.weighted_owners {
                                    let (owner, local) = owners.intervals.locate(h)?;
                                    if owner != b.owner {
                                        return Err(
                                            "BITMAP_WEIGHTED_INTERVAL_ROOT_OWNER_MISMATCH".into()
                                        );
                                    }
                                    local
                                } else {
                                    h / u64::from(p.world)
                                };
                                dense.seed(
                                    b.bits.ptr.cast(),
                                    b.owner_len,
                                    local,
                                    seg.counts.ptr.cast(),
                                    stream,
                                )?;
                                0
                            } else if let Some(packed) = result.pack4 {
                                (packed.fns.seed)(
                                    Pack4SeedArgs {
                                        dictionary: packed.dictionary,
                                        input: input.ptr.cast(),
                                        row: seg.desc.states.cast(),
                                        bits: b.bits.ptr.cast(),
                                        accepted: seg.counts.ptr.cast(),
                                        error: result.control.at(0),
                                        local: h / u64::from(p.world),
                                        owner_len: b.owner_len,
                                    },
                                    stream,
                                )
                            } else {
                                mgbfs_bitmap_seed(
                                    p.state_bytes,
                                    input.ptr,
                                    p.elements,
                                    seg.desc,
                                    b.bits.ptr.cast(),
                                    h / u64::from(p.world),
                                    seg.counts.ptr.cast(),
                                    stream,
                                )
                            }
                        } else if sorted_hash {
                            let hs = result.hash_shards[shard]
                                .as_ref()
                                .ok_or("SEGMENTED_HASH_DIRECTORY_MISSING")?;
                            mgbfs_hash_batch_seed_v2(
                                p.state_bytes,
                                p.elements,
                                input.ptr,
                                seg.sorted_view(),
                                h,
                                hs.dir.ptr.cast(),
                                hs.count_ptr(),
                                seg.counts.ptr.cast(),
                                stream,
                            )
                        } else if p.state_bytes == 1 {
                            mgbfs_segmented_accept_u8(
                                input.ptr.cast(),
                                hashes.ptr.cast(),
                                1,
                                p.elements,
                                ptr::null(),
                                0,
                                seg.desc,
                                0,
                                seg.counts.ptr.cast(),
                                ptr::null_mut(),
                                result.control.at(0),
                                stream,
                            )
                        } else {
                            mgbfs_segmented_accept_i64(
                                input.ptr.cast(),
                                hashes.ptr.cast(),
                                1,
                                p.elements,
                                ptr::null(),
                                0,
                                seg.desc,
                                0,
                                seg.counts.ptr.cast(),
                                ptr::null_mut(),
                                result.control.at(0),
                                stream,
                            )
                        }
                    };
                    crate::generic_native::checked!(mgbfs_segmented_accept_seed, status)?;
                    crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                        cudaStreamSynchronize(stream)
                    })?;
                    let mut error = 0u32;
                    crate::generic_native::checked!(cudaMemcpy, unsafe {
                        cudaMemcpy((&mut error as *mut u32).cast(), result.control.ptr, 4, 2)
                    })?;
                    if error != 0 {
                        failed = error + 1
                    } else {
                        if sorted_hash {
                            result.hash_shards[shard]
                                .as_mut()
                                .unwrap()
                                .observe(1, false);
                        }
                        result.segments[shard][0].banks[0] = 1;
                        result.bank_totals[0] = 1;
                        result.peak_live_rows = 1;
                        result.current.push(Range {
                            shard,
                            segment: 0,
                            bank: 0,
                            begin: 0,
                            end: 1,
                            logical_start: 0,
                        });
                    }
                }
            }
            Ok(failed)
        })();
        if let Some(nearest) = result.nearest.as_mut() {
            nearest.publish(&mut result.current, &result.segments, 0);
        }
        result.number_window_roots()?;
        ready.agree("seed", &seed_result, None)?;
        let failed = seed_result?;
        crate::segmented_host_ready::injected("after-seed")?;
        if target_roots {
            result.gather_target_root_counts()?;
        } else if result.vote(failed)? != 0 {
            return Err("SEGMENTED_ROOT_ADMISSION_FAILED".into());
        }
        result.global_sync.set(SyncCounts::default());
        Ok(result)
    }
}
