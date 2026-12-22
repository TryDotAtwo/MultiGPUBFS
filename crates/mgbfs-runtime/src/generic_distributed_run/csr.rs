//! Native explicit-CSR worker. All ranks use the same exact dataset and own
//! separate outgoing shards, visited intervals and count receipts.

use super::{
    agree_segmented_communicator, distributed_bootstrap_id, parse_job_token, DistributedAdvance,
    PacketEndpoint, Plan, Signals, CANCELLED,
};
use crate::{
    segmented_distributed_native::{
        explicit_csr_abi_ready, explicit_csr_local_abi_ready, CsrSenderFilter,
        SegmentedDistributedBfs,
    },
    segmented_host_ready::HostAgreement,
};
use mgbfs_core::{
    csr::{CsrDataset, CsrShardAsset, CsrShardSpec},
    Result,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::BufWriter,
    path::Path,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

mod archive;
use archive::LayerArchive;

thread_local! {
    static SEALED: std::cell::RefCell<Option<([u8; 32], u32, u64, mgbfs_core::csr::SealedCsrShard)>> =
        const { std::cell::RefCell::new(None) };
    static VALIDATION: std::cell::RefCell<Option<mgbfs_core::csr::CsrValidation>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn clear_snapshot() {
    SEALED.with(|slot| slot.borrow_mut().take());
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u32,
    vertex_count: u64,
    root: u64,
    devices: Vec<u32>,
    batch: u32,
    max_seconds: u64,
    packet_job_token: String,
    assets: Vec<Asset>,
    #[serde(default)]
    archive_layers: bool,
    #[serde(default)]
    snapshot_max_bytes: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Asset {
    source_begin: u64,
    source_end: u64,
    edge_count: u64,
    sha256: String,
}

impl Manifest {
    fn dataset(&self) -> Result<CsrDataset> {
        if self.schema != 1 || self.assets.len() != self.devices.len() {
            return Err("CSR_MANIFEST_GEOMETRY".into());
        }
        let assets = self
            .assets
            .iter()
            .map(|asset| {
                let mut sha256 = [0; 32];
                if asset.sha256.len() != 64
                    || !asset.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
                {
                    return Err("CSR_MANIFEST_ASSET_SHA256".to_owned());
                }
                for (index, byte) in sha256.iter_mut().enumerate() {
                    let start = index * 2;
                    *byte = u8::from_str_radix(&asset.sha256[start..start + 2], 16)
                        .map_err(|_| "CSR_MANIFEST_ASSET_SHA256")?;
                }
                Ok(CsrShardAsset {
                    spec: CsrShardSpec {
                        vertex_count: self.vertex_count,
                        source_begin: asset.source_begin,
                        source_end: asset.source_end,
                        edge_count: asset.edge_count,
                    },
                    sha256,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        CsrDataset::new(self.vertex_count, assets)
    }
}

pub fn run_rank(
    manifest_path: &Path,
    rank: u32,
    asset: &Path,
    bootstrap: &Path,
    output: &Path,
) -> Result<()> {
    run_rank_impl(manifest_path, rank, asset, bootstrap, output, None)
}

pub(crate) fn run_rank_resident(
    manifest_path: &Path,
    rank: u32,
    asset: &Path,
    bootstrap: &Path,
    output: &Path,
    device: u32,
) -> Result<()> {
    run_rank_impl(manifest_path, rank, asset, bootstrap, output, Some(device))
}

fn run_rank_impl(
    manifest_path: &Path,
    rank: u32,
    asset: &Path,
    bootstrap: &Path,
    output: &Path,
    resident_device: Option<u32>,
) -> Result<()> {
    let setup = Instant::now();
    let mut shard_seconds = 0.0;
    let mut validated_structure_reused = false;
    let manifest: Manifest = serde_json::from_reader(
        File::open(manifest_path).map_err(|error| format!("CSR_MANIFEST_OPEN {error}"))?,
    )
    .map_err(|error| format!("CSR_MANIFEST_PARSE {error}"))?;
    let world = u32::try_from(manifest.devices.len()).map_err(|_| "CSR_MANIFEST_GEOMETRY")?;
    let ready = HostAgreement::new(bootstrap, rank, world)?;
    let device = manifest.devices[rank as usize];
    crate::native_fault::reset(Some(rank), Some(device));
    let _signals = Signals::new();
    let final_path = output.join("report.json");
    let prepared = (|| {
        crate::cuda_loading::validate_requested()?;
        if resident_device.is_some_and(|expected| expected != device) {
            return Err("GENERIC_SESSION_CSR_DEVICE".into());
        }
        if world == 1 && !explicit_csr_local_abi_ready() {
            return Err("CSR_LOCAL_NATIVE_ABI_UNAVAILABLE".into());
        }
        if world > 1 && !explicit_csr_abi_ready() {
            return Err("CSR_NATIVE_ABI_UNAVAILABLE".into());
        }
        if bootstrap.exists() {
            return Err("GRAPH_BOOTSTRAP_ALREADY_EXISTS".into());
        }
        if final_path.exists() {
            return Err("CSR_REPORT_ALREADY_EXISTS".into());
        }
        if std::env::var_os("MGBFS_SEGMENT_MAX_RANK_STATES").is_some() {
            return Err("CSR_WEIGHTED_RANK_CAPACITY_LIMIT_UNSUPPORTED".into());
        }
        let sender_filter = match std::env::var("MGBFS_SEGMENT_CSR_SENDER_FILTER").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => CsrSenderFilter::Off,
            Ok("1") => CsrSenderFilter::HostTile,
            Ok("device") if world > 1 => CsrSenderFilter::DeviceLayer,
            Ok("device") => CsrSenderFilter::Off,
            _ => return Err("CSR_SENDER_FILTER_OPTION".into()),
        };
        fs::create_dir_all(output).map_err(|error| format!("CSR_REPORT_DIRECTORY {error}"))?;
        let dataset = manifest.dataset()?;
        let root_owner = dataset.owner_of(manifest.root).ok_or("CSR_ROOT_RANGE")?;
        let token = parse_job_token(Some(&manifest.packet_job_token))?;
        let plan = Plan::explicit_csr(world, manifest.batch)?;
        if world > 1
            && (!plan.compact_transport
                || plan.dense_local_direct_rank
                || std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() != Ok("1")
                || PacketEndpoint::from_env(world, rank, Some(token))?.is_none())
        {
            return Err("CSR_REQUIRES_COMPACT_EXACT_PACKET_TRANSPORT".into());
        }
        let opening = Instant::now();
        let shard = if let Some(limit) = manifest.snapshot_max_bytes {
            if resident_device.is_none() {
                return Err("CSR_SNAPSHOT_REQUIRES_RESIDENT".into());
            }
            SEALED.with(|slot| -> Result<_> {
                let mut cached = slot.borrow_mut();
                if let Some((id, owner, cap, file)) = cached.as_ref() {
                    if *id == dataset.identity() && *owner == rank && *cap == limit {
                        validated_structure_reused = true;
                        return file.reopen_sealed();
                    }
                }
                *cached = None;
                let file = dataset.sealed_rank(rank as usize, asset, limit)?;
                let shard = file.reopen_sealed()?;
                *cached = Some((dataset.identity(), rank, limit, file));
                Ok(shard)
            })?
        } else if resident_device.is_some() {
            clear_snapshot();
            VALIDATION.with(|slot| -> Result<_> {
                let (shard, reused) =
                    dataset.reopen_rank(rank as usize, asset, slot.borrow().as_ref())?;
                validated_structure_reused = reused;
                slot.replace(Some(shard.validation()));
                Ok(shard)
            })?
        } else {
            dataset.open_rank(rank as usize, asset)?
        };
        shard_seconds = opening.elapsed().as_secs_f64();
        let identity: String = dataset
            .identity()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let owner_ends = dataset.owner_ends().collect::<Vec<_>>();
        let descriptor = json!({
            "schema": 1,
            "kind": "explicit-outgoing-csr",
            "runtime": crate::segmented_host_ready::runtime_identity()?,
            "csr_dataset_identity": identity,
            "snapshot_max_bytes": manifest.snapshot_max_bytes,
            "vertex_count": manifest.vertex_count,
            "edge_count": dataset.edge_count(),
            "owner_ends": owner_ends,
            "root": manifest.root,
            "root_owner": root_owner,
            "devices": manifest.devices,
            "plan": plan,
            "max_seconds": manifest.max_seconds,
            "packet_job_token": token,
            "archive_layers": manifest.archive_layers,
            "csr_sender_filter": sender_filter != CsrSenderFilter::Off,
            "csr_sender_filter_strategy": sender_filter.name(),
        });
        let archive = manifest
            .archive_layers
            .then(|| LayerArchive::new(output, rank))
            .transpose()?;
        Ok((
            shard,
            owner_ends,
            plan,
            token,
            descriptor,
            archive,
            sender_filter,
        ))
    })();
    let prepared_seconds = setup.elapsed().as_secs_f64();
    ready.agree(
        "arguments",
        &prepared,
        prepared
            .as_ref()
            .ok()
            .map(|(_, _, _, _, descriptor, _, _)| descriptor),
    )?;
    let (shard, owner_ends, plan, token, descriptor, mut archive, sender_filter) = prepared?;
    let resident = resident_device.is_some()
        && std::env::var("MGBFS_SEGMENT_CSR_ADJACENCY").as_deref() != Ok("host")
        && sender_filter != CsrSenderFilter::HostTile;
    if resident {
        // The freshly opened shard has passed full-byte validation above.
        // Dataset identity includes every SHA, extent and ordered owner end.
        let key = json!({
            "schema": 1,
            "dataset": descriptor["csr_dataset_identity"],
            "sealed": manifest.snapshot_max_bytes.is_some(),
            "runtime": descriptor["runtime"],
            "plan": descriptor["plan"],
            "archive_layers": manifest.archive_layers,
            "environment": std::env::vars().filter(|(key, _)| {
                (key.starts_with("MGBFS_") || key.starts_with("NCCL_"))
                    && !key.starts_with("MGBFS_JOB_")
                    && !matches!(key.as_str(), "MGBFS_SEGMENT_PACKET_CONTROL_ADDR" | "MGBFS_SEGMENT_PACKET_BIND_ADDR")
            }).collect::<std::collections::BTreeMap<_,_>>(),
            "local_claim": std::env::var("MGBFS_SEGMENT_CSR_LOCAL_CLAIM").ok(),
            "rank": rank,
            "device": device,
            "devices": manifest.devices,
        });
        crate::segmented_distributed_native::prepare_csr_resident(key.to_string());
    } else {
        crate::segmented_distributed_native::clear_csr_resident();
    }
    agree_segmented_communicator(&ready, &manifest.devices, rank)?;
    let id = distributed_bootstrap_id(bootstrap, rank)?;
    let reused_communicator = crate::session_cache::warmed_communicator();
    // Validate the parked generation before begin resets its per-job permit.
    crate::session_cache::begin(format!("explicit-csr:{device}:{rank}:{plan:?}"));
    crate::generic_native::checked!(cudaSetDevice, unsafe {
        mgbfs_cuda::native_owner::cudaSetDevice(device as i32)
    })?;
    if resident {
        crate::generic_native::checked!(cudaDeviceSynchronize, unsafe {
            mgbfs_cuda::ffi::cudaDeviceSynchronize()
        })?;
        crate::session_cache::release_unused_buffers();
    }
    crate::generic_pool::trim_idle()?;
    if resident {
        let free = crate::session_cache::csr_physical_free()?;
        let reserve =
            crate::generic_memory::admission_reserve_for_communicator(reused_communicator)?;
        crate::segmented_distributed_native::admit_csr_resident(free, reserve)?;
    }
    let construction_start = setup.elapsed().as_secs_f64();
    let mut bfs = SegmentedDistributedBfs::new_csr(
        shard,
        &owner_ends,
        manifest.root,
        device,
        rank,
        plan,
        &id,
        token,
        sender_filter,
        &ready,
    )?;

    let setup_seconds = setup.elapsed().as_secs_f64();
    let gather = (|| {
        crate::job_phase::set("bfs")?;
        collect_layers(
            &mut bfs,
            manifest.vertex_count,
            manifest.max_seconds,
            archive.as_mut(),
        )
    })();
    let evidence = match gather {
        Ok(evidence) => evidence,
        Err(error) => {
            bfs.signal_packet_failure();
            return Err(error);
        }
    };
    let archive_receipt = archive.as_ref().map(LayerArchive::receipt);
    let result_identity = json!({
        "csr_dataset_identity": descriptor["csr_dataset_identity"],
        "root": manifest.root,
        "status": evidence.status,
        "reason": evidence.reason,
        "layer_sizes": evidence.layer_sizes,
        "archive_through_depth": archive_receipt.as_ref().map(|receipt| &receipt["completed_through_depth"]),
    });
    let mut report = json!({
        "schema": 1,
        "backend": "EXPERIMENTAL_EXPLICIT_CSR_RANK_PUSH",
        "result_contract": if manifest.archive_layers { "layer_counts_and_rank_frontiers" } else { "layer_counts" },
        "rank": rank,
        "world": world,
        "device": device,
        "csr_dataset_identity": descriptor["csr_dataset_identity"],
        "vertex_count": manifest.vertex_count,
        "edge_count": descriptor["edge_count"],
        "root": manifest.root,
        "root_owner": descriptor["root_owner"],
        "source_extent": [manifest.assets[rank as usize].source_begin, owner_ends[rank as usize]],
        "status": evidence.status,
        "reason": evidence.reason,
        "layer_sizes": evidence.layer_sizes,
        "visited_count": evidence.visited_count,
        "completed_through_depth": evidence.layer_sizes.len() - 1,
        "bfs_seconds": evidence.bfs_seconds,
        "layer_committed_seconds": evidence.committed,
        "setup_seconds": setup_seconds,
        "csr_setup": {
            "shard_verified_seconds": shard_seconds,
            "structure_reused": validated_structure_reused,
            "sealed_snapshot": manifest.snapshot_max_bytes.is_some(),
            "sealed_snapshot_reused": manifest.snapshot_max_bytes.is_some() && validated_structure_reused,
            "other_preparation_seconds": prepared_seconds - shard_seconds,
            "agreement_and_admission_seconds": construction_start - prepared_seconds,
            "construction_seconds": setup_seconds - construction_start,
        },
        "segment_memory": bfs.memory_geometry(),
        "plan": descriptor["plan"],
    });
    if let Some(receipt) = archive_receipt {
        report["frontier_archive"] = receipt;
    }
    if resident_device.is_some() {
        report["csr_resident"] = bfs.csr_resident_receipt().ok_or("CSR_RESIDENT_PRODUCER")?;
    }
    publish(
        &bfs,
        &ready,
        &final_path,
        &report,
        &result_identity,
        rank,
        archive.as_mut(),
    )?;
    if resident {
        bfs.retain_csr_resident();
    }
    bfs.permit_quiesced_reuse();
    Ok(())
}

struct Counts {
    status: &'static str,
    reason: String,
    layer_sizes: Vec<u64>,
    visited_count: u64,
    committed: Vec<f64>,
    bfs_seconds: f64,
}

fn collect_layers(
    bfs: &mut SegmentedDistributedBfs,
    domain: u64,
    seconds: u64,
    mut archive: Option<&mut LayerArchive>,
) -> Result<Counts> {
    let start = Instant::now();
    let budget = Duration::from_secs(seconds);
    let stop = || {
        if CANCELLED.load(Ordering::Relaxed) || crate::job_phase::cancelled() {
            1
        } else if seconds > 0 && start.elapsed() >= budget {
            2
        } else {
            0
        }
    };
    let mut layer_sizes = vec![1];
    let mut committed = vec![0.0];
    let mut visited_count = 1u64;
    let mut boundary_stop = bfs.collective_stop(stop())?;
    let mut archive_ok = append_archive_layer(bfs, &mut archive)?;
    let (status, reason) = loop {
        let depth = layer_sizes.len() as u64 - 1;
        crate::native_fault::layer(depth + 1, depth);
        if !archive_ok {
            break ("INCOMPLETE", "CSR_FRONTIER_ARCHIVE_WRITE".into());
        }
        if let Some(reason) = stop_reason(boundary_stop) {
            break ("INCOMPLETE", reason);
        }
        match bfs.advance_with_stop(stop, &mut boundary_stop)? {
            DistributedAdvance::Layer { global, .. } => {
                visited_count = visited_count
                    .checked_add(global)
                    .filter(|&count| count <= domain)
                    .ok_or("CSR_VISITED_COUNT_EXCEEDS_DOMAIN")?;
                layer_sizes.push(global);
                committed.push(start.elapsed().as_secs_f64());
                crate::native_fault::completed(depth + 1);
                archive_ok = append_archive_layer(bfs, &mut archive)?;
            }
            DistributedAdvance::Complete => break ("COMPLETE", "FRONTIER_EXHAUSTED".to_owned()),
            DistributedAdvance::Resource { fatal } => {
                let reason =
                    stop_reason(boundary_stop).unwrap_or_else(|| format!("RESOURCE_{fatal}"));
                break ("INCOMPLETE", reason);
            }
        }
    };
    Ok(Counts {
        status,
        reason,
        layer_sizes,
        visited_count,
        committed,
        bfs_seconds: start.elapsed().as_secs_f64(),
    })
}

fn append_archive_layer(
    bfs: &mut SegmentedDistributedBfs,
    archive: &mut Option<&mut LayerArchive>,
) -> Result<bool> {
    match archive.as_deref_mut() {
        Some(archive) => archive.append_layer(bfs),
        None => Ok(true),
    }
}

fn stop_reason(code: u32) -> Option<String> {
    match code {
        0 => None,
        1 => Some("CANCELLED".into()),
        2 => Some("DEADLINE".into()),
        _ => Some(format!("RESOURCE_{code}")),
    }
}

fn publish(
    bfs: &SegmentedDistributedBfs,
    ready: &HostAgreement,
    final_path: &Path,
    report: &Value,
    identity: &Value,
    rank: u32,
    mut archive: Option<&mut LayerArchive>,
) -> Result<()> {
    let temporary = final_path.with_file_name(format!(
        ".csr-report-rank-{rank}-{}.tmp",
        std::process::id()
    ));
    let mut owns_temporary = false;
    let mut owns_final = false;
    let prepared = (|| {
        crate::job_phase::set("retiring")?;
        crate::segmented_host_ready::injected("finish-prepare")?;
        bfs.quiesce()?;
        if let Some(archive) = archive.as_deref() {
            archive.sync()?;
        }
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("CSR_REPORT_STAGE rank={rank} {error}"))?;
        owns_temporary = true;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, report).map_err(|error| error.to_string())?;
        writer
            .into_inner()
            .map_err(|error| error.to_string())?
            .sync_all()
            .map_err(|error| format!("CSR_REPORT_SYNC rank={rank} {error}"))
    })();
    let outcome = (|| {
        ready.agree("finish-prepared", &prepared, Some(identity))?;
        prepared?;
        let published = (|| {
            crate::segmented_host_ready::injected("finish-publish")?;
            if let Some(archive) = archive.as_deref_mut() {
                archive.link()?;
            }
            // Publish the complete file atomically; a wrong shared rank output
            // directory must refuse without overwriting or removing a receipt.
            fs::hard_link(&temporary, final_path)
                .map_err(|error| format!("CSR_REPORT_PUBLISH rank={rank} {error}"))?;
            owns_final = true;
            Ok(())
        })();
        ready.agree("finish-published", &published, Some(identity))?;
        published
    })();
    if owns_temporary {
        let _ = fs::remove_file(temporary);
    }
    if outcome.is_err() && owns_final {
        let _ = fs::remove_file(final_path);
    }
    if outcome.is_ok() {
        if let Some(archive) = archive {
            archive.keep();
        }
    }
    outcome
}
