//! Resident generic rank: fresh per-job buffers and live device inventory.
use mgbfs_core::Result;
use mgbfs_cuda::native_owner::{cudaMemGetInfo, cudaSetDevice};
use std::{collections::BTreeMap, path::Path};
extern "C" {
    fn cudaDeviceSynchronize() -> i32;
    fn mgbfs_generic_hardware_info(device: i32, values: *mut u64) -> i32;
}
pub fn run(root: &Path, rank: u32, device: u32) -> Result<()> {
    crate::session_cache::enable();
    crate::generic_pool::activate(device as i32)?;
    let waiter = crate::session_wait::FileWaiter::new(root);
    let shutdown = root.join("shutdown");
    let path_worker = std::env::var("MGBFS_SESSION_KIND").as_deref() == Ok("path-nearest");
    let mut nearest = crate::generic_path_native::ResidentNearest::default();
    let mut previous = BTreeMap::<String, Option<String>>::new();
    for sequence in 0u64.. {
        let path = root.join(format!("job-{sequence:08}.json"));
        if !waiter.wait(&path, Some(&shutdown), None)? {
            return Ok(());
        }
        let mut command: Option<String> = None;
        let outcome = (|| -> Result<serde_json::Value> {
            let v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            if v["schema"] != 1 || v["sequence"].as_u64() != Some(sequence) {
                return Err("GENERIC_SESSION_SEQUENCE".into());
            }
            for (k, value) in std::mem::take(&mut previous) {
                match value {
                    Some(value) => std::env::set_var(k, value),
                    None => std::env::remove_var(k),
                }
            }
            let env: BTreeMap<String, String> =
                serde_json::from_value(v["env"].clone()).map_err(|e| e.to_string())?;
            if env
                .keys()
                .any(|k| !k.starts_with("MGBFS_") && !k.starts_with("NCCL_"))
            {
                return Err("GENERIC_SESSION_ENV".into());
            }
            for (k, value) in env {
                previous.insert(k.clone(), std::env::var(&k).ok());
                std::env::set_var(k, value);
            }
            crate::native_fault::reset(Some(rank), Some(device));
            crate::job_phase::set("preparing")?;
            crate::job_phase::set("control-thread-start")?;
            let _job_control = crate::job_phase::Control::start();
            crate::job_phase::set("control-thread-ready")?;
            command = v["command"].as_str().map(str::to_owned);
            if !crate::session_protocol::keep_csr_snapshot(command.as_deref()) {
                // Other jobs must retire the graph before using its memory.
                crate::segmented_distributed_native::clear_csr_resident();
                crate::generic_distributed_run::clear_csr_snapshot();
            }
            match command.as_deref() {
                Some("release-memory") => {
                    crate::generic_native::checked!(cudaSetDevice, unsafe {
                        cudaSetDevice(device as i32)
                    })?;
                    crate::generic_native::checked!(cudaDeviceSynchronize, unsafe {
                        cudaDeviceSynchronize()
                    })?;
                    nearest.clear();
                    crate::session_cache::release_idle_storage();
                    crate::generic_pool::trim_idle()?;
                    Ok(serde_json::json!({"released":true}))
                }
                Some("graph-path-nearest") if path_worker && rank == 0 => {
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    crate::generic_path_native::run_resident(&args, device, &mut nearest)
                }
                _ if path_worker => Err("GENERIC_SESSION_PATH_COMMAND".into()),
                Some("csr-rank") => {
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    if args.len() != 5 || args[1] != rank.to_string() {
                        return Err("GENERIC_SESSION_CSR_RANK".into());
                    }
                    crate::generic_distributed_run::run_csr_rank_resident(
                        Path::new(&args[0]),
                        rank,
                        Path::new(&args[2]),
                        Path::new(&args[3]),
                        Path::new(&args[4]),
                        device,
                    )?;
                    Ok(serde_json::json!({"pid":std::process::id()}))
                }
                Some("bench") => {
                    // Generic and host-NCCL reference jobs share the same healthy rank.
                    std::env::set_var(
                        "WORLD_SIZE",
                        std::env::var("MGBFS_BENCH_WORLD_SIZE").map_err(|_| "ENV_WORLD_SIZE")?,
                    );
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    if args.len() != 6 || !args[1].starts_with("lrx") {
                        return Err("GENERIC_SESSION_BENCH_ARGS".into());
                    }
                    std::env::set_var("TORCHELASTIC_RUN_ID", &args[3]);
                    match crate::reference_bench::run(args) {
                        Ok(()) => Ok(serde_json::json!({"pid":std::process::id(),"exit_code":0})),
                        Err(error) if error == "MEMORY_QUERY_DONE" => {
                            eprintln!(
                                "{}",
                                serde_json::json!({"status":"ERROR","rank":rank,"error":error})
                            );
                            Ok(
                                serde_json::json!({"pid":std::process::id(),"exit_code":1,"query_only":true}),
                            )
                        }
                        Err(error) => Err(error),
                    }
                }
                Some("inventory") => {
                    // Retained CSR allocations stay in use. Never credit them
                    // to free memory here. csr-rank verifies its key and
                    // measures headroom again after trimming idle storage.
                    crate::job_phase::set("inventory-cudaSetDevice")?;
                    crate::generic_native::checked!(cudaSetDevice, unsafe {
                        cudaSetDevice(device as i32)
                    })?;
                    crate::job_phase::set("inventory-cudaMemGetInfo")?;
                    let (mut free, mut total) = (0usize, 0usize);
                    crate::generic_native::checked!(cudaMemGetInfo, unsafe {
                        cudaMemGetInfo(&mut free, &mut total)
                    })?;
                    crate::job_phase::set("inventory-hardware-info")?;
                    let mut hw = [0u64; 8];
                    crate::generic_native::checked!(mgbfs_generic_hardware_info, unsafe {
                        mgbfs_generic_hardware_info(device as i32, hw.as_mut_ptr())
                    })?;
                    crate::job_phase::set("inventory-pool-accounting")?;
                    let cached = crate::session_cache::reusable_bytes();
                    let pooled = crate::generic_pool::available()?;
                    let warmed = crate::session_cache::warmed_communicator();
                    Ok(serde_json::json!({
                     "device":device,"free_bytes":(free as u64+cached+pooled).min(total as u64),"physical_free_bytes":free,
                     "additional_reserve_bytes":crate::generic_memory::admission_reserve_for_communicator(warmed)?,
                     "cold_additional_reserve_bytes":crate::generic_memory::admission_reserve_for_communicator(false)?,
                     "nccl_warmed":warmed,"cached_reusable_bytes":cached,"pool_reusable_bytes":pooled,"total_bytes":total,
                     "sm_count":hw[0],"compute_major":hw[1],"compute_minor":hw[2],"l2_bytes":hw[3],"warp_size":hw[4],
                     "threads_per_sm":hw[5],"threads_per_block":hw[6],"shared_bytes_per_sm":hw[7]
                    }))
                }
                Some("graph-local-plan") => {
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    if args.get(1) != Some(&device.to_string()) {
                        return Err("GENERIC_SESSION_LOCAL_PLAN_DEVICE".into());
                    }
                    crate::generic_distributed_run::local_plan(&args)
                }
                Some("graph-plan") => {
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    crate::generic_distributed_run::global_plan(&args)
                }
                Some("graph-rank") => {
                    // Backend-specific buffers are retired at shape changes, not contexts.
                    let args: Vec<String> =
                        serde_json::from_value(v["args"].clone()).map_err(|e| e.to_string())?;
                    if args.len() != 6 || args[2] != rank.to_string() {
                        return Err("GENERIC_SESSION_RANK".into());
                    }
                    let launch: serde_json::Value = serde_json::from_slice(
                        &std::fs::read(&args[1]).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    if launch["devices"][rank as usize].as_u64() != Some(device as u64) {
                        return Err("GENERIC_SESSION_DEVICE".into());
                    }
                    crate::generic_distributed_run::run(&args)?;
                    Ok(serde_json::json!({"pid":std::process::id()}))
                }
                _ => Err("GENERIC_SESSION_COMMAND".into()),
            }
        })();
        crate::job_phase::set(if outcome.is_ok() { "done" } else { "failed" })?;
        let response = match &outcome {
            Ok(v) => {
                serde_json::json!({"schema":1,"sequence":sequence,"ok":true,"result":v,"cache":crate::session_cache::stats()})
            }
            Err(e) => serde_json::json!({"schema":1,"sequence":sequence,"ok":false,"error":e}),
        };
        let destination = root.join(format!("response-{sequence:08}.json"));
        let temporary = destination.with_extension("tmp");
        std::fs::write(
            &temporary,
            serde_json::to_vec(&response).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        std::fs::rename(temporary, destination).map_err(|e| e.to_string())?;
        if let Err(error) = outcome {
            // Read-only capacity validation is a rejected plan, not a failed GPU job.
            // Keep the original error response. Never reuse a rank after a native fault.
            if !crate::session_protocol::expected_plan_rejection(
                command.as_deref(),
                &error,
                crate::native_fault::failed(),
            ) {
                return Err(error);
            }
            eprintln!("MGBFS_SESSION_PLAN_REJECTED rank={rank} sequence={sequence} command={} error={error}",command.as_deref().unwrap_or("unknown"));
        }
    }
    Ok(())
}
