#![recursion_limit = "256"]

use std::{fs::File, io::BufReader, path::PathBuf};

#[cfg(all(feature = "cuda", target_os = "linux"))]
extern "C" {
    fn mgbfs_segmented_abi_version() -> u32;
    fn mgbfs_segmented_strategy_abi_version() -> u32;
}
fn segmented_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        unsafe { mgbfs_segmented_abi_version() == 3 }
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn segmented_warp_abi_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        unsafe { mgbfs_segmented_strategy_abi_version() == 1 }
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn native_nearest_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        mgbfs_runtime::generic_path_native::available()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn native_bidirectional_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        mgbfs_runtime::generic_path_native::bidirectional_available()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn native_compact_forward_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        native_nearest_ready()
            && mgbfs_runtime::generic_distributed_native::compact_path_available()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn native_compact_bidirectional_ready() -> bool {
    native_compact_forward_ready()
        && native_bidirectional_ready()
        && native_window_bidirectional_ready()
}

fn native_window_bidirectional_ready() -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        mgbfs_runtime::generic_path_native::window_bidirectional_available()
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn explicit_csr_ready(_local: bool) -> bool {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        if _local {
            mgbfs_runtime::generic_distributed_run::explicit_csr_local_abi_ready()
        } else {
            mgbfs_runtime::generic_distributed_run::explicit_csr_abi_ready()
        }
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        false
    }
}

fn execute() -> Result<(), (i32, String)> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    mgbfs_runtime::generic_distributed_run::startup_trace("cli-main-enter").map_err(|e| (1, e))?;
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if matches!(
        args.first().and_then(|x| x.to_str()),
        Some("run")
            | Some("bench")
            | Some("session")
            | Some("graph")
            | Some("graph-info")
            | Some("graph-plan")
            | Some("graph-rooted-capacity-geometry")
            | Some("graph-local-plan")
            | Some("graph-rank")
            | Some("csr-rank")
            | Some("graph-session")
            | Some("graph-count")
            | Some("graph-path-nearest")
    ) {
        match mgbfs_runtime::cuda_loading::configure_cli_before_cuda() {
            Ok(true) => {
                // CUDA-linked constructors may run before main. Replace this
                // process once so EAGER is inherited before those constructors.
                // exec preserves the launch PID/rank; no initialized BFS exists.
                use std::os::unix::process::CommandExt;
                let executable =
                    std::env::current_exe().map_err(|e| (2, format!("CUDA_LOADING_EXEC: {e}")))?;
                mgbfs_runtime::generic_distributed_run::startup_trace("cli-eager-reexec")
                    .map_err(|e| (1, e))?;
                let error = std::process::Command::new(executable).args(&args).exec();
                return Err((2, format!("CUDA_LOADING_EXEC: {error}")));
            }
            Ok(false) => (),
            Err(error) => {
                // Ranks report rejected settings through configuration agreement.
                if std::env::var_os("RANK").is_none()
                    && args.first().and_then(|arg| arg.to_str()) != Some("csr-rank")
                {
                    return Err((2, error));
                }
            }
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    mgbfs_runtime::generic_distributed_run::startup_trace("cli-policy-ready")
        .map_err(|e| (1, e))?;

    match args.first().and_then(|x| x.to_str()) {
        Some("graph-count") if args.len()==1 => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            mgbfs_runtime::generic_distributed_run::visible_count().map_err(|e|(1,e))?;
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }
        Some("graph-session") if args.len()==4 => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            {let rank=args[2].to_str().ok_or((2,"SESSION_RANK_ENCODING".into()))?.parse::<u32>().map_err(|_|(2,"SESSION_RANK".into()))?;
             let device=args[3].to_str().ok_or((2,"SESSION_DEVICE_ENCODING".into()))?.parse::<u32>().map_err(|_|(2,"SESSION_DEVICE".into()))?;
             mgbfs_runtime::generic_session::run(&PathBuf::from(&args[1]),rank,device).map_err(|e|(1,e))?;}
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }
        Some("key-info") if args.len() == 1 => println!("{}", key_info()),

        Some("csr-rank") => {
            if args.len() != 6 {
                return Err((2, "CLI_USAGE: mgbfs csr-rank <manifest.json> <rank> <rank-local.csr> <bootstrap> <output-dir>".into()));
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                let rank = args[2].to_str().and_then(|value| value.parse().ok())
                    .ok_or((2, "CLI_CSR_RANK".into()))?;
                mgbfs_runtime::generic_distributed_run::run_csr_rank(
                    std::path::Path::new(&args[1]), rank, std::path::Path::new(&args[3]),
                    std::path::Path::new(&args[4]), std::path::Path::new(&args[5]),
                ).map_err(|error| (1, error))?;
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            return Err((2, "CLI_CSR_REQUIRES_LINUX_CUDA".into()));
        }

        Some("graph-path-nearest") if args.len()==2 => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            {
                let query = args[1].clone().into_string().map_err(|_| (2,"CLI_GRAPH_ARGUMENT_ENCODING".into()))?;
                mgbfs_runtime::generic_path_native::run(&[query]).map_err(|e| (1,e))?;
            }
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }

        Some("graph-rooted-capacity-geometry") => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            {let paths=args[1..].iter().map(|v|v.clone().into_string().map_err(|_|(2,"CLI_GRAPH_ARGUMENT_ENCODING".into()))).collect::<Result<Vec<_>,_>>()?;
             mgbfs_runtime::generic_distributed_run::rooted_capacity_geometry(&paths).map_err(|e|(1,e))?;}
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }
        Some(command @ ("graph-info" | "graph-plan" | "graph-local-plan" | "graph-rank")) => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            {let paths=args[1..].iter().map(|v|v.clone().into_string().map_err(|_|(2,"CLI_GRAPH_ARGUMENT_ENCODING".into()))).collect::<Result<Vec<_>,_>>()?;
             if command=="graph-info"{mgbfs_runtime::generic_distributed_run::info(&paths)}else if command=="graph-local-plan"{mgbfs_runtime::generic_distributed_run::local_info(&paths)}else if command=="graph-plan"{mgbfs_runtime::generic_distributed_run::global_info(&paths)}else{mgbfs_runtime::generic_distributed_run::run(&paths)}.map_err(|e|(1,e))?;}
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }
        Some("graph") => {
            #[cfg(all(feature="cuda",target_os="linux"))]
            {let paths=args[1..].iter().map(|v|v.clone().into_string().map_err(|_|(2,"CLI_GRAPH_ARGUMENT_ENCODING".into()))).collect::<Result<Vec<_>,_>>()?;
             mgbfs_runtime::generic_run::run(&paths).map_err(|e|(1,e))?;}
            #[cfg(not(all(feature="cuda",target_os="linux")))]
            return Err((2,"CLI_GRAPH_REQUIRES_LINUX_CUDA".into()));
        }
        Some("session") if args.len() == 2 => {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            mgbfs_runtime::session_worker::run(&PathBuf::from(&args[1])).map_err(|e| (1, e))?;
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            return Err((2, "CLI_SESSION_REQUIRES_LINUX_CUDA".into()));
        }
        Some("run") if args.len() == 5 => {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                let paths = args[1..].iter().map(|x| x.clone().into_string()
                    .map_err(|_| (2, "CLI_RUN_ARGUMENT_ENCODING".into())))
                    .collect::<Result<Vec<_>, _>>()?;
                mgbfs_runtime::reference_bench::run_config(paths[0].clone(), paths[1].clone(),
                    paths[2].clone(), paths[3].clone()).map_err(|e| (1, e))?;
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            return Err((2, "CLI_RUN_REQUIRES_LINUX_CUDA".into()));
        }
        Some("run") => return Err((2,
            "CLI_USAGE: mgbfs run <config.json> <bootstrap> <archive-prefix> <output-dir>".into())),
        Some("--help") | Some("-h") if args.len() == 1 => {
            println!("mgbfs graph <graph.json> <output-dir> [--device N] [--capacity N] [--seconds N]\nGeneral exact GPU path currently supports one device; directed graphs retain all visited states.\n");
            println!("mgbfs bench --manifest <matrix.json> <batch> <bootstrap> <archive-prefix> <output-dir> [--search-only]\nManifest input uses the same benchmark runtime; it is not the production RunConfigV1 dispatcher.");
            println!("mgbfs run <config.json> <bootstrap> <archive-prefix> <output-dir>\nRun currently supports unit-depth matrix states, two producer banks, exact candidate slot capacity and aligned pinned slots; other contracts fail explicitly.\nmgbfs verify <archive>\nmgbfs preflight --offline <config.json>\nmgbfs bench --reference <sN|uNmM> <batch> <bootstrap> <archive-prefix> <output-dir> [--search-only]\nReference bench requires a Linux CUDA build and torchrun topology; archive is enabled unless --search-only is explicit.\nOffline preflight validates only the configuration, not device memory or hardware readiness.\nHardware preflight/calibrate are not connected yet.");
        }
        Some("bench") if (args.len() == 7 || (args.len() == 8 && args[7] == "--search-only"))
            && (args[1] == "--reference" || args[1] == "--manifest") => {
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            match std::env::var("MGBFS_MACRO_DEPTH").as_deref() {
                Ok("1") | Err(std::env::VarError::NotPresent) => (),
                Ok(value) if value.parse::<u32>().is_ok_and(|depth| depth > 1)
                    && std::env::var("WORLD_SIZE").as_deref() == Ok("1") => (),
                _ => return Err((2, "CLI_BENCH_MACRO_DEPTH_UNAVAILABLE".into())),
            }
            if args.len() == 8 {
                // Explicit alternative output contract, never an implicit fallback.
                std::env::set_var("MGBFS_BENCH_SKIP_ARCHIVE", "1");
                std::env::set_var("MGBFS_SEARCH_ONLY", "1");
                std::env::set_var("MGBFS_ARCHIVE_STREAM", "0");
            } else {
              std::env::remove_var("MGBFS_SEARCH_ONLY");
              #[cfg(not(all(feature = "cuda", target_os = "linux")))]
              match std::env::var("MGBFS_BENCH_SKIP_ARCHIVE") {
                Err(std::env::VarError::NotPresent) => (),
                Ok(value) if value == "0" => (),
                _ => return Err((2, "CLI_BENCH_ARCHIVE_REQUIRED".into())),
              }
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                let launch = std::iter::once("mgbfs-bench".to_string())
                    .map(Ok)
                    .chain(args[2..7].iter().map(|s| s.clone().into_string()
                        .map_err(|_| (2, "CLI_BENCH_ARGUMENT_ENCODING".into()))))
                    .collect::<Result<Vec<_>, _>>()?;
                if args[1] == "--manifest" {
                    mgbfs_runtime::reference_bench::run_manifest(launch).map_err(|e| (1, e))?;
                } else {
                    mgbfs_runtime::reference_bench::run(launch).map_err(|e| (1, e))?;
                }
            }
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            return Err((2, "CLI_BENCH_REQUIRES_LINUX_CUDA".into()));
        }
        Some("bench") => return Err((2,
            "CLI_USAGE: mgbfs bench --reference <sN|uNmM> <batch> <bootstrap> <archive-prefix> <output-dir>".into()
        )),
        Some("preflight") if args.len() == 3 && args[1] == "--offline" => {
            let file = File::open(PathBuf::from(&args[2]))
                .map_err(|e| (1, format!("CONFIG_OPEN: {e}")))?;
            let config: mgbfs_core::config::RunConfigV1 =
                serde_json::from_reader(BufReader::new(file))
                    .map_err(|e| (1, format!("CONFIG_PARSE: {e}")))?;
            let digest = config.digest().map_err(|e| (1, e))?;
            let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            println!(
                "{}",
                serde_json::json!({
                    "status": "CONFIG_VALIDATED", "scope": "offline_config_only",
                    "hardware_ready": false, "config_digest": hex,
                    "unchecked": ["device_and_build_queries", "free_vram", "pinned_ram", "disk_extents", "runtime_backend_support"]
                })
            );
        }
        Some("preflight") => return Err((
            2,
            "CLI_USAGE: mgbfs preflight --offline <config.json>; hardware preflight unavailable"
                .into(),
        )),
        Some("verify") if args.len() == 2 => {
            let path = PathBuf::from(&args[1]);
            let file = File::open(&path).map_err(|e| (1, format!("ARCHIVE_OPEN: {e}")))?;
            mgbfs_runtime::archive::verify_reader(&mut BufReader::with_capacity(65536, file))
                .map_err(|e| (1, e))?;
            println!(
                "{}",
                serde_json::json!({"status": "VERIFIED", "archive": path,
                "scope": "committed_archive_checksums_and_counts"})
            );
        }
        Some("verify") | None => return Err((2, "CLI_USAGE: mgbfs verify <archive>".into())),
        _ => return Err((2, "CLI_COMMAND_UNAVAILABLE".into())),
    }
    Ok(())
}

fn key_info() -> serde_json::Value {
    let dynamic_packed_program=mgbfs_runtime::segmented_strategy::affine_packed_dynamic_program_abi_ready();
    let affine_binary = mgbfs_runtime::segmented_strategy::bitmap_dense_affine_binary_abi_ready();
    let affine_sparse = mgbfs_runtime::segmented_strategy::bitmap_dense_affine_sparse_abi_ready();
    let weighted_rotation_degree = if segmented_abi_ready() {
        mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_rotation_max_degree()
    } else {
        0
    };
    let weighted_rotation_multiset_degree = if segmented_abi_ready() {
        mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_rotation_multiset_max_degree()
    } else {
        0
    };
    use serde_json::Value;

    let fields = [
        ("schema", Value::from(1)),
        ("graph_path_nearest_v1", Value::from(native_nearest_ready())),
        ("graph_path_nearest_distributed_v1", Value::from(native_nearest_ready())),
        ("graph_path_segmented_nearest_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_nearest_abi_ready())),
        ("path_queue_envelope_v1", Value::from(segmented_abi_ready())),
        ("rooted_default_hash_geometry_v1", Value::from(segmented_abi_ready())),
        ("path_parent_host_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_nearest_abi_ready())),
        ("graph_path_segmented_nearest_bidirectional_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_bidirectional_nearest_abi_ready())),
        ("graph_path_nearest_bidirectional_v1", Value::from(native_bidirectional_ready())),
        ("graph_path_window_forward_v1", Value::from(native_nearest_ready())),
        ("graph_path_segmented_window_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_window_abi_ready(false))),
        ("graph_path_segmented_window_bidirectional_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_window_abi_ready(true))),
        ("graph_path_compact_forward_v1", Value::from(native_compact_forward_ready())),
        ("graph_path_compact_bidirectional_v1", Value::from(native_compact_bidirectional_ready())),
        ("graph_path_window_bidirectional_v1", Value::from(native_window_bidirectional_ready())),
        ("graph_path_nearest_resident_v1", Value::from(native_nearest_ready())),
        ("lossless_bitpack128_feistel_v1", Value::from(cfg!(all(feature="cuda",target_os="linux")))),
        ("resident_plan_rejection_v1", Value::from(cfg!(all(feature="cuda",target_os="linux")))),
        ("segmented24_v1", Value::from(cfg!(all(feature="cuda",target_os="linux")))),
        ("segmented32_v2", Value::from(segmented_abi_ready())),
        ("segmented_memory_presets_v1", Value::from(segmented_abi_ready())),
        ("graph_profile_terminal_evidence_v1", Value::from(segmented_abi_ready())),
        ("graph_profile_soft_deadline_v1", Value::from(segmented_abi_ready())),
        ("graph_profile_hash_footprint_v1", Value::from(segmented_abi_ready())),
        ("graph_save_all_states_v1", Value::from(segmented_abi_ready())),
        ("graph_state_archive_rank_budget_v1", Value::from(segmented_abi_ready())),
        ("graph_profile_state_archive_v1", Value::from(segmented_abi_ready())),
        ("segmented_resident_alphabet8_v1", Value::from(segmented_abi_ready())),
        ("segmented_exact_exchange_v1", Value::from(segmented_abi_ready())),
        ("segmented_loop_free_route_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_loop_free_route_abi_ready())),
        ("segmented_compact_loop_free_route_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_compact_loop_free_route_abi_ready())),
        ("segmented_compact_boundary_wide_filter_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::segmented_compact_boundary_wide_filter_abi_ready())),
        ("segmented_hash_history_retention_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_packed_affine_future_union_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::packed_future_history_abi_ready())),
        ("segmented_packed_affine_future_image_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::packed_future_history_abi_ready())),
        ("segmented_future_history_v3", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::future_history_abi_ready())),
        ("segmented_return_radius_history_v1", Value::from(segmented_abi_ready())),
        ("segmented_batch_return_radius_history_v1", Value::from(mgbfs_runtime::segmented_strategy::batch_return_radius_abi_ready())),
        ("segmented_packed_affine_return_radius_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_return_radius_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        ("segmented_exact_cold_history_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_exact_cold_history_tmpfs_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_exact_cold_history_tmpfs_cgroup_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_exact_cold_history_tmpfs_archive_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_exact_cold_history_tmpfs_groups_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_exact_cold_history_rank_budget_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::batch_abi_ready())),
        ("segmented_network_agreement_v1", Value::from(segmented_abi_ready())),
        ("segmented_hash_series_v1", Value::from(mgbfs_runtime::segmented_strategy::hash_series_abi_ready())),
        ("segmented_generator_reduction_v1", Value::from(segmented_abi_ready())),
        ("segmented_generator_constant_components_v1", Value::from(segmented_abi_ready())),
        ("segmented_matrix_generator_reduction_v1", Value::from(segmented_abi_ready())),
        ("segmented_binary_orbit_generator_reduction_v1", Value::from(segmented_abi_ready())),
        ("segmented_generation_transfer_v1", Value::from(mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("segmented_generation_serialized_v1", Value::from(mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("segmented_generation_serialized_budget_v1", Value::from(mgbfs_runtime::segmented_strategy::generation_serialized_budget_abi_ready())),
        ("segmented_hash_generation_receipt_v1", Value::from(mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("segmented_packet_transport_v1", Value::from(mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("segmented_explicit_csr_v1", Value::from(explicit_csr_ready(false))),
        ("segmented_explicit_csr_local_v1", Value::from(explicit_csr_ready(true))),
        ("segmented_explicit_csr_resident_v1", Value::from(explicit_csr_ready(false) || explicit_csr_ready(true))),
        ("segmented_explicit_csr_sealed_snapshot_v1", Value::from(explicit_csr_ready(false) || explicit_csr_ready(true))),
        ("graph_segmented_owner_pin_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("segmented_wide_sender_filter_v1", Value::from(mgbfs_runtime::segmented_strategy::segmented_wide_sender_filter_abi_ready())),
        ("segmented_wide_sender_filter_auto_v1", Value::from(mgbfs_runtime::segmented_strategy::segmented_wide_sender_filter_abi_ready())),
        ("segmented_strategies_v1", serde_json::json!({"atomic":segmented_abi_ready(),"warp":segmented_warp_abi_ready(),"batch":mgbfs_runtime::segmented_strategy::batch_abi_ready()})),
        ("segmented_warp_hash_safe_v1", Value::from(mgbfs_runtime::segmented_strategy::warp_safe_abi_ready())),
        ("bitmap_pack4_experimental_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_pack4_abi_ready())),
        ("bitmap_pack4_adaptive_v2", Value::from(mgbfs_runtime::segmented_strategy::bitmap_pack4_abi_ready())),
        ("bitmap_owner_immutable_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_immutable_abi_ready())),
        ("bitmap_dense_frontier_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_frontier_abi_ready())),
        ("bitmap_dense_ranked_colors_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_ranked_colors_abi_ready())),
        ("bitmap_dense_ranked_colors_archive_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_ranked_colors_archive_abi_ready())),
        ("bitmap_dense_grouped_colors_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_grouped_colors_abi_ready())),
        ("bitmap_dense_local_ranked_colors_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_ranked_colors_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_local_direct_rank_abi_ready())),
        ("bitmap_dense_local_direct_rank_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_local_direct_rank_abi_ready())),
        ("bitmap_dense_local_direct_archive_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_local_direct_rank_abi_ready())),
        ("bitmap_dense_generation_transfer_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_generation_transfer_abi_ready())),
        ("bitmap_dense_owner_adaptation_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_frontier_abi_ready() && mgbfs_runtime::segmented_strategy::packet_transport_abi_ready())),
        ("bitmap_dense_direct_owner_adaptation_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_product_rank_abi_ready())),
        ("bitmap_dense_grouped_prefix_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_grouped_prefix_abi_ready())),
        ("bitmap_dense_wide_index_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_wide_index_abi_ready())),
        ("dihedral_frontier_v2", Value::from(mgbfs_runtime::segmented_strategy::dihedral_frontier_abi_ready())),
        ("graded_permutation_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::graded_permutation_pull_abi_ready())),
        ("rolling_graded_permutation_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_permutation_pull_abi_ready())),
        ("lifted_tuple_grade_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_pull_abi_ready())),
        ("lifted_tuple_grade_word_v1", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_word_abi_ready())),
        ("rolling_graded_affine_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_affine_pull_abi_ready())),
        ("rolling_graded_affine_word_v1", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_affine_word_abi_ready())),
        ("rolling_graded_permutation_word_v1", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_permutation_word_abi_ready())),
        ("graded_permutation_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::graded_permutation_push_metadata_bytes())),
        ("graded_permutation_compact_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::graded_permutation_compact_push_metadata_bytes())),
        ("graded_permutation_compact_cost_width", Value::from(mgbfs_runtime::segmented_strategy::graded_permutation_compact_cost_width())),
        ("lifted_tuple_grade_compact_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_compact_push_metadata_bytes())),
        ("lifted_tuple_grade_rolling_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_rolling_push_metadata_bytes())),
        ("lifted_tuple_grade_word_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_word_push_metadata_bytes())),
        ("rolling_graded_permutation_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_permutation_push_metadata_bytes())),
        ("rolling_graded_affine_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_affine_push_metadata_bytes())),
        ("rolling_graded_affine_word_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_affine_word_push_metadata_bytes())),
        ("rolling_graded_permutation_word_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::rolling_graded_permutation_word_push_metadata_bytes())),
        ("lifted_tuple_grade_compact_cost_width", Value::from(mgbfs_runtime::segmented_strategy::lifted_tuple_grade_compact_cost_width())),
        ("graded_affine_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::graded_affine_pull_abi_ready())),
        ("graded_affine_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::graded_affine_push_metadata_bytes())),
        ("graded_affine_compact_push_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::graded_affine_compact_push_metadata_bytes())),
        ("graded_affine_compact_cost_width", Value::from(mgbfs_runtime::segmented_strategy::graded_affine_compact_cost_width())),
        ("ternary_permutation_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::ternary_permutation_pull_abi_ready())),
        ("ternary_permutation_hybrid_v1", Value::from(mgbfs_runtime::segmented_strategy::ternary_permutation_hybrid_abi_ready())),
        ("ternary_permutation_owned_hybrid_metadata_bytes", Value::from(mgbfs_runtime::segmented_strategy::ternary_permutation_owned_hybrid_metadata_bytes())),
        ("ternary_permutation_peer_modes_v1", Value::from(mgbfs_runtime::segmented_strategy::ternary_permutation_peer_modes_abi_ready())),
        ("ternary_permutation_dihedral_move_bytes", Value::from(mgbfs_runtime::segmented_strategy::ternary_permutation_dihedral_move_bytes())),
        ("dihedral_adjacent_rank_v1", Value::from(mgbfs_runtime::segmented_strategy::dihedral_adjacent_rank_abi_ready())),
        ("dihedral_multiset_adjacent_rank_v1", Value::from(mgbfs_runtime::segmented_strategy::dihedral_multiset_adjacent_rank_abi_ready())),
        ("dihedral_conjugate_batch_v1", Value::from(mgbfs_runtime::segmented_strategy::dihedral_conjugate_batch_abi_ready())),
        ("dihedral_frontier_arena_modes", Value::from(mgbfs_runtime::segmented_strategy::dihedral_frontier_arena_modes())),
        ("bitmap_dense_relative_adjacent_rank_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_relative_adjacent_rank_abi_ready())),
        ("bitmap_dense_product_rank_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_product_rank_abi_ready())),
        ("bitmap_dense_mixed_rank_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_rank_abi_ready())),
        ("bitmap_dense_cyclic_phase_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_cyclic_phase_abi_ready())),
        ("bitmap_dense_prime_phase_span_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_prime_phase_span_abi_ready())),
        ("bitmap_dense_affine_coordinates_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_affine_coordinates_abi_ready())),
        ("bitmap_dense_affine_interval_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_affine_coordinates_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_rank_interval_abi_ready())),
        ("segmented_affine_packed_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_abi_ready())),
        ("segmented_affine_packed_output_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        ("segmented_affine_packed_structural_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        ("segmented_affine_packed_residue_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_residue_abi_ready())),
        ("segmented_affine_packed_rooted_sparse_v2", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_residue_abi_ready())),
        ("segmented_affine_packed_rooted_synchrony_v3", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_residue_abi_ready())),
        ("segmented_affine_packed_ideal_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_ideal_abi_ready())),
        ("segmented_affine_packed_ideal_future_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::packed_ideal_future_history_abi_ready())),
        ("segmented_affine_packed_rooted_box_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_residue_abi_ready())),
        ("segmented_affine_packed_archive_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_archive_abi_ready())),
        ("segmented_affine_packed_sparse_rows_v2",Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_sparse_rows_abi_ready())),
        ("segmented_affine_packed_wide_payload_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_wide_payload_abi_ready())),
        ("segmented_affine_packed_shared_hash_prefix_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_prefix_abi_ready())),
        ("segmented_affine_packed_max_key_bytes", Value::from(mgbfs_runtime::segmented_strategy::affine_packed_key_limit())),
        ("segmented_affine_packed_max_rank_digits", Value::from(256)),
        ("segmented_affine_packed_dynamic_program_v1", Value::from(dynamic_packed_program)),
        ("segmented_affine_packed_generator_reduction_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        ("segmented_affine_packed_shared_output_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        ("segmented_affine_packed_inverse_history_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::affine_packed_output_abi_ready())),
        // Zero denotes no static byte cap, only with the dynamic feature.
        ("segmented_affine_packed_max_program_bytes", Value::from(if dynamic_packed_program {0} else {65536})),
        ("bitmap_dense_affine_layout_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_affine_layout_abi_ready())),
        // V2 changes Rust's ownership proof. Device rank/codec ABI stays V1.
        ("bitmap_dense_affine_cyclic_layout_v2", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_affine_layout_abi_ready())),
        // V3 binds Q to balanced intervals through the existing mixed-rank route.
        ("bitmap_dense_affine_interval_layout_v3", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_affine_layout_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_rank_interval_abi_ready())),
        ("bitmap_affine_implicit_prime_order_v1", Value::from(true)),
        ("bitmap_dense_affine_binary_v1", Value::from(affine_binary)),
        ("bitmap_dense_affine_sparse_v1", Value::from(affine_sparse)),
        // Request semantics are implemented in Rust. Also require the requested decoder above.
        ("bitmap_dense_affine_delta_v1", Value::from(affine_binary || affine_sparse)),
        ("segmented_compact_csr_split_local_v1", Value::from(mgbfs_runtime::segmented_strategy::segmented_compact_csr_split_local_abi_ready())),
        ("segmented_compact_csr_remote_only_v1", Value::from(mgbfs_runtime::segmented_strategy::segmented_compact_csr_remote_only_abi_ready())),
        ("segmented_compact_csr_remote_only_auto_v1", Value::from(mgbfs_runtime::segmented_strategy::segmented_compact_csr_remote_only_auto_abi_ready())),
        // CPU descriptor reconstruction, independent of the CUDA storage ABI.
        ("bitmap_matrix_structure_flag_v2", Value::from(true)),
        ("bitmap_affine_resource_bounds_v1", Value::from(true)),
        ("bitmap_dense_matrix_structural_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_matrix_structural_abi_ready())),
        ("bitmap_dense_matrix_residue_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_matrix_residue_abi_ready())),
        ("bitmap_dense_matrix_residue_span_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_matrix_residue_span_abi_ready())),
        ("bitmap_dense_matrix_quadratic_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_matrix_quadratic_abi_ready())),
        ("bitmap_quadratic_unit_steps_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_matrix_quadratic_abi_ready())),
        ("bitmap_dense_mixed_rank_interval_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_rank_interval_abi_ready())),
        ("bitmap_dense_weighted_ordinal_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_ordinal_abi_ready())),
        ("bitmap_dense_weighted_adjacent_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_adjacent_abi_ready())),
        ("segmented_dense_weighted_rotation_v1", Value::from(weighted_rotation_degree != 0)),
        ("segmented_dense_weighted_rotation_max_degree", Value::from(weighted_rotation_degree)),
        ("segmented_dense_weighted_rotation_multiset_max_degree", Value::from(weighted_rotation_multiset_degree)),
        ("segmented_dense_weighted_rotation_archive_v1", Value::from(weighted_rotation_degree != 0 || weighted_rotation_multiset_degree != 0)),
        ("segmented_dense_weighted_rotation_composed_cycle_v1", Value::from(weighted_rotation_degree != 0 || weighted_rotation_multiset_degree != 0)),
        ("segmented_dense_weighted_rotation_shift_basis_v2", Value::from(weighted_rotation_degree != 0 || weighted_rotation_multiset_degree != 0)),
        ("bitmap_dense_weighted_interval_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_interval_abi_ready())),
        ("bitmap_dense_weighted_generation_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_weighted_interval_abi_ready())),
        ("bitmap_dense_mixed_interval_generation_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_interval_generation_abi_ready())),
        ("bitmap_dense_mixed_interval_generation_v2", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_interval_generation_abi_ready())),
        ("bitmap_dense_mixed_interval_generation_overlap_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_interval_generation_abi_ready())),
        ("bitmap_dense_mixed_interval_colors_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_interval_colors_abi_ready())),
        ("bitmap_dense_mixed_wide_states_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_rank_abi_ready())),
        ("bitmap_dense_rank_prefilter_auto_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_rank_prefilter_abi_ready())),
        ("bitmap_dense_rank_prefilter_peer_evidence_v2", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_rank_prefilter_peer_evidence_abi_ready())),
        ("bitmap_dense_product_archive_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_product_rank_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_xor_span_abi_ready())),
        ("bitmap_dense_xor_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_xor_pull_abi_ready())),
        ("bitmap_dense_xor_grouped_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_xor_grouped_pull_abi_ready())),
        (
            "bitmap_dense_local_direct_xor_pull_v1",
            Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_local_direct_pull_abi_ready(false)),
        ),
        (
            "bitmap_dense_local_direct_mixed_pull_v1",
            Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_local_direct_pull_abi_ready(true)),
        ),
        ("bitmap_dense_mixed_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_pull_abi_ready())),
        ("bitmap_dense_mixed_uneven_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_pull_abi_ready())),
        ("bitmap_dense_mixed_sparse_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_mixed_sparse_pull_abi_ready())),
        ("bitmap_dense_xor_sparse_pull_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_xor_sparse_pull_abi_ready())),
        ("bitmap_dense_xor_span_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_xor_span_abi_ready())),
        ("bitmap_dense_binary_matrix_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_binary_matrix_abi_ready())),
        ("bitmap_dense_binary_matrix_wide_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_binary_matrix_wide_abi_ready())),
        ("bitmap_dense_xor_constant_orbits_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_xor_span_abi_ready())),
        ("bitmap_dense_xor_i64_states_v1", Value::from(segmented_abi_ready() && mgbfs_runtime::segmented_strategy::bitmap_dense_xor_span_abi_ready())),
        ("bitmap_dense_xor_wide_states_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_xor_span_abi_ready())),
        ("bitmap_dense_rank_interval_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_rank_interval_abi_ready())),
        ("bitmap_dense_multiset_rank_interval_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_dense_multiset_rank_interval_abi_ready())),
        ("permutation_bitmap_v1", Value::from(cfg!(all(feature="cuda",target_os="linux")))),
        ("permutation_bitmap_position_orbits_v1", Value::from(mgbfs_runtime::segmented_strategy::bitmap_orbit_abi_ready())),
        ("scope", Value::from("compiled implementation; graph domain and GPU correctness checked separately")),
    ];
    Value::Object(
        fields
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

fn main() {
    if let Err((code, error)) = execute() {
        // Formatting Value directly into stderr issues several small writes.
        // torchrun ranks share the pipe, so their JSON tokens can interleave.
        // Serialize first; short terminal records fit one atomic pipe write.
        // Leading newline also isolates JSON from a peer's partial trace line.
        let line = format!(
            "\n{}\n",
            serde_json::json!({"status":"ERROR","error":error})
        );
        let _ = std::io::Write::write_all(&mut std::io::stderr(), line.as_bytes());
        std::process::exit(code);
    }
}
