//! Native scheduling contracts. CPU models are verification tools, not GPU fallbacks.
pub mod admitted_buffers;
pub mod archive;
#[cfg(feature = "cuda")]
mod batch_graph;
pub mod benchmark;
pub mod bootstrap;
pub mod byte_admission;
mod control_admission;
pub mod control_connection;
pub mod control_handshake;
pub mod control_outbox;
pub mod control_pump;
pub mod control_wire;
#[cfg(feature = "cuda")]
pub mod dense_device;
pub mod dense_frames;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod dense_index;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod dense_pull_groups;
pub mod distributed_memory;
#[cfg(feature = "cuda")]
pub mod distributed_native;
pub mod epoch_coordinator;
pub mod event_generation;
pub mod exchange;
pub mod failure;
pub mod group_commit;
#[cfg(feature = "cuda")]
pub mod hash_first_exchange;
pub mod jobs;
#[cfg(feature = "library-owner")]
pub mod library_native;
pub mod library_owner;
pub mod macro_history_window;
#[cfg(feature = "cuda")]
pub mod macro_native;
pub mod macro_owner;
pub mod macro_simulation;
#[cfg(feature = "cuda")]
pub mod native;
pub mod owner;
pub mod owner_results;
pub mod parent_batches;
pub mod payload_lease;
#[cfg(feature = "cuda")]
pub mod pinned_archive;
pub mod rank_epochs;
pub mod receipts;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod reference_bench;
pub mod reference_launch;
pub mod ring;
pub mod route_count;
pub mod scatter_admission;
mod segmented_packet_transport;
#[cfg(feature = "cuda")]
mod session_cache;
pub mod session_protocol;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod session_worker;
pub mod simulation;
pub mod source_banks;
pub mod topology;
pub mod transport;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod cuda_loading;

mod generic_gemm;
pub mod generic_memory;

#[cfg(feature = "cuda")]
pub mod generic_native;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod generic_run;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod generic_path_native;

pub mod generic_route;

pub mod generic_distributed_memory;

#[cfg(feature = "cuda")]
pub mod generic_distributed_native;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod generic_distributed_run;

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
mod terminal_evidence;

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
mod state_archive;

#[cfg(feature = "cuda")]
mod generic_sorted_native;

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod generic_session;

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod generic_pool;

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod job_phase;

#[cfg(feature = "cuda")]
mod segmented_host_ready;
#[cfg(target_os = "linux")]
mod session_wait;

/// Native call and layer context, also testable without CUDA.
pub mod native_fault;

/// Checked contracts for the in-progress segmented history backend.
pub mod segmented_history;
// Experimental checked proof builder, not yet enabled in native dispatch.
#[cfg(any(test, feature = "cuda"))]
#[allow(dead_code)]
mod future_cover_certificate;
#[cfg(any(test, all(feature="cuda",target_os="linux")))]
mod return_radius;
#[cfg(all(target_os = "linux", any(test, feature = "cuda")))]
mod future_host_memory;
#[cfg(all(test, not(all(feature = "cuda", target_os = "linux"))))]
#[path = "segmented_distributed_native/future_retirement_plan.rs"]
mod future_retirement_plan;
pub mod segmented_strategy;

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod segmented_distributed_native;

pub mod permutation_bitmap;

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod rotation_rank;

#[cfg(any(feature = "cuda", test))]
mod path_meeting;

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
mod path_csr;
