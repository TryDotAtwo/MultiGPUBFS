//! Single-host distributed launch worker. No CPU state generation or dedup.
mod csr;
pub use crate::segmented_distributed_native::{
    explicit_csr_abi_ready, explicit_csr_local_abi_ready,
};
pub(crate) use csr::clear_snapshot as clear_csr_snapshot;
pub use csr::run_rank as run_csr_rank;
pub(crate) use csr::run_rank_resident as run_csr_rank_resident;

use crate::segmented_packet_transport::{parse_job_token, PacketEndpoint, PacketJobToken};
use crate::terminal_evidence::{self, TerminalEvidence};
use crate::{
    generic_distributed_memory::{GenericDistributedMemoryPlan as Plan, HistoryMemory},
    generic_distributed_native::{DistributedAdvance, GenericDistributedBfs},
    generic_native::check,
    generic_run::{Signals, CANCELLED},
};
use mgbfs_core::{
    graph_definition::{GraphAction, GraphDefinitionV2},
    Result,
};
use mgbfs_cuda::{
    ffi::*,
    native_owner::{cudaMemGetInfo, cudaSetDevice},
};
use std::{
    borrow::Cow,
    collections::BTreeSet,
    path::Path,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
extern "C" {
    fn mgbfs_generic_hardware_info(device: i32, values: *mut u64) -> i32;
}
fn graph(path: &str) -> Result<GraphDefinitionV2> {
    let g: GraphDefinitionV2 =
        serde_json::from_reader(std::fs::File::open(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    g.validate()?;
    Ok(g)
}
fn digest(g: &GraphDefinitionV2) -> Result<String> {
    Ok(g.semantic_digest()?
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect())
}

fn reduced_segmented_traversal(
    graph: &GraphDefinitionV2,
    enabled: bool,
) -> Option<GraphDefinitionV2> {
    if !enabled
        || crate::permutation_bitmap::PackedAffine::requested()
            .ok()
            .flatten()
            .is_some()
        || std::env::var("MGBFS_SEGMENT_REDUCE_GENERATORS").as_deref() != Ok("1")
        || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
    {
        return None;
    }
    match &graph.action {
        GraphAction::Permutation { .. } => reduced_traversal_permutation(graph),
        GraphAction::Matrix { .. } => reduced_traversal_matrix(graph),
    }
}

fn reduced_traversal_permutation(g: &GraphDefinitionV2) -> Option<GraphDefinitionV2> {
    let GraphAction::Permutation { generators, .. } = &g.action else {
        return None;
    };
    if generators.len() < 2 {
        return None;
    }
    let roots =
        crate::permutation_bitmap::permutation_position_roots(g.start.len(), generators).ok()?;
    // Every source of a position lies in the same component. A component
    // whose starting labels are all equal keeps that value under every word.
    let mut variable = vec![false; g.start.len()];
    for (&value, &root) in g.start.iter().zip(&roots) {
        variable[root] |= value != g.start[root];
    }
    let positions: Vec<u32> = roots
        .iter()
        .enumerate()
        .filter_map(|(position, &root)| variable[root].then_some(position as u32))
        .collect();
    let mut seen = BTreeSet::new();
    let mut retained: Vec<_> = generators
        .iter()
        .enumerate()
        .filter_map(|(index, action)| {
            let projection = if positions.len() == action.len() {
                Cow::Borrowed(action.as_slice())
            } else {
                Cow::Owned(
                    positions
                        .iter()
                        .map(|&position| action[position as usize])
                        .collect(),
                )
            };
            (projection.as_ref() != positions.as_slice() && seen.insert(projection))
                .then_some(index)
        })
        .collect();
    // The native route ABI requires at least one generator.
    if retained.is_empty() {
        retained.push(0);
    }
    if retained.len() == generators.len() {
        return None;
    }
    let mut reduced = g.clone();
    let GraphAction::Permutation {
        generators: reduced_generators,
        ..
    } = &mut reduced.action
    else {
        unreachable!("permutation action was cloned");
    };
    *reduced_generators = retained
        .iter()
        .map(|&index| {
            let mut action = generators[index].clone();
            // Fixing frozen positions preserves the successor and makes the
            // projection commute with inversion for any representatives.
            for (position, &root) in roots.iter().enumerate() {
                if !variable[root] {
                    action[position] = position as u32;
                }
            }
            action
        })
        .collect();
    reduced.generator_names = retained
        .iter()
        .map(|&index| g.generator_names[index].clone())
        .collect();
    Some(reduced)
}

fn reduced_traversal_matrix(g: &GraphDefinitionV2) -> Option<GraphDefinitionV2> {
    let GraphAction::Matrix {
        rows, generators, ..
    } = &g.action
    else {
        return None;
    };
    if generators.len() < 2 {
        return None;
    }
    let shifts = crate::permutation_bitmap::BinaryMatrixRank::traversal_shifts(g);
    let mut retained = if let Some(shifts) = shifts {
        let mut seen = BTreeSet::new();
        shifts
            .into_iter()
            .enumerate()
            .filter_map(|(index, shift)| (shift != 0 && seen.insert(shift)).then_some(index))
            .collect()
    } else {
        matrix_coefficient_representatives(g, *rows as usize, generators)
    };
    // A native traversal requires at least one successor action.
    if retained.is_empty() {
        retained.push(0);
    }
    if retained.len() == generators.len() {
        return None;
    }
    let mut reduced = g.clone();
    let GraphAction::Matrix {
        generators: reduced_generators,
        ..
    } = &mut reduced.action
    else {
        unreachable!("matrix action was cloned");
    };
    *reduced_generators = retained
        .iter()
        .map(|&index| generators[index].clone())
        .collect();
    reduced.generator_names = retained
        .iter()
        .map(|&index| g.generator_names[index].clone())
        .collect();
    Some(reduced)
}

fn matrix_coefficient_representatives(
    g: &GraphDefinitionV2,
    rows: usize,
    generators: &[mgbfs_core::graph_definition::MatrixGeneratorV2],
) -> Vec<usize> {
    let modulus = generators[0].modulo;
    let canonical_modulus = (modulus != 0
        && generators.iter().all(|action| action.modulo == modulus)
        && g.start
            .iter()
            .all(|&x| (0..i64::from(modulus)).contains(&x)))
    .then_some(modulus);
    let diagonal_stride = rows + 1;
    let mut seen = BTreeSet::new();
    generators
        .iter()
        .enumerate()
        .filter_map(|(index, action)| {
            // CUDA wraps the product in 64 bits before signed modular reduction.
            // Normalizing coefficients preserves the result when the modulus
            // divides 2^64. Keep raw coefficients for other moduli.
            let coefficients = if action.modulo.is_power_of_two() {
                let modulus = i64::from(action.modulo);
                Cow::Owned(
                    action
                        .matrix
                        .iter()
                        .map(|x| x.rem_euclid(modulus))
                        .collect(),
                )
            } else {
                Cow::Borrowed(action.matrix.as_slice())
            };
            let identity = (action.modulo == 0 || Some(action.modulo) == canonical_modulus)
                && coefficients
                    .iter()
                    .enumerate()
                    .all(|(i, &x)| x == i64::from(i % diagonal_stride == 0));
            (!identity && seen.insert((action.modulo, coefficients))).then_some(index)
        })
        .collect()
}

#[test]
fn traversal_matrix_reduction_preserves_wrapping_layers_and_canonicalizers() {
    use mgbfs_core::graph_definition::MatrixGeneratorV2;

    for (actions, start, active_ids, expected_sizes) in [
        // Signed residues coincide after wrapping when the modulus divides 2^64.
        (vec![(-1, 4), (3, 4), (5, 4)], 1, vec![0], vec![1, 1]),
        // MAX is congruent to 1 modulo 3, but MAX * 2 wraps to -2.
        (
            vec![(1, 3), (i64::MAX, 3), (i64::MAX, 3)],
            2,
            vec![1],
            vec![1, 1],
        ),
        // An identity matrix can change a noncanonical root.
        (vec![(1, 2), (3, 2)], 3, vec![0], vec![1, 1]),
        // Mixed moduli can leave the canonical interval even from a canonical root.
        (
            vec![(1, 2), (2, 5), (1, 0)],
            1,
            vec![0, 1],
            vec![1, 1, 2, 1],
        ),
        // The ABI still needs one generator when every edge is a loop.
        (vec![(1, 4), (5, 4)], 1, vec![0], vec![1]),
    ] {
        let graph = GraphDefinitionV2 {
            schema: 2,
            name: String::new(),
            generator_names: (0..actions.len()).map(|index| index.to_string()).collect(),
            action: GraphAction::Matrix {
                rows: 1,
                cols: 1,
                generators: actions
                    .into_iter()
                    .map(|(coefficient, modulo)| MatrixGeneratorV2 {
                        matrix: vec![coefficient],
                        modulo,
                    })
                    .collect(),
            },
            start: vec![start],
            expected_max_unique_states: None,
        };
        let reduced = reduced_traversal_matrix(&graph).unwrap();
        let expected = graph.exact_layers(5).unwrap();
        assert_eq!(
            reduced.generator_names,
            active_ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            expected.iter().map(Vec::len).collect::<Vec<_>>(),
            expected_sizes
        );
        assert_eq!(reduced.exact_layers(5).unwrap(), expected);
    }

    // Two distinct shifts from the origin. Adding the frozen input at
    // position 2 changes the ambient action but not the reachable orbit.
    let identity = vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    let generators: Vec<_> = [vec![2], vec![3], vec![2, 3], vec![7]]
        .into_iter()
        .map(|positions| {
            let mut matrix = identity.clone();
            for position in positions {
                matrix[position] ^= 1;
            }
            MatrixGeneratorV2 { matrix, modulo: 2 }
        })
        .collect();
    let graph = GraphDefinitionV2 {
        schema: 2,
        name: String::new(),
        generator_names: ["orbit-loop", "x", "alias-x", "y"]
            .map(String::from)
            .to_vec(),
        action: GraphAction::Matrix {
            rows: 4,
            cols: 1,
            generators,
        },
        start: vec![0, 0, 0, 1],
        expected_max_unique_states: None,
    };
    let reduced = reduced_traversal_matrix(&graph).unwrap();
    assert_eq!(reduced.generator_names, ["x", "y"]);
    let expected = graph.exact_layers(4).unwrap();
    assert_eq!(expected.iter().map(Vec::len).collect::<Vec<_>>(), [1, 2, 1]);
    assert_eq!(reduced.exact_layers(4).unwrap(), expected);
}

#[test]
fn traversal_reduction_uses_invariant_components_on_wide_states() {
    let identity: Vec<u32> = (0..70).collect();
    let mut a = identity.clone();
    a.swap(0, 1);
    let mut b = identity.clone();
    b.swap(1, 2);
    let mut constant_move = identity.clone();
    constant_move.swap(66, 67);
    let mut a_with_constant_move = a.clone();
    a_with_constant_move.swap(66, 67);
    let mut start = vec![-7; 70];
    start[..3].copy_from_slice(&[0, 0, 1]);
    let mut graph = GraphDefinitionV2 {
        schema: 2,
        name: "wide invariant component".into(),
        generator_names: ["first A", "second A", "constant move", "B", "identity"]
            .map(String::from)
            .to_vec(),
        action: GraphAction::Permutation {
            degree: 70,
            generators: vec![a_with_constant_move, a, constant_move, b, identity],
        },
        start,
        expected_max_unique_states: Some(3),
    };
    let reduced = reduced_traversal_permutation(&graph).unwrap();
    // A fixes the start, but it is needed after B changes a label in A's component.
    assert_eq!(reduced.generator_names, ["first A", "B"]);
    let expected = graph.exact_layers(3).unwrap();
    assert_eq!(expected.len(), 3);
    assert_eq!(reduced.exact_layers(3).unwrap(), expected);

    graph.start[2] = 0;
    let reduced = reduced_traversal_permutation(&graph).unwrap();
    assert_eq!(reduced.generator_names, ["first A"]);
    assert_eq!(
        reduced.exact_layers(1).unwrap(),
        graph.exact_layers(1).unwrap()
    );
}

#[test]
fn traversal_reduction_preserves_inverse_closed_history() {
    let graph = GraphDefinitionV2 {
        schema: 2,
        name: "inverse representatives with frozen positions".into(),
        generator_names: ["combined", "inverse", "forward", "combined inverse"]
            .map(String::from)
            .to_vec(),
        action: GraphAction::Permutation {
            degree: 5,
            generators: vec![
                vec![1, 2, 0, 4, 3],
                vec![2, 0, 1, 3, 4],
                vec![1, 2, 0, 3, 4],
                vec![2, 0, 1, 4, 3],
            ],
        },
        start: vec![0, 1, 2, 3, 3],
        expected_max_unique_states: Some(3),
    };
    assert!(graph.inverse_closed().unwrap());
    let reduced = reduced_traversal_permutation(&graph).unwrap();
    assert_eq!(reduced.generator_names, ["combined", "inverse"]);
    assert!(reduced.inverse_closed().unwrap());
    assert_eq!(
        graph.exact_layers(4).unwrap(),
        reduced.exact_layers(4).unwrap()
    );
}

#[test]
fn folded_frozen_moves_can_enable_three_layer_history() {
    let graph = GraphDefinitionV2 {
        schema: 2,
        name: "inverse graph after removing frozen moves".into(),
        generator_names: ["forward combined", "reverse combined", "frozen only"]
            .map(String::from)
            .to_vec(),
        action: GraphAction::Permutation {
            degree: 6,
            generators: vec![
                vec![1, 2, 0, 4, 5, 3],
                vec![2, 0, 1, 4, 5, 3],
                vec![0, 1, 2, 4, 5, 3],
            ],
        },
        start: vec![0, 1, 2, 3, 3, 3],
        expected_max_unique_states: Some(3),
    };
    let folded = reduced_traversal_permutation(&graph).unwrap();
    assert!(!graph.inverse_closed().unwrap());
    assert!(folded.inverse_closed().unwrap());
    assert_eq!(
        graph.exact_layers(4).unwrap(),
        folded.exact_layers(4).unwrap()
    );

    assert_eq!(
        traversal_history_layers(&graph, false, false, false).unwrap(),
        1
    );
    assert_eq!(
        traversal_history_layers(&folded, false, false, false).unwrap(),
        3
    );
    assert_eq!(
        traversal_history_layers(&folded, false, true, false).unwrap(),
        1
    );
    assert_eq!(
        traversal_history_layers(&graph, false, true, true).unwrap(),
        3
    );
    assert_eq!(
        traversal_history_layers(&folded, true, false, true).unwrap(),
        1
    );
}

fn graph_bytes(g: &GraphDefinitionV2) -> u64 {
    match &g.action {
        GraphAction::Permutation { generators, .. } => {
            generators.iter().map(|v| v.len() as u64 * 4).sum()
        }
        GraphAction::Matrix { generators, .. } => generators
            .iter()
            .map(|v| v.matrix.len() as u64 * 8 + 4)
            .sum(),
    }
}

fn segmented_nearest_requested() -> bool {
    std::env::var("MGBFS_SEGMENT_NEAREST_V1").as_deref() == Ok("1")
}

fn segmented_window_requested() -> bool {
    std::env::var("MGBFS_SEGMENT_WINDOW_V1").as_deref() == Ok("1")
}

fn validate_segmented_path_options(world: usize, bidirectional: bool, window: bool) -> Result<()> {
    if world < 2 {
        return Err("SEGMENTED_NEAREST_REQUIRES_MULTIRANK".into());
    }
    if window && !crate::segmented_strategy::segmented_window_abi_ready(bidirectional) {
        return Err("SEGMENTED_WINDOW_CUDA_ABI_UNAVAILABLE".into());
    }
    if !window
        && bidirectional
        && !crate::segmented_strategy::segmented_bidirectional_nearest_abi_ready()
    {
        return Err("SEGMENTED_MEET_CUDA_ABI_UNAVAILABLE".into());
    }
    if std::env::var("MGBFS_EXPERIMENTAL_SEGMENTED24").as_deref() != Ok("1")
        || std::env::var("MGBFS_SEGMENT_STRATEGY").as_deref() != Ok("batch")
        || std::env::var("MGBFS_SEGMENT_HASH_SERIES").as_deref() == Ok("0")
        || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
        || std::env::var("MGBFS_SEGMENT_RESIDENT_ALPHABET8").as_deref() == Ok("1")
        || std::env::var("MGBFS_SEGMENT_EXACT_EXCHANGE").as_deref() == Ok("1")
        || std::env::var_os("MGBFS_SEGMENT_PACKET_CONTROL_ADDR").is_none()
        || crate::generic_distributed_memory::compact_path_requested()
    {
        return Err("SEGMENTED_NEAREST_REQUIRES_COMPACT_BOUNDED_RAW_HASH".into());
    }
    Ok(())
}

fn validate_segmented_nearest_plan(graph: &GraphDefinitionV2, plan: &Plan) -> Result<()> {
    let raw_width = plan.state_bytes == 8
        || plan.state_bytes == 1
            && !plan.packed_candidates()
            && crate::generic_memory::preferred_state_bytes(graph) == 1;
    if !raw_width
        || u32::try_from(graph.start.len()).ok() != Some(plan.elements)
        || plan.history_algorithm != "HASH"
        || plan.history_layers != 1
        || plan.generator_backend != "cuda"
        || plan.parent_transport
        || plan.sort_candidates
        || !plan.compact_transport
        || plan.compact_packet_slots != 3
        || plan.compact_receive_slots != 3
    {
        return Err("SEGMENTED_NEAREST_PLAN_LAYOUT".into());
    }
    Ok(())
}

fn segmented_nearest_targets_digest(
    graph: &GraphDefinitionV2,
    targets: &[Vec<i64>],
) -> Result<String> {
    use sha2::{Digest, Sha256};
    let count = u32::try_from(targets.len()).map_err(|_| "SEGMENTED_NEAREST_TARGET_COUNT")?;
    if count == 0 {
        return Err("SEGMENTED_NEAREST_TARGET_COUNT".into());
    }
    let mut digest = Sha256::new();
    digest.update(count.to_le_bytes());
    digest.update((graph.start.len() as u64).to_le_bytes());
    for target in targets {
        if target.len() != graph.start.len() {
            return Err("SEGMENTED_NEAREST_TARGET_SHAPE".into());
        }
        for value in target {
            digest.update(value.to_le_bytes());
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn segmented_byte_dictionary(graph: &GraphDefinitionV2) -> Option<Vec<i64>> {
    if std::env::var("MGBFS_SEGMENT_RESIDENT_ALPHABET8").as_deref() != Ok("1")
        || std::env::var("MGBFS_EXPERIMENTAL_SEGMENTED24").as_deref() != Ok("1")
        || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
        || !matches!(&graph.action, GraphAction::Permutation { .. })
        || graph.start.len() <= 24
        || crate::generic_memory::preferred_state_bytes(graph) == 1
    {
        return None;
    }
    let symbols = graph
        .start
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    (symbols.len() <= 256).then(|| symbols.into_iter().collect())
}
extern "C" {
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
}
/// Startup-only diagnostic checkpoint; no GPU dispatch or allocation.
pub fn startup_trace(phase: &str) -> Result<()> {
    crate::job_phase::set(phase)
}
pub fn visible_count() -> Result<()> {
    let mut count = 0;
    startup_trace("graph-count-cudaGetDeviceCount-enter")?;
    let status = unsafe { cudaGetDeviceCount(&mut count) };
    startup_trace("graph-count-cudaGetDeviceCount-returned")?;
    crate::generic_native::checked!(cudaGetDeviceCount, status)?;
    if count <= 0 {
        return Err("NO_VISIBLE_CUDA_DEVICES".into());
    }
    println!("{count}");
    Ok(())
}

pub fn info(args: &[String]) -> Result<()> {
    crate::job_phase::set("graph-info-read-definition")?;
    if args.len() < 3 {
        return Err("CLI_GRAPH_INFO_ARGUMENTS".into());
    }
    let g = graph(&args[0])?;
    let shards: u32 = args[2].parse().map_err(|_| "CLI_GRAPH_SHARDS")?;
    let mut count = 0i32;
    crate::generic_native::checked!(cudaGetDeviceCount, unsafe {
        cudaGetDeviceCount(&mut count)
    })?;
    if count <= 0 {
        return Err("NO_VISIBLE_CUDA_DEVICES".into());
    }
    let devices = if args[1] == "auto" {
        (0..count as u32).collect::<Vec<_>>()
    } else {
        args[1]
            .split(',')
            .map(|v| v.parse::<u32>().map_err(|_| "CLI_GRAPH_DEVICES".to_owned()))
            .collect::<Result<Vec<_>>>()?
    };
    if devices.is_empty()
        || devices.len() > 128
        || devices.iter().any(|&d| d >= count as u32)
        || devices
            .iter()
            .enumerate()
            .any(|(i, d)| devices[..i].contains(d))
    {
        return Err("CLI_GRAPH_DEVICE_SELECTION".into());
    }
    let mut inventory = vec![];
    let mut minimum = u64::MAX;
    for &device in &devices {
        crate::job_phase::set("graph-info-cudaSetDevice")?;
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(device as i32) })?;
        crate::job_phase::set("graph-info-cudaMemGetInfo")?;
        let (mut free, mut total) = (0usize, 0usize);
        crate::generic_native::checked!(cudaMemGetInfo, unsafe {
            cudaMemGetInfo(&mut free, &mut total)
        })?;
        minimum = minimum.min(free as u64);
        crate::job_phase::set("graph-info-hardware-info")?;
        let mut hw = [0u64; 8];
        crate::generic_native::checked!(mgbfs_generic_hardware_info, unsafe {
            mgbfs_generic_hardware_info(device as i32, hw.as_mut_ptr())
        })?;
        inventory.push(serde_json::json!({"device":device,"free_bytes":free,"total_bytes":total,"sm_count":hw[0],"compute_major":hw[1],"compute_minor":hw[2],"l2_bytes":hw[3],"warp_size":hw[4],"threads_per_sm":hw[5],"threads_per_block":hw[6],"shared_bytes_per_sm":hw[7]}));
    }
    let requested = if args.len() > 3 && args[3] != "auto" {
        Some(args[3].parse::<u32>().map_err(|_| "CLI_GRAPH_CAPACITY")?)
    } else {
        None
    };
    let batch = graph_batch(args.get(4))?;
    crate::job_phase::set("graph-info-memory-admission")?;
    println!(
        "{}",
        admit(&g, devices, inventory, shards, requested, batch)?
    );
    Ok(())
}

fn traversal_history_layers(
    effective_graph: &GraphDefinitionV2,
    path_mode: bool,
    full_segment_history: bool,
    cold_segment_history: bool,
) -> Result<u32> {
    // Cold history retires the oldest of three device banks to exact storage,
    // including when the effective graph has no inverse generator.
    if !path_mode
        && (cold_segment_history || (!full_segment_history && effective_graph.inverse_closed()?))
    {
        Ok(3)
    } else {
        Ok(1)
    }
}

fn admit(
    g: &GraphDefinitionV2,
    devices: Vec<u32>,
    inventory: Vec<serde_json::Value>,
    shards: u32,
    requested: Option<u32>,
    batch: Option<u32>,
) -> Result<serde_json::Value> {
    if devices.is_empty() || devices.len() > 128 || inventory.len() != devices.len() {
        return Err("GRAPH_GLOBAL_INVENTORY_SHAPE".into());
    }
    let reserve = crate::generic_memory::admission_reserve_bytes()?;
    if inventory.iter().any(|v| {
        v.get("additional_reserve_bytes")
            .and_then(|v| v.as_u64())
            .map_or(false, |bytes| bytes != reserve)
    }) {
        return Err("GRAPH_GLOBAL_RESERVE_CONSENSUS".into());
    }
    for v in &inventory {
        let free = v["free_bytes"].as_u64().ok_or("GRAPH_GLOBAL_FREE_BYTES")?;
        let total = v["total_bytes"]
            .as_u64()
            .ok_or("GRAPH_GLOBAL_TOTAL_BYTES")?;
        if free == 0 || free > total {
            return Err("GRAPH_GLOBAL_MEMORY_RANGE".into());
        }
    }
    let window = std::env::var("MGBFS_GENERIC_PATH_WINDOW").as_deref() == Ok("1");
    let bidirectional = std::env::var("MGBFS_GENERIC_PATH_BIDIRECTIONAL").as_deref() == Ok("1");
    let segmented_window = window && segmented_window_requested();
    let segmented_nearest = !window && segmented_nearest_requested();
    let segmented_path = segmented_nearest || segmented_window;
    if segmented_path {
        validate_segmented_path_options(devices.len(), bidirectional, segmented_window)?;
    }
    let path_mode =
        segmented_path || std::env::var("MGBFS_GENERIC_PATH_APPEND_ONLY").as_deref() == Ok("1");
    let segmented = std::env::var("MGBFS_EXPERIMENTAL_SEGMENTED24").as_deref() == Ok("1");
    let packed = crate::permutation_bitmap::PackedAffine::from_env(g).map_err(str::to_owned)?;
    if packed.is_some()
        && (!segmented
            || path_mode
            || (devices.len() == 1 && shards != 1)
            || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
            || std::env::var("MGBFS_SEGMENT_STRATEGY").as_deref() != Ok("batch")
            || std::env::var("MGBFS_GENERIC_HISTORY").as_deref() == Ok("sorted"))
    {
        return Err("AFFINE_PACKED_REQUIRES_SEGMENTED_BATCH_TRAVERSAL".into());
    }
    if packed.is_some() && !crate::segmented_strategy::affine_packed_output_abi_ready() {
        return Err("AFFINE_PACKED_NATIVE_ABI_MISSING".into());
    }
    if packed.as_ref().is_some_and(|codec|codec.key_bytes>24)
        && !crate::segmented_strategy::affine_packed_wide_payload_abi_ready(){
        return Err("AFFINE_PACKED_WIDE_PAYLOAD_ABI_MISSING".into());
    }
    let resident_elements = packed
        .as_ref()
        .map_or(g.start.len() as u32, |p| p.key_bytes);
    let generator_bytes = packed
        .as_ref()
        .map_or_else(|| Ok(graph_bytes(g)), |p| p.generator_bytes())
        .map_err(str::to_owned)?;
    let extra_row_bytes = if segmented_nearest {
        crate::segmented_distributed_native::path_parent_device_bytes()?
    } else if path_mode && !window {
        crate::generic_path_native::PARENT_BYTES as u64
    } else {
        0
    };
    if crate::generic_distributed_memory::dense_local_direct_rank_requested()?
        && (!segmented || path_mode || devices.len() != 1)
    {
        return Err("DENSE_LOCAL_DIRECT_RANK_REQUIRES_SINGLE_RANK_SEGMENTED_TRAVERSAL".into());
    }
    let full_segment_history =
        segmented && std::env::var("MGBFS_SEGMENT_FULL_HISTORY").as_deref() == Ok("1");
    let cold_segment_history =
        segmented && std::env::var_os("MGBFS_SEGMENT_HISTORY_DIRECTORY").is_some();
    // Byte states with more than 24 elements already use separate full
    // route metadata. Forward targets are compared as signed int64 and never
    // inserted in the byte arena. Recheck reverse roots at worker launch.
    let byte_targets = std::env::var("MGBFS_GENERIC_PATH_BYTE_TARGETS").as_deref() == Ok("1");
    let wide_path = path_mode && ((bidirectional && !byte_targets) || g.start.len() <= 24);
    let resident_alphabet =
        packed.is_none() && !path_mode && segmented_byte_dictionary(g).is_some();
    // Affine Dense's exact decoder consumes i64 coordinates even when a
    // permutation's original alphabet could use the ordinary byte codec.
    // Admit its actual scratch/transport width before workers enforce the ABI.
    let affine_dense = std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
        && crate::permutation_bitmap::AffineRank::requested()?.is_some();
    let state_bytes = if packed.is_some() {
        1
    } else if wide_path || affine_dense {
        8
    } else if resident_alphabet {
        1
    } else {
        crate::generic_memory::preferred_state_bytes(g)
    };
    if (bidirectional || window) && !path_mode {
        return Err("NATIVE_PATH_REQUIRES_APPEND_ONLY".into());
    }
    let arenas = if bidirectional { 2 } else { 1 };
    let legacy_compact = crate::generic_distributed_memory::compact_path_requested();
    let mut path_workspace = if segmented_window {
        crate::segmented_distributed_native::SegmentedDistributedBfs::segmented_window_workspace(
            g.start.len(),
            bidirectional,
        )?
    } else if segmented_nearest {
        crate::generic_distributed_memory::segmented_path_workspace::nearest_bytes(
            g.start.len(),
            devices.len(),
            bidirectional,
        )?
    } else if window {
        g.start.len() as u64 * (8 + u64::from(state_bytes))
            + 12
            + GenericDistributedBfs::window_max_device_scratch_bytes(legacy_compact) as u64
    } else if path_mode {
        crate::generic_path_native::distributed_workspace(
            g.start.len() as u64,
            state_bytes,
            devices.len(),
            bidirectional,
        )?
        .into_iter()
        .try_fold(0u64, |total, size| total.checked_add(size as u64))
        .ok_or("NATIVE_PATH_GATHER_SIZE")?
    } else {
        0
    };
    if legacy_compact {
        if devices.len() < 2 || std::env::var_os("MGBFS_SEGMENT_PACKET_CONTROL_ADDR").is_none() {
            return Err("NATIVE_PATH_COMPACT_LAYOUT".into());
        }
        if !crate::generic_distributed_native::compact_path_available() {
            return Err("NATIVE_PATH_COMPACT_CUDA_ABI_UNAVAILABLE".into());
        }
        let scratch = crate::generic_distributed_native::compact_path_scratch_bound(
            devices.len() as u32,
            shards,
            g.generator_count() as u32,
        )?;
        path_workspace = path_workspace
            .checked_add(scratch)
            .ok_or("NATIVE_PATH_WORKSPACE_HEADROOM")?;
    }
    let history_memory = HistoryMemory {
        extra_row_bytes,
        shared_path_queues: bidirectional,
    };
    let available_for_history = |free: u64| -> Result<u64> {
        free.checked_sub(path_workspace)
            .ok_or_else(|| "NATIVE_PATH_WORKSPACE_HEADROOM".into())
    };

    let sorted = match std::env::var("MGBFS_GENERIC_HISTORY").as_deref() {
        Ok("sorted") => true,
        Ok("hash") | Err(_) => false,
        _ => return Err("GENERIC_HISTORY_MODE".into()),
    };
    if path_mode && sorted {
        return Err("NATIVE_PATH_REQUIRES_APPEND_ONLY_HASH".into());
    }
    let reduced = reduced_segmented_traversal(g, segmented && !path_mode && !sorted);
    let effective_graph = reduced.as_ref().unwrap_or(g);
    let packed_history = if !path_mode && !full_segment_history && !cold_segment_history {
        packed.as_ref().map(|codec|codec.rolling_history_proof(g)).transpose()?.flatten()
    } else {None};
    let history_layers = if packed.is_some() && !path_mode && !full_segment_history && !cold_segment_history {
        if packed_history.is_some(){3}else{1}
    } else {
        traversal_history_layers(effective_graph,path_mode,full_segment_history,cold_segment_history)?
    };
    let route_generators = packed.as_ref().map_or(effective_graph.generator_count() as u32,|codec|codec.route_generators());
    let (rooted_upper,rooted_upper_evidence)=if requested.is_none() && !bidirectional &&
            (!sorted||!inventory.iter().all(|v|v.get("local_sorted_plan").is_some())) {
        crate::generic_memory::state_space_bound_with_evidence(g)
    }else{(None,None)};
    let mut queue_admission = None;
    let (mut rank_plans, owner_cuts) = if sorted {
        if inventory
            .iter()
            .all(|v| v.get("local_sorted_plan").is_some())
        {
            let mut plans = Vec::new();
            for item in &inventory {
                let p: Plan = serde_json::from_value(item["local_sorted_plan"].clone())
                    .map_err(|e| e.to_string())?;
                p.validate(g.generator_count() as u32)?;
                let free = item["free_bytes"].as_u64().unwrap();
                let budget = free
                    .checked_sub(crate::generic_memory::admission_reserve_bytes()?)
                    .ok_or("SORTED_ADMISSION_HEADROOM")?;
                if p.elements != g.start.len() as u32
                    || p.world != devices.len() as u32
                    || p.shards != shards
                    || p.generator_bytes != graph_bytes(g)
                    || p.state_bytes != state_bytes
                    || p.history_layers != history_layers
                    || p.history_algorithm != "SORTED_RUNS"
                    || p.device_bytes > budget
                    || requested.map_or(false, |v| p.capacity != v)
                    || batch.map_or(false, |v| p.batch != v)
                {
                    return Err("LOCAL_SORTED_ADMISSION_IDENTITY".into());
                }
                plans.push(p);
            }
            let common = plans.iter().map(|p| p.batch).min().unwrap();
            if plans.iter().any(|p| p.batch != common) {
                return Err("LOCAL_SORTED_BATCH_CONSENSUS".into());
            }
            let cuts = if requested.is_some() {
                None
            } else {
                let total = plans.iter().map(|p| u64::from(p.capacity)).sum::<u64>();
                let mut cumulative = 0u64;
                let mut cuts = vec![0];
                for p in &plans {
                    cumulative += u64::from(p.capacity);
                    cuts.push(
                        ((u128::from(cumulative) * (1u128 << 32) + u128::from(total) - 1)
                            / u128::from(total)) as u64,
                    );
                }
                Some(cuts)
            };
            (plans, cuts)
        } else {
            let lanes = std::env::var("MGBFS_GENERIC_OWNER_LANES")
                .ok()
                .map(|v| v.parse::<u32>().map_err(|_| "SORTED_OWNER_LANES"))
                .transpose()?
                .unwrap_or(shards.min(4));
            let upper = requested
                .map(u64::from)
                .or(rooted_upper);
            let mut plans = Vec::new();
            for (&device, item) in devices.iter().zip(&inventory) {
                let slots = item["sm_count"]
                    .as_u64()
                    .and_then(|sm| sm.checked_mul(item["threads_per_sm"].as_u64()?));
                plans.push(Plan::sorted_for_inventory(
                    g,
                    device as i32,
                    devices.len() as u32,
                    shards,
                    graph_bytes(g),
                    item["free_bytes"].as_u64().unwrap(),
                    upper,
                    state_bytes,
                    batch,
                    history_layers,
                    lanes,
                    slots,
                )?);
            }
            let common = plans.iter().map(|p| p.batch).min().unwrap();
            if let Some(wanted) = batch {
                if wanted == 0 || common != wanted {
                    return Err("REQUESTED_BATCH_EXCEEDS_SORTED_ADMISSION".into());
                }
            }
            for ((p, &device), item) in plans.iter_mut().zip(&devices).zip(&inventory) {
                *p = Plan::automatic_sorted_for_graph(
                    g,
                    device as i32,
                    devices.len() as u32,
                    shards,
                    graph_bytes(g),
                    item["free_bytes"].as_u64().unwrap(),
                    upper,
                    state_bytes,
                    common,
                    history_layers,
                    lanes,
                )?;
                if requested.map_or(false, |v| p.capacity != v) {
                    return Err("REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION".into());
                }
            }
            let cuts = if requested.is_some() {
                None
            } else {
                let total = plans.iter().map(|p| u64::from(p.capacity)).sum::<u64>();
                let mut cuts = vec![0];
                let mut cumulative = 0u64;
                for p in &plans {
                    cumulative += u64::from(p.capacity);
                    cuts.push(
                        ((u128::from(cumulative) * (1u128 << 32) + u128::from(total) - 1)
                            / u128::from(total)) as u64,
                    );
                }
                Some(cuts)
            };
            (plans, cuts)
        }
    } else {
        let free = inventory
            .iter()
            .map(|v| available_for_history(v["free_bytes"].as_u64().unwrap()))
            .collect::<Result<Vec<_>>>()?;
        let upper = match requested {
            Some(capacity) => Some(u64::from(capacity)),
            None if bidirectional => None,
            None => rooted_upper,
        };
        // A legacy window join iterates in WINDOW_JOIN_ROWS slices. This
        // scratch allocation does not bound the number of parents routed.
        let (plans, cuts, evidence) = crate::generic_distributed_memory::path_queue::admit(
            devices.len() as u32,
            resident_elements,
            shards,
            route_generators,
            generator_bytes,
            &free,
            upper,
            state_bytes,
            history_layers,
            history_memory,
            Some(&inventory),
            batch,
            segmented && !path_mode,
            segmented_path,
        )?;
        if let Some(capacity) = requested {
            if plans.iter().any(|p| p.capacity != capacity) {
                return Err("REQUESTED_CAPACITY_EXCEEDS_ADMISSION".into());
            }
        }
        if !evidence.is_null() {
            queue_admission = Some(evidence);
        }
        (plans, requested.is_none().then_some(cuts))
    };
    if segmented_path {
        for plan in &rank_plans {
            validate_segmented_nearest_plan(g, plan)?;
        }
    }
    if let Some(packed) = &packed {
        for plan in &mut rank_plans {
            plan.resident_state = Some(crate::generic_distributed_memory::ResidentStateSpec {
                codec: "affine-packed-v1".into(),
                source_elements: packed.output_elements,
                key_bytes: packed.key_bytes,
                program_digest: packed.digest.clone(),
                route_labels:packed.route_labels.clone(),
            });
            plan.validate(route_generators)?;
        }
    }
    let plan = rank_plans
        .iter()
        .min_by_key(|p| p.capacity)
        .unwrap()
        .clone();
    let shared_path_queue_bytes = bidirectional
        .then(|| plan.shared_path_queue_bytes())
        .transpose()?;
    let weighted_ends = match crate::segmented_strategy::bitmap_dense_weighted_interval_requested()?
    {
        true if segmented && !path_mode && !sorted && requested.is_none() => Some(
            plan_weighted_dense_owners(g, &rank_plans, &inventory, reserve)?,
        ),
        true => return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPACT_DENSE_RANK_PUSH".into()),
        false => None,
    };
    let mut receipt = serde_json::json!({"size_profile_capability":1,"graph_digest":digest(g)?,"devices":devices,"inventory":inventory,"plan":plan,"rank_plans":rank_plans,"path_arena_copies":arenas,"path_workspace_bytes":path_workspace,"shared_path_queue_bytes":shared_path_queue_bytes,"owner_cuts":owner_cuts,"additional_reserve_bytes":reserve,"reserve_policy":"ABSOLUTE_BYTES_COLD_2GIB_WARM_256MIB","profile_status":"MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED"});
    if let Some(evidence)=rooted_upper_evidence {receipt["rooted_state_space_bound"]=evidence;}
    if let Some(evidence) = queue_admission {
        let name = if segmented_path {
            "path_queue_admission"
        } else {
            "batch_admission"
        };
        receipt[name] = evidence;
    }
    if let Some(packed) = &packed {
        receipt["affine_packed"] = packed.receipt.clone();
        if let Some(proof)=packed_history {
            receipt["affine_packed_history_proof"]=proof.into();
        }
        receipt["affine_packed_storage"] = serde_json::json!({
            "allocation_policy":"live-host-and-native-vram-shared-output-v1",
            "output_chunk_rows":packed.output_chunk_rows().map_err(str::to_owned)?,
            "program_bytes":packed.program_bytes().map_err(str::to_owned)?,
            "generator_bytes":packed.generator_bytes().map_err(str::to_owned)?,
        });
        if packed.sparse_rows {
            receipt["affine_packed_storage"]["transition_layout"]="sparse-changed-delta-rows-v2".into();
            receipt["affine_packed_storage"]["transition_rows"]=packed.transition_bias.len().into();
        }
        if packed.key_bytes>24{
            if rank_plans.iter().any(|p|p.queue_payload_bytes()!=packed.key_bytes as usize){
                return Err("AFFINE_PACKED_WIDE_PAYLOAD_GEOMETRY".into());
            }
            receipt["affine_packed_storage"]["route_payload"]="separate-exact-byte-soa-v1".into();
            receipt["affine_packed_storage"]["route_payload_bytes"]=packed.key_bytes.into();
        }
    }
    if let Some((ends, rotation)) = weighted_ends {
        receipt["weighted_dense_owner_ends"] = serde_json::json!(ends);
        receipt["weighted_dense_admission"] = "LIVE_RANK_ALLOCATION_REQUIRED".into();
        if let Some(rotation) = rotation {
            receipt["bitmap_rotation_rank"] = rotation.describe();
        }
    }
    Ok(receipt)
}

/// Assign fixed ranges before starting ranks. This uses CPU geometry and the
/// saved inventory even when a peer's CUDA device is on another host.
/// A rank still checks its full workspace and actually allocates before seed.
fn plan_weighted_dense_owners(
    graph: &GraphDefinitionV2,
    plans: &[Plan],
    inventory: &[serde_json::Value],
    reserve: u64,
) -> Result<(Vec<u64>, Option<crate::rotation_rank::RotationRank>)> {
    use crate::permutation_bitmap::{BitmapOwnerIntervals, PositionOrbitDomain};
    use crate::segmented_strategy::{bitmap_dense_weighted_action, WeightedDenseAction};

    if plans.len() < 2
        || plans.iter().any(|p| !p.compact_transport || p.shards != 1)
        || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() != Ok("1")
        || std::env::var("MGBFS_BITMAP_FRONTIER").as_deref() != Ok("dense")
    {
        return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPACT_DENSE_RANK_PUSH".into());
    }
    let GraphAction::Permutation { generators, .. } = &graph.action else {
        return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_PERMUTATIONS".into());
    };
    let mut rotation = None;
    let (domain, program_bytes) = match bitmap_dense_weighted_action()? {
        WeightedDenseAction::Mixed => {
            let domain = PositionOrbitDomain::for_native(&graph.start, generators)?;
            if domain.xor_generator_masks(generators).is_some() {
                return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPILED_MIXED_ACTION".into());
            }
            let program = domain
                .rank_transition_program(generators)
                .ok_or("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPILED_MIXED_ACTION")?;
            (domain.size(), std::mem::size_of_val(program.as_slice()))
        }
        WeightedDenseAction::Adjacent => {
            if !crate::segmented_strategy::bitmap_dense_weighted_adjacent_abi_ready() {
                return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
            }
            let domain = crate::segmented_distributed_native::weighted_adjacent_domain(graph)
                .ok_or("BITMAP_WEIGHTED_INTERVAL_REQUIRES_ORDINAL_ADJACENT_SWAPS")?;
            (domain, 0)
        }
        WeightedDenseAction::Ordinal => {
            if !crate::segmented_strategy::bitmap_dense_weighted_ordinal_abi_ready() {
                return Err("BITMAP_WEIGHTED_INTERVAL_NATIVE_ABI_MISSING".into());
            }
            (
                PositionOrbitDomain::weighted_ordinal(&graph.start, generators)?,
                0,
            )
        }
        WeightedDenseAction::Rotation { multiset } => {
            let codec = crate::rotation_rank::RotationRank::compile_for_native(graph, multiset)?;
            let shape = (codec.total(), codec.device_program_bytes());
            rotation = Some(codec);
            shape
        }
    };
    if domain < plans.len() as u64 {
        return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_NONEMPTY_OWNERS".into());
    }
    let descriptor_bytes = (program_bytes + 8 * plans.len()) as u64;
    let capacities = |charge_workspace: bool| {
        plans
            .iter()
            .zip(inventory)
            .map(|(plan, row)| {
                // The launch plan's state transport is a conservative shape
                // estimate for global rank records. CUB and allocator usage
                // are only known after the actual GPU workspace is prepared.
                let available = row["free_bytes"]
                    .as_u64()
                    .unwrap_or(0)
                    .saturating_sub(reserve);
                let bytes = if charge_workspace {
                    available
                        .saturating_sub(plan.generator_bytes)
                        .saturating_sub(plan.transport_bytes())
                        .saturating_sub(8 * u64::from(plan.batch))
                        .saturating_sub(descriptor_bytes)
                } else {
                    available
                };
                let word_bytes = if charge_workspace { 25 } else { 24 };
                (bytes / word_bytes).saturating_mul(64)
            })
            .collect::<Vec<_>>()
    };
    // When the estimates are too tight, retain any possible exact layout at
    // the compulsory plane floor. Actual readiness must still verify it.
    let fit = |charge_workspace| {
        let capacities = capacities(charge_workspace);
        if let Some(codec) = &rotation {
            BitmapOwnerIntervals::fit_orbits(codec.rings(), codec.phases(), &capacities)
        } else {
            BitmapOwnerIntervals::fit(domain, &capacities)
        }
    };
    if rotation
        .as_ref()
        .is_some_and(|codec| codec.rings() < plans.len() as u64)
    {
        return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_NONEMPTY_OWNERS".into());
    }
    let intervals = fit(true)
        .or_else(|_| fit(false))
        .map_err(|_| "DENSE_BITMAP_NO_VRAM")?;
    Ok((intervals.ends().to_vec(), rotation))
}
// The mandatory local argument and optional global argument use the same
// spelling for automatic sorted sizing. Keep other modes' numeric grammar.
fn graph_batch(arg: Option<&String>) -> Result<Option<u32>> {
    match arg.map(String::as_str) {
        None => Ok(None),
        Some("auto") if std::env::var("MGBFS_GENERIC_HISTORY").as_deref() == Ok("sorted") => {
            Ok(None)
        }
        Some(value) => value
            .parse()
            .map(Some)
            .map_err(|_| "CLI_GRAPH_BATCH".into()),
    }
}

/// Query only this rank's physical GPU; remote IDs must never be queried here.
pub fn local_info(args: &[String]) -> Result<()> {
    println!("{}", local_plan(args)?);
    Ok(())
}
pub fn local_plan(args: &[String]) -> Result<serde_json::Value> {
    if args.len() != 6 {
        return Err("CLI_GRAPH_LOCAL_PLAN_ARGUMENTS".into());
    }
    let g = graph(&args[0])?;
    let device: i32 = args[1].parse().map_err(|_| "CLI_GRAPH_DEVICE")?;
    let world: u32 = args[2].parse().map_err(|_| "CLI_GRAPH_WORLD")?;
    let shards: u32 = args[3].parse().map_err(|_| "CLI_GRAPH_SHARDS")?;
    if device < 0 || world == 0 || world > 128 {
        return Err("CLI_GRAPH_LOCAL_PLAN_GEOMETRY".into());
    }
    if std::env::var("MGBFS_GENERIC_HISTORY").as_deref() != Ok("sorted") {
        return Err("LOCAL_SORTED_PLAN_REQUIRES_SORTED_HISTORY".into());
    }
    let requested = if args[4] == "auto" {
        None
    } else {
        Some(args[4].parse::<u32>().map_err(|_| "CLI_GRAPH_CAPACITY")?)
    };
    let target = graph_batch(args.get(5))?;
    if target == Some(0) {
        return Err("CLI_GRAPH_BATCH".into());
    }
    crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(device) })?;
    crate::job_phase::set("graph-info-cudaMemGetInfo")?;
    let (mut free, mut total) = (0usize, 0usize);
    crate::generic_native::checked!(cudaMemGetInfo, unsafe {
        cudaMemGetInfo(&mut free, &mut total)
    })?;
    let free =
        free as u64 + crate::session_cache::reusable_bytes() + crate::generic_pool::available()?;
    let lanes = std::env::var("MGBFS_GENERIC_OWNER_LANES")
        .ok()
        .map(|v| v.parse::<u32>().map_err(|_| "SORTED_OWNER_LANES"))
        .transpose()?
        .unwrap_or(shards.min(4));
    let upper = requested
        .map(u64::from)
        .or_else(|| crate::generic_memory::state_space_bound(&g));
    let bytes = crate::generic_memory::preferred_state_bytes(&g);
    let banks = if g.inverse_closed()? { 3 } else { 1 };
    crate::job_phase::set("graph-info-hardware-info")?;
    let mut hw = [0u64; 8];
    crate::generic_native::checked!(mgbfs_generic_hardware_info, unsafe {
        mgbfs_generic_hardware_info(device, hw.as_mut_ptr())
    })?;
    crate::job_phase::set("graph-info-memory-admission")?;
    let plan = Plan::sorted_for_inventory(
        &g,
        device,
        world,
        shards,
        graph_bytes(&g),
        free as u64,
        upper,
        bytes,
        target,
        banks,
        lanes,
        hw[0].checked_mul(hw[5]),
    )?;
    if requested.map_or(false, |v| plan.capacity != v) {
        return Err("REQUESTED_CAPACITY_EXCEEDS_SORTED_ADMISSION".into());
    }
    Ok(
        serde_json::json!({"size_profile_capability":1,"graph_digest":digest(&g)?,"device":device,"free_bytes":free,"total_bytes":total,"sm_count":hw[0],"compute_major":hw[1],"compute_minor":hw[2],"l2_bytes":hw[3],"plan":plan}),
    )
}
pub fn global_info(args: &[String]) -> Result<()> {
    println!("{}", global_plan(args)?);
    Ok(())
}
pub fn global_plan(args: &[String]) -> Result<serde_json::Value> {
    if args.len() < 3 {
        return Err("CLI_GRAPH_GLOBAL_ARGUMENTS".into());
    }
    let g = graph(&args[0])?;
    let inventory: Vec<serde_json::Value> =
        serde_json::from_reader(std::fs::File::open(&args[1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let devices = inventory
        .iter()
        .map(|v| {
            v["device"]
                .as_u64()
                .filter(|&d| d <= u64::from(u32::MAX))
                .map(|d| d as u32)
                .ok_or("GRAPH_GLOBAL_DEVICE".to_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    let shards = args[2].parse().map_err(|_| "CLI_GRAPH_SHARDS")?;
    let requested = if args.len() > 3 && args[3] != "auto" {
        Some(args[3].parse().map_err(|_| "CLI_GRAPH_CAPACITY")?)
    } else {
        None
    };
    let batch = graph_batch(args.get(4))?;
    admit(&g, devices, inventory, shards, requested, batch)
}


/// Conditional replay of the *default* one-bank packed HASH memory plan.
/// This entry point deliberately never constructs a PackedAffine, loads a
/// device program or returns an executable Plan. A checked coordinator
/// certificate supplies its exact hypothetical immutable geometry.
#[derive(serde::Deserialize,serde::Serialize)]
#[serde(deny_unknown_fields)]
struct RootedCapacityGeometry {
    schema:u32,
    source_graph_digest:String,
    program_digest:String,
    adapter:String,
    key_bytes:u32,
    generator_bytes:u64,
    route_generators:u32,
    reachable_lower_bound:u64,
}
pub fn rooted_capacity_geometry(args:&[String])->Result<()> {
    if args.len()!=3{return Err("CLI_ROOTED_CAPACITY_GEOMETRY_ARGUMENTS".into());}
    let g=graph(&args[0])?;
    let inventory:Vec<serde_json::Value>=serde_json::from_reader(
        std::fs::File::open(&args[1]).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let request:RootedCapacityGeometry=serde_json::from_reader(
        std::fs::File::open(&args[2]).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let env=|s:&str|std::env::var(s).ok();
    let one=|s:&str|env(s).as_deref()==Some("1");
    // Restrict this proof to the identical ordinary packed count
    // envelope. No sorted, nearest, archive/cold or ranked variants.
    if request.schema!=1||request.source_graph_digest!=digest(&g)?
        ||!matches!(&g.action,GraphAction::Matrix{..})
        ||!matches!(request.adapter.as_str(),"matrix-rooted-sparse"|"matrix-rooted-synchrony"|
            "matrix-rooted-ideal"|"matrix-rooted-synchrony-ideal")
        ||crate::permutation_bitmap::PackedAffine::requested().map_err(str::to_owned)?.as_deref()!=Some(request.adapter.as_str())
        ||env("MGBFS_SEGMENT_AFFINE_PACKED_EXPECTED").as_deref()!=Some(request.program_digest.as_str())
        ||request.program_digest.len()!=64||!request.program_digest.bytes().all(|x|x.is_ascii_hexdigit())
        ||request.key_bytes==0||request.key_bytes>crate::segmented_strategy::affine_packed_key_limit()
        ||request.generator_bytes==0||request.route_generators==0||request.route_generators as usize>g.generator_count()
        ||(!one("MGBFS_SEGMENT_REDUCE_GENERATORS")&&request.route_generators as usize!=g.generator_count())
        ||!one("MGBFS_EXPERIMENTAL_SEGMENTED24")||env("MGBFS_SEGMENT_STRATEGY").as_deref()!=Some("batch")
        ||one("MGBFS_EXPERIMENTAL_BITMAP")||one("MGBFS_GENERIC_PATH_APPEND_ONLY")
        ||one("MGBFS_GENERIC_PATH_WINDOW")||one("MGBFS_GENERIC_PATH_BIDIRECTIONAL")
        ||segmented_nearest_requested()||env("MGBFS_GENERIC_HISTORY").as_deref()==Some("sorted")
        ||env("MGBFS_GENERIC_TRANSPORT").as_deref()==Some("parent")
        ||env("MGBFS_GENERIC_SORT").as_deref()==Some("radix")
        ||std::env::var_os("MGBFS_SEGMENT_HISTORY_DIRECTORY").is_some()
        ||crate::generic_gemm::requested()?
        ||crate::generic_distributed_memory::dense_local_direct_rank_requested()?
        ||crate::segmented_strategy::bitmap_dense_weighted_interval_requested()?
        ||crate::generic_distributed_memory::compact_path_requested(){
        return Err("ROOTED_CAPACITY_GEOMETRY_CONTRACT".into());
    }
    let world=inventory.len();
    if !(1..=128).contains(&world){return Err("GRAPH_GLOBAL_INVENTORY_SHAPE".into());}
    // At most MAX_ARENA_CAPACITY rows can be resident on any rank.
    // A verified orbit lower bound larger than their sum makes every
    // valid graph upper (including resource-dependent optional bounds)
    // irrelevant both to clipping and to preserve/aggregate tests.
    let threshold=(world as u64)*u64::from(crate::generic_memory::MAX_ARENA_CAPACITY)+1;
    if request.reachable_lower_bound<threshold
        ||g.expected_max_unique_states.is_some_and(|x|x<threshold)
        ||env("MGBFS_CERTIFIED_ORBIT_BOUND").is_some_and(|s|{
            s.split_once(':').map_or(true,|(binding,count)|binding!=request.source_graph_digest
                ||count.parse::<u64>().map_or(true,|n|n<threshold))
        }){
        return Err("ROOTED_CAPACITY_GEOMETRY_UPPER_NOT_INACTIVE".into());}
    let reserve=crate::generic_memory::admission_reserve_bytes()?;
    let mut free=Vec::new();let mut devices=Vec::new();
    for item in &inventory{
        let d=item["device"].as_u64().filter(|&x|x<=u64::from(u32::MAX)).ok_or("GRAPH_GLOBAL_DEVICE")?;
        let f=item["free_bytes"].as_u64().ok_or("GRAPH_GLOBAL_FREE_BYTES")?;
        let t=item["total_bytes"].as_u64().ok_or("GRAPH_GLOBAL_TOTAL_BYTES")?;
        if f==0||f>t||item["additional_reserve_bytes"].as_u64()!=Some(reserve){
            return Err("ROOTED_CAPACITY_GEOMETRY_INVENTORY".into());}
        devices.push(d as u32);free.push(f);
    }
    // Compact rooted matrix codecs always have coordinates=None and
    // one-bank history. The certified lower proves the graph upper
    // cannot change the cold selector, even if its acquisition is
    // declined under different host pressure.
    let (plans,cuts,note)=crate::generic_distributed_memory::path_queue::admit(
        world as u32,request.key_bytes,1,request.route_generators,request.generator_bytes,
        &free,None,1,1,HistoryMemory{extra_row_bytes:0,shared_path_queues:false},Some(&inventory),None,true,false)?;
    if plans.iter().any(|p|p.history_layers!=1||p.state_bytes!=1||p.elements!=request.key_bytes
        ||p.generator_bytes!=request.generator_bytes||p.parent_transport||p.sort_candidates
        ||p.history_algorithm!="HASH"||p.generator_backend!="cuda"||(world>1&&!p.compact_transport)){
        return Err("ROOTED_CAPACITY_GEOMETRY_PLAN_CONTRACT".into());}
    println!("{}",serde_json::json!({
        "schema":1,"status":"CONDITIONAL_GEOMETRY_ONLY","admission":"NOT_ADMITTED",
        "method":"ROOTED_DEFAULT_HASH_GEOMETRY_V1","request":request,
        "devices":devices,"inventory":inventory,"reserve":reserve,
        "conditional_capacity_by_rank":plans.iter().map(|p|p.capacity).collect::<Vec<_>>(),
        "conditional_owner_cuts":cuts,
        "conditional_batch_by_rank":plans.iter().map(|p|p.batch).collect::<Vec<_>>(),
        "upper_inactive_threshold":threshold,"batch_geometry":note
    }));
    Ok(())
}

#[derive(serde::Deserialize)]
struct SizeProfile {
    minimum_frontier: u64,
    batch: u32,
    #[serde(default)]
    status: String,
    #[serde(default)]
    maximum_measured_frontier: u64,
    #[serde(default)]
    frontier_max_rank_bucket: Option<u32>,
    generator_backend: String,
}
#[derive(serde::Deserialize)]
struct WindowRequest {
    #[serde(default)]
    min_length: u32,
    max_length: u32,
    disk_budget: u64,
}
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
enum ArchiveRoots {
    Local(std::path::PathBuf),
    External(Vec<std::path::PathBuf>),
}
#[derive(serde::Deserialize, serde::Serialize)]
struct ArchiveCheckpoint {
    root: ArchiveRoots,
    graph_digest: String,
    layer_sizes: Vec<u64>,
    manifests: Vec<String>,
    owner_cuts: Vec<u64>,
}
#[derive(serde::Deserialize)]
struct Launch {
    #[serde(default, alias = "external_archive_checkpoint")]
    archive_checkpoint: Option<ArchiveCheckpoint>,
    #[serde(default)]
    online_size_tuning: bool,
    #[serde(default)]
    save_all_states: bool,
    #[serde(default)]
    size_profiles: Vec<SizeProfile>,
    graph_digest: String,
    devices: Vec<u32>,
    plan: Plan,
    #[serde(default)]
    rank_plans: Vec<Plan>,
    #[serde(default)]
    owner_cuts: Option<Vec<u64>>,
    #[serde(default)]
    segmented_owner_weights: Option<Vec<u64>>,
    #[serde(default)]
    weighted_dense_owner_ends: Option<Vec<u64>>,
    #[serde(default)]
    profile_max_layers: Option<u32>,
    #[serde(default)]
    profile_hash_row_ceiling: Option<u64>,
    #[serde(default)]
    packet_job_token: Option<String>,
    #[serde(default)]
    path_targets: Option<Vec<Vec<i64>>>,
    #[serde(default)]
    path_bidirectional: bool,
    #[serde(default)]
    path_window: Option<WindowRequest>,
    #[serde(default)]
    path_max_depth: Option<u32>,
}
fn valid_frontier_bucket(bucket: u32, segmented: bool) -> bool {
    bucket <= if segmented { 63 } else { 31 }
}

#[cfg(test)]
mod bucket_width_tests {
    #[test]
    fn legacy_and_segmented_widths() {
        assert!(super::valid_frontier_bucket(31, false));
        assert!(!super::valid_frontier_bucket(32, false));
        assert!(super::valid_frontier_bucket(32, true));
        assert!(super::valid_frontier_bucket(63, true));
        assert!(!super::valid_frontier_bucket(64, true));
    }
}

fn agree_segmented_communicator(
    agreement: &crate::segmented_host_ready::HostAgreement,
    devices: &[u32],
    rank: u32,
) -> Result<()> {
    // This host-only vote precedes both bootstrap-ID reuse and comm_take/create.
    // The ordered device list and transport environment are part of the epoch.
    let mode: Result<_> = (|| {
        crate::segmented_host_ready::injected("comm-mode")?;
        crate::session_cache::test_drop_parked_segmented_comm()?;
        let external = std::env::var("MGBFS_SEGMENT_EXTERNAL_LINK").as_deref() == Ok("1");
        // Rank-local ordinals, loader paths, and NIC names may differ across hosts.
        // The runtime byte hashes in the descriptor still cover the loaded libraries.
        let transport = std::env::vars()
            .filter(|(key, _)| {
                let local = matches!(
                    key.as_str(),
                    "CUDA_VISIBLE_DEVICES"
                        | "CUDA_DEVICE_ORDER"
                        | "LD_LIBRARY_PATH"
                        | "LD_PRELOAD"
                        | "LD_AUDIT"
                        | "NCCL_SOCKET_IFNAME"
                        | "NCCL_IB_HCA"
                        | "MGBFS_SEGMENT_PACKET_BIND_ADDR"
                );
                let relevant = local
                    || key.starts_with("NCCL_")
                    || matches!(
                        key.as_str(),
                        "CUDA_MODULE_LOADING"
                            | "CUDA_DISABLE_PTX_JIT"
                            | "MGBFS_SEGMENT_PACKET_CONTROL_ADDR"
                    );
                relevant && !(external && local)
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        Ok(serde_json::json!({
            "schema": 1,
            "communicator": crate::session_cache::segmented_comm_identity()?,
            "runtime": crate::segmented_host_ready::runtime_identity()?,
            "devices": devices,
            "transport": transport,
        }))
    })();
    agreement.agree("comm-mode", &mode, mode.as_ref().ok())?;
    eprintln!(
        "SEGMENTED_COMM_AGREEMENT rank={rank} {}",
        mode.as_ref().map_err(Clone::clone)?["communicator"]
    );
    Ok(())
}

fn distributed_bootstrap_id(bootstrap: &Path, rank: u32) -> Result<[u8; 128]> {
    let mut id = [0u8; 128];
    if rank == 0 {
        if bootstrap.exists() {
            return Err("GRAPH_BOOTSTRAP_ALREADY_EXISTS".into());
        }
        id = crate::session_cache::bootstrap_id(|| {
            let mut fresh = [0u8; 128];
            crate::generic_native::checked!(mgbfs_nccl_unique_id, unsafe {
                mgbfs_nccl_unique_id(fresh.as_mut_ptr().cast())
            })?;
            Ok(fresh)
        })?;
        let temporary = bootstrap.with_extension("tmp");
        std::fs::write(&temporary, id).map_err(|e| e.to_string())?;
        std::fs::rename(temporary, bootstrap).map_err(|e| e.to_string())?;
    } else {
        let waiter = crate::session_wait::FileWaiter::new(
            bootstrap.parent().ok_or("GRAPH_BOOTSTRAP_PARENT")?,
        );
        if !waiter.wait(bootstrap, None, Some(Duration::from_secs(60)))? {
            return Err("GRAPH_BOOTSTRAP_TIMEOUT".into());
        }
        let raw = std::fs::read(bootstrap).map_err(|e| e.to_string())?;
        if raw.len() != 128 {
            return Err("GRAPH_BOOTSTRAP_SIZE".into());
        }
        id.copy_from_slice(&raw);
        let cached = crate::session_cache::bootstrap_id(|| Ok(id))?;
        if cached != id {
            return Err("GENERIC_SESSION_COMM_ID_MISMATCH".into());
        }
    }
    Ok(id)
}

pub fn run(args: &[String]) -> Result<()> {
    let rank_started = Instant::now();
    let segmented = std::env::var("MGBFS_EXPERIMENTAL_SEGMENTED24").as_deref() == Ok("1");
    if !segmented {
        let value = match std::env::var("MGBFS_SEGMENT_STRATEGY") {
            Ok(v) => Some(v),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => return Err("SEGMENT_STRATEGY_INVALID".into()),
        };
        let strategy = crate::segmented_strategy::SegmentStrategy::parse(value.as_deref())
            .map_err(str::to_owned)?;
        if strategy != crate::segmented_strategy::SegmentStrategy::Atomic {
            return Err("SEGMENT_STRATEGY_REQUIRES_SEGMENTED_BACKEND".into());
        }
    }
    if args.len() != 6 {
        return Err("CLI_GRAPH_RANK_ARGUMENTS".into());
    }
    let launch: Launch =
        serde_json::from_reader(std::fs::File::open(&args[1]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let segmented_window = launch.path_window.is_some() && segmented_window_requested();
    let segmented_nearest = launch.path_window.is_none() && segmented_nearest_requested();
    let segmented_path = segmented_nearest || segmented_window;
    let rank: u32 = args[2].parse().map_err(|_| "CLI_GRAPH_RANK")?;
    let bootstrap = Path::new(&args[3]);
    let output = Path::new(&args[4]);
    crate::native_fault::reset(Some(rank), launch.devices.get(rank as usize).copied());
    // File/graph validation is a local result until all segmented ranks report.
    // A missing or malformed launch file cannot establish a world size and is
    // still handled by the parent supervisor rather than this agreement.
    let ready = if segmented {
        Some(crate::segmented_host_ready::HostAgreement::new(
            bootstrap,
            rank,
            launch.plan.world,
        )?)
    } else {
        None
    };
    let validated: Result<_> = (|| {
        let g = graph(&args[0])?;
        let packed =
            crate::permutation_bitmap::PackedAffine::from_env(&g).map_err(str::to_owned)?;
        let generator_bytes = packed
            .as_ref()
            .map_or_else(|| Ok(graph_bytes(&g)), |p| p.generator_bytes())
            .map_err(str::to_owned)?;
        if packed.is_some() != launch.plan.resident_state.is_some()
            || packed
                .as_ref()
                .zip(launch.plan.resident_state.as_ref())
                .is_some_and(|(codec, spec)| {
                    spec.source_elements != codec.output_elements
                        || spec.key_bytes != codec.key_bytes
                        || spec.program_digest != codec.digest
                        || spec.route_labels != codec.route_labels
                        || spec.codec != "affine-packed-v1"
                })
        {
            return Err("AFFINE_PACKED_LAUNCH_IDENTITY".into());
        }
        if launch.graph_digest != digest(&g)?
            || launch.devices.len() != launch.plan.world as usize
            || rank >= launch.plan.world
            || launch.plan.generator_bytes < generator_bytes
        {
            return Err("GRAPH_LAUNCH_IDENTITY_OR_GEOMETRY".into());
        }
        if launch.profile_hash_row_ceiling.is_some()
            && (!segmented
                || launch.profile_max_layers.is_none()
                || launch.path_targets.is_some()
                || launch.save_all_states
                || launch.archive_checkpoint.is_some()
                || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() != Ok("1"))
        {
            return Err("HASH_FOOTPRINT_REQUIRES_BITMAP_COUNT_PILOT".into());
        }
        if launch.save_all_states && (!segmented || launch.path_targets.is_some() || segmented_path)
        {
            return Err("STATE_ARCHIVE_REQUIRES_SEGMENTED_TRAVERSAL".into());
        }
        if launch.plan.dense_local_direct_rank
            != crate::generic_distributed_memory::dense_local_direct_rank_requested()?
            || (launch.plan.dense_local_direct_rank
                && (!segmented || launch.plan.world != 1 || launch.path_targets.is_some()))
        {
            return Err("DENSE_LOCAL_DIRECT_RANK_LAUNCH_MISMATCH".into());
        }
        let target_digest = if segmented_path {
            validate_segmented_path_options(
                launch.devices.len(),
                launch.path_bidirectional,
                segmented_window,
            )?;
            validate_segmented_nearest_plan(&g, &launch.plan)?;
            if launch.profile_max_layers.is_some()
                || launch.online_size_tuning
                || !launch.size_profiles.is_empty()
                || (segmented_window && launch.path_max_depth.is_some())
            {
                return Err("SEGMENTED_NEAREST_UNSUPPORTED_PROFILE".into());
            }
            let targets = launch
                .path_targets
                .as_deref()
                .ok_or("SEGMENTED_NEAREST_TARGETS")?;
            Some(segmented_nearest_targets_digest(&g, targets)?)
        } else {
            if launch.path_max_depth.is_some() {
                return Err("PATH_MAX_DEPTH_REQUIRES_SEGMENTED_NEAREST".into());
            }
            None
        };
        if launch.path_window.as_ref().is_some_and(|window| {
            window.min_length > window.max_length || launch.path_targets.is_none()
        }) {
            return Err("NATIVE_WINDOW_OWNER_LAYOUT".into());
        }
        if crate::generic_memory::nearest_direct_rows()
            && (launch.path_targets.is_none() || launch.path_window.is_some())
        {
            return Err("NATIVE_PATH_ADMISSION_MODE_MISMATCH".into());
        }
        let invalid_byte_path = launch.plan.state_bytes == 1
            && (launch.plan.packed_candidates()
                || crate::generic_memory::preferred_state_bytes(&g) != 1
                || (launch.path_bidirectional
                    && launch.path_targets.as_ref().is_some_and(|goals| {
                        goals
                            .iter()
                            .flatten()
                            .any(|&value| u8::try_from(value).is_err())
                    })));
        if launch.path_targets.is_some()
            && (invalid_byte_path
                || launch.plan.parent_transport
                || launch.plan.sort_candidates
                || launch.plan.generator_backend != "cuda"
                || launch.online_size_tuning)
        {
            return Err("NATIVE_DISTRIBUTED_PATH_OWNER_LAYOUT".into());
        }
        let compact_path = crate::generic_distributed_memory::compact_path_requested();
        if !segmented && launch.plan.compact_transport != compact_path {
            return Err("NATIVE_PATH_COMPACT_ADMISSION_MODE_MISMATCH".into());
        }
        if compact_path
            && (segmented
                || launch.path_targets.is_none()
                || launch.plan.world < 2
                || launch.plan.compact_packet_slots != 3
                || launch.plan.compact_receive_slots != 3
                || !crate::generic_distributed_native::compact_path_available())
        {
            return Err("NATIVE_PATH_COMPACT_LAYOUT".into());
        }
        if segmented
            && packed.is_none()
            && launch.plan.state_bytes == 1
            && crate::generic_memory::preferred_state_bytes(&g) != 1
            && segmented_byte_dictionary(&g).is_none()
        {
            return Err("SEGMENTED_RESIDENT_ALPHABET_MISMATCH".into());
        }
        if launch.path_targets.is_some()
            && ((segmented && !segmented_path)
                || launch.plan.history_layers != 1
                || launch.plan.history_algorithm != "HASH"
                || launch.profile_max_layers.is_some())
        {
            return Err("NATIVE_DISTRIBUTED_PATH_REQUIRES_APPEND_ONLY_HASH".into());
        }
        let packet_job_token = if launch.plan.compact_transport
            && launch.plan.world > 1
            && std::env::var_os("MGBFS_SEGMENT_PACKET_CONTROL_ADDR").is_some()
        {
            Some(parse_job_token(launch.packet_job_token.as_deref())?)
        } else {
            None
        };
        let plans = if launch.rank_plans.is_empty() {
            vec![launch.plan.clone(); launch.devices.len()]
        } else {
            launch.rank_plans.clone()
        };
        if plans.len() != launch.devices.len() {
            return Err("GRAPH_RANK_PLANS".into());
        }
        let full_traversal = segmented
            && !segmented_path
            && launch.path_targets.is_none()
            && launch.path_window.is_none();
        let reduced = reduced_segmented_traversal(&g, full_traversal);
        let input_generators = g.generator_count() as u32;
        let route_generators = packed.as_ref().map_or(reduced.as_ref().unwrap_or(&g).generator_count() as u32,|codec|codec.route_generators());
        for p in &plans {
            // Older launch manifests size the queues before folding. Both
            // shapes are exact; the worker lowers the older shape before use.
            if packed.is_some() {
                p.validate(route_generators)?;
            } else if route_generators != input_generators && p.history_algorithm == "HASH" {
                p.validate(route_generators)
                    .or_else(|_| p.validate(input_generators))?;
            } else {
                p.validate(input_generators)?;
            }
            if p.history_algorithm != launch.plan.history_algorithm
                || p.history_layers != launch.plan.history_layers
                || p.world != launch.plan.world
                || p.shards != launch.plan.shards
                || p.elements != launch.plan.elements
                || p.state_bytes != launch.plan.state_bytes
                || p.batch != launch.plan.batch
                || p.queue_capacity != launch.plan.queue_capacity
                || p.compact_transport != launch.plan.compact_transport
                || p.dense_local_direct_rank != launch.plan.dense_local_direct_rank
                || p.compact_packet_slots != launch.plan.compact_packet_slots
                || p.compact_receive_slots != launch.plan.compact_receive_slots
                || p.resident_state != launch.plan.resident_state
                || p.generator_bytes < generator_bytes
            {
                return Err("GRAPH_TRANSPORT_GEOMETRY".into());
            }
        }
        let weighted = crate::segmented_strategy::bitmap_dense_weighted_interval_requested()?;
        if weighted != launch.weighted_dense_owner_ends.is_some() {
            return Err("BITMAP_WEIGHTED_INTERVAL_OWNER_ENDS_REQUIRED".into());
        }
        if let Some(ends) = &launch.weighted_dense_owner_ends {
            let archive_supported = !launch.save_all_states
                || matches!(
                    crate::segmented_strategy::bitmap_dense_weighted_action()?,
                    crate::segmented_strategy::WeightedDenseAction::Rotation { .. }
                );
            if !segmented
                || segmented_path
                || launch.path_targets.is_some()
                || launch.path_bidirectional
                || launch.path_window.is_some()
                || !archive_supported
                || launch.segmented_owner_weights.is_some()
                || !launch.plan.compact_transport
                || launch.plan.shards != 1
                || packet_job_token.is_none()
                || !(2..=128).contains(&plans.len())
            {
                return Err("BITMAP_WEIGHTED_INTERVAL_REQUIRES_COMPACT_DENSE_RANK_PUSH".into());
            }
            if ends.len() != plans.len()
                || ends[0] == 0
                || ends.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err("BITMAP_WEIGHTED_INTERVAL_OWNER_ENDS_INVALID".into());
            }
        }
        if let Some(weights) = &launch.segmented_owner_weights {
            if !segmented
                || launch.plan.history_algorithm != "HASH"
                || packet_job_token.is_none()
                || launch.path_targets.is_some()
                || launch.path_bidirectional
                || launch.path_window.is_some()
                || launch.save_all_states
                || std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1")
            {
                return Err("SEGMENTED_OWNER_PIN_SCOPE".into());
            }
            if weights.len() != plans.len() || weights.contains(&0) {
                return Err("SEGMENTED_OWNER_PIN_WEIGHTS".into());
            }
            let expected =
                crate::segmented_history::weighted_owner_cuts(weights).map_err(str::to_owned)?;
            if launch.owner_cuts.as_deref() != Some(expected.as_slice()) {
                return Err("SEGMENTED_OWNER_PIN_CUTS".into());
            }
        }
        if segmented_path {
            for plan in &plans {
                validate_segmented_nearest_plan(&g, plan)?;
            }
        }
        let mut previous_base = None;
        let mut buckets = std::collections::BTreeSet::new();
        for p in &launch.size_profiles {
            if p.batch == 0
                || p.batch > launch.plan.batch
                || !matches!(p.generator_backend.as_str(), "cuda" | "gemm")
                || (p.generator_backend == "gemm" && launch.plan.generator_backend != "gemm")
            {
                return Err("SIZE_PROFILE_LAUNCH_INVALID".into());
            }
            if let Some(bucket) = p.frontier_max_rank_bucket {
                if !valid_frontier_bucket(bucket, segmented)
                    || !buckets.insert(bucket)
                    || !matches!(
                        p.status.as_str(),
                        "LIVE_CHUNK_EMPIRICAL_PROFILE" | "REUSED_SOURCE_LIVE_BUCKET"
                    )
                {
                    return Err("SIZE_PROFILE_BUCKET_INVALID".into());
                }
            } else {
                if previous_base.map_or(p.minimum_frontier != 0, |previous| {
                    p.minimum_frontier <= previous
                }) {
                    return Err("SIZE_PROFILE_BASE_INVALID".into());
                }
                previous_base = Some(p.minimum_frontier);
            }
        }
        if !launch.size_profiles.is_empty() && previous_base.is_none() {
            return Err("SIZE_PROFILE_BASE_MISSING".into());
        }
        let seconds: u64 = args[5].parse().map_err(|_| "CLI_GRAPH_SECONDS")?;
        // Each supervisor derives this budget from the rank's local wall lease.
        // Only the resulting stop vote is collective.
        let soft_deadline = match std::env::var("MGBFS_PROFILE_SOFT_DEADLINE_MS") {
            Ok(value) => {
                if !segmented
                    || launch.profile_max_layers.is_none()
                    || launch.path_targets.is_some()
                    || launch.save_all_states
                {
                    return Err("PROFILE_SOFT_DEADLINE_REQUIRES_SEGMENTED_COUNT_PILOT".into());
                }
                let millis = value
                    .parse::<u64>()
                    .ok()
                    .filter(|&millis| millis > 0)
                    .ok_or("PROFILE_SOFT_DEADLINE_INVALID")?;
                Some(
                    rank_started
                        .checked_add(Duration::from_millis(millis))
                        .ok_or("PROFILE_SOFT_DEADLINE_INVALID")?,
                )
            }
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err("PROFILE_SOFT_DEADLINE_INVALID".into());
            }
        };
        // Profiles and routes can run inside the same resident worker. Only a full
        // segmented traversal is eligible for a terminal witness.
        let terminal_depth =
            if segmented && launch.path_targets.is_none() && launch.profile_max_layers.is_none() {
                terminal_evidence::requested_depth()?
            } else {
                None
            };
        if output.exists() {
            return Err("CLI_GRAPH_OUTPUT_EXISTS".into());
        }
        std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
        Ok((
            g,
            reduced,
            route_generators,
            plans,
            seconds,
            packet_job_token,
            target_digest,
            terminal_depth,
            soft_deadline,
        ))
    })();
    if let Some(agreement) = &ready {
        let descriptor=validated.as_ref().ok().map(|(_,_,route_generators,plans,seconds,packet_job_token,target_digest,terminal_depth,_)| {
   let mut descriptor = serde_json::json!({"schema":1,"graph_digest":launch.graph_digest,"devices":launch.devices,"plan":launch.plan,"owner_cuts":launch.owner_cuts,"packet_job_token":packet_job_token});
   descriptor["traversal_generators"] = (*route_generators).into();
   if let Some(weights) = &launch.segmented_owner_weights {
    descriptor["segmented_owner_weights"] = serde_json::json!(weights);
   }
   if let Some(ends) = &launch.weighted_dense_owner_ends {
    descriptor["weighted_dense_owner_ends"] = serde_json::json!(ends);
   }
   // The layer cap bounds Dense owner migration's payback horizon and can
   // change whether ranks collectively enter migration before the next layer.
   if let Some(layers) = launch.profile_max_layers {
    descriptor["profile_max_layers"] = serde_json::json!(layers);
   }
   if let Some(rows) = launch.profile_hash_row_ceiling {
    descriptor["profile_hash_row_ceiling"] = serde_json::json!(rows);
   }
   if let Some(depth) = terminal_depth {
    descriptor["terminal_evidence_depth"] = serde_json::json!(depth);
   }
   if launch.save_all_states {
    descriptor["save_all_states"] = serde_json::json!(true);
   }
   if let Some(digest) = target_digest {
    descriptor["segmented_path"] = serde_json::json!({
     "version": 1, "target_sha256": digest, "max_depth": launch.path_max_depth,
     "bidirectional": launch.path_bidirectional,
     "window": launch.path_window.as_ref().map(|w|[u64::from(w.min_length),u64::from(w.max_length),w.disk_budget]),
     "max_seconds": seconds, "rank_plans": plans
    });
   }
   descriptor
  });
        agreement.agree("arguments", &validated, descriptor.as_ref())?;
    }
    let (g, reduced, _, plans, seconds, packet_job_token, _, terminal_depth, soft_deadline) =
        validated?;
    crate::native_fault::reset(Some(rank), Some(launch.devices[rank as usize]));
    let rank_plan = plans[rank as usize].clone();
    if let Some(agreement) = &ready {
        agree_segmented_communicator(agreement, &launch.devices, rank)?;
    }
    let id = distributed_bootstrap_id(bootstrap, rank)?;
    if segmented {
        return run_segmented(
            &g,
            reduced.as_ref(),
            &launch,
            rank,
            rank_plan,
            &id,
            packet_job_token,
            seconds,
            soft_deadline,
            output,
            ready.as_ref().ok_or("SEGMENTED_HOST_AGREEMENT_MISSING")?,
            segmented_nearest,
            terminal_depth,
        );
    }
    let reverse_graph = if launch.path_bidirectional {
        let goals = launch
            .path_targets
            .as_deref()
            .ok_or("NATIVE_PATH_TARGETS")?;
        Some(g.reversed_for_paths(goals)?)
    } else {
        None
    };
    let device = launch.devices[rank as usize];
    if rank_plan.compact_transport {
        crate::generic_native::checked!(cudaSetDevice, unsafe { cudaSetDevice(device as i32) })?;
    }
    let cache_shape = format!(
        "{}:{}",
        serde_json::to_string(&rank_plan).map_err(|e| e.to_string())?,
        std::env::var("MGBFS_GENERIC_GENERATOR").unwrap_or_default()
    );
    if rank_plan.history_algorithm == "HASH" {
        let mut required = GenericDistributedBfs::buffer_requirements(
            &g,
            &rank_plan,
            launch.owner_cuts.as_deref(),
        )?;
        if let Some(reverse) = &reverse_graph {
            required.extend(GenericDistributedBfs::reverse_buffer_requirements(
                reverse,
                &rank_plan,
                launch.owner_cuts.as_deref(),
            )?);
        }
        if launch.path_window.is_some() {
            let row = g.start.len() * 8;
            let edge_bytes = GenericDistributedBfs::window_plan_edge_bytes(&rank_plan);
            let scratch = if launch.path_bidirectional {
                edge_bytes.max(crate::generic_path_native::WINDOW_JOIN_ROWS * 4)
            } else {
                edge_bytes
            };
            required.extend([
                row,
                8,
                4,
                g.start.len() * rank_plan.state_bytes as usize,
                scratch,
            ]);
            if rank_plan.compact_transport {
                required.push(edge_bytes);
            }
        } else if launch.path_targets.is_some() {
            required.extend(crate::generic_path_native::distributed_workspace(
                g.start.len() as u64,
                rank_plan.state_bytes,
                rank_plan.world as usize,
                launch.path_bidirectional,
            )?);
            required.push(rank_plan.capacity as usize * crate::generic_path_native::PARENT_BYTES);
            if launch.path_bidirectional {
                required
                    .push(rank_plan.capacity as usize * crate::generic_path_native::PARENT_BYTES);
            }
        }
        crate::session_cache::begin_generic(cache_shape, &required)?;
    } else {
        crate::session_cache::begin(cache_shape);
    }
    let _signals = Signals::new();
    let setup = Instant::now();
    let cuts = launch.owner_cuts.as_deref();
    let mut bfs = if rank_plan.compact_transport {
        let endpoint = PacketEndpoint::from_env(rank_plan.world, rank, packet_job_token)?
            .ok_or("NATIVE_PATH_COMPACT_ENDPOINT")?;
        GenericDistributedBfs::new_with_packet_endpoint(
            &g,
            device,
            rank,
            rank_plan.clone(),
            &id,
            0x19f856a2,
            64,
            cuts,
            endpoint,
        )?
    } else {
        GenericDistributedBfs::new_with_cuts(
            &g,
            device,
            rank,
            rank_plan.clone(),
            &id,
            0x19f856a2,
            64,
            cuts,
        )?
    };
    if launch.online_size_tuning {
        bfs.enable_online_size_tuning();
    }
    let setup_seconds = setup.elapsed().as_secs_f64();
    eprintln!("MGBFS_GRAPH_READY rank={rank} device={device}");
    crate::job_phase::set("bfs")?;
    if let Some(goals) = &launch.path_targets {
        let mut reverse = if let Some(graph) = &reverse_graph {
            let setup = bfs.reverse_path_arena(graph, launch.owner_cuts.as_deref(), goals);
            if bfs.collective_stop(u32::from(setup.is_err()))? != 0 {
                return Err(setup
                    .err()
                    .unwrap_or_else(|| "NATIVE_PATH_REMOTE_REVERSE_ARENA".into()));
            }
            Some(setup?)
        } else {
            None
        };
        let mut result = if let Some(window) = &launch.path_window {
            if let Some(reverse) = reverse.as_mut() {
                crate::generic_path_native::distributed_window_bidirectional(
                    &mut bfs,
                    reverse,
                    goals,
                    window.min_length,
                    window.max_length,
                    window.disk_budget,
                    seconds,
                    output,
                )?
            } else {
                crate::generic_path_native::distributed_window_forward(
                    &mut bfs,
                    goals,
                    window.max_length,
                    window.disk_budget,
                    seconds,
                    output,
                )?
            }
        } else if let Some(reverse) = reverse.as_mut() {
            crate::generic_path_native::distributed_bidirectional(
                &mut bfs, reverse, goals, seconds,
            )?
        } else {
            crate::generic_path_native::distributed_forward(&mut bfs, goals, seconds)?
        };
        if rank_plan.compact_transport {
            result.receipt["native_exchange"] = serde_json::json!("COMPACT_RAW_TX3_RX3");
        }
        crate::job_phase::set("retiring")?;
        bfs.quiesce()?;
        if let Some(reverse) = reverse.as_ref() {
            reverse.quiesce()?;
        }
        let receipt = serde_json::to_vec_pretty(&result.receipt).map_err(|e| e.to_string())?;
        std::fs::write(output.join("path.json.tmp"), receipt).map_err(|e| e.to_string())?;
        std::fs::rename(output.join("path.json.tmp"), output.join("path.json"))
            .map_err(|e| e.to_string())?;
        crate::session_cache::permit_comm(true);
        drop(result);
        return Ok(());
    }
    crate::session_cache::generic_requirements_consumed()?;
    let start = Instant::now();
    let mut sizes = vec![1u64];
    let mut times = vec![];
    let (status, reason) = loop {
        crate::native_fault::layer(sizes.len() as u64, sizes.len() as u64 - 1);
        let local = if CANCELLED.load(Ordering::Relaxed) || crate::job_phase::cancelled() {
            1
        } else if launch
            .profile_max_layers
            .map_or(false, |limit| sizes.len() as u32 > limit)
        {
            3
        } else if seconds != 0 && start.elapsed() >= Duration::from_secs(seconds) {
            2
        } else {
            0
        };
        let vote = bfs.collective_stop(local)?;
        if vote != 0 {
            break (
                "INCOMPLETE",
                if vote == 1 {
                    "CANCELLED".to_owned()
                } else if vote == 3 {
                    "PROFILE_LAYER_LIMIT".to_owned()
                } else {
                    "DEADLINE".to_owned()
                },
            );
        }
        if let Some(p) = launch
            .size_profiles
            .iter()
            .rev()
            .find(|p| p.frontier_max_rank_bucket == Some(bfs.frontier_bucket()))
            .or_else(|| {
                launch.size_profiles.iter().rev().find(|p| {
                    p.frontier_max_rank_bucket.is_none()
                        && p.minimum_frontier <= bfs.global_frontier()
                })
            })
        {
            bfs.set_size_profile(p.batch, p.generator_backend == "gemm")?;
            if matches!(
                p.status.as_str(),
                "LIVE_CHUNK_EMPIRICAL_PROFILE" | "REUSED_SOURCE_LIVE_BUCKET"
            ) && (p.frontier_max_rank_bucket == Some(bfs.frontier_bucket())
                || p.frontier_max_rank_bucket.is_none()
                    && p.maximum_measured_frontier == bfs.global_frontier())
            {
                bfs.cache_current_size_profile(p.batch, p.generator_backend == "gemm")?;
            }
        }
        let layer = Instant::now();
        match bfs.advance()? {
            DistributedAdvance::Layer { global, .. } => {
                sizes.push(global);
                crate::native_fault::completed(sizes.len() as u64 - 1);
                times.push(layer.elapsed().as_secs_f64());
            }
            DistributedAdvance::Complete => break ("COMPLETE", "FRONTIER_EXHAUSTED".to_owned()),
            DistributedAdvance::Resource { fatal } => {
                break ("INCOMPLETE", format!("RESOURCE_{fatal}"))
            }
        }
    };
    let bfs_seconds = start.elapsed().as_secs_f64();
    crate::job_phase::set("retiring")?;
    let current = bfs.sample_global(1000)?;
    let previous = bfs.previous_small_sample(*sizes.iter().rev().nth(1).unwrap_or(&0))?;
    let states = serde_json::json!({"schema":2,"state_encoding":"signed_int64_vectors","current":current,"previous_small":previous,"current_sample_global_limit":1000});
    let state_bytes = serde_json::to_vec(&states).map_err(|e| e.to_string())?;
    use sha2::{Digest, Sha256};
    let sha = Sha256::digest(&state_bytes)
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect::<String>();
    std::fs::write(output.join("states.json"), state_bytes).map_err(|e| e.to_string())?;
    let report = serde_json::json!({"schema":2,"rank":rank,"world":launch.plan.world,"device":launch.devices[rank as usize],"status":status,"reason":reason,"graph_digest":launch.graph_digest,"states_sha256":sha,"layer_sizes":sizes,"layer_seconds":times,"bfs_seconds":bfs_seconds,"source_retries":bfs.source_retries(),"size_profile_count":launch.size_profiles.len(),"online_size_profile_events":bfs.size_profile_events(),"setup_seconds":setup_seconds,"plan":rank_plan,"backend":if rank_plan.history_layers==3{"GENERIC_DISTRIBUTED_EXACT_THREE_BANK_HISTORY"}else{"GENERIC_DISTRIBUTED_EXACT_ALL_VISITED"},"profile_status":"MEMORY_ADMITTED_NOT_THROUGHPUT_TUNED"});
    std::fs::write(
        output.join("report.json.tmp"),
        serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    std::fs::rename(output.join("report.json.tmp"), output.join("report.json"))
        .map_err(|e| e.to_string())?;
    bfs.quiesce()?;
    crate::session_cache::permit_comm(true);
    Ok(())
}

fn decode_resident_alphabet(
    current: &mut [Vec<i64>],
    previous: &mut [Vec<i64>],
    alphabet: Option<&[i64]>,
) -> Result<()> {
    if let Some(symbols) = alphabet {
        for value in current.iter_mut().chain(previous).flatten() {
            let index = usize::try_from(*value).map_err(|_| "SEGMENTED_ALPHABET_INDEX")?;
            *value = *symbols.get(index).ok_or("SEGMENTED_ALPHABET_INDEX")?;
        }
    }
    Ok(())
}

// Private opt-in used solely for integration tests; no public API promises yet.
fn run_segmented(
    g: &GraphDefinitionV2,
    reduced: Option<&GraphDefinitionV2>,
    launch: &Launch,
    rank: u32,
    rank_plan: Plan,
    id: &[u8; 128],
    packet_job_token: Option<PacketJobToken>,
    seconds: u64,
    soft_deadline: Option<Instant>,
    output: &Path,
    ready: &crate::segmented_host_ready::HostAgreement,
    nearest: bool,
    terminal_depth: Option<u32>,
) -> Result<()> {
    let window = launch.path_window.as_ref();
    let alphabet = (!nearest
        && window.is_none()
        && rank_plan.resident_state.is_none()
        && rank_plan.state_bytes == 1)
        .then(|| segmented_byte_dictionary(g))
        .flatten();
    let traversal_graph = reduced.unwrap_or(g);
    let encoded_graph = alphabet.as_ref().map(|symbols| {
        let mut graph = traversal_graph.clone();
        for value in &mut graph.start {
            *value = symbols
                .binary_search(value)
                .expect("dictionary contains all root symbols") as i64;
        }
        graph
    });
    let entry: Result<_> = (|| {
        crate::segmented_host_ready::injected("entry")?;
        if launch.online_size_tuning
            || launch
                .size_profiles
                .iter()
                .any(|p| p.generator_backend != "cuda")
        {
            return Err("SEGMENTED_EXPERIMENT_PROFILE_NOT_SUPPORTED".into());
        }
        let backend = if nearest {
            "EXPERIMENTAL_SEGMENTED_NEAREST_V1"
        } else if window.is_some() {
            "EXPERIMENTAL_SEGMENTED_WINDOW_V1"
        } else if std::env::var("MGBFS_EXPERIMENTAL_BITMAP").as_deref() == Ok("1") {
            "EXPERIMENTAL_PERMUTATION_BITMAP"
        } else {
            "EXPERIMENTAL_SEGMENTED24"
        };
        let identity = crate::segmented_host_ready::runtime_identity()?;
        let mut descriptor = serde_json::json!({"schema":1,"runtime":identity,"graph_digest":digest(g)?,"devices":launch.devices,"world":launch.plan.world,"shards":launch.plan.shards,"elements":launch.plan.elements,"state_bytes":launch.plan.state_bytes,"batch":launch.plan.batch,"queue_capacity":launch.plan.queue_capacity,"history_algorithm":launch.plan.history_algorithm,"history_layers":launch.plan.history_layers,"owner_cuts":launch.owner_cuts,"backend":backend,"external_reserve_bytes":if std::env::var("MGBFS_SEGMENT_EXTERNAL_LINK").as_deref()==Ok("1"){Some(crate::generic_memory::admission_reserve_bytes()?)}else{None}});
        descriptor["traversal_generators"] = launch.plan.resident_state.as_ref().and_then(|spec|spec.route_labels.as_ref()).map_or(traversal_graph.generator_count(),Vec::len).into();
        // Old readers do not understand a discard bit in the layer vote.
        // Require the same boundary protocol before any rank posts traffic.
        descriptor["packet_capacity_boundary"] = 1.into();
        if let Some(source) = &launch.archive_checkpoint {
            use sha2::{Digest, Sha256};
            let bytes = serde_json::to_vec(source).map_err(|e| e.to_string())?;
            descriptor["archive_checkpoint"] = format!("{:x}", Sha256::digest(bytes)).into();
        }
        if let Some(ends) = &launch.weighted_dense_owner_ends {
            descriptor["weighted_dense_owner_ends"] = serde_json::json!(ends);
        }
        let pilot = (launch.profile_max_layers.is_some()
            && launch.plan.world > 1
            && !launch.save_all_states
            && launch.path_targets.is_none()
            && !nearest
            && window.is_none())
        .then_some(crate::session_cache::PilotRank {
            device: launch.devices[rank as usize],
            rank,
            world: launch.plan.world,
        });
        crate::session_cache::begin_rank(
            format!(
                "{}:{}",
                backend,
                serde_json::to_string(&rank_plan).map_err(|e| e.to_string())?
            ),
            pilot,
        );
        crate::generic_native::checked!(cudaSetDevice, unsafe {
            cudaSetDevice(launch.devices[rank as usize] as i32)
        })?;
        let pool_idle_before = crate::generic_pool::available()?;
        crate::generic_pool::trim_idle()?;
        let pool_idle_after = crate::generic_pool::available()?;
        let hash_bits = match std::env::var("MGBFS_SEGMENT_TEST_HASH_BITS") {
            Ok(v) if std::env::var("MGBFS_SEGMENT_TEST_BATCH").as_deref() == Ok("1") => {
                v.parse::<u32>().map_err(|_| "SEGMENTED_TEST_HASH_BITS")?
            }
            Ok(_) => return Err("SEGMENTED_TEST_HASH_BITS_REQUIRES_TEST_GATE".into()),
            Err(std::env::VarError::NotPresent) => 64,
            Err(_) => return Err("SEGMENTED_TEST_HASH_BITS".into()),
        };
        if hash_bits > 64 {
            return Err("SEGMENTED_TEST_HASH_BITS".into());
        }
        Ok((
            backend,
            pool_idle_before,
            pool_idle_after,
            hash_bits,
            descriptor,
        ))
    })();
    let descriptor = entry.as_ref().ok().map(|x| &x.4);
    ready.agree("entry", &entry, descriptor)?;
    let (backend, pool_idle_before, pool_idle_after, hash_bits, _) = entry?;
    let _signals = Signals::new();
    let setup = Instant::now();
    use crate::segmented_distributed_native::SegmentedDistributedBfs;
    let device = launch.devices[rank as usize];
    let inverse = if launch.path_bidirectional {
        let targets = launch
            .path_targets
            .as_deref()
            .ok_or("SEGMENTED_PATH_TARGETS")?;
        let inverse = g.reversed_for_paths(targets);
        ready.agree("reverse-action", &inverse, None)?;
        Some(inverse?)
    } else {
        None
    };
    let (mut bfs, mut reverse) = if window.is_some() {
        let roots = inverse.as_ref().zip(launch.path_targets.as_deref());
        SegmentedDistributedBfs::new_window(
            g,
            roots,
            device,
            rank,
            rank_plan.clone(),
            id,
            packet_job_token,
            0x19f856a2,
            hash_bits,
            launch.owner_cuts.as_deref(),
            ready,
        )?
    } else if let Some(inverse) = inverse.as_ref() {
        let targets = launch
            .path_targets
            .as_deref()
            .ok_or("SEGMENTED_NEAREST_TARGETS")?;
        let (forward, reverse) = SegmentedDistributedBfs::new_paired(
            g,
            inverse,
            targets,
            device,
            rank,
            rank_plan.clone(),
            id,
            packet_job_token,
            0x19f856a2,
            hash_bits,
            launch.owner_cuts.as_deref(),
            ready,
        )?;
        (forward, Some(reverse))
    } else {
        let traversal_plan = if reduced.is_some() {
            let lowered = rank_plan.with_generator_count(traversal_graph.generator_count() as u32);
            ready.agree("reduced-traversal-plan", &lowered, None)?;
            lowered?
        } else {
            rank_plan.clone()
        };
        let bfs = SegmentedDistributedBfs::new(
            encoded_graph.as_ref().unwrap_or(traversal_graph),
            device,
            rank,
            traversal_plan,
            id,
            packet_job_token,
            0x19f856a2,
            hash_bits,
            launch.owner_cuts.as_deref(),
            ready,
            nearest,
            launch.save_all_states.then_some(output),
            launch.segmented_owner_weights.as_deref(),
            launch.weighted_dense_owner_ends.as_deref(),
        )?;
        (bfs, None)
    };
    let setup_seconds = setup.elapsed().as_secs_f64();
    eprintln!(
        "MGBFS_GRAPH_READY rank={rank} device={} backend={backend}",
        launch.devices[rank as usize]
    );
    crate::job_phase::set("bfs")?;
    if nearest || window.is_some() {
        let targets = launch
            .path_targets
            .as_deref()
            .ok_or("SEGMENTED_PATH_TARGETS")?;
        let receipt = if let Some(window) = window {
            if let Some(reverse) = reverse.as_mut() {
                SegmentedDistributedBfs::solve_window_bidirectional(
                    &mut bfs,
                    reverse,
                    targets,
                    window.min_length,
                    window.max_length,
                    window.disk_budget,
                    seconds,
                    output,
                )
            } else {
                bfs.solve_window_forward(
                    targets,
                    window.max_length,
                    window.disk_budget,
                    seconds,
                    output,
                )
            }
        } else if let Some(reverse) = reverse.as_mut() {
            SegmentedDistributedBfs::solve_nearest_bidirectional(
                &mut bfs,
                reverse,
                launch.path_max_depth,
                seconds,
            )
        } else {
            bfs.solve_nearest(targets, launch.path_max_depth, seconds)
        };
        if receipt.is_err() {
            bfs.signal_packet_failure();
            if let Some(reverse) = reverse.as_mut() {
                reverse.signal_packet_failure();
            }
        }
        publish_segmented_path(&mut bfs, reverse.as_ref(), receipt?, output, ready, rank)?;
        return Ok(());
    }
    let mut archive = if launch.save_all_states {
        let opened = crate::state_archive::configured_disk_budget().and_then(|disk_budget| {
            crate::state_archive::StateArchive::create(
                output,
                &launch.graph_digest,
                rank,
                rank_plan.world,
                rank_plan.source_elements(),
                disk_budget,
            )
        });
        ready.agree("archive-open", &opened, None)?;
        Some(opened?)
    } else {
        None
    };
    let mut archive_retirement = Ok(());
    let start = Instant::now();
    let mut restored = 0usize;
    let mut checkpoint = None;
    if let Some(source) = &launch.archive_checkpoint {
        // All ranks agree before staging any part of the retained generation.
        let root = match &source.root {
            ArchiveRoots::Local(root) => Some(root),
            ArchiveRoots::External(roots) if roots.len() == rank_plan.world as usize => {
                roots.get(rank as usize)
            }
            _ => None,
        };
        let eligible = root.is_some_and(|path| path.is_absolute())
            && archive.is_some()
            && launch.profile_max_layers.is_none()
            && alphabet.is_none()
            && hash_bits == 64
            && source.graph_digest == launch.graph_digest
            && source.manifests.len() == rank_plan.world as usize
            && source.layer_sizes.len() > 1
            && bfs.checkpoint_cuts_match(launch.owner_cuts.as_deref(), &source.owner_cuts)
            && bfs.supports_hash_restore();
        if bfs.collective_stop(u32::from(!eligible))? == 0 {
            let opened = (|| -> Result<_> {
                let mut reader = crate::state_archive::checkpoint::Reader::open(
                    &root
                        .ok_or("STATE_ARCHIVE_CHECKPOINT_ROOT")?
                        .join(format!("rank-{rank}")),
                    &source.manifests[rank as usize],
                    &launch.graph_digest,
                    rank,
                    rank_plan.world,
                    rank_plan.source_elements(),
                    &source.layer_sizes,
                )?;
                if reader.rows() != bfs.archive_local_count() {
                    return Err("STATE_ARCHIVE_CHECKPOINT_SEED_OWNER".into());
                }
                reader.read_layer(|rows| {
                    if rows.len() != 1 || rows[0] != g.start {
                        return Err("STATE_ARCHIVE_CHECKPOINT_SEED".into());
                    }
                    Ok(())
                })?;
                Ok(reader)
            })();
            ready.agree("checkpoint-open", &opened, None)?;
            checkpoint = Some((opened?, &source.layer_sizes));
        }
    }
    let mut sizes = vec![1u64];
    let mut times = vec![];
    let mut committed = vec![0.0];
    // Index d counts routing work through commit d; an exhausted final
    // expansion contributes only to the separate whole-traversal counter.
    const ROUTE_COUNT_CHECKPOINTS: usize = 65;
    let mut route_counts = if launch.profile_max_layers.is_some() {
        bfs.exact_batch_route_count().map(|count| vec![count])
    } else {
        None
    };
    let mut archive_committed = Vec::new();
    let mut archive_decode = [0u64; 3];
    let mut archive_vote_seconds = 0.0;
    let mut visited_count = 1u64;
    let mut largest_layer = 1u64;
    let dense_rank_domain = bfs.dense_rank_domain();
    let mut exhausted_rank_domain = false;
    let packet = bfs.uses_packet_transport();
    let mut next_stop = 0;
    let mut terminal_bytes = None;
    let stop_reason = |layers: usize| {
        if CANCELLED.load(Ordering::Relaxed) || crate::job_phase::cancelled() {
            1
        } else if soft_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            // The prospective layer cap is ignored during in-flight work.
            // Let a soft deadline interrupt even the final allowed expansion.
            2
        } else if launch
            .profile_max_layers
            .is_some_and(|limit| layers > limit as usize)
        {
            3
        } else if seconds != 0 && start.elapsed() >= Duration::from_secs(seconds) {
            2
        } else {
            0
        }
    };
    let boundary_stop_reason = |code| match code {
        1 => "CANCELLED".to_owned(),
        3 => "PROFILE_LAYER_LIMIT".to_owned(),
        _ => "DEADLINE".to_owned(),
    };
    let (status, reason) = loop {
        crate::native_fault::layer(sizes.len() as u64, sizes.len() as u64 - 1);
        // The root needs an initial vote. Each subsequent packet layer carries
        // its stop vote alongside the committed rank counts.
        let stop = if let Some(writer) = archive.as_mut() {
            // Export only the committed frontier before an advance can reuse its bank.
            // Export is opt-in and uses one additional vote at the layer boundary.
            let depth = sizes.len() as u64 - 1;
            let decode_before = bfs.archive_decode_stats();
            let staged = writer.stage(
                depth,
                bfs.archive_local_count(),
                alphabet.as_deref(),
                |emit| bfs.visit_archive_states(emit),
            );
            let decode_after = bfs.archive_decode_stats();
            for i in 0..archive_decode.len() {
                archive_decode[i] = archive_decode[i]
                    .saturating_add(decode_after[i].saturating_sub(decode_before[i]));
            }
            if let Err(error) = &staged {
                eprintln!("STATE_ARCHIVE_LAYER rank={rank} depth={depth} {error}");
            }
            let local = match &staged {
                Err(error) if error.starts_with(crate::state_archive::DISK_BUDGET) => 4,
                Err(_) => 5,
                Ok(_) => stop_reason(sizes.len()).max(next_stop),
            };
            let vote_started = Instant::now();
            let stop = bfs.collective_stop(local)?;
            archive_vote_seconds += vote_started.elapsed().as_secs_f64();
            if stop >= 4 {
                archive_retirement = writer.discard();
                let reason = if stop == 4 {
                    crate::state_archive::DISK_BUDGET
                } else {
                    "STATE_ARCHIVE_LAYER"
                };
                break ("INCOMPLETE", reason.to_owned());
            }
            writer.accept(staged?);
            archive_committed.push(start.elapsed().as_secs_f64());
            stop
        } else if packet && sizes.len() > 1 {
            next_stop
        } else {
            bfs.collective_stop(stop_reason(sizes.len()))?
        };
        if stop != 0 {
            break ("INCOMPLETE", boundary_stop_reason(stop));
        }
        if let Some(depth) = terminal_depth.filter(|&depth| depth as usize == sizes.len() - 1) {
            let current_count = *sizes.last().unwrap();
            let previous_count = sizes.iter().rev().nth(1).copied().unwrap_or(0);
            if terminal_evidence::fits(rank_plan.source_elements(), current_count, previous_count) {
                bfs.release_dense_pull_workspace();
                // Both source banks are still committed here. The empty final expansion
                // can overwrite the penultimate bank of the two-bank bitmap backend.
                let captured = (|| {
                    let (mut current, mut previous_small) = bfs.terminal_layer_samples()?;
                    decode_resident_alphabet(
                        &mut current,
                        &mut previous_small,
                        alphabet.as_deref(),
                    )?;
                    TerminalEvidence {
                        schema: 1,
                        graph_digest: &launch.graph_digest,
                        depth,
                        current,
                        previous_small,
                    }
                    .encode()
                })();
                ready.agree("terminal-capture", &captured, None)?;
                terminal_bytes = Some(captured?);
            }
        }
        // Every committed Dense state claims a unique rank in the retained
        // visited bitmap. Keep both banks intact for final receipt sampling.
        if dense_rank_domain == Some(visited_count) {
            exhausted_rank_domain = true;
            break ("COMPLETE", "FRONTIER_EXHAUSTED".to_owned());
        }
        // Every rank has the same committed global counts and launch descriptor.
        // Stop only the probe. The unlaunched HASH has not failed admission.
        if let Some(ceiling) = launch.profile_hash_row_ceiling {
            largest_layer = largest_layer.max(*sizes.last().unwrap());
            if dense_rank_domain.is_some()
                && crate::segmented_history::exceeds_hash_rows(
                    visited_count,
                    largest_layer,
                    ceiling,
                )
            {
                break ("INCOMPLETE", "PROFILE_HASH_FOOTPRINT".to_owned());
            }
        }
        if let Some(p) = launch
            .size_profiles
            .iter()
            .rev()
            .find(|p| p.frontier_max_rank_bucket == Some(bfs.frontier_bucket()))
            .or_else(|| {
                launch.size_profiles.iter().rev().find(|p| {
                    p.frontier_max_rank_bucket.is_none()
                        && p.minimum_frontier <= bfs.global_frontier()
                })
            })
        {
            bfs.set_size_profile(p.batch, false)?;
        }
        let layer = Instant::now();
        if !launch.save_all_states {
            let stop =
                bfs.maybe_swap_dense_owners(visited_count, launch.profile_max_layers, || {
                    stop_reason(sizes.len())
                })?;
            if stop != 0 {
                break ("INCOMPLETE", boundary_stop_reason(stop));
            }
        }
        let advance = if let Some((reader, prefix)) =
            checkpoint.as_mut().filter(|(_, p)| sizes.len() < p.len())
        {
            let count = reader.rows();
            let imported = bfs.restore_hash_layer(
                &mut |emit| {
                    reader.read_layer(|rows| {
                        for row in rows {
                            emit(row)?;
                        }
                        Ok(())
                    })
                },
                count,
                prefix[sizes.len()],
            );
            if imported.is_err() {
                bfs.signal_packet_failure();
            }
            if matches!(&imported, Ok(DistributedAdvance::Layer { .. })) {
                restored = sizes.len();
            }
            imported?
        } else {
            bfs.advance_with_stop(|| stop_reason(sizes.len() + 1), &mut next_stop)?
        };
        match advance {
            DistributedAdvance::Layer { global, .. } => {
                let commit = Instant::now();
                visited_count = visited_count
                    .checked_add(global)
                    .ok_or("SEGMENTED_VISITED_COUNT_OVERFLOW")?;
                if dense_rank_domain.is_some_and(|domain| visited_count > domain) {
                    return Err("DENSE_VISITED_COUNT_EXCEEDS_DOMAIN".into());
                }
                sizes.push(global);
                committed.push(commit.duration_since(start).as_secs_f64());
                if let Some(counts) = &mut route_counts {
                    if counts.len() < ROUTE_COUNT_CHECKPOINTS {
                        counts.extend(bfs.exact_batch_route_count());
                    }
                }
                crate::native_fault::completed(sizes.len() as u64 - 1);
                times.push(layer.elapsed().as_secs_f64());
            }
            DistributedAdvance::Complete => break ("COMPLETE", "FRONTIER_EXHAUSTED".to_owned()),
            DistributedAdvance::Resource { fatal } => {
                break (
                    "INCOMPLETE",
                    match next_stop {
                        1 => "CANCELLED".to_owned(),
                        2 => "DEADLINE".to_owned(),
                        _ => format!("RESOURCE_{fatal}"),
                    },
                )
            }
        }
    };
    bfs.release_dense_pull_workspace();
    let bfs_seconds = start.elapsed().as_secs_f64();
    let terminal_status = terminal_depth.map(|depth| {
        if status != "COMPLETE" {
            "TRAVERSAL_INCOMPLETE"
        } else if depth as usize != sizes.len() - 1 {
            "DEPTH_MISMATCH"
        } else if terminal_bytes.is_some() {
            "CAPTURED"
        } else {
            "SIZE_LIMIT"
        }
    });
    let terminal_bytes = terminal_bytes.filter(|_| terminal_status == Some("CAPTURED"));
    // No rank publishes a receipt or parks a communicator until every rank has
    // sampled, written private attempt files, and drained its own streams.
    let prepared: Result<_> = (|| {
        crate::job_phase::set("retiring")?;
        crate::segmented_host_ready::injected("finish-prepare")?;
        archive_retirement?;
        if let Some(writer) = &archive {
            writer.release_finalization_reserve()?;
        }
        if crate::segmented_host_ready::injected("finish-write").is_err() {
            std::fs::write(output.join(".missing-test-parent").join("states"), b"x")
                .map_err(|e| format!("SEGMENTED_TEST_FINISH_WRITE rank={rank} {e}"))?;
        }
        let mut current = bfs.sample_global(1000)?;
        let mut previous = bfs.previous_small_sample(*sizes.iter().rev().nth(1).unwrap_or(&0))?;
        decode_resident_alphabet(&mut current, &mut previous, alphabet.as_deref())?;
        let states = serde_json::json!({"schema":2,"state_encoding":"signed_int64_vectors","current":current,"previous_small":previous,"current_sample_global_limit":1000});
        let state_bytes = serde_json::to_vec(&states).map_err(|e| e.to_string())?;
        use sha2::{Digest, Sha256};
        let sha = Sha256::digest(&state_bytes)
            .iter()
            .map(|v| format!("{v:02x}"))
            .collect::<String>();
        std::fs::write(output.join("states.json.tmp"), state_bytes)
            .map_err(|e| format!("SEGMENTED_FINISH_STATES rank={rank} {e}"))?;
        let mut memory = bfs.memory_geometry();
        if restored > 0 {
            memory["archive_restored_through_depth"] = restored.into();
        }
        if dense_rank_domain.is_some() {
            memory["dense_rank_domain_exhausted"] = exhausted_rank_domain.into();
        }
        if let Some(counts) = &route_counts {
            memory["exact_batch_committed_candidates"] = serde_json::json!(counts);
        }
        memory["traversal_input_generators"] = g.generator_count().into();
        memory["traversal_active_generators"] = launch.plan.resident_state.as_ref().and_then(|spec|spec.route_labels.as_ref()).map_or(traversal_graph.generator_count(),Vec::len).into();
        memory["pool_idle_before_trim_bytes"] = pool_idle_before.into();
        memory["pool_idle_after_trim_bytes"] = pool_idle_after.into();
        if let Some(bytes) = archive.as_ref().and_then(|writer| writer.disk_budget()) {
            memory["state_archive_disk_budget_bytes"] = bytes.into();
        }
        if let Some(symbols) = &alphabet {
            memory["resident_codec"] = "alphabet8-v1".into();
            memory["resident_alphabet_size"] = symbols.len().into();
        }
        let mut report = serde_json::json!({"schema":2,"rank":rank,"world":launch.plan.world,"device":launch.devices[rank as usize],"status":status,"reason":reason,"graph_digest":launch.graph_digest,"states_sha256":sha,"layer_sizes":sizes,"layer_seconds":times,"layer_committed_seconds":committed,"bfs_seconds":bfs_seconds,"source_retries":bfs.source_retries(),"peak_owner_lanes":bfs.peak_owner_lanes(),"segment_strategy":bfs.strategy_name(),"size_profile_count":launch.size_profiles.len(),"online_size_profile_events":bfs.size_profile_events(),"setup_seconds":setup_seconds,"plan":rank_plan,"backend":backend,"profile_status":"NOT_THROUGHPUT_TUNED"});
        report["segment_memory"]=memory;
        if let Some(execution) = report["segment_memory"]
            .get("affine_packed_execution")
            .cloned()
        {
            report["affine_packed_execution"] = execution;
        }
        if let Some(writer) = &archive {
            let mut timing = writer.timing();
            timing["collective_vote_seconds"] = archive_vote_seconds.into();
            timing["packed_decode_readback_seconds"] = (archive_decode[0] as f64 * 1e-9).into();
            timing["packed_decode_chunks"] = archive_decode[1].into();
            timing["packed_payload_d2h_calls"] = archive_decode[1].into();
            timing["packed_payload_d2h_bytes"] = archive_decode[2].into();
            timing["packed_decode_scope"] =
                "completed kernel/sync/status/slab-allocation/payload D2H chunks from attempted archive stages, possibly discarded; excludes CPU row transpose and final samples".into();
            report["archive_export_timing"] = timing;
            report["state_archive"] = writer.finish(status)?;
            report["archive_layer_committed_seconds"] = serde_json::json!(archive_committed);
            if reason == crate::state_archive::DISK_BUDGET {
                report["state_archive_failed_depth"] = (sizes.len() as u64 - 1).into();
            }
        }
        if let Some(status) = terminal_status {
            report["terminal_evidence_status"] = serde_json::json!(status);
        }
        if let Some(bytes) = &terminal_bytes {
            std::fs::write(output.join(terminal_evidence::TEMP_FILE), bytes)
                .map_err(|error| format!("PROFILE_TERMINAL_EVIDENCE_WRITE rank={rank} {error}"))?;
            let digest = Sha256::digest(bytes)
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<String>();
            report["terminal_states_sha256"] = serde_json::json!(digest);
        }
        let mut report_file=std::fs::File::create(output.join("report.json.tmp"))
            .map_err(|e|format!("SEGMENTED_FINISH_REPORT rank={rank} {e}"))?;
        serde_json::to_writer_pretty(&mut report_file,&report)
            .map_err(|e|format!("SEGMENTED_FINISH_REPORT rank={rank} {e}"))?;
        drop(report_file);
        bfs.quiesce()?;
        Ok(())
    })();
    let result_identity = serde_json::json!({"status":status,"reason":reason,"layer_sizes":sizes,"graph_digest":launch.graph_digest});
    ready.agree("finish-prepared", &prepared, Some(&result_identity))?;
    prepared?;
    let published: Result<_> = (|| {
        if crate::segmented_host_ready::injected("finish-publish").is_err() {
            std::fs::remove_file(output.join("states.json.tmp")).map_err(|e| e.to_string())?;
        }
        std::fs::rename(output.join("states.json.tmp"), output.join("states.json"))
            .map_err(|e| format!("SEGMENTED_PUBLISH_STATES rank={rank} {e}"))?;
        if terminal_bytes.is_some() {
            std::fs::rename(
                output.join(terminal_evidence::TEMP_FILE),
                output.join(terminal_evidence::FILE),
            )
            .map_err(|error| format!("PROFILE_TERMINAL_EVIDENCE_PUBLISH rank={rank} {error}"))?;
        }
        std::fs::rename(output.join("report.json.tmp"), output.join("report.json"))
            .map_err(|e| format!("SEGMENTED_PUBLISH_REPORT rank={rank} {e}"))?;
        Ok(())
    })();
    let vote = ready.agree("finish-published", &published, Some(&result_identity));
    if vote.is_err() || published.is_err() {
        let _ = std::fs::remove_file(output.join("report.json"));
        let _ = std::fs::remove_file(output.join("states.json"));
        if terminal_bytes.is_some() {
            let _ = std::fs::remove_file(output.join(terminal_evidence::FILE));
        }
    }
    vote?;
    published?;
    bfs.permit_quiesced_reuse();
    Ok(())
}

fn publish_segmented_path(
    bfs: &mut crate::segmented_distributed_native::SegmentedDistributedBfs,
    reverse: Option<&crate::segmented_distributed_native::SegmentedDistributedBfs>,
    receipt: serde_json::Value,
    output: &Path,
    ready: &crate::segmented_host_ready::HostAgreement,
    rank: u32,
) -> Result<()> {
    let temporary = output.join("path.json.tmp");
    let final_path = output.join("path.json");
    let prepared = (|| {
        crate::job_phase::set("retiring")?;
        crate::segmented_host_ready::injected("finish-prepare")?;
        crate::segmented_host_ready::injected("finish-write")?;
        bfs.quiesce()?;
        if let Some(reverse) = reverse {
            reverse.quiesce()?;
        }
        let bytes = serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?;
        std::fs::write(&temporary, bytes)
            .map_err(|e| format!("SEGMENTED_FINISH_PATH rank={rank} {e}"))?;
        Ok(serde_json::json!({
            "status": receipt["status"],
            "stop_reason": receipt["stop_reason"],
            "d_min": receipt["d_min"],
            "target_index": receipt["target_index"],
            "generator_ids": receipt["generator_ids"],
            "search_confirmed_through_depth": receipt["search_confirmed_through_depth"],
            "native_search_depths": receipt["native_search_depths"],
            "graph_completed_through_depth": receipt["graph_completed_through_depth"],
            "last_cut_length": receipt["last_cut_length"],
        }))
    })();
    if let Err(error) = ready.agree("finish-prepared", &prepared, prepared.as_ref().ok()) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    let identity = prepared?;
    let published = (|| {
        crate::segmented_host_ready::injected("finish-publish")?;
        std::fs::rename(&temporary, &final_path)
            .map_err(|e| format!("SEGMENTED_PUBLISH_PATH rank={rank} {e}"))
    })();
    let agreement = ready.agree("finish-published", &published, Some(&identity));
    if agreement.is_err() || published.is_err() {
        let _ = std::fs::remove_file(&temporary);
        if published.is_ok() {
            let _ = std::fs::remove_file(&final_path);
        }
    }
    agreement?;
    published?;
    bfs.permit_quiesced_reuse();
    Ok(())
}
