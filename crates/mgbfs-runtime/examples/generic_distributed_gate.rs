#[cfg(not(feature = "cuda"))]
fn main() {
    panic!("CUDA required");
}
#[cfg(feature = "cuda")]
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
#[cfg(feature = "cuda")]
fn run() -> mgbfs_core::Result<()> {
    use mgbfs_core::graph_definition::GraphDefinitionV2;
    use mgbfs_cuda::ffi::mgbfs_nccl_unique_id;
    use mgbfs_runtime::{
        generic_distributed_memory::GenericDistributedMemoryPlan,
        generic_distributed_native::{DistributedAdvance, GenericDistributedBfs},
    };
    use std::{
        path::Path,
        time::{Duration, Instant},
    };
    let a = std::env::args().collect::<Vec<_>>();
    let rank: u32 = a[1].parse().unwrap();
    let root = Path::new(&a[2]);
    let bits: u32 = a[4].parse().unwrap();
    let shards: u32 = a[5].parse().unwrap();
    let capacity: u32 = a[6].parse().unwrap();
    let graph: GraphDefinitionV2 =
        serde_json::from_reader(std::fs::File::open(&a[3]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let mut id = [0u8; 128];
    let bootstrap = root.join("id");
    if rank == 0 {
        let code = unsafe { mgbfs_nccl_unique_id(id.as_mut_ptr().cast()) };
        if code != 0 {
            return Err(format!("UID_{code}"));
        }
        std::fs::write(root.join("id.tmp"), id).map_err(|e| e.to_string())?;
        std::fs::rename(root.join("id.tmp"), &bootstrap).map_err(|e| e.to_string())?;
    } else {
        let started = Instant::now();
        while !bootstrap.exists() {
            if started.elapsed() > Duration::from_secs(20) {
                return Err("BOOTSTRAP_TIMEOUT".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        id.copy_from_slice(&std::fs::read(bootstrap).map_err(|e| e.to_string())?);
    }
    let state_bytes = a.get(7).map(|v| v.parse::<u32>().unwrap()).unwrap_or(8);
    let plan = GenericDistributedMemoryPlan::with_storage_history(
        graph.start.len() as u32,
        2,
        shards,
        capacity,
        a.get(8)
            .map(|v| v.parse::<u32>().unwrap())
            .unwrap_or(capacity.min(2)),
        graph.generator_count() as u32,
        4096,
        state_bytes,
        a.get(10).map(|v| v.parse::<u32>().unwrap()).unwrap_or(1),
    )?;
    let plan = if std::env::var("MGBFS_GENERIC_HISTORY").as_deref() == Ok("sorted") {
        // This fixed-geometry test requests one stream per shard unless
        // the caller supplies a particular shared-lane arrangement.
        let lanes = std::env::var("MGBFS_GENERIC_OWNER_LANES")
            .ok()
            .map(|raw| raw.parse::<u32>().map_err(|_| "SORTED_OWNER_LANES"))
            .transpose()?
            .unwrap_or(shards);
        plan.with_sorted_for_graph(&graph, rank as i32, lanes)?
    } else {
        plan
    };
    let cuts = a
        .get(9)
        .map(|v| serde_json::from_str::<Vec<u64>>(v).unwrap());
    let admitted_plan = plan.clone();
    let mut bfs = GenericDistributedBfs::new_with_cuts(
        &graph,
        rank,
        rank,
        plan,
        &id,
        123,
        bits,
        cuts.as_deref(),
    )?;
    let mut layers = vec![];
    let mut global_sizes = vec![1u64];
    let mut fatal = 0;
    for _ in 0..2048 {
        layers.push(bfs.sample(1000)?);
        match bfs.advance()? {
            DistributedAdvance::Layer { global, .. } => global_sizes.push(global),
            DistributedAdvance::Complete => break,
            DistributedAdvance::Resource { fatal: f } => {
                fatal = f;
                break;
            }
        }
    }
    let previous = if fatal != 0 {
        bfs.previous_small_sample(*global_sizes.iter().rev().nth(1).unwrap_or(&0))?
    } else {
        vec![]
    };
    let report = serde_json::json!({"memory_plan":admitted_plan,"history_algorithm":bfs.history_algorithm(),"owner_lanes":bfs.owner_lanes(),"rank":rank,"layers":layers,"fatal":fatal,"global_sizes":global_sizes,"previous_small":previous,"shards":shards,"hash_bits":bits,"state_bytes":state_bytes,"source_retries":bfs.source_retries()});
    std::fs::write(
        root.join(format!("rank-{rank}.json")),
        serde_json::to_vec(&report).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
