mod rooted_coordinate_box;
pub(crate) const STATE_ARCHIVE_CHUNK_BYTES: usize = 128 * 1024;
pub const MAX_ARENA_CAPACITY: u32 = 0x7fff_fffe;
use mgbfs_core::Result;

/// Distributed nearest expands immutable contiguous visited rows directly.
pub(crate) fn nearest_direct_rows() -> bool {
    std::env::var("MGBFS_GENERIC_PATH_APPEND_ONLY").as_deref() == Ok("1")
        && std::env::var("MGBFS_GENERIC_PATH_WINDOW").as_deref() != Ok("1")
}
/// Additional unplanned allocation allowance, in bytes, never a VRAM percentage.
/// CUDA context allocations are already excluded by cudaMemGetInfo. A parked
/// healthy communicator has completed collective traffic; its NCCL allocations
/// are already excluded too. Cold distributed admission retains 2 GiB until
/// that condition is proved. Explicit buffers and sorted driver graph storage
/// remain in device_bytes and are not charged here again.
pub fn reserve_for_communicator(warmed: bool) -> u64 {
    if warmed {
        256u64 << 20
    } else {
        2u64 << 30
    }
}
pub(crate) fn admission_reserve_for_communicator(warmed: bool) -> Result<u64> {
    let reserve = std::env::var("MGBFS_GENERIC_VRAM_RESERVE_BYTES").ok();
    let warm_floor = std::env::var("MGBFS_GENERIC_VRAM_WARM_FLOOR_BYTES").ok();
    configured_reserve(warmed, reserve.as_deref(), warm_floor.as_deref())
}

fn configured_reserve(
    warmed: bool,
    reserve: Option<&str>,
    warm_floor: Option<&str>,
) -> Result<u64> {
    if let (true, Some(floor)) = (warmed, warm_floor) {
        // The live inventory has already excluded this communicator's NCCL allocations.
        let floor = floor
            .parse::<u64>()
            .map_err(|_| "GENERIC_VRAM_WARM_FLOOR_BYTES")?;
        return Ok(reserve_for_communicator(true).max(floor));
    }
    if let Some(value) = reserve {
        return value
            .parse::<u64>()
            .map_err(|_| "GENERIC_VRAM_RESERVE_BYTES".into());
    }
    Ok(reserve_for_communicator(warmed))
}
pub fn admission_reserve_bytes() -> Result<u64> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let warmed = crate::session_cache::warmed_communicator();
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let warmed = false;
    admission_reserve_for_communicator(warmed)
}
#[cfg(test)]
mod reserve_tests {
    #[test]
    fn reserve_is_absolute_and_warm_nccl_is_not_charged_twice() {
        assert_eq!(super::reserve_for_communicator(false), 2u64 << 30);
        assert_eq!(super::reserve_for_communicator(true), 256u64 << 20);
        for free in [12u64 << 30, 80u64 << 30, 288u64 << 30] {
            assert_eq!(
                free - (free - super::reserve_for_communicator(false)),
                2u64 << 30
            );
        }
    }

    #[test]
    fn calibrated_reserve_preserves_cold_allowance_and_warm_operator_floor() {
        use super::configured_reserve;
        let cold = (3u64 << 30).to_string();
        let operator = (512u64 << 20).to_string();
        assert_eq!(
            configured_reserve(false, Some(&cold), Some("0")).unwrap(),
            3 << 30
        );
        assert_eq!(
            configured_reserve(true, Some(&cold), Some("0")).unwrap(),
            256 << 20
        );
        assert_eq!(
            configured_reserve(true, Some(&cold), Some(&operator)).unwrap(),
            512 << 20
        );
        assert_eq!(
            configured_reserve(true, Some(&cold), None).unwrap(),
            3 << 30
        );
    }
}

/// Exact retained-history arena for general directed CayleyPy graphs.
/// Separate from the compact inverse-closed specialized SHARD_AB layout.
#[derive(Clone, Debug)]
pub struct GenericMemoryPlan {
    pub state_bytes: u32,
    pub elements: u32,
    pub capacity: u32,
    pub table_slots: u64,
    pub batch: u32,
    pub device_bytes: u64,
}
impl GenericMemoryPlan {
    pub fn new(elements: u32, capacity: u32) -> Result<Self> {
        Self::with_storage(elements, capacity, 8)
    }
    pub fn with_storage(elements: u32, capacity: u32, state_bytes: u32) -> Result<Self> {
        if ![1, 8].contains(&state_bytes)
            || elements == 0
            || capacity == 0
            || capacity > MAX_ARENA_CAPACITY
        {
            return Err("GENERIC_ARENA_SHAPE".into());
        }
        let slots = u64::from(capacity)
            .checked_mul(2)
            .and_then(u64::checked_next_power_of_two)
            .ok_or("GENERIC_TABLE_SHAPE")?;
        let bytes = u64::from(elements)
            .checked_mul(u64::from(capacity))
            .and_then(|v| v.checked_mul(u64::from(state_bytes) * 2))
            .and_then(|v| v.checked_add(u64::from(capacity) * 8))
            .and_then(|v| v.checked_add(u64::from(slots) * 8 + 24))
            .ok_or("GENERIC_ARENA_OVERFLOW")?;
        Ok(Self {
            state_bytes,
            elements,
            capacity,
            table_slots: slots,
            batch: capacity.min(1 << 20),
            device_bytes: bytes,
        })
    }
    pub fn automatic(elements: u32, free_bytes: u64, upper_bound: Option<u64>) -> Result<Self> {
        Self::automatic_storage(elements, free_bytes, upper_bound, 8)
    }
    pub fn automatic_storage(
        elements: u32,
        free_bytes: u64,
        upper_bound: Option<u64>,
        state_bytes: u32,
    ) -> Result<Self> {
        let reserve = admission_reserve_bytes()?;
        let available = free_bytes
            .checked_sub(reserve)
            .ok_or("GENERIC_VRAM_HEADROOM")?;
        let mut low = 1u32;
        let mut high = upper_bound
            .unwrap_or(u64::from(MAX_ARENA_CAPACITY))
            .min(u64::from(MAX_ARENA_CAPACITY)) as u32;
        if high == 0 || Self::with_storage(elements, 1, state_bytes)?.device_bytes > available {
            return Err("GENERIC_VRAM_CAPACITY".into());
        }
        while low < high {
            let mid = low + (high - low + 1) / 2;
            if Self::with_storage(elements, mid, state_bytes)?.device_bytes <= available {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Self::with_storage(elements, low, state_bytes)
    }
}

/// Exact orbit size for a cyclic permutation action, using only definition
/// metadata. Independent permutation cycles contribute their label periods;
/// their least common multiple is the start-vector period. No BFS states are
/// generated by this startup calculation.
fn cyclic_permutation_orbit_bound(generators: &[Vec<u32>], start: &[i64]) -> Option<u64> {
    let n = start.len();
    let limit = u64::MAX;
    if n == 0 || generators.is_empty() || generators.iter().any(|g| g.len() != n) {
        return None;
    }
    let base = match generators
        .iter()
        .find(|g| g.iter().enumerate().any(|(i, &v)| v as usize != i))
    {
        Some(g) => g,
        None => return Some(1),
    };
    let mut inverse = vec![u32::MAX; n];
    for (i, &v) in base.iter().enumerate() {
        let v = v as usize;
        if v >= n || inverse[v] != u32::MAX {
            return None;
        }
        inverse[v] = i as u32;
    }
    if generators
        .iter()
        .any(|g| g != base && g != &inverse && g.iter().enumerate().any(|(i, &v)| v as usize != i))
    {
        return None;
    }
    let mut visited = vec![false; n];
    let mut bound = 1u64;
    for root in 0..n {
        if visited[root] {
            continue;
        }
        let mut values = Vec::new();
        let mut at = root;
        while !visited[at] {
            visited[at] = true;
            values.push(start[at]);
            at = base[at] as usize;
        }
        let mut prefix = vec![0usize; values.len()];
        for i in 1..values.len() {
            let mut j = prefix[i - 1];
            while j > 0 && values[i] != values[j] {
                j = prefix[j - 1]
            }
            if values[i] == values[j] {
                j += 1
            }
            prefix[i] = j;
        }
        let candidate = values.len() - prefix[values.len() - 1];
        let period = if values.len() % candidate == 0 {
            candidate
        } else {
            values.len()
        } as u64;
        let (mut a, mut b) = (bound, period);
        while b != 0 {
            let rem = a % b;
            a = b;
            b = rem;
        }
        bound = (bound / a).saturating_mul(period).min(limit);
        if bound == limit {
            return Some(limit);
        }
    }
    Some(bound)
}

/// The generators can flip several pairs together. The reachable orientations
/// are exactly the span of their flip masks over GF(2).
fn paired_permutation_orbit_size(generators: &[Vec<u32>], start: &[i64]) -> Option<u64> {
    let mut partners = vec![None; start.len()];
    let mut coordinates = vec![None; start.len()];
    let mut next_coordinate = 0;
    let mut basis = [0u64; 64];
    let mut rank = 0;
    for generator in generators {
        if generator.len() != start.len() {
            return None;
        }
        let mut mask = 0u64;
        for (index, &mapped) in generator.iter().enumerate() {
            let partner = mapped as usize;
            if partner == index {
                continue;
            }
            if generator.get(partner).copied() != Some(index as u32)
                || partners[index].is_some_and(|known| known != partner)
            {
                return None;
            }
            partners[index] = Some(partner);
            if index > partner || start[index] == start[partner] {
                continue;
            }
            let coordinate = coordinates[index].get_or_insert_with(|| {
                let coordinate = next_coordinate;
                next_coordinate += 1;
                coordinate
            });
            mask |= 1u64.checked_shl(*coordinate)?;
        }
        while mask != 0 {
            let pivot = (63 - mask.leading_zeros()) as usize;
            if basis[pivot] == 0 {
                basis[pivot] = mask;
                rank += 1;
                break;
            }
            mask ^= basis[pivot];
        }
    }
    Some(1u64.checked_shl(rank).unwrap_or(u64::MAX))
}

/// Mathematical state-space bound, saturated only at u64::MAX.
/// Used for admission, not as evidence that the graph has been enumerated.
/// Coordinator-supplied planning bound, tied to the exact rooted graph.
/// This is only a memory ceiling, never an exhaustion or correctness receipt.
fn matched_orbit_bound(
    graph: &mgbfs_core::graph_definition::GraphDefinitionV2,
    binding: &str,
) -> Option<u64> {
    let (digest, count) = binding.split_once(':')?;
    let count = count.parse::<u64>().ok().filter(|&n| n > 0)?;
    let actual: String = graph.semantic_digest().ok()?.iter().map(|v| format!("{v:02x}")).collect();
    (actual == digest).then_some(count)
}

fn bound_with_box(graph:&mgbfs_core::graph_definition::GraphDefinitionV2)
    ->(Option<u64>,Option<rooted_coordinate_box::Bound>){
    let intrinsic=intrinsic_state_space_bound(graph);
    let coordinator=std::env::var("MGBFS_CERTIFIED_ORBIT_BOUND").ok()
        .and_then(|binding|matched_orbit_bound(graph,&binding));
    let prior=match (intrinsic,coordinator){(Some(a),Some(b))=>Some(a.min(b)),(a,b)=>a.or(b)};
    let boxed=rooted_coordinate_box::compute(graph,prior);
    (boxed.as_ref().map(|v|v.upper).or(prior),boxed)
}
pub fn state_space_bound(graph:&mgbfs_core::graph_definition::GraphDefinitionV2)->Option<u64>{
    bound_with_box(graph).0
}
pub(crate) fn state_space_bound_with_evidence(graph:&mgbfs_core::graph_definition::GraphDefinitionV2)
    ->(Option<u64>,Option<serde_json::Value>){
    let (upper,boxed)=bound_with_box(graph);
    (upper,boxed.map(|boxed|serde_json::json!({
        "method":"rooted-coordinate-product-closure-v1","upper_bound":boxed.upper,
        "work":boxed.work,"work_budget":boxed.work_budget,
        "values":boxed.values,"value_budget":boxed.value_budget,
        "coordinate_cardinalities_column_major":boxed.cardinalities,
        "scope":"rooted-all-reachable-upper-bound-not-cardinality",
    })))
}

fn intrinsic_state_space_bound(graph: &mgbfs_core::graph_definition::GraphDefinitionV2) -> Option<u64> {
    use mgbfs_core::graph_definition::GraphAction;
    let limit = u64::MAX;
    let proven = match &graph.action {
        GraphAction::Permutation { generators, .. } => {
            if let Some(cyclic) = cyclic_permutation_orbit_bound(generators, &graph.start) {
                return Some(
                    graph
                        .expected_max_unique_states
                        .map_or(cyclic, |b| cyclic.min(b)),
                );
            }
            if let Some(paired) = paired_permutation_orbit_size(generators, &graph.start) {
                return Some(
                    graph
                        .expected_max_unique_states
                        .map_or(paired, |b| paired.min(b)),
                );
            }
            // Generators cannot move a label between position components. Count
            // arrangements within each component; correlated components only make
            // this conservative upper bound smaller than the global multinomial.
            fn root(parent: &mut [usize], mut i: usize) -> usize {
                while parent[i] != i {
                    parent[i] = parent[parent[i]];
                    i = parent[i];
                }
                i
            }
            let n = graph.start.len();
            let mut parent = (0..n).collect::<Vec<_>>();
            for generator in generators {
                for (i, &j) in generator.iter().enumerate() {
                    let a = root(&mut parent, i);
                    let b = root(&mut parent, j as usize);
                    parent[a] = b;
                }
            }
            let mut components =
                std::collections::BTreeMap::<usize, std::collections::BTreeMap<i64, u64>>::new();
            for (i, &label) in graph.start.iter().enumerate() {
                let component = root(&mut parent, i);
                *components
                    .entry(component)
                    .or_default()
                    .entry(label)
                    .or_default() += 1;
            }
            let mut bound = 1u64;
            for counts in components.values() {
                let mut remaining = counts.values().sum::<u64>();
                for &count in counts.values() {
                    let k = count.min(remaining - count);
                    let mut choose = 1u64;
                    for i in 1..=k {
                        choose = ((u128::from(choose) * u128::from(remaining - k + i)
                            / u128::from(i))
                        .min(u128::from(limit))) as u64;
                        if choose >= limit {
                            choose = limit;
                            break;
                        }
                    }
                    bound = bound.saturating_mul(choose).min(limit);
                    remaining -= count;
                }
                if bound == limit {
                    break;
                }
            }
            Some(bound)
        }
        GraphAction::Matrix { generators, .. } => {
            let modulus = generators.first().map(|v| v.modulo).unwrap_or(0);
            if modulus == 0 || generators.iter().any(|v| v.modulo != modulus) {
                None
            } else {
                let mut bound = 1u64;
                for _ in &graph.start {
                    bound = bound.saturating_mul(u64::from(modulus)).min(limit);
                    if bound == limit {
                        break;
                    }
                }
                if graph
                    .start
                    .iter()
                    .any(|&v| v < 0 || v >= i64::from(modulus))
                {
                    bound = bound.saturating_add(1).min(limit);
                }
                Some(bound)
            }
        }
    };
    match (proven, graph.expected_max_unique_states) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Permutations preserve the value alphabet exactly; matrix arithmetic does not.
pub fn preferred_state_bytes(graph: &mgbfs_core::graph_definition::GraphDefinitionV2) -> u32 {
    if matches!(
        graph.action,
        mgbfs_core::graph_definition::GraphAction::Permutation { .. }
    ) && graph.start.iter().all(|v| (0..=255).contains(v))
    {
        1
    } else {
        8
    }
}

#[cfg(test)]
mod capacity_budget_tests {

    #[test]
    fn certified_orbit_ceiling_matches_rooted_graph_identity_only() {
        use mgbfs_core::graph_definition::GraphDefinitionV2;
        let graph: GraphDefinitionV2 = serde_json::from_value(serde_json::json!({
            "schema":2,"name":"original","generator_names":["flip"],
            "action":{"kind":"permutation","degree":2,"generators":[[1,0]]},
            "start":[0,1],"expected_max_unique_states":null
        })).unwrap();
        let digest: String = graph.semantic_digest().unwrap().iter().map(|v| format!("{v:02x}")).collect();
        let binding = format!("{digest}:2");
        assert_eq!(super::matched_orbit_bound(&graph, &binding), Some(2));
        for invalid in ["wrong:2", "", "2", &format!("{digest}:0"), &format!("{digest}:18446744073709551616")] {
            assert_eq!(super::matched_orbit_bound(&graph, invalid), None);
        }
        let mut other = graph.clone();
        other.start = vec![1,0];
        assert_eq!(super::matched_orbit_bound(&other, &binding), None);
        // Names and the explicit memory hint are not graph semantics.
        other=graph.clone();
        other.expected_max_unique_states=Some(1);
        assert_eq!(super::matched_orbit_bound(&other, &binding), Some(2));
        assert_eq!(super::intrinsic_state_space_bound(&other), Some(1));
    }
    #[test]
    fn paired_orbit_accounts_for_coupled_flips_and_equal_labels() {
        let start = [-7, 3, 5, -2, 8, 9, 4, 4];
        let a = vec![1, 0, 3, 2, 4, 5, 7, 6];
        let b = vec![0, 1, 3, 2, 5, 4, 6, 7];
        let dependent = vec![1, 0, 2, 3, 5, 4, 6, 7];
        assert_eq!(
            super::paired_permutation_orbit_size(&[a.clone(), b, dependent], &start),
            Some(4)
        );
        let different_partner = vec![2, 1, 0, 3, 4, 5, 6, 7];
        assert_eq!(
            super::paired_permutation_orbit_size(&[a, different_partner], &start),
            None
        );
    }

    #[test]
    fn synthetic_large_cards_fill_the_absolute_budget() {
        for free in [12u64 << 30, 80u64 << 30, 288u64 << 30] {
            let p = super::GenericMemoryPlan::automatic(24, free, None).unwrap();
            let budget = free - (2u64 << 30);
            assert!(p.device_bytes <= budget);
            if p.capacity < super::MAX_ARENA_CAPACITY {
                assert!(
                    super::GenericMemoryPlan::new(24, p.capacity + 1)
                        .unwrap()
                        .device_bytes
                        > budget
                );
            }
        }
    }
}
