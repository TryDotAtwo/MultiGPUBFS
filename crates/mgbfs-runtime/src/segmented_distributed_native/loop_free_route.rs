use super::{c_void, ptr, Buffer, GenericRouteRecord, GraphDefinitionV2, Result};
use mgbfs_core::graph_definition::GraphAction;
use std::collections::BTreeSet;

type ScratchBytes = unsafe extern "C" fn(u32, u32, u32, *mut usize) -> i32;
pub(super) type Route = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    *const c_void,
    u32,
    u64,
    *const u32,
    *const u32,
    u32,
    u64,
    u32,
    u32,
    u32,
    u32,
    u32,
    *const u32,
    *const u64,
    *mut GenericRouteRecord,
    *mut u32,
    *mut u32,
    *mut c_void,
    *mut c_void,
    usize,
    *mut c_void,
) -> i32;

#[derive(Debug, PartialEq, Eq)]
struct AdjacentBoundaries {
    moves: u32,
    generator_by_edge: Vec<u32>,
}

// Transpositions on a line preserve the two-symbol multiset. Every nonloop
// edge touches a minority symbol, and each symbol can touch at most two edges.
fn adjacent_boundaries(graph: &GraphDefinitionV2) -> Option<AdjacentBoundaries> {
    let GraphAction::Permutation { degree, generators } = &graph.action else {
        return None;
    };
    let edges = degree.checked_sub(1)?;
    if edges as usize != generators.len() || *degree as usize != graph.start.len() {
        return None;
    }
    let first = *graph.start.first()?;
    let second = *graph.start.iter().find(|&&value| value != first)?;
    if graph
        .start
        .iter()
        .any(|&value| value != first && value != second)
    {
        return None;
    }
    let first_count = graph.start.iter().filter(|&&value| value == first).count() as u32;
    let moves = 2 * first_count.min(degree - first_count);
    if moves >= edges {
        return None;
    }

    let mut generator_by_edge = vec![u32::MAX; edges as usize];
    for (generator, permutation) in generators.iter().enumerate() {
        let edge = permutation
            .iter()
            .enumerate()
            .position(|(i, &src)| i != src as usize)?;
        if permutation.len() != *degree as usize
            || edge + 1 >= permutation.len()
            || permutation[edge] != (edge + 1) as u32
            || permutation[edge + 1] != edge as u32
            || !permutation
                .iter()
                .enumerate()
                .skip(edge + 2)
                .all(|(i, &src)| i == src as usize)
            || generator_by_edge[edge] != u32::MAX
        {
            return None;
        }
        generator_by_edge[edge] = generator as u32;
    }
    Some(AdjacentBoundaries {
        moves,
        generator_by_edge,
    })
}

pub(super) struct LoopFreeRouteSpec {
    route: Route,
    wide_filter: Option<Route>,
    scratch: ScratchBytes,
    boundary: Option<AdjacentBoundaries>,
}

impl LoopFreeRouteSpec {
    pub(super) fn for_repeated_permutation(
        graph: &GraphDefinitionV2,
        generic: bool,
        compact: bool,
    ) -> Result<Option<Self>> {
        let boundary = adjacent_boundaries(graph);
        if boundary.is_none()
            && (!generic
                || !matches!(graph.action, GraphAction::Permutation { .. })
                || graph.start.iter().collect::<BTreeSet<_>>().len() == graph.start.len())
        {
            return Ok(None);
        }
        let route_name: &[u8] = if compact {
            b"mgbfs_segmented_compact_loop_free_route_v1\0"
        } else {
            b"mgbfs_segmented_loop_free_route_v1\0"
        };
        let route = unsafe { libc::dlsym(libc::RTLD_DEFAULT, route_name.as_ptr().cast()) };
        let scratch = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_loop_free_scratch_v1\0".as_ptr().cast(),
            )
        };
        if route.is_null() || scratch.is_null() {
            return if generic {
                Err("SEGMENTED_LOOP_FREE_ROUTE_CUDA_ABI_UNAVAILABLE".into())
            } else {
                Ok(None)
            };
        }
        Ok(Some(Self {
            route: unsafe { std::mem::transmute::<*mut c_void, Route>(route) },
            wide_filter: None,
            scratch: unsafe { std::mem::transmute::<*mut c_void, ScratchBytes>(scratch) },
            boundary,
        }))
    }

    pub(super) fn kind(&self) -> &'static str {
        if self.boundary.is_some() {
            "adjacent-boundary"
        } else {
            "permutation-self-loop"
        }
    }

    pub(super) fn moves(&self) -> Option<u32> {
        self.boundary.as_ref().map(|boundary| boundary.moves)
    }

    pub(super) fn enable_wide_filter(&mut self) -> Result<()> {
        let kernel = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_boundary_wide_filter_v1\0"
                    .as_ptr()
                    .cast(),
            )
        };
        if kernel.is_null() {
            return Err("SEGMENT_COMPACT_BOUNDARY_WIDE_FILTER_ABI_UNAVAILABLE".into());
        }
        self.wide_filter = Some(unsafe { std::mem::transmute::<*mut c_void, Route>(kernel) });
        Ok(())
    }

    pub(super) fn scratch_bytes(&self, children: u32, buckets: u32) -> Result<usize> {
        let mut bytes = 0usize;
        crate::generic_native::checked!(mgbfs_segmented_loop_free_scratch_v1, unsafe {
            (self.scratch)(
                children,
                buckets,
                u32::from(self.boundary.is_some()),
                &mut bytes,
            )
        })?;
        Ok(bytes)
    }

    pub(super) fn upload(&self, device: i32) -> Result<LoopFreeRoute> {
        let kind = self.kind();
        let moves = self.moves().unwrap_or(0);
        let mut edges = None;
        if let Some(boundary) = &self.boundary {
            let buffer = Buffer::new(
                std::mem::size_of_val(boundary.generator_by_edge.as_slice()),
                device,
            )?;
            buffer.upload(&boundary.generator_by_edge)?;
            edges = Some(buffer);
        }
        Ok(LoopFreeRoute {
            route: self.route,
            wide_filter: self.wide_filter,
            moves,
            kind,
            edges,
        })
    }
}

pub(super) struct LoopFreeRoute {
    pub(super) route: Route,
    pub(super) wide_filter: Option<Route>,
    pub(super) moves: u32,
    pub(super) kind: &'static str,
    edges: Option<Buffer>,
}

impl LoopFreeRoute {
    pub(super) fn generator_by_edge(&self) -> *const u32 {
        self.edges
            .as_ref()
            .map_or(ptr::null(), |buffer| buffer.ptr.cast())
    }

    pub(super) fn route_bound(&self, generators: u32) -> u32 {
        if self.moves != 0 {
            self.moves
        } else {
            generators
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certifies_arbitrary_generator_order_and_rejects_duplicate_edges() {
        let degree = 6;
        let mut generators: Vec<Vec<u32>> = (0..degree - 1)
            .rev()
            .map(|edge| {
                let mut permutation: Vec<_> = (0..degree).collect();
                permutation.swap(edge as usize, edge as usize + 1);
                permutation
            })
            .collect();
        let graph = |generators| GraphDefinitionV2 {
            schema: 2,
            name: "signed line".into(),
            generator_names: vec![],
            action: GraphAction::Permutation { degree, generators },
            start: vec![-7, 3, -7, -7, -7, -7],
            expected_max_unique_states: None,
        };
        assert_eq!(
            adjacent_boundaries(&graph(generators.clone())),
            Some(AdjacentBoundaries {
                moves: 2,
                generator_by_edge: vec![4, 3, 2, 1, 0],
            })
        );
        generators[1] = generators[0].clone();
        assert_eq!(adjacent_boundaries(&graph(generators)), None);
    }
}
