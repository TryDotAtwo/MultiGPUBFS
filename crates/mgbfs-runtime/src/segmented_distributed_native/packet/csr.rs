//! Adapter from a completed Dense frontier readback to compact ranked routing.

use super::{DenseAdjacentRankArgs, DenseWeightedAdjacentRouteFn, RawBuffer};
use crate::permutation_bitmap::BitmapOwnerIntervals;
use crate::segmented_distributed_native::WEIGHTED_RANK_INTERVAL_LAYOUT;
use mgbfs_core::{
    csr::{CsrEdge, CsrEdgeCursor, CsrShard, CsrShardSpec},
    Result,
};
use std::ffi::c_void;

/// Convert owner-local IDs in a completed host readback to exact global
/// sources. The returned cursor borrows this slab until it is drained.
pub(super) fn parent_cursor<'a>(
    shard: &CsrShard,
    owners: &BitmapOwnerIntervals,
    owner: u32,
    locals: &'a mut [u64],
) -> Result<CsrEdgeCursor<'a>> {
    globalize_parents(shard.spec(), owners, owner, locals)?;
    Ok(shard.cursor(locals))
}

fn globalize_parents(
    spec: CsrShardSpec,
    owners: &BitmapOwnerIntervals,
    owner: u32,
    locals: &mut [u64],
) -> Result<()> {
    let range = owners.range(owner)?;
    if owners.ends().last() != Some(&spec.vertex_count)
        || range.start != spec.source_begin
        || range.end != spec.source_end
    {
        return Err("CSR_PACKET_OWNER_EXTENT".into());
    }
    // Reject an invalid slab before changing any source IDs.
    if locals.iter().any(|&local| local >= range.end - range.start) {
        return Err("CSR_PACKET_PARENT_LOCAL_RANGE".into());
    }
    for local in locals {
        *local = owners.reconstruct(owner, *local)?;
    }
    Ok(())
}

fn route_rows(queue_capacity: u32, producer_rows: u32) -> u32 {
    // The whole tile may go to the same owner/shard. The native sort also
    // requires a strict upper bound below INT_MAX, even for multiple peers.
    queue_capacity.min(producer_rows).min(i32::MAX as u32 - 1)
}

/// Fill a bounded upload slab. The caller retains `cursor` until ownership
/// of this tile has passed to the packet pipeline. An empty tile can still
/// advance across empty CSR rows and does not need a CUDA launch.
pub(super) fn read_destinations<'a, 'b>(
    shard: &mut CsrShard,
    cursor: CsrEdgeCursor<'a>,
    edges: &mut [CsrEdge],
    destinations: &'b mut [u64],
    queue_capacity: u32,
    producer_rows: u32,
) -> Result<(&'b [u64], CsrEdgeCursor<'a>)> {
    let cap = (route_rows(queue_capacity, producer_rows) as usize)
        .min(edges.len())
        .min(destinations.len());
    let (count, next) = shard.read_tile(cursor, &mut edges[..cap])?;
    for (destination, edge) in destinations[..count].iter_mut().zip(&edges[..count]) {
        *destination = edge.destination;
    }
    Ok((&destinations[..count], next))
}

pub(super) struct PreexpandedRankRoute(DenseWeightedAdjacentRouteFn);

impl PreexpandedRankRoute {
    pub(super) fn load() -> Result<Self> {
        let symbol = unsafe {
            libc::dlsym(
                libc::RTLD_DEFAULT,
                b"mgbfs_segmented_compact_preexpanded_weighted_rank_v1\0"
                    .as_ptr()
                    .cast(),
            )
        };
        if symbol.is_null() {
            return Err("CSR_PACKET_PREEXPANDED_ROUTE_ABI_UNAVAILABLE".into());
        }
        Ok(Self(unsafe {
            std::mem::transmute::<*mut c_void, DenseWeightedAdjacentRouteFn>(symbol)
        }))
    }

    /// Run one nonempty uploaded u64 destination slab through the ranked
    /// compact producer. `args.parents` is the number of edges to route.
    ///
    /// # Safety
    /// The caller binds the validated device owner ends and weighted packet
    /// buffers. The upload and zeroed route status must precede this call on
    /// the stream. Input, scratch and output remain live until their CUDA
    /// users are finished. The caller verifies the asynchronous status and
    /// that the published counts sum to `args.parents` before any offer.
    pub(super) unsafe fn launch(
        &self,
        mut args: DenseAdjacentRankArgs,
        owner_ends: *const u64,
        scratch: &RawBuffer,
        producer_rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let max_rows = route_rows(args.queue_capacity, producer_rows);
        if args.parents == 0
            || args.parents > max_rows
            || args.shards != 1
            || args.rank_layout != WEIGHTED_RANK_INTERVAL_LAYOUT
            || !args.owner_map.is_null()
            || owner_ends.is_null()
        {
            return Err("CSR_PACKET_PREEXPANDED_ROUTE_GEOMETRY".into());
        }
        args.degree = 0;
        crate::generic_native::checked!(
            mgbfs_segmented_compact_preexpanded_weighted_rank_v1,
            unsafe {
                (self.0)(
                    &args,
                    owner_ends,
                    scratch.ptr,
                    scratch.bytes,
                    max_rows,
                    stream,
                )
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_the_whole_slab_before_converting_exact_wide_sources() {
        let begin = 1 << 40;
        let spec = CsrShardSpec {
            vertex_count: begin + 9,
            source_begin: begin,
            source_end: begin + 9,
            edge_count: 0,
        };
        let intervals =
            BitmapOwnerIntervals::from_ends(spec.vertex_count, vec![begin, begin + 9]).unwrap();
        let mut valid = [0, 8, 3];
        globalize_parents(spec, &intervals, 1, &mut valid).unwrap();
        assert_eq!(valid, [begin, begin + 8, begin + 3]);
        let mut out_of_range = [2, 9];
        assert_eq!(
            globalize_parents(spec, &intervals, 1, &mut out_of_range).unwrap_err(),
            "CSR_PACKET_PARENT_LOCAL_RANGE",
        );
        assert_eq!(out_of_range, [2, 9]);
        assert_eq!(
            globalize_parents(spec, &intervals, 0, &mut [2]).unwrap_err(),
            "CSR_PACKET_OWNER_EXTENT",
        );
    }

    #[test]
    fn caps_tile_even_if_every_edge_goes_to_one_peer() {
        assert_eq!(route_rows(24, 58), 24);
        assert_eq!(route_rows(58, 24), 24);
        assert_eq!(route_rows(u32::MAX, u32::MAX), i32::MAX as u32 - 1);
    }
}
