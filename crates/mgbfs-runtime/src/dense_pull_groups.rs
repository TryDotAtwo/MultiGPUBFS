//! Immutable source-tile program for exact XOR Pull. This changes neither
//! the owner map nor the set of one-edge predecessors.
use std::collections::BTreeMap;

// Device ABI: original masks, group_count, four u64s per group
// [peer_xor, tile_xor, begin, end], then one low-11-bit offset per move.
// The original masks preserve the scalar kernel for domains below 2048 rows.
pub(crate) fn compile(masks: &[u64], world: u32) -> Option<(Vec<u64>, u32)> {
    const MAX_WORDS: usize = 128 * 1024;
    if masks.is_empty() || !world.is_power_of_two() || world > 128 {
        return None;
    }
    // Bound the temporary builder before allocating per-move vectors.
    if masks.len().checked_mul(6)?.checked_add(1)? > MAX_WORDS {
        return None;
    }
    let mut groups = BTreeMap::<(u32, u64), Vec<u64>>::new();
    for &mask in masks {
        let local = mask / u64::from(world);
        groups
            .entry(((mask & u64::from(world - 1)) as u32, local >> 11))
            .or_default()
            .push(local & 2047);
    }
    if groups.len() == masks.len() {
        return None; // No source-word reuse: retain the existing kernel.
    }
    let count = u32::try_from(groups.len()).ok()?;
    let words = masks
        .len()
        .checked_mul(2)?
        .checked_add(1 + 4 * groups.len())?;
    let mut program = Vec::with_capacity(words);
    program.extend_from_slice(masks);
    program.push(u64::from(count));
    let mut offsets = Vec::with_capacity(masks.len());
    for ((peer, tile), moves) in groups {
        let begin = offsets.len();
        offsets.extend(moves);
        program.extend([u64::from(peer), tile, begin as u64, offsets.len() as u64]);
    }
    program.extend(offsets);
    Some((program, count))
}

#[cfg(test)]
mod tests {
    use super::compile;

    #[test]
    fn serialized_sources_match_original_edges_for_every_bit_and_logical_peer() {
        for world in [1u32, 2, 8, 128] {
            // Both shared and singleton groups, lane/word/tile boundaries,
            // identity and duplicate actions; group order differs from input.
            let masks: Vec<_> = [0u64, 1, 63, 64, 127, 2047, 2048, 2112, 3071, 1]
                .into_iter()
                .enumerate()
                .map(|(i, local)| local * u64::from(world) + (i % 2) as u64 * u64::from(world - 1))
                .collect();
            let (program, count) = compile(&masks, world).unwrap();
            let moves = masks.len();
            assert_eq!(&program[..moves], masks);
            assert_eq!(program[moves], u64::from(count));
            assert!((count as usize) < moves);
            let descriptors = &program[moves + 1..moves + 1 + 4 * count as usize];
            let offsets = &program[moves + 1 + 4 * count as usize..];
            assert_eq!(offsets.len(), moves);
            for owner in [0, world - 1] {
                for local in 0u64..4096 {
                    let vertex = local * u64::from(world) + u64::from(owner);
                    let mut expected: Vec<_> = masks.iter().map(|mask| vertex ^ mask).collect();
                    let mut actual = Vec::new();
                    for group in descriptors.chunks_exact(4) {
                        for &offset in &offsets[group[2] as usize..group[3] as usize] {
                            let source_word = (((local >> 11) ^ group[1]) << 5)
                                + (((local >> 6) & 31) ^ (offset >> 6));
                            let source_bit = (local & 63) ^ (offset & 63);
                            let source_peer = u64::from(owner) ^ group[0];
                            actual.push(
                                (source_word * 64 + source_bit) * u64::from(world) + source_peer,
                            );
                        }
                    }
                    expected.sort_unstable();
                    actual.sort_unstable();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn unsuitable_geometry_and_no_reuse_preserve_the_old_kernel() {
        assert!(compile(&[], 2).is_none());
        for world in [0, 3, 256] {
            assert!(compile(&[1, 2], world).is_none());
        }
        assert!(compile(&[0, 2048, 4096], 1).is_none());
        assert!(compile(&vec![1; 128 * 1024 / 6 + 1], 2).is_none());
        let (program, count) = compile(&[0, 1, 63, 64, 2047], 1).unwrap();
        assert_eq!(count, 1);
        assert_eq!(&program[..5], &[0, 1, 63, 64, 2047]);
    }
}
