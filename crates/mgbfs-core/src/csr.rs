//! Rank-local, seekable outgoing CSR with exact global vertex IDs.
//!
//! The file is `MGCSR1\0\0`, then four little-endian u64 header words
//! (vertex count, source begin, source end exclusive, edge count), then
//! one little-endian u64 offset per local row plus the final offset, then
//! the little-endian u64 global destination IDs. Offsets count local edges.
//! The caller supplies the expected extent and the SHA-256 of the entire file.

use crate::Result;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAGIC: &[u8; 8] = b"MGCSR1\0\0";
const HEADER_BYTES: u64 = 40;
const WORD_BYTES: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrShardSpec {
    pub vertex_count: u64,
    pub source_begin: u64,
    pub source_end: u64,
    pub edge_count: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsrEdge {
    pub source: u64,
    pub destination: u64,
}

pub struct CsrShard {
    reader: BufReader<File>,
    spec: CsrShardSpec,
    digest: [u8; 32],
    edges_at: u64,
}

/// A position in an immutable source list. Keep the old value until the
/// consumer accepts the tile. An I/O error or cancellation need not advance it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrEdgeCursor<'a> {
    shard_digest: [u8; 32],
    sources: &'a [u64],
    source_index: usize,
    edge_in_row: u64,
}

impl CsrEdgeCursor<'_> {
    pub fn is_finished(&self) -> bool {
        self.source_index == self.sources.len()
    }
}

impl CsrShard {
    /// Check the file in a bounded streaming pass and retain the opened handle.
    /// The storage owner must keep this artifact immutable while it is open.
    pub fn open(
        path: impl AsRef<Path>,
        spec: CsrShardSpec,
        expected_digest: [u8; 32],
    ) -> Result<Self> {
        if spec.vertex_count == 0
            || spec.source_begin > spec.source_end
            || spec.source_end > spec.vertex_count
        {
            return Err("CSR_SHARD_BOUNDS".into());
        }
        let offset_words = (spec.source_end - spec.source_begin)
            .checked_add(1)
            .ok_or("CSR_SHARD_LENGTH")?;
        let edges_at = word_position(HEADER_BYTES, offset_words)?;
        let file_bytes = word_position(edges_at, spec.edge_count)?;
        let file = File::open(path).map_err(io_error)?;
        let stat = file.metadata().map_err(io_error)?;
        if !stat.is_file() || stat.len() != file_bytes {
            return Err("CSR_SHARD_LENGTH".into());
        }

        let mut reader = BufReader::new(file);
        let mut header = [0u8; HEADER_BYTES as usize];
        reader.read_exact(&mut header).map_err(io_error)?;
        if header[..8] != MAGIC[..] {
            return Err("CSR_SHARD_MAGIC".into());
        }
        let fields = [
            spec.vertex_count,
            spec.source_begin,
            spec.source_end,
            spec.edge_count,
        ];
        if !header[8..]
            .chunks_exact(8)
            .zip(fields)
            .all(|(word, expected)| decode_word(word) == expected)
        {
            return Err("CSR_SHARD_HEADER".into());
        }
        let mut sha = Sha256::new();
        sha.update(header);
        let mut previous = None;
        scan_words(&mut reader, &mut sha, offset_words, |offset| {
            if offset > spec.edge_count
                || offset < previous.unwrap_or(0)
                || (previous.is_none() && offset != 0)
            {
                return Err("CSR_SHARD_OFFSET".into());
            }
            previous = Some(offset);
            Ok(())
        })?;
        if previous != Some(spec.edge_count) {
            return Err("CSR_SHARD_OFFSET".into());
        }
        scan_words(&mut reader, &mut sha, spec.edge_count, |destination| {
            check_destination(spec.vertex_count, destination)
        })?;
        let digest: [u8; 32] = sha.finalize().into();
        if digest != expected_digest {
            return Err("CSR_SHARD_DIGEST".into());
        }
        Ok(Self {
            reader,
            spec,
            digest,
            edges_at,
        })
    }

    pub fn spec(&self) -> CsrShardSpec {
        self.spec
    }

    /// Visit the supplied sources in order, checking ownership as each row is
    /// read. A BFS frontier supplies each source once. The list is borrowed.
    pub fn cursor<'a>(&self, sources: &'a [u64]) -> CsrEdgeCursor<'a> {
        CsrEdgeCursor {
            shard_digest: self.digest,
            sources,
            source_index: 0,
            edge_in_row: 0,
        }
    }

    /// Read at most `output.len()` source rows and emit at most that many edges.
    /// The returned prefix is valid on success. A zero-edge tile can still have
    /// a continuation through empty rows. A nonempty output buffer is required.
    pub fn read_tile<'a>(
        &mut self,
        mut cursor: CsrEdgeCursor<'a>,
        output: &mut [CsrEdge],
    ) -> Result<(usize, CsrEdgeCursor<'a>)> {
        if output.is_empty() {
            return Err("CSR_SHARD_TILE_EMPTY".into());
        }
        if cursor.shard_digest != self.digest {
            return Err("CSR_SHARD_CURSOR".into());
        }
        let mut filled = 0;
        let mut rows_read = 0;
        let owned = self.spec.source_begin..self.spec.source_end;
        while filled < output.len() && rows_read < output.len() && !cursor.is_finished() {
            let source = cursor.sources[cursor.source_index];
            if !owned.contains(&source) {
                return Err("CSR_SHARD_SOURCE".into());
            }
            rows_read += 1;
            let offset_at = word_position(HEADER_BYTES, source - self.spec.source_begin)?;
            self.reader
                .seek(SeekFrom::Start(offset_at))
                .map_err(io_error)?;
            let row_begin = read_word(&mut self.reader)?;
            let row_end = read_word(&mut self.reader)?;
            let from = row_begin
                .checked_add(cursor.edge_in_row)
                .filter(|&from| from <= row_end && row_end <= self.spec.edge_count)
                .ok_or("CSR_SHARD_OFFSET")?;
            let space = u64::try_from(output.len() - filled).map_err(|_| "CSR_SHARD_TILE_SIZE")?;
            let count = (row_end - from).min(space);
            let count_usize = usize::try_from(count).map_err(|_| "CSR_SHARD_TILE_SIZE")?;
            if count != 0 {
                let edge_at = word_position(self.edges_at, from)?;
                self.reader
                    .seek(SeekFrom::Start(edge_at))
                    .map_err(io_error)?;
                for edge in &mut output[filled..filled + count_usize] {
                    let destination = read_word(&mut self.reader)?;
                    check_destination(self.spec.vertex_count, destination)?;
                    *edge = CsrEdge {
                        source,
                        destination,
                    };
                }
                filled += count_usize;
            }
            if from + count == row_end {
                cursor.source_index += 1;
                cursor.edge_in_row = 0;
            } else {
                cursor.edge_in_row += count;
            }
        }
        Ok((filled, cursor))
    }
}

fn io_error(error: std::io::Error) -> String {
    format!("CSR_SHARD_IO: {error}")
}

fn word_position(base: u64, words: u64) -> Result<u64> {
    words
        .checked_mul(WORD_BYTES)
        .and_then(|bytes| base.checked_add(bytes))
        .ok_or_else(|| "CSR_SHARD_LENGTH".into())
}

fn decode_word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("exact CSR word"))
}

fn read_word(reader: &mut impl Read) -> Result<u64> {
    let mut word = [0u8; WORD_BYTES as usize];
    reader.read_exact(&mut word).map_err(io_error)?;
    Ok(u64::from_le_bytes(word))
}

fn scan_words(
    reader: &mut impl Read,
    sha: &mut Sha256,
    mut words: u64,
    mut validate: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let mut buffer = [0u8; 8192];
    while words != 0 {
        let count = words.min(buffer.len() as u64 / WORD_BYTES);
        let block = &mut buffer[..(count * WORD_BYTES) as usize];
        reader.read_exact(block).map_err(io_error)?;
        sha.update(&*block);
        for word in block.chunks_exact(WORD_BYTES as usize) {
            validate(decode_word(word))?;
        }
        words -= count;
    }
    Ok(())
}

fn check_destination(vertex_count: u64, destination: u64) -> Result<()> {
    if destination >= vertex_count {
        return Err("CSR_SHARD_DESTINATION".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Fixture(PathBuf);

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn shard_file(spec: CsrShardSpec, offsets: &[u64], edges: &[u64]) -> (Fixture, [u8; 32]) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "mgbfs-csr-shard-{}-{}.bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        let mut bytes = MAGIC.to_vec();
        for word in [
            spec.vertex_count,
            spec.source_begin,
            spec.source_end,
            spec.edge_count,
        ]
        .into_iter()
        .chain(offsets.iter().copied())
        .chain(edges.iter().copied())
        {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let mut writer = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        let file = Fixture(path);
        let written = writer.write_all(&bytes);
        drop(writer);
        written.unwrap();
        (file, Sha256::digest(bytes).into())
    }

    #[test]
    fn rejects_invalid_offsets_ids_identity_and_extents() {
        let spec = CsrShardSpec {
            vertex_count: 9,
            source_begin: 2,
            source_end: 4,
            edge_count: 2,
        };
        for offsets in [[1, 1, 2], [0, 2, 1], [0, 0, 1], [0, 3, 2]] {
            let (file, digest) = shard_file(spec, &offsets, &[8, 2]);
            assert_eq!(
                CsrShard::open(&file.0, spec, digest).err().unwrap(),
                "CSR_SHARD_OFFSET"
            );
        }
        let (file, digest) = shard_file(spec, &[0, 1, 2], &[8, 9]);
        assert_eq!(
            CsrShard::open(&file.0, spec, digest).err().unwrap(),
            "CSR_SHARD_DESTINATION"
        );
        let (file, digest) = shard_file(spec, &[0, 1, 2], &[8]);
        assert_eq!(
            CsrShard::open(&file.0, spec, digest).err().unwrap(),
            "CSR_SHARD_LENGTH"
        );
        let (file, mut digest) = shard_file(spec, &[0, 1, 2], &[8, 2]);
        let wrong_extent = CsrShardSpec {
            source_begin: 3,
            source_end: 5,
            ..spec
        };
        assert_eq!(
            CsrShard::open(&file.0, wrong_extent, digest).err().unwrap(),
            "CSR_SHARD_HEADER"
        );
        digest[0] ^= 1;
        assert_eq!(
            CsrShard::open(&file.0, spec, digest).err().unwrap(),
            "CSR_SHARD_DIGEST"
        );
    }

    #[test]
    fn repeats_interrupted_tiles_and_resumes_with_exact_order() {
        let spec = CsrShardSpec {
            vertex_count: 12,
            source_begin: 2,
            source_end: 8,
            edge_count: 8,
        };
        let (file, digest) = shard_file(spec, &[0, 0, 5, 5, 6, 6, 8], &[11, 3, 0, 0, 8, 5, 9, 1]);
        let mut shard = CsrShard::open(&file.0, spec, digest).unwrap();
        let mut tile = [CsrEdge::default(); 2];
        assert_eq!(
            shard.read_tile(shard.cursor(&[1]), &mut tile).unwrap_err(),
            "CSR_SHARD_SOURCE",
        );
        let mut cursor = shard.cursor(&[2, 3, 4, 6, 7]);
        let (count, checkpoint) = shard.read_tile(cursor, &mut tile).unwrap();
        assert_eq!(count, 2);
        let mut retried = [CsrEdge::default(); 2];
        assert_eq!(
            shard.read_tile(cursor, &mut retried).unwrap(),
            (2, checkpoint)
        );
        assert_eq!(tile, retried);
        let mut found = tile.to_vec();
        cursor = checkpoint;
        while !cursor.is_finished() {
            let (count, next) = shard.read_tile(cursor, &mut tile).unwrap();
            found.extend_from_slice(&tile[..count]);
            cursor = next;
        }
        assert_eq!(
            found
                .iter()
                .map(|edge| (edge.source, edge.destination))
                .collect::<Vec<_>>(),
            [(3, 11), (3, 3), (3, 0), (3, 0), (3, 8), (7, 9), (7, 1)],
        );
        let (count, empty) = shard
            .read_tile(shard.cursor(&[2, 4, 6]), &mut tile)
            .unwrap();
        assert_eq!(count, 0);
        assert!(!empty.is_finished());
        let (count, empty) = shard.read_tile(empty, &mut tile).unwrap();
        assert_eq!(count, 0);
        assert!(empty.is_finished());
    }
}
