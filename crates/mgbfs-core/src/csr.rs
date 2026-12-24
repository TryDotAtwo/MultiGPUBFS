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

impl CsrShardSpec {
    fn file_layout(self) -> Result<(u64, u64, u64)> {
        if self.vertex_count == 0
            || self.source_begin > self.source_end
            || self.source_end > self.vertex_count
        {
            return Err("CSR_SHARD_BOUNDS".into());
        }
        let offset_words = (self.source_end - self.source_begin)
            .checked_add(1)
            .ok_or("CSR_SHARD_LENGTH")?;
        let edges_at = word_position(HEADER_BYTES, offset_words)?;
        let file_bytes = word_position(edges_at, self.edge_count)?;
        Ok((offset_words, edges_at, file_bytes))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrShardAsset {
    pub spec: CsrShardSpec,
    pub sha256: [u8; 32],
}

/// Shared CSR dispatch input. The asset order is the physical rank order.
/// Local file paths are supplied by each worker and are outside the identity.
pub struct CsrDataset {
    assets: Box<[CsrShardAsset]>,
    vertex_count: u64,
    edge_count: u64,
    identity: [u8; 32],
}

impl CsrDataset {
    pub fn new(vertex_count: u64, assets: Vec<CsrShardAsset>) -> Result<Self> {
        if vertex_count == 0 || assets.is_empty() {
            return Err("CSR_DATASET_BOUNDS".into());
        }
        let mut hasher = Sha256::new();
        hasher.update(b"mgbfs-csr-dataset-v1\0");
        hasher.update(vertex_count.to_le_bytes());
        let mut edge_count = 0u64;
        let mut end = 0;
        for asset in &assets {
            let spec = asset.spec;
            if spec.vertex_count != vertex_count
                || spec.source_begin != end
                || spec.source_end <= end
            {
                return Err("CSR_DATASET_OWNERS".into());
            }
            spec.file_layout()?;
            end = spec.source_end;
            edge_count = edge_count
                .checked_add(spec.edge_count)
                .ok_or("CSR_DATASET_EDGE_COUNT")?;
            hasher.update(end.to_le_bytes());
            hasher.update(spec.edge_count.to_le_bytes());
            hasher.update(asset.sha256);
        }
        if end != vertex_count {
            return Err("CSR_DATASET_OWNERS".into());
        }
        Ok(Self {
            assets: assets.into_boxed_slice(),
            vertex_count,
            edge_count,
            identity: hasher.finalize().into(),
        })
    }

    pub fn edge_count(&self) -> u64 {
        self.edge_count
    }

    pub fn owner_ends(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.assets.iter().map(|asset| asset.spec.source_end)
    }

    pub fn owner_of(&self, vertex: u64) -> Option<usize> {
        (vertex < self.vertex_count).then(|| {
            self.assets
                .partition_point(|asset| asset.spec.source_end <= vertex)
        })
    }

    /// Identity of validated asset descriptors and owner order for rendezvous.
    /// Repartitioning the same logical graph changes this execution identity.
    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn open_rank(&self, rank: usize, path: impl AsRef<Path>) -> Result<CsrShard> {
        let asset = self.assets.get(rank).ok_or("CSR_SHARD_RANK")?;
        CsrShard::open(path, asset.spec, asset.sha256)
    }

    #[cfg(target_os = "linux")]
    pub fn sealed_rank(&self, rank: usize, path: &Path, max_bytes: u64) -> Result<SealedCsrShard> {
        let asset = self.assets.get(rank).ok_or("CSR_SHARD_RANK")?;
        let mut available = max_bytes;
        for part in self.assets.iter() {
            available = available
                .checked_sub(part.spec.file_layout()?.2)
                .ok_or("CSR_SNAPSHOT_BUDGET")?;
        }
        SealedCsrShard::sealed_snapshot(path, asset.spec, asset.sha256)
    }

    /// Reuse the range and locality proof only for the same verified byte stream.
    pub fn reopen_rank(
        &self,
        rank: usize,
        path: impl AsRef<Path>,
        previous: Option<&CsrValidation>,
    ) -> Result<(CsrShard, bool)> {
        let asset = self.assets.get(rank).ok_or("CSR_SHARD_RANK")?;
        let Some(proof) = previous.filter(|v| v.asset == *asset) else {
            return self.open_rank(rank, path).map(|s| (s, false));
        };
        let (_, edges_at, length) = asset.spec.file_layout()?;
        let mut file = File::open(path).map_err(io_error)?;
        let stat = file.metadata().map_err(io_error)?;
        if !stat.is_file() || stat.len() != length {
            return Err("CSR_SHARD_LENGTH".into());
        }
        // Neither metadata nor a path can certify contents. Hash the fresh
        // descriptor and retain that same handle for any host reads or upload.
        proof.verify(&mut file, length, self.assets.len())?;
        Ok((
            CsrShard {
                reader: BufReader::new(file),
                spec: asset.spec,
                local_edges: proof.local_edges,
                digest: asset.sha256,
                prefixes: proof.prefixes.clone(),
                edges_at,
                payload_bytes: length - HEADER_BYTES,
            },
            true,
        ))
    }
}

/// Opaque facts produced only after a full structural validation.
pub struct CsrValidation {
    asset: CsrShardAsset,
    local_edges: u64,
    prefixes: Vec<(u64, Sha256)>,
}

fn verify_stream(
    mut input: impl Read,
    mut bytes: u64,
    mut sha: Sha256,
    expected: [u8; 32],
) -> Result<()> {
    let mut scratch = vec![0u8; 256 * 1024];
    while bytes != 0 {
        let n = bytes.min(scratch.len() as u64) as usize;
        input.read_exact(&mut scratch[..n]).map_err(io_error)?;
        sha.update(&scratch[..n]);
        bytes -= n as u64;
    }
    let actual: [u8; 32] = sha.finalize().into();
    if actual != expected {
        return Err("CSR_SHARD_DIGEST".into());
    }
    Ok(())
}

impl CsrValidation {
    fn verify(&self, file: &mut File, length: u64, ranks: usize) -> Result<()> {
        #[cfg(unix)]
        if !self.prefixes.is_empty() {
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            let workers = (cpus / ranks).min(8).min(self.prefixes.len() + 1);
            if workers > 1 {
                return self.verify_ranges(file, length, workers);
            }
        }
        let _ = ranks;
        verify_stream(file, length, Sha256::new(), self.asset.sha256)
    }

    #[cfg(unix)]
    fn verify_ranges(&self, file: &File, length: u64, workers: usize) -> Result<()> {
        use std::os::unix::fs::FileExt;
        // Prefixes are private in-memory clones from the original validated
        // stream. Every range starts at a trusted prefix and must reproduce
        // the next prefix digest. The final one checks the manifest digest.
        // A changed early range cannot be hidden by an unchanged suffix.
        let parts = self.prefixes.len() + 1;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for i in 0..workers {
                let from = i * parts / workers;
                let to = (i + 1) * parts / workers;
                let (start, mut sha) = if from == 0 {
                    (0, Sha256::new())
                } else {
                    self.prefixes[from - 1].clone()
                };
                let (end, expected) = if to == parts {
                    (length, self.asset.sha256)
                } else {
                    let (offset, state) = &self.prefixes[to - 1];
                    (*offset, state.clone().finalize().into())
                };
                let work = move || -> Result<()> {
                    let mut scratch = vec![0u8; 256 * 1024];
                    let mut at = start;
                    while at < end {
                        let n = (end - at).min(scratch.len() as u64) as usize;
                        file.read_exact_at(&mut scratch[..n], at)
                            .map_err(io_error)?;
                        sha.update(&scratch[..n]);
                        at += n as u64;
                    }
                    let actual: [u8; 32] = sha.finalize().into();
                    if actual != expected {
                        return Err("CSR_SHARD_DIGEST".into());
                    }
                    Ok(())
                };
                if i + 1 == workers {
                    work()?;
                } else {
                    match std::thread::Builder::new().spawn_scoped(scope, work.clone()) {
                        Ok(handle) => handles.push(handle),
                        Err(_) => work()?,
                    }
                }
            }
            for handle in handles {
                handle.join().map_err(|_| "CSR_VALIDATION_THREAD")??;
            }
            Ok(())
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CsrEdge {
    pub source: u64,
    pub destination: u64,
}

pub struct CsrShard {
    reader: BufReader<File>,
    spec: CsrShardSpec,
    local_edges: u64,
    digest: [u8; 32],
    prefixes: Vec<(u64, Sha256)>,
    edges_at: u64,
    payload_bytes: u64,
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

#[cfg(target_os = "linux")]
pub struct SealedCsrShard(CsrShard);

#[cfg(target_os = "linux")]
impl SealedCsrShard {
    /// Capture exactly the requested bytes, then verify the immutable copy.
    /// A concurrent writer can cause rejection, never a new accepted graph.
    #[cfg(target_os = "linux")]
    pub fn sealed_snapshot(path: &Path, spec: CsrShardSpec, digest: [u8; 32]) -> Result<Self> {
        use std::os::fd::{AsRawFd, FromRawFd};
        let (_, _, length) = spec.file_layout()?;
        let source = File::open(path).map_err(io_error)?;
        let stat = source.metadata().map_err(io_error)?;
        if !stat.is_file() || stat.len() != length {
            return Err("CSR_SHARD_LENGTH".into());
        }
        // SAFETY: constant nul-terminated name. Take sole ownership of a successful fd.
        let fd = unsafe {
            libc::memfd_create(
                b"csr-shard\0".as_ptr().cast(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io_error(std::io::Error::last_os_error()));
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        if std::io::copy(&mut source.take(length), &mut file).map_err(io_error)? != length {
            return Err("CSR_SHARD_LENGTH".into());
        }
        let seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } < 0 {
            return Err(io_error(std::io::Error::last_os_error()));
        }
        CsrShard::open(format!("/proc/self/fd/{}", file.as_raw_fd()), spec, digest).map(Self)
    }

    /// Reopen the still-live sealed descriptor with an independent seek cursor.
    #[cfg(target_os = "linux")]
    pub fn reopen_sealed(&self) -> Result<CsrShard> {
        use std::os::fd::AsRawFd;
        let fd = self.0.reader.get_ref().as_raw_fd();
        let file = File::open(format!("/proc/self/fd/{fd}")).map_err(io_error)?;
        Ok(CsrShard {
            reader: BufReader::new(file),
            spec: self.0.spec,
            local_edges: self.0.local_edges,
            digest: self.0.digest,
            prefixes: self.0.prefixes.clone(),
            edges_at: self.0.edges_at,
            payload_bytes: self.0.payload_bytes,
        })
    }
}

impl CsrShard {
    pub fn validation(&self) -> CsrValidation {
        CsrValidation {
            asset: CsrShardAsset {
                spec: self.spec,
                sha256: self.digest,
            },
            local_edges: self.local_edges,
            prefixes: self.prefixes.clone(),
        }
    }

    /// Check the file in a bounded streaming pass and retain the opened handle.
    /// The storage owner must keep this artifact immutable while it is open.
    pub fn open(
        path: impl AsRef<Path>,
        spec: CsrShardSpec,
        expected_digest: [u8; 32],
    ) -> Result<Self> {
        let (offset_words, edges_at, file_bytes) = spec.file_layout()?;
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
        let mut prefixes = Vec::new();
        let mut at = HEADER_BYTES;
        let stride = (file_bytes / 32).max(64 << 20);
        let mut hash = |block: &[u8]| {
            sha.update(block);
            at += block.len() as u64;
            if at / stride > prefixes.len() as u64 && at < file_bytes {
                prefixes.push((at, sha.clone()));
            }
        };
        scan_words(&mut reader, &mut hash, offset_words, |offset| {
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
        // Reuse the mandatory validation pass. Count every edge, including
        // loops and duplicates, because each would enter the route producer.
        let mut local_edges = 0u64;
        scan_words(&mut reader, &mut hash, spec.edge_count, |destination| {
            check_destination(spec.vertex_count, destination)?;
            local_edges += u64::from((spec.source_begin..spec.source_end).contains(&destination));
            Ok(())
        })?;
        let digest: [u8; 32] = sha.finalize().into();
        if digest != expected_digest {
            return Err("CSR_SHARD_DIGEST".into());
        }
        Ok(Self {
            reader,
            spec,
            local_edges,
            digest,
            edges_at,
            payload_bytes: file_bytes - HEADER_BYTES,
            prefixes,
        })
    }

    pub fn spec(&self) -> CsrShardSpec {
        self.spec
    }

    /// Exact count in the verified shard, independent of BFS reachability.
    pub fn local_edges(&self) -> u64 {
        self.local_edges
    }

    /// Byte size of the offsets followed by the destinations.
    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    /// Stream the verified payload as little-endian bytes from the same
    /// immutable handle. Each chunk starts at a byte offset within the payload.
    /// A callback error stops the stream. A new call starts from offset zero.
    pub fn stream_payload(
        &mut self,
        scratch: &mut [u8],
        mut write: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if scratch.is_empty() || scratch.len() % WORD_BYTES as usize != 0 {
            return Err("CSR_SHARD_PAYLOAD_SCRATCH".into());
        }
        let payload = usize::try_from(self.payload_bytes).map_err(|_| "CSR_SHARD_LENGTH")?;
        self.reader
            .seek(SeekFrom::Start(HEADER_BYTES))
            .map_err(io_error)?;
        let mut offset = 0;
        while offset < payload {
            let count = scratch.len().min(payload - offset);
            let chunk = &mut scratch[..count];
            self.reader.read_exact(chunk).map_err(io_error)?;
            write(offset, chunk)?;
            offset += count;
        }
        Ok(())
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
    hash: &mut impl FnMut(&[u8]),
    mut words: u64,
    mut validate: impl FnMut(u64) -> Result<()>,
) -> Result<()> {
    let mut buffer = [0u8; 8192];
    while words != 0 {
        let count = words.min(buffer.len() as u64 / WORD_BYTES);
        let block = &mut buffer[..(count * WORD_BYTES) as usize];
        reader.read_exact(block).map_err(io_error)?;
        hash(block);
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

    #[cfg(target_os = "linux")]
    #[test]
    fn sealed_snapshot_keeps_verified_bytes_but_new_capture_rechecks() {
        let spec = CsrShardSpec {
            vertex_count: 2,
            source_begin: 0,
            source_end: 2,
            edge_count: 1,
        };
        let (file, sha256) = shard_file(spec, &[0, 1, 1], &[1]);
        let data = CsrDataset::new(2, vec![CsrShardAsset { spec, sha256 }]).unwrap();
        let length = spec.file_layout().unwrap().2;
        assert!(data.sealed_rank(0, &file.0, length - 1).is_err());
        let snapshot = data.sealed_rank(0, &file.0, length).unwrap();
        let mut changed = fs::read(&file.0).unwrap();
        changed[length as usize - 8] = 0;
        fs::write(&file.0, changed).unwrap();
        assert!(data.open_rank(0, &file.0).is_err());
        assert!(data.sealed_rank(0, &file.0, length).is_err());
        let mut shard = snapshot.reopen_sealed().unwrap();
        let mut payload = Vec::new();
        shard
            .stream_payload(&mut [0; 8], |_, bytes| {
                payload.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(&payload[24..], &1u64.to_le_bytes());
    }

    #[test]
    fn dataset_pins_ordered_extents_and_accepts_an_edgeless_owner() {
        let first = CsrShardSpec {
            vertex_count: 3,
            source_begin: 0,
            source_end: 2,
            edge_count: 1,
        };
        let second = CsrShardSpec {
            vertex_count: 3,
            source_begin: 2,
            source_end: 3,
            edge_count: 0,
        };
        let (first_file, first_digest) = shard_file(first, &[0, 1, 1], &[2]);
        let (second_file, second_digest) = shard_file(second, &[0, 0], &[]);
        let assets = [
            CsrShardAsset {
                spec: first,
                sha256: first_digest,
            },
            CsrShardAsset {
                spec: second,
                sha256: second_digest,
            },
        ];
        let dataset = CsrDataset::new(3, assets.to_vec()).unwrap();
        assert_eq!(dataset.edge_count(), 1);
        assert!(dataset.owner_ends().eq([2, 3]));
        assert_eq!(
            (dataset.owner_of(1), dataset.owner_of(2)),
            (Some(0), Some(1))
        );
        assert_eq!(dataset.owner_of(3), None);
        let (initial, hit) = dataset.reopen_rank(0, &first_file.0, None).unwrap();
        assert!(!hit);
        assert_eq!(initial.spec(), first);
        let proof = initial.validation();
        #[cfg(unix)]
        {
            let mut split = initial.validation();
            let mut bytes = std::fs::read(&first_file.0).unwrap();
            let cut = HEADER_BYTES as usize + 8;
            split
                .prefixes
                .push((cut as u64, Sha256::new_with_prefix(&bytes[..cut])));
            let verify = || {
                split.verify_ranges(
                    &File::open(&first_file.0).unwrap(),
                    initial.payload_bytes + HEADER_BYTES,
                    2,
                )
            };
            verify().unwrap();
            for index in [cut - 1, cut] {
                bytes[index] ^= 1;
                std::fs::write(&first_file.0, &bytes).unwrap();
                assert_eq!(verify().unwrap_err(), "CSR_SHARD_DIGEST");
                bytes[index] ^= 1;
            }
            std::fs::write(&first_file.0, &bytes).unwrap();
        }
        let (mut repeat, hit) = dataset.reopen_rank(0, &first_file.0, Some(&proof)).unwrap();
        assert!(hit);
        assert_eq!(repeat.local_edges(), initial.local_edges());
        let mut payload = Vec::new();
        repeat
            .stream_payload(&mut [0; 16], |_, bytes| {
                payload.extend_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            payload,
            std::fs::read(&first_file.0).unwrap()[HEADER_BYTES as usize..]
        );
        drop(initial);
        drop(repeat);
        let mut altered = std::fs::read(&first_file.0).unwrap();
        altered[HEADER_BYTES as usize + 24] = 1;
        std::fs::write(&first_file.0, altered).unwrap();
        assert_eq!(
            dataset
                .reopen_rank(0, &first_file.0, Some(&proof))
                .err()
                .unwrap(),
            "CSR_SHARD_DIGEST"
        );
        assert_eq!(dataset.open_rank(1, &second_file.0).unwrap().spec(), second);
        assert!(dataset.open_rank(0, &second_file.0).is_err());
        assert!(CsrDataset::new(3, vec![assets[1], assets[0]]).is_err());

        let mut changed = assets;
        changed[1].sha256[0] ^= 1;
        let mismatched = CsrDataset::new(3, changed.to_vec()).unwrap();
        assert_ne!(dataset.identity(), mismatched.identity());
        assert_eq!(
            mismatched.open_rank(1, &second_file.0).err().unwrap(),
            "CSR_SHARD_DIGEST"
        );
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
    fn streams_only_payload_with_bounded_scratch_and_restarts_after_error() {
        let dests = [11, 3, 0, 0, 8, 5];
        for (offsets, destinations) in [([0, 0, 6], &dests[..]), ([0, 0, 0], &dests[..0])] {
            let spec = CsrShardSpec {
                vertex_count: 12,
                source_begin: 2,
                source_end: 4,
                edge_count: destinations.len() as u64,
            };
            let (file, digest) = shard_file(spec, &offsets, destinations);
            let mut shard = CsrShard::open(&file.0, spec, digest).unwrap();
            let expected: Vec<u8> = offsets
                .into_iter()
                .chain(destinations.iter().copied())
                .flat_map(u64::to_le_bytes)
                .collect();
            assert_eq!(shard.payload_bytes(), expected.len() as u64);
            for scratch in [&mut [0u8; 0][..], &mut [0u8; 9][..]] {
                assert_eq!(
                    shard
                        .stream_payload(scratch, |_, _| unreachable!())
                        .unwrap_err(),
                    "CSR_SHARD_PAYLOAD_SCRATCH"
                );
            }
            let mut scratch = [0u8; 16];
            assert_eq!(
                shard
                    .stream_payload(&mut scratch, |offset, _| {
                        assert_eq!(offset, 0);
                        Err("STOP".into())
                    })
                    .unwrap_err(),
                "STOP"
            );
            let mut read = Vec::new();
            shard
                .stream_payload(&mut scratch, |offset, chunk| {
                    assert_eq!(offset, read.len());
                    assert_eq!(chunk.len(), 16.min(expected.len() - offset));
                    read.extend_from_slice(chunk);
                    Ok(())
                })
                .unwrap();
            assert_eq!(read, expected);
        }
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
        assert_eq!(shard.local_edges(), 2); // IDs 3 and 5, exclusive upper bound 8.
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
