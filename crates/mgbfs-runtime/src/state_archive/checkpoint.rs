//! Import a sealed rank prefix. The coordinator pins the manifest hash from
//! the retained generation and checks the collective row count at each depth.
use super::{io, CHUNK_BYTES, DIRECTORY, INDEX, MANIFEST, STATES};
use mgbfs_core::Result;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
};

const INVALID: &str = "STATE_ARCHIVE_CHECKPOINT_INVALID";

#[derive(Deserialize)]
struct Entry {
    depth: u64,
    byte_offset: u64,
    rows: u64,
    bytes: u64,
    sha256: String,
}

pub(crate) struct Reader {
    file: File,
    layers: std::vec::IntoIter<Entry>,
    row_bytes: usize,
    digest: Sha256,
    expected: String,
    failed: bool,
}

impl Reader {
    pub(crate) fn open(
        output: &Path,
        expected_manifest_sha256: &str,
        graph_digest: &str,
        rank: u32,
        world: u32,
        width: u32,
        layer_sizes: &[u64],
    ) -> Result<Self> {
        if rank >= world || width == 0 || layer_sizes.first() != Some(&1) {
            return Err(INVALID.into());
        }
        let root = output.join(DIRECTORY);
        let open = |name: &str| File::open(root.join(name)).map_err(io("CHECKPOINT_OPEN"));
        let mut bytes = Vec::new();
        open(MANIFEST)?
            .take(16385)
            .read_to_end(&mut bytes)
            .map_err(io("CHECKPOINT_MANIFEST"))?;
        if bytes.len() > 16384
            || format!("{:x}", Sha256::digest(&bytes)) != expected_manifest_sha256
        {
            return Err(INVALID.into());
        }
        let m: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| INVALID)?;
        if m["schema"] != 1
            || m["state_encoding"] != "signed_int64_le_vectors"
            || m["state_width"] != width
            || m["graph_digest"] != graph_digest
            || m["rank"] != rank
            || m["world"] != world
            || m["archive_status"] != "INCOMPLETE"
            || m["completed_through_depth"] != layer_sizes.len() - 1
            || m["states"]["file"] != STATES
            || m["layers"]["file"] != INDEX
        {
            return Err(INVALID.into());
        }
        let row_bytes = (width as usize).checked_mul(8).ok_or(INVALID)?;
        let mut index = BufReader::new(open(INDEX)?);
        let mut hash = Sha256::new();
        let mut line = Vec::new();
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(layer_sizes.len())
            .map_err(|_| INVALID)?;
        let (mut offset, mut rows, mut index_bytes) = (0u64, 0u64, 0u64);
        for (depth, &global) in layer_sizes.iter().enumerate() {
            line.clear();
            index
                .by_ref()
                .take(512)
                .read_until(b'\n', &mut line)
                .map_err(io("CHECKPOINT_INDEX"))?;
            let entry: Entry = serde_json::from_slice(&line).map_err(|_| INVALID)?;
            if line.last() != Some(&b'\n')
                || entry.depth != depth as u64
                || entry.byte_offset != offset
                || entry.rows > global
                || entry.rows.checked_mul(row_bytes as u64) != Some(entry.bytes)
            {
                return Err(INVALID.into());
            }
            offset = offset.checked_add(entry.bytes).ok_or(INVALID)?;
            rows = rows.checked_add(entry.rows).ok_or(INVALID)?;
            index_bytes = index_bytes.checked_add(line.len() as u64).ok_or(INVALID)?;
            hash.update(&line);
            layers.push(entry);
        }
        let file = open(STATES)?;
        if !index.fill_buf().map_err(io("CHECKPOINT_EOF"))?.is_empty()
            || m["layers"]["bytes"] != index_bytes
            || m["layers"]["sha256"] != format!("{:x}", hash.finalize())
            || m["rows"] != rows
            || m["states"]["bytes"] != offset
            || file.metadata().map_err(io("CHECKPOINT_SIZE"))?.len() != offset
        {
            return Err(INVALID.into());
        }
        Ok(Self {
            file,
            layers: layers.into_iter(),
            row_bytes,
            digest: Sha256::new(),
            expected: m["states"]["sha256"].as_str().ok_or(INVALID)?.to_owned(),
            failed: false,
        })
    }

    pub(crate) fn rows(&self) -> u64 {
        self.layers.as_slice().first().map_or(0, |entry| entry.rows)
    }

    /// The consumer stages into private storage. Commit only after this
    /// method succeeds and all ranks agree, including ranks with zero rows.
    pub(crate) fn read_layer(
        &mut self,
        mut emit: impl FnMut(&[Vec<i64>]) -> Result<()>,
    ) -> Result<()> {
        if self.failed {
            return Err(INVALID.into());
        }
        self.failed = true;
        let layer = self.layers.next().ok_or(INVALID)?;
        let mut hash = Sha256::new();
        let mut left = layer.rows;
        let count = left.min((CHUNK_BYTES / self.row_bytes).max(1) as u64) as usize;
        let mut buffer = vec![0; count * self.row_bytes];
        let mut rows = vec![vec![0i64; self.row_bytes / 8]; count];
        while left != 0 {
            let n = left.min(count as u64) as usize;
            let slab = &mut buffer[..n * self.row_bytes];
            self.file.read_exact(slab).map_err(io("CHECKPOINT_READ"))?;
            hash.update(&*slab);
            self.digest.update(&*slab);
            for (row, raw) in rows.iter_mut().zip(slab.chunks_exact(self.row_bytes)) {
                for (x, word) in row.iter_mut().zip(raw.chunks_exact(8)) {
                    *x = i64::from_le_bytes(word.try_into().unwrap());
                }
            }
            emit(&rows[..n])?;
            left -= n as u64;
        }
        if format!("{:x}", hash.finalize()) != layer.sha256
            || (self.layers.len() == 0
                && format!("{:x}", self.digest.clone().finalize()) != self.expected)
        {
            return Err(INVALID.into());
        }
        self.failed = false;
        Ok(())
    }
}
