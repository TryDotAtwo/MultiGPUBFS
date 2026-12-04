use crate::segmented_distributed_native::SegmentedDistributedBfs;
use mgbfs_core::Result;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const NAME: &str = "frontiers.u64le";
const WORD_BYTES: usize = std::mem::size_of::<u64>();

pub(super) struct LayerArchive {
    file: File,
    temporary: PathBuf,
    final_path: PathBuf,
    layer_rows: Vec<u64>,
    rows: u64,
    hash: Sha256,
    linked: bool,
    keep: bool,
    rank: u32,
}

impl LayerArchive {
    pub(super) fn new(output: &Path, rank: u32) -> Result<Self> {
        let final_path = output.join(NAME);
        if final_path.exists() {
            return Err("CSR_FRONTIER_ARCHIVE_ALREADY_EXISTS".into());
        }
        let temporary = output.join(format!(".csr-frontiers-{rank}-{}.tmp", std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("CSR_FRONTIER_ARCHIVE_OPEN rank={rank} {error}"))?;
        Ok(Self {
            file,
            temporary,
            final_path,
            layer_rows: Vec::new(),
            rows: 0,
            hash: Sha256::new(),
            linked: false,
            keep: false,
            rank,
        })
    }

    /// Appends one committed frontier. An I/O failure retires the archive at the
    /// last layer every rank wrote. A GPU failure is fatal to the generation.
    pub(super) fn append_layer(&mut self, bfs: &mut SegmentedDistributedBfs) -> Result<bool> {
        let mut total = self.rows;
        let mut hash = self.hash.clone();
        let mut io_error = None;
        let mut buffer = [0u8; 8 * 1024];
        let selected = bfs.visit_csr_frontier(&mut |ids: &[u64]| {
            for words in ids.chunks(buffer.len() / WORD_BYTES) {
                let bytes = &mut buffer[..words.len() * WORD_BYTES];
                for (destination, id) in bytes.chunks_exact_mut(WORD_BYTES).zip(words) {
                    destination.copy_from_slice(&id.to_le_bytes());
                }
                let next = total
                    .checked_add(words.len() as u64)
                    .filter(|count| count.checked_mul(WORD_BYTES as u64).is_some());
                let write = match next {
                    Some(_) => self.file.write_all(bytes),
                    None => Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "CSR frontier file offset overflow",
                    )),
                };
                if let Err(error) = write {
                    io_error = Some(error);
                    return Err("CSR_FRONTIER_ARCHIVE_WRITE".into());
                }
                hash.update(bytes);
                total = next.ok_or("CSR_FRONTIER_ARCHIVE_OFFSET")?;
            }
            Ok(())
        });
        if let Some(error) = &io_error {
            eprintln!("CSR_FRONTIER_ARCHIVE_WRITE rank={} {error}", self.rank);
        } else {
            selected?;
        }
        if bfs.collective_stop(u32::from(io_error.is_some()))? != 0 {
            let before = self.rows * WORD_BYTES as u64;
            self.file
                .set_len(before)
                .and_then(|()| self.file.seek(SeekFrom::Start(before)).map(|_| ()))
                .map_err(|error| {
                    format!("CSR_FRONTIER_ARCHIVE_ROLLBACK rank={} {error}", self.rank)
                })?;
            return Ok(false);
        }
        self.layer_rows.push(total - self.rows);
        self.rows = total;
        self.hash = hash;
        Ok(true)
    }

    pub(super) fn receipt(&self) -> Value {
        json!({
            "format": "csr-frontier-u64le-v1",
            "file": NAME,
            "byte_length": self.rows * WORD_BYTES as u64,
            "rows_by_depth": self.layer_rows,
            "completed_through_depth": self.layer_rows.len().checked_sub(1),
            "sha256": format!("{:x}", self.hash.clone().finalize()),
        })
    }

    pub(super) fn sync(&self) -> Result<()> {
        self.file
            .sync_all()
            .map_err(|error| format!("CSR_FRONTIER_ARCHIVE_SYNC rank={} {error}", self.rank))
    }

    pub(super) fn link(&mut self) -> Result<()> {
        fs::hard_link(&self.temporary, &self.final_path)
            .map_err(|error| format!("CSR_FRONTIER_ARCHIVE_PUBLISH rank={} {error}", self.rank))?;
        self.linked = true;
        Ok(())
    }

    pub(super) fn keep(&mut self) {
        self.keep = true;
    }
}

impl Drop for LayerArchive {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temporary);
        if self.linked && !self.keep {
            let _ = fs::remove_file(&self.final_path);
        }
    }
}
