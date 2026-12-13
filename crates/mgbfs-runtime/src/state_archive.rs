//! Stream exact rank-local distance layers to a seekable disk archive.
use mgbfs_core::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

pub(crate) const DIRECTORY: &str = "states-all";
pub(crate) const CHUNK_BYTES: usize = 128 * 1024;
const STATES: &str = "states.bin";
const INDEX: &str = "layers.jsonl";
const MANIFEST: &str = "manifest.json";
#[cfg(target_os = "linux")]
const FINALIZATION_RESERVE: &str = "finalization.reserve";
pub(crate) const DISK_BUDGET: &str = "STATE_ARCHIVE_DISK_BUDGET";

pub(crate) fn configured_disk_budget() -> Result<Option<u64>> {
    let Some(raw) = std::env::var_os("MGBFS_STATE_ARCHIVE_DISK_BYTES") else {
        return Ok(None);
    };
    raw.to_str()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|&value| value > 0)
        .map(Some)
        .ok_or_else(|| format!("{DISK_BUDGET}: expected positive MGBFS_STATE_ARCHIVE_DISK_BYTES"))
}

fn finalization_reserve_bytes(width: u32) -> u64 {
    (1 << 20) + 44_000 * u64::from(width)
}

#[derive(Serialize)]
struct Layer<'a> {
    depth: u64,
    byte_offset: u64,
    rows: u64,
    bytes: u64,
    sha256: &'a str,
}

#[derive(Serialize)]
struct Payload {
    file: &'static str,
    bytes: u64,
    sha256: String,
}

pub(crate) struct PendingLayer {
    state_bytes: u64,
    index_bytes: u64,
    rows: u64,
    state_hash: Sha256,
    index_hash: Sha256,
}

pub(crate) struct StateArchive {
    path: PathBuf,
    states: File,
    index: File,
    rank: u32,
    world: u32,
    width: u32,
    graph_digest: String,
    disk_budget: Option<u64>,
    state_bytes: u64,
    index_bytes: u64,
    rows: u64,
    layers: u64,
    state_hash: Sha256,
    index_hash: Sha256,
    buffer: Vec<u8>,
    stage_seconds: f64,
    visitor_seconds: f64,
    staged_layers: u64,
}

fn io(stage: &'static str) -> impl FnOnce(std::io::Error) -> String {
    move |error| {
        #[cfg(target_os = "linux")]
        if matches!(error.raw_os_error(), Some(libc::ENOSPC | libc::EDQUOT)) {
            return format!("{DISK_BUDGET} {stage} {error}");
        }
        format!("STATE_ARCHIVE_{stage} {error}")
    }
}

impl StateArchive {
    pub(crate) fn create(
        output: &Path,
        graph_digest: &str,
        rank: u32,
        world: u32,
        width: u32,
        disk_budget: Option<u64>,
    ) -> Result<Self> {
        if rank >= world || width == 0 {
            return Err("STATE_ARCHIVE_GEOMETRY".into());
        }
        // This is a logical byte quota. Leave the same finalization reserve
        // even on filesystems that do not support preallocating its blocks.
        let reserve_bytes = finalization_reserve_bytes(width);
        if disk_budget.is_some_and(|budget| budget < reserve_bytes) {
            return Err(format!(
                "{DISK_BUDGET}: limit is below the finalization reserve"
            ));
        }
        let path = output.join(DIRECTORY);
        fs::create_dir(&path).map_err(io("DIRECTORY"))?;
        let create = |name| {
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(path.join(name))
                .map_err(io("OPEN"))
        };
        let states = create(STATES)?;
        let index = create(INDEX)?;
        // Reserve physical blocks before archive payload can consume them.
        // This covers bounded state samples and leaves room for report metadata.
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let reserve = create(FINALIZATION_RESERVE)?;
            let bytes = libc::off_t::try_from(reserve_bytes)
                .map_err(|_| "STATE_ARCHIVE_FINALIZATION_RESERVE_SIZE")?;
            let code = unsafe { libc::posix_fallocate(reserve.as_raw_fd(), 0, bytes) };
            if code != 0 && code != libc::EOPNOTSUPP && code != libc::ENOSYS {
                return Err(io("FINALIZATION_RESERVE")(
                    std::io::Error::from_raw_os_error(code),
                ));
            }
        }
        Ok(Self {
            states,
            index,
            path,
            rank,
            world,
            width,
            graph_digest: graph_digest.to_owned(),
            disk_budget,
            state_bytes: 0,
            index_bytes: 0,
            rows: 0,
            layers: 0,
            state_hash: Sha256::new(),
            index_hash: Sha256::new(),
            buffer: Vec::with_capacity(CHUNK_BYTES),
            stage_seconds: 0.0,
            visitor_seconds: 0.0,
            staged_layers: 0,
        })
    }

    pub(crate) fn disk_budget(&self) -> Option<u64> {
        self.disk_budget
    }

    // Stage bytes durably before the cross-rank vote. An unsuccessful vote
    // leaves both file ranges and the immutable digest at the preceding layer.
    pub(crate) fn stage(
        &mut self,
        depth: u64,
        row_count: u64,
        alphabet: Option<&[i64]>,
        visit: impl FnOnce(&mut dyn FnMut(&[Vec<i64>]) -> Result<()>) -> Result<()>,
    ) -> Result<PendingLayer> {
        let stage_started = std::time::Instant::now();
        if depth != self.layers {
            return Err("STATE_ARCHIVE_DEPTH".into());
        }
        let bytes = row_count
            .checked_mul(u64::from(self.width) * 8)
            .ok_or("STATE_ARCHIVE_LAYER_SIZE")?;
        let state_bytes = self
            .state_bytes
            .checked_add(bytes)
            .ok_or("STATE_ARCHIVE_SIZE")?;
        let rows = self
            .rows
            .checked_add(row_count)
            .ok_or("STATE_ARCHIVE_ROW_COUNT")?;
        let mut layer = Layer {
            depth,
            byte_offset: self.state_bytes,
            rows: row_count,
            bytes,
            sha256: "",
        };
        if let Some(budget) = self.disk_budget {
            // The digest contributes exactly 64 ASCII hex digits and no
            // escapes. The only other byte after the JSON object is '\n'.
            let metadata = serde_json::to_vec(&layer).map_err(|err| err.to_string())?;
            let fits = state_bytes
                .checked_add(self.index_bytes)
                .and_then(|used| used.checked_add(metadata.len() as u64 + 65))
                .and_then(|used| used.checked_add(finalization_reserve_bytes(self.width)))
                .is_some_and(|projected| projected <= budget);
            if !fits {
                return Err(format!("{DISK_BUDGET}: rank {} depth {depth}", self.rank));
            }
        }
        let mut state_hash = self.state_hash.clone();
        let mut layer_hash = Sha256::new();
        let mut remaining = row_count;
        let visit_started = std::time::Instant::now();
        let mut callback_seconds = 0.0;
        let visited = visit(&mut |batch| {
            let callback_started = std::time::Instant::now();
            remaining = remaining
                .checked_sub(batch.len() as u64)
                .ok_or("STATE_ARCHIVE_ROW_COUNT")?;
            self.buffer.clear();
            for row in batch {
                if row.len() != self.width as usize {
                    return Err("STATE_ARCHIVE_ROW_WIDTH".into());
                }
                for &value in row {
                    let symbol = match alphabet {
                        Some(alphabet) => *usize::try_from(value)
                            .ok()
                            .and_then(|index| alphabet.get(index))
                            .ok_or("STATE_ARCHIVE_ALPHABET_INDEX")?,
                        None => value,
                    };
                    self.buffer.extend_from_slice(&symbol.to_le_bytes());
                }
            }
            self.states.write_all(&self.buffer).map_err(io("WRITE"))?;
            layer_hash.update(&self.buffer);
            state_hash.update(&self.buffer);
            callback_seconds += callback_started.elapsed().as_secs_f64();
            Ok(())
        });
        let visitor_seconds = (visit_started.elapsed().as_secs_f64() - callback_seconds).max(0.0);
        visited?;
        if remaining != 0 {
            return Err("STATE_ARCHIVE_ROW_COUNT".into());
        }
        let digest = format!("{:x}", layer_hash.finalize());
        layer.sha256 = &digest;
        let mut record = serde_json::to_vec(&layer).map_err(|err| err.to_string())?;
        record.push(b'\n');
        let index_bytes = self
            .index_bytes
            .checked_add(record.len() as u64)
            .ok_or("STATE_ARCHIVE_INDEX_SIZE")?;
        self.index.write_all(&record).map_err(io("INDEX_WRITE"))?;
        self.states.sync_data().map_err(io("SYNC"))?;
        self.index.sync_data().map_err(io("INDEX_SYNC"))?;
        let mut index_hash = self.index_hash.clone();
        index_hash.update(&record);
        self.stage_seconds += stage_started.elapsed().as_secs_f64();
        self.visitor_seconds += visitor_seconds;
        self.staged_layers += 1;
        Ok(PendingLayer {
            state_bytes,
            index_bytes,
            rows,
            state_hash,
            index_hash,
        })
    }

    pub(crate) fn timing(&self) -> serde_json::Value {
        serde_json::json!({
            "scope":"successfully_staged_layers_before_vote; excludes final receipt samples/manifest",
            "staged_layers":self.staged_layers,
            "stage_seconds":self.stage_seconds,
            "visitor_seconds":self.visitor_seconds,
            "cpu_stage_seconds":(self.stage_seconds-self.visitor_seconds).max(0.0),
            "cpu_stage_scope":"serialize/hash/write/index/sync; visitor excludes its CPU callback"
        })
    }

    pub(crate) fn accept(&mut self, pending: PendingLayer) {
        self.state_bytes = pending.state_bytes;
        self.index_bytes = pending.index_bytes;
        self.rows = pending.rows;
        self.state_hash = pending.state_hash;
        self.index_hash = pending.index_hash;
        self.layers += 1;
    }

    pub(crate) fn discard(&mut self) -> Result<()> {
        let states = truncate(&mut self.states, self.state_bytes);
        let index = truncate(&mut self.index, self.index_bytes);
        states.and(index)
    }

    pub(crate) fn release_finalization_reserve(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        fs::remove_file(self.path.join(FINALIZATION_RESERVE))
            .map_err(io("FINALIZATION_RELEASE"))?;
        Ok(())
    }

    pub(crate) fn finish(&self, archive_status: &str) -> Result<serde_json::Value> {
        let payload = |file, bytes, hash: &Sha256| Payload {
            file,
            bytes,
            sha256: format!("{:x}", hash.clone().finalize()),
        };
        let manifest = serde_json::json!({
            "schema": 1,
            "state_encoding": "signed_int64_le_vectors",
            "state_width": self.width,
            "graph_digest": self.graph_digest,
            "rank": self.rank,
            "world": self.world,
            "archive_status": archive_status,
            "completed_through_depth": self.layers.checked_sub(1),
            "rows": self.rows,
            "states": payload(STATES, self.state_bytes, &self.state_hash),
            "layers": payload(INDEX, self.index_bytes, &self.index_hash),
        });
        let bytes = serde_json::to_vec(&manifest).map_err(|err| err.to_string())?;
        let temporary = self.path.join("manifest.json.tmp");
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(io("MANIFEST_OPEN"))?;
        file.write_all(&bytes).map_err(io("MANIFEST_WRITE"))?;
        file.sync_all().map_err(io("MANIFEST_SYNC"))?;
        fs::rename(&temporary, self.path.join(MANIFEST)).map_err(io("MANIFEST_PUBLISH"))?;
        #[cfg(target_os = "linux")]
        {
            let dir = File::open(&self.path).map_err(io("DIRECTORY_OPEN"))?;
            dir.sync_all().map_err(io("DIRECTORY_SYNC"))?;
            let output = File::open(self.path.parent().ok_or("STATE_ARCHIVE_PARENT")?)
                .map_err(io("PARENT_OPEN"))?;
            output.sync_all().map_err(io("PARENT_SYNC"))?;
        }
        let mut descriptor = manifest;
        descriptor["manifest"] = format!("{DIRECTORY}/{MANIFEST}").into();
        descriptor["manifest_sha256"] = format!("{:x}", Sha256::digest(&bytes)).into();
        Ok(descriptor)
    }
}

fn truncate(file: &mut File, size: u64) -> Result<()> {
    file.set_len(size).map_err(io("DISCARD"))?;
    file.seek(SeekFrom::Start(size))
        .map_err(io("DISCARD_SEEK"))?;
    file.sync_data().map_err(io("DISCARD_SYNC"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn with_archive_root(test: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "mgbfs-state-archive-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let result = test(&root);
        fs::remove_dir_all(root).unwrap();
        result
    }

    #[test]
    fn accepted_layers_roundtrip_and_discarded_layer_does_not_extend_prefix() -> Result<()> {
        with_archive_root(|root| {
            let mut writer = StateArchive::create(root, "graph", 1, 2, 2, None)?;
            let alphabet = [i64::MIN, 42];
            let layer = writer.stage(0, 1, Some(&alphabet), |emit| emit(&[vec![1, 0]]))?;
            writer.accept(layer);
            let layer = writer.stage(1, 0, None, |_| Ok(()))?;
            writer.accept(layer);
            assert!(writer
                .stage(2, 2, None, |emit| {
                    emit(&[vec![-9, 8]])?;
                    Err("injected stop".into())
                })
                .is_err());
            writer.discard()?;
            writer.release_finalization_reserve()?;
            let descriptor = writer.finish("INCOMPLETE")?;
            assert_eq!(descriptor["completed_through_depth"], 1);
            assert_eq!(descriptor["rows"], 1);
            let archive = root.join(DIRECTORY);
            let states = fs::read(archive.join(STATES)).unwrap();
            assert_eq!(
                states,
                [42i64.to_le_bytes(), i64::MIN.to_le_bytes()].concat()
            );
            assert_eq!(
                descriptor["states"]["sha256"],
                format!("{:x}", Sha256::digest(&states))
            );
            let lines = fs::read_to_string(archive.join(INDEX)).unwrap();
            let index: Vec<serde_json::Value> = lines
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(index.len(), 2);
            assert_eq!(index[0]["rows"], 1);
            assert_eq!(index[0]["byte_offset"], 0);
            assert_eq!(index[1]["rows"], 0);
            assert_eq!(index[1]["byte_offset"], 16);
            Ok(())
        })
    }

    #[test]
    fn disk_budget_rejects_next_index_record_before_visiting_rows() -> Result<()> {
        with_archive_root(|root| {
            let state = 3i64.to_le_bytes();
            let expected_index = format!(
                "{{\"depth\":0,\"byte_offset\":0,\"rows\":1,\"bytes\":8,\"sha256\":\"{:x}\"}}\n",
                Sha256::digest(state)
            );
            let cap = finalization_reserve_bytes(1) + (state.len() + expected_index.len()) as u64;
            let mut writer = StateArchive::create(root, "graph", 0, 2, 1, Some(cap))?;
            assert_eq!(writer.disk_budget(), Some(cap));
            let staged = writer.stage(0, 1, None, |emit| emit(&[vec![3]]))?;
            writer.accept(staged);
            let visited = Cell::new(false);
            let error = match writer.stage(1, 0, None, |_| {
                visited.set(true);
                Ok(())
            }) {
                Err(error) => error,
                Ok(_) => panic!("index record exceeded quota"),
            };
            assert!(error.starts_with(DISK_BUDGET));
            assert!(!visited.get());
            let archive = root.join(DIRECTORY);
            assert_eq!(fs::read(archive.join(STATES)).unwrap(), state);
            assert_eq!(
                fs::read_to_string(archive.join(INDEX)).unwrap(),
                expected_index
            );

            writer.discard()?;
            writer.release_finalization_reserve()?;
            let report = writer.finish("INCOMPLETE")?;
            assert_eq!(report["completed_through_depth"], 0);
            assert_eq!(report["rows"], 1);
            assert_eq!(report["layers"]["bytes"], expected_index.len() as u64);
            assert_eq!(report["states"]["bytes"], state.len() as u64);
            Ok(())
        })
    }
}
