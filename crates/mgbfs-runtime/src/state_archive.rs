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

#[derive(Serialize)]
struct Layer {
    depth: u64,
    byte_offset: u64,
    rows: u64,
    bytes: u64,
    sha256: String,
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
    state_bytes: u64,
    index_bytes: u64,
    rows: u64,
    layers: u64,
    state_hash: Sha256,
    index_hash: Sha256,
    buffer: Vec<u8>,
}

fn io(stage: &'static str) -> impl FnOnce(std::io::Error) -> String {
    move |error| format!("STATE_ARCHIVE_{stage} {error}")
}

impl StateArchive {
    pub(crate) fn create(
        output: &Path,
        graph_digest: &str,
        rank: u32,
        world: u32,
        width: u32,
    ) -> Result<Self> {
        if rank >= world || width == 0 {
            return Err("STATE_ARCHIVE_GEOMETRY".into());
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
        Ok(Self {
            states: create(STATES)?,
            index: create(INDEX)?,
            path,
            rank,
            world,
            width,
            graph_digest: graph_digest.to_owned(),
            state_bytes: 0,
            index_bytes: 0,
            rows: 0,
            layers: 0,
            state_hash: Sha256::new(),
            index_hash: Sha256::new(),
            buffer: Vec::with_capacity(CHUNK_BYTES),
        })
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
        let mut state_hash = self.state_hash.clone();
        let mut layer_hash = Sha256::new();
        let mut remaining = row_count;
        visit(&mut |batch| {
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
            Ok(())
        })?;
        if remaining != 0 {
            return Err("STATE_ARCHIVE_ROW_COUNT".into());
        }
        let layer = Layer {
            depth,
            byte_offset: self.state_bytes,
            rows: row_count,
            bytes,
            sha256: format!("{:x}", layer_hash.finalize()),
        };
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
        Ok(PendingLayer {
            state_bytes,
            index_bytes,
            rows,
            state_hash,
            index_hash,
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
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn accepted_layers_roundtrip_and_discarded_layer_does_not_extend_prefix() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "mgbfs-state-archive-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let result = (|| -> Result<_> {
            let mut writer = StateArchive::create(&root, "graph", 1, 2, 2)?;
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
        })();
        fs::remove_file(root.join(DIRECTORY).join(STATES)).unwrap();
        fs::remove_file(root.join(DIRECTORY).join(INDEX)).unwrap();
        fs::remove_file(root.join(DIRECTORY).join(MANIFEST)).unwrap();
        fs::remove_dir(root.join(DIRECTORY)).unwrap();
        fs::remove_dir(root).unwrap();
        result
    }
}
