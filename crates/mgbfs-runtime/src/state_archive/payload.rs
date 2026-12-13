use super::{io, CHUNK_BYTES};
use mgbfs_core::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Instant;

const SLOTS: usize = 3;
const WRITER_STACK_BYTES: usize = 256 * 1024;
const CONTROL_BYTES: usize = 64 * 1024;

fn extra_ram_bytes(slot_bytes: usize) -> Option<usize> {
    slot_bytes
        .checked_mul(SLOTS - 1)?
        .checked_add(WRITER_STACK_BYTES)?
        .checked_add(CONTROL_BYTES)
}

fn pipeline_reserve(width: usize, rows: u64, world: u32) -> Option<usize> {
    let row_bytes = width.checked_mul(8).filter(|&n| n != 0)?;
    let chunk_rows = (CHUNK_BYTES / row_bytes).max(1);
    if world == 0 || rows <= 2 * chunk_rows as u64 {
        return None;
    }
    extra_ram_bytes(CHUNK_BYTES.max(row_bytes))?
        .checked_mul(world as usize)?
        .checked_mul(4)
}

/// Count all ranks on each node: over-reservation on multi-node jobs is safe.
/// Unknown host/cgroup headroom keeps the existing inline implementation.
pub(super) fn pipeline_admitted(width: usize, rows: u64, world: u32) -> bool {
    let Some(reserve) = pipeline_reserve(width, rows, world) else {
        return false;
    };
    live_headroom().is_some_and(|available| reserve as u128 <= available / 2)
}

#[cfg(target_os = "linux")]
fn live_headroom() -> Option<u128> {
    use std::{fs, path::Path};
    let available = fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .split_whitespace()
        .next()?
        .parse::<u128>()
        .ok()?
        .checked_mul(1024)?;
    // Restrict this optional optimization to an unambiguous cgroup-v2 root.
    // Other layouts remain exact through the inline path, including cgroup v1.
    if fs::read_to_string("/proc/self/cgroup").ok()?.trim() != "0::/" {
        return None;
    }
    let mounts = fs::read_to_string("/proc/self/mountinfo").ok()?;
    let mut matched = mounts.lines().filter_map(|line| {
        let (left, right) = line.split_once(" - ")?;
        let fields = left.split_whitespace().collect::<Vec<_>>();
        (fields.get(4) == Some(&"/sys/fs/cgroup")
            && right.split_whitespace().next() == Some("cgroup2"))
        .then(|| fields.get(3).copied())
        .flatten()
    });
    // A backing subtree can conceal a tighter ancestor: do not infer a budget.
    if matched.next()? != "/" || matched.next().is_some() {
        return None;
    }
    let root = Path::new("/sys/fs/cgroup");
    let maximum = fs::read_to_string(root.join("memory.max"));
    let current = fs::read_to_string(root.join("memory.current"));
    match (maximum, current) {
        (Ok(maximum), Ok(current)) => {
            let used = current.trim().parse::<u128>().ok()?;
            if maximum.trim() == "max" {
                Some(available)
            } else {
                Some(available.min(maximum.trim().parse::<u128>().ok()?.saturating_sub(used)))
            }
        }
        (Err(maximum), Err(current))
            if maximum.kind() == std::io::ErrorKind::NotFound
                && current.kind() == std::io::ErrorKind::NotFound
                && root.join("cgroup.controllers").is_file() =>
        {
            Some(available)
        }
        _ => None,
    }
}

#[cfg(not(target_os = "linux"))]
fn live_headroom() -> Option<u128> {
    None
}

#[derive(Default, Serialize)]
pub(super) struct Timings {
    pub serialize_seconds: f64,
    pub write_seconds: f64,
    pub hash_seconds: f64,
    pub buffer_wait_seconds: f64,
    pub writer_drain_seconds: f64,
    pub pipelined_layers: u64,
    pub max_payload_slots: usize,
    pub max_payload_bytes: usize,
    pub max_extra_host_bytes: usize,
}

impl Timings {
    pub(super) fn merge(&mut self, other: Self) {
        self.serialize_seconds += other.serialize_seconds;
        self.write_seconds += other.write_seconds;
        self.hash_seconds += other.hash_seconds;
        self.buffer_wait_seconds += other.buffer_wait_seconds;
        self.writer_drain_seconds += other.writer_drain_seconds;
        self.pipelined_layers += other.pipelined_layers;
        self.max_payload_slots = self.max_payload_slots.max(other.max_payload_slots);
        self.max_payload_bytes = self.max_payload_bytes.max(other.max_payload_bytes);
        self.max_extra_host_bytes = self.max_extra_host_bytes.max(other.max_extra_host_bytes);
    }
}

pub(super) struct Plan<'a> {
    pub width: usize,
    pub rows: u64,
    pub alphabet: Option<&'a [i64]>,
    pub pipelined: bool,
}

pub(super) struct Written {
    pub state_hash: Sha256,
    pub layer_hash: Sha256,
    pub visitor_seconds: f64,
    pub timings: Timings,
}

fn encode(rows: &[Vec<i64>], plan: &Plan<'_>, bytes: &mut Vec<u8>) -> Result<()> {
    bytes.clear();
    for row in rows {
        if row.len() != plan.width {
            return Err("STATE_ARCHIVE_ROW_WIDTH".into());
        }
        for &value in row {
            let symbol = match plan.alphabet {
                Some(alphabet) => *usize::try_from(value)
                    .ok()
                    .and_then(|index| alphabet.get(index))
                    .ok_or("STATE_ARCHIVE_ALPHABET_INDEX")?,
                None => value,
            };
            bytes.extend_from_slice(&symbol.to_le_bytes());
        }
    }
    Ok(())
}

fn consume(
    output: &mut impl Write,
    bytes: &[u8],
    state_hash: &mut Sha256,
    layer_hash: &mut Sha256,
    timings: &mut Timings,
) -> Result<()> {
    let writing = Instant::now();
    let written = output.write_all(bytes).map_err(io("WRITE"));
    timings.write_seconds += writing.elapsed().as_secs_f64();
    written?;
    let hashing = Instant::now();
    layer_hash.update(bytes);
    state_hash.update(bytes);
    timings.hash_seconds += hashing.elapsed().as_secs_f64();
    Ok(())
}

fn write_inline(
    output: &mut impl Write,
    reusable: &mut Vec<u8>,
    plan: &Plan<'_>,
    mut state_hash: Sha256,
    chunk_rows: usize,
    slot_bytes: usize,
    visit: impl FnOnce(&mut dyn FnMut(&[Vec<i64>]) -> Result<()>) -> Result<()>,
) -> Result<Written> {
    let mut layer_hash = Sha256::new();
    let mut timings = Timings {
        max_payload_slots: 1,
        max_payload_bytes: slot_bytes,
        ..Timings::default()
    };
    let mut remaining = plan.rows;
    let mut callback_seconds = 0.0;
    let visiting = Instant::now();
    visit(&mut |batch| {
        let callback = Instant::now();
        let result = (|| {
            remaining = remaining
                .checked_sub(batch.len() as u64)
                .ok_or("STATE_ARCHIVE_ROW_COUNT")?;
            for rows in batch.chunks(chunk_rows) {
                let serializing = Instant::now();
                encode(rows, plan, reusable)?;
                timings.serialize_seconds += serializing.elapsed().as_secs_f64();
                consume(
                    output,
                    reusable,
                    &mut state_hash,
                    &mut layer_hash,
                    &mut timings,
                )?;
            }
            Ok(())
        })();
        callback_seconds += callback.elapsed().as_secs_f64();
        result
    })?;
    if remaining != 0 {
        return Err("STATE_ARCHIVE_ROW_COUNT".into());
    }
    Ok(Written {
        state_hash,
        layer_hash,
        timings,
        visitor_seconds: (visiting.elapsed().as_secs_f64() - callback_seconds).max(0.0),
    })
}

fn prepare_slabs(reusable: &mut Vec<u8>, slot_bytes: usize) -> Option<[Vec<u8>; SLOTS - 1]> {
    // Keep the original reusable allocation with the caller until all slabs
    // have been reserved. Failed optional preparation must not take its buffer.
    reusable.clear();
    if reusable.capacity() < slot_bytes {
        reusable.try_reserve_exact(slot_bytes).ok()?;
    }
    let mut extra = std::array::from_fn(|_| Vec::new());
    for bytes in &mut extra {
        bytes.try_reserve_exact(slot_bytes).ok()?;
    }
    Some(extra)
}

/// FIFO byte slabs own their credits until both write and hashes have finished.
/// The caller can roll back a failed layer only after this function has joined.
pub(super) fn write_payloads<W: Write + Send>(
    output: &mut W,
    reusable: &mut Vec<u8>,
    plan: Plan<'_>,
    state_hash: Sha256,
    visit: impl FnOnce(&mut dyn FnMut(&[Vec<i64>]) -> Result<()>) -> Result<()>,
) -> Result<Written> {
    let row_bytes = plan
        .width
        .checked_mul(8)
        .filter(|&n| n != 0)
        .ok_or("STATE_ARCHIVE_ROW_WIDTH")?;
    let chunk_rows = (CHUNK_BYTES / row_bytes).max(1);
    let slot_bytes = CHUNK_BYTES.max(row_bytes);
    if !plan.pipelined {
        return write_inline(
            output, reusable, &plan, state_hash, chunk_rows, slot_bytes, visit,
        );
    }
    // Optional pool arithmetic and allocations precede both the worker and
    // FnOnce visitor. Refusal leaves the exact inline implementation usable.
    let Some((pool_bytes, extra_bytes)) = slot_bytes
        .checked_mul(SLOTS)
        .zip(extra_ram_bytes(slot_bytes))
    else {
        return write_inline(
            output, reusable, &plan, state_hash, chunk_rows, slot_bytes, visit,
        );
    };
    let Some(extra) = prepare_slabs(reusable, slot_bytes) else {
        return write_inline(
            output, reusable, &plan, state_hash, chunk_rows, slot_bytes, visit,
        );
    };
    let mut visit = Some(visit);
    let pipelined = std::thread::scope(|scope| {
        let (input, ready) = mpsc::sync_channel::<Vec<u8>>(SLOTS - 1);
        let (returned, free) = mpsc::sync_channel(SLOTS);
        for bytes in std::iter::once(std::mem::take(reusable)).chain(extra) {
            if let Err(error) = returned.try_send(bytes) {
                let bytes = match error {
                    mpsc::TrySendError::Full(bytes) | mpsc::TrySendError::Disconnected(bytes) => {
                        bytes
                    }
                };
                *reusable = free.try_recv().unwrap_or(bytes);
                return None;
            }
        }
        let failure = Arc::new(OnceLock::<String>::new());
        let worker_failure = Arc::clone(&failure);
        let writer_hash = state_hash.clone();
        let writer_output = &mut *output;
        let spawned = std::thread::Builder::new()
            .name("mgbfs-state-archive".into())
            .stack_size(WRITER_STACK_BYTES)
            .spawn_scoped(scope, move || {
                let mut state_hash = writer_hash;
                let mut layer_hash = Sha256::new();
                let mut timings = Timings::default();
                for mut bytes in ready {
                    if worker_failure.get().is_none() {
                        if let Err(error) = consume(
                            writer_output,
                            &bytes,
                            &mut state_hash,
                            &mut layer_hash,
                            &mut timings,
                        ) {
                            let _ = worker_failure.set(error);
                        }
                    }
                    bytes.clear();
                    if returned.send(bytes).is_err() {
                        break;
                    }
                }
                (state_hash, layer_hash, timings)
            });
        let worker = match spawned {
            Ok(worker) => worker,
            Err(_) => {
                // No thread started, so the first FIFO credit is still the
                // original reusable slab. Nothing touched output or visitor.
                if let Ok(bytes) = free.try_recv() {
                    *reusable = bytes;
                }
                return None;
            }
        };
        let mut remaining = plan.rows;
        let mut timings = Timings {
            pipelined_layers: 1,
            max_payload_slots: SLOTS,
            max_payload_bytes: pool_bytes,
            max_extra_host_bytes: extra_bytes,
            ..Timings::default()
        };
        let visiting = Instant::now();
        let mut callback_seconds = 0.0;
        let visited = visit.take().expect("archive visitor not yet consumed")(&mut |batch| {
            let callback = Instant::now();
            let result = (|| {
                remaining = remaining
                    .checked_sub(batch.len() as u64)
                    .ok_or("STATE_ARCHIVE_ROW_COUNT")?;
                for rows in batch.chunks(chunk_rows) {
                    if let Some(error) = failure.get() {
                        return Err(error.clone());
                    }
                    let waiting = Instant::now();
                    let mut bytes = free
                        .recv()
                        .map_err(|_| "STATE_ARCHIVE_WRITER_DISCONNECTED")?;
                    timings.buffer_wait_seconds += waiting.elapsed().as_secs_f64();
                    if let Some(error) = failure.get() {
                        return Err(error.clone());
                    }
                    let serializing = Instant::now();
                    encode(rows, &plan, &mut bytes)?;
                    timings.serialize_seconds += serializing.elapsed().as_secs_f64();
                    input
                        .send(bytes)
                        .map_err(|_| "STATE_ARCHIVE_WRITER_DISCONNECTED")?;
                }
                Ok(())
            })();
            callback_seconds += callback.elapsed().as_secs_f64();
            result
        });
        let visitor_seconds = (visiting.elapsed().as_secs_f64() - callback_seconds).max(0.0);
        let visited = visited.and_then(|()| {
            if remaining == 0 {
                Ok(())
            } else {
                Err("STATE_ARCHIVE_ROW_COUNT".into())
            }
        });
        if let Err(error) = &visited {
            let _ = failure.set(error.clone());
        }
        // Closing input makes a failed producer finite. The worker drains all
        // owned credits, skipping queued writes after the first failure.
        drop(input);
        let draining = Instant::now();
        let completed = worker.join().map_err(|_| "STATE_ARCHIVE_WRITER_PANIC");
        timings.writer_drain_seconds += draining.elapsed().as_secs_f64();
        if let Ok(bytes) = free.try_recv() {
            *reusable = bytes;
        }
        Some((|| {
            let (state_hash, layer_hash, written) = completed?;
            if let Some(error) = failure.get() {
                return Err(error.clone());
            }
            visited?;
            timings.merge(written);
            Ok(Written {
                state_hash,
                layer_hash,
                visitor_seconds,
                timings,
            })
        })())
    });
    match pipelined {
        Some(result) => result,
        None => write_inline(
            output,
            reusable,
            &plan,
            state_hash,
            chunk_rows,
            slot_bytes,
            visit
                .take()
                .expect("refused worker did not consume archive visitor"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
    use std::time::Duration;

    #[test]
    fn impossible_optional_slab_reservation_retains_the_original_buffer() {
        let mut reusable = Vec::with_capacity(16);
        reusable.extend_from_slice(&[1, 2, 3]);
        let pointer = reusable.as_ptr();
        let capacity = reusable.capacity();
        assert!(prepare_slabs(&mut reusable, usize::MAX).is_none());
        assert_eq!(reusable.as_ptr(), pointer);
        assert_eq!(reusable.capacity(), capacity);
    }

    #[test]
    fn wide_rows_stay_inline_until_three_actual_chunks_and_charge_all_ranks() {
        let width = CHUNK_BYTES / 4;
        assert_eq!(pipeline_reserve(width, 1, 2), None);
        assert_eq!(pipeline_reserve(width, 2, 2), None);
        assert_eq!(
            pipeline_reserve(width, 3, 2),
            extra_ram_bytes(width * 8).map(|extra| extra * 2 * 4)
        );
        assert_eq!(pipeline_reserve(1, (CHUNK_BYTES / 8 * 2) as u64, 2), None);
        assert_eq!(
            pipeline_reserve(1, (CHUNK_BYTES / 8 * 2 + 1) as u64, 0),
            None
        );
    }

    struct PausedOutput {
        first: Option<(Sender<()>, Receiver<()>)>,
        bytes: Vec<u8>,
    }

    impl Write for PausedOutput {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if let Some((entered, release)) = self.first.take() {
                entered.send(()).unwrap();
                release
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|error| io::Error::other(error.to_string()))?;
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn three_owned_slabs_overlap_write_but_fourth_waits_for_last_reader() {
        let (entered, writing) = channel();
        let (release, paused) = channel();
        let (submitted, progress) = channel();
        let producer = std::thread::spawn(move || {
            let mut output = PausedOutput {
                first: Some((entered, paused)),
                bytes: Vec::new(),
            };
            let result = write_payloads(
                &mut output,
                &mut Vec::new(),
                Plan {
                    width: 1,
                    rows: 4,
                    alphabet: None,
                    pipelined: true,
                },
                Sha256::new(),
                |emit| {
                    for value in 1..=4i64 {
                        emit(&[vec![value]])?;
                        submitted.send(value).unwrap();
                    }
                    Ok(())
                },
            );
            (output.bytes, result)
        });
        writing.recv_timeout(Duration::from_secs(5)).unwrap();
        for expected in 1..=3 {
            assert_eq!(
                progress.recv_timeout(Duration::from_secs(5)).unwrap(),
                expected
            );
        }
        assert_eq!(progress.try_recv(), Err(TryRecvError::Empty));
        release.send(()).unwrap();
        assert_eq!(progress.recv_timeout(Duration::from_secs(5)).unwrap(), 4);
        let (bytes, result) = producer.join().unwrap();
        let written = result.unwrap();
        let expected = (1..=4i64).flat_map(i64::to_le_bytes).collect::<Vec<_>>();
        assert_eq!(bytes, expected);
        assert_eq!(
            written.state_hash.finalize()[..],
            Sha256::digest(&expected)[..]
        );
        assert_eq!(
            written.layer_hash.finalize()[..],
            Sha256::digest(&expected)[..]
        );
        assert_eq!(written.timings.max_payload_slots, 3);
        assert_eq!(written.timings.max_payload_bytes, 3 * CHUNK_BYTES);
    }
}
