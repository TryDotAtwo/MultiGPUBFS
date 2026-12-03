//! Bounded per-rank staging for moving an exact completed layer to disk.
use super::{state_hash, GenericRouteRecord, OwnerProgress, QueueSide, SegmentedDistributedBfs};
use crate::segmented_history::disk::{
    io_error as io, reserve_file, DiskHistory, HashPrefixes, StateOrder, MAX_INSTALL_FILES,
};
use mgbfs_core::Result;
use mgbfs_cuda::ffi::{cudaMemcpy, cudaMemcpyAsync, cudaStreamSynchronize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    mem::{size_of, size_of_val, MaybeUninit},
    os::fd::AsRawFd,
    os::unix::fs::{DirBuilderExt, MetadataExt},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const HASH_BYTES: usize = 8;
const IO_BYTES: usize = 64 << 10;
static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
const CANCELLED: &str = "EXACT_HISTORY_CANCELLED";
const DEADLINE: &str = "EXACT_HISTORY_DEADLINE";
const TMPFS_LIMIT: &str = "EXACT_HISTORY_TMPFS_LIMIT";
const TMPFS_CGROUP: &str = "EXACT_HISTORY_TMPFS_CGROUP";
const TMPFS_CGROUP_ENV: &str = "MGBFS_SEGMENT_HISTORY_TMPFS_CGROUP";
pub(super) const OWNER_CANCELLED: u32 = u32::MAX - 1;
pub(super) const OWNER_DEADLINE: u32 = u32::MAX;

pub(super) fn checkpoint(stop: u32) -> Result<()> {
    match stop {
        1 => Err(CANCELLED.into()),
        2 => Err(DEADLINE.into()),
        _ => Ok(()),
    }
}

pub(super) fn stop_reason(error: &str) -> u32 {
    match error {
        CANCELLED => 1,
        DEADLINE => 2,
        _ => 0,
    }
}

#[derive(Clone, Debug)]
struct TmpfsHistory {
    identity: String,
    page_reserve: u64,
    cgroup: Option<String>,
}

fn filesystem(file: &File) -> Option<libc::statfs> {
    let mut result = MaybeUninit::<libc::statfs>::uninit();
    // fstatfs initializes the output on success.
    (unsafe { libc::fstatfs(file.as_raw_fd(), result.as_mut_ptr()) } == 0)
        .then(|| unsafe { result.assume_init() })
}

fn mount_entry(file: &File, error: &str) -> Result<(String, String)> {
    let fdinfo =
        fs::read_to_string(format!("/proc/self/fdinfo/{}", file.as_raw_fd())).map_err(|_| error)?;
    let mount_id = fdinfo
        .lines()
        .find_map(|line| line.strip_prefix("mnt_id:"))
        .map(str::trim)
        .ok_or(error)?;
    fs::read_to_string("/proc/self/mountinfo")
        .map_err(|_| error)?
        .lines()
        .filter_map(|line| line.split_once(" - "))
        .find(|(fields, _)| fields.split_whitespace().next() == Some(mount_id))
        .map(|(left, right)| (left.into(), right.into()))
        .ok_or_else(|| error.to_owned())
}

// The read-only delegated root keeps the policy under the provider's control.
// The lease must keep this cgroup online and its limit unchanged.
fn check_zero_swap_cgroup(expected: &str, reserve: Option<u128>) -> Result<()> {
    const CGROUP_ROOT: &str = "/sys/fs/cgroup";
    const CGROUP2_MAGIC: u32 = 0x63677270;
    let read = |path: &Path| -> Result<String> {
        fs::read_to_string(path).map_err(|_| TMPFS_CGROUP.into())
    };
    let proc_group = Path::new("/proc/self/cgroup");
    if read(proc_group)?.trim() != "0::/" {
        return Err(TMPFS_CGROUP.into());
    }
    let file = File::open(CGROUP_ROOT).map_err(|_| TMPFS_CGROUP)?;
    let info = file.metadata().map_err(|_| TMPFS_CGROUP)?;
    if !info.is_dir() || filesystem(&file).map(|stat| stat.f_type as u32) != Some(CGROUP2_MAGIC) {
        return Err(TMPFS_CGROUP.into());
    }
    let (left, right) = mount_entry(&file, TMPFS_CGROUP)?;
    let mut fields = left.split_whitespace().skip(3);
    let mut filesystem = right.split_whitespace();
    if fields.next() != Some("/")
        || fields.next() != Some(CGROUP_ROOT)
        || !fields
            .next()
            .is_some_and(|options| options.split(',').any(|option| option == "ro"))
        || filesystem.next() != Some("cgroup2")
        || !filesystem
            .nth(1)
            .is_some_and(|options| options.split(',').any(|option| option == "nsdelegate"))
    {
        return Err(TMPFS_CGROUP.into());
    }
    let namespace = fs::read_link("/proc/self/ns/cgroup").map_err(|_| TMPFS_CGROUP)?;
    let identity = format!("{}:{}:{}", namespace.display(), info.dev(), info.ino());
    if format!("{:x}", Sha256::digest(identity.as_bytes())) != expected {
        return Err(TMPFS_CGROUP.into());
    }
    // Open controller files via the actual cgroup mount already identified by fd.
    let group = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
    let value = |name| read(&group.join(name));
    if value("cgroup.type")?.trim() != "domain"
        || !value("cgroup.events")?
            .lines()
            .any(|line| line == "populated 1")
        || value("memory.swap.max")?.trim() != "0"
        || value("memory.swap.current")?.trim() != "0"
        || read(proc_group)?.trim() != "0::/"
    {
        return Err(TMPFS_CGROUP.into());
    }
    if let Some(reserve) = reserve {
        let maximum = value("memory.max")?;
        let current = value("memory.current")?
            .trim()
            .parse::<u128>()
            .map_err(|_| TMPFS_CGROUP)?;
        let available = read(Path::new("/proc/meminfo"))?
            .lines()
            .find_map(|line| line.strip_prefix("MemAvailable:"))
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<u128>().ok())
            .and_then(|value| value.checked_mul(1024))
            .ok_or(TMPFS_CGROUP)?;
        let enough_cgroup = maximum.trim() == "max"
            || maximum
                .trim()
                .parse::<u128>()
                .is_ok_and(|max| max.saturating_sub(current) >= reserve);
        if !enough_cgroup || available < reserve {
            return Err(TMPFS_LIMIT.into());
        }
    }
    Ok(())
}

impl TmpfsHistory {
    fn certify(path: &Path, ranks: u32, ram: usize, quota: u64) -> Result<Self> {
        let file = File::open(path).map_err(|_| "EXACT_HISTORY_TMPFS_DIRECTORY")?;
        let meta = file
            .metadata()
            .map_err(|_| "EXACT_HISTORY_TMPFS_DIRECTORY")?;
        let filesystem = filesystem(&file)
            .filter(|_| meta.is_dir())
            .ok_or("EXACT_HISTORY_TMPFS_DIRECTORY")?;
        if filesystem.f_type as u32 != libc::TMPFS_MAGIC as u32 {
            return Err("EXACT_HISTORY_TMPFS_REQUIRED".into());
        }
        let cgroup = std::env::var_os(TMPFS_CGROUP_ENV)
            .map(|value| value.into_string().map_err(|_| TMPFS_CGROUP))
            .transpose()?;
        if let Some(expected) = &cgroup {
            // Same aggregate reserve used by the stock Python planner.
            let reserve = (ram as u128 + u128::from(quota) + (1 << 20)) * 4 * u128::from(ranks);
            check_zero_swap_cgroup(expected, Some(reserve))?;
        } else {
            let swaps =
                fs::read_to_string("/proc/swaps").map_err(|_| "EXACT_HISTORY_TMPFS_SWAP")?;
            let mut lines = swaps.lines();
            if !lines
                .next()
                .is_some_and(|line| line.starts_with("Filename"))
                || lines.next().is_some()
            {
                return Err("EXACT_HISTORY_TMPFS_SWAP".into());
            }
        }
        let (_, mountinfo) = mount_entry(&file, "EXACT_HISTORY_TMPFS_MOUNT")?;
        let options = mountinfo
            .split_whitespace()
            .nth(2)
            .ok_or("EXACT_HISTORY_TMPFS_MOUNT")?;
        let shmem = fs::read_to_string("/sys/kernel/mm/transparent_hugepage/shmem_enabled");
        let forced = match shmem {
            Ok(policy) => policy
                .split_whitespace()
                .any(|word| matches!(word, "[force]" | "[-2]")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => return Err("EXACT_HISTORY_TMPFS_PAGE_POLICY".into()),
        };
        if forced
            || options.split(',').any(|option| {
                option.starts_with("huge=") && !matches!(option, "huge=never" | "huge=0")
            })
        {
            return Err("EXACT_HISTORY_TMPFS_PAGE_POLICY".into());
        }
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 || filesystem.f_bsize <= 0 {
            return Err("EXACT_HISTORY_TMPFS_PAGE_SIZE".into());
        }
        // One final-page rounding allowance per live run, plus the two
        // sorting or compaction files which can coexist with those runs.
        let page_reserve = (page as u64)
            .checked_mul(MAX_INSTALL_FILES)
            .ok_or(TMPFS_LIMIT)?;
        let available = (filesystem.f_bavail as u128) * (filesystem.f_bsize as u128);
        if quota <= page_reserve || u128::from(quota) * u128::from(ranks) > available {
            return Err(TMPFS_LIMIT.into());
        }
        let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .map_err(|_| "EXACT_HISTORY_TMPFS_LOCAL_GROUP")?;
        let group = fs::read_to_string("/proc/self/cgroup")
            .map_err(|_| "EXACT_HISTORY_TMPFS_LOCAL_GROUP")?;
        let namespace =
            fs::read_link("/proc/self/ns/cgroup").map_err(|_| "EXACT_HISTORY_TMPFS_LOCAL_GROUP")?;
        if boot.trim().is_empty() || group.trim().is_empty() {
            return Err("EXACT_HISTORY_TMPFS_LOCAL_GROUP".into());
        }
        let identity = format!(
            "{}:{}:{}:{}:{}",
            boot.trim(),
            meta.dev(),
            namespace.display(),
            group.trim(),
            cgroup.as_deref().unwrap_or("")
        );
        let identity = format!("{:x}", Sha256::digest(identity.as_bytes()));
        Ok(Self {
            identity,
            page_reserve,
            cgroup,
        })
    }
}

#[derive(Clone, Debug)]
pub(super) struct ColdHistorySpec {
    parent: PathBuf,
    ram_bytes: usize,
    file_bytes: u64,
    tmpfs: Option<TmpfsHistory>,
}

impl ColdHistorySpec {
    pub(super) fn from_env(ranks: u32) -> Result<Option<Self>> {
        let tmpfs_requested = std::env::var_os("MGBFS_SEGMENT_HISTORY_TMPFS_BYTES").is_some();
        if !tmpfs_requested && std::env::var_os(TMPFS_CGROUP_ENV).is_some() {
            return Err(TMPFS_CGROUP.into());
        }
        let Some(parent) = std::env::var_os("MGBFS_SEGMENT_HISTORY_DIRECTORY") else {
            return Ok(None);
        };
        fn limit(name: &str) -> Result<u64> {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse().ok())
                .filter(|&value| value > 0)
                .ok_or_else(|| format!("EXACT_HISTORY_LIMIT_REQUIRED: {name}"))
        }
        let ram_bytes = usize::try_from(limit("MGBFS_SEGMENT_HISTORY_RAM_BYTES")?)
            .map_err(|_| "EXACT_HISTORY_RAM_LIMIT")?;
        let parent = PathBuf::from(parent);
        if tmpfs_requested && std::env::var_os("MGBFS_SEGMENT_HISTORY_DISK_BYTES").is_some() {
            return Err("EXACT_HISTORY_MEDIUM_CONFLICT".into());
        }
        let (file_bytes, tmpfs) = if tmpfs_requested {
            let quota = limit("MGBFS_SEGMENT_HISTORY_TMPFS_BYTES")?;
            let tmpfs = TmpfsHistory::certify(&parent, ranks, ram_bytes, quota)?;
            (quota - tmpfs.page_reserve, Some(tmpfs))
        } else {
            (limit("MGBFS_SEGMENT_HISTORY_DISK_BYTES")?, None)
        };
        Ok(Some(Self {
            parent,
            ram_bytes,
            file_bytes,
            tmpfs,
        }))
    }

    pub(super) fn tmpfs_agreement(&self) -> Option<(&str, usize, u64)> {
        self.tmpfs.as_ref().map(|tmpfs| {
            (
                tmpfs.identity.as_str(),
                self.ram_bytes,
                self.file_bytes + tmpfs.page_reserve,
            )
        })
    }
}

struct JobDirectory(PathBuf);

impl Drop for JobDirectory {
    fn drop(&mut self) {
        // Files are closed and the owned runs remove themselves first.
        let _ = fs::remove_file(self.0.join("layer-a"));
        let _ = fs::remove_file(self.0.join("layer-b"));
        let _ = fs::remove_dir(&self.0);
    }
}

pub(super) struct ColdHistory {
    history: DiskHistory,
    directory: JobDirectory,
    state_bytes: usize,
    elements: usize,
    coordinate_bytes: usize,
    order: StateOrder,
    chunk_rows: usize,
    limits: (usize, u64),
    tmpfs: Option<TmpfsHistory>,
    tmpfs_guard_failed: bool,
    scratch_file_peak: u64,
    last_io_seconds: f64,
    lookup_duration: Duration,
    owner_filter_duration: Duration,
    spill_duration: Duration,
    staged_bytes: u128,
    sort_passes: u64,
    sort_bytes: u128,
}

fn create(path: &Path, bytes: u64) -> Result<File> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(io)?;
    reserve_file(&file, bytes)?;
    Ok(file)
}

fn storage_error(tmpfs: bool, error: String) -> String {
    if !tmpfs {
        return error;
    }
    match error.as_str() {
        "EXACT_HISTORY_DISK_LIMIT" => TMPFS_LIMIT.into(),
        "EXACT_HISTORY_DISK_FULL" => "EXACT_HISTORY_TMPFS_FULL".into(),
        _ => match error.strip_prefix("EXACT_HISTORY_DISK_IO:") {
            Some(detail) => format!("EXACT_HISTORY_TMPFS_IO:{detail}"),
            None => error,
        },
    }
}

fn key(row: &[u8]) -> (u64, &[u8]) {
    let (hash, state) = row.split_at(HASH_BYTES);
    (u64::from_le_bytes(hash.try_into().unwrap()), state)
}

fn hash_spill_row(
    order: StateOrder,
    row: &mut [u8],
    decoded: &mut [i64],
    hash: impl FnOnce(&[i64]) -> u64,
) -> u64 {
    let (header, state) = row.split_at_mut(HASH_BYTES);
    match order {
        StateOrder::UnsignedBytes => {
            for (value, &byte) in decoded.iter_mut().zip(state.iter()) {
                *value = i64::from(byte);
            }
        }
        StateOrder::SignedI64LittleEndian => {
            for (value, bytes) in decoded.iter_mut().zip(state.chunks_exact(size_of::<i64>())) {
                *value = i64::from_le_bytes(bytes.try_into().unwrap());
            }
        }
    }
    let hash = hash(decoded);
    header.copy_from_slice(&hash.to_le_bytes());
    hash
}

fn scratch<T>(capacity: usize) -> Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(capacity)
        .map_err(|_| "EXACT_HISTORY_RAM_LIMIT")?;
    Ok(buffer)
}

// The caller provides an initialized device span for the full destination and
// a destination type that permits all resulting bit patterns.
unsafe fn read_device<T>(destination: &mut [T], source: *const T) -> Result<()> {
    crate::generic_native::checked!(cudaMemcpy, unsafe {
        cudaMemcpy(
            destination.as_mut_ptr().cast(),
            source.cast(),
            size_of_val(destination),
            2,
        )
    })
}

impl SegmentedDistributedBfs {
    pub(super) fn spill_cold_bank(
        &mut self,
        bank: u32,
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if self.cold_history.is_some() && self.pack4.is_some() {
            return Err("EXACT_HISTORY_STATE_WIDTH".into());
        }
        let bank_index = bank as usize;
        let rows = *self
            .bank_totals
            .get(bank_index)
            .ok_or("EXACT_HISTORY_RETIRE_RANGE")?;
        let Some(mut cold) = self.cold_history.take() else {
            return Ok(());
        };
        if let Err(error) = cold.check_tmpfs_guard() {
            self.cold_history = Some(cold);
            return Err(error);
        }
        // Cold history uses generic SoA banks with the same coordinate width
        // as its disk keys. The packet representation is independent.
        let (mut shard, mut segment, mut begin) = (0, 0, 0);
        let elements = cold.elements;
        let width = cold.coordinate_bytes;
        let stride = HASH_BYTES + cold.state_bytes;
        let result = cold
            .spill(
                rows,
                |want, chunk, column, checkpoint| {
                    let mut copied = 0;
                    while copied < want {
                        checkpoint()?;
                        let segments = self
                            .segments
                            .get(shard)
                            .ok_or("EXACT_HISTORY_RETIRE_COUNT")?;
                        let Some(data) = segments.get(segment) else {
                            shard += 1;
                            segment = 0;
                            continue;
                        };
                        let end = *data
                            .banks
                            .get(bank_index)
                            .filter(|_| bank < data.desc.banks)
                            .ok_or("EXACT_HISTORY_RETIRE_RANGE")?;
                        if begin > end || end > data.desc.capacity {
                            return Err("EXACT_HISTORY_RETIRE_RANGE".into());
                        }
                        if begin == end {
                            segment += 1;
                            begin = 0;
                            continue;
                        }
                        let count = (end - begin).min((want - copied) as u64) as usize;
                        let bank_pitch = data
                            .desc
                            .capacity
                            .checked_mul(u64::from(data.desc.banks))
                            .ok_or("EXACT_HISTORY_RETIRE_RANGE")?;
                        let start = data
                            .desc
                            .capacity
                            .checked_mul(u64::from(bank))
                            .and_then(|offset| offset.checked_add(begin))
                            .ok_or("EXACT_HISTORY_RETIRE_RANGE")?;
                        let column = &mut column[..count * width];
                        for coordinate in 0..elements {
                            if coordinate % 16 == 0 {
                                checkpoint()?;
                            }
                            let offset = bank_pitch
                                .checked_mul(coordinate as u64)
                                .and_then(|offset| offset.checked_add(start))
                                .and_then(|offset| offset.checked_mul(width as u64))
                                .filter(|offset| {
                                    offset
                                        .checked_add(column.len() as u64)
                                        .is_some_and(|end| end <= data.state_bytes)
                                })
                                .and_then(|offset| usize::try_from(offset).ok())
                                .ok_or("EXACT_HISTORY_RETIRE_RANGE")?;
                            unsafe {
                                read_device(column, data.desc.states.cast::<u8>().add(offset))
                            }?;
                            for (row, value) in column.chunks_exact(width).enumerate() {
                                let at = (copied + row) * stride + HASH_BYTES + coordinate * width;
                                chunk[at..at + width].copy_from_slice(value);
                            }
                        }
                        begin += count as u64;
                        copied += count;
                    }
                    Ok(())
                },
                |state| state_hash(state, self.seed, self.bits),
                checkpoint,
            )
            .and_then(|()| cold.check_tmpfs_guard());
        self.cold_history = Some(cold);
        result
    }

    pub(super) fn select_cold_misses(
        &mut self,
        local: QueueSide,
        remote: QueueSide,
        entry: &OwnerProgress,
        lane: usize,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<u32> {
        let started = Instant::now();
        checkpoint()?;
        let p = &self.plan;
        let offsets_begin = entry.shard * (p.world as usize + 1);
        let offsets = &self.batch_offsets_host[offsets_begin..offsets_begin + p.world as usize + 1];
        let tile_end = entry
            .raw_begin
            .checked_add(entry.selected)
            .ok_or("EXACT_HISTORY_ORIGIN")?;
        let elements = p.elements as usize;
        let width = p.state_bytes as usize;
        let state_bytes = elements * width;
        let capacity = p.queue_capacity as usize;
        let count = entry.selected as usize;
        let cold = self
            .cold_history
            .as_ref()
            .ok_or("EXACT_HISTORY_INDEX_MISSING")?;
        if count > cold.chunk_rows {
            return Err("EXACT_HISTORY_QUERY_SIZE".into());
        }
        let mut hashes = scratch(count)?;
        let mut origins = scratch(count)?;
        let mut rows = scratch(count * state_bytes)?;
        rows.resize(count * state_bytes, 0);
        let mut records = scratch(count)?;
        let mut column = if p.packed_candidates() {
            Vec::new()
        } else {
            scratch(count * width)?
        };
        for (source, extent) in offsets.windows(2).enumerate() {
            let first = extent[0].max(entry.raw_begin);
            let end = extent[1].min(tile_end);
            if first >= end {
                continue;
            }
            checkpoint()?;
            let side = if source == self.rank as usize {
                local
            } else {
                remote
            };
            let count = (end - first) as usize;
            let queue = source * p.shards as usize + entry.shard;
            let local_row = (first - extent[0]) as usize;
            let output_row = (first - entry.raw_begin) as usize;
            if local_row + count > capacity {
                return Err("EXACT_HISTORY_ORIGIN".into());
            }
            records.resize(count, GenericRouteRecord::default());
            unsafe {
                read_device(
                    &mut records,
                    side.records
                        .cast::<GenericRouteRecord>()
                        .add(queue * capacity + local_row),
                )
            }?;
            for (i, record) in records.iter().enumerate() {
                hashes.push(record.hash);
                origins.push(
                    u32::try_from(source * capacity + local_row + i)
                        .map_err(|_| "EXACT_HISTORY_ORIGIN")?,
                );
                if p.packed_candidates() {
                    let words = [
                        record.parent.to_le_bytes(),
                        (u64::from(record.source) | u64::from(record.generator) << 32)
                            .to_le_bytes(),
                        (u64::from(record.shard) | u64::from(record.reserved) << 32).to_le_bytes(),
                    ];
                    let target = (output_row + i) * state_bytes;
                    for (at, byte) in words.into_iter().flatten().take(elements).enumerate() {
                        rows[target + at] = byte;
                    }
                }
            }
            if !p.packed_candidates() {
                column.resize(count * width, 0);
                for coordinate in 0..elements {
                    if coordinate % 16 == 0 {
                        checkpoint()?;
                    }
                    let offset = ((queue * elements + coordinate) * capacity + local_row) * width;
                    unsafe { read_device(&mut column, side.states.cast::<u8>().add(offset)) }?;
                    for (i, value) in column.chunks_exact(width).enumerate() {
                        let at = (output_row + i) * state_bytes + coordinate * width;
                        rows[at..at + width].copy_from_slice(value);
                    }
                }
            }
        }
        if hashes.len() != entry.selected as usize {
            return Err("EXACT_HISTORY_ORIGIN".into());
        }
        drop(records);
        drop(column);
        // Error paths keep the failed tile unpublished. The previous disk run
        // and the last committed GPU frontier can still be reported.
        let cold = self
            .cold_history
            .as_mut()
            .ok_or("EXACT_HISTORY_INDEX_MISSING")?;
        let keep = cold.filter(&rows, &hashes, &origins, &mut checkpoint)?;
        checkpoint()?;
        if !keep.is_empty() {
            let lane = &self.lanes[lane];
            crate::generic_native::checked!(cudaMemcpyAsync, unsafe {
                cudaMemcpyAsync(
                    lane.spill[1].ptr,
                    keep.as_ptr().cast(),
                    size_of_val(keep.as_slice()),
                    1,
                    lane.stream.ptr,
                )
            })?;
            crate::generic_native::checked!(cudaStreamSynchronize, unsafe {
                cudaStreamSynchronize(lane.stream.ptr)
            })?;
        }
        cold.owner_filter_duration = cold.owner_filter_duration.saturating_add(started.elapsed());
        Ok(keep.len() as u32)
    }
}

impl ColdHistory {
    pub(super) fn new(
        spec: &ColdHistorySpec,
        rank: u32,
        elements: u32,
        bytes: u32,
    ) -> Result<Self> {
        if let Some(identity) = spec
            .tmpfs
            .as_ref()
            .and_then(|tmpfs| tmpfs.cgroup.as_deref())
        {
            check_zero_swap_cgroup(identity, None)?;
        }
        let elements = elements as usize;
        let (width, order) = match bytes {
            1 => (1, StateOrder::UnsignedBytes),
            8 => (8, StateOrder::SignedI64LittleEndian),
            _ => return Err("EXACT_HISTORY_STATE_WIDTH".into()),
        };
        let state_bytes = elements.checked_mul(width).ok_or("EXACT_HISTORY_SIZE")?;
        let stride = HASH_BYTES
            .checked_add(state_bytes)
            .ok_or("EXACT_HISTORY_SIZE")?;
        let minimum_directory = DiskHistory::minimum_ram(state_bytes)?;
        let directory_ram = minimum_directory.max((2 * IO_BYTES).min(spec.ram_bytes / 3));
        let fixed = stride
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(directory_ram))
            .and_then(|bytes| bytes.checked_add(size_of::<Self>() - size_of::<DiskHistory>()))
            .and_then(|bytes| bytes.checked_add(3 * IO_BYTES))
            .and_then(|bytes| bytes.checked_add(elements.checked_mul(size_of::<i64>())?))
            .ok_or("EXACT_HISTORY_SIZE")?;
        // The spill keeps encoded keys, one D2H column and sort offsets.
        // Owner filtering keeps keys and origin tags throughout. Its input
        // records/column are freed before sorting, disk hits and the keep list.
        let spill_row_bytes = stride
            .checked_add(width + size_of::<usize>())
            .ok_or("EXACT_HISTORY_SIZE")?;
        let probe_scratch = (size_of::<GenericRouteRecord>() + width)
            .max(size_of::<usize>() + size_of::<u8>() + size_of::<u32>());
        let probe_row_bytes = state_bytes
            .checked_add(size_of::<u64>() + size_of::<u32>() + probe_scratch)
            .ok_or("EXACT_HISTORY_SIZE")?;
        let per_row = spill_row_bytes.max(probe_row_bytes);
        let chunk_rows = (spec.ram_bytes.saturating_sub(fixed) / per_row).min(8192);
        if chunk_rows == 0 {
            return Err("EXACT_HISTORY_RAM_LIMIT".into());
        }
        let id = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "EXACT_HISTORY_CLOCK")?
            .as_nanos();
        let directory = spec.parent.join(format!(
            "mgbfs-{}-r{rank}-{started}-{id}",
            std::process::id()
        ));
        let tmpfs = spec.tmpfs.is_some();
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&directory)
            .map_err(|error| storage_error(tmpfs, io(error)))?;
        let directory = JobDirectory(directory);
        let history = DiskHistory::new(
            directory.0.join("index"),
            order,
            state_bytes,
            directory_ram,
            spec.file_bytes,
        )
        .map_err(|error| storage_error(tmpfs, error))?;
        Ok(Self {
            history,
            directory,
            state_bytes,
            elements,
            coordinate_bytes: width,
            order,
            chunk_rows,
            limits: (spec.ram_bytes, spec.file_bytes),
            tmpfs: spec.tmpfs.clone(),
            tmpfs_guard_failed: false,
            scratch_file_peak: 0,
            last_io_seconds: 0.0,
            lookup_duration: Duration::ZERO,
            owner_filter_duration: Duration::ZERO,
            spill_duration: Duration::ZERO,
            staged_bytes: 0,
            sort_passes: 0,
            sort_bytes: 0,
        })
    }

    pub(super) fn chunk_rows(&self) -> usize {
        self.chunk_rows
    }

    pub(super) fn rows(&self) -> u64 {
        self.history.rows()
    }

    fn check_tmpfs_guard(&mut self) -> Result<()> {
        let Some(identity) = self
            .tmpfs
            .as_ref()
            .and_then(|tmpfs| tmpfs.cgroup.as_deref())
        else {
            return Ok(());
        };
        if self.tmpfs_guard_failed || check_zero_swap_cgroup(identity, None).is_err() {
            self.tmpfs_guard_failed = true;
            return Err(TMPFS_CGROUP.into());
        }
        Ok(())
    }

    pub(super) fn stats(&self) -> serde_json::Value {
        let lookup = self.history.lookup_work();
        let (compactions, compaction_seconds) = self.history.compaction_work();
        let compaction_bytes =
            self.history.rewritten_rows() * (HASH_BYTES + self.state_bytes) as u128;
        let mut stats = serde_json::json!({
            "rows": self.rows(),
            "ram_budget_bytes": self.limits.0,
            "runs": self.history.run_count(),
            "compaction_rewritten_rows": self.history.rewritten_rows().to_string(),
            "last_spill_seconds": self.last_io_seconds,
            "lookup": {
                "completed_batches": lookup.batches,
                "completed_query_rows": lookup.rows,
                "hit_rows": lookup.hits,
                "prefix_skipped_probes": lookup.prefix_skips,
                "run_probes": lookup.run_probes,
                "page_loads": lookup.page_loads,
                "narrow_fence_reads": lookup.narrow_fence_reads,
                "file_read_bytes": lookup.file_read_bytes,
                "host_filter_seconds": self.lookup_duration.as_secs_f64(),
                "completed_owner_filter_seconds": self.owner_filter_duration.as_secs_f64()
            },
            "spill": {
                "seconds": self.spill_duration.as_secs_f64(),
                "staged_write_bytes": self.staged_bytes.to_string(),
                "sort_passes": self.sort_passes,
                "sort_read_bytes": self.sort_bytes.to_string(),
                "sort_write_bytes": self.sort_bytes.to_string(),
                "compactions": compactions,
                "compaction_seconds": compaction_seconds,
                "compaction_read_bytes": compaction_bytes.to_string(),
                "compaction_write_bytes": compaction_bytes.to_string()
            }
        });
        if let Some(tmpfs) = &self.tmpfs {
            let page_reserve = tmpfs.page_reserve;
            stats["storage_medium"] = "tmpfs".into();
            if let Some(identity) = &tmpfs.cgroup {
                let verified =
                    !self.tmpfs_guard_failed && check_zero_swap_cgroup(identity, None).is_ok();
                stats["tmpfs_swap_guard"] = "cgroup-v2-zero-swap".into();
                stats["tmpfs_swap_guard_verified"] = verified.into();
                if !verified {
                    // Placement is no longer certified, even though exact
                    // history can still witness the previously committed BFS.
                    stats["storage_medium"] = "tmpfs-unverified".into();
                }
            }
            stats["storage_bytes"] = self.history.bytes().into();
            let page_bound = self.scratch_file_peak
                + if self.scratch_file_peak == 0 {
                    0
                } else {
                    page_reserve
                };
            stats["peak_storage_bytes_upper_bound"] = page_bound.into();
            stats["tmpfs_page_reserve_bytes"] = page_reserve.into();
            stats["tmpfs_budget_bytes"] = (self.limits.1 + page_reserve).into();
        } else {
            stats["disk_bytes"] = self.history.bytes().into();
            stats["peak_disk_bytes_upper_bound"] = self.scratch_file_peak.into();
            stats["disk_budget_bytes"] = self.limits.1.into();
        }
        stats
    }

    pub(super) fn filter(
        &mut self,
        rows: &[u8],
        hashes: &[u64],
        origins: &[u32],
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        if hashes.len() != origins.len()
            || rows.len() != hashes.len() * self.state_bytes
            || hashes.len() > self.chunk_rows
        {
            return Err("EXACT_HISTORY_QUERY_SIZE".into());
        }
        let started = Instant::now();
        let mut order = scratch(origins.len())?;
        order.extend(0..origins.len());
        let state_bytes = self.state_bytes;
        let row = |i: usize| &rows[i * state_bytes..(i + 1) * state_bytes];
        let codec = self.order;
        order.sort_unstable_by(|&a, &b| {
            codec.compare_keys((hashes[a], row(a)), (hashes[b], row(b)))
        });
        let mut keep = scratch(order.len())?;
        let result = self.history.contains_sorted(
            order.into_iter().map(|i| (origins[i], hashes[i], row(i))),
            |origin, found| {
                if !found {
                    keep.push(origin);
                }
            },
            &mut checkpoint,
        );
        self.lookup_duration = self.lookup_duration.saturating_add(started.elapsed());
        result.map_err(|error| storage_error(self.tmpfs.is_some(), error))?;
        Ok(keep)
    }

    fn spill<C: FnMut() -> Result<()>>(
        &mut self,
        rows: u64,
        mut read: impl FnMut(usize, &mut [u8], &mut [u8], &mut C) -> Result<()>,
        mut hash: impl FnMut(&[i64]) -> u64,
        mut checkpoint: C,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let started = Instant::now();
        let stride = HASH_BYTES + self.state_bytes;
        let needs_sort = rows > self.chunk_rows as u64;
        let tmpfs = self.tmpfs.is_some();
        let bound = self
            .history
            .peak_install_bytes(rows, needs_sort)
            .map_err(|error| storage_error(tmpfs, error))?;
        let layer_bytes = rows
            .checked_mul(stride as u64)
            .ok_or("EXACT_HISTORY_SIZE")?;
        let mut input = self.directory.0.join("layer-a");
        let mut output = self.directory.0.join("layer-b");
        let mut result = (|| {
            checkpoint()?;
            let first = create(&input, layer_bytes)?;
            if needs_sort {
                checkpoint()?;
                // Reuse this file and the incoming file on alternating passes.
                // Keep both reservations until the external sort is complete.
                drop(create(&output, layer_bytes)?);
            }
            checkpoint()?;
            let mut writer = BufWriter::with_capacity(IO_BYTES, first);
            let mut prefixes = HashPrefixes::default();
            {
                let capacity = rows.min(self.chunk_rows as u64) as usize;
                let mut chunk = scratch(capacity * stride)?;
                chunk.resize(capacity * stride, 0);
                let mut column = scratch(capacity * self.coordinate_bytes)?;
                column.resize(capacity * self.coordinate_bytes, 0);
                let mut decoded = scratch(self.elements)?;
                decoded.resize(self.elements, 0i64);
                let mut order = scratch(capacity)?;
                let mut at = 0;
                while at < rows {
                    checkpoint()?;
                    let want = (rows - at).min(capacity as u64) as usize;
                    let records = &mut chunk[..want * stride];
                    read(want, records, &mut column, &mut checkpoint)?;
                    for (i, row) in records.chunks_exact_mut(stride).enumerate() {
                        if i % 4096 == 0 {
                            checkpoint()?;
                        }
                        prefixes.add(hash_spill_row(self.order, row, &mut decoded, &mut hash));
                    }
                    let row = |i: usize| &records[i * stride..(i + 1) * stride];
                    order.clear();
                    order.extend(0..want);
                    order.sort_unstable_by(|&a, &b| {
                        self.order.compare_keys(key(row(a)), key(row(b)))
                    });
                    for &i in &order {
                        writer.write_all(row(i)).map_err(io)?;
                    }
                    at += want as u64;
                }
            }
            writer.flush().map_err(io)?;
            drop(writer);
            self.staged_bytes += u128::from(layer_bytes);
            let mut run = self.chunk_rows as u64;
            while run < rows {
                self.merge_pass(&input, &output, rows, run, stride, &mut checkpoint)?;
                self.sort_passes = self.sort_passes.saturating_add(1);
                self.sort_bytes += u128::from(layer_bytes);
                std::mem::swap(&mut input, &mut output);
                run = run.saturating_mul(2);
            }
            if needs_sort {
                fs::remove_file(&output).map_err(io)?;
            }
            self.history
                .install_sorted_layer(&input, rows, prefixes, &mut checkpoint)
        })();
        // Cleanup also runs after a limit, cancellation or I/O error.
        for path in [&input, &output] {
            if let Err(error) = fs::remove_file(path) {
                if result.is_ok() && error.kind() != std::io::ErrorKind::NotFound {
                    result = Err(io(error));
                }
            }
        }
        self.scratch_file_peak = self.scratch_file_peak.max(bound);
        let elapsed = started.elapsed();
        self.last_io_seconds = elapsed.as_secs_f64();
        self.spill_duration = self.spill_duration.saturating_add(elapsed);
        result.map_err(|error| storage_error(tmpfs, error))
    }

    fn merge_pass(
        &self,
        input: &Path,
        output: &Path,
        rows: u64,
        run: u64,
        stride: usize,
        checkpoint: &mut impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let mut left = BufReader::with_capacity(IO_BYTES, File::open(input).map_err(io)?);
        let mut right = BufReader::with_capacity(IO_BYTES, File::open(input).map_err(io)?);
        // Each complete pass overwrites exactly the same number of bytes.
        // Open at offset zero without truncating the reserved output.
        let target = OpenOptions::new().write(true).open(output).map_err(io)?;
        let mut writer = BufWriter::with_capacity(IO_BYTES, target);
        let (mut a, mut b) = (vec![0; stride], vec![0; stride]);
        let mut begin = 0;
        while begin < rows {
            let middle = begin.saturating_add(run).min(rows);
            let end = middle.saturating_add(run).min(rows);
            let (mut i, mut j) = (begin, middle);
            left.seek(SeekFrom::Start(begin * stride as u64))
                .map_err(io)?;
            right
                .seek(SeekFrom::Start(middle * stride as u64))
                .map_err(io)?;
            left.read_exact(&mut a).map_err(io)?;
            if j < end {
                right.read_exact(&mut b).map_err(io)?;
            }
            while i < middle || j < end {
                if (i - begin + j - middle) % 4096 == 0 {
                    checkpoint()?;
                }
                if j == end || i < middle && self.order.compare_keys(key(&a), key(&b)).is_le() {
                    writer.write_all(&a).map_err(io)?;
                    i += 1;
                    if i < middle {
                        left.read_exact(&mut a).map_err(io)?;
                    }
                } else {
                    writer.write_all(&b).map_err(io)?;
                    j += 1;
                    if j < end {
                        right.read_exact(&mut b).map_err(io)?;
                    }
                }
            }
            begin = end;
        }
        writer.flush().map_err(io)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        hash_spill_row, key, ColdHistory, ColdHistorySpec, StateOrder, CANCELLED, HASH_BYTES,
    };
    use mgbfs_core::Result;
    use std::fs;

    #[test]
    fn cold_spill_hashes_flat_rows_in_the_exact_disk_codec() {
        let unsigned = [0, 128, 255];
        let signed = [i64::MIN, -513, i64::MAX];
        let mut decoded = [0; 3];
        for (codec, state, values) in [
            (
                StateOrder::UnsignedBytes,
                unsigned.to_vec(),
                unsigned.map(i64::from),
            ),
            (
                StateOrder::SignedI64LittleEndian,
                signed.into_iter().flat_map(i64::to_le_bytes).collect(),
                signed,
            ),
        ] {
            let mut row = vec![0; HASH_BYTES];
            row.extend_from_slice(&state);
            assert_eq!(
                hash_spill_row(codec, &mut row, &mut decoded, |coords| {
                    assert_eq!(coords, values.as_slice());
                    7
                }),
                7
            );
            assert_eq!(key(&row), (7, state.as_slice()));
        }
    }

    #[test]
    fn cold_sort_reuses_reserved_files_and_discards_cancelled_layer() {
        let spec = ColdHistorySpec {
            parent: std::env::temp_dir(),
            ram_bytes: 1 << 20,
            file_bytes: 1 << 20,
            tmpfs: None,
        };
        let mut cold = ColdHistory::new(&spec, 0, 1, 1).unwrap();
        cold.chunk_rows = 2;
        let stage =
            |cold: &mut ColdHistory, values: &[u8], checkpoint: &mut dyn FnMut() -> Result<()>| {
                let mut values_read = values.iter();
                cold.spill(
                    values.len() as u64,
                    |want, chunk, _, _| {
                        for row in chunk.chunks_exact_mut(HASH_BYTES + 1).take(want) {
                            row[HASH_BYTES] = *values_read.next().unwrap();
                        }
                        Ok(())
                    },
                    |_| 7,
                    checkpoint,
                )
            };
        stage(&mut cold, &[255], &mut || Ok(())).unwrap();
        let values = [9, 0, 7, 2, 5, 4, 3, 1, 8];
        let paths = [
            cold.directory.0.join("layer-a"),
            cold.directory.0.join("layer-b"),
        ];
        let cancel_after_first_pass = &mut || {
            // The reservation alone has length zero. Unwritten disk space
            // must not look like completed output or advance the index.
            if fs::metadata(&paths[1]).is_ok_and(|meta| meta.len() > 0) {
                return Err(CANCELLED.into());
            }
            Ok(())
        };
        assert_eq!(
            stage(&mut cold, &values, cancel_after_first_pass).unwrap_err(),
            CANCELLED
        );
        assert_eq!((cold.rows(), cold.sort_passes), (1, 1));
        assert!(paths.iter().all(|path| !path.exists()));
        let probes = [10, 5, 255, 1, 11];
        let misses = |cold: &mut ColdHistory| {
            cold.filter(&probes, &[7; 5], &[0, 1, 2, 3, 4], || Ok(()))
                .unwrap()
        };
        // Temporarily restore the owner tile size for the five query keys.
        cold.chunk_rows = 5;
        assert_eq!(misses(&mut cold), [3, 1, 0, 4]);
        cold.chunk_rows = 2;
        stage(&mut cold, &values, &mut || Ok(())).unwrap();
        assert_eq!((cold.rows(), cold.sort_passes), (10, 4));
        assert!(paths.iter().all(|path| !path.exists()));
        cold.chunk_rows = 5;
        assert_eq!(misses(&mut cold), [0, 4]);
    }
}
