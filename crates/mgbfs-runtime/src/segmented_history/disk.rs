//! Rank-local cold storage for full exact state keys. The native owner must
//! hold admissions until a candidate has passed both hot and cold lookups.
use mgbfs_core::Result;
use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Seek, SeekFrom, Write},
    mem::size_of,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const HASH_BYTES: usize = size_of::<u64>();
const PREFERRED_PAGE_BYTES: usize = 64 << 10;
const CHECKPOINT_ROWS: usize = 4096;
const STAGING: &str = "history.pending";
const LEVELS: usize = u64::BITS as usize;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) const MAX_INSTALL_FILES: u64 = LEVELS as u64 + 2;

type Key<'a> = (u64, &'a [u8]);

/// The order of coordinates within an equal hash matches the sorted CUDA
/// history runs. Coordinates are copied row-wise in a fixed graph codec.
#[derive(Clone, Copy)]
pub enum StateOrder {
    UnsignedBytes,
    SignedI64LittleEndian,
}

impl StateOrder {
    fn compare(self, left: &[u8], right: &[u8]) -> Ordering {
        let decode = |word: &[u8]| i64::from_le_bytes(word.try_into().unwrap());
        match self {
            Self::UnsignedBytes => left.cmp(right),
            Self::SignedI64LittleEndian => left
                .chunks_exact(8)
                .map(decode)
                .cmp(right.chunks_exact(8).map(decode)),
        }
    }

    /// Orders candidate keys for `contains_sorted`. Both states must use the
    /// same fixed-width codec as the run.
    pub fn compare_keys(self, left: (u64, &[u8]), right: (u64, &[u8])) -> Ordering {
        left.0
            .cmp(&right.0)
            .then_with(|| self.compare(left.1, right.1))
    }

    fn compare_rows(self, left: &[u8], right: &[u8]) -> Ordering {
        self.compare_keys(record_key(left), record_key(right))
    }
}

fn record_key(record: &[u8]) -> Key<'_> {
    let (hash, state) = record.split_at(HASH_BYTES);
    (u64::from_le_bytes(hash.try_into().unwrap()), state)
}

pub(crate) fn io_error(error: std::io::Error) -> String {
    #[cfg(target_os = "linux")]
    if matches!(error.raw_os_error(), Some(libc::ENOSPC | libc::EDQUOT)) {
        return "EXACT_HISTORY_DISK_FULL".into();
    }
    #[cfg(windows)]
    if matches!(error.raw_os_error(), Some(39 | 112)) {
        return "EXACT_HISTORY_DISK_FULL".into();
    }
    format!("EXACT_HISTORY_DISK_IO: {error}")
}

#[cfg(target_os = "linux")]
pub(crate) fn reserve_file(file: &File, bytes: u64) -> Result<()> {
    use std::{mem::MaybeUninit, os::fd::AsRawFd};

    const RAMFS_MAGIC: u32 = 0x8584_58f6;
    let bytes = libc::off_t::try_from(bytes).map_err(|_| "EXACT_HISTORY_SIZE")?;
    let fd = file.as_raw_fd();
    let mut filesystem = MaybeUninit::<libc::statfs>::uninit();
    if unsafe { libc::fstatfs(fd, filesystem.as_mut_ptr()) } != 0 {
        return Ok(());
    }
    let kind = unsafe { filesystem.assume_init() }.f_type as u32;
    if kind == libc::TMPFS_MAGIC as u32 || kind == RAMFS_MAGIC {
        // Let the regular writer consume RAM progressively on memory filesystems.
        return Ok(());
    }
    // Reserve real blocks without making unwritten records visible or changing
    // the file cursor. Logical on-disk length still tracks completed writes.
    if unsafe { libc::fallocate(fd, libc::FALLOC_FL_KEEP_SIZE, 0, bytes) } == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EOPNOTSUPP | libc::ENOSYS | libc::EINTR | libc::EINVAL) => Ok(()),
        _ => Err(io_error(error)),
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn reserve_file(_file: &File, _bytes: u64) -> Result<()> {
    Ok(())
}

fn buffer(bytes: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(bytes)
        .map_err(|_| "EXACT_HISTORY_RAM_LIMIT")?;
    Ok(data)
}

struct ReadPage {
    records: u64,
    start: Option<u64>,
    data: Vec<u8>,
    loads: u64,
    fence_reads: u64,
    read_bytes: u64,
}

impl ReadPage {
    fn load(
        &mut self,
        run: &mut Run,
        index: u64,
        stride: usize,
        before_io: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let start = (index / self.records) * self.records;
        if self.start != Some(start) {
            before_io()?;
            // A failed read must never leave a partially refreshed cache valid.
            self.start = None;
            let records = self.records.min(run.rows - start) as usize;
            let offset = start * stride as u64;
            run.file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
            run.file
                .read_exact(&mut self.data[..records * stride])
                .map_err(io_error)?;
            self.loads = self.loads.saturating_add(1);
            self.read_bytes = self.read_bytes.saturating_add((records * stride) as u64);
            self.start = Some(start);
        }
        Ok(())
    }

    fn loaded_row(&self, index: u64, stride: usize) -> &[u8] {
        let offset = (index - self.start.unwrap()) as usize * stride;
        &self.data[offset..offset + stride]
    }

    fn read_fence_hash(&mut self, run: &mut Run, index: u64, stride: usize) -> Result<u64> {
        let mut bytes = [0; HASH_BYTES];
        let offset = index * stride as u64;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            run.file
                .read_exact_at(&mut bytes, offset)
                .map_err(io_error)?;
        }
        #[cfg(not(unix))]
        {
            run.file.seek(SeekFrom::Start(offset)).map_err(io_error)?;
            run.file.read_exact(&mut bytes).map_err(io_error)?;
        }
        self.fence_reads = self.fence_reads.saturating_add(1);
        self.read_bytes = self.read_bytes.saturating_add(HASH_BYTES as u64);
        Ok(u64::from_le_bytes(bytes))
    }

    fn probe_sorted(
        &mut self,
        run: &mut Run,
        cursor: u64,
        stride: usize,
        order: StateOrder,
        key: Key<'_>,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<(u64, bool)> {
        let page_rows = self.records;
        let first_page = cursor / page_rows;
        let past = run.rows.div_ceil(page_rows);
        let mut fence_is_less = |page: &mut Self, run: &mut Run, index: u64| -> Result<bool> {
            let last_row = run.rows.min((index + 1).saturating_mul(page_rows)) - 1;
            if index > first_page + 1 && page.start != Some(index * page_rows) {
                // A distant fence can usually be ordered by hash without
                // evicting the data page needed for actual state probes.
                checkpoint()?;
                match page.read_fence_hash(run, last_row, stride)?.cmp(&key.0) {
                    Ordering::Less => return Ok(true),
                    Ordering::Greater => return Ok(false),
                    Ordering::Equal => {} // Preserve full-key order across collisions.
                }
            }
            page.load(run, last_row, stride, &mut checkpoint)?;
            let fence = record_key(page.loaded_row(last_row, stride));
            Ok(order.compare_keys(fence, key) == Ordering::Less)
        };
        let mut chosen = first_page;
        if fence_is_less(self, run, first_page)? {
            // Neighboring pages cost one read. Widely separated keys skip
            // pages by galloping over their final keys, then binary searching.
            let mut low = first_page + 1;
            let mut step = 1u64;
            let mut high = loop {
                if low == past {
                    return Ok((run.rows, false));
                }
                let next = first_page.saturating_add(step).min(past - 1);
                if !fence_is_less(self, run, next)? {
                    break next;
                }
                low = next + 1;
                step = step.saturating_mul(2);
            };
            while low < high {
                let middle = low + (high - low) / 2;
                if fence_is_less(self, run, middle)? {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            chosen = low;
        }

        let mut low = cursor.max(chosen * page_rows);
        let mut high = run.rows.min((chosen + 1).saturating_mul(page_rows));
        self.load(run, low, stride, &mut checkpoint)?;
        while low < high {
            let middle = low + (high - low) / 2;
            match order.compare_keys(record_key(self.loaded_row(middle, stride)), key) {
                Ordering::Less => low = middle + 1,
                Ordering::Greater => high = middle,
                Ordering::Equal => return Ok((middle, true)),
            }
        }
        Ok((low, false))
    }
}

struct Run {
    file: File,
    rows: u64,
    prefixes: HashPrefixes,
}

/// A negative prefix result cannot hide an exact member.
#[derive(Clone, Copy, Default)]
pub struct HashPrefixes([u64; 4]);

impl HashPrefixes {
    fn location(hash: u64) -> (usize, u64) {
        let prefix = (hash >> 56) as usize;
        (prefix / 64, 1 << (prefix % 64))
    }

    pub fn add(&mut self, hash: u64) {
        let (word, bit) = Self::location(hash);
        self.0[word] |= bit;
    }

    fn has(self, hash: u64) -> bool {
        let (word, bit) = Self::location(hash);
        self.0[word] & bit != 0
    }

    fn union(&mut self, rhs: Self) {
        for (word, other) in self.0.iter_mut().zip(rhs.0) {
            *word |= other;
        }
    }
}

struct PendingRun {
    path: PathBuf,
    file: Option<File>,
    page: Vec<u8>,
    page_bytes: usize,
    last: Vec<u8>,
    rows: u64,
}

impl PendingRun {
    fn new(path: PathBuf, page_bytes: usize, stride: usize, bytes: u64) -> Result<Self> {
        let page = buffer(page_bytes)?;
        let last = buffer(stride)?;
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(io_error)?;
        let run = Self {
            path,
            file: Some(file),
            page,
            page_bytes,
            last,
            rows: 0,
        };
        reserve_file(run.file.as_ref().unwrap(), bytes)?;
        Ok(run)
    }

    fn flush_page(&mut self) -> Result<()> {
        self.file
            .as_mut()
            .unwrap()
            .write_all(&self.page)
            .map_err(io_error)?;
        self.page.clear();
        Ok(())
    }

    fn push(&mut self, row: &[u8], order: StateOrder, byte_limit: u64) -> Result<()> {
        if self.rows != 0 {
            match order.compare_rows(&self.last, row) {
                Ordering::Equal => return Ok(()),
                Ordering::Greater => return Err("EXACT_HISTORY_INPUT_ORDER".into()),
                Ordering::Less => {}
            }
        }
        if self.rows >= byte_limit / row.len() as u64 {
            return Err("EXACT_HISTORY_DISK_LIMIT".into());
        }
        if self.page.len() == self.page_bytes {
            self.flush_page()?;
        }
        self.page.extend_from_slice(row);
        self.last.clear();
        self.last.extend_from_slice(row);
        self.rows += 1;
        Ok(())
    }

    fn publish(
        mut self,
        path: &Path,
        prefixes: HashPrefixes,
        checkpoint: impl FnOnce() -> Result<()>,
    ) -> Result<Run> {
        self.flush_page()?;
        self.file.as_ref().unwrap().sync_data().map_err(io_error)?;
        // A cancellation while the final write or sync was blocked still
        // leaves the previously committed run authoritative.
        checkpoint()?;
        fs::rename(&self.path, path).map_err(io_error)?;
        Ok(Run {
            file: self.file.take().unwrap(),
            rows: self.rows,
            prefixes,
        })
    }
}

impl Drop for PendingRun {
    fn drop(&mut self) {
        if let Some(file) = self.file.take() {
            drop(file);
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct MergeHead {
    file: BufReader<File>,
    current: Vec<u8>,
    remaining: u64,
    order: StateOrder,
}

impl MergeHead {
    fn new(file: File, rows: u64, page: usize, stride: usize, order: StateOrder) -> Result<Self> {
        let mut file = BufReader::with_capacity(page, file);
        let mut current = buffer(stride)?;
        current.resize(stride, 0);
        file.read_exact(&mut current).map_err(io_error)?;
        Ok(Self {
            file,
            current,
            remaining: rows - 1,
            order,
        })
    }
}

impl PartialEq for MergeHead {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for MergeHead {}
impl PartialOrd for MergeHead {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeHead {
    fn cmp(&self, other: &Self) -> Ordering {
        self.order.compare_rows(&other.current, &self.current)
    }
}

#[derive(Clone, Copy)]
struct InstallPlan {
    tier: usize,
    inputs: u64,
    rows: u64,
}

#[derive(Clone, Copy, Default)]
pub struct LookupWork {
    pub batches: u64,
    pub rows: u64,
    pub hits: u64,
    pub prefix_skips: u64,
    pub run_probes: u64,
    pub page_loads: u64,
    pub narrow_fence_reads: u64,
    pub file_read_bytes: u64,
}

/// One immutable sorted run per occupied row-count tier. An insertion touches
/// only the occupied tiers its run grows through. The in-memory catalog changes
/// only after the replacement is synced and published. This is job-local scratch.
pub struct DiskHistory {
    directory: PathBuf,
    order: StateOrder,
    stride: usize,
    disk_limit: u64,
    ram_limit: usize,
    page: ReadPage,
    runs: [Option<Run>; LEVELS],
    rows: u64,
    written_rows: u128,
    compaction_count: u64,
    compaction_duration: Duration,
    lookups: LookupWork,
}

impl DiskHistory {
    pub fn minimum_ram(state_bytes: usize) -> Result<usize> {
        let stride = state_bytes
            .checked_add(HASH_BYTES)
            .ok_or("EXACT_HISTORY_SIZE")?;
        // Every live merge source may need its current key, one buffered row
        // and a descriptor. Reserve the resident lookup and output pages too.
        stride
            .checked_mul(2 * LEVELS + 3)
            .and_then(|bytes| {
                bytes.checked_add(LEVELS * size_of::<MergeHead>() + size_of::<Self>())
            })
            .ok_or_else(|| "EXACT_HISTORY_SIZE".into())
    }

    pub fn new(
        directory: PathBuf,
        order: StateOrder,
        state_bytes: usize,
        ram_limit: usize,
        disk_limit: u64,
    ) -> Result<Self> {
        if state_bytes == 0
            || matches!(order, StateOrder::SignedI64LittleEndian) && state_bytes % 8 != 0
        {
            return Err("EXACT_HISTORY_STATE_WIDTH".into());
        }
        let stride = state_bytes
            .checked_add(HASH_BYTES)
            .ok_or("EXACT_HISTORY_SIZE")?;
        let floor = Self::minimum_ram(state_bytes)?;
        if ram_limit < floor {
            return Err("EXACT_HISTORY_RAM_LIMIT".into());
        }
        let page_limit = stride + (ram_limit - floor) / 4;
        let records = page_limit.min(PREFERRED_PAGE_BYTES.max(stride)) / stride;
        if records == 0 {
            return Err("EXACT_HISTORY_RAM_LIMIT".into());
        }
        let mut data = buffer(records * stride)?;
        data.resize(records * stride, 0);
        fs::create_dir(&directory).map_err(io_error)?;
        Ok(Self {
            directory,
            order,
            stride,
            disk_limit,
            ram_limit,
            page: ReadPage {
                records: records as u64,
                start: None,
                data,
                loads: 0,
                fence_reads: 0,
                read_bytes: 0,
            },
            runs: std::array::from_fn(|_| None),
            rows: 0,
            written_rows: 0,
            compaction_count: 0,
            compaction_duration: Duration::ZERO,
            lookups: LookupWork::default(),
        })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn bytes(&self) -> u64 {
        self.rows() * self.stride as u64
    }

    pub fn run_count(&self) -> usize {
        self.runs.iter().flatten().count()
    }

    pub fn rewritten_rows(&self) -> u128 {
        self.written_rows
    }

    pub fn compaction_work(&self) -> (u64, f64) {
        (
            self.compaction_count,
            self.compaction_duration.as_secs_f64(),
        )
    }

    /// Rows and probes describe batches that returned answers. Read counters
    /// include completed reads during a cancelled batch and OS-cache hits.
    pub fn lookup_work(&self) -> LookupWork {
        LookupWork {
            page_loads: self.page.loads,
            narrow_fence_reads: self.page.fence_reads,
            file_read_bytes: self.page.read_bytes,
            ..self.lookups
        }
    }

    /// Looks up caller-owned, sorted `(tag, hash, state)` rows with one
    /// bounded resident page. The caller budgets one extra byte per key.
    /// Visit each run once per batch.
    /// An I/O error or cancellation delivers no answers to the caller.
    pub fn contains_sorted<'a, Tag>(
        &mut self,
        queries: impl ExactSizeIterator<Item = (Tag, u64, &'a [u8])> + Clone,
        mut found: impl FnMut(Tag, bool),
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        checkpoint()?;
        let mut previous = None;
        for (index, (_, hash, state)) in queries.clone().enumerate() {
            if index != 0 && index % CHECKPOINT_ROWS == 0 {
                checkpoint()?;
            }
            if state.len() != self.stride - HASH_BYTES {
                return Err("EXACT_HISTORY_STATE_WIDTH".into());
            }
            let key = (hash, state);
            if previous.is_some_and(|old| self.order.compare_keys(old, key).is_gt()) {
                return Err("EXACT_HISTORY_INPUT_ORDER".into());
            }
            previous = Some(key);
        }
        let mut hits = buffer(queries.len())?;
        hits.resize(queries.len(), 0);
        let mut prefix_skips = 0u64;
        let mut run_probes = 0u64;
        for run in self.runs.iter_mut().rev().flatten() {
            self.page.start = None;
            let (mut cursor, mut hit) = (0, false);
            let mut previous = None;
            for (index, (_, hash, state)) in queries.clone().enumerate() {
                if index != 0 && index % CHECKPOINT_ROWS == 0 {
                    checkpoint()?;
                }
                if hits[index] != 0 {
                    continue;
                }
                if !run.prefixes.has(hash) {
                    prefix_skips += 1;
                    continue;
                }
                if cursor == run.rows {
                    continue;
                }
                let key = (hash, state);
                if !previous.is_some_and(|old| self.order.compare_keys(old, key).is_eq()) {
                    run_probes += 1;
                    (cursor, hit) = self.page.probe_sorted(
                        run,
                        cursor,
                        self.stride,
                        self.order,
                        key,
                        &mut checkpoint,
                    )?;
                }
                hits[index] = u8::from(hit);
                previous = Some(key);
            }
        }
        checkpoint()?;
        let rows = hits.len() as u64;
        let mut found_rows = 0u64;
        for ((tag, _, _), hit) in queries.zip(hits) {
            found_rows += u64::from(hit);
            found(tag, hit != 0);
        }
        self.lookups.batches = self.lookups.batches.saturating_add(1);
        self.lookups.rows = self.lookups.rows.saturating_add(rows);
        self.lookups.hits = self.lookups.hits.saturating_add(found_rows);
        self.lookups.prefix_skips = self.lookups.prefix_skips.saturating_add(prefix_skips);
        self.lookups.run_probes = self.lookups.run_probes.saturating_add(run_probes);
        Ok(())
    }

    fn plan_install(&self, mut rows: u64) -> Result<InstallPlan> {
        if rows == 0 {
            return Err("EXACT_HISTORY_EMPTY_RUN".into());
        }
        let mut inputs = 0;
        loop {
            let tier = rows.ilog2() as usize;
            let Some(run) = &self.runs[tier] else {
                return Ok(InstallPlan { tier, inputs, rows });
            };
            inputs |= 1u64 << tier;
            rows = rows.checked_add(run.rows).ok_or("EXACT_HISTORY_SIZE")?;
        }
    }

    /// Includes the incoming file and one replacement, or the two files
    /// needed while externally sorting this layer. Those phases do not overlap.
    pub fn peak_install_bytes(&self, rows: u64, external_sort: bool) -> Result<u64> {
        let plan = self.plan_install(rows)?;
        let stride = self.stride as u64;
        let incoming = rows.checked_mul(stride).ok_or("EXACT_HISTORY_SIZE")?;
        let install = if plan.inputs == 0 {
            incoming
        } else {
            plan.rows
                .checked_mul(stride)
                .and_then(|bytes| bytes.checked_add(incoming))
                .ok_or("EXACT_HISTORY_SIZE")?
        };
        let staging = if external_sort {
            install.max(incoming.checked_mul(2).ok_or("EXACT_HISTORY_SIZE")?)
        } else {
            install
        };
        let bound = self
            .bytes()
            .checked_add(staging)
            .ok_or("EXACT_HISTORY_SIZE")?;
        if bound > self.disk_limit {
            return Err("EXACT_HISTORY_DISK_LIMIT".into());
        }
        Ok(bound)
    }

    fn run_path(&self, tier: usize) -> PathBuf {
        self.directory.join(format!("history-{tier}.run"))
    }

    /// Install a strictly sorted layer disjoint from all older layers.
    /// The layer file and its hash-prefix summary are formed by the same
    /// bounded sort. It stays caller-owned if a compaction is required.
    pub fn install_sorted_layer(
        &mut self,
        path: &Path,
        rows: u64,
        mut prefixes: HashPrefixes,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let plan = self.plan_install(rows)?;
        self.peak_install_bytes(rows, false)?;
        let totals = self.rows.checked_add(rows).ok_or("EXACT_HISTORY_SIZE")?;
        let incoming = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(io_error)?;
        if incoming.metadata().map_err(io_error)?.len() != rows * self.stride as u64 {
            return Err("EXACT_HISTORY_INPUT_SIZE".into());
        }
        let target = self.run_path(plan.tier);
        checkpoint()?;
        let replacement = if plan.inputs == 0 {
            incoming.sync_data().map_err(io_error)?;
            checkpoint()?;
            fs::rename(path, &target).map_err(io_error)?;
            Run {
                file: incoming,
                rows,
                prefixes,
            }
        } else {
            let started = Instant::now();
            let sources = plan.inputs.count_ones() as usize + 1;
            let page_bytes = self.page.data.len();
            let fixed = size_of::<Self>()
                + 2 * page_bytes
                + self.stride
                + sources * (self.stride + size_of::<MergeHead>());
            let available = (self.ram_limit - fixed) / sources;
            let read_page =
                available.min(PREFERRED_PAGE_BYTES.max(self.stride)) / self.stride * self.stride;
            let limit = plan.rows * self.stride as u64;
            let mut writer =
                PendingRun::new(self.directory.join(STAGING), page_bytes, self.stride, limit)?;
            checkpoint()?;
            let mut heap = BinaryHeap::with_capacity(sources);
            heap.push(MergeHead::new(
                incoming,
                rows,
                read_page,
                self.stride,
                self.order,
            )?);
            for (tier, run) in self.runs.iter().enumerate() {
                if plan.inputs & (1 << tier) != 0 {
                    checkpoint()?;
                    let run = run.as_ref().ok_or("EXACT_HISTORY_RUN_MISSING")?;
                    let file = File::open(self.run_path(tier)).map_err(io_error)?;
                    heap.push(MergeHead::new(
                        file,
                        run.rows,
                        read_page,
                        self.stride,
                        self.order,
                    )?);
                    prefixes.union(run.prefixes);
                }
            }
            while let Some(mut head) = heap.pop() {
                if writer.rows % CHECKPOINT_ROWS as u64 == 0 {
                    checkpoint()?;
                }
                writer.push(&head.current, self.order, limit)?;
                if head.remaining != 0 {
                    head.file.read_exact(&mut head.current).map_err(io_error)?;
                    head.remaining -= 1;
                    heap.push(head);
                }
            }
            if writer.rows != plan.rows {
                return Err("EXACT_HISTORY_DUPLICATE_LAYER_STATE".into());
            }
            let run = writer.publish(&target, prefixes, checkpoint)?;
            self.written_rows += u128::from(plan.rows);
            self.compaction_count = self.compaction_count.saturating_add(1);
            self.compaction_duration = self.compaction_duration.saturating_add(started.elapsed());
            run
        };
        self.runs[plan.tier] = Some(replacement);
        self.rows = totals;
        self.page.start = None;
        let mut cleanup = Ok(());
        for tier in 0..LEVELS {
            if plan.inputs & (1 << tier) != 0 {
                drop(self.runs[tier].take());
                if let Err(error) = fs::remove_file(self.run_path(tier)) {
                    cleanup = Err(io_error(error));
                }
            }
        }
        cleanup
    }
}

impl Drop for DiskHistory {
    fn drop(&mut self) {
        for tier in 0..LEVELS {
            drop(self.runs[tier].take());
            let _ = fs::remove_file(self.run_path(tier));
        }
        let _ = fs::remove_file(self.directory.join(STAGING));
        let _ = fs::remove_dir(&self.directory);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn index(name: &str, disk_bytes: u64) -> DiskHistory {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mgbfs-history-{name}-{}-{nonce}",
            std::process::id()
        ));
        let ram = DiskHistory::minimum_ram(8).unwrap() + 192; // Four rows per lookup page.
        DiskHistory::new(dir, StateOrder::SignedI64LittleEndian, 8, ram, disk_bytes).unwrap()
    }

    fn install(
        disk: &mut DiskHistory,
        rows: &[(u64, i64)],
        checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let path = disk.directory.join("test-layer");
        let mut file = File::create(&path).unwrap();
        let mut prefixes = HashPrefixes::default();
        for &(hash, value) in rows {
            file.write_all(&hash.to_le_bytes()).unwrap();
            file.write_all(&value.to_le_bytes()).unwrap();
            prefixes.add(hash);
        }
        drop(file);
        let result = disk.install_sorted_layer(&path, rows.len() as u64, prefixes, checkpoint);
        if path.exists() {
            fs::remove_file(path).unwrap();
        }
        result
    }

    fn has(disk: &mut DiskHistory, hash: u64, value: i64) -> bool {
        let bytes = value.to_le_bytes();
        let mut hit = false;
        disk.contains_sorted(
            std::iter::once(((), hash, bytes.as_slice())),
            |_, found| hit = found,
            || Ok(()),
        )
        .unwrap();
        hit
    }

    #[test]
    fn compaction_keeps_exact_collisions_and_old_tiers_on_cancel() {
        let mut disk = index("compact", 128);
        let far = 5u64 << 56;
        install(&mut disk, &[(7, -9), (7, 511)], || Ok(())).unwrap();
        // Different size classes imply an atomic move and zero index rewrites.
        install(&mut disk, &[(far, -9)], || Ok(())).unwrap();
        assert_eq!(
            (disk.rows(), disk.run_count(), disk.rewritten_rows()),
            (3, 2, 0)
        );
        assert!(has(&mut disk, 7, -9));
        assert!(has(&mut disk, far, -9));
        assert!(!has(&mut disk, 7, -1));

        // Both lower tiers participate. The old 48 bytes, the new 16-byte
        // layer and the 64-byte output coexist. Cancel after the final sync.
        assert_eq!(disk.peak_install_bytes(1, false).unwrap(), 128);
        let staged = disk.directory.join(STAGING);
        assert_eq!(
            install(&mut disk, &[(7, -1)], || {
                if fs::metadata(&staged).is_ok_and(|meta| meta.len() == 64) {
                    Err("stopped".into())
                } else {
                    Ok(())
                }
            })
            .unwrap_err(),
            "stopped"
        );
        assert_eq!(
            (disk.rows(), disk.run_count(), disk.rewritten_rows()),
            (3, 2, 0)
        );
        assert!(!has(&mut disk, 7, -1));
        assert!(has(&mut disk, far, -9));

        install(&mut disk, &[(7, -1)], || Ok(())).unwrap();
        assert_eq!(
            (disk.rows(), disk.run_count(), disk.rewritten_rows()),
            (4, 1, 4)
        );
        assert_eq!(
            disk.peak_install_bytes(4, false).unwrap_err(),
            "EXACT_HISTORY_DISK_LIMIT"
        );
        assert!(has(&mut disk, 7, -1));
        assert!(has(&mut disk, 7, 511));
        let directory = disk.directory.clone();
        drop(disk);
        assert!(!directory.exists());
    }

    #[test]
    fn sorted_queries_cross_pages_and_reuse_duplicate_answers_across_runs() {
        let mut history = index("lookup", 2048);
        let rows: Vec<_> = (0i64..32).map(|i| (7, 4 * i - 40)).collect();
        install(&mut history, &rows, || Ok(())).unwrap();
        install(&mut history, &[(9, -5)], || Ok(())).unwrap();

        let probes = [
            (3, 6, 0i64, false),
            (4, 7, -40, true),
            (1, 7, -40, true),
            (7, 7, -39, false),
            (5, 7, -36, true),
            (9, 7, 0, true),
            (2, 7, 82, false),
            (0, 7, 84, true),
            (6, 8, 0, false),
            (8, 9, -5, true),
            (10, 10, 0, false),
        ];
        let states = probes.map(|(_, _, value, _)| value.to_le_bytes());
        let queries = probes
            .iter()
            .zip(&states)
            .map(|(&(tag, hash, _, _), state)| (tag, hash, state.as_slice()));
        let mut observed = Vec::new();
        history
            .contains_sorted(queries, |tag, hit| observed.push((tag, hit)), || Ok(()))
            .unwrap();
        assert_eq!(observed, probes.map(|(tag, _, _, hit)| (tag, hit)));

        let first = history.lookup_work();
        let mut checkpoints = 0;
        let mut hits = 0;
        history
            .contains_sorted(
                (0..64).map(|tag| (tag, 7, states[1].as_slice())),
                |_, hit| hits += usize::from(hit),
                || {
                    checkpoints += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(hits, 64);
        assert_eq!(checkpoints, 3); // Start, one page read in the large run, completion.
        let second = history.lookup_work();
        assert_eq!((second.batches, second.rows, second.hits), (2, 75, 70));
        assert_eq!(second.run_probes - first.run_probes, 1);
        assert_eq!(second.page_loads - first.page_loads, 1);
        assert_eq!(second.file_read_bytes - first.file_read_bytes, 64);

        assert_eq!(
            history
                .contains_sorted(
                    [((), 7, states[3].as_slice()), ((), 7, states[1].as_slice())].into_iter(),
                    |_, _| panic!("Invalid batches must not publish answers."),
                    || Ok(()),
                )
                .unwrap_err(),
            "EXACT_HISTORY_INPUT_ORDER"
        );
    }

    #[test]
    fn sparse_queries_use_narrow_fences_and_preserve_exact_collisions() {
        let mut history = index("sparse-fences", 4096);
        let mut rows: Vec<_> = (0..256).map(|i| (i as u64, i as i64)).collect();
        rows[130] = (131, -2);
        rows[131] = (131, 1); // Final row of the distant page targeted by the gallop.
        install(&mut history, &rows, || Ok(())).unwrap();

        let probes = [
            (0, 0i64, true),
            (131, -2, true),
            (131, -1, false),
            (131, 1, true),
            (131, 2, false),
            (132, 132, true),
        ];
        let states = probes.map(|(_, value, _)| value.to_le_bytes());
        let queries = probes
            .iter()
            .zip(&states)
            .enumerate()
            .map(|(index, (&(hash, _, _), state))| (index, hash, state.as_slice()));
        let mut observed = [false; 6];
        history
            .contains_sorted(queries, |index, hit| observed[index] = hit, || Ok(()))
            .unwrap();
        assert_eq!(observed, probes.map(|(_, _, hit)| hit));
        let work = history.lookup_work();
        assert_eq!(work.page_loads, 4); // Cursor, neighbor, exact collision, next page.
        assert!(work.narrow_fence_reads > 0);
        assert_eq!(work.file_read_bytes, 4 * 64 + work.narrow_fence_reads * 8);
    }
}
