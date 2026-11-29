use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use mgbfs_core::Result;

use super::TransitionSpool;

/// The caller submits a buffer only after CUDA has stopped writing to it.
/// Until the caller reclaims it, the writer owns the buffer and its credit.
pub(crate) struct TransitionWriter<T> {
    input: Option<SyncSender<T>>,
    output: Receiver<T>,
    worker: Option<JoinHandle<TransitionSpool>>,
    failure: Arc<OnceLock<String>>,
    slots: usize,
    outstanding: usize,
}

impl<T: Send + 'static> TransitionWriter<T> {
    pub(crate) fn new(
        spool: TransitionSpool,
        slots: usize,
        mut write: impl FnMut(&mut TransitionSpool, &mut T) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        if slots == 0 {
            return Err("PATH_LINEAGE_WRITER_SLOTS".into());
        }
        let (input, ready) = mpsc::sync_channel::<T>(slots);
        let (done, output) = mpsc::sync_channel(slots);
        let failure = Arc::new(OnceLock::new());
        let worker_failure = Arc::clone(&failure);
        let worker = thread::Builder::new()
            .name("mgbfs-csr-writer".into())
            .spawn(move || {
                let mut spool = spool;
                for mut item in ready {
                    if worker_failure.get().is_none() {
                        if let Err(error) = write(&mut spool, &mut item) {
                            let _ = worker_failure.set(error);
                        }
                    }
                    if done.send(item).is_err() {
                        break;
                    }
                }
                spool
            })
            .map_err(|error| format!("PATH_LINEAGE_WRITER_START: {error}"))?;
        Ok(Self {
            input: Some(input),
            output,
            worker: Some(worker),
            failure,
            slots,
            outstanding: 0,
        })
    }

    /// A submission that fails retains ownership of the unchanged item.
    pub(crate) fn submit(&mut self, item: T) -> std::result::Result<(), (String, T)> {
        if let Some(error) = self.failure() {
            return Err((error, item));
        }
        if self.outstanding == self.slots {
            return Err(("PATH_LINEAGE_WRITER_FULL".into(), item));
        }
        let input = self.input.as_ref().expect("live writer has an input");
        match input.try_send(item) {
            Ok(()) => {
                self.outstanding += 1;
                Ok(())
            }
            Err(TrySendError::Full(item)) => Err(("PATH_LINEAGE_WRITER_FULL".into(), item)),
            Err(TrySendError::Disconnected(item)) => {
                Err(("PATH_LINEAGE_WRITER_DISCONNECTED".into(), item))
            }
        }
    }

    pub(crate) fn failure(&self) -> Option<String> {
        self.failure.get().cloned()
    }

    pub(crate) fn discard(&mut self) {
        let _ = self.failure.set("PATH_LINEAGE_WRITER_ABANDONED".into());
    }

    pub(crate) fn try_reclaim(&mut self) -> Option<T> {
        match self.output.try_recv() {
            Ok(item) => {
                self.outstanding -= 1;
                Some(item)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                let _ = self.failure.set("PATH_LINEAGE_WRITER_DISCONNECTED".into());
                None
            }
        }
    }

    pub(crate) fn reclaim_timeout(&mut self, timeout: Duration) -> Option<T> {
        if self.outstanding == 0 {
            return None;
        }
        match self.output.recv_timeout(timeout) {
            Ok(item) => {
                self.outstanding -= 1;
                Some(item)
            }
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => {
                let _ = self.failure.set("PATH_LINEAGE_WRITER_DISCONNECTED".into());
                None
            }
        }
    }

    pub(crate) fn finish(
        mut self,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<(TransitionSpool, Option<String>, Vec<T>)> {
        drop(self.input.take());
        let mut returned = Vec::with_capacity(self.outstanding);
        loop {
            if self.failure.get().is_none() {
                if let Err(error) = checkpoint() {
                    let _ = self.failure.set(error);
                }
            }
            if self.outstanding == 0 {
                break;
            }
            match self.output.recv_timeout(Duration::from_millis(1)) {
                Ok(item) => {
                    self.outstanding -= 1;
                    returned.push(item);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        // Every credit remains owned until its write returns. A stop skips
        // queued writes, while an active filesystem call must still finish.
        let worker = self.worker.take().expect("live writer has a worker");
        let spool = worker
            .join()
            .map_err(|_| "PATH_LINEAGE_WRITER_PANIC".to_owned())?;
        if self.outstanding != 0 {
            return Err("PATH_LINEAGE_WRITER_LOST_CREDIT".into());
        }
        Ok((spool, self.failure.get().cloned(), returned))
    }
}

impl<T> Drop for TransitionWriter<T> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = self.failure.set("PATH_LINEAGE_WRITER_ABANDONED".into());
            drop(self.input.take());
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::path_csr::Transition;

    #[test]
    fn preserves_fifo_credits_and_returns_buffers_after_spool_failure() {
        let directory =
            std::env::temp_dir().join(format!("mgbfs-csr-writer-{}", std::process::id()));
        let spool = TransitionSpool::new(directory.clone(), 1024).unwrap();
        let (resume, paused) = mpsc::channel();
        let mut writer = TransitionWriter::new(spool, 3, move |spool, item| match *item {
            1 => {
                paused.recv_timeout(Duration::from_secs(5)).unwrap();
                spool.add(&mut [Transition {
                    child: 0,
                    parent_rank: 0,
                    parent: 0,
                    generator: 5,
                }])?;
                *item = 11;
                Ok(())
            }
            2 => Err("LINEAGE_LIMIT".into()),
            _ => panic!("write after first failure"),
        })
        .unwrap();
        assert!(writer.try_reclaim().is_none());
        for item in 1..=3 {
            writer.submit(item).unwrap();
        }
        assert_eq!(
            writer.submit(4),
            Err(("PATH_LINEAGE_WRITER_FULL".into(), 4))
        );
        resume.send(()).unwrap();
        assert_eq!(writer.reclaim_timeout(Duration::from_secs(5)), Some(11));
        let (spool, failure, returned) = writer.finish(|| Ok(())).unwrap();
        assert_eq!(failure.as_deref(), Some("LINEAGE_LIMIT"));
        assert_eq!(returned, [2, 3]);
        assert_eq!(spool.pending.len(), 1);
        drop(spool);
        assert!(!directory.exists());
    }

    #[test]
    fn cancellation_during_finish_skips_queued_writes_and_returns_owned_credits() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        let directory =
            std::env::temp_dir().join(format!("mgbfs-csr-writer-stop-{}", std::process::id()));
        let spool = TransitionSpool::new(directory.clone(), 1024).unwrap();
        let (writing, active) = mpsc::channel();
        let (release, disk) = mpsc::channel();
        let mut writer = TransitionWriter::new(spool, 2, move |_, item| {
            assert_eq!(*item, 1, "queued write started after cancellation");
            writing.send(()).unwrap();
            disk.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(())
        })
        .unwrap();
        writer.submit(1).unwrap();
        writer.submit(2).unwrap();
        active.recv_timeout(Duration::from_secs(5)).unwrap();

        let failure = Arc::clone(&writer.failure);
        let stop = Arc::new(AtomicBool::new(false));
        let running = Arc::clone(&stop);
        let (entered, draining) = mpsc::channel();
        let finishing = thread::spawn(move || {
            let mut entered = Some(entered);
            writer.finish(|| {
                if let Some(entered) = entered.take() {
                    entered.send(()).unwrap();
                }
                if running.load(Ordering::Acquire) {
                    Err("TIME_LIMIT".into())
                } else {
                    Ok(())
                }
            })
        });
        draining.recv_timeout(Duration::from_secs(5)).unwrap();
        stop.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(3);
        while failure.get().is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(failure.get().map(String::as_str), Some("TIME_LIMIT"));
        assert!(!finishing.is_finished());

        release.send(()).unwrap();
        let (spool, failure, returned) = finishing.join().unwrap().unwrap();
        assert_eq!(failure.as_deref(), Some("TIME_LIMIT"));
        assert_eq!(returned, [1, 2]);
        drop(spool);
        assert!(!directory.exists());
    }
}
