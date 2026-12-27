//! Measurements shared by compact delivery and duplicate filtering.
//!
//! Both consumers observe the same ordered sender. A tile is complete
//! after delivery AND its last local TX. The normal progress callbacks
//! supply that event. No stream query, fence, poll or replay is added.
//! No peer receive time or layer makespan can be inferred from it.

use std::collections::VecDeque;
use std::time::Instant;

pub(crate) type PacketId = (u64, u64);

// Identifies these local observations in SEGMENT_LAYER_STATS and
// SEGMENT_PACKET_TIMING. Epoch is a packet identifier, not necessarily
// the graph depth. Never join observations on epoch alone.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub(crate) struct SourcePhase {
    pub(crate) rank: u32,
    pub(crate) world: u32,
    pub(crate) shards: u32,
    pub(crate) source_depth: u64,
    pub(crate) depth: u64,
    pub(crate) epoch: u64,
    pub(crate) batch: u32,
    pub(crate) begin: u64,
    pub(crate) end: u64,
    pub(crate) shard: usize,
    pub(crate) segment: usize,
    pub(crate) bank: u32,
    pub(crate) borrowed: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Stamp {
    pub(crate) start: Instant,
    pub(crate) issue: u64,
}

struct Pending<W> {
    stamp: Stamp,
    work: W,
    // No packet, a synchronous send or an already retired packet.
    last: Option<PacketId>,
    finished: Instant,
}

pub(crate) struct Sample<W> {
    pub(crate) work: W,
    pub(crate) elapsed: u64,
    pub(crate) service: u64,
}

#[derive(Default)]
pub(crate) struct Window<W> {
    pending: VecDeque<Pending<W>>,
    prior: Option<Instant>,
    pub(crate) lag: u64,
    pub(crate) samples: Vec<Sample<W>>,
}

pub(crate) fn nanos(start: Instant, end: Instant) -> u64 {
    end.saturating_duration_since(start)
        .as_nanos()
        .min(u128::from(u64::MAX)) as u64
}

impl<W> Window<W> {
    pub(crate) fn delivered(&mut self, stamp: Stamp, work: W, last: Option<PacketId>, at: Instant) {
        self.pending.push_back(Pending {
            stamp,
            work,
            last,
            finished: at,
        });
    }

    pub(crate) fn retired(&mut self, id: PacketId) -> Option<Instant> {
        // The carousel cannot retire a later tile's tail first. Unrelated
        // packets and callbacks from a discarded range need no clock read.
        let row = self.pending.front_mut()?;
        if row.last != Some(id) {
            return None;
        }
        let at = Instant::now();
        row.last = None;
        row.finished = at;
        Some(at)
    }

    pub(crate) fn collect(&mut self, issued: u64) -> Option<u64> {
        let mut count = 0;
        while self.pending.front().is_some_and(|row| row.last.is_none()) {
            let row = self.pending.pop_front().unwrap();
            let elapsed = nanos(row.stamp.start, row.finished);
            let from = self
                .prior
                .map_or(row.stamp.start, |prev| prev.max(row.stamp.start));
            let service = nanos(from, row.finished);
            // A fully hidden or out-of-order completion supplies no
            // identifiable service interval. Do not record a zero price.
            if service == 0 || elapsed == 0 {
                self.pending.clear();
                self.samples.clear();
                return None;
            }
            self.prior = Some(row.finished);
            self.lag = self.lag.max(issued.saturating_sub(row.stamp.issue));
            self.samples.push(Sample {
                work: row.work,
                elapsed,
                service,
            });
            count += 1;
        }
        Some(count)
    }

    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

// The physical producer compares unfiltered inputs with different
// row counts per queue. Require the same nonempty physical queues
// and exact packet boundaries by destination. Each queue is nonempty
// and unsplit, and queue IDs encode the physical peer and shard.
#[derive(Default)]
pub(crate) struct Traffic {
    queues: Vec<(u32, u32)>,
    packet_ends: Vec<u32>,
}

impl Traffic {
    pub(crate) fn capture(packet_ends: &[u32], spans: impl Iterator<Item = (u32, u32)>) -> Self {
        Self {
            queues: spans.collect(),
            packet_ends: packet_ends.to_vec(),
        }
    }

    pub(crate) fn matches(&self, packet_ends: &[u32], queues: impl Iterator<Item = u32>) -> bool {
        self.packet_ends == packet_ends && self.queues.iter().map(|x| x.0).eq(queues)
    }

    pub(crate) fn same_phase(&self, other: &Self) -> bool {
        self.matches(&other.packet_ends, other.queues.iter().map(|x| x.0))
    }

    // Conditional sensitivity under nonnegative fixed and per-queue
    // marginal costs, not a bound under arbitrary congestion. Floor at
    // integral ns. A lighter input can only reduce the credited time.
    fn scaled_ns(&self, ns: u64, other: &Self) -> u64 {
        self.queues
            .iter()
            .zip(&other.queues)
            .fold(ns, |least, (a, b)| {
                if b.1 >= a.1 {
                    return least;
                }
                least.min((u128::from(ns) * u128::from(b.1) / u128::from(a.1)) as u64)
            })
    }
}

impl Sample<Traffic> {
    pub(crate) fn wins_over(&self, control: &Self, review_ns: u64) -> bool {
        let scaled = |ns| control.work.scaled_ns(ns, &self.work);
        self.work.same_phase(&control.work)
            && self.service.saturating_add(review_ns) < scaled(control.service)
            && self.elapsed.saturating_add(review_ns) < scaled(control.elapsed)
    }

    // Require a common ordering for the two metrics before buying a
    // comparison. Otherwise no outcome on this empirical support can
    // pass the actual decision. Opposite-order loss can exceed the
    // smaller joint gain, especially with a different queue mix.
    pub(crate) fn support(a: &Self, b: &Self) -> ([u64; 2], u64) {
        let (fast, slow) = if a.service < b.service {
            (a, b)
        } else {
            (b, a)
        };
        let adjusted = |ns| slow.work.scaled_ns(ns, &fast.work);
        let reverse = |ns| fast.work.scaled_ns(ns, &slow.work);
        let gain = adjusted(slow.service)
            .saturating_sub(fast.service)
            .min(adjusted(slow.elapsed).saturating_sub(fast.elapsed));
        let loss = slow
            .service
            .saturating_sub(reverse(fast.service))
            .max(slow.elapsed.saturating_sub(reverse(fast.elapsed)));
        ([fast.service, fast.service.saturating_add(gain)], loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn row(elapsed: u64, service: u64, final_queue: u32, counts: [u32; 2]) -> Sample<Traffic> {
        Sample {
            elapsed,
            service,
            work: Traffic::capture(
                &[final_queue],
                counts.into_iter().enumerate().map(|(k, n)| (k as u32, n)),
            ),
        }
    }

    #[test]
    fn source_timing_rejects_hidden_tx_and_a_cheaper_queue_mix() {
        let control = row(100, 75, 1, [20, 20]);
        assert!(!row(110, 50, 1, [20, 20]).wins_over(&control, 0));
        assert!(!row(90, 80, 1, [20, 20]).wins_over(&control, 0));
        assert!(!row(60, 50, 1, [30, 10]).wins_over(&control, 0));
        assert!(!row(60, 50, 2, [20, 20]).wins_over(&control, 0));
        assert!(row(60, 50, 1, [20, 20]).wins_over(&control, 0));
        assert!(!row(60, 50, 1, [20, 20]).wins_over(&control, 25));
        assert_eq!(
            Sample::support(&control, &row(110, 50, 1, [20, 20])).0,
            [50, 50]
        );
        assert_eq!(
            Sample::support(&control, &row(60, 50, 1, [20, 20])),
            ([50, 75], 40)
        );
        let split = Traffic::capture(&[0, 2], [(0, 1), (1, 2), (2, 3)].into_iter());
        assert!(!split.matches(&[1, 2], [0, 1, 2].into_iter()));
        assert!(split.matches(&[0, 2], [0, 1, 2].into_iter()));
        assert_eq!(
            Sample::support(&control, &row(60, 50, 1, [30, 10])).0,
            [50, 50]
        );
    }

    #[test]
    fn source_timing_counts_overlapping_work_and_issue_lag_once() {
        let mut w = Window::default();
        let start = Instant::now();
        let at = |n| start + Duration::from_nanos(n);
        w.delivered(Stamp { start, issue: 1 }, (), None, at(100));
        w.delivered(
            Stamp {
                start: at(40),
                issue: 2,
            },
            (),
            None,
            at(120),
        );
        assert_eq!(w.collect(3), Some(2));
        assert_eq!(w.lag, 2);
        assert_eq!((w.samples[1].elapsed, w.samples[1].service), (80, 20));
        w.delivered(
            Stamp {
                start: at(50),
                issue: 3,
            },
            (),
            None,
            at(110),
        );
        assert_eq!(w.collect(3), None);
        assert!(w.samples.is_empty());
    }
}
