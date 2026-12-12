//! Certified cyclic component coordinates. No reachability claim is made for
//! the Cartesian product when an action couples several components.

#[derive(Clone, Debug)]
pub(super) struct CyclicPhase {
    seed: Vec<i64>,
    period: usize,
}

impl CyclicPhase {
    pub(super) fn compile(
        block: &[u32],
        start: &[i64],
        generators: &[Vec<u32>],
    ) -> Option<(Vec<u32>, Self)> {
        if block.len() < 3 {
            return None;
        }
        let (order, phase) = Self::candidate(block, start, generators)?;
        for move_ in generators {
            let shift = order
                .iter()
                .position(|&position| position == move_[order[0] as usize])?;
            if order
                .iter()
                .enumerate()
                .any(|(i, &position)| move_[position as usize] != order[(i + shift) % order.len()])
            {
                return None;
            }
        }
        Some((order, phase))
    }

    /// Recover only a candidate cyclic order. Callers must certify every
    /// original action on its complete physical phase domain before using it.
    pub(super) fn candidate(
        block: &[u32],
        start: &[i64],
        generators: &[Vec<u32>],
    ) -> Option<(Vec<u32>, Self)> {
        if block.len() < 2 {
            return None;
        }
        let origin = block[0];
        let cycle = |sources: &[u32]| {
            let mut order = vec![origin];
            loop {
                let next = *sources.get(*order.last()? as usize)?;
                if next == origin {
                    return Some(order);
                }
                if order.len() == block.len() || !block.contains(&next) || order.contains(&next) {
                    return None;
                }
                order.push(next);
            }
        };
        let mut order = generators
            .iter()
            .find_map(|move_| cycle(move_).filter(|positions| positions.len() == block.len()));
        if order.is_none() {
            // Recover a full rotation from coprime prime-power rotations. This
            // is only a candidate: all original actions are certified below.
            let mut remaining = block.len();
            let mut prime = 2;
            let mut prime_powers = Vec::new();
            while prime <= remaining {
                let mut power = 1;
                while remaining % prime == 0 {
                    power *= prime;
                    remaining /= prime;
                }
                if power > 1 {
                    prime_powers.push(power);
                }
                prime += 1;
            }
            let mut composed: Vec<_> = (0..start.len() as u32).collect();
            for power in prime_powers {
                let (move_, exponent) = generators.iter().find_map(|move_| {
                    let length = cycle(move_)?.len();
                    (length % power == 0).then_some((move_, length / power))
                })?;
                for _ in 0..exponent {
                    for position in block {
                        composed[*position as usize] = move_[composed[*position as usize] as usize];
                    }
                }
            }
            order = cycle(&composed).filter(|positions| positions.len() == block.len());
        }
        let order = order?;
        let seed: Vec<_> = order
            .iter()
            .map(|&position| start[position as usize])
            .collect();
        let period = (1..=seed.len()).find(|&shift| {
            seed.iter()
                .enumerate()
                .all(|(i, value)| *value == seed[(i + shift) % seed.len()])
        })?;
        Some((order, Self { seed, period }))
    }

    pub(super) fn size(&self) -> u64 {
        self.period as u64
    }

    pub(super) fn seed(&self) -> &[i64] {
        &self.seed
    }

    pub(super) fn rank(&self, values: &[i64]) -> Result<u64, &'static str> {
        if values.len() != self.seed.len() {
            return Err("BITMAP_STATE_LENGTH");
        }
        (0..self.period)
            .find(|&phase| {
                values
                    .iter()
                    .enumerate()
                    .all(|(i, value)| *value == self.seed[(i + phase) % self.seed.len()])
            })
            .map(|phase| phase as u64)
            .ok_or("BITMAP_STATE_OUTSIDE_CYCLIC_PHASE")
    }

    pub(super) fn unrank(&self, rank: u64) -> Result<Vec<i64>, &'static str> {
        if rank >= self.size() {
            return Err("BITMAP_RANK_RANGE");
        }
        Ok((0..self.seed.len())
            .map(|i| self.seed[(i + rank as usize) % self.seed.len()])
            .collect())
    }
}
