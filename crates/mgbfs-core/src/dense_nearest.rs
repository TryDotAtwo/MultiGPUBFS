//! Forward nearest on inverse-closed permutation actions. This is an owner
//! protocol, not a traversal. Never use it to enumerate window words.
use crate::graph_definition::{GraphAction, GraphDefinitionV2};
use crate::Result;

/// Two bit planes aligned with a 64-position owner frontier word.
/// Zero is unseen. The root is marked at depth zero, just like any layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthWord([u64; 2]);

pub fn depth_code(depth: u64) -> u8 {
    1 + (depth % 3) as u8
}

impl DepthWord {
    /// Apply only to a committed fresh frontier. A repeated bit is a bug
    /// even when both depths have the same residue.
    pub fn commit(&mut self, fresh: u64, depth: u64) -> Result<()> {
        if fresh & (self.0[0] | self.0[1]) != 0 {
            return Err("DENSE_NEAREST_REPEATED_CLAIM".into());
        }
        let code = depth_code(depth);
        for (i, plane) in self.0.iter_mut().enumerate() {
            if code & (1 << i) != 0 {
                *plane |= fresh;
            }
        }
        Ok(())
    }

    pub fn read(&self, bit: u32) -> Result<u8> {
        if bit >= 64 {
            return Err("DENSE_NEAREST_BIT_RANGE".into());
        }
        Ok(((self.0[0] >> bit) & 1) as u8 | (((self.0[1] >> bit) & 1) as u8) << 1)
    }
}

pub struct ForwardCertificate<'a> {
    graph: &'a GraphDefinitionV2,
    inverse: Vec<Vec<u32>>,
}

impl<'a> ForwardCertificate<'a> {
    pub fn compile(graph: &'a GraphDefinitionV2) -> Result<Self> {
        if !matches!(&graph.action, GraphAction::Permutation { .. }) || !graph.inverse_closed()? {
            return Err("DENSE_NEAREST_REQUIRES_SYMMETRIC_PERMUTATION".into());
        }
        let reverse = graph.reversed_for_paths(std::slice::from_ref(&graph.start))?;
        let GraphAction::Permutation { generators, .. } = reverse.action else {
            return Err("DENSE_NEAREST_REVERSE_ACTION".into());
        };
        Ok(Self {
            graph,
            inverse: generators,
        })
    }

    /// The caller must supply the target from the FIRST globally committed
    /// matching frontier and its exact depth. Residues alone do not prove
    /// minimality. Query all owners against that same frozen generation,
    /// using the plan's exact rank and logical-to-physical owner map. Return
    /// codes in request order, including duplicates. Missing replies, stale
    /// epochs and cancellation must be errors, not unseen codes.
    pub fn trace(
        &self,
        target: &[i64],
        first_hit_depth: u64,
        mut query: impl FnMut(&[Vec<i64>]) -> Result<Vec<u8>>,
    ) -> Result<Vec<usize>> {
        if target.len() != self.graph.start.len() {
            return Err("DENSE_NEAREST_TARGET_WIDTH".into());
        }
        let mut state = target.to_vec();
        let mut labels = Vec::new();
        let mut candidates = vec![vec![0; state.len()]; self.inverse.len()];
        for depth in (1..=first_hit_depth).rev() {
            if state == self.graph.start {
                return Err("DENSE_NEAREST_PREMATURE_ROOT".into());
            }
            for (candidate, inverse) in candidates.iter_mut().zip(&self.inverse) {
                for (slot, &index) in candidate.iter_mut().zip(inverse) {
                    *slot = state[index as usize];
                }
            }
            let replies = query(&candidates)?;
            if replies.len() != candidates.len() || replies.iter().any(|&code| code > 3) {
                return Err("DENSE_NEAREST_BAD_OWNER_REPLY".into());
            }
            // For an incoming edge x -> y, distance(x) >= depth - 1.
            // The certified reverse edge gives distance(x) <= depth + 1.
            // Those three depths have distinct residues, loops included.
            let label = replies
                .iter()
                .position(|&code| code == depth_code(depth - 1))
                .ok_or("DENSE_NEAREST_MISSING_PREDECESSOR")?;
            state.copy_from_slice(&candidates[label]);
            labels.push(label);
        }
        if state != self.graph.start {
            return Err("DENSE_NEAREST_WRONG_ROOT".into());
        }
        labels.reverse();
        // Replay original gather actions, never the inverse or owner codec.
        for &label in &labels {
            state = self.graph.successor(&state, label)?;
        }
        if state != target {
            return Err("DENSE_NEAREST_WORD_MISMATCH".into());
        }
        Ok(labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cycle() -> GraphDefinitionV2 {
        let left = vec![1, 2, 3, 4, 5, 6, 7, 8, 0];
        GraphDefinitionV2 {
            schema: 2,
            name: "cycle".into(),
            generator_names: ["left", "copy", "loop", "right"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            start: vec![-1, 0, 0, 0, 0, 0, 0, 0, 0],
            expected_max_unique_states: None,
            action: GraphAction::Permutation {
                degree: 9,
                generators: vec![
                    left.clone(),
                    left,
                    (0..9).collect(),
                    vec![8, 0, 1, 2, 3, 4, 5, 6, 7],
                ],
            },
        }
    }

    #[test]
    fn committed_prefix_recovers_each_target_across_wrap_and_owner_boundaries() {
        let graph = cycle();
        let proof = ForwardCertificate::compile(&graph).unwrap();
        let mut owners = [DepthWord::default(); 2];
        let address = |state: &[i64]| {
            let rank = state.iter().position(|&x| x == -1).unwrap();
            (1 - rank % 2, 63 - (rank / 2) as u32)
        };
        for (depth, layer) in graph.exact_layers(9).unwrap().iter().enumerate() {
            for state in layer {
                let (owner, bit) = address(state);
                owners[owner].commit(1 << bit, depth as u64).unwrap();
            }
            for target in layer {
                let word = proof
                    .trace(target, depth as u64, |queries| {
                        queries
                            .iter()
                            .map(|state| {
                                let (owner, bit) = address(state);
                                owners[owner].read(bit)
                            })
                            .collect()
                    })
                    .unwrap();
                assert_eq!(word.len(), depth);
                assert!(word.iter().all(|&label| label == 0 || label == 3));
            }
        }
    }

    #[test]
    fn reject_missing_inverse_corrupt_replies_and_double_commit() {
        let mut graph = cycle();
        let proof = ForwardCertificate::compile(&graph).unwrap();
        let target = graph.successor(&graph.start, 0).unwrap();
        for reply in [vec![], vec![0; 4], vec![4; 4], vec![0, 0, 1, 0]] {
            assert!(proof.trace(&target, 1, |_| Ok(reply.clone())).is_err());
        }
        assert!(proof.trace(&graph.start, 3, |_| unreachable!()).is_err());
        let mut word = DepthWord::default();
        word.commit(1, 0).unwrap();
        assert!(word.commit(3, 3).is_err());
        assert_eq!(word.read(1).unwrap(), 0);
        assert!(word.read(64).is_err());
        graph.generator_names.pop();
        if let GraphAction::Permutation { generators, .. } = &mut graph.action {
            generators.pop();
        }
        graph.validate().unwrap();
        assert!(ForwardCertificate::compile(&graph).is_err());
    }
}
