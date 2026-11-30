// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Which executor holds the state an operator keeps for a partition.
//!
//! An operator can keep state on the executor that runs a partition of it,
//! and find it again in a later task of the same job (see
//! [`ballista_core::executor_state`]). For the later task to find it, it has
//! to run on the same executor. A job's [`PartitionPlacement`] records, for
//! each state key and partition, the executor the first task was bound to,
//! and task binding sends the later tasks of that partition there.
//!
//! The scheduler decides which stages keep state by asking the embedder's
//! [`AdaptiveRules::executor_state_key`](crate::state::adaptive::AdaptiveRules::executor_state_key)
//! about the stage's plan. A stage it names no key for is bound as before.
//!
//! An embedder that knows where its partitions' state should live (a
//! partition of a graph loaded on one machine, say) names that executor with
//! [`AdaptiveRules::preferred_executor`](crate::state::adaptive::AdaptiveRules::preferred_executor):
//! a partition not placed yet then waits for it, and is placed there.
//!
//! The placement is advice: a partition whose executor was lost is forgotten
//! and bound anywhere, and its operator builds its state again there. An
//! executor lost during a job is no longer preferred in that job.

use crate::state::aqe::adaptive_rules::AdaptiveRules;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// For each state key and partition, the executor that holds the state, for
/// the life of a job.
#[derive(Debug, Default)]
pub struct PartitionPlacement {
    holders: HashMap<(String, usize), String>,
    lost: HashSet<String>,
}

impl PartitionPlacement {
    /// The executor that holds the state kept under `key` for `partition`.
    pub fn holder(&self, key: &str, partition: usize) -> Option<&str> {
        self.holders
            .get(&(key.to_owned(), partition))
            .map(String::as_str)
    }

    /// Records that `executor_id` holds the state kept under `key` for
    /// `partition`, unless another executor already does.
    pub fn place(&mut self, key: &str, partition: usize, executor_id: &str) {
        self.holders
            .entry((key.to_owned(), partition))
            .or_insert_with(|| executor_id.to_owned());
    }

    /// Forgets what `executor_id` holds, as it was lost. Returns how many
    /// partitions it held.
    pub fn forget_executor(&mut self, executor_id: &str) -> usize {
        let before = self.holders.len();
        self.lost.insert(executor_id.to_owned());
        self.holders.retain(|_, holder| holder != executor_id);
        before - self.holders.len()
    }

    /// Whether `executor_id` was lost during the job.
    pub fn is_lost(&self, executor_id: &str) -> bool {
        self.lost.contains(executor_id)
    }

    /// How many partitions are placed.
    pub fn len(&self) -> usize {
        self.holders.len()
    }

    /// Whether no partition is placed.
    pub fn is_empty(&self) -> bool {
        self.holders.is_empty()
    }

    /// The placed partitions, sorted, with their executors.
    pub fn entries(&self) -> Vec<(String, usize, String)> {
        let mut entries = self
            .holders
            .iter()
            .map(|((key, partition), holder)| (key.clone(), *partition, holder.clone()))
            .collect::<Vec<_>>();
        entries.sort();
        entries
    }
}

/// A job's placement, shared by the job's graph and its running stages.
pub type SharedPlacement = Arc<Mutex<PartitionPlacement>>;

/// How a running stage keeps state: under which key, and the job's
/// placement.
#[derive(Debug, Clone)]
pub struct StagePlacement {
    /// The key the stage's operator keeps its state under.
    pub key: String,
    /// The job's placement.
    pub placement: SharedPlacement,
    /// The embedder's rules, asked for the executor a partition not placed
    /// yet should go to.
    pub rules: Option<Arc<dyn AdaptiveRules>>,
}

impl StagePlacement {
    /// Whether `partition` may run on `executor_id`: it is placed there, or
    /// it is not placed and the rules prefer `executor_id` for it, or prefer
    /// none (or one lost during the job).
    pub fn may_run_on(&self, partition: usize, executor_id: &str) -> bool {
        let placement = self.placement.lock();
        if let Some(holder) = placement.holder(&self.key, partition) {
            return holder == executor_id;
        }
        self.rules
            .as_ref()
            .and_then(|rules| rules.preferred_executor(&self.key, partition))
            .filter(|preferred| !placement.is_lost(preferred))
            .is_none_or(|preferred| preferred == executor_id)
    }

    /// Whether one task taking every partition of `partitions` (a stage that
    /// collapses its input) may run on `executor_id`: no partition wants an
    /// executor, or the only one they want is `executor_id`. Partitions that
    /// want several executors can't all be honoured by one task, so then any
    /// executor may take them.
    pub fn may_run_whole_on(
        &self,
        partitions: impl Iterator<Item = usize>,
        executor_id: &str,
    ) -> bool {
        let placement = self.placement.lock();
        let mut wanted: Option<String> = None;
        for partition in partitions {
            let want = match placement.holder(&self.key, partition) {
                Some(holder) => Some(holder.to_owned()),
                None => self
                    .rules
                    .as_ref()
                    .and_then(|rules| rules.preferred_executor(&self.key, partition))
                    .filter(|preferred| !placement.is_lost(preferred)),
            };
            match (want, &wanted) {
                (None, _) => {}
                (Some(w), None) => wanted = Some(w),
                (Some(w), Some(seen)) if &w == seen => {}
                (Some(_), Some(_)) => return true,
            }
        }
        wanted.is_none_or(|w| w == executor_id)
    }

    /// Records that the tasks of `partitions` run on `executor_id`.
    pub fn place(&self, partitions: &[usize], executor_id: &str) {
        let mut placement = self.placement.lock();
        for partition in partitions {
            placement.place(&self.key, *partition, executor_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_executor_keeps_a_partition() {
        let mut placement = PartitionPlacement::default();
        placement.place("edges", 0, "exec-1");
        placement.place("edges", 0, "exec-2");
        placement.place("edges", 1, "exec-2");
        assert_eq!(placement.holder("edges", 0), Some("exec-1"));
        assert_eq!(placement.holder("edges", 1), Some("exec-2"));
        assert_eq!(placement.holder("other", 0), None);
    }

    #[test]
    fn a_lost_executor_is_forgotten() {
        let mut placement = PartitionPlacement::default();
        placement.place("edges", 0, "exec-1");
        placement.place("edges", 1, "exec-2");
        placement.place("edges", 2, "exec-1");
        assert_eq!(placement.forget_executor("exec-1"), 2);
        assert_eq!(
            placement.entries(),
            vec![("edges".to_owned(), 1, "exec-2".to_owned())]
        );
    }

    #[test]
    fn a_stage_runs_a_placed_partition_only_on_its_executor() {
        let stage = StagePlacement {
            key: "edges".to_owned(),
            placement: Default::default(),
            rules: None,
        };
        assert!(stage.may_run_on(0, "exec-1"));
        stage.place(&[0], "exec-1");
        assert!(stage.may_run_on(0, "exec-1"));
        assert!(!stage.may_run_on(0, "exec-2"));
        assert!(stage.may_run_on(1, "exec-2"));
    }

    /// Prefers `exec-<partition % 2>` for every partition of key `edges`.
    #[derive(Debug)]
    struct TwoMachines;

    impl AdaptiveRules for TwoMachines {
        fn preferred_executor(&self, key: &str, partition: usize) -> Option<String> {
            (key == "edges").then(|| format!("exec-{}", partition % 2))
        }
    }

    #[test]
    fn a_partition_not_placed_waits_for_its_preferred_executor() {
        let stage = StagePlacement {
            key: "edges".to_owned(),
            placement: Default::default(),
            rules: Some(Arc::new(TwoMachines)),
        };
        assert!(stage.may_run_on(0, "exec-0"));
        assert!(!stage.may_run_on(0, "exec-1"));
        assert!(stage.may_run_on(1, "exec-1"));
        // Placed partitions keep their executor, whatever the rules say.
        stage.place(&[2], "exec-1");
        assert!(stage.may_run_on(2, "exec-1"));
        assert!(!stage.may_run_on(2, "exec-0"));
        // Other keys go anywhere.
        let other = StagePlacement {
            key: "other".to_owned(),
            ..stage.clone()
        };
        assert!(other.may_run_on(0, "exec-1"));
    }

    #[test]
    fn a_whole_stage_goes_where_its_partitions_are_placed() {
        let stage = StagePlacement {
            key: "edges".to_owned(),
            placement: Default::default(),
            rules: None,
        };
        assert!(stage.may_run_whole_on(0..1, "exec-1"));
        stage.place(&[0], "exec-1");
        assert!(stage.may_run_whole_on(0..1, "exec-1"));
        assert!(!stage.may_run_whole_on(0..1, "exec-2"));
        assert!(!stage.may_run_whole_on(0..2, "exec-2"));
        // Placed on two executors: one task can't honour both.
        stage.place(&[1], "exec-2");
        assert!(stage.may_run_whole_on(0..2, "exec-3"));
        let preferred = StagePlacement {
            key: "edges".to_owned(),
            placement: Default::default(),
            rules: Some(Arc::new(TwoMachines)),
        };
        assert!(preferred.may_run_whole_on(std::iter::once(1), "exec-1"));
        assert!(!preferred.may_run_whole_on(std::iter::once(1), "exec-0"));
    }

    #[test]
    fn a_lost_preferred_executor_is_no_longer_waited_for() {
        let stage = StagePlacement {
            key: "edges".to_owned(),
            placement: Default::default(),
            rules: Some(Arc::new(TwoMachines)),
        };
        stage.place(&[0], "exec-0");
        assert_eq!(stage.placement.lock().forget_executor("exec-0"), 1);
        assert!(stage.may_run_on(0, "exec-1"));
        assert!(stage.may_run_on(2, "exec-1"));
        assert!(!stage.may_run_on(1, "exec-0"));
    }
}
