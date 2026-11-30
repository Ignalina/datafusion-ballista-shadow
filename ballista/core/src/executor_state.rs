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

//! State an operator keeps on an executor between its tasks.
//!
//! An operator that builds something costly from one of its inputs, such as
//! a hash table or a part of a graph, can keep it on the executor and find it
//! again in a later task, instead of reading its input again:
//!
//! - for the life of a job, by a key and a partition
//!   ([`TaskState::job_state`]). The scheduler sends the later tasks of that
//!   partition to the same executor when the operator's key is named by
//!   `AdaptiveRules::executor_state_key`, and the executor drops the job's
//!   state when it removes the job's data.
//! - for the life of the executor, by a key the caller gives
//!   ([`TaskState::executor_state`]), for state that many jobs use, such as
//!   a data set at one version. It is dropped on
//!   [`TaskState::remove_executor_state`], or the least recently used entries
//!   are dropped when the store holds more than its byte cap.
//!
//! Kept state is a cache. An operator gives the same rows with or without
//! it: when an entry is missing, because the task runs on another executor,
//! the executor was restarted, or the entry was dropped, the operator builds
//! it again from its input. Outside Ballista, or on an executor without a
//! store, [`TaskState::from_context`] is `None` and the operator builds its
//! state for each task, as it would in DataFusion.

use datafusion::common::Result;
use datafusion::execution::TaskContext;
use parking_lot::Mutex;
use std::any::Any;
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::future::Future;
use std::sync::Arc;

type Value = Arc<dyn Any + Send + Sync>;

/// A job's entries, by key and partition.
type JobEntries = HashMap<(String, usize), Value>;

/// The state the operators of an executor's tasks keep, for the life of a
/// job and for the life of the executor.
pub struct ExecutorState {
    jobs: Mutex<HashMap<String, JobEntries>>,
    shared: Mutex<SharedEntries>,
}

/// Entries kept for the life of the executor, with their sizes, in order of
/// use.
struct SharedEntries {
    entries: HashMap<String, SharedEntry>,
    bytes: usize,
    max_bytes: usize,
    clock: u64,
}

struct SharedEntry {
    value: Value,
    bytes: usize,
    used: u64,
}

impl Debug for ExecutorState {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let shared = self.shared.lock();
        f.debug_struct("ExecutorState")
            .field("jobs", &self.jobs.lock().len())
            .field("shared_entries", &shared.entries.len())
            .field("shared_bytes", &shared.bytes)
            .finish()
    }
}

impl Default for ExecutorState {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ExecutorState {
    /// A store whose executor-long entries hold at most `max_bytes` bytes,
    /// as their builders report them; `0` for no cap.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            jobs: Mutex::new(HashMap::new()),
            shared: Mutex::new(SharedEntries {
                entries: HashMap::new(),
                bytes: 0,
                max_bytes,
                clock: 0,
            }),
        }
    }

    /// The handle the tasks of `job_id` reach this store through, for a task
    /// whose partitions are the stage's partitions.
    pub fn for_job(self: &Arc<Self>, job_id: &str) -> Arc<TaskState> {
        self.for_task(job_id, &[])
    }

    /// The handle a task of `job_id` reaches this store through, which the
    /// task's session configuration carries. `partitions` are the stage
    /// partitions the task runs: its plan's partition `i` is the stage's
    /// partition `partitions[i]`. Empty when they are the same.
    pub fn for_task(
        self: &Arc<Self>,
        job_id: &str,
        partitions: &[usize],
    ) -> Arc<TaskState> {
        Arc::new(TaskState {
            store: Arc::clone(self),
            job_id: job_id.to_owned(),
            partitions: partitions.to_vec(),
        })
    }

    /// Drops what the tasks of `job_id` kept for the job.
    pub fn remove_job(&self, job_id: &str) {
        self.jobs.lock().remove(job_id);
    }

    /// Drops every entry, of every job and of the executor, as if the
    /// executor had restarted.
    pub fn clear(&self) {
        self.jobs.lock().clear();
        let mut shared = self.shared.lock();
        shared.entries.clear();
        shared.bytes = 0;
    }

    /// How many entries the jobs keep, over all jobs.
    pub fn job_entries(&self) -> usize {
        self.jobs.lock().values().map(HashMap::len).sum()
    }

    /// The keys of the executor-long entries, and the bytes they hold.
    pub fn shared_entries(&self) -> (Vec<String>, usize) {
        let shared = self.shared.lock();
        let mut keys = shared.entries.keys().cloned().collect::<Vec<_>>();
        keys.sort();
        (keys, shared.bytes)
    }

    fn get_job(&self, job_id: &str, key: &str, partition: usize) -> Option<Value> {
        self.jobs
            .lock()
            .get(job_id)
            .and_then(|entries| entries.get(&(key.to_owned(), partition)))
            .cloned()
    }

    /// Keeps `value` unless another task kept one first, and returns the
    /// value kept.
    fn insert_job(
        &self,
        job_id: &str,
        key: &str,
        partition: usize,
        value: Value,
    ) -> Value {
        Arc::clone(
            self.jobs
                .lock()
                .entry(job_id.to_owned())
                .or_default()
                .entry((key.to_owned(), partition))
                .or_insert(value),
        )
    }

    fn remove_job_entry(&self, job_id: &str, key: &str, partition: usize) -> bool {
        self.jobs
            .lock()
            .get_mut(job_id)
            .and_then(|entries| entries.remove(&(key.to_owned(), partition)))
            .is_some()
    }

    fn get_shared(&self, key: &str) -> Option<Value> {
        let mut shared = self.shared.lock();
        shared.clock += 1;
        let clock = shared.clock;
        shared.entries.get_mut(key).map(|entry| {
            entry.used = clock;
            Arc::clone(&entry.value)
        })
    }

    fn insert_shared(&self, key: &str, value: Value, bytes: usize) -> Value {
        let mut shared = self.shared.lock();
        shared.clock += 1;
        let clock = shared.clock;
        if let Some(entry) = shared.entries.get_mut(key) {
            entry.used = clock;
            return Arc::clone(&entry.value);
        }
        shared.entries.insert(
            key.to_owned(),
            SharedEntry {
                value: Arc::clone(&value),
                bytes,
                used: clock,
            },
        );
        shared.bytes += bytes;
        // Drop the least recently used entries other than this one until the
        // store fits its cap again.
        while shared.max_bytes > 0 && shared.bytes > shared.max_bytes {
            let Some(oldest) = shared
                .entries
                .iter()
                .filter(|(other, _)| other.as_str() != key)
                .min_by_key(|(_, entry)| entry.used)
                .map(|(other, _)| other.clone())
            else {
                break;
            };
            if let Some(entry) = shared.entries.remove(&oldest) {
                shared.bytes -= entry.bytes;
            }
        }
        value
    }

    fn remove_shared(&self, key: &str) -> bool {
        let mut shared = self.shared.lock();
        match shared.entries.remove(key) {
            Some(entry) => {
                shared.bytes -= entry.bytes;
                true
            }
            None => false,
        }
    }
}

/// What a task's operators reach the executor's [`ExecutorState`] through:
/// the store, and the job the task belongs to.
#[derive(Debug)]
pub struct TaskState {
    store: Arc<ExecutorState>,
    job_id: String,
    partitions: Vec<usize>,
}

impl TaskState {
    /// The task state of the task `context` runs, if its executor keeps
    /// state.
    pub fn from_context(context: &TaskContext) -> Option<Arc<TaskState>> {
        context.session_config().get_extension::<TaskState>()
    }

    /// The job the task belongs to.
    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    /// The stage partition that the task's plan runs as its partition
    /// `partition`. A task can run a slice of a stage's partitions, which
    /// its plan numbers from 0.
    pub fn stage_partition(&self, partition: usize) -> usize {
        self.partitions.get(partition).copied().unwrap_or(partition)
    }

    /// The value kept for this job under `key` for `partition`, built by
    /// `build` and kept if there is none yet.
    ///
    /// `partition` is the partition `execute` was called with; the value is
    /// kept for the stage partition it stands for (see
    /// [`Self::stage_partition`]), which later stages find again. The value
    /// lives until the job's data is removed from the executor.
    pub async fn job_state<T, F, Fut>(
        &self,
        key: &str,
        partition: usize,
        build: F,
    ) -> Result<Arc<T>>
    where
        T: Any + Send + Sync,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let partition = self.stage_partition(partition);
        if let Some(value) = self.store.get_job(&self.job_id, key, partition) {
            return downcast(key, value);
        }
        let value: Value = Arc::new(build().await?);
        downcast(
            key,
            self.store.insert_job(&self.job_id, key, partition, value),
        )
    }

    /// Drops the value kept for this job under `key` for `partition`, as
    /// when the operator knows it is stale. Returns whether there was one.
    pub fn remove_job_state(&self, key: &str, partition: usize) -> bool {
        self.store
            .remove_job_entry(&self.job_id, key, self.stage_partition(partition))
    }

    /// The value kept on the executor under `key`, built by `build` and kept
    /// if there is none yet. `build` returns the value and the bytes it
    /// holds, which count against the store's cap.
    ///
    /// The value lives until it is removed, or dropped to make room.
    pub async fn executor_state<T, F, Fut>(&self, key: &str, build: F) -> Result<Arc<T>>
    where
        T: Any + Send + Sync,
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(T, usize)>>,
    {
        if let Some(value) = self.store.get_shared(key) {
            return downcast(key, value);
        }
        let (value, bytes) = build().await?;
        downcast(key, self.store.insert_shared(key, Arc::new(value), bytes))
    }

    /// Drops the executor-long value kept under `key`. Returns whether there
    /// was one.
    pub fn remove_executor_state(&self, key: &str) -> bool {
        self.store.remove_shared(key)
    }
}

fn downcast<T: Any + Send + Sync>(key: &str, value: Value) -> Result<Arc<T>> {
    value.downcast::<T>().map_err(|_| {
        datafusion::error::DataFusionError::Internal(format!(
            "executor state `{key}` holds a value of another type"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    async fn built(
        state: &TaskState,
        key: &str,
        partition: usize,
        builds: &AtomicUsize,
    ) -> Arc<usize> {
        state
            .job_state(key, partition, || async {
                Ok(builds.fetch_add(1, Ordering::Relaxed) + 100)
            })
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn job_state_is_built_once_per_key_and_partition() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        let builds = AtomicUsize::new(0);
        assert_eq!(*built(&task, "edges", 0, &builds).await, 100);
        assert_eq!(*built(&task, "edges", 0, &builds).await, 100);
        assert_eq!(*built(&task, "edges", 1, &builds).await, 101);
        assert_eq!(*built(&task, "other", 0, &builds).await, 102);
        assert_eq!(builds.load(Ordering::Relaxed), 3);
        assert_eq!(store.job_entries(), 3);
    }

    #[tokio::test]
    async fn job_state_is_per_job_and_dropped_with_the_job() {
        let store = Arc::new(ExecutorState::default());
        let builds = AtomicUsize::new(0);
        built(&store.for_job("job-1"), "edges", 0, &builds).await;
        built(&store.for_job("job-2"), "edges", 0, &builds).await;
        assert_eq!(builds.load(Ordering::Relaxed), 2);

        store.remove_job("job-1");
        assert_eq!(store.job_entries(), 1);
        built(&store.for_job("job-1"), "edges", 0, &builds).await;
        assert_eq!(builds.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn a_cleared_store_builds_again() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        let builds = AtomicUsize::new(0);
        built(&task, "edges", 0, &builds).await;
        store.clear();
        assert_eq!(store.job_entries(), 0);
        assert_eq!(*built(&task, "edges", 0, &builds).await, 101);
    }

    #[tokio::test]
    async fn a_task_of_a_slice_keeps_state_by_stage_partition() {
        let store = Arc::new(ExecutorState::default());
        let builds = AtomicUsize::new(0);
        // A task of partitions 2 and 3 runs them as its partitions 0 and 1.
        let slice = store.for_task("job-1", &[2, 3]);
        assert_eq!(*built(&slice, "edges", 1, &builds).await, 100);
        // A later task of partition 3 alone finds it.
        let alone = store.for_task("job-1", &[3]);
        assert_eq!(*built(&alone, "edges", 0, &builds).await, 100);
        assert_eq!(
            *built(&store.for_job("job-1"), "edges", 3, &builds).await,
            100
        );
        assert_eq!(builds.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_removed_entry_is_built_again() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        let builds = AtomicUsize::new(0);
        built(&task, "edges", 0, &builds).await;
        assert!(task.remove_job_state("edges", 0));
        assert!(!task.remove_job_state("edges", 0));
        assert_eq!(*built(&task, "edges", 0, &builds).await, 101);
    }

    #[tokio::test]
    async fn a_failed_build_keeps_nothing() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        let failed = task
            .job_state::<usize, _, _>("edges", 0, || async {
                datafusion::common::exec_err!("source unreadable")
            })
            .await;
        assert!(failed.is_err());
        assert_eq!(store.job_entries(), 0);
    }

    #[tokio::test]
    async fn a_value_of_another_type_is_an_error() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        let builds = AtomicUsize::new(0);
        built(&task, "edges", 0, &builds).await;
        let other = task
            .job_state::<String, _, _>("edges", 0, || async { Ok(String::new()) })
            .await;
        assert!(other.is_err());
    }

    async fn shared(state: &TaskState, key: &str, bytes: usize) -> Arc<String> {
        state
            .executor_state(key, || async { Ok((key.to_owned(), bytes)) })
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn executor_state_outlives_jobs() {
        let store = Arc::new(ExecutorState::default());
        shared(&store.for_job("job-1"), "graph@1", 10).await;
        store.remove_job("job-1");
        let built_again = store
            .for_job("job-2")
            .executor_state("graph@1", || async {
                Ok((String::from("built again"), 10))
            })
            .await
            .unwrap();
        assert_eq!(*built_again, "graph@1");
        assert_eq!(store.shared_entries(), (vec!["graph@1".to_owned()], 10));
    }

    #[tokio::test]
    async fn executor_state_is_removed_on_request() {
        let store = Arc::new(ExecutorState::default());
        let task = store.for_job("job-1");
        shared(&task, "graph@1", 10).await;
        assert!(task.remove_executor_state("graph@1"));
        assert!(!task.remove_executor_state("graph@1"));
        assert_eq!(store.shared_entries(), (vec![], 0));
    }

    #[tokio::test]
    async fn the_least_recently_used_entry_makes_room() {
        let store = Arc::new(ExecutorState::new(25));
        let task = store.for_job("job-1");
        shared(&task, "a", 10).await;
        shared(&task, "b", 10).await;
        // `a` is used again, so `b` is the least recently used.
        shared(&task, "a", 10).await;
        shared(&task, "c", 10).await;
        assert_eq!(
            store.shared_entries(),
            (vec!["a".to_owned(), "c".to_owned()], 20)
        );
        // An entry larger than the cap is still kept, alone.
        shared(&task, "d", 30).await;
        assert_eq!(store.shared_entries(), (vec!["d".to_owned()], 30));
    }
}
