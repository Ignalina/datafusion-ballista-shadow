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

mod common;

/// End-to-end tests of kept state when the later stage reads a small
/// shuffled input. Two executors with known ids; the embedder prefers
/// `exec-a` for even and `exec-b` for odd partitions. The first stage keeps
/// state for four partitions; the second stage, with the same key, reads a
/// hash shuffle of a few rows (or of rows that leave some partitions
/// empty). Each of its tasks must run where its partition's state is, so
/// the state is built four times in all.
#[cfg(test)]
#[cfg(feature = "standalone")]
mod executor_state_small_shuffle {
    use crate::common::state_with_config;
    use ballista::prelude::SessionConfigExt;
    use ballista_core::config::{
        BALLISTA_COALESCE_ENABLED, BallistaConfig, TaskSchedulingPolicy,
    };
    use ballista_core::execution_plans::execute_physical_plan;
    use ballista_core::executor_state::TaskState;
    use ballista_core::serde::{BallistaCodec, BallistaPhysicalExtensionCodec};
    use ballista_executor::executor_process::{
        ExecutorProcessConfig, start_executor_process,
    };
    use ballista_scheduler::config::SchedulerConfig;
    use ballista_scheduler::state::adaptive::AdaptiveRules;
    use datafusion::arrow::array::{AsArray, RecordBatch};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::error::{DataFusionError, Result};
    use datafusion::execution::{SendableRecordBatchStream, SessionState, TaskContext};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{binary, col, lit};
    use datafusion::physical_expr::{Distribution, PhysicalExpr};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::filter::FilterExec;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    };
    use datafusion::prelude::{CsvReadOptions, SessionConfig, SessionContext};
    use datafusion_proto::physical_plan::{
        PhysicalExtensionCodec, PhysicalProtoConverterExtension,
    };
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use futures::StreamExt;
    use rstest::rstest;
    use std::collections::{BTreeMap, HashMap};
    use std::io::Write;
    use std::sync::{Arc, LazyLock, Mutex};
    use std::time::Duration;
    use tempfile::TempDir;

    const PARTITIONS: usize = 4;
    const ROWS: i64 = 200;
    const EXECUTORS: [&str; 2] = ["exec-a", "exec-b"];

    /// How often each state key was built, over every executor.
    static BUILDS: LazyLock<Mutex<HashMap<String, usize>>> =
        LazyLock::new(Default::default);

    /// A task that ran a [`KeepExec`]: (stage, stage partition, executor).
    type Ran = (u8, usize, String);

    /// Per key, the tasks that ran a [`KeepExec`].
    static RAN: LazyLock<Mutex<HashMap<String, Vec<Ran>>>> =
        LazyLock::new(Default::default);

    fn builds(key: &str) -> usize {
        BUILDS.lock().unwrap().get(key).copied().unwrap_or(0)
    }

    fn preferred(partition: usize) -> &'static str {
        EXECUTORS[partition % 2]
    }

    /// The name of the executor a task runs on, put in each executor's
    /// session config.
    #[derive(Debug)]
    struct ExecutorName(String);

    /// Passes its input through, after finding the state it keeps under
    /// `key` for its partition, or building it, and records where it ran.
    #[derive(Debug)]
    struct KeepExec {
        input: Arc<dyn ExecutionPlan>,
        key: String,
        stage: u8,
        properties: Arc<PlanProperties>,
    }

    impl KeepExec {
        fn new(input: Arc<dyn ExecutionPlan>, key: &str, stage: u8) -> Self {
            let input_properties = input.properties();
            let properties = Arc::new(PlanProperties::new(
                input_properties.equivalence_properties().clone(),
                Partitioning::UnknownPartitioning(
                    input_properties.output_partitioning().partition_count(),
                ),
                input_properties.emission_type,
                input_properties.boundedness,
            ));
            Self {
                input,
                key: key.to_owned(),
                stage,
                properties,
            }
        }
    }

    impl DisplayAs for KeepExec {
        fn fmt_as(
            &self,
            _t: DisplayFormatType,
            f: &mut std::fmt::Formatter,
        ) -> std::fmt::Result {
            write!(f, "KeepExec: key={}, stage={}", self.key, self.stage)
        }
    }

    impl ExecutionPlan for KeepExec {
        fn name(&self) -> &str {
            "KeepExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn required_input_distribution(&self) -> Vec<Distribution> {
            vec![Distribution::KeyPartitioned(vec![
                col("a", &self.input.schema()).unwrap(),
            ])]
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(Self::new(
                Arc::clone(&children[0]),
                &self.key,
                self.stage,
            )))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            let state = TaskState::from_context(&context);
            let executor = context
                .session_config()
                .get_extension::<ExecutorName>()
                .map(|name| name.0.clone())
                .unwrap_or_default();
            let (key, stage) = (self.key.clone(), self.stage);
            let find_state = async move {
                let state = state.ok_or_else(|| {
                    DataFusionError::Internal("the executor keeps no state".to_owned())
                })?;
                let stage_partition = state.stage_partition(partition);
                RAN.lock().unwrap().entry(key.clone()).or_default().push((
                    stage,
                    stage_partition,
                    executor,
                ));
                state
                    .job_state(&key, partition, || async {
                        *BUILDS.lock().unwrap().entry(key.clone()).or_default() += 1;
                        Ok(stage_partition)
                    })
                    .await?;
                Ok::<_, DataFusionError>(())
            };
            let input = self.input.execute(partition, context)?;
            let schema = input.schema();
            let stream = futures::stream::once(find_state)
                .filter_map(|found| async move { found.err().map(Err) })
                .chain(input);
            Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
        }
    }

    /// Names each [`KeepExec`]'s key, and prefers `exec-a` for the even and
    /// `exec-b` for the odd partitions.
    #[derive(Debug)]
    struct KeepRules;

    impl AdaptiveRules for KeepRules {
        fn executor_state_key(&self, plan: &dyn ExecutionPlan) -> Option<String> {
            plan.downcast_ref::<KeepExec>().map(|keep| keep.key.clone())
        }

        fn preferred_executor(&self, _key: &str, partition: usize) -> Option<String> {
            Some(preferred(partition).to_owned())
        }
    }

    /// Ballista's codec, and [`KeepExec`] behind a leading `K`.
    #[derive(Debug, Default)]
    struct KeepCodec {
        ballista: BallistaPhysicalExtensionCodec,
    }

    impl PhysicalExtensionCodec for KeepCodec {
        fn try_decode(
            &self,
            buf: &[u8],
            inputs: &[Arc<dyn ExecutionPlan>],
            ctx: &TaskContext,
            proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            match buf.split_first() {
                Some((b'K', rest)) => {
                    let (stage, key) = rest.split_first().ok_or_else(|| {
                        DataFusionError::Internal("bad KeepExec".to_owned())
                    })?;
                    let key = std::str::from_utf8(key)
                        .map_err(|e| DataFusionError::Internal(e.to_string()))?;
                    Ok(Arc::new(KeepExec::new(Arc::clone(&inputs[0]), key, *stage)))
                }
                Some((_, rest)) => {
                    self.ballista.try_decode(rest, inputs, ctx, proto_converter)
                }
                None => Err(DataFusionError::Internal("empty plan".to_owned())),
            }
        }

        fn try_encode(
            &self,
            node: Arc<dyn ExecutionPlan>,
            buf: &mut Vec<u8>,
            proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<()> {
            if let Some(keep) = node.downcast_ref::<KeepExec>() {
                buf.push(b'K');
                buf.push(keep.stage);
                buf.extend(keep.key.as_bytes());
                return Ok(());
            }
            buf.push(b'B');
            self.ballista.try_encode(node, buf, proto_converter)
        }
    }

    fn write_table(dir: &std::path::Path) -> String {
        let table = dir.join("t");
        std::fs::create_dir(&table).unwrap();
        for file in 0..2 {
            let mut out =
                std::fs::File::create(table.join(format!("part-{file}.csv"))).unwrap();
            writeln!(out, "a").unwrap();
            for a in (0..ROWS).filter(|a| a % 2 == file) {
                writeln!(out, "{a}").unwrap();
            }
        }
        table.to_str().unwrap().to_owned()
    }

    /// The adaptive planner as shipped, unless `coalesce` turns the
    /// coalescing of small shuffle partitions on.
    fn config(coalesce: bool) -> SessionConfig {
        let codec: Arc<dyn PhysicalExtensionCodec> = Arc::new(KeepCodec::default());
        let config = SessionConfig::new_with_ballista()
            .with_target_partitions(PARTITIONS)
            .with_ballista_physical_extension_codec(codec);
        if coalesce {
            config.set_str(BALLISTA_COALESCE_ENABLED, "true")
        } else {
            config
        }
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// A scheduler with [`KeepRules`] and the two executors of
    /// [`EXECUTORS`], two vcores each, all in this process.
    async fn cluster(
        state: &SessionState,
        policy: TaskSchedulingPolicy,
        config: &SessionConfig,
    ) -> String {
        let logical = state.config().ballista_logical_extension_codec();
        let physical = state.config().ballista_physical_extension_codec();
        let session_config = state.config().clone();
        let session_state = state.clone();
        let addr = ballista_scheduler::standalone::new_standalone_scheduler_with_config(
            Arc::new(move |_: SessionConfig| Ok(session_state.clone())),
            Arc::new(move || session_config.clone()),
            BallistaCodec::new(logical, physical),
            SchedulerConfig::default()
                .with_scheduler_policy(policy)
                .with_adaptive_rules(Arc::new(KeepRules)),
        )
        .await
        .expect("scheduler to be created");
        for name in EXECUTORS {
            let executor_config = config
                .clone()
                .with_extension(Arc::new(ExecutorName(name.to_owned())));
            let process = ExecutorProcessConfig {
                executor_id: name.to_owned(),
                // The in-process scheduler sees no peer address.
                external_host: Some("localhost".to_owned()),
                port: free_port(),
                grpc_port: free_port(),
                scheduler_host: "localhost".to_owned(),
                scheduler_port: addr.port(),
                scheduler_connect_timeout_seconds: 10,
                vcores: 2,
                task_scheduling_policy: policy,
                override_config_producer: Some(Arc::new(move || executor_config.clone())),
                override_physical_codec: Some(Arc::new(KeepCodec::default())),
                ..ExecutorProcessConfig::default()
            };
            tokio::spawn(async move {
                if let Err(e) = start_executor_process(Arc::new(process)).await {
                    panic!("executor {name} stopped: {e}");
                }
            });
        }
        // Both executors registered before the job, so neither waits for
        // the other's partitions.
        tokio::time::sleep(Duration::from_secs(2)).await;
        format!("http://localhost:{}", addr.port())
    }

    /// Stage 1 keeps state under `key` for the partitions of a hash shuffle
    /// of `t`; stage 2, under the same key, reads a hash shuffle of the rows
    /// of stage 1 that `keep` lets through. Returns the sum of `a`.
    async fn run(
        policy: TaskSchedulingPolicy,
        coalesce: bool,
        key: &str,
        keep: impl Fn(Arc<dyn PhysicalExpr>) -> Arc<dyn PhysicalExpr>,
    ) -> i64 {
        let dir = TempDir::new().unwrap();
        let table = write_table(dir.path());
        let config = config(coalesce);
        let state = state_with_config(config.clone());

        let local = SessionContext::new_with_config(config.clone());
        local
            .register_csv("t", &table, CsvReadOptions::new())
            .await
            .unwrap();
        let scan = local
            .sql("SELECT a FROM t")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let hash = |plan: Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
            let a = col("a", &plan.schema()).unwrap();
            Arc::new(
                RepartitionExec::try_new(plan, Partitioning::Hash(vec![a], PARTITIONS))
                    .unwrap(),
            )
        };
        let first: Arc<dyn ExecutionPlan> = Arc::new(KeepExec::new(hash(scan), key, 1));
        let a = col("a", &first.schema()).unwrap();
        let few: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExec::try_new(keep(a), first).unwrap());
        let second: Arc<dyn ExecutionPlan> = Arc::new(KeepExec::new(hash(few), key, 2));
        let plan = Arc::new(CoalescePartitionsExec::new(second));

        let url = cluster(&state, policy, &config).await;
        let codec = KeepCodec::default();
        let stream = execute_physical_plan::<PhysicalPlanNode>(
            url,
            &BallistaConfig::default(),
            plan,
            &codec,
            uuid::Uuid::new_v4().to_string(),
            config,
        )
        .await
        .unwrap();
        let batches: Vec<RecordBatch> = tokio::time::timeout(
            Duration::from_secs(120),
            datafusion::physical_plan::common::collect(stream),
        )
        .await
        .expect("the query finishes in 120 seconds")
        .unwrap();
        batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .values()
                    .to_vec()
            })
            .sum()
    }

    /// Checks where each task of `key` ran: stage 1 on every partition's
    /// preferred executor, stage 2 on the executor holding its partition's
    /// state, and the state built once per partition.
    fn check_placement(key: &str) {
        let ran = RAN.lock().unwrap().get(key).cloned().unwrap_or_default();
        let mut stage1: BTreeMap<usize, String> = BTreeMap::new();
        for (stage, partition, executor) in &ran {
            if *stage == 1 {
                stage1.insert(*partition, executor.clone());
            }
        }
        let report = format!("tasks (stage, partition, executor): {ran:?}");
        assert_eq!(stage1.len(), PARTITIONS, "{report}");
        for (partition, executor) in &stage1 {
            assert_eq!(executor, preferred(*partition), "stage 1, {report}");
        }
        // Every partition of stage 2 runs as a task of its own, empty ones
        // too: nothing merged them.
        let mut stage2: Vec<usize> = ran
            .iter()
            .filter(|(stage, _, _)| *stage == 2)
            .map(|(_, partition, _)| *partition)
            .collect();
        stage2.sort_unstable();
        assert_eq!(stage2, (0..PARTITIONS).collect::<Vec<_>>(), "{report}");
        for (stage, partition, executor) in &ran {
            if *stage == 2 {
                assert_eq!(
                    Some(executor),
                    stage1.get(partition),
                    "stage 2 partition {partition}, {report}"
                );
            }
        }
        assert_eq!(builds(key), PARTITIONS, "{report}");
    }

    /// A few rows per partition in stage 2.
    #[rstest]
    #[case::pull(TaskSchedulingPolicy::PullStaged)]
    #[case::push(TaskSchedulingPolicy::PushStaged)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_small_shuffle_reaches_the_kept_state(
        #[case] policy: TaskSchedulingPolicy,
    ) {
        let key = format!("few-{policy}");
        // 0, 25, 50, ...: eight rows.
        let sum = run(policy, false, &key, |a| {
            binary(
                binary(a, Operator::Modulo, lit(25i64), &schema()).unwrap(),
                Operator::Eq,
                lit(0i64),
                &schema(),
            )
            .unwrap()
        })
        .await;
        assert_eq!(sum, (0..ROWS).filter(|a| a % 25 == 0).sum::<i64>());
        check_placement(&key);
    }

    /// Two rows, so some partitions of stage 2 are empty.
    #[rstest]
    #[case::pull(TaskSchedulingPolicy::PullStaged)]
    #[case::push(TaskSchedulingPolicy::PushStaged)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_shuffle_with_empty_partitions_reaches_the_kept_state(
        #[case] policy: TaskSchedulingPolicy,
    ) {
        let key = format!("empty-{policy}");
        let sum = run(policy, false, &key, |a| {
            binary(a, Operator::Lt, lit(2i64), &schema()).unwrap()
        })
        .await;
        assert_eq!(sum, 1);
        check_placement(&key);
    }

    /// The same small shuffle with the coalescing of small partitions turned
    /// on (it is off as shipped).
    #[rstest]
    #[case::pull(TaskSchedulingPolicy::PullStaged)]
    #[case::push(TaskSchedulingPolicy::PushStaged)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_small_shuffle_with_coalescing_on_reaches_the_kept_state(
        #[case] policy: TaskSchedulingPolicy,
    ) {
        let key = format!("coalesced-{policy}");
        let sum = run(policy, true, &key, |a| {
            binary(
                binary(a, Operator::Modulo, lit(25i64), &schema()).unwrap(),
                Operator::Eq,
                lit(0i64),
                &schema(),
            )
            .unwrap()
        })
        .await;
        assert_eq!(sum, (0..ROWS).filter(|a| a % 25 == 0).sum::<i64>());
        check_placement(&key);
    }

    fn schema() -> datafusion::arrow::datatypes::Schema {
        datafusion::arrow::datatypes::Schema::new(vec![
            datafusion::arrow::datatypes::Field::new(
                "a",
                datafusion::arrow::datatypes::DataType::Int64,
                true,
            ),
        ])
    }
}
