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

/// End-to-end tests of state an operator keeps on an executor between the
/// tasks of a job, on a cluster of two executors. Two stages of a job hold
/// the same stateful operator: the scheduler sends partition `p` of the
/// second stage to the executor that ran partition `p` of the first, where
/// the operator finds the state it built there.
#[cfg(test)]
#[cfg(feature = "standalone")]
mod executor_state {
    use crate::common::state_with_config;
    use ballista::prelude::SessionConfigExt;
    use ballista_core::config::{
        BALLISTA_COALESCE_ENABLED, BALLISTA_STANDALONE_PARALLELISM,
        BALLISTA_STANDALONE_TASK_SCHEDULING_POLICY, BallistaConfig, TaskSchedulingPolicy,
    };
    use ballista_core::execution_plans::execute_physical_plan;
    use ballista_core::executor_state::TaskState;
    use ballista_core::serde::protobuf::scheduler_grpc_client::SchedulerGrpcClient;
    use ballista_core::serde::{BallistaCodec, BallistaPhysicalExtensionCodec};
    use ballista_scheduler::config::SchedulerConfig;
    use ballista_scheduler::state::adaptive::AdaptiveRules;
    use datafusion::arrow::array::{AsArray, RecordBatch};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::common::tree_node::TreeNodeRecursion;
    use datafusion::error::{DataFusionError, Result};
    use datafusion::execution::{SendableRecordBatchStream, SessionState, TaskContext};
    use datafusion::physical_expr::{Distribution, PhysicalExpr};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::expressions::col;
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
    use std::collections::HashMap;
    use std::io::Write;
    use std::sync::{Arc, LazyLock, Mutex};
    use std::time::Duration;
    use tempfile::TempDir;

    const PARTITIONS: usize = 4;
    const ROWS: i64 = 200;

    /// How often each state key was built, over every executor.
    static BUILDS: LazyLock<Mutex<HashMap<String, usize>>> =
        LazyLock::new(Default::default);

    fn builds(key: &str) -> usize {
        BUILDS.lock().unwrap().get(key).copied().unwrap_or(0)
    }

    /// Passes its input through, after finding the state it keeps under
    /// `key` for its partition, or building it. With `rebuild`, it first
    /// drops the state, as an operator that finds it stale does.
    #[derive(Debug)]
    struct KeepExec {
        input: Arc<dyn ExecutionPlan>,
        key: String,
        rebuild: bool,
        properties: Arc<PlanProperties>,
    }

    impl KeepExec {
        fn new(input: Arc<dyn ExecutionPlan>, key: &str, rebuild: bool) -> Self {
            // Unknown partitioning, so the stage after it needs a shuffle of
            // its own.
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
                rebuild,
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
            write!(f, "KeepExec: key={}, rebuild={}", self.key, self.rebuild)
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
                self.rebuild,
            )))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            let state = TaskState::from_context(&context);
            let (key, rebuild) = (self.key.clone(), self.rebuild);
            let find_state = async move {
                let state = state.ok_or_else(|| {
                    DataFusionError::Internal("the executor keeps no state".to_owned())
                })?;
                if rebuild {
                    state.remove_job_state(&key, partition);
                }
                let kept = state
                    .job_state(&key, partition, || async {
                        *BUILDS.lock().unwrap().entry(key.clone()).or_default() += 1;
                        Ok(partition)
                    })
                    .await?;
                assert_eq!(*kept, partition);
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

    /// Names each [`KeepExec`]'s key to the scheduler.
    #[derive(Debug)]
    struct KeepRules;

    impl AdaptiveRules for KeepRules {
        fn executor_state_key(&self, plan: &dyn ExecutionPlan) -> Option<String> {
            plan.downcast_ref::<KeepExec>().map(|keep| keep.key.clone())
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
                    let (rebuild, key) = rest.split_first().ok_or_else(|| {
                        DataFusionError::Internal("bad KeepExec".to_owned())
                    })?;
                    let key = std::str::from_utf8(key)
                        .map_err(|e| DataFusionError::Internal(e.to_string()))?;
                    Ok(Arc::new(KeepExec::new(
                        Arc::clone(&inputs[0]),
                        key,
                        *rebuild == 1,
                    )))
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
                buf.push(keep.rebuild as u8);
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
        // Two files, so the scan has more than one partition.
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

    fn config(policy: TaskSchedulingPolicy) -> SessionConfig {
        let codec: Arc<dyn PhysicalExtensionCodec> = Arc::new(KeepCodec::default());
        SessionConfig::new_with_ballista()
            .with_target_partitions(PARTITIONS)
            .set_str(BALLISTA_STANDALONE_PARALLELISM, "2")
            .set_str(
                BALLISTA_STANDALONE_TASK_SCHEDULING_POLICY,
                &policy.to_string(),
            )
            // Each shuffle keeps its partitions, so partition `p` of both
            // stages is the same set of rows.
            .set_str(BALLISTA_COALESCE_ENABLED, "false")
            .with_ballista_physical_extension_codec(codec)
    }

    /// A scheduler with [`KeepRules`] and two executors of two vcores, all
    /// in this process.
    async fn cluster(state: &SessionState, policy: TaskSchedulingPolicy) -> String {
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
        let url = format!("http://localhost:{}", addr.port());
        for _ in 0..2 {
            let scheduler = connect(&url).await;
            ballista_executor::new_standalone_executor_from_state(scheduler, 2, state)
                .await
                .expect("executor to be created");
        }
        url
    }

    async fn connect(url: &str) -> SchedulerGrpcClient<tonic::transport::Channel> {
        for _ in 0..50 {
            if let Ok(client) = SchedulerGrpcClient::connect(url.to_owned()).await {
                return client;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("scheduler connection timed out")
    }

    /// Reads `t` through two stages, each with a [`KeepExec`] under `key`,
    /// and returns the sum of `a`.
    async fn run_two_stages(
        policy: TaskSchedulingPolicy,
        key: &str,
        rebuild: bool,
    ) -> i64 {
        let dir = TempDir::new().unwrap();
        let table = write_table(dir.path());
        let config = config(policy);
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
        let first: Arc<dyn ExecutionPlan> =
            Arc::new(KeepExec::new(hash(scan), key, false));
        let second: Arc<dyn ExecutionPlan> =
            Arc::new(KeepExec::new(hash(first), key, rebuild));
        let plan = Arc::new(CoalescePartitionsExec::new(second));

        let url = cluster(&state, policy).await;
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

    /// The second stage finds the state the first built, as each of its
    /// partitions runs on the executor that ran that partition first.
    #[rstest]
    #[case::pull(TaskSchedulingPolicy::PullStaged)]
    #[case::push(TaskSchedulingPolicy::PushStaged)]
    #[tokio::test]
    async fn a_partition_finds_its_state_in_a_later_stage(
        #[case] policy: TaskSchedulingPolicy,
    ) {
        let key = format!("kept-{policy}");
        let sum = run_two_stages(policy, &key, false).await;
        assert_eq!(sum, (0..ROWS).sum::<i64>());
        assert_eq!(builds(&key), PARTITIONS);
    }

    /// State that is gone when a task looks for it is built again, and the
    /// rows stay the same.
    #[rstest]
    #[case::pull(TaskSchedulingPolicy::PullStaged)]
    #[case::push(TaskSchedulingPolicy::PushStaged)]
    #[tokio::test]
    async fn state_dropped_during_the_job_is_built_again(
        #[case] policy: TaskSchedulingPolicy,
    ) {
        let key = format!("dropped-{policy}");
        let sum = run_two_stages(policy, &key, true).await;
        assert_eq!(sum, (0..ROWS).sum::<i64>());
        assert_eq!(builds(&key), 2 * PARTITIONS);
    }
}
