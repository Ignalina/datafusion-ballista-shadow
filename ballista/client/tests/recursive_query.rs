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

/// End-to-end tests of recursive queries (`WITH RECURSIVE`) under adaptive
/// query planning, on a cluster of two executors. Each round of the
/// recursion runs as stages of the same job; the answers must equal
/// DataFusion's own.
#[cfg(test)]
#[cfg(feature = "standalone")]
mod recursive_query {
    use crate::common::{
        ballista_state, collect_lines, datafusion_context, register_csv_tables,
        setup_test_cluster_with_executors, state_with_config,
    };
    use ballista::prelude::{SessionConfigExt, SessionContextExt};
    use ballista_core::config::{
        BALLISTA_RECURSIVE_MAX_ROUNDS, BALLISTA_STANDALONE_PARALLELISM, BallistaConfig,
    };
    use ballista_core::execution_plans::execute_physical_plan;
    use datafusion::arrow::array::RecordBatch;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_proto::physical_plan::PhysicalExtensionCodec;
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use std::io::Write;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;
    use tempfile::TempDir;

    /// Reachability from node 0 over `edges`.
    const REACHABLE: &str = "WITH RECURSIVE reach(node) AS ( \
            SELECT 0 AS node \
            UNION \
            SELECT e.dst FROM reach r JOIN edges e ON e.src = r.node \
        ) SELECT node FROM reach ORDER BY node";

    /// Every path from node 0 with its length, which on a graph without
    /// cycles is finite.
    const PATHS: &str = "WITH RECURSIVE walk(node, depth) AS ( \
            SELECT 0 AS node, 0 AS depth \
            UNION ALL \
            SELECT e.dst, w.depth + 1 FROM walk w JOIN edges e ON e.src = w.node \
        ) SELECT node, depth, count(*) AS paths FROM walk \
          GROUP BY node, depth ORDER BY node, depth";

    /// Two chains joined at both ends, every node pointing two steps on:
    /// paths of length 1 to 30 and many of each.
    fn acyclic_edges() -> Vec<(i64, i64)> {
        (0..30).flat_map(|n| [(n, n + 1), (n, n + 2)]).collect()
    }

    /// A ring of 40 nodes with chords, so reachability has to stop on
    /// rows it has already seen.
    fn cyclic_edges() -> Vec<(i64, i64)> {
        (0..40)
            .flat_map(|n| [(n, (n + 1) % 40), (n, (n * 7 + 3) % 40)])
            .collect()
    }

    fn write_edges(dir: &Path, edges: &[(i64, i64)]) {
        let table = dir.join("edges");
        std::fs::create_dir(&table).unwrap();
        // Two files, so the scan has more than one partition.
        for (file, chunk) in edges.chunks(edges.len().div_ceil(2)).enumerate() {
            let mut out =
                std::fs::File::create(table.join(format!("part-{file}.csv"))).unwrap();
            writeln!(out, "src,dst").unwrap();
            for (src, dst) in chunk {
                writeln!(out, "{src},{dst}").unwrap();
            }
        }
    }

    async fn cluster(dir: &Path, options: &[(&str, &str)]) -> SessionContext {
        let state = ballista_state(options);
        let (host, port) = setup_test_cluster_with_executors(&state, 2, 2).await;
        let ctx =
            SessionContext::remote_with_state(&format!("df://{host}:{port}"), state)
                .await
                .unwrap();
        register_csv_tables(&ctx, dir, &["edges"]).await;
        ctx
    }

    async fn reference(dir: &Path) -> SessionContext {
        let ctx = datafusion_context();
        register_csv_tables(&ctx, dir, &["edges"]).await;
        ctx
    }

    async fn run(ctx: &SessionContext, sql: &str) -> Vec<String> {
        tokio::time::timeout(Duration::from_secs(120), collect_lines(ctx, sql))
            .await
            .expect("the query finishes in 120 seconds")
    }

    #[tokio::test]
    async fn union_on_a_cyclic_graph_equals_datafusion() {
        let dir = TempDir::new().unwrap();
        write_edges(dir.path(), &cyclic_edges());
        let expected = run(&reference(dir.path()).await, REACHABLE).await;
        let actual = run(&cluster(dir.path(), &[]).await, REACHABLE).await;
        assert_eq!(actual, expected);
        // All 40 nodes, between the header lines.
        assert_eq!(expected.len(), 40 + 4);
    }

    #[tokio::test]
    async fn union_all_on_an_acyclic_graph_equals_datafusion() {
        let dir = TempDir::new().unwrap();
        write_edges(dir.path(), &acyclic_edges());
        let expected = run(&reference(dir.path()).await, PATHS).await;
        let actual = run(&cluster(dir.path(), &[]).await, PATHS).await;
        assert_eq!(actual, expected);
    }

    /// Two recursions in one query run as two loops of the same job, side
    /// by side, and the join after them reads both.
    #[tokio::test]
    async fn two_recursions_in_one_query_equal_datafusion() {
        let sql = "WITH RECURSIVE \
            a(node) AS (SELECT 0 AS node UNION \
                SELECT e.dst FROM a JOIN edges e ON e.src = a.node), \
            b(node) AS (SELECT 5 AS node UNION \
                SELECT e.src FROM b JOIN edges e ON e.dst = b.node) \
            SELECT a.node FROM a JOIN b ON a.node = b.node ORDER BY a.node";
        let dir = TempDir::new().unwrap();
        write_edges(dir.path(), &cyclic_edges());
        let expected = run(&reference(dir.path()).await, sql).await;
        let actual = run(&cluster(dir.path(), &[]).await, sql).await;
        assert_eq!(actual, expected);
    }

    /// Every walk from node 0 of the ring with its depth: without an end of
    /// its own, as the ring has cycles.
    const ENDLESS_WALK: &str = "WITH RECURSIVE walk(node, depth) AS ( \
            SELECT 0 AS node, 0 AS depth \
            UNION ALL \
            SELECT e.dst, w.depth + 1 FROM walk w JOIN edges e ON e.src = w.node \
        ) SELECT node, depth FROM walk";

    /// An operator in the recursive term that finds what it looks for ends
    /// the recursion after that round: here a walk reaching depth 4, which
    /// gives the walks of depth at most 4.
    #[tokio::test]
    async fn an_operator_ends_the_recursion_when_it_finds_its_goal() {
        let dir = TempDir::new().unwrap();
        write_edges(dir.path(), &cyclic_edges());
        let expected = run(
            &reference(dir.path()).await,
            "WITH RECURSIVE walk(node, depth) AS ( \
                SELECT 0 AS node, 0 AS depth \
                UNION ALL \
                SELECT e.dst, w.depth + 1 FROM walk w JOIN edges e ON e.src = w.node \
                WHERE w.depth < 4 \
            ) SELECT node, depth, count(*) AS walks FROM walk \
              GROUP BY node, depth ORDER BY node, depth",
        )
        .await;

        let local = reference(dir.path()).await;
        let plan = local
            .sql(ENDLESS_WALK)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let plan = goal::with_goal(plan, 1, 4);

        let codec: Arc<dyn PhysicalExtensionCodec> = Arc::new(goal::GoalCodec::default());
        let config = SessionConfig::new_with_ballista()
            .with_target_partitions(4)
            .set_str(BALLISTA_STANDALONE_PARALLELISM, "4")
            // A guard, so a goal that is never seen fails the test instead of
            // walking the ring for ever.
            .set_str(BALLISTA_RECURSIVE_MAX_ROUNDS, "8")
            .with_ballista_physical_extension_codec(codec.clone());
        let state = state_with_config(config.clone());
        let (host, port) = setup_test_cluster_with_executors(&state, 2, 2).await;
        let stream = execute_physical_plan::<PhysicalPlanNode>(
            format!("http://{host}:{port}"),
            &BallistaConfig::default(),
            plan,
            codec.as_ref(),
            uuid::Uuid::new_v4().to_string(),
            config,
        )
        .await
        .unwrap();
        let batches = tokio::time::timeout(
            Duration::from_secs(120),
            datafusion::physical_plan::common::collect(stream),
        )
        .await
        .expect("the query finishes in 120 seconds")
        .unwrap();

        // Count the walks the same way as the reference.
        let counted = SessionContext::new();
        counted.register_batch("walk", concat(&batches)).unwrap();
        let actual = collect_lines(
            &counted,
            "SELECT node, depth, count(*) AS walks FROM walk \
             GROUP BY node, depth ORDER BY node, depth",
        )
        .await;
        assert_eq!(actual, expected);
    }

    fn concat(batches: &[RecordBatch]) -> RecordBatch {
        datafusion::arrow::compute::concat_batches(&batches[0].schema(), batches).unwrap()
    }

    /// A test operator for the recursive term that asks to end the
    /// recursion once it sees its goal value, and the codec that ships it.
    mod goal {
        use ballista_core::config::BALLISTA_RECURSIVE_STOP_METRIC;
        use ballista_core::serde::BallistaPhysicalExtensionCodec;
        use datafusion::arrow::array::{AsArray, RecordBatch};
        use datafusion::arrow::datatypes::Int64Type;
        use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
        use datafusion::error::{DataFusionError, Result};
        use datafusion::execution::{SendableRecordBatchStream, TaskContext};
        use datafusion::physical_expr::PhysicalExpr;
        use datafusion::physical_plan::metrics::{
            ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
        };
        use datafusion::physical_plan::recursive_query::RecursiveQueryExec;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use datafusion::physical_plan::{
            DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
            replace_children_if_necessary,
        };
        use datafusion_proto::physical_plan::{
            PhysicalExtensionCodec, PhysicalProtoConverterExtension,
        };
        use futures::StreamExt;
        use std::sync::Arc;

        /// Passes its input through and counts
        /// [`BALLISTA_RECURSIVE_STOP_METRIC`] once a row has `goal` in
        /// column `column`.
        #[derive(Debug)]
        pub struct GoalExec {
            input: Arc<dyn ExecutionPlan>,
            column: usize,
            goal: i64,
            metrics: ExecutionPlanMetricsSet,
        }

        impl GoalExec {
            pub fn new(input: Arc<dyn ExecutionPlan>, column: usize, goal: i64) -> Self {
                Self {
                    input,
                    column,
                    goal,
                    metrics: ExecutionPlanMetricsSet::new(),
                }
            }
        }

        impl DisplayAs for GoalExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter,
            ) -> std::fmt::Result {
                write!(f, "GoalExec: column={}, goal={}", self.column, self.goal)
            }
        }

        impl ExecutionPlan for GoalExec {
            fn name(&self) -> &str {
                "GoalExec"
            }

            fn properties(&self) -> &Arc<PlanProperties> {
                self.input.properties()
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

            fn maintains_input_order(&self) -> Vec<bool> {
                vec![true]
            }

            fn with_new_children(
                self: Arc<Self>,
                children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(Self::new(
                    Arc::clone(&children[0]),
                    self.column,
                    self.goal,
                )))
            }

            fn execute(
                &self,
                partition: usize,
                context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                let found = MetricBuilder::new(&self.metrics)
                    .global_counter(BALLISTA_RECURSIVE_STOP_METRIC);
                let (column, goal) = (self.column, self.goal);
                let input = self.input.execute(partition, context)?;
                let schema = input.schema();
                let stream = input.map(move |batch: Result<RecordBatch>| {
                    let batch = batch?;
                    let values = batch.column(column).as_primitive::<Int64Type>();
                    if values.iter().any(|value| value == Some(goal)) {
                        found.add(1);
                    }
                    Ok(batch)
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
            }

            fn metrics(&self) -> Option<MetricsSet> {
                Some(self.metrics.clone_inner())
            }
        }

        /// `plan` with a [`GoalExec`] on top of the recursive term of its
        /// recursive query.
        pub fn with_goal(
            plan: Arc<dyn ExecutionPlan>,
            column: usize,
            goal: i64,
        ) -> Arc<dyn ExecutionPlan> {
            plan.transform_up(|node| {
                let Some(recursive) = node.downcast_ref::<RecursiveQueryExec>() else {
                    return Ok(Transformed::no(node));
                };
                let static_term = Arc::clone(recursive.static_term());
                let recursive_term: Arc<dyn ExecutionPlan> = Arc::new(GoalExec::new(
                    Arc::clone(recursive.recursive_term()),
                    column,
                    goal,
                ));
                Ok(Transformed::yes(replace_children_if_necessary(
                    Arc::clone(&node),
                    vec![static_term, recursive_term],
                )?))
            })
            .unwrap()
            .data
        }

        /// Ballista's codec, and [`GoalExec`] behind a leading `G`.
        #[derive(Debug, Default)]
        pub struct GoalCodec {
            ballista: BallistaPhysicalExtensionCodec,
        }

        impl PhysicalExtensionCodec for GoalCodec {
            fn try_decode(
                &self,
                buf: &[u8],
                inputs: &[Arc<dyn ExecutionPlan>],
                ctx: &TaskContext,
                proto_converter: &dyn PhysicalProtoConverterExtension,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                match buf.split_first() {
                    Some((b'G', goal)) => {
                        let goal: [u8; 16] = goal.try_into().map_err(|_| {
                            DataFusionError::Internal("bad GoalExec".to_owned())
                        })?;
                        let column = u64::from_le_bytes(goal[..8].try_into().unwrap());
                        let goal = i64::from_le_bytes(goal[8..].try_into().unwrap());
                        Ok(Arc::new(GoalExec::new(
                            Arc::clone(&inputs[0]),
                            column as usize,
                            goal,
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
                if let Some(goal) = node.downcast_ref::<GoalExec>() {
                    buf.push(b'G');
                    buf.extend((goal.column as u64).to_le_bytes());
                    buf.extend(goal.goal.to_le_bytes());
                    return Ok(());
                }
                buf.push(b'B');
                self.ballista.try_encode(node, buf, proto_converter)
            }
        }
    }

    /// With a round limit the recursion stops after that many rounds and
    /// returns what the rounds before found: here the nodes at most three
    /// steps from node 0.
    #[tokio::test]
    async fn the_round_limit_ends_the_recursion() {
        let dir = TempDir::new().unwrap();
        write_edges(dir.path(), &acyclic_edges());
        let ctx = cluster(dir.path(), &[(BALLISTA_RECURSIVE_MAX_ROUNDS, "3")]).await;
        let actual = run(&ctx, REACHABLE).await;
        let expected = run(
            &reference(dir.path()).await,
            "WITH RECURSIVE reach(node, depth) AS ( \
                SELECT 0 AS node, 0 AS depth UNION \
                SELECT e.dst, r.depth + 1 FROM reach r JOIN edges e ON e.src = r.node \
                WHERE r.depth < 3 \
            ) SELECT DISTINCT node FROM reach ORDER BY node",
        )
        .await;
        assert_eq!(actual, expected);
        // Nodes 0 to 6.
        assert_eq!(expected.len(), 7 + 4);
    }
}
