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

//! Recursive queries run round by round: the stages a job runs, and when
//! the recursion ends.

use crate::state::aqe::execution_plan::{AdaptiveDatafusionExec, AdaptiveRecursiveExec};
use crate::state::aqe::planner::AdaptivePlanner;
use crate::state::aqe::test::mock_partitions_with_size;
use ballista_core::config::BALLISTA_RECURSIVE_MAX_ROUNDS;
use ballista_core::execution_plans::ShuffleWriter;
use ballista_core::extension::SessionConfigExt;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::physical_plan::{ExecutionPlan, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use std::sync::Arc;

/// Reachability over `edges`, a recursion of `UNION`.
const REACH: &str = "WITH RECURSIVE reach(node) AS ( \
        SELECT 1 AS node UNION \
        SELECT e.dst FROM reach r JOIN edges e ON e.src = r.node \
    ) SELECT node FROM reach ORDER BY node";

/// The same over `UNION ALL`.
const WALK: &str = "WITH RECURSIVE walk(node) AS ( \
        SELECT 1 AS node UNION ALL \
        SELECT e.dst FROM walk w JOIN edges e ON e.src = w.node \
    ) SELECT node FROM walk";

/// More stages than any job of these tests runs, unless a recursion fails
/// to end.
const STAGE_RUNS_MAX: usize = 200;

/// What a test job saw while it ran.
#[derive(Debug, Default)]
struct Run {
    /// The most recursive rounds any recursion of the plan held.
    rounds: usize,
    /// The stages that ran, in order.
    stages: Vec<Arc<dyn ShuffleWriter>>,
}

/// A context with an empty `edges` table, `options` set.
fn context(options: &[(&str, usize)]) -> SessionContext {
    let mut config = SessionConfig::new_with_ballista().with_target_partitions(4);
    for (key, value) in options {
        config = config.set_usize(key, *value);
    }
    let ctx = SessionContext::new_with_config(config);
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, true),
        Field::new("dst", DataType::Int64, true),
    ]));
    ctx.register_table(
        "edges",
        Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// The recursions of `plan`.
fn recursions(plan: &dyn ExecutionPlan) -> Vec<usize> {
    let mut rounds = vec![];
    let mut visit = |node: &dyn ExecutionPlan| {
        if let Some(recursion) = node.downcast_ref::<AdaptiveRecursiveExec>() {
            rounds.push(recursion.recursive_rounds());
        }
    };
    fn walk(node: &dyn ExecutionPlan, visit: &mut dyn FnMut(&dyn ExecutionPlan)) {
        visit(node);
        for child in node.children() {
            walk(child.as_ref(), visit);
        }
    }
    walk(plan, &mut visit);
    rounds
}

/// Runs `sql` to the end, finishing runnable stages one at a time. Each
/// finished stage reports `rows(stage, rounds_so_far)` rows. Before each
/// stage, `before(planner, stage_id, rounds_so_far)` may act on the planner.
async fn run(
    ctx: &SessionContext,
    sql: &str,
    rows: impl Fn(&Arc<dyn ShuffleWriter>, usize) -> u64,
    before: impl Fn(&AdaptivePlanner, usize, usize),
) -> datafusion::error::Result<Run> {
    let mut planner = AdaptivePlanner::from_logical_sql(ctx, sql, None).await?;
    let mut run = Run::default();
    while let Some(stages) = planner.runnable_stages()? {
        assert!(
            run.stages.len() < STAGE_RUNS_MAX,
            "the job ran {STAGE_RUNS_MAX} stages and can run more:\n{}",
            displayable(planner.current_plan()).indent(false)
        );
        let open = recursions(planner.current_plan());
        let rounds = open.iter().copied().max().unwrap_or(run.rounds);
        run.rounds = run.rounds.max(rounds);
        let final_stage = planner
            .current_plan()
            .downcast_ref::<AdaptiveDatafusionExec>()
            .and_then(|root| root.stage_id());
        for stage in stages {
            let stage_id = stage.plan.stage_id();
            // The final stage only runs once every recursion has ended.
            if final_stage == Some(stage_id) {
                assert!(
                    open.is_empty(),
                    "the final stage is runnable while a recursion runs:\n{}",
                    displayable(planner.current_plan()).indent(false)
                );
            }
            before(&planner, stage_id, rounds);
            let partitions = mock_partitions_with_size(rows(&stage.plan, rounds), 100);
            planner.finalise_stage_internal(stage_id, partitions)?;
            run.stages.push(stage.plan);
        }
    }
    assert!(
        recursions(planner.current_plan()).is_empty(),
        "a recursion is left in the finished plan"
    );
    Ok(run)
}

/// A recursion whose rounds keep giving rows stops at the round limit.
#[tokio::test]
async fn recursion_ends_at_the_round_limit() -> datafusion::error::Result<()> {
    for sql in [REACH, WALK] {
        let ctx = context(&[(BALLISTA_RECURSIVE_MAX_ROUNDS, 3)]);
        let run = run(&ctx, sql, |_, _| 10, |_, _, _| {}).await?;
        assert_eq!(run.rounds, 3, "{sql}");
    }
    Ok(())
}

/// A round that gives no rows ends the recursion, without a limit.
#[tokio::test]
async fn recursion_ends_on_an_empty_round() -> datafusion::error::Result<()> {
    for sql in [REACH, WALK] {
        let ctx = context(&[]);
        // Rounds before the second give rows, the second gives none.
        let run = run(
            &ctx,
            sql,
            |_, rounds| if rounds < 2 { 5 } else { 0 },
            |_, _, _| {},
        )
        .await?;
        assert_eq!(run.rounds, 2, "{sql}");
    }
    Ok(())
}

/// A static term without rows ends the recursion before its first round.
#[tokio::test]
async fn recursion_over_an_empty_static_term_runs_no_round()
-> datafusion::error::Result<()> {
    let ctx = context(&[]);
    let run = run(&ctx, REACH, |_, _| 0, |_, _, _| {}).await?;
    assert_eq!(run.rounds, 0);
    Ok(())
}

/// An operator's request to stop ends the recursion after the round it ran
/// in, though that round gave rows.
#[tokio::test]
async fn recursion_ends_when_a_round_asks_to_stop() -> datafusion::error::Result<()> {
    let ctx = context(&[]);
    let run = run(
        &ctx,
        REACH,
        |_, _| 10,
        |planner, stage_id, rounds| {
            if rounds == 4 {
                planner.request_recursion_stop(stage_id);
            }
        },
    )
    .await?;
    assert_eq!(run.rounds, 4);
    Ok(())
}

/// A plan without a recursion is planned as before: no rule of the
/// recursion touches it.
#[tokio::test]
async fn plan_without_recursion_has_no_recursion() -> datafusion::error::Result<()> {
    let ctx = context(&[]);
    let planner = AdaptivePlanner::from_logical_sql(
        &ctx,
        "SELECT e.src, count(*) FROM edges e GROUP BY e.src",
        None,
    )
    .await?;
    assert!(recursions(planner.current_plan()).is_empty());
    Ok(())
}
