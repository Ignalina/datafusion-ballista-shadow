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

//! Runs recursive queries (`WITH RECURSIVE`) round by round, each round as
//! stages of the job, deciding after each round whether another one runs.

use crate::state::aqe::execution_plan::{AdaptiveRecursiveExec, ExchangeExec};
use crate::state::aqe::optimizer_rule::is_guaranteed_empty;
use ballista_core::config::BallistaConfig;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{NullEquality, Result, internal_err, plan_err};
use datafusion::config::ConfigOptions;
use datafusion::logical_expr::JoinType;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::aggregates::{
    AggregateExec, AggregateMode, PhysicalGroupBy,
};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::recursive_query::RecursiveQueryExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::work_table::WorkTableExec;
use log::{debug, warn};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Runs a recursive query as a loop of stages, extending adaptive planning's
/// decisions between stages with one more: run the recursive term again.
///
/// - DataFusion's [`RecursiveQueryExec`], which runs every round inside one
///   task, becomes an [`AdaptiveRecursiveExec`] whose first round is the
///   static term behind an exchange.
/// - When the last round's stage has finished, the recursion ends if that
///   round gave no rows, if an operator in it asked to stop
///   ([`ballista_core::config::BALLISTA_RECURSIVE_STOP_METRIC`]), or if
///   `ballista.planner.recursive.max_rounds` rounds have run. Otherwise the
///   recursive term is planned again as the next round, with its
///   `WorkTableExec` replaced by a reader of the last round's shuffle
///   output. The rules after this one place the round's own stages.
/// - An ended recursion is replaced by the union of its rounds.
///
/// For a `UNION` recursion, a round keeps only rows no earlier round gave:
/// its rows are made distinct and anti-joined with every earlier round, on
/// all columns, with nulls equal, as DataFusion's deduplication does.
///
/// Runs early in the replan chain, after empty-stage elimination, so the
/// rules after it see a new round before its stages can start.
#[derive(Debug, Clone, Default)]
pub struct RecursiveQueryRule {
    plan_id_generator: Arc<AtomicUsize>,
}

impl RecursiveQueryRule {
    pub(crate) fn new(plan_id_generator: Arc<AtomicUsize>) -> Self {
        Self { plan_id_generator }
    }

    fn next_plan_id(&self) -> usize {
        self.plan_id_generator.fetch_add(1, Ordering::Relaxed)
    }

    /// `plan` behind a new exchange that keeps its partitioning, or that
    /// takes the place of a hash repartition at its root.
    fn exchange(&self, plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let id = self.next_plan_id();
        if let Some(repartition) = plan.downcast_ref::<RepartitionExec>()
            && matches!(
                repartition.partitioning(),
                datafusion::physical_plan::Partitioning::Hash(_, _)
            )
        {
            return Arc::new(ExchangeExec::new(
                Arc::clone(repartition.input()),
                Some(repartition.partitioning().clone()),
                id,
            ));
        }
        Arc::new(ExchangeExec::new(plan, None, id))
    }

    /// `recursive_term` with a new exchange in place of each exchange that
    /// reads the work table `name`, for a round of its own.
    ///
    /// An exchange shares its stage with its copies, so a round that kept the
    /// exchanges of the recursive term as planned would read the stages of
    /// the first round instead of running its own. An exchange that doesn't
    /// read the work table, such as one over a table the recursive term
    /// joins, is kept: every round reads the same stage, which runs once.
    fn with_own_exchanges(
        &self,
        recursive_term: &Arc<dyn ExecutionPlan>,
        name: &str,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::clone(recursive_term)
            .transform_up(|node| {
                let Some(exchange) = node.downcast_ref::<ExchangeExec>() else {
                    return Ok(Transformed::no(node));
                };
                if !reads_work_table(exchange.input(), name) {
                    return Ok(Transformed::no(node));
                }
                if exchange.is_broadcast() {
                    return plan_err!(
                        "recursive query {name}: the recursive term broadcasts its work table"
                    );
                }
                Ok(Transformed::yes(Arc::new(ExchangeExec::new(
                    Arc::clone(exchange.input()),
                    exchange.partitioning().cloned(),
                    self.next_plan_id(),
                ))))
            })?
            .data)
    }

    /// The recursion `recursive` starts as: its static term as the first
    /// round.
    fn start(&self, recursive: &RecursiveQueryExec) -> Result<Arc<dyn ExecutionPlan>> {
        let static_term = without_top_coalesce(recursive.static_term());
        let static_term = if recursive.is_distinct() {
            distinct(static_term)?
        } else {
            static_term
        };
        debug!(
            "planning recursive query {} as rounds of stages",
            recursive.name()
        );
        Ok(Arc::new(AdaptiveRecursiveExec::new(
            recursive.name().to_owned(),
            recursive.schema(),
            without_top_coalesce(recursive.recursive_term()),
            recursive.is_distinct(),
            self.exchange(static_term),
        )))
    }

    /// The next step of `recursion`: unchanged while its last round runs,
    /// the union of its rounds once it ends, otherwise with one more round.
    fn advance(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        recursion: &AdaptiveRecursiveExec,
        max_rounds: Option<usize>,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        let rounds = recursion.rounds();
        let last = rounds.last().expect("a recursion has a first round");
        if let Some(exchange) = last.downcast_ref::<ExchangeExec>()
            && !exchange.shuffle_created()
        {
            return Ok(Transformed::no(Arc::clone(node)));
        }

        let gave_no_rows = is_guaranteed_empty(last);
        let limit_reached =
            max_rounds.is_some_and(|max| recursion.recursive_rounds() >= max);
        if gave_no_rows || recursion.stop_requested() || limit_reached {
            if limit_reached && !gave_no_rows {
                warn!(
                    "recursive query {} ended at the round limit of {} rounds",
                    recursion.name(),
                    recursion.recursive_rounds()
                );
            }
            debug!(
                "recursive query {} ends after {} rounds",
                recursion.name(),
                recursion.recursive_rounds()
            );
            // Each round is read through a reader of its own, which no rule
            // pushes an operator through into the stage that has run.
            let rounds = rounds
                .iter()
                .filter(|round| !is_guaranteed_empty(round))
                .map(|round| match round.downcast_ref::<ExchangeExec>() {
                    Some(exchange) => Arc::new(exchange.reader(self.next_plan_id()))
                        as Arc<dyn ExecutionPlan>,
                    None => Arc::clone(round),
                })
                .collect::<Vec<_>>();
            return Ok(Transformed::yes(match rounds.len() {
                0 => Arc::clone(last),
                _ => UnionExec::try_new(rounds)?,
            }));
        }

        let Some(previous) = last.downcast_ref::<ExchangeExec>() else {
            return internal_err!(
                "recursive query {}: round {} is not an exchange: {}",
                recursion.name(),
                recursion.recursive_rounds(),
                last.name()
            );
        };
        let input = Arc::new(previous.reader(self.next_plan_id()));
        let round = with_work_table_input(
            &self.with_own_exchanges(recursion.recursive_term(), recursion.name())?,
            recursion.name(),
            input,
        )?;
        let round = if recursion.is_distinct() {
            let earlier = rounds
                .iter()
                .map(|round| match round.downcast_ref::<ExchangeExec>() {
                    Some(exchange) => Ok(Arc::new(exchange.reader(self.next_plan_id()))
                        as Arc<dyn ExecutionPlan>),
                    None => internal_err!(
                        "recursive query {}: an earlier round is not an exchange",
                        recursion.name()
                    ),
                })
                .collect::<Result<Vec<_>>>()?;
            anti_join(distinct(round)?, UnionExec::try_new(earlier)?)?
        } else {
            round
        };
        debug!(
            "recursive query {}: planning round {}",
            recursion.name(),
            recursion.recursive_rounds() + 1
        );
        Ok(Transformed::yes(Arc::new(
            recursion.with_round(self.exchange(round)),
        )))
    }
}

impl PhysicalOptimizerRule for RecursiveQueryRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let max_rounds = config
            .extensions
            .get::<BallistaConfig>()
            .and_then(|config| config.recursive_max_rounds());
        Ok(plan
            .transform_up(|node| {
                if let Some(recursive) = node.downcast_ref::<RecursiveQueryExec>() {
                    return Ok(Transformed::yes(self.start(recursive)?));
                }
                match node.downcast_ref::<AdaptiveRecursiveExec>() {
                    Some(recursion) => self.advance(&node, recursion, max_rounds),
                    None => Ok(Transformed::no(node)),
                }
            })?
            .data)
    }

    fn name(&self) -> &str {
        "RecursiveQueryRule"
    }

    /// A finished recursion's union may differ from it in nullability.
    fn schema_check(&self) -> bool {
        false
    }
}

/// `plan` without the `CoalescePartitionsExec` planned above it for
/// `RecursiveQueryExec`, which runs on one partition.
fn without_top_coalesce(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    match plan.downcast_ref::<CoalescePartitionsExec>() {
        Some(coalesce) => Arc::clone(coalesce.input()),
        None => Arc::clone(plan),
    }
}

/// The columns of `plan`, each under its own name.
fn columns(plan: &Arc<dyn ExecutionPlan>) -> Vec<(Arc<dyn PhysicalExpr>, String)> {
    plan.schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            (
                Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                field.name().clone(),
            )
        })
        .collect()
}

/// The distinct rows of `plan`, grouped on every column per hash partition.
fn distinct(plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    Ok(Arc::new(AggregateExec::try_new(
        AggregateMode::SinglePartitioned,
        PhysicalGroupBy::new_single(columns(&plan)),
        vec![],
        vec![],
        plan,
        schema,
    )?))
}

/// The rows of `new` that are not in `earlier`, comparing every column with
/// nulls equal.
fn anti_join(
    new: Arc<dyn ExecutionPlan>,
    earlier: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let on = columns(&new)
        .into_iter()
        .zip(columns(&earlier))
        .map(|((left, _), (right, _))| (left, right))
        .collect();
    Ok(Arc::new(HashJoinExec::try_new(
        new,
        earlier,
        on,
        None,
        &JoinType::LeftAnti,
        None,
        PartitionMode::Partitioned,
        NullEquality::NullEqualsNull,
        false,
    )?))
}

/// `recursive_term` with its `WorkTableExec` named `name` reading `input`,
/// the previous round, projected to the columns the work table read.
/// Whether `plan` reads the work table `name`.
fn reads_work_table(plan: &Arc<dyn ExecutionPlan>, name: &str) -> bool {
    plan.exists(|node| {
        Ok(node
            .downcast_ref::<WorkTableExec>()
            .is_some_and(|work_table| work_table.name() == name))
    })
    .unwrap_or(false)
}

fn with_work_table_input(
    recursive_term: &Arc<dyn ExecutionPlan>,
    name: &str,
    input: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut replaced = 0;
    let round = Arc::clone(recursive_term)
        .transform_down(|node| {
            let Some(work_table) = node.downcast_ref::<WorkTableExec>() else {
                return Ok(Transformed::no(node));
            };
            if work_table.name() != name {
                return Ok(Transformed::no(node));
            }
            replaced += 1;
            Ok(Transformed::yes(project_to(
                Arc::clone(&input),
                &work_table.schema(),
            )?))
        })?
        .data;
    match replaced {
        1 => Ok(round),
        0 => plan_err!("recursive query {name}: the recursive term reads no work table"),
        _ => plan_err!(
            "recursive query {name}: the recursive term reads its work table more than once"
        ),
    }
}

/// `input` with the columns of `schema`, found by name.
fn project_to(
    input: Arc<dyn ExecutionPlan>,
    schema: &datafusion::arrow::datatypes::SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    let input_schema = input.schema();
    if input_schema.fields().len() == schema.fields().len()
        && input_schema
            .fields()
            .iter()
            .zip(schema.fields())
            .all(|(have, want)| have.name() == want.name())
    {
        return Ok(input);
    }
    let exprs = schema
        .fields()
        .iter()
        .map(|field| {
            let index = input_schema.index_of(field.name())?;
            Ok((
                Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>,
                field.name().clone(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(ProjectionExec::try_new(exprs, input)?))
}
