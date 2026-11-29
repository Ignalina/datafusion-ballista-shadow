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

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use std::fmt::Formatter;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A recursive query (`WITH RECURSIVE`) as adaptive query planning runs it:
/// each round of the recursion is a stage of the job.
///
/// DataFusion's `RecursiveQueryExec` runs every round inside one call of
/// `execute`, which a distributed plan can't ship. This node takes its place
/// in the scheduler's plan (see
/// [`RecursiveQueryRule`](crate::state::aqe::optimizer_rule::RecursiveQueryRule)).
/// Its children are the rounds that have run or are running, each behind an
/// `ExchangeExec`: first the static term, then one child per round of the
/// recursive term, whose input is the previous round's shuffle output.
///
/// When a round's stage finishes, the replan after it adds the next round,
/// or ends the recursion: the round gave no rows, an operator in it asked to
/// stop (see [`Self::request_stop`]), or the round limit is reached. The node
/// is then replaced by the union of its rounds, which the stages after it
/// read. Until then, the plan above it can't run, as its last round is an
/// exchange that hasn't run.
///
/// Like `ExchangeExec`, it never reaches an executor: `execute` returns an
/// error.
#[derive(Debug)]
pub struct AdaptiveRecursiveExec {
    name: String,
    recursive_term: Arc<dyn ExecutionPlan>,
    is_distinct: bool,
    rounds: Vec<Arc<dyn ExecutionPlan>>,
    stop_requested: Arc<AtomicBool>,
    properties: Arc<PlanProperties>,
}

impl AdaptiveRecursiveExec {
    /// A recursion named `name` with output `schema`, whose first round,
    /// the static term, is `first_round`. `recursive_term` reads the
    /// previous round through a `WorkTableExec` named `name`.
    pub fn new(
        name: String,
        schema: SchemaRef,
        recursive_term: Arc<dyn ExecutionPlan>,
        is_distinct: bool,
        first_round: Arc<dyn ExecutionPlan>,
    ) -> Self {
        // One partition, as `RecursiveQueryExec`: the plan above was made for
        // it. The union that replaces this node has its own partitioning.
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            name,
            recursive_term,
            is_distinct,
            rounds: vec![first_round],
            stop_requested: Arc::new(AtomicBool::new(false)),
            properties,
        }
    }

    /// The name of the recursive table, which the recursive term's
    /// `WorkTableExec` reads.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The recursive term, as planned, reading the previous round through a
    /// `WorkTableExec`.
    pub fn recursive_term(&self) -> &Arc<dyn ExecutionPlan> {
        &self.recursive_term
    }

    /// Whether the recursion is a `UNION`, which drops rows an earlier
    /// round gave, rather than a `UNION ALL`.
    pub fn is_distinct(&self) -> bool {
        self.is_distinct
    }

    /// The rounds so far: the static term first.
    pub fn rounds(&self) -> &[Arc<dyn ExecutionPlan>] {
        &self.rounds
    }

    /// How many rounds of the recursive term were added.
    pub fn recursive_rounds(&self) -> usize {
        self.rounds.len() - 1
    }

    /// This recursion with `round` added as its next round.
    pub fn with_round(&self, round: Arc<dyn ExecutionPlan>) -> Self {
        let mut rounds = self.rounds.clone();
        rounds.push(round);
        Self {
            rounds,
            ..self.clone_shared()
        }
    }

    /// Asks to end the recursion once its current round has finished, as an
    /// operator in that round reported it had found what it was looking for.
    /// The current round's rows are kept.
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Relaxed);
    }

    /// Whether [`Self::request_stop`] was called.
    pub fn stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Relaxed)
    }

    fn clone_shared(&self) -> Self {
        Self {
            name: self.name.clone(),
            recursive_term: Arc::clone(&self.recursive_term),
            is_distinct: self.is_distinct,
            rounds: self.rounds.clone(),
            stop_requested: Arc::clone(&self.stop_requested),
            properties: Arc::clone(&self.properties),
        }
    }
}

impl DisplayAs for AdaptiveRecursiveExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "AdaptiveRecursiveExec: name={}, is_distinct={}, rounds={}",
                self.name,
                self.is_distinct,
                self.recursive_rounds()
            ),
            DisplayFormatType::TreeRender => {
                writeln!(f, "name={}", self.name)?;
                writeln!(f, "is_distinct={}", self.is_distinct)?;
                writeln!(f, "rounds={}", self.recursive_rounds())
            }
        }
    }
}

impl ExecutionPlan for AdaptiveRecursiveExec {
    fn name(&self) -> &str {
        "AdaptiveRecursiveExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.rounds.iter().collect()
    }

    /// Owns no expressions. The recursive term is not a child: it is planned
    /// again for each round, as the round's input changes.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false; self.rounds.len()]
    }

    /// A round's partitioning is decided inside it, so no rule repartitions
    /// a round from outside.
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false; self.rounds.len()]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            return Err(DataFusionError::Plan(
                "AdaptiveRecursiveExec expects at least one round".to_owned(),
            ));
        }
        Ok(Arc::new(Self {
            rounds: children,
            ..self.clone_shared()
        }))
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        Err(DataFusionError::Plan(
            "AdaptiveRecursiveExec does not support execution".to_owned(),
        ))
    }
}

/// Stands in for the plan of a stage that has run, below another reader of
/// its exchange (see `ExchangeExec::reader`). It has the properties of that
/// plan, which the reader's own properties come from, and no children, so a
/// rule never walks into the stage, nor rounds of a recursion into every
/// round before them.
#[derive(Debug)]
pub(crate) struct FinishedStageExec {
    properties: Arc<PlanProperties>,
}

impl FinishedStageExec {
    pub(crate) fn new(properties: Arc<PlanProperties>) -> Self {
        Self { properties }
    }
}

impl DisplayAs for FinishedStageExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "FinishedStageExec")
    }
}

impl ExecutionPlan for FinishedStageExec {
    fn name(&self) -> &str {
        "FinishedStageExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Plan(
                "FinishedStageExec has no children".to_owned(),
            ))
        }
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        Err(DataFusionError::Plan(
            "FinishedStageExec stands for a stage that has run".to_owned(),
        ))
    }
}
