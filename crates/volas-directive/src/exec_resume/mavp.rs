//! Bound MAVP inputs and its compute-owned mathematical activity.

use super::recurrence::{CacheResume, TypedInputs};
use crate::exec::arg_usize;
use crate::exec::operands::Operands;
use crate::operands::Frame;
use crate::types::ArgValue;
use crate::types::{Ast, Continuation as Plan, Node};
use std::ops::Range;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, IndicatorState, MavpSource, RetentionPolicy};
use volas_core::materialization::AdmittedWorkspace;
use volas_core::{Column, Result, VolasError};
use volas_compute::{Clock, IndicatorOptions};

pub(super) struct Mavp {
    min_period: usize,
    max_period: usize,
    matype: usize,
}

pub(crate) fn values(ops: &Operands<'_>, args: &[ArgValue]) -> Result<Column> {
    let real = ops.column(0, "close")?;
    let resident = if let std::borrow::Cow::Owned(column) = &real {
        column.allocated_bytes()
    } else {
        0
    };
    let periods = ops.column_in(1, "", resident)?;
    let resident = resident
        + if let std::borrow::Cow::Owned(column) = &periods {
            column.allocated_bytes()
        } else {
            0
        };
    let frame = ops.frame().with_resident(resident);
    let (codec, _) = Mavp::new(args).codec(frame.options())?;
    let workspace = frame.storage();
    let start = ops.origin();
    let end = start
        .checked_add(ops.len())
        .ok_or_else(|| VolasError::Value("invalid MAVP range".into()))?;
    let source = MavpSource {
        prices: &real,
        selectors: &periods,
        coverage: start..end,
        keep_from: start,
    };
    Ok(codec
        .capture_mavp_pass(&source, start..end, &[], &workspace)?
        .values)
}

impl Mavp {
    pub(super) fn new(args: &[ArgValue]) -> Self {
        Self {
            min_period: arg_usize(args, 0),
            max_period: arg_usize(args, 1),
            matype: arg_usize(args, 2),
        }
    }

    pub(super) fn kernel(&self) -> Result<IndicatorKernel> {
        let matype = volas_compute::metadata::MaKind::from_matype(self.matype)
            .ok_or_else(|| VolasError::Value(format!("invalid MAVP matype {}", self.matype)))?;
        Ok(IndicatorKernel::Mavp {
            min_period: self.min_period,
            max_period: self.max_period,
            matype,
        })
    }

    pub(super) fn codec(&self, options: IndicatorOptions) -> Result<(IndicatorCodec, Clock)> {
        let codec = IndicatorCodec::new(self.kernel()?, options)?;
        let clock = codec.clock();
        Ok((codec, clock))
    }
}

/// A stage may read its operands directly even when the chain's checkpoint
/// must carry the prices for a later replay without those frame rows.
fn holds_raw_operands(
    frame: Frame<'_>, series: &[crate::types::BoundNode], defaults: &[&str],
) -> bool {
    defaults.iter().enumerate().all(|(slot, default)| match crate::exec::operand(series, slot) {
        None => frame.has_column(default),
        Some(Node::Data(_) | Node::Scalar(_)) => true,
        Some(Node::Name(name)) => frame.has_column(name),
        _ => false,
    })
}

pub(super) fn reads_raw(frame: Frame<'_>, node: &Ast) -> bool {
    let Plan::Own(cmd) = node.continuation() else { return false; };
    cmd.name == "mavp" && holds_raw_operands(frame, &cmd.series, cmd.args.spec.series)
}

pub(super) fn keep_from(
    frame: Frame<'_>,
    cmd: &super::BoundCommand<'_>,
    start: usize,
    end: usize,
) -> usize {
    if !frame.retains_stage_inputs() && holds_raw_operands(frame, cmd.series, cmd.spec.series) {
        start
    } else {
        end
    }
}

pub(super) fn resume_start(
    frame: Frame<'_>,
    command: &crate::types::Command<crate::types::Bound>,
    row: usize,
    since: usize,
) -> usize {
    let history = since.saturating_sub(frame.origin());
    if holds_raw_operands(frame, &command.series, command.args.spec.series) {
        history
    } else {
        history.max(super::window_start(command, row))
    }
}

pub(super) fn source<'a>(
    inputs: &'a TypedInputs<'_>,
    ops: &Operands<'_>,
    keep_from: usize,
) -> Result<MavpSource<'a>> {
    let (origin, _) = inputs.capture_range(ops).expect("aligned MAVP coverage");
    let [prices, selectors, ..] = inputs.columns();
    let end = origin
        .checked_add(prices.len())
        .ok_or_else(|| VolasError::Value("invalid MAVP range".into()))?;
    Ok(MavpSource {
        prices,
        selectors,
        coverage: origin..end,
        keep_from: keep_from.max(origin),
    })
}

pub(super) fn capture(
    codec: &IndicatorCodec,
    source: &MavpSource<'_>,
    rows: Range<usize>,
    marks: &[usize],
    workspace: &AdmittedWorkspace,
    packed: Option<&Ast>,
) -> Result<volas_compute::resume::KernelPass> {
    workspace.check(rows.len(), codec.mavp_quote_scratch_bytes(rows.len())?)?;
    let quote = codec.quote_mavp(source, rows.clone(), marks, workspace)?;
    if let Some(node) = packed {
        require_packed_prices(node, quote.after_retained_prices)?;
    }
    super::anchor_plan::AnchorPlan::check_mavp_capture(&quote, rows.len(), marks.len(), workspace)?;
    codec.capture_mavp_pass(source, rows, marks, workspace)
}

/// The expression's replay reach bounds each packed covered stage's price history.
pub(super) fn packed_price_limit(node: &Ast) -> usize {
    crate::lookback::reach(node).lead()
}

fn require_packed_prices(node: &Ast, prices: usize) -> Result<()> {
    let limit = packed_price_limit(node);
    if prices > limit {
        return Err(super::window_context::dormant_mavp_history_error(
            &crate::stringify(node), &format!("the covered MAVP stage needs {prices} retained prices and the replay reach allows {limit}"),
        ));
    }
    Ok(())
}

pub(super) fn capture_record(
    ops: &Operands<'_>, cmd: &super::BoundCommand<'_>, codec: &IndicatorCodec, packed: Option<&Ast>,
) -> Result<Vec<f64>> {
    let inputs = TypedInputs::for_capture(ops, cmd)?;
    let storage = ops.frame().with_resident(inputs.bytes).storage();
    let end = ops.origin() + ops.len();
    let source = source(&inputs, ops, end)?;
    let pass = capture(codec, &source, ops.origin()..end, &[], &storage, packed)?;
    super::state::wrap_typed(
        ops.frame().with_resident(inputs.bytes + pass.values.allocated_bytes()
            + (pass.before.capacity() + pass.after.capacity()) as u128 * 8),
        &pass.after,
    )
}

pub(crate) fn required_raw_from(
    node: &Ast,
    options: IndicatorOptions,
    record: &[f64],
) -> Result<Option<usize>> {
    let Plan::Own(cmd) = node.continuation() else {
        return Ok(None);
    };
    let Some((codec, _)) = super::recurrence::typed_codec(&super::bound(cmd), options)? else {
        return Ok(None);
    };
    if codec.retention_policy() != RetentionPolicy::CoveredPrefix {
        return Ok(None);
    }
    let words = super::state::typed_words(record)
        .ok_or_else(|| VolasError::Value("invalid MAVP checkpoint".into()))?;
    codec.retained_prefix_end(words.len(), |i| words[i])
}

pub(super) fn seal_record_in(
    frame: Frame<'_>,
    node: &Ast,
    record: &[f64],
    end: usize,
    keep_from: usize,
) -> Result<Option<Vec<f64>>> {
    let Some(needed) = required_raw_from(node, frame.options(), record)? else {
        return Ok(None);
    };
    let keep_from = keep_from.min(frame.origin() + end);
    if needed >= keep_from {
        return Ok(None);
    }
    let Plan::Own(command) = node.continuation() else {
        unreachable!("owned MAVP command");
    };
    let cmd = super::bound(command);
    let Some((codec, _)) = super::recurrence::typed_codec(&cmd, frame.options())? else {
        return Ok(None);
    };
    let words = super::state::typed_words(record).expect("verified MAVP checkpoint");
    let structural =
        size_of_val(record) as u128 + crate::live::Checkpoint::binding_storage_for_batch(1);
    let frame = frame.with_resident(structural);
    let ops = Operands::rows(
        frame,
        cmd.series,
        needed.saturating_sub(frame.origin()),
        end,
    );
    let mut work =
        Continuation::restore(frame, &cmd, &codec, words, &ops, keep_from)?.ok_or_else(|| {
            VolasError::Shape("MAVP checkpoint is missing the raw rows to retain".into())
        })?;
    let [prices, selectors, ..] = work.inputs.columns();
    let source = MavpSource {
        prices,
        selectors,
        coverage: work.coverage.clone(),
        keep_from: work.keep_from,
    };
    let quote = codec.quote_mavp_retention(&work.state, &source)?;
    work.activity_bytes = quote.peak_state_bytes + quote.retained_price_bytes;
    work.workspace
        .check(end, work.activity_bytes + (quote.words as u128 + 1) * 8)?;
    codec.retain_mavp_prefix(&mut work.state, &source, &work.workspace)?;
    work.write(&work.workspace, 0).map(Some)
}

pub(super) fn seal_endpoints(
    frame: Frame<'_>,
    node: &Ast,
    end: usize,
    after: Option<Vec<f64>>,
    before: Option<Vec<f64>>,
) -> Result<super::states::EndpointWords> {
    if !matches!(node.continuation(), Plan::Own(_)) || !super::uses_covered_prefix(node) {
        return Ok((after, before));
    }
    let seal = |end, words: Option<Vec<f64>>, sibling| -> Result<Option<Vec<f64>>> {
        let Some(words) = words else {
            return Ok(None);
        };
        let sealed = seal_record_in(
            frame.with_resident(sibling),
            node,
            &words,
            end,
            frame.origin() + end,
        )?;
        Ok(Some(sealed.unwrap_or(words)))
    };
    let after = seal(end, after, word_bytes(before.as_ref()))?;
    let before = seal(end.saturating_sub(1), before, word_bytes(after.as_ref()))?;
    Ok((after, before))
}

pub(super) struct Continuation<'a, 'input> {
    codec: &'a IndicatorCodec,
    inputs: TypedInputs<'input>,
    coverage: Range<usize>,
    keep_from: usize,
    state: IndicatorState,
    workspace: AdmittedWorkspace,
    activity_bytes: u128,
}

impl<'a, 'input> Continuation<'a, 'input> {
    pub(super) fn restore(
        frame: Frame<'_>,
        cmd: &super::BoundCommand<'_>,
        codec: &'a IndicatorCodec,
        words: &[f64],
        ops: &'input Operands<'_>,
        keep_from: usize,
    ) -> Result<Option<Self>> {
        let Some(retained) = codec.retained_prefix_end(words.len(), |i| words[i])? else {
            return Ok(None);
        };
        if retained < ops.origin() {
            return Ok(None);
        }
        let inputs = TypedInputs::for_capture(ops, cmd)?;
        let source = source(&inputs, ops, keep_from)?;
        if source.coverage.start > retained {
            return Ok(None);
        }
        let workspace = frame.with_resident(inputs.bytes).storage();
        let state = codec.restore(words, &workspace)?;
        let quote = codec.quote_mavp_retention(
            &state,
            &MavpSource {
                keep_from: source.coverage.start,
                coverage: source.coverage.clone(),
                prices: source.prices,
                selectors: source.selectors,
            },
        )?;
        Ok(Some(Self {
            codec,
            coverage: source.coverage,
            keep_from: source.keep_from,
            inputs,
            state,
            workspace,
            activity_bytes: quote.peak_state_bytes + quote.retained_price_bytes,
        }))
    }

    pub(super) fn workspace(&self) -> &AdmittedWorkspace {
        &self.workspace
    }

    pub(super) fn admit_output(&self, rows: usize) -> Result<()> {
        let output = volas_core::BufferKind::FixedColumn {
            dtype: volas_core::DType::F64,
            rows,
            spare: 0,
            validity: volas_core::ValiditySpec::Bitmap { rows },
        };
        self.workspace.check(
            rows,
            output.bytes()
                + output.vec_column_owner_bytes().expect("MAVP output")
                + rows as u128
                + self.activity_bytes,
        )
    }

    pub(super) fn resume_rows(&mut self, rows: Range<usize>) -> Result<Option<(Column, Vec<f64>)>> {
        self.admit_output(rows.len())?;
        let workspace = self.workspace.clone();
        let values = continued!(super::recurrence::collect_rows(rows, volas_core::DType::F64, &workspace,
            |_, workspace| self.advance(workspace).map(Some),
        )?);
        let words = self.write(&workspace, values.allocated_bytes())?;
        Ok(Some((values, words)))
    }

    pub(super) fn advance(&mut self, workspace: &AdmittedWorkspace) -> Result<Option<f64>> {
        let [prices, selectors, ..] = self.inputs.columns();
        let source = MavpSource {
            prices,
            selectors,
            coverage: self.coverage.clone(),
            keep_from: self.keep_from,
        };
        let quote = self.codec.quote_mavp_step(&self.state, &source)?;
        self.activity_bytes = quote.peak_state_bytes + quote.retained_price_bytes;
        workspace.check(1, self.activity_bytes + (quote.words as u128 + 1) * 8)?;
        self.codec.advance_mavp(&mut self.state, &source, workspace)
    }

    pub(super) fn write(&self, workspace: &AdmittedWorkspace, resident: u128) -> Result<Vec<f64>> {
        write(
            self.codec,
            &self.state,
            workspace,
            resident + self.activity_bytes,
        )
    }

    pub(super) fn replay_packed_stage(
        &mut self, node: &Ast, len: usize, mark: Option<usize>,
    ) -> Result<(Column, Option<Vec<f64>>)> {
        let workspace = self.workspace.clone();
        let mut saved: Option<Vec<f64>> = None;
        let values = super::recurrence::collect_rows(0..len, volas_core::DType::F64, &workspace, |row, workspace| {
            let next = self.advance(&workspace.with_resident(word_bytes(saved.as_ref())))?;
            if mark == Some(row + 1) {
                require_packed_prices(node, self.codec.mavp_retained_prices(&self.state)?)?;
                saved = Some(self.write(workspace, 0)?);
            }
            Ok(Some(next))
        })?.expect("covered stages always resume");
        Ok((values, saved))
    }
}

fn write(
    codec: &IndicatorCodec,
    state: &IndicatorState,
    workspace: &AdmittedWorkspace,
    resident: u128,
) -> Result<Vec<f64>> {
    let width = state
        .word_len()
        .checked_add(1)
        .ok_or_else(|| volas_core::materialization::capacity_overflow("directive state words"))?;
    let mut words = workspace.alloc_vec(width, resident)?;
    words.resize(width, 0.0);
    words[0] = super::state::TYPED_NODE;
    codec.write_words(state, &mut words[1..])?;
    Ok(words)
}

#[expect(
    clippy::too_many_arguments,
    reason = "covered refresh needs the resolved range, mark and existing endpoint"
)]
pub(super) fn resume_cache(
    frame: Frame<'_>,
    cmd: &super::BoundCommand<'_>,
    codec: &IndicatorCodec,
    words: &[f64],
    rows: Range<usize>,
    mark: Option<usize>,
    start: usize,
    resident: u128,
    budget: &mut volas_core::MemoryBudget,
) -> Result<Option<CacheResume>> {
    let storage = super::plan::DirectiveExecPlan::covered_workspace(
        rows.len(),
        frame.resident(),
        budget,
    )?;
    let frame = frame
        .with_storage(&storage)
        .with_resident(frame.resident());
    let origin = frame.origin();
    let ops = Operands::rows(frame, cmd.series, start, rows.end);
    let keep = keep_from(frame, cmd, ops.origin(), origin + rows.end);
    let work = continued!(Continuation::restore(frame, cmd, codec, words, &ops, keep)?);
    work.admit_output(rows.len())?;
    let storage = work.workspace().clone();
    let activity_bytes = work.activity_bytes;
    super::recurrence::finish_cache_resume(
        work,
        storage,
        activity_bytes,
        volas_core::DType::F64,
        rows,
        mark,
        resident,
        budget,
        |work, extra, output_bytes| work.write(&work.workspace().with_resident(output_bytes), extra),
        |work, _, extra, storage| work.advance(&storage.with_resident(extra)).map(Some),
    )
}

fn word_bytes(words: Option<&Vec<f64>>) -> u128 {
    words.map_or(0, Vec::capacity) as u128 * 8
}

#[cfg(test)]
mod tests {
    use super::*;
    use volas_core::{DataFrame, MemoryBudget};

    #[test]
    fn a_restored_warm_checkpoint_survives_output_allocation_refusal() {
        let data = DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![Column::f64(vec![10.0, 20.0, 30.0]), Column::f64(vec![2.0; 3])],
            None,
        ).unwrap();
        let mut budget = MemoryBudget::host_default();
        let options = IndicatorOptions::default();
        let ast = crate::parse("mavp:2,8,1@close,p").unwrap();
        let node = crate::bind::bind_for_execution(&data, &ast).unwrap();
        let Plan::Own(command) = node.continuation() else { panic!("expected a covered indicator"); };
        let cmd = super::super::bound(command);
        let (codec, _) = super::super::recurrence::typed_codec(&cmd, options).unwrap().unwrap();
        let prefix = data.slice_data(0, 1).unwrap();
        let (_, before, _, _) = crate::owner_cases::PeriodicCapture::new(&prefix, &ast, options).run(&mut budget).unwrap();
        let before = before.unwrap();
        let (_, expected, _, _) = crate::owner_cases::PeriodicCapture::new(&data, &ast, options).run(&mut budget).unwrap();
        let expected = expected.unwrap();
        let workspace = budget.workspace("MAVP warm-up");
        let frame = Frame::new(&data, &workspace).with_options(options);
        let ops = Operands::rows(frame, cmd.series, 0, 3);
        let words = super::super::state::typed_words(&before).unwrap();
        let mut work = Continuation::restore(frame, &cmd, &codec, words, &ops, 0).unwrap().unwrap();
        let committed = budget.committed();
        let cursor = work.state.cursor();
        let mut output = vec![-0.0_f64];
        let (result, fired) = crate::test_allocation::refuse_next_layout(
            2 * size_of::<f64>(), align_of::<f64>(), || work.resume_rows(1..3),
        );
        if let Ok(Some((values, _))) = &result {
            output.extend_from_slice(values.as_f64().unwrap());
        }
        assert!(fired, "expected both output words to reach their allocation");
        assert!(matches!(result, Err(VolasError::Memory(message))
            if message == "cannot reserve 2 directive continuation output values"));
        assert_eq!(budget.committed(), committed);
        assert_eq!(work.state.cursor(), cursor);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].to_bits(), (-0.0_f64).to_bits());
        let after_refusal = work.write(&workspace, 0).unwrap();
        assert!(after_refusal.iter().map(|word| word.to_bits()).eq(before.iter().map(|word| word.to_bits())));

        let (values, after) = work.resume_rows(1..3).unwrap().unwrap();
        assert_eq!(values.null_count(), 2);
        assert!(after.iter().map(|word| word.to_bits()).eq(expected.iter().map(|word| word.to_bits())));
    }

    #[test]
    fn compact_endpoints_and_marks_use_absolute_operand_coverage() {
        let prices = Column::f64((0..3200).map(|row| 100.0 + f64::from(row).sin()).collect());
        let selectors = Column::f64(
            (0..3200)
                .map(|row| if row % 2 == 0 { 3.0 } else { 7.0 })
                .collect(),
        );
        let df = volas_core::DataFrame::new(
            vec!["close".into(), "p".into()],
            vec![prices, selectors],
            None,
        )
        .unwrap();
        let node = crate::parse("mavp:2,3000,1@close,p").unwrap();
        let node = crate::bind::bind_for_execution(&df, &node).unwrap();
        let ws = super::super::plan::DirectiveExecPlan::execution(
            &df,
            &node,
            df.height(),
            volas_compute::IndicatorOptions::default(),
            super::super::plan::ExecMode::WithStates,
        )
        .unwrap();
        let frame = Frame::new(&df, &ws).with_origin(100);
        let (_, after, before, points) =
            super::super::states::execute_marked(frame, &node, &[3100]).unwrap();
        let after = after.unwrap();
        let before = before.unwrap();
        let math_words = |state: &[f64]| super::super::state::typed_words(state).unwrap().len();
        assert_eq!((math_words(&after), math_words(&before)), (71, 71));
        let (mark, words) = points.iter().next().unwrap();
        assert_eq!(mark, 3100);
        assert_eq!(
            required_raw_from(&node, frame.options(), words).unwrap(),
            Some(100)
        );
        let sealed = seal_record_in(frame, &node, words, mark, 2990)
            .unwrap()
            .unwrap();
        assert_eq!(
            required_raw_from(&node, frame.options(), &sealed).unwrap(),
            Some(2990)
        );
        assert!(seal_record_in(frame, &node, &sealed, mark, 2990)
            .unwrap()
            .is_none());
    }
}
