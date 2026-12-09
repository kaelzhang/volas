//! Bound MAVP inputs and its compute-owned mathematical activity.

use super::recurrence::{row_output_bytes, CacheResume, TypedInputs};
use crate::exec::arg_usize;
use crate::operands::{Frame, Operands};
use crate::types::ArgValue;
use crate::types::{Ast, Continuation as Plan, Node};
use std::ops::Range;
use volas_compute::resume::{IndicatorCodec, IndicatorKernel, IndicatorState, MavpSource};
use volas_core::dataframe::StateBuffer;
use volas_core::materialization::{AdmittedWorkspace, MemoryBudget};
use volas_core::{Clock, Column, IndicatorOptions, Result, Validity, VolasError};

pub(super) struct Mavp {
    min_period: usize,
    max_period: usize,
    matype: usize,
}

pub(crate) fn values(ops: &Operands<'_>, args: &[ArgValue]) -> Result<Column> {
    let real = ops.column(0, "close")?;
    let resident = if let std::borrow::Cow::Owned(column) = &real {
        column.storage_bytes()
    } else {
        0
    };
    let periods = ops.column_in(1, "", resident)?;
    let resident = resident
        + if let std::borrow::Cow::Owned(column) = &periods {
            column.storage_bytes()
        } else {
            0
        };
    let frame = ops.frame().with_resident(resident);
    let (codec, _) = Mavp::new(args).codec(frame.options())?;
    let workspace = match frame.storage() {
        Some(workspace) => workspace,
        None => super::plan::DirectiveExecPlan::mavp_workspace(
            ops.len(),
            frame.resident(),
            &mut MemoryBudget::host_default(),
        )?
        .with_resident(frame.resident()),
    };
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

    pub(super) fn codec(&self, options: IndicatorOptions) -> Result<(IndicatorCodec, Clock)> {
        let kernel = IndicatorKernel::Mavp {
            min_period: self.min_period,
            max_period: self.max_period,
            matype: self.matype,
        };
        let codec = IndicatorCodec::new(kernel, options)?;
        let clock = codec.clock();
        Ok((codec, clock))
    }
}

/// Direct inputs remain available as raw frame rows. Derived operands and
/// chain slots can disappear when their evaluation window moves.
fn holds_raw_operands(
    frame: Frame<'_>, series: &[crate::types::BoundNode], defaults: &[&str],
) -> bool {
    !frame.is_chain_stage()
        && defaults.iter().enumerate().all(|(slot, default)| {
            match crate::exec::operand(series, slot) {
                None => frame.has_column(default),
                Some(Node::Data(_) | Node::Scalar(_)) => true,
                Some(Node::Name(name)) => frame.has_column(name),
                _ => false,
            }
        })
}

pub(super) fn keep_from(
    frame: Frame<'_>,
    cmd: &super::BoundCommand<'_>,
    start: usize,
    end: usize,
) -> usize {
    if holds_raw_operands(frame, cmd.series, cmd.spec.series) {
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

pub(crate) fn contains(node: &Ast) -> bool {
    match node.continuation() {
        Plan::Own(command) => command.name == "mavp",
        Plan::Chain(chain) => chain.nodes.iter().any(contains),
        Plan::None => false,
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
) -> Result<volas_compute::pass::KernelPass> {
    workspace.check(rows.len(), codec.mavp_quote_scratch_bytes(rows.len())?)?;
    let quote = codec.quote_mavp(source, rows.clone(), marks, workspace)?;
    super::anchor_plan::AnchorPlan::check_mavp_capture(&quote, rows.len(), marks.len(), workspace)?;
    codec.capture_mavp_pass(source, rows, marks, workspace)
}

pub(crate) fn required_raw_from(
    node: &Ast,
    options: IndicatorOptions,
    record: &[f64],
) -> Result<Option<usize>> {
    let Plan::Own(cmd) = node.continuation() else {
        return Ok(None);
    };
    if cmd.name != "mavp" {
        return Ok(None);
    }
    let (codec, _) = Mavp::new(&cmd.args.values).codec(options)?;
    let words = super::state::typed_words(record)
        .ok_or_else(|| VolasError::Value("invalid MAVP checkpoint".into()))?;
    codec.mavp_retained_to(words.len(), |i| words[i]).map(Some)
}

pub(super) fn seal_record(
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
    let codec = Mavp::new(cmd.args).codec(frame.options())?.0;
    let words = super::state::typed_words(record).expect("verified MAVP checkpoint");
    let structural =
        size_of_val(record) as u128 + volas_core::Checkpoint::binding_storage_for_batch(1);
    let frame = frame.with_resident(structural);
    let storage = frame
        .storage()
        .is_none()
        .then(|| {
            super::plan::DirectiveExecPlan::mavp_workspace(
                end,
                frame.resident(),
                &mut MemoryBudget::host_default(),
            )
        })
        .transpose()?;
    let frame = if let Some(storage) = &storage {
        frame
            .with_storage(Some(storage))
            .with_resident(frame.resident())
    } else {
        frame
    };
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
    if !matches!(node.continuation(), Plan::Own(cmd) if cmd.name == "mavp") {
        return Ok((after, before));
    }
    let seal = |end, words: Option<Vec<f64>>, sibling| -> Result<Option<Vec<f64>>> {
        let Some(words) = words else {
            return Ok(None);
        };
        let sealed = seal_record(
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
        let retained = codec.mavp_retained_to(words.len(), |i| words[i])?;
        if retained < ops.origin() {
            return Ok(None);
        }
        let inputs = TypedInputs::for_capture(ops, cmd)?;
        let source = source(&inputs, ops, keep_from)?;
        if source.coverage.start > retained {
            return Ok(None);
        }
        let workspace = frame
            .with_resident(inputs.bytes)
            .storage()
            .expect("admitted MAVP continuation");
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
        .ok_or_else(|| VolasError::Memory("directive state words overflow".into()))?;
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
) -> Result<Option<CacheResume>> {
    let storage = super::plan::DirectiveExecPlan::mavp_workspace(
        rows.len(),
        frame.resident(),
        &mut MemoryBudget::host_default(),
    )?;
    let frame = frame
        .with_storage(Some(&storage))
        .with_resident(frame.resident());
    let origin = frame.origin();
    let ops = Operands::rows(frame, cmd.series, start, rows.end);
    let keep = keep_from(frame, cmd, ops.origin(), origin + rows.end);
    let mut work = continued!(Continuation::restore(frame, cmd, codec, words, &ops, keep)?);
    work.admit_output(rows.len())?;
    let storage = work.workspace().clone();
    let mut values = storage.alloc_vec(rows.len(), 0)?;
    let mut valid = storage.alloc_vec(rows.len(), values.capacity() as u128 * 8)?;
    let output_bytes = row_output_bytes(&values, &valid, rows.len());
    storage.check(rows.len(), output_bytes + work.activity_bytes)?;
    let storage = storage.with_resident(output_bytes);
    let mut before = None;
    let mut marked = None;
    for row in rows.clone() {
        let marked_bytes = word_bytes(marked.as_ref());
        if row + 1 == rows.end {
            before = Some(work.write(&storage, marked_bytes)?);
        }
        let before_bytes = word_bytes(before.as_ref());
        let value = work.advance(&storage.with_resident(marked_bytes + before_bytes))?;
        values.push(value.unwrap_or_default());
        valid.push(value.is_some());
        if mark == Some(row + 1) {
            marked = Some(work.write(&storage, before_bytes)?);
        }
    }
    let after = work.write(
        &storage,
        word_bytes(before.as_ref()) + word_bytes(marked.as_ref()),
    )?;
    drop(work);
    let output = Column::f64_with(values, Validity::from_valid_iter(rows.len(), valid)?)?;
    let [Some(final_state), Some(before_last)] = StateBuffer::word_pair_in_budget(
        [Some(after), before],
        resident + output.allocated_bytes() + word_bytes(marked.as_ref()),
        &mut MemoryBudget::host_default(),
    )?
    else {
        unreachable!("covered cache has two endpoints");
    };
    Ok(Some(CacheResume {
        output,
        final_state,
        before_last,
        marked,
    }))
}

fn word_bytes(words: Option<&Vec<f64>>) -> u128 {
    words.map_or(0, Vec::capacity) as u128 * 8
}

#[cfg(test)]
mod tests {
    use super::*;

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
        .unwrap()
        .with_origin(100)
        .unwrap();
        let node = crate::parse("mavp:2,3000,1@close,p").unwrap();
        let node = crate::bind::bind_for_execution(&df, &node).unwrap();
        let frame = Frame::from(&df);
        let (_, after, before, points) =
            super::super::states::execute_marked(frame, &node, &[3100]).unwrap();
        let after = after.unwrap();
        let before = before.unwrap();
        let math_words = |state: &[f64]| super::super::state::typed_words(state).unwrap().len();
        assert_eq!((math_words(&after), math_words(&before)), (63, 63));
        let (mark, words) = points.iter().next().unwrap();
        assert_eq!(mark, 3100);
        assert_eq!(
            required_raw_from(&node, frame.options(), words).unwrap(),
            Some(100)
        );
        let sealed = seal_record(frame, &node, words, mark, 2990)
            .unwrap()
            .unwrap();
        assert_eq!(
            required_raw_from(&node, frame.options(), &sealed).unwrap(),
            Some(2990)
        );
        assert!(seal_record(frame, &node, &sealed, mark, 2990)
            .unwrap()
            .is_none());
    }
}
