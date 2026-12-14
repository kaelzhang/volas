//! Proofs for the carried rows of a cached column.

use volas_core::materialization::state::{share_bytes, StateShare};
use volas_core::{MemoryBudget, Result};

use super::{CheckpointBinding, CheckpointPhase, ComputedMeta, LiveFrame};

type Bindings = [Option<CheckpointBinding>; 2];

#[derive(Debug)]
pub(super) struct StateProof {
    forming: CheckpointBinding,
    closed: CheckpointBinding,
}

impl StateProof {
    fn new(binding: CheckpointBinding) -> Self {
        Self {
            forming: CheckpointBinding { phase: CheckpointPhase::Forming, ..binding.clone() },
            closed: CheckpointBinding { phase: CheckpointPhase::Closed, ..binding },
        }
    }
}

pub(super) type StateProofs = StateShare<[Option<StateProof>; 2]>;
pub(super) const STATE_PROOF_BYTES: u128 = share_bytes::<[Option<StateProof>; 2]>() as u128;

pub(super) fn own_state_proofs_in(bindings: Bindings, budget: &MemoryBudget) -> Result<Option<StateProofs>> {
    if bindings.iter().all(Option::is_none) {
        return Ok(None);
    }
    const ROLE: &str = "computed endpoint proofs";
    budget.check_transient(1, STATE_PROOF_BYTES, ROLE)?;
    StateShare::try_new(bindings.map(|binding| binding.map(StateProof::new)), None, ROLE).map(Some)
}

pub(super) struct PreparedStateProofs {
    bindings: Bindings,
    replacement: Option<StateProofs>,
}

impl PreparedStateProofs {
    pub(super) fn replaces(&self) -> bool {
        self.replacement.is_some()
    }

    pub(super) fn land(self, meta: &mut ComputedMeta) {
        if let Some(proofs) = self.replacement {
            meta.state_bindings = Some(proofs);
        } else {
            let proofs = meta.state_bindings.as_mut().and_then(StateShare::get_mut).expect("exclusive endpoint proofs");
            *proofs = self.bindings.map(|binding| binding.map(StateProof::new));
        }
    }
}

impl LiveFrame {
    pub(super) fn prepare_step_proofs(
        &mut self,
        name: &str,
        prior: CheckpointBinding,
        budget: &MemoryBudget,
    ) -> Result<PreparedStateProofs> {
        let next = self.checkpoint_binding(prior.key.clone(), prior.options, prior.history_start, prior.covered.end + 1)?;
        self.computed.get_mut(name).expect("lent by this call").stage_state_proofs_in([Some(next), Some(prior)], budget)
    }
}

impl ComputedMeta {
    pub(super) fn proof_at(&self, end: usize, forming: bool) -> Option<&CheckpointBinding> {
        self.state_bindings.as_ref()?.get().iter().flatten()
            .find(|proof| proof.closed.covered.end == end)
            .map(|proof| if forming { &proof.forming } else { &proof.closed })
    }

    pub(super) fn stage_state_proofs_in(&mut self, bindings: Bindings, budget: &MemoryBudget) -> Result<PreparedStateProofs> {
        let replacement = if self.state_bindings.as_mut().and_then(StateShare::get_mut).is_some() {
            None
        } else {
            own_state_proofs_in(bindings.clone(), budget)?
        };
        Ok(PreparedStateProofs { bindings, replacement })
    }
}

#[cfg(test)]
mod tests {
    use volas_compute::StateWords;
    use volas_core::{Column, DataFrame, MaterializationPlan, MemoryBudget, Scalar, VolasError};
    use volas_compute::IndicatorOptions;

    use super::STATE_PROOF_BYTES;
    use super::super::{CachePublication, CacheStates, LiveFrame, StateBuffer};
    use crate::{parse, PreparedCache};

    fn ema_live(values: &[f64]) -> LiveFrame {
        let df = DataFrame::new(
            vec!["close".to_owned()],
            vec![Column::f64(values.to_vec())],
            None,
        )
        .unwrap();
        LiveFrame::new(df).unwrap()
    }

    #[test]
    fn publish_computed_in_enforces_state_proof_budget() {
        let mut live = ema_live(&[10.0, 11.0, 12.0, 13.0]);
        let node = parse("ema:2").unwrap();
        let mut host = MemoryBudget::host_default();
        let prepared =
            PreparedCache::prepare_in(&live, &node, "ema", 0, IndicatorOptions::default(), &mut host).unwrap();
        let mut tight = MemoryBudget::with_cap(Some(STATE_PROOF_BYTES as u64 - 1));
        let err = prepared.publish_in(&mut live, &mut tight).unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error when budget is below STATE_PROOF_BYTES, got {err:?}"
        );
    }

    #[test]
    fn publish_rows_replay_enforces_state_proof_budget() {
        let mut live = ema_live(&[10.0, 11.0, 12.0, 13.0]);
        let node = parse("ema:2").unwrap();
        let mut host = MemoryBudget::host_default();
        PreparedCache::prepare_in(&live, &node, "ema", 0, IndicatorOptions::default(), &mut host)
            .unwrap()
            .publish_in(&mut live, &mut host)
            .unwrap();
        let words: StateWords = volas_compute::StateWords::from_vec_in(vec![1.0, 2.0, 3.0], &mut volas_core::MemoryBudget::host_default()).unwrap();
        let extra = DataFrame::new(
            vec!["close".to_owned()],
            vec![Column::f64(vec![14.0])],
            None,
        )
        .unwrap();
        live.append_rows(&extra, &mut MemoryBudget::host_default()).unwrap();
        let tail = Column::f64(vec![13.5]);
        let stage_without_proof = live.computed["ema"].state_bytes()
            + tail.allocated_bytes()
            + words.allocated_bytes()
            + StateBuffer::FROZEN_HEADER_BYTES as u128
            + words.len() as u128 * 8;
        let source_binding = live
            .checkpoint_binding(
                live.computed["ema"].binding_key.clone(),
                live.computed["ema"].options,
                0,
                5,
            )
            .unwrap();
        let mut tight = MemoryBudget::with_cap(Some(stage_without_proof as u64));
        let err = live
            .publish_computed_in(
                "ema",
                CachePublication::Rows {
                    from: 4,
                    tail: &tail,
                    continues: true,
                    states: CacheStates::Replay {
                        states: [Some(&words), None],
                        pending: None,
                    },
                    anchors: Vec::new(),
                    pending: None,
                    source_binding: Some(source_binding),
                },
                &mut tight,
            )
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error when replay budget omits STATE_PROOF_BYTES, got {err:?}"
        );
    }

    #[test]
    fn advance_computed_in_enforces_shared_state_proof_budget() {
        let mut base = ema_live(&[10.0, 11.0, 12.0, 13.0]);
        let node = parse("ema:2").unwrap();
        let mut host = MemoryBudget::host_default();
        PreparedCache::prepare_in(&base, &node, "ema", 0, IndicatorOptions::default(), &mut host)
            .unwrap()
            .publish_in(&mut base, &mut host)
            .unwrap();
        let extra = DataFrame::new(
            vec!["close".to_owned()],
            vec![Column::f64(vec![14.0])],
            None,
        )
        .unwrap();

        let mut probe = base.try_clone(&mut MemoryBudget::host_default()).unwrap();
        probe.append_rows(&extra, &mut MemoryBudget::host_default()).unwrap();
        let mut observed_resident = 0u128;
        probe
            .advance_computed_in("ema", &host.workspace("shared step proof"), |frame, session| {
                session.step_words_in(frame, |_, words, _, next, _, resident| {
                    observed_resident = resident;
                    next.copy_from_slice(words);
                    Ok(Some(Scalar::F64(13.5)))
                })?;
                Ok(())
            })
            .unwrap();
        assert!(observed_resident > 0);

        let mut live = base.try_clone(&mut MemoryBudget::host_default()).unwrap();
        let _fork = live.try_clone(&mut MemoryBudget::host_default()).unwrap();
        live.append_rows(&extra, &mut MemoryBudget::host_default()).unwrap();
        let mut budget = MemoryBudget::with_cap(Some(observed_resident as u64));
        let mut plan = MaterializationPlan::new("shared step proof", 1);
        let slot = plan.push_workspace(0, observed_resident);
        let mut scope = budget.scope();
        let mut admitted = plan.admit(&mut scope).unwrap();
        let workspace = admitted.workspace(slot).unwrap();
        admitted.finish();
        scope.commit();
        let err = live
            .advance_computed_in("ema", &workspace, |frame, session| {
                session.step_words(frame, |_, words, _, next| {
                    next.copy_from_slice(words);
                    Ok(Some(Scalar::F64(13.5)))
                })?;
                Ok(())
            })
            .unwrap_err();
        assert!(
            matches!(err, VolasError::Memory(_)),
            "expected Memory error when workspace omits STATE_PROOF_BYTES for shared proofs, got {err:?}"
        );
    }
}
