//! Pure `volas_core::materialization` workspace/credit tests.

use volas_core::materialization::{
    AdmittedWorkspace, MaterializationPlan, MemoryBudget, StateWorkspace,
};
use volas_core::VolasError;

fn workspace(bytes: u64) -> AdmittedWorkspace {
    let mut plan = MaterializationPlan::new("test state", 1);
    let slot = plan.push_workspace(0, u128::from(bytes));
    let mut budget = MemoryBudget::with_cap(Some(bytes));
    let mut scope = budget.scope();
    let mut admitted = plan.admit(&mut scope).unwrap();
    let workspace = admitted.workspace(slot).unwrap();
    admitted.finish();
    scope.commit();
    workspace
}

#[test]
fn a_second_redemption_of_the_same_upstream_credit_is_refused() {
    let upstream = workspace(128);
    let mut credit = upstream.state_credit("first", 0, 128).unwrap();
    let first = StateWorkspace::admit_in(&mut credit).unwrap();
    assert!(matches!(StateWorkspace::admit_in(&mut credit), Err(VolasError::Value(message))
        if message == "first: state grant already redeemed"));
    assert!(matches!(
        upstream.clone().state_credit("second", 0, 128),
        Err(VolasError::Memory(_))
    ));
    drop(first);
    assert!(matches!(StateWorkspace::admit_in(&mut credit), Err(VolasError::Value(message))
        if message == "first: state grant already redeemed"));
    assert!(upstream.state_credit("released allowance", 0, 128).is_ok());
}
