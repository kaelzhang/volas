use std::sync::{Arc, Mutex};

use super::{SpillAccount, SpillBudget, SpillExhausted};

pub struct TestSpillAccount {
    state: Mutex<(u128, u128)>,
}

pub fn allowance(limit: u128) -> (SpillBudget, Arc<TestSpillAccount>) {
    let account = Arc::new(TestSpillAccount { state: Mutex::new((limit, 0)) });
    account.set_cap(limit);
    (SpillBudget::with_account(account.clone()), account)
}

impl TestSpillAccount {
    pub fn set_cap(&self, limit: u128) {
        let mut state = self.state.lock().unwrap();
        assert!(state.1 <= limit);
        state.0 = limit;
    }
}

impl SpillAccount for TestSpillAccount {
    fn try_acquire(&self, bytes: u128) -> Result<(), SpillExhausted> {
        let mut state = self.state.lock().unwrap();
        state.1 = state.1.checked_add(bytes).filter(|&live| live <= state.0).ok_or(SpillExhausted)?;
        Ok(())
    }

    fn release(&self, bytes: u128) {
        self.state.lock().unwrap().1 -= bytes;
    }
}
