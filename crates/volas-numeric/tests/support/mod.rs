#![allow(dead_code)]

pub use volas_numeric::{SpillAccount, SpillAccountHandle, SpillBudget, SpillExhausted};

pub mod spill_account;
pub use spill_account::{allowance, SharedSpillAccount};
