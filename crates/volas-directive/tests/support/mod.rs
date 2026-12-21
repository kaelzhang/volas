//! Shared budget fixtures for `volas-directive` integration tests.

#![allow(dead_code, unused_imports)]

pub use volas_core::materialization::test_support::{
    assert_exact_cap_boundary, assert_reclaimed, capped_budget, tracked_budget,
};
