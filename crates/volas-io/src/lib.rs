//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! Streaming CSV reader and writer for `volas`.

mod inference;
mod read;
mod records;
mod write;

pub use read::*;
pub use write::{
    datetime_precision, frame_to_csv_string, index_label_csv, write_csv, write_csv_path,
    FloatFormat, WriteCsvOptions, MAX_FLOAT_PRECISION,
};
