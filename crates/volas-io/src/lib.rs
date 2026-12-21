//! Internal sub-crate of [`volas`](https://crates.io/crates/volas); its API carries no stability promise — depend on `volas` instead.
//!
//! Streaming CSV reader and writer for `volas`.

mod error;
mod float_format;
mod inference;
mod read;
mod records;
mod write;

pub use error::IoError;
pub use float_format::{FloatFormat, MAX_FLOAT_PRECISION};
pub use read::{
    is_csv_delimiter, read_csv, read_csv_path_in, read_csv_reader_in, CsvIndexOptions,
    CsvIndexSelector, CsvReadSelection, DateParse, ReadCsvOptions, DEFAULT_NA_VALUES,
};
pub use volas_core::budget::HeldString;
pub use write::{
    datetime_precision, frame_to_csv_string, frame_to_csv_string_funded, index_label_csv,
    write_csv, write_csv_in, write_csv_path, write_csv_path_in, WriteCsvOptions,
};
