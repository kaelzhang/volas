//! Streaming CSV reader and writer for `volas`.

mod inference;
mod read;
mod records;
mod write;

pub use read::*;
pub use write::{
    datetime_precision, fmt_f64_with, frame_to_csv_string, index_label_csv, write_csv,
    write_csv_path, WriteCsvOptions, MAX_FLOAT_PRECISION,
};
