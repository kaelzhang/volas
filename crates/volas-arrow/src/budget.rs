//! The import admission's memory budget. Arrow can declare cells no memory backs — a
//! `null` column has no buffers at all, and a dictionary's keys repeat its values — so
//! a few kilobytes of valid input can name terabytes. An allocator that overcommits
//! (macOS, Linux) grants such a reservation and the process dies touching it; so an
//! import counts the bytes it would materialize before it allocates any of them, and
//! refuses past its budget.

use arrow_schema::ArrowError;
use volas_core::host_memory;

/// How an Arrow import takes its data: whether it borrows or copies, and how many bytes
/// it may materialize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImportOptions {
    /// `false` borrows the buffers whose layout volas shares (dense numeric and
    /// ns-datetime data); `true` takes an owned snapshot. Other layouts are converted
    /// either way.
    pub copy: bool,
    /// The most bytes the import may materialize — every column of every batch, a
    /// borrowed column only for what it builds (its missing-value mask). `None` sets
    /// the budget to the host's physical memory, which a larger value does not raise.
    pub max_bytes: Option<u64>,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self { copy: crate::DEFAULT_IMPORT_COPY, max_bytes: None }
    }
}

/// The bytes of a missing-value mask over `len` cells: one bit per cell, in the 8-byte
/// words volas stores it in.
pub(crate) fn mask_bytes(len: usize) -> u128 {
    (len as u128).div_ceil(64) * 8
}

/// Admit an import that would materialize `bytes`: at most `max_bytes` and at most the
/// host's physical memory. Over either, a `ValueError`-mapped error naming the size.
pub(crate) fn admit(bytes: u128, options: ImportOptions) -> Result<(), ArrowError> {
    let host = host_memory();
    let over = match options.max_bytes.filter(|&max| max < host) {
        Some(max) if bytes > u128::from(max) => format!("max_bytes={max}"),
        None if bytes > u128::from(host) => format!("the host's physical memory of {host} bytes"),
        _ => return Ok(()),
    };
    Err(ArrowError::InvalidArgumentError(format!("the Arrow import would materialize {bytes} bytes, over {over}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_the_host_memory_unless_max_bytes_tightens_it() {
        let host = host_memory();
        let limit = |max_bytes| ImportOptions { copy: false, max_bytes };
        assert!(admit(u128::from(host), limit(None)).is_ok());
        let error = admit(u128::from(host) + 1, limit(None)).unwrap_err().to_string();
        assert!(error.contains(&format!("would materialize {} bytes, over the host's physical memory of {host} bytes", u128::from(host) + 1)), "{error}");
        // a larger max_bytes keeps the host's budget; a smaller one tightens it
        assert!(admit(u128::from(host) + 1, limit(Some(u64::MAX))).unwrap_err().to_string().contains("physical memory"));
        assert!(admit(10, limit(Some(10))).is_ok());
        let error = admit(11, limit(Some(10))).unwrap_err().to_string();
        assert!(error.contains("would materialize 11 bytes, over max_bytes=10"), "{error}");
        assert_eq!(ImportOptions::default(), limit(None));
    }

    #[test]
    fn a_mask_holds_one_bit_per_cell_in_whole_words() {
        assert_eq!([0, 1, 64, 65, 1 << 20].map(mask_bytes), [0, 8, 8, 16, 1 << 17]);
    }
}
