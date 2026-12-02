//! The import admission's memory budget. Arrow can declare cells no memory backs — a
//! `null` column has no buffers at all, and a dictionary's keys repeat its values — so
//! a few kilobytes of valid input can name terabytes. An allocator that overcommits
//! (macOS, Linux) grants such a reservation and the process dies touching it; so an
//! import counts the bytes it would materialize before it allocates any of them, and
//! refuses past its budget.

use std::sync::OnceLock;

use arrow_schema::ArrowError;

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

/// The host's physical memory in bytes, queried once. Where the platform offers no
/// query, the largest single allocation (`isize::MAX`) bounds an import instead.
fn host_memory() -> u64 {
    static HOST: OnceLock<u64> = OnceLock::new();
    *HOST.get_or_init(|| physical_memory().unwrap_or(isize::MAX as u64))
}

#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn physical_memory() -> Option<u64> {
    // SAFETY: `sysconf` reads a system configuration value; it takes no memory.
    let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    Some(u64::try_from(pages).ok()?.saturating_mul(u64::try_from(size).ok()?)).filter(|&bytes| bytes > 0)
}

#[cfg(windows)]
fn physical_memory() -> Option<u64> {
    /// `MEMORYSTATUSEX` (Win32 `sysinfoapi.h`).
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: std::mem::size_of::<MemoryStatus>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: a `MEMORYSTATUSEX` whose `dwLength` names its size, as the call requires.
    let done = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    done.then_some(status.total_phys).filter(|&bytes| bytes > 0)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple", windows)))]
fn physical_memory() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_the_host_memory_unless_max_bytes_tightens_it() {
        let host = host_memory();
        assert!(host > 0 && host == physical_memory().unwrap_or(isize::MAX as u64), "{host}");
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
