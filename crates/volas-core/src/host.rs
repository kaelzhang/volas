//! The host's physical memory: the materialization budget of every count that can be
//! declared with no memory behind it ([`crate::admit_storage`], the Arrow import's
//! budget). An allocator that overcommits (macOS, Linux) grants reservations far past
//! it, so a guard that waits for allocation failure never fires.

use std::sync::OnceLock;

/// The host's physical memory in bytes, queried once. Where the platform offers no
/// query, the largest single allocation (`isize::MAX`) bounds a materialization instead.
pub fn host_memory() -> u64 {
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
    fn the_host_memory_is_the_physical_memory_queried_once() {
        let host = host_memory();
        assert!(host > 0 && host == physical_memory().unwrap_or(isize::MAX as u64), "{host}");
        assert_eq!(host_memory(), host);
    }
}
