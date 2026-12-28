//! Memory in huge pages, where the system offers them on request. For large
//! tables that are read all over the place: with small pages the processor
//! keeps looking up addresses.

/// Asks for huge pages. To be called before the first write to the memory,
/// which decides about the kind of page.
///
/// Whole huge pages have to fit in, so small types need a matching alignment.
#[allow(unsafe_code)]
pub fn advise<T: ?Sized>(memory: &T) {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_int, c_void};
        unsafe extern "C" {
            fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
        }
        const PAGE: usize = 4096;
        const MADV_HUGEPAGE: c_int = 14;
        let start = std::ptr::from_ref(memory).cast::<u8>();
        let skipped = start.align_offset(PAGE);
        let length = size_of_val(memory).saturating_sub(skipped) / PAGE * PAGE;
        // SAFETY: only whole pages inside the allocation, whose content the
        // advice does not change. If the system refuses, small pages remain.
        unsafe { madvise(start.add(skipped).cast_mut().cast(), length, MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = memory;
}
