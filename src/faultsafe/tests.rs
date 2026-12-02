//! Test support for checked loads (fault handlers that call [`fixup`], and pages next to
//! an inaccessible page), and the tests of checked loads.

use core::ffi::c_void;

use super::*;

std::thread_local! {
    static FIXUPS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// The faults that the test handler fixed up on this thread. The handler runs on the
/// faulting thread, so tests that run in parallel don't see each other's faults.
pub(crate) fn fixups() -> usize {
    FIXUPS.with(core::cell::Cell::get)
}

fn count_fixup() {
    FIXUPS.with(|f| f.set(f.get() + 1));
}

/// Install SIGSEGV and SIGBUS handlers that call [`fixup`].
#[cfg(unix)]
pub(crate) fn install_fixup_handler() {
    extern "C" fn on_fault(sig: core::ffi::c_int, _info: *mut libc::siginfo_t, uc: *mut c_void) {
        // SAFETY: the kernel passes this handler's ucontext.
        if unsafe { fixup(uc) } {
            count_fixup();
            return;
        }
        // Not a checked load: let the fault repeat with the default action.
        // SAFETY: plain sigaction call.
        unsafe {
            let mut dfl: libc::sigaction = core::mem::zeroed();
            dfl.sa_sigaction = libc::SIG_DFL;
            libc::sigaction(sig, &dfl, core::ptr::null_mut());
        }
    }
    // SAFETY: plain sigaction calls.
    unsafe {
        let mut act: libc::sigaction = core::mem::zeroed();
        act.sa_sigaction = on_fault as *const () as usize;
        act.sa_flags = libc::SA_SIGINFO;
        for sig in [libc::SIGSEGV, libc::SIGBUS] {
            assert_eq!(libc::sigaction(sig, &act, core::ptr::null_mut()), 0);
        }
    }
}

/// A readable page filled with `fill`, followed by an inaccessible page. Returns
/// the address of the inaccessible page. The mapping is never freed.
#[cfg(unix)]
pub(crate) fn guarded_page(fill: u8) -> u64 {
    // SAFETY: plain libc calls on a new mapping.
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let m = libc::mmap(
            core::ptr::null_mut(),
            2 * page,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        ) as *mut u8;
        assert_ne!(m as *mut c_void, libc::MAP_FAILED);
        core::ptr::write_bytes(m, fill, page);
        assert_eq!(
            libc::mprotect(m.add(page) as *mut c_void, page, libc::PROT_NONE),
            0
        );
        m.add(page) as u64
    }
}

/// Install a vectored exception handler that calls [`fixup`].
#[cfg(windows)]
pub(crate) fn install_fixup_handler() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS,
    };
    const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    unsafe extern "system" fn on_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
        let code: NTSTATUS = (*(*info).ExceptionRecord).ExceptionCode;
        if code == EXCEPTION_ACCESS_VIOLATION && fixup((*info).ContextRecord as *mut c_void) {
            count_fixup();
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    // SAFETY: registers a handler that only inspects and moves the faulting pc.
    INSTALLED.call_once(|| unsafe {
        assert!(!AddVectoredExceptionHandler(1, Some(on_exception)).is_null());
    });
}

/// A readable page filled with `fill`, followed by an inaccessible page. Returns
/// the address of the inaccessible page. The allocation is never freed.
#[cfg(windows)]
pub(crate) fn guarded_page(fill: u8) -> u64 {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualProtect, MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
    };
    const PAGE: usize = 4096;
    // SAFETY: plain allocation calls on a new region.
    unsafe {
        let m = VirtualAlloc(
            core::ptr::null(),
            2 * PAGE,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        ) as *mut u8;
        assert!(!m.is_null());
        core::ptr::write_bytes(m, fill, PAGE);
        let mut old = 0;
        assert_ne!(
            VirtualProtect(m.add(PAGE) as *const c_void, PAGE, PAGE_NOACCESS, &mut old),
            0
        );
        m.add(PAGE) as u64
    }
}

/// Every width loads from mapped memory and fails on an inaccessible page, and `copy`
/// stops at the first inaccessible byte.
#[test]
fn checked_loads() {
    install_fixup_handler();
    let bad = guarded_page(0xab);
    let ok = bad - 32;
    assert_eq!(load_u8(ok), Some(0xab));
    assert_eq!(load_u16(ok), Some(0xabab));
    assert_eq!(load_u32(ok), Some(0xabab_abab));
    assert_eq!(load_u64(ok), Some(0xabab_abab_abab_abab));
    assert_eq!(load_u8(bad), None);
    assert_eq!(load_u16(bad), None);
    assert_eq!(load_u32(bad), None);
    assert_eq!(load_u64(bad), None);
    let mut buf = [0u8; 21];
    assert!(copy(&mut buf, ok));
    assert_eq!(buf, [0xab; 21]);
    assert!(!copy(&mut buf, bad - 13));
    assert!(table().len() >= 8);
}

/// A stack read that faults ends the walk.
#[test]
fn faulting_stack_read_ends_the_walk() {
    use crate::api::{fh_cursor_fini, fh_cursor_init_bounds, fh_init, fh_step};
    use crate::arch::FhContext;
    use crate::cursor::FhCursor;

    install_fixup_handler();
    // Both pages are within the walk's bounds, so only the fault can stop the read.
    let bad = guarded_page(0);
    let (lo, hi) = (bad - 4096, bad + 4096);
    // An ip in no module, so the walk uses the frame pointer, which points at the
    // inaccessible page.
    let ip = 0x1000;
    let ctx = FhContext {
        r: [ip, lo, bad, 0, 0],
    };
    assert_eq!(fh_init(0), 0);
    // SAFETY: an all-zero cursor is the state before fh_cursor_init.
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(fh_cursor_init_bounds(&mut cur, &ctx, lo, hi), 0);
    let before = fixups();
    let (mut out_ip, mut out_sp) = (0, 0);
    assert_eq!(fh_step(&mut cur, &mut out_ip, &mut out_sp), 0);
    assert_eq!((out_ip, out_sp), (ip, lo));
    assert_eq!(fixups() - before, 1);
    fh_cursor_fini(&mut cur);
}
