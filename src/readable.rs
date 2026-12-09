//! Asks the OS whether memory can be read, for the stack reads of a walk that has no
//! range it can trust. Async-signal-safe: one system call, no allocation, no locks.

use core::sync::atomic::{AtomicU8, Ordering};

/// The unit a walk remembers as checked. Real pages are this size or a multiple of it.
pub const BLOCK: u64 = 4096;

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
pub fn errno_location() -> *mut libc::c_int {
    #[cfg(target_os = "linux")]
    // SAFETY: no preconditions.
    return unsafe { libc::__errno_location() };
    #[cfg(any(target_os = "freebsd", target_os = "macos"))]
    // SAFETY: no preconditions.
    return unsafe { libc::__error() };
}

/// Whether the memory at `addr` can be read. `addr` is a multiple of [`BLOCK`].
#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "macos"))]
fn probe(addr: u64) -> bool {
    let errno = errno_location();
    // The walk can run in a signal handler, which must leave errno as it found it.
    // SAFETY: errno is thread-local.
    let saved = unsafe { *errno };
    // The kernel copies the new mask in, then rejects the invalid `how`: the call fails
    // with EINVAL if the memory can be read and with EFAULT if not, and changes nothing.
    // These are raw system calls, as a libc wrapper may read the mask itself.
    #[cfg(target_os = "linux")]
    // SAFETY: the kernel reads `addr`; a bad address is an error return, not a fault.
    let r = unsafe {
        libc::syscall(
            libc::SYS_rt_sigprocmask,
            -1i32,
            addr as usize,
            0usize,
            8usize,
        )
    };
    #[cfg(target_os = "freebsd")]
    // SAFETY: as above.
    let r = unsafe {
        libc::syscall(340 /* SYS_sigprocmask */, -1i32, addr as usize, 0usize)
    };
    #[cfg(target_os = "macos")]
    // SAFETY: as above.
    let r = unsafe {
        libc::syscall(48 /* SYS_sigprocmask */, -1i32, addr as usize, 0usize)
    };
    // SAFETY: errno is thread-local.
    unsafe {
        let readable = r == -1 && *errno == libc::EINVAL;
        *errno = saved;
        readable
    }
}

#[cfg(windows)]
fn probe(addr: u64) -> bool {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    let mut buf = 0u64;
    let mut got = 0usize;
    // SAFETY: the kernel copies from `addr`; a bad address is an error return. -1 is the
    // pseudo-handle of the current process. The last error is left as it was.
    let ok = unsafe {
        let saved = GetLastError();
        let ok = ReadProcessMemory(
            -1isize as _,
            addr as *const _,
            &mut buf as *mut u64 as *mut _,
            8,
            &mut got,
        );
        SetLastError(saved);
        ok
    };
    ok != 0 && got == 8
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "freebsd",
    target_os = "macos",
    windows
)))]
fn probe(_addr: u64) -> bool {
    false
}

const UNTESTED: u8 = 0;
const WORKS: u8 = 1;
const BROKEN: u8 = 2;
static PROBE: AtomicU8 = AtomicU8::new(UNTESTED);

/// Whether [`probe`] tells a readable block from an unmapped one on this system.
fn probe_works() -> bool {
    match PROBE.load(Ordering::Relaxed) {
        WORKS => true,
        BROKEN => false,
        _ => {
            static MAPPED: u64 = 0;
            let mapped = (&MAPPED as *const u64 as u64) & !(BLOCK - 1);
            // The top block of the address space is never mapped for user code.
            let works = probe(mapped) && !probe(!(BLOCK - 1));
            PROBE.store(if works { WORKS } else { BROKEN }, Ordering::Relaxed);
            works
        }
    }
}

/// Whether the OS says the block that starts at `block` can be read. No, if it cannot be
/// asked. Another thread can unmap the block after the answer.
pub fn block_is_readable(block: u64) -> bool {
    debug_assert!(block.is_multiple_of(BLOCK));
    // The first block is never mapped, and a null mask is no mask.
    block != 0 && probe_works() && probe(block)
}

/// Whether the OS can be asked on this system.
pub fn checks() -> bool {
    probe_works()
}
