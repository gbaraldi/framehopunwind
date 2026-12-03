//! The current thread's stack bounds, from the platform's pthread stack-introspection APIs.
//! Test-only: tests pass the real stack range of the thread to `cursor_init_bounds`. The
//! library does not look up stack bounds itself (see `cursor::stack_window`).

/// The current thread's usable stack range `(lo, hi)`, or `(0, 0)` if it cannot be
/// determined.
pub fn current_thread() -> (u64, u64) {
    // SAFETY: plain pthread queries about the calling thread.
    unsafe { query_bounds() }
}

/// Query the OS for the current thread's usable stack range. Returns `(0, 0)` if it
/// cannot be determined.
///
/// # Safety
/// Calls into pthread; must run on a normal (non-signal) context.
#[cfg(all(unix, not(target_os = "macos")))]
unsafe fn query_bounds() -> (u64, u64) {
    // Linux / FreeBSD: pthread_getattr_np (Linux) or pthread_attr_get_np (FreeBSD),
    // then pthread_attr_getstack -> (lowest address, size).
    let mut attr: libc::pthread_attr_t = core::mem::zeroed();
    let self_thread = libc::pthread_self();

    #[cfg(target_os = "linux")]
    let got = libc::pthread_getattr_np(self_thread, &mut attr) == 0;
    #[cfg(target_os = "freebsd")]
    let got = {
        // pthread_attr_get_np needs an initialized attr.
        libc::pthread_attr_init(&mut attr);
        libc::pthread_attr_get_np(self_thread, &mut attr) == 0
    };
    #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
    let got = false;

    if !got {
        return (0, 0);
    }

    let mut stackaddr: *mut libc::c_void = core::ptr::null_mut();
    let mut stacksize: libc::size_t = 0;
    let rc = libc::pthread_attr_getstack(&attr, &mut stackaddr, &mut stacksize);
    libc::pthread_attr_destroy(&mut attr);
    if rc != 0 || stackaddr.is_null() || stacksize == 0 {
        return (0, 0);
    }
    let lo = stackaddr as u64;
    let hi = lo.saturating_add(stacksize as u64);
    (lo, hi)
}

#[cfg(target_os = "macos")]
unsafe fn query_bounds() -> (u64, u64) {
    // Darwin: pthread_get_stackaddr_np returns the *base* (high end) of the stack,
    // pthread_get_stacksize_np its size; the usable range grows downward from the base.
    let self_thread = libc::pthread_self();
    let base = libc::pthread_get_stackaddr_np(self_thread) as u64;
    let size = libc::pthread_get_stacksize_np(self_thread) as u64;
    if base == 0 || size == 0 {
        return (0, 0);
    }
    let lo = base.saturating_sub(size);
    (lo, base)
}

#[cfg(not(unix))]
unsafe fn query_bounds() -> (u64, u64) {
    // Windows: unknown. The tests that need bounds are Unix-only.
    (0, 0)
}
