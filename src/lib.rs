//! framehopunwind — a clean C unwinding API backed by the `framehop` stack unwinder,
//! intended to replace the platform unwinder (libunwind on Linux/FreeBSD/macOS, dbghelp
//! on Windows) used by Julia for backtraces and profiling.
//!
//! It exposes:
//!
//!   * a cursor-based unwinding API (capture context, init cursor, step), mirroring the
//!     subset of libunwind that Julia's `stackwalk.c` uses, and matching `jl_unw_step`'s
//!     output-then-advance contract;
//!   * a JIT registration API (register/deregister `.eh_frame` unwind info for
//!     runtime-emitted code), replacing the `_U_dyn_register` / `RtlAddFunctionTable`
//!     path in `debuginfo.cpp`;
//!   * eager enumeration of loaded modules so the actual unwind step does no allocation
//!     and is async-signal-safe.
//!
//! ## Async-signal-safety
//!
//! The **read path** — [`fh_capture_context`], [`fh_context_from_ucontext`],
//! [`fh_cursor_init_no_alloc`], [`fh_step`], [`fh_get_reg`], [`fh_cursor_fini`] — is
//! async-signal-safe: no allocation, no locks, no `free`. The **mutating path**
//! ([`fh_init`], [`fh_register_jit`], [`fh_modules_refresh`], [`fh_cursor_init`], …) is not, and is meant to
//! run off the signal path (JIT compile time, dlopen, startup). It needs no exclusion from
//! concurrent walks.
//!
//! ## Supported targets
//!
//! x86_64 on Linux/FreeBSD/macOS/Windows, and aarch64 on Linux/FreeBSD/macOS. Other
//! targets (32-bit, Windows-aarch64, ppc64le, …) are not handled by framehop; callers
//! gate on [`fh_supported`] / `FRAMEHOP_SUPPORTED` and keep the existing unwinder.

use core::ffi::{c_int, c_void};

// Core machinery only exists for the arches framehop supports.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod arch;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod capture;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod cursor;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod modlist;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod modules;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod sigreturn;
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod stackbounds;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod state;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use cursor::FhCursor;

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests;

/// Whether framehop can unwind on this exact (os, arch) combination. Note Windows-aarch64
/// is excluded: framehop's PE backend is x86_64-only.
pub const FRAMEHOP_SUPPORTED: bool = cfg!(any(
    all(
        target_arch = "x86_64",
        any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "macos",
            target_os = "windows"
        )
    ),
    all(
        target_arch = "aarch64",
        any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "macos"
        )
    )
));

/// 1 if this build can unwind natively, 0 otherwise.
#[no_mangle]
pub extern "C" fn fh_supported() -> c_int {
    FRAMEHOP_SUPPORTED as c_int
}

// ===========================================================================
// Supported-arch API. Compiles for x86_64/aarch64 on any OS; on an OS without a module
// enumerator the module list is simply empty (callers should gate on `fh_supported()`).
// ===========================================================================
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod api {
    use super::*;
    use crate::arch::FhContext;
    use crate::cursor::FhCursor;

    /// Initialize the library: allocate the shared slot pool and enumerate the
    /// currently-loaded modules (on macOS, by installing dyld's add/remove-image
    /// callbacks, which keep the set current from then on). Idempotent. `num_slots == 0`
    /// selects a default (16); `fh_cursor_init` grows the pool. Returns 0 on success.
    /// **Not** async-signal-safe; call once at startup.
    #[no_mangle]
    pub extern "C" fn fh_init(num_slots: usize) -> c_int {
        install_panic_hook();
        crate::state::init(num_slots);
        crate::modules::init();
        0
    }

    /// In the shipped artifact (`panic = "abort"`) std would still run the default panic
    /// hook — which formats, locks stderr, and may allocate — before aborting. A panic
    /// reachable from the read path would therefore hang in malloc inside a signal
    /// handler instead of dying. The read path is written to be panic-free, but if a bug
    /// ever introduces one, degrade to a raw `write(2)` + abort instead.
    #[cfg(all(panic = "abort", unix))]
    fn install_panic_hook() {
        std::panic::set_hook(Box::new(|_| {
            let msg = b"framehopunwind: internal panic; aborting\n";
            // SAFETY: plain write(2) to stderr; async-signal-safe.
            unsafe { libc::write(2, msg.as_ptr().cast(), msg.len()) };
        }));
    }
    #[cfg(not(all(panic = "abort", unix)))]
    fn install_panic_hook() {}

    /// Re-scan loaded modules. A walk uses the set of loaded objects as of the last call.
    /// Call after every `dlopen` and `dlclose`. JIT modules are unaffected. May be called
    /// while the loader lock is held. Not async-signal-safe. On macOS and Windows this call
    /// has no effect after `fh_init`, unless Windows does not accept this library's DLL
    /// notifications.
    #[no_mangle]
    pub extern "C" fn fh_modules_refresh() {
        crate::modules::refresh();
    }

    /// Unregisters the loader callbacks of this library. Must be called before this library
    /// is unloaded, after profiling stops. Not async-signal-safe. On platforms other than
    /// Windows this call has no effect.
    #[no_mangle]
    pub extern "C" fn fh_fini() {
        crate::modules::fini();
    }

    /// Diagnostic: number of JIT modules currently registered with framehop.
    #[no_mangle]
    pub extern "C" fn fh_jit_module_count() -> usize {
        crate::modules::jit_module_count()
    }

    /// Diagnostic: cumulative number of JIT registrations that failed (e.g. unparsable
    /// `.eh_frame`). A nonzero value means some JIT code fell back to frame pointers.
    #[no_mangle]
    pub extern "C" fn fh_jit_register_failures() -> usize {
        crate::modules::jit_register_failures()
    }

    /// Fill `*ctx` from an OS context: a `ucontext_t*` (Unix signal handler 3rd arg) or a
    /// `CONTEXT*` (Windows). Async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_context_from_ucontext(ctx: *mut FhContext, os_ctx: *const c_void) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: valid caller storage; raw-write before forming a reference (may be uninit).
        unsafe { ctx.write(FhContext::zeroed()) };
        let ctx = unsafe { &mut *ctx };
        crate::capture::context_from_os(ctx, os_ctx);
    }

    /// Fill `*ctx` from a Darwin mach thread state (`__darwin_{x86,arm}_thread_state64`),
    /// which is what Julia's `bt_context_t` holds on macOS. Async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_context_from_thread_state(ctx: *mut FhContext, ts: *const c_void) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: see fh_context_from_ucontext — raw write before forming a reference.
        unsafe { ctx.write(FhContext::zeroed()) };
        let ctx = unsafe { &mut *ctx };
        crate::capture::context_from_thread_state(ctx, ts);
    }

    /// Initialize `cur` to unwind from `ctx`. Returns 0 on success, `<0` on failure (no
    /// modules published, or no slot). The walk claims a slot of the shared pool, and adds
    /// slots to the pool if all are busy. **Not** async-signal-safe: in a signal handler,
    /// or while another thread is suspended, use `fh_cursor_init_no_alloc`.
    /// (`cur` may be uninitialized storage; the cursor layer only writes it.)
    ///
    /// The walk reads the stack only in `[stack_lo, stack_hi)` and
    /// `[stack_lo2, stack_hi2)`. Pass the exact range of the stack `ctx` is on, which makes
    /// the reads fault-free; an empty first range selects a window above the context's
    /// sp. The second range is for a
    /// context on a signal handler's alternate stack: pass that stack first and the stack
    /// the signal interrupted second. An empty second range is ignored.
    #[no_mangle]
    pub extern "C" fn fh_cursor_init(
        cur: *mut FhCursor,
        ctx: *const FhContext,
        stack_lo: u64,
        stack_hi: u64,
        stack_lo2: u64,
        stack_hi2: u64,
    ) -> c_int {
        if cur.is_null() || ctx.is_null() {
            return -100;
        }
        crate::cursor::cursor_init(cur, ctx, stack_lo, stack_hi, stack_lo2, stack_hi2)
    }

    /// Make a pool of `num_slots` slots (1 to 1024) for `fh_cursor_init_no_alloc`. Returns
    /// the pool, a number `>= 0`, or `<0` on failure. A pool is never freed, and at most 64
    /// can be made. **Not** async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_slot_pool_create(num_slots: usize) -> c_int {
        match crate::state::create_pool(num_slots) {
            Some(pool) => pool as c_int,
            None => -1,
        }
    }

    /// Like `fh_cursor_init`, but the walk claims a slot of `pool`, made with
    /// `fh_slot_pool_create`, and fails if they are all busy. Async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_cursor_init_no_alloc(
        cur: *mut FhCursor,
        ctx: *const FhContext,
        stack_lo: u64,
        stack_hi: u64,
        stack_lo2: u64,
        stack_hi2: u64,
        pool: c_int,
    ) -> c_int {
        if cur.is_null() || ctx.is_null() {
            return -100;
        }
        // A negative `pool` names no pool: the claim fails after `*cur` is written.
        let pool = usize::try_from(pool).unwrap_or(usize::MAX);
        crate::cursor::cursor_init_no_alloc(
            cur, ctx, stack_lo, stack_hi, stack_lo2, stack_hi2, pool,
        )
    }

    /// Output the current frame's ip/sp into `*ip`/`*sp`, then advance one frame.
    /// Returns `>0` if more frames may follow, `0` at a clean end, `<0` on error.
    /// Async-signal-safe for a cursor from `fh_cursor_init_no_alloc`. On Linux and
    /// FreeBSD, a cursor from `fh_cursor_init` can rescan the loaded objects here.
    /// (Outputs are written through raw pointers, so `ip == sp` aliasing is tolerated.)
    #[no_mangle]
    pub extern "C" fn fh_step(cur: *mut FhCursor, ip: *mut u64, sp: *mut u64) -> c_int {
        if cur.is_null() || ip.is_null() || sp.is_null() {
            return -100;
        }
        crate::cursor::step(cur, ip, sp)
    }

    /// Read the current ip/sp without advancing. Async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_get_reg(cur: *const FhCursor, ip: *mut u64, sp: *mut u64) {
        if cur.is_null() || ip.is_null() || sp.is_null() {
            return;
        }
        crate::cursor::get_reg(cur, ip, sp);
    }

    /// Release the cursor's slot. Idempotent; async-signal-safe. Julia must call this when
    /// it stops stepping (the cursor owns a pooled slot until then).
    #[no_mangle]
    pub extern "C" fn fh_cursor_fini(cur: *mut FhCursor) {
        if cur.is_null() {
            return;
        }
        crate::cursor::cursor_fini(cur);
    }

    /// Register a JIT module from a live `.eh_frame` buffer covering code in
    /// `[text_lo, text_hi)`. The buffer must stay readable and unchanged until the module is
    /// deregistered and no walk is unwinding that code. Returns 0 on success, `<0` on bad
    /// arguments or if a module is already registered at `text_lo`. Not async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_register_jit(
        eh_frame: *const u8,
        eh_frame_len: usize,
        text_lo: u64,
        text_hi: u64,
    ) -> c_int {
        crate::modules::register_jit_eh_frame(eh_frame, eh_frame_len, text_lo, text_hi)
    }

    /// Like `fh_register_jit`, but derive the covered code range from the `.eh_frame`'s
    /// FDEs (the caller need not compute text_lo/text_hi). Returns 0 on success, <0 on
    /// error. Not async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_register_jit_auto(eh_frame: *const u8, eh_frame_len: usize) -> c_int {
        crate::modules::register_jit_eh_frame_auto(eh_frame, eh_frame_len)
    }

    /// Deregister a JIT module previously registered with `text_lo`. Not async-signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_deregister_jit(text_lo: u64) {
        crate::modules::deregister_jit(text_lo);
    }

    /// Add a Mach-O image mapped without dyld, which reports no add-image callback for it.
    /// `header` is the image's `mach_header_64` in memory, and `slide` the difference
    /// between its addresses and those it was linked at. The load commands and the whole
    /// `__TEXT` segment must be mapped and readable. Returns 0 on success, `<0` if `header`
    /// is not a 64-bit Mach-O image with a `__TEXT` segment. Registering an image again
    /// changes nothing. Not async-signal-safe.
    #[cfg(target_os = "macos")]
    #[no_mangle]
    pub extern "C" fn fh_register_macho_image(header: *const c_void, slide: u64) -> c_int {
        // SAFETY: the caller keeps the image mapped until it deregisters it.
        unsafe { crate::modules::macho::register_mapped_image(header.cast(), slide) }
    }

    /// Drop an image added with `fh_register_macho_image`, while it is still mapped. A walk
    /// that started before this call returns may still read the image, so the caller keeps
    /// it mapped and unchanged until none of those can be running. Not async-signal-safe.
    #[cfg(target_os = "macos")]
    #[no_mangle]
    pub extern "C" fn fh_deregister_macho_image(header: *const c_void, slide: u64) {
        // SAFETY: as for fh_register_macho_image; the image is still mapped.
        unsafe { crate::modules::macho::deregister_mapped_image(header.cast(), slide) }
    }

    /// Deregister a JIT module by the `.eh_frame` pointer used at registration. Convenient
    /// for `deregister_eh_frames(Addr, Size)`, which only retains `Addr`. Not signal-safe.
    #[no_mangle]
    pub extern "C" fn fh_deregister_jit_eh_frame(eh_frame: *const u8) {
        crate::modules::deregister_jit_eh_frame(eh_frame);
    }

    /// Store in `*start` the start of the unwind table entry that covers `pc`, in the
    /// loaded object that contains `pc`. This is the first instruction of the function,
    /// except that a function split into parts has an entry for each part. Pass the
    /// address of the call instruction, not the return address. Returns 1 if found, else
    /// 0: code without an entry or in an object without `.eh_frame_hdr`, JIT code, and
    /// every address on macOS and Windows. Not async-signal-safe.
    ///
    /// # Safety
    /// `start` must be null or valid for a write.
    #[no_mangle]
    pub unsafe extern "C" fn fh_find_function_start(pc: u64, start: *mut u64) -> c_int {
        if start.is_null() {
            return 0;
        }
        match crate::modules::function_start(pc) {
            Some(address) => {
                *start = address;
                1
            }
            None => 0,
        }
    }
}

// ===========================================================================
// Fallback stubs for unsupported arches (no framehop backend), so Julia can always link
// the library and gate at the call site on `fh_supported()`. These return "unsupported".
// ===========================================================================
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
mod api_stub {
    use super::*;

    #[no_mangle]
    pub extern "C" fn fh_capture_context(_ctx: *mut c_void) {}
    #[no_mangle]
    pub extern "C" fn fh_init(_num_slots: usize) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_modules_refresh() {}
    #[no_mangle]
    pub extern "C" fn fh_fini() {}
    #[no_mangle]
    pub extern "C" fn fh_jit_module_count() -> usize {
        0
    }
    #[no_mangle]
    pub extern "C" fn fh_jit_register_failures() -> usize {
        0
    }
    #[no_mangle]
    pub extern "C" fn fh_context_from_ucontext(_ctx: *mut c_void, _os_ctx: *const c_void) {}
    #[no_mangle]
    pub extern "C" fn fh_context_from_thread_state(_ctx: *mut c_void, _ts: *const c_void) {}
    #[no_mangle]
    pub extern "C" fn fh_cursor_init(
        _cur: *mut c_void,
        _ctx: *const c_void,
        _stack_lo: u64,
        _stack_hi: u64,
        _stack_lo2: u64,
        _stack_hi2: u64,
    ) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_slot_pool_create(_num_slots: usize) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_cursor_init_no_alloc(
        _cur: *mut c_void,
        _ctx: *const c_void,
        _stack_lo: u64,
        _stack_hi: u64,
        _stack_lo2: u64,
        _stack_hi2: u64,
        _pool: c_int,
    ) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_step(_cur: *mut c_void, _ip: *mut u64, _sp: *mut u64) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_get_reg(_cur: *const c_void, _ip: *mut u64, _sp: *mut u64) {}
    #[no_mangle]
    pub extern "C" fn fh_cursor_fini(_cur: *mut c_void) {}
    #[no_mangle]
    pub extern "C" fn fh_register_jit(
        _eh_frame: *const u8,
        _eh_frame_len: usize,
        _text_lo: u64,
        _text_hi: u64,
    ) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_register_jit_auto(_eh_frame: *const u8, _eh_frame_len: usize) -> c_int {
        -1
    }
    #[no_mangle]
    pub extern "C" fn fh_deregister_jit(_text_lo: u64) {}
    #[no_mangle]
    pub extern "C" fn fh_deregister_jit_eh_frame(_eh_frame: *const u8) {}
    #[no_mangle]
    pub extern "C" fn fh_find_function_start(_pc: u64, _start: *mut u64) -> c_int {
        0
    }
}
