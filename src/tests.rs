//! End-to-end unwinding tests on the host target.
//!
//! These validate the two paths that matter most:
//!  * **eager / static** ELF unwinding through the test binary's own `.eh_frame`, using
//!    the full public read path (capture → init → step), cross-checked against an
//!    independent frame-pointer walk;
//!  * the **JIT** module field mapping (`base_svma == base_avma == text_lo`,
//!    `eh_frame_svma == runtime eh_frame address`) on real code.
//!
//! The frame-pointer oracle and the framehop walk are both taken in the *same* frame, so
//! the leaf frames align and a frame-by-frame equality check is meaningful. Frame pointers
//! are forced via `.cargo/config.toml`.

use core::hint::black_box;

use crate::arch::FhContext;
use crate::cursor::{self, FhCursor};
use crate::{capture, modules, state};

/// Walk the frame-pointer chain from `start_rbp`, returning the return addresses
/// `[*(rbp+8), *(*rbp+8), ...]`. x86_64 outside Windows, and Linux arm64, whose frame
/// records have the same layout.
#[cfg(any(
    all(target_arch = "x86_64", not(windows)),
    all(target_os = "linux", target_arch = "aarch64")
))]
fn fp_chain(mut rbp: u64, max: usize) -> Vec<u64> {
    let mut out = Vec::new();
    for _ in 0..max {
        if rbp == 0 || (rbp & 0x7) != 0 {
            break;
        }
        // SAFETY: reading our own live stack frames; 8-aligned, on-stack.
        let saved_rbp = unsafe { core::ptr::read_volatile(rbp as *const u64) };
        let ret = unsafe { core::ptr::read_volatile((rbp + 8) as *const u64) };
        if ret == 0 || saved_rbp <= rbp {
            break;
        }
        out.push(ret);
        rbp = saved_rbp;
    }
    out
}

/// Unwind `ctx` via the public read path (eager/global unwinder), returning reported ips.
fn unwind_via_cursor(ctx: &FhContext, max: usize) -> Vec<u64> {
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    let rc = cursor::cursor_init(&mut cur, ctx);
    assert!(rc == 0, "cursor_init failed: {rc}");

    let mut ips = Vec::new();
    let (mut ip, mut sp, mut last_sp) = (0u64, 0u64, 0u64);
    for _ in 0..max {
        let more = cursor::step(&mut cur, &mut ip, &mut sp);
        if ip != 0 {
            if last_sp != 0 {
                assert!(sp > last_sp, "sp not increasing: {sp:#x} <= {last_sp:#x}");
            }
            last_sp = sp;
            ips.push(ip);
        }
        if more <= 0 {
            break;
        }
    }
    cursor::cursor_fini(&mut cur);
    ips
}

/// Capture a context AND the frame-pointer chain in the *same* frame, then unwind via the
/// cursor API. Returns (framehop ips, fp return addresses). `fh[1..]` should equal `fp[..]`.
/// On Windows, `rbp` does not point at a frame record, so the OS unwinder is the oracle.
#[inline(never)]
fn capture_and_walk(max: usize) -> (Vec<u64>, Vec<u64>) {
    let mut ctx = FhContext::zeroed();
    capture::fh_capture_context(&mut ctx);

    #[cfg(all(target_arch = "x86_64", windows))]
    let fp = {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frames = vec![core::ptr::null_mut(); max];
        // Skip this frame's own address, as the frame-pointer walk does.
        let n = unsafe {
            RtlCaptureStackBackTrace(1, max as u32, frames.as_mut_ptr(), core::ptr::null_mut())
        };
        frames[..n as usize]
            .iter()
            .map(|&ip| ip as u64)
            .collect::<Vec<_>>()
    };
    #[cfg(all(target_arch = "x86_64", not(windows)))]
    let fp = {
        let mut rbp: u64;
        unsafe { core::arch::asm!("mov {}, rbp", out(reg) rbp) };
        fp_chain(rbp, max)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let fp = Vec::new();

    let fh = unwind_via_cursor(&ctx, max);
    black_box((fh, fp))
}

// A chain of non-inlinable functions so there is a real call stack to unwind.
#[inline(never)]
fn depth_c() -> (Vec<u64>, Vec<u64>) {
    black_box(capture_and_walk(32))
}
#[inline(never)]
fn depth_b() -> (Vec<u64>, Vec<u64>) {
    black_box(depth_c())
}
#[inline(never)]
fn depth_a() -> (Vec<u64>, Vec<u64>) {
    black_box(depth_b())
}

fn ensure_init() {
    state::init(0);
    #[cfg(unix)]
    crate::stackbounds::register_current_thread();
    modules::init();
}

/// Build a minimal, *valid* `.eh_frame` (one CIE + one FDE covering
/// `[text_lo, text_lo + text_len)`, absptr-encoded so it works at any buffer address,
/// then the 4-byte terminator). Registration validates that sections parse end-to-end,
/// so churn tests need a real section, not just a terminator.
fn synthetic_eh_frame(text_lo: u64, text_len: u64) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    const RA_REG: u8 = 16;
    #[cfg(target_arch = "aarch64")]
    const RA_REG: u8 = 30;

    let mut v = Vec::with_capacity(52);
    // CIE: length 16, id 0, version 1, aug "zR\0", code_align 1, data_align -8 (sleb),
    // ra reg, aug len 1, R = DW_EH_PE_absptr, 3 nops of padding.
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes());
    v.extend_from_slice(&[1, b'z', b'R', 0, 0x01, 0x78, RA_REG, 0x01, 0x00, 0, 0, 0]);
    debug_assert_eq!(v.len(), 20);
    // FDE: length 24, cie_pointer 24 (distance from this field back to the CIE),
    // pc_begin/pc_range as absptr u64, aug len 0, 3 nops of padding.
    v.extend_from_slice(&24u32.to_le_bytes());
    v.extend_from_slice(&24u32.to_le_bytes());
    v.extend_from_slice(&text_lo.to_le_bytes());
    v.extend_from_slice(&text_len.to_le_bytes());
    v.extend_from_slice(&[0x00, 0, 0, 0]);
    debug_assert_eq!(v.len(), 48);
    // Terminator.
    v.extend_from_slice(&0u32.to_le_bytes());
    v
}

/// Compare framehop ips (offset by one for the capture-site leaf frame) against the fp
/// oracle, for the first `n` comparable frames.
#[cfg(target_arch = "x86_64")]
fn assert_frames_match(label: &str, fh: &[u64], fp: &[u64], min_frames: usize) {
    assert!(
        fh.len() > min_frames,
        "{label}: too few frames ({}): {fh:#x?}",
        fh.len()
    );
    assert!(!fp.is_empty(), "{label}: fp oracle empty");
    let n = fp.len().min(fh.len() - 1).min(6);
    assert!(n >= min_frames, "{label}: only {n} comparable frames");
    for i in 0..n {
        assert_eq!(
            fh[i + 1],
            fp[i],
            "{label}: frame {i} mismatch: framehop={:#x} fp={:#x}\n fh={fh:#x?}\n fp={fp:#x?}",
            fh[i + 1],
            fp[i]
        );
    }
}

/// Stress the hazard-pointer snapshot: writer threads churn JIT register/deregister while
/// reader threads continuously unwind. This must not crash, deadlock, or corrupt (run also
/// under ASan/TSan in CI for the strongest guarantee).
#[test]
fn concurrent_register_and_unwind_is_stable() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    ensure_init();

    // A small, valid-enough eh_frame-free region is fine: register/deregister just churns
    // the snapshot. We use distinct fake JIT keys with a tiny throwaway eh_frame buffer.
    let stop = Arc::new(AtomicBool::new(false));

    let writers: Vec<_> = (0..3)
        .map(|w| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut i = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let text_lo = 0x10_0000_0000u64 + (w as u64) * 0x100_0000 + (i % 64) * 0x1000;
                    // A minimal valid one-FDE eh_frame so registration passes validation
                    // and actually churns the snapshot.
                    let eh = synthetic_eh_frame(text_lo, 0x800);
                    let rc = crate::modules::register_jit_eh_frame(
                        eh.as_ptr(),
                        eh.len(),
                        text_lo,
                        text_lo + 0x800,
                    );
                    assert_eq!(rc, 0, "synthetic eh_frame must register");
                    crate::modules::deregister_jit(text_lo);
                    i += 1;
                }
            })
        })
        .collect();

    let readers: Vec<_> = (0..4)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                #[cfg(unix)]
                crate::stackbounds::register_current_thread();
                let mut count = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let (fh, _fp) = capture_and_walk(32);
                    assert!(!fh.is_empty());
                    count += 1;
                    if count > 2000 {
                        break;
                    }
                }
            })
        })
        .collect();

    std::thread::sleep(std::time::Duration::from_millis(300));
    stop.store(true, Ordering::Relaxed);
    for r in readers {
        r.join().unwrap();
    }
    for w in writers {
        w.join().unwrap();
    }
}

#[test]
fn eager_self_backtrace_matches_frame_pointers() {
    ensure_init();
    let (fh_ips, fp_rets) = depth_a();
    assert!(
        fh_ips.len() >= 4,
        "expected several frames, got {}: {:#x?}",
        fh_ips.len(),
        fh_ips
    );
    #[cfg(target_arch = "x86_64")]
    assert_frames_match("eager", &fh_ips, &fp_rets, 3);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = fp_rets; // fp oracle is x86_64-only
}

/// Explicit bounds are honored verbatim: a tiny window truncates the walk cleanly, and
/// the thread's real stack range walks as far as the default heuristic.
#[test]
fn cursor_init_bounds_clamps_reads() {
    ensure_init();

    let mut ctx = FhContext::zeroed();
    capture::fh_capture_context(&mut ctx);
    let sp = crate::arch::context_sp(&ctx);

    // Window covering almost nothing above sp: the walk must stop quickly and cleanly.
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    let rc = cursor::cursor_init_bounds(&mut cur, &ctx, sp & !0x7, (sp & !0x7) + 16);
    assert_eq!(rc, 0, "cursor_init_bounds failed: {rc}");
    let (mut ip, mut spo) = (0u64, 0u64);
    let mut frames = 0;
    for _ in 0..64 {
        let more = cursor::step(&mut cur, &mut ip, &mut spo);
        if ip != 0 {
            frames += 1;
        }
        if more <= 0 {
            break;
        }
    }
    cursor::cursor_fini(&mut cur);
    assert!(
        frames <= 3,
        "tiny window should truncate the walk, got {frames} frames"
    );

    // The thread's real (registered) stack range, passed explicitly, unwinds normally.
    let (lo, hi) = crate::stackbounds::current();
    if lo != 0 && hi != 0 {
        let mut cur: FhCursor = unsafe { core::mem::zeroed() };
        let rc = cursor::cursor_init_bounds(&mut cur, &ctx, lo, hi);
        assert_eq!(rc, 0);
        let mut frames = 0;
        for _ in 0..64 {
            let more = cursor::step(&mut cur, &mut ip, &mut spo);
            if ip != 0 {
                frames += 1;
            }
            if more <= 0 {
                break;
            }
        }
        cursor::cursor_fini(&mut cur);
        assert!(
            frames >= 3,
            "explicit real bounds should unwind, got {frames} frames"
        );
    }
}

/// Fini on a byte copy of an already-fini'd cursor must be a no-op (the stale nonce
/// loses the release CAS), even if the slot was re-claimed by a new walk.
#[test]
fn stale_cursor_copy_cannot_release_reclaimed_slot() {
    ensure_init();

    let mut ctx = FhContext::zeroed();
    capture::fh_capture_context(&mut ctx);

    // Claim a slot with cursor A, then duplicate the raw cursor bytes (C struct copy).
    let mut a: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(cursor::cursor_init(&mut a, &ctx), 0);
    let mut stale: FhCursor = unsafe { core::ptr::read(&a) };

    // Release A; its slot returns to the pool and may be re-claimed by B.
    cursor::cursor_fini(&mut a);
    let mut b: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(cursor::cursor_init(&mut b, &ctx), 0);

    // Stale copy: valid magic + slot, retired nonce — must not release the slot.
    cursor::cursor_fini(&mut stale);

    // B must still step normally (its slot was not freed under it).
    let (mut ip, mut sp) = (0u64, 0u64);
    let rc = cursor::step(&mut b, &mut ip, &mut sp);
    assert!(
        rc >= 0 && ip != 0,
        "B's slot was corrupted by a stale fini: rc={rc} ip={ip:#x}"
    );
    cursor::cursor_fini(&mut b);
}

/// An unload notification for an image that is not in the set must still invalidate a
/// running scan, which can have parsed the image before it was unloaded.
#[cfg(any(target_os = "macos", windows))]
#[test]
fn unload_of_unpublished_image_invalidates_scans() {
    ensure_init();
    let key = 0x7ff0_dead_0000; // no image is loaded here
    let (known, seq) = modules::static_module_state(key);
    assert!(!known);
    modules::image_removed(key);
    let (known, after) = modules::static_module_state(key);
    assert!(!known);
    assert!(after > seq, "the sequence number did not change");
}

/// The DLL notifications add a DLL to the set before `LoadLibrary` returns, and drop it
/// before `FreeLibrary` unmaps it. The loader lists the DLL by the time of its loaded
/// notification and no longer lists it by the time of its unloaded one.
#[cfg(windows)]
#[test]
fn dll_notifications_track_load_and_unload() {
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, LoadLibraryA};

    ensure_init();
    assert!(modules::notifications_active());
    // A system DLL that this process has not loaded on its own.
    let name = [
        c"msimg32.dll",
        c"winmm.dll",
        c"version.dll",
        c"wtsapi32.dll",
    ]
    .into_iter()
    .find(|name| unsafe { GetModuleHandleA(name.as_ptr().cast()) }.is_null())
    .expect("every candidate DLL is already loaded");
    let mut base = 0;
    let mut unloaded = false;
    let events = modules::observe_notifications(|| {
        let handle = unsafe { LoadLibraryA(name.as_ptr().cast()) };
        assert!(!handle.is_null(), "cannot load {name:?}");
        base = handle as u64;
        assert!(
            modules::static_module_state(base).0,
            "{name:?} is not in the set"
        );
        unsafe { FreeLibrary(handle) };
        // Another thread can hold a reference, in which case the DLL stays loaded.
        unloaded = unsafe { GetModuleHandleA(name.as_ptr().cast()) }.is_null();
        if unloaded {
            assert!(
                !modules::static_module_state(base).0,
                "{name:?} is still in the set"
            );
        }
    });
    const LOADED: u32 = 1;
    const UNLOADED: u32 = 2;
    assert!(
        events.contains(&(LOADED, base, Some(true))),
        "{name:?} at {base:#x} is not listed at its loaded notification: {events:x?}"
    );
    if unloaded {
        assert!(
            events.contains(&(UNLOADED, base, Some(false))),
            "{name:?} at {base:#x} is listed at its unloaded notification: {events:x?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Context-extraction layout tests: the embedder-facing entry points
// (fh_context_from_ucontext / fh_context_from_thread_state) are raw-offset reads of OS
// structs. Validate them against libc's struct definitions (the ground truth the kernel
// and libunwind share) with sentinel values, so silent layout drift fails the tests.
// ---------------------------------------------------------------------------

// Sentinels are gated to the OS/arch combinations whose layout tests consume them.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SENT_IP: u64 = 0x1111_2222_3333_4444;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SENT_SP: u64 = 0x5555_6666_7777_8888;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SENT_FP: u64 = 0x9999_aaaa_bbbb_cccc;
#[cfg(all(any(target_os = "linux", target_os = "macos"), target_arch = "aarch64"))]
const SENT_LR: u64 = 0xdddd_eeee_ffff_0123;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn darwin_thread_state_layout_matches_libc() {
    let mut ss: libc::__darwin_arm_thread_state64 = unsafe { core::mem::zeroed() };
    ss.__pc = SENT_IP;
    ss.__sp = SENT_SP;
    ss.__fp = SENT_FP;
    ss.__lr = SENT_LR;
    let mut ctx = FhContext::zeroed();
    capture::context_from_thread_state(&mut ctx, &ss as *const _ as *const core::ffi::c_void);
    assert_eq!(ctx.r[0], SENT_IP);
    assert_eq!(ctx.r[1], SENT_SP);
    assert_eq!(ctx.r[2], SENT_FP);
    assert_eq!(ctx.r[3], SENT_LR);
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
#[test]
fn darwin_thread_state_layout_matches_libc() {
    let mut ss: libc::__darwin_x86_thread_state64 = unsafe { core::mem::zeroed() };
    ss.__rip = SENT_IP;
    ss.__rsp = SENT_SP;
    ss.__rbp = SENT_FP;
    let mut ctx = FhContext::zeroed();
    capture::context_from_thread_state(&mut ctx, &ss as *const _ as *const core::ffi::c_void);
    assert_eq!(ctx.r[0], SENT_IP);
    assert_eq!(ctx.r[1], SENT_SP);
    assert_eq!(ctx.r[2], SENT_FP);
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_ucontext_layout_matches_libc() {
    let mut mc: libc::__darwin_mcontext64 = unsafe { core::mem::zeroed() };
    #[cfg(target_arch = "aarch64")]
    {
        mc.__ss.__pc = SENT_IP;
        mc.__ss.__sp = SENT_SP;
        mc.__ss.__fp = SENT_FP;
        mc.__ss.__lr = SENT_LR;
    }
    #[cfg(target_arch = "x86_64")]
    {
        mc.__ss.__rip = SENT_IP;
        mc.__ss.__rsp = SENT_SP;
        mc.__ss.__rbp = SENT_FP;
    }
    let mut uc: libc::ucontext_t = unsafe { core::mem::zeroed() };
    uc.uc_mcontext = &mut mc;
    let mut ctx = FhContext::zeroed();
    capture::context_from_os(&mut ctx, &uc as *const _ as *const core::ffi::c_void);
    assert_eq!(ctx.r[0], SENT_IP);
    assert_eq!(ctx.r[1], SENT_SP);
    assert_eq!(ctx.r[2], SENT_FP);
    #[cfg(target_arch = "aarch64")]
    assert_eq!(ctx.r[3], SENT_LR);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn linux_ucontext_layout_matches_libc() {
    let mut uc: libc::ucontext_t = unsafe { core::mem::zeroed() };
    uc.uc_mcontext.gregs[libc::REG_RIP as usize] = SENT_IP as i64;
    uc.uc_mcontext.gregs[libc::REG_RSP as usize] = SENT_SP as i64;
    uc.uc_mcontext.gregs[libc::REG_RBP as usize] = SENT_FP as i64;
    let mut ctx = FhContext::zeroed();
    capture::context_from_os(&mut ctx, &uc as *const _ as *const core::ffi::c_void);
    assert_eq!(ctx.r[0], SENT_IP);
    assert_eq!(ctx.r[1], SENT_SP);
    assert_eq!(ctx.r[2], SENT_FP);
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn linux_ucontext_layout_matches_libc() {
    let mut uc: libc::ucontext_t = unsafe { core::mem::zeroed() };
    uc.uc_mcontext.pc = SENT_IP;
    uc.uc_mcontext.sp = SENT_SP;
    uc.uc_mcontext.regs[29] = SENT_FP;
    uc.uc_mcontext.regs[30] = SENT_LR;
    let mut ctx = FhContext::zeroed();
    capture::context_from_os(&mut ctx, &uc as *const _ as *const core::ffi::c_void);
    assert_eq!(ctx.r[0], SENT_IP);
    assert_eq!(ctx.r[1], SENT_SP);
    assert_eq!(ctx.r[2], SENT_FP);
    assert_eq!(ctx.r[3], SENT_LR);
}

// ---------------------------------------------------------------------------
// JIT-path validation: build a JIT-style framehop module from the test binary's own
// `.eh_frame` (base_svma == base_avma == bias, eh_frame_svma == runtime address) and
// confirm it unwinds the same return addresses as the eager path.
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod jit_path {
    use super::*;
    use framehop::{ExplicitModuleSectionInfo, FrameAddress, Module, UnwinderNative};
    use std::ops::Range;

    type JitUnw = UnwinderNative<state::Bytes>;

    fn main_load_bias() -> Option<u64> {
        extern "C" fn cb(
            info: *mut libc::dl_phdr_info,
            _sz: libc::size_t,
            data: *mut libc::c_void,
        ) -> libc::c_int {
            unsafe { *(data as *mut u64) = (*info).dlpi_addr };
            1 // stop after the main program (first object)
        }
        let mut bias: u64 = u64::MAX;
        unsafe { libc::dl_iterate_phdr(Some(cb), &mut bias as *mut _ as *mut libc::c_void) };
        (bias != u64::MAX).then_some(bias)
    }

    /// Parse /proc/self/exe section headers to find (.eh_frame sh_addr, exact sh_size).
    fn eh_frame_section_from_exe() -> Option<(u64, usize)> {
        let data = std::fs::read("/proc/self/exe").ok()?;
        if data.len() < 64 || &data[0..4] != b"\x7fELF" || data[4] != 2 {
            return None;
        }
        let rd_u16 = |o: usize| -> Option<u16> {
            Some(u16::from_le_bytes(data.get(o..o + 2)?.try_into().ok()?))
        };
        let rd_u32 = |o: usize| -> Option<u32> {
            Some(u32::from_le_bytes(data.get(o..o + 4)?.try_into().ok()?))
        };
        let rd_u64 = |o: usize| -> Option<u64> {
            Some(u64::from_le_bytes(data.get(o..o + 8)?.try_into().ok()?))
        };

        let e_shoff = rd_u64(0x28)? as usize;
        let e_shentsize = rd_u16(0x3a)? as usize;
        let e_shnum = rd_u16(0x3c)? as usize;
        let e_shstrndx = rd_u16(0x3e)? as usize;
        if e_shoff == 0 || e_shentsize < 64 || e_shnum == 0 {
            return None;
        }
        let strtab_hdr = e_shoff + e_shstrndx * e_shentsize;
        let strtab_off = rd_u64(strtab_hdr + 0x18)? as usize;

        for i in 0..e_shnum {
            let sh = e_shoff + i * e_shentsize;
            let name_off = rd_u32(sh)? as usize;
            if read_cstr(&data, strtab_off + name_off) == ".eh_frame" {
                return Some((rd_u64(sh + 0x10)?, rd_u64(sh + 0x20)? as usize));
            }
        }
        None
    }

    fn read_cstr(data: &[u8], off: usize) -> &str {
        let mut end = off;
        while end < data.len() && data[end] != 0 {
            end += 1;
        }
        std::str::from_utf8(&data[off..end]).unwrap_or("")
    }

    fn build_jit_module(
        bias: u64,
        eh_frame_addr: u64,
        eh_frame_len: usize,
    ) -> Module<state::Bytes> {
        // The test binary's own .eh_frame, mapped for the life of the process.
        let eh_frame: state::Bytes =
            unsafe { core::slice::from_raw_parts(eh_frame_addr as *const u8, eh_frame_len) };
        let info: ExplicitModuleSectionInfo<state::Bytes> = ExplicitModuleSectionInfo {
            base_svma: bias, // == base_avma == text_lo
            eh_frame: Some(eh_frame),
            eh_frame_svma: Some(Range {
                start: eh_frame_addr,
                end: eh_frame_addr + eh_frame_len as u64,
            }),
            ..Default::default()
        };
        Module::new(
            "<jit-test>".to_string(),
            Range {
                start: bias,
                end: bias + (u32::MAX as u64),
            },
            bias,
            info,
        )
    }

    /// Capture + fp-walk in this frame, then unwind via the provided JIT unwinder.
    #[inline(never)]
    fn capture_and_walk_jit(unw: &JitUnw, max: usize) -> (Vec<u64>, Vec<u64>) {
        let mut ctx = FhContext::zeroed();
        capture::fh_capture_context(&mut ctx);

        let mut rbp: u64;
        unsafe { core::arch::asm!("mov {}, rbp", out(reg) rbp) };
        let fp = fp_chain(rbp, max);

        let mut cache = <state::Cache>::default();
        let mut regs = crate::arch::make_regs(&ctx, u64::MAX);
        let mut addr = FrameAddress::from_instruction_pointer(crate::arch::context_ip(&ctx));
        let sp0 = crate::arch::context_sp(&ctx);
        let lo = sp0 & !0xfff;
        let hi = lo + 64 * 1024 * 1024;
        let mut read = |a: u64| -> Result<u64, ()> {
            if a < lo || a + 8 > hi || (a & 0x7) != 0 {
                return Err(());
            }
            Ok(unsafe { core::ptr::read_volatile(a as *const u64) })
        };

        let mut ips = vec![crate::arch::context_ip(&ctx)];
        for _ in 0..max {
            match unw.unwind_frame(addr, &mut regs, &mut cache, &mut read) {
                Ok(Some(caller)) if caller.address() != 0 => {
                    ips.push(caller.address());
                    addr = caller;
                }
                _ => break,
            }
        }
        black_box((ips, fp))
    }

    #[inline(never)]
    fn jit_b(unw: &JitUnw) -> (Vec<u64>, Vec<u64>) {
        black_box(capture_and_walk_jit(unw, 32))
    }
    #[inline(never)]
    fn jit_a(unw: &JitUnw) -> (Vec<u64>, Vec<u64>) {
        black_box(jit_b(unw))
    }

    #[test]
    fn jit_style_module_unwinds_real_code() {
        super::ensure_init();
        let bias = match main_load_bias() {
            Some(b) => b,
            None => return,
        };
        let (sh_addr, sh_size) = match eh_frame_section_from_exe() {
            Some(x) => x,
            None => {
                eprintln!("skipping: no .eh_frame section in /proc/self/exe");
                return;
            }
        };
        assert!(sh_size > 0);

        let module = build_jit_module(bias, bias + sh_addr, sh_size);
        let mut unw: JitUnw = UnwinderNative::new();
        unw.add_module(module);

        let (jit_ips, fp) = jit_a(&unw);
        assert!(
            jit_ips.len() >= 4,
            "JIT-path unwind too short ({}): {jit_ips:#x?}",
            jit_ips.len()
        );
        assert_frames_match("jit", &jit_ips, &fp, 3);
    }

    #[test]
    fn jit_auto_derives_code_range() {
        super::ensure_init();
        let bias = match main_load_bias() {
            Some(b) => b,
            None => return,
        };
        let (sh_addr, sh_size) = match eh_frame_section_from_exe() {
            Some(x) => x,
            None => return,
        };
        // fh_register_jit_auto must parse the FDEs and derive a valid range => returns 0.
        let eh_ptr = (bias + sh_addr) as *const u8;
        let rc = crate::modules::register_jit_eh_frame_auto(eh_ptr, sh_size);
        assert_eq!(rc, 0, "auto registration failed: {rc}");
        // Clean up (keyed by eh_frame address).
        crate::modules::deregister_jit_eh_frame(eh_ptr);
    }
}

/// A walk from a signal handler running on an alternate stack must continue past the signal
/// frame into the code the signal interrupted, given both stacks as windows.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod signal_frame {
    use super::*;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const MAX: usize = 64;
    static HANDLER_IPS: [AtomicU64; MAX] = [const { AtomicU64::new(0) }; MAX];
    static HANDLER_N: AtomicUsize = AtomicUsize::new(0);
    static EXPECTED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static ALT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static STACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static INTERRUPTED_IP: AtomicU64 = AtomicU64::new(0);

    extern "C" fn handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        // SAFETY: the kernel passes a valid ucontext_t to an SA_SIGINFO handler.
        let mcontext = unsafe { &(*(uc as *const libc::ucontext_t)).uc_mcontext };
        #[cfg(target_arch = "x86_64")]
        let ip = mcontext.gregs[libc::REG_RIP as usize] as u64;
        #[cfg(target_arch = "aarch64")]
        let ip = mcontext.pc;
        INTERRUPTED_IP.store(ip, Ordering::Relaxed);
        let mut ctx = FhContext::zeroed();
        capture::fh_capture_context(&mut ctx);
        let mut cur: FhCursor = unsafe { core::mem::zeroed() };
        let rc = cursor::cursor_init_bounds2(
            &mut cur,
            &ctx,
            ALT[0].load(Ordering::Relaxed),
            ALT[1].load(Ordering::Relaxed),
            STACK[0].load(Ordering::Relaxed),
            STACK[1].load(Ordering::Relaxed),
        );
        if rc != 0 {
            return;
        }
        let (mut ip, mut sp) = (0u64, 0u64);
        let mut n = 0;
        while n < MAX {
            let more = cursor::step(&mut cur, &mut ip, &mut sp);
            if ip != 0 {
                HANDLER_IPS[n].store(ip, Ordering::Relaxed);
                n += 1;
            }
            if more <= 0 {
                break;
            }
        }
        cursor::cursor_fini(&mut cur);
        HANDLER_N.store(n, Ordering::Release);
    }

    #[inline(never)]
    fn raise_c() {
        let rbp: u64;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!("mov {}, rbp", out(reg) rbp)
        };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("mov {}, x29", out(reg) rbp)
        };
        for (slot, ret) in EXPECTED.iter().zip(fp_chain(rbp, 4)) {
            slot.store(ret, Ordering::Relaxed);
        }
        unsafe { libc::raise(libc::SIGUSR1) };
        black_box(());
    }
    #[inline(never)]
    fn raise_b() {
        raise_c();
        black_box(());
    }
    #[inline(never)]
    fn raise_a() {
        raise_b();
        black_box(());
    }

    #[test]
    fn walk_continues_past_signal_frame_on_alternate_stack() {
        ensure_init();
        let (lo, hi) = crate::stackbounds::current();
        assert!(lo < hi, "thread stack bounds unknown");
        STACK[0].store(lo, Ordering::Relaxed);
        STACK[1].store(hi, Ordering::Relaxed);

        let mut alt = vec![0u8; 256 * 1024];
        let alt_lo = alt.as_mut_ptr() as u64;
        ALT[0].store(alt_lo, Ordering::Relaxed);
        ALT[1].store(alt_lo + alt.len() as u64, Ordering::Relaxed);
        unsafe {
            let ss = libc::stack_t {
                ss_sp: alt.as_mut_ptr().cast(),
                ss_flags: 0,
                ss_size: alt.len(),
            };
            let mut old_ss: libc::stack_t = core::mem::zeroed();
            assert_eq!(libc::sigaltstack(&ss, &mut old_ss), 0);
            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_sigaction = handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            let mut old_sa: libc::sigaction = core::mem::zeroed();
            assert_eq!(libc::sigaction(libc::SIGUSR1, &sa, &mut old_sa), 0);

            raise_a();

            libc::sigaction(libc::SIGUSR1, &old_sa, core::ptr::null_mut());
            libc::sigaltstack(&old_ss, core::ptr::null_mut());
        }

        let n = HANDLER_N.load(Ordering::Acquire);
        let walk: Vec<u64> = HANDLER_IPS[..n]
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        let expected: Vec<u64> = EXPECTED
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .take(3)
            .collect();
        assert!(
            expected.iter().all(|&e| e != 0),
            "fp oracle empty: {expected:#x?}"
        );
        // Stepping through the signal frame resumes at the exact interrupted instruction;
        // following frame pointers instead would skip it.
        let interrupted = INTERRUPTED_IP.load(Ordering::Relaxed);
        assert!(
            walk.contains(&interrupted),
            "walk did not resume at the interrupted instruction {interrupted:#x}\n walk={walk:#x?}"
        );
        let found = walk
            .windows(expected.len())
            .any(|w| w == expected.as_slice());
        assert!(
            found,
            "walk from the handler did not reach the interrupted code\n walk={walk:#x?}\n expected={expected:#x?}"
        );
    }
}

/// All slots share one rule cache. Walks on several threads, and walks from signal handlers
/// which interrupt those walks at any point (also in the middle of a cache insert), must
/// still each produce the right frames.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod shared_rule_cache {
    use super::*;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    const WALKERS: usize = 4;
    /// Walkers run until the handlers have made this many walks.
    const HANDLER_WALK_TARGET: usize = 5_000;
    /// Walkers stop after this long even if the handlers made fewer walks.
    const TIME_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

    static HANDLER_WALKS: AtomicUsize = AtomicUsize::new(0);
    static HANDLER_SKIPPED: AtomicUsize = AtomicUsize::new(0);
    static HANDLER_FAILURES: AtomicUsize = AtomicUsize::new(0);
    static FIRST_FAILURE_IP: AtomicU64 = AtomicU64::new(0);

    /// Walk from the handler, and check that the walk steps through the signal frame to
    /// the exact instruction the signal interrupted. Allocation-free.
    extern "C" fn handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
        // SAFETY: the kernel passes a valid ucontext_t to an SA_SIGINFO handler.
        let mcontext = unsafe { &(*(uc as *const libc::ucontext_t)).uc_mcontext };
        let interrupted = mcontext.gregs[libc::REG_RIP as usize] as u64;
        let mut ctx = FhContext::zeroed();
        capture::fh_capture_context(&mut ctx);
        let mut cur: FhCursor = unsafe { core::mem::zeroed() };
        if cursor::cursor_init(&mut cur, &ctx) != 0 {
            HANDLER_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let (mut ip, mut sp) = (0u64, 0u64);
        let mut found = false;
        for _ in 0..64 {
            let more = cursor::step(&mut cur, &mut ip, &mut sp);
            found |= ip == interrupted;
            if more <= 0 {
                break;
            }
        }
        cursor::cursor_fini(&mut cur);
        HANDLER_WALKS.fetch_add(1, Ordering::Relaxed);
        if !found {
            HANDLER_FAILURES.fetch_add(1, Ordering::Relaxed);
            let _ = FIRST_FAILURE_IP.compare_exchange(
                0,
                interrupted,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    #[test]
    fn walks_stay_correct_while_signal_walks_share_the_cache() {
        ensure_init();
        unsafe {
            let mut sa: libc::sigaction = core::mem::zeroed();
            sa.sa_sigaction = handler as *const () as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigemptyset(&mut sa.sa_mask);
            assert_eq!(
                libc::sigaction(libc::SIGUSR2, &sa, core::ptr::null_mut()),
                0
            );
        }

        let tids: Arc<Vec<AtomicU64>> = Arc::new((0..WALKERS).map(|_| AtomicU64::new(0)).collect());
        let done = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(Barrier::new(WALKERS + 1));
        // Walkers exit only after the signaller has stopped, so no signal targets an
        // exited thread.
        let finished = Arc::new(Barrier::new(WALKERS + 1));

        let walkers: Vec<_> = (0..WALKERS)
            .map(|i| {
                let (tids, done) = (tids.clone(), done.clone());
                let (started, finished) = (started.clone(), finished.clone());
                std::thread::spawn(move || {
                    crate::stackbounds::register_current_thread();
                    crate::state::thread_registered();
                    tids[i].store(unsafe { libc::pthread_self() } as u64, Ordering::Release);
                    started.wait();
                    let start = std::time::Instant::now();
                    let mut n = 0;
                    while HANDLER_WALKS.load(Ordering::Relaxed) < HANDLER_WALK_TARGET
                        && start.elapsed() < TIME_LIMIT
                    {
                        n += 1;
                        let (fh, fp) = depth_a();
                        assert_frames_match(&format!("walker {i} walk {n}"), &fh, &fp, 3);
                    }
                    done.fetch_add(1, Ordering::Release);
                    finished.wait();
                })
            })
            .collect();

        let stop = AtomicBool::new(false);
        started.wait();
        let mut sent = 0u64;
        while !stop.load(Ordering::Relaxed) {
            for tid in tids.iter() {
                unsafe {
                    libc::pthread_kill(
                        tid.load(Ordering::Acquire) as libc::pthread_t,
                        libc::SIGUSR2,
                    )
                };
                sent += 1;
            }
            std::thread::sleep(std::time::Duration::from_micros(5));
            if done.load(Ordering::Acquire) == WALKERS {
                stop.store(true, Ordering::Relaxed);
            }
        }
        finished.wait();
        let results: Vec<_> = walkers.into_iter().map(|w| w.join()).collect();

        let walks = HANDLER_WALKS.load(Ordering::Relaxed);
        let failures = HANDLER_FAILURES.load(Ordering::Relaxed);
        let skipped = HANDLER_SKIPPED.load(Ordering::Relaxed);
        eprintln!("signals sent: {sent}, handler walks: {walks}, skipped: {skipped}, failures: {failures}");
        for r in results {
            r.expect("a walker thread produced wrong frames");
        }
        assert!(
            walks >= HANDLER_WALK_TARGET,
            "too few handler walks ({walks}) to test anything"
        );
        assert_eq!(
            failures,
            0,
            "{failures} handler walks missed the interrupted ip (first: {:#x})",
            FIRST_FAILURE_IP.load(Ordering::Relaxed)
        );
    }
}

/// A second registration at the same `text_lo` fails until the first is deregistered.
#[test]
fn jit_registration_requires_deregistration() {
    ensure_init();
    let text_lo = 0x30_0000_0000u64;
    let eh = synthetic_eh_frame(text_lo, 0x800);
    let reg =
        || crate::modules::register_jit_eh_frame(eh.as_ptr(), eh.len(), text_lo, text_lo + 0x800);
    assert_eq!(reg(), 0);
    assert!(reg() < 0);
    crate::modules::deregister_jit(text_lo);
    assert_eq!(reg(), 0);
    crate::modules::deregister_jit(text_lo);
}

/// Prints the cost of one JIT registration as registered modules accumulate. Run with
/// `cargo test --release -- --ignored --nocapture jit_registration_cost`.
#[test]
#[ignore]
fn jit_registration_cost() {
    ensure_init();
    let base = 0x20_0000_0000u64;
    let total = 20_000u64;
    let eh: Vec<Vec<u8>> = (0..total)
        .map(|i| synthetic_eh_frame(base + i * 0x1000, 0x800))
        .collect();
    let mut start = std::time::Instant::now();
    for i in 0..total {
        let text_lo = base + i * 0x1000;
        let rc = crate::modules::register_jit_eh_frame(
            eh[i as usize].as_ptr(),
            eh[i as usize].len(),
            text_lo,
            text_lo + 0x800,
        );
        assert_eq!(rc, 0);
        if (i + 1) % 5000 == 0 {
            let per = start.elapsed().as_secs_f64() / 5000.0;
            println!(
                "modules {:>6}: {:8.1} us per registration",
                i + 1,
                per * 1e6
            );
            start = std::time::Instant::now();
        }
    }
    for i in 0..total {
        crate::modules::deregister_jit_eh_frame(eh[i as usize].as_ptr());
    }
}

/// The slot pool starts small and grows as threads register.
#[test]
fn slot_pool_grows_with_registered_threads() {
    ensure_init();
    for _ in 0..10 {
        state::thread_registered();
    }
    // At least 16 + 2 * 10 slots now exist; other tests may hold a few at any moment.
    let mut claimed = Vec::new();
    while let Some(c) = state::claim_slot() {
        claimed.push(c);
        if claimed.len() == 30 {
            break;
        }
    }
    assert_eq!(claimed.len(), 30, "pool did not grow");
    let mut indices: Vec<usize> = claimed.iter().map(|&(i, _)| i).collect();
    indices.sort_unstable();
    indices.dedup();
    assert_eq!(indices.len(), claimed.len(), "a slot was claimed twice");
    for (i, nonce) in claimed {
        assert!(state::nonce_matches(i, nonce));
        state::release_slot(i, nonce);
    }
}

/// Claims that start the scan at different slots wrap around the pool, and never hand out
/// a slot twice.
#[test]
fn claims_from_any_start_are_distinct() {
    ensure_init();
    // At least 16 slots exist; other tests may hold a few at any moment.
    let mut claimed = Vec::new();
    for k in 0..12u64 {
        // Spread the start over the whole pool, including its last slots.
        if let Some(c) = state::claim_slot_near(k.wrapping_mul(0x1234_5678_9abc_def1)) {
            claimed.push(c);
        }
    }
    assert_eq!(claimed.len(), 12, "a scan missed free slots");
    let mut indices: Vec<usize> = claimed.iter().map(|&(i, _)| i).collect();
    indices.sort_unstable();
    indices.dedup();
    assert_eq!(indices.len(), claimed.len(), "a slot was claimed twice");
    for (i, nonce) in claimed {
        assert!(state::nonce_matches(i, nonce));
        state::release_slot(i, nonce);
    }
}

/// The claim hint stays the same within a thread and differs between live threads.
#[test]
fn thread_hint_identifies_the_thread() {
    let here = crate::arch::thread_hint();
    assert_ne!(here, 0);
    assert_eq!(crate::arch::thread_hint(), here);
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let b = barrier.clone();
    // The other thread stays alive until both hints are read.
    let other = std::thread::spawn(move || {
        let hint = crate::arch::thread_hint();
        b.wait();
        hint
    });
    barrier.wait();
    let there = other.join().unwrap();
    assert_ne!(there, 0);
    assert_ne!(there, here);
}

/// Unwind info that needs a register the context does not hold is not applied: the frame
/// is unwound by frame pointer.
#[cfg(unix)]
#[test]
fn unknown_register_falls_back_to_the_frame_pointer() {
    use crate::api::{fh_cursor_fini, fh_cursor_init_bounds, fh_get_reg, fh_init, fh_step};

    let (text_lo, caller_ip) = (0x33_0000_0000u64, 0x34_0000_0000u64);
    // As `synthetic_eh_frame`, with an FDE that says: CFA = rbx + 16, return address at
    // CFA - 8. On aarch64: CFA = x19 + 16, return address in lr.
    #[cfg(target_arch = "x86_64")]
    const REGS: [u8; 4] = [16, 3, 0x90, 1];
    #[cfg(target_arch = "aarch64")]
    const REGS: [u8; 4] = [30, 19, 0, 0];
    let mut eh = Vec::new();
    eh.extend_from_slice(&16u32.to_le_bytes());
    eh.extend_from_slice(&0u32.to_le_bytes());
    eh.extend_from_slice(&[1, b'z', b'R', 0, 0x01, 0x78, REGS[0], 0x01, 0x00, 0, 0, 0]);
    eh.extend_from_slice(&28u32.to_le_bytes());
    eh.extend_from_slice(&24u32.to_le_bytes());
    eh.extend_from_slice(&text_lo.to_le_bytes());
    eh.extend_from_slice(&0x100u64.to_le_bytes());
    // DW_CFA_def_cfa reg 16, then DW_CFA_offset r16 1 on x86-64, padding.
    eh.extend_from_slice(&[0, 0x0c, REGS[1], 16, REGS[2], REGS[3], 0, 0]);
    eh.extend_from_slice(&0u32.to_le_bytes());

    // A frame record at the frame pointer: the caller's, then the return address.
    let stack = [0u64, 0, 0, caller_ip, 0, 0];
    let sp = stack.as_ptr() as u64;
    let ctx = FhContext {
        r: [text_lo + 32, sp, sp + 16, 0, 0],
    };
    assert_eq!(fh_init(0), 0);
    let text_hi = text_lo + 0x100;
    assert_eq!(
        crate::modules::register_jit_eh_frame(eh.as_ptr(), eh.len(), text_lo, text_hi),
        0
    );
    // SAFETY: an all-zero cursor is the state before fh_cursor_init.
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(fh_cursor_init_bounds(&mut cur, &ctx, sp, sp + 48), 0);
    let (mut ip, mut out_sp) = (0, 0);
    assert_eq!(fh_step(&mut cur, &mut ip, &mut out_sp), 1);
    fh_get_reg(&cur, &mut ip, &mut out_sp);
    assert_eq!((ip, out_sp), (caller_ip, sp + 32));
    fh_cursor_fini(&mut cur);
    crate::modules::deregister_jit(text_lo);
}

/// A frame pointer below sp ends the walk without a read, even when the bounds include
/// that memory: here, a guard page at the bottom of a stack, as Julia's task stacks have.
#[cfg(unix)]
#[test]
fn frame_pointer_below_sp_is_not_read() {
    use crate::api::{fh_cursor_fini, fh_cursor_init_bounds, fh_init, fh_step};

    // SAFETY: plain libc calls on a new mapping, which is never freed.
    let lo = unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let m = libc::mmap(
            core::ptr::null_mut(),
            3 * page,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_ne!(m, libc::MAP_FAILED);
        assert_eq!(libc::mprotect(m, page, libc::PROT_NONE), 0);
        m as u64
    };
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    let hi = lo + 3 * page;
    // An ip in no module, so the walk uses the frame pointer, which points into the guard
    // page below sp.
    let (ip, sp, fp) = (0x1000, lo + 2 * page, lo + 16);
    let ctx = FhContext {
        r: [ip, sp, fp, 0, 0],
    };
    assert_eq!(fh_init(0), 0);
    // SAFETY: an all-zero cursor is the state before fh_cursor_init.
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(fh_cursor_init_bounds(&mut cur, &ctx, lo, hi), 0);
    let (mut out_ip, mut out_sp) = (0, 0);
    assert_eq!(fh_step(&mut cur, &mut out_ip, &mut out_sp), 0);
    assert_eq!((out_ip, out_sp), (ip, sp));
    fh_cursor_fini(&mut cur);
}

/// A frame on one stack whose unwind info reads its caller's state from the other stack
/// is unwound when the other stack lies below it.
#[cfg(all(unix, target_arch = "x86_64"))]
#[test]
fn second_window_below_sp_is_read() {
    use crate::api::{fh_cursor_fini, fh_cursor_init_bounds2, fh_get_reg, fh_init, fh_step};

    let (text_lo, caller_ip) = (0x31_0000_0000u64, 0x32_0000_0000u64);
    // As `synthetic_eh_frame`, with an FDE that says: CFA = [rbp], return address at
    // [rbp + 8].
    let mut eh = Vec::new();
    eh.extend_from_slice(&16u32.to_le_bytes());
    eh.extend_from_slice(&0u32.to_le_bytes());
    eh.extend_from_slice(&[1, b'z', b'R', 0, 0x01, 0x78, 16, 0x01, 0x00, 0, 0, 0]);
    eh.extend_from_slice(&32u32.to_le_bytes());
    eh.extend_from_slice(&24u32.to_le_bytes());
    eh.extend_from_slice(&text_lo.to_le_bytes());
    eh.extend_from_slice(&0x100u64.to_le_bytes());
    // DW_CFA_def_cfa_expression { DW_OP_breg6 0, DW_OP_deref },
    // DW_CFA_expression r16 { DW_OP_breg6 8 }, padding.
    eh.extend_from_slice(&[0, 0x0f, 3, 0x76, 0, 0x06, 0x10, 16, 2, 0x76, 8, 0]);
    eh.extend_from_slice(&0u32.to_le_bytes());

    // Two stacks in one buffer: the frame is on the upper one, and rbp points into the
    // lower one.
    let mut stacks = [0u64; 512];
    let lo = stacks.as_mut_ptr() as u64;
    let mid = lo + 2048;
    let (sp, bp, caller_sp) = (mid + 512, lo + 512, lo + 1024);
    // SAFETY: both words are inside `stacks`.
    unsafe {
        *(bp as *mut u64) = caller_sp;
        *((bp + 8) as *mut u64) = caller_ip;
    }
    let ctx = FhContext {
        r: [text_lo + 32, sp, bp, 0, 0],
    };
    assert_eq!(fh_init(0), 0);
    let eh_end = text_lo + 0x100;
    assert_eq!(
        crate::modules::register_jit_eh_frame(eh.as_ptr(), eh.len(), text_lo, eh_end),
        0
    );
    // SAFETY: an all-zero cursor is the state before fh_cursor_init.
    let mut cur: FhCursor = unsafe { core::mem::zeroed() };
    assert_eq!(
        fh_cursor_init_bounds2(&mut cur, &ctx, mid, mid + 2048, lo, mid),
        0
    );
    let (mut ip, mut out_sp) = (0, 0);
    assert_eq!(fh_step(&mut cur, &mut ip, &mut out_sp), 1);
    fh_get_reg(&cur, &mut ip, &mut out_sp);
    assert_eq!((ip, out_sp), (caller_ip, caller_sp));
    fh_cursor_fini(&mut cur);
    crate::modules::deregister_jit(text_lo);
}
