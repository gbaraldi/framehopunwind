//! The unwind cursor. Async-signal-safe, except for the init functions that claim a slot
//! of the shared pool.
//!
//! A `fh_cursor` is an opaque, caller-allocated handle that just references a claimed
//! [`Slot`](crate::state::Slot) (which holds the real per-walk state + preallocated
//! cache). `fh_step` mirrors Julia's `jl_unw_step` contract exactly: it **outputs the
//! current frame's ip/sp, then advances** the cursor, returning `>0` if a further frame
//! exists, `0` at a clean end, `<0` on error.
//!
//! All entry points take **raw pointers** and copy the cursor in/out with `ptr::read` /
//! `ptr::write` — never `&`/`&mut` over caller memory, which may be uninitialized
//! (`fh_cursor` on entry) or aliased (`ip == sp`).
//!
//! A cursor carries a per-claim **nonce** checked against the slot's claim sequence, so
//! a stale cursor (copied struct, recycled slot) no-ops instead of corrupting the slot's
//! next owner.
//!
//! # Fault & slot-lifetime contract
//!
//! `fh_step`'s stack reads are bounds-checked but only *fault-bounded*: with the
//! sp-derived fallback window (a thread that did not call `fh_thread_register`) a bad
//! address can still hit `SIGSEGV`. We deliberately do **not** install a `SIGSEGV` handler
//! (it would conflict with the embedder's). Three consequences the caller must respect:
//!
//!  1. To make reads fault-free, give every walk exact mapped bounds (register the thread,
//!     or pass the target's stack range to [`cursor_init`] or
//!     [`cursor_init_no_alloc`]); out-of-stack reads
//!     then become a clean end-of-stack instead of a fault.
//!  2. Recovering from a faulting read by `longjmp`ing out of `fh_step` (Julia's
//!     `jl_set_safe_restore`) crosses this library's Rust frames — defined only while
//!     they hold no pending destructors (RFC 2945). The read path is kept
//!     destructor-free, but exact bounds are the supported configuration; the longjmp
//!     path is best-effort.
//!  3. A cursor holds a pooled slot from its init call until [`cursor_fini`]. The caller
//!     MUST run `cursor_fini` for every successful init, **including on a fault-recovery
//!     path** — the `longjmp` target must sit at or below the stepping scope so
//!     `cursor_fini` still runs afterwards; otherwise the slot leaks and, over repeated
//!     faults, a fixed pool drains and later walks that use it fail (backtraces
//!     silently stop). Julia satisfies this: `jl_set_safe_restore`'s `setjmp` is local to
//!     `jl_unw_stepn`, so a caught fault returns from it and the caller still runs
//!     `fh_cursor_fini`. Note `cursor_init` on a still-live cursor does NOT release the
//!     old slot (it cannot read the old contents safely); fini first.

use core::ffi::c_int;

use framehop::UnwinderNative;

use crate::arch::{self, FhContext};
use crate::state::{self, Snapshot};

/// Magic written into a live cursor, to catch use-of-uninitialized / double-fini.
const CURSOR_MAGIC: u64 = 0x46_48_43_55_52_53_00_01; // "FHCURS\0\x01"

/// Caller-allocated opaque cursor. Must be at least this size; the C header sizes it
/// generously. We only store an index + magic + claim nonce; the heavy state lives in
/// the slot.
#[repr(C)]
pub struct FhCursor {
    magic: u64,
    slot: u64,
    /// Claim nonce from [`state::claim_slot`]; must still match the slot's `seq` for
    /// this cursor to count as the live owner.
    nonce: u64,
    /// Reserved padding to fix the opaque-cursor ABI at 64 bytes (must match
    /// `fh_cursor` in the C header). Not currently used; all per-walk state lives in the
    /// pooled `SlotInner`.
    _reserved: [u64; 5],
}

// Compile-time ABI lock: the C header hard-codes these layouts (fh_cursor as
// uint64_t[8], fh_context as uint64_t[5]) and Julia stack-allocates both, so silent
// drift would corrupt the caller's stack frame. The header carries the matching
// static_asserts via FH_CURSOR_SIZE / FH_CONTEXT_SIZE.
const _: () = {
    assert!(core::mem::size_of::<FhCursor>() == 64);
    assert!(core::mem::align_of::<FhCursor>() == 8);
    assert!(core::mem::size_of::<crate::arch::FhContext>() == 40);
    assert!(core::mem::align_of::<crate::arch::FhContext>() == 8);
};

impl FhCursor {
    /// The canonical "not a live cursor" value, written on init failure and fini.
    #[inline]
    fn dead() -> Self {
        FhCursor {
            magic: 0,
            slot: u64::MAX,
            nonce: 0,
            _reserved: [0; 5],
        }
    }
    /// Live check: magic + slot index + claim nonce must all still hold.
    #[inline]
    fn is_live(&self) -> bool {
        self.magic == CURSOR_MAGIC
            && self.slot != u64::MAX
            && state::nonce_matches(self.slot as usize, self.nonce)
    }
}

/// Compute the effective stack-read window for a walk starting at `sp`, when the caller
/// did not pass explicit bounds.
///
/// Prefer the thread's registered bounds — but note these are the *current* (unwinding)
/// thread's pthread-stack bounds, so they only apply to same-thread walks whose sp is on
/// that stack; a cross-thread walk (sampler unwinding a suspended target) or a walk over
/// an embedder-managed stack (e.g. a Julia task stack) never matches and takes the
/// fallback. Callers that know the target's exact stack range should pass it to
/// [`cursor_init`] instead, which both covers those cases and makes the reads
/// fault-free. The fallback is a *bounded* window above the starting sp (the stack grows
/// downward, so callers' frames are at higher addresses): it caps how far a stray pointer
/// can stray but does NOT guarantee fault-freedom (the window may include unmapped pages
/// past the real stack top), so a faulting read is still possible and the embedder must
/// catch SIGSEGV (Julia uses `jl_set_safe_restore`). The fallback span is kept near a
/// typical `RLIMIT_STACK` rather than wide.
fn stack_window(sp: u64) -> (u64, u64) {
    const FALLBACK_SPAN: u64 = 16 * 1024 * 1024; // 16 MiB above sp (~typical RLIMIT_STACK)
    let (lo, hi) = crate::stackbounds::current();
    if lo != 0 && hi != 0 && sp >= lo && sp < hi {
        (lo, hi)
    } else {
        let lo = sp & !0xfff; // page-align down
        (lo, lo.saturating_add(FALLBACK_SPAN))
    }
}

/// Initialize `*cur` to unwind starting from `*ctx`. The walk claims a slot of the shared
/// pool, which may allocate, so this is not async-signal-safe: see
/// [`cursor_init_no_alloc`].
///
/// The walk reads the stack only in `[stack_lo, stack_hi)` and `[stack_lo2, stack_hi2)`.
/// An empty first range falls back to the registered-bounds / sp-window heuristic; an
/// empty second range is ignored. The second range is for a walk that starts on a signal
/// stack and crosses into the stack the signal interrupted.
///
/// Returns 0 on success, `<0` on failure (no published modules, or no free slot).
/// Pointers are non-null (FFI layer checks) and correctly sized; `*cur` may be
/// uninitialized (it is only written).
pub fn cursor_init(
    cur: *mut FhCursor,
    ctx: *const FhContext,
    stack_lo: u64,
    stack_hi: u64,
    stack_lo2: u64,
    stack_hi2: u64,
) -> c_int {
    cursor_init_impl(cur, ctx, stack_lo, stack_hi, stack_lo2, stack_hi2, None)
}

/// Like [`cursor_init`], but the walk claims a slot of the pool `pool`, made with
/// [`state::create_pool`], and fails if they are all busy. Async-signal-safe.
pub fn cursor_init_no_alloc(
    cur: *mut FhCursor,
    ctx: *const FhContext,
    stack_lo: u64,
    stack_hi: u64,
    stack_lo2: u64,
    stack_hi2: u64,
    pool: usize,
) -> c_int {
    cursor_init_impl(
        cur,
        ctx,
        stack_lo,
        stack_hi,
        stack_lo2,
        stack_hi2,
        Some(pool),
    )
}

/// `pool`: the pool to claim the slot from, or `None` for the shared pool.
fn cursor_init_impl(
    cur: *mut FhCursor,
    ctx: *const FhContext,
    stack_lo: u64,
    stack_hi: u64,
    stack_lo2: u64,
    stack_hi2: u64,
    pool: Option<usize>,
) -> c_int {
    // Write-only teardown: *cur may be uninitialized C memory, so never read it — which
    // also means a still-live cursor's slot is NOT released here (fini before re-init).
    // SAFETY: cur is valid for writes.
    unsafe { cur.write(FhCursor::dead()) };
    // SAFETY: every capture/extraction path writes all five context words.
    let ctx: FhContext = unsafe { ctx.read() };

    let claimed = match pool {
        Some(pool) => state::claim_pool_slot(pool),
        None => state::claim_slot(arch::thread_hint()),
    };
    let (slot_idx, nonce) = match claimed {
        Some(c) => c,
        None => return -1, // no free slot; skip this sample
    };
    let snap = state::acquire_snapshot(slot_idx);
    if snap.is_null() {
        state::release_slot(slot_idx, nonce);
        return -2; // nothing registered yet
    }

    // Derive the pointer-auth mask (aarch64/macOS) from the snapshot's max code address.
    // SAFETY: `snap` is hazard-protected for this slot until release.
    let max_code = unsafe { (*snap).max_code_addr };
    let mask = ptr_auth_mask(max_code);

    // An empty first range is replaced in the first step, unless the walk checks its
    // reads by then.
    let picked = stack_lo >= stack_hi;
    let (lo, hi) = if picked {
        (0, 0)
    } else {
        (stack_lo, stack_hi) // explicit, trusted verbatim; no TLS touched
    };

    // Populate the slot's per-walk state.
    let slot = match state::slot(slot_idx) {
        Some(s) => s,
        None => {
            state::release_slot(slot_idx, nonce);
            return -3;
        }
    };
    // SAFETY: we exclusively own the slot (won the claim CAS).
    let inner = unsafe { slot.inner_mut() };
    inner.regs = arch::make_regs(&ctx, mask);
    inner.cur_addr = arch::initial_frame_address(&ctx);
    inner.cur_ip = arch::context_ip(&ctx);
    inner.done = false;
    inner.snapshot = snap;
    inner.stack_lo = lo;
    inner.stack_hi = hi;
    inner.picked = picked;
    inner.checked = false;
    (inner.stack_lo2, inner.stack_hi2) = if stack_lo2 < stack_hi2 {
        (stack_lo2, stack_hi2)
    } else {
        (0, 0)
    };

    // SAFETY: cur is valid for writes (see above).
    unsafe {
        cur.write(FhCursor {
            magic: CURSOR_MAGIC,
            slot: slot_idx as u64,
            nonce,
            _reserved: [0; 5],
        });
    }
    0
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn ptr_auth_mask(max_code: u64) -> u64 {
    // macOS arm64e signs return addresses; derive a mask from the highest known code
    // address (leading zero bits are reserved for the PAC hash). On Linux/FreeBSD this is
    // effectively a no-op because code lives in the low canonical range.
    if max_code == 0 {
        u64::MAX
    } else {
        u64::MAX >> max_code.leading_zeros()
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn ptr_auth_mask(_max_code: u64) -> u64 {
    u64::MAX
}

/// Advance one frame. Outputs the current frame's ip/sp into `*out_ip`/`*out_sp`, then
/// steps to the caller. Returns `>0` if a further frame exists, `0` at end, `<0` on
/// error. Async-signal-safe. Outputs use raw writes, so `out_ip == out_sp` aliasing is
/// last-write-wins rather than UB.
pub fn step(cur: *mut FhCursor, out_ip: *mut u64, out_sp: *mut u64) -> c_int {
    // SAFETY: non-null (FFI layer) and valid for writes per the C contract.
    unsafe {
        out_ip.write(0);
        out_sp.write(0);
    }
    // SAFETY: non-null; copied out so output writes cannot alias our view.
    let c: FhCursor = unsafe { cur.read() };
    if !c.is_live() {
        return -1;
    }
    let slot_idx = c.slot as usize;
    let slot = match state::slot(slot_idx) {
        Some(s) => s,
        None => return -1,
    };
    // SAFETY: live owner (nonce checked) until fini; single `&mut`, split into disjoint
    // field borrows below.
    let inner = unsafe { slot.inner_mut() };
    if inner.done {
        return 0;
    }
    if inner.snapshot.is_null() {
        return -1;
    }

    // Output the CURRENT frame first (matches jl_unw_step semantics).
    // SAFETY: valid for writes (see above).
    unsafe {
        out_ip.write(inner.cur_ip);
        out_sp.write(inner.regs.sp());
    }

    // SAFETY: `snapshot` is hazard-protected for this slot until fini.
    let snap: &Snapshot = unsafe { &*inner.snapshot };

    if inner.picked && !inner.checked && inner.stack_hi == 0 {
        (inner.stack_lo, inner.stack_hi) = stack_window(inner.regs.sp());
    }
    let stack_lo = inner.stack_lo;
    let stack_hi = inner.stack_hi;
    let stack_lo2 = inner.stack_lo2;
    let stack_hi2 = inner.stack_hi2;
    // Unwinding a frame reads only at or above its sp, except for the red zone below it
    // (128 bytes on x86-64 and on Apple arm64). The bounds can include memory below sp
    // that is not mapped, such as a guard page at the bottom of the stack, which a frame
    // pointer that is not one could otherwise reach: framehop's aarch64 frame-pointer rule
    // reads before it checks that the frame moves up the stack.
    // The limit applies in the window that holds sp. The other window is another stack,
    // which can lie below this one.
    const RED_ZONE: u64 = 128;
    let sp = inner.regs.sp();
    let sp_floor = sp.saturating_sub(RED_ZONE);
    let (stack_lo, stack_lo2) = if sp >= stack_lo2 && sp <= stack_hi2 {
        (stack_lo, stack_lo2.max(sp_floor))
    } else {
        (stack_lo.max(sp_floor), stack_lo2)
    };
    let checked = inner.checked;
    let blocks = &mut inner.blocks;
    let next_block = &mut inner.next_block;
    let mut read_stack = move |addr: u64| -> Result<u64, ()> {
        // Bounded + aligned read of the target stack. This caps how far a stray pointer
        // can reach but is fault-*bounded*, not fault-free: with only the SP-derived
        // fallback window the range may include unmapped pages, so the read below can still
        // fault and the embedder must catch SIGSEGV (Julia: jl_set_safe_restore).
        let end = addr.saturating_add(8);
        let in_window = addr >= stack_lo && end <= stack_hi;
        let in_window2 = addr >= stack_lo2 && end <= stack_hi2;
        if (addr & 0x7) != 0 {
            return Err(());
        }
        if !(in_window || in_window2) {
            // An aligned read lies in one block.
            let block = addr & !(crate::readable::BLOCK - 1);
            // No entry of `blocks` is the first block: 0 marks an unused one.
            if !checked || block == 0 {
                return Err(());
            }
            // Most reads are in the block of the read before, which is kept first.
            if blocks[0] != block {
                let i = match blocks.iter().position(|&b| b == block) {
                    Some(i) => i,
                    None => {
                        if !crate::readable::block_is_readable(block) {
                            return Err(());
                        }
                        let i = 1 + *next_block as usize;
                        *next_block = (*next_block + 1) % (state::CHECKED_BLOCKS as u8 - 1);
                        blocks[i] = block;
                        i
                    }
                };
                blocks.swap(0, i);
            }
        }
        // SAFETY: addr is 8-aligned, and within a stack window or a block the OS said is
        // readable. With exact bounds this never faults. With the fallback window, or if
        // the block is unmapped after the OS was asked, a fault is possible and is the
        // embedder's SIGSEGV handler's responsibility.
        Ok(unsafe { core::ptr::read_volatile(addr as *const u64) })
    };

    // Past the kernel's signal trampoline, the caller stopped at the restored pc, so
    // unwind it like a first frame.
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if crate::sigreturn::is_trampoline(inner.cur_ip) {
        return match crate::sigreturn::restore(&mut inner.regs, &mut read_stack) {
            Some(pc) if pc != 0 => {
                inner.cur_ip = pc;
                inner.cur_addr = framehop::FrameAddress::from_instruction_pointer(pc);
                1
            }
            _ => {
                inner.done = true;
                0
            }
        };
    }

    // Disjoint field borrows of `*inner`: cur_addr (Copy), &mut regs, &mut cache.
    let cur_addr = inner.cur_addr;
    #[cfg(target_arch = "aarch64")]
    let (lr, sp, fp) = (inner.regs.lr(), inner.regs.sp(), inner.regs.fp());
    // SAFETY: a snapshot's id is not 0 and no other snapshot has it.
    let module =
        unsafe { crate::modlist::MEMO.find(&snap.unw, snap.id, cur_addr.address_for_lookup()) };
    let result = UnwinderNative::unwind_frame_with_module(
        module,
        cur_addr,
        &mut inner.regs,
        &mut inner.cache,
        &mut read_stack,
    );

    // A context holds only the pc, sp, fp and lr, so unwind info that computes the frame
    // from another register cannot be applied to the first frames. Unwind such a frame by
    // frame pointer instead. On x86-64, framehop does that itself.
    #[cfg(target_arch = "aarch64")]
    let result = match result {
        Err(framehop::Error::RegisterValueUnknown) => {
            inner.regs = framehop::aarch64::UnwindRegsAarch64::new_with_ptr_auth_mask(
                inner.regs.lr_mask(),
                lr,
                sp,
                fp,
            );
            UnwinderNative::<state::Bytes>::unwind_frame_with_module(
                None,
                cur_addr,
                &mut inner.regs,
                &mut inner.cache,
                &mut read_stack,
            )
        }
        result => result,
    };

    match result {
        // After a signal frame the address is an instruction pointer: the caller stopped
        // at that exact instruction, so it is unwound like a first frame. A null one ends
        // the stack.
        Ok(Some(address)) if address.address() != 0 => {
            inner.cur_ip = address.address();
            inner.cur_addr = address;
            1 // more frames may follow
        }
        Ok(Some(_)) => {
            inner.done = true;
            0
        }
        Ok(None) => {
            inner.done = true;
            0 // reached root; current frame already emitted
        }
        // Any unwind error (incl. a bad stack read) is a normal truncation: the frames
        // emitted so far are valid.
        Err(_) => {
            inner.done = true;
            0
        }
    }
}

/// Let the walk of `*cur` also read outside its stack ranges, in memory that the OS says
/// is readable, and drop a first range that this library would pick. The walk asks the OS
/// once for each 4 KiB block it reads, and remembers 16 of them. Returns 0, -1 if the
/// cursor is not live, or -2 with the walk unchanged if the OS cannot be asked.
/// Async-signal-safe.
pub fn cursor_check_reads(cur: *mut FhCursor) -> c_int {
    // SAFETY: non-null (FFI layer); copy out (see `step`).
    let c: FhCursor = unsafe { cur.read() };
    if !c.is_live() {
        return -1;
    }
    let slot = match state::slot(c.slot as usize) {
        Some(s) => s,
        None => return -1,
    };
    if !crate::readable::checks() {
        return -2;
    }
    // SAFETY: live owner (nonce checked) until fini.
    let inner = unsafe { slot.inner_mut() };
    if inner.picked {
        inner.stack_lo = 0;
        inner.stack_hi = 0;
    }
    inner.checked = true;
    inner.blocks = [0; state::CHECKED_BLOCKS];
    inner.next_block = 0;
    0
}

/// Read the current ip/sp without advancing (mirrors `jl_unw_get` on an initialized
/// cursor). Read-only: takes only a shared view of the slot state, so it never
/// manufactures a `&mut` from a `const fh_cursor *`.
pub fn get_reg(cur: *const FhCursor, out_ip: *mut u64, out_sp: *mut u64) {
    // SAFETY: non-null (FFI layer) and valid for writes per the C contract.
    unsafe {
        out_ip.write(0);
        out_sp.write(0);
    }
    // SAFETY: non-null; copy out (see `step`).
    let c: FhCursor = unsafe { cur.read() };
    if !c.is_live() {
        return;
    }
    if let Some(slot) = state::slot(c.slot as usize) {
        // SAFETY: owned by this cursor; `step`'s exclusive borrow ends before it returns.
        let inner = unsafe { slot.inner_ref() };
        // SAFETY: valid for writes (see above).
        unsafe {
            out_ip.write(inner.cur_ip);
            out_sp.write(inner.regs.sp());
        }
    }
}

/// Release the cursor's slot. Idempotent (the release CAS makes a stale or repeated fini
/// a no-op); async-signal-safe.
pub fn cursor_fini(cur: *mut FhCursor) {
    // SAFETY: cur is non-null (FFI layer).
    let c: FhCursor = unsafe { cur.read() };
    if c.magic == CURSOR_MAGIC && c.slot != u64::MAX {
        // The nonce CAS inside makes a stale copy's release a no-op.
        state::release_slot(c.slot as usize, c.nonce);
    }
    // SAFETY: valid for writes.
    unsafe { cur.write(FhCursor::dead()) };
}
