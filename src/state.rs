//! Global unwinder state, published as an immutable snapshot and read from
//! (potentially) a signal handler.
//!
//! # Concurrency model
//!
//! The set of modules (a [`ModuleList`]) changes over time as code is JIT
//! compiled and shared objects are loaded/unloaded. Writers (JIT registration, dlopen
//! refresh) run **off** the signal path, may allocate and take a mutex among
//! themselves, and publish a brand-new immutable [`Snapshot`] via an atomic pointer.
//!
//! Readers (the unwind path, possibly inside a `SIGPROF`/`SIGUSR` handler) must be
//! async-signal-safe: no allocation, no lock that a writer could be holding. We use a
//! hand-rolled **hazard pointer** scheme (the same idea `arc-swap` uses internally, but
//! with guarantees we can audit). A reader publishes the snapshot pointer it is about
//! to use into a global hazard slot, then re-checks that the pointer is still current.
//! A writer only frees a retired snapshot once no hazard slot references it — and that
//! free happens on the writer thread, never in a signal handler.
//!
//! Each in-flight unwind also owns a preallocated framehop [`Cache`] (carried in the
//! same slot), so the signal path never allocates a cache. Slots are claimed with a
//! lock-free CAS scan, which is signal-safe.

use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, TryLockError};
use std::time::{Duration, Instant};

use framehop::{CacheNative, FrameAddress, MustNotAllocateDuringUnwind, UnwindRegsNative};

use crate::modlist::ModuleList;

/// Unwind-section and code bytes, read in place (see "Module lifetime" in the header).
pub type Bytes = &'static [u8];

/// The module set that walks look addresses up in.
pub type Unw = ModuleList;
/// The native-arch framehop cache, preallocated per slot. It does not allocate during
/// unwinding.
pub type Cache = CacheNative<MustNotAllocateDuringUnwind>;

/// An immutable published view of the module set. Never mutated after publication.
pub struct Snapshot {
    pub unw: Unw,
    /// Never 0, and different for every snapshot.
    pub id: u64,
    /// `max_known_code_address()` cached for cheap aarch64 pointer-auth mask derivation.
    pub max_code_addr: u64,
}

// SAFETY: A published `Snapshot` is immutable. A walk only reads the module list (the
// mutable scratch state lives in the per-call `Cache` and the `read_stack` closure, both
// owned exclusively by one cursor). `Bytes` is immutable.
// Therefore concurrent shared access from multiple unwinding threads is sound.
unsafe impl Send for Snapshot {}
unsafe impl Sync for Snapshot {}

/// Per-cursor mutable state. Touched only by the single cursor that has claimed the
/// enclosing [`Slot`] (guaranteed by `in_use`), so interior mutability is sound.
pub struct SlotInner {
    pub cache: Cache,
    pub regs: UnwindRegsNative,
    pub cur_addr: FrameAddress,
    pub cur_ip: u64,
    pub done: bool,
    /// The hazard-protected snapshot this walk is reading from.
    pub snapshot: *const Snapshot,
    /// Effective `[lo, hi)` stack-read window for this walk.
    pub stack_lo: u64,
    pub stack_hi: u64,
    /// A second window, or `(0, 0)`: the stack a signal interrupted, when the walk starts
    /// on a signal stack.
    pub stack_lo2: u64,
    pub stack_hi2: u64,
    /// Whether the walk may take locks and allocate, so that it rescans the loaded objects
    /// when it meets an address in none of them, this many more times.
    pub refreshes_left: u8,
}

/// A reusable unwinding slot: a hazard cell + a preallocated cache + per-walk state.
///
/// Concurrent walks use neighboring slots, and each step writes its slot's state and
/// reads its `seq`. The alignment keeps two slots off the same cache lines; 128 bytes
/// because x86-64 and Apple arm64 fetch cache lines in pairs or 128-byte units.
#[repr(align(128))]
pub struct Slot {
    /// Claimed exclusively by one cursor for the duration of a stack walk.
    pub in_use: AtomicBool,
    /// Claim sequence, bumped on every claim and release. A cursor keeps the claim-time
    /// value as its nonce; a stale cursor (copy, double-fini) mismatches and no-ops.
    pub seq: AtomicU64,
    /// The snapshot pointer this slot is currently protecting from reclamation.
    pub hazard: AtomicPtr<Snapshot>,
    inner: UnsafeCell<SlotInner>,
}

// SAFETY: `inner` is only ever accessed through `&mut` by the unique cursor that won the
// `in_use` CAS; all cross-thread access (`in_use`, `hazard`) goes through atomics.
unsafe impl Sync for Slot {}
unsafe impl Send for Slot {}

impl Slot {
    fn new() -> Self {
        Slot {
            in_use: AtomicBool::new(false),
            seq: AtomicU64::new(0),
            hazard: AtomicPtr::new(ptr::null_mut()),
            inner: UnsafeCell::new(placeholder_inner()),
        }
    }

    /// Get exclusive access to the slot's inner state.
    ///
    /// # Safety
    /// The caller must hold this slot (won its `in_use` CAS) and must not alias.
    // mut_from_ref: exclusivity clippy can't see is provided by the `in_use` CAS.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    pub unsafe fn inner_mut(&self) -> &mut SlotInner {
        &mut *self.inner.get()
    }

    /// Shared access to the slot's inner state (read-only peeks like `fh_get_reg`).
    ///
    /// # Safety
    /// The caller must hold this slot; no [`inner_mut`](Self::inner_mut) borrow may be live.
    #[inline]
    pub unsafe fn inner_ref(&self) -> &SlotInner {
        &*self.inner.get()
    }
}

fn placeholder_inner() -> SlotInner {
    SlotInner {
        cache: Cache::default(),
        regs: super::arch::make_regs(&super::arch::FhContext::zeroed(), u64::MAX),
        cur_addr: FrameAddress::from_instruction_pointer(0),
        cur_ip: 0,
        done: true,
        snapshot: ptr::null(),
        stack_lo: 0,
        stack_hi: 0,
        stack_lo2: 0,
        stack_hi2: 0,
        refreshes_left: 0,
    }
}

/// Writer-only bookkeeping, guarded by `WRITER`.
struct WriterState {
    /// Snapshots that have been replaced but may still be referenced by an in-flight
    /// reader. Freed lazily once no hazard slot references them.
    retired: Vec<*mut Snapshot>,
}

// SAFETY: only ever accessed under the `WRITER` mutex, on non-signal threads.
unsafe impl Send for WriterState {}

// ---------------------------------------------------------------------------
// Internal invariants behind the concurrency contract in include/framehopunwind.h.
//
// Read path (guarantee 1): code from fh_cursor_init_no_alloc to fh_cursor_fini must not allocate, take a
// lock, create a thread, call the loader, or touch thread-local storage, whose first access on a
// thread can allocate when this library is loaded with dlopen (tests/c_no_alloc.c checks this).
// Slots and their caches are preallocated; only fh_cursor_init,
// which is not on the read path, adds slots. The path reads an immutable snapshot of
// the module set through an atomic pointer and a hazard pointer. Stack reads are bounded volatile
// loads. tests/cache_wrap.rs checks that no allocation happens, and framehop's PE unit tests
// check the same for its Windows x86-64 unwinder.
//
// Writers never wait for readers (guarantee 2): a publish swaps CURRENT and retires the old
// snapshot. `reclaim` frees it only when no slot's hazard references it, and otherwise leaves it
// for a later publish. A reader can hold a snapshot while its cursor is open, also while suspended.
// This only delays one free. The slot chunk table is append-only and never freed, so the hazard
// scan needs no coordination.
//
// Lock order (see modules/mod.rs): loader -> REGISTRY -> WRITER. Allocation under either lock is
// permitted: the heap never waits on the loader or on this library. Module lifetime: see `Bytes`.
//
// Fault recovery: the embedder can longjmp out of fh_step after a faulting read, and must still
// call fh_cursor_fini. Rust defines such a longjmp only across frames without destructors. The
// read path holds no allocations or locks, but some framehop frames hold values with trivial
// destructors (ArrayVec), so the header calls this path best-effort.
// ---------------------------------------------------------------------------

/// The currently published snapshot. Null until the first publish.
static CURRENT: AtomicPtr<Snapshot> = AtomicPtr::new(ptr::null_mut());

/// Slots per chunk of the shared slot pool.
const SLOT_CHUNK: usize = 8;
/// The most chunks the shared pool grows to.
const MAX_SLOT_CHUNKS: usize = 128;

/// The shared slot pool, in chunks that are published once and never freed, so the signal path
/// can scan them without locks. Grown by [`add_chunk`], off the signal path. SeqCst
/// publication keeps a reclaiming writer from missing a chunk a reader has claimed from.
static SLOT_CHUNKS: [AtomicPtr<Slot>; MAX_SLOT_CHUNKS] =
    [const { AtomicPtr::new(ptr::null_mut()) }; MAX_SLOT_CHUNKS];
/// Serializes pool growth; holds the number of slots allocated.
static SLOTS_ALLOCATED: Mutex<usize> = Mutex::new(0);
/// The number of slots in published chunks. Stored after the chunk pointers it covers, so
/// a reader that loads a count finds every chunk below it in `SLOT_CHUNKS`.
static SLOTS_PUBLISHED: AtomicUsize = AtomicUsize::new(0);

/// Serializes writers and guards the retired list. Never taken on the signal path.
static WRITER: Mutex<WriterState> = Mutex::new(WriterState {
    retired: Vec::new(),
});

/// Slots allocated by `init(0)`.
const DEFAULT_SLOTS: usize = 16;

/// The most pools [`create_pool`] makes.
const MAX_POOLS: usize = 64;
/// The most slots in one such pool.
const MAX_POOL_SLOTS: usize = 1024;
/// Set in the index of a slot of a pool made by [`create_pool`]. The pool number is in
/// bits 16 to 31 and the slot's place in the pool in the low 16.
const POOL_SLOT: usize = 1 << 32;

/// A pool of a fixed size, for walks that cannot allocate. Published once and never freed.
struct FixedPool {
    slots: AtomicPtr<Slot>,
    /// Stored before `slots`, so a reader that loads `slots` finds the length.
    len: AtomicUsize,
}

static POOLS: [FixedPool; MAX_POOLS] = [const {
    FixedPool {
        slots: AtomicPtr::new(ptr::null_mut()),
        len: AtomicUsize::new(0),
    }
}; MAX_POOLS];
/// Serializes [`create_pool`]; holds the number of pools made.
static POOLS_CREATED: Mutex<usize> = Mutex::new(0);

/// Make a pool of `num_slots` slots and return its number, or `None` if `num_slots` is 0
/// or too large, or if no more pools can be made. Off the signal path.
pub fn create_pool(num_slots: usize) -> Option<usize> {
    if num_slots == 0 || num_slots > MAX_POOL_SLOTS {
        return None;
    }
    let mut created = POOLS_CREATED.lock().unwrap_or_else(|e| e.into_inner());
    let pool = POOLS.get(*created)?;
    let slots: Box<[Slot]> = (0..num_slots).map(|_| Slot::new()).collect();
    pool.len.store(num_slots, Ordering::SeqCst);
    // SeqCst, as for a chunk of the shared pool.
    pool.slots
        .store(Box::leak(slots).as_mut_ptr(), Ordering::SeqCst);
    *created += 1;
    Some(*created - 1)
}

#[inline]
fn pool_slots(pool: usize) -> Option<&'static [Slot]> {
    let pool = POOLS.get(pool)?;
    let first = pool.slots.load(Ordering::SeqCst);
    if first.is_null() {
        return None;
    }
    // SAFETY: a published pool holds `len` initialized slots and is never freed.
    Some(unsafe { core::slice::from_raw_parts(first, pool.len.load(Ordering::SeqCst)) })
}

/// Claim a free slot of pool `pool`. Lock-free and signal-safe. Returns the slot index and
/// the claim nonce, as [`claim_slot`] does, or `None` if every slot is busy or there is no
/// such pool.
pub fn claim_pool_slot(pool: usize) -> Option<(usize, u64)> {
    for (i, s) in pool_slots(pool)?.iter().enumerate() {
        if try_claim(s) {
            let nonce = s.seq.fetch_add(1, Ordering::Relaxed) + 1;
            return Some((POOL_SLOT | (pool << 16) | i, nonce));
        }
    }
    None
}

/// Mark `s` claimed if it is free.
#[inline]
fn try_claim(s: &Slot) -> bool {
    // Load before the CAS: a CAS takes the cache line exclusively even when it fails,
    // which would take the line from the core whose walk owns the slot.
    !s.in_use.load(Ordering::Relaxed)
        && s.in_use
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
}

/// Allocate the shared slot pool: `num_slots`, or a default if 0. Off the signal path.
pub fn init(num_slots: usize) {
    ensure_slots(if num_slots == 0 {
        DEFAULT_SLOTS
    } else {
        num_slots
    });
}

/// Grow the pool to at least `n` slots (rounded up to whole chunks, up to the maximum).
/// Off the signal path.
fn ensure_slots(n: usize) {
    let mut allocated = SLOTS_ALLOCATED.lock().unwrap_or_else(|e| e.into_inner());
    while *allocated < n && add_chunk(&mut allocated) {}
}

/// Allocate and publish one chunk. False if the pool is at its maximum. Off the signal
/// path: it allocates the slots' caches.
fn add_chunk(allocated: &mut usize) -> bool {
    if *allocated >= SLOT_CHUNK * MAX_SLOT_CHUNKS {
        return false;
    }
    let chunk: Box<[Slot]> = (0..SLOT_CHUNK).map(|_| Slot::new()).collect();
    let first = Box::leak(chunk).as_mut_ptr();
    SLOT_CHUNKS[*allocated / SLOT_CHUNK].store(first, Ordering::SeqCst);
    *allocated += SLOT_CHUNK;
    SLOTS_PUBLISHED.store(*allocated, Ordering::SeqCst);
    true
}

#[inline]
fn slot_chunk(i: usize) -> Option<&'static [Slot]> {
    let first = SLOT_CHUNKS.get(i)?.load(Ordering::SeqCst);
    if first.is_null() {
        return None;
    }
    // SAFETY: a published chunk holds SLOT_CHUNK initialized slots and is never freed.
    Some(unsafe { core::slice::from_raw_parts(first, SLOT_CHUNK) })
}

/// Every allocated slot, of the shared pool and of the pools made by [`create_pool`].
/// Signal-safe.
#[inline]
fn slots() -> impl Iterator<Item = &'static Slot> {
    let shared = (0..MAX_SLOT_CHUNKS).map_while(slot_chunk).flatten();
    shared.chain((0..MAX_POOLS).map_while(pool_slots).flatten())
}

/// The longest a walk waits for another walk that is adding slots to the shared pool.
const GROW_WAIT: Duration = Duration::from_millis(100);
/// A walk gave up waiting for the walk that holds [`SLOTS_ALLOCATED`]. Its holder may
/// never release it (the embedder can abandon a thread's stack), so later walks do not
/// wait for it. Cleared when a walk next takes the lock.
static GROWER_STUCK: AtomicBool = AtomicBool::new(false);

/// Claim a free slot of the shared pool. Returns the slot index and the claim nonce the
/// cursor must present on later access (see [`Slot::seq`]).
///
/// If every slot is busy this adds a chunk to the pool, so it may allocate and is not
/// signal-safe. If another walk is adding one, it waits for a slot for up to
/// [`GROW_WAIT`], then fails. `hint` is as for [`scan_slots`].
pub fn claim_slot(hint: u64) -> Option<(usize, u64)> {
    let claimed = scan_slots(hint);
    if claimed.is_some() {
        return claimed;
    }
    let mut waiting_since = None;
    loop {
        let mut allocated = match SLOTS_ALLOCATED.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                if GROWER_STUCK.load(Ordering::Relaxed) {
                    return None;
                }
                if waiting_since.get_or_insert_with(Instant::now).elapsed() > GROW_WAIT {
                    GROWER_STUCK.store(true, Ordering::Relaxed);
                    return None;
                }
                std::thread::yield_now();
                // The other walk may have added slots.
                match scan_slots(hint) {
                    Some(claimed) => return Some(claimed),
                    None => continue,
                }
            }
        };
        GROWER_STUCK.store(false, Ordering::Relaxed);
        loop {
            // Slots may have been freed, or added by a walk that held the lock before.
            let claimed = scan_slots(hint);
            if claimed.is_some() || !add_chunk(&mut allocated) {
                return claimed;
            }
        }
    }
}

/// Claim a free slot of the shared pool, without adding any. Lock-free and signal-safe.
///
/// The scan starts at a slot chosen from `hint` and wraps around. Callers pass a value
/// that identifies the walking thread, so that a thread's walks reuse the same slot and
/// its warm rule cache, and walks on different threads start at different slots instead
/// of contending for the first ones.
pub(crate) fn scan_slots(hint: u64) -> Option<(usize, u64)> {
    let n = SLOTS_PUBLISHED.load(Ordering::SeqCst);
    if n == 0 {
        return None;
    }
    // Mix the hint, whose low bits are often zero, and map it onto [0, n) with a
    // multiply-high instead of a division.
    let mixed = hint.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut i = ((u128::from(mixed) * n as u128) >> 64) as usize;
    for _ in 0..n {
        let s = slot(i)?;
        if try_claim(s) {
            let nonce = s.seq.fetch_add(1, Ordering::Relaxed) + 1;
            return Some((i, nonce));
        }
        i += 1;
        if i == n {
            i = 0;
        }
    }
    None
}

/// True iff `nonce` is slot `idx`'s current claim nonce (presenting cursor is the live
/// owner, not a stale copy). Signal-safe.
#[inline]
pub fn nonce_matches(idx: usize, nonce: u64) -> bool {
    match slot(idx) {
        Some(s) => s.seq.load(Ordering::Relaxed) == nonce,
        None => false,
    }
}

#[inline]
pub fn slot(idx: usize) -> Option<&'static Slot> {
    if idx & POOL_SLOT != 0 {
        return pool_slots((idx >> 16) & 0xffff)?.get(idx & 0xffff);
    }
    slot_chunk(idx / SLOT_CHUNK)?.get(idx % SLOT_CHUNK)
}

/// Release a slot claimed with `nonce`: retire the claim, clear the hazard, mark the
/// slot free. Signal-safe. The release right is taken by CAS-ing `seq` from `nonce`, so
/// exactly one releaser wins; a stale copy / racing double-fini no-ops.
pub fn release_slot(idx: usize, nonce: u64) {
    if let Some(s) = slot(idx) {
        if s.seq
            .compare_exchange(
                nonce,
                nonce.wrapping_add(1),
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return; // not the live owner of this claim
        }
        s.hazard.store(ptr::null_mut(), Ordering::SeqCst);
        // Clears only the raw pointer; the snapshot is reclaimed by the writer, never here.
        // SAFETY: we won the release CAS, so we are the unique owner until in_use clears.
        unsafe {
            s.inner_mut().snapshot = ptr::null();
        }
        s.in_use.store(false, Ordering::Release);
    }
}

/// Acquire the current snapshot for `slot_idx` under hazard protection. Signal-safe.
/// Returns a raw pointer to a snapshot that is guaranteed not to be freed until this
/// slot's hazard is cleared (via [`release_slot`]). Returns null if no snapshot is
/// published yet.
pub fn acquire_snapshot(slot_idx: usize) -> *const Snapshot {
    let s = match slot(slot_idx) {
        Some(s) => s,
        None => return ptr::null(),
    };
    loop {
        let p = CURRENT.load(Ordering::Acquire);
        if p.is_null() {
            s.hazard.store(ptr::null_mut(), Ordering::SeqCst);
            return ptr::null();
        }
        s.hazard.store(p, Ordering::SeqCst);
        // Re-validate: if CURRENT is still p after we published the hazard, then p was
        // not retired before our hazard became visible, so it cannot be freed under us.
        //
        // This is a store-buffering (Dekker) pattern across two atomics (`hazard` and
        // `CURRENT`): the reader stores `hazard` then loads `CURRENT`, while the writer
        // swaps `CURRENT` then scans `hazard`. Correctness requires all four accesses to
        // share one total order, so the recheck load MUST be SeqCst (Acquire is too weak
        // on weakly-ordered hardware such as aarch64 — it would not order against the
        // writer's swap, admitting a use-after-free).
        // Return the pointer of this load: if the snapshot that the first load saw was
        // freed and another was allocated at its address, this one points to the new one.
        let current = CURRENT.load(Ordering::SeqCst);
        if current == p {
            return current as *const Snapshot;
        }
        // Otherwise a writer swapped; retry against the new current.
    }
}

/// True iff `p` is referenced by any hazard slot.
fn is_hazarded(p: *mut Snapshot) -> bool {
    slots().any(|s| s.hazard.load(Ordering::SeqCst) == p)
}

/// Free any retired snapshots that no reader still references. Writer-thread only.
fn reclaim(st: &mut WriterState) {
    st.retired.retain(|&p| {
        if is_hazarded(p) {
            true // keep; a reader still holds it
        } else {
            // SAFETY: not hazarded and already removed from CURRENT, so no new reader can
            // acquire it; this is the unique owner. Drop on the writer thread.
            unsafe { drop(Box::from_raw(p)) };
            false
        }
    });
}

/// The thread that holds `WRITER`, as its `thread_hint`, or 0.
static WRITER_OWNER: AtomicU64 = AtomicU64::new(0);

/// Clears `WRITER_OWNER` when the writer is done, before `WRITER` is unlocked.
struct WriterOwner;

impl Drop for WriterOwner {
    fn drop(&mut self) {
        WRITER_OWNER.store(0, Ordering::Release);
    }
}

/// Whether the thread with this `thread_hint` is publishing a module set.
/// Async-signal-safe.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub fn writer_is(thread: u64) -> bool {
    WRITER_OWNER.load(Ordering::Acquire) == thread
}

/// Run a mutation against a fresh clone of the current module set and publish it.
///
/// `f` receives an [`Unw`] (cloned from the current snapshot, or empty) and adds /
/// removes modules. Off the signal path; allocates.
pub fn with_writer<R>(f: impl FnOnce(&mut Unw) -> R) -> R {
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    WRITER_OWNER.store(crate::arch::thread_hint(), Ordering::Release);
    let _owner = WriterOwner;

    let cur = CURRENT.load(Ordering::Acquire);
    let mut new_unw: Unw = if cur.is_null() {
        ModuleList::new()
    } else {
        // SAFETY: cur is the current published snapshot; immutable and alive (we hold the
        // writer lock so no concurrent reclaim of CURRENT; CURRENT is only swapped here).
        unsafe { (*cur).unw.clone() }
    };

    let ret = f(&mut new_unw);

    let max_code_addr = new_unw.max_known_code_address();
    // Under the writer lock, so the ids are in publication order.
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let boxed = Box::into_raw(Box::new(Snapshot {
        unw: new_unw,
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        max_code_addr,
    }));
    // SeqCst (not AcqRel): pairs with the reader's SeqCst recheck load in acquire_snapshot
    // so the publish and the subsequent hazard scan share one total order with the reader's
    // hazard store and recheck (see acquire_snapshot).
    let old = CURRENT.swap(boxed, Ordering::SeqCst);
    if !old.is_null() {
        guard.retired.push(old);
    }
    reclaim(&mut guard);
    ret
}
