/* framehopunwind.h — C API for the framehop-backed unwinder.
 *
 * Replaces the subset of libunwind / dbghelp that Julia uses for backtraces and
 * profiling, plus JIT unwind-info registration.
 *
 * Two classes of entry point:
 *
 *   * Read path (async-signal-safe): fh_capture_context, fh_context_from_ucontext,
 *     fh_context_from_thread_state, fh_cursor_init_no_alloc, fh_cursor_check_reads,
 *     fh_step, fh_get_reg and fh_cursor_fini. Safe to call from a signal handler / profiler sampler. No
 *     allocation, no locks, no free. fh_supported and fh_jit_register_failures only
 *     read a value and are safe there too.
 *
 *   * Mutating path (NOT async-signal-safe): every other entry point. fh_init, fh_fini,
 *     fh_thread_register, fh_modules_refresh, fh_register_jit*, fh_deregister_jit*,
 *     fh_jit_module_count, fh_slot_pool_create, and fh_cursor_init, which may add slots
 *     for the walk. Call off the signal path (startup, dlopen, JIT compile, a walk
 *     outside a signal handler). They need no exclusion from concurrent walks.
 *
 * ---------------------------------------------------------------------------
 * Fault & cursor-slot lifetime contract (IMPORTANT — read before consuming)
 * ---------------------------------------------------------------------------
 * fh_step reads the target's live stack. The read is bounds-checked, but it is
 * fault-*bounded*, not fault-free: with only the sp-derived fallback window the window
 * can include unmapped pages, so a corrupt stack / bad unwind info can still make the
 * read hit a SIGSEGV. To make reads fault-free, give the walk exact mapped bounds:
 *   - same-thread walks on the thread's own pthread stack: call fh_thread_register on
 *     that thread beforehand (records its pthread stack bounds in TLS);
 *   - cross-thread walks (a sampler unwinding a suspended target) or walks over an
 *     embedder-managed stack (e.g. a Julia task stack): the registered bounds CANNOT
 *     apply — pass the target's stack range to fh_cursor_init instead, or to
 *     fh_cursor_init_no_alloc while the target is suspended;
 *   - a stack whose range is not known for certain: call fh_cursor_check_reads, and the
 *     walk asks the OS before it reads outside the ranges it was given.
 * With exact bounds, out-of-stack addresses become a clean end-of-stack instead of a
 * fault. This crate does NOT install its own SIGSEGV handler (it would conflict with the
 * embedder's, e.g. Julia's).
 *
 * ---------------------------------------------------------------------------
 * Concurrency contract
 * ---------------------------------------------------------------------------
 * Definitions. The read path and the mutating path are the two classes above. The
 * mutating path also includes the loader callbacks that this library installs on macOS
 * and Windows. A suspending thread has suspended another thread and has not yet resumed
 * it.
 *
 * Guarantees.
 *   1. The read path acquires nothing: no lock, heap allocation, loader call, thread
 *      creation, or first touch of thread-local storage. It never waits for another
 *      thread and is async-signal-safe. Starting a cursor retries only if a writer
 *      publishes at the same moment.
 *   2. Readers and writers never wait for each other.
 *
 * Obligations on the embedder.
 *   3. A suspending thread must call only the read path until it resumes its target. The
 *      target can hold any lock in the process, including the heap lock, the loader lock,
 *      and this library's locks. The read path waits on none of them (guarantee 1). But
 *      fh_modules_refresh, JIT registration, and any call that allocates or loads a library
 *      can wait on the target forever. This applies to every path that suspends a thread to
 *      walk it, not only the profiler.
 *   4. The embedder must not call the mutating path from a signal handler. It can call that
 *      path while the loader lock is held, for example from a library constructor.
 *   5. On Windows, the embedder must call fh_fini before it unloads this library, after
 *      profiling stops. Otherwise, a loader notification after the unload calls into
 *      unmapped code. Process exit needs no call.
 *   6. The embedder must not unload an object, or free the buffer of a JIT module, while
 *      a walk is unwinding that code. It must call fh_modules_refresh after every dlopen
 *      and dlclose, and deregister a JIT module before it frees the buffer.
 *
 * Module lifetime. The unwind tables and code of loaded objects, and the .eh_frame
 * buffers of JIT modules, are read in place, never copied. fh_modules_refresh updates the
 * set after a dlopen or dlclose (obligations 3, 4 and 6). Until then, walks use the old
 * set, and frames in newly loaded objects are unwound by frame pointer. On macOS, and on
 * Windows when it accepts this library's DLL notifications, the loader also notifies this
 * library of every load and unload: an object's module is removed before the object is
 * unmapped, and fh_modules_refresh only repeats an initial scan that failed. Once process
 * shutdown has begun (ExitProcess), Windows no longer updates the set.
 *
 * Unloading can make a walk fault. Removing a module does not wait for walks in progress,
 * so a walk that reaches a wrong frame can read an unloaded object or a freed JIT buffer.
 * Without loader notifications, an unloaded object also stays in the set until the next
 * fh_modules_refresh, so even a correct walk through code loaded into its range reads its
 * tables. Julia recovers from such faults with jl_set_safe_restore.
 *
 * Surviving a faulting read by longjmp-ing out of fh_step (Julia's jl_set_safe_restore)
 * crosses this library's Rust frames, which Rust defines only for frames without
 * destructors. The read path holds no allocations or locks, but some of framehop's frames
 * hold values with trivial destructors, so the longjmp path is best-effort. Exact stack
 * bounds keep stack reads from faulting.
 *
 * fh_thread_register records the calling thread's stack bounds in thread-local storage.
 * The first fh_step of a walk with an empty first stack range reads them, unless
 * fh_cursor_check_reads returned 0 for it. A thread's first access to that storage can
 * allocate (dyld lazy TLV on macOS, __tls_get_addr on ELF), so a thread that makes such
 * a call in a signal handler, or while it has suspended another thread, must have called
 * fh_thread_register before. This is the thread that runs the walk, not the thread it
 * walks. A walk with a non-empty first range does not read them.
 *
 * A cursor owns a pooled slot (a preallocated unwind cache) from its init call until
 * fh_cursor_fini. fh_cursor_init takes the slot from the shared pool, and adds 8 slots to
 * it when all are busy, up to 1024. fh_cursor_init_no_alloc takes the slot from a pool
 * the embedder made with fh_slot_pool_create, and returns <0 if all of its slots are busy
 * (skip that sample); it never allocates or blocks.
 *
 * A cursor is single-owner: do not copy the struct, share it across threads, or step it
 * concurrently. (A per-claim nonce makes fini on a stale copy or a racing double-fini a
 * no-op — defense-in-depth, do not rely on it.) fh_cursor_init on a still-live cursor
 * does NOT release the old slot — fini first, or the slot leaks.
 *
 * Therefore the caller MUST guarantee fh_cursor_fini runs for every successful
 * fh_cursor_init or fh_cursor_init_no_alloc, INCLUDING on any fault-recovery path. If
 * you rely on a SIGSEGV handler that longjmp/siglongjmps out of fh_step to survive a bad
 * read, the recovery target must be at or below the stepping scope so that fh_cursor_fini
 * still runs afterwards; otherwise the slot is never released and, over repeated faults,
 * a pool drains and all later walks that use it fail (backtraces silently stop). Julia
 * satisfies this: its jl_set_safe_restore setjmp is local to jl_unw_stepn, so a caught
 * fault returns from jl_unw_stepn and the caller still runs fh_cursor_fini (jl_unw_fini).
 *
 * Mapping to libunwind:
 *   unw_getcontext / RtlCaptureContext      -> fh_capture_context
 *   (signal ucontext_t / CONTEXT)           -> fh_context_from_ucontext
 *   unw_init_local / unw_init_local2        -> fh_cursor_init, or fh_cursor_init_no_alloc
 *                                              where the walk cannot allocate
 *   unw_get_reg(IP/SP) + unw_step           -> fh_step  (output-then-advance)
 *   _U_dyn_register / RtlAddFunctionTable   -> fh_register_jit
 *   _U_dyn_cancel   / RtlDeleteFunctionTable-> fh_deregister_jit
 */
#ifndef FRAMEHOPUNWIND_H
#define FRAMEHOPUNWIND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Caller-allocated register snapshot. Layout is private; only the size matters.
 *   x86_64 : r[0]=rip, r[1]=rsp, r[2]=rbp
 *   aarch64: r[0]=pc,  r[1]=sp,  r[2]=fp(x29), r[3]=lr(x30)
 */
typedef struct fh_context {
    uint64_t r[5];
} fh_context;

/* Caller-allocated, opaque unwind cursor. Treat as a 64-byte blob. */
typedef struct fh_cursor {
    uint64_t _opaque[8];
} fh_cursor;

/* ABI lock: these sizes are hard-coded on both sides of the boundary (the Rust library
 * carries matching const assertions), because callers stack-allocate both types. */
#define FH_CONTEXT_SIZE 40
#define FH_CURSOR_SIZE 64
#if defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(fh_context) == FH_CONTEXT_SIZE, "fh_context ABI size drift");
static_assert(sizeof(fh_cursor) == FH_CURSOR_SIZE, "fh_cursor ABI size drift");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(fh_context) == FH_CONTEXT_SIZE, "fh_context ABI size drift");
_Static_assert(sizeof(fh_cursor) == FH_CURSOR_SIZE, "fh_cursor ABI size drift");
#endif

/* 1 if this build can unwind natively on the current (os, arch); 0 otherwise.
 * When 0 on a non-x86_64/non-aarch64 build, all other functions are no-op stubs
 * returning failure. When 0 on a supported arch but unhandled OS, the lifecycle calls
 * (fh_init, fh_register_jit, ...) still succeed against an empty module set and only the
 * cursor path fails (fh_cursor_init < 0). Either way the caller should gate here and
 * keep using the existing unwinder (libunwind / dbghelp). */
int fh_supported(void);

/* ---- lifecycle (NOT async-signal-safe) ---- */

/* Allocate the shared slot pool and enumerate the currently-loaded modules. The pool
 * gets num_slots slots (0 => 16), rounded up to a multiple of 8, at most 1024. Returns 0.
 * Call once at startup. A later call can add slots to the pool, never remove them. */
int fh_init(size_t num_slots);

/* Record the calling thread's stack bounds, for the walks this thread starts with an
 * empty first stack range. Call once on each such thread, outside a signal handler. */
void fh_thread_register(void);

/* Re-scan loaded modules. A walk uses the set of loaded objects as of the last call. Call
 * after every dlopen and dlclose (obligation 6), where the mutating path is permitted
 * (obligations 3 and 4). JIT modules are unaffected. If a scan fails, the set stays as it
 * was. On macOS this call has no effect after fh_init. On Windows it rescans only until a
 * scan succeeds while DLL notifications are active. */
void fh_modules_refresh(void);

/* Unregisters the loader callbacks of this library. Must be called before this library is
 * unloaded, after profiling stops (obligation 5). On platforms other than Windows this call
 * has no effect. */
void fh_fini(void);

/* Diagnostics: number of JIT modules currently registered, and the cumulative count of
 * failed JIT registrations (bad arguments or unparsable .eh_frame — such code falls back
 * to frame-pointer stepping — or a text_lo that is already registered, which keeps the
 * earlier module). Useful for asserting in embedder tests that registration
 * is actually happening. Not async-signal-safe (takes the registry lock). */
size_t fh_jit_module_count(void);
size_t fh_jit_register_failures(void);

/* ---- context capture (async-signal-safe) ---- */

/* Capture the CURRENT thread's context into *ctx (replaces unw_getcontext). */
void fh_capture_context(fh_context *ctx);

/* Fill *ctx from an OS context: a ucontext_t* (Unix signal handler 3rd arg) or a
 * CONTEXT* (Windows). Replaces the jl_to_bt_context / signal-frame init path.
 * Precondition: os_ctx must be NULL (yields a zeroed context) or a valid pointer to the
 * platform context type; any other non-NULL value is undefined behavior. */
void fh_context_from_ucontext(fh_context *ctx, const void *os_ctx);

/* Fill *ctx from a Darwin mach thread state (__darwin_x86_thread_state64 /
 * __darwin_arm_thread_state64) — what Julia's bt_context_t holds on macOS. */
void fh_context_from_thread_state(fh_context *ctx, const void *thread_state);

/* ---- cursor ---- */

/* Initialize *cur to unwind from *ctx. Returns 0 on success, and on failure -1 if there
 * is no slot, -2 if no module set is published yet, or -100 if cur or ctx is NULL.
 *
 * The walk takes a slot of the shared pool, and adds slots when all are busy. While
 * another walk is adding slots it does not block: it retries for up to 100 ms, then
 * fails. It fails at once when the pool is full at 1024 slots. NOT async-signal-safe: in
 * a signal handler, or while another thread is suspended, use fh_cursor_init_no_alloc.
 *
 * The walk reads the stack only in [stack_lo, stack_hi) and [stack_lo2, stack_hi2). A
 * range with lo >= hi is empty. Pass the exact range of the stack *ctx is on, which makes
 * the reads fault-free; it is not checked against the context's sp. An empty first range
 * falls back to the calling thread's fh_thread_register bounds if they contain the sp,
 * else to the 16 MiB from its page up. The second range is for a context on a signal handler's
 * alternate stack: pass that stack first and the stack the signal interrupted second, so
 * the walk continues past the signal frame. An empty second range is ignored. */
int fh_cursor_init(fh_cursor *cur, const fh_context *ctx,
                   uint64_t stack_lo, uint64_t stack_hi,
                   uint64_t stack_lo2, uint64_t stack_hi2);

/* Make a pool of num_slots slots (1 to 1024) for fh_cursor_init_no_alloc. Returns the
 * pool, a number >= 0, or <0 on failure. A pool is never freed, and at most 64 can be
 * made. NOT async-signal-safe. */
int fh_slot_pool_create(size_t num_slots);

/* Like fh_cursor_init, but the walk takes a slot of `pool` and returns -1 if they are
 * all busy, or if `pool` is not a pool fh_slot_pool_create returned. Async-signal-safe,
 * given the fh_thread_register rule above for an empty first range. Size a pool for the
 * cursors that can be open on it at once: one slot serves walks that a lock serializes. */
int fh_cursor_init_no_alloc(fh_cursor *cur, const fh_context *ctx,
                            uint64_t stack_lo, uint64_t stack_hi,
                            uint64_t stack_lo2, uint64_t stack_hi2, int pool);

/* Let the walk of *cur also read outside its stack ranges, in memory that the OS says is
 * readable. Call it after the init call, for a stack whose range is not known for
 * certain. An empty first range then stays empty: pass only ranges known to be readable.
 * The walk asks the OS once for each 4 KiB block that it reads outside the ranges, which
 * costs a system call, and remembers 16 of them. A read can still fault if another
 * thread unmaps a block after the OS was asked.
 * Returns 0, -1 if *cur is not live, -100 if cur is NULL, or -2 if the OS cannot be asked
 * on this system; the walk is then as the init call left it. */
int fh_cursor_check_reads(fh_cursor *cur);

/* Output the CURRENT frame's ip/sp into *ip and *sp, then advance one frame.
 * Returns:  >0  a frame was produced and more may follow;
 *            0  reached the end of the stack (clean);
 *           <0  error. Mirrors Julia's jl_unw_step contract exactly. */
int fh_step(fh_cursor *cur, uint64_t *ip, uint64_t *sp);

/* Read the current ip/sp without advancing (mirrors jl_unw_get on a live cursor). */
void fh_get_reg(const fh_cursor *cur, uint64_t *ip, uint64_t *sp);

/* Release the cursor's pooled slot. Idempotent. MUST be called when stepping stops
 * (the cursor holds a pooled cache+slot until then). */
void fh_cursor_fini(fh_cursor *cur);

/* ---- JIT registration (NOT async-signal-safe) ---- */

/* Register a JIT module from a live .eh_frame buffer (DWARF platforms: Linux/FreeBSD/
 * macOS) covering code in [text_lo, text_hi). The buffer must stay readable and
 * unchanged until the module is deregistered and no walk is unwinding that code
 * (obligation 6). Returns 0 on success, <0 on bad arguments or if a module is already
 * registered at text_lo. */
int fh_register_jit(const uint8_t *eh_frame, size_t eh_frame_len,
                    uint64_t text_lo, uint64_t text_hi);

/* Like fh_register_jit, but derive [text_lo, text_hi) from the .eh_frame's FDEs.
 * Convenient for register_eh_frames(Addr, Size), which has only the eh_frame buffer. */
int fh_register_jit_auto(const uint8_t *eh_frame, size_t eh_frame_len);

/* Deregister a JIT module previously registered with the same text_lo. */
void fh_deregister_jit(uint64_t text_lo);

/* Deregister a JIT module by the .eh_frame pointer used at registration. Convenient for
 * deregister_eh_frames(Addr, Size), which only retains Addr. */
void fh_deregister_jit_eh_frame(const uint8_t *eh_frame);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FRAMEHOPUNWIND_H */
