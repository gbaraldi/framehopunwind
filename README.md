# framehopunwind

A small **C API for stack unwinding backed by [`framehop`](https://github.com/mstange/framehop)**, with **JIT unwind-info registration**, intended to replace the backtrace path of libunwind (and eventually dbghelp) inside [Julia](https://github.com/JuliaLang/julia).

The system libunwind's *local* unwinding is **not async-signal-safe** — `unw_step` goes through `dl_iterate_phdr` (loader lock) and can `malloc`, so a profiler signal that lands while the interrupted thread holds the loader/malloc lock can **deadlock**. This crate sidesteps that: it keeps an eagerly-enumerated, immutable module snapshot and unwinds with framehop's allocation-free engine, so the unwind path takes **no locks, does no allocation, and frees nothing**.

## What it provides

A cursor-based unwinding API mirroring the subset of libunwind Julia uses, plus JIT registration:

| libunwind / dbghelp | framehopunwind |
| --- | --- |
| `unw_getcontext` / `RtlCaptureContext` | `fh_capture_context` |
| signal `ucontext_t` / `CONTEXT` | `fh_context_from_ucontext` |
| `unw_init_local` / `unw_init_local2` | `fh_cursor_init`, or `fh_cursor_init_no_alloc` in a signal handler |
| *(no equivalent; sampler / task-stack path)* | `fh_cursor_init_no_alloc` (`fh_cursor_init_bounds` where the walk may allocate) |
| `unw_get_reg(IP/SP)` + `unw_step` | `fh_step` (output-then-advance) |
| `_U_dyn_register` / `RtlAddFunctionTable` | `fh_register_jit` / `fh_register_jit_auto` |
| `_U_dyn_cancel` / `RtlDeleteFunctionTable` | `fh_deregister_jit` / `fh_deregister_jit_eh_frame` |

See [`include/framehopunwind.h`](include/framehopunwind.h) for the full, documented surface.

## Async-signal-safety

The split is deliberate:

* **Read path — async-signal-safe** (`fh_capture_context`, `fh_context_from_ucontext`, `fh_cursor_init_no_alloc`, `fh_step`, `fh_get_reg`, `fh_cursor_fini`): no heap allocation (framehop `MustNotAllocateDuringUnwind` + a preallocated per-cursor `Cache`), no locks (module set read via a hand-rolled hazard-pointer snapshot, never the writer mutex), no `free` (retired snapshots are reclaimed only on the writer thread). `panic = "abort"` in release prevents unwinding across the FFI boundary.
* **Mutating path — NOT signal-safe** (`fh_init`, `fh_fini`, `fh_thread_register`, `fh_modules_refresh`, `fh_register_jit*`, `fh_deregister_jit*`, `fh_slot_pool_create`, and `fh_cursor_init`, `fh_cursor_init_bounds`, `fh_cursor_init_bounds2`, which may add slots): runs off the signal path (startup, dlopen, dlclose, JIT compile, a walk outside a signal handler). It needs no exclusion from concurrent walks, which read an immutable snapshot.

A walk holds a cursor **slot** while it runs. `fh_cursor_init`, `fh_cursor_init_bounds` and `fh_cursor_init_bounds2` take it from a shared pool, which starts at `fh_init(num_slots)` slots (default 16, rounded up to a multiple of 8) and grows by 8 slots when all are busy, up to 1024. A walk that cannot allocate, such as one in a signal handler or of a suspended thread, uses `fh_cursor_init_no_alloc` with a pool the embedder made with `fh_slot_pool_create`; the embedder chooses how many such pools it needs and their sizes. Each slot holds preallocated caches of about 410 KiB on x86-64 and 540 KiB on aarch64 (framehop's rule cache has 16381 entries). A walk that finds no free slot returns an error and that sample is skipped. Only a walk on the shared pool allocates or waits: while another walk is growing the pool it waits for a slot for up to 100 ms.

**Fault / slot-lifetime contract.** `fh_step`'s stack reads are bounds-checked but only *fault-bounded*: with the sp-derived fallback window a bad address can still `SIGSEGV`. The crate intentionally installs **no** `SIGSEGV` handler (it would clash with the embedder's). So:

1. give walks exact bounds — `fh_thread_register` covers same-thread walks on that thread's own pthread stack; for **cross-thread** walks (a sampler unwinding a suspended target) or walks over embedder-managed stacks (e.g. Julia task stacks) the registered bounds *cannot* apply, so pass the target's stack range to `fh_cursor_init_bounds`, or to `fh_cursor_init_no_alloc` while the target is suspended. With exact bounds, out-of-stack reads become a clean end-of-stack instead of a fault;
2. call `fh_thread_register` once on every thread that will **run** the unwinder (including sampler/listener threads), off the signal/suspend path — it also pre-faults this library's thread-local storage, whose first access can otherwise allocate (dyld lazy TLV on macOS, `__tls_get_addr` on ELF) at exactly the wrong moment;
3. always run `fh_cursor_fini` for each successful `fh_cursor_init*`, **including on fault recovery** — if a SIGSEGV-recovery `longjmp` skips `fh_cursor_fini`, that slot leaks and a fixed pool eventually drains. Julia is safe here because `jl_set_safe_restore`'s `setjmp` is local to `jl_unw_stepn`, so a caught fault still returns to the caller that runs `fh_cursor_fini`. Note also that such a `longjmp` crosses this library's Rust frames, which Rust defines only for frames without destructors. The read path holds no allocations or locks, but some of framehop's frames hold values with trivial destructors, so the `longjmp` path is best-effort. Exact stack bounds keep stack reads from faulting.

## Concurrency contract

### Definitions

The *read path* is `fh_capture_context`, `fh_context_from_ucontext`, `fh_context_from_thread_state`, `fh_cursor_init_no_alloc`, `fh_step`, `fh_get_reg` and `fh_cursor_fini`. The *mutating path* is every other entry point, plus the loader callbacks that this library installs on macOS and Windows. A *suspending thread* has suspended another thread and has not yet resumed it.

### Guarantees

1. The read path acquires nothing: no lock, heap allocation, loader call, thread creation, or first touch of thread-local storage. It never waits for another thread and is async-signal-safe. Starting a cursor retries only if a writer publishes at the same moment.
2. Readers and writers never wait for each other.

### Obligations on the embedder

3. A suspending thread must call only the read path until it resumes its target. The target can hold any lock in the process, including the heap lock, the loader lock, and this library's locks. The read path waits on none of them (guarantee 1). But `fh_modules_refresh`, JIT registration, and any call that allocates or loads a library can wait on the target forever. This applies to every path that suspends a thread to walk it, not only the profiler.
4. The embedder must not call the mutating path from a signal handler. It can call that path while the loader lock is held, for example from a library constructor.
5. On Windows, the embedder must call `fh_fini` before it unloads this library, after profiling stops. Otherwise, a loader notification after the unload calls into unmapped code. Process exit needs no call.
6. The embedder must not unload an object, or free the buffer of a JIT module, while a walk is unwinding that code. It must call `fh_modules_refresh` after every `dlopen` and `dlclose`, and deregister a JIT module before it frees the buffer.

### Module lifetime

The unwind tables and code of loaded objects, and the `.eh_frame` buffers of JIT modules, are read in place, never copied. `fh_modules_refresh` updates the set after a `dlopen` or `dlclose` (obligations 3, 4 and 6). Until then, walks use the old set, and frames in newly loaded objects are unwound by frame pointer. On macOS, and on Windows when it accepts this library's DLL notifications, the loader also notifies this library of every load and unload: an object's module is removed before the object is unmapped, and `fh_modules_refresh` only repeats an initial scan that failed. Once process shutdown has begun (`ExitProcess`), Windows no longer updates the set.

Unloading can make a walk fault. Removing a module does not wait for walks in progress, so a walk that reaches a wrong frame can read an unloaded object or a freed JIT buffer. Without loader notifications, an unloaded object also stays in the set until the next `fh_modules_refresh`, so even a correct walk through code loaded into its range reads its tables. Julia recovers from such faults with `jl_set_safe_restore`.

See the header for the full contract.

**`fork()`.** The read path is fork-safe (atomics over an immutable snapshot). The mutating path is not: the child inherits the registry/writer mutexes in whatever state they were in, so if another thread held one at `fork` time, the child's next registration/refresh deadlocks; slots claimed by other threads at fork stay `in_use` in the child. This matches the embedder posture (Julia does not support forking a threaded process); a `pthread_atfork` reset could be added if an embedder needs it.

## Platform / architecture support

framehop is x86_64 + aarch64 only, and its PE backend is x86_64-only.

| OS | x86_64 | aarch64 | 32-bit |
| --- | --- | --- | --- |
| Linux / FreeBSD (ELF `.eh_frame`) | ✅ | ✅ | ❌ keep libunwind |
| macOS (Mach-O compact + `__eh_frame`) | ✅ | ✅ | n/a |
| Windows (PE `.pdata`/`.xdata`) | ✅ | ❌ keep dbghelp | ❌ |

`fh_supported()` / `FRAMEHOP_SUPPORTED` reports whether the current build can unwind natively; on unsupported targets every entry point is a no-op stub returning failure, so a caller can always link the library and gate at the call site.

**Verified in CI** (`.github/workflows/ci.yml`): Linux x86_64 + aarch64 and macOS are built and unit-tested (eager self-backtrace cross-checked against a frame-pointer walk; JIT `.eh_frame` unwinding of real code; a concurrent register/unwind stress test, also run under ThreadSanitizer) plus a C smoke test through the public header and cdylib (`tests/run_c_smoke.sh`). FreeBSD and Windows (gnu + msvc) are cross-compile-checked, and the declared MSRV (1.88) is build-checked.

## Design notes

* **Hazard-pointer snapshot** (`src/state.rs`): writers publish a fresh immutable `Snapshot` (a clone of the module list in `src/modlist.rs` + the mutation) via an atomic pointer; a reader publishes the pointer it is about to use into a global hazard slot and re-checks it is still current, guaranteeing the writer won't free a snapshot under a live reader. Reclamation happens on the writer thread.
* **Module list** (`src/modlist.rs`): modules are kept in reference-counted chunks, so the clone for each change copies chunk pointers and the modules of one chunk, or of two when a removal joins them. A walk finds the module of each frame there and unwinds it with framehop's `Unwinder::unwind_frame_with_module`.
* **Cache lifetime**: framehop keys cached rules by module, with keys that are never reused. Cursors may retain their caches across arbitrarily many snapshots without periodic sweeps or reader-side resets.
* **In-place bytes**: the unwind sections and code of loaded objects (`.eh_frame`, `__unwind_info`, `__TEXT`, `.pdata`, …) are read where the loader mapped them, and a JIT module's `.eh_frame` where the embedder registered it. Nothing is copied (see Module lifetime).
* **JIT `.eh_frame` mapping** (the correctness crux, verified against framehop 0.17 + gimli 0.33): `base_svma == base_avma == text_lo`, and `eh_frame_svma.start` is set to the **runtime** address of the eh_frame buffer so gimli resolves `DW_EH_PE_pcrel` `pc_begin` correctly.

## Build

```sh
cargo build --release      # produces target/release/libframehopunwind.{a,so}
cargo test                 # host unit/integration tests (Linux x86_64)
```

## Julia integration

The integration lives on the JuliaLang julia branch [`gb/framehop-unwinder`](https://github.com/JuliaLang/julia/tree/gb/framehop-unwinder) (wired up via `deps/framehopunwind.mk`; an earlier snapshot existed here as `julia-framehop-integration.patch`, dropped in `2dacae3`). It is **additive and gated**: with `JL_USE_FRAMEHOP` undefined the Julia build is byte-for-byte unchanged. It is enabled by defining `JL_ENABLE_FRAMEHOP` at build time; `JL_USE_FRAMEHOP` is then derived only for Linux, FreeBSD and macOS on x86_64/aarch64 (extend the predicate in `julia_internal.h` as more platforms are validated).

What it changes:

* `julia_internal.h` — under `JL_USE_FRAMEHOP`, `bt_cursor_t` becomes `fh_cursor`; `bt_context_t` stays `unw_context_t` (== `ucontext_t`), so `jl_to_bt_context`, longjmp simulation, and thread-suspend all keep working, and **libunwind stays linked** for `task.c` context switching and proc-info lookup.
* `stackwalk.c` — `jl_unw_init` converts the `ucontext_t` to framehop registers; `jl_unw_step` calls `fh_step`; a `jl_unw_fini` macro releases the cursor slot at each call site.
* `debuginfo.cpp` — `register_eh_frames` additionally calls `fh_register_jit` (alongside the existing `__register_frame` + `_U_dyn_register`); `deregister_eh_frames` calls `fh_deregister_jit_eh_frame`.
* `init.c` / `threading.c` — `fh_init` and the fixed slot pools at startup, and `fh_thread_register()` per thread.
* `dlload.c` — `fh_modules_refresh()` after a successful `dlopen` and after `dlclose`.

Build glue (implemented on the branch via a `src/Makefile` block): build Julia with

```sh
make -j JULIA_FRAMEHOP=/abs/path/to/framehopunwind
```

which adds `-DJL_ENABLE_FRAMEHOP` + the crate `include/` to `JCPPFLAGS` and links the
crate's `libframehopunwind.so` (with rpath) into `libjulia-internal`. The crate header is
included under `#pragma GCC visibility push(default)` (like `libunwind.h`) so the `fh_*`
references bind to the shared library under Julia's `-fvisibility=hidden`. For a real
release this would become a `LibFramehopUnwind_jll` linked **alongside** `LibUnwind_jll`.

> Note: on x86_64/aarch64 Linux/FreeBSD, libunwind is *not* strictly required once
> backtraces use framehop — `task.c` context-switching uses hand-written asm
> (`JL_TASK_SWITCH_ASM`), and `debuginfo.cpp`'s `unw_get_proc_info_by_ip` is only a
> symbol-lookup fast path with dladdr/LLVM fallbacks. The branch keeps libunwind linked as
> the conservative first step; it could be dropped on these targets in a follow-up.

## License

MIT OR Apache-2.0, matching framehop.
