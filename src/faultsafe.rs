//! Reads that report a fault instead of taking it.
//!
//! Each checked load is a single instruction inlined at its call site. Next to it, the
//! `asm!` block emits an entry into the `fh_extable` section: the address of the load and of
//! a landing pad. The compiler may duplicate an `asm!` block, for example when it inlines or
//! unrolls, and every copy assembles its own entry, because the template uses only local
//! numeric labels. The linker concatenates the entries of all object files into one table
//! and defines symbols at its bounds.
//!
//! If a checked load faults, the embedder's SIGSEGV or SIGBUS handler calls `fh_fault_fixup`
//! ([`fixup`]). It finds the faulting pc in the table and moves it to the entry's landing
//! pad, which sets an error flag and jumps back behind the load, so the load returns `None`.
//! Nothing unwinds or longjmps, so no Rust frame is skipped. A fault anywhere else is left to
//! the embedder.
//!
//! On the hot path, a load costs the instruction itself plus clearing and testing the error
//! flag. `asm goto` with outputs (unstable, rust-lang/rust#119364) would remove the flag.
//!
//! An entry is two 32-bit offsets, each relative to its own address, so the table needs no
//! dynamic relocations. No code refers to the entries, so the section is marked as retained,
//! or the linker would discard it when it removes unused sections. GNU ld for Windows cannot
//! retain a section, so there each load refers to its entry instead (see `keep_entry`).

// `load_u8` to `load_u32` and `copy` are for reading unwind tables, which needs framehop to
// read section data through checked loads.
#![allow(dead_code)]

use core::ffi::c_void;

/// One table entry, as the `asm!` templates emit it.
#[repr(C)]
struct Entry {
    /// The load instruction, relative to `&self.load`.
    load: i32,
    /// The landing pad, relative to `&self.landing`.
    landing: i32,
}

impl Entry {
    fn load_pc(&self) -> u64 {
        (&self.load as *const i32 as i64 + self.load as i64) as u64
    }
    fn landing_pc(&self) -> u64 {
        (&self.landing as *const i32 as i64 + self.landing as i64) as u64
    }
}

// The object format's section directives for the table and the landing pads, and the
// symbols at the bounds of the table.
//
// On Windows, the linker sorts sections named `<name>$<suffix>` by suffix and merges them
// into one section `<name>`, so the entries in `$m` lie between the markers that
// `global_asm!` puts in `$a` and `$z`.
#[cfg(not(any(target_os = "macos", windows)))]
macro_rules! object_format {
    (table) => {
        ".pushsection fh_extable,\"aR\",%progbits"
    };
    (landing) => {
        ".pushsection .text.fh_extable_landing,\"ax\",%progbits"
    };
    (start) => {
        "__start_fh_extable"
    };
    (stop) => {
        "__stop_fh_extable"
    };
}
#[cfg(target_os = "macos")]
macro_rules! object_format {
    (table) => {
        ".pushsection __DATA,__fh_extable,regular,no_dead_strip"
    };
    (landing) => {
        ".pushsection __TEXT,__fh_landing,regular,pure_instructions"
    };
    (start) => {
        "\u{1}section$start$__DATA$__fh_extable"
    };
    (stop) => {
        "\u{1}section$end$__DATA$__fh_extable"
    };
}
#[cfg(windows)]
macro_rules! object_format {
    (table) => {
        ".pushsection .fhext$m,\"dr\""
    };
    (landing) => {
        ".pushsection .fhland,\"xr\""
    };
    (start) => {
        "fh_extable_start"
    };
    (stop) => {
        "fh_extable_stop"
    };
}
#[cfg(windows)]
core::arch::global_asm!(
    ".pushsection .fhext$a,\"dr\"",
    ".p2align 2",
    ".globl fh_extable_start",
    "fh_extable_start:",
    ".popsection",
    ".pushsection .fhext$z,\"dr\"",
    ".p2align 2",
    ".globl fh_extable_stop",
    "fh_extable_stop:",
    ".popsection",
);

// GNU ld for Windows removes unused sections that its script does not keep, and a section
// is used only if a kept section refers to it. So with GNU ld, a NOP with a memory operand
// refers to the load's entry, and the entry in turn keeps its landing pad. ELF and Mach-O
// mark the section as retained instead, and MSVC's linker and LLD keep sections that are not
// in a COMDAT group.
#[cfg(all(windows, target_env = "gnu", target_arch = "x86_64"))]
macro_rules! keep_entry {
    () => {
        "nopl 6f(%rip)"
    };
}
#[cfg(all(target_arch = "x86_64", not(all(windows, target_env = "gnu"))))]
macro_rules! keep_entry {
    () => {
        ""
    };
}

/// `val`, unless the load's landing pad set `err`.
#[inline(always)]
fn checked<T>(val: T, err: u32) -> Option<T> {
    if err != 0 {
        // Marks the path as unlikely, like `core::hint::cold_path` (Rust 1.95). Without it,
        // LLVM builds the `Option` with a select instead of a branch, which costs about eight
        // more instructions per load.
        #[cold]
        fn cold() {}
        cold();
        return None;
    }
    Some(val)
}

/// Defines each `$name(addr) -> Option<$ty>`, a checked load with the instruction `$insn`,
/// which loads `{v}` from `{a}`. The load is at label 7 and resumes at label 8; its landing
/// pad, at label 9, sets `err`. AT&T syntax, because LLVM removes the `$` from section names
/// in Intel syntax.
#[cfg(target_arch = "x86_64")]
macro_rules! checked_load {
    ($($name:ident: $ty:ty = $insn:literal;)*) => {$(
        /// Load from `addr`. Returns `None` if the load faulted and the embedder's handler
        /// called `fh_fault_fixup`. Async-signal-safe.
        #[inline(always)]
        pub fn $name(addr: u64) -> Option<$ty> {
            let (val, err): (u64, u32);
            // SAFETY: the load either succeeds or, through the fixup, resumes at the landing
            // pad. Without the fixup, a fault reaches the embedder as any other fault.
            unsafe {
                core::arch::asm!(
                    "xorl {err:e}, {err:e}",
                    keep_entry!(),
                    concat!("7: ", $insn),
                    "8:",
                    object_format!(table),
                    ".p2align 2",
                    "6:",
                    ".long 7b - .",
                    ".long 9f - .",
                    ".popsection",
                    object_format!(landing),
                    "9: movl $1, {err:e}",
                    "jmp 8b",
                    ".popsection",
                    a = in(reg) addr,
                    v = lateout(reg) val,
                    err = out(reg) err,
                    options(att_syntax, nostack, readonly),
                )
            };
            checked(val as $ty, err)
        }
    )*};
}
#[cfg(target_arch = "x86_64")]
checked_load! {
    load_u8: u8 = "movzbl ({a}), {v:e}";
    load_u16: u16 = "movzwl ({a}), {v:e}";
    load_u32: u32 = "movl ({a}), {v:e}";
    load_u64: u64 = "movq ({a}), {v}";
}

/// As on x86-64.
#[cfg(target_arch = "aarch64")]
macro_rules! checked_load {
    ($($name:ident: $ty:ty = $insn:literal;)*) => {$(
        /// Load from `addr`. Returns `None` if the load faulted and the embedder's handler
        /// called `fh_fault_fixup`. Async-signal-safe.
        #[inline(always)]
        pub fn $name(addr: u64) -> Option<$ty> {
            let (val, err): (u64, u32);
            // SAFETY: as on x86-64.
            unsafe {
                core::arch::asm!(
                    "mov {err:w}, #0",
                    concat!("7: ", $insn),
                    "8:",
                    object_format!(table),
                    ".p2align 2",
                    ".long 7b - .",
                    ".long 9f - .",
                    ".popsection",
                    object_format!(landing),
                    "9: mov {err:w}, #1",
                    "b 8b",
                    ".popsection",
                    a = in(reg) addr,
                    v = lateout(reg) val,
                    err = out(reg) err,
                    options(nostack, readonly, preserves_flags),
                )
            };
            checked(val as $ty, err)
        }
    )*};
}
#[cfg(target_arch = "aarch64")]
checked_load! {
    load_u8: u8 = "ldrb {v:w}, [{a}]";
    load_u16: u16 = "ldrh {v:w}, [{a}]";
    load_u32: u32 = "ldr {v:w}, [{a}]";
    load_u64: u64 = "ldr {v}, [{a}]";
}

/// Copy `dst.len()` bytes from address `src` into `dst`. Returns false if a load faulted, in
/// which case `dst` is partly written. Async-signal-safe.
#[inline]
pub fn copy(dst: &mut [u8], src: u64) -> bool {
    let (words, rest) = dst.as_chunks_mut::<8>();
    let mut at = src;
    for word in words {
        let Some(value) = load_u64(at) else {
            return false;
        };
        *word = value.to_ne_bytes();
        at += 8;
    }
    for byte in rest {
        let Some(b) = load_u8(at) else {
            return false;
        };
        *byte = b;
        at += 1;
    }
    true
}

/// The table, whose bounds the linker defines.
fn table() -> &'static [Entry] {
    extern "C" {
        #[link_name = object_format!(start)]
        static START: Entry;
        #[link_name = object_format!(stop)]
        static STOP: Entry;
    }
    // SAFETY: the linker places every entry between the two symbols.
    unsafe {
        let start = core::ptr::addr_of!(START);
        let stop = core::ptr::addr_of!(STOP);
        let len = (stop as usize - start as usize) / core::mem::size_of::<Entry>();
        core::slice::from_raw_parts(start, len)
    }
}

/// If the fault described by `ucontext` is a checked load, resume at its landing pad and
/// return true. Async-signal-safe.
///
/// # Safety
/// `ucontext` must be null, or the third argument of a SIGSEGV or SIGBUS handler, or on
/// Windows the `ContextRecord` of an exception.
pub unsafe fn fixup(ucontext: *mut c_void) -> bool {
    if ucontext.is_null() {
        return false;
    }
    let pc = pc_of(ucontext);
    match table().iter().find(|e| e.load_pc() == *pc) {
        Some(entry) => {
            *pc = entry.landing_pc();
            true
        }
        None => false,
    }
}

/// The pc in the context that `fixup` takes. Every platform stores it as a 64-bit register.
unsafe fn pc_of(context: *mut c_void) -> *mut u64 {
    #[cfg(unix)]
    let uc = context as *mut libc::ucontext_t;
    #[cfg(windows)]
    let ctx = context as *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let pc = core::ptr::addr_of_mut!((*uc).uc_mcontext.gregs[libc::REG_RIP as usize]);
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let pc = core::ptr::addr_of_mut!((*uc).uc_mcontext.pc);
    #[cfg(all(target_os = "freebsd", target_arch = "x86_64"))]
    let pc = core::ptr::addr_of_mut!((*uc).uc_mcontext.mc_rip);
    #[cfg(all(target_os = "freebsd", target_arch = "aarch64"))]
    let pc = core::ptr::addr_of_mut!((*uc).uc_mcontext.mc_gpregs.gp_elr);
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    let pc = core::ptr::addr_of_mut!((*(*uc).uc_mcontext).__ss.__rip);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let pc = core::ptr::addr_of_mut!((*(*uc).uc_mcontext).__ss.__pc);
    #[cfg(all(windows, target_arch = "x86_64"))]
    let pc = core::ptr::addr_of_mut!((*ctx).Rip);
    #[cfg(all(windows, target_arch = "aarch64"))]
    let pc = core::ptr::addr_of_mut!((*ctx).Pc);
    pc.cast()
}

#[cfg(test)]
mod tests;
