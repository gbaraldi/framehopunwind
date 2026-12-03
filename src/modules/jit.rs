//! JIT unwind-info registration.
//!
//! Replaces Julia's `register_eh_frames` / `_U_dyn_register` (DWARF platforms) and the
//! `RtlAddFunctionTable` path (Windows) for runtime-emitted code.
//!
//! ## The DWARF (`.eh_frame`) mapping — verified against framehop 0.17 + gimli 0.33
//!
//! A JIT object emits a `.eh_frame` (no `.eh_frame_hdr`) into memory at runtime address
//! `eh_frame_ptr`, describing the object's code. framehop lands this in its
//! `DwarfCfiIndexAndEhFrame` variant (builds an FDE index in `Module::new`). For lookups
//! to line up:
//!
//!   * `base_svma == base_avma ==` the object's lowest code address — the index stores
//!     `fde.initial_address() - base_svma`, and lookups use `avma - base_avma`; equal bases
//!     make these consistent.
//!   * `eh_frame_svma.start == eh_frame_ptr` (the **runtime** address of the buffer) —
//!     gimli resolves `DW_EH_PE_pcrel` pc_begin as `eh_frame.section + offset + disp`,
//!     so the section base must be where the bytes actually live at runtime.
//!
//! The `.eh_frame` is read in place. The embedder deregisters the module before it frees
//! the buffer. A walk that began before that still has the module, so it can read a freed
//! buffer if it reaches that code, through a wrong frame or because the code is still
//! running.
//!
//! ## Code ranges
//!
//! An object's code need not be contiguous: an allocator may place its sections anywhere.
//! A framehop module covers one address range, and a lookup picks the module with the
//! highest start at or below the address, so modules must not overlap. An object becomes
//! one module per code range, and a range must hold only this object's code; a range that
//! also covered another object's code would hide that object's unwind info. Without ranges
//! from the caller, the ranges are those that the FDEs cover, split at every gap, because a
//! gap can hold another object's code.
//!
//! The modules read the same `.eh_frame` and share one base: the object's lowest address.
//! framehop indexes every FDE of the section relative to the base in each module, and fails
//! the whole index if an FDE lies below it, so every FDE must lie in a range. Addresses
//! relative to the base are 32-bit, so the object must span less than 4 GiB, which the small
//! code model already requires (its references between sections are 32-bit and
//! pc-relative).

use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};

use framehop::{ExplicitModuleSectionInfo, Module};

use crate::state::Bytes;

/// Cumulative count of JIT registrations that failed (see `register_jit`). Diagnostic only.
pub(crate) static JIT_REGISTER_FAILURES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn note_fail(rc: i32) -> i32 {
    if rc < 0 {
        JIT_REGISTER_FAILURES.fetch_add(1, Ordering::Relaxed);
    }
    rc
}

/// Register a JIT object from a live `.eh_frame` buffer and the single code range
/// `[text_lo, text_hi)`.
#[cfg(test)]
pub fn register_jit_eh_frame(
    eh_frame_ptr: *const u8,
    eh_frame_len: usize,
    text_lo: u64,
    text_hi: u64,
) -> i32 {
    register_jit(eh_frame_ptr, eh_frame_len, Some(&[(text_lo, text_hi)]))
}

/// A code range `[lo, hi)`, as `fh_code_range` in the C header.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FhCodeRange {
    pub lo: u64,
    pub hi: u64,
}

/// Register a JIT object from a live `.eh_frame` buffer and the address ranges of its code.
///
/// # Safety
/// `ranges` must point to `num_ranges` readable ranges, or be null.
pub unsafe fn register_jit_eh_frame_ranges(
    eh_frame_ptr: *const u8,
    eh_frame_len: usize,
    ranges: *const FhCodeRange,
    num_ranges: usize,
) -> i32 {
    if ranges.is_null() || num_ranges == 0 {
        return note_fail(-1);
    }
    let ranges: Vec<(u64, u64)> = core::slice::from_raw_parts(ranges, num_ranges)
        .iter()
        .map(|r| (r.lo, r.hi))
        .collect();
    register_jit(eh_frame_ptr, eh_frame_len, Some(&ranges))
}

/// Register a JIT object from a live `.eh_frame` buffer, with the code ranges that its FDEs
/// cover.
pub fn register_jit_eh_frame_auto(eh_frame_ptr: *const u8, eh_frame_len: usize) -> i32 {
    register_jit(eh_frame_ptr, eh_frame_len, None)
}

/// Register a JIT object. `ranges` are its code ranges, or `None` to use the ranges that the
/// FDEs cover. Returns 0 on success, `<0` on bad arguments (-1), an object spanning 4 GiB or
/// more (-2), an `.eh_frame` without usable FDEs (-3), a range that starts where a
/// registered one does (-4), or an FDE outside every range (-5). Failures are counted in
/// [`JIT_REGISTER_FAILURES`].
fn register_jit(
    eh_frame_ptr: *const u8,
    eh_frame_len: usize,
    ranges: Option<&[(u64, u64)]>,
) -> i32 {
    if eh_frame_ptr.is_null() || eh_frame_len == 0 {
        return note_fail(-1);
    }
    if ranges.is_some_and(|r| r.iter().any(|&(lo, hi)| hi <= lo)) {
        return note_fail(-1);
    }
    let eh_frame_runtime = eh_frame_ptr as u64;
    // SAFETY: the caller keeps the buffer readable until the object is deregistered.
    let eh_frame: Bytes = unsafe { core::slice::from_raw_parts(eh_frame_ptr, eh_frame_len) };

    // Validate that the section parses end-to-end before handing it to framehop:
    // framehop's internal FDE-index build has no error channel back to us, and an
    // unparsable .eh_frame would otherwise register modules that *claim* code while
    // providing no unwind data — shadowing the frame-pointer fallback.
    let fdes = match fde_pc_ranges(eh_frame, eh_frame_runtime) {
        Some(f) if !f.is_empty() => f,
        _ => return note_fail(-3),
    };
    let ranges = merge(match ranges {
        Some(r) => r.to_vec(),
        None => fdes.clone(),
    });
    // Every FDE must lie in a range (see the module docs).
    if !fdes.iter().all(|fde| covered(&ranges, fde)) {
        return note_fail(-5);
    }
    let base = ranges[0].0;
    if ranges[ranges.len() - 1].1 - base > u32::MAX as u64 {
        return note_fail(-2);
    }

    let modules = ranges
        .iter()
        .map(|&(lo, hi)| {
            let info: ExplicitModuleSectionInfo<Bytes> = ExplicitModuleSectionInfo {
                // base_svma == base_avma (see module docs).
                base_svma: base,
                eh_frame: Some(eh_frame),
                // The *runtime* address range of the original buffer drives pcrel resolution.
                eh_frame_svma: Some(Range {
                    start: eh_frame_runtime,
                    end: eh_frame_runtime + eh_frame_len as u64,
                }),
                ..Default::default()
            };
            // framehop keeps the name only for debugging, and a module-list update clones the
            // names of the modules in the chunk it changes; an empty one costs no allocation.
            Module::new(String::new(), Range { start: lo, end: hi }, base, info)
        })
        .collect();

    if !super::add_jit_object(base, eh_frame_runtime, modules) {
        return note_fail(-4);
    }
    0
}

/// Sort `ranges` and merge those that overlap or touch.
fn merge(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    merged
}

/// Whether `[lo, hi)` lies within one of the sorted, disjoint `ranges`.
fn covered(ranges: &[(u64, u64)], &(lo, hi): &(u64, u64)) -> bool {
    // The last range starting at or below `lo`.
    let i = ranges.partition_point(|&(start, _)| start <= lo);
    i > 0 && hi <= ranges[i - 1].1
}

/// The `[initial_address, initial_address + address_range)` of every non-empty FDE in an
/// `.eh_frame`, resolving pcrel pc_begin against the section's runtime address. Returns
/// `None` if the section does not parse.
fn fde_pc_ranges(eh_frame_bytes: &[u8], eh_frame_runtime: u64) -> Option<Vec<(u64, u64)>> {
    use gimli::{BaseAddresses, CieOrFde, EhFrame, LittleEndian, UnwindSection};

    let mut eh_frame = EhFrame::new(eh_frame_bytes, LittleEndian);
    // Pin the address size to 8 like framehop does (gimli otherwise defaults to the native
    // word size); this governs DW_EH_PE_absptr widths and the pcrel base mask.
    eh_frame.set_address_size(8);
    // pcrel pc_begin is resolved relative to the section's runtime address.
    let bases = BaseAddresses::default().set_eh_frame(eh_frame_runtime);

    let mut entries = eh_frame.entries(&bases);
    let mut fdes = Vec::new();
    loop {
        match entries.next() {
            Ok(Some(CieOrFde::Fde(partial))) => {
                // A failing FDE (or CIE resolution) means the section is malformed: refuse
                // it rather than register a silently partial object.
                let fde = partial
                    .parse(|_, bases, o| eh_frame.cie_from_offset(bases, o))
                    .ok()?;
                let start = fde.initial_address();
                let end = start.checked_add(fde.len())?;
                if end > start {
                    fdes.push((start, end));
                }
            }
            Ok(Some(CieOrFde::Cie(_))) => {}
            Ok(None) => break,
            // Malformed section header/terminator mid-scan: same reasoning as above.
            Err(_) => return None,
        }
    }
    Some(fdes)
}

/// Deregister the JIT object whose lowest code address is `text_lo`.
pub fn deregister_jit(text_lo: u64) {
    super::remove_jit_module(text_lo);
}

/// Deregister a JIT object by the `.eh_frame` runtime address used at registration. This
/// is what Julia's `deregister_eh_frames(Addr, Size)` can call, since it retains `Addr`.
pub fn deregister_jit_eh_frame(eh_frame_ptr: *const u8) {
    super::remove_jit_module_by_eh_frame(eh_frame_ptr as u64);
}
