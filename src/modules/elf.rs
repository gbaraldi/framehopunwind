//! Linux / FreeBSD static-module enumeration via `dl_iterate_phdr`.
//!
//! For each loaded ELF object we locate the in-memory `.eh_frame_hdr`
//! (`PT_GNU_EH_FRAME`), decode it to find `.eh_frame`, and build a framehop
//! `EhFrameHdrAndEhFrame` module that reads both sections in place. ELF SVMA == AVMA - bias,
//! so `base_svma = 0` and `base_avma = dlpi_addr`.

use std::collections::HashMap;
use std::ffi::CStr;
use std::ops::Range;

use framehop::{ExplicitModuleSectionInfo, Module};

use super::EnumResult;
use crate::state::Bytes;

const PT_LOAD: u32 = 1;
const PT_GNU_EH_FRAME: u32 = 0x6474_e550;
const PF_R: u32 = 4;
const PF_X: u32 = 1;

/// A module's unwind sections + geometry, captured under the dl lock.
struct RawSpec {
    key: u64,
    name: String,
    base_avma: u64,
    avma: Range<u64>,
    eh_frame_hdr: Bytes,
    eh_frame_hdr_svma: Range<u64>,
    eh_frame: Bytes,
    eh_frame_svma: Range<u64>,
    text_svma: Option<Range<u64>>,
}

struct Collector<'a> {
    known: &'a HashMap<u64, u64>,
    current: HashMap<u64, u64>,
    specs: Vec<RawSpec>,
}

pub fn enumerate(known: &HashMap<u64, u64>) -> EnumResult {
    let mut collector = Collector {
        known,
        current: HashMap::new(),
        specs: Vec::new(),
    };
    // SAFETY: standard dl_iterate_phdr usage; callback does not unwind or call dlopen.
    unsafe {
        libc::dl_iterate_phdr(
            Some(callback),
            &mut collector as *mut _ as *mut libc::c_void,
        );
    }

    let new_modules = collector
        .specs
        .into_iter()
        .map(|s| (s.key, build_module(s)))
        .collect();

    EnumResult {
        current: collector.current,
        new_modules,
    }
}

fn build_module(s: RawSpec) -> Module<Bytes> {
    let info: ExplicitModuleSectionInfo<Bytes> = ExplicitModuleSectionInfo {
        base_svma: 0,
        text_svma: s.text_svma,
        eh_frame_hdr: Some(s.eh_frame_hdr),
        eh_frame_hdr_svma: Some(s.eh_frame_hdr_svma),
        eh_frame: Some(s.eh_frame),
        eh_frame_svma: Some(s.eh_frame_svma),
        ..Default::default()
    };
    Module::new(s.name, s.avma, s.base_avma, info)
}

extern "C" fn callback(
    info: *mut libc::dl_phdr_info,
    _size: libc::size_t,
    data: *mut libc::c_void,
) -> libc::c_int {
    // SAFETY: libc guarantees `info` and `data` are valid for the duration of the call.
    let info = unsafe { &*info };
    let collector = unsafe { &mut *(data as *mut Collector) };

    let bias = info.dlpi_addr;
    if info.dlpi_phdr.is_null() || info.dlpi_phnum == 0 {
        return 0;
    }
    let phdrs = unsafe { core::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum as usize) };

    // Geometry: union of PT_LOAD; remember the executable segment and the eh_frame_hdr.
    let mut avma_lo = u64::MAX;
    let mut avma_hi = 0u64;
    let mut text_svma: Option<Range<u64>> = None;
    let mut hdr_phdr: Option<&libc::Elf64_Phdr> = None;

    for ph in phdrs {
        match ph.p_type {
            PT_LOAD => {
                let lo = bias + ph.p_vaddr;
                let hi = lo + ph.p_memsz;
                if lo < avma_lo {
                    avma_lo = lo;
                }
                if hi > avma_hi {
                    avma_hi = hi;
                }
                if (ph.p_flags & PF_X) != 0 && text_svma.is_none() {
                    text_svma = Some(Range {
                        start: ph.p_vaddr,
                        end: ph.p_vaddr + ph.p_memsz,
                    });
                }
            }
            PT_GNU_EH_FRAME => hdr_phdr = Some(ph),
            _ => {}
        }
    }

    if avma_lo == u64::MAX || avma_hi <= avma_lo {
        return 0; // no loadable segments
    }
    let key = avma_lo;

    // Fingerprint the image so a dlclose/dlopen pair that reuses the same base address is
    // detected as a *different* module (and re-scanned) instead of silently keeping the
    // old image's unwind data. Name + eh_frame_hdr geometry + load span is cheap and
    // distinguishes any two real images.
    let name_bytes: &[u8] = if info.dlpi_name.is_null() {
        b""
    } else {
        unsafe { CStr::from_ptr(info.dlpi_name) }.to_bytes()
    };
    let (hdr_vaddr, hdr_memsz) = match hdr_phdr {
        Some(p) => (p.p_vaddr, p.p_memsz),
        None => (0, 0),
    };
    let fp = super::fingerprint_of(&[hdr_vaddr, hdr_memsz, avma_hi - avma_lo], name_bytes);
    collector.current.insert(key, fp);

    // Only build modules we don't already know about (same key AND
    // same fingerprint; a changed fingerprint means the base address was reused).
    if collector.known.get(&key) == Some(&fp) {
        return 0;
    }

    let hdr_phdr = match hdr_phdr {
        Some(p) => p,
        None => return 0, // no unwind info; framehop will fp-fallback for this module
    };

    let hdr_avma = bias + hdr_phdr.p_vaddr;
    let hdr_len = hdr_phdr.p_memsz as usize;
    // The loader does not check that PT_GNU_EH_FRAME lies in a loaded segment.
    match containing_segment_end(phdrs, bias, hdr_avma) {
        Some(end) if hdr_len >= 4 && hdr_len as u64 <= end - hdr_avma => {}
        _ => return 0,
    }

    // Decode the eh_frame start address from the header.
    // SAFETY: the header lies in a readable PT_LOAD segment, which stays mapped while the
    // loader lock is held.
    let eh_frame_avma = match unsafe { decode_eh_frame_start(hdr_avma as *const u8, hdr_len) } {
        Some(a) => a,
        None => return 0,
    };

    // Bound the eh_frame slice by the end of its containing readable PT_LOAD segment (an
    // overlong slice is safe: the eh_frame_hdr index makes framehop touch only the target
    // FDE).
    let eh_frame_end = match containing_segment_end(phdrs, bias, eh_frame_avma) {
        Some(e) if e > eh_frame_avma => e,
        _ => return 0,
    };
    let eh_frame_len = (eh_frame_end - eh_frame_avma) as usize;

    // SAFETY: both sections are mapped for as long as the object is loaded (see `Bytes`).
    let eh_frame_hdr =
        Bytes::Mapped(unsafe { core::slice::from_raw_parts(hdr_avma as *const u8, hdr_len) });
    let eh_frame = Bytes::Mapped(unsafe {
        core::slice::from_raw_parts(eh_frame_avma as *const u8, eh_frame_len)
    });

    let name = if info.dlpi_name.is_null() || unsafe { *info.dlpi_name } == 0 {
        String::from("<main>")
    } else {
        unsafe { CStr::from_ptr(info.dlpi_name) }
            .to_string_lossy()
            .into_owned()
    };

    collector.specs.push(RawSpec {
        key,
        name,
        base_avma: bias,
        avma: Range {
            start: avma_lo,
            end: avma_hi,
        },
        eh_frame_hdr,
        // SVMA = AVMA - bias (base_svma == 0 for ELF).
        eh_frame_hdr_svma: Range {
            start: hdr_avma - bias,
            end: hdr_avma - bias + hdr_len as u64,
        },
        eh_frame,
        eh_frame_svma: Range {
            start: eh_frame_avma - bias,
            end: eh_frame_avma - bias + eh_frame_len as u64,
        },
        text_svma,
    });

    0
}

/// The loader's counts of objects ever loaded and unloaded, or `None` if the C library does
/// not report them. Equal counts mean the set of loaded objects has not changed.
pub fn load_counts() -> Option<(u64, u64)> {
    extern "C" fn first(
        info: *mut libc::dl_phdr_info,
        size: libc::size_t,
        data: *mut libc::c_void,
    ) -> libc::c_int {
        let end = core::mem::offset_of!(libc::dl_phdr_info, dlpi_subs)
            + core::mem::size_of::<libc::c_ulonglong>();
        // Older C libraries pass a shorter struct without the counts.
        if size >= end {
            // SAFETY: libc guarantees `info` is valid for the call and `size` bytes long;
            // `data` is the `Option` passed below.
            let info = unsafe { &*info };
            let counts = unsafe { &mut *(data as *mut Option<(u64, u64)>) };
            *counts = Some((info.dlpi_adds, info.dlpi_subs));
        }
        1 // every entry carries the same counts
    }
    let mut counts: Option<(u64, u64)> = None;
    // SAFETY: standard dl_iterate_phdr usage; the callback only reads its arguments.
    unsafe {
        libc::dl_iterate_phdr(Some(first), &mut counts as *mut _ as *mut libc::c_void);
    }
    counts
}

/// Find the end AVMA of the readable PT_LOAD segment containing `addr`.
fn containing_segment_end(phdrs: &[libc::Elf64_Phdr], bias: u64, addr: u64) -> Option<u64> {
    for ph in phdrs {
        if ph.p_type != PT_LOAD || ph.p_flags & PF_R == 0 {
            continue;
        }
        let lo = bias + ph.p_vaddr;
        let hi = lo + ph.p_memsz;
        if addr >= lo && addr < hi {
            return Some(hi);
        }
    }
    None
}

/// Decode the `eh_frame_ptr` field of an in-memory `.eh_frame_hdr` to an absolute AVMA.
///
/// Layout: `version(u8), eh_frame_ptr_enc(u8), fde_count_enc(u8), table_enc(u8),
/// eh_frame_ptr(encoded)`.
///
/// # Safety
/// `hdr` must point at `hdr_len` readable bytes.
unsafe fn decode_eh_frame_start(hdr: *const u8, hdr_len: usize) -> Option<u64> {
    let b = core::slice::from_raw_parts(hdr, hdr_len);
    if b.len() < 4 || b[0] != 1 {
        return None; // unknown version
    }
    let enc = b[1];
    let app = enc & 0x70;
    let fmt = enc & 0x0f;
    let field_off = 4usize;
    let field_avma = hdr as u64 + field_off as u64;

    let (value, _sz) = decode_value(&b[field_off..], fmt)?;

    let base = match app {
        0x00 => 0u64,       // DW_EH_PE_absptr
        0x10 => field_avma, // DW_EH_PE_pcrel
        _ => return None,   // datarel/textrel/etc. not expected for eh_frame_ptr
    };
    Some(base.wrapping_add(value))
}

/// Decode a fixed-size DWARF encoded value; returns `(sign-extended value, byte size)`.
fn decode_value(b: &[u8], fmt: u8) -> Option<(u64, usize)> {
    match fmt {
        0x02 => {
            // udata2
            let v = u16::from_le_bytes(b.get(0..2)?.try_into().ok()?);
            Some((v as u64, 2))
        }
        0x0a => {
            // sdata2
            let v = i16::from_le_bytes(b.get(0..2)?.try_into().ok()?);
            Some((v as i64 as u64, 2))
        }
        0x03 => {
            // udata4
            let v = u32::from_le_bytes(b.get(0..4)?.try_into().ok()?);
            Some((v as u64, 4))
        }
        0x0b => {
            // sdata4 (most common: pcrel|sdata4 == 0x1b)
            let v = i32::from_le_bytes(b.get(0..4)?.try_into().ok()?);
            Some((v as i64 as u64, 4))
        }
        0x04 => {
            // udata8
            let v = u64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
            Some((v, 8))
        }
        0x0c => {
            // sdata8
            let v = i64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
            Some((v as u64, 8))
        }
        0x00 => {
            // absptr (native word size; assume 8 on our 64-bit targets)
            let v = u64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
            Some((v, 8))
        }
        _ => None, // leb128 etc. not expected for eh_frame_ptr
    }
}
