//! The list of modules that walks look addresses up in.
//!
//! Every module change publishes a changed clone of the list (see `state`), so cloning
//! must be cheap with many modules: Julia registers JIT code one function at a time. The
//! list is kept in reference-counted chunks. A clone copies the list of chunks, and adding
//! or removing a module copies only the modules of the chunk it is in.

use core::sync::atomic::{fence, AtomicPtr, AtomicU64, Ordering};
use std::sync::Arc;

use framehop::Module;

use crate::state::Bytes;

/// Half of the largest number of modules in a chunk.
const MODULE_CHUNK: usize = 64;

/// Consecutive modules of the list.
#[derive(Clone)]
struct ModuleChunk {
    /// The start of the first module, kept here so that finding the chunk for an address
    /// reads only the list of chunks.
    start: u64,
    /// Sorted by start address, never empty.
    modules: Arc<Vec<Module<Bytes>>>,
}

/// Modules sorted by start address.
#[derive(Clone, Default)]
pub struct ModuleList {
    /// Chunks of up to `2 * MODULE_CHUNK` modules. Two neighboring chunks hold more than
    /// `MODULE_CHUNK` modules, so the number of chunks stays proportional to the number of
    /// modules. A removal that joins two chunks copies the modules of both if a clone
    /// shares them.
    chunks: Vec<ModuleChunk>,
}

impl ModuleList {
    pub fn new() -> Self {
        Self::default()
    }

    /// The index of the chunk that `address` belongs in. The list must not be empty.
    fn chunk_index_for(&self, address: u64) -> usize {
        self.chunks[1..].partition_point(|chunk| chunk.start <= address)
    }

    /// Joins the chunk at `index` with a neighbor if the two hold at most `MODULE_CHUNK`
    /// modules.
    fn join_small_chunk(&mut self, index: usize) {
        let len = |i: usize| self.chunks.get(i).map_or(usize::MAX, |c| c.modules.len());
        let left = if index > 0 && len(index - 1).saturating_add(len(index)) <= MODULE_CHUNK {
            index - 1
        } else if len(index).saturating_add(len(index + 1)) <= MODULE_CHUNK {
            index
        } else {
            return;
        };
        let right = self.chunks.remove(left + 1);
        let modules = Arc::make_mut(&mut self.chunks[left].modules);
        match Arc::try_unwrap(right.modules) {
            Ok(right) => modules.extend(right),
            Err(right) => modules.extend(right.iter().cloned()),
        }
    }

    pub fn add_module(&mut self, module: Module<Bytes>) {
        let start = module.avma_range().start;
        if self.chunks.is_empty() {
            self.chunks.push(ModuleChunk {
                start,
                modules: Arc::new(Vec::from([module])),
            });
            return;
        }
        let chunk_index = self.chunk_index_for(start);
        let chunk = &mut self.chunks[chunk_index];
        let modules = Arc::make_mut(&mut chunk.modules);
        let insertion_index = modules.partition_point(|m| m.avma_range().start < start);
        modules.insert(insertion_index, module);
        chunk.start = chunk.start.min(start);
        if modules.len() > 2 * MODULE_CHUNK {
            let tail = modules.split_off(MODULE_CHUNK);
            let tail = ModuleChunk {
                start: tail[0].avma_range().start,
                modules: Arc::new(tail),
            };
            self.chunks.insert(chunk_index + 1, tail);
        }
    }

    /// Removes the module that starts at `start`, if there is one.
    pub fn remove_module(&mut self, start: u64) {
        if self.chunks.is_empty() {
            return;
        }
        let chunk_index = self.chunk_index_for(start);
        let chunk = &mut self.chunks[chunk_index];
        let Ok(index) = chunk
            .modules
            .binary_search_by_key(&start, |m| m.avma_range().start)
        else {
            return;
        };
        let modules = Arc::make_mut(&mut chunk.modules);
        modules.remove(index);
        match modules.first() {
            Some(first) => {
                chunk.start = first.avma_range().start;
                self.join_small_chunk(chunk_index);
            }
            None => {
                self.chunks.remove(chunk_index);
            }
        }
    }

    /// The end of the last module, or 0 without modules.
    pub fn max_known_code_address(&self) -> u64 {
        self.chunks
            .last()
            .and_then(|chunk| chunk.modules.last())
            .map_or(0, |m| m.avma_range().end)
    }

    /// The module that contains `address`. Async-signal-safe.
    pub fn find(&self, address: u64) -> Option<&Module<Bytes>> {
        if self.chunks.is_empty() {
            return None;
        }
        let chunk = &self.chunks[self.chunk_index_for(address)].modules;
        // The last module that starts at or before the address.
        let index = chunk
            .partition_point(|m| m.avma_range().start <= address)
            .checked_sub(1)?;
        let module = &chunk[index];
        (address < module.avma_range().end).then_some(module)
    }
}

/// The number of entries of a [`ModuleMemo`].
const MEMO_ENTRIES: usize = 1024;

/// An entry of a [`ModuleMemo`]. The fields are written together under `version`, a
/// sequence lock: odd while a walk writes the entry, even otherwise.
struct MemoEntry {
    version: AtomicU64,
    address: AtomicU64,
    /// The list that `module` was found in. 0 for an unused entry.
    list_id: AtomicU64,
    /// Null if no module contains `address`.
    module: AtomicPtr<Module<Bytes>>,
}

/// Remembers the module of addresses that walks looked up before, so that a walk through
/// frames seen before does not search the list again. Walks on any number of threads use
/// one memo at the same time, and never wait for each other: a lookup that overlaps a
/// write to its entry searches the list, and a write that overlaps another write to the
/// same entry is dropped.
pub struct ModuleMemo {
    entries: [MemoEntry; MEMO_ENTRIES],
}

/// The memo that all walks share.
pub static MEMO: ModuleMemo = ModuleMemo::new();

impl ModuleMemo {
    pub const fn new() -> Self {
        Self {
            entries: [const {
                MemoEntry {
                    version: AtomicU64::new(0),
                    address: AtomicU64::new(0),
                    list_id: AtomicU64::new(0),
                    module: AtomicPtr::new(core::ptr::null_mut()),
                }
            }; MEMO_ENTRIES],
        }
    }

    /// The module of `list` that contains `address`. Async-signal-safe.
    ///
    /// # Safety
    /// `list_id` must not be 0, and no other list may ever be passed with the same
    /// `list_id` to this memo.
    pub unsafe fn find<'a>(
        &self,
        list: &'a ModuleList,
        list_id: u64,
        address: u64,
    ) -> Option<&'a Module<Bytes>> {
        let hash = address.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        let entry = &self.entries[hash as usize % MEMO_ENTRIES];

        let v1 = entry.version.load(Ordering::Acquire);
        let (a, l, m) = (
            entry.address.load(Ordering::Relaxed),
            entry.list_id.load(Ordering::Relaxed),
            entry.module.load(Ordering::Relaxed),
        );
        // Order the field loads before the second version load.
        fence(Ordering::Acquire);
        let v2 = entry.version.load(Ordering::Relaxed);
        if v1 & 1 == 0 && v1 == v2 && a == address && l == list_id {
            // SAFETY: the version did not change, so the fields are from one write, which
            // was for this list. The list does not change while it is borrowed, so the
            // pointer is to one of its modules.
            return unsafe { m.as_ref() };
        }

        let module = list.find(address);
        // Write the entry, unless another walk is writing it. Never wait for that walk: it
        // can be suspended, or be the code this signal handler interrupted.
        if v2 & 1 == 0
            && entry
                .version
                .compare_exchange(v2, v2 + 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            // Order the odd version before the field stores.
            fence(Ordering::Release);
            entry.address.store(address, Ordering::Relaxed);
            entry.list_id.store(list_id, Ordering::Relaxed);
            entry.module.store(
                module.map_or(core::ptr::null_mut(), |m| m as *const _ as *mut _),
                Ordering::Relaxed,
            );
            entry.version.store(v2 + 2, Ordering::Release);
        }
        module
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use framehop::ExplicitModuleSectionInfo;

    const SPAN: u64 = 0x100;

    fn module(start: u64) -> Module<Bytes> {
        Module::new(
            String::new(),
            start..start + SPAN,
            start,
            ExplicitModuleSectionInfo::<Bytes>::default(),
        )
    }

    fn check(list: &ModuleList, reference: &[u64]) {
        let mut last_start = None;
        for pair in list.chunks.windows(2) {
            assert!(pair[0].modules.len() + pair[1].modules.len() > MODULE_CHUNK);
        }
        for chunk in &list.chunks {
            assert!(!chunk.modules.is_empty() && chunk.modules.len() <= 2 * MODULE_CHUNK);
            assert_eq!(chunk.start, chunk.modules[0].avma_range().start);
            for m in chunk.modules.iter() {
                assert!(last_start < Some(m.avma_range().start));
                last_start = Some(m.avma_range().start);
            }
        }
        let starts: Vec<u64> = list
            .chunks
            .iter()
            .flat_map(|c| c.modules.iter().map(|m| m.avma_range().start))
            .collect();
        assert_eq!(starts, reference);
        assert_eq!(
            list.max_known_code_address(),
            reference.last().map_or(0, |s| s + SPAN)
        );
        for slot in 0..2001u64 {
            for addr in [
                slot * 0x1000,
                slot * 0x1000 + SPAN - 1,
                slot * 0x1000 + SPAN,
            ] {
                let expected = reference
                    .iter()
                    .copied()
                    .find(|&s| s <= addr && addr < s + SPAN);
                let found = list.find(addr).map(|m| m.avma_range().start);
                assert_eq!(found, expected, "lookup of {addr:#x}");
            }
        }
    }

    #[test]
    fn chunked_module_list_matches_a_sorted_list() {
        let mut list = ModuleList::new();
        let mut reference: Vec<u64> = Vec::new();
        let mut snapshots = Vec::new();
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for step in 0..6000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let start = 0x1000 * (x % 2000);
            match reference.binary_search(&start) {
                Ok(i) => {
                    if x & 1 == 0 {
                        list.remove_module(start);
                        reference.remove(i);
                    }
                }
                Err(i) => {
                    list.add_module(module(start));
                    reference.insert(i, start);
                }
            }
            if step % 600 == 0 {
                snapshots.push((list.clone(), reference.clone()));
            }
        }
        // removing an absent module changes nothing
        list.remove_module(0x1000 * 5000);
        snapshots.push((list.clone(), reference.clone()));
        // earlier clones must not see later changes
        for (list, reference) in &snapshots {
            check(list, reference);
        }
    }

    #[test]
    fn clones_share_the_chunks_they_do_not_change() {
        let mut list = ModuleList::new();
        let mut reference: Vec<u64> = (0..2 * MODULE_CHUNK as u64 + 1)
            .map(|i| i * 0x1000)
            .collect();
        for &start in &reference {
            list.add_module(module(start));
        }
        assert_eq!(list.chunks.len(), 2);
        check(&list, &reference);

        let mut changed = list.clone();
        let last = reference.pop().unwrap();
        changed.remove_module(last);
        assert!(Arc::ptr_eq(
            &list.chunks[0].modules,
            &changed.chunks[0].modules
        ));
        assert!(!Arc::ptr_eq(
            &list.chunks[1].modules,
            &changed.chunks[1].modules
        ));
        check(&changed, &reference);

        // emptying a chunk removes it
        for start in reference.split_off(MODULE_CHUNK) {
            changed.remove_module(start);
        }
        assert_eq!(changed.chunks.len(), 1);
        check(&changed, &reference);
        for start in reference.split_off(0) {
            changed.remove_module(start);
        }
        assert!(changed.chunks.is_empty());
        check(&changed, &reference);
        changed.add_module(module(0x1000));
        check(&changed, &[0x1000]);

        reference = (0..2 * MODULE_CHUNK as u64 + 1)
            .map(|i| i * 0x1000)
            .collect();
        check(&list, &reference);
    }

    #[test]
    fn removing_modules_joins_small_chunks() {
        let mut list = ModuleList::new();
        let mut reference: Vec<u64> = (0..8 * MODULE_CHUNK as u64).map(|i| i * 0x1000).collect();
        for &start in &reference {
            list.add_module(module(start));
        }
        let chunks = list.chunks.len();
        assert!(chunks >= 4);
        let shared = list.clone();
        let all = reference.clone();
        // keep every 16th module
        for start in all.iter().copied().filter(|s| (s / 0x1000) % 16 != 0) {
            list.remove_module(start);
        }
        reference.retain(|s| (s / 0x1000) % 16 == 0);
        assert_eq!(list.chunks.len(), 1);
        check(&list, &reference);
        assert_eq!(shared.chunks.len(), chunks);
        check(&shared, &all);
    }

    #[test]
    fn joining_chunks_leaves_shared_chunks_alone() {
        let mut list = ModuleList::new();
        let mut reference: Vec<u64> = (0..3 * MODULE_CHUNK as u64 + 1)
            .map(|i| i * 0x1000)
            .collect();
        for &start in &reference {
            list.add_module(module(start));
        }
        // Chunks of 64, 64 and 65 modules become chunks of 32, 33 and 65.
        let removed: Vec<u64> = (32..64).chain(97..128).map(|i| i * 0x1000).collect();
        for &start in &removed {
            list.remove_module(start);
        }
        reference.retain(|s| !removed.contains(s));
        let sizes = |list: &ModuleList| -> Vec<usize> {
            list.chunks.iter().map(|c| c.modules.len()).collect()
        };
        assert_eq!(sizes(&list), [32, 33, 65]);

        // The left chunk is changed and joined with its shared right neighbor.
        let mut changed = list.clone();
        changed.remove_module(0);
        assert_eq!(sizes(&changed), [64, 65]);
        check(&changed, &reference[1..]);
        assert!(Arc::ptr_eq(
            &list.chunks[2].modules,
            &changed.chunks[1].modules
        ));

        // The right chunk is changed and joined with its shared left neighbor.
        let mut changed = list.clone();
        changed.remove_module(64 * 0x1000);
        assert_eq!(sizes(&changed), [64, 65]);
        let mut expected = reference.clone();
        expected.remove(32);
        check(&changed, &expected);
        assert!(Arc::ptr_eq(
            &list.chunks[2].modules,
            &changed.chunks[1].modules
        ));

        assert_eq!(sizes(&list), [32, 33, 65]);
        check(&list, &reference);
    }

    /// Threads that look up the same addresses in different lists at the same time, and so
    /// write and read the same entries, each get the module of their own list.
    #[test]
    fn shared_memo_finds_the_modules_of_each_list_across_threads() {
        let memo = Box::new(ModuleMemo::new());
        let lists: Vec<(u64, ModuleList)> = (1..=4u64)
            .map(|id| {
                let mut list = ModuleList::new();
                for slot in (id..64).step_by(id as usize) {
                    list.add_module(module(slot * 0x1000));
                }
                (id, list)
            })
            .collect();
        std::thread::scope(|scope| {
            for t in 0..8 {
                let (memo, lists) = (&memo, &lists);
                scope.spawn(move || {
                    for round in 0..2000u64 {
                        let (id, list) = &lists[(t + round as usize) % lists.len()];
                        for slot in 0..64u64 {
                            let addr = slot * 0x1000 + round % SPAN;
                            // SAFETY: each id is used with one list.
                            let found = unsafe { memo.find(list, *id, addr) };
                            assert_eq!(
                                found.map(|m| m as *const _),
                                list.find(addr).map(|m| m as *const _)
                            );
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn memo_finds_the_modules_of_each_list() {
        let memo = Box::new(ModuleMemo::new());
        let mut list = ModuleList::new();
        let mut lists = Vec::new();
        for id in 1..=40u64 {
            if id % 4 == 0 {
                list.remove_module((id - 2) * 0x1000);
            } else {
                list.add_module(module(id * 0x1000));
            }
            lists.push((id, list.clone()));
        }
        // Twice, so that the second round reads entries stored for other lists.
        for _ in 0..2 {
            for (id, list) in &lists {
                for slot in 0..42u64 {
                    for addr in [
                        slot * 0x1000,
                        slot * 0x1000 + SPAN - 1,
                        slot * 0x1000 + SPAN,
                    ] {
                        for _ in 0..2 {
                            // SAFETY: each id is used with one list.
                            let found = unsafe { memo.find(list, *id, addr) };
                            assert_eq!(
                                found.map(|m| m as *const _),
                                list.find(addr).map(|m| m as *const _)
                            );
                        }
                    }
                }
            }
        }
    }
}
