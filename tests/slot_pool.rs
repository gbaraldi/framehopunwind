//! The slot pool, through the public C ABI. A separate process, so no other test holds
//! slots or grows the pool.
#![cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]

type Cursor = [u64; 8];

const SIGNAL: i32 = 0;
const SUSPENDED: i32 = 1;
const ORDINARY: i32 = 2;

extern "C" {
    fn fh_init(slots: usize) -> i32;
    fn fh_cursor_init_kind(
        cur: *mut Cursor,
        ctx: *const [u64; 5],
        lo: u64,
        hi: u64,
        lo2: u64,
        hi2: u64,
        kind: i32,
    ) -> i32;
    fn fh_cursor_fini(cur: *mut Cursor);
}

#[test]
fn each_kind_of_walk_claims_its_own_slots() {
    if framehopunwind::fh_supported() == 0 {
        return;
    }
    let stack = [0u64; 4];
    let sp = stack.as_ptr() as u64;
    let ctx = [0x1000, sp, 0, 0, 0];
    let open = |kind: i32| {
        let mut cur = [0; 8];
        let rc = unsafe { fh_cursor_init_kind(&mut cur, &ctx, sp, sp + 32, 0, 0, kind) };
        (rc == 0).then_some(cur)
    };
    // Open walks of `kind` until one fails; return them.
    let open_all = |kind: i32| -> Vec<Cursor> {
        let mut cursors = Vec::new();
        while let Some(cur) = open(kind) {
            cursors.push(cur);
            assert!(
                cursors.len() <= 64,
                "the pool grew for a walk that cannot allocate"
            );
        }
        cursors
    };
    assert_eq!(unsafe { fh_init(0) }, 0);

    // The pool has 16 slots. Ordinary walks take the last 8 without growing it,
    let mut ordinary: Vec<Cursor> = (0..8).map(|_| open(ORDINARY).expect("no slot")).collect();
    // which leaves 7 for walks in signal handlers
    let mut signal = open_all(SIGNAL);
    assert_eq!(signal.len(), 7);
    // and one for a walk of a suspended thread.
    let mut suspended = open_all(SUSPENDED);
    assert_eq!(suspended.len(), 1);

    // Another ordinary walk does not take a free slot of the other kinds: it adds 16
    // slots, which the other kinds can use too.
    for cur in &mut signal {
        unsafe { fh_cursor_fini(cur) };
    }
    ordinary.push(open(ORDINARY).expect("no slot"));
    let mut signal = open_all(SIGNAL);
    assert_eq!(signal.len(), 7 + 15);

    // A walk in a signal handler does not take the slot of the suspended kind.
    unsafe { fh_cursor_fini(&mut suspended[0]) };
    assert!(open(SIGNAL).is_none());
    suspended[0] = open(SUSPENDED).expect("no slot");

    for cur in ordinary.iter_mut().chain(&mut signal).chain(&mut suspended) {
        unsafe { fh_cursor_fini(cur) };
    }
}
