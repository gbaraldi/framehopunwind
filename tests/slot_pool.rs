//! The slot pools, through the public C ABI. A separate process, so no other test holds
//! slots or grows the shared pool.
#![cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]

type Cursor = [u64; 8];

extern "C" {
    fn fh_init(slots: usize) -> i32;
    fn fh_slot_pool_create(slots: usize) -> i32;
    fn fh_cursor_init(
        cur: *mut Cursor,
        ctx: *const [u64; 5],
        lo: u64,
        hi: u64,
        lo2: u64,
        hi2: u64,
    ) -> i32;
    fn fh_cursor_init_no_alloc(
        cur: *mut Cursor,
        ctx: *const [u64; 5],
        lo: u64,
        hi: u64,
        lo2: u64,
        hi2: u64,
        pool: i32,
    ) -> i32;
    fn fh_cursor_fini(cur: *mut Cursor);
}

#[test]
fn a_walk_that_cannot_allocate_uses_only_its_pool() {
    if framehopunwind::fh_supported() == 0 {
        return;
    }
    let stack = [0u64; 4];
    let sp = stack.as_ptr() as u64;
    let ctx = [0x1000, sp, 0, 0, 0];
    // A walk on the shared pool.
    let open = || {
        let mut cur = [0; 8];
        let rc = unsafe { fh_cursor_init(&mut cur, &ctx, sp, sp + 32, 0, 0) };
        (rc == 0).then_some(cur)
    };
    let open_in = |pool: i32| {
        let mut cur = [0; 8];
        let rc = unsafe { fh_cursor_init_no_alloc(&mut cur, &ctx, sp, sp + 32, 0, 0, pool) };
        (rc == 0).then_some(cur)
    };
    assert_eq!(unsafe { fh_init(0) }, 0);
    assert!(unsafe { fh_slot_pool_create(0) } < 0);
    let pool = unsafe { fh_slot_pool_create(3) };
    let other = unsafe { fh_slot_pool_create(1) };
    assert!(pool >= 0 && other >= 0 && pool != other);
    assert!(open_in(-1).is_none());
    assert!(open_in(other + 1).is_none());
    // A failed init leaves a cursor that fini accepts.
    let mut cur = [u64::MAX; 8];
    assert!(unsafe { fh_cursor_init_no_alloc(&mut cur, &ctx, sp, sp + 32, 0, 0, -1) } < 0);
    assert_ne!(cur, [u64::MAX; 8]);
    unsafe { fh_cursor_fini(&mut cur) };

    // A pool hands out its slots and no more, though the shared pool and the other pool
    // have free ones.
    let mut fixed: Vec<Cursor> = (0..3).map(|_| open_in(pool).expect("no slot")).collect();
    assert!(open_in(pool).is_none());
    let mut one = open_in(other).expect("no slot");
    assert!(open_in(other).is_none());

    // The shared pool grows past its 16 slots, and its walks do not take a pool's slot.
    unsafe { fh_cursor_fini(&mut fixed[0]) };
    let mut shared: Vec<Cursor> = (0..40).map(|_| open().expect("no slot")).collect();
    fixed[0] = open_in(pool).expect("no slot");
    assert!(open_in(pool).is_none());

    for cur in fixed.iter_mut().chain(&mut shared).chain([&mut one]) {
        unsafe { fh_cursor_fini(cur) };
    }
}
