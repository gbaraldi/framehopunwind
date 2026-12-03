/* The read path must not allocate, even on a thread where this library has not touched
 * its thread-local storage yet. The library is loaded with dlopen, as Julia loads it: there, the first access to its
 * thread-local storage on a thread allocates (glibc's __tls_get_addr). The executable
 * defines malloc and its relatives, so it counts every allocation, including the loader's.
 * glibc only (the counting wrappers call glibc's __libc_* allocator entry points). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include "framehopunwind.h"

#ifdef __GLIBC__
/* Counts allocations while the calling thread has `counting` set. */
static __thread int counting;
static int allocations;

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
static void note(void) { if (counting) allocations++; }
void *malloc(size_t n) { note(); return __libc_malloc(n); }
void *calloc(size_t n, size_t m) { note(); return __libc_calloc(n, m); }
void *realloc(void *p, size_t n) { note(); return __libc_realloc(p, n); }
void *memalign(size_t a, size_t n) { note(); return __libc_memalign(a, n); }
void *aligned_alloc(size_t a, size_t n) { note(); return __libc_memalign(a, n); }
int posix_memalign(void **p, size_t a, size_t n)
{
    note();
    *p = __libc_memalign(a, n);
    return *p ? 0 : 12; /* ENOMEM */
}

static int (*p_init)(size_t);
static void (*p_capture)(fh_context *);
static int (*p_pool_create)(size_t);
static int (*p_cursor_init)(fh_cursor *, const fh_context *, uint64_t, uint64_t, uint64_t,
                            uint64_t, int);
static int (*p_step)(fh_cursor *, uint64_t *, uint64_t *);
static void (*p_cursor_fini)(fh_cursor *);

static int frames;
static int pool;

/* Runs on a new thread, on which this library has not touched its thread-local storage.
 * The walk passes no stack bounds, so it uses the window derived from its sp. */
static void *walk(void *arg)
{
    (void)arg;
    fh_context ctx;
    fh_cursor cur;
    uint64_t ip, sp;
    counting = 1;
    p_capture(&ctx);
    if (p_cursor_init(&cur, &ctx, 0, 0, 0, 0, pool) == 0) {
        while (frames < 64) {
            int more = p_step(&cur, &ip, &sp);
            if (ip)
                frames++;
            if (more <= 0)
                break;
        }
        p_cursor_fini(&cur);
    }
    counting = 0;
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s path/to/libframehopunwind.so\n", argv[0]);
        return 2;
    }
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    p_init = (int (*)(size_t))dlsym(lib, "fh_init");
    p_capture = (void (*)(fh_context *))dlsym(lib, "fh_capture_context");
    p_pool_create = (int (*)(size_t))dlsym(lib, "fh_slot_pool_create");
    p_cursor_init = (int (*)(fh_cursor *, const fh_context *, uint64_t, uint64_t, uint64_t,
                             uint64_t, int))dlsym(lib, "fh_cursor_init_no_alloc");
    p_step = (int (*)(fh_cursor *, uint64_t *, uint64_t *))dlsym(lib, "fh_step");
    p_cursor_fini = (void (*)(fh_cursor *))dlsym(lib, "fh_cursor_fini");
    if (!p_init || !p_capture || !p_pool_create || !p_cursor_init || !p_step || !p_cursor_fini) {
        fprintf(stderr, "dlsym failed\n");
        return 2;
    }
    if (p_init(0) != 0) {
        fprintf(stderr, "fh_init failed\n");
        return 2;
    }
    pool = p_pool_create(1);
    if (pool < 0) {
        fprintf(stderr, "fh_slot_pool_create failed\n");
        return 2;
    }
    pthread_t thread;
    if (pthread_create(&thread, NULL, walk, NULL) != 0 || pthread_join(thread, NULL) != 0) {
        fprintf(stderr, "pthread failed\n");
        return 2;
    }
    printf("new thread: %d frames, %d allocations\n", frames, allocations);
    if (frames < 1) {
        fprintf(stderr, "FAIL: the walk produced no frames\n");
        return 1;
    }
    if (allocations != 0) {
        fprintf(stderr, "FAIL: the read path allocated\n");
        return 1;
    }
    return 0;
}
#else
int main(void)
{
    printf("skipping: glibc only\n");
    return 0;
}
#endif
