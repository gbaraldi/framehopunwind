/* A walk from fh_cursor_init must get through an object that was loaded after the last
 * fh_modules_refresh: it rescans the loaded objects when it meets an address in none.
 * The plugin is built without frame pointers, so its frames need its unwind tables. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include "framehopunwind.h"

typedef void (*cb_t)(void *);
static int (*plugin_call)(cb_t, void *);
static int reached;

__attribute__((noinline)) static int host_marker(void);

static void callback(void *arg)
{
    (void)arg;
    fh_context ctx;
    fh_cursor cursor;
    fh_capture_context(&ctx);
    if (fh_cursor_init(&cursor, &ctx, 0, 0, 0, 0) != 0)
        return;
    uint64_t ip, sp, start;
    int more = 1;
    for (int i = 0; i < 64 && more; i++) {
        /* the frame is valid also when no more follow */
        more = fh_step(&cursor, &ip, &sp) > 0;
        if (ip != 0 && fh_find_function_start(ip - 1, &start) &&
            start == (uint64_t)(uintptr_t)host_marker)
            reached = 1;
    }
    fh_cursor_fini(&cursor);
}

__attribute__((noinline)) static int host_marker(void)
{
    volatile int r = plugin_call(callback, NULL);
    return r + 1;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    if (fh_init(8) != 0)
        return 2;
    void *handle = dlopen(argv[1], RTLD_NOW);
    if (handle == NULL)
        return 2;
    plugin_call = (int (*)(cb_t, void *))dlsym(handle, "plugin_call");
    if (plugin_call == NULL)
        return 2;
    /* twice: the second walk finds the object in the set */
    for (int i = 0; i < 2; i++) {
        reached = 0;
        host_marker();
        if (!reached) {
            fprintf(stderr, "walk %d did not reach the caller of the new object\n", i);
            return 1;
        }
    }
    puts("ok");
    return 0;
}
