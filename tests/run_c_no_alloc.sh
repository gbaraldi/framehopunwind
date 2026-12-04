#!/bin/sh
# Build the release cdylib and run tests/c_no_alloc.c: a walk on a thread that never called
# fh_thread_register, through a dlopen-ed copy of the library, must not allocate. Linux
# only: the allocation counting relies on glibc.
set -eu
cd "$(dirname "$0")/.."

case "$(uname -s)" in
    Linux) ;;
    *) echo "skipping: Linux only"; exit 0 ;;
esac

cargo build --release

CC=${CC:-cc}
out=target/c_no_alloc
$CC -O1 -g -fno-omit-frame-pointer -Iinclude tests/c_no_alloc.c -o "$out" -ldl -lpthread
exec "$out" "$PWD/target/release/libframehopunwind.so"
