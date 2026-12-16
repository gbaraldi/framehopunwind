#!/bin/sh
# Build the release cdylib and run tests/c_refresh_on_miss.c: a walk that may take locks
# gets through an object loaded without a refresh after it. Linux and FreeBSD only: the
# other systems tell the library of every load.
set -eu
cd "$(dirname "$0")/.."

case "$(uname -s)" in
    Linux|FreeBSD) ;;
    *) echo "skipping: Linux and FreeBSD only"; exit 0 ;;
esac

cargo build --release

CC=${CC:-cc}
out=target/c_refresh_on_miss
$CC -O2 -fPIC -shared -fomit-frame-pointer -DPLUGIN_PAD_MB=1 tests/stale_plugin.c -o "$out-plugin.so"
$CC -O2 -g -fno-omit-frame-pointer -Iinclude tests/c_refresh_on_miss.c -o "$out" \
    -Ltarget/release -lframehopunwind -Wl,-rpath,"$PWD/target/release" -ldl -lpthread
exec "$out" "$PWD/$out-plugin.so"
