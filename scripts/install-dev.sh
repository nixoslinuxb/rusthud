#!/usr/bin/env bash
# Builds rusthud and installs the Vulkan layer (64- and 32-bit), the OpenGL
# shim and the CLI for the current user. No root needed: the implicit layers
# live in ~/.local/share/vulkan and the libraries in ~/.local/share/rusthud.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"

cargo build --release --offline --workspace
data="${XDG_DATA_HOME:-$HOME/.local/share}"
lib="$data/rusthud/libvulkan_rusthud.so"
gl="$data/rusthud/librusthud_gl.so"
install -d -m 0755 "$data/rusthud/lib32" "$data/rusthud/lib" "$data/rusthud/lib64" "$data/vulkan/implicit_layer.d" "$HOME/.local/bin"
install -m 0755 target/release/libvulkan_rusthud.so "$lib"
install -m 0755 target/release/librusthud_gl.so "$gl"
# $LIB expansion targets (glibc x86_64: lib/ for 64-bit, lib32/ for 32-bit;
# lib64/ is kept for distributions that expand $LIB to lib64).
ln -sf ../librusthud_gl.so "$data/rusthud/lib/librusthud_gl.so"
ln -sf ../librusthud_gl.so "$data/rusthud/lib64/librusthud_gl.so"
sed "s|@LIB@|$lib|" data/rusthud.x86_64.json.in > "$data/vulkan/implicit_layer.d/rusthud.x86_64.json"
chmod 0644 "$data/vulkan/implicit_layer.d/rusthud.x86_64.json"
install -m 0755 target/release/rusthud "$HOME/.local/bin/rusthud"
if [ -x target/release/rusthud-editor ]; then
    install -m 0755 target/release/rusthud-editor "$HOME/.local/bin/rusthud-editor"
    echo "installed editor: $HOME/.local/bin/rusthud-editor"
fi
echo "installed layer: $data/vulkan/implicit_layer.d/rusthud.x86_64.json -> $lib"
echo "installed shim:  $gl"
echo "installed CLI:   $HOME/.local/bin/rusthud"

# 32-bit compatibility: only when the i686 standard library and 32-bit libc
# are present (rustup target add i686-unknown-linux-gnu).
libdir32="$(rustc --print target-libdir --target i686-unknown-linux-gnu 2>/dev/null || true)"
if [ -n "$libdir32" ] && ls "$libdir32"/libstd-*.rlib >/dev/null 2>&1 && [ -e /usr/lib32/libc.so.6 ]; then
    if cargo build --release --offline --target i686-unknown-linux-gnu -p rusthud-vk-layer -p rusthud-gl-shim 2>/dev/null; then
        lib32="$data/rusthud/lib32/libvulkan_rusthud.so"
        install -m 0755 target/i686-unknown-linux-gnu/release/libvulkan_rusthud.so "$lib32"
        install -m 0755 target/i686-unknown-linux-gnu/release/librusthud_gl.so "$data/rusthud/lib32/librusthud_gl.so"
        sed "s|@LIB32@|$lib32|" data/rusthud.x86.json.in > "$data/vulkan/implicit_layer.d/rusthud.x86.json"
        chmod 0644 "$data/vulkan/implicit_layer.d/rusthud.x86.json"
        echo "installed 32-bit: $lib32 + $data/rusthud/lib32/librusthud_gl.so"
    else
        echo "32-bit build failed; skipping 32-bit libraries" >&2
    fi
else
    echo "i686 target not installed (rustup target add i686-unknown-linux-gnu); skipping 32-bit libraries"
fi
