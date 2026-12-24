#!/usr/bin/env bash
# Builds rusthud and installs the Vulkan layer (and the CLI) for the current
# user. No root needed: the implicit layer lives in ~/.local/share/vulkan.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"
cargo build --release --offline --workspace
data="${XDG_DATA_HOME:-$HOME/.local/share}"
lib="$data/rusthud/libvulkan_rusthud.so"
install -d -m 0755 "$data/rusthud" "$data/vulkan/implicit_layer.d" "$HOME/.local/bin"
install -m 0755 target/release/libvulkan_rusthud.so "$lib"
install -m 0755 target/release/librusthud_gl.so "$data/rusthud/librusthud_gl.so"
sed "s|@LIB@|$lib|" data/rusthud.x86_64.json.in > "$data/vulkan/implicit_layer.d/rusthud.x86_64.json"
chmod 0644 "$data/vulkan/implicit_layer.d/rusthud.x86_64.json"
install -m 0755 target/release/rusthud "$HOME/.local/bin/rusthud"
echo "installed layer: $data/vulkan/implicit_layer.d/rusthud.x86_64.json -> $lib"
echo "installed CLI:   $HOME/.local/bin/rusthud"
