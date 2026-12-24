# rusthud

A Rust reimplementation of a Linux game performance overlay (the role
MangoHud plays): a Vulkan implicit layer + OpenGL shim that measures a game's
frames from inside its own process, an overlay renderer, system metrics, FPS
limiting, vsync control, logging and a control socket — all in Rust, no C/C++
dependencies.

**Status: phase 1 (frame counting) works.** The Vulkan layer counts presented
frames into a lock-free shared-memory ring; the `rusthud` CLI reads it and
reports FPS, average, 1% / 0.1% low and frame time. No overlay drawing yet.

## Build and install (per user, no root)

```bash
./scripts/install-dev.sh
```

This builds the workspace and installs:

- `~/.local/share/rusthud/libvulkan_rusthud.so` — the Vulkan implicit layer
- `~/.local/share/vulkan/implicit_layer.d/rusthud.x86_64.json` — its manifest
- `~/.local/bin/rusthud` — the CLI

The layer is enabled when `RUSTHUD=1` is set (and disabled by
`RUSTHUD_DISABLE=1`). Vulkan applications pick it up automatically from the
environment; no launch options are needed.

## Use

```bash
# Run something with the layer enabled:
rusthud run -- mpv --vo=gpu --gpu-api=vulkan video.mkv
# or set RUSTHUD=1 in the environment (e.g. Steam launch options: rusthud %command%)

# In another terminal:
rusthud stats                 # once, for the newest ring
rusthud watch --interval 500  # keep printing
rusthud stats --json          # machine-readable (for Omarchy Remote etc.)
rusthud config ~/.config/rusthud/rusthud.conf   # parse and echo a config file
```

The ring file lives in `$XDG_RUNTIME_DIR/rusthud/fps-<pid>.bin`, with a
fallback to `$HOME/.cache/rusthud/` (Steam's Linux Runtime container may not
share `/run/user`). Files are `0600`, directories `0700`.

## Layout

| Crate | What it is |
| --- | --- |
| `crates/core` | frame ring (seqlock shared memory), frame statistics (FPS, avg, 1%/0.1% low) |
| `crates/config` | line-oriented config parser (`key` / `key=value`, comments, quoting) |
| `crates/vk-layer` | `libvulkan_rusthud.so`: Vulkan implicit layer, `vkQueuePresentKHR` counter |
| `crates/cli` | `rusthud` binary: `stats`, `watch`, `run`, `config`, `version` |

## Design notes

- The layer is fail-open: a bad call returns an error for that call only; the
  recording path is wrapped in `catch_unwind` and never panics into the game.
- The layer must not bind its own symbols to libvulkan's exported
  `vkGetInstanceProcAddr`: internal pointers go through private functions and
  the library is linked with `-Bsymbolic`. (Without this the loader chained the
  layer back into itself: `Failed to find 'vkCreateInstance'` or an endless
  `overlay_CreateInstance` recursion when another layer such as MangoHud was
  also active.)
- The present path does no allocation: the ring mapping is created once on the
  first present.

## Roadmap

See [docs/PLAN.md](docs/PLAN.md): phase 2 (Vulkan overlay drawing), phase 3
(system metrics), phase 4 (config/preset/keys/control socket), phase 5
(OpenGL shim + 32-bit), phase 6 (FPS limit + vsync), phase 7 (CSV log +
plotter), then packaging and 1.0.

## License

MIT
