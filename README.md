# rusthud

A Rust reimplementation of a Linux game performance overlay (the role
MangoHud plays): a Vulkan implicit layer + OpenGL shim that measures a game's
frames from inside its own process, an overlay renderer, system metrics, FPS
limiting, vsync control, logging and a control socket — all in Rust, no C/C++
dependencies.

**Status: phases 0-8; packaging is prepared.** Phase 8 adds the remaining
player-facing options: **colours and layout** (`text_color`, `fps_color`,
`frametime_color`, `cpu_color`, `gpu_color`, `ram_color`, `io_color`,
`graph_color`, `background_color`, `outline_color` as `#RRGGBB`/`#RRGGBBAA`;
`offset_x`, `offset_y`, `hud_no_margin`, `round_corners`, `corner_radius`,
`text_outline`, `text_outline_thickness`), **keyboard shortcuts** (global,
read from `/dev/input/event*`: `toggle_hud=F12`, `toggle_preset=F11`,
`toggle_fps_limit=F10`, `toggle_logging=F9`, `toggle_hud_position=...`,
`reload_cfg=Shift+F5`; `RUSTHUD_NO_KEYBINDS=1` disables the reader; needs the
`input` group or a compositor keybinding running `rusthud ctl`), **system
metric columns in the CSV log** (`cpu_load,cpu_temp,...,net_tx_kib_s`, filled
from the HUD's once-a-second sample; empty when there is no reading) and a
**settings editor** (`rusthud editor` / `rusthud-editor`, an egui window with a
live preview rendered by the same `rusthud-overlay` code, Save writes
`~/.config/rusthud/rusthud.conf`, Save + apply reloads the running game; the
role Goverlay plays for the config-file overlays). `rusthud ctl` gained
`set <key> <value>` for every style/metric option, `style`, `geometry`,
`position next` and `panel on|off|toggle`. Both the Vulkan
layer and the OpenGL shim are also built for i686 (`lib32/`), so 32-bit games
(Wine/Steam titles) get the same counter, HUD, limiter and logger. `rusthud
run` picks the shim matching the game's ELF class. Linux builds only.

**Phase 7 (CSV logging + plotter):** With `output_folder=DIR`
configured, a log is written as `<app>_YYYY-MM-DD_HH-MM-SS.csv` (or
`output_file=name.csv`): one row per present (or per `log_interval` ms) with
`time_ms,fps,frametime_ms,avg_fps,low1_fps,low01_fps`. `autostart_log=N`
starts it N seconds after the first frame, `log_duration=N` stops it after N
seconds and writes a `# summary` line (frames, seconds, avg, 1% and 0.1% low),
`log_versioning` adds `#` header lines. `rusthud ctl log on|off|toggle` starts
and stops logging live (works with the HUD hidden). `rusthud plot --out
chart.svg LOG.csv|FOLDER...` draws frametime-over-time lines for one or more
logs (directories contribute their `*.csv` files), with a legend of average
and 1% low.

**Phase 6 (frame limiter + vsync):** `fps_limit=60,30,0` (or
`+`-separated) limits the frame rate in both the Vulkan present path and the
OpenGL swap hook, with `fps_limit_method=late` (present first, sleep after —
lowest latency, the default) or `early` (sleep before presenting). `rusthud ctl
fps_limit 45|off|next` changes or cycles the list live. `vsync=0..3`
(0 adaptive/FIFO_RELAXED, 1 off/IMMEDIATE, 2 mailbox, 3 on/FIFO) or
`vulkan_present_mode=IMMEDIATE_KHR|MAILBOX_KHR|FIFO_KHR|FIFO_RELAXED_KHR`
forces the Vulkan present mode when the surface supports it; `gl_vsync=-1..n`
overrides the game's `eglSwapInterval`.

**Phase 5 (OpenGL):** The Vulkan layer and the OpenGL shim
(`librusthud_gl.so`, `LD_PRELOAD`ed by `rusthud run`) both count frames into the
same ring and draw the same HUD: OpenGL via `eglSwapBuffers` /
`eglSwapBuffersWithDamageKHR` / `glXSwapBuffers` hooks (including the
`eglGetProcAddress`/`glXGetProcAddress` lookups some renderers use) and a
GLSL 330 core quad over the backbuffer, restoring the game's GL state
afterwards. `rusthud ctl` works for both APIs. 32-bit builds are not there yet.

**Phase 3 (system metrics):** The Vulkan layer counts presented
frames into a lock-free shared-memory ring and draws a HUD into the presented
image: FPS, average, 1% / 0.1% low, frame time, a live frametime graph and —
when enabled — CPU load/temperature/frequency, GPU load/temperature/power/fan/
clocks/VRAM (NVIDIA via `nvidia-smi`, AMD/Intel via `sysfs`), RAM/swap, disk
usage and I/O, and network throughput. `rusthud metrics [--json] [--watch]`
prints the same system metrics from a terminal. The
HUD is rendered on the CPU into a small RGBA canvas (`rusthud-overlay`) and
shown as one blended, premultiplied quad, so the driver-facing code stays tiny.
The `rusthud` CLI reads the ring and reports the same numbers from a terminal.

HUD options recognised so far (config file or `RUSTHUD_CONFIG=key,key=value`):
`preset=0..4` (0 off, 1 FPS only, 2 FPS + frametime graph, 3 extended with
CPU/GPU/RAM, 4 detailed), `position=top-left|top-right|middle-left|middle-right|bottom-left|bottom-right|top-center|bottom-center`,
`font_size=N`, `alpha=0..1`, `background_alpha=0..1`, `margin=px`,
`hud_compact`, `font_file=/path.ttf`, `no_display`, `hud=0`,
`frametime=0` (hides the graph), and system metric flags `cpu_load`
(or `cpu`), `cpu_temp`, `cpu_mhz`, `gpu_load` (or `gpu`), `gpu_temp`,
`gpu_power`, `gpu_fan`, `gpu_clock`, `gpu_name`, `ram`, `swap`, `disk`,
`io_read`/`io_write`, `network`, or `full` for the common set — explicit keys
override the preset, `key=0` turns a metric off. System metrics are sampled
once a second. Frame pacing: `fps_limit=60,30,0`, `fps_limit_method=late|early`,
`vsync=0..3`, `vulkan_present_mode=...`, `gl_vsync=-1..n`; logging:
`output_folder=DIR`, `output_file=name.csv`, `log_interval=ms`,
`log_duration=seconds`, `autostart_log=seconds`, `log_versioning`; colours
and layout keys above; keybind options above. (Inside
`RUSTHUD_CONFIG`, which separates options with commas, use `+` inside lists:
`RUSTHUD_CONFIG="fps_limit=30+60+0"`; in a config file commas are fine.)

Config precedence (later wins, missing files skipped, a broken file is reported
and ignored): `/usr/share/rusthud/rusthud.conf` → `~/.config/rusthud/rusthud.conf`
→ `~/.config/rusthud/wine-<app>.conf` → `~/.config/rusthud/<app>.conf` →
`RUSTHUD_CONFIG` → `RUSTHUD_CONFIGFILE`. `rusthud config --layered` prints the
merged result for a process.

While a game runs, `rusthud ctl` talks to its control socket
(`$XDG_RUNTIME_DIR/rusthud/control-<pid>.sock`, last-used process when `--pid` is
omitted): `rusthud ctl status`, `hud on|off|toggle`, `preset 0-4`, `next`,
`prev`, `position bottom-right`, `reload`, `fps_limit 45|off|next`,
`vsync off|on|mailbox|adaptive`, `gl_vsync 0`, `log on|off|toggle`,
`position next`, `panel on|off|toggle`, `set <key> <value>` (any colour,
layout or metric option, e.g. `rusthud ctl set fps_color #ff5555`),
`style` (full style dump) and `geometry`. Preset changes keep the configured
position/size/style. `rusthud editor [--config FILE]` opens the settings
window.

## Build and install (per user, no root)

```bash
./scripts/install-dev.sh
```

This builds the workspace and installs:

- `~/.local/share/rusthud/libvulkan_rusthud.so` — the 64-bit Vulkan implicit layer
- `~/.local/share/rusthud/librusthud_gl.so` — the 64-bit OpenGL shim
- `~/.local/share/vulkan/implicit_layer.d/rusthud.x86_64.json` — its manifest
- `~/.local/bin/rusthud` — the CLI
- with `rustup target add i686-unknown-linux-gnu` and 32-bit libc present:
  `~/.local/share/rusthud/lib32/{libvulkan_rusthud.so,librusthud_gl.so}` and
  `rusthud.x86.json` (32-bit manifest)

A distro package recipe is in `packaging/PKGBUILD` (`rusthud-git`, builds from
source with cargo; installs to `/usr/lib/rusthud` and
`/usr/share/vulkan/implicit_layer.d`). An annotated example config is
`data/rusthud.conf.example`.

The layer is enabled when `RUSTHUD=1` is set (and disabled by
`RUSTHUD_DISABLE=1`). Vulkan applications pick it up automatically from the
environment; no launch options are needed.

## Steam: native games and Proton games

Steam itself decides the runtime: a game that ships a Linux build is started
natively (unless Properties → Compatibility forces a Proton), and a
Windows-only game is run through the compatibility tool selected in
**Settings → Compatibility → Enable Steam Play for all other titles** (or the
per-game **Force the use of a specific Steam Play compatibility tool**).
`rusthud %command%` (or `rusthud run -- %command%`) in a game's launch options
works for both cases without changes: it sets `RUSTHUD=1` (Vulkan layer) and
preloads the OpenGL shim through `$LIB` (`lib/` for 64-bit, `lib32/` for
32-bit processes), so a native 64-bit game, a native 32-bit game and Steam's
Proton wrapper (which spawns 64- and 32-bit Wine processes) all pick the right
library. For Vulkan-only games `RUSTHUD=1 %command%` alone is enough.

## Proton, Wine and Steam (tested matrix)

- **Vulkan games under Proton (Steam / Heroic / umu)**: nothing to do beyond
  `RUSTHUD=1`. The implicit layer is loaded inside the Steam Linux Runtime
  container and works with DXVK/vkd3d presenting through Wine's Vulkan. Because
  pressure-vessel gives the game a private `/run/user`, the frame ring is
  written to the shared `~/.cache/rusthud/fps-<pid>.bin` in containers; the
  host `rusthud stats`, `rusthud ctl`, the editor and Omarchy Remote read it
  from there.
- **OpenGL games under Proton/Wine**: Wine's `winex11` loads `libGL` with
  `dlopen` and resolves `glXGetProcAddressARB` from that handle, which bypasses
  ordinary `LD_PRELOAD` interposition. The OpenGL shim therefore also
  interposes `dlsym` and redirects the GLX/EGL entry points; start the game
  with `LD_PRELOAD=~/.local/share/rusthud/librusthud_gl.so RUSTHUD=1
  %command%` (or `rusthud %command%`, which also works for native Linux
  games and for Steam's Proton launch wrapper: the shim is preloaded through
  glibc's `$LIB` token so 64-bit and 32-bit processes each load the right
  `lib/` (or `lib64/`) and `lib32/` copy).
- Tested so far: DOOM 3 (Heroic, Proton-CachyOS, OpenGL 64-bit): counted at
  ~144 FPS, HUD with colours/outline/rounded corners drawn, `rusthud ctl`
  (preset, log on/off, CSV with system columns + summary) and the summary
  worked. Wolfenstein II: The New Colossus (Steam, Proton Experimental, Vulkan
  64-bit, fullscreen 3440x1440): HUD drawn, FPS counted, `rusthud ctl
  fps_limit 60` held 60.0 FPS and `fps_limit off` returned to ~787 FPS, HUD
  toggle worked. BioShock Infinite (32-bit, Steam) did not start under the
  current Steam setup (exits before its window, no rusthud involvement); eFootball
  and the remaining titles are untested so far.

## Use

```bash
# Run something with the layer enabled:
rusthud run -- mpv --vo=gpu --gpu-api=vulkan video.mkv
# or set RUSTHUD=1 in the environment (e.g. Steam launch options: rusthud %command%)

# In another terminal:
rusthud stats                 # once, for the newest ring
rusthud watch --interval 500  # keep printing
rusthud stats --json          # machine-readable (for Omarchy Remote etc.)
rusthud metrics               # CPU/GPU/RAM/disk/network once (--watch, --json)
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
| `crates/metrics` | CPU/GPU/RAM/swap/disk/network/process collectors (proc, sysfs, `nvidia-smi`) with pure text parsers |
| `crates/overlay` | software canvas (premultiplied RGBA), font rasteriser (ab_glyph), HUD layout + frametime graph + system lines |
| `crates/control` | HUD control state, layered config loader and the per-process control socket (`rusthud ctl`) |
| `crates/log` | CSV frame logger (interval/duration/autostart/versioning) and CSV parser |
| `crates/plot` | SVG frametime charts from one or more logs (`rusthud plot`) |
| `crates/editor` | `rusthud-editor` settings window (egui): live HUD preview, colours, layout, metrics, Save / Save + apply |
| `crates/vk-layer` | `libvulkan_rusthud.so`: Vulkan implicit layer — present counter + HUD quad into the swapchain |
| `crates/gl-shim` | `librusthud_gl.so`: `LD_PRELOAD` shim for OpenGL/EGL/GLX — frame counter + HUD quad |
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
- The present path does no allocation for the counting path: the ring mapping
  is created once on the first present. Rings and control sockets of exited
  processes are removed when a new game starts (checked via `kill(pid, 0)`). The HUD canvas is rebuilt at most every
  200 ms and uploaded once per rebuild; presents in between only submit the
  quad. The HUD's command pool is created lazily on the first present with the
  queue family of the queue actually presenting (creating it with an arbitrary
  family or before the queue is known crashed the NVIDIA driver with a queue
  family mismatch).
- The HUD's render pass uses `loadOp = LOAD` and starts/ends in
  `PRESENT_SRC_KHR`, so the game's pixels stay and the presentation engine sees
  the layout it expects. The overlay is skipped if any required function is
  missing on the device (`RUSTHUD_LOG=1` says which).

## Roadmap

See [docs/PLAN.md](docs/PLAN.md): phase 2 (Vulkan overlay drawing), phase 3
(system metrics), phase 4 (config/preset/keys/control socket), phase 5
(OpenGL shim + 32-bit), phase 6 (FPS limit + vsync), phase 7 (CSV log +
plotter), then packaging and 1.0.

## License

MIT
