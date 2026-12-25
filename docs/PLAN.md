# rusthud — full MangoHud-equivalent, in Rust

Goal: replace MangoHud with a Rust implementation covering its complete
player-facing feature set: overlay drawing, all metrics, FPS limit, vsync /
present mode, presets, keybinds, CSV logging, control socket, 32/64-bit,
Proton/Wine.

## Workspace

```
crates/core       frame-time ring (seqlock shm), stats (FPS, 1%/0.1% low), config-independent maths   [done]
crates/config     config parser/model shared by HUD, logging, limits                                   [done: parser]
crates/vk-layer   cdylib: Vulkan implicit layer, present hook + HUD quad                                [done: counting + HUD]
crates/gl-shim    cdylib: LD_PRELOAD EGL/GLX/OpenGL hook + HUD quad                                     [done: 64-bit]
crates/overlay    software canvas, font rasteriser (ab_glyph), text, lines, HUD, frametime graph       [done: HUD + colours/layout]
crates/editor     egui settings window (live HUD preview, Save / Save + apply)                       [done]
crates/metrics    CPU/GPU(nvidia-smi+sysfs)/RAM/swap/disk/net/process collectors                      [done: core metrics]
crates/control    HUD control state, layered config, control socket + ctl, logger handle                 [done]
crates/daemon     rusthudd: central metrics/ring aggregator (also feeds Omarchy Remote)               [phase 3]
bin/rusthud       CLI/shim launcher: `rusthud run`, `rusthud stats`, `rusthud-ctl`, `rusthud-plot`     [started]
data/             example config, implicit-layer JSON, presets                                         [started]
```

## Phases

| Phase | Content | Output | Est. |
| --- | --- | --- | --- |
| 0 | workspace, CI, core ring/stats + tests, config parser | `cargo test` green | 3–4 d (done) |
| 1 | Vulkan layer: negotiate + present hook + shm ring; `rusthud run`; FPS via CLI | FPS for Vulkan apps (vkcube/mpv/Proton) | 4–6 d (done) |
| 2 | Overlay (Vulkan): draw list, font rasteriser/atlas, text, lines/bars/histogram, background/border/rounding, position/alpha/scale | visible HUD: FPS, frametime graph | 1.5–2 wk (done: FPS, avg, 1%/0.1% low, frame ms, frametime graph, position/alpha/font-size/compact) |
| 3 | metrics crate: CPU/cores/MHz/temp, RAM/swap, disk/net, NVML GPU (fan/power/clock/throttle), game process, battery/gamepad, MPRIS; `rusthudd` socket | all base metrics in HUD | 1 wk (done: CPU/GPU/RAM/disk/net/process in HUD + `rusthud metrics`; battery/gamepad/MPRIS/daemon pending) |
| 4 | config precedence, presets 0–4 + presets.conf, toggle keys, reload; evdev keys; `rusthud-ctl` | compatible config, full HUD control | 5–6 d (done: layered config, presets 0-4, `rusthud ctl` over Unix socket with toggle/preset/position/reload; custom presets.conf + evdev keys pending) |
| 5 | OpenGL/EGL/GLX shim, GL overlay drawing, i686 build, `--dlsym` | OpenGL games and 32-bit | 1–1.5 wk (done: 64- and 32-bit EGL/GLX shim with HUD; 32-bit tested with a surfaceless EGL program) |
| 6 | FPS limit + vsync: present mode override, early/late wait, limit list + cycling, `gl_vsync` | limit and vsync working | 4–6 d (done: fps_limit late/early in Vulkan+OpenGL, live cycling, vsync/vulkan_present_mode/gl_vsync) |
| 7 | CSV logging (interval/duration/autostart/versioning), summary percentiles, `rusthud-plot` | benchmark CSV + SVG | 3–4 d (done: `crates/log`, `crates/plot`, `rusthud plot`; upload to flightlessmango.com stays out of scope) |
| 8 | remaining metrics/options: colours/layout (`offset_x/y`, rounded corners, outline), keybinds (evdev reader), CSV system columns, settings editor (`rusthud-editor`, egui with live preview), `rusthud ctl set/style/geometry/panel` | ≥95% of MangoHud options | 1 wk (done: edition colours, layout, keybinds, CSV system columns, editor; `exec=`/`custom_text`/`horizontal`/glyph ranges/battery/gamepad/MPRIS remain) |
| 9 | packaging (PKGBUILD/AUR), release x86_64 + i686, Steam/Proton/Heroic test matrix, README/troubleshooting | 0.8→1.0 candidate | 1–1.5 wk (done: install script with 32-bit, `packaging/PKGBUILD`, example config, LICENSE; Proton Vulkan + Proton OpenGL verified with Wolfenstein II (Steam/Proton Experimental) and DOOM 3 (Heroic/Proton-CachyOS), dlsym interposition for Wine, container ring in ~/.cache/rusthud; AUR upload + release tarballs + more titles pending) |
| 10 | HDR/10-bit notes, EAC/BattlEye notes, gamescope note, performance profile, long play tests | **v1.0** | 1 wk |

## Option compatibility

- Same config shape as MangoHud.conf: `fps`, `frametime`, `cpu_temp`,
  `gpu_temp`, `position=top-right`, `font_size=24`, `preset=3`,
  `fps_limit=60`, `vsync`, `gl_vsync`, `vulkan_present_mode=...`,
  `output_folder=...`, `log_interval=...`, `custom_text=...`, `exec=...`,
  `blacklist=...`, `temp_fahrenheit`, `time`, `version`, `full`, ...
- Activation: `RUSTHUD=1` (env), `RUSTHUD_CONFIG` / `RUSTHUD_CONFIGFILE` /
  `RUSTHUD_PRESETSFILE` / `RUSTHUD_DISABLE=1`; wrapper `rusthud %command%`
  for OpenGL.
- Config precedence: env → `~/.config/rusthud/wine-<app>.conf` →
  `~/.config/rusthud/<app>.conf` → `~/.config/rusthud/rusthud.conf` →
  `/usr/share/rusthud/rusthud.conf`.

## Safety / performance

- Fail-open hooks; `catch_unwind` on the present path; no allocation/locking
  in hot paths; shared-memory files 0600 in 0700 dirs; size/version checks;
  anti-cheat note + blacklist + `RUSTHUD=0` off switch.

## Not in scope for v1.0

- FlightlessMango.com upload (third-party service)
- gamescope `mangoapp` equivalent (optional `rusthud-app` later)
- GOverlay compatibility (own CLI/TUI)
