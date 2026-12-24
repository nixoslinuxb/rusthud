//! Software overlay: a tiny premultiplied-alpha RGBA canvas, a text renderer
//! on top of `ab_glyph`, and the HUD that turns live frame statistics into a
//! picture. The Vulkan layer (and later the OpenGL shim) only has to show the
//! canvas as one textured quad, which keeps the driver-facing code small and
//! the drawing code testable without a GPU.

use ab_glyph::{Font, FontArc, PxScale, ScaleFont};
use rusthud_config::Config;
use rusthud_core::{stats_from_frames, FrameStats};
use rusthud_metrics::Metrics;
use std::collections::VecDeque;
use std::path::PathBuf;

pub const FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/LiberationMono-Regular.ttf",
    "/usr/share/fonts/local/JetBrainsMono-Regular.ttf",
];

/// RGBA8, premultiplied alpha, row-major, origin top-left.
#[derive(Debug, Clone)]
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Canvas {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0; (width as usize) * (height as usize) * 4],
        }
    }

    pub fn clear(&mut self, r: u8, g: u8, b: u8, a: u8) {
        let premul = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
        let color = [premul(r), premul(g), premul(b), a];
        for pixel in self.pixels.chunks_exact_mut(4) {
            pixel.copy_from_slice(&color);
        }
    }

    #[inline]
    fn blend_pixel(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8, coverage: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || coverage <= 0.0 {
            return;
        }
        let alpha = coverage.clamp(0.0, 1.0);
        let inv = 1.0 - alpha;
        let index = ((y as u32 * self.width + x as u32) * 4) as usize;
        let dst = &mut self.pixels[index..index + 4];
        let src = [r as f32 * alpha, g as f32 * alpha, b as f32 * alpha, 255.0 * alpha];
        for channel in 0..4 {
            dst[channel] = (src[channel] + dst[channel] as f32 * inv).round().clamp(0.0, 255.0) as u8;
        }
    }

    /// Fills a rectangle with straight-alpha colour.
    pub fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [u8; 4]) {
        if w <= 0.0 || h <= 0.0 || color[3] == 0 {
            return;
        }
        let x0 = x.round() as i32;
        let y0 = y.round() as i32;
        let x1 = (x + w).round() as i32;
        let y1 = (y + h).round() as i32;
        let coverage = color[3] as f32 / 255.0;
        for py in y0..y1 {
            for px in x0..x1 {
                // Source-over with a full-coverage pixel of `color`.
                if px < 0 || py < 0 || px >= self.width as i32 || py >= self.height as i32 {
                    continue;
                }
                let index = ((py as u32 * self.width + px as u32) * 4) as usize;
                let dst = &mut self.pixels[index..index + 4];
                let src = [color[0] as f32 * coverage, color[1] as f32 * coverage, color[2] as f32 * coverage, 255.0 * coverage];
                let inv = 1.0 - coverage;
                for channel in 0..4 {
                    dst[channel] = (src[channel] + dst[channel] as f32 * inv).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    /// 1-pixel-wide line (Bresenham with alpha blending), for graphs/outlines.
    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 4]) {
        let (mut x0, mut y0, x1, y1) = (
            x0.round() as i32,
            y0.round() as i32,
            x1.round() as i32,
            y1.round() as i32,
        );
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let alpha = color[3] as f32 / 255.0;
        loop {
            self.blend_pixel(x0, y0, color[0], color[1], color[2], alpha);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn log(type_name: &str, msg: &str) {
        if std::env::var_os("RUSTHUD_LOG").is_some() {
            eprintln!("rusthud[{type_name}]: {msg}");
        }
    }
}

/// A loaded font ready to rasterise glyphs at any pixel size.
#[derive(Clone)]
pub struct HudFont {
    font: FontArc,
}

impl HudFont {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        FontArc::try_from_vec(bytes.to_vec())
            .map(|font| Self { font })
            .map_err(|e| format!("invalid font: {e}"))
    }

    /// Loads the first usable font: config's `font_file`, an embedded/fallback
    /// list, or `None` when nothing is available (HUD then shows bars only).
    pub fn discover(config: &Config) -> Option<(Self, PathBuf)> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(path) = config.get("font_file") {
            candidates.push(PathBuf::from(path));
        }
        for candidate in FONT_CANDIDATES {
            candidates.push(PathBuf::from(candidate));
        }
        if let Some(home) = std::env::var_os("HOME") {
            let home = PathBuf::from(home);
            for name in ["JetBrainsMonoNerdFont-Regular.ttf", "JetBrainsMono-Regular.ttf", "DejaVuSansMono.ttf"] {
                candidates.push(home.join(".local/share/fonts").join(name));
                candidates.push(home.join(".fonts").join(name));
            }
        }
        for path in candidates {
            if let Ok(bytes) = std::fs::read(&path) {
                if let Ok(font) = Self::load(&bytes) {
                    return Some((font, path));
                }
            }
        }
        None
    }

    /// Width in pixels of `text` at `size_px`.
    pub fn text_width(&self, text: &str, size_px: f32) -> f32 {
        let scaled = self.font.as_scaled(PxScale::from(size_px));
        text.chars()
            .map(|ch| scaled.h_advance(scaled.glyph_id(ch)))
            .sum()
    }

    /// Line height in pixels at `size_px`.
    pub fn line_height(&self, size_px: f32) -> f32 {
        let scaled = self.font.as_scaled(PxScale::from(size_px));
        scaled.ascent() - scaled.descent() + scaled.line_gap()
    }

    /// Draws `text` with its baseline at `(x, baseline_y)`. The canvas is
    /// premultiplied, so coverage is folded into the colour before blending.
    pub fn draw_text(
        &self,
        canvas: &mut Canvas,
        text: &str,
        x: f32,
        baseline_y: f32,
        size_px: f32,
        color: [u8; 4],
    ) -> f32 {
        let scaled = self.font.as_scaled(PxScale::from(size_px));
        let mut pen_x = x;
        for ch in text.chars() {
            let glyph_id = scaled.glyph_id(ch);
            if let Some(glyph) = self.font.outline_glyph(scaled.scaled_glyph(ch)) {
                let bounds = glyph.px_bounds();
                let gx0 = pen_x + bounds.min.x;
                let gy0 = baseline_y + bounds.min.y;
                glyph.draw(|gx, gy, coverage| {
                    let px = gx0 as i32 + gx as i32;
                    let py = gy0 as i32 + gy as i32;
                    canvas.blend_pixel(px, py, color[0], color[1], color[2], coverage * color[3] as f32 / 255.0);
                });
            }
            pen_x += scaled.h_advance(glyph_id);
        }
        pen_x - x
    }
}

/// What the HUD shows, parsed from a rusthud config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudPosition {
    TopLeft,
    TopRight,
    MiddleLeft,
    MiddleRight,
    BottomLeft,
    BottomRight,
    TopCenter,
    BottomCenter,
}

impl HudPosition {
    pub fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or("top-left").trim().to_ascii_lowercase().as_str() {
            "top-right" => Self::TopRight,
            "middle-left" | "center-left" => Self::MiddleLeft,
            "middle-right" | "center-right" => Self::MiddleRight,
            "bottom-left" => Self::BottomLeft,
            "bottom-right" => Self::BottomRight,
            "top-center" => Self::TopCenter,
            "bottom-center" => Self::BottomCenter,
            _ => Self::TopLeft,
        }
    }
}

/// The options the HUD understands; unknown keys are ignored. Text-metric keys
/// follow the well-known overlay config names (`cpu_temp`, `gpu_load`, `ram`,
/// `gpu_clock`, ...) and `full` turns on the common set at once.
#[derive(Debug, Clone)]
pub struct HudOptions {
    pub enabled: bool,
    pub position: HudPosition,
    pub font_size: f32,
    pub alpha: f32,
    pub background_alpha: f32,
    pub text_color: [u8; 4],
    pub accent: [u8; 4],
    pub margin: f32,
    pub graph: bool,
    pub compact: bool,
    // System metrics (phase 3)
    pub cpu_load: bool,
    pub cpu_temp: bool,
    pub cpu_mhz: bool,
    pub gpu_load: bool,
    pub gpu_temp: bool,
    pub gpu_power: bool,
    pub gpu_fan: bool,
    pub gpu_clock: bool,
    pub gpu_name: bool,
    pub ram: bool,
    pub swap: bool,
    pub disk_io: bool,
    pub disk_space: bool,
    pub network: bool,
}

impl Default for HudOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            position: HudPosition::TopLeft,
            font_size: 16.0,
            alpha: 1.0,
            background_alpha: 0.55,
            text_color: [245, 245, 245, 255],
            accent: [170, 215, 130, 255],
            margin: 8.0,
            graph: true,
            compact: false,
            cpu_load: false,
            cpu_temp: false,
            cpu_mhz: false,
            gpu_load: false,
            gpu_temp: false,
            gpu_power: false,
            gpu_fan: false,
            gpu_clock: false,
            gpu_name: false,
            ram: false,
            swap: false,
            disk_io: false,
            disk_space: false,
            network: false,
        }
    }
}

/// Presets 0-4, from off to everything:
/// 0 off, 1 FPS only (compact), 2 FPS + frametime graph, 3 extended
/// (graph + CPU/GPU/RAM core metrics), 4 detailed (all metric groups on).
pub fn apply_preset(options: &mut HudOptions, preset: i64) {
    options.compact = false;
    options.graph = true;
    options.cpu_load = false;
    options.cpu_temp = false;
    options.cpu_mhz = false;
    options.gpu_load = false;
    options.gpu_temp = false;
    options.gpu_power = false;
    options.gpu_fan = false;
    options.gpu_clock = false;
    options.gpu_name = false;
    options.ram = false;
    options.swap = false;
    options.disk_io = false;
    options.disk_space = false;
    options.network = false;
    match preset {
        0 => {
            options.enabled = false;
            options.graph = false;
        }
        1 => {
            options.enabled = true;
            options.compact = true;
            options.graph = false;
        }
        2 => {
            options.enabled = true;
        }
        3 => {
            options.enabled = true;
            options.cpu_load = true;
            options.cpu_temp = true;
            options.gpu_load = true;
            options.gpu_temp = true;
            options.gpu_power = true;
            options.ram = true;
        }
        _ => {
            options.enabled = true;
            options.cpu_load = true;
            options.cpu_temp = true;
            options.cpu_mhz = true;
            options.gpu_load = true;
            options.gpu_temp = true;
            options.gpu_power = true;
            options.gpu_fan = true;
            options.gpu_clock = true;
            options.ram = true;
            options.swap = true;
            options.disk_io = true;
            options.disk_space = true;
            options.network = true;
        }
    }
}

impl HudOptions {
    pub fn from_config(config: &Config) -> Self {
        let mut options = Self::default();
        let preset = config.integer("preset").unwrap_or(2).clamp(0, 4);
        apply_preset(&mut options, preset);
        if config.flag("no_display") || config.explicitly_false("hud") {
            options.enabled = false;
        }
        options.position = HudPosition::parse(config.get("position"));
        if let Some(size) = config.number("font_size") {
            options.font_size = (size as f32).clamp(8.0, 96.0);
        }
        if let Some(alpha) = config.number("alpha") {
            options.alpha = (alpha as f32).clamp(0.0, 1.0);
        }
        if let Some(bg) = config.number("background_alpha") {
            options.background_alpha = (bg as f32).clamp(0.0, 1.0);
        }
        if let Some(margin) = config.number("margin") {
            options.margin = (margin as f32).clamp(0.0, 200.0);
        }
        if config.explicitly_false("frametime") {
            options.graph = false;
        }
        if config.flag("hud_compact") {
            options.compact = true;
        }
        // Explicit metric keys override what the preset chose; a key with a
        // falsy value turns that metric off.
        let toggle = |key: &str, field: &mut bool| {
            if config.flag(key) {
                *field = true;
            } else if config.explicitly_false(key) {
                *field = false;
            }
        };
        let cpu_toggle = |a: &str, b: &str, field: &mut bool| {
            if config.flag(a) || config.flag(b) {
                *field = true;
            } else if config.explicitly_false(a) || config.explicitly_false(b) {
                *field = false;
            }
        };
        cpu_toggle("cpu_load", "cpu", &mut options.cpu_load);
        toggle("cpu_temp", &mut options.cpu_temp);
        toggle("cpu_mhz", &mut options.cpu_mhz);
        cpu_toggle("gpu_load", "gpu", &mut options.gpu_load);
        toggle("gpu_temp", &mut options.gpu_temp);
        toggle("gpu_power", &mut options.gpu_power);
        toggle("gpu_fan", &mut options.gpu_fan);
        toggle("gpu_clock", &mut options.gpu_clock);
        toggle("gpu_mem_clock", &mut options.gpu_clock);
        toggle("gpu_name", &mut options.gpu_name);
        toggle("ram", &mut options.ram);
        toggle("swap", &mut options.swap);
        toggle("io_read", &mut options.disk_io);
        toggle("io_write", &mut options.disk_io);
        toggle("disk", &mut options.disk_space);
        toggle("network", &mut options.network);
        if config.flag("full") || config.flag("system") {
            options.enabled = true;
            options.cpu_load = true;
            options.cpu_temp = true;
            options.cpu_mhz = true;
            options.gpu_load = true;
            options.gpu_temp = true;
            options.gpu_power = true;
            options.gpu_fan = true;
            options.gpu_clock = true;
            options.ram = true;
        }
        options
    }

    /// True when any system metric line should be drawn.
    pub fn has_system(&self) -> bool {
        self.cpu_load || self.cpu_temp || self.cpu_mhz || self.gpu_load || self.gpu_temp
            || self.gpu_power || self.gpu_fan || self.gpu_clock || self.gpu_name || self.ram
            || self.swap || self.disk_io || self.disk_space || self.network
    }
}

/// Builds the HUD picture for one moment of frame statistics.
///
/// `history` is the recent run of frame timestamps (monotonic ns, oldest
/// first) and is used for the frametime graph; `stats` is the computed summary
/// for the same window.
pub struct HudRenderer {
    pub options: HudOptions,
    pub font: Option<HudFont>,
    history: VecDeque<u64>,
    history_limit: usize,
    canvas: Option<Canvas>,
    last_size: (f32, bool, Vec<String>),
    system_lines: Vec<String>,
}

impl HudRenderer {
    pub fn new(options: HudOptions, font: Option<HudFont>) -> Self {
        Self {
            options,
            font,
            history: VecDeque::new(),
            history_limit: 160,
            canvas: None,
            last_size: (0.0, false, Vec::new()),
            system_lines: Vec::new(),
        }
    }

    /// Formats the enabled system metrics into HUD lines (also used by the
    /// daemon/tests). Lines with no data are left out.
    pub fn format_system_lines(options: &HudOptions, metrics: &Metrics) -> Vec<String> {
        let mut lines = Vec::new();
        let mut cpu = String::from("CPU");
        let mut has_cpu = false;
        if options.cpu_load {
            cpu.push_str(&format!(" {:.0}%", metrics.cpu.percent));
            has_cpu = true;
        }
        if options.cpu_mhz {
            if let Some(mhz) = metrics.cpu.freq_mhz {
                cpu.push_str(&format!(" {:.1}GHz", mhz / 1000.0));
                has_cpu = true;
            }
        }
        if options.cpu_temp {
            if let Some(temp) = metrics.cpu.temp {
                cpu.push_str(&format!(" {:.0}°C", temp));
                has_cpu = true;
            }
        }
        if options.cpu_load && !options.compact {
            cpu.push_str(&format!("  load {:.2}", metrics.cpu.load[0]));
        }
        if has_cpu {
            lines.push(cpu);
        }
        let mut gpu = String::from("GPU");
        let mut has_gpu = false;
        if options.gpu_name && !metrics.gpu.name.is_empty() {
            gpu = format!("GPU {}", metrics.gpu.name);
            has_gpu = true;
        }
        if options.gpu_load {
            if let Some(pct) = metrics.gpu.percent {
                gpu.push_str(&format!(" {:.0}%", pct));
                has_gpu = true;
            }
        }
        if options.gpu_temp {
            if let Some(temp) = metrics.gpu.temp {
                gpu.push_str(&format!(" {:.0}°C", temp));
                has_gpu = true;
            }
        }
        if options.gpu_power {
            if let Some(power) = metrics.gpu.power_w {
                gpu.push_str(&format!(" {:.0}W", power));
                has_gpu = true;
            }
        }
        if options.gpu_fan {
            if let Some(fan) = metrics.gpu.fan_percent {
                gpu.push_str(&format!(" fan {:.0}%", fan));
                has_gpu = true;
            }
        }
        if options.gpu_clock {
            if let Some(clock) = metrics.gpu.core_clock_mhz {
                gpu.push_str(&format!(" {:.0}MHz", clock));
                has_gpu = true;
            }
            if !options.compact {
                if let Some(mem) = metrics.gpu.mem_clock_mhz {
                    gpu.push_str(&format!("/{:.0}", mem));
                }
                if let (Some(used), Some(total)) = (metrics.gpu.vram_used_mb, metrics.gpu.vram_total_mb) {
                    gpu.push_str(&format!(" vram {:.1}/{:.1}G", used / 1024.0, total / 1024.0));
                }
            }
        } else if options.gpu_load && !options.compact {
            if let (Some(used), Some(total)) = (metrics.gpu.vram_used_mb, metrics.gpu.vram_total_mb) {
                gpu.push_str(&format!("  vram {:.1}/{:.1}G", used / 1024.0, total / 1024.0));
            }
        }
        if has_gpu {
            lines.push(gpu);
        }
        let mut mem = String::from("RAM");
        let mut has_mem = false;
        if options.ram {
            mem.push_str(&format!(
                " {:.0}% {:.1}/{:.1}G",
                metrics.ram.percent,
                metrics.ram.used_mb / 1024.0,
                metrics.ram.total_mb / 1024.0
            ));
            has_mem = true;
        }
        if options.swap && metrics.ram.swap_total_mb > 0.0 {
            mem.push_str(&format!("  SWAP {:.0}%", metrics.ram.swap_percent));
            has_mem = true;
        }
        if options.disk_space {
            mem.push_str(&format!("  DISK {:.0}%", metrics.disk.percent));
            has_mem = true;
        }
        if has_mem {
            lines.push(mem);
        }
        let mut io = String::new();
        if options.disk_io {
            io.push_str(&format!(
                "IO R {:.1} W {:.1} MiB/s",
                metrics.disk.read_mib_s, metrics.disk.write_mib_s
            ));
        }
        if options.network {
            if !io.is_empty() {
                io.push_str("  ");
            }
            io.push_str(&format!(
                "NET ↓ {:.0} ↑ {:.0} KiB/s",
                metrics.net.rx_kib_s, metrics.net.tx_kib_s
            ));
        }
        if !io.is_empty() {
            lines.push(io);
        }
        lines
    }

    /// Discovers and attaches the system font (for layers that did not pass
    /// one to `new`).
    pub fn set_font_discovered(&mut self) {
        if self.font.is_none() {
            if let Some((font, _path)) = HudFont::discover(&Config::empty()) {
                self.font = Some(font);
            }
        }
    }

    /// Updates the system metric lines shown under the frame statistics.
    pub fn set_system_lines(&mut self, lines: Vec<String>) {
        self.system_lines = lines;
    }

    /// Adds one present timestamp and returns the stats over the last second.
    pub fn push_frame(&mut self, ts_ns: u64) -> Option<FrameStats> {
        self.history.push_back(ts_ns);
        while self.history.len() > self.history_limit {
            self.history.pop_front();
        }
        let frames: Vec<u64> = self.history.iter().copied().collect();
        stats_from_frames(&frames, 1.0)
    }

    fn font_size(&self) -> f32 {
        if self.options.compact { self.options.font_size * 0.85 } else { self.options.font_size }
    }

    /// Renders into the canvas (creating/resizing it as needed) and returns it.
    pub fn draw(&mut self, stats: Option<&FrameStats>) -> &Canvas {
        let size = self.font_size();
        let graph_height: f32 = if self.options.graph { (size * 2.2).round() } else { 0.0 };
        let line_height = self
            .font
            .as_ref()
            .map(|f| f.line_height(size))
            .unwrap_or(size * 1.3);
        let pad = (size * 0.5).round();
        let text_lines: f32 = if self.options.compact { 1.0 } else { 2.0 };
        let system_lines = self.system_lines.clone();
        let system_count = system_lines.len() as f32;
        let height = (pad * 2.0
            + line_height * (text_lines + system_count)
            + graph_height
            + 4.0)
            .ceil() as u32;
        // Width: enough for the lines at the configured size, measured for
        // representative samples so it does not jump every frame.
        let sample = if self.options.compact {
            "FPS 100.0  1% 99.9".to_string()
        } else {
            "FPS 100.0  avg 100.0  1% 99.9".to_string()
        };
        let mut text_width = self
            .font
            .as_ref()
            .map(|f| f.text_width(&sample, size))
            .unwrap_or(size * 24.0);
        if let Some(font) = &self.font {
            for line in &system_lines {
                text_width = text_width.max(font.text_width(line, size * 0.85));
            }
        } else {
            text_width = text_width.max(size * 24.0);
        }
        let width = (text_width + pad * 2.0).ceil() as u32;
        let width = width.max(120);

        let need_new = match &self.canvas {
            Some(canvas) => canvas.width != width || canvas.height != height,
            None => true,
        };
        if need_new || self.last_size != (size, self.options.compact, system_lines.clone()) {
            self.canvas = Some(Canvas::new(width, height));
            self.last_size = (size, self.options.compact, system_lines.clone());
        }
        let canvas = self.canvas.as_mut().expect("canvas exists");
        let alpha = self.options.alpha;
        let bg_alpha = (self.options.background_alpha * alpha * 255.0).round() as u8;
        let text = self.options.text_color;
        let accent = self.options.accent;
        let text_alpha = (text[3] as f32 * alpha).round() as u8;
        let accent_alpha = (accent[3] as f32 * alpha).round() as u8;
        let text_color = [text[0], text[1], text[2], text_alpha];
        let accent_color = [accent[0], accent[1], accent[2], accent_alpha];

        canvas.clear(0, 0, 0, 0);
        if bg_alpha > 0 {
            canvas.fill_rect(0.0, 0.0, width as f32, height as f32, [12, 14, 16, bg_alpha]);
        }

        let (fps, avg, low1, frame_ms): (f32, f32, f32, f32) = match stats {
            Some(s) => (s.fps as f32, s.avg_fps as f32, s.low1_fps as f32, s.frametime_ms as f32),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let line1 = if self.options.compact {
            format!("FPS {:.1}  1% {:.1}", fps, low1)
        } else {
            format!("FPS {:.1}  avg {:.1}  1% {:.1}", fps, avg, low1)
        };
        let line2 = format!("frame {:.2} ms  0.1% {:.1}", frame_ms, stats.map(|s| s.low01_fps as f32).unwrap_or(0.0));

        let baseline1 = pad + line_height * 0.78;
        if let Some(font) = &self.font {
            font.draw_text(canvas, &line1, pad, baseline1, size, text_color);
            if !self.options.compact {
                font.draw_text(canvas, &line2, pad, baseline1 + line_height, size * 0.85, text_color);
            }
        } else {
            // No font: draw the frame as a small bar so the HUD still shows life.
            let bar = ((fps / 120.0).clamp(0.0, 1.0) * (width as f32 - pad * 2.0)).max(2.0);
            canvas.fill_rect(pad, pad, bar, line_height * 0.6, accent_color);
        }

        // System metric lines under the frame statistics.
        if let Some(font) = &self.font {
            let mut baseline = baseline1 + if self.options.compact { line_height } else { line_height * 2.0 };
            for line in &system_lines {
                font.draw_text(canvas, line, pad, baseline, size * 0.85, text_color);
                baseline += line_height;
            }
        }

        if self.options.graph && graph_height > 0.0 {
            let graph_top = pad * 2.0 + line_height * (text_lines + system_count) + 2.0;
            let graph_left = pad;
            let graph_right = width as f32 - pad;
            let graph_bottom = graph_top + graph_height - 2.0;
            // Graph area background
            canvas.fill_rect(graph_left, graph_top, graph_right - graph_left, graph_height - 2.0, [255, 255, 255, 26]);
            let frames: Vec<u64> = self.history.iter().copied().collect();
            if frames.len() >= 2 {
                // Use the newest `history_limit` intervals; scale the y axis to
                // the worst frametime (at least 25 ms so 60 fps sits low).
                let mut deltas: Vec<f32> = frames
                    .windows(2)
                    .map(|pair| pair[1].saturating_sub(pair[0]) as f32 / 1e6)
                    .collect();
                let count = deltas.len();
                let max_ms = deltas.iter().cloned().fold(25.0f32, f32::max);
                let step = (graph_right - graph_left) / (self.history_limit.max(1) as f32);
                let offset = graph_right - step * count as f32;
                let mut previous: Option<(f32, f32)> = None;
                for (index, ms) in deltas.drain(..).enumerate() {
                    let x = offset + step * index as f32;
                    let y = graph_bottom - (ms / max_ms).clamp(0.0, 1.0) * (graph_height - 4.0);
                    if let Some((px, py)) = previous {
                        canvas.line(px, py, x, y, accent_color);
                    }
                    previous = Some((x, y));
                }
            }
        }
        canvas
    }

    pub fn canvas(&self) -> Option<&Canvas> {
        self.canvas.as_ref()
    }
}

/// Where the HUD rectangle lands inside a framebuffer of `extent`, given the
/// canvas size and the configured corner/centre position.
pub fn place(
    position: HudPosition,
    extent: (u32, u32),
    canvas: (u32, u32),
    margin: f32,
) -> (i32, i32) {
    let (sw, sh) = (extent.0 as f32, extent.1 as f32);
    let (cw, ch) = (canvas.0 as f32, canvas.1 as f32);
    let left = margin;
    let right = sw - cw - margin;
    let center_x = (sw - cw) / 2.0;
    let top = margin;
    let bottom = sh - ch - margin;
    let center_y = (sh - ch) / 2.0;
    let (x, y) = match position {
        HudPosition::TopLeft => (left, top),
        HudPosition::TopRight => (right, top),
        HudPosition::MiddleLeft => (left, center_y),
        HudPosition::MiddleRight => (right, center_y),
        HudPosition::BottomLeft => (left, bottom),
        HudPosition::BottomRight => (right, bottom),
        HudPosition::TopCenter => (center_x, top),
        HudPosition::BottomCenter => (center_x, bottom),
    };
    (x.round() as i32, y.round() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_fill_and_alpha() {
        let mut canvas = Canvas::new(8, 8);
        canvas.clear(0, 0, 0, 0);
        canvas.fill_rect(1.0, 2.0, 3.0, 2.0, [255, 0, 0, 255]);
        let pixel = |canvas: &Canvas, x: u32, y: u32| {
            let i = ((y * 8 + x) * 4) as usize;
            [canvas.pixels[i], canvas.pixels[i + 1], canvas.pixels[i + 2], canvas.pixels[i + 3]]
        };
        assert_eq!(pixel(&canvas, 1, 2), [255, 0, 0, 255]);
        assert_eq!(pixel(&canvas, 3, 3), [255, 0, 0, 255]);
        assert_eq!(pixel(&canvas, 4, 2), [0, 0, 0, 0]);
        assert_eq!(pixel(&canvas, 1, 1), [0, 0, 0, 0]);
        // half-transparent red over transparent stays premultiplied
        canvas.fill_rect(5.0, 0.0, 1.0, 1.0, [255, 0, 0, 128]);
        assert_eq!(pixel(&canvas, 5, 0), [128, 0, 0, 128]);
    }

    fn test_font() -> Option<HudFont> {
        let path = FONT_CANDIDATES.iter().find_map(|p| {
            let path = std::path::Path::new(p);
            if path.is_file() {
                Some(path.to_path_buf())
            } else {
                None
            }
        })?;
        HudFont::load(&std::fs::read(path).ok()?).ok()
    }

    #[test]
    fn text_draws_something_inside_canvas() {
        let Some(font) = test_font() else {
            return; // no system font: nothing to verify here
        };
        let mut canvas = Canvas::new(120, 32);
        canvas.clear(0, 0, 0, 0);
        let width = font.draw_text(&mut canvas, "60.0", 4.0, 24.0, 20.0, [255, 255, 255, 255]);
        assert!(width > 10.0);
        let lit = canvas.pixels.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(lit > 50, "expected glyph pixels, got {lit}");
    }

    #[test]
    fn placement_corners() {
        let extent = (1920, 1080);
        let canvas = (200, 100);
        assert_eq!(place(HudPosition::TopLeft, extent, canvas, 8.0), (8, 8));
        assert_eq!(place(HudPosition::TopRight, extent, canvas, 8.0), (1712, 8));
        assert_eq!(place(HudPosition::BottomLeft, extent, canvas, 8.0), (8, 972));
        assert_eq!(place(HudPosition::BottomRight, extent, canvas, 8.0), (1712, 972));
        assert_eq!(place(HudPosition::TopCenter, extent, canvas, 8.0), (860, 8));
        assert_eq!(place(HudPosition::MiddleLeft, extent, canvas, 8.0), (8, 490));
    }

    #[test]
    fn hud_renders_fps_text_and_history() {
        let Some(font) = test_font() else {
            return;
        };
        let options = HudOptions::default();
        let mut hud = HudRenderer::new(options, Some(font));
        let mut t = 0u64;
        let mut stats = None;
        for _ in 0..60 {
            t += 16_666_667;
            stats = hud.push_frame(t);
        }
        let stats = stats.expect("stats after 60 frames");
        assert!((stats.fps - 60.0).abs() < 0.5, "fps={}", stats.fps);
        let canvas = hud.draw(Some(&stats));
        assert!(canvas.width >= 120);
        assert!(canvas.height > 20);
        // Background was filled with something non-transparent.
        assert!(canvas.pixels.chunks_exact(4).any(|p| p[3] > 0));
    }

    #[test]
    fn system_lines_from_metrics() {
        use rusthud_metrics::*;
        let metrics = Metrics {
            cpu: CpuMetrics { percent: 12.4, per_core: vec![10.0], temp: Some(57.4), freq_mhz: Some(3900.0), load: [0.5, 0.4, 0.3] },
            gpu: GpuMetrics { name: "RTX 3070".into(), percent: Some(47.0), temp: Some(32.0),
                vram_used_mb: Some(719.0), vram_total_mb: Some(8192.0), power_w: Some(21.95),
                power_limit_w: Some(220.0), fan_percent: Some(35.0), core_clock_mhz: Some(300.0),
                mem_clock_mhz: Some(405.0) },
            ram: MemoryMetrics { total_mb: 31942.0, used_mb: 6400.0, percent: 20.0, swap_total_mb: 0.0, swap_used_mb: 0.0, swap_percent: 0.0 },
            disk: DiskMetrics { percent: 55.0, used_gb: 900.0, total_gb: 1800.0, temp: Some(41.0), read_mib_s: 1.5, write_mib_s: 0.5 },
            net: NetMetrics { rx_kib_s: 120.0, tx_kib_s: 8.0 },
            process: None,
            fps: None,
        };
        let config = Config::parse("cpu_load\ncpu_temp\ncpu_mhz\ngpu_load\ngpu_temp\ngpu_power\ngpu_fan\ngpu_clock\nram\ndisk\nnetwork\n").unwrap();
        let options = HudOptions::from_config(&config);
        let lines = HudRenderer::format_system_lines(&options, &metrics);
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(lines[0].starts_with("CPU 12% 3.9GHz 57°C"), "{}", lines[0]);
        assert!(lines[1].starts_with("GPU 47% 32°C 22W fan 35% 300MHz"), "{}", lines[1]);
        assert!(lines[2].starts_with("RAM 20% 6.2/31.2G"), "{}", lines[2]);
        assert!(lines[2].contains("DISK 55%") && lines[3].contains("NET"), "{} / {}", lines[2], lines[3]);
        // Disabled options produce no lines.
        let empty = HudRenderer::format_system_lines(&HudOptions::default(), &metrics);
        assert!(empty.is_empty(), "{empty:?}");
        // `full` enables the common set.
        let full = HudOptions::from_config(&Config::parse("full\n").unwrap());
        assert!(full.has_system() && full.cpu_load && full.gpu_load && full.ram && full.gpu_clock);
    }

    #[test]
    fn hud_draws_system_lines_and_grows() {
        let Some(font) = test_font() else {
            return;
        };
        let options = HudOptions::from_config(&Config::parse("full\n").unwrap());
        let mut hud = HudRenderer::new(options, Some(font));
        let height_before = hud.draw(None).height;
        hud.set_system_lines(vec!["CPU 12% 3.9GHz 57°C".into(), "GPU 47% 32°C 22W".into()]);
        let canvas = hud.draw(None);
        assert!(canvas.height >= height_before + 20, "{} vs {}", canvas.height, height_before);
    }

    #[test]
    fn presets() {
        let mut o = HudOptions::default();
        apply_preset(&mut o, 0);
        assert!(!o.enabled && !o.has_system());
        apply_preset(&mut o, 1);
        assert!(o.enabled && o.compact && !o.graph && !o.has_system());
        apply_preset(&mut o, 2);
        assert!(o.enabled && !o.compact && o.graph && !o.has_system());
        apply_preset(&mut o, 3);
        assert!(o.enabled && o.cpu_load && o.gpu_load && o.ram && !o.disk_io);
        apply_preset(&mut o, 4);
        assert!(o.enabled && o.cpu_mhz && o.gpu_fan && o.disk_io && o.network);
        // preset from config, explicit keys override it
        let config = Config::parse("preset=3\nnetwork\ncpu_temp=0\n").unwrap();
        let options = HudOptions::from_config(&config);
        assert!(options.cpu_load && options.gpu_load && options.network);
        assert!(!options.cpu_temp);
        assert!(!options.disk_io);
        let off = HudOptions::from_config(&Config::parse("preset=0\n").unwrap());
        assert!(!off.enabled);
    }

    #[test]
    fn options_from_config() {
        let config = Config::parse(
            "position=bottom-right\nfont_size=20\nalpha=0.8\nbackground_alpha=0.3\nhud_compact\n",
        )
        .unwrap();
        let options = HudOptions::from_config(&config);
        assert_eq!(options.position, HudPosition::BottomRight);
        assert_eq!(options.font_size, 20.0);
        assert!((options.alpha - 0.8).abs() < 1e-6);
        assert!((options.background_alpha - 0.3).abs() < 1e-6);
        assert!(options.compact);
        assert!(options.enabled);

        let hidden = Config::parse("no_display\n").unwrap();
        assert!(!HudOptions::from_config(&hidden).enabled);
        let preset0 = Config::parse("preset=0\n").unwrap();
        assert!(!HudOptions::from_config(&preset0).enabled);
    }

    #[test]
    fn compact_hud_is_one_line() {
        let Some(font) = test_font() else {
            return;
        };
        let mut compact = HudOptions::default();
        compact.compact = true;
        let normal_height = HudRenderer::new(HudOptions::default(), None).draw(None).height;
        let mut compact_hud = HudRenderer::new(compact, Some(font));
        let compact_height = compact_hud.draw(None).height;
        assert!(compact_height < normal_height, "{compact_height} vs {normal_height}");
    }
}
