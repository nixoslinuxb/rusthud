//! rusthud editor: a small settings window (the role Goverlay plays for the
//! config-file overlays) for the HUD style, colours, metrics and layout.
//!
//! It edits `~/.config/rusthud/rusthud.conf` (or `--config PATH`), shows a
//! live preview rendered by the same code the in-game HUD uses
//! (`rusthud-overlay`), and can push a reload to the running game through its
//! control socket (`rusthud ctl reload`).

use eframe::egui;
use rusthud_config::Config;
use rusthud_metrics::{Collector, Metrics};
use rusthud_overlay::{apply_preset, HudFont, HudOptions, HudPosition, HudRenderer};
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn default_config_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("rusthud").join("rusthud.conf")
}

fn config_path() -> PathBuf {
    let args: Vec<String> = std::env::args().collect();
    let mut index = 1;
    while index < args.len() {
        if args[index] == "--config" {
            if let Some(path) = args.get(index + 1) {
                return PathBuf::from(path);
            }
        }
        index += 1;
    }
    default_config_path()
}

struct Preview {
    texture: Option<egui::TextureHandle>,
    size: (u32, u32),
}

struct EditorApp {
    path: PathBuf,
    options: HudOptions,
    preset: i64,
    text: String,
    font_bytes: Option<Vec<u8>>,
    font_size_cache: (u32, Vec<u8>),
    preview: Preview,
    metrics: Option<Metrics>,
    collector: Collector,
    last_sample: Instant,
    status: String,
    /// Extra keys from the existing file (logging, fps_limit, ...) kept intact.
    extra_lines: Vec<String>,
    show_grid: bool,
    preview_scale: f32,
}

impl EditorApp {
    fn new(path: PathBuf) -> Self {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let config = Config::parse(&text).unwrap_or_else(|_| Config::empty());
        let preset = config.integer("preset").unwrap_or(2).clamp(0, 4);
        let options = HudOptions::from_config(&config);
        let managed = managed_keys();
        let extra_lines: Vec<String> = text
            .lines()
            .filter(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    return false;
                }
                let key = trimmed.split('=').next().unwrap_or("").trim();
                let base = key.split('_').next().unwrap_or(key);
                !managed.iter().any(|m| *m == key || *m == base)
            })
            .map(str::to_string)
            .collect();
        let mut app = Self {
            path,
            options,
            preset,
            text,
            font_bytes: None,
            font_size_cache: (0, Vec::new()),
            preview: Preview { texture: None, size: (0, 0) },
            metrics: None,
            collector: Collector::new(),
            last_sample: Instant::now() - Duration::from_secs(5),
            status: "Edit settings; Save writes the config file.".into(),
            extra_lines,
            show_grid: true,
            preview_scale: 1.0,
        };
        app.load_font();
        app
    }

    fn load_font(&mut self) {
        let config = Config::parse(&self.text).unwrap_or_else(|_| Config::empty());
        if let Some((_, path)) = HudFont::discover(&config) {
            if let Ok(bytes) = std::fs::read(path) {
                self.font_bytes = Some(bytes);
            }
        }
    }

    fn font(&self) -> Option<HudFont> {
        self.font_bytes.as_ref().and_then(|b| HudFont::load(b).ok())
    }

    fn save(&mut self) {
        let mut body = self.options.to_config_text(self.preset);
        if !self.extra_lines.is_empty() {
            body.push_str("\n# kept from the previous config\n");
            for line in &self.extra_lines {
                body.push_str(line);
                body.push('\n');
            }
        }
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&self.path, &body) {
            Ok(()) => {
                self.text = body;
                self.status = format!("Saved {}", self.path.display());
            }
            Err(error) => self.status = format!("Cannot write {}: {error}", self.path.display()),
        }
    }

    fn apply_live(&mut self) {
        match rusthud_control::send_to_running("reload") {
            Ok(reply) => self.status = format!("Reloaded running game: {}", reply.lines().next().unwrap_or("")),
            Err(error) => self.status = format!("No running game answered: {error}"),
        }
    }

    fn update_preview(&mut self, ctx: &egui::Context, stats: Option<&rusthud_core::FrameStats>) {
        let Some(font) = self.font() else {
            return;
        };
        let mut renderer = HudRenderer::new(self.options.clone(), Some(font));
        // Feed a representative frame history so the graph is not empty.
        let mut ts = 1_000_000_000u64;
        let mut last = None;
        let frame_ns = (1e9 / stats.map(|s| s.fps.max(1.0)).unwrap_or(60.0)) as u64;
        for _ in 0..120 {
            ts += frame_ns;
            last = renderer.push_frame(ts);
        }
        let combined = stats.cloned().or(last);
        if let Some(metrics) = &self.metrics {
            let lines = HudRenderer::format_system_lines(&self.options, metrics);
            renderer.set_system_lines(lines);
        } else {
            renderer.set_system_lines(vec!["CPU ...".into(), "GPU ...".into(), "RAM ...".into()]);
        }
        let canvas = renderer.draw(combined.as_ref());
        let size = [canvas.width as usize, canvas.height as usize];
        let image = egui::ColorImage::from_rgba_unmultiplied(size, &canvas.pixels);
        self.preview.size = (canvas.width, canvas.height);
        match &mut self.preview.texture {
            Some(handle) => handle.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.preview.texture = Some(ctx.load_texture("hud-preview", image, egui::TextureOptions::LINEAR));
            }
        }
    }
}

/// Keys the editor owns in the file; anything else is preserved.
fn managed_keys() -> Vec<&'static str> {
    vec![
        "preset", "position", "font_size", "alpha", "background_alpha", "margin", "offset_x", "offset_y",
        "round_corners", "corner_radius", "text_outline", "text_outline_thickness", "hud_compact",
        "frametime", "text_color", "fps_color", "frametime_color", "cpu_color", "gpu_color", "ram_color",
        "io_color", "background_color", "outline_color", "graph_color", "accent", "cpu", "gpu", "cpu_load",
        "cpu_temp", "cpu_mhz", "gpu_load", "gpu_temp", "gpu_power", "gpu_fan", "gpu_clock", "gpu_name",
        "ram", "swap", "io_read", "io_write", "disk", "network", "compact",
    ]
}

fn color_edit(ui: &mut egui::Ui, label: &str, color: &mut [u8; 4]) {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut rgb = egui::Color32::from_rgb(color[0], color[1], color[2]);
        if egui::color_picker::color_edit_button_srgba(ui, &mut rgb, egui::color_picker::Alpha::OnlyBlend).changed() {
            color[0] = rgb.r();
            color[1] = rgb.g();
            color[2] = rgb.b();
        }
        ui.label(format!("#{:02x}{:02x}{:02x}", color[0], color[1], color[2]));
    });
}

fn metrics_ui(ui: &mut egui::Ui, options: &mut HudOptions) {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        for (label, key) in [
            ("CPU", "cpu"), ("GPU", "gpu"), ("RAM", "ram"), ("SWAP", "swap"),
            ("DISK", "disk"), ("IO", "io"), ("NET", "net"),
        ] {
            let mut on = match key {
                "cpu" => options.cpu_load || options.cpu_temp || options.cpu_mhz,
                "gpu" => options.gpu_load || options.gpu_temp || options.gpu_power || options.gpu_fan || options.gpu_clock,
                "ram" => options.ram,
                "swap" => options.swap,
                "disk" => options.disk_space,
                "io" => options.disk_io,
                "net" => options.network,
                _ => false,
            };
            if ui.checkbox(&mut on, label).changed() {
                changed = true;
                match key {
                    "cpu" => { options.cpu_load = on; options.cpu_temp = on; options.cpu_mhz = on; }
                    "gpu" => {
                        options.gpu_load = on; options.gpu_temp = on; options.gpu_power = on;
                        options.gpu_fan = on; options.gpu_clock = on;
                    }
                    "ram" => options.ram = on,
                    "swap" => options.swap = on,
                    "disk" => options.disk_space = on,
                    "io" => options.disk_io = on,
                    "net" => options.network = on,
                    _ => {}
                }
            }
        }
    });
    ui.add_space(4.0);
    ui.label("Fine-grained:");
    ui.horizontal_wrapped(|ui| {
        let mut flags: Vec<(&str, &mut bool)> = vec![
            ("cpu_load", &mut options.cpu_load), ("cpu_temp", &mut options.cpu_temp),
            ("cpu_mhz", &mut options.cpu_mhz), ("gpu_load", &mut options.gpu_load),
            ("gpu_temp", &mut options.gpu_temp), ("gpu_power", &mut options.gpu_power),
            ("gpu_fan", &mut options.gpu_fan), ("gpu_clock", &mut options.gpu_clock),
            ("gpu_name", &mut options.gpu_name), ("ram", &mut options.ram),
            ("swap", &mut options.swap), ("disk", &mut options.disk_space),
            ("io", &mut options.disk_io), ("network", &mut options.network),
        ];
        for (label, value) in flags.drain(..) {
            changed |= ui.checkbox(value, label).changed();
        }
    });
    if changed {
        apply_preset(&mut options.clone(), -1);
    }
}

impl eframe::App for EditorApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        ctx.request_repaint_after(Duration::from_millis(250));
        if self.last_sample.elapsed() >= Duration::from_secs(1) {
            self.last_sample = Instant::now();
            self.metrics = Some(self.collector.sample(None));
        }
        let stats = rusthud_core::FrameStats {
            fps: 60.0, avg_fps: 60.0, low1_fps: 58.2, low01_fps: 56.9, frametime_ms: 16.67,
            samples: 60, newest_ns: 0, span_ms: 1000.0,
        };
        let live = rusthud_core::read_newest_stats();
        let stats = live.unwrap_or(stats);
        self.update_preview(ctx, Some(&stats));

        egui::SidePanel::left("settings").resizable(true).default_width(360.0).show(ctx, |ui| {
            ui.heading("rusthud");
            ui.label(self.path.display().to_string());
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::CollapsingHeader::new("Preset and visibility").default_open(true).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for n in 0..=4 {
                            if ui.selectable_label(self.preset == n, match n {
                                0 => "0 off", 1 => "1 fps", 2 => "2 graph", 3 => "3 sys", _ => "4 full",
                            }).clicked() {
                                self.preset = n;
                                apply_preset(&mut self.options, n);
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Preset");
                        ui.add(egui::Slider::new(&mut self.preset, 0..=4));
                        if ui.button("Apply").clicked() {
                            apply_preset(&mut self.options, self.preset);
                        }
                    });
                    ui.checkbox(&mut self.options.enabled, "HUD visible");
                });
                egui::CollapsingHeader::new("Position and size").default_open(true).show(ui, |ui| {
                    egui::ComboBox::from_label("Position")
                        .selected_text(self.options.position.as_str())
                        .show_ui(ui, |ui| {
                            for p in [
                                HudPosition::TopLeft, HudPosition::TopCenter, HudPosition::TopRight,
                                HudPosition::MiddleLeft, HudPosition::MiddleRight,
                                HudPosition::BottomLeft, HudPosition::BottomCenter, HudPosition::BottomRight,
                            ] {
                                ui.selectable_value(&mut self.options.position, p, p.as_str());
                            }
                        });
                    ui.add(egui::Slider::new(&mut self.options.margin, 0.0..=100.0).text("margin"));
                    ui.add(egui::Slider::new(&mut self.options.offset_x, -400.0..=400.0).text("offset x"));
                    ui.add(egui::Slider::new(&mut self.options.offset_y, -400.0..=400.0).text("offset y"));
                    ui.add(egui::Slider::new(&mut self.options.font_size, 8.0..=48.0).text("font size"));
                    ui.add(egui::Slider::new(&mut self.options.alpha, 0.0..=1.0).text("alpha"));
                    ui.add(egui::Slider::new(&mut self.options.background_alpha, 0.0..=1.0).text("background alpha"));
                    ui.checkbox(&mut self.options.compact, "compact (one line)");
                    ui.checkbox(&mut self.options.graph, "frametime graph");
                    ui.checkbox(&mut self.options.round_corners, "rounded corners");
                    if self.options.round_corners {
                        ui.add(egui::Slider::new(&mut self.options.corner_radius, 0.0..=40.0).text("corner radius (0 = auto)"));
                    }
                });
                egui::CollapsingHeader::new("Colours").default_open(true).show(ui, |ui| {
                    color_edit(ui, "Text", &mut self.options.text_color);
                    color_edit(ui, "FPS", &mut self.options.fps_color);
                    color_edit(ui, "Frametime", &mut self.options.frametime_color);
                    color_edit(ui, "CPU", &mut self.options.cpu_color);
                    color_edit(ui, "GPU", &mut self.options.gpu_color);
                    color_edit(ui, "RAM", &mut self.options.ram_color);
                    color_edit(ui, "IO / NET", &mut self.options.io_color);
                    color_edit(ui, "Graph", &mut self.options.accent);
                    color_edit(ui, "Background", &mut self.options.background_color);
                    color_edit(ui, "Outline", &mut self.options.outline_color);
                    ui.horizontal(|ui| {
                        if ui.button("Reset colours").clicked() {
                            let d = HudOptions::default();
                            self.options.text_color = d.text_color;
                            self.options.fps_color = d.fps_color;
                            self.options.frametime_color = d.frametime_color;
                            self.options.cpu_color = d.cpu_color;
                            self.options.gpu_color = d.gpu_color;
                            self.options.ram_color = d.ram_color;
                            self.options.io_color = d.io_color;
                            self.options.accent = d.accent;
                            self.options.background_color = d.background_color;
                            self.options.outline_color = d.outline_color;
                        }
                        if ui.button("Match text colour").clicked() {
                            self.options.fps_color = self.options.text_color;
                            self.options.frametime_color = self.options.text_color;
                        }
                    });
                });
                egui::CollapsingHeader::new("Text outline").default_open(true).show(ui, |ui| {
                    ui.checkbox(&mut self.options.text_outline, "text outline");
                    if self.options.text_outline {
                        ui.add(egui::Slider::new(&mut self.options.text_outline_thickness, 1..=4).text("thickness"));
                    }
                });
                egui::CollapsingHeader::new("System metrics").default_open(true).show(ui, |ui| {
                    metrics_ui(ui, &mut self.options);
                });
            });
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Save").clicked() {
                    self.save();
                }
                if ui.button("Save + apply").clicked() {
                    self.save();
                    self.apply_live();
                }
                if ui.button("Reload file").clicked() {
                    *self = EditorApp::new(self.path.clone());
                }
            });
            ui.label(&self.status);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Preview");
                ui.add(egui::Slider::new(&mut self.preview_scale, 0.5..=2.0).text("scale"));
                ui.checkbox(&mut self.show_grid, "grid");
            });
            let available = ui.available_size();
            let (rect, _) = ui.allocate_exact_size(available, egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(40, 46, 54));
            if self.show_grid {
                let step = 40.0;
                let mut x = rect.left();
                while x < rect.right() {
                    painter.line_segment([egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())], egui::Stroke::new(1.0_f32, egui::Color32::from_gray(62)));
                    x += step;
                }
                let mut y = rect.top();
                while y < rect.bottom() {
                    painter.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], egui::Stroke::new(1.0_f32, egui::Color32::from_gray(62)));
                    y += step;
                }
            }
            if let Some(texture) = &self.preview.texture {
                let (cw, ch) = self.preview.size;
                if cw > 0 && ch > 0 {
                    let scale = self.preview_scale;
                    let w = cw as f32 * scale;
                    let h = ch as f32 * scale;
                    let (px, py) = rusthud_overlay::place_hud(
                        self.options.position,
                        (rect.width() as u32, rect.height() as u32),
                        (w as u32, h as u32),
                        self.options.margin * scale,
                        self.options.offset_x * scale,
                        self.options.offset_y * scale,
                    );
                    let target = egui::Rect::from_min_size(egui::pos2(rect.left() + px as f32, rect.top() + py as f32), egui::vec2(w, h));
                    painter.image(texture.id(), target, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                }
            }
            ui.label(format!("HUD canvas {}x{}", self.preview.size.0, self.preview.size.1));
        });
    }
}

fn main() -> eframe::Result<()> {
    let path = config_path();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1080.0, 720.0])
            .with_min_inner_size([720.0, 480.0])
            .with_title("rusthud editor"),
        ..Default::default()
    };
    eframe::run_native(
        "rusthud editor",
        options,
        Box::new(move |_cc| Box::new(EditorApp::new(path))),
    )
}
