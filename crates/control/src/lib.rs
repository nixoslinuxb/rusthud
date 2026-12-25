//! HUD control state shared by the Vulkan and OpenGL layers: the layered
//! config, the user's live toggles (visibility, preset, position, reload) and
//! the per-process Unix control socket `rusthud ctl` talks to.

pub mod keybinds;
use rusthud_config::Config;
use rusthud_log::Logger;
use rusthud_overlay::{HudFont, HudOptions};
use std::sync::{Arc, Mutex, OnceLock};

fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTHUD_LOG").is_some())
}

fn log(message: &str) {
    if log_enabled() {
        eprintln!("rusthud[ctl]: {message}");
    }
}

/// Frame-rate limiter settings (`fps_limit`, `fps_limit_method`).
#[derive(Debug, Clone)]
pub struct LimitSettings {
    /// The configured list, e.g. `[60, 30, 0]` (0 = unlimited).
    pub values: Vec<f64>,
    /// Index into `values` of the limit in effect.
    pub index: usize,
    /// `late` (sleep after a frame is shown, the default) or `early`.
    pub late: bool,
    /// The value before any limit was configured (config default is off).
    pub enabled: bool,
}

impl Default for LimitSettings {
    fn default() -> Self {
        Self { values: Vec::new(), index: 0, late: true, enabled: false }
    }
}

impl LimitSettings {
    pub fn parse(config: &Config) -> Self {
        let mut values = Vec::new();
        if let Some(raw) = config.get("fps_limit") {
            for part in raw.split([',', '+']) {
                if let Ok(value) = part.trim().parse::<f64>() {
                    if value.is_finite() && value >= 0.0 && value <= 1000.0 {
                        values.push(value);
                    }
                }
            }
        }
        let late = match config.get("fps_limit_method") {
            Some(v) if v.eq_ignore_ascii_case("early") => false,
            _ => true,
        };
        let enabled = !values.is_empty() && values[(0).min(values.len() - 1)] > 0.0;
        Self { values, index: 0, late, enabled }
    }

    /// Current limit in frames per second; 0 means unlimited.
    pub fn current(&self) -> f64 {
        if !self.enabled || self.values.is_empty() {
            0.0
        } else {
            self.values[self.index.min(self.values.len() - 1)]
        }
    }

    pub fn cycle(&mut self) {
        if self.values.is_empty() {
            return;
        }
        // "next": move through the list, wrapping; a 0 entry is "off".
        self.index = (self.index + 1) % self.values.len();
        self.enabled = true;
    }

    pub fn set(&mut self, value: f64) {
        if value <= 0.0 {
            self.enabled = false;
            return;
        }
        // Match an existing entry so cycling stays predictable; otherwise
        // replace the first entry.
        if let Some(position) = self.values.iter().position(|v| (*v - value).abs() < 0.01) {
            self.index = position;
        } else if self.values.is_empty() {
            self.values.push(value);
            self.index = 0;
        } else {
            self.values[0] = value;
            self.index = 0;
        }
        self.enabled = true;
    }
}

/// Live HUD state shared between the present path and the control socket.
pub struct Control {
    /// Bumped on every change so swapchains notice and re-read the options.
    pub version: u64,
    /// What the user toggled with the control socket; `None` follows config.
    pub visible: bool,
    pub preset: i64,
    /// Position/size/style from the config file, kept across presets.
    pub style: HudOptions,
    pub options: HudOptions,
    /// Frame-rate limit (Vulkan present path and OpenGL swap hook).
    pub limit: LimitSettings,
    /// `vsync` / `gl_vsync` for OpenGL (`eglSwapInterval`), None = untouched.
    pub gl_vsync: Option<i32>,
    /// `vulkan_present_mode` or `vsync` for Vulkan, None = the game's choice.
    pub vk_present_mode: Option<String>,
    /// `vsync` from the config as the Vulkan mapping when present_mode is not set.
    pub vk_vsync: Option<i64>,
    /// CSV frame logger (`output_folder`, `log_*` keys; toggled via `ctl log`).
    pub logger: Logger,
    /// Keyboard shortcuts (`toggle_hud=`, `toggle_preset=`, ...).
    pub keybinds: keybinds::Keybinds,
    /// Nav button state: reserved for the in-game settings panel.
    pub panel: bool,
}

impl Control {
    pub fn from_options(options: HudOptions, preset: i64) -> Self {
        let mut style = options.clone();
        style.enabled = true;
        style.cpu_load = false;
        style.cpu_temp = false;
        style.cpu_mhz = false;
        style.gpu_load = false;
        style.gpu_temp = false;
        style.gpu_power = false;
        style.gpu_fan = false;
        style.gpu_clock = false;
        style.gpu_name = false;
        style.ram = false;
        style.swap = false;
        style.disk_io = false;
        style.disk_space = false;
        style.network = false;
        Self {
            version: 1,
            visible: options.enabled,
            preset,
            style,
            options,
            limit: LimitSettings::default(),
            gl_vsync: None,
            vk_present_mode: None,
            vk_vsync: None,
            logger: Logger::with_config(None),
            keybinds: keybinds::Keybinds::default(),
            panel: false,
        }
    }

    /// Applies the limiter, vsync and logging keys from a parsed config.
    pub fn apply_runtime_config(&mut self, config: &Config) {
        self.keybinds = keybinds::Keybinds::from_config(config);
        self.limit = LimitSettings::parse(config);
        self.gl_vsync = config.integer("gl_vsync").map(|v| v as i32);
        self.vk_vsync = config.integer("vsync");
        self.vk_present_mode = config.get("vulkan_present_mode").map(|v| v.trim().to_ascii_uppercase());
        // Keep a running log untouched; otherwise adopt the new log settings.
        if !self.logger.is_active() {
            self.logger = Logger::from_config(config);
        }
    }

    /// The Vulkan present mode the layer should force, if any.
    pub fn vulkan_present_mode(&self) -> Option<&str> {
        if let Some(mode) = &self.vk_present_mode {
            return Some(mode.as_str());
        }
        // MangoHud's Vulkan mapping: 0 adaptive, 1 off (IMMEDIATE), 2 mailbox,
        // 3 on (FIFO).
        match self.vk_vsync {
            Some(0) => Some("FIFO_RELAXED_KHR"),
            Some(1) => Some("IMMEDIATE_KHR"),
            Some(2) => Some("MAILBOX_KHR"),
            Some(3) => Some("FIFO_KHR"),
            _ => None,
        }
    }

    /// The interval passed to `eglSwapInterval`, if overridden.
    pub fn gl_swap_interval(&self) -> Option<i32> {
        self.gl_vsync
    }

    pub fn apply_preset(&mut self, preset: i64) {
        let preset = preset.clamp(0, 4);
        let mut next = self.style.clone();
        rusthud_overlay::apply_preset(&mut next, preset);
        // Keep the visibility the user toggled holding.
        next.enabled = true;
        self.preset = preset;
        self.options = next;
        self.version += 1;
    }

    pub fn reload(&mut self, options: HudOptions, preset: i64) {
        let visible_was = self.visible;
        let enabled = options.enabled;
        let mut next = Control::from_options(options, preset);
        next.visible = visible_was && enabled;
        next.version = self.version + 1;
        // The limiter/vsync settings come from the reloaded config too.
        let (config, _) = load_layered_config();
        next.apply_runtime_config(&config);
        *self = next;
    }

    pub fn status(&self) -> String {
        format!(
            "visible={} preset={} position={:?} font_size={} enabled={} fps_limit={} method={} vsync={} log={} version={}",
            if self.visible { 1 } else { 0 },
            self.preset,
            self.options.position,
            self.options.font_size,
            if self.options.enabled { 1 } else { 0 },
            self.limit.current(),
            if self.limit.late { "late" } else { "early" },
            self.vulkan_present_mode().unwrap_or("game"),
            if self.logger.is_active() {
                format!("on:{}", self.logger.rows())
            } else {
                "off".to_string()
            },
            self.version,
        ) + &format!(
            " offset={},{} corners={} outline={} panel={} keys={}",
            self.options.offset_x,
            self.options.offset_y,
            if self.options.round_corners { 1 } else { 0 },
            if self.options.text_outline { 1 } else { 0 },
            if self.panel { 1 } else { 0 },
            self.keybinds.binds.len()
        )
    }
}

pub fn control_cell() -> &'static Mutex<Option<Arc<Mutex<Control>>>> {
    static CELL: OnceLock<Mutex<Option<Arc<Mutex<Control>>>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}

/// The process's control block, loaded (and the control socket started) the
/// first time any swapchain is created.
pub fn control_for_process() -> (Arc<Mutex<Control>>, Option<HudFont>) {
    static FONT: OnceLock<Option<HudFont>> = OnceLock::new();
    let mut cell = control_cell().lock().unwrap_or_else(|p| p.into_inner());
    if let Some(control) = cell.as_ref() {
        let font = FONT.get().cloned().flatten();
        return (control.clone(), font);
    }
    let (config, errors) = load_layered_config();
    for error in &errors {
        log(&format!("config: {error}"));
    }
    let options = HudOptions::from_config(&config);
    let preset = config.integer("preset").unwrap_or(2).clamp(0, 4);
    let font = match HudFont::discover(&config) {
        Some((font, path)) => {
            log(&format!("HUD font: {}", path.display()));
            Some(font)
        }
        None => {
            log("no HUD font found; drawing bars without text");
            None
        }
    };
    let _ = FONT.set(font.clone());
    let mut state = Control::from_options(options, preset);
    state.logger = Logger::from_config(&config);
    state.apply_runtime_config(&config);
    let control = Arc::new(Mutex::new(state));
    *cell = Some(control.clone());
    drop(cell);
    start_control_socket(control.clone());
    keybinds::start(control.clone());
    keybinds::start_global();
    (control, font)
}

pub fn app_name() -> Option<String> {
    if let Ok(comm) = std::fs::read_to_string("/proc/self/comm") {
        let name = comm.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
}

pub fn load_layered_config() -> (Config, Vec<String>) {
    let home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/"));
    let share = std::env::var_os("XDG_DATA_DIRS")
        .and_then(|v| v.to_string_lossy().split(':').next().map(std::path::PathBuf::from))
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/share"));
    let env_config = std::env::var("RUSTHUD_CONFIG").ok();
    let env_file = std::env::var_os("RUSTHUD_CONFIGFILE").map(std::path::PathBuf::from);
    let app = app_name();
    rusthud_config::load_layered(
        &home,
        &share,
        app.as_deref(),
        env_config.as_deref(),
        env_file.as_deref(),
    )
}

/// Serves simple text commands on a per-process Unix socket so `rusthud-ctl`
/// can toggle the HUD, switch presets or reload the config while playing.
/// The socket is disposable: when the process exits it becomes stale and
/// `rusthud-ctl` ignores sockets it cannot connect to.
pub fn start_control_socket(control: Arc<Mutex<Control>>) {
    let Some(dir) = rusthud_core::runtime_dirs().into_iter().next() else {
        return;
    };
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join(format!("control-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = match std::os::unix::net::UnixListener::bind(&path) {
        Ok(listener) => listener,
        Err(error) => {
            log(&format!("cannot listen on {}: {error}", path.display()));
            return;
        }
    };
    let _ = std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o600));
    rusthud_core::cleanup_stale(std::process::id());
    std::thread::Builder::new()
        .name("rusthud-ctl".into())
        .spawn(move || {
            use std::io::{BufRead, BufReader, Write};
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else {
                    continue;
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut reader = BufReader::new(match stream.try_clone() {
                    Ok(clone) => clone,
                    Err(_) => continue,
                });
                let mut line = String::new();
                if reader.read_line(&mut line).is_err() {
                    continue;
                }
                let reply = handle_control_command(&control, line.trim());
                let _ = writeln!(stream, "{reply}");
                let _ = stream.flush();
            }
        })
        .ok();
}

fn hex(color: [u8; 4]) -> String {
    format!("#{:02x}{:02x}{:02x}{:02x}", color[0], color[1], color[2], color[3])
}

fn geometry_line(control: &Control) -> String {
    let o = &control.options;
    format!(
        "position={} margin={} offset_x={} offset_y={} font_size={} compact={} graph={}",
        o.position.as_str(),
        o.margin,
        o.offset_x,
        o.offset_y,
        o.font_size,
        if o.compact { 1 } else { 0 },
        if o.graph { 1 } else { 0 }
    )
}

/// Applies one `set <key> <value>` style command (used by the settings panel
/// and scripts). Returns an error message for unknown keys or bad values.
fn set_style_value(control: &mut Control, key: &str, value: &str) -> Result<(), String> {
    use rusthud_overlay::{parse_color, HudPosition};
    let number = |value: &str| -> Result<f32, String> {
        value.parse::<f32>().map_err(|_| format!("{key} needs a number")).and_then(|v| {
            if v.is_finite() { Ok(v) } else { Err(format!("{key} needs a finite number")) }
        })
    };
    let color = |value: &str| -> Result<[u8; 4], String> {
        parse_color(value).ok_or_else(|| format!("{key} needs #RRGGBB or #RRGGBBAA"))
    };
    let flag = |value: &str| -> Result<bool, String> {
        match value.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(format!("{key} needs on/off")),
        }
    };
    let target = &mut control.options;
    match key {
        "position" => {
            let position = HudPosition::parse(Some(value));
            target.position = position;
            control.style.position = position;
        }
        "font_size" => target.font_size = number(value)?.clamp(8.0, 96.0),
        "alpha" => target.alpha = number(value)?.clamp(0.0, 1.0),
        "background_alpha" => target.background_alpha = number(value)?.clamp(0.0, 1.0),
        "margin" => target.margin = number(value)?.clamp(0.0, 200.0),
        "offset_x" => target.offset_x = number(value)?.clamp(-10000.0, 10000.0),
        "offset_y" => target.offset_y = number(value)?.clamp(-10000.0, 10000.0),
        "round_corners" => target.round_corners = flag(value)?,
        "corner_radius" => target.corner_radius = number(value)?.clamp(0.0, 500.0),
        "text_outline" => target.text_outline = flag(value)?,
        "text_outline_thickness" => target.text_outline_thickness = number(value)?.clamp(1.0, 6.0) as u32,
        "compact" => target.compact = flag(value)?,
        "graph" => target.graph = flag(value)?,
        "text_color" => target.text_color = color(value)?,
        "fps_color" => target.fps_color = color(value)?,
        "frametime_color" => target.frametime_color = color(value)?,
        "cpu_color" => target.cpu_color = color(value)?,
        "gpu_color" => target.gpu_color = color(value)?,
        "ram_color" => target.ram_color = color(value)?,
        "io_color" => target.io_color = color(value)?,
        "background_color" => target.background_color = color(value)?,
        "outline_color" => target.outline_color = color(value)?,
        "accent" | "graph_color" => target.accent = color(value)?,
        "cpu_load" => target.cpu_load = flag(value)?,
        "cpu_temp" => target.cpu_temp = flag(value)?,
        "cpu_mhz" => target.cpu_mhz = flag(value)?,
        "gpu_load" => target.gpu_load = flag(value)?,
        "gpu_temp" => target.gpu_temp = flag(value)?,
        "gpu_power" => target.gpu_power = flag(value)?,
        "gpu_fan" => target.gpu_fan = flag(value)?,
        "gpu_clock" => target.gpu_clock = flag(value)?,
        "gpu_name" => target.gpu_name = flag(value)?,
        "ram" => target.ram = flag(value)?,
        "swap" => target.swap = flag(value)?,
        "disk_io" => target.disk_io = flag(value)?,
        "disk_space" => target.disk_space = flag(value)?,
        "network" => target.network = flag(value)?,
        _ => return Err(format!("unknown style key {key:?}")),
    }
    Ok(())
}

/// Sends one command to the most recently active game's control socket and
/// returns its reply (used by the editor and by Omarchy Remote).
pub fn send_to_running(command: &str) -> Result<String, String> {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    let mut found: Vec<(std::time::SystemTime, std::path::PathBuf)> = Vec::new();
    for dir in rusthud_core::runtime_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("control-") && name.ends_with(".sock") {
                if let Ok(modified) = entry.metadata().and_then(|m| m.modified()) {
                    found.push((modified, entry.path()));
                }
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    let mut last_error = String::from("no control socket found");
    for (_, path) in found {
        let mut stream = match UnixStream::connect(&path) {
            Ok(stream) => stream,
            Err(error) => {
                last_error = error.to_string();
                continue;
            }
        };
        if stream.write_all(format!("{command}\n").as_bytes()).is_err() {
            continue;
        }
        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        let mut reply = String::new();
        let _ = BufReader::new(&stream).read_line(&mut reply);
        let reply = reply.trim().to_string();
        if !reply.is_empty() {
            return Ok(reply);
        }
    }
    Err(last_error)
}

pub fn handle_control_command(control: &Arc<Mutex<Control>>, line: &str) -> String {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.is_empty() {
        return "error: empty command".into();
    }
    let Ok(mut control) = control.lock() else {
        return "error: control locked".into();
    };
    match (words[0], words.get(1).copied()) {
        ("status", _) => format!("ok {}", control.status()),
        ("hud", Some("on")) => {
            control.visible = true;
            control.options.enabled = true;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("hud", Some("off")) => {
            control.visible = false;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("hud", Some("toggle")) => {
            control.visible = !control.visible;
            if control.visible {
                control.options.enabled = true;
            }
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("preset", Some(value)) => match value.parse::<i64>() {
            Ok(n) if (0..=4).contains(&n) => {
                control.apply_preset(n);
                format!("ok {}", control.status())
            }
            _ => "error: preset must be 0-4".into(),
        },
        ("preset", None) => format!("ok {}", control.status()),
        ("next", _) | ("next_preset", _) => {
            let next = (control.preset + 1).rem_euclid(5);
            control.apply_preset(next);
            format!("ok {}", control.status())
        }
        ("prev", _) | ("prev_preset", _) => {
            let prev = (control.preset - 1).rem_euclid(5);
            control.apply_preset(prev);
            format!("ok {}", control.status())
        }
        ("position", Some("next")) | ("next_position", _) => {
            let next = control.options.position.next();
            control.options.position = next;
            control.style.position = next;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("position", Some(value)) => {
            control.options.position = rusthud_overlay::HudPosition::parse(Some(value));
            control.style.position = control.options.position;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("geometry", _) | ("layout", _) => format!("ok {}", geometry_line(&control)),
        ("panel", Some("on")) => {
            control.panel = true;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("panel", Some("off")) => {
            control.panel = false;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("panel", Some("toggle")) => {
            control.panel = !control.panel;
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("panel", _) => format!("ok panel={}", if control.panel { 1 } else { 0 }),
        ("set", Some(_)) if words.len() >= 3 => {
            let key = words[1];
            let value = words[2..].join(" ");
            match set_style_value(&mut control, key, &value) {
                Ok(()) => {
                    control.version += 1;
                    format!("ok {}", control.status())
                }
                Err(error) => format!("error: {error}"),
            }
        }
        ("style", _) => {
            let o = &control.options;
            format!(
                "ok preset={} position={} font_size={} alpha={} background_alpha={} margin={} offset_x={} offset_y={} round_corners={} corner_radius={} text_outline={} outline_thickness={} compact={} graph={} text_color={} fps_color={} frametime_color={} cpu_color={} gpu_color={} ram_color={} io_color={} background_color={} outline_color={} accent={}",
                control.preset,
                o.position.as_str(),
                o.font_size,
                o.alpha,
                o.background_alpha,
                o.margin,
                o.offset_x,
                o.offset_y,
                if o.round_corners { 1 } else { 0 },
                o.corner_radius,
                if o.text_outline { 1 } else { 0 },
                o.text_outline_thickness,
                if o.compact { 1 } else { 0 },
                if o.graph { 1 } else { 0 },
                hex(o.text_color),
                hex(o.fps_color),
                hex(o.frametime_color),
                hex(o.cpu_color),
                hex(o.gpu_color),
                hex(o.ram_color),
                hex(o.io_color),
                hex(o.background_color),
                hex(o.outline_color),
                hex(o.accent),
            )
        }
        ("fps_limit", Some("next")) | ("limit", Some("next")) | ("next_limit", _) => {
            control.limit.cycle();
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("fps_limit", Some("off")) | ("limit", Some("off")) => {
            control.limit.set(0.0);
            control.version += 1;
            format!("ok {}", control.status())
        }
        ("fps_limit", Some(value)) | ("limit", Some(value)) => match value.parse::<f64>() {
            Ok(n) if n >= 0.0 && n <= 1000.0 && n.is_finite() => {
                control.limit.set(n);
                control.version += 1;
                format!("ok {}", control.status())
            }
            _ => "error: fps_limit must be a number 0-1000, 'off' or 'next'".into(),
        },
        ("fps_limit", None) | ("limit", None) => format!("ok {}", control.status()),
        ("vsync", Some(value)) => {
            if let Some(mode) = map_present_mode(value) {
                control.vk_present_mode = Some(mode.to_string());
                control.vk_vsync = None;
                control.version += 1;
                format!("ok {}", control.status())
            } else {
                "error: vsync must be off, on, mailbox, adaptive, immediate, fifo or fifo_relaxed".into()
            }
        }
        ("gl_vsync", Some(value)) => match value.parse::<i32>() {
            Ok(n) if (-1..=16).contains(&n) => {
                control.gl_vsync = Some(n);
                control.version += 1;
                format!("ok {}", control.status())
            }
            _ => "error: gl_vsync must be -1..16 (-1 adaptive, 0 off, 1 on, n sync to refresh/n)".into(),
        },
        ("log", Some("on")) => {
            let now = rusthud_core::now_monotonic_ns().unwrap_or(0);
            match control.logger.start(now) {
                Ok(()) => format!("ok {}", control.status()),
                Err(error) => format!("error: {error}"),
            }
        }
        ("log", Some("off")) => {
            control.logger.stop();
            format!("ok {}", control.status())
        }
        ("log", Some("toggle")) => {
            let now = rusthud_core::now_monotonic_ns().unwrap_or(0);
            match control.logger.toggle(now) {
                Ok(_) => format!("ok {}", control.status()),
                Err(error) => format!("error: {error}"),
            }
        }
        ("log", _) => format!("ok {}", control.logger.status()),
        ("reload", _) => {
            let (config, errors) = load_layered_config();
            let options = HudOptions::from_config(&config);
            let preset = config.integer("preset").unwrap_or(2).clamp(0, 4);
            control.reload(options, preset);
            if errors.is_empty() {
                format!("ok {}", control.status())
            } else {
                format!("ok {} (config errors: {})", control.status(), errors.join("; "))
            }
        }
        _ => format!("error: unknown command {line:?} (try: status, hud on|off|toggle, preset 0-4, next, prev, position <pos>, reload)"),
    }
}


/// Maps a friendly vsync name (or MangoHud's Vulkan numbers) to a Vulkan
/// present mode name.
pub fn map_present_mode(value: &str) -> Option<&'static str> {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" | "1" | "immediate" | "immediate_khr" => Some("IMMEDIATE_KHR"),
        "on" | "3" | "fifo" | "fifo_khr" => Some("FIFO_KHR"),
        "mailbox" | "2" | "mailbox_khr" => Some("MAILBOX_KHR"),
        "adaptive" | "0" | "fifo_relaxed" | "fifo_relaxed_khr" => Some("FIFO_RELAXED_KHR"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fps_limit_list_and_cycle() {
        let config = Config::parse("fps_limit=60,30+0\nfps_limit_method=early\n").unwrap();
        let mut limit = LimitSettings::parse(&config);
        assert!(limit.enabled);
        assert!(!limit.late);
        assert_eq!(limit.values, vec![60.0, 30.0, 0.0]);
        assert_eq!(limit.current(), 60.0);
        limit.cycle();
        assert_eq!(limit.current(), 30.0);
        limit.cycle();
        assert_eq!(limit.current(), 0.0);
        limit.cycle();
        assert_eq!(limit.current(), 60.0);
    }

    #[test]
    fn fps_limit_set_and_off() {
        let mut limit = LimitSettings::default();
        assert_eq!(limit.current(), 0.0);
        limit.set(45.0);
        assert_eq!(limit.current(), 45.0);
        assert_eq!(limit.values, vec![45.0]);
        limit.set(45.0);
        assert_eq!(limit.current(), 45.0);
        limit.set(0.0);
        assert_eq!(limit.current(), 0.0);
        assert!(!limit.enabled);
        // No config -> unlimited, late is the default method
        assert!(LimitSettings::default().late);
        // A list whose first entry is 0 starts unlimited
        let mut off = LimitSettings::parse(&Config::parse("fps_limit=0,60\n").unwrap());
        assert_eq!(off.current(), 0.0);
        off.cycle();
        assert_eq!(off.current(), 60.0);
    }

    #[test]
    fn vsync_mapping() {
        let mut control = Control::from_options(HudOptions::default(), 2);
        assert_eq!(control.vulkan_present_mode(), None);
        assert_eq!(control.gl_swap_interval(), None);
        control.apply_runtime_config(&Config::parse("vsync=1\ngl_vsync=0\n").unwrap());
        assert_eq!(control.vulkan_present_mode(), Some("IMMEDIATE_KHR"));
        assert_eq!(control.gl_swap_interval(), Some(0));
        control.apply_runtime_config(&Config::parse("vsync=3\n").unwrap());
        assert_eq!(control.vulkan_present_mode(), Some("FIFO_KHR"));
        control.apply_runtime_config(&Config::parse("vsync=2\n").unwrap());
        assert_eq!(control.vulkan_present_mode(), Some("MAILBOX_KHR"));
        control.apply_runtime_config(&Config::parse("vsync=0\n").unwrap());
        assert_eq!(control.vulkan_present_mode(), Some("FIFO_RELAXED_KHR"));
        // explicit name wins over the numeric vsync
        control.apply_runtime_config(&Config::parse("vsync=1\nvulkan_present_mode=mailbox_khr\n").unwrap());
        assert_eq!(control.vulkan_present_mode(), Some("MAILBOX_KHR"));
        assert_eq!(map_present_mode("off"), Some("IMMEDIATE_KHR"));
        assert_eq!(map_present_mode("adaptive"), Some("FIFO_RELAXED_KHR"));
        assert_eq!(map_present_mode("bogus"), None);
    }

    #[test]
    fn control_commands() {
        let control = Arc::new(Mutex::new(Control::from_options(HudOptions::default(), 2)));
        let reply = handle_control_command(&control, "fps_limit next");
        assert!(reply.starts_with("ok "));
        // no list configured: next is a no-op
        assert!(reply.contains("fps_limit=0"));
        let reply = handle_control_command(&control, "fps_limit 45");
        assert!(reply.contains("fps_limit=45"), "{reply}");
        let reply = handle_control_command(&control, "fps_limit off");
        assert!(reply.contains("fps_limit=0"), "{reply}");
        let reply = handle_control_command(&control, "fps_limit nope");
        assert!(reply.starts_with("error:"));
        let reply = handle_control_command(&control, "vsync mailbox");
        assert!(reply.contains("vsync=MAILBOX_KHR"), "{reply}");
        let reply = handle_control_command(&control, "gl_vsync 0");
        assert!(reply.starts_with("ok "));
        assert_eq!(control.lock().unwrap().gl_swap_interval(), Some(0));
    }

    #[test]
    fn style_commands() {
        let control = Arc::new(Mutex::new(Control::from_options(HudOptions::default(), 2)));
        for command in [
            "set fps_color #ff4040",
            "set round_corners on",
            "set corner_radius 10",
            "set text_outline on",
            "set offset_x 40",
            "set offset_y -5",
            "set position bottom-right",
            "set cpu_load on",
            "set alpha 0.8",
        ] {
            let reply = handle_control_command(&control, command);
            assert!(reply.starts_with("ok "), "{command} -> {reply}");
        }
        {
            let state = control.lock().unwrap();
            assert_eq!(state.options.fps_color, [255, 64, 64, 255]);
            assert!(state.options.round_corners);
            assert_eq!(state.options.corner_radius, 10.0);
            assert!(state.options.text_outline);
            assert_eq!((state.options.offset_x, state.options.offset_y), (40.0, -5.0));
            assert_eq!(state.options.position, rusthud_overlay::HudPosition::BottomRight);
            assert!(state.options.cpu_load);
            assert!((state.options.alpha - 0.8).abs() < 1e-6);
        }
        assert!(handle_control_command(&control, "set fps_color bogus").starts_with("error:"));
        assert!(handle_control_command(&control, "set nope 1").starts_with("error:"));
        let style = handle_control_command(&control, "style");
        assert!(style.contains("fps_color=#ff4040ff") && style.contains("round_corners=1"), "{style}");
        // position next cycles through the corners
        let reply = handle_control_command(&control, "position next");
        assert!(reply.contains("position=BottomCenter"), "{reply}");
        // panel toggle and geometry
        assert!(handle_control_command(&control, "panel on").contains("panel=1"));
        assert!(handle_control_command(&control, "geometry").contains("offset_x=40"));
        assert!(handle_control_command(&control, "panel off").contains("panel=0"));
    }
}
