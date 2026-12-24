//! HUD control state shared by the Vulkan and OpenGL layers: the layered
//! config, the user's live toggles (visibility, preset, position, reload) and
//! the per-process Unix control socket `rusthud ctl` talks to.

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
        }
    }

    /// Applies the limiter, vsync and logging keys from a parsed config.
    pub fn apply_runtime_config(&mut self, config: &Config) {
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
    // Remove stale sockets of dead processes in the same directory, so
    // `rusthud-ctl` without --pid always finds the live one quickly.
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(rest) = name.strip_prefix("control-") {
                if let Some(pid_text) = rest.strip_suffix(".sock") {
                    if let Ok(pid) = pid_text.parse::<i32>() {
                        if pid != std::process::id() as i32
                            && unsafe { libc::kill(pid, 0) } != 0
                        {
                            let _ = std::fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    }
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
        ("position", Some(value)) => {
            control.options.position = rusthud_overlay::HudPosition::parse(Some(value));
            control.style.position = control.options.position;
            control.version += 1;
            format!("ok {}", control.status())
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
}
