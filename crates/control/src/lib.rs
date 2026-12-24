//! HUD control state shared by the Vulkan and OpenGL layers: the layered
//! config, the user's live toggles (visibility, preset, position, reload) and
//! the per-process Unix control socket `rusthud ctl` talks to.

use rusthud_config::Config;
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
        }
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
        *self = next;
    }

    pub fn status(&self) -> String {
        format!(
            "visible={} preset={} position={:?} font_size={} enabled={} version={}",
            if self.visible { 1 } else { 0 },
            self.preset,
            self.options.position,
            self.options.font_size,
            if self.options.enabled { 1 } else { 0 },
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
    let control = Arc::new(Mutex::new(Control::from_options(options, preset)));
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

