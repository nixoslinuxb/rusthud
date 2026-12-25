//! Keyboard shortcuts: `toggle_hud=F12`, `toggle_preset=F11`, ...
//!
//! An overlay layer runs inside the game's process and cannot grab global
//! Wayland shortcuts (compositors do not hand key events to clients that do
//! not have focus, and a game usually holds focus). Instead a small reader
//! thread opens the machine's keyboards under `/dev/input/event*` read-only
//! (the user must be in the `input` group, which Arch's `input` group grants
//! to the active seat user) and turns matching key presses into the same
//! control commands `rusthud ctl` sends. When the devices are not readable
//! (containers, no permission) the reader quietly does nothing and the
//! `rusthud ctl` socket / compositor keybinding keeps working.
//!
//! Binding syntax: `Key` or `Modifier+Key`, with optional `Shift`, `Control`
//! (or `Ctrl`), `Alt`, `Super` (or `Meta`), e.g. `toggle_hud=F12`,
//! `toggle_preset=Shift_L+F11`, `reload_cfg=Control_L+r`. Key names are the
//! X11/evdev names (letters, digits, `F1`-`F24`, `Insert`, `Delete`, `Home`,
//! `End`, `Page_Up`, `Page_Down`, `Escape`, `Return`, `space`, `minus`, ...).

use rusthud_config::Config;
use std::collections::HashSet;
use std::os::unix::io::RawFd;
use std::sync::{Arc, Mutex};

/// One configured key combination and the control command it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyBind {
    pub option: String,
    pub key: u16,
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
    pub command: String,
    pub raw: String,
}

/// The configured keybinds of a process (usually empty).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Keybinds {
    pub binds: Vec<KeyBind>,
}

impl Keybinds {
    pub fn is_empty(&self) -> bool {
        self.binds.is_empty()
    }

    /// Reads the known bind options from a config. Unknown/invalid values are
    /// skipped (fail-open: a typo never breaks the game).
    pub fn from_config(config: &Config) -> Self {
        let mut binds = Vec::new();
        let actions: [(&str, &str); 6] = [
            ("toggle_hud", "hud toggle"),
            ("toggle_preset", "next"),
            ("toggle_fps_limit", "fps_limit next"),
            ("toggle_logging", "log toggle"),
            ("toggle_hud_position", "position next"),
            ("reload_cfg", "reload"),
        ];
        for (option, command) in actions {
            let Some(value) = config.get(option) else {
                continue;
            };
            let value = value.trim();
            if value.is_empty() || value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("off") {
                continue;
            }
            if let Some(bind) = parse_binding(value, option, command) {
                binds.push(bind);
            }
        }
        Self { binds }
    }
}

/// Parses `[Modifier+]...Key` into a binding.
pub fn parse_binding(value: &str, option: &str, command: &str) -> Option<KeyBind> {
    let mut shift = false;
    let mut ctrl = false;
    let mut alt = false;
    let mut super_key = false;
    let parts: Vec<&str> = value.split('+').map(str::trim).filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return None;
    }
    let mut key: Option<u16> = None;
    for (index, part) in parts.iter().enumerate() {
        let lower = part.to_ascii_lowercase();
        let is_last = index == parts.len() - 1;
        match lower.as_str() {
            "shift" | "shift_l" | "shift_r" | "shifts" if !is_last => shift = true,
            "control" | "ctrl" | "control_l" | "control_r" if !is_last => ctrl = true,
            "alt" | "option" | "alt_l" | "alt_r" if !is_last => alt = true,
            "super" | "meta" | "win" | "logo" | "super_l" | "super_r" if !is_last => super_key = true,
            _ => {
                if !is_last {
                    return None;
                }
                key = Some(keycode(part)?);
            }
        }
    }
    let key = key?;
    Some(KeyBind {
        option: option.to_string(),
        key,
        shift,
        ctrl,
        alt,
        super_key,
        command: command.to_string(),
        raw: value.to_string(),
    })
}

/// Maps an X11/evdev key name to a Linux input key code.
pub fn keycode(name: &str) -> Option<u16> {
    let lower = name.to_ascii_lowercase();
    let code: u16 = match lower.as_str() {
        // Function keys F1..F24 (evdev order, F11/F12/F13.. are not contiguous)
        "f1" => 59,
        "f2" => 60,
        "f3" => 61,
        "f4" => 62,
        "f5" => 63,
        "f6" => 64,
        "f7" => 65,
        "f8" => 66,
        "f9" => 67,
        "f10" => 68,
        "f11" => 87,
        "f12" => 88,
        "f13" => 183,
        "f14" => 184,
        "f15" => 185,
        "f16" => 186,
        "f17" => 187,
        "f18" => 188,
        "f19" => 189,
        "f20" => 190,
        "f21" => 191,
        "f22" => 192,
        "f23" => 193,
        "f24" => 194,
        // Navigation block
        "escape" | "esc" => 1,
        "minus" => 12,
        "equal" | "equals" => 13,
        "backspace" => 14,
        "tab" => 15,
        "bracketleft" | "bracketleft_" | "[" => 26,
        "bracketright" | "]" => 27,
        "return" | "enter" => 28,
        "control_l" | "ctrl_l" | "leftctrl" => 29,
        "semicolon" | ";" => 39,
        "apostrophe" | "'" => 40,
        "grave" | "`" => 41,
        "shift_l" | "leftshift" => 42,
        "backslash" | "\\" => 43,
        "comma" | "," => 51,
        "period" | "." => 52,
        "slash" | "/" => 53,
        "shift_r" | "rightshift" => 54,
        "alt_l" | "leftalt" => 56,
        "space" => 57,
        "caps_lock" | "capslock" => 58,
        "num_lock" => 69,
        "scroll_lock" => 70,
        "kp7" | "kp_7" => 71,
        "kp8" | "kp_8" => 72,
        "kp9" | "kp_9" => 73,
        "kpminus" | "kp_subtract" => 74,
        "kp4" | "kp_4" => 75,
        "kp5" | "kp_5" => 76,
        "kp6" | "kp_6" => 77,
        "kpplus" | "kp_add" => 78,
        "kp1" | "kp_1" => 79,
        "kp2" | "kp_2" => 80,
        "kp3" | "kp_3" => 81,
        "kp0" | "kp_0" => 82,
        "kp_period" | "kp_decimal" => 83,
        "kpenter" => 96,
        "control_r" | "ctrl_r" | "rightctrl" => 97,
        "kpdivide" | "kp_divide" => 98,
        "alt_r" | "rightalt" | "altgr" => 100,
        "home" => 102,
        "up" | "up_arrow" => 103,
        "page_up" | "pageup" | "prior" => 104,
        "left" | "left_arrow" => 105,
        "right" | "right_arrow" => 106,
        "end" => 107,
        "down" | "down_arrow" => 108,
        "page_down" | "pagedown" | "next" => 109,
        "insert" => 110,
        "delete" | "del" => 111,
        "super_l" | "leftmeta" | "super" => 125,
        "super_r" | "rightmeta" => 126,
        "menu" => 127,
        "pause" => 119,
        "print" | "sysrq" => 99,
        // Number row
        "1" | "exclam" => 2,
        "2" | "at" => 3,
        "3" | "numbersign" => 4,
        "4" | "dollar" => 5,
        "5" | "percent" => 6,
        "6" | "asciicircum" => 7,
        "7" | "ampersand" => 8,
        "8" | "asterisk" => 9,
        "9" | "parenleft" => 10,
        "0" | "parenright" => 11,
        // Letters (QWERTY positions)
        "q" => 16,
        "w" => 17,
        "e" => 18,
        "r" => 19,
        "t" => 20,
        "y" => 21,
        "u" => 22,
        "i" => 23,
        "o" => 24,
        "p" => 25,
        "a" => 30,
        "s" => 31,
        "d" => 32,
        "f" => 33,
        "g" => 34,
        "h" => 35,
        "j" => 36,
        "k" => 37,
        "l" => 38,
        "z" => 42,
        "x" => 45,
        "c" => 46,
        "v" => 47,
        "b" => 48,
        "n" => 49,
        "m" => 50,
        _ => return None,
    };
    Some(code)
}

// Linux input event key codes we track as modifiers.
const KEY_LEFTSHIFT: u16 = 42;
const KEY_RIGHTSHIFT: u16 = 54;
const KEY_LEFTCTRL: u16 = 29;
const KEY_RIGHTCTRL: u16 = 97;
const KEY_LEFTALT: u16 = 56;
const KEY_RIGHTALT: u16 = 100;
const KEY_LEFTMETA: u16 = 125;
const KEY_RIGHTMETA: u16 = 126;

#[derive(Debug, Default, Clone, Copy)]
pub struct Held {
    shift: bool,
    ctrl: bool,
    alt: bool,
    super_key: bool,
}

impl Held {
    fn update(&mut self, code: u16, pressed: bool) {
        match code {
            KEY_LEFTSHIFT | KEY_RIGHTSHIFT => self.shift = pressed,
            KEY_LEFTCTRL | KEY_RIGHTCTRL => self.ctrl = pressed,
            KEY_LEFTALT | KEY_RIGHTALT => self.alt = pressed,
            KEY_LEFTMETA | KEY_RIGHTMETA => self.super_key = pressed,
            _ => {}
        }
    }
}

/// Returns the command a key press should run, if any binding matches.
/// `code` is the evdev key code; modifier state is the state *after* the key
/// itself was applied (a modifier key never triggers a binding directly).
pub fn match_press(binds: &Keybinds, code: u16, held: &Held) -> Option<String> {
    if matches!(
        code,
        KEY_LEFTSHIFT | KEY_RIGHTSHIFT | KEY_LEFTCTRL | KEY_RIGHTCTRL | KEY_LEFTALT | KEY_RIGHTALT
            | KEY_LEFTMETA | KEY_RIGHTMETA
    ) {
        return None;
    }
    for bind in &binds.binds {
        if bind.key == code
            && bind.shift == held.shift
            && bind.ctrl == held.ctrl
            && bind.alt == held.alt
            && bind.super_key == held.super_key
        {
            return Some(bind.command.clone());
        }
    }
    None
}

const EV_KEY: u16 = 1;
const EV_SYN: u16 = 0;
const KEY_A: u16 = 30;
const KEY_SPACE: u16 = 57;

fn eviocgbit(effect: u32, len: usize) -> libc::c_ulong {
    // _IOC(_IOC_READ, 'E', 0x20 + effect, len)
    ((2u64 << 30) | ((len as u64) << 16) | (0x45u64 << 8) | (0x20 + effect) as u64) as libc::c_ulong
}

fn is_keyboard(fd: RawFd) -> bool {
    let mut ev_bits = [0u8; 8];
    // SAFETY: ioctl fills the buffer; the length matches the request.
    let rc = unsafe { libc::ioctl(fd, eviocgbit(0, ev_bits.len()), ev_bits.as_mut_ptr()) };
    if rc < 0 || (ev_bits[EV_KEY as usize / 8] & (1 << (EV_KEY % 8))) == 0 {
        return false;
    }
    let mut key_bits = [0u8; (KEY_MAX_BITS + 7) / 8];
    // SAFETY: as above.
    let rc = unsafe { libc::ioctl(fd, eviocgbit(EV_KEY as u32, key_bits.len()), key_bits.as_mut_ptr()) };
    if rc < 0 {
        return false;
    }
    let has = |code: u16| key_bits[code as usize / 8] & (1 << (code % 8)) != 0;
    // A keyboard can type letters and space; this skips power buttons,
    // lid switches and most consumer-control devices.
    has(KEY_A) && has(KEY_SPACE)
}

const KEY_MAX_BITS: usize = 0x2ff + 1;

/// Starts the background reader threads once per process. Fail-open: with no
/// readable `/dev/input/event*` devices (containers, missing `input` group)
/// nothing is started and nothing is logged to the game.
pub fn start(control: Arc<Mutex<crate::Control>>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(move || {
        let handler_control = control.clone();
        let handler: Handler = Arc::new(move |command: &str| crate::handle_control_command(&handler_control, command));
        let match_binds: MatchBinds = Arc::new(move |code: u16, held: &Held| {
            let state = control.lock().ok()?;
            match_press(&state.keybinds, code, held)
        });
        start_reader(match_binds, handler);
    });
}

/// Starts the process-independent global shortcuts from the user's config
/// (`~/.config/rusthud/rusthud.conf` and the system file, without per-game
/// overrides). Pressing a bound key runs the command on the most recently
/// active game's control socket, so it works even when only the game has the
/// HUD enabled and a plain `rusthud ctl` would pick the same socket.
pub fn start_global() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if std::env::var_os("RUSTHUD_NO_KEYBINDS").is_some() {
            return;
        }
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default();
        let share = std::env::var_os("XDG_DATA_DIRS")
            .and_then(|v| v.to_string_lossy().split(':').next().map(std::path::PathBuf::from))
            .unwrap_or_else(|| std::path::PathBuf::from("/usr/share"));
        let (config, _) = rusthud_config::load_layered(&home, &share, None, None, None);
        let binds = Keybinds::from_config(&config);
        if binds.is_empty() {
            return;
        }
        let handler: Handler = Arc::new(move |command: &str| {
            crate::send_to_running(command).unwrap_or_else(|error| format!("error: {error}"))
        });
        let match_binds: MatchBinds = Arc::new(move |code: u16, held: &Held| match_press(&binds, code, held));
        start_reader(match_binds, handler);
    });
}

type Handler = Arc<dyn Fn(&str) -> String + Send + Sync>;
type MatchBinds = Arc<dyn Fn(u16, &Held) -> Option<String> + Send + Sync>;

fn start_reader(match_binds: MatchBinds, handler: Handler) {
    let entries = match std::fs::read_dir("/dev/input") {
        Ok(entries) => entries,
        Err(_) => return,
    };
    let mut opened = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("event") {
            continue;
        }
        let path = entry.path();
        let Ok(file) = std::fs::OpenOptions::new().read(true).open(&path) else {
            continue;
        };
        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        if !is_keyboard(fd) {
            continue;
        }
        opened += 1;
        let handler = handler.clone();
        let match_binds = match_binds.clone();
        let thread_name = name.to_string();
        std::thread::Builder::new()
            .name(format!("rusthud-keys-{thread_name}"))
            .spawn(move || {
                let _keep_open = file;
                read_loop(fd, match_binds, handler, &thread_name);
            })
            .ok();
    }
    let _ = opened;
}

fn read_loop(
    fd: RawFd,
    match_binds: MatchBinds,
    handler: Handler,
    device: &str,
) {
    // struct input_event { timeval; u16 type; u16 code; i32 value; }
    let event_size = std::mem::size_of::<libc::timeval>() + 8;
    let mut buffer = vec![0u8; event_size * 64];
    let mut held = Held::default();
    let mut pressed: HashSet<u16> = HashSet::new();
    loop {
        // SAFETY: read fills `buffer` from the open evdev descriptor.
        let count = unsafe { libc::read(fd, buffer.as_mut_ptr() as *mut libc::c_void, buffer.len()) };
        if count <= 0 {
            if count < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return;
        }
        let mut offset = 0usize;
        while offset + event_size <= count as usize {
            let chunk = &buffer[offset..offset + event_size];
            let type_offset = std::mem::size_of::<libc::timeval>();
            let event_type = u16::from_ne_bytes([chunk[type_offset], chunk[type_offset + 1]]);
            let code = u16::from_ne_bytes([chunk[type_offset + 2], chunk[type_offset + 3]]);
            let value = i32::from_ne_bytes([
                chunk[type_offset + 4],
                chunk[type_offset + 5],
                chunk[type_offset + 6],
                chunk[type_offset + 7],
            ]);
            offset += event_size;
            if event_type == EV_SYN {
                continue;
            }
            if event_type != EV_KEY {
                continue;
            }
            if value == 0 {
                pressed.remove(&code);
                held.update(code, false);
                continue;
            }
            // value 1 = press, 2 = autorepeat; only the initial press counts.
            if value == 2 || pressed.contains(&code) {
                continue;
            }
            pressed.insert(code);
            held.update(code, true);
            let command = match_binds(code, &held);
            if let Some(command) = command {
                let reply = handler(&command);
                if std::env::var_os("RUSTHUD_LOG").is_some() {
                    eprintln!("rusthud[keys:{device}]: {command} -> {reply}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_modified_keys() {
        let config = Config::parse(
            "toggle_hud=F12\ntoggle_preset=Shift_L+F11\nreload_cfg=Ctrl+r\ntoggle_logging=Super+Insert\nbogus_key=Whatever\n",
        )
        .unwrap();
        let binds = Keybinds::from_config(&config);
        assert_eq!(binds.binds.len(), 4);
        let hud = &binds.binds[0];
        assert_eq!((hud.key, hud.shift, hud.ctrl), (88, false, false));
        assert_eq!(hud.command, "hud toggle");
        let preset = &binds.binds[1];
        assert_eq!((preset.key, preset.shift), (87, true));
        assert_eq!(preset.command, "next");
        let logging = &binds.binds[2];
        assert_eq!((logging.key, logging.super_key), (110, true));
        assert_eq!(logging.command, "log toggle");
        let reload = &binds.binds[3];
        assert_eq!((reload.key, reload.ctrl), (19, true));
        assert_eq!(reload.command, "reload");
    }

    #[test]
    fn ignores_disabled_and_invalid_values() {
        let config = Config::parse("toggle_hud=none\ntoggle_preset=\ntoggle_fps_limit=NotAKey\nreload_cfg=Nope+F12\n").unwrap();
        assert!(Keybinds::from_config(&config).is_empty());
    }

    #[test]
    fn matches_only_with_exact_modifiers() {
        let config = Config::parse("toggle_hud=F12\ntoggle_preset=Shift+F11\n").unwrap();
        let binds = Keybinds::from_config(&config);
        let none = Held::default();
        assert_eq!(match_press(&binds, 88, &none).as_deref(), Some("hud toggle"));
        assert_eq!(match_press(&binds, 87, &none), None);
        let mut shift = Held::default();
        shift.update(KEY_LEFTSHIFT, true);
        assert_eq!(match_press(&binds, 88, &shift), None);
        assert_eq!(match_press(&binds, 87, &shift).as_deref(), Some("next"));
        // A modifier press itself never triggers a binding.
        assert_eq!(match_press(&binds, KEY_LEFTSHIFT, &shift), None);
    }
}
