//! Configuration model for rusthud: the file format and the precedence rules
//! (system file, user file, per-application file, environment overrides).
//!
//! Phase 0 only defines the file format shared by every future surface (HUD,
//! logging, limits): a line-oriented list of `key` or `key=value` options,
//! with `#` and `;` comments, matching the shape of the config files players
//! already keep for similar overlays:
//!
//! ```text
//! # my settings
//! fps
//! frametime
//! position=top-right
//! font_size=20
//! ```
//!
//! Values may be quoted (`font_file="/path/with spaces.ttf"`). Unknown keys
//! are kept, not rejected: a config written for a newer rusthud still loads,
//! and the HUD decides what it understands.

use std::collections::BTreeMap;
use std::fmt;

/// One parsed configuration: option name -> optional value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Config {
    options: BTreeMap<String, Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ConfigError {}

fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl Config {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Parses a config text. Blank lines and comments are skipped; a line
    /// that is not a valid option is an error with its 1-based line number.
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let mut config = Self::empty();
        for (index, raw) in text.lines().enumerate() {
            let line_no = index + 1;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            // Trailing comment after whitespace: `fps  # frame counter`.
            let line = strip_trailing_comment(line);
            let line = line.trim();
            let (key, value) = match line.split_once('=') {
                Some((k, v)) => (k.trim(), Some(v.trim())),
                None => (line, None),
            };
            if !valid_key(key) {
                return Err(ConfigError {
                    line: line_no,
                    message: format!("invalid option name {key:?}"),
                });
            }
            let value = match value {
                None => None,
                Some(v) => {
                    let v = if v.len() >= 2
                        && ((v.starts_with('"') && v.ends_with('"'))
                            || (v.starts_with('\'') && v.ends_with('\'')))
                    {
                        v[1..v.len() - 1].to_string()
                    } else {
                        v.to_string()
                    };
                    Some(v)
                }
            };
            config.options.insert(key.to_string(), value);
        }
        Ok(config)
    }

    /// Raw value of an option, if it was given with `=`.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.options.get(key).and_then(|v| v.as_deref())
    }

    pub fn contains(&self, key: &str) -> bool {
        self.options.contains_key(key)
    }

    /// A flag: present without a value, or with a truthy value (`1`, `true`,
    /// `yes`, `on`; an empty value counts as false).
    pub fn flag(&self, key: &str) -> bool {
        match self.options.get(key) {
            None => false,
            Some(None) => true,
            Some(Some(v)) => matches!(
                v.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ),
        }
    }

    /// A flag given a falsy value (`0`, `false`, `no`, `off`). Absent or
    /// valueless flags are not false: callers use this for options that are on
    /// unless turned off, such as `hud=0`.
    pub fn explicitly_false(&self, key: &str) -> bool {
        match self.options.get(key) {
            Some(Some(v)) => matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            _ => false,
        }
    }

    /// An integer option, if present and numeric.
    pub fn integer(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(|v| v.trim().parse::<i64>().ok())
    }

    /// A floating point option, if present and numeric.
    pub fn number(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.trim().parse::<f64>().ok())
    }

    pub fn set(&mut self, key: &str, value: Option<&str>) {
        self.options.insert(key.to_string(), value.map(str::to_string));
    }

    /// Options in sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        self.options
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_deref()))
    }

    pub fn len(&self) -> usize {
        self.options.len()
    }

    pub fn is_empty(&self) -> bool {
        self.options.is_empty()
    }

    /// Serialises back to the config format.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for (key, value) in &self.options {
            match value {
                None => out.push_str(key),
                Some(v) => {
                    out.push_str(key);
                    out.push('=');
                    if v.contains(' ') || v.contains('#') {
                        out.push('"');
                        out.push_str(&v.replace('"', "\\\""));
                        out.push('"');
                    } else {
                        out.push_str(v);
                    }
                }
            }
            out.push('\n');
        }
        out
    }
}

fn strip_trailing_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut quote = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if in_quotes {
            if b == quote {
                in_quotes = false;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            in_quotes = true;
            quote = b;
        } else if (b == b'#' || b == b';') && i > 0 && bytes[i - 1].is_ascii_whitespace() {
            return &line[..i];
        }
    }
    line
}

/// Loads the layered configuration for an application.
///
/// Later sources override earlier ones:
/// 1. `<share>/rusthud/rusthud.conf`
/// 2. `<home>/.config/rusthud/rusthud.conf`
/// 3. `<home>/.config/rusthud/wine-<app>.conf` (Wine/Proton apps, `.exe` removed)
/// 4. `<home>/.config/rusthud/<app>.conf`
/// 5. `RUSTHUD_CONFIG` (comma-separated options)
/// 6. `RUSTHUD_CONFIGFILE` (a whole file at the highest priority)
///
/// Missing files are skipped; a file with a syntax error is reported through
/// `errors` and ignored, so one bad line never disables the HUD. `app` is the
/// executable name (`std::env::current_exe` file name, or
/// `/proc/self/comm` for Wine processes).
pub fn load_layered(
    home: &std::path::Path,
    share: &std::path::Path,
    app: Option<&str>,
    env_config: Option<&str>,
    env_file: Option<&std::path::Path>,
) -> (Config, Vec<String>) {
    let mut errors = Vec::new();
    let mut sources: Vec<std::path::PathBuf> = vec![
        share.join("rusthud").join("rusthud.conf"),
        home.join(".config").join("rusthud").join("rusthud.conf"),
    ];
    if let Some(app) = app.filter(|a| !a.is_empty()) {
        let stem = app.strip_suffix(".exe").unwrap_or(app);
        sources.push(home.join(".config").join("rusthud").join(format!("wine-{stem}.conf")));
        sources.push(home.join(".config").join("rusthud").join(format!("{stem}.conf")));
    }
    let mut merged = Config::empty();
    let mut apply_text = |label: &str, text: &str, errors: &mut Vec<String>| match Config::parse(text) {
        Ok(config) => {
            for (key, value) in config.iter() {
                merged.set(key, value);
            }
        }
        Err(error) => errors.push(format!("{label}: {error}")),
    };
    for path in sources {
        if let Ok(text) = std::fs::read_to_string(&path) {
            apply_text(&path.display().to_string(), &text, &mut errors);
        }
    }
    if let Some(env_config) = env_config {
        let list = env_config.replace(',', "\n");
        apply_text("RUSTHUD_CONFIG", &list, &mut errors);
    }
    if let Some(file) = env_file {
        if let Ok(text) = std::fs::read_to_string(file) {
            apply_text(&file.display().to_string(), &text, &mut errors);
        }
    }
    (merged, errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flags_and_values() {
        let c = Config::parse(
            "# comment\n; another\nfps\nframetime\nposition=top-right\nfont_size=22\n",
        )
        .unwrap();
        assert!(c.flag("fps"));
        assert!(c.flag("frametime"));
        assert_eq!(c.get("position"), Some("top-right"));
        assert_eq!(c.integer("font_size"), Some(22));
        assert!(!c.flag("missing"));
        assert_eq!(c.get("missing"), None);
    }

    #[test]
    fn flag_values() {
        let c = Config::parse("a=1\nb=true\nc=yes\nd=on\ne=0\nf=false\ng=\n").unwrap();
        assert!(c.flag("a"));
        assert!(c.flag("b"));
        assert!(c.flag("c"));
        assert!(c.flag("d"));
        assert!(!c.flag("e"));
        assert!(!c.flag("f"));
        assert!(!c.flag("g"));
        assert!(c.contains("g"));
    }

    #[test]
    fn quotes_and_comments() {
        let c = Config::parse(
            "font_file=\"/tmp/with space/font.ttf\"\ncustom_text=hello  # trailing comment\n",
        )
        .unwrap();
        assert_eq!(c.get("font_file"), Some("/tmp/with space/font.ttf"));
        assert_eq!(c.get("custom_text"), Some("hello"));
    }

    #[test]
    fn rejects_bad_names() {
        let err = Config::parse("fps\nbad name=1\n").unwrap_err();
        assert_eq!(err.line, 2);
        let err2 = Config::parse("=1\n").unwrap_err();
        assert_eq!(err2.line, 1);
    }

    #[test]
    fn layered_precedence() {
        let root = std::env::temp_dir().join(format!("rusthud-cfg-{}", std::process::id()));
        let home = root.join("home");
        let share = root.join("share");
        let user_dir = home.join(".config/rusthud");
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::create_dir_all(share.join("rusthud")).unwrap();
        std::fs::write(share.join("rusthud/rusthud.conf"), "fps\nposition=top-left\nfont_size=14\n").unwrap();
        std::fs::write(user_dir.join("rusthud.conf"), "font_size=18\ncpu_temp\n").unwrap();
        std::fs::write(user_dir.join("game.conf"), "position=bottom-right\n").unwrap();
        std::fs::write(user_dir.join("wine-game.conf"), "gpu_load\n").unwrap();

        // app name with .exe also matches the wine file
        let (config, errors) = load_layered(&home, &share, Some("game.exe"), Some("alpha=0.5").into(), None);
        assert!(errors.is_empty(), "{errors:?}");
        assert!(config.flag("fps"));
        assert!(config.flag("cpu_temp"));
        assert!(config.flag("gpu_load"));
        assert_eq!(config.get("font_size"), Some("18"));
        assert_eq!(config.get("position"), Some("bottom-right"));
        assert_eq!(config.get("alpha"), Some("0.5"));

        // env config wins over everything, env file wins over env config
        let env_file = root.join("forced.conf");
        std::fs::write(&env_file, "alpha=0.9\n").unwrap();
        let (config, _) = load_layered(&home, &share, Some("game"), Some("alpha=0.5\nposition=top-right").into(), Some(&env_file));
        assert_eq!(config.get("alpha"), Some("0.9"));
        // RUSTHUD_CONFIG (position) wins over the app file; the env file only
        // overrides the keys it names.
        assert_eq!(config.get("position"), Some("top-right"));

        // a broken file is reported and skipped, the rest still loads
        std::fs::write(user_dir.join("game.conf"), "bad name=1\n").unwrap();
        let (config, errors) = load_layered(&home, &share, Some("game"), None, None);
        assert_eq!(errors.len(), 1);
        assert!(config.flag("fps"));
        // the broken app file contributes nothing; the system file's value stays
        assert_eq!(config.get("position"), Some("top-left"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn roundtrip_text() {
        let mut c = Config::empty();
        c.set("fps", None);
        c.set("position", Some("bottom-left"));
        c.set("custom_text", Some("a b"));
        let text = c.to_text();
        let parsed = Config::parse(&text).unwrap();
        assert_eq!(parsed, c);
    }
}
