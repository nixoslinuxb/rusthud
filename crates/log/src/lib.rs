//! CSV frame logging for rusthud.
//!
//! While a game runs, one row is written per log interval (by default every
//! present) with the frame statistics the HUD already computes:
//!
//! ```text
//! time_ms,fps,frametime_ms,avg_fps,low1_fps,low01_fps,cpu_load,cpu_temp,cpu_mhz,gpu_load,gpu_temp,gpu_power,gpu_fan,gpu_clock,gpu_mem_clock,vram_used_mb,ram_used_mb,ram_total_mb,swap_used_mb,disk_read_mib_s,disk_write_mib_s,net_rx_kib_s,net_tx_kib_s
//! ```
//!
//! The system metric columns are filled from the same `Metrics` snapshot the
//! HUD samples once a second; a field with no reading (no GPU sensor, no
//! metrics passed in) is left empty rather than zero.
//!
//! With `log_versioning` the file starts with `#` comment lines naming the
//! generator and the columns, and ends with a summary (average frame rate and
//! the 1% / 0.1% low over the whole session). `rusthud-plot` turns one or more
//! of these files into an SVG.
//!
//! Config keys (same names as the overlay family of tools):
//! `output_folder` (required), `output_file`, `log_interval` (ms; 0 = every
//! frame), `log_duration` (seconds), `autostart_log` (seconds after start; 0
//! starts at once), `log_versioning`.

use rusthud_config::Config;
use rusthud_core::FrameStats;
use rusthud_metrics::Metrics;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Column names after the frame-statistics columns.
pub const SYSTEM_COLUMNS: &[&str] = &[
    "cpu_load", "cpu_temp", "cpu_mhz", "gpu_load", "gpu_temp", "gpu_power", "gpu_fan",
    "gpu_clock", "gpu_mem_clock", "vram_used_mb", "ram_used_mb", "ram_total_mb",
    "swap_used_mb", "disk_read_mib_s", "disk_write_mib_s", "net_rx_kib_s", "net_tx_kib_s",
];

/// The full CSV header line (without a trailing newline).
pub fn csv_header() -> String {
    format!("time_ms,fps,frametime_ms,avg_fps,low1_fps,low01_fps,{}", SYSTEM_COLUMNS.join(","))
}

fn fmt_opt(value: Option<f32>, decimals: usize) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.decimals$}"),
        _ => String::new(),
    }
}

/// Formats the system metric columns of one row from a metrics snapshot.
pub fn system_columns(metrics: Option<&Metrics>) -> String {
    let Some(m) = metrics else {
        return ",".repeat(SYSTEM_COLUMNS.len());
    };
    let fields = [
        fmt_opt(Some(m.cpu.percent), 1),
        fmt_opt(m.cpu.temp, 1),
        fmt_opt(m.cpu.freq_mhz, 0),
        fmt_opt(m.gpu.percent, 1),
        fmt_opt(m.gpu.temp, 1),
        fmt_opt(m.gpu.power_w, 1),
        fmt_opt(m.gpu.fan_percent, 0),
        fmt_opt(m.gpu.core_clock_mhz, 0),
        fmt_opt(m.gpu.mem_clock_mhz, 0),
        fmt_opt(m.gpu.vram_used_mb, 0),
        fmt_opt(Some(m.ram.used_mb), 1),
        fmt_opt(Some(m.ram.total_mb), 1),
        fmt_opt(Some(m.ram.swap_used_mb), 1),
        fmt_opt(Some(m.disk.read_mib_s), 2),
        fmt_opt(Some(m.disk.write_mib_s), 2),
        fmt_opt(Some(m.net.rx_kib_s), 1),
        fmt_opt(Some(m.net.tx_kib_s), 1),
    ];
    fields.join(",")
}

#[derive(Debug, Clone)]
pub struct LogConfig {
    pub folder: PathBuf,
    /// Exact file name (or path) from `output_file`; otherwise generated.
    pub file: Option<String>,
    /// Minimum time between rows in milliseconds; 0 means every call.
    pub interval_ms: u64,
    /// Stop logging after this many seconds.
    pub duration_s: Option<f64>,
    /// Start logging this many seconds after the first frame; 0 = at once.
    pub autostart_s: Option<f64>,
    pub versioning: bool,
}

impl LogConfig {
    pub fn from_config(config: &Config) -> Option<Self> {
        let folder = config.get("output_folder")?.trim();
        if folder.is_empty() {
            return None;
        }
        let interval_ms = config.integer("log_interval").unwrap_or(0).max(0) as u64;
        let duration_s = config.number("log_duration").filter(|v| *v > 0.0);
        let autostart_s = config
            .get("autostart_log")
            .map(|v| v.trim().parse::<f64>().ok())
            .map(|v| v.unwrap_or(0.0).max(0.0));
        Some(Self {
            folder: PathBuf::from(folder),
            file: config.get("output_file").map(str::to_string),
            interval_ms,
            duration_s,
            autostart_s,
            versioning: config.flag("log_versioning"),
        })
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Summary {
    pub frames: usize,
    pub seconds: f64,
    pub avg_fps: f64,
    pub low1_fps: f64,
    pub low01_fps: f64,
}

/// Computes the session summary from per-frame deltas (nanoseconds).
pub fn summarize(deltas: &[u64]) -> Summary {
    if deltas.is_empty() {
        return Summary::default();
    }
    let total: u128 = deltas.iter().map(|&d| d as u128).sum();
    let mean = total as f64 / deltas.len() as f64;
    let avg_fps = if mean > 0.0 { 1e9 / mean } else { 0.0 };
    let mut sorted = deltas.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let worst = |fraction: f64| {
        let count = ((deltas.len() as f64 * fraction).ceil() as usize).max(1).min(sorted.len());
        let sum: u128 = sorted[..count].iter().map(|&d| d as u128).sum();
        let wmean = sum as f64 / count as f64;
        if wmean > 0.0 { 1e9 / wmean } else { 0.0 }
    };
    Summary {
        frames: deltas.len(),
        seconds: total as f64 / 1e9,
        avg_fps,
        low1_fps: worst(0.01),
        low01_fps: worst(0.001),
    }
}

/// Local-time filename stem for a new log: `<app>_YYYY-MM-DD_HH-MM-SS`.
pub fn default_file_stem(app: &str, unix_secs: i64) -> String {
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let t = unix_secs as libc::time_t;
    unsafe {
        libc::localtime_r(&t, &mut tm);
    }
    let stem: String = app
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    format!(
        "{}_{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
        if stem.is_empty() { "game" } else { &stem },
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub struct Logger {
    config: Option<LogConfig>,
    /// When the logger first saw a frame (monotonic ns): autostart reference.
    first_ns: u64,
    /// When the current log started (monotonic ns).
    start_ns: u64,
    last_write_ns: u64,
    last_frame_ns: u64,
    writer: Option<BufWriter<File>>,
    path: Option<PathBuf>,
    /// Per-frame deltas collected for the summary.
    deltas: Vec<u64>,
    rows: usize,
    pending: bool,
    /// True once the automatic start (or an automatic stop) has happened, so
    /// a finished log is never restarted by the autostart rule.
    auto_consumed: bool,
}

impl Logger {
    pub fn from_config(config: &Config) -> Self {
        Self {
            config: LogConfig::from_config(config),
            first_ns: 0,
            start_ns: 0,
            last_write_ns: 0,
            last_frame_ns: 0,
            writer: None,
            path: None,
            deltas: Vec::new(),
            rows: 0,
            pending: false,
            auto_consumed: false,
        }
    }

    pub fn with_config(config: Option<LogConfig>) -> Self {
        Self {
            config,
            first_ns: 0,
            start_ns: 0,
            last_write_ns: 0,
            last_frame_ns: 0,
            writer: None,
            path: None,
            deltas: Vec::new(),
            rows: 0,
            pending: false,
            auto_consumed: false,
        }
    }

    pub fn is_active(&self) -> bool {
        self.writer.is_some()
    }

    pub fn is_configured(&self) -> bool {
        self.config.is_some()
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Starts logging (called by the toggle command or by autostart).
    pub fn start(&mut self, now_ns: u64) -> std::io::Result<()> {
        let Some(config) = self.config.clone() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "logging needs output_folder in the config",
            ));
        };
        fs::create_dir_all(&config.folder)?;
        let path = match &config.file {
            Some(file) if file.contains('/') => PathBuf::from(file),
            Some(file) => config.folder.join(file),
            None => {
                let app = crate_app_name();
                let stem = default_file_stem(&app, now_unix_secs());
                let mut candidate = config.folder.join(format!("{stem}.csv"));
                let mut counter = 1;
                while candidate.exists() {
                    candidate = config.folder.join(format!("{stem}-{counter}.csv"));
                    counter += 1;
                }
                candidate
            }
        };
        let file = File::create(&path)?;
        let mut writer = BufWriter::new(file);
        if config.versioning {
            writeln!(writer, "# rusthud {}", env!("CARGO_PKG_VERSION"))?;
            writeln!(writer, "# columns: {}", csv_header())?;
            writeln!(writer, "# output_file={}", path.display())?;
        }
        writeln!(writer, "{}", csv_header())?;
        writer.flush()?;
        self.writer = Some(writer);
        self.path = Some(path);
        self.start_ns = now_ns;
        self.last_write_ns = now_ns;
        self.last_frame_ns = 0;
        self.deltas.clear();
        self.rows = 0;
        self.pending = false;
        self.auto_consumed = false;
        Ok(())
    }

    /// Stops logging, writes the summary and returns it.
    pub fn stop(&mut self) -> Option<Summary> {
        let mut writer = self.writer.take()?;
        let mut summary = summarize(&self.deltas);
        if !self.deltas.is_empty() {
            // n deltas span n + 1 presented frames.
            summary.frames = self.deltas.len() + 1;
        }
        self.auto_consumed = true;
        let _ = writeln!(
            writer,
            "# summary frames={} seconds={:.3} avg_fps={:.2} low1_fps={:.2} low01_fps={:.2}",
            summary.frames, summary.seconds, summary.avg_fps, summary.low1_fps, summary.low01_fps
        );
        let _ = writer.flush();
        self.path = None;
        Some(summary)
    }

    pub fn toggle(&mut self, now_ns: u64) -> std::io::Result<bool> {
        if self.is_active() {
            self.stop();
            Ok(false)
        } else {
            self.start(now_ns)?;
            Ok(true)
        }
    }

    /// Called on every present. Handles autostart, interval, duration and the
    /// row itself. Returns true when a row was written.
    pub fn tick(&mut self, now_ns: u64, stats: Option<&FrameStats>) -> bool {
        self.tick_with_metrics(now_ns, stats, None)
    }

    /// Like `tick`, additionally writing the system metric columns from
    /// `metrics` (the sample the HUD last took; None leaves them empty).
    pub fn tick_with_metrics(
        &mut self,
        now_ns: u64,
        stats: Option<&FrameStats>,
        metrics: Option<&Metrics>,
    ) -> bool {
        if self.config.is_none() {
            return false;
        }
        if self.first_ns == 0 {
            self.first_ns = now_ns;
        }
        // Autostart after the configured delay (log_duration also implies it),
        // once: after the log stops it is not started again on its own.
        if !self.is_active() {
            if self.auto_consumed {
                return false;
            }
            let config = self.config.as_ref().unwrap();
            let delay = config
                .autostart_s
                .or(if config.duration_s.is_some() { Some(0.0) } else { None });
            if let Some(delay) = delay {
                if (now_ns.saturating_sub(self.first_ns) as f64) >= delay * 1e9 {
                    if self.start(now_ns).is_ok() {
                        self.auto_consumed = true;
                        self.last_frame_ns = now_ns;
                        return false;
                    }
                }
            }
            return false;
        }
        // Per-frame delta for the summary.
        if self.last_frame_ns != 0 && now_ns > self.last_frame_ns {
            self.deltas.push(now_ns - self.last_frame_ns);
        }
        self.last_frame_ns = now_ns;

        // Duration limit.
        let elapsed = now_ns.saturating_sub(self.start_ns);
        if let Some(duration) = self.config.as_ref().and_then(|c| c.duration_s) {
            if elapsed as f64 >= duration * 1e9 {
                self.stop();
                return false;
            }
        }
        // Interval between rows.
        let interval = self.config.as_ref().map(|c| c.interval_ms).unwrap_or(0);
        if interval > 0 && now_ns.saturating_sub(self.last_write_ns) < interval * 1_000_000 {
            return false;
        }
        let Some(writer) = self.writer.as_mut() else {
            return false;
        };
        let (fps, frametime, avg, low1, low01) = match stats {
            Some(s) => (s.fps, s.frametime_ms, s.avg_fps, s.low1_fps, s.low01_fps),
            None => {
                // One frame since the last row: derive from the last delta.
                let delta = self.deltas.last().copied().unwrap_or(0) as f64 / 1e6;
                let fps = if delta > 0.0 { 1000.0 / delta } else { 0.0 };
                (fps, delta, fps, fps, fps)
            }
        };
        let line = format!(
            "{:.3},{:.2},{:.3},{:.2},{:.2},{:.2},{}\n",
            elapsed as f64 / 1e6,
            fps,
            frametime,
            avg,
            low1,
            low01,
            system_columns(metrics)
        );
        if writer.write_all(line.as_bytes()).is_err() {
            return false;
        }
        self.last_write_ns = now_ns;
        self.rows += 1;
        // Keep the buffered file fresh about once a second.
        if self.rows % 30 == 0 {
            let _ = writer.flush();
        }
        self.pending = true;
        true
    }

    /// Flushes buffered rows (called by the reaper thread).
    pub fn flush(&mut self) {
        if let Some(writer) = self.writer.as_mut() {
            let _ = writer.flush();
        }
    }

    pub fn status(&self) -> String {
        match (&self.path, &self.config) {
            (Some(path), _) => format!(
                "active=1 rows={} interval_ms={} file={}",
                self.rows,
                self.config.as_ref().map(|c| c.interval_ms).unwrap_or(0),
                path.display()
            ),
            (None, Some(config)) => format!(
                "active=0 rows=0 interval_ms={} folder={}",
                config.interval_ms,
                config.folder.display()
            ),
            (None, None) => "active=0 rows=0 configured=0".into(),
        }
    }
}

fn crate_app_name() -> String {
    if let Ok(comm) = fs::read_to_string("/proc/self/comm") {
        let name = comm.trim();
        if !name.is_empty() {
            return name.to_string();
        }
    }
    "game".into()
}

/// Reads a rusthud CSV log into (time_ms, frametime_ms) points plus any
/// summary line found in the file. Used by the plotter and tests.
pub fn parse_csv(text: &str) -> (Vec<(f64, f64)>, Option<Summary>) {
    let mut points = Vec::new();
    let mut summary = None;
    let mut columns: Option<Vec<String>> = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("# summary") {
            let mut s = Summary::default();
            for part in rest.split_whitespace() {
                if let Some((key, value)) = part.split_once('=') {
                    let parsed = value.parse::<f64>().unwrap_or(0.0);
                    match key {
                        "frames" => s.frames = parsed as usize,
                        "seconds" => s.seconds = parsed,
                        "avg_fps" => s.avg_fps = parsed,
                        "low1_fps" => s.low1_fps = parsed,
                        "low01_fps" => s.low01_fps = parsed,
                        _ => {}
                    }
                }
            }
            summary = Some(s);
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        if columns.is_none() {
            let lower: Vec<String> = fields.iter().map(|f| f.to_ascii_lowercase()).collect();
            if lower.iter().any(|f| f == "time_ms") {
                columns = Some(lower);
                continue;
            }
            // No header: assume time_ms,fps,frametime_ms,...
            columns = Some(vec!["time_ms".into(), "fps".into(), "frametime_ms".into()]);
        }
        let cols = columns.as_ref().unwrap();
        let time = cols
            .iter()
            .position(|c| c == "time_ms")
            .and_then(|i| fields.get(i))
            .and_then(|v| v.trim().parse::<f64>().ok());
        let frametime = cols
            .iter()
            .position(|c| c == "frametime_ms")
            .and_then(|i| fields.get(i))
            .and_then(|v| v.trim().parse::<f64>().ok());
        if let (Some(t), Some(ft)) = (time, frametime) {
            points.push((t, ft));
        }
    }
    (points, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logger_path_for_test(dir: &Path) -> PathBuf {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "csv").unwrap_or(false))
            .collect();
        files.sort();
        files.pop().expect("a csv log")
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rusthud-log-{}-{}-{}",
            std::process::id(),
            tag,
            now_unix_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn stats(fps: f64, frametime: f64) -> FrameStats {
        FrameStats {
            fps,
            avg_fps: fps,
            low1_fps: fps - 1.0,
            low01_fps: fps - 2.0,
            frametime_ms: frametime,
            samples: 60,
            newest_ns: 0,
            span_ms: 1000.0,
        }
    }

    #[test]
    fn writes_rows_and_summary() {
        let dir = temp_dir("rows");
        let config = Config::parse(&format!(
            "output_folder={}\noutput_file=test.csv\nlog_versioning\n",
            dir.display()
        ))
        .unwrap();
        let mut logger = Logger::from_config(&config);
        assert!(logger.is_configured());
        assert!(!logger.is_active());
        let t0 = 1_000_000_000u64;
        logger.start(t0).unwrap();
        assert!(logger.is_active());
        let mut ts = t0;
        for i in 0..10 {
            ts += 16_666_667;
            assert!(logger.tick(ts, Some(&stats(60.0 + i as f64, 16.67))));
        }
        let summary = logger.stop().unwrap();
        assert_eq!(logger.rows(), 10);
        assert_eq!(summary.frames, 10);
        assert!((summary.avg_fps - 60.0).abs() < 0.1, "avg={}", summary.avg_fps);
        let text = fs::read_to_string(dir.join("test.csv")).unwrap();
        assert!(text.starts_with("# rusthud "));
        assert!(text.contains("time_ms,fps,frametime_ms,avg_fps,low1_fps,low01_fps"));
        let (points, parsed_summary) = parse_csv(&text);
        assert_eq!(points.len(), 10);
        assert!((points[0].1 - 16.67).abs() < 0.01);
        assert!(points[9].0 > points[0].0);
        let s = parsed_summary.expect("summary line");
        assert_eq!(s.frames, 10);
        assert!((s.avg_fps - 60.0).abs() < 0.2, "{}", s.avg_fps);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn interval_and_duration() {
        let dir = temp_dir("interval");
        let config = Config::parse(&format!(
            "output_folder={}\nlog_interval=100\nlog_duration=0.5\n",
            dir.display()
        ))
        .unwrap();
        let mut logger = Logger::from_config(&config);
        // autostart implied by log_duration
        let mut ts = 10_000_000_000u64;
        let mut rows = 0;
        for _ in 0..60 {
            ts += 16_666_667;
            if logger.tick(ts, Some(&stats(60.0, 16.67))) {
                rows += 1;
            }
        }
        // 0.5 s at 100 ms interval: at most ~5 rows, then it stops itself.
        assert!((4..=6).contains(&rows), "rows={rows}");
        assert!(!logger.is_active());
        let path = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let text = fs::read_to_string(path).unwrap();
        assert!(text.contains("# summary"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn autostart_delay() {
        let dir = temp_dir("autostart");
        let config = Config::parse(&format!("output_folder={}\nautostart_log=1\n", dir.display())).unwrap();
        let mut logger = Logger::from_config(&config);
        logger.tick(1_000_000_000, None);
        logger.tick(1_500_000_000, None);
        assert!(!logger.is_active(), "not before 1 s");
        logger.tick(2_100_000_000, None);
        assert!(logger.is_active(), "started after the delay");
        assert!(logger.tick(2_116_666_667, Some(&stats(60.0, 16.67))));
        assert_eq!(logger.rows(), 1);
        logger.stop();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn toggle_and_missing_folder() {
        let config = Config::parse("fps\n").unwrap();
        let mut logger = Logger::from_config(&config);
        assert!(!logger.is_configured());
        assert!(logger.start(0).is_err());
        assert!(logger.toggle(0).is_err());

        let dir = temp_dir("toggle");
        let config = Config::parse(&format!("output_folder={}\n", dir.display())).unwrap();
        let mut logger = Logger::from_config(&config);
        assert!(logger.toggle(1_000).unwrap());
        assert!(logger.is_active());
        assert!(logger.tick(2_000, Some(&stats(60.0, 16.67))));
        let active = logger.toggle(3_000).unwrap();
        assert!(!active);
        assert!(!logger.is_active());
        assert!(logger.status().starts_with("active=0"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_name_is_timestamped() {
        let stem = default_file_stem("my game/x", 0);
        assert!(stem.starts_with("my_game_x_"));
        assert_eq!(stem.len(), "my_game_x_".len() + 19);
    }

    #[test]
    fn summary_percentiles() {
        let mut deltas = vec![16_666_667u64; 99];
        deltas.push(50_000_000); // one 50 ms spike among 100 frames
        let s = summarize(&deltas);
        assert_eq!(s.frames, 100);
        assert!(s.avg_fps > 40.0 && s.avg_fps < 60.0, "{}", s.avg_fps);
        assert!(s.low1_fps < 25.0, "1% low should see the spike: {}", s.low1_fps);
        assert!(summarize(&[]).frames == 0);
    }

    #[test]
    fn system_columns_are_written() {
        use rusthud_metrics::*;
        let dir = temp_dir("syscols");
        let config = Config::parse(&format!(
            "output_folder={}\nlog_interval=0\n",
            dir.display()
        ))
        .unwrap();
        let mut logger = Logger::from_config(&config);
        let now = 1_000_000_000u64;
        logger.start(now).unwrap();
        let metrics = Metrics {
            cpu: CpuMetrics { percent: 25.5, per_core: vec![], temp: Some(61.2), freq_mhz: Some(4200.0), load: [0.5, 0.4, 0.3] },
            gpu: GpuMetrics { name: "Test".into(), percent: Some(40.0), temp: Some(33.5),
                vram_used_mb: Some(1024.0), vram_total_mb: Some(8192.0), power_w: Some(55.5),
                power_limit_w: Some(220.0), fan_percent: Some(30.0), core_clock_mhz: Some(1800.0),
                mem_clock_mhz: Some(7000.0) },
            ram: MemoryMetrics { total_mb: 16384.0, used_mb: 4096.0, percent: 25.0, swap_total_mb: 0.0, swap_used_mb: 0.0, swap_percent: 0.0 },
            disk: DiskMetrics { percent: 50.0, used_gb: 100.0, total_gb: 200.0, temp: None, read_mib_s: 1.25, write_mib_s: 0.5 },
            net: NetMetrics { rx_kib_s: 100.0, tx_kib_s: 5.5 },
            process: None,
            fps: None,
        };
        assert!(logger.tick_with_metrics(now + 16_666_667, Some(&stats(60.0, 16.67)), Some(&metrics)));
        logger.stop();
        let text = fs::read_to_string(logger_path_for_test(&dir)).unwrap();
        let header = text.lines().find(|l| l.starts_with("time_ms,")).unwrap();
        assert!(header.contains("cpu_load") && header.contains("gpu_temp") && header.ends_with("net_tx_kib_s"));
        let row = text.lines().find(|l| l.starts_with("16.667,")).unwrap();
        let cols: Vec<&str> = row.split(',').collect();
        assert_eq!(cols.len(), 6 + SYSTEM_COLUMNS.len(), "{row}");
        assert_eq!(cols[6], "25.5");
        assert_eq!(cols[7], "61.2");
        assert_eq!(cols[8], "4200");
        assert_eq!(cols[9], "40.0");
        assert_eq!(cols[10], "33.5");
        assert_eq!(cols[11], "55.5");
        assert_eq!(cols[21], "100.0");
        // Without metrics the columns are empty, not zeros.
        let _ = fs::remove_file(logger_path_for_test(&dir));
        let mut logger = Logger::from_config(&config);
        logger.start(now + 1000).unwrap();
        logger.tick(now + 2000, Some(&stats(60.0, 16.67)));
        logger.stop();
        let text = fs::read_to_string(logger_path_for_test(&dir)).unwrap();
        let row = text.lines().find(|l| l.contains(",60.00,")).unwrap();
        assert!(row.ends_with(&",".repeat(SYSTEM_COLUMNS.len())), "{row}");
        // parse_csv still finds frametime points in the new layout.
        let (points, _) = parse_csv(&text);
        assert!(!points.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_csv_without_header() {
        let (points, summary) = parse_csv("0,60,16.67\n100,59,16.9\n");
        assert_eq!(points.len(), 2);
        assert_eq!(points[0], (0.0, 16.67));
        assert!(summary.is_none());
    }
}
