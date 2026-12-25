//! `rusthud` — command line front end for the early rusthud stack.
//!
//! Phase 1 commands:
//!   rusthud stats [--pid N] [--window SECS] [--json]
//!   rusthud watch [--pid N] [--window SECS] [--interval MS]
//!   rusthud run -- COMMAND [ARGS...]   (sets RUSTHUD=1 and execs; for Vulkan)
//!   rusthud config FILE                (parse and echo a config file)
//!   rusthud version

use rusthud_core::{find_ring_files, ring_file_name, stats_from_frames, FrameStats, RingReader};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

const HELP: &str = "\
rusthud — frame-time counter and (soon) overlay for Linux games

USAGE:
    rusthud stats [--pid PID] [--window SECONDS] [--json]
    rusthud watch [--pid PID] [--window SECONDS] [--interval MS] [--json]
    rusthud run [--] PROGRAM [ARGS...]
    rusthud metrics [--json] [--watch] [--interval MS] [--pid PID]
    rusthud ctl [--pid PID] [--socket FILE] COMMAND [ARGS...]
    rusthud plot [--out FILE.svg] [--title TITLE] LOG.csv|FOLDER...
    rusthud editor [--config FILE]
    rusthud config [--layered] [FILE]
    rusthud version
    rusthud help

stats   Print FPS, average, 1% low and 0.1% low from the newest game's ring
        (or the process given with --pid).
watch   Repeat stats every --interval milliseconds (default 500) until killed.
run     Start PROGRAM with RUSTHUD=1 so the installed Vulkan layer records its
        presents. OpenGL needs the shim wrapper (later phase); Vulkan games
        started from Steam pick the layer up from the environment too.
metrics Print CPU/GPU/RAM/disk/network metrics once (or keep printing with
        --watch); --json gives one object per line for other programs.
ctl     Talk to a running game's control socket: status, hud on|off|toggle,
        preset 0-4, next, prev, position <place>, reload,
        fps_limit <n|off|next>, vsync <mode>, gl_vsync <n>, log on|off|toggle.
editor  Open the settings window (HUD style, colours, metrics, layout) with a
        live preview; Save writes rusthud.conf, Save + apply reloads the game.
plot    Draw one or more CSV logs (written with output_folder in the config)
        into an SVG frametime chart; folders contribute their *.csv files.
config  Parse a rusthud config file and show what was understood.
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        None | Some("help") | Some("--help") | Some("-h") => {
            print!("{HELP}");
            0
        }
        Some("version") | Some("--version") => {
            println!("rusthud {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("stats") => cmd_stats(&args[1..]),
        Some("watch") => cmd_watch(&args[1..]),
        Some("run") => cmd_run(&args[1..]),
        Some("metrics") => cmd_metrics(&args[1..]),
        Some("ctl") => cmd_ctl(&args[1..]),
        Some("plot") => cmd_plot(&args[1..]),
        Some("editor") => cmd_editor(&args[1..]),
        Some("config") => cmd_config(&args[1..]),
        Some(other) => {
            // Wrapper form (`rusthud %command%` in Steam launch options): if
            // the first word is an executable on PATH (or a path), run it as
            // `rusthud run -- ...`; otherwise it was a mistyped command.
            let runnable = other.contains('/') || resolve_program(other).is_some();
            if runnable {
                cmd_run(&args)
            } else {
                eprintln!("rusthud: unknown command {other:?} (try `rusthud help`)");
                2
            }
        }
    };
    std::process::exit(code);
}

struct Options {
    pid: Option<u32>,
    window: f64,
    interval_ms: u64,
    json: bool,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut opts = Options {
        pid: None,
        window: 1.0,
        interval_ms: 500,
        json: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                i += 1;
                let value = args.get(i).ok_or("--pid needs a value")?;
                opts.pid = Some(value.parse().map_err(|_| format!("bad pid {value:?}"))?);
            }
            "--window" => {
                i += 1;
                let value = args.get(i).ok_or("--window needs a value")?;
                opts.window = value.parse().map_err(|_| format!("bad window {value:?}"))?;
                if !(0.05..=60.0).contains(&opts.window) {
                    return Err("--window must be between 0.05 and 60 seconds".into());
                }
            }
            "--interval" => {
                i += 1;
                let value = args.get(i).ok_or("--interval needs a value")?;
                opts.interval_ms = value.parse().map_err(|_| format!("bad interval {value:?}"))?;
                opts.interval_ms = opts.interval_ms.clamp(50, 10_000);
            }
            "--json" => opts.json = true,
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 1;
    }
    Ok(opts)
}

fn ring_path_for(pid: Option<u32>) -> Result<PathBuf, String> {
    match pid {
        Some(pid) => {
            let name = ring_file_name(pid);
            for dir in rusthud_core::runtime_dirs() {
                let candidate = dir.join(&name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
            Err(format!(
                "no rusthud ring for pid {pid} (is the game running with RUSTHUD=1?)"
            ))
        }
        None => find_ring_files()
            .into_iter()
            .next()
            .ok_or_else(|| "no rusthud ring found (start a game with RUSTHUD=1)".into()),
    }
}

fn sample(pid: Option<u32>, window: f64) -> Result<(u32, u64, Option<FrameStats>), String> {
    let path = ring_path_for(pid)?;
    let reader = RingReader::open(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    // 30 seconds at 1000 Hz is far more than the ring holds; snapshot gives
    // us the whole ring and the window trims it.
    let frames = reader.snapshot(reader.capacity() as usize);
    let stats = stats_from_frames(&frames, window);
    Ok((reader.pid(), reader.present_count(), stats))
}

fn format_stats(pid: u32, presents: u64, stats: Option<FrameStats>) -> String {
    match stats {
        Some(s) => format!(
            "pid {pid}  {:>6.1} FPS  avg {:>6.1}  1% low {:>6.1}  0.1% low {:>6.1}  frame {:>5.2} ms  ({} frames, {:.0} ms)",
            s.fps, s.avg_fps, s.low1_fps, s.low01_fps, s.frametime_ms, s.samples, s.span_ms
        ),
        None => format!("pid {pid}  (waiting for frames, {presents} presents so far)"),
    }
}

fn stats_json(pid: u32, presents: u64, stats: Option<FrameStats>) -> String {
    match stats {
        Some(s) => serde_json::json!({
            "pid": pid,
            "presents": presents,
            "fps": s.fps,
            "avgFps": s.avg_fps,
            "low1Fps": s.low1_fps,
            "low01Fps": s.low01_fps,
            "frametimeMs": s.frametime_ms,
            "samples": s.samples,
            "spanMs": s.span_ms,
            "newestNs": s.newest_ns,
        })
        .to_string(),
        None => serde_json::json!({
            "pid": pid,
            "presents": presents,
            "fps": null,
        })
        .to_string(),
    }
}

fn cmd_stats(args: &[String]) -> i32 {
    let opts = match parse_options(args) {
        Ok(opts) => opts,
        Err(message) => {
            eprintln!("rusthud stats: {message}");
            return 2;
        }
    };
    match sample(opts.pid, opts.window) {
        Ok((pid, presents, stats)) => {
            if opts.json {
                println!("{}", stats_json(pid, presents, stats));
            } else {
                println!("{}", format_stats(pid, presents, stats));
            }
            0
        }
        Err(message) => {
            eprintln!("rusthud stats: {message}");
            1
        }
    }
}

fn cmd_watch(args: &[String]) -> i32 {
    let opts = match parse_options(args) {
        Ok(opts) => opts,
        Err(message) => {
            eprintln!("rusthud watch: {message}");
            return 2;
        }
    };
    let mut last_path: Option<PathBuf> = None;
    loop {
        match ring_path_for(opts.pid) {
            Ok(path) => {
                if last_path.as_ref() != Some(&path) {
                    last_path = Some(path.clone());
                }
                match RingReader::open(&path) {
                    Ok(reader) => {
                        let frames = reader.snapshot(reader.capacity() as usize);
                        let stats = stats_from_frames(&frames, opts.window);
                        if opts.json {
                            println!("{}", stats_json(reader.pid(), reader.present_count(), stats));
                        } else if stats.is_some() {
                            println!("{}", format_stats(reader.pid(), reader.present_count(), stats));
                        }
                    }
                    Err(error) => {
                        if !opts.json {
                            eprintln!("rusthud watch: {error}");
                        }
                    }
                }
            }
            Err(message) => {
                if !opts.json {
                    eprintln!("rusthud watch: {message}");
                }
            }
        }
        std::thread::sleep(Duration::from_millis(opts.interval_ms));
    }
}

/// The LD_PRELOAD path for the OpenGL shim.
///
/// The installed layout has `lib/` (and `lib64/`) plus `lib32/` copies of
/// `librusthud_gl.so`; glibc's loader expands `$LIB` in LD_PRELOAD to `lib`
/// in a 64-bit process and `lib32` in a 32-bit one. One value therefore works
/// for native games of either class and for Proton/Wine wrappers, which are
/// scripts that spawn both 64-bit and 32-bit processes.
fn gl_shim_preload() -> Option<String> {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    let base = data.join("rusthud");
    let has_64 = base.join("lib/librusthud_gl.so").is_file() || base.join("lib64/librusthud_gl.so").is_file();
    let has_32 = base.join("lib32/librusthud_gl.so").is_file();
    if has_64 && has_32 {
        // glibc expands $LIB to `lib` (x86_64) or `lib32` (i386); both
        // directories contain the shim.
        return Some(format!("{}/$LIB/librusthud_gl.so", base.display()));
    }
    // Older/partial installs: plain 64-bit library when it exists.
    let plain = base.join("librusthud_gl.so");
    if plain.is_file() {
        return Some(plain.display().to_string());
    }
    None
}

/// Resolves a command name through PATH (for the ELF-class probe).
fn resolve_program(name: &str) -> Option<PathBuf> {
    if name.contains('/') {
        return Some(PathBuf::from(name));
    }
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(name))
            .find(|p| p.is_file())
    })
}

fn cmd_run(args: &[String]) -> i32 {
    let mut program = args;
    if program.first().map(String::as_str) == Some("--") {
        program = &program[1..];
    }
    let Some((command, rest)) = program.split_first() else {
        eprintln!("rusthud run: missing program (usage: rusthud run -- PROGRAM [ARGS...])");
        return 2;
    };
    // RUSTHUD=1 enables the Vulkan implicit layer; LD_PRELOAD brings in the
    // OpenGL shim (ignored by Vulkan-only programs). Both are harmless when
    // the program uses neither API.
    let mut cmd = Command::new(command);
    cmd.args(rest).env("RUSTHUD", "1");
    let _ = resolve_program(command);
    if let Some(gl) = gl_shim_preload() {
        let previous = std::env::var("LD_PRELOAD").unwrap_or_default();
        if !previous.split(':').any(|p| p == gl || p.ends_with("/librusthud_gl.so")) {
            let value = if previous.is_empty() {
                gl.clone()
            } else {
                format!("{gl}:{previous}")
            };
            cmd.env("LD_PRELOAD", value);
        }
    }
    let status = cmd.status();
    match status {
        Ok(status) => status.code().unwrap_or(1),
        Err(error) => {
            eprintln!("rusthud run: cannot start {command}: {error}");
            1
        }
    }
}

fn cmd_metrics(args: &[String]) -> i32 {
    let mut watch = false;
    let mut json = false;
    let mut interval_ms = 1000u64;
    let mut pid: Option<u32> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--watch" => watch = true,
            "--json" => json = true,
            "--interval" => {
                i += 1;
                interval_ms = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(1000).clamp(100, 10_000);
            }
            "--pid" => {
                i += 1;
                pid = args.get(i).and_then(|v| v.parse().ok());
            }
            other => {
                eprintln!("rusthud metrics: unknown option {other:?}");
                return 2;
            }
        }
        i += 1;
    }
    let mut collector = rusthud_metrics::Collector::new();
    // Prime the counters so the first printed sample already has percentages.
    let _ = collector.sample(pid);
    std::thread::sleep(Duration::from_millis(120));
    loop {
        let metrics = collector.sample(pid);
        if json {
            match serde_json::to_string(&metrics) {
                Ok(line) => println!("{line}"),
                Err(error) => {
                    eprintln!("rusthud metrics: {error}");
                    return 1;
                }
            }
        } else {
            println!(
                "CPU {:>5.1}% {:>5.1}C {:.1}GHz load {:.2}  |  GPU {} {:>3.0}% {:>4.1}C {:.0}W fan {:.0}% {:.0}MHz  |  RAM {:>4.1}%  DISK {:>4.1}% R{:.1} W{:.1} MiB/s  |  NET {:.0}/{:.0} KiB/s",
                metrics.cpu.percent,
                metrics.cpu.temp.unwrap_or(0.0),
                metrics.cpu.freq_mhz.unwrap_or(0.0) / 1000.0,
                metrics.cpu.load[0],
                if metrics.gpu.name.is_empty() { "GPU".to_string() } else { metrics.gpu.name.clone() },
                metrics.gpu.percent.unwrap_or(0.0),
                metrics.gpu.temp.unwrap_or(0.0),
                metrics.gpu.power_w.unwrap_or(0.0),
                metrics.gpu.fan_percent.unwrap_or(0.0),
                metrics.gpu.core_clock_mhz.unwrap_or(0.0),
                metrics.ram.percent,
                metrics.disk.percent,
                metrics.disk.read_mib_s,
                metrics.disk.write_mib_s,
                metrics.net.rx_kib_s,
                metrics.net.tx_kib_s,
            );
        }
        if !watch {
            return 0;
        }
        std::thread::sleep(Duration::from_millis(interval_ms));
    }
}

fn cmd_ctl(args: &[String]) -> i32 {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    let mut pid: Option<u32> = None;
    let mut socket: Option<PathBuf> = None;
    let mut words: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                i += 1;
                pid = args.get(i).and_then(|v| v.parse().ok());
            }
            "--socket" => {
                i += 1;
                socket = args.get(i).map(PathBuf::from);
            }
            other => words.push(other.to_string()),
        }
        i += 1;
    }
    let command = if words.is_empty() { "status".to_string() } else { words.join(" ") };
    let candidates: Vec<PathBuf> = match (&socket, pid) {
        (Some(path), _) => vec![path.clone()],
        (None, Some(pid)) => rusthud_core::runtime_dirs()
            .into_iter()
            .map(|d| d.join(format!("control-{pid}.sock")))
            .collect(),
        (None, None) => {
            let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
            for dir in rusthud_core::runtime_dirs() {
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for entry in entries.flatten() {
                        let name = entry.file_name().to_string_lossy().to_string();
                        if name.starts_with("control-") && name.ends_with(".sock") {
                            if let Ok(meta) = entry.metadata() {
                                if let Ok(modified) = meta.modified() {
                                    found.push((modified, entry.path()));
                                }
                            }
                        }
                    }
                }
            }
            found.sort_by(|a, b| b.0.cmp(&a.0));
            found.into_iter().map(|(_, path)| path).collect()
        }
    };
    for path in candidates {
        let Ok(mut stream) = UnixStream::connect(&path) else {
            continue;
        };
        if stream.write_all(format!("{command}\n").as_bytes()).is_err() {
            continue;
        }
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut reply = String::new();
        let mut reader = BufReader::new(&stream);
        let _ = reader.read_line(&mut reply);
        let reply = reply.trim();
        if let Some(rest) = reply.strip_prefix("ok ") {
            println!("{rest}");
            return 0;
        }
        if let Some(error) = reply.strip_prefix("error: ") {
            eprintln!("rusthud ctl: {error}");
            return 1;
        }
        eprintln!("rusthud ctl: no reply from {}", path.display());
        return 1;
    }
    eprintln!("rusthud ctl: no running rusthud process (is the game started with RUSTHUD=1?)");
    1
}

fn cmd_editor(args: &[String]) -> i32 {
    // The editor is a separate binary next to the CLI (or the cargo target).
    let mut exe = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("rusthud-editor")));
    if !exe.as_ref().map(|p| p.is_file()).unwrap_or(false) {
        exe = Some(PathBuf::from("rusthud-editor"));
    }
    let Some(exe) = exe else {
        eprintln!("rusthud editor: cannot locate rusthud-editor");
        return 1;
    };
    let status = std::process::Command::new(exe).args(args).status();
    match status {
        Ok(status) => status.code().unwrap_or(0),
        Err(error) => {
            eprintln!("rusthud editor: cannot start rusthud-editor: {error}");
            1
        }
    }
}

fn cmd_plot(args: &[String]) -> i32 {
    let mut out: Option<PathBuf> = None;
    let mut title = String::from("rusthud frametime");
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                out = args.get(i).map(PathBuf::from);
            }
            "--title" => {
                i += 1;
                if let Some(value) = args.get(i) {
                    title = value.clone();
                }
            }
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if inputs.is_empty() {
        eprintln!("rusthud plot: usage: rusthud plot [--out FILE.svg] [--title TITLE] LOG.csv|FOLDER...");
        return 2;
    }
    let files = rusthud_plot::collect_files(&inputs);
    if files.is_empty() {
        eprintln!("rusthud plot: no .csv files found");
        return 1;
    }
    let series = match rusthud_plot::load_series(&files) {
        Ok(series) => series,
        Err(error) => {
            eprintln!("rusthud plot: {error}");
            return 1;
        }
    };
    let svg = rusthud_plot::render_svg(&series, &title);
    match out {
        Some(path) => match rusthud_plot::write_svg(&path, &svg) {
            Ok(()) => {
                println!("wrote {} ({} series)", path.display(), series.len());
                0
            }
            Err(error) => {
                eprintln!("rusthud plot: cannot write {}: {error}", path.display());
                1
            }
        },
        None => {
            print!("{svg}");
            0
        }
    }
}

fn cmd_config(args: &[String]) -> i32 {
    if args.first().map(String::as_str) == Some("--layered") {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/"));
        let share = std::env::var_os("XDG_DATA_DIRS")
            .and_then(|v| v.to_string_lossy().split(':').next().map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/usr/share"));
        let app = std::env::var("RUSTHUD_APP").ok().or_else(|| {
            std::fs::read_to_string("/proc/self/comm")
                .ok()
                .map(|s| s.trim().to_string())
        });
        let env_config = std::env::var("RUSTHUD_CONFIG").ok();
        let env_file = std::env::var_os("RUSTHUD_CONFIGFILE").map(PathBuf::from);
        let (config, errors) = rusthud_config::load_layered(
            &home,
            &share,
            app.as_deref(),
            env_config.as_deref(),
            env_file.as_deref(),
        );
        for error in &errors {
            eprintln!("rusthud config: {error}");
        }
        for (key, value) in config.iter() {
            match value {
                Some(v) => println!("{key} = {v}"),
                None => println!("{key}"),
            }
        }
        return if errors.is_empty() { 0 } else { 1 };
    }
    let file = match args {
        [first, second] if first == "check" => Some(second.as_str()),
        [first] => Some(first.as_str()),
        _ => None,
    };
    let Some(file) = file else {
        eprintln!("rusthud config: usage: rusthud config FILE | rusthud config --layered");
        return 2;
    };
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("rusthud config: cannot read {file}: {error}");
            return 1;
        }
    };
    match rusthud_config::Config::parse(&text) {
        Ok(config) => {
            for (key, value) in config.iter() {
                match value {
                    Some(v) => println!("{key} = {v}"),
                    None => println!("{key}"),
                }
            }
            0
        }
        Err(error) => {
            eprintln!("rusthud config: {file}: {error}");
            1
        }
    }
}
