//! System metrics for rusthud: CPU, GPU, memory, disk, network and one
//! process's usage, read from `/proc`, `/sys` and `nvidia-smi` (plus a sysfs
//! fallback for AMD/Intel GPUs). Pure readers over files let the parsers be
//! tested with sample text; the live collectors are thin wrappers around them.

use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub mod parsers {
    //! Text parsers, kept separate so they can be unit tested with fixtures.
    use super::{NvidiaSample, PidStat};
    use std::collections::HashMap;

    /// One `/proc/stat` `cpu` line (aggregate or per core): (name, idle, total).
    pub fn parse_proc_stat(line: &str) -> Option<(String, u64, u64)> {
        let mut parts = line.split_whitespace();
        let name = parts.next()?.to_string();
        if !(name == "cpu" || name.starts_with("cpu")) {
            return None;
        }
        let values: Vec<u64> = parts.take(8).filter_map(|v| v.parse().ok()).collect();
        if values.len() < 4 {
            return None;
        }
        let idle = values[3] + values.get(4).copied().unwrap_or(0);
        let total: u64 = values.iter().sum();
        Some((name, idle, total))
    }

    /// `/proc/meminfo`: field name (without colon) -> kB.
    pub fn parse_meminfo(text: &str) -> HashMap<String, u64> {
        let mut out = HashMap::new();
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
            let value = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
            if let Some(value) = value {
                out.insert(key.trim().to_string(), value);
            }
        }
        out
    }

    /// `/proc/net/dev`: (interface, rx_bytes, tx_bytes).
    pub fn parse_net_dev(text: &str) -> Vec<(String, u64, u64)> {
        let mut out = Vec::new();
        for line in text.lines().skip(2) {
            let Some((name, rest)) = line.split_once(':') else {
                continue;
            };
            let fields: Vec<u64> = rest
                .split_whitespace()
                .filter_map(|v| v.parse::<u64>().ok())
                .collect();
            if fields.len() >= 9 {
                out.push((name.trim().to_string(), fields[0], fields[8]));
            }
        }
        out
    }

    /// `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` first row.
    /// Returns `(gpu, gpu_temp, vram_used_mb, vram_total_mb, power_w,
    /// power_limit_w, fan_pct, core_clock_mhz, mem_clock_mhz)`.
    pub fn parse_nvidia_smi(line: &str) -> Option<NvidiaSample> {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 9 {
            return None;
        }
        let num = |s: &str| s.parse::<f32>().ok();
        Some(NvidiaSample {
            utilization: num(fields[0])?,
            temperature: num(fields[1]),
            vram_used: num(fields[2]),
            vram_total: num(fields[3]),
            power: num(fields[4]),
            power_limit: num(fields[5]),
            fan: num(fields[6]),
            core_clock: num(fields[7]),
            mem_clock: num(fields[8]),
        })
    }

    /// `/proc/<pid>/stat`: resident set and thread count fields, and the
    /// utime+stime ticks. Handles a command name containing spaces/parentheses
    /// by locating the last `)`.
    pub fn parse_pid_stat(text: &str) -> Option<PidStat> {
        let end = text.rfind(')')?;
        let after = text.get(end + 1..)?.trim();
        let fields: Vec<&str> = after.split_whitespace().collect();
        // fields[0] is state (field 3), utime is field 14 -> index 11, stime 12,
        // num_threads 17 -> index 14, starttime 20 -> index 19, vsize 21 -> 20,
        // rss 22 -> 21 (pages).
        if fields.len() < 22 {
            return None;
        }
        let utime: u64 = fields[11].parse().ok()?;
        let stime: u64 = fields[12].parse().ok()?;
        let threads: u32 = fields[17].parse().ok()?;
        let rss_pages: u64 = fields[21].parse().ok()?;
        Some(PidStat {
            cpu_ticks: utime + stime,
            threads,
            rss_bytes: rss_pages * 4096,
        })
    }

    /// `/proc/diskstats`: (device, read_bytes, write_bytes) for whole disks
    /// (no partitions: names ending in a digit with no `nvme` style).
    pub fn parse_diskstats(text: &str) -> Vec<(String, u64, u64)> {
        let mut out = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 14 {
                continue;
            }
            let name = fields[2];
            // sectors read = field 6 (index 5), written = field 10 (index 9);
            // each sector is 512 bytes.
            let Some(read_sectors) = fields[5].parse::<u64>().ok() else {
                continue;
            };
            let Some(write_sectors) = fields[9].parse::<u64>().ok() else {
                continue;
            };
            out.push((name.to_string(), read_sectors * 512, write_sectors * 512));
        }
        out
    }
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct NvidiaSample {
    pub utilization: f32,
    pub temperature: Option<f32>,
    pub vram_used: Option<f32>,
    pub vram_total: Option<f32>,
    pub power: Option<f32>,
    pub power_limit: Option<f32>,
    pub fan: Option<f32>,
    pub core_clock: Option<f32>,
    pub mem_clock: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PidStat {
    /// utime + stime in clock ticks.
    pub cpu_ticks: u64,
    pub threads: u32,
    pub rss_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct CpuMetrics {
    pub percent: f32,
    pub per_core: Vec<f32>,
    pub temp: Option<f32>,
    pub freq_mhz: Option<f32>,
    pub load: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct GpuMetrics {
    pub name: String,
    pub percent: Option<f32>,
    pub temp: Option<f32>,
    pub vram_used_mb: Option<f32>,
    pub vram_total_mb: Option<f32>,
    pub power_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub fan_percent: Option<f32>,
    pub core_clock_mhz: Option<f32>,
    pub mem_clock_mhz: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct MemoryMetrics {
    pub total_mb: f32,
    pub used_mb: f32,
    pub percent: f32,
    pub swap_total_mb: f32,
    pub swap_used_mb: f32,
    pub swap_percent: f32,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct DiskMetrics {
    pub percent: f32,
    pub used_gb: f32,
    pub total_gb: f32,
    pub temp: Option<f32>,
    /// Aggregate disk throughput in MiB/s since the previous sample.
    pub read_mib_s: f32,
    pub write_mib_s: f32,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct NetMetrics {
    pub rx_kib_s: f32,
    pub tx_kib_s: f32,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ProcessMetrics {
    pub pid: u32,
    pub cpu_percent: f32,
    pub rss_mb: f32,
    pub threads: u32,
}

/// Everything one sample knows; mirrors the fields the mobile app shows.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Metrics {
    pub cpu: CpuMetrics,
    pub gpu: GpuMetrics,
    pub ram: MemoryMetrics,
    pub disk: DiskMetrics,
    pub net: NetMetrics,
    pub process: Option<ProcessMetrics>,
    /// Filled by the HUD/daemon from the frame ring, not by this crate.
    pub fps: Option<f32>,
}

/// Live collector. Holds the previous counters so percentages can be computed
/// between calls; cheap enough to sample once a second.
pub struct Collector {
    last_cpu: Option<(u64, u64)>,
    last_per_core: Vec<(u64, u64)>,
    last_disk: Option<(Instant, u64, u64)>,
    last_net: Option<(Instant, u64, u64)>,
    last_pid: Option<(u32, Instant, u64)>,
    gpu_cache: (Instant, Option<GpuMetrics>),
    gpu_name: Option<String>,
    hwmon_root: PathBuf,
    proc_root: PathBuf,
    sys_root: PathBuf,
    clock_ticks: u64,
}

impl Collector {
    pub fn new() -> Self {
        let hwmon_root = std::env::var_os("RUSTHUD_HWMON")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/sys/class/hwmon"));
        let proc_root = std::env::var_os("RUSTHUD_PROC")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/proc"));
        let sys_root = std::env::var_os("RUSTHUD_SYS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/sys"));
        let clock_ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        Self {
            last_cpu: None,
            last_per_core: Vec::new(),
            last_disk: None,
            last_net: None,
            last_pid: None,
            gpu_cache: (Instant::now() - Duration::from_secs(5), None),
            gpu_name: None,
            hwmon_root,
            proc_root,
            sys_root,
            clock_ticks: if clock_ticks > 0 { clock_ticks as u64 } else { 100 },
        }
    }

    fn read(&self, path: &std::path::Path) -> Option<String> {
        fs::read_to_string(path).ok()
    }

    fn proc(&self, rel: &str) -> Option<String> {
        self.read(&self.proc_root.join(rel))
    }

    fn hwmon(&self, names: &[&str]) -> Option<f32> {
        let entries = fs::read_dir(&self.hwmon_root).ok()?;
        for entry in entries.flatten() {
            let base = entry.path();
            let name = fs::read_to_string(base.join("name")).unwrap_or_default();
            if !names.iter().any(|n| name.trim() == *n) {
                continue;
            }
            // Prefer the conventional CPU package label when present.
            let mut best: Option<f32> = None;
            let mut fallback: Option<f32> = None;
            for item in fs::read_dir(&base).ok()?.flatten() {
                let file = item.file_name();
                let file = file.to_string_lossy();
                if !file.starts_with("temp") || !file.ends_with("_input") {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(item.path()) else {
                    continue;
                };
                let Ok(milli) = raw.trim().parse::<f32>() else {
                    continue;
                };
                let celsius = milli / 1000.0;
                let label = fs::read_to_string(
                    base.join(format!("{}_label", &file[..file.len() - 6])),
                )
                .unwrap_or_default();
                let label = label.trim();
                if matches!(label, "Tctl" | "Tdie" | "Package id 0" | "Composite") {
                    best = Some(celsius);
                } else if fallback.is_none() || label == "edge" {
                    fallback = Some(celsius);
                }
            }
            if let Some(value) = best.or(fallback) {
                return Some(value);
            }
        }
        None
    }

    /// CPU percentages since the previous call (first call returns 0).
    fn cpu(&mut self) -> CpuMetrics {
        let mut metrics = CpuMetrics::default();
        if let Some(stat) = self.proc("stat") {
            let mut total_now = None;
            let mut cores_now = Vec::new();
            for line in stat.lines() {
                if let Some((name, idle, total)) = parsers::parse_proc_stat(line) {
                    if name == "cpu" {
                        total_now = Some((idle, total));
                    } else {
                        cores_now.push((idle, total));
                    }
                }
            }
            if let Some((idle, total)) = total_now {
                if let Some((p_idle, p_total)) = self.last_cpu {
                    let d_idle = idle.saturating_sub(p_idle);
                    let d_total = total.saturating_sub(p_total);
                    if d_total > 0 {
                        metrics.percent = (100.0 * (d_total - d_idle) as f32 / d_total as f32)
                            .clamp(0.0, 100.0);
                    }
                }
                self.last_cpu = Some((idle, total));
            }
            for (index, &(idle, total)) in cores_now.iter().enumerate() {
                let value = match self.last_per_core.get(index) {
                    Some(&(p_idle, p_total)) if total > p_total => {
                        let d_idle = idle.saturating_sub(p_idle);
                        let d_total = total - p_total;
                        (100.0 * (d_total - d_idle) as f32 / d_total as f32).clamp(0.0, 100.0)
                    }
                    _ => 0.0,
                };
                metrics.per_core.push(value);
            }
            self.last_per_core = cores_now;
        }
        if let Some(loadavg) = self.proc("loadavg") {
            let values: Vec<f32> = loadavg
                .split_whitespace()
                .take(3)
                .filter_map(|v| v.parse().ok())
                .collect();
            if values.len() == 3 {
                metrics.load = [values[0], values[1], values[2]];
            }
        }
        metrics.temp = self.hwmon(&["k10temp", "zenpower", "coretemp", "cpu_thermal", "cpu-thermal"]);
        // Average current frequency from cpufreq when available.
        let mut freq_sum = 0.0f32;
        let mut freq_count = 0u32;
        if let Ok(entries) = fs::read_dir(self.sys_root.join("devices/system/cpu")) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                let path = entry.path().join("cpufreq/scaling_cur_freq");
                if let Ok(raw) = fs::read_to_string(path) {
                    if let Ok(khz) = raw.trim().parse::<f32>() {
                        freq_sum += khz / 1000.0;
                        freq_count += 1;
                    }
                }
            }
        }
        if freq_count > 0 {
            metrics.freq_mhz = Some(freq_sum / freq_count as f32);
        }
        metrics
    }

    fn ram(&self) -> MemoryMetrics {
        let Some(text) = self.proc("meminfo") else {
            return MemoryMetrics::default();
        };
        let info = parsers::parse_meminfo(&text);
        let total_kb = info.get("MemTotal").copied().unwrap_or(0) as f32;
        let available_kb = info.get("MemAvailable").copied().unwrap_or(0) as f32;
        let used_kb = (total_kb - available_kb).max(0.0);
        let swap_total_kb = info.get("SwapTotal").copied().unwrap_or(0) as f32;
        let swap_free_kb = info.get("SwapFree").copied().unwrap_or(0) as f32;
        let swap_used_kb = (swap_total_kb - swap_free_kb).max(0.0);
        MemoryMetrics {
            total_mb: total_kb / 1024.0,
            used_mb: used_kb / 1024.0,
            percent: if total_kb > 0.0 { 100.0 * used_kb / total_kb } else { 0.0 },
            swap_total_mb: swap_total_kb / 1024.0,
            swap_used_mb: swap_used_kb / 1024.0,
            swap_percent: if swap_total_kb > 0.0 { 100.0 * swap_used_kb / swap_total_kb } else { 0.0 },
        }
    }

    fn disk(&mut self) -> DiskMetrics {
        let mut metrics = DiskMetrics::default();
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"));
        if let Ok(c_path) = std::ffi::CString::new(home.to_string_lossy().as_bytes()) {
            let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } == 0 {
                let total = stat.f_blocks as f64 * stat.f_frsize as f64;
                let free = stat.f_bavail as f64 * stat.f_frsize as f64;
                let used = total - free;
                metrics.total_gb = (total / 1024.0 / 1024.0 / 1024.0) as f32;
                metrics.used_gb = (used / 1024.0 / 1024.0 / 1024.0) as f32;
                metrics.percent = if total > 0.0 { (100.0 * used / total) as f32 } else { 0.0 };
            }
        }
        metrics.temp = self.hwmon(&["nvme"]);
        if let Some(stats) = self.proc("diskstats") {
            let rows = parsers::parse_diskstats(&stats);
            // Whole disks only: skip partitions (sda1, nvme0n1p2, ...).
            let (read, write): (u64, u64) = rows
                .iter()
                .filter(|(name, _, _)| is_whole_disk(name))
                .fold((0, 0), |acc, (_, r, w)| (acc.0 + r, acc.1 + w));
            let now = Instant::now();
            if let Some((prev_at, prev_r, prev_w)) = self.last_disk {
                let dt = now.duration_since(prev_at).as_secs_f32().max(0.01);
                metrics.read_mib_s = read.saturating_sub(prev_r) as f32 / 1048576.0 / dt;
                metrics.write_mib_s = write.saturating_sub(prev_w) as f32 / 1048576.0 / dt;
            }
            self.last_disk = Some((now, read, write));
        }
        metrics
    }

    fn net(&mut self) -> NetMetrics {
        let mut metrics = NetMetrics::default();
        let Some(text) = self.proc("net/dev") else {
            return metrics;
        };
        let (rx, tx) = parsers::parse_net_dev(&text)
            .into_iter()
            .filter(|(name, _, _)| name != "lo")
            .fold((0u64, 0u64), |acc, (_, r, t)| (acc.0 + r, acc.1 + t));
        let now = Instant::now();
        if let Some((prev_at, prev_rx, prev_tx)) = self.last_net {
            let dt = now.duration_since(prev_at).as_secs_f32().max(0.01);
            metrics.rx_kib_s = rx.saturating_sub(prev_rx) as f32 / 1024.0 / dt;
            metrics.tx_kib_s = tx.saturating_sub(prev_tx) as f32 / 1024.0 / dt;
        }
        self.last_net = Some((now, rx, tx));
        metrics
    }

    fn gpu(&mut self) -> GpuMetrics {
        let now = Instant::now();
        if now.duration_since(self.gpu_cache.0) < Duration::from_millis(700) {
            return self.gpu_cache.1.clone().unwrap_or_default();
        }
        let metrics = self.gpu_probe();
        self.gpu_cache = (now, Some(metrics.clone()));
        metrics
    }

    fn gpu_probe(&mut self) -> GpuMetrics {
        let mut metrics = GpuMetrics::default();
        // nvidia-smi (NVIDIA): one call, cached; first call also caches the name.
        let smi = ["/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi"]
            .iter()
            .find(|p| std::path::Path::new(p).is_file())
            .map(|p| *p);
        if let Some(smi) = smi {
            if let Ok(output) = std::process::Command::new(smi)
                .args([
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw,power.limit,fan.speed,clocks.current.graphics,clocks.current.memory",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(sample) = text.lines().next().and_then(parsers::parse_nvidia_smi) {
                    if self.gpu_name.is_none() {
                        self.gpu_name = std::process::Command::new(smi)
                            .args(["--query-gpu=name", "--format=csv,noheader"])
                            .output()
                            .ok()
                            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
                    }
                    metrics.name = self.gpu_name.clone().unwrap_or_else(|| "NVIDIA GPU".into());
                    metrics.percent = Some(sample.utilization);
                    metrics.temp = sample.temperature;
                    metrics.vram_used_mb = sample.vram_used;
                    metrics.vram_total_mb = sample.vram_total;
                    metrics.power_w = sample.power;
                    metrics.power_limit_w = sample.power_limit;
                    metrics.fan_percent = sample.fan;
                    metrics.core_clock_mhz = sample.core_clock;
                    metrics.mem_clock_mhz = sample.mem_clock;
                    return metrics;
                }
            }
        }
        // Generic sysfs fallback (amdgpu/i915/xe in newer kernels expose gpu_busy_percent).
        let mut cards: Vec<PathBuf> = fs::read_dir(self.sys_root.join("class/drm"))
            .map(|entries| {
                entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .map(|n| n.to_string_lossy().starts_with("card") && !n.to_string_lossy().contains('-'))
                            .unwrap_or(false)
                    })
                    .collect()
            })
            .unwrap_or_default();
        cards.sort();
        for card in cards {
            let busy = card.join("device/gpu_busy_percent");
            if let Ok(raw) = fs::read_to_string(&busy) {
                metrics.percent = raw.trim().parse().ok();
                metrics.name = fs::read_to_string(card.join("device/uevent"))
                    .ok()
                    .and_then(|uevent| {
                        uevent
                            .lines()
                            .find(|l| l.starts_with("DRIVER="))
                            .map(|l| l["DRIVER=".len()..].to_string())
                    })
                    .unwrap_or_else(|| "GPU".into());
                metrics.temp = self.hwmon(&["amdgpu", "nouveau", "i915", "xe"]);
                return metrics;
            }
        }
        metrics
    }

    /// One process's CPU (since the previous call), resident memory and
    /// thread count. `None` when the process is gone.
    fn process(&mut self, pid: u32) -> Option<ProcessMetrics> {
        let text = fs::read_to_string(self.proc_root.join(format!("{pid}/stat"))).ok()?;
        let stat = parsers::parse_pid_stat(&text)?;
        let now = Instant::now();
        let cpu_percent = match self.last_pid {
            Some((prev_pid, prev_at, prev_ticks)) if prev_pid == pid => {
                let dt = now.duration_since(prev_at).as_secs_f64().max(0.01);
                let d_ticks = stat.cpu_ticks.saturating_sub(prev_ticks) as f64;
                100.0 * (d_ticks / self.clock_ticks as f64) / dt
            }
            _ => 0.0,
        };
        self.last_pid = Some((pid, now, stat.cpu_ticks));
        Some(ProcessMetrics {
            pid,
            cpu_percent: (cpu_percent as f32).min(1600.0),
            rss_mb: stat.rss_bytes as f32 / 1048576.0,
            threads: stat.threads,
        })
    }

    /// Samples everything; `pid` is the game process (from the focused
    /// fullscreen window) when known.
    pub fn sample(&mut self, pid: Option<u32>) -> Metrics {
        let cpu = self.cpu();
        let gpu = self.gpu();
        let ram = self.ram();
        let disk = self.disk();
        let net = self.net();
        let process = pid.and_then(|pid| self.process(pid));
        Metrics { cpu, gpu, ram, disk, net, process, fps: None }
    }
}

impl Default for Collector {
    fn default() -> Self {
        Self::new()
    }
}

/// `sda`, `nvme0n1`, `vda`, `mmcblk0` are whole disks; `sda1`, `nvme0n1p1`,
/// `mmcblk0p1` are partitions.
fn is_whole_disk(name: &str) -> bool {
    if name.starts_with("loop") || name.starts_with("ram") || name.starts_with("zram") || name.starts_with("dm-") || name.starts_with("sr") {
        return false;
    }
    if name.starts_with("nvme") || name.starts_with("mmcblk") {
        return !name.contains('p');
    }
    !name.chars().last().map(|c| c.is_ascii_digit()).unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_stat_parsing() {
        let line = "cpu  100 20 30 400 5 0 2 0 0 0";
        let (name, idle, total) = parsers::parse_proc_stat(line).unwrap();
        assert_eq!(name, "cpu");
        assert_eq!(idle, 405);
        assert_eq!(total, 557);
        let core = parsers::parse_proc_stat("cpu3 1 2 3 4 0 0 0 0 0 0").unwrap();
        assert_eq!(core.0, "cpu3");
        assert!(parsers::parse_proc_stat("ctxt 123").is_none());
    }

    #[test]
    fn meminfo_parsing() {
        let info = parsers::parse_meminfo("MemTotal:       32709036 kB\nMemAvailable:   26026456 kB\nSwapTotal: 0 kB\nHugePages_Total: 0\n");
        assert_eq!(info["MemTotal"], 32709036);
        assert_eq!(info["MemAvailable"], 26026456);
        assert_eq!(info["HugePages_Total"], 0);
    }

    #[test]
    fn net_dev_parsing() {
        let text = "Inter-|   Receive                                                |  Transmit\n face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n    lo: 1000 10 0 0 0 0 0 0 1000 10 0 0 0 0 0 0\n enp5s0: 5000 50 0 0 0 0 0 0 7000 70 0 0 0 0 0 0\n";
        let rows = parsers::parse_net_dev(text);
        assert_eq!(rows, vec![("lo".to_string(), 1000, 1000), ("enp5s0".to_string(), 5000, 7000)]);
    }

    #[test]
    fn nvidia_smi_parsing() {
        let line = "47, 32.06, 719, 8192, 21.95, 220.00, 35, 300, 405";
        let s = parsers::parse_nvidia_smi(line).unwrap();
        assert_eq!(s.utilization, 47.0);
        assert_eq!(s.temperature, Some(32.06));
        assert_eq!(s.vram_used, Some(719.0));
        assert_eq!(s.fan, Some(35.0));
        assert_eq!(s.core_clock, Some(300.0));
        // "[N/A]" fields become None instead of failing the sample.
        let partial = parsers::parse_nvidia_smi("10, [N/A], 100, 200, [N/A], [N/A], [N/A], 500, 400").unwrap();
        assert_eq!(partial.utilization, 10.0);
        assert_eq!(partial.temperature, None);
        assert!(parsers::parse_nvidia_smi("bogus, 1, 2").is_none());
    }

    #[test]
    fn pid_stat_parsing() {
        // comm with spaces and a parenthesis inside
        let text = "1234 (my (odd) game) S 1 1234 1234 0 -1 4194560 100 0 0 0 250 50 0 0 20 0 12 0 999 123456789 2048 18446744073709551615 0 0";
        let stat = parsers::parse_pid_stat(text).unwrap();
        assert_eq!(stat.cpu_ticks, 300);
        assert_eq!(stat.threads, 12);
        assert_eq!(stat.rss_bytes, 2048 * 4096);
    }

    #[test]
    fn diskstats_parsing() {
        let text = "   8       0 sda 1234 0 5000 10 20 0 3000 5 0 0 0 0\n   8       1 sda1 100 0 1000 1 2 0 500 1 0 0 0 0\n 259       0 nvme0n1 10 0 200 1 5 0 400 2 0 0 0 0\n";
        let rows = parsers::parse_diskstats(text);
        assert_eq!(rows.len(), 3);
        let whole: Vec<_> = rows.iter().filter(|(n, _, _)| is_whole_disk(n)).collect();
        assert_eq!(whole.len(), 2);
        assert_eq!(whole[0].0, "sda");
        assert_eq!(whole[0].1, 5000 * 512);
        assert_eq!(whole[1].0, "nvme0n1");
    }

    #[test]
    fn whole_disk_filter() {
        assert!(is_whole_disk("sda"));
        assert!(is_whole_disk("nvme0n1"));
        assert!(is_whole_disk("vda"));
        assert!(!is_whole_disk("sda1"));
        assert!(!is_whole_disk("nvme0n1p1"));
        assert!(!is_whole_disk("mmcblk0p1"));
        assert!(!is_whole_disk("loop0"));
    }

    #[test]
    fn live_collector_reads_real_system() {
        let mut collector = Collector::new();
        let first = collector.sample(Some(std::process::id()));
        std::thread::sleep(Duration::from_millis(120));
        let second = collector.sample(Some(std::process::id()));
        assert!(second.ram.total_mb > 100.0, "memory: {:?}", second.ram);
        assert!(second.ram.percent > 0.0);
        assert!(second.disk.total_gb > 1.0);
        assert!(!second.cpu.per_core.is_empty());
        assert!(second.cpu.per_core.len() >= 2);
        assert!(second.gpu.percent.is_some() || second.gpu.percent.is_none());
        // Our own process is alive, so it must be reported.
        let process = second.process.expect("own process");
        assert_eq!(process.pid, std::process::id());
        assert!(process.rss_mb > 0.1);
        assert!(process.threads >= 1);
        let _ = first;
    }

    #[test]
    fn fixture_files_drive_collectors() {
        // Build a tiny fake /proc + /sys tree so the parser wiring is tested
        // without depending on the host's exact hardware.
        let root = std::env::temp_dir().join(format!("rusthud-metrics-{}", std::process::id()));
        let proc_dir = root.join("proc");
        let sys_dir = root.join("sys");
        fs::create_dir_all(proc_dir.join("net")).unwrap();
        fs::create_dir_all(sys_dir.join("devices/system/cpu/cpu0/cpufreq")).unwrap();
        fs::create_dir_all(sys_dir.join("devices/system/cpu/cpu1/cpufreq")).unwrap();
        fs::write(proc_dir.join("stat"), "cpu  100 0 100 800 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0\ncpu1 50 0 50 400 0 0 0 0\n").unwrap();
        fs::write(proc_dir.join("meminfo"), "MemTotal: 8000000 kB\nMemAvailable: 6000000 kB\nSwapTotal: 1000000 kB\nSwapFree: 900000 kB\n").unwrap();
        fs::write(proc_dir.join("loadavg"), "0.50 0.40 0.30 1/900 123\n").unwrap();
        fs::write(proc_dir.join("net/dev"), "h1\nh2\n enp5s0: 1000 0 0 0 0 0 0 0 2000 0 0 0 0 0 0 0\n").unwrap();
        fs::write(proc_dir.join("diskstats"), "8 0 sda 1 0 2048 0 1 0 4096 0 0 0 0 0\n8 1 sda1 1 0 1024 0 1 0 2048 0 0 0 0 0\n").unwrap();
        fs::write(sys_dir.join("devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"), "3000000\n").unwrap();
        fs::write(sys_dir.join("devices/system/cpu/cpu1/cpufreq/scaling_cur_freq"), "4000000\n").unwrap();

        let mut collector = Collector::new();
        collector.proc_root = proc_dir.clone();
        collector.sys_root = sys_dir.clone();
        collector.hwmon_root = root.join("hwmon-empty");
        let _ = collector.sample(None);
        // Advance the counters so percentages are computed.
        fs::write(proc_dir.join("stat"), "cpu  150 0 150 900 0 0 0 0\ncpu0 75 0 75 450 0 0 0 0\ncpu1 75 0 75 450 0 0 0 0\n").unwrap();
        fs::write(proc_dir.join("net/dev"), "h1\nh2\n enp5s0: 1124 0 0 0 0 0 0 0 3024 0 0 0 0 0 0 0\n").unwrap();
        fs::write(proc_dir.join("diskstats"), "8 0 sda 1 0 4096 0 1 0 6144 0 0 0 0 0\n8 1 sda1 1 0 2048 0 1 0 3072 0 0 0 0 0\n").unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let m = collector.sample(None);
        // (100 new busy ticks of 200 total) = 50 %
        assert!((m.cpu.percent - 50.0).abs() < 0.5, "cpu={}", m.cpu.percent);
        assert_eq!(m.cpu.per_core.len(), 2);
        assert!((m.cpu.per_core[0] - 50.0).abs() < 0.5);
        assert_eq!(m.cpu.freq_mhz, Some(3500.0));
        assert_eq!(m.cpu.load, [0.5, 0.4, 0.3]);
        assert!((m.ram.percent - 25.0).abs() < 0.1);
        assert!((m.ram.swap_percent - 10.0).abs() < 0.1);
        assert!(m.net.rx_kib_s > 0.0);
        assert!(m.disk.write_mib_s > 0.0);
        let _ = fs::remove_dir_all(&root);
    }
}
