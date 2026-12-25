//! Shared pieces of rusthud: the frame-time ring shared between a game's
//! process (the Vulkan layer / OpenGL shim) and readers such as the `rusthud`
//! CLI and `rusthudd`, plus the statistics computed from it.
//!
//! The file is a fixed-size memory image, written by exactly one process (the
//! game) with a seqlock and read lock-free by anyone who can open it:
//!
//! ```text
//! offset  0  header   magic u64, version u32, header_size u32,
//!                     pid u32, capacity u32 (power of two), created_ns u64
//! offset 64  sync     seq u64, head u64, presents u64, reserved
//! offset 128 ring     capacity x u64 nanoseconds (CLOCK_MONOTONIC), oldest
//!                     overwritten when full
//! ```
//!
//! Layout changes bump [`VERSION`]; readers refuse anything else.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAGIC: u64 = 0x5255_5354_4855_4431; // "RUSTHUD1"
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const RING_OFFSET: usize = 128;
pub const DEFAULT_CAPACITY: u32 = 8192; // 64 KiB of frame times
pub const MAX_CAPACITY: u32 = 1 << 20;

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 8;
const OFF_HEADER_SIZE: usize = 12;
const OFF_PID: usize = 16;
const OFF_CAPACITY: usize = 20;
const OFF_CREATED: usize = 24;

const OFF_SEQ: usize = HEADER_SIZE;
const OFF_HEAD: usize = HEADER_SIZE + 8;
const OFF_PRESENTS: usize = HEADER_SIZE + 16;

/// Directory name used under `$XDG_RUNTIME_DIR` and `$HOME/.cache`.
pub const DIR_NAME: &str = "rusthud";

/// Where a ring file may live, in order of preference. The cache fallback
/// matters inside Steam's Linux Runtime container, where `$XDG_RUNTIME_DIR`
/// may not exist even though `$HOME` is shared with the desktop.
pub fn runtime_dirs() -> Vec<PathBuf> {
    let mut runtime = Vec::new();
    let mut cache = Vec::new();
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
        if !dir.is_empty() {
            runtime.push(PathBuf::from(dir).join(DIR_NAME));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        cache.push(PathBuf::from(home).join(".cache").join(DIR_NAME));
    }
    // Steam's pressure-vessel container (Steam Linux Runtime / Proton) gives
    // the game a private /run/user, so a ring in $XDG_RUNTIME_DIR would never
    // be seen by the host's `rusthud stats`, the editor or Omarchy Remote.
    // $HOME/.cache is shared with the host, so prefer it inside a container.
    let in_container = std::env::var_os("PRESSURE_VESSEL_RUNTIME").is_some()
        || std::env::var("container").map(|v| v.contains("pressure-vessel")).unwrap_or(false);
    if in_container {
        cache.extend(runtime);
        cache
    } else {
        runtime.extend(cache);
        runtime
    }
}

/// File name of the ring for one process.
pub fn ring_file_name(pid: u32) -> String {
    format!("fps-{pid}.bin")
}

/// All ring files currently present, newest first.
pub fn find_ring_files() -> Vec<PathBuf> {
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for dir in runtime_dirs() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("fps-") && name.ends_with(".bin") {
                if let Ok(meta) = entry.metadata() {
                    if let Ok(modified) = meta.modified() {
                        found.push((modified, entry.path()));
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, path)| path).collect()
}

/// True while a process with `pid` exists.
pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return true;
    }
    // SAFETY: kill(pid, 0) only checks existence/permission.
    let result = unsafe { libc::kill(pid as i32, 0) };
    result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Removes rings and control sockets left behind by processes that exited.
/// Called when a game starts writing; cheap (one directory scan) and only
/// once per process.
pub fn cleanup_stale(keep_pid: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for dir in runtime_dirs() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let pid_text = name
                    .strip_prefix("fps-")
                    .and_then(|s| s.strip_suffix(".bin"))
                    .or_else(|| name.strip_prefix("control-").and_then(|s| s.strip_suffix(".sock")));
                if let Some(pid_text) = pid_text {
                    if let Ok(pid) = pid_text.parse::<u32>() {
                        if pid != keep_pid && !pid_alive(pid) {
                            if std::env::var_os("RUSTHUD_LOG").is_some() {
                                eprintln!("rusthud[core]: removing stale {} (keep {keep_pid})", entry.path().display());
                            }
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
    });
}

/// Creates the ring directory with private permissions if needed.
fn ensure_private_dir(dir: &Path) -> io::Result<()> {
    if !dir.exists() {
        fs::create_dir_all(dir)?;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

/// Writer side, owned by the game process. Every call to [`record`] is
/// lock-free and allocation-free.
///
/// [`record`]: RingWriter::record
pub struct RingWriter {
    map: memmap2::MmapMut,
    capacity: u32,
}

// The mapped memory is only ever touched through atomics after creation.
unsafe impl Send for RingWriter {}
unsafe impl Sync for RingWriter {}

impl RingWriter {
    /// Creates (or truncates) the ring file and writes its header.
    pub fn create(path: &Path, pid: u32, capacity: u32) -> io::Result<Self> {
        if !capacity.is_power_of_two() || capacity < 8 || capacity > MAX_CAPACITY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ring capacity must be a power of two between 8 and 1048576",
            ));
        }
        if let Some(parent) = path.parent() {
            ensure_private_dir(parent)?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        let size = RING_OFFSET + capacity as usize * 8;
        file.set_len(size as u64)?;
        let mut map = unsafe { memmap2::MmapOptions::new().len(size).map_mut(&file)? };
        let base = map.as_mut_ptr();
        // SAFETY: the mapping is exactly `size` bytes and this is the only
        // writer while the header is filled in.
        unsafe {
            (base.add(OFF_MAGIC) as *mut u64).write_unaligned(MAGIC);
            (base.add(OFF_VERSION) as *mut u32).write_unaligned(VERSION);
            (base.add(OFF_HEADER_SIZE) as *mut u32).write_unaligned(HEADER_SIZE as u32);
            (base.add(OFF_PID) as *mut u32).write_unaligned(pid);
            (base.add(OFF_CAPACITY) as *mut u32).write_unaligned(capacity);
            (base.add(OFF_CREATED) as *mut u64)
                .write_unaligned(now_monotonic_ns().unwrap_or(0));
            // Tear-down before another process looks at it: start "dirty" so
            // a reader never trusts a half-written ring, then mark clean.
            atomic_at(base, OFF_SEQ).store(1, Ordering::Release);
            atomic_at(base, OFF_HEAD).store(0, Ordering::Release);
            atomic_at(base, OFF_PRESENTS).store(0, Ordering::Release);
            for slot in 0..capacity as usize {
                atomic_at(base, RING_OFFSET + slot * 8).store(0, Ordering::Relaxed);
            }
            atomic_at(base, OFF_SEQ).store(0, Ordering::Release);
        }
        Ok(Self { map, capacity })
    }

    /// Records one present at `ts_ns` (CLOCK_MONOTONIC, see [`now_monotonic_ns`]).
    pub fn record(&self, ts_ns: u64) {
        let base = self.map.as_ptr() as *mut u8;
        // SAFETY: `base` points to the mapping created in `create`, which
        // lives as long as `self`; offsets are inside the mapping.
        unsafe {
            let seq = atomic_at(base, OFF_SEQ);
            let head = atomic_at(base, OFF_HEAD);
            let presents = atomic_at(base, OFF_PRESENTS);
            seq.fetch_add(1, Ordering::AcqRel); // odd: write in progress
            let h = head.load(Ordering::Relaxed);
            let index = (h & (self.capacity as u64 - 1)) as usize;
            atomic_at(base, RING_OFFSET + index * 8).store(ts_ns, Ordering::Relaxed);
            head.store(h.wrapping_add(1), Ordering::Release);
            presents.fetch_add(1, Ordering::Relaxed);
            seq.fetch_add(1, Ordering::Release); // even: consistent again
        }
    }

    /// Number of presents recorded so far.
    pub fn present_count(&self) -> u64 {
        let base = self.map.as_ptr() as *mut u8;
        // SAFETY: as in `record`.
        unsafe { atomic_at(base, OFF_PRESENTS).load(Ordering::Relaxed) }
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

/// Reader side: a snapshot of one ring.
pub struct RingReader {
    map: memmap2::Mmap,
    capacity: u32,
    pid: u32,
}

impl RingReader {
    /// Maps and validates a ring file.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        if map.len() < RING_OFFSET {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ring file is too small"));
        }
        let base = map.as_ptr() as *const u8;
        // SAFETY: bounds checked above; header offsets are within the header.
        let (magic, version, header_size, pid, capacity) = unsafe {
            (
                (base.add(OFF_MAGIC) as *const u64).read_unaligned(),
                (base.add(OFF_VERSION) as *const u32).read_unaligned(),
                (base.add(OFF_HEADER_SIZE) as *const u32).read_unaligned(),
                (base.add(OFF_PID) as *const u32).read_unaligned(),
                (base.add(OFF_CAPACITY) as *const u32).read_unaligned(),
            )
        };
        if magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a rusthud ring"));
        }
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported ring version {version}"),
            ));
        }
        if header_size as usize != HEADER_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "header size mismatch"));
        }
        if !capacity.is_power_of_two() || capacity < 8 || capacity > MAX_CAPACITY {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ring capacity"));
        }
        let needed = RING_OFFSET + capacity as usize * 8;
        if map.len() < needed {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ring file is truncated"));
        }
        Ok(Self { map, capacity, pid })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Total presents recorded by the writer so far.
    pub fn present_count(&self) -> u64 {
        let base = self.map.as_ptr() as *mut u8;
        // SAFETY: validated mapping; reading an atomic counter.
        unsafe { atomic_at(base, OFF_PRESENTS).load(Ordering::Relaxed) }
    }

    /// Copies the newest (at most `max_samples`) frame timestamps in
    /// chronological order. Retries while the writer is mid-update.
    pub fn snapshot(&self, max_samples: usize) -> Vec<u64> {
        let base = self.map.as_ptr() as *mut u8;
        let capacity = self.capacity as usize;
        for _ in 0..64 {
            // SAFETY: offsets are inside the validated mapping.
            let seq = unsafe { atomic_at(base, OFF_SEQ).load(Ordering::Acquire) };
            if seq & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            // SAFETY: as above.
            let head = unsafe { atomic_at(base, OFF_HEAD).load(Ordering::Acquire) };
            let available = (head.min(capacity as u64)) as usize;
            let take = available.min(max_samples.max(1));
            let mut out = Vec::with_capacity(take);
            let first = head.wrapping_sub(available as u64);
            let skip = available - take;
            for i in skip..available {
                let index = (first.wrapping_add(i as u64) & (capacity as u64 - 1)) as usize;
                // SAFETY: as above.
                let ts = unsafe { atomic_at(base, RING_OFFSET + index * 8).load(Ordering::Relaxed) };
                out.push(ts);
            }
            // SAFETY: as above.
            let seq2 = unsafe { atomic_at(base, OFF_SEQ).load(Ordering::Acquire) };
            if seq == seq2 {
                // A ring that was never written is all zeros; nothing to show.
                out.retain(|&ts| ts != 0);
                return out;
            }
        }
        Vec::new()
    }
}

unsafe fn atomic_at(base: *mut u8, offset: usize) -> &'static AtomicU64 {
    &*(base.add(offset) as *const AtomicU64)
}

/// Nanoseconds on CLOCK_MONOTONIC, the clock of `std::time::Instant` and
/// Python's `time.monotonic`.
pub fn now_monotonic_ns() -> Option<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid out pointer.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) } != 0 {
        return None;
    }
    Some(ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
}

/// Frame statistics over a time window ending at the newest frame.
/// Frame statistics of the freshest live ring (for the editor preview).
pub fn read_newest_stats() -> Option<FrameStats> {
    let now = now_monotonic_ns()?;
    let mut best: Option<(u64, FrameStats)> = None;
    for path in find_ring_files() {
        let Ok(reader) = RingReader::open(&path) else {
            continue;
        };
        if !pid_alive(reader.pid()) {
            continue;
        }
        let frames = reader.snapshot(reader.capacity() as usize);
        let Some(newest) = frames.last().copied() else {
            continue;
        };
        // Ignore rings that stopped producing frames (paused or crashed game).
        if now.saturating_sub(newest) > 2_000_000_000 {
            continue;
        }
        let Some(stats) = stats_from_frames(&frames, 1.0) else {
            continue;
        };
        if best.as_ref().map(|(t, _)| newest > *t).unwrap_or(true) {
            best = Some((newest, stats));
        }
    }
    best.map(|(_, stats)| stats)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStats {
    /// Frames per second over the window.
    pub fps: f64,
    /// Average frames per second (inverse of the mean frame time).
    pub avg_fps: f64,
    /// 1% low: worst 1% of frame times, expressed as FPS.
    pub low1_fps: f64,
    /// 0.1% low: worst 0.1% of frame times, expressed as FPS.
    pub low01_fps: f64,
    /// Mean frame time in milliseconds.
    pub frametime_ms: f64,
    /// Number of frames in the window.
    pub samples: usize,
    /// Timestamp of the newest frame (ns, monotonic).
    pub newest_ns: u64,
    /// Time between the first and last frame of the window, in milliseconds.
    pub span_ms: f64,
}

/// Computes statistics over frames within `window_secs` of the newest frame.
/// Timestamps must be in chronological order; returns `None` when there are
/// fewer than two frames in the window.
pub fn stats_from_frames(frames: &[u64], window_secs: f64) -> Option<FrameStats> {
    if frames.len() < 2 {
        return None;
    }
    let newest = *frames.last()?;
    let window_ns = (window_secs.max(0.05) * 1e9) as u64;
    let start = newest.saturating_sub(window_ns);
    let first_index = frames.partition_point(|&t| t < start);
    let window = &frames[first_index..];
    if window.len() < 2 {
        return None;
    }
    let mut deltas: Vec<u64> = Vec::with_capacity(window.len() - 1);
    for pair in window.windows(2) {
        // Guard against a non-monotonic timestamp (clock jump, torn data).
        deltas.push(pair[1].saturating_sub(pair[0]).max(1));
    }
    let span_ns = newest.saturating_sub(window[0]).max(1);
    let fps = (window.len() - 1) as f64 / (span_ns as f64 / 1e9);
    let total_ns: u128 = deltas.iter().map(|&d| d as u128).sum();
    let mean_ns = total_ns as f64 / deltas.len() as f64;
    let avg_fps = if mean_ns > 0.0 { 1e9 / mean_ns } else { 0.0 };
    let mut sorted = deltas.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a)); // worst (longest) first
    let worst_mean = |fraction: f64| -> f64 {
        let count = ((window.len() as f64 * fraction).ceil() as usize).max(1).min(sorted.len());
        let sum: u128 = sorted[..count].iter().map(|&d| d as u128).sum();
        let mean = sum as f64 / count as f64;
        if mean > 0.0 { 1e9 / mean } else { 0.0 }
    };
    Some(FrameStats {
        fps,
        avg_fps,
        low1_fps: worst_mean(0.01),
        low01_fps: worst_mean(0.001),
        frametime_ms: deltas.last().copied().unwrap_or(0) as f64 / 1e6,
        samples: window.len(),
        newest_ns: newest,
        span_ms: span_ns as f64 / 1e6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn temp_ring_path(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "rusthud-test-{}-{}-{}.bin",
            std::process::id(),
            tag,
            n
        ))
    }

    #[test]
    fn ring_roundtrip() {
        let path = temp_ring_path("roundtrip");
        let writer = RingWriter::create(&path, 4242, 16).unwrap();
        for i in 0..40u64 {
            writer.record(1_000_000 + i * 16_666_666);
        }
        assert_eq!(writer.present_count(), 40);
        let reader = RingReader::open(&path).unwrap();
        assert_eq!(reader.pid(), 4242);
        assert_eq!(reader.capacity(), 16);
        assert_eq!(reader.present_count(), 40);
        let snap = reader.snapshot(100);
        assert_eq!(snap.len(), 16, "ring keeps only the last `capacity` frames");
        assert_eq!(snap.last().unwrap(), &(1_000_000 + 39 * 16_666_666));
        assert_eq!(snap.first().unwrap(), &(1_000_000 + 24 * 16_666_666));
        // chronological order
        assert!(snap.windows(2).all(|w| w[0] < w[1]));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn snapshot_limit() {
        let path = temp_ring_path("limit");
        let writer = RingWriter::create(&path, 7, 64).unwrap();
        for i in 0..20u64 {
            writer.record(1000 + i * 100);
        }
        let reader = RingReader::open(&path).unwrap();
        let snap = reader.snapshot(5);
        assert_eq!(snap.len(), 5);
        assert_eq!(snap.first().unwrap(), &(1000 + 15 * 100));
        assert_eq!(snap.last().unwrap(), &(1000 + 19 * 100));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rejects_foreign_and_truncated_files() {
        let path = temp_ring_path("bad");
        fs::write(&path, b"not a rusthud ring at all, definitely not").unwrap();
        assert!(RingReader::open(&path).is_err());

        let writer = RingWriter::create(&path, 1, 16).unwrap();
        writer.record(5);
        drop(writer);
        // Truncate the mapping away.
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len((RING_OFFSET + 16) as u64).unwrap();
        assert!(RingReader::open(&path).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn bad_capacity_rejected() {
        let path = temp_ring_path("cap");
        assert!(RingWriter::create(&path, 1, 12).is_err());
        assert!(RingWriter::create(&path, 1, 4).is_err());
        assert!(RingWriter::create(&path, 1, MAX_CAPACITY * 2).is_err());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn empty_ring_has_no_frames() {
        let path = temp_ring_path("empty");
        let _writer = RingWriter::create(&path, 1, 16).unwrap();
        let reader = RingReader::open(&path).unwrap();
        assert!(reader.snapshot(10).is_empty());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn steady_60hz() {
        let mut frames = Vec::new();
        let mut t = 0u64;
        for _ in 0..60 {
            frames.push(t);
            t += 16_666_667;
        }
        let s = stats_from_frames(&frames, 1.0).unwrap();
        assert!((s.fps - 60.0).abs() < 0.05, "fps={}", s.fps);
        assert!((s.avg_fps - 60.0).abs() < 0.05, "avg={}", s.avg_fps);
        assert!((s.low1_fps - 60.0).abs() < 0.05, "low1={}", s.low1_fps);
        assert!((s.frametime_ms - 16.666).abs() < 0.01);
        assert_eq!(s.samples, 60);
    }

    #[test]
    fn window_excludes_old_frames() {
        // One old slow frame followed by 2 s of 120 Hz frames.
        let mut frames = vec![0u64];
        let mut t = 5_000_000_000u64;
        for _ in 0..240 {
            frames.push(t);
            t += 8_333_333;
        }
        let s = stats_from_frames(&frames, 1.0).unwrap();
        assert!((s.fps - 120.0).abs() < 0.2, "fps={}", s.fps);
        assert!(s.samples <= 121);
        assert!(s.samples >= 118);
    }

    #[test]
    fn one_percent_low_sees_the_spikes() {
        let mut frames = Vec::new();
        let mut t = 0u64;
        for i in 0..400 {
            frames.push(t);
            // every 100th frame takes 50 ms instead of 16.67 ms
            t += if i % 100 == 99 { 50_000_000 } else { 16_666_667 };
        }
        let s = stats_from_frames(&frames, 10.0).unwrap();
        assert!(s.fps > 55.0 && s.fps < 62.0, "fps={}", s.fps);
        assert!(s.low1_fps < 30.0, "1% low should reflect the 50 ms spikes: {}", s.low1_fps);
        assert!(s.avg_fps > s.low1_fps);
    }

    #[test]
    fn too_few_frames() {
        assert!(stats_from_frames(&[], 1.0).is_none());
        assert!(stats_from_frames(&[100], 1.0).is_none());
    }

    #[test]
    fn monotonic_clock_is_sane() {
        let a = now_monotonic_ns().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = now_monotonic_ns().unwrap();
        assert!(b > a);
        assert!(b - a >= 1_000_000);
    }
}
