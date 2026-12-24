//! `rusthud-plot` — turns one or more rusthud CSV logs into an SVG chart.
//!
//! Each file becomes one polyline of frame time (ms) over elapsed time (s);
//! the legend shows the file's average and 1% low frame rate (from the log's
//! summary line when present, otherwise computed from the points). The chart
//! is plain SVG with no dependencies, so it opens in any browser or image
//! viewer and can be embedded in a report.

use rusthud_log::{parse_csv, summarize, Summary};
use std::fs;
use std::path::{Path, PathBuf};

pub struct Series {
    pub name: String,
    pub points: Vec<(f64, f64)>, // (time_ms, frametime_ms)
    pub summary: Option<Summary>,
}

impl Series {
    pub fn stats(&self) -> Summary {
        if let Some(summary) = self.summary {
            if summary.frames > 0 {
                return summary;
            }
        }
        // Derive from the points (pseudo-deltas from frame time).
        let deltas: Vec<u64> = self
            .points
            .iter()
            .map(|(_, ft)| (ft.max(0.01) * 1e6) as u64)
            .collect();
        summarize(&deltas)
    }
}

/// Expands the arguments: files are used as given, directories contribute
/// their `*.csv` files (sorted by name).
pub fn collect_files(inputs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for input in inputs {
        if input.is_dir() {
            let mut found: Vec<PathBuf> = fs::read_dir(input)
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().map(|e| e == "csv").unwrap_or(false))
                        .collect()
                })
                .unwrap_or_default();
            found.sort();
            out.extend(found);
        } else {
            out.push(input.clone());
        }
    }
    out
}

pub fn load_series(paths: &[PathBuf]) -> Result<Vec<Series>, String> {
    let mut series = Vec::new();
    for path in paths {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (points, summary) = parse_csv(&text);
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "log".into());
        series.push(Series { name, points, summary });
    }
    Ok(series)
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

const COLORS: &[&str] = &["#6cc4ff", "#f7768e", "#9ece6a", "#e0af68", "#bb9af7", "#7dcfff", "#ff9e64", "#73daca"];

/// Renders the series into a standalone SVG document.
pub fn render_svg(series: &[Series], title: &str) -> String {
    const WIDTH: f64 = 1200.0;
    const HEIGHT: f64 = 520.0;
    const LEFT: f64 = 70.0;
    const RIGHT: f64 = 24.0;
    const TOP: f64 = 48.0;
    const BOTTOM: f64 = 56.0;
    let plot_w = WIDTH - LEFT - RIGHT;
    let plot_h = HEIGHT - TOP - BOTTOM;

    let mut max_time = 1.0f64;
    let mut max_ft = 20.0f64;
    for s in series {
        if let Some(&(t, _)) = s.points.last() {
            max_time = max_time.max(t);
        }
        for &(_, ft) in &s.points {
            if ft.is_finite() && ft > 0.0 {
                max_ft = max_ft.max(ft);
            }
        }
    }
    // Round the frame-time axis up to a friendly step (5/10/20/25/33/50/100).
    let candidates = [25.0, 33.4, 50.0, 66.7, 100.0, 150.0, 200.0, 500.0, 1000.0];
    let axis_max = candidates
        .iter()
        .copied()
        .find(|&c| c >= max_ft)
        .unwrap_or(max_ft);

    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{WIDTH}\" height=\"{HEIGHT}\" viewBox=\"0 0 {WIDTH} {HEIGHT}\" font-family=\"monospace\">\n"
    ));
    svg.push_str("<rect width=\"100%\" height=\"100%\" fill=\"#101315\"/>\n");
    svg.push_str(&format!(
        "<text x=\"{LEFT}\" y=\"28\" fill=\"#e8e8e6\" font-size=\"16\" font-weight=\"bold\">{}</text>\n",
        escape(title)
    ));
    // Plot area
    svg.push_str(&format!(
        "<rect x=\"{LEFT}\" y=\"{TOP}\" width=\"{plot_w}\" height=\"{plot_h}\" fill=\"#161b1e\" stroke=\"#2a3135\"/>\n"
    ));
    // Horizontal grid lines (frame time ms) and labels.
    let rows = 5;
    for i in 0..=rows {
        let value = axis_max * i as f64 / rows as f64;
        let y = TOP + plot_h - plot_h * i as f64 / rows as f64;
        svg.push_str(&format!(
            "<line x1=\"{LEFT}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" stroke=\"#232a2e\"/>\n",
            LEFT + plot_w
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#8b9396\" font-size=\"11\" text-anchor=\"end\">{:.1}</text>\n",
            LEFT - 8.0,
            y + 4.0,
            value
        ));
    }
    svg.push_str(&format!(
        "<text x=\"18\" y=\"{:.1}\" fill=\"#8b9396\" font-size=\"11\" transform=\"rotate(-90 18 {:.1})\" text-anchor=\"middle\">frametime (ms)</text>\n",
        TOP + plot_h / 2.0,
        TOP + plot_h / 2.0
    ));
    // Vertical grid lines (seconds) and labels.
    let x_steps = 6;
    for i in 0..=x_steps {
        let sec = (max_time / 1000.0) * i as f64 / x_steps as f64;
        let x = LEFT + plot_w * i as f64 / x_steps as f64;
        svg.push_str(&format!(
            "<line x1=\"{x:.1}\" y1=\"{TOP}\" x2=\"{x:.1}\" y2=\"{:.1}\" stroke=\"#232a2e\"/>\n",
            TOP + plot_h
        ));
        svg.push_str(&format!(
            "<text x=\"{x:.1}\" y=\"{:.1}\" fill=\"#8b9396\" font-size=\"11\" text-anchor=\"middle\">{:.1}s</text>\n",
            TOP + plot_h + 18.0,
            sec
        ));
    }
    // Series polylines.
    for (index, s) in series.iter().enumerate() {
        let color = COLORS[index % COLORS.len()];
        if s.points.len() < 2 {
            continue;
        }
        // Down-sample very long logs to at most ~2000 vertices.
        let stride = (s.points.len() / 2000).max(1);
        let mut points = String::new();
        let mut i = 0;
        while i < s.points.len() {
            let (t, ft) = s.points[i];
            let x = LEFT + (t / max_time).clamp(0.0, 1.0) * plot_w;
            let y = TOP + plot_h - (ft / axis_max).clamp(0.0, 1.0) * plot_h;
            if !points.is_empty() {
                points.push(' ');
            }
            points.push_str(&format!("{x:.1},{y:.1}"));
            i += stride;
        }
        let (t, ft) = *s.points.last().unwrap();
        let x = LEFT + (t / max_time).clamp(0.0, 1.0) * plot_w;
        let y = TOP + plot_h - (ft / axis_max).clamp(0.0, 1.0) * plot_h;
        points.push_str(&format!(" {x:.1},{y:.1}"));
        svg.push_str(&format!(
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.4\" stroke-linejoin=\"round\" points=\"{points}\"/>\n"
        ));
    }
    // Legend.
    let mut legend_y = TOP + 14.0;
    for (index, s) in series.iter().enumerate() {
        let color = COLORS[index % COLORS.len()];
        let stats = s.stats();
        let label = format!(
            "{} — avg {:.1} fps, 1% low {:.1} fps, {} frames",
            s.name, stats.avg_fps, stats.low1_fps, stats.frames
        );
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"12\" height=\"4\" fill=\"{color}\"/>\n",
            LEFT + plot_w - 520.0,
            legend_y - 4.0
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#e8e8e6\" font-size=\"11\">{}</text>\n",
            LEFT + plot_w - 502.0,
            legend_y,
            escape(&label)
        ));
        legend_y += 16.0;
    }
    svg.push_str("</svg>\n");
    svg
}

pub fn write_svg(path: &Path, svg: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rusthud-plot-{}-{}-{}",
            std::process::id(),
            tag,
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_log(path: &Path, fps: f64, frames: usize) {
        let mut text = String::from("time_ms,fps,frametime_ms,avg_fps,low1_fps,low01_fps\n");
        let ft = 1000.0 / fps;
        for i in 0..frames {
            text.push_str(&format!("{:.1},{:.1},{:.3},{:.1},{:.1},{:.1}\n", i as f64 * ft, fps, ft, fps, fps, fps));
        }
        text.push_str(&format!("# summary frames={frames} seconds={:.2} avg_fps={fps:.2} low1_fps={:.2} low01_fps={:.2}\n", frames as f64 * ft / 1000.0, fps - 2.0, fps - 3.0));
        fs::write(path, text).unwrap();
    }

    #[test]
    fn collects_directory_csvs() {
        let dir = temp_dir("collect");
        write_log(&dir.join("b.csv"), 60.0, 30);
        write_log(&dir.join("a.csv"), 120.0, 30);
        fs::write(dir.join("notes.txt"), "ignore").unwrap();
        let files = collect_files(&[dir.clone()]);
        assert_eq!(files.len(), 2);
        assert!(files[0].ends_with("a.csv"));
        assert!(files[1].ends_with("b.csv"));
        let series = load_series(&files).unwrap();
        assert_eq!(series.len(), 2);
        assert!((series[0].stats().avg_fps - 120.0).abs() < 0.5);
        assert!((series[1].stats().low1_fps - 58.0).abs() < 0.2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn svg_contains_series_and_legend() {
        let dir = temp_dir("svg");
        write_log(&dir.join("a.csv"), 60.0, 40);
        write_log(&dir.join("b.csv"), 120.0, 40);
        let series = load_series(&collect_files(&[dir.clone()])).unwrap();
        let svg = render_svg(&series, "Test run");
        assert!(svg.starts_with("<svg"));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("Test run"));
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.contains("a — avg 60.0 fps"));
        assert!(svg.contains("b — avg 120.0 fps"));
        assert!(svg.contains("frametime (ms)"));
        let out = dir.join("out/chart.svg");
        write_svg(&out, &svg).unwrap();
        assert!(out.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_and_tiny_series_render() {
        let svg = render_svg(&[], "Empty");
        assert!(svg.contains("<svg"));
        assert_eq!(svg.matches("<polyline").count(), 0);
        let one = Series { name: "x".into(), points: vec![(0.0, 16.0)], summary: None };
        let svg = render_svg(&[one], "One");
        assert_eq!(svg.matches("<polyline").count(), 0);
    }

    #[test]
    fn escapes_xml_in_names() {
        let s = Series {
            name: "a<b>&c".into(),
            points: vec![(0.0, 16.0), (16.0, 17.0)],
            summary: None,
        };
        let svg = render_svg(&[s], "T&T");
        assert!(svg.contains("a&lt;b&gt;&amp;c"));
        assert!(svg.contains("T&amp;T"));
    }
}
