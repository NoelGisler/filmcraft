//! Measure the INSV stitch's throughput: `cargo run --release -p filmcraft-codecs
//! --example stitch_bench -- in.insv [frames] [threads] [scale]`.
//!
//! Opens the file (joining a spanned recording's parts, like `insv_stitch`), warms
//! the bake with one frame, then decodes + stitches `frames` consecutive frames
//! (default 24) with `threads` concurrent requesters pulling them in order
//! (default 1), as playback's frame workers do, and prints ms/frame, per-request
//! latency percentiles and the GOP-cache counters for the run. The seam alignment
//! must keep the result at or above the source's frame rate for real-time playback.
//! `scale` (default 1) asks for a reduced picture as a monitor does (0.5 at half resolution).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use filmcraft_media::{FrameRequest, MediaError, SharedSource};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: stitch_bench in.insv [frames] [threads] [scale]");
        std::process::exit(2);
    }
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(24).clamp(1, 1000);
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1).clamp(1, 64);
    let scale: f32 = args.get(4).and_then(|s| s.parse().ok()).filter(|s: &f32| s.is_finite()).unwrap_or(1.0).clamp(1.0 / 64.0, 1.0);
    let src = match open(Path::new(&args[1])) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let info = src.info();
    let Some(v) = info.video.clone() else {
        eprintln!("no video stream");
        std::process::exit(1);
    };
    let t0 = filmcraft_time::Tick(info.duration.0 * 3 / 10);
    let req = |time| FrameRequest { time, scale };
    let opened = Instant::now();
    let warm = match src.video_frame(req(t0)) {
        Ok(f) => f,
        Err(_) => {
            eprintln!("warm frame failed");
            std::process::exit(1);
        }
    };
    // the first frame: the seek's whole group of pictures in both tracks, and the bake
    let first_ms = opened.elapsed().as_secs_f64() * 1e3;
    let dt = filmcraft_time::FrameRate { num: v.frame_rate.num.max(1), den: v.frame_rate.den.max(1) }.frame_duration();
    let g0 = filmcraft_codecs::gop_stats();
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    let lat: Mutex<Vec<f64>> = Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let src = src.clone();
            let (next, lat) = (&next, &lat);
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let t = filmcraft_time::Tick(t0.0.saturating_add((i as i64 + 1).saturating_mul(dt.0)));
                    let w = Instant::now();
                    if src.video_frame(req(t)).is_err() {
                        eprintln!("frame {i} failed");
                        std::process::exit(1);
                    }
                    lat.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(w.elapsed().as_secs_f64() * 1e3);
                }
            });
        }
    });
    let el = start.elapsed().as_secs_f64().max(1e-6);
    let g = filmcraft_codecs::gop_stats() - g0;
    let mut ms = lat.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    ms.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // len == n >= 1: every requester that took an index recorded a latency or
    // exited the process.
    let pct = |q: usize| ms[((ms.len() - 1) * q) / 100];
    println!(
        "first frame {first_ms:.0} ms | {:.1} ms/frame wall ({n} frames, {threads} threads, {:.1} fps) at {}x{} | lat p50 {:.1} p95 {:.1} ms | gop req {} seek {} samples {} dec {:.0} ms hit {:.2}",
        el / n as f64 * 1000.0,
        n as f64 / el,
        warm.width,
        warm.height,
        pct(50),
        pct(95),
        g.hits + g.misses,
        g.seeks,
        g.decoded,
        g.decode_ns as f64 / 1e6,
        g.hit_rate()
    );
}

/// Open one `.insv` by path, joining the sibling parts when it belongs to a spanned
/// recording (the same discovery `insv_stitch` does, over the filesystem).
fn open(path: &Path) -> Result<SharedSource, MediaError> {
    let single = |p: &Path| -> Result<SharedSource, MediaError> {
        let r = filmcraft_media::reader::FileReader::open(p).map_err(|e| MediaError::Io(format!("{}: {e}", p.display())))?;
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        filmcraft_media::reader::open_reader(
            &name,
            Arc::new(r) as filmcraft_media::SharedReader,
            &filmcraft_codecs::reader_openers(),
            &filmcraft_codecs::openers(),
        )
    };
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_string()) else { return single(path) };
    let Some((prefix, _)) = filmcraft_codecs::insta360::spanned_part(&name) else { return single(path) };
    let Some(dir) = path.parent() else { return single(path) };
    let Ok(entries) = std::fs::read_dir(dir) else { return single(path) };
    let mut parts: Vec<(u32, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            filmcraft_codecs::insta360::spanned_part(&n).filter(|(p, _)| *p == prefix).map(|(_, seg)| (seg, e.path()))
        })
        .collect();
    parts.sort_by_key(|(seg, _)| *seg);
    if parts.len() < 2 {
        return single(path);
    }
    let opened: Result<Vec<SharedSource>, MediaError> = parts.iter().map(|(_, p)| single(p)).collect();
    match opened.and_then(|v| filmcraft_codecs::SpannedSource::new(&name, v).map(|s| Arc::new(s) as SharedSource)) {
        // parts that will not join (or did not open): the file still plays standalone
        Ok(s) => Ok(s),
        Err(_) => single(path),
    }
}
