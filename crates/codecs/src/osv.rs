//! DJI Osmo 360 sources: the `.OSV` recording and its `.LRF` low-resolution proxy.
//!
//! Both are ordinary MP4 files. An OSV holds two HEVC tracks, one square fisheye circle
//! each; the LRF beside it (same name, other extension) holds one H.264 track with both
//! circles side by side, the OSV's first track on the left. Each carries the camera's
//! metadata in a `djmd` track ("CAM meta"), whose first sample [`filmcraft_osmo360`] reads
//! for the factory calibration of the two lenses. With it the files play as the stitched
//! equirectangular picture ([`DualTrackFisheye`], [`CirclePairFisheye`]); an OSV without it
//! plays its circles side by side, and an LRF without it is left to the plain MP4 opener.
//!
//! Everything camera-specific is here: the file gates, where the metadata sits and how the
//! calibration becomes [`FisheyeLens`]es. The sources and the stitch are shared with every
//! other dual-fisheye camera.

use std::sync::Arc;

use filmcraft_media::{MediaError, SharedSource};

use crate::CodecError;
use crate::dual_fisheye::{AttitudeReader, AttitudeTrack, CirclePairFisheye, DualTrackFisheye, FrontHalf};
use crate::gyro::Orientation;
use crate::mp4::Mp4Source;
use crate::stitch::{FisheyeLens, FisheyeProjection};

/// An Osmo 360 recording: two fisheye tracks, stitched with the camera's calibration.
pub type OsvSource = DualTrackFisheye;

/// An Osmo 360 proxy: one track holding both circles, stitched like its OSV.
pub type LrfSource = CirclePairFisheye;

/// The camera's metadata track: its first `djmd` track.
fn meta_track(mp4: &Mp4Source) -> Option<usize> {
    mp4.file.tracks.iter().position(|t| t.entries.first().is_some_and(|e| &e.format.0 == b"djmd") || t.handler_name == "CAM meta")
}

/// The camera metadata of `mp4`: the first sample of its first `djmd` track, read.
fn camera_meta(mp4: &Mp4Source) -> Option<filmcraft_osmo360::Meta> {
    let ti = meta_track(mp4)?;
    let first = mp4.file.tracks.get(ti)?.samples.first()?;
    if first.size as usize > filmcraft_osmo360::MAX_SAMPLE {
        return None;
    }
    let sample = mp4.read(ti, 0).ok()?;
    filmcraft_osmo360::parse_camera_meta(&sample).ok()
}

/// The nearest axis-aligned rotation to `m` (each column snapped to its largest component):
/// the lens's nominal mount in the body, without its factory tilt.
fn nominal(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for c in 0..3 {
        let col = [m[0][c], m[1][c], m[2][c]];
        let r = (0..3).max_by(|&a, &b| col[a].abs().total_cmp(&col[b].abs())).unwrap_or(c);
        o[r][c] = col[r].signum();
    }
    o
}

fn transpose(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

/// The two calibrated lenses (in track order, the first one front) for `circle`-pixel
/// circles, as the stitch takes them. The sphere's frame is the front lens's nominal mount
/// in the camera body, so each lens keeps its own small factory tilt and the rear lens its
/// half turn: a sphere ray goes to the body by the front lens's nominal mount, and into each
/// lens by the inverse of that lens's orientation.
fn lenses_for(meta: Option<&filmcraft_osmo360::Meta>, circle: u32) -> Option<[FisheyeLens; 2]> {
    let [a, b] = meta?.lenses?;
    let (a, b) = (a.scaled_to(circle)?, b.scaled_to(circle)?);
    let sphere_to_body = nominal(&a.rotation());
    let lens = |l: &filmcraft_osmo360::Lens| FisheyeLens {
        fx: l.fx,
        fy: l.fy,
        cx: l.cx,
        cy: l.cy,
        projection: FisheyeProjection::Equidistant { k: l.k },
        rotation: crate::stitch::mat_mul(&transpose(&l.rotation()), &sphere_to_body),
        offset: [0.0; 3],
    };
    Some([lens(&a), lens(&b)])
}

/// The most attitude samples kept from one file: about 16 minutes of the camera's millisecond
/// stream (a longer recording keeps every second, third, ... sample, still far more than one a
/// frame).
const MAX_ATTITUDE_SAMPLES: usize = 1_000_000;

/// The most metadata samples (frames) read from one file: ten hours at 60 fps.
const MAX_META_SAMPLES: usize = 2_160_000;

/// Reads the camera's attitude from its metadata track, turned into the stitched sphere's
/// frame (the front lens's nominal mount in the body, as [`lenses_for`] sets it up).
///
/// Each frame's sample carries a batch of the camera's millisecond attitude stream
/// ([`filmcraft_osmo360::parse_frame_motion`]); the track is that whole stream, each sample timed
/// on the camera's clock (the batch's start, then evenly up to the next batch's). The clock is
/// laid onto media time by the frame's own attitude, which is one of the stream's samples (the
/// one at the middle of the frame's readout): that sample lands on the frame's presentation
/// time, so a frame shows the attitude it was recorded at. A file without the stream gives
/// one attitude a frame, at the frame's time.
fn attitude_reader(meta: Option<&filmcraft_osmo360::Meta>) -> Option<AttitudeReader> {
    let [front, _] = meta?.lenses?;
    let sphere_to_body = nominal(&front.rotation());
    // the quaternion takes world directions into the body; its transpose takes the body to the world
    let to_sphere = move |q: [f64; 4]| sphere_attitude(q, &sphere_to_body);
    Some(Box::new(move |mp4: &Mp4Source| {
        let ti = meta_track(mp4)?;
        let track = mp4.file.tracks.get(ti)?;
        let ts = i64::from(track.timescale);
        if ts <= 0 || track.samples.len() > MAX_META_SAMPLES {
            return None;
        }
        let first = track.samples.first()?.pts;
        // (presentation µs, the frame's motion record) for each frame
        let frames: Vec<(i64, filmcraft_osmo360::FrameMotion)> = (0..track.samples.len())
            .filter(|&i| track.samples.get(i).is_some_and(|s| s.size as usize <= filmcraft_osmo360::MAX_SAMPLE))
            .filter_map(|i| {
                let m = filmcraft_osmo360::parse_frame_motion(&mp4.read(ti, i).ok()?)?;
                let pts = track.samples.get(i)?.pts.checked_sub(first)?;
                Some((i64::try_from(i128::from(pts) * 1_000_000 / i128::from(ts)).ok()?, m))
            })
            .collect();
        let samples = match stream(&frames) {
            Some(stream) => stream.into_iter().map(|(t, q)| (filmcraft_time::Tick::from_rational(t, 1, 1_000_000), to_sphere(q))).collect::<Vec<_>>(),
            None => frames.iter().filter_map(|(t, m)| Some((filmcraft_time::Tick::from_rational(*t, 1, 1_000_000), to_sphere(m.attitude?)))).collect(),
        };
        (!samples.is_empty()).then(|| AttitudeTrack::new(samples).with_up(world_up(&frames, &|q| to_sphere(q).matrix(), &sphere_to_body)))
    }))
}

/// The camera's attitude quaternion `q` (`[x, y, z, w]`, taking world directions into the body)
/// as the turn taking the stitched sphere's directions into the world: back out of the body by
/// `q`'s inverse, after the sphere's own mount in the body (`sphere_to_body`, a rotation).
fn sphere_attitude(q: [f64; 4], sphere_to_body: &[[f64; 3]; 3]) -> Orientation {
    let [x, y, z, w] = q;
    Orientation([w, x, y, z]).inverse().then(Orientation::from_basis(transpose(sphere_to_body)))
}

/// Which way is up in the record's world: each frame's accelerometer reading (gravity, give or
/// take the camera's own shaking) carried into the world by the frame's attitude, averaged. An
/// accelerometer may report gravity or its reaction, so the sign is the one that agrees with
/// where the picture's top pointed on average. None without readings.
fn world_up(
    frames: &[(i64, filmcraft_osmo360::FrameMotion)],
    to_sphere: &dyn Fn([f64; 4]) -> [[f64; 3]; 3],
    sphere_to_body: &[[f64; 3]; 3],
) -> Option<[f64; 3]> {
    let (mut g, mut top) = ([0.0; 3], [0.0; 3]);
    for (_, m) in frames {
        let (Some(a), Some(q)) = (m.accel, m.attitude) else { continue };
        let world = to_sphere(q);
        // the body's reading in the sphere's frame (sphere_to_body is a rotation: its transpose undoes it)
        let s = [0, 1, 2].map(|i| (0..3).map(|k| sphere_to_body[k][i] * a[k]).sum::<f64>());
        for i in 0..3 {
            g[i] += (0..3).map(|k| world[i][k] * s[k]).sum::<f64>();
            // the picture's top is −y in the sphere's frame
            top[i] -= world[i][1];
        }
    }
    let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    if n.is_nan() || n <= 1e-9 {
        return None;
    }
    let sign = if g[0] * top[0] + g[1] * top[1] + g[2] * top[2] < 0.0 { -1.0 } else { 1.0 };
    Some(g.map(|v| sign * v / n))
}

/// The camera's millisecond attitude stream over `frames` ((presentation µs, motion record)),
/// each sample timed in media µs. None when the file carries no stream.
fn stream(frames: &[(i64, filmcraft_osmo360::FrameMotion)]) -> Option<Vec<(i64, [f64; 4])>> {
    // the batches with a start, in camera-clock order, each with its frame
    let batches: Vec<(i64, usize)> = frames
        .iter()
        .enumerate()
        .filter_map(|(k, (_, m))| Some((i64::try_from(m.batch_us?).ok()?, k)))
        .filter(|(_, k)| frames.get(*k).is_some_and(|f| !f.1.attitudes.is_empty()))
        .collect();
    if batches.is_empty() {
        return None;
    }
    // A batch runs evenly up to the next one's start; the last one keeps the step before it
    // (about a millisecond). A gap the camera skipped (a step far from that) falls back too.
    let typical = {
        let mut steps: Vec<i64> = batches
            .windows(2)
            .filter_map(|w| {
                let n = frames.get(w[0].1)?.1.attitudes.len() as i64;
                (n > 0).then(|| (w[1].0 - w[0].0) / n)
            })
            .filter(|s| (100..=10_000).contains(s))
            .collect();
        steps.sort_unstable();
        steps.get(steps.len() / 2).copied().unwrap_or(1000)
    };
    let mut timed: Vec<(i64, [f64; 4])> = Vec::new();
    // where each frame's batch sits in `timed`
    let mut spans = vec![0..0; frames.len()];
    for (j, &(start, k)) in batches.iter().enumerate() {
        let qs = &frames.get(k)?.1.attitudes;
        let n = qs.len() as f64;
        let step = match batches.get(j + 1) {
            Some(&(next, _)) if ((next - start) as f64 / n - typical as f64).abs() <= typical as f64 * 0.5 => (next - start) as f64 / n,
            _ => typical as f64,
        };
        let at = timed.len();
        timed.extend(qs.iter().enumerate().map(|(i, q)| (start + (i as f64 * step).round() as i64, *q)));
        if let Some(span) = spans.get_mut(k) {
            *span = at..timed.len();
        }
    }
    // Lay the camera's clock onto media time: each frame's own attitude is one of its batch's
    // samples; where it is found, that sample's camera time minus the frame's presentation time
    // is the clock's offset. The median over the frames speaks for all of them. Without any
    // match the frame's own clock time stands for its presentation.
    let mut offsets: Vec<i64> = Vec::new();
    for (k, (pts, m)) in frames.iter().enumerate() {
        let Some(q) = m.attitude else { continue };
        let batch = spans.get(k).and_then(|r| timed.get(r.clone())).unwrap_or_default();
        let hit = batch.iter().find(|s| s.1.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>().abs() > 1.0 - 1e-12);
        if let Some(s) = hit {
            offsets.push(s.0 - pts);
        }
    }
    if offsets.is_empty() {
        offsets = frames.iter().filter_map(|(pts, m)| Some(i64::try_from(m.frame_us?).ok()? - pts)).collect();
    }
    offsets.sort_unstable();
    let origin = *offsets.get(offsets.len() / 2)?;
    let keep = timed.len().div_ceil(MAX_ATTITUDE_SAMPLES).max(1);
    Some(timed.into_iter().step_by(keep).map(|(t, q)| (t - origin, q)).collect())
}

/// The format's name in the clip's information.
fn container(meta: Option<&filmcraft_osmo360::Meta>, kind: &str) -> String {
    match meta.and_then(|m| m.model.as_deref()) {
        Some(model) => format!("DJI {kind} ({model})"),
        None => format!("DJI {kind}"),
    }
}

/// Open an OSV: its two video tracks, stitched to equirectangular with the camera's
/// calibration (or side by side without one). Unsupported when the file is not the
/// dual-track layout, so the plain MP4 opener can take it.
pub fn open_osv(name: &str, reader: filmcraft_media::SharedReader) -> crate::Result<OsvSource> {
    let mp4 = Mp4Source::open_reader(name, reader)?;
    let meta = camera_meta(&mp4);
    let label = container(meta.as_ref(), "OSV");
    let source = DualTrackFisheye::new(mp4, |circle| lenses_for(meta.as_ref(), circle), label)?;
    Ok(match attitude_reader(meta.as_ref()) {
        Some(read) => source.with_attitude(read),
        None => source,
    })
}

/// Open an LRF, the low-resolution proxy the camera writes beside an OSV: one track holding
/// both circles, the OSV's first track on the left. Unsupported without the calibration.
pub fn open_lrf(name: &str, reader: filmcraft_media::SharedReader) -> crate::Result<LrfSource> {
    let mp4 = Mp4Source::open_reader(name, reader)?;
    let meta = camera_meta(&mp4);
    let label = container(meta.as_ref(), "LRF");
    let source = CirclePairFisheye::new(mp4, |circle| lenses_for(meta.as_ref(), circle), FrontHalf::Left, label)?;
    Ok(match attitude_reader(meta.as_ref()) {
        Some(read) => source.with_attitude(read),
        None => source,
    })
}

fn has_ext(name: &str, ext: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(_, e)| e.eq_ignore_ascii_case(ext))
}

/// Whether `name` is an Osmo 360 recording (`.OSV`).
pub fn is_osv_name(name: &str) -> bool {
    has_ext(name, "osv")
}

/// Whether `name` is an Osmo 360 proxy (`.LRF`).
pub fn is_lrf_name(name: &str) -> bool {
    has_ext(name, "lrf")
}

/// The OSV recording a proxy at `path` stands in for: the same path with the `.OSV`
/// extension in the proxy's letter case. None for any other name.
pub fn osv_for_lrf(path: &str) -> Option<String> {
    let (stem, ext) = path.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("lrf") {
        return None;
    }
    let osv = if ext.chars().all(|c| c.is_ascii_lowercase()) { "osv" } else { "OSV" };
    Some(format!("{stem}.{osv}"))
}

/// The proxies the camera may have written beside the recording at `path`, most likely
/// first: the same name with the `.LRF` extension in either letter case.
pub fn lrf_candidates(path: &str) -> Vec<String> {
    let Some((stem, ext)) = path.rsplit_once('.') else { return Vec::new() };
    if !ext.eq_ignore_ascii_case("osv") {
        return Vec::new();
    }
    let (first, second) = if ext.chars().all(|c| c.is_ascii_lowercase()) { ("lrf", "LRF") } else { ("LRF", "lrf") };
    vec![format!("{stem}.{first}"), format!("{stem}.{second}")]
}

type Open<S> = fn(&str, filmcraft_media::SharedReader) -> crate::Result<S>;

fn open_as<S: filmcraft_media::MediaSource + 'static>(
    open: Open<S>,
    name: &str,
    reader: filmcraft_media::SharedReader,
) -> Option<Result<SharedSource, MediaError>> {
    match open(name, reader) {
        Ok(s) => Some(Ok(Arc::new(s) as SharedSource)),
        // not the layout after all: let the plain MP4 opener take it
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

pub fn opener(name: &str, bytes: Arc<[u8]>) -> Option<Result<SharedSource, MediaError>> {
    if !is_osv_name(name) || !crate::mp4::sniff(&bytes) {
        return None;
    }
    open_as(open_osv, name, Arc::new(filmcraft_media::reader::MemReader(bytes)))
}

pub fn reader_opener(name: &str, head: &[u8], reader: &filmcraft_media::SharedReader) -> Option<Result<SharedSource, MediaError>> {
    if !is_osv_name(name) || !crate::mp4::sniff(head) {
        return None;
    }
    open_as(open_osv, name, reader.clone())
}

pub fn lrf_opener(name: &str, bytes: Arc<[u8]>) -> Option<Result<SharedSource, MediaError>> {
    if !is_lrf_name(name) || !crate::mp4::sniff(&bytes) {
        return None;
    }
    open_as(open_lrf, name, Arc::new(filmcraft_media::reader::MemReader(bytes)))
}

pub fn lrf_reader_opener(name: &str, head: &[u8], reader: &filmcraft_media::SharedReader) -> Option<Result<SharedSource, MediaError>> {
    if !is_lrf_name(name) || !crate::mp4::sniff(head) {
        return None;
    }
    open_as(open_lrf, name, reader.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quaternion turned `deg` degrees about x.
    fn q(deg: f64) -> [f64; 4] {
        let (s, c) = (deg.to_radians() / 2.0).sin_cos();
        [s, 0.0, 0.0, c]
    }

    /// The attitude as a quaternion turns the sphere the way the camera's matrix form does: the
    /// body's rotation transposed, after the sphere's mount in the body.
    #[test]
    fn the_sphere_attitude_matches_the_cameras_matrix() {
        let n = (0.1f64 * 0.1 + 0.3 * 0.3 + 0.2 * 0.2 + 0.92 * 0.92).sqrt();
        let q = [0.1 / n, -0.3 / n, 0.2 / n, 0.92 / n];
        let [x, y, z, w] = q;
        let body = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        for mount in [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]] {
            let want = crate::stitch::mat_mul(&transpose(&body), &mount);
            let got = sphere_attitude(q, &mount).matrix();
            let off = (0..9).map(|k| (want[k / 3][k % 3] - got[k / 3][k % 3]).abs()).fold(0.0, f64::max);
            assert!(off < 1e-12, "{mount:?}: {got:?} against {want:?}");
        }
    }

    /// Up is the accelerometer's axis, whichever way round the accelerometer reports gravity:
    /// the picture's top settles it.
    #[test]
    fn up_follows_the_accelerometer_whichever_way_it_reports() {
        let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let to_sphere = |_: [f64; 4]| ident;
        for reading in [[0.1, 1.0, 0.0], [-0.1, -1.0, 0.0]] {
            let frames: Vec<_> = (0..3)
                .map(|k| (k * 40_000, filmcraft_osmo360::FrameMotion { attitude: Some([0.0, 0.0, 0.0, 1.0]), accel: Some(reading), ..Default::default() }))
                .collect();
            let up = world_up(&frames, &to_sphere, &ident).expect("up");
            // the sphere's y points down, so up is −y
            assert!(up[1] < -0.99, "{up:?}");
        }
        assert_eq!(world_up(&[], &to_sphere, &ident), None);
    }

    /// The millisecond stream is laid onto media time by each frame's own attitude: the stream
    /// sample equal to it lands on the frame's presentation time, whatever the camera's clock
    /// reads, and the samples between run evenly.
    #[test]
    fn the_attitude_stream_meets_each_frame_at_its_own_attitude() {
        // 25 fps: frames 40 ms apart; the camera's clock starts at 5 s; 40 samples a frame,
        // 1 ms apart; the frame's own attitude is its batch's tenth sample (9 ms in)
        let frames: Vec<(i64, filmcraft_osmo360::FrameMotion)> = (0..4)
            .map(|k: i64| {
                let attitudes: Vec<[f64; 4]> = (0..40).map(|i| q((k * 40 + i) as f64 * 0.1)).collect();
                let m = filmcraft_osmo360::FrameMotion {
                    frame_us: Some(5_000_000 + k as u64 * 40_000),
                    attitude: Some(attitudes[9]),
                    batch_us: Some(5_000_000 + k as u64 * 40_000),
                    attitudes,
                    accel: None,
                };
                (k * 40_000, m)
            })
            .collect();
        let s = stream(&frames).expect("a stream");
        assert_eq!(s.len(), 160);
        for (k, (pts, m)) in frames.iter().enumerate() {
            let at = s.iter().find(|(_, a)| Some(*a) == m.attitude).map(|(t, _)| *t);
            assert_eq!(at, Some(*pts), "frame {k}'s attitude at its presentation");
        }
        assert!(s.windows(2).all(|w| w[1].0 - w[0].0 == 1000), "evenly a millisecond apart");
        // without the stream there is none
        let bare: Vec<_> = frames.iter().map(|(t, m)| (*t, filmcraft_osmo360::FrameMotion { attitudes: Vec::new(), batch_us: None, ..m.clone() })).collect();
        assert!(stream(&bare).is_none());
    }

    #[test]
    fn name_gates_ignore_case() {
        assert!(is_osv_name("CAM_20261213155429_0035_D_001.OSV"));
        assert!(is_osv_name("clip.osv"));
        assert!(!is_osv_name("clip.mp4"));
        assert!(is_lrf_name("CAM_20261213155429_0035_D_001.LRF"));
        assert!(!is_lrf_name("CAM_20261213155429_0035_D_001.OSV"));
    }

    #[test]
    fn a_proxy_and_its_recording_name_each_other() {
        assert_eq!(osv_for_lrf("/card/DCIM/CAM_1_D_001.LRF").as_deref(), Some("/card/DCIM/CAM_1_D_001.OSV"));
        assert_eq!(osv_for_lrf("a/b.lrf").as_deref(), Some("a/b.osv"));
        assert_eq!(osv_for_lrf("a/b.mp4"), None);
        assert_eq!(lrf_candidates("/card/CAM_1_D_001.OSV").first().map(String::as_str), Some("/card/CAM_1_D_001.LRF"));
        assert!(lrf_candidates("x.mp4").is_empty());
    }

    /// A lens mounted nominally (front: lens x = −body y, lens y = body x, axis = body z)
    /// with no tilt projects lon 0 onto its own axis; the rear lens, turned half way about
    /// the shared vertical, onto its axis at lon 180.
    #[test]
    fn the_calibrated_poses_put_lon_zero_ahead_of_the_first_lens() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let lens =
            |q: [f64; 4]| filmcraft_osmo360::Lens { fx: 280.0, fy: 280.0, cx: 512.0, cy: 512.0, k: [0.0; 4], width: 1024.0, height: 1024.0, orientation: q };
        // lens → body as x y z w: the front a quarter turn about the axis, the rear a half
        // turn about body x after it
        let meta = filmcraft_osmo360::Meta { model: None, lenses: Some([lens([0.0, 0.0, -s, s]), lens([s, s, 0.0, 0.0])]) };
        let [f, r] = lenses_for(Some(&meta), 1024).expect("lenses");
        let apply = |m: &[[f64; 3]; 3], v: [f64; 3]| [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]);
        let ahead = apply(&f.rotation, [0.0, 0.0, 1.0]);
        assert!(ahead[2] > 0.999, "lon 0 is the front lens's axis: {ahead:?}");
        let behind = apply(&r.rotation, [0.0, 0.0, -1.0]);
        assert!(behind[2] > 0.999, "lon 180 is the rear lens's axis: {behind:?}");
        // up stays up for both (no lens is upside down in the sphere)
        assert!(apply(&f.rotation, [0.0, -1.0, 0.0])[1] < -0.999);
        assert!(apply(&r.rotation, [0.0, -1.0, 0.0])[1] < -0.999);
    }
}
