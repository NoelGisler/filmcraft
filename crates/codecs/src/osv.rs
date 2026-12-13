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

/// The most attitude samples read from one file: a frame each, so ten hours at 60 fps.
const MAX_ATTITUDE_SAMPLES: usize = 2_160_000;

/// Reads the camera's attitude from every sample of its metadata track: the body's attitude
/// each frame ([`filmcraft_osmo360::parse_frame_attitude`]) turned into the stitched sphere's
/// frame, which is the front lens's nominal mount in the body (as [`lenses_for`] sets it up).
fn attitude_reader(meta: Option<&filmcraft_osmo360::Meta>) -> Option<AttitudeReader> {
    let [front, _] = meta?.lenses?;
    let sphere_to_body = nominal(&front.rotation());
    Some(Box::new(move |mp4: &Mp4Source| {
        let ti = meta_track(mp4)?;
        let track = mp4.file.tracks.get(ti)?;
        let ts = i64::from(track.timescale);
        if ts <= 0 || track.samples.len() > MAX_ATTITUDE_SAMPLES {
            return None;
        }
        let first = track.samples.first()?.pts;
        let samples: Vec<_> = (0..track.samples.len())
            .filter(|&i| track.samples.get(i).is_some_and(|s| s.size as usize <= filmcraft_osmo360::MAX_SAMPLE))
            .filter_map(|i| {
                let q = filmcraft_osmo360::parse_frame_attitude(&mp4.read(ti, i).ok()?)?;
                let pts = track.samples.get(i)?.pts.checked_sub(first)?;
                // the quaternion takes world directions into the body; its transpose takes the body to the world
                let body_to_world = transpose(&filmcraft_osmo360::Lens { orientation: q, ..front }.rotation());
                Some((filmcraft_time::Tick::from_rational(pts, 1, ts), crate::stitch::mat_mul(&body_to_world, &sphere_to_body)))
            })
            .collect();
        (!samples.is_empty()).then(|| AttitudeTrack::new(samples))
    }))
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
