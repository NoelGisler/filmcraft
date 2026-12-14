//! Insta360 INSV sources: an MP4 (usually two fisheye video tracks + audio) with a
//! proprietary metadata trailer, and the LRV low-resolution proxies the camera writes
//! beside them.
//!
//! The MP4 part is opened by [`Mp4Source`]; [`filmcraft_insta360`] reads the trailer at
//! end-of-file, which carries the camera model and the factory lens calibration. A file
//! whose trailer parses and whose two video tracks are the same size plays as a single
//! dual-fisheye picture: the two lens circles side by side (the layout the calibration
//! and the Immersive Video effects expect), reported as the `Insta360 INSV` container.
//! Anything else (no trailer, one track, mismatched sizes) is left to the plain MP4
//! opener.
//!
//! An `.lrv` (`LRV_<date>_<time>_01_<seg>.lrv`, beside `VID_<date>_<time>_00_<seg>.insv`)
//! is the camera's low-resolution proxy: one H.264 track holding the same dual-fisheye
//! picture at a fraction of the size, with the same trailer (its calibration and its
//! first-part reference name the `VID` recording). The circles sit in the *reverse* of
//! the INSV's track order — left = rear, right = front, verified against both lenses'
//! decoded tracks on X4 and X4 Air footage — so [`LrvSource`] swaps them before the
//! stitch. The engine attaches LRVs as INSV items' proxies on import.

use std::sync::Arc;

use filmcraft_media::{MediaError, SharedSource};

#[cfg(test)]
use crate::dual_fisheye::{BakeKey, attitude_key, bake_key, hstack, stitch_pair};
use crate::dual_fisheye::{CirclePairFisheye, DualTrackFisheye, FrontHalf, Level, LevelTrack};
use crate::gyro::{self, AxisMap, Orientation};
use crate::mp4::Mp4Source;
#[cfg(test)]
use crate::stitch::Stitch;
use crate::stitch::{self, FisheyeLens, FisheyeProjection};
use crate::{CodecError, Src};
#[cfg(test)]
use filmcraft_frame::{Chroma, PixelData, VideoFrame};
#[cfg(test)]
use filmcraft_media::FrameRequest;
use filmcraft_time::Tick;
#[cfg(test)]
use std::sync::Mutex;

/// An Insta360 INSV: the two fisheye tracks, stitched with the trailer's calibration.
pub type InsvSource = DualTrackFisheye;

/// An Insta360 LRV proxy: one track holding both circles, stitched like its INSV.
pub type LrvSource = CirclePairFisheye;

/// Whether a source stands its picture up with its own gravity readings, or leaves it in the
/// frame its calibration describes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Levelling {
    /// Tip the whole file once, by the gravity its sensor settled on before the first frame:
    /// what a still's single exposure has, and all a take's one remap can be given. This is
    /// what playback does.
    ///
    /// A take does *not* get a turn per frame, and the reason is money rather than geometry.
    /// Each different attitude is a different remap ([`BakeKey`]), and a full-size remap pair
    /// takes 2.3 s to bake on a desktop CPU while a 24 fps frame has 41.7 ms of budget
    /// (`cargo run --release -p filmcraft-codecs --example attitude_bench`). The attitude
    /// belongs after the bake instead, in the resample the seam rewrite is building — see
    /// `docs/insta360-stitch.md`, "What the motion tier costs a take".
    #[default]
    Settled,
    /// A turn per frame, from each frame's own gravity reading. Costs a remap per frame, so
    /// `insv_parity` measures with this (and it is what a held camera deserves once the turn
    /// rides the resample), but playback does not use it yet.
    PerFrame,
    /// No turn at all, so a seam number can be read with the attitude tier out of it — and
    /// what every Insta360 source did before the tier existed.
    Off,
}

/// The share of a file's records that has to point the same way for that way to be called the
/// pose it was held at. Three fifths is above a three-way tie and below what a camera leaning on
/// its own lens guard reads (`_069`, whose maker-rendered turn is 15.9°, agrees on 0.978 of its
/// records); a walked take agrees on less than a third of its own samples and states nothing.
const SETTLED_AGREEMENT: f64 = 0.6;

/// The turn that stands a file's picture up, read from the pose its sensor settled into.
///
/// A still's camera sat somewhere for its one exposure and a take's mostly sat somewhere for its
/// first frames, so the same question — which way was the device held — answers both, and the
/// answer is the direction most records agree on rather than their mean: a mean of a file that
/// was levelled and then tipped, or set down and then picked up, points at neither. A file whose
/// records do not agree ([`SETTLED_AGREEMENT`] short) was being carried rather than leaned, and
/// states no attitude at all.
pub fn settled_attitude(motion: &filmcraft_insta360::SampleStream, axes: AxisMap) -> Option<Orientation> {
    let held = motion.dominant()?;
    (held.agreement > SETTLED_AGREEMENT).then(|| axes.top(held.direction)).flatten().map(gyro::levelled)
}

/// The turn that stands a source's picture up, and how often it has to be asked for.
///
/// [`Level::None`] keeps the frame the calibration describes: a file whose trailer states no
/// readings, and a measurement that wants the attitude tier out of the number
/// ([`Levelling::Off`]). [`Settled`](Levelling::Settled) gives the whole file one turn;
/// [`PerFrame`](Levelling::PerFrame) asks its gravity track at each frame's own moment, which buys
/// a fresh bake with every answer (see [`BakeKey`]'s `attitude` for what that costs).
///
/// A track does not inherit the settled reading's steadiness gate: that gate exists because a
/// mean of a carried camera's readings cancels out and stops naming a direction, while a track
/// answers each frame off one reading at a time, so it keeps stating an attitude on a take that
/// was walked. Both say nothing rather than guess at a pose with no readings under it.
pub(crate) fn level_of(stream: &filmcraft_insta360::SampleStream, levelling: Levelling, axes: AxisMap) -> Level {
    match levelling {
        Levelling::Off => Level::None,
        Levelling::Settled => settled_attitude(stream, axes).map_or(Level::None, Level::Settled),
        Levelling::PerFrame => Gravity::new(stream, axes).map_or(Level::None, |g| Level::Track(Arc::new(g))),
    }
}

/// A take's gravity, per moment: the readings a frame's attitude is read from.
///
/// The two clocks. A record is stamped in microseconds of the camera's uptime, an unsigned
/// counter that started whenever the device woke, while a frame is asked for in [`Tick`]s from
/// the item's first frame; nothing in a file says where one clock's zero sits inside the other.
/// The maker's own pre-buffer runs a few tenths of a second ahead of the first frame
/// (`docs/insta360-stitch.md`), and the streams read here span a take plus about that much, so
/// this aligns them by holding a track's earliest reading to be the take's own first frame:
/// `t` of zero asks for `times_us[0]`, and a later `t` for that plus its own microseconds.
/// Whether the camera's uptime clock really starts where the take does is a measurement that
/// still has to confirm — a wrong answer is a constant time offset on the track, which shows up
/// as the true tilt arriving at the wrong frames rather than as a different tilt, and the
/// per-frame parity numbers on a moving-head take are what will settle it.
#[derive(Clone, Debug)]
pub(crate) struct Gravity {
    /// Microseconds of uptime, ascending — a stream only continues while its clock steps
    /// onward, so the records of one run are ordered by construction.
    times_us: Vec<u64>,
    /// What the accelerometer felt, in g along the file's own three axes, one row per reading.
    accel_g: Vec<[f64; 3]>,
    /// Which camera axis each of those three is: a device fact, measured for these parts.
    axes: AxisMap,
}

impl Gravity {
    /// The track a stream states: its longest run, which is the take's own rather than a stale
    /// stretch the rolling buffer left behind. `None` when the trailer holds no readable
    /// readings, which is a file with its sensors off.
    fn new(stream: &filmcraft_insta360::SampleStream, axes: AxisMap) -> Option<Gravity> {
        let run = stream.longest()?;
        let mut times_us = Vec::with_capacity(run.len());
        let mut accel_g = Vec::with_capacity(run.len());
        for sample in run.samples() {
            let reading = [
                sample.accel_g(0, filmcraft_insta360::ACCEL_FULL_SCALE_G),
                sample.accel_g(1, filmcraft_insta360::ACCEL_FULL_SCALE_G),
                sample.accel_g(2, filmcraft_insta360::ACCEL_FULL_SCALE_G),
            ];
            // A damaged row says nothing about either its moment or its direction; the
            // neighbour carries across it here, as `gyro::Poses` does across a broken step.
            if reading.iter().all(|v| v.is_finite()) {
                times_us.push(sample.timestamp_us);
                accel_g.push(reading);
            }
        }
        (!times_us.is_empty()).then_some(Gravity { times_us, accel_g, axes })
    }
}

impl LevelTrack for Gravity {
    /// The attitude of the frame at media time `t`: which way was up in the reading nearest that
    /// moment, stood on end. A reading of no direction (a dead axis, or a stream that only ever
    /// read nothing) answers identity, the same as a file with no track at all.
    fn attitude_at(&self, t: Tick) -> Orientation {
        let Some(&first) = self.times_us.first() else { return Orientation::IDENTITY };
        // Media time to uptime: see the type's note on the two clocks.
        let wanted = u64::try_from(t.0.max(0) / gyro::TICKS_PER_US).unwrap_or(u64::MAX).saturating_add(first);
        // The nearest reading to that moment. The stream ascends, so one bisect names the two
        // neighbours, and the earlier of them wins a tie so a seek repeats itself.
        let after = self.times_us.partition_point(|&u| u < wanted);
        let best = match (after.checked_sub(1), self.times_us.get(after)) {
            (Some(before), Some(&next)) if next.saturating_sub(wanted) < wanted.saturating_sub(self.times_us[before]) => after,
            (Some(before), _) => before,
            (None, Some(_)) => 0,
            (None, None) => return Orientation::IDENTITY,
        };
        self.axes.top(self.accel_g[best]).map(gyro::levelled).unwrap_or(Orientation::IDENTITY)
    }
}

/// One trailer lens (already scaled to the circle) as the stitch takes it: the unified
/// projection, posed by its yaw and pitch (the firmware de-rolls the image, so `roll`
/// describes the sensor mount, not the picture), plus a half turn for the rear lens
/// (`index` 1, facing −Z).
fn fisheye(l: &filmcraft_insta360::Lens, index: usize) -> FisheyeLens {
    let r = stitch::rot_yx(l.yaw.to_radians(), l.pitch.to_radians());
    FisheyeLens {
        fx: l.fx,
        fy: l.fy,
        cx: l.cx,
        cy: l.cy,
        projection: FisheyeProjection::Unified { xi: l.xi, k1: l.k1, k2: l.k2, k3: l.k3, p1: l.p1, p2: l.p2 },
        rotation: if index == 1 { stitch::mat_mul(&stitch::rot_yx(std::f64::consts::PI, 0.0), &r) } else { r },
        offset: [l.tx, l.ty, l.tz],
    }
}

/// Both trailer lenses (front first, scaled to the circle) as the stitch takes them
/// ([`stitch::Stitch::bake`]).
pub fn fisheye_pair(l: [filmcraft_insta360::Lens; 2]) -> [FisheyeLens; 2] {
    [fisheye(&l[0], 0), fisheye(&l[1], 1)]
}

/// The trailer's lenses for a `circle`-pixel circle, if it carries a usable calibration.
fn lenses_for(meta: Option<&filmcraft_insta360::Meta>, circle: u32) -> Option<[FisheyeLens; 2]> {
    let [l0, l1] = meta?.lenses?;
    Some(fisheye_pair([l0.scale_to_circle(0, circle)?, l1.scale_to_circle(1, circle)?]))
}

/// Open an INSV: its two video tracks, stitched to equirectangular with the trailer's
/// calibration (or side by side without one). Unsupported when the file is not the
/// dual-track layout, so the plain MP4 opener can take it.
pub fn open_insv(name: &str, reader: filmcraft_media::SharedReader) -> crate::Result<InsvSource> {
    open_insv_levelled(name, reader, Levelling::default(), AxisMap::default())
}

/// As [`open_insv`], with the attitude tier decided: `Levelling::Off` plays the file in the frame
/// its own calibration describes, and `axes` names which way the file's sensor axes point inside
/// it (`gyro::AxisMap` — no file states that, so a sweep measures it). Both are what a parity run
/// switches to tell one tier's error from another's.
pub fn open_insv_levelled(name: &str, reader: filmcraft_media::SharedReader, levelling: Levelling, axes: AxisMap) -> crate::Result<InsvSource> {
    let mp4 = Mp4Source::open_reader(name, reader.clone())?;
    let meta = filmcraft_insta360::parse(&Src(reader)).map_err(|e| CodecError::Container(e.to_string()))?;
    let container = match meta.as_ref().and_then(|m| m.model.as_deref()) {
        Some(model) => format!("Insta360 INSV ({model})"),
        None => "Insta360 INSV".into(),
    };
    let level = meta.as_ref().map(|m| level_of(m.samples(), levelling, axes)).unwrap_or_default();
    Ok(DualTrackFisheye::new(mp4, |circle| lenses_for(meta.as_ref(), circle), container)?.with_level(level))
}

/// Open an LRV, the low-resolution proxy the camera writes beside an INSV recording
/// (`LRV_…_.lrv`): one H.264 track holding the two lens circles side by side in the
/// *reverse* of the INSV's track order — left = rear, right = front, verified against both
/// lenses' decoded tracks on X4 and X4 Air footage — with the same trailer and calibration.
/// Without the trailer's calibration there is no projection to stitch by and the file is
/// left to the MP4 opener (Unsupported).
pub fn open_lrv(name: &str, reader: filmcraft_media::SharedReader) -> crate::Result<LrvSource> {
    open_lrv_levelled(name, reader, Levelling::default(), AxisMap::default())
}

/// As [`open_lrv`], with the attitude tier and the mounting decided: see
/// [`open_insv_levelled`] for why a caller switches either.
pub fn open_lrv_levelled(name: &str, reader: filmcraft_media::SharedReader, levelling: Levelling, axes: AxisMap) -> crate::Result<LrvSource> {
    let mp4 = Mp4Source::open_reader(name, reader.clone())?;
    let meta = filmcraft_insta360::parse(&Src(reader)).map_err(|e| CodecError::Container(e.to_string()))?;
    let container = match meta.as_ref().and_then(|m| m.model.as_deref()) {
        Some(model) => format!("Insta360 LRV ({model})"),
        None => "Insta360 LRV".into(),
    };
    let level = meta.as_ref().map(|m| level_of(m.samples(), levelling, axes)).unwrap_or_default();
    Ok(CirclePairFisheye::new(mp4, |circle| lenses_for(meta.as_ref(), circle), FrontHalf::Right, container)?.with_level(level))
}

/// INSV files are named by the camera (`VID_…_.insv`); the extension is the cheap gate
/// before reading the trailer.
fn is_insv_name(name: &str) -> bool {
    name.rsplit('.').next().is_some_and(|e| e.eq_ignore_ascii_case("insv"))
}

/// LRV proxy files are named by the camera beside their recording (`LRV_…_.lrv`).
fn is_lrv_name(name: &str) -> bool {
    name.rsplit('.').next().is_some_and(|e| e.eq_ignore_ascii_case("lrv"))
}

/// Whether the last bytes of a file carry the INSV trailer signature.
fn has_trailer(tail: &[u8]) -> bool {
    tail.len() >= 72 && tail.get(tail.len() - 32..) == Some(filmcraft_insta360::SIGNATURE_BYTES)
}

pub fn opener(name: &str, bytes: Arc<[u8]>) -> Option<Result<SharedSource, MediaError>> {
    if !is_insv_name(name) || bytes.len() < 72 {
        return None;
    }
    if !has_trailer(&bytes[bytes.len() - 72..]) {
        return None;
    }
    let r: filmcraft_media::SharedReader = Arc::new(filmcraft_media::reader::MemReader(bytes));
    match open_insv(name, r) {
        Ok(s) => Some(Ok(Arc::new(s) as SharedSource)),
        // not the dual-fisheye layout after all: let the MP4 opener take it
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

/// The Insta360 source `name` names, with the attitude tier decided: exactly what
/// [`reader_opener`] and [`lrv_reader_opener`] do, for a caller (the parity harness) that has to
/// say `Levelling::Off` and cannot pass an argument through a function pointer. `None` when the
/// name is neither container this module reads or its tracks refuse the stitch, so the plain
/// openers can still have the file.
pub fn open_levelling(name: &str, reader: &filmcraft_media::SharedReader, levelling: Levelling, axes: AxisMap) -> Option<Result<SharedSource, MediaError>> {
    let (insv, lrv) = (is_insv_name(name), is_lrv_name(name));
    if !(insv || lrv) || reader.len() < 72 {
        return None;
    }
    let mut tail = [0u8; 72];
    reader.read_at(reader.len() - 72, &mut tail).ok()?;
    if !has_trailer(&tail) {
        return None;
    }
    // The two containers differ only in how their circles are laid out, so the same shape opens
    // either and hands back a source.
    let opened: crate::Result<SharedSource> = if lrv {
        open_lrv_levelled(name, reader.clone(), levelling, axes).map(|s| Arc::new(s) as SharedSource)
    } else {
        open_insv_levelled(name, reader.clone(), levelling, axes).map(|s| Arc::new(s) as SharedSource)
    };
    match opened {
        Ok(s) => Some(Ok(s)),
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

/// What a take's own records say about the frame at media time `t`, as a turn. For a caller that
/// wants to *report* the attitude tier rather than bake with it (`insv_parity` prints this); a
/// source holds its [`Level`] and pays for the track once instead of per frame.
#[must_use]
pub fn frame_attitude(stream: &filmcraft_insta360::SampleStream, t: Tick, axes: AxisMap) -> Orientation {
    level_of(stream, Levelling::PerFrame, axes).attitude_at(t)
}

pub fn reader_opener(name: &str, head: &[u8], reader: &filmcraft_media::SharedReader) -> Option<Result<SharedSource, MediaError>> {
    if !is_insv_name(name) || !crate::mp4::sniff(head) || reader.len() < 72 {
        return None;
    }
    let mut tail = [0u8; 72];
    if let Err(e) = reader.read_at(reader.len() - 72, &mut tail) {
        // the file is still being fetched: say so (the pending flag is set) so the
        // dispatcher shows a slate and retries, rather than passing the file to the
        // plain MP4 opener, whose Ok it would cache unstitched
        return filmcraft_media::pending::is_set().then_some(Err(MediaError::Io(e.to_string())));
    }
    if !has_trailer(&tail) {
        return None;
    }
    match open_insv(name, reader.clone()) {
        Ok(s) => Some(Ok(Arc::new(s) as SharedSource)),
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

pub fn lrv_opener(name: &str, bytes: Arc<[u8]>) -> Option<Result<SharedSource, MediaError>> {
    if !is_lrv_name(name) || bytes.len() < 72 {
        return None;
    }
    if !has_trailer(&bytes[bytes.len() - 72..]) {
        return None;
    }
    let r: filmcraft_media::SharedReader = Arc::new(filmcraft_media::reader::MemReader(bytes));
    match open_lrv(name, r) {
        Ok(s) => Some(Ok(Arc::new(s) as SharedSource)),
        // not the circle-pair layout after all: let the MP4 opener take it
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

pub fn lrv_reader_opener(name: &str, head: &[u8], reader: &filmcraft_media::SharedReader) -> Option<Result<SharedSource, MediaError>> {
    if !is_lrv_name(name) || !crate::mp4::sniff(head) || reader.len() < 72 {
        return None;
    }
    let mut tail = [0u8; 72];
    if let Err(e) = reader.read_at(reader.len() - 72, &mut tail) {
        // as in `reader_opener`: a still-fetching file must come back, not be cached as one
        return filmcraft_media::pending::is_set().then_some(Err(MediaError::Io(e.to_string())));
    }
    if !has_trailer(&tail) {
        return None;
    }
    match open_lrv(name, reader.clone()) {
        Ok(s) => Some(Ok(Arc::new(s) as SharedSource)),
        Err(CodecError::Unsupported(_)) => None,
        Err(e) => Some(Err(e.into())),
    }
}

/// Split the name of a spanned-recording part into its recording prefix and
/// segment number, whatever the file's extension: `VID_20261010_205908_00_055.insv`
/// -> `("VID_20261010_205908_00_", 55)`, and equally `VID_20261010_205908_00_055.mp4`
/// for a recording the user renamed or re-wrapped: the camera's naming survives, and
/// name-level matching (siblings, proxies) should too. None for any other name.
/// [`spanned_part`] adds the camera's own extension rule on top.
pub fn recording_part(name: &str) -> Option<(String, u32)> {
    let (stem, _ext) = name.rsplit_once('.')?;
    let stem = stem.rsplit(['/', '\\']).next().unwrap_or(stem);
    // VID_/LRV_ + 8-digit date + _ + 6-digit time + _ + 2-digit lens + _ +
    // 3-digit segment
    if stem.len() < 26 || !(stem.get(..4).is_some_and(|s| s.eq_ignore_ascii_case("VID_")) || stem.get(..4).is_some_and(|s| s.eq_ignore_ascii_case("LRV_"))) {
        return None;
    }
    let (head, seg) = stem.rsplit_once('_')?;
    if seg.len() != 3 || !seg.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    let (head, lens) = head.rsplit_once('_')?;
    if lens.len() != 2 || !lens.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    let (date, time) = head.get(4..)?.split_once('_')?;
    if date.len() != 8 || time.len() != 6 || !date.as_bytes().iter().all(u8::is_ascii_digit) || !time.as_bytes().iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some((format!("{head}_{lens}_"), seg.parse().ok()?))
}

/// Split the name of a spanned-recording part into its recording prefix and
/// segment number: `VID_20261010_205908_00_055.insv` -> `("VID_20261010_205908_00_", 55)`, or
/// `LRV_20261010_205908_01_055.lrv` -> `("LRV_20261010_205908_01_", 55)` for the camera's
/// low-resolution proxy chain. The camera names parts `VID_<date>_<time>_<lens>_<seg>.insv`
/// (and their `LRV_..._.lrv` twins) and plays them back to back; None for any other name
/// (single-file recordings use their own naming, and other extensions go through
/// [`recording_part`]).
pub fn spanned_part(name: &str) -> Option<(String, u32)> {
    let (_stem, ext) = name.rsplit_once('.')?;
    let family = match ext.to_ascii_lowercase().as_str() {
        "insv" => "VID_",
        "lrv" => "LRV_",
        _ => return None,
    };
    let (prefix, seg) = recording_part(name)?;
    (prefix.starts_with(family)).then_some((prefix, seg))
}

/// The recording a [`spanned_part`] prefix belongs to: `VID_<date>_<time>_00_` and
/// `LRV_<date>_<time>_01_` are the same recording (the camera writes its
/// low-resolution proxy beside the main file, with its own family and stream fields),
/// so the key keeps only the `<date>_<time>` part. None for any other shape.
pub fn recording_key(prefix: &str) -> Option<&str> {
    // <VID|LRV>_ + 8-digit date + _ + 6-digit time + _
    let rest = prefix.get(4..prefix.len())?;
    let (key, tail) = rest.split_once('_')?;
    // tail: 6-digit time + _ + 2-digit stream + _
    if key.len() != 8
        || !key.as_bytes().iter().all(u8::is_ascii_digit)
        || tail.len() != 10
        || !tail.as_bytes()[..6].iter().all(u8::is_ascii_digit)
        || tail.as_bytes()[6] != b'_'
        || !tail.as_bytes()[7..9].iter().all(u8::is_ascii_digit)
        || !tail.ends_with('_')
    {
        return None;
    }
    rest.get(..15)
}

/// The X4 factory calibration as a camera writes it (INFO field 54, `OffsetV3`): two
/// lenses, side-by-side circles on a 16000×6000 sensor.
#[doc(hidden)]
pub const X4_OFFSET: &str = "2_1.948170_4623.310_4622.280_4005.910_3011.090_0.360_0.315_90.224_0.000000_0.000000_0.000000_0.39570114_1.25954950_-3.94179916_-0.00181744_0.00048328_16000_6000_71_1.948170_4615.100_4615.490_12009.110_2982.290_-0.492_0.369_89.702_0.000327_-0.000021_-0.031486_0.38433224_1.30846024_-4.00595903_0.00127593_0.00029782_16000_6000_71_197632";

/// A small synthetic dual-lens INSV for tests (also used by the engine's): an MP4 with
/// two same-size 64×32 ProRes tracks — `frames` samples each at 25 fps, lens 0 bright on
/// its left, lens 1 mirrored (or both flipped with `flip`) — plus a trailer naming the
/// model and calibration. `first_part` adds INFO field 26, marking a spanned recording.
#[doc(hidden)]
pub fn synthetic_insv(first_part: Option<&str>, frames: u32, flip: bool) -> Result<Vec<u8>, String> {
    synthetic_insv_circles(first_part, frames, flip, 64, 32)
}

/// The same with `w`×`h` circles (square ones are what the equirect stitch needs):
/// lens 0 (the front, the left circle) bright on its left half, lens 1 (the rear) on its
/// right, or swapped with `flip`.
#[doc(hidden)]
pub fn synthetic_insv_circles(first_part: Option<&str>, frames: u32, flip: bool, w: u32, h: u32) -> Result<Vec<u8>, String> {
    use filmcraft_isobmff::{Brand, FourCc, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};

    let (a, b) = (circle_frame(w, h, !flip)?, circle_frame(w, h, flip)?);
    let mut mux = Mp4Writer::new(std::io::Cursor::new(Vec::new()), WriterOptions::new(Brand::Mp4)).map_err(|e| e.to_string())?;
    let mut tracks = Vec::new();
    for _ in 0..2 {
        tracks.push(mux.add_track(TrackConfig::new(SampleEntry::prores(FourCc(*b"apch"), w as u16, h as u16), 25)).map_err(|e| e.to_string())?);
    }
    for (ti, d) in tracks.iter().zip([&a, &b]) {
        for _ in 0..frames.max(1) {
            mux.write_sample(*ti, WriteSample { data: d, duration: 1, composition_offset: 0, is_sync: true }).map_err(|e| e.to_string())?;
        }
    }
    let mut bytes = mux.finish().map_err(|e| e.to_string())?.into_inner();
    append_trailer(&mut bytes, first_part);
    Ok(bytes)
}

/// A small synthetic LRV proxy for tests: one `2c`×`c` ProRes track — two square circles
/// side by side in the camera's reversed order (left = rear, right = front), `frames`
/// samples at 25 fps, `flip` swapping the halves as [`synthetic_insv`] does — plus the
/// same trailer as the main files. `first_part` marks a spanned recording (the camera's
/// LRV trailers name the recording's first MAIN part).
///
/// The circles are one shade dimmer than [`synthetic_insv_circles`'] (a proxy is a
/// re-encode, never bit-identical), so a test can tell the two chains apart by level
/// while still checking they show the same layout.
#[doc(hidden)]
pub fn synthetic_lrv(first_part: Option<&str>, frames: u32, flip: bool) -> Result<Vec<u8>, String> {
    use filmcraft_isobmff::{Brand, FourCc, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};

    let c = 64u32;
    let (rear, front) = (lrv_circle(c, flip)?, lrv_circle(c, !flip)?);
    let f = hstack_encoded(c, &rear, &front)?;
    let mut mux = Mp4Writer::new(std::io::Cursor::new(Vec::new()), WriterOptions::new(Brand::Mp4)).map_err(|e| e.to_string())?;
    let ti = mux.add_track(TrackConfig::new(SampleEntry::prores(FourCc(*b"apch"), (c * 2) as u16, c as u16), 25)).map_err(|e| e.to_string())?;
    for _ in 0..frames.max(1) {
        mux.write_sample(ti, WriteSample { data: &f, duration: 1, composition_offset: 0, is_sync: true }).map_err(|e| e.to_string())?;
    }
    let mut bytes = mux.finish().map_err(|e| e.to_string())?.into_inner();
    append_trailer(&mut bytes, first_part);
    Ok(bytes)
}

/// One synthetic lens circle: half its width bright, half dark (`bright_left` picks
/// which), encoded as ProRes.
fn circle_frame(w: u32, h: u32, bright_left: bool) -> Result<Vec<u8>, String> {
    circle_frame_at(w, h, bright_left, 800)
}

/// The same with an explicit bright level (the LRV's circles sit a shade lower).
fn circle_frame_at(w: u32, h: u32, bright_left: bool, bright: u16) -> Result<Vec<u8>, String> {
    let mut fr = craft_video::prores::Frame::new(w, h, craft_video::prores::ChromaFormat::Yuv422, 10, false).map_err(|e| e.to_string())?;
    for (i, y) in fr.y.iter_mut().enumerate() {
        *y = if ((i as u32 % w) < w / 2) == bright_left { bright } else { 100 };
    }
    let mut enc = craft_video::prores::Encoder::new(craft_video::prores::Profile::Hq, w, h);
    enc.encode(&fr).map_err(|e| e.to_string())
}

/// One LRV circle: the same split as [`circle_frame`] at the proxy's level.
fn lrv_circle(c: u32, bright_left: bool) -> Result<Vec<u8>, String> {
    circle_frame_at(c, c, bright_left, 700)
}

/// Two same-size decoded ProRes frames side by side, re-encoded (for the LRV's single
/// circle-pair track).
fn hstack_encoded(c: u32, left: &[u8], right: &[u8]) -> Result<Vec<u8>, String> {
    let (l, r) = (craft_video::prores::decode_frame(left).map_err(|e| e.to_string())?, craft_video::prores::decode_frame(right).map_err(|e| e.to_string())?);
    let mut fr = craft_video::prores::Frame::new(c * 2, c, craft_video::prores::ChromaFormat::Yuv422, 10, false).map_err(|e| e.to_string())?;
    for y in 0..c as usize {
        for x in 0..c as usize {
            fr.y[y * (c * 2) as usize + x] = l.y[y * c as usize + x];
            fr.y[y * (c * 2) as usize + x + c as usize] = r.y[y * c as usize + x];
        }
    }
    let mut enc = craft_video::prores::Encoder::new(craft_video::prores::Profile::Hq, c * 2, c);
    enc.encode(&fr).map_err(|e| e.to_string())
}

/// Append the metadata trailer (INFO frame: model + OffsetV3 calibration, optional
/// first-part path, then the 72-byte header) to an MP4's bytes.
fn append_trailer(bytes: &mut Vec<u8>, first_part: Option<&str>) {
    let mut info = pb_field(2, b"Insta360 X4");
    info.extend(pb_field(54, X4_OFFSET.as_bytes()));
    if let Some(fp) = first_part {
        info.extend(pb_field(26, &pb_field(3, fp.as_bytes())));
    }
    let meta_start = bytes.len() as u64;
    bytes.extend_from_slice(&info);
    bytes.extend_from_slice(&[1, 1]);
    bytes.extend_from_slice(&(info.len() as i32).to_le_bytes());
    let mut head = vec![0u8; 72];
    head[32..36].copy_from_slice(&((bytes.len() - meta_start as usize + 72) as i32).to_le_bytes());
    head[36..40].copy_from_slice(&3i32.to_le_bytes());
    head[40..72].copy_from_slice(filmcraft_insta360::SIGNATURE_BYTES);
    bytes.extend_from_slice(&head);
}

fn pb_field(field: u32, payload: &[u8]) -> Vec<u8> {
    let mut v = varint_bytes((u64::from(field) << 3) | 2);
    v.extend(varint_bytes(payload.len() as u64));
    v.extend_from_slice(payload);
    v
}

fn varint_bytes(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use filmcraft_frame::Chroma;

    #[test]
    fn name_gate_is_case_insensitive() {
        assert!(is_insv_name("VID_20261010_205908_00_055.insv"));
        assert!(is_insv_name("CLIP.INSV"));
        assert!(!is_insv_name("clip.mp4"));
        assert!(!is_insv_name("noext"));
    }

    #[test]
    fn trailer_gate_checks_the_signature() {
        let mut tail = [0u8; 72];
        assert!(!has_trailer(&tail));
        tail[40..72].copy_from_slice(filmcraft_insta360::SIGNATURE_BYTES);
        assert!(has_trailer(&tail));
    }

    /// Two 4×2 YUV420 frames stacked: the right half of the result is the second frame.
    #[test]
    fn hstack_places_the_right_lens_on_the_right() {
        let mk = |v: u8| VideoFrame {
            width: 4,
            height: 2,
            data: PixelData::Yuv8 { planes: [Arc::new(vec![v; 8]), Arc::new(vec![128; 2]), Arc::new(vec![128; 2])], chroma: Chroma::C420, alpha: None },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: Tick::ZERO,
        };
        let out = hstack(&mk(10), &mk(200)).expect("stack");
        assert_eq!((out.width, out.height), (8, 2));
        let PixelData::Yuv8 { planes, chroma, .. } = &out.data else { panic!("yuv expected") };
        assert_eq!(*chroma, Chroma::C420);
        assert_eq!(&planes[0][..4], &[10, 10, 10, 10]);
        assert_eq!(&planes[0][4..8], &[200, 200, 200, 200]);
        assert_eq!(&planes[0][8..12], &[10, 10, 10, 10]);
        assert_eq!(&planes[0][12..16], &[200, 200, 200, 200]);
        assert_eq!(planes[1].len(), 4);
    }

    /// Two odd-width C420 frames: the planar join would copy 31 samples into a
    /// 32-sample row and panic, so the result comes through the RGBA path.
    #[test]
    fn hstack_of_odd_width_chroma_frames_joins_without_panicking() {
        let mk = |v: u8| VideoFrame {
            width: 63,
            height: 32,
            data: PixelData::Yuv8 {
                planes: [Arc::new(vec![v; 63 * 32]), Arc::new(vec![128; 32 * 16]), Arc::new(vec![128; 32 * 16])],
                chroma: Chroma::C420,
                alpha: None,
            },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: Tick::ZERO,
        };
        let out = hstack(&mk(10), &mk(200)).expect("stack even through RGBA");
        assert_eq!((out.width, out.height), (126, 32));
        let rgba = out.to_rgba8();
        let px = |x: usize, y: usize| rgba[(y * 126 + x) * 4];
        assert!(px(4, 4) + 100 < px(70, 4), "each half keeps its frame's luma: {} vs {}", px(4, 4), px(70, 4));
    }

    /// Two odd-height C420 frames: the planar copy would write 16 chroma rows
    /// into a 33-row picture that needs 17, leaving the last luma rows of the
    /// output without a chroma row of their own - so the join goes through RGBA.
    #[test]
    fn hstack_of_odd_height_chroma_frames_keeps_every_chroma_row() {
        let mk = |v: u8| VideoFrame {
            width: 64,
            height: 33,
            data: PixelData::Yuv8 {
                planes: [Arc::new(vec![v; 64 * 33]), Arc::new(vec![128; 32 * 17]), Arc::new(vec![128; 32 * 17])],
                chroma: Chroma::C420,
                alpha: None,
            },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: Tick::ZERO,
        };
        let out = hstack(&mk(10), &mk(200)).expect("stack through RGBA");
        assert_eq!((out.width, out.height), (128, 33));
        let rgba = out.to_rgba8();
        let px = |x: usize, y: usize| rgba[(y * 128 + x) * 4];
        assert!(px(4, 30) + 100 < px(70, 30), "the picture's last rows keep both halves' luma");
        assert!(px(4, 4) + 100 < px(70, 4));
    }

    /// A whole INSV built by the shared helper: it opens as one stacked dual-fisheye
    /// source and decodes, lens 0 bright-left and lens 1 mirrored.
    #[test]
    fn synthetic_insv_stacks_two_tracks() {
        let bytes = synthetic_insv(None, 1, false).expect("build");
        let src = opener("clip.insv", bytes.into()).expect("claimed").expect("open");
        let info = src.info();
        assert_eq!(info.container, "Insta360 INSV (Insta360 X4)");
        let v = info.video.as_ref().expect("video");
        assert_eq!((v.width, v.height), (128, 32), "two 64-wide circles side by side");
        let f = src.video_frame(FrameRequest::full(Tick::ZERO)).expect("frame");
        let l = f.luma8();
        let mean = |x0: usize, x1: usize| -> u32 {
            let mut s = 0u64;
            for r in 0..32 {
                for c in x0..x1 {
                    s += u64::from(l[r * 128 + c]);
                }
            }
            (s / (32 * (x1 - x0) as u64)) as u32
        };
        // lens 0 (left circle) is bright on its left; lens 1 (right) is dark on its left
        assert!(mean(0, 32) > mean(32, 64), "left circle bright-left");
        assert!(mean(64, 96) < mean(96, 128), "right circle dark-left");
    }

    #[test]
    fn spanned_part_names_split_at_the_segment() {
        assert_eq!(spanned_part("VID_20261010_205908_00_055.insv"), Some(("VID_20261010_205908_00_".into(), 55)));
        assert_eq!(spanned_part("/card/DCIM/Camera01/VID_20261010_205908_00_056.INSV"), Some(("VID_20261010_205908_00_".into(), 56)));
        assert_eq!(spanned_part("LRV_20261010_205908_01_055.lrv"), Some(("LRV_20261010_205908_01_".into(), 55)), "the proxy chain names the same way");
        assert_eq!(spanned_part("clip.insv"), None, "not camera naming");
        assert_eq!(spanned_part("VID_20261010_205908_00_5.insv"), None, "segment must be 3 digits");
        assert_eq!(spanned_part("VID_20261010_205908_00_055.mp4"), None, "not insv");
        assert_eq!(spanned_part("VID_short.insv"), None, "too short");
    }

    #[test]
    fn recording_key_matches_the_vid_and_lrv_twins() {
        assert_eq!(recording_key("VID_20261010_205908_00_"), Some("20261010_205908"));
        assert_eq!(recording_key("LRV_20261010_205908_01_"), Some("20261010_205908"), "the proxy chain is the same recording");
        assert_eq!(recording_key("VID_20261010_205909_00_"), Some("20261010_205909"), "a different time is a different recording");
        assert_eq!(recording_key("GS0071"), None, "not camera naming");
    }

    /// A whole LRV built by the shared helper: it opens as one stitched equirectangular
    /// source, and its picture matches the INSV of the same scene — the camera stores
    /// the LRV's circles in the reverse of the INSV's track order (left = rear), and
    /// the source must undo that.
    #[test]
    fn synthetic_lrv_stitches_like_the_insv_of_the_same_scene() {
        let insv = synthetic_insv_circles(None, 1, false, 64, 64).expect("build insv");
        let lrv = synthetic_lrv(None, 1, false).expect("build lrv");
        let a = opener("clip.insv", insv.into()).expect("claimed").expect("open");
        let b = lrv_opener("LRV_20261010_205908_01_054.lrv", lrv.into()).expect("claimed").expect("open");
        let (ia, ib) = (a.info(), b.info());
        assert_eq!(ib.container, "Insta360 LRV (Insta360 X4)");
        let (va, vb) = (ia.video.as_ref().expect("insv video"), ib.video.as_ref().expect("lrv video"));
        assert_eq!((va.width, va.height), (vb.width, vb.height), "the proxy reports the same equirect size");
        let (fa, fb) = (a.video_frame(FrameRequest::full(Tick::ZERO)).expect("insv frame"), b.video_frame(FrameRequest::full(Tick::ZERO)).expect("lrv frame"));
        let (la, lb) = (fa.luma8(), fb.luma8());
        assert_eq!(la.len(), lb.len());
        // the same scene: the layout agrees everywhere, and the levels sit within a
        // proxy re-encode's range (the helper's circles differ by one shade on purpose)
        let (ma, mb) = (la.iter().copied().max().unwrap_or(0), lb.iter().copied().max().unwrap_or(0));
        assert!(ma > 150 && mb > 150, "both chains show the bright circle");
        let diff = la.iter().zip(&lb).map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs()).max().unwrap_or(0);
        assert!(diff <= 40, "the LRV stitch matches the INSV stitch's layout: max luma diff {diff}");
    }

    /// The stitch maps the LRV's RIGHT circle (the front lens) to lon 0: a bright
    /// object only the front circle carries must land at the equirect centre, and one
    /// only the rear (left) circle carries must wrap to the frame edges. If the halves
    /// were not swapped, these two checks trade results.
    #[test]
    fn lrv_front_circle_is_the_right_half() {
        // front (right circle) bright, rear (left) plain
        let bytes = synthetic_lrv_front_bright(true).expect("build");
        let src = lrv_opener("LRV_20261010_205908_01_054.lrv", bytes.into()).expect("claimed").expect("open");
        let f = src.video_frame(FrameRequest::full(Tick::ZERO)).expect("frame");
        let l = f.luma8();
        let (w, h) = (f.width as usize, f.height as usize);
        let centre = usize::from(l[h / 2 * w + w / 2]);
        let edge = usize::from(l[h / 2 * w]);
        assert!(centre > edge + 40, "the right circle's object lands at lon 0: {centre} vs {edge}");
    }

    /// One LRV frame with the front (right) circle carrying a bright centre patch and
    /// the rear (left) circle plain, for the orientation test.
    fn synthetic_lrv_front_bright(_bright: bool) -> Result<Vec<u8>, String> {
        use filmcraft_isobmff::{Brand, FourCc, Mp4Writer, SampleEntry, TrackConfig, WriteSample, WriterOptions};

        let c = 64u32;
        let mut fr = craft_video::prores::Frame::new(c * 2, c, craft_video::prores::ChromaFormat::Yuv422, 10, false).map_err(|e| e.to_string())?;
        for (i, y) in fr.y.iter_mut().enumerate() {
            let (x, r) = ((i as u32 % (c * 2)), (i as u32 / (c * 2)));
            // a bright blob at the centre of the RIGHT (front) circle's own centre
            let in_blob = x >= c + c / 2 - 8 && x < c + c / 2 + 8 && r >= c / 2 - 8 && r < c / 2 + 8;
            *y = if in_blob { 800 } else { 64 };
        }
        let d = {
            let mut enc = craft_video::prores::Encoder::new(craft_video::prores::Profile::Hq, c * 2, c);
            enc.encode(&fr).map_err(|e| e.to_string())?
        };
        let mut mux = Mp4Writer::new(std::io::Cursor::new(Vec::new()), WriterOptions::new(Brand::Mp4)).map_err(|e| e.to_string())?;
        let ti = mux.add_track(TrackConfig::new(SampleEntry::prores(FourCc(*b"apch"), (c * 2) as u16, c as u16), 25)).map_err(|e| e.to_string())?;
        mux.write_sample(ti, WriteSample { data: &d, duration: 1, composition_offset: 0, is_sync: true }).map_err(|e| e.to_string())?;
        let mut bytes = mux.finish().map_err(|e| e.to_string())?.into_inner();
        append_trailer(&mut bytes, None);
        Ok(bytes)
    }

    /// The builder can mark a spanned recording (INFO field 26), and the parser reads it back.
    #[test]
    fn synthetic_insv_can_name_its_first_part() {
        struct S(Vec<u8>);
        impl filmcraft_insta360::ByteSource for S {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_at(&self, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
                let o = off as usize;
                buf.copy_from_slice(self.0.get(o..o + buf.len()).ok_or(std::io::ErrorKind::UnexpectedEof)?);
                Ok(())
            }
        }
        let bytes = synthetic_insv(Some("/DCIM/Camera01/VID_20261010_205908_00_054.insv"), 1, false).expect("build");
        let meta = filmcraft_insta360::parse(&S(bytes)).expect("parse").expect("trailer");
        assert_eq!(meta.first_part.as_deref(), Some("/DCIM/Camera01/VID_20261010_205908_00_054.insv"));
    }
}

/// Every part of one recording shares its bake, but shares nothing else: the
/// temporally-smoothed seam history must belong to one source, so playing two
/// sources alternately (two angles of one camera, a chain and its original)
/// cannot blend one source's flow history into the other's seam placement.
#[test]
fn shared_bakes_keep_seam_history_per_source() {
    let c = 256usize;
    let (w, h) = (336usize, 168usize);
    // Mid-grey circle with a bright vertical bar near the column that maps into
    // the lon +90 overlap band (the aligned_blend_does_not_ghost test's rig).
    let bar = |col: usize| -> VideoFrame {
        let mut y = vec![120u8; c * c];
        for r in c / 2 - 40..c / 2 + 40 {
            for x in col..col + 6 {
                y[r * c + x] = 240;
            }
        }
        VideoFrame {
            width: c as u32,
            height: c as u32,
            data: PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(vec![128; c * c / 4]), Arc::new(vec![128; c * c / 4])], chroma: Chroma::C420, alpha: None },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        }
    };
    let lens = |yaw: f64| filmcraft_insta360::Lens {
        xi: 1.94817,
        fx: c as f64 * 0.77,
        fy: c as f64 * 0.77,
        cx: c as f64 * 0.5,
        cy: c as f64 * 0.5,
        yaw,
        pitch: 0.0,
        roll: 0.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
        tx: 0.0,
        ty: 0.0,
        tz: 0.0,
        sensor_w: 2 * c as u32,
        sensor_h: c as u32,
    };
    let lenses = [lens(0.36), lens(-0.49)];
    // Two sources over the same bake: A is nearly aligned frame to frame (the
    // rear bar drifts one pixel); B sees a wide-parallax object. One shared
    // history would carry B's shift into A's second frame's rear warp.
    let (slot_a, seam_a) = (Mutex::new(None), stitch::SeamState::new());
    let (slot_b, seam_b) = (Mutex::new(None), stitch::SeamState::new());
    let st = |slot: &Mutex<Option<(BakeKey, Arc<Stitch>)>>, seam: &stitch::SeamState, f: &VideoFrame, r: &VideoFrame| {
        stitch_pair(slot, seam, bake_key(&fisheye_pair(lenses), c as u32, (w as u32, h as u32), Orientation::IDENTITY, f.chroma()), f, r).expect("stitch")
    };
    let a_front = bar(205);
    let (a0, a1) = (bar(209), bar(210));
    let b_rear = bar(232);
    let _a0 = st(&slot_a, &seam_a, &a_front, &a0);
    let alone = st(&slot_a, &seam_a, &a_front, &a1);
    // same frames, but B's two frames run between A's
    let (slot_a2, seam_a2) = (Mutex::new(None), stitch::SeamState::new());
    let _ = st(&slot_a2, &seam_a2, &a_front, &a0);
    let _ = st(&slot_b, &seam_b, &a_front, &b_rear);
    let _ = st(&slot_b, &seam_b, &a_front, &b_rear);
    let mixed = st(&slot_a2, &seam_a2, &a_front, &a1);
    assert_eq!(mixed.to_rgba8(), alone.to_rgba8(), "A's seam must not remember B's frames");
}

/// A file whose trailer is still being fetched (a web import): the opener must
/// report it through the pending flag so the caller retries — not return None,
/// which would let the plain MP4 opener claim the (already-read) head and
/// cache the clip unstitched. Once the bytes are there, the retry stitches.

#[test]
fn reader_opener_reports_a_trailer_still_fetching() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let bytes: Arc<[u8]> = synthetic_insv(None, 2, false).expect("build").into();
    struct HeadOnly(Arc<[u8]>, AtomicBool);
    impl filmcraft_media::reader::ByteReader for HeadOnly {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
            if !self.1.load(Ordering::Relaxed) {
                self.1.store(true, Ordering::Relaxed);
                return Err(filmcraft_media::pending::would_block());
            }
            buf.copy_from_slice(&self.0[offset as usize..offset as usize + buf.len()]);
            Ok(())
        }
    }
    let reader: filmcraft_media::SharedReader = Arc::new(HeadOnly(bytes.clone(), AtomicBool::new(false)));
    filmcraft_media::pending::take();
    let r = reader_opener("VID_20261010_205908_00_054.insv", &bytes[..32], &reader);
    assert!(matches!(r, Some(Err(filmcraft_media::MediaError::Io(_)))), "still fetching: an error, not a pass");
    assert!(filmcraft_media::pending::take(), "the opener reports the deferred read");
    // the bytes arrived: the same reader now opens as stitched equirect
    let r2 = reader_opener("VID_20261010_205908_00_054.insv", &bytes[..32], &reader).expect("opens once fetched");
    assert!(r2.is_ok(), "{:?}", r2.err().map(|e| e.to_string()));
}

/// Every part of a spanned recording bakes the same remap, so opening a second
/// part shares the first one's bake (`Arc::ptr_eq`) instead of allocating a
/// second ~240 MB set of tables, whatever the cache capacity allows.
#[test]
fn spanned_parts_share_one_bake() {
    let mut lens = filmcraft_insta360::Lens {
        xi: 1.4,
        fx: 32.0,
        fy: 32.0,
        cx: 32.0,
        cy: 32.0,
        yaw: 180.0,
        pitch: 0.0,
        roll: 0.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
        tx: -0.015,
        ty: 0.0,
        tz: 0.0,
        sensor_w: 128,
        sensor_h: 64,
    };
    let lenses = [lens, {
        lens.yaw = 0.0;
        lens
    }];
    let circle = 64usize;
    let frame = |bright: bool| -> VideoFrame {
        let mut y = vec![20u8; circle * circle];
        for (i, v) in y.iter_mut().enumerate() {
            *v = if bright { (i * 7) as u8 } else { 255 - i as u8 % 200 };
        }
        VideoFrame {
            width: circle as u32,
            height: circle as u32,
            data: PixelData::Yuv8 {
                planes: [Arc::new(y), Arc::new(vec![128; circle * circle / 4]), Arc::new(vec![128; circle * circle / 4])],
                chroma: Chroma::C420,
                alpha: None,
            },
            color: filmcraft_color::ColorInfo::REC709,
            par: (1, 1),
            pts: filmcraft_time::Tick::ZERO,
        }
    };
    let (l, r) = (frame(true), frame(false));
    let (slot_a, slot_b) = (Mutex::new(None), Mutex::new(None));
    let (seam_a, seam_b) = (stitch::SeamState::new(), stitch::SeamState::new());
    assert!(stitch_pair(&slot_a, &seam_a, bake_key(&fisheye_pair(lenses), 64, (96, 48), Orientation::IDENTITY, l.chroma()), &l, &r).is_ok());
    assert!(stitch_pair(&slot_b, &seam_b, bake_key(&fisheye_pair(lenses), 64, (96, 48), Orientation::IDENTITY, r.chroma()), &r, &l).is_ok());
    let sa = slot_a.lock().unwrap().as_ref().unwrap().1.clone();
    let sb = slot_b.lock().unwrap().as_ref().unwrap().1.clone();
    assert!(Arc::ptr_eq(&sa, &sb), "the second stitch re-baked the ~240 MB remap the first already had");
}

#[cfg(test)]
mod level_tests {
    use super::*;

    /// A track whose camera stood as its calibration describes and then fell onto its face,
    /// sampled a millisecond apart from uptime 5 s — a clock no media timestamp shared with.
    fn tipped_over() -> Gravity {
        let n = 4000u64;
        let times_us: Vec<u64> = (0..n).map(|i| 5_000_000 + i * 1000).collect();
        // Standing: one gravity down the first file axis. Onto its face: down the second.
        let accel_g: Vec<[f64; 3]> = (0..n).map(|i| if i < n / 2 { [-1.0, 0.0, 0.0] } else { [0.0, -1.0, 0.0] }).collect();
        Gravity { times_us, accel_g, axes: AxisMap::default() }
    }

    #[test]
    fn a_takes_frames_ask_their_own_moment() {
        let g = tipped_over();
        let second = filmcraft_time::TICKS_PER_SECOND;
        // The take's first frame is held to the track's first reading, so media time zero asks for
        // the standing camera — the calibration's own frame, which turns nothing. The track falls
        // over two seconds in.
        assert_eq!(g.attitude_at(Tick::ZERO), Orientation::IDENTITY, "a standing camera at t=0 must not be turned");
        assert_eq!(g.attitude_at(Tick(second / 2)), Orientation::IDENTITY, "a frame before the tip was given the later attitude");
        assert_ne!(g.attitude_at(Tick(second * 3)), Orientation::IDENTITY, "a take that fell over kept its first frame's attitude");
    }

    #[test]
    fn a_changed_attitude_is_a_new_bake_and_a_nudge_is_not() {
        // The remap is keyed on the attitude, so two frames levelled differently must not be handed
        // one map — a key that ignored the turn would silently reuse a map baked at the previous
        // frame's angle, which is the whole reason a take re-bakes.
        let g = tipped_over();
        let second = filmcraft_time::TICKS_PER_SECOND;
        assert_ne!(attitude_key(g.attitude_at(Tick::ZERO)), attitude_key(g.attitude_at(Tick(second * 3))), "two different turns hashed to one bake key");
        // And a track jittering by far less than the quantum must not grow a fresh ~180 MB remap
        // per frame: two readings a thousandth of a degree apart are the same map.
        let (one, another) = (gyro::levelled([0.0, -1.0, 0.0]), gyro::levelled([1e-7, -1.0, 0.0]));
        assert_ne!(one, another, "the test's own nudge changed nothing to nudge");
        assert_eq!(attitude_key(one), attitude_key(another), "sensor noise re-baked the map");
        assert_ne!(attitude_key(one), attitude_key(gyro::levelled([0.0, -1.0, 1e-3])), "a degree of turn kept the old map");
    }

    #[test]
    fn a_file_with_no_records_levels_nothing() {
        // The behaviour every Insta360 source had before the attitude tier: a trailer holding no
        // readable records states no attitude, and neither does a run that wants the attitude out
        // of its own number. All three bake the plain calibration frame.
        let empty = filmcraft_insta360::SampleStream::default();
        for levelling in [Levelling::Settled, Levelling::PerFrame, Levelling::Off] {
            assert_eq!(level_of(&empty, levelling, AxisMap::default()).attitude_at(Tick::ZERO), Orientation::IDENTITY, "{levelling:?} turned an empty file");
        }
    }
}
