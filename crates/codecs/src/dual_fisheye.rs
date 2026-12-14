//! Dual-fisheye sources, whatever camera recorded them.
//!
//! A 360° camera with two back-to-back lenses writes its picture in one of two layouts:
//!
//! - two video tracks, one lens circle each ([`DualTrackFisheye`]: Insta360 INSV, DJI
//!   Osmo 360 OSV);
//! - one video track holding both circles side by side ([`CirclePairFisheye`]: the
//!   low-resolution proxies, Insta360 LRV and DJI LRF).
//!
//! Both play as the stitched equirectangular picture when the camera's reader can say how
//! its lenses project ([`FisheyeLens`]); without that, two tracks play side by side. The
//! camera-specific parts (finding the file, reading the calibration, naming the format)
//! live in each camera's module (`insta360`, `osv`); this module never names a camera, so
//! another one needs only a reader that hands over its lenses.

use std::sync::{Arc, Mutex};

use filmcraft_frame::{AudioBuffer, Chroma, PixelData, Region, VideoFrame};
use filmcraft_media::{FrameRequest, MediaError, MediaInfo, MediaSource};
use filmcraft_time::Tick;

use crate::CodecError;
use crate::gop::GopCache;
use crate::mp4::{Mp4Source, Mp4Video};
use crate::stitch::{self, FisheyeLens, Stitch};

/// How a dual-track file's two lens circles are presented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FisheyeLayout {
    /// The two fisheye circles side by side (the raw dual-fisheye layout).
    SideBySide,
    /// Stitched to equirectangular with the camera's calibration.
    Equirect,
}

/// The two fisheye tracks of a dual-lens file, decoded and placed side by side or stitched.
pub struct DualTrackFisheye {
    mp4: Mp4Source,
    info: MediaInfo,
    /// The second video track (the right lens) and its own decode cache.
    second: usize,
    second_cache: GopCache,
    /// The stitch mode: equirect when the camera gave a usable calibration.
    layout: FisheyeLayout,
    /// The calibration in pixels of the decoded circle, for the stitch (lens 0 = the
    /// primary track = front).
    lenses: Option<[FisheyeLens; 2]>,
    /// The square lens circle size, to bake the maps.
    circle: u32,
    /// The baked remaps and seam histories, one per output size asked for.
    stitch: Stitches,
}

impl DualTrackFisheye {
    /// The dual-track source over `mp4`. `lenses` turns the decoded circle size into the
    /// two lenses (front = the primary track first), or None when the camera gave no
    /// usable calibration: the tracks then play side by side. `container` names the format.
    /// Unsupported when the file is not two same-size video tracks, so the caller can leave
    /// it to the plain MP4 opener.
    pub(crate) fn new(mp4: Mp4Source, lenses: impl FnOnce(u32) -> Option<[FisheyeLens; 2]>, container: String) -> crate::Result<Self> {
        let vtracks = mp4.vtracks.clone();
        if vtracks.len() < 2 {
            return Err(CodecError::Unsupported("not a dual-fisheye file".into()));
        }
        let (Some(a), Some(b)) = (mp4.info().video.clone(), mp4.track_video_size(vtracks[1])) else {
            return Err(CodecError::Unsupported("dual-fisheye file without two video streams".into()));
        };
        if a.width != b.width || a.height != b.height || a.width == 0 || a.height == 0 {
            return Err(CodecError::Unsupported("dual-fisheye tracks differ in size".into()));
        }
        let lenses = if a.width == a.height { lenses(a.width) } else { None };
        let layout = if lenses.is_some() { FisheyeLayout::Equirect } else { FisheyeLayout::SideBySide };
        let (vw, vh) = match &lenses {
            Some(_) => stitch::equirect_size(a.width),
            None => (a.width.saturating_add(b.width), a.height),
        };
        let mut video = a.clone();
        video.width = vw;
        video.height = vh;
        video.bitrate = match (a.bitrate, b.bitrate) {
            (Some(x), Some(y)) => x.checked_add(y),
            (x, y) => x.or(y),
        };
        let mut info = mp4.info().clone();
        info.video = Some(video);
        info.container = container;
        let second_cache = GopCache::new(mp4.explicit_color);
        Ok(Self { mp4, info, second: vtracks[1], second_cache, layout, lenses, circle: a.width, stitch: Stitches::default() })
    }

    /// How the two circles are presented.
    pub fn layout(&self) -> FisheyeLayout {
        self.layout
    }

    fn second_frame(&self, t: Tick) -> crate::Result<Arc<VideoFrame>> {
        let ti = self.second;
        let ts = i64::from(self.mp4.file.tracks.get(ti).map(|x| x.timescale.max(1)).unwrap_or(1));
        let late = filmcraft_media::cancel::catch_up().map(|m| (t - m).to_rational_round(1, ts));
        self.second_cache.frame_late(&Mp4Video { src: &self.mp4, track: ti }, t.to_rational_round(1, ts), late)
    }

    /// Both lenses' pictures at `t`, the two tracks decoding at once (each has its own decoder,
    /// and a seek decodes a whole group of pictures in each). The second track runs on a
    /// thread of its own carrying this request's hints (cancellation, catch-up, draft). Neither
    /// is device-resident: the stitch reads both circles on the CPU, so a resident picture
    /// would only be downloaded again.
    fn circles(&self, t: Tick) -> Result<(Arc<VideoFrame>, Arc<VideoFrame>), MediaError> {
        let ctx = filmcraft_media::cancel::Context::current();
        std::thread::scope(|scope| {
            let second = scope.spawn(move || ctx.run(|| filmcraft_frame::with_resident_nv12(false, || self.second_frame(t))));
            let left = filmcraft_frame::with_resident_nv12(false, || self.mp4.video_at(t));
            let right = second.join().map_err(|_| MediaError::Decode("the second lens's decode failed".into()))?;
            Ok((left?, right?))
        })
    }

    /// Stitch two circles to equirect at the size `scale` asks for, baking that size's remap
    /// once (lazily, on its first frame).
    fn stitch_frames(&self, left: &VideoFrame, right: &VideoFrame, scale: f32) -> Result<Arc<VideoFrame>, MediaError> {
        let lenses = self.lenses.as_ref().ok_or_else(|| MediaError::Decode("equirect layout without calibration".into()))?;
        let (w, h) = self.info.video.as_ref().map(|v| (v.width, v.height)).unwrap_or((0, 0));
        self.stitch.stitch(lenses, self.circle, (w, h), scale, left, right)
    }
}

impl MediaSource for DualTrackFisheye {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn video_frame(&self, req: FrameRequest) -> Result<Arc<VideoFrame>, MediaError> {
        let t = req.time.max(Tick::ZERO);
        let (left, right) = self.circles(t)?;
        match self.layout {
            FisheyeLayout::Equirect => self.stitch_frames(&left, &right, req.scale),
            FisheyeLayout::SideBySide => hstack(&left, &right).ok_or_else(|| MediaError::Decode("dual-fisheye frames do not stack".into())),
        }
    }

    fn audio(&self, start: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        self.mp4.audio(start, frames, sample_rate)
    }

    fn audio_stream(&self, stream: usize, start: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        self.mp4.audio_stream(stream, start, frames, sample_rate)
    }
}

/// Which half of a [`CirclePairFisheye`] frame holds the front lens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontHalf {
    Left,
    Right,
}

/// One video track holding two lens circles side by side (a camera's low-resolution
/// proxy), played as the stitched equirectangular picture so it can stand in for the
/// full-resolution clip.
pub struct CirclePairFisheye {
    mp4: Mp4Source,
    info: MediaInfo,
    /// The calibration in pixels of one circle, lens 0 = front.
    lenses: [FisheyeLens; 2],
    /// The square circle size within the frame (half its width).
    circle: u32,
    /// Where the front lens's circle is.
    front: FrontHalf,
    /// The baked remaps and seam histories, one per output size asked for.
    stitch: Stitches,
}

impl CirclePairFisheye {
    /// The circle-pair source over `mp4`: one video track twice as wide as high. `lenses`
    /// turns the circle size into the two lenses (front first); without them there is no
    /// projection to stitch by and the file is left to the plain MP4 opener (Unsupported).
    pub(crate) fn new(mp4: Mp4Source, lenses: impl FnOnce(u32) -> Option<[FisheyeLens; 2]>, front: FrontHalf, container: String) -> crate::Result<Self> {
        if mp4.vtracks.len() != 1 {
            return Err(CodecError::Unsupported("not a single-track circle pair".into()));
        }
        let Some(v) = mp4.info().video.clone() else {
            return Err(CodecError::Unsupported("circle pair without a video stream".into()));
        };
        // the two circles fill the frame side by side: square, half its width each
        let Some(circle) = v.width.checked_div(2) else { return Err(CodecError::Unsupported("circle-pair frame too small".into())) };
        if circle < 8 || v.width % 2 != 0 || circle != v.height {
            return Err(CodecError::Unsupported("frame is not a side-by-side circle pair".into()));
        }
        let Some(lenses) = lenses(circle) else {
            return Err(CodecError::Unsupported("circle pair without a usable calibration".into()));
        };
        let (w, h) = stitch::equirect_size(circle);
        let mut video = v.clone();
        let mut info = mp4.info().clone();
        video.width = w;
        video.height = h;
        info.video = Some(video);
        info.container = container;
        Ok(Self { mp4, info, lenses, circle, front, stitch: Stitches::default() })
    }
}

impl MediaSource for CirclePairFisheye {
    fn info(&self) -> &MediaInfo {
        &self.info
    }

    fn video_frame(&self, req: FrameRequest) -> Result<Arc<VideoFrame>, MediaError> {
        let t = req.time.max(Tick::ZERO);
        // the stitch reads both circles on the CPU (see DualTrackFisheye::video_frame)
        let f = filmcraft_frame::with_resident_nv12(false, || self.mp4.video_at(t))?;
        let (cw, ch) = (f.width as usize, f.height as usize);
        let Some(circle) = cw.checked_div(2) else { return Err(MediaError::Decode("circle-pair frame too small".into())) };
        if circle != ch {
            return Err(MediaError::Decode("frame is not a circle pair".into()));
        }
        let left = f.cropped(Region { x: 0, y: 0, w: circle, h: ch });
        let right = f.cropped(Region { x: circle, y: 0, w: circle, h: ch });
        let (front, rear) = match self.front {
            FrontHalf::Left => (left, right),
            FrontHalf::Right => (right, left),
        };
        let (ew, eh) = self.info.video.as_ref().map(|v| (v.width, v.height)).unwrap_or((0, 0));
        // the camera's proxy only ever stands in for its recording on a monitor
        self.stitch.stitch_preview(&self.lenses, self.circle, (ew, eh), req.scale, &front, &rear)
    }

    fn audio(&self, start: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        self.mp4.audio(start, frames, sample_rate)
    }

    fn audio_stream(&self, stream: usize, start: i64, frames: usize, sample_rate: u32) -> Result<AudioBuffer, MediaError> {
        self.mp4.audio_stream(stream, start, frames, sample_rate)
    }
}

/// The narrowest stitched picture [`scaled_equirect`] makes for a reduced request: below this a
/// re-cut or a thumbnail loses more than the stitch saves.
const MIN_SCALED_WIDTH: u32 = 512;

/// The equirectangular size to stitch for a request at `scale` of the full `(w, h)`: the full
/// size halved as often as the result still covers the request (so the renderer never has to
/// enlarge it), at least [`MIN_SCALED_WIDTH`] wide, 2:1 and a multiple of 16 wide like
/// [`stitch::equirect_size`]. Halving in whole steps keeps the sizes a source bakes for to a
/// few, whatever scales playback, scrubbing and thumbnails ask for.
pub(crate) fn scaled_equirect((w, h): (u32, u32), scale: f32) -> (u32, u32) {
    let want = if scale.is_finite() { f64::from(w) * f64::from(scale.clamp(0.0, 1.0)) } else { f64::from(w) };
    let mut out = (w, h);
    loop {
        let half = (out.0 / 2) & !15;
        if half < MIN_SCALED_WIDTH || f64::from(half) < want || half * 2 != out.0 || out.1 != out.0 / 2 {
            return out;
        }
        out = (half, half / 2);
    }
}

/// Most output sizes one source keeps a bake for: full size for export and a paused full view,
/// one or two smaller ones for the monitors.
const MAX_STITCH_SIZES: usize = 3;

/// A source's baked remaps, one per output size it was asked for (most recent first), each with
/// its own seam history: the history describes the band at one size, so two sizes never share
/// it.
#[derive(Default)]
pub(crate) struct Stitches {
    slots: Mutex<Vec<StitchSlot>>,
}

/// One output size's bake and the seam history that goes with it.
struct StitchSlot {
    key: BakeKey,
    stitch: Arc<Stitch>,
    seam: Arc<stitch::SeamState>,
}

impl Stitches {
    /// Stitch two circles to the equirect a request at `scale` of the `full` size wants
    /// ([`scaled_equirect`]), baking that size the first time it is asked for. A reduced size
    /// is a monitor's picture and takes the preview seam cut ([`Stitch::for_preview`]); the
    /// full size, which exports render, keeps the exact one.
    pub(crate) fn stitch(
        &self,
        lenses: &[FisheyeLens; 2],
        circle: u32,
        full: (u32, u32),
        scale: f32,
        left: &VideoFrame,
        right: &VideoFrame,
    ) -> Result<Arc<VideoFrame>, MediaError> {
        self.stitch_as(lenses, circle, full, scale, false, (left, right))
    }

    /// [`Stitches::stitch`] with the preview seam ([`Stitch::for_preview`]) at every size: for a
    /// source that is only ever a monitor's stand-in (a camera's low-resolution proxy).
    pub(crate) fn stitch_preview(
        &self,
        lenses: &[FisheyeLens; 2],
        circle: u32,
        full: (u32, u32),
        scale: f32,
        left: &VideoFrame,
        right: &VideoFrame,
    ) -> Result<Arc<VideoFrame>, MediaError> {
        self.stitch_as(lenses, circle, full, scale, true, (left, right))
    }

    /// The two stitches above: `preview` takes the preview seam at every size, otherwise only
    /// below full size. `(left, right)` are the front and rear circles.
    fn stitch_as(
        &self,
        lenses: &[FisheyeLens; 2],
        circle: u32,
        full: (u32, u32),
        scale: f32,
        preview: bool,
        (left, right): (&VideoFrame, &VideoFrame),
    ) -> Result<Arc<VideoFrame>, MediaError> {
        let out = scaled_equirect(full, scale);
        let key = BakeKey { lenses: *lenses, circle, out, chroma: left.chroma(), preview: preview || out != full };
        let (s, seam) = {
            let mut g = self.slots.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match g.iter().position(|slot| slot.key == key) {
                Some(i) => {
                    let slot = g.remove(i);
                    let got = (slot.stitch.clone(), slot.seam.clone());
                    g.insert(0, slot);
                    got
                }
                None => {
                    let s = cached_bake(key.clone()).ok_or_else(|| MediaError::Decode("could not bake the dual-fisheye stitch".into()))?;
                    let seam = Arc::new(stitch::SeamState::new());
                    g.insert(0, StitchSlot { key, stitch: s.clone(), seam: seam.clone() });
                    g.truncate(MAX_STITCH_SIZES);
                    (s, seam)
                }
            }
        };
        s.apply(&seam, left, right).ok_or_else(|| MediaError::Decode("dual-fisheye stitch failed".into()))
    }
}

/// Stitch two circles to equirect, baking the remap once (lazily, on the first
/// frame) through the shared [`BAKES`] cache into `slot`. `lenses` are in pixels of
/// the `circle`-pixel circles, in the order [`Stitch::apply`] wants them: `left` =
/// lens 0 = front, `right` = lens 1 = rear. `out` is the equirectangular size to bake for.
#[cfg(test)]
pub(crate) fn stitch_pair(
    slot: &Mutex<Option<(BakeKey, Arc<Stitch>)>>,
    seam: &stitch::SeamState,
    lenses: &[FisheyeLens; 2],
    circle: u32,
    out: (u32, u32),
    left: &VideoFrame,
    right: &VideoFrame,
) -> Result<Arc<VideoFrame>, MediaError> {
    let key = BakeKey { lenses: *lenses, circle, out, chroma: left.chroma(), preview: false };
    let s = {
        let mut g = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match g.as_ref().filter(|(k, _)| *k == key).map(|(_, s)| s.clone()) {
            Some(s) => s,
            None => {
                let s = cached_bake(key.clone()).ok_or_else(|| MediaError::Decode("could not bake the dual-fisheye stitch".into()))?;
                *g = Some((key, s.clone()));
                s
            }
        }
    };
    s.apply(seam, left, right).ok_or_else(|| MediaError::Decode("dual-fisheye stitch failed".into()))
}

/// What a baked remap depends on: the lenses, the circle size, the equirect output
/// size and the chroma layout. Every part of one spanned recording bakes identically
/// from these.
#[derive(Clone, PartialEq)]
pub(crate) struct BakeKey {
    lenses: [FisheyeLens; 2],
    circle: u32,
    out: (u32, u32),
    chroma: Chroma,
    /// A reduced size for the monitors ([`Stitch::for_preview`]).
    preview: bool,
}

impl BakeKey {
    fn bake(&self) -> Option<Arc<Stitch>> {
        let (w, h) = (usize::try_from(self.out.0).ok()?, usize::try_from(self.out.1).ok()?);
        let s = Stitch::bake(&self.lenses, self.circle, w, h, self.chroma)?;
        Some(Arc::new(if self.preview { s.for_preview() } else { s }))
    }
}

/// Recent bakes, as long as something still uses them. Playing a multi-part
/// recording used to leave one ~240 MB remap set resident per part; every part
/// of one recording bakes identically, so this cache hands one bake to all of
/// them. Entries are `Weak`: a bake lives exactly as long as the sources
/// referencing it, and once a recording is fully closed its entry dies here
/// rather than pinning hundreds of megabytes until a capacity limit evicts it. A
/// revisit after every holder is gone simply re-bakes (~1 s, amortised over the
/// part it serves).
static BAKES: Mutex<Vec<(BakeKey, std::sync::Weak<Stitch>)>> = Mutex::new(Vec::new());

fn cached_bake(key: BakeKey) -> Option<Arc<Stitch>> {
    let mut b = BAKES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    b.retain(|(_, w)| w.strong_count() > 0);
    if let Some(i) = b.iter().position(|(k, _)| *k == key) {
        let s = b[i].1.upgrade()?;
        let e = b.remove(i);
        b.insert(0, e);
        return Some(s);
    }
    let s = key.bake()?;
    b.insert(0, (key, std::sync::Arc::downgrade(&s)));
    Some(s)
}

/// Two same-height frames side by side: planar for planar (lossless) when the
/// join is chroma-aligned, RGBA otherwise.
pub(crate) fn hstack(a: &VideoFrame, b: &VideoFrame) -> Option<Arc<VideoFrame>> {
    if a.height != b.height || a.width == 0 || b.width == 0 {
        return None;
    }
    let (w, h) = (a.width.checked_add(b.width)?, a.height);
    let (wu, hu) = (usize::try_from(w).ok()?, usize::try_from(h).ok()?);
    let (au, bu) = (usize::try_from(a.width).ok()?, usize::try_from(b.width).ok()?);
    let out = match (&a.data, &b.data) {
        (PixelData::Yuv8 { planes: pa, chroma: ca, .. }, PixelData::Yuv8 { planes: pb, chroma: cb, .. }) if ca == cb && chroma_join_ok(wu, hu, au, *ca) => {
            let (sw, sh) = ca.shifts();
            let mut planes = Vec::new();
            for (i, (x, y)) in pa.iter().zip(pb.iter()).enumerate() {
                // luma (plane 0) is full size; chroma is subsampled by the format's shifts
                let (sw, sh) = if i == 0 { (0, 0) } else { (sw, sh) };
                let (iw, ih) = (wu >> sw, hu >> sh);
                let (aw, bw) = (au >> sw, bu >> sw);
                let mut o = vec![0u8; iw.checked_mul(ih)?];
                for r in 0..ih {
                    let (ra, rb) = (x.get(r * aw..r * aw + aw)?, y.get(r * bw..r * bw + bw)?);
                    let row = r.checked_mul(iw)?;
                    o[row..row + aw].copy_from_slice(ra);
                    o[row + aw..row + iw].copy_from_slice(rb);
                }
                planes.push(Arc::new(o));
            }
            let [y, u, v] = <[Arc<Vec<u8>>; 3]>::try_from(planes).ok()?;
            VideoFrame { width: w, height: h, data: PixelData::Yuv8 { planes: [y, u, v], chroma: *ca, alpha: None }, color: a.color, par: (1, 1), pts: a.pts }
        }
        _ => {
            let (ra, rb) = (a.to_rgba8(), b.to_rgba8());
            let (aw, bw) = (au * 4, bu * 4);
            let mut o = vec![0u8; wu.checked_mul(hu)?.checked_mul(4)?];
            for r in 0..hu {
                let (sa, sb) = (r * aw, r * bw);
                let row = r * wu * 4;
                let (da, db) = (row, row + aw);
                o[da..db].copy_from_slice(ra.get(sa..sa + aw)?);
                o[db..db + bw].copy_from_slice(rb.get(sb..sb + bw)?);
            }
            VideoFrame::rgba8(w, h, o)
        }
    };
    Some(Arc::new(out.with_pts(a.pts)))
}

/// Whether the planar `hstack` can copy chroma exactly: on every axis the
/// format subsamples, a half width must divide evenly into whole chroma columns,
/// so the halves' `width >> shift` equals each source's true (rounding-up) chroma
/// width and the two together fill the joined row, and the joined height must
/// divide evenly into whole chroma ROWS, or the `height >> shift` the copy spans
/// would leave the last two luma picture rows of the output without a chroma row
/// of their own. Odd sizes fall through to the RGBA path instead of panicking in
/// `copy_from_slice` (width) or emitting a short plane (height).
fn chroma_join_ok(wu: usize, hu: usize, au: usize, chroma: Chroma) -> bool {
    let (sx, sy) = chroma.shifts();
    (sx == 0 || (wu & 1 == 0 && au & 1 == 0)) && (sy == 0 || (wu & 1 == 0 && hu & 1 == 0))
}

#[cfg(test)]
mod scale_tests {
    use super::scaled_equirect;

    /// A monitor's reduced request gets a smaller stitch that still covers it (the renderer
    /// never enlarges the sphere), in the 2:1 sizes the stitch bakes; a full request, and any
    /// size too small to halve again, keeps its size.
    #[test]
    fn a_reduced_request_stitches_smaller_but_covers_it() {
        let full = (5120, 2560);
        assert_eq!(scaled_equirect(full, 1.0), full);
        let mut last = full;
        for scale in [0.9, 0.5, 0.3, 0.2, 0.1, 0.01, 0.0, f32::NAN] {
            let (w, h) = scaled_equirect(full, scale);
            assert_eq!(w, h * 2, "2:1 at {scale}");
            assert_eq!(w % 16, 0, "a multiple of 16 at {scale}");
            if scale.is_finite() {
                assert!(f64::from(w) >= f64::from(full.0) * f64::from(scale), "{w} covers {scale}");
                assert!(w <= last.0, "a smaller request never stitches larger");
                last = (w, h);
            }
        }
        assert!(scaled_equirect(full, 0.5).0 < full.0, "half resolution stitches less");
        let small = (640, 320);
        assert_eq!(scaled_equirect(small, 0.1), small, "too small to halve");
    }
}
