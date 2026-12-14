//! Clean-room reader for the camera metadata of DJI Osmo 360 recordings.
//!
//! An Osmo 360 `.OSV` (and its `.LRF` proxy) is an ordinary MP4 whose `djmd` track
//! ("CAM meta") starts with a protobuf describing the camera and its two fisheye lenses:
//! focal lengths, principal point, the four coefficients of an equidistant fisheye and the
//! lens orientation. With those a stitch is exact. This crate reads only that protobuf; the
//! MP4 part is `filmcraft-isobmff`'s job and the stitch is `filmcraft-codecs`'.
//!
//! The layout is observed from camera files with a generic protobuf field dump; no DJI
//! binary was disassembled (clean-room, AGENTS.md). Every byte is treated as hostile: the
//! walk is bounded by the buffer and a depth limit, unknown fields are skipped, and a sample
//! that does not describe two usable lenses yields no lenses rather than an error. Fields
//! that identify the device (its serial number) are never read.
//!
//! Layer L0: no dependencies beyond `std`, no `unsafe`, builds for `wasm32-unknown-unknown`.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

/// The largest metadata sample read (the camera writes ~8 KB).
pub const MAX_SAMPLE: usize = 1 << 20;

/// What the camera metadata says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Meta {
    /// The camera model (`Osmo 360`).
    pub model: Option<String>,
    /// The two lenses in the order of the file's video tracks, when both are usable.
    pub lenses: Option<[Lens; 2]>,
}

/// One lens's factory calibration: an equidistant fisheye with polynomial distortion in pixels of a
/// `width` × `height` image, oriented by `orientation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    /// The angle `θ` from the axis lands at radius `θ + k[0] θ² + k[1] θ³ + k[2] θ⁴ + k[3] θ⁵`
    /// (every power: read as Kannala–Brandt's odd powers the radius folds back at 91°, short of
    /// the circle's edge).
    pub k: [f64; 4],
    /// The image size the calibration is in.
    pub width: f64,
    pub height: f64,
    /// The rotation from the lens frame (x right, y down, z along the axis) to the camera
    /// body, a unit quaternion `[x, y, z, w]`.
    pub orientation: [f64; 4],
}

impl Lens {
    /// The calibration for a `circle` × `circle` decoded picture of this lens (the camera
    /// calibrates at the sensor's full size; proxies are smaller). None when the
    /// calibration's image is not square or the sizes are unusable.
    pub fn scaled_to(&self, circle: u32) -> Option<Lens> {
        let c = f64::from(circle);
        if self.width.is_nan() || self.width <= 0.0 || (self.width - self.height).abs() > 0.5 || circle == 0 {
            return None;
        }
        let s = c / self.width;
        Some(Lens { fx: self.fx * s, fy: self.fy * s, cx: self.cx * s, cy: self.cy * s, width: c, height: c, ..*self })
    }

    /// The orientation as a rotation matrix (lens frame → body), rows by columns.
    pub fn rotation(&self) -> [[f64; 3]; 3] {
        let [x, y, z, w] = self.orientation;
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    }

    /// Whether the numbers describe a lens a stitch can use.
    fn usable(&self) -> bool {
        let n = (self.orientation.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let finite = [self.fx, self.fy, self.cx, self.cy, self.width, self.height].iter().chain(&self.k).chain(&self.orientation).all(|v| v.is_finite());
        finite && self.fx > 0.0 && self.fy > 0.0 && self.width > 0.0 && self.height > 0.0 && (n - 1.0).abs() < 0.01
    }
}

/// Read the camera metadata from the first sample of a `djmd` track. `Ok` with no lenses
/// when the sample parses but does not describe two usable lenses; an error only when the
/// sample is too large to be one.
pub fn parse_camera_meta(sample: &[u8]) -> Result<Meta, String> {
    if sample.len() > MAX_SAMPLE {
        return Err(format!("camera metadata sample of {} bytes is too large", sample.len()));
    }
    let mut meta = Meta::default();
    let mut lenses: [Option<Lens>; 2] = [None, None];
    for f in Fields::new(sample) {
        match (f.number, f.value) {
            (1, Value::Bytes(info)) => {
                for g in Fields::new(info) {
                    if let (1, Value::Bytes(device)) = (g.number, g.value) {
                        for h in Fields::new(device) {
                            if let (10, Value::Bytes(model)) = (h.number, h.value) {
                                meta.model = std::str::from_utf8(model).ok().filter(|m| !m.is_empty() && m.len() <= 64).map(str::to_string);
                            }
                        }
                    }
                }
            }
            (2, Value::Bytes(stream)) => {
                for g in Fields::new(stream) {
                    if let (6, Value::Bytes(calibration)) = (g.number, g.value) {
                        for h in Fields::new(calibration) {
                            if let (n @ (1 | 2), Value::Bytes(lens)) = (h.number, h.value)
                                && let Some(slot) = lenses.get_mut(n as usize - 1)
                                && slot.is_none()
                            {
                                *slot = lens_from(lens);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let [Some(a), Some(b)] = lenses {
        meta.lenses = Some([a, b]);
    }
    Ok(meta)
}

/// The camera body's attitude in one per-frame `djmd` sample (field `3.2.9`): a unit
/// quaternion `[x, y, z, w]` that takes directions in a fixed world frame into the camera body
/// (the frame the lens orientations are given in), sampled at the frame. The camera writes one
/// per video frame from its gyroscope, which is what stabilizing the picture needs. None when
/// the sample carries none, or carries one that is not a rotation.
pub fn parse_frame_attitude(sample: &[u8]) -> Option<[f64; 4]> {
    if sample.len() > MAX_SAMPLE {
        return None;
    }
    unit_quaternion(sub(sub(sub(sample, 3)?, 2)?, 9)?)
}

/// The most attitude samples read from one frame's motion record (the camera writes about one
/// a millisecond, so 34 a frame at 29.97 fps and 1000 a frame at 1 fps).
pub const MAX_FRAME_MOTION: usize = 4096;

/// The camera's motion record for one video frame (one `djmd` sample after the first).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameMotion {
    /// The frame's time on the camera's clock, microseconds (field `3.1.2`).
    pub frame_us: Option<u64>,
    /// The camera body's attitude at one moment of the frame (field `3.2.9`; see
    /// [`parse_frame_attitude`]). It is one of [`Self::attitudes`], the one at the middle of the
    /// frame's readout.
    pub attitude: Option<[f64; 4]>,
    /// The attitude stream the camera writes about once a millisecond (field `3.3.2.1`): the
    /// time of the first of [`Self::attitudes`] on the frame's clock, microseconds, and the
    /// attitudes after it, evenly spaced up to the first of the next frame's batch. Each is a
    /// unit quaternion `[x, y, z, w]` taking the world into the body, like `attitude`.
    pub batch_us: Option<u64>,
    pub attitudes: Vec<[f64; 4]>,
    /// The accelerometer at the frame, in g along the body's axes (the axes of
    /// [`Self::attitude`]): at rest it is gravity, which says which way is up. The camera writes
    /// it in field `3.2.10`, fields `2`–`4`, along axes of its own: body x is its field 4, body
    /// y its field 3 and body z its field 2 reversed (the one turn under which gravity stays put
    /// in the world over a handheld clip whose attitude turned 75°; the order of fields 2 and 3
    /// is the less certain, as that clip mostly turned about the vertical).
    pub accel: Option<[f64; 3]>,
}

/// The camera's motion record for one frame: its time, the attitude at the frame and the
/// millisecond attitude stream (see [`FrameMotion`]). None when the sample is too large to
/// be one; fields that are missing or are not rotations are left out.
pub fn parse_frame_motion(sample: &[u8]) -> Option<FrameMotion> {
    if sample.len() > MAX_SAMPLE {
        return None;
    }
    let mut m = FrameMotion { attitude: parse_frame_attitude(sample), ..FrameMotion::default() };
    let Some(frame) = sub(sample, 3) else { return Some(m) };
    m.frame_us = sub(frame, 1).and_then(|b| varint_field(b, 2));
    m.accel = sub(frame, 2).and_then(|b| sub(b, 10)).and_then(accel);
    for stream in Fields::new(frame).filter_map(|f| bytes_of(&f, 3)) {
        for imu in Fields::new(stream).filter_map(|f| bytes_of(&f, 2)) {
            for batch in Fields::new(imu).filter_map(|f| bytes_of(&f, 1)) {
                if m.batch_us.is_none() {
                    m.batch_us = varint_field(batch, 1);
                }
                for q in Fields::new(batch).filter_map(|f| bytes_of(&f, 3)) {
                    if m.attitudes.len() >= MAX_FRAME_MOTION {
                        break;
                    }
                    if let Some(q) = unit_quaternion(q) {
                        m.attitudes.push(q);
                    }
                }
            }
        }
    }
    Some(m)
}

/// Three `f32` fields `2`–`4` as an acceleration in g along the body's axes (see
/// [`FrameMotion::accel`]); None when one is missing or it is not a
/// plausible one (finite, under 16 g).
fn accel(buf: &[u8]) -> Option<[f64; 3]> {
    let mut a = [None::<f64>; 3];
    for f in Fields::new(buf) {
        if let (n @ 2..=4, Value::Fixed32(x)) = (f.number, f.value)
            && let Some(slot) = a.get_mut(n as usize - 2)
        {
            *slot = Some(f64::from(f32::from_bits(x)));
        }
    }
    let a = [a[2]?, a[1]?, -a[0]?];
    let n = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    (n.is_finite() && n < 16.0).then_some(a)
}

/// The bytes of field `f` when it is the length-delimited field `n`.
fn bytes_of<'a>(f: &Field<'a>, n: u64) -> Option<&'a [u8]> {
    match f.value {
        Value::Bytes(b) if f.number == n => Some(b),
        _ => None,
    }
}

/// The first varint field `n` of the message `buf`.
fn varint_field(buf: &[u8], n: u64) -> Option<u64> {
    Fields::new(buf).find_map(|f| match f.value {
        Value::Varint(v) if f.number == n => Some(v),
        _ => None,
    })
}

/// A message of four `f32` fields `1`–`4` read as a unit quaternion `[x, y, z, w]`, normalised;
/// None when one is missing or they are not near unit length.
fn unit_quaternion(buf: &[u8]) -> Option<[f64; 4]> {
    let mut q = [None::<f64>; 4];
    for f in Fields::new(buf) {
        if let (n @ 1..=4, Value::Fixed32(x)) = (f.number, f.value)
            && let Some(slot) = q.get_mut(n as usize - 1)
        {
            *slot = Some(f64::from(f32::from_bits(x)));
        }
    }
    let q = [q[0]?, q[1]?, q[2]?, q[3]?];
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    (n.is_finite() && (n - 1.0).abs() < 0.01).then(|| q.map(|v| v / n))
}

/// The first length-delimited field `n` of the message `buf`.
fn sub(buf: &[u8], n: u64) -> Option<&[u8]> {
    Fields::new(buf).find_map(|f| match f.value {
        Value::Bytes(b) if f.number == n => Some(b),
        _ => None,
    })
}

/// One lens message, when it holds every number a stitch needs and they are usable.
fn lens_from(buf: &[u8]) -> Option<Lens> {
    let mut v = [None::<f64>; 12];
    let mut q = [None::<f64>; 4];
    for f in Fields::new(buf) {
        match (f.number, f.value) {
            (n @ 1..=11, Value::Fixed32(x)) => {
                if let Some(slot) = v.get_mut(n as usize) {
                    *slot = Some(f64::from(f32::from_bits(x)));
                }
            }
            (28, Value::Bytes(quat)) => {
                for g in Fields::new(quat) {
                    if let (n @ 1..=4, Value::Fixed32(x)) = (g.number, g.value)
                        && let Some(slot) = q.get_mut(n as usize - 1)
                    {
                        *slot = Some(f64::from(f32::from_bits(x)));
                    }
                }
            }
            _ => {}
        }
    }
    let lens = Lens {
        fx: v[1]?,
        fy: v[2]?,
        cx: v[3]?,
        cy: v[4]?,
        k: [v[5]?, v[6]?, v[7]?, v[8]?],
        width: v[10]?,
        height: v[11]?,
        orientation: [q[0]?, q[1]?, q[2]?, q[3]?],
    };
    lens.usable().then_some(lens)
}

/// A protobuf field value (groups and 64-bit fixed values are skipped by the walk).
#[derive(Clone, Copy)]
enum Value<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64,
    Bytes(&'a [u8]),
}

struct Field<'a> {
    number: u64,
    value: Value<'a>,
}

/// The fields of one protobuf message, in order; the walk stops at the first malformed byte.
struct Fields<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, at: 0 }
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Field<'a>;

    fn next(&mut self) -> Option<Field<'a>> {
        let (key, at) = varint(self.buf, self.at)?;
        let number = key >> 3;
        if number == 0 {
            self.at = self.buf.len();
            return None;
        }
        let (value, end) = match key & 7 {
            0 => {
                let (v, end) = varint(self.buf, at)?;
                (Value::Varint(v), end)
            }
            1 => (Value::Fixed64, at.checked_add(8).filter(|&e| e <= self.buf.len())?),
            2 => {
                let (n, start) = varint(self.buf, at)?;
                let end = start.checked_add(usize::try_from(n).ok()?).filter(|&e| e <= self.buf.len())?;
                (Value::Bytes(self.buf.get(start..end)?), end)
            }
            5 => {
                let b = self.buf.get(at..at.checked_add(4)?)?;
                (Value::Fixed32(u32::from_le_bytes([b[0], b[1], b[2], b[3]])), at + 4)
            }
            _ => {
                self.at = self.buf.len();
                return None;
            }
        };
        self.at = end;
        Some(Field { number, value })
    }
}

/// A base-128 varint at `i`: the value and the index after it.
fn varint(buf: &[u8], mut i: usize) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(i)?;
        i += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Some((v, i));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(field: u32, wire: u8) -> Vec<u8> {
        varint_bytes((u64::from(field) << 3) | u64::from(wire))
    }

    fn varint_bytes(mut v: u64) -> Vec<u8> {
        let mut o = Vec::new();
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                o.push(b);
                return o;
            }
            o.push(b | 0x80);
        }
    }

    fn bytes(field: u32, payload: &[u8]) -> Vec<u8> {
        let mut o = key(field, 2);
        o.extend(varint_bytes(payload.len() as u64));
        o.extend_from_slice(payload);
        o
    }

    fn f32_field(field: u32, v: f32) -> Vec<u8> {
        let mut o = key(field, 5);
        o.extend(v.to_le_bytes());
        o
    }

    /// A lens message as the camera writes it (a few other fields around the ones read).
    fn lens_msg(fx: f32, cx: f32, quat: [f32; 4]) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend(f32_field(1, fx));
        o.extend(f32_field(2, fx));
        o.extend(f32_field(3, cx));
        o.extend(f32_field(4, cx));
        for (i, k) in [0.066f32, -0.0099, 0.0072, -0.0054].into_iter().enumerate() {
            o.extend(f32_field(5 + i as u32, k));
        }
        o.extend(f32_field(10, 3840.0));
        o.extend(f32_field(11, 3840.0));
        o.extend(f32_field(12, -179.5));
        o.extend(f32_field(25, -1000.0));
        let mut q = Vec::new();
        for (i, v) in quat.into_iter().enumerate() {
            q.extend(f32_field(1 + i as u32, v));
        }
        o.extend(bytes(28, &q));
        o
    }

    /// A metadata sample: device info (a serial-like field the reader must skip, the model),
    /// then the stream message holding both lenses and a later lens profile.
    fn sample() -> Vec<u8> {
        let device = [bytes(1, b"x.proto"), bytes(5, b"SERIAL"), bytes(10, b"Osmo 360")].concat();
        let info = bytes(1, &device);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let calibration = [
            bytes(1, &lens_msg(1048.8, 1910.3, [0.0, 0.0, -s, s])),
            bytes(2, &lens_msg(1053.0, 1914.9, [s, s, 0.0, 0.0])),
            bytes(11, &lens_msg(1000.0, 1900.0, [0.0, 0.0, 0.0, 1.0])),
        ]
        .concat();
        let mut stream = bytes(1, &bytes(3, b"video"));
        stream.extend(key(5, 0));
        stream.push(2);
        stream.extend(bytes(6, &calibration));
        [bytes(1, &info), bytes(2, &stream)].concat()
    }

    #[test]
    fn reads_the_model_and_both_lenses_in_track_order() {
        let m = parse_camera_meta(&sample()).unwrap();
        assert_eq!(m.model.as_deref(), Some("Osmo 360"));
        let [a, b] = m.lenses.expect("two lenses");
        assert!(a.fx < b.fx, "lens 1 then lens 2, not the later profile");
        assert!(a.cx < 1912.0 && b.cx > 1912.0);
        assert!(a.k[0] > 0.0 && a.k[1] < 0.0);
    }

    #[test]
    fn the_two_lenses_look_opposite_ways() {
        let [a, b] = parse_camera_meta(&sample()).unwrap().lenses.unwrap();
        let (ra, rb) = (a.rotation(), b.rotation());
        // each lens's axis in the body is the matrix's third column
        let dot: f64 = (0..3).map(|i| ra[i][2] * rb[i][2]).sum();
        assert!(dot < -0.99, "back to back: {dot}");
    }

    #[test]
    fn scaling_to_a_proxy_circle_keeps_the_angles() {
        let [a, _] = parse_camera_meta(&sample()).unwrap().lenses.unwrap();
        let p = a.scaled_to(1024).unwrap();
        assert!(p.fx < a.fx && p.cx < a.cx);
        assert!(((p.fx / p.width) - (a.fx / a.width)).abs() < 1e-9, "the field of view is the same");
        assert_eq!(p.k, a.k);
        assert!(a.scaled_to(0).is_none());
    }

    #[test]
    fn a_lens_missing_a_number_leaves_no_lenses() {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let mut short = lens_msg(1048.8, 1910.3, [0.0, 0.0, -s, s]);
        // drop the focal length (the first field, 5 bytes)
        short.drain(..5);
        let calibration = [bytes(1, &short), bytes(2, &lens_msg(1053.0, 1914.9, [s, s, 0.0, 0.0]))].concat();
        let data = bytes(2, &bytes(6, &calibration));
        let m = parse_camera_meta(&data).unwrap();
        assert!(m.lenses.is_none());
    }

    #[test]
    fn an_orientation_that_is_not_a_rotation_is_refused() {
        let calibration = [bytes(1, &lens_msg(1048.8, 1910.3, [0.0, 0.0, 0.0, 2.0])), bytes(2, &lens_msg(1053.0, 1914.9, [0.0, 0.0, 0.0, 1.0]))].concat();
        let m = parse_camera_meta(&bytes(2, &bytes(6, &calibration))).unwrap();
        assert!(m.lenses.is_none());
    }

    #[test]
    fn foreign_and_oversized_samples() {
        assert_eq!(parse_camera_meta(&[]).unwrap(), Meta::default());
        assert_eq!(parse_camera_meta(b"not a protobuf at all").unwrap().lenses, None);
        assert!(parse_camera_meta(&vec![0u8; MAX_SAMPLE + 1]).is_err());
    }

    /// Every single-byte change and every truncation of a good sample parses without a panic.
    fn frame_sample(quat: [f32; 4]) -> Vec<u8> {
        let q: Vec<u8> = quat.iter().enumerate().flat_map(|(i, v)| f32_field(i as u32 + 1, *v)).collect();
        // the frame's other fields come first, as the camera writes them
        let mut stream = f32_field(5, 1.0);
        stream.extend(bytes(9, &q));
        bytes(3, &bytes(2, &stream))
    }

    #[test]
    fn reads_the_attitude_of_a_frame() {
        let q = parse_frame_attitude(&frame_sample([0.28, 0.05, -0.02, 0.958])).expect("attitude");
        assert!((q.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-9, "normalised: {q:?}");
        assert!(q[0] > 0.2 && q[3] > 0.9, "{q:?}");
        // not a rotation, or not there at all
        assert_eq!(parse_frame_attitude(&frame_sample([2.0, 0.0, 0.0, 0.0])), None);
        assert_eq!(parse_frame_attitude(&sample()), None);
        assert_eq!(parse_frame_attitude(&[]), None);
    }

    /// A frame's sample with its clock time, its attitude and a batch of the millisecond stream.
    fn motion_sample(frame_us: u64, batch_us: u64, quats: &[[f32; 4]]) -> Vec<u8> {
        let quat = |q: &[f32; 4]| -> Vec<u8> { q.iter().enumerate().flat_map(|(i, v)| f32_field(i as u32 + 1, *v)).collect() };
        let mut header = key(1, 0);
        header.extend(varint_bytes(7));
        header.extend(key(2, 0));
        header.extend(varint_bytes(frame_us));
        let mut batch = key(1, 0);
        batch.extend(varint_bytes(batch_us));
        batch.extend(key(2, 0));
        batch.extend(varint_bytes(3));
        for q in quats {
            batch.extend(bytes(3, &quat(q)));
        }
        batch.extend(f32_field(4, 4.875));
        let mut stream = f32_field(5, 1.0);
        stream.extend(bytes(9, &quat(&quats[quats.len() / 2])));
        let mut acc = f32_field(1, 0.5);
        for (i, v) in [-0.09f32, -0.01, -0.98].into_iter().enumerate() {
            acc.extend(f32_field(i as u32 + 2, v));
        }
        stream.extend(bytes(10, &acc));
        let mut frame = bytes(1, &header);
        frame.extend(bytes(2, &stream));
        frame.extend(bytes(3, &bytes(2, &bytes(1, &batch))));
        bytes(3, &frame)
    }

    #[test]
    fn reads_the_motion_stream_of_a_frame() {
        let quats = [[0.0, 0.0, 0.0, 1.0], [0.01, 0.0, 0.0, 0.99995], [0.02, 0.0, 0.0, 0.9998], [2.0, 0.0, 0.0, 0.0]];
        let m = parse_frame_motion(&motion_sample(1_000_000, 999_500, &quats)).expect("motion");
        assert_eq!(m.frame_us, Some(1_000_000));
        assert_eq!(m.batch_us, Some(999_500));
        // gravity, mostly along the camera's field 4, which is the body's x
        assert!(m.accel.is_some_and(|a| a[0] < -0.9 && a[2].abs() < 0.2), "{:?}", m.accel);
        // the stream in its order, the one that is not a rotation left out
        assert_eq!(m.attitudes.len(), 3);
        assert!(m.attitudes[0][0] < m.attitudes[1][0] && m.attitudes[1][0] < m.attitudes[2][0], "{:?}", m.attitudes);
        // the frame's own attitude is one of the stream's
        assert!(m.attitude.is_some_and(|q| m.attitudes.contains(&q)));
        // a sample without the stream has none
        assert!(parse_frame_motion(&frame_sample([0.28, 0.05, -0.02, 0.958])).is_some_and(|m| m.attitudes.is_empty() && m.batch_us.is_none()));
    }

    #[test]
    fn hostile_mutations_never_panic() {
        for good in [sample(), frame_sample([0.28, 0.05, -0.02, 0.958]), motion_sample(1_000_000, 999_500, &[[0.0, 0.0, 0.0, 1.0], [0.01, 0.0, 0.0, 0.99995]])]
        {
            for i in 0..good.len() {
                for v in [0x00u8, 0x7f, 0x80, 0xff, good[i] ^ 0x08] {
                    let mut b = good.clone();
                    b[i] = v;
                    let r = std::panic::catch_unwind(|| (parse_camera_meta(&b), parse_frame_attitude(&b), parse_frame_motion(&b)));
                    assert!(r.is_ok(), "panic with byte {i} = {v:#x}");
                }
                let r = std::panic::catch_unwind(|| (parse_camera_meta(&good[..i]), parse_frame_attitude(&good[..i]), parse_frame_motion(&good[..i])));
                assert!(r.is_ok(), "panic truncated at {i}");
            }
        }
    }
}
