# filmcraft-osmo360

A clean-room reader for the camera metadata a DJI Osmo 360 writes into its recordings,
written from camera files looked at with a generic protobuf field dump. Layer L0: no
dependencies beyond `std`, no `unsafe`, builds for `wasm32-unknown-unknown`. No DJI binary
was disassembled and no other reader's source was read; ffmpeg and ffprobe are used only to
list a file's tracks and pull their samples out.

## What an OSV and an LRF are

Both are ordinary MP4 files (`ftyp`/`moov`/`mdat`, encoder string `Osmo 360`):

| File | Video | Other tracks |
|---|---|---|
| `CAM_<date><time>_<n>_D_<seg>.OSV` | two HEVC Main 10 tracks, one square fisheye circle each (3840 × 3840) | AAC, two `djmd` tracks named `CAM meta`, two `dbgi` tracks named `CAM dbgi`, an MJPEG cover |
| `CAM_<date><time>_<n>_D_<seg>.LRF` | one H.264 track, both circles side by side (2048 × 1024) | AAC, two `djmd` `CAM meta` tracks, an MJPEG cover |

The LRF is the camera's low-resolution proxy of the OSV beside it (same name, other
extension). Its left circle is the OSV's first video track.

## The camera metadata

The first sample of the first `djmd` track is a protobuf. The fields this crate reads:

| Path | Meaning |
|---|---|
| `1.1.10` | camera model (`Osmo 360`) |
| `2.6.1`, `2.6.2` | the two lenses' calibration, in the order of the video tracks |

Each lens message holds `f32` fields: `1` `2` focal lengths, `3` `4` principal point, `5`–`8`
the four coefficients of an equidistant fisheye's distortion (the angle `θ` from the axis
lands at radius `θ + k1 θ² + k2 θ³ + k3 θ⁴ + k4 θ⁵`; the Kannala–Brandt reading, odd powers
only, folds back at 91° and puts the two lenses out of line), `10` `11` the image size
the calibration is in, and in `28` the lens's orientation as a unit quaternion `x y z w`
(the rotation from the lens frame, x right, y down, z along the axis, to the camera body).
Every sample after the first describes its video frame; in `3.2.9` it holds the camera body's
attitude at that frame as a unit quaternion `x y z w` taking a fixed world frame into the body,
from the gyroscope ([`parse_frame_attitude`]). Stabilizing a clip turns the picture back by it.
Other fields (device identity, recording settings, the rest of the per-frame data, further lens profiles)
are skipped and never kept.

## API

```rust
let meta = filmcraft_osmo360::parse_camera_meta(&first_sample)?;
if let Some([front, rear]) = meta.and_then(|m| m.lenses) {
    println!("{} {}", front.fx, rear.fx);
}
```

`filmcraft-codecs` finds the sample in the file, scales the calibration to the decoded
circles and stitches them to equirectangular (`osv`).

## Tests

`cargo test -p filmcraft-osmo360`: hand-built metadata for the field paths, missing and
damaged lenses, plus every single-byte mutation and every truncation of a good sample under
`catch_unwind` (no panics).
