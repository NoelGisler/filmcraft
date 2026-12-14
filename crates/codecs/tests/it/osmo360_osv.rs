//! DJI Osmo 360 OSV and LRF on real camera footage, when a file is on this machine.
//!
//! Never downloads. Point `FILMCRAFT_OSV` at an `.OSV` and, optionally, `FILMCRAFT_LRF` at
//! the `.LRF` beside it; without them the test prints SKIPPED. The checks are what the
//! format guarantees: the camera's calibration is found (the clip stitches to a 2:1
//! equirectangular picture and names the model), and the equator is covered end to end.

use std::path::PathBuf;

use filmcraft_media::{FrameRequest, SharedSource};

fn file(var: &str) -> Option<PathBuf> {
    let p = std::env::var_os(var).map(PathBuf::from)?;
    p.is_file().then_some(p)
}

fn open(path: &std::path::Path) -> SharedSource {
    let r = filmcraft_media::reader::FileReader::open(path).expect("reader");
    filmcraft_media::reader::open_reader(
        &path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        std::sync::Arc::new(r),
        &filmcraft_codecs::reader_openers(),
        &filmcraft_codecs::openers(),
    )
    .expect("open")
}

/// The source stitches to 2:1 and its first frame's equator has no gap.
fn check_stitched(src: &SharedSource, kind: &str) {
    let info = src.info();
    assert!(info.container.starts_with(&format!("DJI {kind} (")), "container names the camera: {}", info.container);
    let v = info.video.clone().expect("video");
    assert_eq!(v.width, v.height * 2, "equirectangular is 2:1: {}x{}", v.width, v.height);
    let f = src.video_frame(FrameRequest::full(Default::default())).expect("frame 0");
    assert_eq!((f.width, f.height), (v.width, v.height));
    let (w, h, l) = (v.width as usize, v.height as usize, f.luma8());
    let row = &l[h / 2 * w..h / 2 * w + w];
    let mut longest = 0;
    let mut run = 0;
    for &y in row.iter().chain(row.iter()) {
        run = if y < 3 { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    assert!(longest < w / 100, "the equator has a {longest}-pixel gap");
}

#[test]
fn real_osv_and_lrf_stitch_to_equirect() {
    let Some(osv) = file("FILMCRAFT_OSV") else {
        eprintln!("SKIPPED: set FILMCRAFT_OSV to an .OSV file (and FILMCRAFT_LRF to its .LRF)");
        return;
    };
    let main = open(&osv);
    check_stitched(&main, "OSV");
    // a monitor's half-resolution request stitches at a smaller size that still covers it
    let v = main.info().video.clone().expect("video");
    let half = main.video_frame(FrameRequest { time: Default::default(), scale: 0.5 }).expect("half frame");
    assert!(half.width < v.width && half.width * 2 >= v.width, "{} wide for half of {}", half.width, v.width);
    assert_eq!(half.width, half.height * 2, "still 2:1");
    assert!(main.info().has_audio());
    if let Some(lrf) = file("FILMCRAFT_LRF") {
        let proxy = open(&lrf);
        check_stitched(&proxy, "LRF");
        // the proxy stands in for the recording: the same length and rate
        let (a, b) = (main.info(), proxy.info());
        let fd = a.frame_rate().frame_duration();
        assert!((a.duration - b.duration).0.abs() <= fd.0, "durations differ: {:?} vs {:?}", a.duration, b.duration);
        assert!(proxy.info().video.as_ref().map(|v| v.width) < main.info().video.as_ref().map(|v| v.width), "the proxy is smaller");
    }
}
