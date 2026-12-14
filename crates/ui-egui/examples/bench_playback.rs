//! Headless playback benchmark; see `bench/playback.rs` (`cargo xtask bench-playback`).

#![allow(dead_code)]

#[path = "bench/fixtures.rs"]
mod fixtures;
#[path = "bench/playback.rs"]
mod playback;

fn main() {
    // as the desktop app: OS hardware decoders in front of ours (without this the bench timed
    // software decoding where the app decodes on the GPU)
    filmcraft_platform::register();
    playback::cli_main();
}
