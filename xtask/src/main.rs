//! `cargo xtask` entry point — delegates to nice-plug's bundler.
//!
//! Usage:
//!
//! ```text
//! cargo xtask bundle rt-ir-cab --release --features gui
//! cargo xtask bundle rt-ir-reverb --release --features gui
//! ```
//!
//! Bundles land in `target/bundled/` as `<name>.clap` and `<name>.vst3`.

fn main() -> nice_plug_xtask::Result<()> {
    nice_plug_xtask::main()
}
