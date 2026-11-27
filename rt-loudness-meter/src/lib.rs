//! `rt-loudness-meter` — real-time EBU R128 / ITU-R BS.1770-4 loudness meter.
//!
//! # Layout
//!
//! Following the sibling `rt-limiter` / `rt-adaptive` convention, the DSP is
//! **framework-agnostic** and fully unit-testable; the `nice-plug` wrapper is an
//! optional thin layer:
//!
//! - [`params`] — the [`LoudnessParams`](params::LoudnessParams) model with the
//!   Phase-2 control list ([`Target`](params::Target), the custom target,
//!   `Start/Stop`, `Reset`, `Log`, `Bypass`) plus documented ranges.  A
//!   [`Target`](params::Target) resolves to a (LUFS, dBTP) compliance pair —
//!   the Phase-0 "one engine, presets on top" decision.
//! - [`engine`] — [`MeterProcessor`](engine::MeterProcessor) (audio thread:
//!   feeds the [`LoudnessMeter`](rt_loudness_core::LoudnessMeter), gates
//!   integration on `Start/Stop`, edge-triggers `Reset`, publishes the
//!   lock-free broadcast) and [`MeterLogger`](engine::MeterLogger) (off-RT
//!   worker polling the broadcast into a CSV / JSON file).
//! - [`log_file`] — the plugin's log-file I/O: [`start_log`](log_file::start_log)
//!   creates a fresh file (never truncating an existing one, absolute
//!   `.csv` / `.json` / `.jsonl` paths only) and starts the logger;
//!   [`LogStatus`](log_file::LogStatus) feeds the editor's status line.
//! - [`ui`] — pure, `egui`-free editor logic (LUFS / dBTP formatting, the
//!   scrolling short-term [`LoudnessHistory`](ui::LoudnessHistory), the
//!   [`Compliance`](ui::Compliance) LED classifier, the display histogram, and
//!   the transport gate), unit-testable without the plugin framework.
//! - `plugin` — the actual `nice-plug` `Plugin` implementation, compiled only
//!   with the **`nih`** feature (`cargo build -p rt-loudness-meter --features
//!   nih`).  Analysis-only: audio passes through untouched.  The
//!   `nice-plug-egui` editor (Phase 3) is behind the **`gui`** feature.
//!
//! # Why no controller / handoff
//!
//! Unlike the plugins that rebuild a filter bank on a parameter change, nothing
//! here reallocates when a control moves: the meter is sized once for the
//! channel count / sample rate in `activate`, and every control (`Target`,
//! `Start/Stop`, `Reset`, `Log`) is applied in place per block.  So there is no
//! `*Controller` / `ir_handoff` — just a resident [`MeterProcessor`].

pub mod engine;
pub mod log_file;
pub mod params;
pub mod ui;

pub use engine::{LogFormat, MeterLogger, MeterProcessor};
pub use log_file::{LogStatus, start_log};
pub use params::{CUSTOM_DBTP_RANGE, CUSTOM_LUFS_RANGE, LoudnessParams, Target};
pub use ui::{Compliance, LoudnessHistory};

// Re-export the DSP core so downstream callers only depend on one crate.
pub use rt_loudness_core as loudness_core;

#[cfg(feature = "nih")]
mod plugin;
