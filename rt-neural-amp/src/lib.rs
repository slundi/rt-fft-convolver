//! `rt-neural-amp` — neural amp modelling plugin.
//!
//! # Layout
//!
//! Following the sibling `rt-ir-cab` convention, the DSP is
//! **framework-agnostic** and fully unit-testable; the `nice-plug` wrapper
//! is an optional thin layer:
//!
//! - [`params`] — the [`NeuralAmpParams`](params::NeuralAmpParams) model
//!   and its documented ranges.
//! - [`engine`] — [`NeuralAmpController`](engine::NeuralAmpController)
//!   (off-RT) + [`NeuralAmpProcessor`](engine::NeuralAmpProcessor) (audio
//!   thread), joined by the lock-free handoff from `rt-ir-plugin-core`.
//! - `plugin` — the actual `nice-plug` `Plugin` implementation, compiled
//!   only with the **`nih`** feature
//!   (`cargo build -p rt-neural-amp --features nih`).  Kept off the
//!   default build so `cargo test` / `clippy` stay fast and offline.
//!
//! # Model loading — not available yet
//!
//! **`rt-neural-amp` cannot load model files yet.**  The NAM / Proteus JSON
//! loader is a stub until Phase 1.5 (see [`rt_neural_core::loader`]), so
//! the plugin passes audio through dry.  Slots can only be populated
//! programmatically with a pre-built
//! [`PreparedModel`](rt_neural_core::PreparedModel), as the tests do.

pub mod block;
pub mod engine;
pub mod params;

pub use block::MonoBlockAdapter;
pub use engine::{NeuralAmpController, NeuralAmpProcessor, NeuralModelWrapper, PreparedNeuralAmp};
pub use params::{
    CROSSFADE_MS_RANGE, GAIN_DB_RANGE, MODEL_TRIM_DB_RANGE, NUM_SLOTS, NeuralAmpParams,
};

// Re-export the inference core so callers only depend on one crate.
pub use rt_neural_core::{
    DenormalGuard, LstmModel, ModelError, ModelSlotBank, PreparedModel, WaveNetModel,
};

// Re-export the shared plugin foundation for downstream convenience.
pub use rt_ir_plugin_core as core;

#[cfg(feature = "nih")]
mod plugin;
