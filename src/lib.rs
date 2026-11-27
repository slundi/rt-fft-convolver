mod dsp;
mod engine;
mod error;
mod utils;

// ─── Public API ───────────────────────────────────────────────────────────────
//
// Internal modules are kept private; only the types and functions that form the
// crate's stable interface are re-exported here.

pub use dsp::direct::DirectConvolver;

/// Partitioned-convolution engines.
pub use engine::fdl::{FreqDomainDelayLine, SplitSpectrum};
pub use engine::mixer::{MAX_IR_GAIN_DB, Mixer, normalization_gain};
pub use engine::nonuniform::{LEVEL_RATIO, NonUniformPartitionEngine};
pub use engine::partition::UniformPartitionEngine;
pub use engine::stereo::{StereoConvolver, TrueStereoConvolver};

/// Offline high-fidelity (non-partitioned, `f64`) convolver for studio use.
pub use engine::offline::OfflineConvolver;

/// Click-free IR switching via equal-power cross-fading between two engines.
pub use engine::crossfade::CrossfadingConvolver;

/// Zero-latency hybrid convolver: direct head + delayed partitioned tail.
pub use engine::hybrid::HybridConvolver;

pub use error::LoadError;

/// IR loading and sample-rate conversion utilities.
pub use utils::resampler::{IrData, load_ir, resample};

/// Anti-denormal protection helpers for the audio render thread.
pub use utils::denormals::{DenormalGuard, flush_non_finite, flush_to_zero};

/// Decibel ↔ linear-amplitude gain conversions.
pub use utils::gain::{db_to_linear, linear_to_db};

/// Real-time-safe fixed-capacity FIFO ring buffer (delay lines, STFT framing).
pub use utils::ring::Ring;

/// `realfft`-backed real→complex FFT wrapper, reused by spectral effects
/// (e.g. the `rt-pitch` phase vocoder) as well as the convolution engines.
pub use dsp::fft_handler::FftHandler;
