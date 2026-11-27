//! [`PreparedIr`] — an impulse response resampled to the host rate and ready
//! to be handed to a convolution engine.
//!
//! # What "prepared" means
//!
//! The expensive, non-real-time step of getting an IR ready has two parts:
//!
//! 1. **Load + resample** — decode a WAV stream and convert it to the host's
//!    session sample rate.  This is what `PreparedIr` captures.  The source
//!    is any [`Read`] — opening the file is the plugin crate's job, so this
//!    crate never touches the file system.
//! 2. **Partition** — split the resampled samples into FFT blocks inside a
//!    convolution engine (`UniformPartitionEngine`, `HybridConvolver`, …).
//!
//! Step 2 is *engine-specific* (a cab uses [`HybridConvolver`], a reverb uses
//! [`StereoConvolver`]/[`TrueStereoConvolver`]), so it is deliberately left to
//! the plugin: `PreparedIr` stops at the deinterleaved, resampled samples that
//! every engine needs as input.  Both steps run off the audio thread.
//!
//! [`HybridConvolver`]: rt_fft_convolver::HybridConvolver
//! [`StereoConvolver`]: rt_fft_convolver::StereoConvolver
//! [`TrueStereoConvolver`]: rt_fft_convolver::TrueStereoConvolver

use std::io::Read;
use std::time::Duration;

use rt_fft_convolver::{LoadError, load_ir};

/// An impulse response that has been loaded and resampled to a target rate.
///
/// Channels are deinterleaved: `channels[0]` is left/mono, `channels[1]` is
/// right, and `channels[2..4]` carry the extra channels of a 4-channel
/// true-stereo IR.  All channels share the same length and `sample_rate`.
#[derive(Debug, Clone)]
pub struct PreparedIr {
    /// One `Vec<f32>` per channel, deinterleaved and resampled.
    channels: Vec<Vec<f32>>,
    /// Sample rate of the stored samples (equals the requested host rate).
    sample_rate: u32,
}

impl PreparedIr {
    /// Decode a WAV stream (a `File`, `&[u8]`, …) and resample it to
    /// `target_sample_rate`, refusing IRs longer than `max_duration` and
    /// any non-finite sample (the file is untrusted user input).
    ///
    /// **Allocates and blocks on `reader`** — call from the control / worker
    /// thread, never from `process()`.
    ///
    /// # Errors
    ///
    /// Returns [`LoadError`] if the stream cannot be read, decoded, or
    /// resampled, is longer than `max_duration`
    /// ([`LoadError::TooLong`]), or holds a `NaN` / infinite sample
    /// ([`LoadError::NonFiniteSample`]).
    pub fn load<R: Read>(
        reader: R,
        target_sample_rate: u32,
        max_duration: Duration,
    ) -> Result<Self, LoadError> {
        let ir = load_ir(reader, target_sample_rate, max_duration)?;
        Ok(Self {
            channels: ir.channels,
            sample_rate: ir.sample_rate,
        })
    }

    /// Build a `PreparedIr` directly from already-deinterleaved channel data.
    ///
    /// Useful for tests and for callers that resample themselves.  Channels
    /// shorter than the longest are left as-is (the engine zero-pads).
    ///
    /// # Panics
    ///
    /// Panics if `channels` is empty (an IR must have at least one channel).
    pub fn from_channels(channels: Vec<Vec<f32>>, sample_rate: u32) -> Self {
        assert!(
            !channels.is_empty(),
            "PreparedIr needs at least one channel"
        );
        Self {
            channels,
            sample_rate,
        }
    }

    /// Sample rate of the stored samples.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of audio channels (1 = mono, 2 = stereo, 4 = true stereo).
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Length of the IR in frames (samples per channel).
    #[inline]
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Whether the IR carries no samples.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow one channel's samples, or `None` if `index` is out of range.
    #[inline]
    pub fn channel(&self, index: usize) -> Option<&[f32]> {
        self.channels.get(index).map(Vec::as_slice)
    }

    /// Borrow all channels at once.
    #[inline]
    pub fn channels(&self) -> &[Vec<f32>] {
        &self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generous length limit for tests that are not about the limit.
    const TEST_MAX_DURATION: Duration = Duration::from_secs(10);

    #[test]
    fn from_channels_reports_shape() {
        let ir = PreparedIr::from_channels(vec![vec![1.0, 0.0, 0.0], vec![0.5, 0.0, 0.0]], 48_000);
        assert_eq!(ir.num_channels(), 2);
        assert_eq!(ir.len(), 3);
        assert_eq!(ir.sample_rate(), 48_000);
        assert!(!ir.is_empty());
        assert_eq!(ir.channel(0), Some(&[1.0, 0.0, 0.0][..]));
        assert_eq!(ir.channel(1), Some(&[0.5, 0.0, 0.0][..]));
        assert_eq!(ir.channel(2), None);
    }

    #[test]
    fn empty_channel_reports_zero_length() {
        let ir = PreparedIr::from_channels(vec![Vec::new()], 44_100);
        assert!(ir.is_empty());
        assert_eq!(ir.len(), 0);
        assert_eq!(ir.num_channels(), 1);
    }

    #[test]
    #[should_panic(expected = "at least one channel")]
    fn no_channels_panics() {
        let _ = PreparedIr::from_channels(Vec::new(), 48_000);
    }

    /// Encode a mono 32-bit float WAV into memory.
    fn wav_bytes(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut cursor, spec).expect("create wav");
        for &sample in samples {
            writer.write_sample(sample).expect("write sample");
        }
        writer.finalize().expect("finalize wav");
        cursor.into_inner()
    }

    /// Round-trip through in-memory WAV bytes: encode a known mono impulse,
    /// load it back at the same rate, and confirm the samples survive intact.
    #[test]
    fn load_reads_and_matches_wav() {
        let samples = [1.0f32, -0.5, 0.25, 0.0];
        let bytes = wav_bytes(48_000, &samples);

        let ir = PreparedIr::load(bytes.as_slice(), 48_000, TEST_MAX_DURATION).expect("load wav");
        assert_eq!(ir.num_channels(), 1);
        assert_eq!(ir.sample_rate(), 48_000);
        assert_eq!(ir.len(), samples.len());
        let loaded = ir.channel(0).expect("channel 0");
        for (i, (&got, &want)) in loaded.iter().zip(samples.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "sample {i}: got {got}, want {want}"
            );
        }
    }

    /// Loading at a different rate resamples: a 44.1 kHz IR comes back at
    /// 48 kHz with the length scaled by the rate ratio.
    #[test]
    fn load_resamples_to_target_rate() {
        let frames = 4410; // 100 ms at 44.1 kHz
        let bytes = wav_bytes(44_100, &vec![0.5f32; frames]);

        let ir = PreparedIr::load(bytes.as_slice(), 48_000, TEST_MAX_DURATION).expect("load wav");
        assert_eq!(ir.sample_rate(), 48_000);
        let expected = (frames as f64 * 48_000.0 / 44_100.0).round() as usize;
        assert_eq!(ir.len(), expected);
    }

    /// The loader's validation reaches plugin callers: a too-long IR and a
    /// non-finite sample are both refused with their specific error.
    #[test]
    fn load_propagates_validation_errors() {
        let one_second = wav_bytes(48_000, &vec![0.1f32; 48_000]);
        let err = PreparedIr::load(one_second.as_slice(), 48_000, Duration::from_millis(100))
            .unwrap_err();
        assert!(matches!(err, LoadError::TooLong { .. }), "got {err:?}");

        let poisoned = wav_bytes(48_000, &[0.2, f32::INFINITY]);
        let err = PreparedIr::load(poisoned.as_slice(), 48_000, TEST_MAX_DURATION).unwrap_err();
        assert!(
            matches!(
                err,
                LoadError::NonFiniteSample {
                    frame: 1,
                    channel: 0
                }
            ),
            "got {err:?}"
        );
    }

    /// A corrupt stream is reported as an error, never a panic.
    #[test]
    fn load_rejects_garbage() {
        assert!(PreparedIr::load(&b"not a wav"[..], 48_000, TEST_MAX_DURATION).is_err());
    }
}
