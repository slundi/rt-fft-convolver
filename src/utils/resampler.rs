//! WAV file loading and sample-rate conversion for impulse responses.
//!
//! # Overview
//!
//! Impulse response (IR) files are typically recorded at a fixed sample rate
//! (44 100 Hz or 48 000 Hz) but must match the host's current session sample
//! rate before convolution.  This module provides:
//!
//! - [`load_ir`] — decode a WAV stream and, if necessary, resample it to the
//!   target rate in one call.
//! - [`resample`] — resample a raw `f32` slice between any two integer rates.
//! - [`IrData`] — the result type carrying deinterleaved per-channel samples.
//! - [`LoadError`] — unified error type covering I/O, WAV decoding, and
//!   resampling failures.
//!
//! The loader takes any [`Read`] source — never a path — so file I/O stays in
//! the caller (the plugin crate) and the decoder is testable from memory.
//!
//! # Untrusted input
//!
//! IR files are user-supplied (often downloaded) and restored automatically
//! from project state, so [`load_ir`] validates before anything reaches an
//! engine: non-finite float samples are rejected
//! ([`LoadError::NonFiniteSample`]), and so is any file longer than the
//! caller's `max_duration` ([`LoadError::TooLong`]) — checked from the WAV
//! header **before** decoding, so an oversized file costs neither the decode
//! time nor the memory.
//!
//! # Example
//!
//! ```rust,no_run
//! # use std::time::Duration;
//! # use rt_fft_convolver::{load_ir, LoadError};
//! let file = std::fs::File::open("cabinet.wav")?;
//! let ir = load_ir(file, 48_000, Duration::from_secs(10))?;
//! assert_eq!(ir.sample_rate, 48_000);
//! assert_eq!(ir.num_channels, 1); // mono IR
//! let samples: &[f32] = &ir.channels[0];
//! # Ok::<(), LoadError>(())
//! ```

use std::io::{BufReader, Read};
use std::time::Duration;

// rubato re-exports `audioadapter_buffers` so we can reach it through
// the rubato namespace without adding an extra Cargo dependency.
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler, WindowFunction};

use crate::LoadError;

// ─── Public types ─────────────────────────────────────────────────────────────

/// Deinterleaved impulse response data returned by [`load_ir`].
///
/// Each element of `channels` holds the `f32` samples for one audio channel:
/// - index 0 = left (or mono)
/// - index 1 = right
/// - indices 2 / 3 = extra channels for true-stereo IRs recorded as 4-ch WAV
#[derive(Debug, Clone)]
pub struct IrData {
    /// One `Vec<f32>` per channel, deinterleaved from the source file.
    pub channels: Vec<Vec<f32>>,
    /// Number of audio channels (1 = mono, 2 = stereo, 4 = true stereo, …).
    pub num_channels: u16,
    /// Sample rate of the stored samples — equals the `target_sample_rate`
    /// argument passed to [`load_ir`].
    pub sample_rate: u32,
}

// ─── Public functions ─────────────────────────────────────────────────────────

/// Decode a WAV stream and resample it to `target_sample_rate` if necessary.
///
/// `reader` is any byte source: a [`std::fs::File`], an in-memory `&[u8]`
/// (e.g. an IR embedded with `include_bytes!`), or a [`std::io::Cursor`].
/// It is wrapped in a [`BufReader`] internally, because `hound` pulls one
/// sample at a time and an unbuffered `File` would cost a syscall per sample.
///
/// All common WAV variants are supported:
/// - 16-bit integer PCM (most common for guitar cab IRs)
/// - 24-bit and 32-bit integer PCM
/// - 32-bit IEEE float PCM
///
/// The returned [`IrData`] contains one `Vec<f32>` per channel, deinterleaved
/// and normalised to the `[-1.0, 1.0]` range.
///
/// `max_duration` bounds the IR length (e.g. 10 s for a cab, 60 s for a
/// reverb).  It is checked against the WAV header before any sample is
/// decoded.
///
/// # Errors
///
/// Returns [`LoadError`] if the stream cannot be read, decoded, or resampled,
/// [`LoadError::TooLong`] if it exceeds `max_duration`, and
/// [`LoadError::NonFiniteSample`] if a float sample is `NaN` or infinite.
pub fn load_ir<R: Read>(
    reader: R,
    target_sample_rate: u32,
    max_duration: Duration,
) -> Result<IrData, LoadError> {
    let wav = hound::WavReader::new(BufReader::new(reader)).map_err(LoadError::Hound)?;
    load_ir_from_wav(wav, target_sample_rate, max_duration)
}

/// Resample `samples` from `from_rate` Hz to `to_rate` Hz.
///
/// Uses rubato's FFT-based resampler ([`rubato::Fft`] with fixed input chunks)
/// for high spectral quality.  Suitable for non-real-time use (IR
/// preparation); **not** intended for the audio render thread — allocates.
///
/// Returns the input unchanged (cloned) when `from_rate == to_rate` or when
/// the input is empty.
///
/// # Errors
///
/// Returns [`LoadError::Resample`] if rubato rejects the rate pair, or
/// [`LoadError::ResampleProcess`] on a buffer-size mismatch.
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>, LoadError> {
    if from_rate == to_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }

    let mut resampler = make_resampler(from_rate, to_rate)?;
    let mut out = Vec::new();
    resample_into(&mut resampler, samples, &mut out)?;
    Ok(out)
}

// ─── Crate-internal helpers ───────────────────────────────────────────────────

/// Construct a mono FFT resampler for the `from_rate → to_rate` pair.
///
/// The returned resampler is stateful but reusable: call
/// [`Resampler::reset`](rubato::Resampler::reset) between independent signals
/// (e.g. successive IR channels) to clear its internal delay line, avoiding the
/// cost of rebuilding the FFT plans and scratch buffers per channel.
fn make_resampler(from_rate: u32, to_rate: u32) -> Result<Fft<f32>, LoadError> {
    // 1 024-frame chunks: good balance between quality and per-call overhead.
    // sub_chunks = 2 widens the internal FFT window for better stopband attenuation.
    const CHUNK: usize = 1024;
    // rubato 4.0 dropped `sub_chunks` from `Fft::new`; use `new_custom` to keep
    // explicit control over the sub-chunk count and anti-aliasing window.
    Fft::<f32>::new_custom(
        from_rate as usize,
        to_rate as usize,
        CHUNK,
        2, // sub-chunks (higher → better stopband, more memory)
        1, // mono — callers deinterleave before calling us
        WindowFunction::BlackmanHarris2,
        FixedSync::Input,
    )
    .map_err(LoadError::Resample)
}

/// Resample `samples` through `resampler`, writing the result into `out`.
///
/// `out` is fully overwritten — any prior contents are discarded — but its
/// **existing allocation is reused**: `resize` only re-mallocs when the buffer
/// must grow past its current capacity.  Feeding the same `out` back on
/// successive calls therefore amortises the output allocation across channels
/// (`vec![0.0; …]` would malloc a fresh buffer every time).
///
/// The caller is responsible for [`Resampler::reset`](rubato::Resampler::reset)
/// between independent signals.
fn resample_into(
    resampler: &mut Fft<f32>,
    samples: &[f32],
    out: &mut Vec<f32>,
) -> Result<(), LoadError> {
    let n_frames = samples.len(); // mono: 1 sample = 1 frame

    // Size the output for `process_all_into_buffer`, which needs room for the
    // resampler's internal delay plus a chunk of headroom.  clear()+resize on a
    // reused buffer keeps the prior allocation whenever capacity already fits.
    let out_buf_len = resampler.process_all_needed_output_len(n_frames);
    out.clear();
    out.resize(out_buf_len, 0.0);

    // Wrap the raw slices in adapters that the rubato Resampler trait accepts.
    let input = InterleavedSlice::new(samples, 1, n_frames)
        .map_err(|e| LoadError::UnsupportedFormat(e.to_string()))?;
    let mut output = InterleavedSlice::new_mut(out.as_mut_slice(), 1, out_buf_len)
        .map_err(|e| LoadError::UnsupportedFormat(e.to_string()))?;

    // `process_all_into_buffer` handles chunking, partial last chunk,
    // and trimming the leading silence caused by the resampler delay.
    // It returns (input_frames_consumed, output_frames_written).
    let (_, out_frames) = resampler
        .process_all_into_buffer(&input, &mut output, n_frames, None)
        .map_err(LoadError::ResampleProcess)?;

    out.truncate(out_frames);
    Ok(())
}

/// Decode, deinterleave, and resample an already-opened WAV reader.
fn load_ir_from_wav<R: Read>(
    mut reader: hound::WavReader<R>,
    target_sample_rate: u32,
    max_duration: Duration,
) -> Result<IrData, LoadError> {
    let spec = reader.spec();
    let file_sample_rate = spec.sample_rate;
    // hound::WavSpec uses `channels` (not `num_channels`)
    let num_channels = spec.channels;
    let num_ch = num_channels as usize;

    // ── Length limit, from the header ─────────────────────────────────────────
    // hound's sample iterator yields exactly the frame count the data chunk
    // declares, so checking it here bounds both decode time and memory.
    let frames = u64::from(reader.duration());
    let max_frames = (max_duration.as_secs_f64() * f64::from(file_sample_rate)).ceil() as u64;
    if frames > max_frames {
        return Err(LoadError::TooLong {
            frames,
            sample_rate: file_sample_rate,
            max_duration,
        });
    }

    // ── Decode to interleaved f32 ─────────────────────────────────────────────
    let interleaved = decode_samples(&mut reader, &spec)?;

    // ── Deinterleave: [L0, R0, L1, R1, …] → [[L0, L1, …], [R0, R1, …]] ─────
    let mut channels: Vec<Vec<f32>> = (0..num_ch)
        .map(|ch| {
            interleaved
                .iter()
                .skip(ch)
                .step_by(num_ch)
                .copied()
                .collect()
        })
        .collect();

    // ── Resample each channel independently if the file rate differs ──────────
    if file_sample_rate != target_sample_rate {
        // Build the resampler once and reuse it for every channel (reset()
        // between channels clears its internal delay line).  This avoids
        // reconstructing the FFT plans and scratch buffers per channel — the
        // dominant allocation cost for multi-channel (true-stereo) IRs.
        let mut resampler = make_resampler(file_sample_rate, target_sample_rate)?;

        // `input_scratch` lets us resample each channel *back into its own Vec*
        // instead of allocating a fresh output buffer per channel: we swap the
        // channel's samples out into the scratch, then write the resampled
        // result into the channel's (reused) allocation.  The scratch buffer
        // itself is likewise reused across channels.
        let mut input_scratch: Vec<f32> = Vec::new();
        for ch in channels.iter_mut() {
            // ch ← empty (old scratch), input_scratch ← this channel's samples
            std::mem::swap(ch, &mut input_scratch);
            resampler.reset(); // clear state left by the previous channel
            resample_into(&mut resampler, &input_scratch, ch)?;
        }
    }

    Ok(IrData {
        channels,
        num_channels,
        sample_rate: target_sample_rate,
    })
}

/// Decode all samples from an open WAV reader into an interleaved `f32` vec.
///
/// Supported formats:
/// | WAV format       | hound type | normalisation          |
/// |------------------|------------|------------------------|
/// | 16-bit int PCM   | `i32`      | ÷ 2^15                 |
/// | 24-bit int PCM   | `i32`      | ÷ 2^23                 |
/// | 32-bit int PCM   | `i32`      | ÷ 2^31                 |
/// | 32-bit float PCM | `f32`      | as-is, must be finite  |
///
/// Every integer depth divides by `2^(bits−1)`, the magnitude of its most
/// negative code, so all depths share one scale: the minimum is exactly
/// `-1.0` and full-scale positive is one LSB below `1.0` (for 32-bit,
/// `2^31 − 1` rounds to `2^31` in `f32`, so it reads as exactly `1.0`).
/// Dividing by the positive maximum instead — `i16::MAX` — gave `-1.00003`
/// for the 16-bit minimum and a scale that differed between depths.
///
/// Integer formats are finite by construction; float samples are checked and
/// the first `NaN` / `±Inf` aborts the load.
fn decode_samples<R: Read>(
    reader: &mut hound::WavReader<R>,
    spec: &hound::WavSpec,
) -> Result<Vec<f32>, LoadError> {
    use hound::SampleFormat;

    let num_ch = usize::from(spec.channels.max(1));
    match (spec.sample_format, spec.bits_per_sample) {
        // ── 32-bit float: no conversion needed, but must be finite ───────────
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .enumerate()
            .map(|(index, sample)| {
                let value = sample.map_err(LoadError::Hound)?;
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(LoadError::NonFiniteSample {
                        frame: index / num_ch,
                        channel: index % num_ch,
                    })
                }
            })
            .collect(),

        // ── 16-, 24- and 32-bit int: hound reads all of them as i32 ──────────
        // 2^(bits-1) is the magnitude of the most negative code, so every
        // depth lands on [-1.0, 1.0) with the same scale.  It is a power of
        // two, so the multiply is exact for 16 and 24 bits.
        (SampleFormat::Int, bits @ (16 | 24 | 32)) => {
            let scale = 1.0 / (1_u64 << (bits - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|x| x as f32 * scale).map_err(LoadError::Hound))
                .collect()
        }

        (fmt, bits) => Err(LoadError::UnsupportedFormat(format!("{fmt:?} {bits}-bit"))),
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    /// Generous length limit for tests that are not about the limit.
    const TEST_MAX_DURATION: Duration = Duration::from_secs(10);

    // ── Helpers ───────────────────────────────────────────────────────────────

    /// Build a mono 16-bit WAV in memory containing `samples`.
    fn make_wav_mono_i16(sample_rate: u32, samples: &[f32]) -> Cursor<Vec<u8>> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for &s in samples {
            w.write_sample((s * i16::MAX as f32) as i16).unwrap();
        }
        w.finalize().unwrap();
        buf.set_position(0);
        buf
    }

    /// Build a stereo 16-bit WAV in memory; `l` and `r` must have equal length.
    fn make_wav_stereo_i16(sample_rate: u32, l: &[f32], r: &[f32]) -> Cursor<Vec<u8>> {
        assert_eq!(l.len(), r.len());
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for (&ls, &rs) in l.iter().zip(r.iter()) {
            w.write_sample((ls * i16::MAX as f32) as i16).unwrap();
            w.write_sample((rs * i16::MAX as f32) as i16).unwrap();
        }
        w.finalize().unwrap();
        buf.set_position(0);
        buf
    }

    /// Build an N-channel 16-bit WAV in memory from per-channel sample slices
    /// (all channels must share the same length).
    fn make_wav_multi_i16(sample_rate: u32, channels: &[&[f32]]) -> Cursor<Vec<u8>> {
        let num_ch = channels.len();
        assert!(num_ch > 0);
        let n = channels[0].len();
        assert!(
            channels.iter().all(|c| c.len() == n),
            "channels differ in length"
        );

        let spec = hound::WavSpec {
            channels: num_ch as u16,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for i in 0..n {
            for ch in channels {
                w.write_sample((ch[i] * i16::MAX as f32) as i16).unwrap();
            }
        }
        w.finalize().unwrap();
        buf.set_position(0);
        buf
    }

    /// Build a mono integer WAV of `bits` depth from raw sample codes.
    fn make_wav_mono_int(bits: u16, codes: &[i32]) -> Cursor<Vec<u8>> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: bits,
            sample_format: hound::SampleFormat::Int,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for &code in codes {
            w.write_sample(code).unwrap();
        }
        w.finalize().unwrap();
        buf.set_position(0);
        buf
    }

    /// Build a mono 32-bit float WAV in memory.
    fn make_wav_mono_f32(sample_rate: u32, samples: &[f32]) -> Cursor<Vec<u8>> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
        for &s in samples {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
        buf.set_position(0);
        buf
    }

    // ── resample ──────────────────────────────────────────────────────────────

    /// Same rate → clone of input, no resampler constructed.
    #[test]
    fn resample_same_rate_is_identity() {
        let input: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();
        let output = resample(&input, 44_100, 44_100).unwrap();
        assert_eq!(output, input);
    }

    /// Empty input → empty output regardless of rates.
    #[test]
    fn resample_empty_returns_empty() {
        let out = resample(&[], 44_100, 48_000).unwrap();
        assert!(out.is_empty());
    }

    /// Upsampling 44 100 → 48 000: output length must match the ratio.
    #[test]
    fn resample_upsample_length() {
        let n = 4410_usize; // 100 ms at 44 100 Hz
        let input = vec![0.5_f32; n];
        let output = resample(&input, 44_100, 48_000).unwrap();
        let expected = (n as f64 * 48_000.0 / 44_100.0).round() as usize;
        assert_eq!(
            output.len(),
            expected,
            "upsample length mismatch: got {} expected {}",
            output.len(),
            expected
        );
    }

    /// Downsampling 48 000 → 44 100: output length must match the ratio.
    #[test]
    fn resample_downsample_length() {
        let n = 4800_usize; // 100 ms at 48 000 Hz
        let input = vec![0.5_f32; n];
        let output = resample(&input, 48_000, 44_100).unwrap();
        let expected = (n as f64 * 44_100.0 / 48_000.0).round() as usize;
        assert_eq!(
            output.len(),
            expected,
            "downsample length mismatch: got {} expected {}",
            output.len(),
            expected
        );
    }

    /// A DC signal (all 1.0) should remain approximately 1.0 after resampling.
    #[test]
    fn resample_dc_signal_preserved() {
        let input = vec![1.0_f32; 4096];
        let output = resample(&input, 44_100, 48_000).unwrap();
        // Skip the first and last portions (FIR filter transient / tail).
        let mid = &output[64..output.len().saturating_sub(64)];
        assert!(!mid.is_empty());
        for &s in mid {
            assert!(
                (s - 1.0).abs() < 0.01,
                "DC deviation too large: {s} (expected ≈ 1.0)"
            );
        }
    }

    // ── load_ir — format decoding ─────────────────────────────────────────────

    /// Mono 16-bit WAV loaded at the same sample rate: values round-trip.
    #[test]
    fn load_ir_mono_i16_same_rate() {
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0, -1.0];
        let wav = make_wav_mono_i16(48_000, &samples);
        let ir = load_ir(wav, 48_000, TEST_MAX_DURATION).unwrap();

        assert_eq!(ir.sample_rate, 48_000);
        assert_eq!(ir.num_channels, 1);
        assert_eq!(ir.channels.len(), 1);
        assert_eq!(ir.channels[0].len(), samples.len());

        // 16-bit round-trip error is at most 1 LSB ≈ 3.1e-5
        for (&got, &expected) in ir.channels[0].iter().zip(samples.iter()) {
            assert!(
                (got - expected).abs() < 1.0 / i16::MAX as f32 + 1e-6,
                "16-bit round-trip: got {got}, expected {expected}"
            );
        }
    }

    /// Decode raw integer codes at the file's own rate (no resampling).
    fn decode_codes(bits: u16, codes: &[i32]) -> Vec<f32> {
        let ir = load_ir(make_wav_mono_int(bits, codes), 48_000, TEST_MAX_DURATION).unwrap();
        ir.channels.into_iter().next().unwrap()
    }

    /// The most negative code of every integer depth reads as exactly
    /// `-1.0`.  The 16-bit path used to divide by `i16::MAX`, giving
    /// `-1.00003`.
    #[test]
    fn int_minimum_decodes_to_exactly_minus_one() {
        for bits in [16u16, 24, 32] {
            let minimum = -(1i64 << (bits - 1)) as i32;
            assert_eq!(decode_codes(bits, &[minimum])[0], -1.0, "{bits}-bit");
        }
    }

    /// Full-scale positive is one LSB below `1.0` (exact in `f32` for 16 and
    /// 24 bits; 32-bit rounds to `1.0`) — never above it.
    #[test]
    fn int_maximum_decodes_one_lsb_below_one() {
        for bits in [16u16, 24] {
            let maximum = ((1i64 << (bits - 1)) - 1) as i32;
            let lsb = 1.0 / (1u64 << (bits - 1)) as f32;
            assert_eq!(decode_codes(bits, &[maximum])[0], 1.0 - lsb, "{bits}-bit");
        }
        let decoded = decode_codes(32, &[i32::MAX])[0];
        assert!(decoded <= 1.0, "32-bit maximum decoded to {decoded}");
    }

    /// All depths share one scale: the same fraction of full scale decodes to
    /// the same value, exactly.
    #[test]
    fn int_depths_share_one_scale() {
        for bits in [16u16, 24, 32] {
            let half = 1i32 << (bits - 2);
            let quarter_negative = -(1i32 << (bits - 3));
            let decoded = decode_codes(bits, &[half, quarter_negative, 0]);
            assert_eq!(decoded, vec![0.5, -0.25, 0.0], "{bits}-bit");
        }
    }

    /// Stereo 16-bit WAV: channels are correctly deinterleaved.
    #[test]
    fn load_ir_stereo_i16_deinterleaved() {
        let left = vec![1.0_f32, 0.5, 0.0];
        let right = vec![0.0_f32, -0.5, -1.0];
        let wav = make_wav_stereo_i16(44_100, &left, &right);
        let ir = load_ir(wav, 44_100, TEST_MAX_DURATION).unwrap();

        assert_eq!(ir.num_channels, 2);
        assert_eq!(ir.channels.len(), 2);
        assert_eq!(ir.channels[0].len(), left.len());
        assert_eq!(ir.channels[1].len(), right.len());

        let tol = 1.0 / i16::MAX as f32 + 1e-6;
        for i in 0..left.len() {
            assert!(
                (ir.channels[0][i] - left[i]).abs() < tol,
                "L[{i}]: got {}, expected {}",
                ir.channels[0][i],
                left[i]
            );
            assert!(
                (ir.channels[1][i] - right[i]).abs() < tol,
                "R[{i}]: got {}, expected {}",
                ir.channels[1][i],
                right[i]
            );
        }
    }

    /// 32-bit float WAV: values pass through without quantisation error.
    #[test]
    fn load_ir_float32_exact() {
        let samples = vec![0.123_456_78_f32, -0.987_654_3, 0.5];
        let wav = make_wav_mono_f32(48_000, &samples);
        let ir = load_ir(wav, 48_000, TEST_MAX_DURATION).unwrap();

        assert_eq!(ir.channels[0], samples, "float32 round-trip must be exact");
    }

    /// A plain `&[u8]` (e.g. from `include_bytes!`) is a valid source — no
    /// file system or `Cursor` needed.
    #[test]
    fn load_ir_from_byte_slice() {
        let samples = vec![1.0_f32, 0.0, -0.25];
        let bytes = make_wav_mono_f32(48_000, &samples).into_inner();
        let ir = load_ir(bytes.as_slice(), 48_000, TEST_MAX_DURATION).unwrap();
        assert_eq!(ir.channels[0], samples);
    }

    /// Bytes that are not a WAV stream surface as a `Hound` decode error.
    #[test]
    fn load_ir_rejects_non_wav_bytes() {
        let err = load_ir(
            &b"definitely not a RIFF header"[..],
            48_000,
            TEST_MAX_DURATION,
        )
        .unwrap_err();
        assert!(matches!(err, LoadError::Hound(_)), "got {err:?}");
    }

    // ── load_ir — validation of untrusted files ───────────────────────────────

    /// A NaN in a float WAV is rejected, reporting where it was found.
    #[test]
    fn load_ir_rejects_nan_sample() {
        let wav = make_wav_mono_f32(48_000, &[0.5, f32::NAN, 0.1]);
        let err = load_ir(wav, 48_000, TEST_MAX_DURATION).unwrap_err();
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

    /// An infinity on the second channel is located by frame and channel.
    #[test]
    fn load_ir_rejects_infinite_sample_with_position() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut buf = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut buf, spec).unwrap();
        for value in [0.1f32, 0.2, 0.3, 0.4, 0.5, f32::NEG_INFINITY] {
            writer.write_sample(value).unwrap();
        }
        writer.finalize().unwrap();
        buf.set_position(0);

        let err = load_ir(buf, 48_000, TEST_MAX_DURATION).unwrap_err();
        assert!(
            matches!(
                err,
                LoadError::NonFiniteSample {
                    frame: 2,
                    channel: 1
                }
            ),
            "got {err:?}"
        );
        assert_eq!(err.to_string(), "non-finite sample at frame 2, channel 1");
    }

    /// One second of audio against a 500 ms limit is refused.
    #[test]
    fn load_ir_rejects_ir_longer_than_limit() {
        let wav = make_wav_mono_i16(48_000, &vec![0.1; 48_000]);
        let limit = Duration::from_millis(500);
        let err = load_ir(wav, 48_000, limit).unwrap_err();
        assert!(
            matches!(
                err,
                LoadError::TooLong { frames: 48_000, sample_rate: 48_000, max_duration }
                    if max_duration == limit
            ),
            "got {err:?}"
        );
        assert_eq!(err.to_string(), "IR too long: 1.0 s (limit 0.5 s)");
    }

    /// The limit is inclusive and measured at the **file** rate: a 1 s file
    /// at 44.1 kHz passes a 1 s limit even though it resamples to more frames.
    #[test]
    fn load_ir_accepts_ir_exactly_at_limit() {
        let limit = Duration::from_secs(1);
        let at_48k = make_wav_mono_i16(48_000, &vec![0.1; 48_000]);
        assert!(load_ir(at_48k, 48_000, limit).is_ok());
        let at_44k = make_wav_mono_i16(44_100, &vec![0.1; 44_100]);
        let ir = load_ir(at_44k, 48_000, limit).unwrap();
        assert!(ir.channels[0].len() > 44_100);
    }

    /// A header declaring 10 minutes is refused from the header alone — the
    /// file holds no sample data at all, so nothing was decoded.
    #[test]
    fn load_ir_rejects_oversized_header_before_decoding() {
        let frames = 10 * 60 * 48_000;
        let header = header_only_wav(48_000, frames);
        assert_eq!(header.len(), 44, "no sample data in the stream");
        let err = load_ir(header.as_slice(), 48_000, TEST_MAX_DURATION).unwrap_err();
        assert!(
            matches!(
                err,
                LoadError::TooLong {
                    frames: 28_800_000,
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    /// A 44-byte mono 16-bit PCM WAV header declaring `frames` frames of data
    /// that is not actually present.
    fn header_only_wav(sample_rate: u32, frames: u32) -> Vec<u8> {
        let data_len = frames * 2;
        let mut bytes = Vec::with_capacity(44);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        bytes
    }

    // ── load_ir — resampling ──────────────────────────────────────────────────

    /// WAV recorded at 44 100 Hz loaded at 48 000 Hz: output length matches ratio.
    #[test]
    fn load_ir_resamples_mono() {
        let wav_sr = 44_100_u32;
        let target_sr = 48_000_u32;
        let n = 4410_usize; // 100 ms

        let input: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
        let wav = make_wav_mono_i16(wav_sr, &input);
        let ir = load_ir(wav, target_sr, TEST_MAX_DURATION).unwrap();

        let expected_len = (n as f64 * target_sr as f64 / wav_sr as f64).round() as usize;
        assert_eq!(ir.sample_rate, target_sr);
        assert_eq!(ir.num_channels, 1);
        assert_eq!(
            ir.channels[0].len(),
            expected_len,
            "resampled length mismatch"
        );
    }

    /// Stereo WAV at 44 100 Hz → 48 000 Hz: both channels resampled independently.
    #[test]
    fn load_ir_resamples_stereo_both_channels() {
        let wav_sr = 44_100_u32;
        let target_sr = 48_000_u32;
        let n = 2048_usize;

        let left = vec![0.5_f32; n];
        let right = vec![-0.5_f32; n];
        let wav = make_wav_stereo_i16(wav_sr, &left, &right);
        let ir = load_ir(wav, target_sr, TEST_MAX_DURATION).unwrap();

        // rubato's process_all_into_buffer uses ceil() for the expected output length.
        let expected_len = (n as f64 * target_sr as f64 / wav_sr as f64).ceil() as usize;
        assert_eq!(ir.num_channels, 2);
        assert_eq!(ir.channels[0].len(), expected_len, "L channel length");
        assert_eq!(ir.channels[1].len(), expected_len, "R channel length");
    }

    /// When file rate equals target rate no resampler is invoked.
    #[test]
    fn load_ir_no_resample_when_rates_match() {
        let samples = vec![1.0_f32, -1.0, 0.5, -0.5];
        let wav = make_wav_mono_f32(48_000, &samples);
        let ir = load_ir(wav, 48_000, TEST_MAX_DURATION).unwrap();
        assert_eq!(ir.channels[0], samples);
    }

    // ── output-buffer / resampler reuse ────────────────────────────────────────

    /// Reusing an `out` buffer must (a) produce exactly the one-shot result and
    /// (b) not reallocate on the second, same-sized call — the amortisation the
    /// per-channel loop relies on.
    #[test]
    fn resample_into_reuses_dirty_buffer() {
        let input: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
        let expected = resample(&input, 44_100, 48_000).unwrap();

        let mut resampler = make_resampler(44_100, 48_000).unwrap();
        let mut out = Vec::new();

        // First call establishes the allocation (grown to the internal
        // delay+headroom size, then truncated to the valid frame count).
        resample_into(&mut resampler, &input, &mut out).unwrap();
        assert_eq!(out, expected, "first call must match one-shot output");
        let cap_after_first = out.capacity();

        // Dirty the surviving samples, then re-run the identical input: the
        // clear()+resize()+truncate() path must overwrite the junk, and the
        // existing capacity is enough so no reallocation occurs.
        out.iter_mut().for_each(|s| *s = 9.99);
        resampler.reset();
        resample_into(&mut resampler, &input, &mut out).unwrap();

        assert_eq!(out, expected, "reused buffer must match one-shot output");
        assert_eq!(
            out.capacity(),
            cap_after_first,
            "second same-sized call must reuse the allocation"
        );
    }

    /// A single resampler reset between signals must yield the same output as a
    /// fresh resampler per signal — the invariant `load_ir_from_wav` relies
    /// on when reusing one resampler across channels.
    #[test]
    fn reused_resampler_matches_fresh_per_signal() {
        let sig_a: Vec<f32> = (0..1500).map(|i| (i as f32 * 0.02).sin()).collect();
        let sig_b: Vec<f32> = (0..1500).map(|i| (i as f32 * 0.05).cos()).collect();

        let fresh_a = resample(&sig_a, 48_000, 44_100).unwrap();
        let fresh_b = resample(&sig_b, 48_000, 44_100).unwrap();

        let mut resampler = make_resampler(48_000, 44_100).unwrap();
        let mut out = Vec::new();

        resampler.reset();
        resample_into(&mut resampler, &sig_a, &mut out).unwrap();
        assert_eq!(out, fresh_a, "signal A after reuse must match fresh");
        let reused_a = out.clone();

        resampler.reset();
        resample_into(&mut resampler, &sig_b, &mut out).unwrap();
        assert_eq!(out, fresh_b, "signal B after reuse must match fresh");

        // Sanity: distinct inputs give distinct outputs (no stale carry-over).
        assert_ne!(reused_a, out);
    }

    /// True-stereo 4-channel IR: every channel is resampled correctly through
    /// the reused resampler (exercises `reset()` across more than two channels).
    #[test]
    fn load_ir_resamples_four_channels() {
        let wav_sr = 44_100_u32;
        let target_sr = 48_000_u32;
        // Long enough for the FFT resampler to reach steady state (matches the
        // proven `resample_dc_signal_preserved` test scale).
        let n = 4096_usize;

        let ch0: Vec<f32> = vec![0.25_f32; n];
        let ch1: Vec<f32> = vec![-0.25_f32; n];
        let ch2: Vec<f32> = vec![0.75_f32; n];
        let ch3: Vec<f32> = vec![-0.75_f32; n];
        let wav = make_wav_multi_i16(wav_sr, &[&ch0, &ch1, &ch2, &ch3]);
        let ir = load_ir(wav, target_sr, TEST_MAX_DURATION).unwrap();

        let expected_len = (n as f64 * target_sr as f64 / wav_sr as f64).ceil() as usize;
        assert_eq!(ir.num_channels, 4);
        assert_eq!(ir.channels.len(), 4);
        for (c, ch) in ir.channels.iter().enumerate() {
            assert_eq!(ch.len(), expected_len, "channel {c} length mismatch");
        }

        // Each DC channel should resample back to its constant level (skip the
        // FIR transient at head/tail).
        let levels = [0.25_f32, -0.25, 0.75, -0.75];
        let tol = 1.0 / i16::MAX as f32 + 0.02;
        for (ch, &level) in ir.channels.iter().zip(levels.iter()) {
            let mid = &ch[64..ch.len().saturating_sub(64)];
            assert!(!mid.is_empty());
            for &s in mid {
                assert!((s - level).abs() < tol, "expected ≈ {level}, got {s}");
            }
        }
    }
}
