//! Uniform partitioned convolution for the IR **tail**.
//!
//! # Why partition the IR?
//!
//! A direct time-domain convolution costs O(N·L) per block, where L is the IR
//! length.  For a 4-second guitar cabinet IR at 48 kHz (L ≈ 192 000 samples)
//! that is completely impractical in real time.  The FFT-based overlap-save
//! method reduces the per-block cost to O(N · log N · P) where P = ⌈L/N⌉ is
//! the number of partitions — a dramatic saving once N ≪ L.
//!
//! # Overlap-Save algorithm
//!
//! The IR tail (everything after the zero-latency head handled by
//! [`DirectConvolver`]) is split into equal **partitions** of `block_size`
//! samples.  Each partition is zero-padded to `2 × block_size` and
//! pre-transformed via a real-to-complex FFT, giving a frequency-domain
//! representation of `block_size + 1` unique complex bins stored in
//! [`ir_spectra`] (the remaining bins of a full 2N-point spectrum are
//! conjugate-symmetric and are omitted, halving spectrum memory).
//!
//! On every audio callback (one block of `block_size` samples):
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────┐
//! │ 1. Slide the 2N overlap-save window:                               │
//! │      input_buf = [prev_block | new_block]                          │
//! │                                                                     │
//! │ 2. FFT(input_buf) → current input spectrum X                       │
//! │                                                                     │
//! │ 3. Store X in the frequency-domain delay line (FDL) at fdl_pos    │
//! │                                                                     │
//! │ 4. acc = Σ_{k=0}^{P-1}  FDL[(pos−k) mod P]  ⊙  IR_spectra[k]   │
//! │    (complex multiply-accumulate over all partitions)                │
//! │                                                                     │
//! │ 5. IFFT(acc) → 2N time-domain samples                             │
//! │                                                                     │
//! │ 6. Discard first N samples (circular wrap-around artifact).        │
//! │    Add second N samples to output.                                  │
//! └─────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Latency
//!
//! This engine produces perfectly causal output: `output[t]` uses `input[t]`
//! through `input[t - L + 1]`, with zero algorithmic latency added beyond
//! what the IR itself dictates.  Pair it with a [`DirectConvolver`] for the
//! head partition (which has zero latency) to handle the full IR.
//!
//! [`DirectConvolver`]: crate::dsp::direct::DirectConvolver

use std::sync::Arc;

use rustfft::num_complex::Complex;

use crate::dsp::FftHandler;
use crate::engine::fdl::{FreqDomainDelayLine, SplitSpectrum};
use crate::utils::denormals::flush_non_finite;

/// Uniform partitioned convolution engine for the IR tail.
///
/// Split the IR tail into equal partitions of [`block_size`] samples, then
/// process each audio block using the overlap-save algorithm in the frequency
/// domain.
///
/// Construct once on a non-real-time thread, then call [`process`] from the
/// audio render thread for each block.
///
/// [`block_size`]: UniformPartitionEngine::block_size
/// [`process`]: UniformPartitionEngine::process
pub struct UniformPartitionEngine {
    /// Audio block size N (= partition size).
    block_size: usize,

    /// Pre-computed 2N-point real-input FFT of each IR tail partition,
    /// stored as its `N + 1` unique complex bins (the rest are
    /// conjugate-symmetric and omitted) in split re/im layout so the
    /// complex-MAC kernel loads plain contiguous vectors.  `ir_spectra[k]`
    /// is the spectrum of IR samples `k*N .. (k+1)*N` (zero-padded to 2N in
    /// the time domain before the transform), pre-scaled by `1/(2N)` — the
    /// inverse FFT's normalisation, folded in once.
    ///
    /// Immutable after construction, so engines running the same IR (e.g.
    /// both channels of a mono IR) share one copy — see [`Self::share_ir`].
    ir_spectra: Arc<[SplitSpectrum]>,

    /// Frequency-domain delay line: circular buffer of the P most recent
    /// input spectra.  Updated once per block via [`FreqDomainDelayLine::push`].
    fdl: FreqDomainDelayLine,

    /// Overlap-save buffer of length 2N (time-domain).
    /// `input_buf[0..N]`  = previous block (the "overlap").
    /// `input_buf[N..2N]` = current  block (the "new" data).
    input_buf: Vec<f32>,

    /// Interleaved `[Complex<f32>]` buffer (`N + 1` bins) bridging the FFT
    /// and the split-layout MAC: it receives the forward-FFT result (pushed
    /// into the FDL) and, after [`SplitSpectrum::write_interleaved`], feeds
    /// the inverse FFT.
    acc_buf: Vec<Complex<f32>>,

    /// Split re/im accumulator for the frequency-domain multiply-accumulate
    /// step.  Zeroed each block, then filled by [`FreqDomainDelayLine::accumulate`].
    acc_split: SplitSpectrum,

    /// Time-domain IFFT output buffer of length 2N.
    /// The valid output lives in `out_buf[N..2N]`.
    out_buf: Vec<f32>,

    /// Pre-planned real-to-complex / complex-to-real 2N-point transforms.
    fft: FftHandler,
}

impl UniformPartitionEngine {
    /// Create an engine loaded with the given IR **tail** coefficients.
    ///
    /// `ir_tail` is the portion of the IR that comes *after* the head handled
    /// by a [`DirectConvolver`] — i.e. `ir[head_len..]`.  Pass `&[]` to
    /// create a no-op (silence) engine.
    ///
    /// `block_size` must equal the number of samples per audio render callback
    /// and must be > 0.
    ///
    /// **Allocates** — call from a non-real-time thread.
    ///
    /// # Panics
    ///
    /// Panics if `block_size == 0`.
    ///
    /// [`DirectConvolver`]: crate::dsp::direct::DirectConvolver
    pub fn new(ir_tail: &[f32], block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be > 0");

        let fft_size = 2 * block_size;
        // Real-input FFT stores only the N + 1 unique bins.
        let spectrum_size = block_size + 1;

        let num_partitions = if ir_tail.is_empty() {
            0
        } else {
            ir_tail.len().div_ceil(block_size)
        };

        let mut fft = FftHandler::new(fft_size);

        // The inverse FFT is un-normalised: its output is `fft_size` times
        // too large.  Rather than rescaling 2N samples on every block, fold
        // the `1/fft_size` into the IR spectra once, here.  The convolution
        // is linear, so this scales the output identically — and for a
        // power-of-two block size the factor is an exact power of two, so
        // the result is bit-identical to normalising afterwards.
        let ifft_norm = (fft_size as f32).recip();

        // ── Pre-transform each IR partition ───────────────────────────────
        // Each partition is zero-padded from block_size to fft_size before
        // the FFT so that the circular convolution matches linear convolution
        // in the valid (second-half) output region.
        let ir_spectra: Arc<[SplitSpectrum]> = (0..num_partitions)
            .map(|k| {
                let start = k * block_size;
                let end = (start + block_size).min(ir_tail.len());

                let mut padded = vec![0.0f32; fft_size];
                padded[..end - start].copy_from_slice(&ir_tail[start..end]);

                let mut spectrum = vec![Complex::default(); spectrum_size];
                fft.forward(&padded, &mut spectrum);
                for bin in &mut spectrum {
                    *bin *= ifft_norm;
                }
                // Store in split re/im layout for the complex-MAC kernel.
                SplitSpectrum::from_complex(&spectrum)
            })
            .collect();

        Self::with_spectra(ir_spectra, block_size, fft)
    }

    /// A new engine running the **same IR** as `self`, with fresh (zeroed)
    /// state of its own.
    ///
    /// The IR spectra — the bulk of the memory, and all of the construction
    /// cost — are shared, not recomputed: only the delay line and the
    /// working buffers are allocated.  Use it when several channels run one
    /// IR, e.g. a mono IR on a stereo output.
    ///
    /// **Allocates** (state only) — call from a non-real-time thread.
    pub fn share_ir(&self) -> Self {
        let fft = FftHandler::new(2 * self.block_size);
        Self::with_spectra(Arc::clone(&self.ir_spectra), self.block_size, fft)
    }

    /// Whether `self` and `other` run one shared copy of the IR spectra.
    #[inline]
    pub fn shares_ir_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ir_spectra, &other.ir_spectra)
    }

    /// Build the per-engine state around ready-made IR spectra.
    fn with_spectra(ir_spectra: Arc<[SplitSpectrum]>, block_size: usize, fft: FftHandler) -> Self {
        let fft_size = 2 * block_size;
        let spectrum_size = block_size + 1;
        // FDL needs at least one slot; it is never accessed when there are no
        // partitions because process() returns early in that case.
        let fdl = FreqDomainDelayLine::new(ir_spectra.len().max(1), spectrum_size);

        Self {
            block_size,
            ir_spectra,
            fdl,
            input_buf: vec![0.0f32; fft_size],
            acc_buf: vec![Complex::default(); spectrum_size],
            acc_split: SplitSpectrum::zeros(spectrum_size),
            out_buf: vec![0.0f32; fft_size],
            fft,
        }
    }

    /// Number of IR tail partitions.
    #[inline]
    pub fn num_partitions(&self) -> usize {
        self.ir_spectra.len()
    }

    /// Audio block size this engine was created with.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Clear all delay lines and input history **without reallocating**.
    ///
    /// Call between song sections or preset changes to prevent clicks from
    /// stale tail energy.
    ///
    /// **Real-time safe** — no allocation.
    pub fn reset(&mut self) {
        self.input_buf.fill(0.0);
        self.fdl.reset();
        self.acc_buf.fill(Complex::default());
        self.acc_split.fill_zero();
        self.out_buf.fill(0.0);
    }

    /// Replace the IR tail and reset all internal state.
    ///
    /// `block_size` is preserved from construction.
    ///
    /// **Allocates** — call from a non-real-time thread.
    pub fn load_ir(&mut self, ir_tail: &[f32]) {
        *self = Self::new(ir_tail, self.block_size);
    }

    /// Process one block of `block_size` input samples, **adding** the
    /// convolved tail into `output`.
    ///
    /// `output` is *accumulated into*, not overwritten.  The typical usage is:
    ///
    /// ```text
    /// output.fill(0.0);
    /// direct.process(input, output);          // zero-latency head
    /// tail_engine.process(input, output);     // add FFT tail
    /// ```
    ///
    /// Both slices must have length equal to [`Self::block_size()`].  A block
    /// of any other length is a caller bug: debug builds assert, release
    /// builds skip the block (output untouched, state not advanced) rather
    /// than panic in the overlap-save copy.
    ///
    /// If the IR tail is empty this is a no-op (output is not touched).
    ///
    /// **Real-time safe** — no allocation, no locking, no panics in release
    /// builds.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(
            input.len(),
            self.block_size,
            "process: input length must equal block_size"
        );
        debug_assert_eq!(
            output.len(),
            self.block_size,
            "process: output length must equal block_size"
        );

        // A partial block cannot be processed: overlap-save slides the window
        // by exactly `block_size`, so anything else would desynchronise every
        // later block.  Skipping is the only state-preserving option.
        if input.len() != self.block_size || output.len() != self.block_size {
            return;
        }
        if self.ir_spectra.is_empty() {
            return;
        }

        let n = self.block_size;

        // ── Step 1: slide the overlap-save window ─────────────────────────
        // First half ← old second half (previous block).
        // Second half ← new input block.
        self.input_buf.copy_within(n.., 0);
        self.input_buf[n..].copy_from_slice(input);

        // ── Step 2: FFT the 2N window into acc_buf ────────────────────────
        self.fft.forward(&self.input_buf, &mut self.acc_buf);

        // ── Step 3: push current spectrum into the FDL ────────────────────
        self.fdl.push(&self.acc_buf);

        // ── Step 4: frequency-domain multiply-accumulate ──────────────────
        // acc = Σ_{k=0}^{P-1}  FDL[k]  ⊙  IR[k]
        // (FDL slot 0 = most recently pushed; managed by FreqDomainDelayLine)
        // The MAC runs in split re/im layout, then we re-interleave once into
        // acc_buf for the complex-to-real inverse transform.
        self.acc_split.fill_zero();
        self.fdl.accumulate(&self.ir_spectra, &mut self.acc_split);
        self.acc_split.write_interleaved(&mut self.acc_buf);

        // ── Step 5: IFFT the accumulator ──────────────────────────────────
        // Un-normalised: the 1/(2N) already lives in `ir_spectra`.
        self.fft
            .inverse_unnormalized(&mut self.acc_buf, &mut self.out_buf);

        // ── Step 6: accumulate the valid second half into output ──────────
        // The first N samples are the circular wrap-around artifact; the
        // second N samples are the correct linear-convolution result.  Only
        // those are sanitised: an overflow to ±Inf in the MAC must not reach
        // the caller as NaN.
        for (y, &x) in output.iter_mut().zip(self.out_buf[n..].iter()) {
            *y += flush_non_finite(x);
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f32 = 1e-5;

    // ── Helper ────────────────────────────────────────────────────────────────

    /// Feed `blocks` of `block_size` samples through a fresh engine and
    /// collect all output samples into one flat Vec.
    fn run_blocks(ir_tail: &[f32], block_size: usize, blocks: &[&[f32]]) -> Vec<f32> {
        let mut engine = UniformPartitionEngine::new(ir_tail, block_size);
        let mut out = Vec::new();
        for &block in blocks {
            let mut buf = vec![0.0f32; block_size];
            engine.process(block, &mut buf);
            out.extend_from_slice(&buf);
        }
        out
    }

    // ── Structural ────────────────────────────────────────────────────────────

    /// An empty IR tail must report 0 partitions.
    #[test]
    fn empty_ir_has_zero_partitions() {
        let e = UniformPartitionEngine::new(&[], 4);
        assert_eq!(e.num_partitions(), 0);
    }

    /// An IR of 7 samples with block_size=4 needs ⌈7/4⌉ = 2 partitions.
    #[test]
    fn partition_count_rounds_up() {
        let e = UniformPartitionEngine::new(&[1.0f32; 7], 4);
        assert_eq!(e.num_partitions(), 2);
    }

    // ── Silence / no-op ───────────────────────────────────────────────────────

    /// Empty IR tail must not touch the output buffer.
    #[test]
    fn empty_ir_tail_leaves_output_unchanged() {
        let mut engine = UniformPartitionEngine::new(&[], 4);
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let mut output = [99.0f32; 4]; // non-zero sentinel
        engine.process(&input, &mut output);
        // process() must be a no-op — output unchanged
        assert_eq!(output, [99.0f32; 4]);
    }

    // ── Single-partition correctness ──────────────────────────────────────────

    /// Unit-impulse tail `[1, 0, 0, 0]` is an identity: output == input.
    #[test]
    fn unit_impulse_tail_is_identity() {
        let block_size = 4;
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let out = run_blocks(&ir, block_size, &[&input]);
        for (x, y) in input.iter().zip(out.iter()) {
            assert!((x - y).abs() < EPSILON, "expected {x}, got {y}");
        }
    }

    /// IR tail `[0, 1, 0, 0]` is a one-sample delay within the block.
    /// output[0] = 0 (history empty), output[i] = input[i-1].
    #[test]
    fn one_sample_delay_tail() {
        let block_size = 4;
        let ir = [0.0f32, 1.0, 0.0, 0.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let expected = [0.0f32, 1.0, 2.0, 3.0];
        let out = run_blocks(&ir, block_size, &[&input]);
        for (e, y) in expected.iter().zip(out.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    // ── Multi-partition correctness ───────────────────────────────────────────

    /// IR `[1, 0, 0, 1]` with block_size=2 spans two partitions.
    ///
    /// y[n] = x[n] + x[n-3].  With impulse at x[0]:
    ///   block 1 → [y[0], y[1]] = [1, 0]
    ///   block 2 → [y[2], y[3]] = [0, 1]
    #[test]
    fn multi_partition_spans_two_blocks() {
        let block_size = 2;
        let ir = [1.0f32, 0.0, 0.0, 1.0];
        let b1 = [1.0f32, 0.0];
        let b2 = [0.0f32, 0.0];
        let out = run_blocks(&ir, block_size, &[&b1, &b2]);
        let expected = [1.0f32, 0.0, 0.0, 1.0];
        for (e, y) in expected.iter().zip(out.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    /// IR length is not a multiple of block_size — the final partition must be
    /// zero-padded correctly so that its "missing" taps contribute 0.
    ///
    /// IR = [1, 2, 3, 4, 5] with block_size=2 → 3 partitions:
    ///   partition 0 = [1, 2]
    ///   partition 1 = [3, 4]
    ///   partition 2 = [5, 0]  ← last tap zero-padded
    ///
    /// Feed a single impulse in block 1 and read the response across blocks.
    /// Expected impulse response: [1, 2, 3, 4, 5, 0, ...].
    #[test]
    fn non_multiple_ir_length_is_zero_padded() {
        let block_size = 2;
        let ir = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        // Feed impulse in block 1, silence in subsequent blocks to read the tail.
        let blocks: Vec<&[f32]> = vec![&[1.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]];
        let out = run_blocks(&ir, block_size, &blocks);
        let expected = [1.0f32, 2.0, 3.0, 4.0, 5.0, 0.0];
        for (i, (e, y)) in expected.iter().zip(out.iter()).enumerate() {
            assert!((e - y).abs() < EPSILON, "y[{i}]: expected {e}, got {y}");
        }
    }

    /// IR length that leaves the last partition mostly empty (1 tap out of 4).
    /// Verifies the padded region contributes zero regardless of block size.
    #[test]
    fn single_tap_in_last_partition() {
        let block_size = 4;
        // 5 taps → 2 partitions: [1,10,100,1000] and [10000,0,0,0].
        let ir = [1.0f32, 10.0, 100.0, 1000.0, 10000.0];
        let blocks: Vec<&[f32]> = vec![
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
        ];
        let out = run_blocks(&ir, block_size, &blocks);
        let expected = [
            1.0f32, 10.0, 100.0, 1000.0, // block 1
            10000.0, 0.0, 0.0, 0.0, // block 2 (only tap 4 fires)
            0.0, 0.0, 0.0, 0.0, // block 3 (silence)
        ];
        // Tolerance scales with the peak IR magnitude: f32 FFT roundtrip has
        // ~1e-6 relative precision, so absolute error can approach
        // peak * 1e-4 on zero-valued output samples due to cancellation.
        let peak = ir.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let tol = peak * 1e-4;
        for (i, (e, y)) in expected.iter().zip(out.iter()).enumerate() {
            let err = (e - y).abs();
            assert!(err < tol, "y[{i}]: expected {e}, got {y} (abs err {err})");
        }
    }

    /// Known two-tap convolution: input=[1,2,3,4], IR=[1,2], block_size=4.
    /// y[n] = 1*x[n] + 2*x[n-1].
    /// Expected: [1*1+2*0, 1*2+2*1, 1*3+2*2, 1*4+2*3] = [1, 4, 7, 10].
    #[test]
    fn known_two_tap_convolution() {
        let block_size = 4;
        let ir = [1.0f32, 2.0, 0.0, 0.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let expected = [1.0f32, 4.0, 7.0, 10.0];
        let out = run_blocks(&ir, block_size, &[&input]);
        for (e, y) in expected.iter().zip(out.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    // ── State management ──────────────────────────────────────────────────────

    /// State persists across blocks: a tail fed in block 1 appears in block 2.
    #[test]
    fn state_persists_across_blocks() {
        let block_size = 4;
        // IR spans 2 partitions: h[0]=1, h[7]=1 → y[n] = x[n] + x[n-7].
        let ir = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // Block 1: impulse at x[0].
        let b1 = [1.0f32, 0.0, 0.0, 0.0];
        // Block 2: silence — tail from h[7] of the previous impulse appears here.
        let b2 = [0.0f32; 4];
        let out = run_blocks(&ir, block_size, &[&b1, &b2]);
        // y[0] = 1, y[7] = 1, all others = 0.
        assert!((out[0] - 1.0).abs() < EPSILON, "y[0]={}", out[0]);
        assert!((out[7] - 1.0).abs() < EPSILON, "y[7]={}", out[7]);
        for (i, val) in out.iter().enumerate().take(7).skip(1) {
            assert!(val.abs() < EPSILON, "y[{i}]={val}");
        }
    }

    /// `reset()` clears state — result matches a fresh engine.
    #[test]
    fn reset_gives_same_result_as_fresh_engine() {
        let block_size = 4;
        let ir = [1.0f32, 0.5, 0.0, 0.0];
        let mut engine = UniformPartitionEngine::new(&ir, block_size);

        // Prime with non-zero input.
        let mut scratch = vec![0.0f32; block_size];
        engine.process(&[1.0f32; 4], &mut scratch);
        engine.reset();

        let input = [1.0f32, 2.0, 3.0, 4.0];
        let mut after_reset = vec![0.0f32; block_size];
        engine.process(&input, &mut after_reset);

        let fresh = run_blocks(&ir, block_size, &[&input]);
        for (e, y) in fresh.iter().zip(after_reset.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    /// `load_ir()` installs a new IR and clears all delay state.
    #[test]
    fn load_ir_installs_new_coefficients() {
        let block_size = 4;
        let mut engine = UniformPartitionEngine::new(&[1.0f32, 0.0, 0.0, 0.0], block_size);

        // Prime with non-zero input.
        let mut scratch = vec![0.0f32; block_size];
        engine.process(&[1.0f32; 4], &mut scratch);

        // Install a gain-3 IR and verify output.
        engine.load_ir(&[3.0f32, 0.0, 0.0, 0.0]);
        let mut out = vec![0.0f32; block_size];
        engine.process(&[1.0f32; 4], &mut out);
        for &y in &out {
            assert!((y - 3.0).abs() < EPSILON, "expected 3.0, got {y}");
        }
    }

    // ── Accumulation mode ─────────────────────────────────────────────────────

    /// `process()` must *add to* output, not overwrite it.
    #[test]
    fn process_accumulates_into_output() {
        let block_size = 4;
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let mut engine = UniformPartitionEngine::new(&ir, block_size);
        // Pre-fill output with 10.0.
        let mut output = [10.0f32; 4];
        engine.process(&[1.0f32; 4], &mut output);
        // Each output sample should be 10 + 1*1 = 11.
        for &y in &output {
            assert!((y - 11.0).abs() < EPSILON, "expected 11.0, got {y}");
        }
    }

    // ── Folded IFFT normalisation ─────────────────────────────────────────────

    /// Time-domain reference convolution (`f64`, then rounded once).
    fn naive(ir: &[f32], input: &[f32]) -> Vec<f32> {
        (0..input.len())
            .map(|n| {
                let sum: f64 = ir
                    .iter()
                    .enumerate()
                    .take(n + 1)
                    .map(|(k, &h)| f64::from(h) * f64::from(input[n - k]))
                    .sum();
                sum as f32
            })
            .collect()
    }

    /// Folding `1/(2N)` into the IR spectra is exact for a power-of-two block:
    /// the engine is bit-identical to the textbook pipeline built from the
    /// same public pieces with an *unscaled* IR spectrum and a normalised
    /// inverse FFT.
    #[test]
    fn folded_normalisation_is_bit_identical_for_power_of_two_blocks() {
        let block_size = 64;
        let fft_size = 2 * block_size;
        let spectrum_size = block_size + 1;
        let ir: Vec<f32> = (0..block_size)
            .map(|k| ((k * 37) % 23) as f32 / 23.0 - 0.4)
            .collect();
        let input: Vec<f32> = (0..block_size).map(|n| (n as f32 * 0.31).sin()).collect();

        let mut engine = UniformPartitionEngine::new(&ir, block_size);
        let mut got = vec![0.0f32; block_size];
        engine.process(&input, &mut got);

        // Reference: unscaled IR spectrum, FDL MAC, normalised inverse.
        let mut fft = FftHandler::new(fft_size);
        let mut padded_ir = vec![0.0f32; fft_size];
        padded_ir[..block_size].copy_from_slice(&ir);
        let mut ir_spectrum = vec![Complex::default(); spectrum_size];
        fft.forward(&padded_ir, &mut ir_spectrum);
        let ir_split = [SplitSpectrum::from_complex(&ir_spectrum)];

        let mut window = vec![0.0f32; fft_size];
        window[block_size..].copy_from_slice(&input);
        let mut spectrum = vec![Complex::default(); spectrum_size];
        fft.forward(&window, &mut spectrum);
        let mut fdl = FreqDomainDelayLine::new(1, spectrum_size);
        fdl.push(&spectrum);
        let mut acc = SplitSpectrum::zeros(spectrum_size);
        fdl.accumulate(&ir_split, &mut acc);
        acc.write_interleaved(&mut spectrum);
        let mut time = vec![0.0f32; fft_size];
        fft.inverse(&mut spectrum, &mut time);

        assert_eq!(got, time[block_size..]);
    }

    /// For other block sizes `1/(2N)` is not exact in binary, but the result
    /// still matches the reference convolution to f32 rounding — across
    /// several partitions and blocks.
    #[test]
    fn non_power_of_two_blocks_still_match_reference() {
        for block_size in [48usize, 100] {
            let ir: Vec<f32> = (0..block_size * 3 + 7)
                .map(|k| 0.98f32.powi(k as i32) * if k % 2 == 0 { 1.0 } else { -0.6 })
                .collect();
            let input: Vec<f32> = (0..block_size * 6)
                .map(|n| ((n * 13) % 29) as f32 / 29.0 - 0.5)
                .collect();
            let blocks: Vec<&[f32]> = input.chunks(block_size).collect();
            let got = run_blocks(&ir, block_size, &blocks);
            let expected = naive(&ir, &input);
            for (index, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "block {block_size}, y[{index}]: got {g}, expected {e}"
                );
            }
        }
    }

    /// The un-normalised inverse no longer sanitises, so the engine flushes
    /// the samples it keeps: a MAC that overflows to ±Inf (→ NaN after the
    /// IFFT) must not reach the caller.
    #[test]
    fn overflowing_mac_output_is_flushed() {
        let block_size = 64;
        let ir = vec![1e30f32; block_size];
        let mut engine = UniformPartitionEngine::new(&ir, block_size);
        let mut out = vec![0.0f32; block_size];
        engine.process(&vec![1e30f32; block_size], &mut out);
        assert!(
            out.iter().all(|y| y.is_finite()),
            "non-finite output: {out:?}"
        );
    }

    // ── Wrong block length ────────────────────────────────────────────────────

    /// Debug builds flag a wrong-length block at the call site.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "input length must equal block_size")]
    fn wrong_block_length_asserts_in_debug() {
        let mut engine = UniformPartitionEngine::new(&[1.0f32; 8], 4);
        engine.process(&[1.0; 3], &mut [0.0; 4]);
    }

    /// Release builds skip a wrong-length block instead of panicking in the
    /// overlap-save copy: the output is untouched and the next correct blocks
    /// render exactly as if the bad one never arrived.
    #[cfg(not(debug_assertions))]
    #[test]
    fn wrong_block_length_is_skipped_in_release() {
        let block_size = 4;
        let ir: Vec<f32> = (0..block_size * 3).map(|k| 1.0 / (k + 1) as f32).collect();
        let mut engine = UniformPartitionEngine::new(&ir, block_size);

        let mut short_out = [7.0f32; 3];
        engine.process(&[1.0; 3], &mut short_out);
        assert_eq!(short_out, [7.0; 3]);
        let mut long_out = [7.0f32; 6];
        engine.process(&[1.0; 6], &mut long_out);
        assert_eq!(long_out, [7.0; 6]);
        let mut out = [7.0f32; 4];
        engine.process(&[1.0; 6], &mut out); // input/output disagree
        assert_eq!(out, [7.0; 4]);

        let input: Vec<f32> = (0..block_size * 5)
            .map(|n| (n as f32 * 0.7).sin())
            .collect();
        let blocks: Vec<&[f32]> = input.chunks(block_size).collect();
        let mut got = Vec::new();
        for block in &blocks {
            let mut buf = vec![0.0f32; block_size];
            engine.process(block, &mut buf);
            got.extend_from_slice(&buf);
        }
        assert_eq!(got, run_blocks(&ir, block_size, &blocks));
    }

    // ── Shared IR spectra ─────────────────────────────────────────────────────

    /// A twin made with `share_ir` shares the spectra, starts silent, and
    /// renders exactly like an independently built engine — while its state
    /// stays independent of the original's.
    #[test]
    fn share_ir_twin_matches_fresh_engine_with_own_state() {
        let block_size = 16;
        let ir: Vec<f32> = (0..block_size * 5)
            .map(|k| 0.9f32.powi(k as i32) * if k % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        let input: Vec<f32> = (0..block_size * 8)
            .map(|n| (n as f32 * 0.37).sin())
            .collect();

        let mut original = UniformPartitionEngine::new(&ir, block_size);
        // Dirty the original's state before making the twin.
        let mut scratch = vec![0.0f32; block_size];
        original.process(&[1.0; 16], &mut scratch);

        let mut twin = original.share_ir();
        assert!(twin.shares_ir_with(&original));

        let blocks: Vec<&[f32]> = input.chunks(block_size).collect();
        let expected = run_blocks(&ir, block_size, &blocks);
        let mut got = Vec::new();
        for block in &blocks {
            // Interleave the original on other input: must not leak into the twin.
            original.process(&[0.25; 16], &mut scratch);
            let mut out = vec![0.0f32; block_size];
            twin.process(block, &mut out);
            got.extend_from_slice(&out);
        }
        assert_eq!(got, expected);
    }

    /// Reloading one engine detaches it; the other keeps the old IR.
    #[test]
    fn load_ir_detaches_from_shared_spectra() {
        let block_size = 4;
        let mut original = UniformPartitionEngine::new(&[1.0f32, 0.0, 0.0, 0.0], block_size);
        let mut twin = original.share_ir();
        original.load_ir(&[3.0f32, 0.0, 0.0, 0.0]);
        assert!(!twin.shares_ir_with(&original));

        let mut out = vec![0.0f32; block_size];
        twin.process(&[1.0; 4], &mut out);
        assert!(out.iter().all(|&y| (y - 1.0).abs() < EPSILON), "{out:?}");
    }
}
