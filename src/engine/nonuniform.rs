//! Two-level non-uniform partitioned convolution for long IRs (reverbs).
//!
//! # Why uniform partitioning gets expensive
//!
//! [`UniformPartitionEngine`] splits the IR into `P = ⌈L / N⌉` partitions of
//! the block size `N` and multiply-accumulates **all** of them every block.
//! For a 6 s reverb at 48 kHz with `N = 512` that is ≈ 563 partitions ×
//! 513 complex bins ≈ 289 k complex MACs per block — almost all of it spent on
//! the late tail, whose fine time resolution nobody needs.
//!
//! # Two levels
//!
//! ```text
//! IR:  |<-- level 0: R partitions of N -->|<------- level 1: partitions of B = R·N ------->|
//!      0                                  B                                                L
//! ```
//!
//! - **Level 0** is a plain [`UniformPartitionEngine`] (block `N`) on
//!   `ir[..B]`: zero latency, runs every block.
//! - **Level 1** is an overlap-save convolver with block `B` on `ir[B..]`.  It
//!   collects `R` small blocks into one large one, then runs one `2B`-point
//!   FFT and multiply-accumulates `⌈(L − B) / B⌉` large partitions —
//!   `R²` times fewer bins per unit of IR than level 0 would need.
//!
//! # Why level 1 adds no latency
//!
//! Level-1 period `j` covers input samples `jB .. (j+1)B`.  Its overlap-save
//! output is `conv(x, ir[B..])` for those same indices, i.e. the IR segment's
//! contribution to output samples `(j+1)B .. (j+2)B` — because the segment
//! starts at IR offset `B`.  That result is computed at the end of period `j`
//! and played back during period `j+1`: exactly on time.  (This is why level 1
//! starts at offset `B` and not earlier.)
//!
//! # Spreading level 1's work (no CPU spike)
//!
//! Done naively, all of level 1's MACs land on the block that completes a
//! period, so that block costs as much as the uniform engine.  But the
//! accumulator for period `j+1` is
//!
//! ```text
//! acc = X(j+1)·H0  +  X(j)·H1 + X(j−1)·H2 + …
//!       └ new ┘       └──── already in the delay line ────┘
//! ```
//!
//! Every term except the first only uses spectra stored at the end of period
//! `j`, so they are computed a slice at a time during the `R` small blocks of
//! period `j+1` ([`FreqDomainDelayLine::accumulate_delayed`]).  The completing
//! block adds only `X(j+1)·H0` plus one `2B`-point FFT pair.
//!
//! # Cost (6 s IR, `N = 512`, `R = 16`)
//!
//! | | uniform | two-level |
//! |---|---|---|
//! | complex MACs / block (average) | ≈ 289 k | ≈ 8 k + 35·8193 / 16 ≈ 26 k |
//! | FFT pairs / block | one 1024-pt | one 1024-pt + 1/16 of a 16384-pt |
//!
//! [`UniformPartitionEngine`]: crate::engine::partition::UniformPartitionEngine

use std::sync::Arc;

use rustfft::num_complex::Complex;

use crate::dsp::FftHandler;
use crate::engine::fdl::{FreqDomainDelayLine, SplitSpectrum};
use crate::engine::partition::UniformPartitionEngine;
use crate::utils::denormals::flush_non_finite;

/// Size ratio `R` between level-1 and level-0 partitions.
///
/// 16 keeps level 1's `2B`-point FFT (16 384 points at `N = 512`) cheap
/// enough to run inside one block, while cutting the MAC count ≈ 10× for
/// multi-second IRs.  A third, larger level would need an FFT too big for a
/// single block.
pub const LEVEL_RATIO: usize = 16;

/// Partitioned convolution engine with small partitions for the IR head and
/// large ones for the tail.
///
/// A drop-in replacement for [`UniformPartitionEngine`] — same API, same
/// zero-latency, output **added** into the caller's buffer, and the same
/// result up to floating-point rounding — that costs far less for IRs longer
/// than `LEVEL_RATIO · block_size` samples.  Shorter IRs use level 0 only and
/// behave exactly like the uniform engine.
///
/// [`UniformPartitionEngine`]: crate::engine::partition::UniformPartitionEngine
pub struct NonUniformPartitionEngine {
    block_size: usize,
    /// Level 0: `ir[..LEVEL_RATIO · block_size]`, block `block_size`.
    head: UniformPartitionEngine,
    /// Level 1: the rest of the IR, or `None` when the IR fits level 0.
    tail: Option<LargeLevel>,
}

/// Level 1: overlap-save with block `B = LEVEL_RATIO · N`, fed `N` samples at
/// a time, with its delayed MAC terms spread over the period.
struct LargeLevel {
    /// Large block size `B`.
    big: usize,
    /// `2B`-point spectra of `ir[B..]` in partitions of `B`, pre-scaled by
    /// `1/(2B)` (the inverse FFT's normalisation, folded in once).  Shared
    /// between engines running the same IR.
    ir_spectra: Arc<[SplitSpectrum]>,
    /// The most recent large-block input spectra.
    fdl: FreqDomainDelayLine,
    /// Overlap-save window: previous large block | block being collected.
    window: Vec<f32>,
    /// FFT bridge buffer (`B + 1` bins).
    spectrum: Vec<Complex<f32>>,
    /// Accumulator of the period in progress (delayed terms so far).
    acc: SplitSpectrum,
    /// Inverse-FFT output (`2B`); the valid half is `time[B..]`.
    time: Vec<f32>,
    /// Level-1 output for the current period, played back `N` at a time.
    output: Vec<f32>,
    /// Small blocks already processed in the current period (`0..R`).
    phase: usize,
    fft: FftHandler,
}

impl NonUniformPartitionEngine {
    /// Create an engine for `ir` with audio block size `block_size`.
    ///
    /// Pass `&[]` for a silent engine.  **Allocates** — call from a
    /// non-real-time thread.
    ///
    /// # Panics
    ///
    /// Panics if `block_size == 0`.
    pub fn new(ir: &[f32], block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be > 0");
        let big = LEVEL_RATIO * block_size;
        let (head_ir, tail_ir) = ir.split_at(ir.len().min(big));
        Self {
            block_size,
            head: UniformPartitionEngine::new(head_ir, block_size),
            tail: (!tail_ir.is_empty()).then(|| LargeLevel::new(tail_ir, big)),
        }
    }

    /// A new engine running the **same IR** as `self`, with fresh (zeroed)
    /// state of its own.
    ///
    /// Both levels' IR spectra are shared, not recomputed: only delay lines
    /// and working buffers are allocated.  Use it when several channels run
    /// one IR, e.g. a mono IR on a stereo output.
    ///
    /// **Allocates** (state only) — call from a non-real-time thread.
    pub fn share_ir(&self) -> Self {
        Self {
            block_size: self.block_size,
            head: self.head.share_ir(),
            tail: self.tail.as_ref().map(LargeLevel::share_ir),
        }
    }

    /// Whether `self` and `other` run one shared copy of the IR spectra.
    pub fn shares_ir_with(&self, other: &Self) -> bool {
        let tails_shared = match (&self.tail, &other.tail) {
            (Some(mine), Some(theirs)) => Arc::ptr_eq(&mine.ir_spectra, &theirs.ir_spectra),
            (None, None) => true,
            _ => false,
        };
        self.head.shares_ir_with(&other.head) && tails_shared
    }

    /// Audio block size this engine was created with.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// `(level-0 partitions, level-1 partitions)`.
    pub fn partition_counts(&self) -> (usize, usize) {
        let large = self.tail.as_ref().map_or(0, |tail| tail.ir_spectra.len());
        (self.head.num_partitions(), large)
    }

    /// Average per-block multiply-accumulate cost of an engine for an IR of
    /// `ir_len` samples, in units of one `block_size` partition — the number
    /// a [`UniformPartitionEngine`] would need to cost the same.  For CPU
    /// meters; computed from the lengths alone (no engine needed).
    ///
    /// A level-1 partition has `LEVEL_RATIO` times the bins but runs once
    /// every `LEVEL_RATIO` blocks, so each one costs about one small
    /// partition per block.
    ///
    /// [`UniformPartitionEngine`]: crate::engine::partition::UniformPartitionEngine
    pub fn cost_in_partitions(ir_len: usize, block_size: usize) -> usize {
        let big = LEVEL_RATIO * block_size.max(1);
        let small = ir_len.min(big).div_ceil(block_size.max(1));
        let large = ir_len.saturating_sub(big).div_ceil(big);
        small + large
    }

    /// Clear all delay lines and input history **without reallocating**.
    ///
    /// **Real-time safe** — no allocation.
    pub fn reset(&mut self) {
        self.head.reset();
        if let Some(tail) = self.tail.as_mut() {
            tail.reset();
        }
    }

    /// Replace the IR and reset all internal state.
    ///
    /// **Allocates** — call from a non-real-time thread.
    pub fn load_ir(&mut self, ir: &[f32]) {
        *self = Self::new(ir, self.block_size);
    }

    /// Process one block of `block_size` input samples, **adding** the
    /// convolution into `output`.
    ///
    /// Both slices must have length [`Self::block_size`].  A block of any
    /// other length is a caller bug: debug builds assert, release builds skip
    /// the block (output untouched, state not advanced) rather than panic
    /// while staging it into the large level's window.
    ///
    /// **Real-time safe** — no allocation, no locking, no panics in release
    /// builds.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.block_size, "process: input length");
        debug_assert_eq!(output.len(), self.block_size, "process: output length");

        // Both levels advance in steps of exactly `block_size`; a partial
        // block would desynchronise them (and overrun the staging window).
        if input.len() != self.block_size || output.len() != self.block_size {
            return;
        }

        self.head.process(input, output);
        if let Some(tail) = self.tail.as_mut() {
            tail.process(input, output);
        }
    }
}

impl LargeLevel {
    /// **Allocates** — off-RT only.
    fn new(ir: &[f32], big: usize) -> Self {
        let fft_size = 2 * big;
        let spectrum_size = big + 1;
        let mut fft = FftHandler::new(fft_size);
        let norm = (fft_size as f32).recip();

        let ir_spectra: Arc<[SplitSpectrum]> = ir
            .chunks(big)
            .map(|chunk| {
                let mut padded = vec![0.0f32; fft_size];
                padded[..chunk.len()].copy_from_slice(chunk);
                let mut spectrum = vec![Complex::default(); spectrum_size];
                fft.forward(&padded, &mut spectrum);
                for bin in &mut spectrum {
                    *bin *= norm;
                }
                SplitSpectrum::from_complex(&spectrum)
            })
            .collect();

        Self::with_spectra(ir_spectra, big, fft)
    }

    /// Same IR (shared spectra), fresh state.  **Allocates** — off-RT only.
    fn share_ir(&self) -> Self {
        let fft = FftHandler::new(2 * self.big);
        Self::with_spectra(Arc::clone(&self.ir_spectra), self.big, fft)
    }

    /// Build the per-engine state around ready-made IR spectra.
    fn with_spectra(ir_spectra: Arc<[SplitSpectrum]>, big: usize, fft: FftHandler) -> Self {
        let fft_size = 2 * big;
        let spectrum_size = big + 1;
        Self {
            big,
            fdl: FreqDomainDelayLine::new(ir_spectra.len(), spectrum_size),
            ir_spectra,
            window: vec![0.0; fft_size],
            spectrum: vec![Complex::default(); spectrum_size],
            acc: SplitSpectrum::zeros(spectrum_size),
            time: vec![0.0; fft_size],
            output: vec![0.0; big],
            phase: 0,
            fft,
        }
    }

    fn reset(&mut self) {
        self.fdl.reset();
        self.window.fill(0.0);
        self.acc.fill_zero();
        self.time.fill(0.0);
        self.output.fill(0.0);
        self.phase = 0;
    }

    /// One small block: play back, stage, spread the delayed MACs, and — on
    /// the last small block of the period — finish the large block.
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let small = input.len();
        let start = self.phase * small;

        // 1. Level-1 output scheduled for this slice of the period.
        for (sample, &tail) in output.iter_mut().zip(&self.output[start..start + small]) {
            *sample += tail;
        }

        // 2. Collect the input into the new half of the window.
        let staged = self.big + start;
        self.window[staged..staged + small].copy_from_slice(input);

        // 3. This block's share of the delayed terms
        //    Σ_{k ≥ 0} slot[k] · H[k + 1]  (slot[0] = previous large block).
        let delayed = self.ir_spectra.len() - 1;
        let from = self.phase * delayed / LEVEL_RATIO;
        let to = (self.phase + 1) * delayed / LEVEL_RATIO;
        self.fdl
            .accumulate_delayed(&self.ir_spectra, 1, from..to, &mut self.acc);

        self.phase += 1;
        if self.phase < LEVEL_RATIO {
            return;
        }

        // 4. Period complete: transform the window, add the one term that
        //    needs the new spectrum, and render the next period's output.
        self.fft.forward(&self.window, &mut self.spectrum);
        self.fdl.push(&self.spectrum);
        self.fdl
            .accumulate_delayed(&self.ir_spectra, 0, 0..1, &mut self.acc);
        self.acc.write_interleaved(&mut self.spectrum);
        self.fft
            .inverse_unnormalized(&mut self.spectrum, &mut self.time);
        for (dst, &value) in self.output.iter_mut().zip(&self.time[self.big..]) {
            *dst = flush_non_finite(value);
        }

        // Slide the overlap-save window and start the next period.
        self.window.copy_within(self.big.., 0);
        self.acc.fill_zero();
        self.phase = 0;
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `input` block by block and collect the output.
    fn run_nonuniform(ir: &[f32], block_size: usize, input: &[f32]) -> Vec<f32> {
        let mut engine = NonUniformPartitionEngine::new(ir, block_size);
        let mut output = vec![0.0f32; input.len()];
        for (block, out) in input.chunks(block_size).zip(output.chunks_mut(block_size)) {
            engine.process(block, out);
        }
        output
    }

    fn run_uniform(ir: &[f32], block_size: usize, input: &[f32]) -> Vec<f32> {
        let mut engine = UniformPartitionEngine::new(ir, block_size);
        let mut output = vec![0.0f32; input.len()];
        for (block, out) in input.chunks(block_size).zip(output.chunks_mut(block_size)) {
            engine.process(block, out);
        }
        output
    }

    /// A decaying, sign-varying "reverb" IR of `len` taps.
    fn reverb_ir(len: usize) -> Vec<f32> {
        (0..len)
            .map(|k| {
                let decay = (-(k as f32) / (len as f32 * 0.3)).exp();
                decay * (((k * 7919) % 211) as f32 / 211.0 - 0.5)
            })
            .collect()
    }

    fn noise(len: usize) -> Vec<f32> {
        (0..len)
            .map(|n| (((n * 104_729) % 997) as f32 / 997.0 - 0.5) * 0.8)
            .collect()
    }

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length");
        for (index, (g, e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tolerance,
                "{label}[{index}]: got {g}, expected {e}"
            );
        }
    }

    /// An IR that fits level 0 runs only the uniform engine: bit-identical.
    #[test]
    fn short_ir_is_identical_to_uniform() {
        let block_size = 16;
        let ir = reverb_ir(LEVEL_RATIO * block_size);
        let input = noise(block_size * 40);
        let engine = NonUniformPartitionEngine::new(&ir, block_size);
        assert_eq!(engine.partition_counts(), (LEVEL_RATIO, 0));
        assert_eq!(
            run_nonuniform(&ir, block_size, &input),
            run_uniform(&ir, block_size, &input)
        );
    }

    /// Long IRs: level 1 must reproduce the uniform engine's output — with
    /// fewer delayed terms than blocks per period (some blocks do none) and
    /// with more (several per block), and a partial last partition.
    #[test]
    fn long_ir_matches_uniform_engine() {
        let block_size = 16;
        let big = LEVEL_RATIO * block_size;
        for ir_len in [big + 1, big * 6 + 37, big * 41 + 5] {
            let ir = reverb_ir(ir_len);
            let input = noise(big * 50);
            let got = run_nonuniform(&ir, block_size, &input);
            let expected = run_uniform(&ir, block_size, &input);
            assert_close(&format!("ir_len {ir_len}"), &got, &expected, 2e-4);
        }
    }

    /// Debug builds flag a wrong-length block at the call site.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "process: input length")]
    fn wrong_block_length_asserts_in_debug() {
        let block_size = 16;
        let ir = reverb_ir(LEVEL_RATIO * block_size * 3);
        let mut engine = NonUniformPartitionEngine::new(&ir, block_size);
        engine.process(&[1.0; 32], &mut [0.0; 32]);
    }

    /// Release builds skip a wrong-length block — including an oversized one
    /// that used to overrun the large level's staging window — and later
    /// blocks render exactly as if it never arrived.
    #[cfg(not(debug_assertions))]
    #[test]
    fn wrong_block_length_is_skipped_in_release() {
        let block_size = 16;
        let big = LEVEL_RATIO * block_size;
        let ir = reverb_ir(big * 3 + 5);
        let mut engine = NonUniformPartitionEngine::new(&ir, block_size);

        for len in [block_size - 1, block_size * 2, big * 2] {
            let mut out = vec![7.0f32; len];
            engine.process(&vec![1.0; len], &mut out);
            assert!(out.iter().all(|&s| s == 7.0), "len {len} touched output");
        }

        let input = noise(big * 6);
        let mut got = vec![0.0f32; input.len()];
        for (block, out) in input.chunks(block_size).zip(got.chunks_mut(block_size)) {
            engine.process(block, out);
        }
        assert_eq!(got, run_nonuniform(&ir, block_size, &input));
    }

    /// An impulse comes back as the IR itself, sample for sample — including
    /// across the level-0 / level-1 boundary at `B`: zero latency, and the
    /// large partitions land exactly on time.
    #[test]
    fn impulse_response_is_the_ir() {
        let block_size = 32;
        let ir = reverb_ir(LEVEL_RATIO * block_size * 5 + 11);
        let total = (ir.len() + LEVEL_RATIO * block_size * 2).next_multiple_of(block_size);
        let mut input = vec![0.0f32; total];
        input[0] = 1.0;
        let output = run_nonuniform(&ir, block_size, &input);
        assert_close("impulse", &output[..ir.len()], &ir, 1e-5);
        assert!(
            output[ir.len()..].iter().all(|s| s.abs() < 1e-5),
            "energy past the end of the IR"
        );
    }

    /// Against an `f64` time-domain reference, at a non-power-of-two block.
    #[test]
    fn matches_time_domain_reference() {
        let block_size = 12;
        let ir = reverb_ir(LEVEL_RATIO * block_size * 3 + 5);
        let input = noise(block_size * LEVEL_RATIO * 6);
        let expected: Vec<f32> = (0..input.len())
            .map(|n| {
                ir.iter()
                    .enumerate()
                    .take(n + 1)
                    .map(|(k, &h)| f64::from(h) * f64::from(input[n - k]))
                    .sum::<f64>() as f32
            })
            .collect();
        assert_close(
            "reference",
            &run_nonuniform(&ir, block_size, &input),
            &expected,
            2e-4,
        );
    }

    /// `reset` in the middle of a level-1 period behaves like a fresh engine.
    #[test]
    fn reset_mid_period_matches_fresh_engine() {
        let block_size = 16;
        let ir = reverb_ir(LEVEL_RATIO * block_size * 4);
        let input = noise(block_size * LEVEL_RATIO * 5);

        let mut engine = NonUniformPartitionEngine::new(&ir, block_size);
        let mut scratch = vec![0.0f32; block_size];
        for block in noise(block_size * 21).chunks(block_size) {
            engine.process(block, &mut scratch); // 21 blocks: mid-period
        }
        engine.reset();
        let mut got = vec![0.0f32; input.len()];
        for (block, out) in input.chunks(block_size).zip(got.chunks_mut(block_size)) {
            engine.process(block, out);
        }
        assert_eq!(got, run_nonuniform(&ir, block_size, &input));
    }

    /// `process` adds into the output; an empty IR adds nothing.
    #[test]
    fn accumulates_and_empty_ir_is_silent() {
        let block_size = 8;
        let mut silent = NonUniformPartitionEngine::new(&[], block_size);
        assert_eq!(silent.partition_counts(), (0, 0));
        let mut out = vec![5.0f32; block_size];
        silent.process(&[1.0; 8], &mut out);
        assert!(out.iter().all(|&y| y == 5.0));

        let mut engine = NonUniformPartitionEngine::new(&[2.0], block_size);
        engine.process(&[1.0; 8], &mut out);
        assert!(out.iter().all(|&y| (y - 7.0).abs() < 1e-5));
    }

    /// The cost estimate matches the partition counts, and a 6 s reverb at
    /// `N = 512` costs ≈ 51 small partitions instead of the uniform 563.
    #[test]
    fn cost_in_partitions_reflects_both_levels() {
        let block_size = 16;
        for ir_len in [0usize, 5, 256, 257, 3000] {
            let engine = NonUniformPartitionEngine::new(&reverb_ir(ir_len), block_size);
            let (small, large) = engine.partition_counts();
            assert_eq!(
                NonUniformPartitionEngine::cost_in_partitions(ir_len, block_size),
                small + large,
                "ir_len {ir_len}"
            );
        }
        let six_seconds = 6 * 48_000;
        assert_eq!(
            NonUniformPartitionEngine::cost_in_partitions(six_seconds, 512),
            16 + 35
        );
        assert_eq!(six_seconds.div_ceil(512), 563);
    }

    /// `load_ir` swaps the IR and clears state.
    #[test]
    fn load_ir_replaces_coefficients() {
        let block_size = 16;
        let mut engine = NonUniformPartitionEngine::new(&reverb_ir(2000), block_size);
        let mut scratch = vec![0.0f32; block_size];
        engine.process(&noise(block_size), &mut scratch);
        engine.load_ir(&[0.5]);
        let mut out = vec![0.0f32; block_size];
        engine.process(&[1.0; 16], &mut out);
        assert!(out.iter().all(|&y| (y - 0.5).abs() < 1e-5), "{out:?}");
    }

    /// Level 1 flushes what it plays back: an overflowing MAC never yields NaN.
    #[test]
    fn level_one_overflow_is_flushed() {
        let block_size = 8;
        let ir = vec![1e30f32; LEVEL_RATIO * block_size * 3];
        let mut engine = NonUniformPartitionEngine::new(&ir, block_size);
        let mut out = vec![0.0f32; block_size];
        for _ in 0..LEVEL_RATIO * 3 {
            out.fill(0.0);
            engine.process(&[1e30; 8], &mut out);
            assert!(out.iter().all(|y| y.is_finite()), "{out:?}");
        }
    }

    /// A `share_ir` twin shares both levels' spectra, starts silent, and
    /// renders exactly like a freshly built engine — even mid-period on the
    /// original, whose level-1 state must not leak into the twin.
    #[test]
    fn share_ir_twin_matches_fresh_engine() {
        let block_size = 16;
        let ir = reverb_ir(LEVEL_RATIO * block_size * 4 + 9);
        let input = noise(block_size * LEVEL_RATIO * 5);

        let mut original = NonUniformPartitionEngine::new(&ir, block_size);
        let mut scratch = vec![0.0f32; block_size];
        for block in noise(block_size * 7).chunks(block_size) {
            original.process(block, &mut scratch); // mid level-1 period
        }
        let twin = original.share_ir();
        assert!(twin.shares_ir_with(&original));
        assert!(!twin.shares_ir_with(&NonUniformPartitionEngine::new(&ir, block_size)));

        let mut twin = twin;
        let mut got = vec![0.0f32; input.len()];
        for (block, out) in input.chunks(block_size).zip(got.chunks_mut(block_size)) {
            original.process(block, &mut scratch);
            twin.process(block, out);
        }
        assert_eq!(got, run_nonuniform(&ir, block_size, &input));
    }

    /// Short IRs (no level 1) share too.
    #[test]
    fn share_ir_without_level_one() {
        let engine = NonUniformPartitionEngine::new(&reverb_ir(40), 16);
        assert!(engine.share_ir().shares_ir_with(&engine));
    }
}
