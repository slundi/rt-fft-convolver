use realfft::num_complex::Complex;
use realfft::{ComplexToReal, FftError, RealFftPlanner, RealToComplex};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::utils::denormals::flush_non_finite;

/// The process-wide FFT planner.
///
/// realfft caches every plan it builds by length and hands out `Arc` clones;
/// plans are immutable and thread-safe.  Sharing one planner means every
/// `FftHandler` of a given size — the 2–4 paths of a stereo / true-stereo
/// convolver, every plugin instance in the host process — reuses one set of
/// twiddle tables instead of re-planning: faster IR loads, less memory.
/// The cache only grows with the number of distinct sizes, which is small.
///
/// Locked only by [`FftHandler::new`], never by the transforms, so the audio
/// thread never touches it.
fn shared_planner() -> &'static Mutex<RealFftPlanner<f32>> {
    static PLANNER: OnceLock<Mutex<RealFftPlanner<f32>>> = OnceLock::new();
    PLANNER.get_or_init(|| Mutex::new(RealFftPlanner::new()))
}

/// Wrapper around `realfft` for forward (real→complex) and inverse
/// (complex→real) FFTs.
///
/// A real-input FFT of size `N` produces a spectrum with only `N/2 + 1`
/// unique complex bins — the remaining bins are conjugate-symmetric
/// mirrors and are omitted from the stored representation.  Compared
/// with a complex-in / complex-out plan of the same size, this
///
/// - halves the memory footprint of every spectrum buffer (fewer
///   allocations, better cache utilisation), and
/// - roughly halves the FFT and IFFT arithmetic cost by exploiting the
///   redundancy of a real input.
///
/// All scratch and working buffers are allocated once at construction so
/// that [`forward`] and [`inverse`] are **allocation-free** and safe to
/// call from the audio render thread.
///
/// [`forward`]: FftHandler::forward
/// [`inverse`]: FftHandler::inverse
pub struct FftHandler {
    /// Pre-planned real-to-complex forward transform of length `N`.
    fft: Arc<dyn RealToComplex<f32>>,
    /// Pre-planned complex-to-real inverse transform of length `N`.
    ifft: Arc<dyn ComplexToReal<f32>>,
    /// Scratch buffer large enough for both directions.
    scratch: Vec<Complex<f32>>,
    /// Owned mutable buffer that receives the real input before the
    /// forward transform runs.  realfft may clobber the input buffer
    /// during processing, so we always copy the caller's slice into
    /// this internally-owned scratch.
    fwd_input_buf: Vec<f32>,
}

impl FftHandler {
    /// Create a new `FftHandler` for transforms of `size` real samples.
    ///
    /// The plans come from a process-wide cache, so only the first handler
    /// of each size pays for planning; scratch buffers stay per handler.
    ///
    /// **Allocates and briefly locks the plan cache** — call from a
    /// non-real-time thread.
    ///
    /// # Panics
    /// Panics if `size == 0` or `size` is odd — realfft requires an even
    /// transform length so the spectrum has an integral Nyquist bin.
    pub fn new(size: usize) -> Self {
        assert!(size > 0, "FFT size must be > 0");
        assert!(
            size.is_multiple_of(2),
            "FFT size must be even for realfft (got {size})"
        );

        let (fft, ifft) = {
            // A poisoned lock still guards a valid cache — planning is a pure
            // computation that cannot leave it half-updated — so recover it
            // rather than propagate a panic.
            let mut planner = shared_planner()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            (
                planner.plan_fft_forward(size),
                planner.plan_fft_inverse(size),
            )
        };

        // Pre-allocate scratch large enough for both directions.
        let scratch_len = fft.get_scratch_len().max(ifft.get_scratch_len());

        Self {
            fft,
            ifft,
            scratch: vec![Complex::default(); scratch_len],
            fwd_input_buf: vec![0.0f32; size],
        }
    }

    /// Time-domain FFT length `N`.
    #[inline]
    pub fn size(&self) -> usize {
        self.fwd_input_buf.len()
    }

    /// Number of complex bins in a real-input spectrum (`N/2 + 1`).
    ///
    /// A real signal has a conjugate-symmetric FFT so only bins
    /// `0..=N/2` are unique; `bin[0]` (DC) and `bin[N/2]` (Nyquist) are
    /// purely real, the rest are general complex numbers.
    #[inline]
    pub fn spectrum_size(&self) -> usize {
        self.size() / 2 + 1
    }

    /// Forward real-to-complex FFT.
    ///
    /// Copies `input` into an internal buffer, runs the transform, and
    /// writes the `N/2 + 1` unique spectrum bins into `output`.
    ///
    /// `input.len()` must equal [`Self::size`] and `output.len()` must
    /// equal [`Self::spectrum_size`].
    ///
    /// Non-finite input samples (`NaN`, `±Inf`) are flushed to `0.0`: one
    /// such sample would otherwise turn every bin `NaN` and poison any
    /// delay line or overlap-add state fed from this spectrum.
    ///
    /// # Real-time safety
    /// No heap allocation and no panic.  Safe to call from the audio render
    /// thread.
    pub fn forward(&mut self, input: &[f32], output: &mut [Complex<f32>]) {
        debug_assert_eq!(input.len(), self.size(), "forward: input length mismatch");
        debug_assert_eq!(
            output.len(),
            self.spectrum_size(),
            "forward: output length mismatch"
        );

        // realfft treats the input buffer as scratch — copy the caller's
        // slice into our own so their data isn't clobbered, sanitising it
        // on the way.
        for (dst, &src) in self.fwd_input_buf.iter_mut().zip(input) {
            *dst = flush_non_finite(src);
        }

        // The only error realfft can report here is a length mismatch,
        // which construction rules out.  Release builds use
        // `panic = "abort"`, so a panic would kill the host: fall back to
        // a silent spectrum instead.
        if self
            .fft
            .process_with_scratch(&mut self.fwd_input_buf, output, &mut self.scratch)
            .is_err()
        {
            output.fill(Complex::default());
        }
    }

    /// Inverse complex-to-real FFT.
    ///
    /// Runs the inverse transform on `input` (which may be clobbered)
    /// and writes the normalised real samples into `output`.
    ///
    /// realfft, like rustfft, produces an **un-normalised** IDFT — each
    /// output sample is therefore divided by `N` to recover the correct
    /// amplitude.
    ///
    /// `input.len()` must equal [`Self::spectrum_size`] and
    /// `output.len()` must equal [`Self::size`].
    ///
    /// The imaginary parts of the DC and Nyquist bins are ignored (a real
    /// signal has none), and non-finite output samples are flushed to
    /// `0.0` so a `NaN` gain upstream cannot leak into overlap-add state.
    ///
    /// # Real-time safety
    /// No heap allocation and no panic.  Safe to call from the audio render
    /// thread.
    pub fn inverse(&mut self, input: &mut [Complex<f32>], output: &mut [f32]) {
        self.inverse_unnormalized(input, output);

        // Normalise by 1/N (rustfft/realfft both leave the IDFT un-scaled).
        let norm = (self.size() as f32).recip();
        for sample in output.iter_mut() {
            *sample = flush_non_finite(*sample * norm);
        }
    }

    /// Inverse complex-to-real FFT **without** the `1/N` normalisation and
    /// without flushing non-finite samples.
    ///
    /// Each output sample is `N` times what [`Self::inverse`] would return.
    /// For callers that fold the `1/N` into a spectrum built once — e.g. the
    /// IR partitions of a convolution engine — and only use part of the
    /// output: they skip a full `N`-sample multiply loop per call, and must
    /// sanitise the samples they keep themselves.
    ///
    /// Same length contract and DC/Nyquist handling as [`Self::inverse`].
    ///
    /// # Real-time safety
    /// No heap allocation and no panic.  Safe to call from the audio render
    /// thread.
    pub fn inverse_unnormalized(&mut self, input: &mut [Complex<f32>], output: &mut [f32]) {
        debug_assert_eq!(
            input.len(),
            self.spectrum_size(),
            "inverse: input length mismatch"
        );
        debug_assert_eq!(output.len(), self.size(), "inverse: output length mismatch");

        match self
            .ifft
            .process_with_scratch(input, output, &mut self.scratch)
        {
            // `InputValues` means the DC or Nyquist bin had a non-zero
            // imaginary part — `NaN != 0.0`, so any NaN there trips it.
            // realfft has already zeroed those parts and computed the
            // transform, so the output is as valid as the input allows.
            Ok(()) | Err(FftError::InputValues(..)) => {}
            // Buffer-length errors are ruled out by construction; should
            // one ever occur, output silence rather than panic (release
            // builds abort the host on panic).
            Err(_) => output.fill(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const EPSILON: f32 = 1e-5;

    /// `spectrum_size()` returns `N/2 + 1` for every supported size.
    #[test]
    fn spectrum_size_is_half_plus_one() {
        for &n in &[2usize, 4, 8, 16, 32, 64, 128, 256] {
            let handler = FftHandler::new(n);
            assert_eq!(handler.size(), n, "size({n})");
            assert_eq!(handler.spectrum_size(), n / 2 + 1, "spectrum_size({n})");
        }
    }

    /// A unit impulse at position 0 should have a flat spectrum (all ones)
    /// across the `N/2 + 1` bins of the real-input FFT.
    #[test]
    fn impulse_has_flat_spectrum() {
        let n = 16;
        let mut handler = FftHandler::new(n);

        let mut input = vec![0.0f32; n];
        input[0] = 1.0; // unit impulse

        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&input, &mut spectrum);

        for bin in &spectrum {
            let magnitude = (bin.re * bin.re + bin.im * bin.im).sqrt();
            assert!(
                (magnitude - 1.0).abs() < EPSILON,
                "expected magnitude 1.0, got {magnitude}"
            );
        }
    }

    /// The DC bin of a real-input FFT equals the sum of the input samples
    /// and has zero imaginary part.
    #[test]
    fn dc_bin_matches_sum_and_is_real() {
        let n = 8;
        let mut handler = FftHandler::new(n);
        let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let expected_dc: f32 = input.iter().sum();

        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&input, &mut spectrum);

        assert!((spectrum[0].re - expected_dc).abs() < EPSILON);
        assert!(spectrum[0].im.abs() < EPSILON, "DC im = {}", spectrum[0].im);
    }

    /// The Nyquist bin of a real-input FFT is purely real for any real
    /// input signal.
    #[test]
    fn nyquist_bin_is_real() {
        let n = 16;
        let mut handler = FftHandler::new(n);
        // Any real-valued input — use a chirp to exercise every frequency.
        let input: Vec<f32> = (0..n).map(|i| ((i * i) as f32) * 0.05).collect();

        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&input, &mut spectrum);

        let nyquist_bin = spectrum[n / 2];
        assert!(
            nyquist_bin.im.abs() < EPSILON,
            "Nyquist im must be 0, got {}",
            nyquist_bin.im
        );
    }

    /// Forward followed by inverse reconstructs the original signal.
    #[test]
    fn roundtrip_reconstruction() {
        let n = 64;
        let mut handler = FftHandler::new(n);

        // Use a simple sine wave as test signal.
        let original: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 4.0 * i as f32 / n as f32).sin())
            .collect();

        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&original, &mut spectrum);

        let mut reconstructed = vec![0.0f32; n];
        handler.inverse(&mut spectrum, &mut reconstructed);

        for (orig, recon) in original.iter().zip(reconstructed.iter()) {
            assert!(
                (orig - recon).abs() < EPSILON,
                "roundtrip mismatch: {orig} != {recon}"
            );
        }
    }

    /// Linearity: FFT(a + b) == FFT(a) + FFT(b).
    #[test]
    fn linearity() {
        let n = 32;
        let mut handler = FftHandler::new(n);
        let sz = handler.spectrum_size();

        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
        let ab: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();

        let mut fa = vec![Complex::default(); sz];
        let mut fb = vec![Complex::default(); sz];
        let mut fab = vec![Complex::default(); sz];

        handler.forward(&a, &mut fa);
        handler.forward(&b, &mut fb);
        handler.forward(&ab, &mut fab);

        for k in 0..sz {
            let sum = fa[k] + fb[k];
            assert!(
                (sum.re - fab[k].re).abs() < EPSILON && (sum.im - fab[k].im).abs() < EPSILON,
                "linearity failed at bin {k}"
            );
        }
    }

    /// Forward preserves the caller's input slice — realfft's internal
    /// clobbering happens on the private buffer only.
    #[test]
    fn forward_does_not_mutate_caller_input() {
        let n = 8;
        let mut handler = FftHandler::new(n);
        let input = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let snapshot = input;

        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&input, &mut spectrum);

        assert_eq!(input, snapshot, "forward must not mutate caller input");
    }

    /// Regression: a NaN in the DC/Nyquist imaginary part made
    /// realfft return `InputValues`, which `inverse` used to `expect` —
    /// aborting the host in release builds.  It must now return silence.
    #[test]
    fn inverse_with_nan_spectrum_does_not_panic_and_is_finite() {
        let n = 16;
        let mut handler = FftHandler::new(n);
        let mut spectrum = vec![Complex::new(f32::NAN, f32::NAN); handler.spectrum_size()];
        let mut output = vec![1.0f32; n];

        handler.inverse(&mut spectrum, &mut output);

        assert!(
            output.iter().all(|&sample| sample == 0.0),
            "NaN spectrum must yield silence, got {output:?}"
        );
    }

    /// `Inf` in an interior bin also flushes the frame instead of leaking.
    #[test]
    fn inverse_with_infinite_bin_is_finite() {
        let n = 16;
        let mut handler = FftHandler::new(n);
        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        spectrum[3] = Complex::new(f32::INFINITY, 0.0);
        let mut output = vec![0.0f32; n];

        handler.inverse(&mut spectrum, &mut output);

        assert!(output.iter().all(|sample| sample.is_finite()));
    }

    /// A finite but non-zero imaginary part on DC/Nyquist is ignored — the
    /// result matches the same spectrum with those parts zeroed.
    #[test]
    fn inverse_ignores_dc_and_nyquist_imaginary_parts() {
        let n = 32;
        let mut handler = FftHandler::new(n);
        let signal: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut clean = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&signal, &mut clean);

        let mut dirty = clean.clone();
        dirty[0].im = 0.75;
        dirty[n / 2].im = -2.0;

        let mut expected = vec![0.0f32; n];
        let mut actual = vec![0.0f32; n];
        handler.inverse(&mut clean, &mut expected);
        handler.inverse(&mut dirty, &mut actual);

        for (exp, act) in expected.iter().zip(&actual) {
            assert!((exp - act).abs() < EPSILON, "{exp} != {act}");
        }
    }

    /// Non-finite input samples are treated as zero by `forward`, so the
    /// spectrum stays finite and equals that of the zero-substituted signal.
    #[test]
    fn forward_flushes_non_finite_input() {
        let n = 16;
        let mut handler = FftHandler::new(n);
        let mut dirty: Vec<f32> = (0..n).map(|i| i as f32 * 0.1).collect();
        let mut clean = dirty.clone();
        dirty[2] = f32::NAN;
        dirty[7] = f32::INFINITY;
        dirty[11] = f32::NEG_INFINITY;
        clean[2] = 0.0;
        clean[7] = 0.0;
        clean[11] = 0.0;

        let mut dirty_spec = vec![Complex::default(); handler.spectrum_size()];
        let mut clean_spec = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&dirty, &mut dirty_spec);
        handler.forward(&clean, &mut clean_spec);

        assert_eq!(dirty_spec, clean_spec);
    }

    /// `inverse_unnormalized` is exactly `N ×` `inverse` (bit-exact for a
    /// power-of-two `N`, where scaling by `1/N` is exact).
    #[test]
    fn inverse_unnormalized_is_n_times_inverse() {
        let n = 64;
        let mut handler = FftHandler::new(n);
        let signal: Vec<f32> = (0..n).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        handler.forward(&signal, &mut spectrum);

        let mut normalized = vec![0.0f32; n];
        let mut raw = vec![0.0f32; n];
        handler.inverse(&mut spectrum.clone(), &mut normalized);
        handler.inverse_unnormalized(&mut spectrum, &mut raw);

        for (raw_sample, norm_sample) in raw.iter().zip(&normalized) {
            assert_eq!(*raw_sample, norm_sample * n as f32);
        }
    }

    /// `inverse_unnormalized` leaves sanitising to the caller (its contract):
    /// a non-finite bin comes back non-finite, while `inverse` flushes it.
    #[test]
    fn inverse_unnormalized_does_not_flush() {
        let n = 16;
        let mut handler = FftHandler::new(n);
        let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
        spectrum[3] = Complex::new(f32::INFINITY, 0.0);
        let mut raw = vec![0.0f32; n];
        handler.inverse_unnormalized(&mut spectrum.clone(), &mut raw);
        assert!(raw.iter().any(|sample| !sample.is_finite()));

        let mut flushed = vec![0.0f32; n];
        handler.inverse(&mut spectrum, &mut flushed);
        assert!(flushed.iter().all(|sample| sample.is_finite()));
    }

    // ── Shared plans ─────────────────────────────────────────────────────────

    /// Handlers of the same size reuse one forward and one inverse plan.
    #[test]
    fn same_size_handlers_share_plans() {
        let first = FftHandler::new(96);
        let second = FftHandler::new(96);
        assert!(
            Arc::ptr_eq(&first.fft, &second.fft),
            "forward plan not shared"
        );
        assert!(
            Arc::ptr_eq(&first.ifft, &second.ifft),
            "inverse plan not shared"
        );
    }

    /// Different sizes get their own plans, and each still transforms
    /// correctly.
    #[test]
    fn different_sizes_get_distinct_plans() {
        let mut small = FftHandler::new(32);
        let mut large = FftHandler::new(64);
        assert!(!Arc::ptr_eq(&small.fft, &large.fft));
        for handler in [&mut small, &mut large] {
            let n = handler.size();
            let signal: Vec<f32> = (0..n).map(|i| (i as f32 * 0.4).sin()).collect();
            let mut spectrum = vec![Complex::default(); handler.spectrum_size()];
            handler.forward(&signal, &mut spectrum);
            let mut back = vec![0.0f32; n];
            handler.inverse(&mut spectrum, &mut back);
            for (got, want) in back.iter().zip(&signal) {
                assert!((got - want).abs() < EPSILON, "size {n}: {got} != {want}");
            }
        }
    }

    /// Only the plans are shared: scratch and input buffers stay per handler,
    /// so interleaving two handlers gives the same results as using one.
    #[test]
    fn shared_plans_keep_per_handler_state() {
        let n = 128;
        let mut first = FftHandler::new(n);
        let mut second = FftHandler::new(n);
        let signal_a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13).sin()).collect();
        let signal_b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.71).cos()).collect();

        let mut spec_a = vec![Complex::default(); n / 2 + 1];
        let mut spec_b = vec![Complex::default(); n / 2 + 1];
        first.forward(&signal_a, &mut spec_a);
        second.forward(&signal_b, &mut spec_b);

        let mut alone = FftHandler::new(n);
        let mut expect_a = vec![Complex::default(); n / 2 + 1];
        let mut expect_b = vec![Complex::default(); n / 2 + 1];
        alone.forward(&signal_a, &mut expect_a);
        alone.forward(&signal_b, &mut expect_b);
        assert_eq!(spec_a, expect_a);
        assert_eq!(spec_b, expect_b);
    }

    /// Handlers built concurrently on several threads all end up with the
    /// same cached plan (the cache lock serialises planning).
    #[test]
    fn concurrent_construction_shares_one_plan() {
        let handlers: Vec<FftHandler> = std::thread::scope(|scope| {
            let spawned: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| FftHandler::new(1536)))
                .collect();
            spawned
                .into_iter()
                .map(|handle| handle.join().expect("builder thread"))
                .collect()
        });
        for handler in &handlers[1..] {
            assert!(Arc::ptr_eq(&handlers[0].fft, &handler.fft));
            assert!(Arc::ptr_eq(&handlers[0].ifft, &handler.ifft));
        }
    }
}
