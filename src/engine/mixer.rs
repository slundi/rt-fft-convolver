//! Gain staging and dry/wet mixing for convolution signal paths.
//!
//! # Normalization
//!
//! Convolving a signal with a long reverb IR accumulates a large amount of
//! energy in the output — a 2-second cab IR at 48 kHz is ~96 000 taps, and
//! their combined contribution can push the output well above 0 dBFS.
//!
//! [`Mixer`] computes a **normalization gain** from the IR at construction
//! time using the reciprocal of its L2-norm (energy):
//!
//! ```text
//! ir_gain = 1 / sqrt( Σ h[n]² )
//! ```
//!
//! This ensures that a unit-energy input signal convolved with the normalized
//! IR produces a unit-energy output, preventing systematic level inflation.
//! If the IR is silent (all zeros) the gain defaults to 1.0 to avoid
//! a division-by-zero.
//!
//! The gain is capped at [`MAX_IR_GAIN_DB`] (+24 dB).  An almost-silent IR
//! (energy `1e-12`) would otherwise get `1e6` — **+120 dB** — on its wet path:
//! a danger to ears and monitors, from a user-supplied file.
//!
//! ## Multi-channel IRs
//!
//! A stereo (or multi-mic) IR must get **one** gain for all its channels:
//! normalizing each channel separately would rebalance L/R and destroy the
//! captured stereo image.  [`normalization_gain`] uses the *mean* channel
//! energy,
//!
//! ```text
//! ir_gain = 1 / sqrt( (1/C) · Σ_c Σ_n h_c[n]² )
//! ```
//!
//! so a stereo IR with two identical channels gets exactly the mono gain
//! (a plain sum over channels would make it 3 dB quieter than the same IR
//! in mono), and channel ratios are preserved exactly.
//!
//! # Dry / Wet
//!
//! The `dry_wet` parameter (0.0 = fully dry, 1.0 = fully wet) uses an
//! **equal-power crossfade** so that the perceived loudness stays constant
//! as the knob is swept:
//!
//! ```text
//! θ          = dry_wet × π/2
//! dry_gain   = cos(θ)              ← 1 → 0 as wet increases
//! wet_gain   = sin(θ) × ir_gain   ← 0 → ir_gain as wet increases
//! ```
//!
//! `ir_gain` is folded into `wet_gain` at `set_dry_wet` time so that
//! [`process`] needs only two multiplies per sample — no branches.
//!
//! [`process`]: Mixer::process

use crate::utils::gain::db_to_linear;

/// Upper bound on the normalization gain, in dB.  Normalization is meant to
/// level typical IRs, not to boost a near-silent file by 100 dB.
pub const MAX_IR_GAIN_DB: f32 = 24.0;

/// One normalization gain shared by all channels of an IR:
/// `1 / sqrt(mean channel energy)`, capped at [`MAX_IR_GAIN_DB`].
///
/// For a single channel this is `1 / ‖ir‖₂`, the gain [`Mixer`] uses.
/// Applying the same gain to every channel keeps their balance (see the
/// module docs).  Returns `1.0` for no channels or an all-silent IR.
///
/// **Not real-time** — reads every tap; call when preparing an IR.
pub fn normalization_gain<'a>(channels: impl IntoIterator<Item = &'a [f32]>) -> f32 {
    let (energy_sum, channel_count) = channels.into_iter().fold((0.0f32, 0usize), |acc, ir| {
        let energy: f32 = ir.iter().map(|&x| x * x).sum();
        (acc.0 + energy, acc.1 + 1)
    });
    if channel_count == 0 || energy_sum <= 0.0 {
        return 1.0;
    }
    let mean_energy = energy_sum / channel_count as f32;
    // Cap the boost so a near-silent IR cannot add +100 dB.
    (1.0 / mean_energy.sqrt()).min(db_to_linear(MAX_IR_GAIN_DB))
}

/// Gain staging and dry/wet mixer for a convolution signal path.
///
/// Instantiate once on a **non-real-time** thread, then call [`process`] from
/// the audio render thread for every block.
///
/// ```text
/// output[n] = dry[n] × dry_gain + wet[n] × wet_gain
/// ```
///
/// where:
/// - `dry_gain = cos(dry_wet × π/2)`
/// - `wet_gain = sin(dry_wet × π/2) × ir_gain`
/// - `ir_gain  = min(1 / ‖ir‖₂, +24 dB)` (see [`MAX_IR_GAIN_DB`])
///
/// [`process`]: Mixer::process
pub struct Mixer {
    /// Reciprocal of the IR's L2-norm (capped at [`MAX_IR_GAIN_DB`]),
    /// computed once at construction.
    ir_gain: f32,

    /// Equal-power dry coefficient: `cos(dry_wet × π/2)`.
    dry_gain: f32,

    /// Equal-power wet coefficient already folded with `ir_gain`:
    /// `sin(dry_wet × π/2) × ir_gain`.
    wet_gain: f32,
}

impl Mixer {
    /// Create a mixer from an IR and an initial dry/wet setting.
    ///
    /// `ir` is the **full** impulse response used to derive the normalization
    /// gain.  Pass `&[]` or a silent IR to skip normalization (gain = 1.0).
    ///
    /// `dry_wet` is clamped to `0.0..=1.0`.
    ///
    /// **Allocates** — call from a non-real-time thread.
    pub fn new(ir: &[f32], dry_wet: f32) -> Self {
        // 1 / ‖ir‖₂, capped; 1.0 for a silent / empty IR.
        let ir_gain = normalization_gain([ir]);

        let mut m = Self {
            ir_gain,
            dry_gain: 1.0,
            wet_gain: 0.0,
        };
        m.set_dry_wet(dry_wet);
        m
    }

    /// Update the dry/wet ratio without reallocating.
    ///
    /// `dry_wet` is clamped to `0.0..=1.0`.
    ///
    /// **Real-time safe** — no allocation.
    pub fn set_dry_wet(&mut self, dry_wet: f32) {
        // Map [0, 1] → [0, π/2] for the equal-power crossfade.
        let theta = dry_wet.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
        self.dry_gain = theta.cos();
        // Fold ir_gain into wet_gain so process() avoids an extra multiply.
        self.wet_gain = theta.sin() * self.ir_gain;
    }

    /// The normalization gain derived from the IR's L2-norm (`1 / ‖ir‖₂`),
    /// capped at [`MAX_IR_GAIN_DB`].
    ///
    /// This is `1.0` when the IR is silent or empty.
    #[inline]
    pub fn ir_gain(&self) -> f32 {
        self.ir_gain
    }

    /// The current equal-power dry coefficient (`cos(dry_wet × π/2)`).
    #[inline]
    pub fn dry_gain(&self) -> f32 {
        self.dry_gain
    }

    /// The current equal-power wet coefficient already scaled by `ir_gain`
    /// (`sin(dry_wet × π/2) × ir_gain`).
    #[inline]
    pub fn wet_gain(&self) -> f32 {
        self.wet_gain
    }

    /// Mix `dry` and `wet` into `output`.
    ///
    /// ```text
    /// output[n] = dry[n] × dry_gain + wet[n] × wet_gain
    /// ```
    ///
    /// All three slices must have the same length.  In release builds a
    /// length mismatch is handled deterministically — samples up to
    /// `min(dry.len(), wet.len(), output.len())` are processed and any
    /// trailing `output` samples are left untouched.  In debug builds a
    /// mismatch panics via the assertions below.
    ///
    /// **Real-time safe** — no allocation, no locking, no panics in release
    /// builds.
    pub fn process(&self, dry: &[f32], wet: &[f32], output: &mut [f32]) {
        debug_assert_eq!(dry.len(), wet.len(), "dry and wet length mismatch");
        debug_assert_eq!(dry.len(), output.len(), "dry and output length mismatch");

        // Take the minimum length explicitly so slicing is deterministic and
        // the compiler can hoist bounds checks out of the inner loop.
        let n = dry.len().min(wet.len()).min(output.len());
        let dry = &dry[..n];
        let wet = &wet[..n];
        let output = &mut output[..n];

        for ((&d, &w), y) in dry.iter().zip(wet.iter()).zip(output.iter_mut()) {
            *y = d * self.dry_gain + w * self.wet_gain;
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f32 = 1e-6;

    fn assert_approx(label: &str, got: f32, expected: f32) {
        assert!(
            (got - expected).abs() < EPSILON,
            "{label}: expected {expected}, got {got}"
        );
    }

    // ── Shared multi-channel normalization gain ───────────────────────────────

    /// One channel: exactly the gain `Mixer` derives.
    #[test]
    fn single_channel_gain_matches_mixer() {
        let ir = [0.3f32, -0.7, 0.2, 0.05];
        assert_eq!(
            normalization_gain([&ir[..]]),
            Mixer::new(&ir, 1.0).ir_gain()
        );
    }

    /// Two identical channels normalize like the mono IR (mean energy, not a
    /// sum that would make the stereo version 3 dB quieter).
    #[test]
    fn identical_channels_get_the_mono_gain() {
        let ir = [0.5f32, 0.25, -0.125];
        assert_approx(
            "stereo vs mono",
            normalization_gain([&ir[..], &ir[..]]),
            normalization_gain([&ir[..]]),
        );
    }

    /// Unequal channels: `1 / sqrt(mean energy)` — L = 1, R = 3 → 1/√5.
    #[test]
    fn unequal_channels_use_mean_energy() {
        let left = [1.0f32, 0.0];
        let right = [3.0f32, 0.0];
        assert_approx(
            "1/sqrt(5)",
            normalization_gain([&left[..], &right[..]]),
            1.0 / 5.0f32.sqrt(),
        );
    }

    #[test]
    fn no_channels_or_silence_gives_unity() {
        assert_eq!(normalization_gain(std::iter::empty::<&[f32]>()), 1.0);
        let silent = [0.0f32; 8];
        assert_eq!(normalization_gain([&silent[..], &silent[..]]), 1.0);
    }

    #[test]
    fn shared_gain_is_capped() {
        let quiet = [1e-6f32; 4];
        assert_approx(
            "cap",
            normalization_gain([&quiet[..], &quiet[..]]),
            db_to_linear(MAX_IR_GAIN_DB),
        );
    }

    // ── Normalization gain ────────────────────────────────────────────────────

    /// A unit-impulse IR has L2-norm = 1, so ir_gain must equal 1.0.
    #[test]
    fn unit_impulse_ir_has_gain_one() {
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let m = Mixer::new(&ir, 0.0);
        assert_approx("ir_gain", m.ir_gain(), 1.0);
    }

    /// An IR of [2, 0, 0, 0] has L2-norm = 2, so ir_gain must equal 0.5.
    #[test]
    fn gain_two_ir_has_ir_gain_half() {
        let ir = [2.0f32, 0.0, 0.0, 0.0];
        let m = Mixer::new(&ir, 0.0);
        assert_approx("ir_gain", m.ir_gain(), 0.5);
    }

    /// Silent IR must not produce NaN or Inf — ir_gain defaults to 1.0.
    #[test]
    fn silent_ir_gives_gain_one() {
        let m = Mixer::new(&[0.0f32; 8], 0.5);
        assert_approx("ir_gain", m.ir_gain(), 1.0);
        assert!(m.dry_gain().is_finite());
        assert!(m.wet_gain().is_finite());
    }

    /// Empty IR slice also defaults to ir_gain = 1.0.
    #[test]
    fn empty_ir_gives_gain_one() {
        let m = Mixer::new(&[], 0.0);
        assert_approx("ir_gain", m.ir_gain(), 1.0);
    }

    /// A near-silent IR (energy 1e-12, which would get 1e6 = +120 dB) is
    /// capped at +24 dB — and so is the wet coefficient derived from it.
    #[test]
    fn near_silent_ir_gain_is_capped() {
        let cap = crate::db_to_linear(MAX_IR_GAIN_DB);
        let m = Mixer::new(&[1e-6f32], 1.0);
        assert_approx("ir_gain", m.ir_gain(), cap);
        assert_approx("wet_gain", m.wet_gain(), cap);
        assert!(
            (cap - 15.848_932).abs() < 1e-3,
            "+24 dB ≈ ×15.85, got {cap}"
        );
    }

    /// Gains just under the cap are left alone (−23 dB IR → +23 dB gain).
    #[test]
    fn gain_below_cap_is_unchanged() {
        let quiet = crate::db_to_linear(-23.0);
        let m = Mixer::new(&[quiet], 1.0);
        assert_approx("ir_gain", m.ir_gain(), 1.0 / quiet);
    }

    // ── Equal-power crossfade ─────────────────────────────────────────────────

    /// At dry_wet = 0.0 the output must be fully dry (dry_gain = 1, wet_gain = 0).
    #[test]
    fn fully_dry_passes_dry_only() {
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let m = Mixer::new(&ir, 0.0);
        assert_approx("dry_gain", m.dry_gain(), 1.0);
        assert_approx("wet_gain", m.wet_gain(), 0.0);

        let dry = [1.0f32, 2.0, 3.0, 4.0];
        let wet = [9.0f32; 4];
        let mut out = [0.0f32; 4];
        m.process(&dry, &wet, &mut out);
        for (&d, &y) in dry.iter().zip(out.iter()) {
            assert_approx("out", y, d);
        }
    }

    /// At dry_wet = 1.0 the output must be fully wet (dry_gain = 0).
    #[test]
    fn fully_wet_passes_wet_only() {
        // Unit-impulse IR → ir_gain = 1.0.
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let m = Mixer::new(&ir, 1.0);
        assert_approx("dry_gain", m.dry_gain(), 0.0);
        // wet_gain = sin(π/2) × 1.0 = 1.0
        assert_approx("wet_gain", m.wet_gain(), 1.0);

        let dry = [9.0f32; 4];
        let wet = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = [0.0f32; 4];
        m.process(&dry, &wet, &mut out);
        for (&w, &y) in wet.iter().zip(out.iter()) {
            assert_approx("out", y, w);
        }
    }

    /// At dry_wet = 0.5 the equal-power invariant must hold:
    /// dry_gain² + (wet_gain/ir_gain)² ≈ 1.0.
    #[test]
    fn equal_power_invariant_at_half() {
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let m = Mixer::new(&ir, 0.5);
        // Recover the raw sin component by dividing out ir_gain.
        let sin_part = m.wet_gain() / m.ir_gain();
        let power_sum = m.dry_gain().powi(2) + sin_part.powi(2);
        assert!(
            (power_sum - 1.0).abs() < 1e-6,
            "equal-power invariant violated: {power_sum}"
        );
    }

    /// `set_dry_wet` must update coefficients correctly.
    #[test]
    fn set_dry_wet_updates_gains() {
        let ir = [1.0f32, 0.0, 0.0, 0.0];
        let mut m = Mixer::new(&ir, 0.0);
        assert_approx("dry_gain before", m.dry_gain(), 1.0);

        m.set_dry_wet(1.0);
        assert_approx("dry_gain after", m.dry_gain(), 0.0);
        assert_approx("wet_gain after", m.wet_gain(), 1.0);
    }

    /// Values outside 0..=1 must be clamped, not panic or wrap.
    #[test]
    fn set_dry_wet_clamps_out_of_range() {
        let ir = [1.0f32];
        let mut m = Mixer::new(&ir, 2.0); // clamped to 1.0
        assert_approx("clamped high: dry_gain", m.dry_gain(), 0.0);

        m.set_dry_wet(-0.5); // clamped to 0.0
        assert_approx("clamped low: dry_gain", m.dry_gain(), 1.0);
        assert_approx("clamped low: wet_gain", m.wet_gain(), 0.0);
    }

    // ── process() ────────────────────────────────────────────────────────────

    /// With ir_gain=0.5 and fully wet, the output must be wet × 0.5.
    #[test]
    fn ir_normalization_scales_wet_output() {
        // IR = [2, 0] → L2-norm = 2 → ir_gain = 0.5.
        let ir = [2.0f32, 0.0];
        let m = Mixer::new(&ir, 1.0); // fully wet

        let dry = [0.0f32; 4];
        let wet = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        m.process(&dry, &wet, &mut out);
        for &y in &out {
            assert_approx("out", y, 0.5);
        }
    }

    /// process() must overwrite (not accumulate into) the output slice.
    #[test]
    fn process_overwrites_output() {
        let m = Mixer::new(&[1.0f32], 0.0); // fully dry, ir_gain=1
        let dry = [3.0f32; 4];
        let wet = [0.0f32; 4];
        let mut out = [99.0f32; 4]; // non-zero sentinel
        m.process(&dry, &wet, &mut out);
        for &y in &out {
            assert_approx("out", y, 3.0);
        }
    }

    /// In release builds (or when debug asserts are compiled out), mismatched
    /// lengths must process `min(len)` samples and leave the tail untouched.
    /// We exercise the release-behavior branch directly by comparing shorter
    /// input slices against a longer output buffer.
    #[test]
    fn process_shorter_input_leaves_tail_untouched() {
        let m = Mixer::new(&[1.0f32], 0.0); // fully dry, ir_gain=1
        let dry = [1.0f32, 2.0]; // shorter
        let wet = [0.0f32, 0.0];
        let mut out = [99.0f32; 5]; // longer sentinel

        // NOTE: this call would trip a debug_assert_eq in debug builds.  It is
        // intentionally invoked here for the release-semantics contract — we
        // skip the panic in debug and only verify determinism in release.
        if !cfg!(debug_assertions) {
            m.process(&dry, &wet, &mut out);
            assert_approx("out[0]", out[0], 1.0);
            assert_approx("out[1]", out[1], 2.0);
            // Samples past min(len) must be untouched.
            for (i, &y) in out.iter().enumerate().skip(2) {
                assert_approx(&format!("out[{i}]"), y, 99.0);
            }
        }
    }
}
