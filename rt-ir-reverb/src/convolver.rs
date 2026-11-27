//! Stereo convolution abstraction and a stereo equal-power crossfader.
//!
//! The reverb switches between whole *stereo* impulse responses, so — unlike
//! the cab's per-channel [`MonoConvolver`](rt_ir_plugin_core::MonoConvolver) —
//! it needs a two-in/two-out primitive.  [`StereoConvolve`] unifies the crate's
//! [`StereoConvolver`] (2-channel IR) and [`TrueStereoConvolver`] (4-channel IR
//! with cross-feed), and [`StereoSlotCrossfader`] blends between two of them
//! click-free on top of the Phase-0 [`FadeSlots`] — the same equal-power
//! curve and mid-fade queuing as the mono crossfader.

use rt_fft_convolver::{StereoConvolver, TrueStereoConvolver};
use rt_ir_plugin_core::crossfade::FadeSlots;

/// A two-in/two-out convolver the reverb can render and crossfade.
///
/// Implementors **overwrite** `out_l` / `out_r` with their response to
/// `in_l` / `in_r` (all four slices are `block_size` long).
pub trait StereoConvolve {
    /// Render one stereo block, overwriting the outputs.
    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]);
    /// Clear internal delay state without reallocating.
    fn reset(&mut self);
    /// Block size this convolver was built for.
    fn block_size(&self) -> usize;
}

impl StereoConvolve for StereoConvolver {
    #[inline]
    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        StereoConvolver::process(self, in_l, in_r, out_l, out_r);
    }
    #[inline]
    fn reset(&mut self) {
        StereoConvolver::reset(self);
    }
    #[inline]
    fn block_size(&self) -> usize {
        StereoConvolver::block_size(self)
    }
}

impl StereoConvolve for TrueStereoConvolver {
    #[inline]
    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        TrueStereoConvolver::process(self, in_l, in_r, out_l, out_r);
    }
    #[inline]
    fn reset(&mut self) {
        TrueStereoConvolver::reset(self);
    }
    #[inline]
    fn block_size(&self) -> usize {
        TrueStereoConvolver::block_size(self)
    }
}

/// A prepared reverb IR: either a plain stereo or a true-stereo convolver.
///
/// The controller picks the variant from the IR's channel count (2 → stereo,
/// 4 → true-stereo, 1 → mono duplicated).
///
/// The true-stereo variant is larger (4 partition engines vs 2), but boxing it
/// would add a pointer indirection on every render block; the modest memory
/// overhead of two inline instances (front + back) is the better trade.
#[allow(clippy::large_enum_variant)]
pub enum ReverbConvolver {
    /// 1- or 2-channel IR.
    Stereo(StereoConvolver),
    /// 4-channel true-stereo IR (L→L, L→R, R→L, R→R).
    True(TrueStereoConvolver),
}

impl StereoConvolve for ReverbConvolver {
    #[inline]
    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        match self {
            ReverbConvolver::Stereo(c) => c.process(in_l, in_r, out_l, out_r),
            ReverbConvolver::True(c) => c.process(in_l, in_r, out_l, out_r),
        }
    }
    #[inline]
    fn reset(&mut self) {
        match self {
            ReverbConvolver::Stereo(c) => c.reset(),
            ReverbConvolver::True(c) => c.reset(),
        }
    }
    #[inline]
    fn block_size(&self) -> usize {
        match self {
            ReverbConvolver::Stereo(c) => c.block_size(),
            ReverbConvolver::True(c) => c.block_size(),
        }
    }
}

/// Click-free switcher between two [`StereoConvolve`]rs with a per-fade
/// duration.  Longer fades than the cab (reverb tails need it).
///
/// [`FadeSlots`] owns the engines and the fade gains; this type renders both
/// sides into pre-allocated scratch and blends them.
pub struct StereoSlotCrossfader<T: StereoConvolve> {
    slots: FadeSlots<T>,
    block_size: usize,
    // Per-side scratch for the two engines during a fade.
    fl: Vec<f32>,
    fr: Vec<f32>,
    bl: Vec<f32>,
    br: Vec<f32>,
}

impl<T: StereoConvolve> StereoSlotCrossfader<T> {
    /// Create a crossfader with `front` as the initial audible convolver.
    ///
    /// **Allocates** the scratch buffers — call off the audio thread.
    pub fn new(front: T) -> Self {
        let block_size = front.block_size();
        assert!(block_size > 0, "convolver block_size must be > 0");
        Self {
            slots: FadeSlots::new(front),
            block_size,
            fl: vec![0.0; block_size],
            fr: vec![0.0; block_size],
            bl: vec![0.0; block_size],
            br: vec![0.0; block_size],
        }
    }

    /// Whether a fade is currently in progress.
    #[inline]
    pub fn is_fading(&self) -> bool {
        self.slots.is_fading()
    }

    /// Whether a switch is queued behind the running fade.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.slots.has_pending()
    }

    /// Start fading to `new` over `duration_samples`, returning a convolver
    /// that is no longer needed, for off-thread disposal.  `0` = instant
    /// swap.  During a fade, `new` is queued and fades in when it ends.
    ///
    /// A `new` built for another block size is refused: returned unused while
    /// the current IR keeps playing (see
    /// [`try_start_fade`](Self::try_start_fade)) — a panic would abort the
    /// host.
    ///
    /// **Real-time safe** — moves convolvers, never allocates or panics in
    /// release builds.
    ///
    /// # Panics
    ///
    /// In debug builds only, on a block-size mismatch (to surface the bug).
    pub fn start_fade(&mut self, new: T, duration_samples: usize) -> Option<T> {
        debug_assert_eq!(
            new.block_size(),
            self.block_size,
            "start_fade: block_size mismatch"
        );
        self.try_start_fade(new, duration_samples)
            .unwrap_or_else(Some)
    }

    /// [`start_fade`](Self::start_fade) that reports a block-size mismatch
    /// as `Err(new)` instead of asserting.  Nothing changes on refusal.
    ///
    /// **Real-time safe** — never panics.
    pub fn try_start_fade(&mut self, new: T, duration_samples: usize) -> Result<Option<T>, T> {
        if new.block_size() != self.block_size {
            return Err(new);
        }
        Ok(self.slots.start_fade(new, duration_samples))
    }

    /// Settle on the newest requested convolver (no fade) and clear the
    /// engines' state.  **Real-time safe.**
    pub fn reset(&mut self) {
        self.slots.reset(T::reset);
    }

    /// Render one stereo block, blending during a fade.  **Real-time safe.**
    pub fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let Some((front, back)) = self.slots.fading_pair_mut() else {
            self.slots.front_mut().process(in_l, in_r, out_l, out_r);
            return;
        };

        let (fl, fr, bl, br) = (&mut self.fl, &mut self.fr, &mut self.bl, &mut self.br);
        front.process(in_l, in_r, fl, fr);
        back.process(in_l, in_r, bl, br);

        let n = out_l.len();
        let blended = self.slots.blend(n, |i, front_gain, back_gain| {
            out_l[i] = front_gain * fl[i] + back_gain * bl[i];
            out_r[i] = front_gain * fr[i] + back_gain * br[i];
        });
        // Past completion: fully the incoming (back) convolver.
        out_l[blended..n].copy_from_slice(&bl[blended..n]);
        out_r[blended..n].copy_from_slice(&br[blended..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    const BLOCK: usize = 8;
    const EPS: f32 = 1e-4;

    /// A test double that emits constants (ignores input) so blended output is
    /// a pure function of the fade gains.
    struct ConstStereo {
        vl: f32,
        vr: f32,
        block_size: usize,
    }

    impl StereoConvolve for ConstStereo {
        fn process(&mut self, _l: &[f32], _r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
            out_l.fill(self.vl);
            out_r.fill(self.vr);
        }
        fn reset(&mut self) {}
        fn block_size(&self) -> usize {
            self.block_size
        }
    }

    fn c(vl: f32, vr: f32) -> ConstStereo {
        ConstStereo {
            vl,
            vr,
            block_size: BLOCK,
        }
    }

    #[test]
    fn idle_renders_front_only() {
        let mut xf = StereoSlotCrossfader::new(c(0.5, -0.5));
        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);
        assert!(l.iter().all(|&x| (x - 0.5).abs() < EPS));
        assert!(r.iter().all(|&x| (x + 0.5).abs() < EPS));
    }

    #[test]
    fn instant_swap_replaces_front() {
        let mut xf = StereoSlotCrossfader::new(c(1.0, 1.0));
        assert!(xf.start_fade(c(2.0, 3.0), 0).is_none());
        assert!(!xf.is_fading());
        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);
        assert!((l[0] - 2.0).abs() < EPS);
        assert!((r[0] - 3.0).abs() < EPS);
    }

    #[test]
    fn fade_follows_equal_power_curve_per_channel() {
        let mut xf = StereoSlotCrossfader::new(c(1.0, 1.0));
        xf.start_fade(c(3.0, 5.0), BLOCK);
        assert!(xf.is_fading());

        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);

        let step = FRAC_PI_2 / BLOCK as f32;
        for n in 0..BLOCK {
            let (cos, sin) = ((n as f32 * step).cos(), (n as f32 * step).sin());
            assert!((l[n] - (cos * 1.0 + sin * 3.0)).abs() < EPS, "L[{n}]");
            assert!((r[n] - (cos * 1.0 + sin * 5.0)).abs() < EPS, "R[{n}]");
        }
        assert!(!xf.is_fading(), "single-block fade completes");
    }

    /// A switch halfway through a fade is queued, not collapsed: both
    /// channels stay continuous and land on the newest IR.  Halfway through
    /// (3, −3) → (−3, 3) both sides sit at 0; collapsing jumped them to ±3.
    #[test]
    fn switch_mid_fade_is_continuous_on_both_channels() {
        let duration = BLOCK * 4;
        let mut xf = StereoSlotCrossfader::new(c(3.0, -3.0));
        xf.start_fade(c(-3.0, 3.0), duration);

        let (mut left, mut right) = (Vec::new(), Vec::new());
        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        for index in 0..16 {
            if index == 2 {
                assert!(xf.start_fade(c(1.0, 2.0), duration).is_none());
                assert!(xf.has_pending());
            }
            xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);
            left.extend_from_slice(&l);
            right.extend_from_slice(&r);
        }

        // Equal-power slope bound for a level spread of 6 between engines.
        let bound = 6.0 * FRAC_PI_2 / duration as f32 + EPS;
        for channel in [&left, &right] {
            let step = channel
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f32::max);
            assert!(step <= bound, "jump of {step} > slope bound {bound}");
        }
        assert_eq!((*left.last().unwrap(), *right.last().unwrap()), (1.0, 2.0));
        assert!(!xf.is_fading());
    }

    /// A convolver built for another block size is handed back unused and the
    /// current IR keeps playing.
    #[test]
    fn mismatched_block_size_is_refused_not_panicking() {
        let mut xf = StereoSlotCrossfader::new(c(1.0, 1.0));
        let wrong = ConstStereo {
            vl: 9.0,
            vr: 9.0,
            block_size: BLOCK * 2,
        };
        let refused = xf.try_start_fade(wrong, BLOCK);
        assert_eq!(refused.err().map(|engine| engine.vl), Some(9.0));
        assert!(!xf.is_fading());

        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);
        assert_eq!((l[0], r[0]), (1.0, 1.0));
    }

    /// Debug builds still flag the mismatch loudly.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "block_size mismatch")]
    fn mismatched_block_size_asserts_in_debug() {
        let mut xf = StereoSlotCrossfader::new(c(1.0, 1.0));
        let wrong = ConstStereo {
            vl: 2.0,
            vr: 2.0,
            block_size: BLOCK * 2,
        };
        let _ = xf.start_fade(wrong, BLOCK);
    }

    /// `reset` settles on the newest request instead of the outgoing IR.
    #[test]
    fn reset_settles_on_newest_request() {
        let mut xf = StereoSlotCrossfader::new(c(1.0, 1.0));
        xf.start_fade(c(2.0, 2.0), BLOCK * 4);
        xf.start_fade(c(3.0, 4.0), BLOCK * 4);
        xf.reset();
        assert!(!xf.is_fading() && !xf.has_pending());
        let (mut l, mut r) = (vec![0.0; BLOCK], vec![0.0; BLOCK]);
        xf.process(&[0.0; BLOCK], &[0.0; BLOCK], &mut l, &mut r);
        assert_eq!((l[0], r[0]), (3.0, 4.0));
    }
}
