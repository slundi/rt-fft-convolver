//! [`SlotCrossfader`] — click-free IR switching with a **per-fade** duration.
//!
//! # Relation to the core library's `CrossfadingConvolver`
//!
//! `rt_fft_convolver::CrossfadingConvolver` bakes the fade length in at
//! construction.  The plugins expose a live `Crossfade Time` parameter (5-200 ms
//! for the cab, up to 500 ms for reverb tails), so we need the fade length
//! supplied *per switch*.  `SlotCrossfader` does exactly that and, being
//! generic over a [`MonoConvolver`], works with any engine — `HybridConvolver`
//! for the zero-latency cab, `UniformPartitionEngine` for a reverb channel.
//!
//! # Equal-power blend without a lookup table
//!
//! Because the duration is not known ahead of time we cannot pre-compute a
//! gain table (as `CrossfadingConvolver` does).  Instead we advance the fade
//! angle `θ: 0 → π/2` with a **rotation recurrence**, which needs only one
//! multiply-add pair per sample in the render loop — no `sin`/`cos` and no
//! allocation inside `process()`:
//!
//! ```text
//! step    = (π/2) / duration          (computed once, off the audio thread)
//! cos_d   = cos(step),  sin_d = sin(step)
//! (c, s)  starts at (1, 0) = (cos 0, sin 0)
//! gain    front = c,  back = s         (c² + s² = 1  → equal power)
//! rotate  c' = c·cos_d − s·sin_d
//!         s' = s·cos_d + c·sin_d       ((c, s) = (cos θ, sin θ) after n steps)
//! ```
//!
//! `front` fades `1 → 0` while `back` fades `0 → 1`; their squared gains sum to
//! one, so a switch between two uncorrelated IRs holds perceived loudness flat.
//!
//! # Switching again mid-fade
//!
//! Only two engines are rendered at once, so a switch that arrives while a
//! fade is running cannot start its own fade without dropping one of the two
//! audible engines — an instant jump in level (rapid Program Changes would
//! click).  Instead [`FadeSlots`] **queues** it: the running fade completes
//! from the gains it is at, then the queued engine fades in from the
//! now-audible one.  A newer request replaces a queued one (which was never
//! heard), so a burst of switches costs at most one extra fade of latency and
//! lands on the last request.
//!
//! [`FadeSlots`] holds this engine bookkeeping independently of how engines
//! render, so the mono [`SlotCrossfader`] here and the reverb's stereo
//! crossfader share it.
//!
//! # Real-time safety
//!
//! [`SlotCrossfader::start_fade`] takes a *prebuilt* convolver by value and
//! returns a displaced one (if any) for the caller to drop off-thread — it
//! never allocates or frees.  [`SlotCrossfader::process`] renders into
//! pre-allocated scratch buffers.  Both are safe to call from the audio thread;
//! only *building* the incoming convolver (done by the worker) allocates.

use std::f32::consts::FRAC_PI_2;

use rt_fft_convolver::{HybridConvolver, UniformPartitionEngine};

/// A single-channel convolver `SlotCrossfader` can blend.
///
/// Implementors render one block, **overwriting** `output` with their response
/// to `input`.  Both slices have the same length, at most `block_size`;
/// [`SlotCrossfader::process`] passes the caller's length straight through.
/// Engines that can only run whole blocks (`UniformPartitionEngine`) must be
/// driven with exactly `block_size` samples.
pub trait MonoConvolver {
    /// Render one block, overwriting `output` with the convolution of `input`.
    fn process_block(&mut self, input: &[f32], output: &mut [f32]);
    /// Clear internal state (delay lines) without reallocating.
    fn reset(&mut self);
    /// Block size this convolver was built for.
    fn block_size(&self) -> usize;
}

// `HybridConvolver::process_any` overwrites its output and accepts any length
// with zero latency — so the cab can render host-sized blocks directly.
impl MonoConvolver for HybridConvolver {
    #[inline]
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        self.process_any(input, output);
    }
    #[inline]
    fn reset(&mut self) {
        HybridConvolver::reset(self);
    }
    #[inline]
    fn block_size(&self) -> usize {
        HybridConvolver::block_size(self)
    }
}

// `UniformPartitionEngine::process` *accumulates* into its output, so we clear
// the buffer first to honour the "overwrite" contract of `MonoConvolver`.
impl MonoConvolver for UniformPartitionEngine {
    #[inline]
    fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        output.fill(0.0);
        self.process(input, output);
    }
    #[inline]
    fn reset(&mut self) {
        UniformPartitionEngine::reset(self);
    }
    #[inline]
    fn block_size(&self) -> usize {
        UniformPartitionEngine::block_size(self)
    }
}

/// Convert a crossfade time in milliseconds to a sample count at `sample_rate`.
///
/// The plugin's `Crossfade Time` parameter is in ms; the audio thread wants
/// samples.  Rounds to nearest.
#[inline]
pub fn ms_to_samples(ms: f32, sample_rate: u32) -> usize {
    ((ms.max(0.0) * sample_rate as f32) / 1000.0).round() as usize
}

/// State of an in-flight equal-power fade (see the module docs).
struct Fade {
    /// Current `cos θ` — the front (outgoing) gain.
    c: f32,
    /// Current `sin θ` — the back (incoming) gain.
    s: f32,
    /// `cos(step)`, the per-sample rotation cosine.
    cos_d: f32,
    /// `sin(step)`, the per-sample rotation sine.
    sin_d: f32,
    /// Samples of blend left before the fade completes.
    remaining: usize,
}

impl Fade {
    /// A fade starting at `θ = 0` that reaches `π/2` after `duration` samples.
    fn new(duration: usize) -> Self {
        let step = FRAC_PI_2 / duration as f32;
        Self {
            c: 1.0,
            s: 0.0,
            cos_d: step.cos(),
            sin_d: step.sin(),
            remaining: duration,
        }
    }

    /// Rotate `(c, s)` by one step: `(cos θ, sin θ) → (cos θ+step, sin θ+step)`.
    #[inline]
    fn rotate(&mut self) {
        let next_c = self.c * self.cos_d - self.s * self.sin_d;
        let next_s = self.s * self.cos_d + self.c * self.sin_d;
        self.c = next_c;
        self.s = next_s;
    }
}

/// Engine bookkeeping of a two-engine equal-power crossfader, independent of
/// how the engines render (mono, stereo, …).
///
/// - `front` is audible (the outgoing side during a fade).
/// - `back` is the incoming side of a fade, or — once idle — the retired
///   engine, kept so the next [`start_fade`](Self::start_fade) hands it back.
/// - `pending` is a switch requested mid-fade, started when the fade ends.
/// - `spare` parks the engine retired when a pending fade starts (inside
///   [`blend`](Self::blend), which cannot return it); the next mid-fade
///   `start_fade` hands it back.
///
/// Nothing is ever dropped here: every displaced engine leaves through a
/// `start_fade` return value, and at most two idle engines are held.
pub struct FadeSlots<T> {
    front: T,
    back: Option<T>,
    /// Queued engine and its fade duration in samples.
    pending: Option<(T, usize)>,
    spare: Option<T>,
    fade: Option<Fade>,
}

impl<T> FadeSlots<T> {
    /// Slots with `front` audible and nothing else held.
    pub fn new(front: T) -> Self {
        Self {
            front,
            back: None,
            pending: None,
            spare: None,
            fade: None,
        }
    }

    /// Whether a fade is in progress.
    #[inline]
    pub fn is_fading(&self) -> bool {
        self.fade.is_some()
    }

    /// Samples remaining in the active fade, or `None` if not fading.
    #[inline]
    pub fn fade_remaining(&self) -> Option<usize> {
        self.fade.as_ref().map(|fade| fade.remaining)
    }

    /// Whether a switch is queued behind the running fade.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// The audible engine (outgoing side during a fade).
    #[inline]
    pub fn front_mut(&mut self) -> &mut T {
        &mut self.front
    }

    /// `(outgoing, incoming)` engines while a fade runs, `None` when idle.
    #[inline]
    pub fn fading_pair_mut(&mut self) -> Option<(&mut T, &mut T)> {
        self.fade.as_ref()?;
        Some((&mut self.front, self.back.as_mut()?))
    }

    /// Switch to `new` over `duration_samples` (`0` = instant swap, which may
    /// click), returning an engine the caller must dispose of off-thread.
    ///
    /// When idle, the fade starts now and the previously retired engine is
    /// returned.  During a fade, `new` is queued behind it (see the module
    /// docs) and the engine returned is a replaced queued request or the
    /// parked spare.
    ///
    /// **Real-time safe** — moves engines, never allocates or frees.
    pub fn start_fade(&mut self, new: T, duration_samples: usize) -> Option<T> {
        if self.fade.is_some() {
            return match self.pending.replace((new, duration_samples)) {
                // Never audible: hand it straight back.
                Some((replaced, _)) => Some(replaced),
                None => self.spare.take(),
            };
        }
        self.begin(new, duration_samples)
    }

    /// Walk the fade gains over the next `len` samples, calling
    /// `per_sample(index, front_gain, back_gain)` for each sample still in
    /// the fade.  Returns how many samples were blended; the rest of the
    /// block (`blended..len`) belongs entirely to the incoming engine.
    ///
    /// When the fade completes, the incoming engine becomes `front` and a
    /// pending switch, if any, starts fading in from it.  Call only while
    /// [`is_fading`](Self::is_fading) (returns `0` otherwise).
    ///
    /// **Real-time safe.**
    pub fn blend(&mut self, len: usize, mut per_sample: impl FnMut(usize, f32, f32)) -> usize {
        let Some(fade) = self.fade.as_mut() else {
            return 0;
        };
        let blended = fade.remaining.min(len);
        for index in 0..blended {
            per_sample(index, fade.c, fade.s);
            fade.rotate();
        }
        fade.remaining -= blended;
        if fade.remaining == 0 {
            self.finish_fade();
            self.start_pending();
        }
        blended
    }

    /// Settle on the newest requested engine (finishing the fade and
    /// applying any pending switch instantly), then clear the state of the
    /// engines that render via `reset_engine`.
    ///
    /// **Real-time safe** — no allocation.
    pub fn reset(&mut self, mut reset_engine: impl FnMut(&mut T)) {
        if self.fade.is_some() {
            self.finish_fade();
        }
        if let Some((next, _)) = self.pending.take() {
            debug_assert!(self.spare.is_none(), "pending and spare both held");
            let old_front = std::mem::replace(&mut self.front, next);
            self.spare = self.back.replace(old_front);
        }
        reset_engine(&mut self.front);
        if let Some(back) = self.back.as_mut() {
            reset_engine(back);
        }
    }

    /// Start fading to `new` now (assumes no fade is running).
    fn begin(&mut self, new: T, duration_samples: usize) -> Option<T> {
        if duration_samples == 0 {
            // Instant switch: `new` becomes front; the old front is retired to
            // `back` and whatever `back` held is handed back to the caller.
            let old_front = std::mem::replace(&mut self.front, new);
            return self.back.replace(old_front);
        }
        self.fade = Some(Fade::new(duration_samples));
        // Install the incoming engine; return the previous back occupant.
        self.back.replace(new)
    }

    /// Promote the incoming (`back`) engine to `front`, retaining the old
    /// front in `back`, and clear the fade state.
    fn finish_fade(&mut self) {
        if let Some(incoming) = self.back.take() {
            let old_front = std::mem::replace(&mut self.front, incoming);
            self.back = Some(old_front);
        }
        self.fade = None;
    }

    /// Start the queued switch, if any, from the now-audible engine.
    fn start_pending(&mut self) {
        let Some((next, duration_samples)) = self.pending.take() else {
            return;
        };
        // Queuing emptied `spare` (the request that filled `pending` took it),
        // so the engine just faded out can park there.
        debug_assert!(self.spare.is_none(), "pending and spare both held");
        self.spare = self.back.take();
        let displaced = self.begin(next, duration_samples);
        debug_assert!(displaced.is_none(), "back was emptied above");
    }
}

/// Click-free IR switcher that blends between two convolvers over a
/// per-switch duration.
///
/// [`FadeSlots`] decides which engines are audible and with what gains; this
/// type renders them into pre-allocated scratch and blends.
pub struct SlotCrossfader<T: MonoConvolver> {
    slots: FadeSlots<T>,
    block_size: usize,
    front_buf: Vec<f32>,
    back_buf: Vec<f32>,
}

impl<T: MonoConvolver> SlotCrossfader<T> {
    /// Create a crossfader with `front` as the initial audible convolver.
    ///
    /// **Allocates** the scratch buffers — call off the audio thread.
    pub fn new(front: T) -> Self {
        let block_size = front.block_size();
        assert!(block_size > 0, "convolver block_size must be > 0");
        Self {
            slots: FadeSlots::new(front),
            block_size,
            front_buf: vec![0.0; block_size],
            back_buf: vec![0.0; block_size],
        }
    }

    /// Block size both engines share.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Whether a fade is currently in progress.
    #[inline]
    pub fn is_fading(&self) -> bool {
        self.slots.is_fading()
    }

    /// Samples remaining in the active fade, or `None` if not fading.
    #[inline]
    pub fn fade_remaining(&self) -> Option<usize> {
        self.slots.fade_remaining()
    }

    /// Whether a switch is queued behind the running fade.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.slots.has_pending()
    }

    /// Start fading to `new` over `duration_samples`, returning a convolver
    /// that is no longer needed (so the caller can drop it off-thread).
    ///
    /// - `duration_samples == 0` performs an instant swap (may click).
    /// - If a fade is already running, `new` is queued and fades in when it
    ///   ends — never cutting the running fade (see the module docs).
    ///
    /// A `new` built for another block size is refused: it is returned
    /// unused and the current IR keeps playing (see
    /// [`try_start_fade`](Self::try_start_fade)).  The builders guarantee
    /// matching sizes, so this only guards against a future bug — and a panic
    /// here would abort the host (`panic = "abort"`).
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
    /// as `Err(new)` — handing the refused convolver back — instead of
    /// asserting.  Nothing changes on refusal.
    ///
    /// **Real-time safe** — never panics.
    pub fn try_start_fade(&mut self, new: T, duration_samples: usize) -> Result<Option<T>, T> {
        if new.block_size() != self.block_size {
            return Err(new);
        }
        Ok(self.slots.start_fade(new, duration_samples))
    }

    /// Settle on the newest requested convolver (no fade) and clear the
    /// engines' state.
    ///
    /// **Real-time safe** — no allocation.
    pub fn reset(&mut self) {
        self.slots.reset(T::reset);
    }

    /// Render one block into `output` (overwriting it).
    ///
    /// `input` and `output` share a length of at most [`Self::block_size`]
    /// (passed through to the engines — see [`MonoConvolver`]).  When idle,
    /// only `front` runs.  During a fade both engines run and their outputs
    /// are blended with the equal-power envelope.
    ///
    /// **Real-time safe** — no allocation.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), output.len(), "input/output length mismatch");
        debug_assert!(output.len() <= self.block_size, "block exceeds block_size");
        let n = output.len().min(self.block_size);
        let (input, output) = (&input[..n], &mut output[..n]);

        // Fast path: no fade — render the audible engine straight to output.
        let Some((front, back)) = self.slots.fading_pair_mut() else {
            self.slots.front_mut().process_block(input, output);
            return;
        };

        // Fade active: render both engines into scratch, then blend.
        let (front_buf, back_buf) = (&mut self.front_buf[..n], &mut self.back_buf[..n]);
        front.process_block(input, front_buf);
        back.process_block(input, back_buf);

        let blended = self.slots.blend(n, |index, front_gain, back_gain| {
            output[index] = front_gain * front_buf[index] + back_gain * back_buf[index];
        });
        // Any samples past fade completion belong entirely to the incoming IR.
        output[blended..].copy_from_slice(&back_buf[blended..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f32 = 1e-4;

    /// Test double: ignores its input and emits a constant, so blended output
    /// is a pure function of the fade gains — easy to check against theory.
    struct ConstConvolver {
        value: f32,
        block_size: usize,
        reset_count: usize,
    }

    impl ConstConvolver {
        fn new(value: f32, block_size: usize) -> Self {
            Self {
                value,
                block_size,
                reset_count: 0,
            }
        }
    }

    impl MonoConvolver for ConstConvolver {
        fn process_block(&mut self, _input: &[f32], output: &mut [f32]) {
            output.fill(self.value);
        }
        fn reset(&mut self) {
            self.reset_count += 1;
        }
        fn block_size(&self) -> usize {
            self.block_size
        }
    }

    #[test]
    fn idle_renders_front_only() {
        let mut xf = SlotCrossfader::new(ConstConvolver::new(0.75, 4));
        let mut out = [0.0; 4];
        xf.process(&[0.0; 4], &mut out);
        assert!(!xf.is_fading());
        assert_eq!(out, [0.75; 4]);
    }

    #[test]
    fn instant_swap_replaces_front_without_fading() {
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, 4));
        let displaced = xf.start_fade(ConstConvolver::new(2.0, 4), 0);
        // No previous back → nothing displaced.
        assert!(displaced.is_none());
        assert!(!xf.is_fading());

        let mut out = [0.0; 4];
        xf.process(&[0.0; 4], &mut out);
        assert_eq!(out, [2.0; 4]);
    }

    #[test]
    fn blend_follows_equal_power_curve() {
        // duration == block_size so the whole fade lands in one block.
        let block = 8;
        let front_value = 1.0;
        let back_value = 3.0;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(front_value, block));
        let displaced = xf.start_fade(ConstConvolver::new(back_value, block), block);
        assert!(displaced.is_none());
        assert!(xf.is_fading());
        assert_eq!(xf.fade_remaining(), Some(block));

        let mut out = vec![0.0; block];
        xf.process(&vec![0.0; block], &mut out);

        // Reference: sample n uses θ = n · (π/2 / duration).
        let step = FRAC_PI_2 / block as f32;
        for (n, &got) in out.iter().enumerate() {
            let theta = n as f32 * step;
            let expected = theta.cos() * front_value + theta.sin() * back_value;
            assert!(
                (got - expected).abs() < EPSILON,
                "sample {n}: got {got}, expected {expected}"
            );
        }

        // Fade completed exactly at the block boundary.
        assert!(!xf.is_fading());
    }

    #[test]
    fn gains_stay_equal_power_across_the_fade() {
        // With front == back == 1.0, the blended output equals (cos θ + sin θ);
        // more usefully we verify cos²θ + sin²θ ≈ 1 by reconstructing the pair.
        let block = 16;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(0.0, block), block);

        // back_value 0 → output == cos θ (the front gain) each sample.
        let mut cos_out = vec![0.0; block];
        xf.process(&vec![0.0; block], &mut cos_out);

        // Rebuild with back_value 1, front_value 0 to read the back gain sin θ.
        let mut xf2 = SlotCrossfader::new(ConstConvolver::new(0.0, block));
        xf2.start_fade(ConstConvolver::new(1.0, block), block);
        let mut sin_out = vec![0.0; block];
        xf2.process(&vec![0.0; block], &mut sin_out);

        for n in 0..block {
            let power = cos_out[n] * cos_out[n] + sin_out[n] * sin_out[n];
            assert!(
                (power - 1.0).abs() < 1e-3,
                "sample {n}: power {power} not ~1.0"
            );
        }
    }

    #[test]
    fn fade_spans_multiple_blocks() {
        let block = 8;
        let duration = 20; // 2.5 blocks
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(5.0, block), duration);

        let mut out = vec![0.0; block];
        // Block 1: still fading.
        xf.process(&vec![0.0; block], &mut out);
        assert!(xf.is_fading());
        assert_eq!(xf.fade_remaining(), Some(duration - block));
        // Block 2: still fading.
        xf.process(&vec![0.0; block], &mut out);
        assert!(xf.is_fading());
        assert_eq!(xf.fade_remaining(), Some(duration - 2 * block));
        // Block 3: fade completes mid-block; tail is pure incoming (5.0).
        xf.process(&vec![0.0; block], &mut out);
        assert!(!xf.is_fading());
        assert!((out[block - 1] - 5.0).abs() < EPSILON);

        // Steady state afterwards: the incoming IR is now the front.
        xf.process(&vec![0.0; block], &mut out);
        assert_eq!(out, vec![5.0; block]);
    }

    /// Host blocks shorter than `block_size` (and of varying length) advance
    /// the fade per sample: the result equals rendering full blocks.
    #[test]
    fn fade_over_short_blocks_matches_full_blocks() {
        let block = 8;
        let duration = 20;
        let render = |lengths: &[usize]| -> Vec<f32> {
            let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
            xf.start_fade(ConstConvolver::new(5.0, block), duration);
            let mut collected = Vec::new();
            for &len in lengths {
                let mut out = vec![0.0; len];
                xf.process(&vec![0.0; len], &mut out);
                collected.extend_from_slice(&out);
            }
            collected
        };

        let full = render(&[8, 8, 8, 8]);
        let short = render(&[3, 5, 1, 7, 8, 2, 6]);
        assert_eq!(short.len(), full.len());
        for (index, (got, want)) in short.iter().zip(&full).enumerate() {
            assert!(
                (got - want).abs() < EPSILON,
                "sample {index}: {got} != {want}"
            );
        }
    }

    /// Render `blocks` blocks of `block` samples, calling `before_block`
    /// first, and return the concatenated output.
    fn render(
        xf: &mut SlotCrossfader<ConstConvolver>,
        block: usize,
        blocks: usize,
        mut before_block: impl FnMut(usize, &mut SlotCrossfader<ConstConvolver>),
    ) -> Vec<f32> {
        let mut collected = Vec::with_capacity(block * blocks);
        let mut out = vec![0.0; block];
        for index in 0..blocks {
            before_block(index, xf);
            xf.process(&vec![0.0; block], &mut out);
            collected.extend_from_slice(&out);
        }
        collected
    }

    /// Largest sample-to-sample jump in `signal`.
    fn max_step(signal: &[f32]) -> f32 {
        signal
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0, f32::max)
    }

    /// A second switch halfway through a fade does not jump: the running
    /// fade completes, then the new IR fades in from the audible one.
    ///
    /// With A = 3 and B = −3, halfway (θ = π/4) the blend sits at 0; the old
    /// "collapse" jumped straight to −3.
    #[test]
    fn switch_mid_fade_is_continuous() {
        let block = 8;
        let duration = 32;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(3.0, block));
        xf.start_fade(ConstConvolver::new(-3.0, block), duration);

        let output = render(&mut xf, block, 16, |index, xf| {
            if index == 2 {
                // Halfway through A→B.
                assert!(
                    xf.start_fade(ConstConvolver::new(1.0, block), duration)
                        .is_none()
                );
            }
        });

        // Equal-power slope bound: |dθ| = π/(2·duration) per sample, times the
        // spread between the two engines' levels (6 for A→B, 4 for B→C).
        let bound = 6.0 * FRAC_PI_2 / duration as f32 + EPSILON;
        let step = max_step(&output);
        assert!(step <= bound, "jump of {step} > slope bound {bound}");
        // Both fades ran in full: A→B then B→C, landing on C.
        assert!((output[duration - 1] - (-3.0)).abs() < 0.5);
        assert_eq!(*output.last().unwrap(), 1.0);
        assert!(!xf.is_fading());
    }

    /// A switch mid-fade is queued: the running fade keeps its remaining
    /// count, and the queued fade starts with its own duration when it ends.
    #[test]
    fn switch_mid_fade_waits_for_the_running_fade() {
        let block = 8;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(2.0, block), block * 4);
        let mut out = vec![0.0; block];
        xf.process(&vec![0.0; block], &mut out);

        xf.start_fade(ConstConvolver::new(3.0, block), block * 2);
        assert!(xf.has_pending());
        assert_eq!(
            xf.fade_remaining(),
            Some(block * 3),
            "running fade restarted"
        );

        for _ in 0..3 {
            xf.process(&vec![0.0; block], &mut out);
        }
        // First fade done (its last block still blends, ending near 2.0); the
        // queued one started from the audible IR.
        assert!(!xf.has_pending());
        assert_eq!(xf.fade_remaining(), Some(block * 2));
        assert!((out[block - 1] - 2.0).abs() < 0.1, "{out:?}");

        for _ in 0..3 {
            xf.process(&vec![0.0; block], &mut out);
        }
        assert_eq!(out, vec![3.0; block]);
    }

    /// Rapid switches: each newer request replaces the queued one, which was
    /// never audible and is handed straight back; the last request wins.
    #[test]
    fn newer_request_replaces_queued_one() {
        let block = 8;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(2.0, block), block);
        assert!(
            xf.start_fade(ConstConvolver::new(3.0, block), block)
                .is_none()
        );
        let replaced = xf.start_fade(ConstConvolver::new(4.0, block), block);
        assert_eq!(replaced.map(|engine| engine.value), Some(3.0));

        let output = render(&mut xf, block, 3, |_, _| {});
        assert!(
            output.iter().all(|&sample| sample != 3.0),
            "replaced IR was heard"
        );
        assert_eq!(*output.last().unwrap(), 4.0);
    }

    /// Every engine leaves through a `start_fade` return value — none is
    /// dropped inside the crossfader — and at most two idle ones are held.
    #[test]
    fn retired_engines_are_handed_back_not_dropped() {
        let block = 4;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        let mut out = vec![0.0; block];

        // 1→2 fading, 3 queued; the fade ends and 2→3 starts, parking 1.
        assert!(
            xf.start_fade(ConstConvolver::new(2.0, block), block)
                .is_none()
        );
        assert!(
            xf.start_fade(ConstConvolver::new(3.0, block), block)
                .is_none()
        );
        xf.process(&vec![0.0; block], &mut out);
        assert!(xf.is_fading() && !xf.has_pending());

        // A switch during 2→3 queues 4 and hands back the parked 1.
        let parked = xf.start_fade(ConstConvolver::new(4.0, block), block);
        assert_eq!(parked.map(|engine| engine.value), Some(1.0));

        // 2→3 ends, 3→4 starts and parks 2; 3→4 ends with 3 retired in back.
        for _ in 0..3 {
            xf.process(&vec![0.0; block], &mut out);
        }
        assert!(!xf.is_fading());
        assert_eq!(out, vec![4.0; block]);

        // Idle switch: returns the retired back occupant (3); 2 stays parked.
        let retired = xf.start_fade(ConstConvolver::new(5.0, block), block);
        assert_eq!(retired.map(|engine| engine.value), Some(3.0));
        // Mid-fade switch: hands back the parked 2.
        let parked = xf.start_fade(ConstConvolver::new(6.0, block), block);
        assert_eq!(parked.map(|engine| engine.value), Some(2.0));
    }

    /// `reset` settles on the newest request — finishing the fade and
    /// applying a queued switch at once — and resets the rendered engines.
    #[test]
    fn reset_settles_on_newest_request_and_resets_engines() {
        let block = 4;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(2.0, block), block * 2);
        xf.start_fade(ConstConvolver::new(3.0, block), block * 2);
        assert!(xf.is_fading() && xf.has_pending());

        xf.reset();
        assert!(!xf.is_fading() && !xf.has_pending());
        assert_eq!(xf.slots.front.value, 3.0);
        assert_eq!(xf.slots.front.reset_count, 1);

        let mut out = vec![0.0; block];
        xf.process(&vec![0.0; block], &mut out);
        assert_eq!(out, vec![3.0; block]);
    }

    /// Without a queued switch, `reset` completes the fade to the incoming
    /// IR instead of falling back to the outgoing one.
    #[test]
    fn reset_mid_fade_keeps_incoming_ir() {
        let block = 4;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(2.0, block), block * 2);
        xf.reset();
        assert!(!xf.is_fading());
        let mut out = vec![0.0; block];
        xf.process(&vec![0.0; block], &mut out);
        assert_eq!(out, vec![2.0; block]);
    }

    /// A convolver built for another block size is handed back unused; the
    /// audible IR, the running fade and the queue are untouched.
    #[test]
    fn mismatched_block_size_is_refused_not_panicking() {
        let block = 8;
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, block));
        xf.start_fade(ConstConvolver::new(2.0, block), block * 2);

        let refused = xf.try_start_fade(ConstConvolver::new(9.0, block * 2), block);
        assert_eq!(refused.err().map(|engine| engine.value), Some(9.0));
        assert_eq!(xf.fade_remaining(), Some(block * 2));
        assert!(!xf.has_pending());

        let output = render(&mut xf, block, 3, |_, _| {});
        assert!(output.iter().all(|&sample| sample != 9.0));
        assert_eq!(*output.last().unwrap(), 2.0);
    }

    /// A matching convolver goes through `try_start_fade` like `start_fade`.
    #[test]
    fn try_start_fade_accepts_matching_block_size() {
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, 4));
        let accepted = xf.try_start_fade(ConstConvolver::new(2.0, 4), 4);
        assert!(matches!(accepted, Ok(None)));
        assert!(xf.is_fading());
    }

    /// Debug builds still flag the mismatch loudly.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "block_size mismatch")]
    fn mismatched_block_size_asserts_in_debug() {
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, 4));
        let _ = xf.start_fade(ConstConvolver::new(2.0, 8), 4);
    }

    /// Release builds refuse silently: the convolver comes back for
    /// off-thread disposal and the current IR keeps playing.
    #[cfg(not(debug_assertions))]
    #[test]
    fn mismatched_block_size_is_returned_in_release() {
        let mut xf = SlotCrossfader::new(ConstConvolver::new(1.0, 4));
        let returned = xf.start_fade(ConstConvolver::new(2.0, 8), 4);
        assert_eq!(returned.map(|engine| engine.value), Some(2.0));
        assert!(!xf.is_fading());
    }

    /// `FadeSlots` alone: `blend` reports the blended count and the gains it
    /// walks are the equal-power pair.
    #[test]
    fn fade_slots_blend_walks_equal_power_gains() {
        let mut slots = FadeSlots::new('a');
        assert_eq!(slots.blend(4, |_, _, _| panic!("idle")), 0);
        assert!(slots.start_fade('b', 6).is_none());
        assert_eq!(
            slots.fading_pair_mut().map(|(f, b)| (*f, *b)),
            Some(('a', 'b'))
        );

        let mut gains = Vec::new();
        let blended = slots.blend(8, |index, front, back| gains.push((index, front, back)));
        assert_eq!(blended, 6);
        for (index, front, back) in gains {
            let theta = index as f32 * FRAC_PI_2 / 6.0;
            assert!((front - theta.cos()).abs() < EPSILON);
            assert!((back - theta.sin()).abs() < EPSILON);
        }
        assert!(!slots.is_fading());
        assert_eq!(*slots.front_mut(), 'b');
    }

    #[test]
    fn ms_to_samples_rounds_to_nearest() {
        assert_eq!(ms_to_samples(0.0, 48_000), 0);
        assert_eq!(ms_to_samples(1.0, 48_000), 48);
        assert_eq!(ms_to_samples(10.0, 44_100), 441);
        assert_eq!(ms_to_samples(5.0, 48_000), 240);
        // Negative durations clamp to zero.
        assert_eq!(ms_to_samples(-3.0, 48_000), 0);
    }

    /// Wiring check: the crossfader drives a real `UniformPartitionEngine`
    /// through the `MonoConvolver` impl and produces finite audio.
    #[test]
    fn works_with_real_partition_engine() {
        let block = 64;
        let mut ir_a = vec![0.0f32; block];
        ir_a[0] = 1.0; // unit impulse
        let mut ir_b = vec![0.0f32; block];
        ir_b[0] = 0.5;

        let front = UniformPartitionEngine::new(&ir_a, block);
        let back = UniformPartitionEngine::new(&ir_b, block);
        let mut xf = SlotCrossfader::new(front);
        xf.start_fade(back, block);
        assert!(xf.is_fading());

        let mut input = vec![0.0f32; block];
        input[0] = 1.0;
        let mut out = vec![0.0f32; block];
        xf.process(&input, &mut out);

        assert!(out.iter().all(|s| s.is_finite()));
        // At sample 0 the fade is front-dominant (gain ~1), so ~ir_a[0] = 1.0.
        assert!((out[0] - 1.0).abs() < 1e-3, "out[0] = {}", out[0]);
        assert!(
            !xf.is_fading(),
            "single-block fade of length {block} completes"
        );
    }
}
