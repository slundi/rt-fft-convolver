//! [`LinearRamp`] — a per-sample linear gain ramp for click-free switching.
//!
//! Bypass and "wet path on / off" are on/off states, but flipping a gain from
//! one sample to the next is an audible click.  A `LinearRamp` moves a gain
//! from its current value to a new target over a fixed number of samples
//! instead.  It is `Copy` and branch-light, so a processor can snapshot it once
//! per block, replay the same trajectory for every channel, then
//! [`advance`](LinearRamp::advance) the master copy by the block length.
//!
//! # Exact endpoints
//!
//! Accumulating `value += step` drifts by a few ULPs, so the ramp counts the
//! remaining samples and snaps to the target when the count reaches zero.
//! Callers can rely on the settled value being **exactly** `0.0` or `1.0` —
//! which is what makes a fully-bypassed output bit-identical to its input.

/// Shortest fade used for bypass toggles, in milliseconds — long enough to be
/// click-free, short enough to feel instant.
pub const BYPASS_FADE_MS: f32 = 10.0;

/// A gain moving linearly towards a target, one sample at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearRamp {
    value: f32,
    target: f32,
    step: f32,
    remaining: usize,
}

impl LinearRamp {
    /// A settled ramp sitting at `value`.
    pub fn new(value: f32) -> Self {
        Self {
            value,
            target: value,
            step: 0.0,
            remaining: 0,
        }
    }

    /// Head towards `target` over `duration_samples` samples
    /// (`0` = jump immediately).
    ///
    /// Re-requesting the current target is a no-op, so this can be called
    /// every block with the latest parameter value without restarting the
    /// ramp.  **Real-time safe.**
    pub fn set_target(&mut self, target: f32, duration_samples: usize) {
        if target == self.target {
            return;
        }
        self.target = target;
        if duration_samples == 0 {
            self.value = target;
            self.step = 0.0;
            self.remaining = 0;
        } else {
            self.step = (target - self.value) / duration_samples as f32;
            self.remaining = duration_samples;
        }
    }

    /// The gain for the current sample, then move one sample along.
    #[inline]
    pub fn next_value(&mut self) -> f32 {
        let current = self.value;
        if self.remaining > 0 {
            self.remaining -= 1;
            self.value = if self.remaining == 0 {
                self.target
            } else {
                self.value + self.step
            };
        }
        current
    }

    /// Move `samples` samples along without producing values (same end state
    /// as calling [`next_value`](Self::next_value) that many times).
    pub fn advance(&mut self, samples: usize) {
        if samples >= self.remaining {
            self.value = self.target;
            self.remaining = 0;
        } else {
            self.value += self.step * samples as f32;
            self.remaining -= samples;
        }
    }

    /// The current gain.
    #[inline]
    pub fn value(&self) -> f32 {
        self.value
    }

    /// The value the ramp is heading for.
    #[inline]
    pub fn target(&self) -> f32 {
        self.target
    }

    /// Whether the ramp has reached its target.
    #[inline]
    pub fn is_settled(&self) -> bool {
        self.remaining == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_ramp_is_settled_at_its_value() {
        let mut ramp = LinearRamp::new(0.25);
        assert!(ramp.is_settled());
        assert_eq!(ramp.next_value(), 0.25);
        assert_eq!(ramp.value(), 0.25);
    }

    #[test]
    fn ramps_linearly_and_lands_exactly_on_target() {
        let mut ramp = LinearRamp::new(0.0);
        ramp.set_target(1.0, 4);
        let values: Vec<f32> = (0..6).map(|_| ramp.next_value()).collect();
        assert_eq!(values, [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]);
        assert!(ramp.is_settled());
    }

    #[test]
    fn long_ramp_snaps_to_exact_target() {
        // 1/480 is not exact in binary: accumulation alone would drift.
        let mut ramp = LinearRamp::new(1.0);
        ramp.set_target(0.0, 480);
        for _ in 0..480 {
            ramp.next_value();
        }
        assert_eq!(ramp.value(), 0.0);
    }

    #[test]
    fn zero_duration_jumps() {
        let mut ramp = LinearRamp::new(0.0);
        ramp.set_target(1.0, 0);
        assert!(ramp.is_settled());
        assert_eq!(ramp.next_value(), 1.0);
    }

    #[test]
    fn same_target_does_not_restart() {
        let mut ramp = LinearRamp::new(0.0);
        ramp.set_target(1.0, 10);
        ramp.advance(5);
        ramp.set_target(1.0, 10); // called again next block
        ramp.advance(5);
        assert!(ramp.is_settled());
        assert_eq!(ramp.value(), 1.0);
    }

    #[test]
    fn reversing_mid_ramp_starts_from_current_value() {
        let mut ramp = LinearRamp::new(0.0);
        ramp.set_target(1.0, 10);
        ramp.advance(4); // 0.4
        ramp.set_target(0.0, 4);
        let values: Vec<f32> = (0..5).map(|_| ramp.next_value()).collect();
        for (got, want) in values.iter().zip([0.4, 0.3, 0.2, 0.1, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{values:?}");
        }
    }

    #[test]
    fn advance_matches_stepping() {
        let mut stepped = LinearRamp::new(0.0);
        let mut jumped = LinearRamp::new(0.0);
        stepped.set_target(1.0, 100);
        jumped.set_target(1.0, 100);
        for _ in 0..37 {
            stepped.next_value();
        }
        jumped.advance(37);
        assert!((stepped.value() - jumped.value()).abs() < 1e-6);
        jumped.advance(1_000);
        assert_eq!(jumped.value(), 1.0);
        assert!(jumped.is_settled());
    }
}
