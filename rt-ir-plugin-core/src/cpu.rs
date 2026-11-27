//! [`CpuMeter`] — the editor's "CPU %" readout, measured only when shown.
//!
//! The load is the time spent rendering a block divided by the block's
//! wall-clock budget (`num_samples / sample_rate`), so `1.0` means the render
//! took as long as the audio it produced.
//!
//! # Why the measurement is gated
//!
//! Reading the clock (`Instant::now`) is cheap on Linux, where it goes
//! through the vDSO, but it is not guaranteed real-time safe everywhere: some
//! platforms and virtual machines fall back to a syscall or a slow timer.
//! Only the editor reads the meter, so [`CpuMeter::measure`] touches the
//! clock only while the caller says the editor is open.  With the window
//! closed, the audio thread pays nothing.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Render load of one block: `elapsed / (num_samples / sample_rate)`.
///
/// Returns `0.0` for an empty block or a non-positive sample rate (no budget
/// to divide by).
pub fn cpu_load(elapsed: Duration, num_samples: usize, sample_rate: f32) -> f32 {
    if num_samples == 0 || sample_rate <= 0.0 {
        return 0.0;
    }
    let budget = num_samples as f32 / sample_rate;
    elapsed.as_secs_f32() / budget
}

/// Lock-free render-load meter shared between the audio thread (writer) and
/// the editor (reader), typically behind an `Arc`.
#[derive(Debug, Default)]
pub struct CpuMeter {
    /// Last measured load, as `f32` bits.
    load: AtomicU32,
}

impl CpuMeter {
    /// A meter reading `0.0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Run `render` and, if `enabled`, time it and publish its load for a
    /// block of `num_samples` at `sample_rate`.  Returns `render`'s result.
    ///
    /// Pass `enabled = editor_is_open`: when `false` the clock is never read
    /// and the last published value is kept.
    ///
    /// **Real-time safe** when disabled; when enabled, as safe as the
    /// platform clock (see the module docs).
    #[inline]
    pub fn measure<R>(
        &self,
        enabled: bool,
        num_samples: usize,
        sample_rate: f32,
        render: impl FnOnce() -> R,
    ) -> R {
        if !enabled {
            return render();
        }
        let start = Instant::now();
        let result = render();
        self.store(cpu_load(start.elapsed(), num_samples, sample_rate));
        result
    }

    /// The last published load (`1.0` = 100 % of the block budget).
    #[inline]
    pub fn load(&self) -> f32 {
        f32::from_bits(self.load.load(Ordering::Relaxed))
    }

    #[inline]
    fn store(&self, load: f32) {
        self.load.store(load.to_bits(), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_is_render_time_over_block_budget() {
        // 512 samples at 48 kHz = 10.667 ms of audio.
        let half = cpu_load(Duration::from_micros(5_333), 512, 48_000.0);
        assert!((half - 0.5).abs() < 1e-3, "{half}");
        let full = cpu_load(Duration::from_secs(1), 48_000, 48_000.0);
        assert!((full - 1.0).abs() < 1e-6, "{full}");
    }

    #[test]
    fn empty_block_or_bad_rate_reads_zero() {
        let elapsed = Duration::from_millis(1);
        assert_eq!(cpu_load(elapsed, 0, 48_000.0), 0.0);
        assert_eq!(cpu_load(elapsed, 512, 0.0), 0.0);
        assert_eq!(cpu_load(elapsed, 512, -1.0), 0.0);
    }

    #[test]
    fn new_meter_reads_zero() {
        assert_eq!(CpuMeter::new().load(), 0.0);
    }

    /// Disabled: the render still runs and its result comes back, but nothing
    /// is published.
    #[test]
    fn disabled_meter_runs_render_without_measuring() {
        let meter = CpuMeter::new();
        meter.store(0.25);
        let mut ran = false;
        let result = meter.measure(false, 512, 48_000.0, || {
            ran = true;
            std::thread::sleep(Duration::from_millis(2));
            7
        });
        assert!(ran);
        assert_eq!(result, 7);
        assert_eq!(meter.load(), 0.25, "disabled meter must not publish");
    }

    /// Enabled: a render that sleeps for longer than the block budget reads
    /// above 100 %.
    #[test]
    fn enabled_meter_publishes_the_render_load() {
        let meter = CpuMeter::new();
        // 48 samples at 48 kHz = 1 ms budget; sleep at least 2 ms.
        let result = meter.measure(true, 48, 48_000.0, || {
            std::thread::sleep(Duration::from_millis(2));
            "done"
        });
        assert_eq!(result, "done");
        assert!(meter.load() >= 2.0, "load {}", meter.load());
    }
}
