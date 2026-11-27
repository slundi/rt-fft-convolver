//! Anti-denormal protection for the real-time audio render thread.
//!
//! # The problem
//!
//! Denormal (subnormal) IEEE 754 floats are values too small to be represented
//! with a normalised mantissa — roughly `|x| < 1.18e-38` for `f32`.  Most FPUs
//! handle them 10–100× slower because they fall back to a microcode assist
//! path.  In audio DSP this penalty shows up silently: after a note-off, filter
//! ring-down or reverb tail drives sample values toward zero, and the CPU load
//! spikes even though "nothing is happening".
//!
//! # Solutions provided
//!
//! | Mechanism | Scope | Cost |
//! |-----------|-------|------|
//! | [`DenormalGuard`] | per-thread FPU state | one MXCSR/FPCR read+write on entry and exit |
//! | [`flush_to_zero`] | per-value software check | one branch + compare |
//!
//! ## [`DenormalGuard`] (recommended)
//!
//! A RAII guard that enables **FTZ** (Flush-To-Zero) and, on x86, also **DAZ**
//! (Denormals-Are-Zero) for the current thread.  Drop restores the previous
//! FPU state.  Wrap your entire audio render callback with it:
//!
//! ```rust,ignore
//! # use rt_fft_convolver::utils::denormals::DenormalGuard;
//! fn audio_callback(buffer: &mut [f32]) {
//!     let _guard = DenormalGuard::new(); // FTZ enabled
//!     // ... process buffer ...
//! }   // FTZ restored here
//! ```
//!
//! **FTZ**: subnormal *outputs* of FPU operations are flushed to `±0.0`.
//! **DAZ**: subnormal *inputs* are treated as `±0.0` before the operation.
//! Together they guarantee the FPU never operates on a denormal value.
//!
//! ## [`flush_to_zero`] (software fallback)
//!
//! A pure-Rust per-value check that is cross-platform but only prevents
//! *propagation* — the subnormal was already computed, so the FPU slowdown
//! already happened.  Prefer the guard; use this only when FPU-mode changes
//! are not permitted (e.g., inside a guest plugin context).
//!
//! # Platform support
//!
//! | Platform | Mechanism | Notes |
//! |----------|-----------|-------|
//! | x86 / x86_64 | MXCSR FTZ (bit 15) + DAZ (bit 6) | SSE required; always present on x86_64 |
//! | AArch64 | FPCR FZ (bit 24) | ARM FPU flush-to-zero |
//! | Other | no-op guard | safe but unprotected |
//!
//! # Nesting and cost
//!
//! Writing MXCSR (`ldmxcsr`) is a serialising instruction, a few tens of
//! cycles.  When FTZ (and DAZ) are already on — an outer guard, or a host
//! that flushes denormals itself — [`DenormalGuard`] only *reads* the
//! register and skips both the write on entry and the restore on drop.
//! Nested guards (a plugin callback wrapping an engine that takes its own)
//! therefore cost one register read each.
//!
//! The guards in the plugins are **not** redundant with the framework:
//! `nice-plug` only enables FTZ around `process()` behind its opt-in
//! `unsafe_flush_denormals` feature (not enabled in this workspace), and
//! never sets DAZ.
//!
//! # Soundness caveat (inline-assembly rules)
//!
//! Rust's inline-assembly rules require an `asm!` block to leave the
//! floating-point control state as it found it.  The guard deliberately
//! changes MXCSR / FPCR in one `asm!` block and restores it in another, so the
//! compiled code *between* them runs in a mode the compiler is formally
//! allowed to assume is the default — technically undefined behaviour.
//!
//! In practice the risk is small, and this is what every Rust audio framework
//! does (`nih-plug` / `nice-plug` included).  LLVM assumes the default FP
//! environment, so the possible miscompilations are limited to that
//! assumption: it may constant-fold float expressions inside the guard, or
//! move register-only float operations across the `asm!` boundaries, so a
//! few operations run *without* FTZ/DAZ — producing a subnormal where the
//! hardware would have produced `0.0`, or paying the denormal penalty once.
//! FTZ/DAZ only ever change results that were subnormal, so none of this is
//! audible or unsafe in the memory sense.  Should Rust gain a sanctioned way
//! to scope the FP environment, the guard should move to it.  Until then,
//! keep guards around plain DSP loops and do not rely on bit-exact subnormal
//! behaviour inside them.

// ─── x86 / x86_64 constants ──────────────────────────────────────────────────

/// MXCSR bit 15: flush subnormal *outputs* to zero.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const MXCSR_FTZ: u32 = 1 << 15;

/// MXCSR bit 6: treat subnormal *inputs* as zero (x86 SSE only).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const MXCSR_DAZ: u32 = 1 << 6;

// ─── AArch64 constants ────────────────────────────────────────────────────────

/// FPCR bit 24: flush subnormal results to zero (ARM).
#[cfg(target_arch = "aarch64")]
const FPCR_FZ: u64 = 1 << 24;

// ─── x86 helpers ─────────────────────────────────────────────────────────────

/// Read the MXCSR register using `stmxcsr`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn read_mxcsr() -> u32 {
    let mut val: u32 = 0;
    // SAFETY: `stmxcsr` stores MXCSR into a 32-bit memory location.  The
    // address is valid (stack-allocated), no other memory is touched.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{ptr}]",
            ptr = in(reg) &mut val as *mut u32,
            options(nostack, preserves_flags),
        );
    }
    val
}

/// Write the MXCSR register using `ldmxcsr`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn write_mxcsr(val: u32) {
    // SAFETY: `ldmxcsr` loads MXCSR from a 32-bit memory location.  The
    // address is valid (stack-allocated), no other memory is touched.
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{ptr}]",
            ptr = in(reg) &val as *const u32,
            options(nostack, preserves_flags),
        );
    }
}

// ─── Public API ───────────────────────────────────────────────────────────────

/// Clamps a subnormal `f32` to `0.0`; passes all other values through unchanged.
///
/// This is a **software** check — the FPU already paid the denormal penalty
/// when producing `x`.  It prevents the denormal from *propagating* into the
/// next computation.  Prefer [`DenormalGuard`] to eliminate the penalty at
/// the source.
///
/// # Example
///
/// ```rust,ignore
/// # use rt_fft_convolver::utils::denormals::flush_to_zero;
/// let tiny = 1.0e-40_f32; // subnormal
/// assert_eq!(flush_to_zero(tiny), 0.0);
/// assert_eq!(flush_to_zero(1.0_f32), 1.0);
/// ```
#[inline(always)]
pub fn flush_to_zero(x: f32) -> f32 {
    if x.is_subnormal() { 0.0 } else { x }
}

/// Replaces `NaN` and `±Inf` with `0.0`; passes all finite values through
/// unchanged.
///
/// A single non-finite sample is contagious in convolution: once it enters
/// an FFT frame every bin becomes `NaN`, and a frequency-domain delay line
/// then replays that spectrum for the whole IR length.  Flushing it at the
/// engine boundary costs one compare per sample and turns a host-side glitch
/// (faulty upstream plugin, extreme automation) into a one-sample dropout.
///
/// # Example
///
/// ```rust
/// # use rt_fft_convolver::flush_non_finite;
/// assert_eq!(flush_non_finite(f32::NAN), 0.0);
/// assert_eq!(flush_non_finite(f32::INFINITY), 0.0);
/// assert_eq!(flush_non_finite(0.5), 0.5);
/// ```
#[inline(always)]
pub fn flush_non_finite(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// RAII guard that enables FTZ (+ DAZ on x86) for the **current thread**.
///
/// The previous FPU control state is saved on construction and restored on
/// drop, making guards safe to nest and safe to use inside plugin hosts that
/// may have their own FPU settings.  If the flags are already on, the guard
/// changes nothing and restores nothing (see the module docs, "Nesting and
/// cost").
///
/// The guard is `!Send`: the control register is per-thread, so it must be
/// dropped on the thread that created it.
///
/// # Real-time safety
///
/// `new()` performs one register read and, only if the flags were off, one
/// write; `drop()` writes back only in that case — O(1), no allocation, no
/// locking.  Both are safe to call from the audio render thread.  See the
/// module docs for the inline-assembly soundness caveat.
///
/// # Example
///
/// ```rust,ignore
/// # use rt_fft_convolver::utils::denormals::DenormalGuard;
/// fn process(buf: &mut [f32]) {
///     let _guard = DenormalGuard::new();
///     for s in buf.iter_mut() {
///         *s *= 0.5;
///     }
/// } // guard dropped → previous FPU state restored
/// ```
pub struct DenormalGuard {
    /// Saved MXCSR value (x86 / x86_64).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    prev_mxcsr: u32,

    /// Saved FPCR value (AArch64).
    #[cfg(target_arch = "aarch64")]
    prev_fpcr: u64,

    /// Whether `new()` changed the register, i.e. `drop()` must restore it.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    restore: bool,

    /// Makes the guard `!Send` / `!Sync`: it describes *this* thread's
    /// control register.
    _not_send: std::marker::PhantomData<*const ()>,
}

impl DenormalGuard {
    /// Enable FTZ (and DAZ on x86) for the current thread, returning a guard
    /// that will restore the previous state when dropped.
    #[inline]
    pub fn new() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            // SAFETY: `read_mxcsr` / `write_mxcsr` only access the MXCSR
            // register of the current thread via `stmxcsr` / `ldmxcsr`.
            let prev_mxcsr = unsafe { read_mxcsr() };
            let wanted = prev_mxcsr | MXCSR_FTZ | MXCSR_DAZ;
            // Skip the serialising `ldmxcsr` when an outer guard (or the host)
            // already set both flags.
            let restore = wanted != prev_mxcsr;
            if restore {
                unsafe { write_mxcsr(wanted) };
            }
            Self {
                prev_mxcsr,
                restore,
                _not_send: std::marker::PhantomData,
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            let prev_fpcr: u64;
            // SAFETY: reading FPCR is always permitted at EL0 (user space) on
            // AArch64.  Writing only the FZ bit cannot affect correctness of
            // other threads (FPCR is per-thread on all OSes we target).
            unsafe {
                core::arch::asm!("mrs {0}, fpcr", out(reg) prev_fpcr);
            }
            let wanted = prev_fpcr | FPCR_FZ;
            let restore = wanted != prev_fpcr;
            if restore {
                // SAFETY: as above — only the current thread's FPCR changes.
                unsafe {
                    core::arch::asm!("msr fpcr, {0}", in(reg) wanted);
                }
            }
            Self {
                prev_fpcr,
                restore,
                _not_send: std::marker::PhantomData,
            }
        }

        // On all other architectures the guard is a harmless no-op.
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        Self {
            _not_send: std::marker::PhantomData,
        }
    }
}

impl Default for DenormalGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DenormalGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if self.restore {
            // SAFETY: restoring a value we previously read from the same register.
            unsafe {
                write_mxcsr(self.prev_mxcsr);
            }
        }

        #[cfg(target_arch = "aarch64")]
        if self.restore {
            // SAFETY: restoring a value we previously read from the same register.
            unsafe {
                core::arch::asm!("msr fpcr, {0}", in(reg) self.prev_fpcr);
            }
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    // ── FPU-state test serialisation ──────────────────────────────────────────
    //
    // `cargo test` runs test functions concurrently.  MXCSR (x86) / FPCR
    // (AArch64) are per-thread, but libtest reuses a pool of worker threads
    // across tests, so a test that constructs a `DenormalGuard` — or writes the
    // control register directly — can race with another FPU-mutating test:
    // `x86_ftz_daz_bits_are_set_and_restored` reads the *current* register as
    // its baseline and later asserts the exact restored bits, which is only
    // meaningful if no other test mutates the same thread's register in the
    // interim.  Every FPU-mutating test therefore holds this lock for its whole
    // body so they run one at a time.

    /// Global lock serialising all tests that touch the FPU control register.
    static FPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Acquire the FPU serialisation lock, recovering from poisoning so a single
    /// panicking FPU test does not cascade into failures for all the others.
    fn fpu_lock() -> MutexGuard<'static, ()> {
        FPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // ── flush_non_finite ──────────────────────────────────────────────────────

    /// `NaN`, `+Inf` and `-Inf` are all replaced by exactly `0.0`.
    #[test]
    fn non_finite_values_are_flushed() {
        for &v in &[f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(flush_non_finite(v), 0.0, "{v} was not flushed");
        }
    }

    /// Finite values — including subnormals and extremes — pass through.
    #[test]
    fn finite_values_pass_through_flush_non_finite() {
        for &v in &[
            0.0_f32,
            -1.0,
            0.5,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ] {
            assert_eq!(flush_non_finite(v).to_bits(), v.to_bits(), "{v} changed");
        }
    }

    // ── flush_to_zero ─────────────────────────────────────────────────────────

    /// Normal positive and negative values must pass through unchanged.
    #[test]
    fn normal_values_pass_through() {
        for &v in &[
            1.0_f32,
            -1.0,
            0.5,
            -0.5,
            1.18e-38,
            f32::MAX,
            f32::MIN_POSITIVE,
        ] {
            assert_eq!(
                flush_to_zero(v),
                v,
                "normal value {v} was unexpectedly changed"
            );
        }
    }

    /// Zero (positive and negative) is not subnormal and must pass through.
    #[test]
    fn zero_passes_through() {
        assert_eq!(flush_to_zero(0.0_f32), 0.0);
        assert_eq!(flush_to_zero(-0.0_f32), -0.0_f32);
    }

    /// A subnormal value must be flushed to exactly `0.0`.
    #[test]
    fn subnormal_is_flushed() {
        // The smallest positive subnormal f32.
        let subnormal = f32::from_bits(1);
        assert!(subnormal.is_subnormal());
        assert_eq!(flush_to_zero(subnormal), 0.0);
    }

    /// A subnormal just below MIN_POSITIVE must also be flushed.
    #[test]
    fn near_min_positive_subnormal_is_flushed() {
        // One ULP below the smallest normal — still subnormal.
        let nearly_normal = f32::MIN_POSITIVE - f32::from_bits(1);
        if nearly_normal.is_subnormal() {
            assert_eq!(flush_to_zero(nearly_normal), 0.0);
        }
    }

    /// `flush_to_zero` must not alter `NaN` or `±Inf`.
    #[test]
    fn special_values_pass_through() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let neg_inf = f32::NEG_INFINITY;
        // NaN != NaN by IEEE, so check bits directly.
        assert!(flush_to_zero(nan).is_nan());
        assert_eq!(flush_to_zero(inf), inf);
        assert_eq!(flush_to_zero(neg_inf), neg_inf);
    }

    // ── DenormalGuard ─────────────────────────────────────────────────────────

    /// Guard must not panic on construction or drop.
    #[test]
    fn guard_constructs_and_drops() {
        let _fpu = fpu_lock();
        let _guard = DenormalGuard::new();
        // If we reach this point the guard constructed successfully.
    }

    /// Nested guards must not corrupt the FPU state.
    #[test]
    fn nested_guards_restore_state() {
        let _fpu = fpu_lock();
        {
            let _outer = DenormalGuard::new();
            {
                let _inner = DenormalGuard::new();
            } // inner dropped, state restored to outer's saved value
        } // outer dropped, state restored to pre-outer value
        // reaching here without a crash is sufficient verification.
    }

    /// On x86_64, verify that FTZ and DAZ bits are actually set while the guard
    /// is live, and cleared (restored) after drop.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_ftz_daz_bits_are_set_and_restored() {
        let _fpu = fpu_lock();
        // Save a known baseline without FTZ/DAZ.
        let baseline = unsafe { read_mxcsr() } & !(MXCSR_FTZ | MXCSR_DAZ);
        unsafe { write_mxcsr(baseline) };

        {
            let _guard = DenormalGuard::new();
            let live = unsafe { read_mxcsr() };
            assert!(live & MXCSR_FTZ != 0, "FTZ bit not set while guard is live");
            assert!(live & MXCSR_DAZ != 0, "DAZ bit not set while guard is live");
        }

        let after = unsafe { read_mxcsr() };
        assert_eq!(
            after & (MXCSR_FTZ | MXCSR_DAZ),
            baseline & (MXCSR_FTZ | MXCSR_DAZ),
            "FTZ/DAZ bits not restored after guard drop"
        );
    }

    /// On x86_64, verify that a subnormal *output* is flushed to zero when
    /// FTZ is active.  We manufacture a subnormal result via bit manipulation
    /// to avoid the compiler constant-folding it away.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_subnormal_output_is_flushed_by_hardware() {
        let _fpu = fpu_lock();
        // A very small normal float whose square is subnormal.
        // sqrt(MIN_POSITIVE) ≈ 1.08e-19, squaring gives MIN_POSITIVE ≈ 1.18e-38.
        // But MIN_POSITIVE itself is normal.  We need something whose square is
        // actually subnormal: use 1e-20, whose square ≈ 1e-40 (subnormal).
        let small: f32 = 1.0e-20;

        // Without guard: result should be subnormal (not zero).
        let without_guard = small * small;
        // (On some hosts the CPU may already have FTZ set; skip if so.)
        if without_guard == 0.0 {
            return;
        }
        assert!(
            without_guard.is_subnormal(),
            "test precondition: product must be subnormal"
        );

        // With guard: the FPU flushes subnormal outputs to zero.
        let with_guard = {
            let _guard = DenormalGuard::new();
            // Use black_box to prevent the compiler from hoisting the multiply
            // outside the guard scope.
            std::hint::black_box(small) * std::hint::black_box(small)
        };
        assert_eq!(
            with_guard, 0.0,
            "FTZ hardware flush did not zero the subnormal product"
        );
    }

    /// On x86_64, the guard must restore the **exact** prior MXCSR value — not
    /// merely clear FTZ/DAZ.  Set a distinctive prior state (FTZ on, DAZ off),
    /// run a guard (which forces both on), and confirm drop returns MXCSR
    /// bit-for-bit to the prior value.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_guard_restores_arbitrary_prior_mxcsr() {
        let _fpu = fpu_lock();
        // Remember the process-original so we leave the thread as we found it.
        let original = unsafe { read_mxcsr() };

        // Distinctive prior state: FTZ set, DAZ cleared.
        let prior = (original | MXCSR_FTZ) & !MXCSR_DAZ;
        unsafe { write_mxcsr(prior) };

        {
            let _guard = DenormalGuard::new();
            let live = unsafe { read_mxcsr() };
            assert!(live & MXCSR_FTZ != 0, "FTZ must be on while guard is live");
            assert!(live & MXCSR_DAZ != 0, "DAZ must be on while guard is live");
        }

        let restored = unsafe { read_mxcsr() };
        assert_eq!(
            restored, prior,
            "guard must restore the exact prior MXCSR, including the cleared DAZ bit"
        );

        // Restore the original register so subsequent work on this worker
        // thread is unaffected.
        unsafe { write_mxcsr(original) };
    }

    /// MXCSR rounding-control field (bits 13–14); `0b11 << 13` = round
    /// toward zero.  Used as a marker the guard itself never touches.
    #[cfg(target_arch = "x86_64")]
    const MXCSR_RC_TOWARD_ZERO: u32 = 0b11 << 13;

    /// With FTZ and DAZ already on, the guard writes nothing: not on entry,
    /// and not on drop — a change made while it is live survives its drop.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_guard_skips_writes_when_flags_already_on() {
        let _fpu = fpu_lock();
        let original = unsafe { read_mxcsr() };
        let prior = original | MXCSR_FTZ | MXCSR_DAZ;
        unsafe { write_mxcsr(prior) };

        {
            let guard = DenormalGuard::new();
            assert!(!guard.restore, "flags already on: nothing to restore");
            assert_eq!(unsafe { read_mxcsr() }, prior, "guard wrote MXCSR");
            // Marker change while the guard is live.
            unsafe { write_mxcsr(prior | MXCSR_RC_TOWARD_ZERO) };
        }

        let after = unsafe { read_mxcsr() };
        unsafe { write_mxcsr(original) };
        assert_eq!(
            after,
            prior | MXCSR_RC_TOWARD_ZERO,
            "drop restored MXCSR although the guard changed nothing"
        );
    }

    /// Only one write pair for nested guards: the outer guard sets the flags
    /// and restores them; the inner one is a read-only no-op.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_nested_inner_guard_is_a_no_op() {
        let _fpu = fpu_lock();
        let original = unsafe { read_mxcsr() };
        let baseline = original & !(MXCSR_FTZ | MXCSR_DAZ);
        unsafe { write_mxcsr(baseline) };

        {
            let outer = DenormalGuard::new();
            assert!(outer.restore);
            {
                let inner = DenormalGuard::new();
                assert!(!inner.restore);
            }
            let live = unsafe { read_mxcsr() };
            assert_eq!(
                live & (MXCSR_FTZ | MXCSR_DAZ),
                MXCSR_FTZ | MXCSR_DAZ,
                "inner drop must leave the outer guard's flags on"
            );
        }

        let after = unsafe { read_mxcsr() };
        unsafe { write_mxcsr(original) };
        assert_eq!(after, baseline, "outer drop must restore the baseline");
    }

    /// Only FTZ on (the `nice-plug` `unsafe_flush_denormals` state): the
    /// guard still adds DAZ, then restores the FTZ-only state.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_guard_adds_daz_over_ftz_only_host() {
        let _fpu = fpu_lock();
        let original = unsafe { read_mxcsr() };
        let ftz_only = (original | MXCSR_FTZ) & !MXCSR_DAZ;
        unsafe { write_mxcsr(ftz_only) };

        {
            let guard = DenormalGuard::new();
            assert!(guard.restore);
            assert!(unsafe { read_mxcsr() } & MXCSR_DAZ != 0, "DAZ not added");
        }

        let after = unsafe { read_mxcsr() };
        unsafe { write_mxcsr(original) };
        assert_eq!(after, ftz_only);
    }

    /// AArch64 mirror of the nesting test: the inner guard changes nothing.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_nested_inner_guard_is_a_no_op() {
        let _fpu = fpu_lock();
        let outer = DenormalGuard::new();
        let inner = DenormalGuard::new();
        assert!(!inner.restore, "FZ already set by the outer guard");
        drop(inner);
        drop(outer);
    }

    /// Compile-time check that the guard is `!Send`: if it were `Send`, both
    /// impls would apply and the call below would be ambiguous (a compile
    /// error).
    #[test]
    fn guard_is_not_send() {
        trait AmbiguousIfSend<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        <DenormalGuard as AmbiguousIfSend<_>>::check();
    }
}
