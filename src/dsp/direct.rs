use std::sync::Arc;

use wide::f32x8;

use crate::utils::denormals::flush_non_finite;

/// Time-domain direct convolver for the **head** partition of an Impulse Response.
///
/// # Why direct convolution for the head?
///
/// In a partitioned convolution engine the IR is split into a short *head*
/// (processed here) and one or more longer *tail* partitions (processed via
/// FFT).  The FFT partitions introduce at least one block of algorithmic
/// latency.  By handling the first `head_len` IR coefficients with O(N²)
/// time-domain convolution we get **zero-sample latency** for the critical
/// initial attack transient — the part of a cabinet IR where the ear is most
/// sensitive.
///
/// # Doubled circular buffer
///
/// A naïve circular buffer requires a modulo operation (or branch) inside the
/// inner convolution loop to wrap the read index.  Instead we maintain a
/// buffer of length `2 * head_len` and write every incoming sample to *two*
/// positions: `write_pos` and `write_pos + head_len`.  After each write the
/// slice `history[write_pos .. write_pos + head_len]` is always a contiguous,
/// wrap-free window of the most recent `head_len` samples ordered
/// **newest → oldest**.
///
/// The trick only works if the write cursor moves **backward** through the
/// buffer.  Concretely, sample `x[n]` is written at position `p_n`, then
/// `write_pos` wrap-decrements to `p_{n+1} = (p_n − 1) mod head_len`.  Walking
/// forward `head_len` slots from the newest write therefore visits
/// `p_n, p_{n−1}, p_{n−2}, …` — exactly newest → oldest.  A naïve
/// forward-advancing cursor would leave the window in a rotated order and
/// silently produce incorrect output for `head_len ≥ 3`.
///
/// ```text
///  head_len = 4.  write_pos = 2 after writing x[5]
///  With initial write_pos = 0 and wrap-decrement-before-write, each sample
///  lands at:   x[0]→3, x[1]→2, x[2]→1, x[3]→0, x[4]→3, x[5]→2
///  (Each write is also mirrored to position + head_len; mirrors omitted.)
///
///  index : 0     1     2     3     4     5     6     7
///  value : x[3]  x[2]  x[5]  x[4]  x[3]  x[2]  x[5]  x[4]
///                      ↑ write_pos = 2 (points to newest sample)
///  window: history[2..6] = [x[5], x[4], x[3], x[2]]   ← newest → oldest ✓
///  IR    :                    h[0]   h[1]  h[2]  h[3]
/// ```
///
/// The inner dot-product loop then reduces to a plain slice multiply-
/// accumulate over contiguous memory, which an explicit `f32x8` kernel turns
/// into SIMD (see `dot`).
pub struct DirectConvolver {
    /// IR head coefficients h[0..head_len].
    /// h[0] is multiplied by the *current* (newest) input sample, achieving
    /// zero latency.  h[1] is multiplied by the sample one step in the past,
    /// and so on.  Immutable once loaded, so convolvers running the same IR
    /// share one copy (see [`Self::share_ir`]).
    ir_head: Arc<[f32]>,

    /// Doubled circular buffer, length = 2 * head_len.
    /// Invariant: after each `process()` iteration
    /// `history[write_pos .. write_pos + head_len]` holds the last `head_len`
    /// input samples in newest-first order.  The cursor moves *backward*
    /// through the buffer on every write to maintain this ordering.
    history: Vec<f32>,

    /// Position of the most recently written sample, always in `[0, head_len)`.
    /// Wrap-decrements to `head_len - 1` when it would reach `-1`.
    write_pos: usize,
}

impl DirectConvolver {
    /// Create a `DirectConvolver` loaded with the given IR head coefficients.
    ///
    /// `ir_head[0]` is applied to the *current* input sample (zero latency).
    /// Pass `&[]` to create a no-op convolver (output = silence).
    ///
    /// **Allocates** — call from a non-real-time thread.
    pub fn new(ir_head: &[f32]) -> Self {
        Self::with_head(Arc::from(ir_head))
    }

    /// A new convolver with the **same IR head** (shared, not copied) and a
    /// fresh, silent history.
    ///
    /// **Allocates** (history only) — call from a non-real-time thread.
    pub fn share_ir(&self) -> Self {
        Self::with_head(Arc::clone(&self.ir_head))
    }

    /// Whether `self` and `other` run one shared copy of the IR head.
    #[inline]
    pub fn shares_ir_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ir_head, &other.ir_head)
    }

    fn with_head(ir_head: Arc<[f32]>) -> Self {
        let head_len = ir_head.len();
        Self {
            ir_head,
            // Double-length buffer, zero-initialised (silent history).
            history: vec![0.0f32; 2 * head_len.max(1)],
            // Start at 0; the first wrap-decrement moves it to head_len-1.
            write_pos: 0,
        }
    }

    /// Return the number of IR coefficients.
    #[inline]
    pub fn head_len(&self) -> usize {
        self.ir_head.len()
    }

    /// Replace the IR head coefficients with a new slice.
    ///
    /// If the new length differs from the current one the internal history
    /// buffer is reallocated; otherwise the existing allocation is reused and
    /// zeroed.  The sample history is always cleared to avoid artefacts from
    /// the previous IR.
    ///
    /// **May allocate** — call from a non-real-time thread.
    pub fn load_ir(&mut self, ir_head: &[f32]) {
        let needed_history = 2 * ir_head.len().max(1);
        if needed_history != self.history.len() {
            self.history = vec![0.0f32; needed_history];
        } else {
            self.history.fill(0.0);
        }
        self.write_pos = 0;
        // A fresh allocation: convolvers sharing the old head keep it.
        self.ir_head = Arc::from(ir_head);
    }

    /// Clear the sample history without reallocating.
    ///
    /// Call between song sections or preset changes to avoid clicks.
    ///
    /// **Real-time safe** — no allocation.
    #[inline]
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.write_pos = 0;
    }

    /// Convolve one block of `input` samples with the IR head, writing results
    /// to `output`.
    ///
    /// `input` and `output` must have the same length.  Any block size is
    /// accepted; the block size need not match `head_len`.
    ///
    /// Output sample `i` depends on `input[i]` through `input[i - head_len +
    /// 1]` (clamped to the history for past samples), so **latency is zero
    /// samples**.
    ///
    /// If the IR head is empty (`head_len == 0`) the output is filled with
    /// silence.
    ///
    /// **Real-time safe** — no allocation, no locking, no panics in release
    /// builds.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(
            input.len(),
            output.len(),
            "process: input and output must have the same length"
        );

        let head_len = self.ir_head.len();

        if head_len == 0 {
            output.fill(0.0);
            return;
        }

        for (x, y) in input.iter().zip(output.iter_mut()) {
            // --- Advance cursor BACKWARD, wrapping 0 → head_len-1 ---
            // The cursor must move backward so that walking forward from the
            // newest write visits samples in newest → oldest order.
            self.write_pos = if self.write_pos == 0 {
                head_len - 1
            } else {
                self.write_pos - 1
            };

            // --- Write new sample to both halves of the doubled buffer ---
            // Mirroring makes the window contiguous even when it straddles
            // the head_len boundary.  Non-finite samples are flushed so a
            // single host NaN cannot poison `head_len` outputs.
            let sample = flush_non_finite(*x);
            self.history[self.write_pos] = sample;
            self.history[self.write_pos + head_len] = sample;

            // --- Dot product: h ⊙ window (newest → oldest) ---
            // write_pos < head_len, so write_pos + head_len ≤ 2*head_len,
            // and the slice is always within bounds.
            let window = &self.history[self.write_pos..self.write_pos + head_len];
            *y = dot(window, &self.ir_head);
        }
    }
}

/// SIMD width of the dot-product kernel: one `f32x8` holds 8 taps.
const LANES: usize = 8;

/// Independent `f32x8` accumulators in the dot-product kernel.
const ACCUMULATORS: usize = 4;

/// Multiply-accumulate two slices over their common length.
///
/// # Why explicit SIMD
///
/// A plain `fold(acc + x * h)` is a *strict-order* f32 reduction: each add
/// depends on the previous one, and since float addition is not associative
/// LLVM may not reorder it into vector lanes without fast-math.  It compiles
/// to one scalar multiply-add per tap, serialised on the add latency.  At
/// `head_len = 512` that is 512 scalar MACs per output sample per channel —
/// the dominant CPU cost of a zero-latency cab.
///
/// Here the reduction order is chosen explicitly:
///
/// - taps are processed 8 at a time in `f32x8` lanes (AVX on x86-64 when
///   enabled, two SSE / NEON halves otherwise — `wide` picks at compile time,
///   no `unsafe`);
/// - [`ACCUMULATORS`] independent vector sums break the add dependency chain,
///   so consecutive multiply-adds overlap in the pipeline;
/// - the `len % 8` leftover taps are summed in scalar.
///
/// The result differs from the strict left-to-right sum only by rounding (the
/// partial sums are, if anything, more accurate than one long running sum).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let (a_vectors, a_tail) = a[..len].as_chunks::<LANES>();
    let (b_vectors, b_tail) = b[..len].as_chunks::<LANES>();

    let mut sums = [f32x8::ZERO; ACCUMULATORS];
    let mut a_groups = a_vectors.chunks_exact(ACCUMULATORS);
    let mut b_groups = b_vectors.chunks_exact(ACCUMULATORS);
    for (a_group, b_group) in a_groups.by_ref().zip(b_groups.by_ref()) {
        for ((sum, &taps), &coeffs) in sums.iter_mut().zip(a_group).zip(b_group) {
            *sum = f32x8::from(taps).mul_add(f32x8::from(coeffs), *sum);
        }
    }
    // Fewer than ACCUMULATORS whole vectors left: one per accumulator.
    for ((sum, &taps), &coeffs) in sums
        .iter_mut()
        .zip(a_groups.remainder())
        .zip(b_groups.remainder())
    {
        *sum = f32x8::from(taps).mul_add(f32x8::from(coeffs), *sum);
    }

    let vector_sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])).reduce_add();
    let scalar_sum: f32 = a_tail.iter().zip(b_tail).map(|(x, h)| x * h).sum();
    vector_sum + scalar_sum
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f32 = 1e-6;

    // -----------------------------------------------------------------------
    // Helper
    // -----------------------------------------------------------------------

    fn convolve_block(ir: &[f32], input: &[f32]) -> Vec<f32> {
        let mut c = DirectConvolver::new(ir);
        let mut out = vec![0.0f32; input.len()];
        c.process(input, &mut out);
        out
    }

    // -----------------------------------------------------------------------
    // Tests
    // -----------------------------------------------------------------------

    /// A unit-impulse IR {1.0} must pass the input through unchanged.
    #[test]
    fn unit_impulse_ir_is_identity() {
        let ir = [1.0f32];
        let input: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        let output = convolve_block(&ir, &input);
        for (x, y) in input.iter().zip(output.iter()) {
            assert!((x - y).abs() < EPSILON, "expected {x}, got {y}");
        }
    }

    /// A two-tap IR {0.0, 1.0} is a one-sample delay.
    /// output[0] must be 0 (silence in history), output[i] = input[i-1].
    #[test]
    fn two_tap_delay_ir() {
        let ir = [0.0f32, 1.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let expected = [0.0f32, 1.0, 2.0, 3.0]; // shifted by one
        let output = convolve_block(&ir, &input);
        for (e, y) in expected.iter().zip(output.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    /// Zero latency: output[0] must use input[0], not a future sample.
    /// With IR = {1.0}, output[0] == input[0] exactly.
    #[test]
    fn output_zero_uses_input_zero() {
        let ir = [1.0f32];
        let input = [42.0f32, 0.0, 0.0];
        let output = convolve_block(&ir, &input);
        assert!((output[0] - 42.0).abs() < EPSILON);
    }

    /// Known convolution: input = [1, 2, 3, 4], IR = [1, 2].
    /// y[n] = h[0]*x[n] + h[1]*x[n-1]
    /// y = [1*1+2*0, 1*2+2*1, 1*3+2*2, 1*4+2*3] = [1, 4, 7, 10]
    #[test]
    fn known_two_tap_convolution() {
        let ir = [1.0f32, 2.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let expected = [1.0f32, 4.0, 7.0, 10.0];
        let output = convolve_block(&ir, &input);
        for (e, y) in expected.iter().zip(output.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    /// State persists correctly across consecutive block calls.
    /// Feed two blocks of {1,1,1,1} through a two-tap IR {1, 1}.
    /// Block 1 output: [1, 2, 2, 2]  (history starts empty)
    /// Block 2 output: [2, 2, 2, 2]  (history carries x[3]=1 from block 1)
    #[test]
    fn state_persists_across_blocks() {
        let ir = [1.0f32, 1.0];
        let mut conv = DirectConvolver::new(&ir);
        let block = [1.0f32; 4];

        let mut out1 = [0.0f32; 4];
        conv.process(&block, &mut out1);
        assert!((out1[0] - 1.0).abs() < EPSILON); // h[0]*1 + h[1]*0
        assert!((out1[1] - 2.0).abs() < EPSILON); // h[0]*1 + h[1]*1
        assert!((out1[2] - 2.0).abs() < EPSILON);
        assert!((out1[3] - 2.0).abs() < EPSILON);

        let mut out2 = [0.0f32; 4];
        conv.process(&block, &mut out2);
        // History carries 1.0 from the last sample of block 1.
        assert!((out2[0] - 2.0).abs() < EPSILON);
        assert!((out2[1] - 2.0).abs() < EPSILON);
    }

    /// `reset()` must clear the sample history without reallocation.
    /// After reset, the output is the same as if the convolver was freshly created.
    #[test]
    fn reset_clears_history() {
        let ir = [1.0f32, 1.0];
        let mut conv = DirectConvolver::new(&ir);

        // Prime with non-zero samples.
        let mut scratch = [0.0f32; 4];
        conv.process(&[1.0; 4], &mut scratch);

        conv.reset();

        // Output must now match a fresh convolver.
        let input = [3.0f32, 5.0, 7.0];
        let mut after_reset = [0.0f32; 3];
        conv.process(&input, &mut after_reset);

        let expected = convolve_block(&ir, &input);
        for (e, y) in expected.iter().zip(after_reset.iter()) {
            assert!((e - y).abs() < EPSILON, "expected {e}, got {y}");
        }
    }

    /// A non-finite input sample is treated as silence: it must not poison
    /// the history for the next `head_len` outputs.
    #[test]
    fn non_finite_input_is_flushed_from_history() {
        let ir = [0.5f32, 0.25, 0.125];
        let mut conv = DirectConvolver::new(&ir);

        let input = [1.0f32, f32::NAN, 2.0, f32::INFINITY, 3.0, 0.0, 0.0];
        let mut output = [0.0f32; 7];
        conv.process(&input, &mut output);

        let sanitised = [1.0f32, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0];
        let expected = convolve_block(&ir, &sanitised);
        for (exp, got) in expected.iter().zip(output.iter()) {
            assert!((exp - got).abs() < EPSILON, "expected {exp}, got {got}");
        }
    }

    /// Empty IR must produce silence without panicking.
    #[test]
    fn empty_ir_produces_silence() {
        let mut conv = DirectConvolver::new(&[]);
        let input = [1.0f32, 2.0, 3.0];
        let mut output = [0.0f32; 3];
        conv.process(&input, &mut output);
        for &y in &output {
            assert_eq!(y, 0.0);
        }
    }

    /// Regression: three-tap IR with distinct coefficients.  Exercises the
    /// window ordering that the doubled-buffer trick must preserve.  A
    /// forward-advancing cursor scrambles the middle sample and produces
    /// [1, 102, 213, 324] instead of [1, 12, 123, 234].
    #[test]
    fn three_tap_convolution() {
        // y[n] = x[n] + 10*x[n-1] + 100*x[n-2]
        let ir = [1.0f32, 10.0, 100.0];
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let expected = [1.0f32, 12.0, 123.0, 234.0];
        let output = convolve_block(&ir, &input);
        for (i, (e, y)) in expected.iter().zip(output.iter()).enumerate() {
            assert!((e - y).abs() < EPSILON, "y[{i}]: expected {e}, got {y}");
        }
    }

    /// Four-tap IR spanning a full buffer cycle then wrapping through it.
    /// Verifies correctness across multiple wraps of the doubled-buffer cursor.
    #[test]
    fn four_tap_convolution_across_wraps() {
        // y[n] = x[n] + 2*x[n-1] + 3*x[n-2] + 4*x[n-3]
        let ir = [1.0f32, 2.0, 3.0, 4.0];
        let input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // Manually computed reference:
        //  y[0] =  1
        //  y[1] =  2 + 2*1              =  4
        //  y[2] =  3 + 2*2 + 3*1        = 10
        //  y[3] =  4 + 2*3 + 3*2 + 4*1  = 20
        //  y[4] =  5 + 2*4 + 3*3 + 4*2  = 30
        //  y[5] =  6 + 2*5 + 3*4 + 4*3  = 40
        //  y[6] =  7 + 2*6 + 3*5 + 4*4  = 50
        //  y[7] =  8 + 2*7 + 3*6 + 4*5  = 60
        let expected = [1.0f32, 4.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let output = convolve_block(&ir, &input);
        for (i, (e, y)) in expected.iter().zip(output.iter()).enumerate() {
            assert!((e - y).abs() < EPSILON, "y[{i}]: expected {e}, got {y}");
        }
    }

    /// Eight-tap IR fed one sample at a time.  Confirms that per-sample calls
    /// (block_size == 1) produce the same output as a single big block —
    /// state must be identical to feeding the whole input in one shot.
    #[test]
    fn eight_tap_single_sample_matches_block() {
        let ir: Vec<f32> = (1..=8).map(|i| i as f32).collect(); // [1..8]
        let input: Vec<f32> = (1..=16).map(|i| i as f32).collect();

        // Reference: convolve as one block.
        let mut whole = DirectConvolver::new(&ir);
        let mut out_whole = vec![0.0f32; input.len()];
        whole.process(&input, &mut out_whole);

        // Compare against single-sample processing.
        let mut streamed = DirectConvolver::new(&ir);
        let mut out_streamed = vec![0.0f32; input.len()];
        for (i, &x) in input.iter().enumerate() {
            streamed.process(&[x], &mut out_streamed[i..i + 1]);
        }

        for (i, (a, b)) in out_whole.iter().zip(out_streamed.iter()).enumerate() {
            assert!(
                (a - b).abs() < EPSILON,
                "streamed y[{i}]={b} diverged from whole-block y[{i}]={a}"
            );
        }
    }

    /// Cross-check against a naïve O(N·L) reference convolution for a
    /// non-trivial IR.  Guards against algorithmic drift regardless of taps.
    #[test]
    fn matches_naive_reference() {
        let ir: Vec<f32> = [0.2, -0.5, 0.7, 0.1, -0.3, 0.9].to_vec();
        let input: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.37).sin()).collect();

        // Reference: naive time-domain convolution with zero prefix.
        let mut reference = vec![0.0f32; input.len()];
        for (n, r) in reference.iter_mut().enumerate() {
            for (k, &h) in ir.iter().enumerate() {
                if n >= k {
                    *r += h * input[n - k];
                }
            }
        }

        let output = convolve_block(&ir, &input);
        for (i, (r, y)) in reference.iter().zip(output.iter()).enumerate() {
            assert!((r - y).abs() < EPSILON, "y[{i}]: expected {r}, got {y}");
        }
    }

    /// `load_ir()` with a same-length IR clears history and uses new coefficients.
    #[test]
    fn load_ir_swaps_coefficients() {
        let mut conv = DirectConvolver::new(&[1.0f32]);
        // Prime with non-zero history (single-tap so history doesn't matter,
        // but load_ir must still clear write_pos correctly).
        let mut scratch = [0.0f32; 4];
        conv.process(&[9.0; 4], &mut scratch);

        conv.load_ir(&[2.0f32]);
        let mut out = [0.0f32; 2];
        conv.process(&[1.0, 1.0], &mut out);
        // h[0]=2 → output should be 2*1=2 each sample.
        assert!((out[0] - 2.0).abs() < EPSILON);
        assert!((out[1] - 2.0).abs() < EPSILON);
    }

    // -----------------------------------------------------------------------
    // SIMD dot-product kernel
    // -----------------------------------------------------------------------

    /// Deterministic, sign-varying test data (no `rand` dependency).
    fn wiggle(len: usize, seed: f32) -> Vec<f32> {
        (0..len)
            .map(|index| ((index as f32 + seed) * 0.734).sin() * (1.0 + (index % 5) as f32 * 0.3))
            .collect()
    }

    /// The kernel has three paths — full groups of `ACCUMULATORS` vectors,
    /// leftover whole vectors, and the `len % LANES` scalar tail.  Every
    /// length from 0 to past two full groups, plus the cab's 512 (and 513),
    /// must match an `f64` reference to f32 rounding.
    #[test]
    fn dot_matches_f64_reference_at_every_simd_edge_length() {
        let group = LANES * ACCUMULATORS;
        let lengths = (0..=2 * group + LANES + 3).chain([511, 512, 513]);
        for len in lengths {
            let taps = wiggle(len, 0.0);
            let coeffs = wiggle(len, 17.0);
            let reference: f64 = taps
                .iter()
                .zip(&coeffs)
                .map(|(&x, &h)| f64::from(x) * f64::from(h))
                .sum();
            let magnitude: f64 = taps
                .iter()
                .zip(&coeffs)
                .map(|(&x, &h)| (f64::from(x) * f64::from(h)).abs())
                .sum();
            let got = f64::from(dot(&taps, &coeffs));
            // f32 summation error scales with the sum of |terms|.
            let tolerance = 1e-6 * magnitude.max(1.0);
            assert!(
                (got - reference).abs() <= tolerance,
                "len {len}: got {got}, reference {reference}"
            );
        }
    }

    /// A `share_ir` twin shares the head, starts with silent history, and is
    /// unaffected when the original loads a new IR.
    #[test]
    fn share_ir_twin_has_own_history_and_survives_reload() {
        let ir = [0.5f32, 0.25, 0.125];
        let mut original = DirectConvolver::new(&ir);
        let mut scratch = [0.0f32; 4];
        original.process(&[9.0; 4], &mut scratch);

        let mut twin = original.share_ir();
        assert!(twin.shares_ir_with(&original));
        original.load_ir(&[1.0]);
        assert!(!twin.shares_ir_with(&original));

        let input = [1.0f32, 2.0, 0.0, 0.0];
        let mut out = [0.0f32; 4];
        twin.process(&input, &mut out);
        let expected = convolve_block(&ir, &input);
        for (got, want) in out.iter().zip(&expected) {
            assert!((got - want).abs() < EPSILON, "{out:?} vs {expected:?}");
        }
    }

    /// Like the old `zip`, the kernel works over the common prefix length.
    #[test]
    fn dot_uses_the_common_length() {
        let long: Vec<f32> = (1..=40).map(|value| value as f32).collect();
        let ones = vec![1.0f32; 35];
        // Σ 1..=35 = 630, the extra five taps of `long` are ignored.
        assert_eq!(dot(&long, &ones), 630.0);
        assert_eq!(dot(&ones, &long), 630.0);
        assert_eq!(dot(&[], &long), 0.0);
    }

    /// End to end: heads whose lengths hit each kernel path still convolve
    /// exactly (vs. an `f64` time-domain reference), across block wraps.
    #[test]
    fn convolution_matches_reference_for_simd_edge_head_lengths() {
        let input = wiggle(700, 3.0);
        for head_len in [1usize, 7, 8, 9, 31, 32, 33, 40, 64, 100, 512] {
            let ir = wiggle(head_len, 5.0);
            let mut conv = DirectConvolver::new(&ir);
            let mut output = vec![0.0f32; input.len()];
            // Uneven blocks so the history wraps at varying offsets.
            let mut start = 0;
            for chunk in [1usize, 63, 200, 436].into_iter().cycle() {
                if start == input.len() {
                    break;
                }
                let end = (start + chunk).min(input.len());
                conv.process(&input[start..end], &mut output[start..end]);
                start = end;
            }

            for (index, &got) in output.iter().enumerate() {
                let (mut reference, mut magnitude) = (0.0f64, 0.0f64);
                for (tap, &coeff) in ir.iter().enumerate().take(index + 1) {
                    let term = f64::from(coeff) * f64::from(input[index - tap]);
                    reference += term;
                    magnitude += term.abs();
                }
                let tolerance = 1e-6 * magnitude.max(1.0);
                assert!(
                    (f64::from(got) - reference).abs() <= tolerance,
                    "head {head_len}, y[{index}]: got {got}, reference {reference}"
                );
            }
        }
    }
}
