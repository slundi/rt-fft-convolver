//! Host-buffer adapters: bridge a host's variable-length, in-place channel
//! buffers to a block-based processor.
//!
//! Hosts hand out buffers of any length (changing from call to call), with
//! input and output aliased in the same slices.  Processors render blocks of
//! at most `block_size` samples.  Two adapters cover the plugins' needs:
//!
//! | adapter                  | blocks fed to the processor | latency      |
//! |--------------------------|-----------------------------|--------------|
//! | [`DirectBlockAdapter`]   | any length `≤ block_size`   | **0**        |
//! | [`BufferedBlockAdapter`] | exactly `block_size`        | `block_size` |
//!
//! Use the direct adapter when the processor accepts short blocks (the cab's
//! `HybridConvolver` splits them at partition boundaries itself); use the
//! buffered one when it needs whole blocks (uniform / non-uniform FFT
//! engines, block-based crossfades).
//!
//! # Channel mapping
//!
//! Each adapter is built for a number of **inputs** it reads from the host
//! channels (`channels[0..inputs]`); a host buffer with fewer channels feeds
//! its last channel to the missing inputs (mono fan-out).  The processor's
//! [`BlockProcessor::num_outputs`] outputs are written back to as many host
//! channels as exist; extra outputs are dropped.
//!
//! # Real-time safety
//!
//! All scratch is sized at construction: `process_buffer` never allocates,
//! locks or panics in release builds.

/// Upper bound on input / output channels, so per-call slice tables live on
/// the stack instead of the heap.
pub const MAX_CHANNELS: usize = 8;

/// A block-based processor an adapter can drive.
pub trait BlockProcessor {
    /// Per-call parameters forwarded from `process_buffer` (`()` when the
    /// processor caches its parameters itself).
    type Params: ?Sized;

    /// Longest block [`process_block`](Self::process_block) accepts — and
    /// the exact length a [`BufferedBlockAdapter`] always feeds it.
    fn block_size(&self) -> usize;

    /// Number of output channels the processor renders.
    fn num_outputs(&self) -> usize;

    /// Render one block.  Every slice has the same length (`≤ block_size`);
    /// `inputs` holds the adapter's configured input count and `outputs`
    /// at most [`num_outputs`](Self::num_outputs) channels.  Must overwrite
    /// the outputs and be real-time safe.
    fn process_block(
        &mut self,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
        params: &Self::Params,
    );
}

/// Shortest common length of the host channels.
fn host_len(channels: &[&mut [f32]]) -> usize {
    channels
        .iter()
        .map(|channel| channel.len())
        .min()
        .unwrap_or(0)
}

/// Copy `channels[..][host]` into `staging[..][block]`, feeding the last host
/// channel to inputs the host buffer lacks.
fn stage_inputs(
    staging: &mut [Vec<f32>],
    channels: &[&mut [f32]],
    host: std::ops::Range<usize>,
    block: std::ops::Range<usize>,
) {
    let last = channels.len() - 1;
    for (index, buffer) in staging.iter_mut().enumerate() {
        buffer[block.clone()].copy_from_slice(&channels[index.min(last)][host.clone()]);
    }
}

/// Stack table of `buffers[i][..len]` slices.
fn input_table(buffers: &[Vec<f32>], len: usize) -> [&[f32]; MAX_CHANNELS] {
    let mut table: [&[f32]; MAX_CHANNELS] = [&[]; MAX_CHANNELS];
    for (slot, buffer) in table.iter_mut().zip(buffers) {
        *slot = &buffer[..len];
    }
    table
}

// ─── Zero-latency adapter ─────────────────────────────────────────────────────

/// Zero-latency adapter: cuts host buffers into chunks of at most
/// `block_size` samples and renders each straight back into the host
/// channels.  For processors that accept blocks of any length.
pub struct DirectBlockAdapter<P: BlockProcessor> {
    processor: P,
    block_size: usize,
    /// Copy of the current chunk's inputs (host buffers are in place).
    inputs: Vec<Vec<f32>>,
}

impl<P: BlockProcessor> DirectBlockAdapter<P> {
    /// Wrap `processor`, reading `inputs` host channels.
    ///
    /// **Allocates** — off-RT only.
    ///
    /// # Panics
    ///
    /// Panics unless `1 ≤ inputs ≤ MAX_CHANNELS` and the processor's outputs
    /// fit in `MAX_CHANNELS`.
    pub fn new(processor: P, inputs: usize) -> Self {
        assert!((1..=MAX_CHANNELS).contains(&inputs), "inputs out of range");
        assert!(processor.num_outputs() <= MAX_CHANNELS, "too many outputs");
        let block_size = processor.block_size();
        assert!(block_size > 0, "block_size must be > 0");
        Self {
            processor,
            block_size,
            inputs: vec![vec![0.0; block_size]; inputs],
        }
    }

    /// Latency the adapter adds, in samples: always `0`.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// Borrow the wrapped processor (parameter updates, meters, …).
    #[inline]
    pub fn processor_mut(&mut self) -> &mut P {
        &mut self.processor
    }

    /// Process a host buffer **in place**, one slice per channel.  Accepts
    /// any length — feed it `nice_plug::buffer::Buffer::as_slice` directly.
    ///
    /// **Real-time safe** — no allocation.
    pub fn process_buffer(&mut self, channels: &mut [&mut [f32]], params: &P::Params) {
        if channels.is_empty() {
            return;
        }
        let len = host_len(channels);
        let outputs = self.processor.num_outputs().min(channels.len());

        let mut start = 0;
        while start < len {
            let take = self.block_size.min(len - start);
            let host = start..start + take;
            stage_inputs(&mut self.inputs, channels, host.clone(), 0..take);

            let inputs = input_table(&self.inputs, take);
            let mut table: [&mut [f32]; MAX_CHANNELS] = Default::default();
            for (slot, channel) in table.iter_mut().zip(channels.iter_mut()) {
                *slot = &mut channel[host.clone()];
            }
            self.processor.process_block(
                &inputs[..self.inputs.len()],
                &mut table[..outputs],
                params,
            );
            start += take;
        }
    }
}

// ─── Fixed-block adapter ──────────────────────────────────────────────────────

/// Fixed-block adapter: collects host samples into whole `block_size`
/// blocks, renders each, and plays the result back one block later — a
/// constant latency of `block_size` samples, to report to the host.  For
/// processors that need whole blocks.
pub struct BufferedBlockAdapter<P: BlockProcessor> {
    processor: P,
    block_size: usize,
    /// The block of input being collected, per input.
    inputs: Vec<Vec<f32>>,
    /// The last rendered block being played back, per processor output.
    outputs: Vec<Vec<f32>>,
    /// Fill / drain position inside the current block (`0..block_size`).
    pos: usize,
}

impl<P: BlockProcessor> BufferedBlockAdapter<P> {
    /// Wrap `processor`, reading `inputs` host channels.
    ///
    /// **Allocates** — off-RT only.
    ///
    /// # Panics
    ///
    /// Panics unless `1 ≤ inputs ≤ MAX_CHANNELS` and the processor's outputs
    /// fit in `MAX_CHANNELS`.
    pub fn new(processor: P, inputs: usize) -> Self {
        assert!((1..=MAX_CHANNELS).contains(&inputs), "inputs out of range");
        let num_outputs = processor.num_outputs();
        assert!(num_outputs <= MAX_CHANNELS, "too many outputs");
        let block_size = processor.block_size();
        assert!(block_size > 0, "block_size must be > 0");
        Self {
            processor,
            block_size,
            inputs: vec![vec![0.0; block_size]; inputs],
            // Primed with silence: the first `block_size` outputs are the
            // reported latency.
            outputs: vec![vec![0.0; block_size]; num_outputs],
            pos: 0,
        }
    }

    /// Latency the adapter adds, in samples (the block size).
    #[inline]
    pub fn latency_samples(&self) -> usize {
        self.block_size
    }

    /// Borrow the wrapped processor (parameter updates, meters, …).
    #[inline]
    pub fn processor_mut(&mut self) -> &mut P {
        &mut self.processor
    }

    /// Process a host buffer **in place**, one slice per channel.  Accepts
    /// any length — feed it `nice_plug::buffer::Buffer::as_slice` directly.
    ///
    /// Walks the buffer in segments ending at the next block boundary: each
    /// segment is staged (before being overwritten), replaced by the matching
    /// span of the previous block's output, and a full block is rendered.
    ///
    /// **Real-time safe** — no allocation.
    pub fn process_buffer(&mut self, channels: &mut [&mut [f32]], params: &P::Params) {
        if channels.is_empty() {
            return;
        }
        let len = host_len(channels);

        let mut start = 0;
        while start < len {
            let take = (self.block_size - self.pos).min(len - start);
            let host = start..start + take;
            let block = self.pos..self.pos + take;

            stage_inputs(&mut self.inputs, channels, host.clone(), block.clone());
            for (channel, rendered) in channels.iter_mut().zip(&self.outputs) {
                channel[host.clone()].copy_from_slice(&rendered[block.clone()]);
            }

            self.pos += take;
            start += take;
            if self.pos == self.block_size {
                self.render(params);
                self.pos = 0;
            }
        }
    }

    /// Render the collected block into the playback buffers.
    fn render(&mut self, params: &P::Params) {
        let (input_count, output_count) = (self.inputs.len(), self.outputs.len());
        let inputs = input_table(&self.inputs, self.block_size);
        let mut table: [&mut [f32]; MAX_CHANNELS] = Default::default();
        for (slot, buffer) in table.iter_mut().zip(self.outputs.iter_mut()) {
            *slot = buffer.as_mut_slice();
        }
        self.processor
            .process_block(&inputs[..input_count], &mut table[..output_count], params);
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Test processor: `out[c] = gain · (input c, or the last input)`, plus a
    /// running sample counter on channel 0 so state across calls is visible.
    /// Records every block length it is handed.
    struct Probe {
        block_size: usize,
        outputs: usize,
        gain: f32,
        counter: f32,
        seen: Vec<usize>,
    }

    impl Probe {
        fn new(block_size: usize, outputs: usize) -> Self {
            Self {
                block_size,
                outputs,
                gain: 1.0,
                counter: 0.0,
                // Pre-sized so recording never reallocates mid-test.
                seen: Vec::with_capacity(4096),
            }
        }
    }

    impl BlockProcessor for Probe {
        type Params = f32; // extra offset added to every sample

        fn block_size(&self) -> usize {
            self.block_size
        }

        fn num_outputs(&self) -> usize {
            self.outputs
        }

        fn process_block(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]], offset: &f32) {
            let len = inputs[0].len();
            self.seen.push(len);
            for (index, output) in outputs.iter_mut().enumerate() {
                let input = inputs[index.min(inputs.len() - 1)];
                for (sample, (&value, step)) in output.iter_mut().zip(input.iter().zip(0..)) {
                    let ramp = if index == 0 {
                        self.counter + step as f32
                    } else {
                        0.0
                    };
                    *sample = self.gain * value + offset + ramp * 1e-3;
                }
            }
            self.counter += len as f32;
        }
    }

    /// Render `left`/`right` (stereo host buffer) through `process` in host
    /// buffers of the given lengths.
    fn render_stereo(
        mut process: impl FnMut(&mut [&mut [f32]]),
        left: &[f32],
        right: &[f32],
        chunks: &[usize],
    ) -> (Vec<f32>, Vec<f32>) {
        let (mut work_l, mut work_r) = (left.to_vec(), right.to_vec());
        let mut start = 0;
        for &chunk in chunks.iter().cycle() {
            if start == left.len() {
                break;
            }
            let end = (start + chunk).min(left.len());
            let mut channels: [&mut [f32]; 2] = [&mut work_l[start..end], &mut work_r[start..end]];
            process(&mut channels);
            start = end;
        }
        (work_l, work_r)
    }

    fn signals(len: usize) -> (Vec<f32>, Vec<f32>) {
        let left = (0..len).map(|n| (n as f32 * 0.3).sin()).collect();
        let right = (0..len).map(|n| (n as f32 * 0.7).cos() * 0.5).collect();
        (left, right)
    }

    #[test]
    fn direct_adapter_is_undelayed_and_chunk_invariant() {
        let (left, right) = signals(100);
        let render = |chunks: &[usize]| {
            let mut adapter = DirectBlockAdapter::new(Probe::new(16, 2), 2);
            assert_eq!(adapter.latency_samples(), 0);
            let out = render_stereo(|ch| adapter.process_buffer(ch, &0.5), &left, &right, chunks);
            let seen = adapter.processor_mut().seen.clone();
            (out, seen)
        };

        let ((out_l, out_r), seen) = render(&[7, 40, 1, 16, 36]);
        // Zero latency: sample n depends on input n.
        for n in 0..left.len() {
            let expected_l = left[n] + 0.5 + n as f32 * 1e-3;
            assert!((out_l[n] - expected_l).abs() < 1e-5, "L[{n}]");
            assert!((out_r[n] - (right[n] + 0.5)).abs() < 1e-6, "R[{n}]");
        }
        // Long host buffers are cut to ≤ block_size.
        assert!(seen.iter().all(|&len| (1..=16).contains(&len)), "{seen:?}");
        assert_eq!(seen.iter().sum::<usize>(), left.len());
        // Same result for one-sample buffers.
        assert_eq!(render(&[1]).0, (out_l, out_r));
    }

    #[test]
    fn buffered_adapter_delays_by_one_block_and_feeds_whole_blocks() {
        let block = 16;
        let (left, right) = signals(block * 7);
        let render = |chunks: &[usize]| {
            let mut adapter = BufferedBlockAdapter::new(Probe::new(block, 2), 2);
            assert_eq!(adapter.latency_samples(), block);
            let out = render_stereo(
                |ch| adapter.process_buffer(ch, &0.25),
                &left,
                &right,
                chunks,
            );
            let seen = adapter.processor_mut().seen.clone();
            (out, seen)
        };

        let ((out_l, out_r), seen) = render(&[5, 19, 1, 33, 16]);
        assert!(
            out_l[..block]
                .iter()
                .chain(&out_r[..block])
                .all(|&s| s == 0.0)
        );
        for n in block..left.len() {
            let source = n - block;
            let expected_l = left[source] + 0.25 + source as f32 * 1e-3;
            assert!((out_l[n] - expected_l).abs() < 1e-5, "L[{n}]");
            assert!((out_r[n] - (right[source] + 0.25)).abs() < 1e-6, "R[{n}]");
        }
        assert!(seen.iter().all(|&len| len == block), "{seen:?}");
        assert_eq!(render(&[1]).0, (out_l, out_r));
        assert_eq!(render(&[left.len()]).0, render(&[1]).0);
    }

    /// Fewer host channels than inputs: the last host channel feeds the
    /// missing inputs; outputs beyond the host channels are dropped.
    #[test]
    fn channel_mapping_fans_out_and_drops() {
        let mut direct = DirectBlockAdapter::new(Probe::new(8, 2), 2);
        let mut mono = vec![1.0f32, 2.0, 3.0];
        direct.process_buffer(&mut [mono.as_mut_slice()], &0.0);
        assert_eq!(mono, [1.0, 2.001, 3.002]); // only output 0 written

        // One input on a stereo host buffer: channel 1 is never read as input.
        let mut adapter = DirectBlockAdapter::new(Probe::new(8, 2), 1);
        let (mut left, mut right) = (vec![1.0f32; 4], vec![9.0f32; 4]);
        adapter.process_buffer(&mut [left.as_mut_slice(), right.as_mut_slice()], &0.0);
        assert!(
            right.iter().all(|&s| s == 1.0),
            "right fed from left: {right:?}"
        );
    }

    #[test]
    fn empty_host_buffers_are_ignored() {
        let mut direct = DirectBlockAdapter::new(Probe::new(8, 1), 1);
        direct.process_buffer(&mut [], &0.0);
        direct.process_buffer(&mut [&mut []], &0.0);
        let mut buffered = BufferedBlockAdapter::new(Probe::new(8, 1), 1);
        buffered.process_buffer(&mut [], &0.0);
        buffered.process_buffer(&mut [&mut []], &0.0);
        assert!(direct.processor_mut().seen.is_empty());
        assert!(buffered.processor_mut().seen.is_empty());
    }

    #[test]
    #[should_panic(expected = "inputs out of range")]
    fn zero_inputs_is_rejected() {
        let _ = DirectBlockAdapter::new(Probe::new(8, 1), 0);
    }
}
