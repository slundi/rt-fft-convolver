//! [`MonoBlockAdapter`] — the neural amp's host-buffer adapter: the shared
//! fixed-block [`BufferedBlockAdapter`] around a [`NeuralAmpProcessor`].
//!
//! [`NeuralAmpProcessor::process`] renders exactly `block_size` samples per
//! call (its [`SlotCrossfader`](rt_ir_plugin_core::SlotCrossfader) state and
//! scratch are block-sized), so the adapter collects whole blocks and plays
//! each result back one block later — a constant `block_size` latency,
//! reported to the host.
//!
//! Neural amp models are inherently mono: build it with `inputs = 1`; one
//! output, written to the first host channel.

use rt_ir_plugin_core::{BlockProcessor, BufferedBlockAdapter};

use crate::engine::NeuralAmpProcessor;
use crate::params::NeuralAmpParams;

/// Fixed-block, in-place adapter around a mono [`NeuralAmpProcessor`].
pub type MonoBlockAdapter = BufferedBlockAdapter<NeuralAmpProcessor>;

impl BlockProcessor for NeuralAmpProcessor {
    type Params = NeuralAmpParams;

    fn block_size(&self) -> usize {
        NeuralAmpProcessor::block_size(self)
    }

    fn num_outputs(&self) -> usize {
        1
    }

    fn process_block(
        &mut self,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
        params: &NeuralAmpParams,
    ) {
        self.process(inputs[0], outputs[0], params);
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::NeuralAmpController;

    /// Adapter reports `block_size` samples of latency.
    #[test]
    fn latency_matches_block_size() {
        let params = NeuralAmpParams::default();
        let block_size = 32;
        let (_controller, processor) = NeuralAmpController::new(block_size, 48_000, &params);
        let adapter = MonoBlockAdapter::new(processor, 1);
        assert_eq!(adapter.latency_samples(), block_size);
    }

    /// After the block latency has drained, output = input at defaults
    /// (dry pass-through with unity gains).
    #[test]
    fn output_equals_input_after_latency() {
        let params = NeuralAmpParams::default();
        let block_size = 8;
        let (_controller, processor) = NeuralAmpController::new(block_size, 48_000, &params);
        let mut adapter = MonoBlockAdapter::new(processor, 1);

        // First `block_size` samples: primed with the silent output buffer.
        // Subsequent samples should match the earlier inputs (delayed by
        // `block_size`).
        let stream: Vec<f32> = (0..3 * block_size)
            .map(|index| index as f32 * 0.01)
            .collect();
        let mut buffer = stream.clone();
        adapter.process_buffer(&mut [buffer.as_mut_slice()], &params);

        // Positions 0..block_size are latency (silence).
        for value in &buffer[..block_size] {
            assert!(value.abs() < 1e-6);
        }
        // Positions block_size..(3*block_size) equal the first
        // (2*block_size) inputs.
        for (index, produced) in buffer[block_size..].iter().enumerate() {
            let expected = stream[index];
            assert!(
                (produced - expected).abs() < 1e-5,
                "sample {index}: expected {expected}, got {produced}"
            );
        }
    }

    /// Host buffer sizes are invisible: one-sample buffers and uneven chunks
    /// that straddle block boundaries (shorter, equal, longer than a block)
    /// produce bit-identical output.
    #[test]
    fn host_buffer_size_does_not_change_output() {
        let block_size = 16;
        let params = NeuralAmpParams {
            input_gain_db: -3.0,
            output_gain_db: 2.0,
            mix: 0.6,
            ..NeuralAmpParams::default()
        };
        let stream: Vec<f32> = (0..block_size * 12)
            .map(|index| (index as f32 * 0.17).sin() * 0.7)
            .collect();

        let render = |chunks: &[usize]| -> Vec<f32> {
            let (_controller, processor) = NeuralAmpController::new(block_size, 48_000, &params);
            let mut adapter = MonoBlockAdapter::new(processor, 1);
            let mut buffer = stream.clone();
            let mut start = 0;
            for &chunk in chunks.iter().cycle() {
                if start == buffer.len() {
                    break;
                }
                let end = (start + chunk).min(buffer.len());
                adapter.process_buffer(&mut [&mut buffer[start..end]], &params);
                start = end;
            }
            buffer
        };

        let per_sample = render(&[1]);
        assert_eq!(render(&[7, 16, 33, 5, 1, 64]), per_sample);
        assert_eq!(render(&[block_size * 12]), per_sample);
    }
}
