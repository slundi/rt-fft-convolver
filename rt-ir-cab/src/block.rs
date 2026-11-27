//! [`StereoBlockAdapter`] — the cab's host-buffer adapter: the shared
//! zero-latency [`DirectBlockAdapter`] around a [`CabProcessor`].
//!
//! [`CabProcessor::process`] accepts any length up to its `block_size` — its
//! [`HybridConvolver`](rt_fft_convolver::HybridConvolver)s split the samples
//! at partition boundaries internally — so the adapter only cuts long host
//! buffers into `≤ block_size` chunks and adds **no latency**.
//!
//! Build it with `inputs = 1` for mono in (fanned out to both convolvers) or
//! `inputs = 2` for stereo in; output is always stereo.

use rt_ir_plugin_core::{BlockProcessor, DirectBlockAdapter};

use crate::engine::CabProcessor;

/// Zero-latency, in-place adapter around a stereo [`CabProcessor`].
pub type StereoBlockAdapter = DirectBlockAdapter<CabProcessor>;

impl BlockProcessor for CabProcessor {
    type Params = ();

    fn block_size(&self) -> usize {
        CabProcessor::block_size(self)
    }

    fn num_outputs(&self) -> usize {
        self.num_channels()
    }

    fn process_block(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]], _: &()) {
        self.process(inputs, outputs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CabController;
    use crate::params::CabParams;
    use rt_ir_plugin_core::PreparedIr;

    const BLOCK: usize = 16;
    const SR: u32 = 48_000;

    /// Feed `left` / `right` through the adapter in place, cut into host
    /// buffers of the given lengths; returns the `(left, right)` outputs.
    fn run(
        adapter: &mut StereoBlockAdapter,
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
            let mut chans: [&mut [f32]; 2] = [&mut work_l[start..end], &mut work_r[start..end]];
            adapter.process_buffer(&mut chans, &());
            start = end;
        }
        (work_l, work_r)
    }

    #[test]
    fn reports_zero_latency() {
        let params = CabParams::default();
        let (_c, proc) = CabController::new(BLOCK, SR, 2, &params);
        let adapter = StereoBlockAdapter::new(proc, 1);
        assert_eq!(adapter.latency_samples(), 0);
    }

    #[test]
    fn dry_passthrough_is_undelayed_for_any_host_block() {
        // No IR loaded → dry passthrough (unity): the output must equal the
        // input sample for sample, whatever the host buffer lengths — shorter
        // than, equal to and longer than the block size.
        let params = CabParams::default();
        let (_c, proc) = CabController::new(BLOCK, SR, 2, &params);
        let mut adapter = StereoBlockAdapter::new(proc, 1);

        let input: Vec<f32> = (0..BLOCK * 5).map(|i| (i + 1) as f32).collect();
        let ignored = vec![0.0f32; input.len()];
        let (left, right) = run(&mut adapter, &input, &ignored, &[7, 20, 1, 16, 33]);
        assert_eq!(left, input);
        // Mono-in fans out to both channels identically.
        assert_eq!(right, input);
    }

    #[test]
    fn stereo_in_keeps_channels_independent() {
        // `inputs = 2`: the right host channel is a real input.
        let params = CabParams::default();
        let (_c, proc) = CabController::new(BLOCK, SR, 2, &params);
        let mut adapter = StereoBlockAdapter::new(proc, 2);

        let left: Vec<f32> = (0..BLOCK * 3).map(|i| i as f32).collect();
        let right: Vec<f32> = (0..BLOCK * 3).map(|i| -(i as f32)).collect();
        let (out_l, out_r) = run(&mut adapter, &left, &right, &[5, 21]);
        assert_eq!(out_l, left);
        assert_eq!(out_r, right);
    }

    #[test]
    fn convolved_impulse_starts_at_sample_zero() {
        // Wet path with a 3-tap IR, full wet, instant switch: the response to
        // an impulse must start at output index 0, not `block_size` samples
        // later.  (The always-on 20 Hz / 20 kHz EQ smears it over a few
        // samples, so check the onset and the energy concentration.)
        let params = CabParams {
            crossfade_ms: 0.0,
            low_cut_hz: 20.0,
            high_cut_hz: 20_000.0,
            ..CabParams::default()
        };
        let (mut controller, proc) = CabController::new(BLOCK, SR, 2, &params);
        let ir = vec![0.8f32, 0.4, 0.2];
        controller
            .load_slot(0, PreparedIr::from_channels(vec![ir], SR))
            .unwrap();
        controller.activate(0);
        let mut adapter = StereoBlockAdapter::new(proc, 1);

        let mut input = vec![0.0f32; BLOCK * 2];
        input[0] = 1.0;
        let (left, _) = run(&mut adapter, &input, &[0.0; BLOCK * 2], &[5]);
        assert!(left[0] > 0.5, "wet head missing at sample 0: {left:?}");
        let energy = |samples: &[f32]| samples.iter().map(|s| s * s).sum::<f32>();
        assert!(
            energy(&left[..4]) > 0.9 * energy(&left),
            "response not concentrated at the onset: {left:?}"
        );
    }
}
