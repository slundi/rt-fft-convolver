//! [`StereoBlockAdapter`] — the reverb's host-buffer adapter: the shared
//! fixed-block [`BufferedBlockAdapter`] around a [`ReverbProcessor`].
//!
//! The reverb's partitioned convolvers need whole `block_size` blocks, so the
//! adapter collects them and plays each result back one block later — a
//! constant `block_size` latency, reported to the host.  Stereo in, stereo
//! out (a mono host buffer feeds both inputs).

use rt_ir_plugin_core::{BlockProcessor, BufferedBlockAdapter};

use crate::engine::ReverbProcessor;

/// Fixed-block, in-place adapter around a stereo [`ReverbProcessor`]; build
/// it with `inputs = 2`.
pub type StereoBlockAdapter = BufferedBlockAdapter<ReverbProcessor>;

impl BlockProcessor for ReverbProcessor {
    type Params = ();

    fn block_size(&self) -> usize {
        ReverbProcessor::block_size(self)
    }

    fn num_outputs(&self) -> usize {
        2
    }

    fn process_block(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]], _: &()) {
        let (in_l, in_r) = (inputs[0], inputs.get(1).copied().unwrap_or(inputs[0]));
        let [out_l, out_r] = outputs else {
            return; // the buffered adapter always passes both outputs
        };
        self.process(in_l, in_r, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::ReverbController;
    use crate::params::ReverbParams;

    const BLOCK: usize = 16;
    const SR: u32 = 48_000;

    #[test]
    fn reports_block_size_latency() {
        let params = ReverbParams::default();
        let (_c, proc) = ReverbController::new(BLOCK, SR, &params);
        let adapter = StereoBlockAdapter::new(proc, 2);
        assert_eq!(adapter.latency_samples(), BLOCK);
    }

    #[test]
    fn dry_passthrough_delayed_by_one_block() {
        // No IR + dry 0 dB + wet disabled → the only effect is a block delay.
        let params = ReverbParams::default();
        let (_c, proc) = ReverbController::new(BLOCK, SR, &params);
        let mut adapter = StereoBlockAdapter::new(proc, 2);

        let total = BLOCK * 3;
        let input: Vec<f32> = (0..total).map(|i| (i + 1) as f32).collect();
        let mut work_l = input.clone();
        let mut work_r = input.clone();

        let mut start = 0;
        for chunk in [5usize, 19, total - 24] {
            let end = start + chunk;
            {
                let mut chans: [&mut [f32]; 2] = [&mut work_l[start..end], &mut work_r[start..end]];
                adapter.process_buffer(&mut chans, &());
            }
            start = end;
        }

        assert!(work_l[..BLOCK].iter().all(|&s| s == 0.0));
        for i in BLOCK..total {
            assert!((work_l[i] - input[i - BLOCK]).abs() < 1e-6, "L sample {i}");
            assert!((work_r[i] - input[i - BLOCK]).abs() < 1e-6, "R sample {i}");
        }
    }

    /// Host buffer sizes are invisible: with a real (multi-block) IR,
    /// one-sample buffers and uneven chunks that straddle block boundaries
    /// produce bit-identical stereo output.
    #[test]
    fn host_buffer_size_does_not_change_output() {
        let params = ReverbParams {
            crossfade_ms: 0.0,
            ..ReverbParams::default()
        };
        let total = BLOCK * 20;
        let in_l: Vec<f32> = (0..total).map(|n| (n as f32 * 0.21).sin()).collect();
        let in_r: Vec<f32> = (0..total).map(|n| (n as f32 * 0.13).cos() * 0.5).collect();

        let render = |chunks: &[usize]| -> (Vec<f32>, Vec<f32>) {
            let (mut controller, proc) = ReverbController::new(BLOCK, SR, &params);
            let ir: Vec<f32> = (0..BLOCK * 3).map(|k| 0.8f32.powi(k as i32)).collect();
            controller
                .load_slot(
                    0,
                    crate::core::PreparedIr::from_channels(vec![ir.clone(), ir], SR),
                )
                .unwrap();
            controller.activate(0);
            let mut adapter = StereoBlockAdapter::new(proc, 2);
            let (mut work_l, mut work_r) = (in_l.clone(), in_r.clone());
            let mut start = 0;
            for &chunk in chunks.iter().cycle() {
                if start == total {
                    break;
                }
                let end = (start + chunk).min(total);
                let mut chans: [&mut [f32]; 2] = [&mut work_l[start..end], &mut work_r[start..end]];
                adapter.process_buffer(&mut chans, &());
                start = end;
            }
            (work_l, work_r)
        };

        let per_sample = render(&[1]);
        assert!(per_sample.0.iter().any(|s| s.abs() > 0.1), "silent output");
        assert_eq!(render(&[7, BLOCK, 33, 5, 1, BLOCK * 4]), per_sample);
        assert_eq!(render(&[total]), per_sample);
    }
}
