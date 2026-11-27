//! [`StereoBlockAdapter`] — bridges a host's variable-length, in-place
//! buffers to the [`CabProcessor`] with **zero latency**.
//!
//! Hosts hand out buffers of any length (and the length can change block to
//! block).  [`CabProcessor::process`] accepts any length up to its
//! `block_size` — its [`HybridConvolver`](rt_fft_convolver::HybridConvolver)s
//! split the samples at partition boundaries internally — so the adapter only
//! has to cut long host buffers into `≤ block_size` chunks.  Nothing is
//! buffered, so no latency is added: the direct head of the convolver answers
//! within the same sample.
//!
//! Host buffers are in place (input aliased with output), so each chunk's
//! input is copied to scratch before the processor overwrites the channel.
//! Output is always stereo (the cab's fixed I/O); input may be mono or
//! stereo.  All scratch is pre-allocated, so [`process_buffer`] never
//! allocates.
//!
//! [`process_buffer`]: StereoBlockAdapter::process_buffer

use crate::engine::CabProcessor;

/// Zero-latency, in-place adapter around a stereo [`CabProcessor`].
pub struct StereoBlockAdapter {
    proc: CabProcessor,
    block_size: usize,
    stereo_in: bool,

    // Copy of the current chunk's input (left + right), `block_size` long.
    in_l: Vec<f32>,
    in_r: Vec<f32>,
}

impl StereoBlockAdapter {
    /// Wrap `proc` (which must have been built for **2 output channels**).
    ///
    /// `stereo_in` selects whether the second channel is read as an
    /// independent input or the mono left input is fanned out to both
    /// convolvers.
    pub fn new(proc: CabProcessor, stereo_in: bool) -> Self {
        let block_size = proc.block_size();
        Self {
            proc,
            block_size,
            stereo_in,
            in_l: vec![0.0; block_size],
            in_r: vec![0.0; block_size],
        }
    }

    /// Latency the adapter introduces, in samples: always `0`.
    #[inline]
    pub fn latency_samples(&self) -> usize {
        0
    }

    /// Borrow the wrapped processor (e.g. to apply parameter updates).
    #[inline]
    pub fn processor_mut(&mut self) -> &mut CabProcessor {
        &mut self.proc
    }

    /// Process a host buffer **in place**, one channel slice per element.
    ///
    /// `channels[0]` is the left channel and `channels[1]` (if present) the
    /// right; each is read as input and overwritten with the output of the
    /// same samples.  Extra channels are ignored.  Accepts any length — this
    /// is fed directly from `nih_plug::buffer::Buffer::as_slice`.
    ///
    /// **Real-time safe** — no allocation.
    pub fn process_buffer(&mut self, channels: &mut [&mut [f32]]) {
        let len = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let Some((left, rest)) = channels.split_first_mut() else {
            return;
        };
        let mut right = rest.first_mut();

        let mut start = 0;
        while start < len {
            let end = (start + self.block_size).min(len);
            let take = end - start;

            // Snapshot the input before the processor overwrites the
            // (aliased) host channels.
            self.in_l[..take].copy_from_slice(&left[start..end]);
            let stereo = self.stereo_in && right.is_some();
            if stereo && let Some(right) = right.as_deref() {
                self.in_r[..take].copy_from_slice(&right[start..end]);
            }

            let left_out = &mut left[start..end];
            match right.as_deref_mut() {
                Some(right) => {
                    let mut outs: [&mut [f32]; 2] = [left_out, &mut right[start..end]];
                    if stereo {
                        let ins: [&[f32]; 2] = [&self.in_l[..take], &self.in_r[..take]];
                        self.proc.process(&ins, &mut outs);
                    } else {
                        let ins: [&[f32]; 1] = [&self.in_l[..take]];
                        self.proc.process(&ins, &mut outs);
                    }
                }
                // Mono host buffer: render the left output only.
                None => {
                    let ins: [&[f32]; 1] = [&self.in_l[..take]];
                    let mut outs: [&mut [f32]; 1] = [left_out];
                    self.proc.process(&ins, &mut outs);
                }
            }
            start = end;
        }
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

    /// Feed `input` (mono-in) through the adapter in place, cut into host
    /// buffers of the given lengths; returns the `(left, right)` outputs.
    fn run(
        adapter: &mut StereoBlockAdapter,
        input: &[f32],
        chunks: &[usize],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut work_l = input.to_vec();
        let mut work_r = vec![0.0f32; input.len()];
        let mut start = 0;
        for &chunk in chunks.iter().cycle() {
            if start == input.len() {
                break;
            }
            let end = (start + chunk).min(input.len());
            let mut chans: [&mut [f32]; 2] = [&mut work_l[start..end], &mut work_r[start..end]];
            adapter.process_buffer(&mut chans);
            start = end;
        }
        (work_l, work_r)
    }

    #[test]
    fn reports_zero_latency() {
        let params = CabParams::default();
        let (_c, proc) = CabController::new(BLOCK, SR, 2, &params);
        let adapter = StereoBlockAdapter::new(proc, false);
        assert_eq!(adapter.latency_samples(), 0);
    }

    #[test]
    fn dry_passthrough_is_undelayed_for_any_host_block() {
        // No IR loaded → dry passthrough (unity): the output must equal the
        // input sample for sample, whatever the host buffer lengths — shorter
        // than, equal to and longer than the block size.
        let params = CabParams::default();
        let (_c, proc) = CabController::new(BLOCK, SR, 2, &params);
        let mut adapter = StereoBlockAdapter::new(proc, false);

        let input: Vec<f32> = (0..BLOCK * 5).map(|i| (i + 1) as f32).collect();
        let (left, right) = run(&mut adapter, &input, &[7, 20, 1, 16, 33]);
        assert_eq!(left, input);
        // Mono-in fans out to both channels identically.
        assert_eq!(right, input);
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
        let mut adapter = StereoBlockAdapter::new(proc, false);

        let mut input = vec![0.0f32; BLOCK * 2];
        input[0] = 1.0;
        let (left, _) = run(&mut adapter, &input, &[5]);
        assert!(left[0] > 0.5, "wet head missing at sample 0: {left:?}");
        let energy = |samples: &[f32]| samples.iter().map(|s| s * s).sum::<f32>();
        assert!(
            energy(&left[..4]) > 0.9 * energy(&left),
            "response not concentrated at the onset: {left:?}"
        );
    }
}
