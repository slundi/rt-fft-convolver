//! End-to-end integration tests driving `rt-ir-cab` through its public API:
//! build the controller/processor pair, load an IR, and render audio through
//! the fixed-block adapter exactly as the plugin wrapper does.

use rt_ir_cab::core::{PreparedIr, SlotEvent};
use rt_ir_cab::{CabController, CabParams, StereoBlockAdapter};

const BLOCK: usize = 32;
const SR: u32 = 48_000;

/// Scaled unit-impulse IR (convolution = multiply by `gain`).
fn impulse_ir(gain: f32) -> PreparedIr {
    let mut ir = vec![0.0f32; BLOCK];
    ir[0] = gain;
    PreparedIr::from_channels(vec![ir], SR)
}

fn flat_params() -> CabParams {
    CabParams {
        crossfade_ms: 0.0,
        low_cut_hz: 20.0,
        high_cut_hz: 20_000.0,
        ..CabParams::default()
    }
}

/// Drive one host-sized buffer through the adapter in place (mono in).
fn render(adapter: &mut StereoBlockAdapter, input: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut l = input.to_vec();
    let mut r = vec![0.0f32; input.len()];
    {
        let mut chans: [&mut [f32]; 2] = [&mut l, &mut r];
        adapter.process_buffer(&mut chans);
    }
    (l, r)
}

#[test]
fn loaded_cab_is_audible_from_the_first_sample() {
    let params = flat_params();
    let (mut controller, processor) = CabController::new(BLOCK, SR, 2, &params);
    controller.load_slot(0, impulse_ir(1.0)).unwrap();
    controller.activate(0);

    // The cab advertises zero latency: no block of silence up front.
    let mut adapter = StereoBlockAdapter::new(processor, false);
    assert_eq!(adapter.latency_samples(), 0);

    let input = vec![0.25f32; BLOCK];
    let (l0, r0) = render(&mut adapter, &input);
    assert!(l0.iter().chain(&r0).all(|&s| s.is_finite()));
    assert!(l0[0].abs() > 1e-4, "first output sample is silent");
    assert!(
        l0.iter().all(|&s| s.abs() > 1e-4),
        "expected audible output across the first block"
    );
}

/// Odd host buffer sizes (shorter and longer than the partition, varying
/// per call) render exactly like whole partitions — chunking is invisible.
#[test]
fn odd_host_buffer_sizes_match_whole_blocks() {
    let render_with = |chunks: &[usize]| -> Vec<f32> {
        let params = flat_params();
        let (mut controller, processor) = CabController::new(BLOCK, SR, 2, &params);
        // A multi-partition IR so both the direct head and the FFT tail run.
        let ir: Vec<f32> = (0..BLOCK * 5)
            .map(|k| 0.95f32.powi(k as i32) * if k % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        controller
            .load_slot(0, PreparedIr::from_channels(vec![ir], SR))
            .unwrap();
        controller.activate(0);
        let mut adapter = StereoBlockAdapter::new(processor, false);

        let total = BLOCK * 12;
        let input: Vec<f32> = (0..total).map(|n| (n as f32 * 0.13).sin() * 0.5).collect();
        let mut output = Vec::with_capacity(total);
        let mut start = 0;
        for &chunk in chunks.iter().cycle() {
            if start == total {
                break;
            }
            let end = (start + chunk).min(total);
            let (left, _) = render(&mut adapter, &input[start..end]);
            output.extend_from_slice(&left);
            start = end;
        }
        output
    };

    let whole = render_with(&[BLOCK]);
    let odd = render_with(&[1, 7, BLOCK + 9, 3, BLOCK * 2]);
    for (index, (got, want)) in odd.iter().zip(&whole).enumerate() {
        assert!((got - want).abs() < 1e-5, "sample {index}: {got} != {want}");
    }
}

#[test]
fn midi_program_change_selects_a_loaded_slot() {
    let params = flat_params();
    let (mut controller, processor) = CabController::new(BLOCK, SR, 2, &params);
    controller.load_slot(5, impulse_ir(2.0)).unwrap();

    // Program Change 5 routes to slot 5.
    assert_eq!(controller.handle_midi(SlotEvent::ProgramChange(5)), Some(5));

    let mut adapter = StereoBlockAdapter::new(processor, false);
    let input = vec![0.1f32; BLOCK];
    // The first rendered block picks up the activation.
    render(&mut adapter, &input);
    assert_eq!(adapter.processor_mut().active_slot(), 5);
}

#[test]
fn empty_bank_is_undelayed_dry_passthrough() {
    // No IR loaded anywhere → the plugin must pass audio (never silence),
    // with no added latency.
    let params = flat_params();
    let (_controller, processor) = CabController::new(BLOCK, SR, 2, &params);
    let mut adapter = StereoBlockAdapter::new(processor, false);

    let input: Vec<f32> = (0..BLOCK).map(|i| (i as f32) * 0.01).collect();
    let (l, r) = render(&mut adapter, &input);
    // Dry passthrough at unity → the very first block equals the input.
    for (i, (&got, &want)) in l.iter().zip(input.iter()).enumerate() {
        assert!((got - want).abs() < 1e-6, "sample {i}: {got} != {want}");
    }
    assert_eq!(l, r);
}
