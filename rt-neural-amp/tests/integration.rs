//! End-to-end: model file on disk → controller → audio-thread processor.
//!
//! Uses `rt-neural-core`'s reference fixtures.  At the default parameters
//! (0 dB gains, 100 % wet, 0 dB trim) the processor's output must equal the
//! model run directly — so any difference is a plumbing bug, not DSP.

use std::path::{Path, PathBuf};

use rt_neural_amp::{
    ModelFileError, NeuralAmpController, NeuralAmpParams, NeuralAmpProcessor, load_model_file,
};
use rt_neural_core::LoaderError;

const BLOCK: usize = 64;
const SAMPLE_RATE: u32 = 48_000;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rt-neural-core/tests/fixtures")
        .join(name)
}

fn signal(blocks: usize) -> Vec<f32> {
    (0..blocks * BLOCK)
        .map(|index| 0.6 * (index as f32 * 0.023).sin() * (-(index as f32) / 2_000.0).exp())
        .collect()
}

/// Render `input` block by block, polling the handoff like the plugin does.
fn render(processor: &mut NeuralAmpProcessor, params: &NeuralAmpParams, input: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0f32; input.len()];
    for (in_block, out_block) in input.chunks(BLOCK).zip(output.chunks_mut(BLOCK)) {
        let _ = processor.poll_activation();
        processor.process(in_block, out_block, params);
    }
    output
}

fn controller_pair() -> (NeuralAmpController, NeuralAmpProcessor, NeuralAmpParams) {
    let params = NeuralAmpParams::default();
    let (controller, mut processor) = NeuralAmpController::new(BLOCK, SAMPLE_RATE, &params);
    processor.set_crossfade_ms(0.0);
    (controller, processor, params)
}

/// Every fixture format, dropped on the active slot, is heard immediately
/// and sample-for-sample equals running the model directly.
#[test]
fn dropped_file_on_active_slot_renders_the_model() -> Result<(), ModelFileError> {
    for name in ["tiny_lstm.nam", "tiny_wavenet.nam", "tiny_proteus.json"] {
        let (mut controller, mut processor, params) = controller_pair();
        controller.activate(0).expect("activate");
        controller
            .install_model(0, load_model_file(&fixture(name))?)
            .expect("install");

        let input = signal(8);
        let rendered = render(&mut processor, &params, &input);
        let mut direct = load_model_file(&fixture(name))?;
        for (index, (sample, produced)) in input.iter().zip(&rendered).enumerate() {
            let expected = direct.process_sample(*sample);
            assert!(
                (produced - expected).abs() < 1e-6,
                "{name} sample {index}: processor {produced}, model {expected}"
            );
        }
        // The model actually changes the signal (not a dry pass-through).
        let difference: f32 = input
            .iter()
            .zip(&rendered)
            .map(|(dry, wet)| (dry - wet).abs())
            .sum();
        assert!(difference > 1e-2, "{name}: output looks dry");
    }
    Ok(())
}

/// Restored paths fill inactive slots; switching to one plays its model,
/// and switching away and back replays it from the start.
#[test]
fn restored_slots_play_after_switching_back_and_forth() -> Result<(), ModelFileError> {
    let (mut controller, mut processor, params) = controller_pair();
    controller
        .load_slot(2, load_model_file(&fixture("tiny_wavenet.nam"))?)
        .expect("load");
    controller
        .load_slot(5, load_model_file(&fixture("tiny_proteus.json"))?)
        .expect("load");
    controller.activate(0).expect("activate");

    let input = signal(4);
    // Empty slot 0 → dry.
    assert_eq!(render(&mut processor, &params, &input), input);

    controller.activate(2).expect("activate");
    let first_visit = render(&mut processor, &params, &input);
    controller.activate(5).expect("activate");
    let proteus = render(&mut processor, &params, &input);
    assert_ne!(proteus, first_visit);
    controller.activate(2).expect("activate");
    let second_visit = render(&mut processor, &params, &input);
    assert_eq!(
        first_visit, second_visit,
        "slot 2 must replay its fresh model"
    );

    let info = controller.slot_info(2).expect("slot 2 is loaded");
    assert_eq!(info.architecture, "WaveNet");
    assert_eq!(info.metadata.training_sample_rate, Some(44_100));
    assert_eq!(
        controller
            .slot_info(5)
            .and_then(|info| info.metadata.source_gear_name),
        Some("tiny_proteus".to_owned())
    );
    Ok(())
}

/// A file that fails to load reports why, and the caller never gets a
/// model to install — the slot keeps what it had.
#[test]
fn failed_load_leaves_the_slot_untouched() -> Result<(), ModelFileError> {
    let (mut controller, _processor, _params) = controller_pair();
    controller
        .load_slot(1, load_model_file(&fixture("tiny_lstm.nam"))?)
        .expect("load");

    let not_a_model = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    assert!(matches!(
        load_model_file(&not_a_model),
        Err(ModelFileError::Loader {
            source: LoaderError::ParseError { .. },
            ..
        })
    ));
    assert!(matches!(
        load_model_file(&fixture("missing.nam")),
        Err(ModelFileError::Io { .. })
    ));
    assert_eq!(
        controller.slot_info(1).map(|info| info.architecture),
        Some("LSTM")
    );
    Ok(())
}
