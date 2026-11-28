//! Loader integration tests against reference model files.
//!
//! The fixtures in `tests/fixtures/` are real NAM / Proteus files (small,
//! with deterministic pseudo-random weights).  Each is loaded through the
//! public loader and run against [`reference`], an independent `f64`
//! re-implementation of the NAM C++ core / PyTorch forward passes that
//! reads tensors straight from the JSON in *file* order.  The loader's
//! re-layouts (LSTM column split, conv `[out, in, K] → [out, K, in]`) are
//! therefore checked against code that never re-lays anything out.
//!
//! Tolerance: the engine runs in `f32` with interpolated tanh / sigmoid
//! LUTs; on these models it tracks the reference to a few 1e-6 — far
//! below what any layout mistake costs (O(0.1)).

use rt_neural_core::loader::{load_model, load_nam, load_proteus};
use rt_neural_core::{LoaderError, PreparedModel};
use serde_json::{Value, json};

const TINY_LSTM: &[u8] = include_bytes!("fixtures/tiny_lstm.nam");
const TINY_WAVENET: &[u8] = include_bytes!("fixtures/tiny_wavenet.nam");
const TINY_PROTEUS: &[u8] = include_bytes!("fixtures/tiny_proteus.json");

/// Largest allowed |engine − reference| per sample.
const TOLERANCE: f64 = 1e-4;

/// A guitar-ish test signal: a decaying two-partial pluck plus a
/// deterministic noise floor, in `[-1, 1]`.
fn test_signal(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| {
            let time = index as f64 / 48_000.0;
            let envelope = (-time * 30.0).exp();
            let tone = (2.0 * std::f64::consts::PI * 196.0 * time).sin()
                + 0.4 * (2.0 * std::f64::consts::PI * 587.0 * time).sin();
            let noise = ((index as f64 * 12.9898).sin() * 43_758.545_3).fract() * 0.05;
            (0.7 * envelope * tone + noise) as f32
        })
        .collect()
}

fn parse(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).expect("fixture is valid JSON")
}

/// Run `model` and the reference over the same signal and compare.
fn assert_matches_reference(model: &mut PreparedModel, reference_output: &[f64], input: &[f32]) {
    let mut worst = 0.0f64;
    for (index, (sample, expected)) in input.iter().zip(reference_output).enumerate() {
        let output = f64::from(model.process_sample(*sample));
        let error = (output - expected).abs();
        worst = worst.max(error);
        assert!(
            error < TOLERANCE,
            "sample {index}: engine {output}, reference {expected} (error {error})"
        );
    }
    // Guard against a vacuous pass (e.g. both silent).
    let energy: f64 = reference_output.iter().map(|value| value * value).sum();
    assert!(energy > 1e-3, "reference output is near-silent ({energy})");
    eprintln!("worst error {worst:.2e}");
}

// ─── Fixture files ───────────────────────────────────────────────────────────

#[test]
fn nam_lstm_fixture_matches_reference() -> Result<(), LoaderError> {
    let input = test_signal(1024);
    let expected = reference::nam_lstm(&parse(TINY_LSTM), &input);
    let mut model = load_nam(TINY_LSTM)?;
    assert_eq!(model.architecture_name(), "LSTM");
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

#[test]
fn nam_wavenet_fixture_matches_reference() -> Result<(), LoaderError> {
    let input = test_signal(1024);
    let expected = reference::nam_wavenet(&parse(TINY_WAVENET), &input);
    let mut model = load_nam(TINY_WAVENET)?;
    assert_eq!(model.architecture_name(), "WaveNet");
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

#[test]
fn proteus_fixture_matches_reference() -> Result<(), LoaderError> {
    let input = test_signal(1024);
    let expected = reference::proteus(&parse(TINY_PROTEUS), &input);
    let mut model = load_proteus(TINY_PROTEUS)?;
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

/// `load_model` picks the right parser for every fixture.
#[test]
fn load_model_accepts_every_fixture() -> Result<(), LoaderError> {
    let formats: Vec<_> = [TINY_LSTM, TINY_WAVENET, TINY_PROTEUS]
        .into_iter()
        .map(|bytes| {
            load_model(bytes).map(|model| {
                (
                    model.architecture_name(),
                    model.metadata().format_name.clone(),
                )
            })
        })
        .collect::<Result<_, _>>()?;
    assert_eq!(
        formats,
        [
            ("LSTM", Some("NAM".to_owned())),
            ("WaveNet", Some("NAM".to_owned())),
            ("LSTM", Some("Proteus".to_owned())),
        ]
    );
    Ok(())
}

#[test]
fn fixture_metadata_is_populated() -> Result<(), LoaderError> {
    let lstm = load_nam(TINY_LSTM)?;
    let meta = lstm.metadata();
    assert_eq!(meta.source_gear_name.as_deref(), Some("Fixture LSTM-3"));
    assert_eq!(meta.training_sample_rate, Some(48_000));
    // NAM files carry no dBFS training level → community default.
    assert_eq!(
        meta.sweet_spot_dbfs(),
        rt_neural_core::DEFAULT_SWEET_SPOT_DBFS
    );

    // Null gear fields fall back to the capture name.
    let wavenet = load_nam(TINY_WAVENET)?;
    assert_eq!(
        wavenet.metadata().source_gear_name.as_deref(),
        Some("Tiny WaveNet fixture")
    );
    assert_eq!(wavenet.metadata().training_sample_rate, Some(44_100));

    let proteus = load_proteus(TINY_PROTEUS)?;
    assert!(proteus.metadata().source_gear_name.is_none());
    Ok(())
}

/// Parameter counts line up with the files: every NAM weight is a
/// parameter except the LSTM's stored initial state (`h₀`, `c₀`).
#[test]
fn fixture_parameter_counts_match_the_files() -> Result<(), LoaderError> {
    let nam_weights = |bytes: &[u8]| parse(bytes)["weights"].as_array().map_or(0, Vec::len);
    let hidden = 3;
    assert_eq!(
        load_nam(TINY_LSTM)?.parameter_count(),
        nam_weights(TINY_LSTM) - 2 * hidden
    );
    assert_eq!(
        load_nam(TINY_WAVENET)?.parameter_count(),
        nam_weights(TINY_WAVENET)
    );
    // Proteus: two biases fused into one, so one 4H vector fewer.
    let tensors = parse(TINY_PROTEUS)["state_dict"].clone();
    let scalars: usize = tensors
        .as_object()
        .map(|dict| dict.values().map(count_scalars).sum())
        .unwrap_or(0);
    assert_eq!(
        load_proteus(TINY_PROTEUS)?.parameter_count(),
        scalars - 4 * hidden
    );
    Ok(())
}

fn count_scalars(value: &Value) -> usize {
    match value {
        Value::Array(items) => items.iter().map(count_scalars).sum(),
        _ => 1,
    }
}

/// After `reset`, a model replays the exact same output as a fresh load.
#[test]
fn reset_replays_a_fresh_load() -> Result<(), LoaderError> {
    let input = test_signal(256);
    for bytes in [TINY_LSTM, TINY_WAVENET, TINY_PROTEUS] {
        let mut fresh = load_model(bytes)?;
        let mut reused = load_model(bytes)?;
        for sample in test_signal(300) {
            let _ = reused.process_sample(sample * 0.5);
        }
        reused.reset();
        for sample in &input {
            assert_eq!(
                fresh.process_sample(*sample),
                reused.process_sample(*sample)
            );
        }
    }
    Ok(())
}

// ─── Generated models (wider / deeper than the fixtures) ─────────────────────

/// Deterministic weights in `[-scale, scale]`.
fn weights(count: usize, seed: f64, scale: f64) -> Vec<f64> {
    (0..count)
        .map(|index| (((index as f64 + seed) * 78.233).sin() * 43_758.545_3).fract() * scale)
        .collect()
}

/// A two-layer, hidden-8 NAM LSTM.
#[test]
fn generated_stacked_nam_lstm_matches_reference() -> Result<(), LoaderError> {
    let hidden = 8;
    let per_layer = |input: usize| 4 * hidden * (input + hidden) + 4 * hidden + 2 * hidden;
    let count = per_layer(1) + per_layer(hidden) + hidden + 1;
    let document = json!({
        "version": "0.5.4",
        "architecture": "LSTM",
        "config": {"num_layers": 2, "input_size": 1, "hidden_size": hidden},
        "weights": weights(count, 3.0, 0.4),
    });
    let input = test_signal(1024);
    let expected = reference::nam_lstm(&document, &input);
    let mut model = load_model(document.to_string().as_bytes())?;
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

/// A gated, multi-activation, two-array NAM WaveNet with a head bias on
/// both arrays.
#[test]
fn generated_gated_nam_wavenet_matches_reference() -> Result<(), LoaderError> {
    let array =
        |input_size: usize, channels: usize, head_size: usize, activation: &str, gated: bool| {
            json!({
                "input_size": input_size, "condition_size": 1, "head_size": head_size,
                "channels": channels, "kernel_size": 3, "dilations": [1, 3, 9],
                "activation": activation, "gated": gated, "head_bias": true,
            })
        };
    let config = json!({
        "layers": [array(1, 6, 3, "Tanh", true), array(6, 3, 1, "Hardtanh", false)],
        "head": null,
        "head_scale": 0.3,
    });
    let count = reference::wavenet_weight_count(&config);
    let mut generated = weights(count, 11.0, 0.3);
    if let Some(head_scale) = generated.last_mut() {
        *head_scale = 0.3;
    }
    let document = json!({
        "version": "0.5.4",
        "architecture": "WaveNet",
        "config": config,
        "weights": generated,
    });
    let input = test_signal(1024);
    let expected = reference::nam_wavenet(&document, &input);
    let mut model = load_model(document.to_string().as_bytes())?;
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

/// A two-layer Proteus model without the input skip.
#[test]
fn generated_stacked_proteus_matches_reference() -> Result<(), LoaderError> {
    let hidden = 5;
    let matrix = |rows: usize, cols: usize, seed: f64| -> Vec<Vec<f64>> {
        weights(rows * cols, seed, 0.5)
            .chunks(cols)
            .map(<[f64]>::to_vec)
            .collect()
    };
    let document = json!({
        "model_data": {"model": "SimpleRNN", "input_size": 1, "skip": 0, "output_size": 1,
                       "unit_type": "LSTM", "num_layers": 2, "hidden_size": hidden, "bias_fl": true},
        "state_dict": {
            "rec.weight_ih_l0": matrix(4 * hidden, 1, 1.0),
            "rec.weight_hh_l0": matrix(4 * hidden, hidden, 2.0),
            "rec.bias_ih_l0": weights(4 * hidden, 3.0, 0.2),
            "rec.bias_hh_l0": weights(4 * hidden, 4.0, 0.2),
            "rec.weight_ih_l1": matrix(4 * hidden, hidden, 5.0),
            "rec.weight_hh_l1": matrix(4 * hidden, hidden, 6.0),
            "rec.bias_ih_l1": weights(4 * hidden, 7.0, 0.2),
            "rec.bias_hh_l1": weights(4 * hidden, 8.0, 0.2),
            "lin.weight": matrix(1, hidden, 9.0),
            "lin.bias": [0.05],
        },
    });
    let input = test_signal(1024);
    let expected = reference::proteus(&document, &input);
    let mut model = load_model(document.to_string().as_bytes())?;
    assert_matches_reference(&mut model, &expected, &input);
    Ok(())
}

// ─── Reference implementation ────────────────────────────────────────────────

/// Straightforward `f64` forward passes, written from the NAM C++ core
/// (`lstm.cpp`, `wavenet.cpp`) and PyTorch's `nn.LSTM` definitions.  Reads
/// every tensor in file order; no re-layout, no SIMD, exact activations.
mod reference {
    use serde_json::Value;

    fn sigmoid(value: f64) -> f64 {
        1.0 / (1.0 + (-value).exp())
    }

    fn activate(name: &str, value: f64) -> f64 {
        match name {
            "Tanh" | "Fasttanh" => value.tanh(),
            "Hardtanh" => value.clamp(-1.0, 1.0),
            "ReLU" => value.max(0.0),
            "Sigmoid" => sigmoid(value),
            other => panic!("reference: activation {other} not implemented"),
        }
    }

    fn number(value: &Value) -> f64 {
        value.as_f64().expect("number")
    }

    fn usize_of(value: &Value) -> usize {
        value.as_u64().expect("unsigned integer") as usize
    }

    fn flat(value: &Value) -> Vec<f64> {
        match value {
            Value::Array(items) => items.iter().flat_map(flat).collect(),
            other => vec![number(other)],
        }
    }

    /// Sequential reader over NAM's `weights`.
    struct Cursor<'weights> {
        weights: &'weights [f64],
        position: usize,
    }

    impl Cursor<'_> {
        fn take(&mut self, count: usize) -> Vec<f64> {
            let slice = self.weights[self.position..self.position + count].to_vec();
            self.position += count;
            slice
        }
    }

    /// One PyTorch / NAM LSTM step.  `weights` is `[4H, I+H]` over the
    /// concatenated `[x, h]`, gate order `i, f, g, o`.
    fn lstm_step(
        weights: &[f64],
        bias: &[f64],
        input: &[f64],
        hidden: &mut [f64],
        cell: &mut [f64],
    ) {
        let hidden_size = hidden.len();
        let concatenated: Vec<f64> = input.iter().chain(hidden.iter()).copied().collect();
        let width = concatenated.len();
        let gate = |row: usize| -> f64 {
            bias[row]
                + (0..width)
                    .map(|col| weights[row * width + col] * concatenated[col])
                    .sum::<f64>()
        };
        let pre: Vec<f64> = (0..4 * hidden_size).map(gate).collect();
        for lane in 0..hidden_size {
            let input_gate = sigmoid(pre[lane]);
            let forget_gate = sigmoid(pre[hidden_size + lane]);
            let candidate = pre[2 * hidden_size + lane].tanh();
            let output_gate = sigmoid(pre[3 * hidden_size + lane]);
            cell[lane] = forget_gate * cell[lane] + input_gate * candidate;
            hidden[lane] = output_gate * cell[lane].tanh();
        }
    }

    pub fn nam_lstm(document: &Value, input: &[f32]) -> Vec<f64> {
        let config = &document["config"];
        let (num_layers, input_size, hidden_size) = (
            usize_of(&config["num_layers"]),
            usize_of(&config["input_size"]),
            usize_of(&config["hidden_size"]),
        );
        let all = flat(&document["weights"]);
        let mut cursor = Cursor {
            weights: &all,
            position: 0,
        };
        struct Layer {
            weights: Vec<f64>,
            bias: Vec<f64>,
            hidden: Vec<f64>,
            cell: Vec<f64>,
        }
        let mut layers: Vec<Layer> = (0..num_layers)
            .map(|index| {
                let width = if index == 0 { input_size } else { hidden_size } + hidden_size;
                Layer {
                    weights: cursor.take(4 * hidden_size * width),
                    bias: cursor.take(4 * hidden_size),
                    hidden: cursor.take(hidden_size),
                    cell: cursor.take(hidden_size),
                }
            })
            .collect();
        let head_weights = cursor.take(hidden_size);
        let head_bias = cursor.take(1)[0];
        assert_eq!(
            cursor.position,
            all.len(),
            "reference consumed every weight"
        );

        input
            .iter()
            .map(|sample| {
                let mut layer_input = vec![f64::from(*sample)];
                for layer in layers.iter_mut() {
                    lstm_step(
                        &layer.weights,
                        &layer.bias,
                        &layer_input,
                        &mut layer.hidden,
                        &mut layer.cell,
                    );
                    layer_input = layer.hidden.clone();
                }
                head_bias
                    + head_weights
                        .iter()
                        .zip(&layer_input)
                        .map(|(weight, value)| weight * value)
                        .sum::<f64>()
            })
            .collect()
    }

    pub fn proteus(document: &Value, input: &[f32]) -> Vec<f64> {
        let header = &document["model_data"];
        let tensors = &document["state_dict"];
        let (num_layers, hidden_size, skip) = (
            usize_of(&header["num_layers"]),
            usize_of(&header["hidden_size"]),
            usize_of(&header["skip"]),
        );
        struct Layer {
            weights: Vec<f64>,
            bias: Vec<f64>,
            hidden: Vec<f64>,
            cell: Vec<f64>,
        }
        // Rebuild NAM's concatenated `[W_ih | W_hh]` row by row so the
        // shared `lstm_step` applies.
        let mut layers: Vec<Layer> = (0..num_layers)
            .map(|index| {
                let rows = |name: &str| -> Vec<Vec<f64>> {
                    tensors[format!("rec.{name}_l{index}")]
                        .as_array()
                        .expect("matrix")
                        .iter()
                        .map(flat)
                        .collect()
                };
                let (input_rows, hidden_rows) = (rows("weight_ih"), rows("weight_hh"));
                let weights = input_rows
                    .iter()
                    .zip(&hidden_rows)
                    .flat_map(|(input_row, hidden_row)| input_row.iter().chain(hidden_row).copied())
                    .collect();
                let bias_ih = flat(&tensors[format!("rec.bias_ih_l{index}")]);
                let bias_hh = flat(&tensors[format!("rec.bias_hh_l{index}")]);
                Layer {
                    weights,
                    bias: bias_ih
                        .iter()
                        .zip(&bias_hh)
                        .map(|(left, right)| left + right)
                        .collect(),
                    hidden: vec![0.0; hidden_size],
                    cell: vec![0.0; hidden_size],
                }
            })
            .collect();
        let head_weights = flat(&tensors["lin.weight"]);
        let head_bias = flat(&tensors["lin.bias"])[0];

        input
            .iter()
            .map(|sample| {
                let dry = f64::from(*sample);
                let mut layer_input = vec![dry];
                for layer in layers.iter_mut() {
                    lstm_step(
                        &layer.weights,
                        &layer.bias,
                        &layer_input,
                        &mut layer.hidden,
                        &mut layer.cell,
                    );
                    layer_input = layer.hidden.clone();
                }
                let wet = head_bias
                    + head_weights
                        .iter()
                        .zip(&layer_input)
                        .map(|(weight, value)| weight * value)
                        .sum::<f64>();
                if skip == 1 { wet + dry } else { wet }
            })
            .collect()
    }

    struct WaveNetLayer {
        /// File order `[out, in, K]`.
        conv: Vec<f64>,
        conv_bias: Vec<f64>,
        mixin: Vec<f64>,
        one_by_one: Vec<f64>,
        one_by_one_bias: Vec<f64>,
        dilation: usize,
        /// Every input frame seen so far (oldest first).
        history: Vec<Vec<f64>>,
    }

    struct WaveNetArray {
        channels: usize,
        kernel_size: usize,
        activation: String,
        gated: bool,
        rechannel: Vec<f64>,
        layers: Vec<WaveNetLayer>,
        head_weights: Vec<f64>,
        head_bias: Option<Vec<f64>>,
        head_size: usize,
    }

    /// Weight count a WaveNet config implies (including `head_scale`).
    pub fn wavenet_weight_count(config: &Value) -> usize {
        let arrays = config["layers"].as_array().expect("layers");
        let per_array: usize = arrays
            .iter()
            .map(|array| {
                let channels = usize_of(&array["channels"]);
                let kernel_size = usize_of(&array["kernel_size"]);
                let conv_out = if array["gated"].as_bool() == Some(true) {
                    2 * channels
                } else {
                    channels
                };
                let head_size = usize_of(&array["head_size"]);
                let layers = array["dilations"].as_array().map_or(0, Vec::len);
                let per_layer = conv_out * channels * kernel_size
                    + conv_out
                    + conv_out
                    + channels * channels
                    + channels;
                let head_bias = if array["head_bias"].as_bool() == Some(true) {
                    head_size
                } else {
                    0
                };
                channels * usize_of(&array["input_size"])
                    + layers * per_layer
                    + head_size * channels
                    + head_bias
            })
            .sum();
        per_array + 1
    }

    fn matvec(weights: &[f64], input: &[f64], rows: usize) -> Vec<f64> {
        let cols = input.len();
        (0..rows)
            .map(|row| {
                (0..cols)
                    .map(|col| weights[row * cols + col] * input[col])
                    .sum()
            })
            .collect()
    }

    pub fn nam_wavenet(document: &Value, input: &[f32]) -> Vec<f64> {
        let all = flat(&document["weights"]);
        let mut cursor = Cursor {
            weights: &all,
            position: 0,
        };
        let mut arrays: Vec<WaveNetArray> = document["config"]["layers"]
            .as_array()
            .expect("layers")
            .iter()
            .map(|config| {
                let channels = usize_of(&config["channels"]);
                let kernel_size = usize_of(&config["kernel_size"]);
                let head_size = usize_of(&config["head_size"]);
                let gated = config["gated"].as_bool() == Some(true);
                let conv_out = if gated { 2 * channels } else { channels };
                let rechannel = cursor.take(channels * usize_of(&config["input_size"]));
                let layers = config["dilations"]
                    .as_array()
                    .expect("dilations")
                    .iter()
                    .map(|dilation| WaveNetLayer {
                        conv: cursor.take(conv_out * channels * kernel_size),
                        conv_bias: cursor.take(conv_out),
                        mixin: cursor.take(conv_out),
                        one_by_one: cursor.take(channels * channels),
                        one_by_one_bias: cursor.take(channels),
                        dilation: usize_of(dilation),
                        history: Vec::new(),
                    })
                    .collect();
                let head_weights = cursor.take(head_size * channels);
                let head_bias =
                    (config["head_bias"].as_bool() == Some(true)).then(|| cursor.take(head_size));
                WaveNetArray {
                    channels,
                    kernel_size,
                    activation: config["activation"]
                        .as_str()
                        .expect("activation")
                        .to_owned(),
                    gated,
                    rechannel,
                    layers,
                    head_weights,
                    head_bias,
                    head_size,
                }
            })
            .collect();
        let head_scale = cursor.take(1)[0];
        assert_eq!(
            cursor.position,
            all.len(),
            "reference consumed every weight"
        );

        input
            .iter()
            .map(|sample| {
                let condition = f64::from(*sample);
                let mut array_input = vec![condition];
                let mut head_input: Option<Vec<f64>> = None;
                for array in arrays.iter_mut() {
                    let channels = array.channels;
                    let mut frame = matvec(&array.rechannel, &array_input, channels);
                    let mut head = head_input.take().unwrap_or_else(|| vec![0.0; channels]);
                    for layer in array.layers.iter_mut() {
                        layer.history.push(frame.clone());
                        let conv_out = layer.conv_bias.len();
                        let newest = layer.history.len() - 1;
                        let z: Vec<f64> = (0..conv_out)
                            .map(|out| {
                                let mut sum = layer.conv_bias[out] + layer.mixin[out] * condition;
                                // NAM: tap k reads `dilation · (k + 1 − K)` frames from now.
                                for tap in 0..array.kernel_size {
                                    let back = layer.dilation * (array.kernel_size - 1 - tap);
                                    let Some(past) = newest.checked_sub(back) else {
                                        continue;
                                    };
                                    for channel in 0..channels {
                                        let weight = layer.conv
                                            [(out * channels + channel) * array.kernel_size + tap];
                                        sum += weight * layer.history[past][channel];
                                    }
                                }
                                sum
                            })
                            .collect();
                        // PyTorch `_Layer`: act(top) · σ(bottom) when gated.
                        let activated: Vec<f64> = (0..channels)
                            .map(|index| {
                                let signal = activate(&array.activation, z[index]);
                                if array.gated {
                                    signal * sigmoid(z[channels + index])
                                } else {
                                    signal
                                }
                            })
                            .collect();
                        for (cell, value) in head.iter_mut().zip(&activated) {
                            *cell += value;
                        }
                        let residual = matvec(&layer.one_by_one, &activated, channels);
                        for ((cell, value), bias) in
                            frame.iter_mut().zip(&residual).zip(&layer.one_by_one_bias)
                        {
                            *cell += value + bias;
                        }
                    }
                    let mut head_out = matvec(&array.head_weights, &head, array.head_size);
                    if let Some(bias) = &array.head_bias {
                        for (cell, value) in head_out.iter_mut().zip(bias) {
                            *cell += value;
                        }
                    }
                    array_input = frame;
                    head_input = Some(head_out);
                }
                head_scale * head_input.map_or(0.0, |head| head[0])
            })
            .collect()
    }
}
