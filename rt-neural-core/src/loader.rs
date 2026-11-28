//! Model file loading — NAM `.nam` and Proteus / GuitarML `.json`.
//!
//! # Formats
//!
//! - **NAM** (`.nam` JSON, Steven Atkinson):
//!   <https://github.com/sdatkinson/NeuralAmpModelerCore>.  A top-level
//!   `architecture` (`"LSTM"` or `"WaveNet"`), its `config`, one flat
//!   `weights` array, plus optional `sample_rate` and `metadata`.
//! - **Proteus / GuitarML** (`.json` from the Automated-GuitarAmpModelling
//!   trainer): <https://github.com/GuitarML/Proteus>.  A `model_data`
//!   header and a PyTorch `state_dict` of named, nested tensors.
//!
//! [`load_model`] sniffs which of the two a payload is; [`load_nam`] and
//! [`load_proteus`] force one.  All three take bytes, never a path — the
//! plugin opens files, this crate stays testable from memory.
//!
//! ```rust,ignore
//! use rt_neural_core::loader;
//!
//! let model = loader::load_model(&std::fs::read("cool_amp.nam")?)?;
//! ```
//!
//! # Weight layouts
//!
//! NAM flattens every tensor in PyTorch order and concatenates them in the
//! order the C++ core reads them back:
//!
//! ```text
//! LSTM, per layer:  W [4H, I+H] (columns = input then hidden) · b [4H]
//!                   · h₀ [H] · c₀ [H]
//!                   then head w [H] · head b [1]
//!
//! WaveNet, per layer array:
//!     rechannel W [C, input_size]                  (no bias)
//!     per dilation:
//!         conv W [conv_out, C, K] · conv b [conv_out]
//!         input-mixin W [conv_out, 1]              (no bias)
//!         1×1 W [C, C] · 1×1 b [C]
//!     head-rechannel W [head_size, C] · b [head_size] if head_bias
//! then head_scale [1]
//! ```
//!
//! `conv_out` is `C`, or `2C` for gated layers.  Two layouts differ from
//! what the engine wants and are rearranged here, off the audio thread:
//!
//! - The LSTM `W [4H, I+H]` is split column-wise into `W_ih [4H, I]` and
//!   `W_hh [4H, H]` (gate order `i, f, g, o` is already PyTorch's).
//! - Conv weights are transposed from `[out, in, K]` to the tap-major
//!   `[out, K, in]` that [`Conv1d`](crate::conv1d::Conv1d) reads as
//!   contiguous SIMD rows.  Tap 0 is the oldest sample in both.
//!
//! Proteus tensors are already in [`LstmCell`]'s layout; the two LSTM
//! biases are fused (`b_ih + b_hh`).  `"skip": 1` adds the input sample to
//! the output ([`LstmModel::with_input_skip`]).
//!
//! # Untrusted input
//!
//! Every count is checked against the file before anything proportional to
//! it is allocated: NAM weights are consumed by a bounds-checked reader
//! that rejects truncated *and* trailing data; Proteus tensors must match
//! the declared shapes exactly.  The model constructors then re-validate
//! every shape the render path relies on (see [`crate::prepared`]).

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::PreparedModel;
use crate::activations::Activation;
use crate::conv1d::Conv1d;
use crate::dense::Dense;
use crate::error::ModelError;
use crate::lstm::LstmCell;
use crate::metadata::ModelMetadata;
use crate::prepared::{LstmModel, WaveNetLayer, WaveNetLayerArray, WaveNetModel};

/// Failures that can occur while parsing a model file.
///
/// A superset of [`ModelError`] — file-format errors sit at this layer, then
/// shape / config validation delegates to `ModelError` once parsed.
#[derive(Debug, thiserror::Error)]
pub enum LoaderError {
    /// The model architecture named in the file is not one we support.
    #[error("unsupported architecture: {name}")]
    UnsupportedArchitecture {
        /// Architecture string as it appeared in the JSON.
        name: String,
    },

    /// The JSON parser rejected the payload, or a field has the wrong type.
    #[error("JSON parse error: {message}")]
    ParseError {
        /// Human-readable parse error message.
        message: String,
    },

    /// The payload is JSON but neither a NAM nor a Proteus model.
    #[error("not a NAM or Proteus model file")]
    UnknownFormat,

    /// The file uses a feature of its format this engine does not run.
    #[error("unsupported model feature: {feature}")]
    Unsupported {
        /// What is unsupported, e.g. "activation `PReLU`".
        feature: String,
    },

    /// A config value is out of range (zero width, overflowing size, …).
    #[error("invalid model config: {message}")]
    InvalidConfig {
        /// What is wrong.
        message: String,
    },

    /// The NAM `weights` array ends before the config is satisfied.
    #[error(
        "weights truncated: the config needs at least {needed} weights, the file has {available}"
    )]
    TruncatedWeights {
        /// Weights required up to the point the array ran out.
        needed: usize,
        /// Length of the `weights` array.
        available: usize,
    },

    /// The NAM `weights` array is longer than the config describes.
    #[error("unexpected trailing weights: the config uses {used}, the file has {available}")]
    TrailingWeights {
        /// Weights the config accounts for.
        used: usize,
        /// Length of the `weights` array.
        available: usize,
    },

    /// A Proteus `state_dict` lacks a required tensor.
    #[error("missing tensor `{name}`")]
    MissingTensor {
        /// The `state_dict` key.
        name: String,
    },

    /// A Proteus tensor's shape disagrees with `model_data`.
    #[error("tensor `{name}`: expected shape {expected:?}, got {got:?}")]
    TensorShape {
        /// The `state_dict` key.
        name: String,
        /// Shape implied by `model_data`.
        expected: Vec<usize>,
        /// Shape found in the file (for ragged matrices, the first bad row).
        got: Vec<usize>,
    },

    /// Weight or config validation delegated to [`ModelError`] failed.
    #[error(transparent)]
    Model(#[from] ModelError),
}

/// Parse a NAM or a Proteus / GuitarML payload, whichever it is.
///
/// NAM files are recognised by top-level `architecture` + `weights` keys,
/// Proteus files by `model_data` + `state_dict`.
///
/// **Not** real-time safe — parses and allocates.
///
/// # Errors
///
/// [`LoaderError::UnknownFormat`] if the JSON is neither format, otherwise
/// whatever [`load_nam`] / [`load_proteus`] report.
pub fn load_model(bytes: &[u8]) -> Result<PreparedModel, LoaderError> {
    let document = parse_document(bytes)?;
    let Some(object) = document.as_object() else {
        return Err(LoaderError::UnknownFormat);
    };
    if object.contains_key("architecture") && object.contains_key("weights") {
        nam_from_document(document)
    } else if object.contains_key("model_data") && object.contains_key("state_dict") {
        proteus_from_document(document)
    } else {
        Err(LoaderError::UnknownFormat)
    }
}

/// Parse a NAM `.nam` JSON payload into a [`PreparedModel`].
///
/// Supports the `LSTM` and `WaveNet` architectures; metadata comes from the
/// file's `metadata` block (`gear_make` + `gear_model`, else `name`) and
/// top-level `sample_rate`.
///
/// **Not** real-time safe — parses and allocates.
///
/// # Errors
///
/// Any [`LoaderError`] describing why the payload is not a runnable model.
pub fn load_nam(bytes: &[u8]) -> Result<PreparedModel, LoaderError> {
    nam_from_document(parse_document(bytes)?)
}

/// Parse a Proteus / GuitarML `.json` payload into a
/// [`PreparedModel::Lstm`].
///
/// Only unconditioned (`input_size` 1), mono-output LSTM models are
/// supported; parametric "knob" models and GRUs are rejected.
///
/// **Not** real-time safe — parses and allocates.
///
/// # Errors
///
/// Any [`LoaderError`] describing why the payload is not a runnable model.
pub fn load_proteus(bytes: &[u8]) -> Result<PreparedModel, LoaderError> {
    proteus_from_document(parse_document(bytes)?)
}

fn parse_document(bytes: &[u8]) -> Result<Value, LoaderError> {
    serde_json::from_slice(bytes).map_err(parse_error)
}

fn parse_error(error: serde_json::Error) -> LoaderError {
    LoaderError::ParseError {
        message: error.to_string(),
    }
}

/// `factors` multiplied, or [`LoaderError::InvalidConfig`] on overflow.
fn checked_product(factors: &[usize]) -> Result<usize, LoaderError> {
    factors
        .iter()
        .try_fold(1usize, |product, factor| product.checked_mul(*factor))
        .ok_or_else(|| LoaderError::InvalidConfig {
            message: format!("dimensions {factors:?} overflow"),
        })
}

// ─── NAM ─────────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct NamFile {
    architecture: String,
    config: Value,
    weights: Vec<f32>,
    #[serde(default)]
    sample_rate: Option<Value>,
    #[serde(default)]
    metadata: Option<Value>,
}

#[derive(Deserialize)]
struct NamLstmConfig {
    num_layers: usize,
    input_size: usize,
    hidden_size: usize,
}

#[derive(Deserialize)]
struct NamWaveNetConfig {
    layers: Vec<NamLayerArrayConfig>,
    /// Optional post-head network; NAM's own core does not implement it.
    #[serde(default)]
    head: Option<Value>,
}

#[derive(Deserialize)]
struct NamLayerArrayConfig {
    input_size: usize,
    condition_size: usize,
    head_size: usize,
    channels: usize,
    kernel_size: usize,
    dilations: Vec<usize>,
    activation: String,
    gated: bool,
    head_bias: bool,
}

/// Sequential, bounds-checked view over NAM's flat `weights` array.
struct WeightReader<'weights> {
    weights: &'weights [f32],
    position: usize,
}

impl<'weights> WeightReader<'weights> {
    fn new(weights: &'weights [f32]) -> Self {
        Self {
            weights,
            position: 0,
        }
    }

    /// The next `count` weights.
    fn take(&mut self, count: usize) -> Result<&'weights [f32], LoaderError> {
        let available = self.weights.len();
        let end = self.position.saturating_add(count);
        let slice = self
            .weights
            .get(self.position..end)
            .ok_or(LoaderError::TruncatedWeights {
                needed: end,
                available,
            })?;
        self.position = end;
        Ok(slice)
    }

    fn take_vec(&mut self, count: usize) -> Result<Vec<f32>, LoaderError> {
        Ok(self.take(count)?.to_vec())
    }

    fn take_scalar(&mut self) -> Result<f32, LoaderError> {
        Ok(self.take(1)?[0])
    }

    /// Every weight must have been consumed.
    fn finish(self) -> Result<(), LoaderError> {
        if self.position == self.weights.len() {
            Ok(())
        } else {
            Err(LoaderError::TrailingWeights {
                used: self.position,
                available: self.weights.len(),
            })
        }
    }
}

fn nam_from_document(document: Value) -> Result<PreparedModel, LoaderError> {
    let file: NamFile = serde_json::from_value(document).map_err(parse_error)?;
    let metadata = nam_metadata(&file);
    match file.architecture.as_str() {
        "LSTM" => Ok(PreparedModel::Lstm(
            nam_lstm(file.config, &file.weights)?.with_metadata(metadata),
        )),
        "WaveNet" => Ok(PreparedModel::WaveNet(
            nam_wavenet(file.config, &file.weights)?.with_metadata(metadata),
        )),
        other => Err(LoaderError::UnsupportedArchitecture {
            name: other.to_owned(),
        }),
    }
}

/// Provenance from a NAM file.  NAM's `metadata` only records the
/// interface calibration (`input_level_dbu`), not the dBFS level the model
/// was trained at, so the sweet spot stays at the community default.
fn nam_metadata(file: &NamFile) -> ModelMetadata {
    let text = |key: &str| {
        file.metadata
            .as_ref()
            .and_then(|metadata| metadata.get(key))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    let source_gear_name = match (text("gear_make"), text("gear_model")) {
        (Some(make), Some(model)) => Some(format!("{make} {model}")),
        (Some(single), None) | (None, Some(single)) => Some(single.to_owned()),
        (None, None) => text("name").map(str::to_owned),
    };
    let training_sample_rate = file
        .sample_rate
        .as_ref()
        .and_then(Value::as_f64)
        .filter(|rate| rate.is_finite() && *rate >= 1.0 && *rate <= f64::from(u32::MAX))
        .map(|rate| rate.round() as u32);
    ModelMetadata {
        source_gear_name,
        training_sample_rate,
        training_input_level_dbfs: None,
        format_name: Some("NAM".to_owned()),
    }
}

fn nam_lstm(config: Value, weights: &[f32]) -> Result<LstmModel, LoaderError> {
    let config: NamLstmConfig = serde_json::from_value(config).map_err(parse_error)?;
    let hidden_size = config.hidden_size;
    if hidden_size == 0 {
        return Err(ModelError::ZeroHiddenSize { size: hidden_size }.into());
    }
    let gate_rows = checked_product(&[4, hidden_size])?;
    let mut reader = WeightReader::new(weights);
    // No `with_capacity(num_layers)`: the count is untrusted, and each
    // layer consumes weights, so a bogus count fails on truncation instead.
    let mut layers = Vec::new();
    for layer_index in 0..config.num_layers {
        let input_size = if layer_index == 0 {
            config.input_size
        } else {
            hidden_size
        };
        // One fused [4H, I+H] matrix per layer: split each row into its
        // input and recurrent halves.
        let row_len =
            input_size
                .checked_add(hidden_size)
                .ok_or_else(|| LoaderError::InvalidConfig {
                    message: format!("LSTM input size {input_size} overflows"),
                })?;
        let fused = reader.take(checked_product(&[gate_rows, row_len])?)?;
        let mut weights_ih = Vec::with_capacity(gate_rows * input_size);
        let mut weights_hh = Vec::with_capacity(gate_rows * hidden_size);
        for row in fused.chunks_exact(row_len) {
            let (input_part, hidden_part) = row.split_at(input_size);
            weights_ih.extend_from_slice(input_part);
            weights_hh.extend_from_slice(hidden_part);
        }
        // NAM stores the already-fused `b_ih + b_hh`.
        let bias = reader.take_vec(gate_rows)?;
        let initial_hidden = reader.take_vec(hidden_size)?;
        let initial_cell = reader.take_vec(hidden_size)?;
        layers.push(
            LstmCell::new(weights_ih, weights_hh, bias, input_size, hidden_size)?
                .with_initial_state(initial_hidden, initial_cell)?,
        );
    }
    let head_weights = reader.take_vec(hidden_size)?;
    let head_bias = reader.take_scalar()?;
    reader.finish()?;
    Ok(LstmModel::new(layers, head_weights, head_bias)?)
}

fn nam_wavenet(config: Value, weights: &[f32]) -> Result<WaveNetModel, LoaderError> {
    let config: NamWaveNetConfig = serde_json::from_value(config).map_err(parse_error)?;
    if config.head.is_some() {
        return Err(LoaderError::Unsupported {
            feature: "WaveNet post-head network (`head` in config)".to_owned(),
        });
    }
    let mut reader = WeightReader::new(weights);
    let mut arrays = Vec::new();
    for (array_index, array_config) in config.layers.iter().enumerate() {
        arrays.push(nam_layer_array(array_index, array_config, &mut reader)?);
    }
    // NAM reads `head_scale` from the end of the weights (the config copy
    // is informational).
    let head_scale = reader.take_scalar()?;
    reader.finish()?;
    Ok(WaveNetModel::new(arrays, head_scale)?)
}

fn nam_layer_array(
    array_index: usize,
    config: &NamLayerArrayConfig,
    reader: &mut WeightReader<'_>,
) -> Result<WaveNetLayerArray, LoaderError> {
    let channels = config.channels;
    if channels == 0 || config.head_size == 0 {
        return Err(LoaderError::InvalidConfig {
            message: format!("layer array {array_index}: channels and head_size must be ≥ 1"),
        });
    }
    // The condition is the mono input sample.  Wider conditions (extra
    // control inputs) would need a source the plugin does not have.
    if config.condition_size != 1 {
        return Err(LoaderError::Unsupported {
            feature: format!(
                "layer array {array_index}: condition_size {} (only the mono input is supported)",
                config.condition_size
            ),
        });
    }
    let activation = nam_activation(&config.activation)?;
    let conv_out = checked_product(&[channels, if config.gated { 2 } else { 1 }])?;

    let rechannel = reader.take_vec(checked_product(&[channels, config.input_size])?)?;
    let mut layers = Vec::new();
    for dilation in &config.dilations {
        let file_conv = reader.take(checked_product(&[conv_out, channels, config.kernel_size])?)?;
        let conv_weights =
            conv_weights_to_tap_major(file_conv, conv_out, channels, config.kernel_size);
        let conv_bias = reader.take_vec(conv_out)?;
        let conv = Conv1d::new(
            conv_weights,
            conv_bias,
            channels,
            conv_out,
            config.kernel_size,
            *dilation,
        )?;
        let input_mixin = reader.take_vec(conv_out)?;
        let projection_weights = reader.take_vec(checked_product(&[channels, channels])?)?;
        let projection_bias = reader.take_vec(channels)?;
        let one_by_one = Dense::new(projection_weights, projection_bias, channels, channels)?;
        layers.push(WaveNetLayer::new(
            conv,
            input_mixin,
            one_by_one,
            activation,
            config.gated,
        )?);
    }
    let head_weights = reader.take_vec(checked_product(&[config.head_size, channels])?)?;
    let head_bias = if config.head_bias {
        Some(reader.take_vec(config.head_size)?)
    } else {
        None
    };
    Ok(WaveNetLayerArray::new(
        config.input_size,
        rechannel,
        layers,
        config.head_size,
        head_weights,
        head_bias,
    )?)
}

/// Rearrange conv weights from PyTorch's `[out, in, K]` to the tap-major
/// `[out, K, in]` layout [`Conv1d`] expects.  `file` has exactly
/// `out_channels · in_channels · kernel_size` elements.
fn conv_weights_to_tap_major(
    file: &[f32],
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let mut packed = Vec::with_capacity(file.len());
    for output_channel in 0..out_channels {
        for kernel_tap in 0..kernel_size {
            for input_channel in 0..in_channels {
                packed.push(
                    file[(output_channel * in_channels + input_channel) * kernel_size + kernel_tap],
                );
            }
        }
    }
    packed
}

/// Map a NAM activation name to the engine's [`Activation`].  NAM's
/// `Fasttanh` is a tanh approximation; the engine's tanh LUT stands in.
fn nam_activation(name: &str) -> Result<Activation, LoaderError> {
    match name {
        "Tanh" | "Fasttanh" => Ok(Activation::Tanh),
        "Hardtanh" => Ok(Activation::Hardtanh),
        "ReLU" => Ok(Activation::Relu),
        "LeakyReLU" => Ok(Activation::LeakyRelu),
        "Sigmoid" => Ok(Activation::Sigmoid),
        "SiLU" => Ok(Activation::Silu),
        other => Err(LoaderError::Unsupported {
            feature: format!("activation `{other}`"),
        }),
    }
}

// ─── Proteus / GuitarML ──────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ProteusFile {
    model_data: ProteusModelData,
    state_dict: Map<String, Value>,
}

#[derive(Deserialize)]
struct ProteusModelData {
    unit_type: String,
    input_size: usize,
    output_size: usize,
    hidden_size: usize,
    #[serde(default = "default_num_layers")]
    num_layers: usize,
    #[serde(default)]
    skip: usize,
}

fn default_num_layers() -> usize {
    1
}

/// Typed access to a PyTorch `state_dict`.
struct StateDict<'dict>(&'dict Map<String, Value>);

impl StateDict<'_> {
    /// A required `[rows, cols]` tensor, flattened row-major.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, LoaderError> {
        let value = self.0.get(name).ok_or_else(|| LoaderError::MissingTensor {
            name: name.to_owned(),
        })?;
        let parsed =
            Vec::<Vec<f32>>::deserialize(value).map_err(|error| tensor_error(name, &error))?;
        let bad_row = parsed.iter().map(Vec::len).find(|len| *len != cols);
        if parsed.len() != rows || bad_row.is_some() {
            return Err(LoaderError::TensorShape {
                name: name.to_owned(),
                expected: vec![rows, cols],
                got: vec![parsed.len(), bad_row.unwrap_or(cols)],
            });
        }
        Ok(parsed.concat())
    }

    /// An optional `[len]` tensor.
    fn optional_vector(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>, LoaderError> {
        let Some(value) = self.0.get(name) else {
            return Ok(None);
        };
        let parsed = Vec::<f32>::deserialize(value).map_err(|error| tensor_error(name, &error))?;
        if parsed.len() != len {
            return Err(LoaderError::TensorShape {
                name: name.to_owned(),
                expected: vec![len],
                got: vec![parsed.len()],
            });
        }
        Ok(Some(parsed))
    }
}

fn tensor_error(name: &str, error: &serde_json::Error) -> LoaderError {
    LoaderError::ParseError {
        message: format!("tensor `{name}`: {error}"),
    }
}

fn proteus_from_document(document: Value) -> Result<PreparedModel, LoaderError> {
    let file: ProteusFile = serde_json::from_value(document).map_err(parse_error)?;
    let header = &file.model_data;
    if !header.unit_type.eq_ignore_ascii_case("LSTM") {
        return Err(LoaderError::UnsupportedArchitecture {
            name: header.unit_type.clone(),
        });
    }
    if header.input_size != 1 {
        return Err(LoaderError::Unsupported {
            feature: format!(
                "conditioned (knob) models: input_size {}",
                header.input_size
            ),
        });
    }
    if header.output_size != 1 {
        return Err(LoaderError::Unsupported {
            feature: format!("output_size {} (only mono output)", header.output_size),
        });
    }
    // `skip` counts the input channels added back onto the output; with a
    // single input it can only be 0 or 1.
    if header.skip > 1 {
        return Err(LoaderError::InvalidConfig {
            message: format!("skip {} exceeds input_size 1", header.skip),
        });
    }
    let hidden_size = header.hidden_size;
    if hidden_size == 0 {
        return Err(ModelError::ZeroHiddenSize { size: hidden_size }.into());
    }
    let gate_rows = checked_product(&[4, hidden_size])?;

    let tensors = StateDict(&file.state_dict);
    let mut layers = Vec::new();
    for layer_index in 0..header.num_layers {
        let input_size = if layer_index == 0 { 1 } else { hidden_size };
        let weights_ih = tensors.matrix(
            &format!("rec.weight_ih_l{layer_index}"),
            gate_rows,
            input_size,
        )?;
        let weights_hh = tensors.matrix(
            &format!("rec.weight_hh_l{layer_index}"),
            gate_rows,
            hidden_size,
        )?;
        // `nn.LSTM(bias=False)` has neither bias; fuse whatever is present.
        let mut bias = vec![0.0f32; gate_rows];
        for name in [
            format!("rec.bias_ih_l{layer_index}"),
            format!("rec.bias_hh_l{layer_index}"),
        ] {
            if let Some(part) = tensors.optional_vector(&name, gate_rows)? {
                for (fused, addend) in bias.iter_mut().zip(part) {
                    *fused += addend;
                }
            }
        }
        layers.push(LstmCell::new(
            weights_ih,
            weights_hh,
            bias,
            input_size,
            hidden_size,
        )?);
    }
    let head_weights = tensors.matrix("lin.weight", 1, hidden_size)?;
    let head_bias = tensors
        .optional_vector("lin.bias", 1)?
        .map_or(0.0, |bias| bias[0]);
    let metadata = ModelMetadata {
        format_name: Some("Proteus".to_owned()),
        ..ModelMetadata::default()
    };
    Ok(PreparedModel::Lstm(
        LstmModel::new(layers, head_weights, head_bias)?
            .with_input_skip(header.skip == 1)
            .with_metadata(metadata),
    ))
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sigmoid(value: f64) -> f64 {
        1.0 / (1.0 + (-value).exp())
    }

    fn bytes(document: &Value) -> Vec<u8> {
        document.to_string().into_bytes()
    }

    fn nam_document(architecture: &str, config: Value, weights: Vec<f32>) -> Value {
        json!({
            "version": "0.5.4",
            "architecture": architecture,
            "config": config,
            "weights": weights,
        })
    }

    /// The weights of a 1-layer, hidden-1 NAM LSTM:
    /// `W` rows `[w_x, w_h]` for gates i, f, g, o, then bias, h₀, c₀, head.
    #[allow(clippy::type_complexity)]
    fn tiny_nam_lstm() -> ([[f32; 2]; 4], [f32; 4], f32, f32, f32, f32, Vec<f32>) {
        let rows = [[0.5, -0.3], [0.2, 0.4], [0.9, 0.1], [-0.6, 0.7]];
        let bias = [0.1, 0.6, -0.2, 0.05];
        let (h0, c0, head_weight, head_bias) = (0.3, -0.4, 1.5, 0.02);
        let mut weights: Vec<f32> = rows.iter().flatten().copied().collect();
        weights.extend(bias);
        weights.extend([h0, c0, head_weight, head_bias]);
        (rows, bias, h0, c0, head_weight, head_bias, weights)
    }

    fn lstm_config(num_layers: usize, hidden_size: usize) -> Value {
        json!({"num_layers": num_layers, "input_size": 1, "hidden_size": hidden_size})
    }

    // ── NAM LSTM ─────────────────────────────────────────────────────────────

    /// Hand-computed hidden-1 LSTM in f64: checks the column split of the
    /// fused matrix, the gate order and the initial state position.
    #[test]
    fn nam_lstm_matches_hand_computation() -> Result<(), LoaderError> {
        let (rows, bias, h0, c0, head_weight, head_bias, weights) = tiny_nam_lstm();
        let mut model = load_nam(&bytes(&nam_document("LSTM", lstm_config(1, 1), weights)))?;
        assert_eq!(model.architecture_name(), "LSTM");

        let (mut hidden, mut cell) = (f64::from(h0), f64::from(c0));
        for input in [0.5f64, -0.25, 0.8, 0.0, -1.0] {
            let gate = |index: usize| {
                f64::from(rows[index][0]) * input
                    + f64::from(rows[index][1]) * hidden
                    + f64::from(bias[index])
            };
            let (input_gate, forget_gate) = (sigmoid(gate(0)), sigmoid(gate(1)));
            let (candidate, output_gate) = (gate(2).tanh(), sigmoid(gate(3)));
            cell = forget_gate * cell + input_gate * candidate;
            hidden = output_gate * cell.tanh();
            let expected = f64::from(head_weight) * hidden + f64::from(head_bias);
            let output = f64::from(model.process_sample(input as f32));
            assert!(
                (output - expected).abs() < 2e-3,
                "x={input}: got {output}, expected {expected}"
            );
        }
        Ok(())
    }

    /// `reset` returns to the file's `(h₀, c₀)`, not to zero.
    #[test]
    fn nam_lstm_reset_restores_file_initial_state() -> Result<(), LoaderError> {
        let (.., weights) = tiny_nam_lstm();
        let mut model = load_nam(&bytes(&nam_document("LSTM", lstm_config(1, 1), weights)))?;
        let first = model.process_sample(0.3);
        for _ in 0..16 {
            let _ = model.process_sample(0.9);
        }
        model.reset();
        assert_eq!(model.process_sample(0.3), first);
        Ok(())
    }

    /// Two stacked layers: the second takes the first's hidden width.
    #[test]
    fn nam_lstm_stacks_layers() -> Result<(), LoaderError> {
        let hidden = 3;
        let first_layer = 4 * hidden * (1 + hidden) + 4 * hidden + 2 * hidden;
        let second_layer = 4 * hidden * (hidden + hidden) + 4 * hidden + 2 * hidden;
        let count = first_layer + second_layer + hidden + 1;
        let weights: Vec<f32> = (0..count)
            .map(|index| (index as f32 * 0.37).sin() * 0.2)
            .collect();
        let model = load_nam(&bytes(&nam_document(
            "LSTM",
            lstm_config(2, hidden),
            weights,
        )))?;
        let PreparedModel::Lstm(lstm) = &model else {
            panic!("expected an LSTM");
        };
        assert_eq!(lstm.num_layers(), 2);
        assert_eq!(lstm.hidden_size(), hidden);
        assert_eq!(model.parameter_count(), count - 2 * 2 * hidden);
        Ok(())
    }

    #[test]
    fn nam_weight_count_must_match_config() {
        let (.., weights) = tiny_nam_lstm();
        let mut short = weights.clone();
        short.pop();
        assert!(matches!(
            load_nam(&bytes(&nam_document("LSTM", lstm_config(1, 1), short))),
            Err(LoaderError::TruncatedWeights {
                needed: 16,
                available: 15
            })
        ));
        let mut long = weights;
        long.push(0.0);
        assert!(matches!(
            load_nam(&bytes(&nam_document("LSTM", lstm_config(1, 1), long))),
            Err(LoaderError::TrailingWeights {
                used: 16,
                available: 17
            })
        ));
    }

    /// Huge declared sizes fail on the weight count, not by allocating.
    #[test]
    fn nam_absurd_sizes_fail_without_allocating() {
        let huge_hidden = nam_document("LSTM", lstm_config(1, usize::MAX / 2), vec![0.0; 4]);
        assert!(matches!(
            load_nam(&bytes(&huge_hidden)),
            Err(LoaderError::InvalidConfig { .. })
        ));
        let many_layers = nam_document("LSTM", lstm_config(usize::MAX, 1), vec![0.0; 4]);
        assert!(matches!(
            load_nam(&bytes(&many_layers)),
            Err(LoaderError::TruncatedWeights { .. })
        ));
    }

    #[test]
    fn nam_lstm_rejects_zero_hidden_size_and_wide_input() {
        assert!(matches!(
            load_nam(&bytes(&nam_document("LSTM", lstm_config(1, 0), vec![]))),
            Err(LoaderError::Model(ModelError::ZeroHiddenSize { .. }))
        ));
        // input_size 2, hidden 1: 4·3 + 4 + 1 + 1 + 1 + 1 = 20 weights.
        let wide = nam_document(
            "LSTM",
            json!({"num_layers": 1, "input_size": 2, "hidden_size": 1}),
            vec![0.0; 20],
        );
        assert!(matches!(
            load_nam(&bytes(&wide)),
            Err(LoaderError::Model(ModelError::LayerWidthMismatch {
                expected: 1,
                got: 2,
                ..
            }))
        ));
    }

    #[test]
    fn nam_rejects_unsupported_architecture() {
        let document = nam_document("ConvNet", json!({}), vec![]);
        assert!(matches!(
            load_nam(&bytes(&document)),
            Err(LoaderError::UnsupportedArchitecture { name }) if name == "ConvNet"
        ));
    }

    // ── NAM WaveNet ──────────────────────────────────────────────────────────

    fn array_config(
        input_size: usize,
        channels: usize,
        head_size: usize,
        kernel_size: usize,
        dilations: &[usize],
    ) -> Value {
        json!({
            "input_size": input_size,
            "condition_size": 1,
            "head_size": head_size,
            "channels": channels,
            "kernel_size": kernel_size,
            "dilations": dilations,
            "activation": "Tanh",
            "gated": false,
            "head_bias": false,
        })
    }

    /// Weight count of one non-gated array described by `array_config`.
    fn array_weight_count(
        input_size: usize,
        channels: usize,
        head_size: usize,
        kernel_size: usize,
        layers: usize,
    ) -> usize {
        let per_layer = channels * channels * kernel_size
            + channels
            + channels
            + channels * channels
            + channels;
        channels * input_size + layers * per_layer + head_size * channels
    }

    /// One single-channel tanh layer, computed by hand (kernel 1).
    #[test]
    fn nam_wavenet_matches_hand_computation() -> Result<(), LoaderError> {
        let config =
            json!({"layers": [array_config(1, 1, 1, 1, &[1])], "head": null, "head_scale": 0.5});
        // rechannel, conv w, conv b, mixin, 1×1 w, 1×1 b, head w, head_scale
        let weights = vec![0.5, 0.8, 0.1, 0.3, 0.7, 0.0, 2.0, 0.5];
        let mut model = load_nam(&bytes(&nam_document("WaveNet", config, weights)))?;
        assert_eq!(model.architecture_name(), "WaveNet");
        for input in [0.4f32, -0.9, 1.2] {
            let activation = (0.8 * 0.5 * input + 0.1 + 0.3 * input).tanh();
            let expected = 0.5 * 2.0 * activation;
            let output = model.process_sample(input);
            assert!(
                (output - expected).abs() < 1e-3,
                "x={input}: {output} vs {expected}"
            );
        }
        Ok(())
    }

    /// `[out, in, K]` → `[out, K, in]`.
    #[test]
    fn conv_weights_are_transposed_to_tap_major() {
        // out 2, in 3, K 2: file value = 100·out + 10·in + tap.
        let mut file = Vec::new();
        for output_channel in 0..2 {
            for input_channel in 0..3 {
                for tap in 0..2 {
                    file.push((100 * output_channel + 10 * input_channel + tap) as f32);
                }
            }
        }
        let packed = conv_weights_to_tap_major(&file, 2, 3, 2);
        let expected = [
            0.0, 10.0, 20.0, 1.0, 11.0, 21.0, 100.0, 110.0, 120.0, 101.0, 111.0, 121.0,
        ];
        assert_eq!(packed, expected);
    }

    /// The dilated history is wired with the oldest tap first: a kernel-2
    /// conv weighting only tap 0 delays its input by `dilation` samples.
    #[test]
    fn nam_wavenet_conv_tap_zero_is_the_oldest_sample() -> Result<(), LoaderError> {
        let mut config = array_config(1, 1, 1, 2, &[3]);
        config["activation"] = json!("ReLU");
        let config = json!({"layers": [config], "head": null, "head_scale": 1.0});
        // rechannel 1; conv [tap0 = 1, tap1 = 0], bias 0; mixin 0;
        // 1×1 0, 0; head 1; head_scale 1.
        let weights = vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let mut model = load_nam(&bytes(&nam_document("WaveNet", config, weights)))?;
        let inputs = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
        let outputs: Vec<f32> = inputs.iter().map(|x| model.process_sample(*x)).collect();
        assert_eq!(outputs, [0.0, 0.0, 0.0, 0.1, 0.2, 0.3]);
        Ok(())
    }

    /// Head bias, gating and a two-array chain all consume their weights.
    #[test]
    fn nam_wavenet_two_arrays_with_gating_and_head_bias_load() -> Result<(), LoaderError> {
        let mut first = array_config(1, 2, 2, 3, &[1, 2]);
        first["gated"] = json!(true);
        let mut second = array_config(2, 2, 1, 3, &[1]);
        second["head_bias"] = json!(true);
        second["activation"] = json!("Hardtanh");
        // Gated array: conv_out = 4.
        let first_count = 2 + 2 * (4 * 2 * 3 + 4 + 4 + 4 + 2) + 2 * 2;
        let second_count = array_weight_count(2, 2, 1, 3, 1) + 1;
        let count = first_count + second_count + 1;
        let weights: Vec<f32> = (0..count)
            .map(|index| (index as f32 * 0.61).cos() * 0.3)
            .collect();
        let config = json!({"layers": [first, second], "head": null, "head_scale": 0.02});
        let mut model = load_nam(&bytes(&nam_document("WaveNet", config, weights)))?;
        let PreparedModel::WaveNet(wavenet) = &model else {
            panic!("expected a WaveNet");
        };
        assert_eq!(wavenet.num_layer_arrays(), 2);
        assert_eq!(wavenet.num_layers(), 3);
        assert_eq!(model.parameter_count(), count);
        for step in 0..64 {
            assert!(model.process_sample((step as f32 * 0.1).sin()).is_finite());
        }
        Ok(())
    }

    #[test]
    fn nam_wavenet_rejects_unsupported_features() {
        let weights = || vec![0.0f32; array_weight_count(1, 1, 1, 1, 1) + 1];
        let with = |key: &str, value: Value| {
            let mut config = array_config(1, 1, 1, 1, &[1]);
            config[key] = value;
            nam_document(
                "WaveNet",
                json!({"layers": [config], "head": null, "head_scale": 1.0}),
                weights(),
            )
        };
        assert!(matches!(
            load_nam(&bytes(&with("activation", json!("PReLU")))),
            Err(LoaderError::Unsupported { feature }) if feature.contains("PReLU")
        ));
        assert!(matches!(
            load_nam(&bytes(&with("condition_size", json!(2)))),
            Err(LoaderError::Unsupported { feature }) if feature.contains("condition_size 2")
        ));
        assert!(matches!(
            load_nam(&bytes(&with("channels", json!(0)))),
            Err(LoaderError::InvalidConfig { .. })
        ));
        // Kernel 2 so the dilation actually widens the receptive field.
        let huge_dilation = nam_document(
            "WaveNet",
            json!({"layers": [array_config(1, 1, 1, 2, &[usize::MAX])], "head": null, "head_scale": 1.0}),
            vec![0.0f32; array_weight_count(1, 1, 1, 2, 1) + 1],
        );
        assert!(matches!(
            load_nam(&bytes(&huge_dilation)),
            Err(LoaderError::Model(ModelError::InvalidConv1dConfig { .. }))
        ));
        let post_head = nam_document(
            "WaveNet",
            json!({"layers": [array_config(1, 1, 1, 1, &[1])], "head": {"layers": 1}, "head_scale": 1.0}),
            weights(),
        );
        assert!(matches!(
            load_nam(&bytes(&post_head)),
            Err(LoaderError::Unsupported { feature }) if feature.contains("post-head")
        ));
    }

    #[test]
    fn nam_activation_names_map_to_engine_activations() {
        let pairs = [
            ("Tanh", Activation::Tanh),
            ("Fasttanh", Activation::Tanh),
            ("Hardtanh", Activation::Hardtanh),
            ("ReLU", Activation::Relu),
            ("LeakyReLU", Activation::LeakyRelu),
            ("Sigmoid", Activation::Sigmoid),
            ("SiLU", Activation::Silu),
        ];
        for (name, activation) in pairs {
            assert_eq!(nam_activation(name).ok(), Some(activation), "{name}");
        }
    }

    // ── NAM metadata ─────────────────────────────────────────────────────────

    fn metadata_of(extra: Value) -> Result<ModelMetadata, LoaderError> {
        let (.., weights) = tiny_nam_lstm();
        let mut document = nam_document("LSTM", lstm_config(1, 1), weights);
        if let (Some(target), Some(source)) = (document.as_object_mut(), extra.as_object()) {
            target.extend(source.clone());
        }
        Ok(load_nam(&bytes(&document))?.metadata().clone())
    }

    #[test]
    fn nam_metadata_prefers_gear_make_and_model() -> Result<(), LoaderError> {
        let meta = metadata_of(json!({
            "sample_rate": 48000.0,
            "metadata": {"name": "My capture", "gear_make": "Fender", "gear_model": "Twin", "loudness": -18.2},
        }))?;
        assert_eq!(meta.source_gear_name.as_deref(), Some("Fender Twin"));
        assert_eq!(meta.training_sample_rate, Some(48_000));
        assert_eq!(meta.format_name.as_deref(), Some("NAM"));
        assert!(meta.training_input_level_dbfs.is_none());

        let model_only =
            metadata_of(json!({"metadata": {"gear_model": "JCM800", "gear_make": "  "}}))?;
        assert_eq!(model_only.source_gear_name.as_deref(), Some("JCM800"));
        let name_only =
            metadata_of(json!({"metadata": {"name": "Plexi crunch", "gear_make": null}}))?;
        assert_eq!(name_only.source_gear_name.as_deref(), Some("Plexi crunch"));
        Ok(())
    }

    #[test]
    fn nam_metadata_tolerates_missing_or_odd_fields() -> Result<(), LoaderError> {
        let bare = metadata_of(json!({}))?;
        assert!(bare.source_gear_name.is_none());
        assert!(bare.training_sample_rate.is_none());
        let odd = metadata_of(json!({"sample_rate": "48k", "metadata": {"gear_make": 42}}))?;
        assert!(odd.source_gear_name.is_none());
        assert!(odd.training_sample_rate.is_none());
        let negative = metadata_of(json!({"sample_rate": -1}))?;
        assert!(negative.training_sample_rate.is_none());
        Ok(())
    }

    // ── Proteus ──────────────────────────────────────────────────────────────

    /// A hidden-1 Proteus model: per-gate `[w_ih, w_hh, b_ih, b_hh]`.
    const PROTEUS_GATES: [[f32; 4]; 4] = [
        [0.4, -0.2, 0.05, 0.05],
        [0.3, 0.5, 0.4, 0.2],
        [-0.7, 0.2, -0.1, 0.0],
        [0.6, -0.4, 0.1, -0.05],
    ];

    fn proteus_document(skip: usize) -> Value {
        let column =
            |index: usize| -> Vec<f32> { PROTEUS_GATES.iter().map(|gate| gate[index]).collect() };
        let as_rows = |values: Vec<f32>| -> Vec<Vec<f32>> {
            values.into_iter().map(|value| vec![value]).collect()
        };
        json!({
            "model_data": {
                "model": "SimpleRNN", "input_size": 1, "skip": skip, "output_size": 1,
                "unit_type": "LSTM", "num_layers": 1, "hidden_size": 1, "bias_fl": true,
            },
            "state_dict": {
                "rec.weight_ih_l0": as_rows(column(0)),
                "rec.weight_hh_l0": as_rows(column(1)),
                "rec.bias_ih_l0": column(2),
                "rec.bias_hh_l0": column(3),
                "lin.weight": [[1.25]],
                "lin.bias": [-0.1],
            },
        })
    }

    /// Hand-computed in f64, including the fused biases and the skip.
    #[test]
    fn proteus_matches_hand_computation() -> Result<(), LoaderError> {
        let mut model = load_proteus(&bytes(&proteus_document(1)))?;
        assert_eq!(model.metadata().format_name.as_deref(), Some("Proteus"));
        let (mut hidden, mut cell) = (0.0f64, 0.0f64);
        for input in [0.5f64, -0.3, 0.9, 0.0] {
            let gate = |index: usize| {
                let [w_ih, w_hh, b_ih, b_hh] = PROTEUS_GATES[index].map(f64::from);
                w_ih * input + w_hh * hidden + b_ih + b_hh
            };
            cell = sigmoid(gate(1)) * cell + sigmoid(gate(0)) * gate(2).tanh();
            hidden = sigmoid(gate(3)) * cell.tanh();
            let expected = 1.25 * hidden - 0.1 + input;
            let output = f64::from(model.process_sample(input as f32));
            assert!(
                (output - expected).abs() < 2e-3,
                "x={input}: {output} vs {expected}"
            );
        }
        Ok(())
    }

    /// `skip: 0` drops the dry term.
    #[test]
    fn proteus_skip_zero_has_no_dry_term() -> Result<(), LoaderError> {
        let mut with_skip = load_proteus(&bytes(&proteus_document(1)))?;
        let mut without = load_proteus(&bytes(&proteus_document(0)))?;
        let difference = with_skip.process_sample(0.7) - without.process_sample(0.7);
        assert!((difference - 0.7).abs() < 1e-6);
        Ok(())
    }

    /// Biases are optional (`nn.LSTM(bias=False)`, `bias_fl: false`).
    #[test]
    fn proteus_biases_are_optional() -> Result<(), LoaderError> {
        let mut document = proteus_document(0);
        if let Some(tensors) = document["state_dict"].as_object_mut() {
            for name in ["rec.bias_ih_l0", "rec.bias_hh_l0", "lin.bias"] {
                tensors.remove(name);
            }
        }
        let mut model = load_proteus(&bytes(&document))?;
        // Zero state, zero biases, zero input → exactly zero output.
        assert_eq!(model.process_sample(0.0), 0.0);
        Ok(())
    }

    #[test]
    fn proteus_missing_or_misshapen_tensors_are_reported() {
        let mut missing = proteus_document(1);
        if let Some(tensors) = missing["state_dict"].as_object_mut() {
            tensors.remove("rec.weight_hh_l0");
        }
        assert!(matches!(
            load_proteus(&bytes(&missing)),
            Err(LoaderError::MissingTensor { name }) if name == "rec.weight_hh_l0"
        ));

        let mut ragged = proteus_document(1);
        ragged["state_dict"]["rec.weight_hh_l0"][2] = json!([0.1, 0.2]);
        assert!(matches!(
            load_proteus(&bytes(&ragged)),
            Err(LoaderError::TensorShape { expected, got, .. })
                if expected == [4, 1] && got == [4, 2]
        ));

        let mut short_bias = proteus_document(1);
        short_bias["state_dict"]["rec.bias_ih_l0"] = json!([0.0, 0.0]);
        assert!(matches!(
            load_proteus(&bytes(&short_bias)),
            Err(LoaderError::TensorShape { expected, got, .. }) if expected == [4] && got == [2]
        ));

        let mut wrong_type = proteus_document(1);
        wrong_type["state_dict"]["lin.weight"] = json!("weights");
        assert!(matches!(
            load_proteus(&bytes(&wrong_type)),
            Err(LoaderError::ParseError { message }) if message.contains("lin.weight")
        ));
    }

    #[test]
    fn proteus_rejects_unsupported_headers() {
        let with = |key: &str, value: Value| {
            let mut document = proteus_document(1);
            document["model_data"][key] = value;
            load_proteus(&bytes(&document))
        };
        assert!(matches!(
            with("unit_type", json!("GRU")),
            Err(LoaderError::UnsupportedArchitecture { name }) if name == "GRU"
        ));
        assert!(matches!(
            with("input_size", json!(2)),
            Err(LoaderError::Unsupported { feature }) if feature.contains("conditioned")
        ));
        assert!(matches!(
            with("output_size", json!(2)),
            Err(LoaderError::Unsupported { .. })
        ));
        assert!(matches!(
            with("skip", json!(2)),
            Err(LoaderError::InvalidConfig { .. })
        ));
        assert!(matches!(
            with("hidden_size", json!(0)),
            Err(LoaderError::Model(ModelError::ZeroHiddenSize { .. }))
        ));
        // Declaring a second layer requires its tensors.
        assert!(matches!(
            with("num_layers", json!(2)),
            Err(LoaderError::MissingTensor { name }) if name == "rec.weight_ih_l1"
        ));
    }

    // ── Format detection ─────────────────────────────────────────────────────

    #[test]
    fn load_model_detects_the_format() -> Result<(), LoaderError> {
        let (.., weights) = tiny_nam_lstm();
        let nam = load_model(&bytes(&nam_document("LSTM", lstm_config(1, 1), weights)))?;
        assert_eq!(nam.metadata().format_name.as_deref(), Some("NAM"));
        let proteus = load_model(&bytes(&proteus_document(1)))?;
        assert_eq!(proteus.metadata().format_name.as_deref(), Some("Proteus"));
        Ok(())
    }

    #[test]
    fn load_model_rejects_unknown_and_malformed_payloads() {
        assert!(matches!(
            load_model(br#"{"layers": []}"#),
            Err(LoaderError::UnknownFormat)
        ));
        assert!(matches!(
            load_model(b"[1, 2]"),
            Err(LoaderError::UnknownFormat)
        ));
        assert!(matches!(
            load_model(b"{ not json"),
            Err(LoaderError::ParseError { .. })
        ));
        assert!(matches!(
            load_model(&[]),
            Err(LoaderError::ParseError { .. })
        ));
        // A NAM-looking file with a broken field is a parse error, not
        // "unknown format".
        assert!(matches!(
            load_model(br#"{"architecture": "LSTM", "weights": "x", "config": {}}"#),
            Err(LoaderError::ParseError { .. })
        ));
    }

    /// Phrase the user-facing docs used to flag the missing loader.
    const NO_LOADER_NOTICE: &str = "cannot load model files yet";

    /// The loaders are implemented, so no document may still claim that
    /// model files cannot be loaded.
    #[test]
    fn docs_no_longer_flag_a_missing_loader() {
        let documents = [
            ("README.md", include_str!("../../README.md")),
            (
                "docs/Roadmap-01-neural-amp.md",
                include_str!("../../docs/Roadmap-01-neural-amp.md"),
            ),
        ];
        for (name, text) in documents {
            assert!(
                !text.contains(NO_LOADER_NOTICE),
                "{name}: remove the stale \"{NO_LOADER_NOTICE}\" notice"
            );
        }
    }
}
