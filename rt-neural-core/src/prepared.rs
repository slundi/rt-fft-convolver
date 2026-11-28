//! `PreparedModel` — the RT-safe entry point uniting LSTM and WaveNet.
//!
//! # What the loader produces
//!
//! The off-thread [`loader`](crate::loader) (NAM `.nam` or Proteus /
//! GuitarML `.json`) parses a model file, validates it, transposes weight
//! tensors into the gate-major / channel-major layouts expected by
//! [`LstmCell`] and [`Conv1d`], and hands the result to the audio thread as
//! a [`PreparedModel`] enum.
//!
//! The audio thread then calls the single hot method:
//!
//! ```rust,ignore
//! # use rt_neural_core::PreparedModel;
//! let output_sample = model.process_sample(input_sample);
//! ```
//!
//! # Architecture dispatch
//!
//! The enum uses static dispatch — the audio thread pays one branch per
//! sample to select LSTM vs WaveNet.  Once inside the arm, all further
//! calls are direct.  This mirrors how NAM's C++ engine dispatches, and
//! avoids the vtable indirection of a trait object.
//!
//! # Real-time safety
//!
//! Both [`process_sample`](PreparedModel::process_sample) and
//! [`reset`](PreparedModel::reset) are allocation-free.  The
//! [`slot_bank`](crate::slot_bank) layer handles model *swap* off-thread.
//! `Clone` allocates and is meant for the control thread (e.g. handing a
//! fresh copy of a slot's model to the audio thread on every activation).
//!
//! # Validation
//!
//! Model files are untrusted input, so every constructor checks the shapes
//! the render path relies on and returns a [`ModelError`] instead of
//! building a model whose `process_sample` would slice out of bounds on the
//! audio thread (and abort the host under `panic = "abort"`).  A
//! successfully constructed model never panics while rendering.

use crate::activations::{Activation, sigmoid};
use crate::conv1d::Conv1d;
use crate::dense::Dense;
use crate::error::ModelError;
use crate::lstm::LstmCell;
use crate::metadata::ModelMetadata;

// ─── LSTM model ──────────────────────────────────────────────────────────────

/// A stacked LSTM amp model — one or more [`LstmCell`] layers followed by a
/// dense head that projects to a single output sample.
///
/// This is the shape NAM's LSTM variants and every Proteus / GuitarML
/// model take: `N` recurrent layers of identical hidden width, then a
/// `[hidden_size, 1]` linear head.  Proteus models additionally add the
/// input sample back onto the head output (see
/// [`with_input_skip`](Self::with_input_skip)).
#[derive(Clone)]
pub struct LstmModel {
    /// Recurrent layers; each consumes the previous layer's hidden state.
    /// The first layer takes the raw audio sample (input width 1).
    layers: Vec<LstmCell>,
    /// Dense head, shape `[1, hidden_size]`, applied to the final layer's
    /// hidden state.  Stored as a plain slice so a `Dense` isn't overkill
    /// for a 1-row matmul.
    head_weights: Box<[f32]>,
    /// Scalar bias of the head.
    head_bias: f32,
    /// `1.0` when the input sample is added to the output (residual skip),
    /// else `0.0` — a multiply instead of a per-sample branch.
    input_skip_gain: f32,
    /// Scratch buffer of length 1 (`process_sample` returns f32 via this).
    output_scratch: [f32; 1],
    /// Provenance / training metadata (unknown by default; populated by
    /// the loader or [`with_metadata`](Self::with_metadata)).
    metadata: ModelMetadata,
}

impl LstmModel {
    /// Construct a stacked LSTM amp model.
    ///
    /// `layers` must be non-empty.  The input to the *first* layer is a
    /// single audio sample, so `layers[0].input_size() == 1`; each further
    /// layer's input size must equal the previous layer's hidden size; and
    /// `head_weights.len()` must equal the final layer's hidden size.
    ///
    /// **Not** real-time safe.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NoLayers`] if `layers` is empty.
    /// - [`ModelError::LayerWidthMismatch`] if a layer's input size does not
    ///   match what feeds it.
    /// - [`ModelError::WidthMismatch`] if the head length is wrong.
    pub fn new(
        layers: Vec<LstmCell>,
        head_weights: Vec<f32>,
        head_bias: f32,
    ) -> Result<Self, ModelError> {
        if layers.is_empty() {
            return Err(ModelError::NoLayers {
                architecture: "LSTM",
            });
        }
        // Width flowing into each layer: the raw sample, then the previous
        // layer's hidden state.
        let mut feeding_width = 1;
        for (layer_index, layer) in layers.iter().enumerate() {
            if layer.input_size() != feeding_width {
                return Err(ModelError::LayerWidthMismatch {
                    layer: layer_index,
                    expected: feeding_width,
                    got: layer.input_size(),
                });
            }
            feeding_width = layer.hidden_size();
        }
        if head_weights.len() != feeding_width {
            return Err(ModelError::WidthMismatch {
                what: "LSTM head weights",
                expected: feeding_width,
                got: head_weights.len(),
            });
        }
        Ok(Self {
            layers,
            head_weights: head_weights.into_boxed_slice(),
            head_bias,
            input_skip_gain: 0.0,
            output_scratch: [0.0f32; 1],
            metadata: ModelMetadata::default(),
        })
    }

    /// Add the input sample to the head output (`y = head(h) + x`).
    ///
    /// Proteus / GuitarML `SimpleRNN` models are trained with this residual
    /// skip (`"skip": 1` in the file), so the network only learns the
    /// difference between the dry and the amped signal.  Off by default.
    #[must_use]
    pub fn with_input_skip(mut self, enabled: bool) -> Self {
        self.input_skip_gain = if enabled { 1.0 } else { 0.0 };
        self
    }

    /// Attach provenance / training metadata to the model.  Chainable —
    /// callers typically do
    /// `LstmModel::new(..)?.with_metadata(loader_metadata)`.
    #[must_use]
    pub fn with_metadata(mut self, metadata: ModelMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Read-only view of the attached metadata.
    #[inline]
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Total number of stored scalar parameters across the LSTM stack and
    /// the dense head (`+1` for `head_bias`).
    pub fn parameter_count(&self) -> usize {
        let layers_count: usize = self.layers.iter().map(LstmCell::parameter_count).sum();
        layers_count + self.head_weights.len() + 1
    }

    /// Number of stacked LSTM layers.
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Hidden width shared by all layers (LSTM stacks in NAM / Proteus
    /// carry a single hidden width across the stack).
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.layers.first().map(LstmCell::hidden_size).unwrap_or(0)
    }

    /// Whether the input sample is added to the output.
    #[inline]
    pub fn has_input_skip(&self) -> bool {
        self.input_skip_gain != 0.0
    }

    /// Restore every layer's recurrent state to its initial value.
    #[inline]
    pub fn reset(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.reset();
        }
    }

    /// Process one audio sample.
    #[inline]
    fn process_sample(&mut self, input_sample: f32) -> f32 {
        self.output_scratch[0] = input_sample;
        // Feed each recurrent layer with the previous layer's hidden output.
        // Layer 0 takes the raw sample; subsequent layers consume the
        // previous layer's `hidden()` slice.
        let mut input_view: &[f32] = &self.output_scratch;
        for layer in self.layers.iter_mut() {
            layer.process_sample(input_view);
            input_view = layer.hidden();
        }

        // Head: dot(head_weights, final_hidden) + head_bias.  After the loop
        // `input_view` is the final layer's hidden state (`new` guarantees
        // at least one layer).
        let mut accumulator = self.head_bias;
        for (weight, hidden_value) in self.head_weights.iter().zip(input_view.iter()) {
            accumulator += weight * hidden_value;
        }
        accumulator + self.input_skip_gain * input_sample
    }
}

// ─── WaveNet model ───────────────────────────────────────────────────────────
//
// Topology (NAM `wavenet`, matching the PyTorch trainer):
//
//   x ─► array 0 ─► array 1 ─► … ─► array N-1
//        │  ▲        │  ▲               │
//        │  └ x      │  └ x             └► head_out · head_scale ─► y
//        └ head_out ─┘ (head chain)
//
// Every layer also receives the raw input sample `x` as its *condition*.
// Inside an array, layers pass a residual stream forward and add their
// activations into a shared head accumulator, which the array's
// head-rechannel projects into the next array's head accumulator.

/// One dilated layer of a [`WaveNetLayerArray`] (NAM `_Layer`).
///
/// ```text
/// z     = conv(x) + mixin · condition      length C, or 2C when gated
/// a     = act(z)                           not gated
///       = act(z[..C]) ⊙ σ(z[C..])          gated
/// head += a                                skip path to the array's head
/// x'    = x + W₁ₓ₁ · a + b₁ₓ₁              residual path to the next layer
/// ```
///
/// `C` is the array's channel count; `condition` is the raw input sample.
#[derive(Clone)]
pub struct WaveNetLayer {
    /// Dilated causal conv, `C → C` (or `C → 2C` when gated), with bias.
    conv: Conv1d,
    /// Bias-free `1 → conv_out` mix-in of the condition (the raw sample).
    input_mixin: Box<[f32]>,
    /// `C → C` projection of the activation back onto the residual stream.
    one_by_one: Dense,
    activation: Activation,
    gated: bool,
    /// Conv output / activation scratch, length `conv_out`.
    conv_scratch: Box<[f32]>,
    /// 1×1 projection output, length `C`.
    residual_scratch: Box<[f32]>,
    channels: usize,
}

impl WaveNetLayer {
    /// Assemble one layer.
    ///
    /// - `conv` — dilated causal conv taking `channels` inputs to
    ///   `channels` outputs (`2 · channels` when `gated`).
    /// - `input_mixin` — one weight per conv output channel.
    /// - `one_by_one` — `channels → channels` dense with bias.
    ///
    /// **Not** real-time safe.
    ///
    /// # Errors
    ///
    /// - [`ModelError::WidthMismatch`] if the conv output or the mix-in does
    ///   not match `channels` (doubled when gated).
    /// - [`ModelError::WeightShapeMismatch`] if `one_by_one` is not square
    ///   over `channels`.
    pub fn new(
        conv: Conv1d,
        input_mixin: Vec<f32>,
        one_by_one: Dense,
        activation: Activation,
        gated: bool,
    ) -> Result<Self, ModelError> {
        let channels = conv.in_channels();
        let conv_out = if gated { 2 * channels } else { channels };
        if conv.out_channels() != conv_out {
            return Err(ModelError::WidthMismatch {
                what: "WaveNet layer conv output channels",
                expected: conv_out,
                got: conv.out_channels(),
            });
        }
        if input_mixin.len() != conv_out {
            return Err(ModelError::WidthMismatch {
                what: "WaveNet layer input mixin",
                expected: conv_out,
                got: input_mixin.len(),
            });
        }
        if one_by_one.input_size() != channels || one_by_one.output_size() != channels {
            return Err(ModelError::WeightShapeMismatch {
                expected_rows: channels,
                expected_cols: channels,
                got_rows: one_by_one.output_size(),
                got_cols: one_by_one.input_size(),
            });
        }
        Ok(Self {
            conv,
            input_mixin: input_mixin.into_boxed_slice(),
            one_by_one,
            activation,
            gated,
            conv_scratch: vec![0.0f32; conv_out].into_boxed_slice(),
            residual_scratch: vec![0.0f32; channels].into_boxed_slice(),
            channels,
        })
    }

    /// Residual channel count `C`.
    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Stored scalar parameters: conv weights + bias, mix-in, 1×1 weights +
    /// bias.
    #[inline]
    pub fn parameter_count(&self) -> usize {
        self.conv.parameter_count() + self.input_mixin.len() + self.one_by_one.parameter_count()
    }

    /// Zero the conv history.
    #[inline]
    fn reset(&mut self) {
        self.conv.reset();
    }

    /// Advance one sample: `frame` (the residual stream, length `C`) is
    /// updated in place and the activation is added into `head`.
    #[inline]
    fn process_frame(&mut self, frame: &mut [f32], condition: f32, head: &mut [f32]) {
        self.conv.forward(frame, &mut self.conv_scratch);
        for (pre_activation, mixin_weight) in
            self.conv_scratch.iter_mut().zip(self.input_mixin.iter())
        {
            *pre_activation += mixin_weight * condition;
        }

        // Not gated: `gate` is empty.  Gated: the top half carries the
        // signal, the bottom half a sigmoid gate (WaveNet's gated unit).
        let (activated, gate) = self.conv_scratch.split_at_mut(self.channels);
        self.activation.apply_slice(activated);
        if self.gated {
            for (signal, gate_value) in activated.iter_mut().zip(gate.iter()) {
                *signal *= sigmoid(*gate_value);
            }
        }

        for (head_cell, value) in head.iter_mut().zip(activated.iter()) {
            *head_cell += value;
        }
        self.one_by_one
            .forward(activated, &mut self.residual_scratch);
        for (frame_cell, residual) in frame.iter_mut().zip(self.residual_scratch.iter()) {
            *frame_cell += residual;
        }
    }
}

/// A stack of [`WaveNetLayer`]s sharing one channel count (NAM
/// `_LayerArray`).
///
/// ```text
/// x₀    = R · input                       rechannel, no bias
/// head  = head_in  (or 0 for the first array)
/// xₖ₊₁  = layerₖ(xₖ, condition, &mut head)
/// out   = H · head + b_H                  head rechannel (bias optional)
/// ```
#[derive(Clone)]
pub struct WaveNetLayerArray {
    /// `input_size → C`, bias held at zero.
    rechannel: Dense,
    layers: Vec<WaveNetLayer>,
    /// `C → head_size`; bias is zero when the file declares none.
    head_rechannel: Dense,
    head_has_bias: bool,
    /// Residual stream, length `C` — after `process`, the array's output.
    frame: Box<[f32]>,
    /// Head accumulator, length `C`.
    head_accumulator: Box<[f32]>,
    /// Head-rechannel output, length `head_size`.
    head_output: Box<[f32]>,
}

impl WaveNetLayerArray {
    /// Assemble a layer array.
    ///
    /// - `rechannel_weights` — row-major `[channels, input_size]`.
    /// - `layers` — non-empty; all share `channels`.
    /// - `head_weights` — row-major `[head_size, channels]`.
    /// - `head_bias` — length `head_size`, or `None` for a bias-free head.
    ///
    /// **Not** real-time safe.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NoLayers`] if `layers` is empty.
    /// - [`ModelError::LayerWidthMismatch`] if a layer's channel count
    ///   differs from the first layer's.
    /// - [`ModelError::WeightShapeMismatch`] / [`ModelError::BiasLengthMismatch`]
    ///   if the rechannel or head tensors have the wrong length.
    pub fn new(
        input_size: usize,
        rechannel_weights: Vec<f32>,
        layers: Vec<WaveNetLayer>,
        head_size: usize,
        head_weights: Vec<f32>,
        head_bias: Option<Vec<f32>>,
    ) -> Result<Self, ModelError> {
        let Some(first) = layers.first() else {
            return Err(ModelError::NoLayers {
                architecture: "WaveNet",
            });
        };
        let channels = first.channels();
        if let Some((layer_index, layer)) = layers
            .iter()
            .enumerate()
            .find(|(_, layer)| layer.channels() != channels)
        {
            return Err(ModelError::LayerWidthMismatch {
                layer: layer_index,
                expected: channels,
                got: layer.channels(),
            });
        }
        let rechannel = Dense::new(
            rechannel_weights,
            vec![0.0f32; channels],
            input_size,
            channels,
        )?;
        let head_has_bias = head_bias.is_some();
        let head_bias = head_bias.unwrap_or_else(|| vec![0.0f32; head_size]);
        let head_rechannel = Dense::new(head_weights, head_bias, channels, head_size)?;
        Ok(Self {
            rechannel,
            layers,
            head_rechannel,
            head_has_bias,
            frame: vec![0.0f32; channels].into_boxed_slice(),
            head_accumulator: vec![0.0f32; channels].into_boxed_slice(),
            head_output: vec![0.0f32; head_size].into_boxed_slice(),
        })
    }

    /// Width of the array's input (1 for the first array, else the
    /// previous array's channel count).
    #[inline]
    pub fn input_size(&self) -> usize {
        self.rechannel.input_size()
    }

    /// Residual channel count shared by every layer.
    #[inline]
    pub fn channels(&self) -> usize {
        self.frame.len()
    }

    /// Width of the head-rechannel output.
    #[inline]
    pub fn head_size(&self) -> usize {
        self.head_output.len()
    }

    /// Number of layers in the array.
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Stored scalar parameters (the zero biases standing in for
    /// bias-free tensors are not counted).
    pub fn parameter_count(&self) -> usize {
        let layers_count: usize = self.layers.iter().map(WaveNetLayer::parameter_count).sum();
        let rechannel_count = self.rechannel.parameter_count() - self.rechannel.output_size();
        let head_count = if self.head_has_bias {
            self.head_rechannel.parameter_count()
        } else {
            self.head_rechannel.parameter_count() - self.head_rechannel.output_size()
        };
        rechannel_count + layers_count + head_count
    }

    /// Zero every layer's history.
    #[inline]
    fn reset(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.reset();
        }
    }

    /// Advance one sample.  `input` has length `input_size`; `head_input`,
    /// when present, has length `channels` (validated by
    /// [`WaveNetModel::new`]).
    #[inline]
    fn process(&mut self, input: &[f32], condition: f32, head_input: Option<&[f32]>) {
        self.rechannel.forward(input, &mut self.frame);
        match head_input {
            Some(previous_head) => self.head_accumulator.copy_from_slice(previous_head),
            None => self.head_accumulator.fill(0.0),
        }
        for layer in self.layers.iter_mut() {
            layer.process_frame(&mut self.frame, condition, &mut self.head_accumulator);
        }
        self.head_rechannel
            .forward(&self.head_accumulator, &mut self.head_output);
    }
}

/// A WaveNet amp model — a chain of [`WaveNetLayerArray`]s whose final
/// head output, times `head_scale`, is the output sample.
///
/// The dilations grow geometrically (typically `1, 2, 4, ..., 512`), which
/// gives the receptive field required to capture guitar harmonic decay
/// with a much smaller parameter budget than an equivalent LSTM would need
/// for the same fidelity.
#[derive(Clone)]
pub struct WaveNetModel {
    arrays: Vec<WaveNetLayerArray>,
    head_scale: f32,
    /// The raw sample as a length-1 frame (the first array's input).
    input_scratch: [f32; 1],
    /// Provenance / training metadata (unknown by default; populated by
    /// the loader or [`with_metadata`](Self::with_metadata)).
    metadata: ModelMetadata,
}

impl WaveNetModel {
    /// Assemble a WaveNet amp model.
    ///
    /// `arrays` must be non-empty and chain: the first takes one input
    /// sample; array `k` takes array `k-1`'s channels as input, and its
    /// channel count equals array `k-1`'s head size (the head chain); the
    /// last array's head size is 1.
    ///
    /// **Not** real-time safe.
    ///
    /// # Errors
    ///
    /// - [`ModelError::NoLayers`] if `arrays` is empty.
    /// - [`ModelError::LayerWidthMismatch`] if an array's input width does
    ///   not match what feeds it.
    /// - [`ModelError::WidthMismatch`] if the head chain is broken or the
    ///   final head is not a single sample.
    pub fn new(arrays: Vec<WaveNetLayerArray>, head_scale: f32) -> Result<Self, ModelError> {
        let Some(last) = arrays.last() else {
            return Err(ModelError::NoLayers {
                architecture: "WaveNet",
            });
        };
        if last.head_size() != 1 {
            return Err(ModelError::WidthMismatch {
                what: "WaveNet final head size",
                expected: 1,
                got: last.head_size(),
            });
        }
        let mut feeding_width = 1;
        let mut feeding_head: Option<usize> = None;
        for (array_index, array) in arrays.iter().enumerate() {
            if array.input_size() != feeding_width {
                return Err(ModelError::LayerWidthMismatch {
                    layer: array_index,
                    expected: feeding_width,
                    got: array.input_size(),
                });
            }
            if let Some(head_size) = feeding_head
                && array.channels() != head_size
            {
                return Err(ModelError::WidthMismatch {
                    what: "WaveNet head chain (previous head size vs. channels)",
                    expected: head_size,
                    got: array.channels(),
                });
            }
            feeding_width = array.channels();
            feeding_head = Some(array.head_size());
        }
        Ok(Self {
            arrays,
            head_scale,
            input_scratch: [0.0f32; 1],
            metadata: ModelMetadata::default(),
        })
    }

    /// Attach provenance / training metadata to the model.  Chainable.
    #[must_use]
    pub fn with_metadata(mut self, metadata: ModelMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Read-only view of the attached metadata.
    #[inline]
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Total number of stored scalar parameters (every array, plus the
    /// scalar `head_scale`).
    pub fn parameter_count(&self) -> usize {
        let arrays_count: usize = self
            .arrays
            .iter()
            .map(WaveNetLayerArray::parameter_count)
            .sum();
        arrays_count + 1
    }

    /// Number of layer arrays.
    #[inline]
    pub fn num_layer_arrays(&self) -> usize {
        self.arrays.len()
    }

    /// Total number of dilated layers across all arrays.
    pub fn num_layers(&self) -> usize {
        self.arrays.iter().map(WaveNetLayerArray::num_layers).sum()
    }

    /// Zero every layer's history.
    #[inline]
    pub fn reset(&mut self) {
        for array in self.arrays.iter_mut() {
            array.reset();
        }
    }

    /// Process one audio sample.
    #[inline]
    fn process_sample(&mut self, input_sample: f32) -> f32 {
        self.input_scratch[0] = input_sample;
        // Array `k` reads array `k-1`'s residual output and head output, so
        // split the stack into the processed prefix and the current array.
        for array_index in 0..self.arrays.len() {
            let (processed, remaining) = self.arrays.split_at_mut(array_index);
            let Some(current) = remaining.first_mut() else {
                break;
            };
            match processed.last() {
                None => current.process(&self.input_scratch, input_sample, None),
                Some(previous) => {
                    current.process(&previous.frame, input_sample, Some(&previous.head_output))
                }
            }
        }
        let head = self
            .arrays
            .last()
            .and_then(|array| array.head_output.first())
            .copied()
            .unwrap_or(0.0);
        self.head_scale * head
    }
}

// ─── The dispatch enum ───────────────────────────────────────────────────────

/// A ready-to-run neural amp model.
///
/// Constructed by the NAM / Proteus [`loader`](crate::loader) (or by hand),
/// then owned by an [`crate::slot_bank::ModelSlotBank`] for click-free
/// hot-swap.  Cheap to hold in an `Option<PreparedModel>` — the empty slot
/// is a null variant.
#[derive(Clone)]
pub enum PreparedModel {
    /// Stacked LSTM (NAM LSTM variant, Proteus / GuitarML).
    Lstm(LstmModel),
    /// WaveNet layer arrays (NAM "Standard", "Lite", "Feather", "Nano").
    WaveNet(WaveNetModel),
}

impl PreparedModel {
    /// Process one audio sample.
    ///
    /// **Real-time safe** — one branch on the variant tag, then a straight
    /// call into the concrete model.
    #[inline]
    pub fn process_sample(&mut self, input_sample: f32) -> f32 {
        match self {
            PreparedModel::Lstm(model) => model.process_sample(input_sample),
            PreparedModel::WaveNet(model) => model.process_sample(input_sample),
        }
    }

    /// Restore all recurrent state / ring buffers to their initial value.
    #[inline]
    pub fn reset(&mut self) {
        match self {
            PreparedModel::Lstm(model) => model.reset(),
            PreparedModel::WaveNet(model) => model.reset(),
        }
    }

    /// Read-only view of the provenance / training metadata carried with
    /// this model.  Used by the plugin editor's model-info panel.
    #[inline]
    pub fn metadata(&self) -> &ModelMetadata {
        match self {
            PreparedModel::Lstm(model) => model.metadata(),
            PreparedModel::WaveNet(model) => model.metadata(),
        }
    }

    /// Human-readable name of the architecture — used by the editor's
    /// metadata panel.
    #[inline]
    pub fn architecture_name(&self) -> &'static str {
        match self {
            PreparedModel::Lstm(_) => "LSTM",
            PreparedModel::WaveNet(_) => "WaveNet",
        }
    }

    /// Total number of stored scalar parameters in the model.
    #[inline]
    pub fn parameter_count(&self) -> usize {
        match self {
            PreparedModel::Lstm(model) => model.parameter_count(),
            PreparedModel::WaveNet(model) => model.parameter_count(),
        }
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// An all-zero LSTM cell of the given widths.
    fn zero_cell(input_size: usize, hidden_size: usize) -> Result<LstmCell, ModelError> {
        LstmCell::new(
            vec![0.0f32; 4 * hidden_size * input_size],
            vec![0.0f32; 4 * hidden_size * hidden_size],
            vec![0.0f32; 4 * hidden_size],
            input_size,
            hidden_size,
        )
    }

    /// A kernel-1 conv with every weight and bias set to the given values.
    fn uniform_conv(
        in_channels: usize,
        out_channels: usize,
        weight: f32,
        bias: f32,
    ) -> Result<Conv1d, ModelError> {
        Conv1d::new(
            vec![weight; out_channels * in_channels],
            vec![bias; out_channels],
            in_channels,
            out_channels,
            1,
            1,
        )
    }

    /// An all-zero, non-gated tanh layer of `channels` channels.
    fn zero_layer(channels: usize) -> Result<WaveNetLayer, ModelError> {
        WaveNetLayer::new(
            uniform_conv(channels, channels, 0.0, 0.0)?,
            vec![0.0f32; channels],
            Dense::new(
                vec![0.0f32; channels * channels],
                vec![0.0f32; channels],
                channels,
                channels,
            )?,
            Activation::Tanh,
            false,
        )
    }

    /// An all-zero array: `input_size → channels`, head `channels → head_size`.
    fn zero_array(
        input_size: usize,
        channels: usize,
        head_size: usize,
    ) -> Result<WaveNetLayerArray, ModelError> {
        WaveNetLayerArray::new(
            input_size,
            vec![0.0f32; channels * input_size],
            vec![zero_layer(channels)?],
            head_size,
            vec![0.0f32; head_size * channels],
            None,
        )
    }

    // ── Shape validation (untrusted model files) ─────────────────────────────

    #[test]
    fn lstm_without_layers_is_rejected() {
        let result = LstmModel::new(Vec::new(), Vec::new(), 0.0);
        assert!(matches!(
            result,
            Err(ModelError::NoLayers {
                architecture: "LSTM"
            })
        ));
    }

    /// The first layer is fed one raw sample; a wider input is refused.
    #[test]
    fn lstm_first_layer_must_take_one_sample() -> Result<(), ModelError> {
        let result = LstmModel::new(vec![zero_cell(3, 4)?], vec![0.0; 4], 0.0);
        assert!(matches!(
            result,
            Err(ModelError::LayerWidthMismatch {
                layer: 0,
                expected: 1,
                got: 3
            })
        ));
        Ok(())
    }

    /// Layer 1 must accept layer 0's hidden width.
    #[test]
    fn lstm_stacked_layer_widths_must_chain() -> Result<(), ModelError> {
        let layers = vec![zero_cell(1, 4)?, zero_cell(5, 4)?];
        let result = LstmModel::new(layers, vec![0.0; 4], 0.0);
        assert!(matches!(
            result,
            Err(ModelError::LayerWidthMismatch {
                layer: 1,
                expected: 4,
                got: 5
            })
        ));

        let chained = LstmModel::new(vec![zero_cell(1, 4)?, zero_cell(4, 2)?], vec![0.0; 2], 0.0)?;
        assert_eq!(chained.num_layers(), 2);
        Ok(())
    }

    #[test]
    fn lstm_head_must_match_last_hidden_size() -> Result<(), ModelError> {
        let result = LstmModel::new(vec![zero_cell(1, 4)?], vec![0.0; 3], 0.0);
        assert!(matches!(
            result,
            Err(ModelError::WidthMismatch {
                expected: 4,
                got: 3,
                ..
            })
        ));
        Ok(())
    }

    /// A gated layer needs a conv producing twice the residual channels.
    #[test]
    fn wavenet_layer_conv_width_follows_gating() -> Result<(), ModelError> {
        let identity = || Dense::new(vec![0.0; 4], vec![0.0; 2], 2, 2);
        let ungated_with_wide_conv = WaveNetLayer::new(
            uniform_conv(2, 4, 0.0, 0.0)?,
            vec![0.0; 4],
            identity()?,
            Activation::Tanh,
            false,
        );
        assert!(matches!(
            ungated_with_wide_conv,
            Err(ModelError::WidthMismatch {
                what: "WaveNet layer conv output channels",
                expected: 2,
                got: 4
            })
        ));
        let gated = WaveNetLayer::new(
            uniform_conv(2, 4, 0.0, 0.0)?,
            vec![0.0; 4],
            identity()?,
            Activation::Tanh,
            true,
        )?;
        assert_eq!(gated.channels(), 2);
        Ok(())
    }

    /// A short mix-in or a non-square 1×1 would be sliced out of bounds.
    #[test]
    fn wavenet_layer_mixin_and_projection_are_checked() -> Result<(), ModelError> {
        let short_mixin = WaveNetLayer::new(
            uniform_conv(3, 3, 0.0, 0.0)?,
            vec![0.0; 2],
            Dense::new(vec![0.0; 9], vec![0.0; 3], 3, 3)?,
            Activation::Tanh,
            false,
        );
        assert!(matches!(
            short_mixin,
            Err(ModelError::WidthMismatch {
                what: "WaveNet layer input mixin",
                ..
            })
        ));
        let wide_projection = WaveNetLayer::new(
            uniform_conv(3, 3, 0.0, 0.0)?,
            vec![0.0; 3],
            Dense::new(vec![0.0; 12], vec![0.0; 4], 3, 4)?,
            Activation::Tanh,
            false,
        );
        assert!(matches!(
            wide_projection,
            Err(ModelError::WeightShapeMismatch {
                expected_rows: 3,
                got_rows: 4,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn wavenet_array_needs_layers_of_one_width() -> Result<(), ModelError> {
        let empty = WaveNetLayerArray::new(1, vec![0.0; 2], Vec::new(), 1, vec![0.0; 2], None);
        assert!(matches!(
            empty,
            Err(ModelError::NoLayers {
                architecture: "WaveNet"
            })
        ));
        let mixed = WaveNetLayerArray::new(
            1,
            vec![0.0; 2],
            vec![zero_layer(2)?, zero_layer(3)?],
            1,
            vec![0.0; 2],
            None,
        );
        assert!(matches!(
            mixed,
            Err(ModelError::LayerWidthMismatch {
                layer: 1,
                expected: 2,
                got: 3
            })
        ));
        let short_head_bias = WaveNetLayerArray::new(
            1,
            vec![0.0; 2],
            vec![zero_layer(2)?],
            2,
            vec![0.0; 4],
            Some(vec![0.0; 1]),
        );
        assert!(matches!(
            short_head_bias,
            Err(ModelError::BiasLengthMismatch {
                expected: 2,
                got: 1
            })
        ));
        Ok(())
    }

    #[test]
    fn wavenet_without_arrays_is_rejected() {
        assert!(matches!(
            WaveNetModel::new(Vec::new(), 1.0),
            Err(ModelError::NoLayers {
                architecture: "WaveNet"
            })
        ));
    }

    /// Arrays must chain on both the residual and the head path, and the
    /// last head must emit a single sample.
    #[test]
    fn wavenet_arrays_must_chain() -> Result<(), ModelError> {
        let wide_first_input = WaveNetModel::new(vec![zero_array(2, 3, 1)?], 1.0);
        assert!(matches!(
            wide_first_input,
            Err(ModelError::LayerWidthMismatch {
                layer: 0,
                expected: 1,
                got: 2
            })
        ));
        let broken_residual =
            WaveNetModel::new(vec![zero_array(1, 4, 2)?, zero_array(3, 2, 1)?], 1.0);
        assert!(matches!(
            broken_residual,
            Err(ModelError::LayerWidthMismatch {
                layer: 1,
                expected: 4,
                got: 3
            })
        ));
        let broken_head = WaveNetModel::new(vec![zero_array(1, 4, 3)?, zero_array(4, 2, 1)?], 1.0);
        assert!(matches!(
            broken_head,
            Err(ModelError::WidthMismatch {
                expected: 3,
                got: 2,
                ..
            })
        ));
        let wide_output = WaveNetModel::new(vec![zero_array(1, 4, 2)?], 1.0);
        assert!(matches!(
            wide_output,
            Err(ModelError::WidthMismatch {
                what: "WaveNet final head size",
                ..
            })
        ));
        let chained = WaveNetModel::new(vec![zero_array(1, 4, 2)?, zero_array(4, 2, 1)?], 1.0)?;
        assert_eq!(chained.num_layer_arrays(), 2);
        assert_eq!(chained.num_layers(), 2);
        Ok(())
    }

    /// Error messages name the problem (they reach the plugin's load log).
    #[test]
    fn validation_errors_are_descriptive() {
        let message = ModelError::LayerWidthMismatch {
            layer: 1,
            expected: 4,
            got: 5,
        }
        .to_string();
        assert_eq!(message, "layer 1: expected input width 4, got 5");
        let message = ModelError::NoLayers {
            architecture: "WaveNet",
        }
        .to_string();
        assert_eq!(message, "WaveNet model needs at least one layer");
    }

    // ── LSTM model wrapper ───────────────────────────────────────────────────

    /// An all-zero LSTM stack plus zero head should emit exactly 0.
    #[test]
    fn zero_lstm_stack_emits_zero() -> Result<(), ModelError> {
        let hidden_size = 4;
        let mut prepared = PreparedModel::Lstm(LstmModel::new(
            vec![zero_cell(1, hidden_size)?],
            vec![0.0f32; hidden_size],
            0.0,
        )?);
        for step in 0..8 {
            let output = prepared.process_sample(step as f32);
            assert_eq!(output, 0.0);
        }
        Ok(())
    }

    /// LSTM head bias flows through when the recurrent path is silent.
    #[test]
    fn lstm_head_bias_flows_through_when_state_zero() -> Result<(), ModelError> {
        // Freshly constructed cell has h = 0, so head output = head_bias.
        let mut model = LstmModel::new(vec![zero_cell(1, 2)?], vec![1.0f32, 1.0], 0.42)?;
        let output = model.process_sample(0.0);
        assert!((output - 0.42).abs() < 1e-6);
        Ok(())
    }

    /// With the input skip, a silent recurrent path passes the input
    /// through (plus the head bias).
    #[test]
    fn lstm_input_skip_adds_the_dry_sample() -> Result<(), ModelError> {
        let model = LstmModel::new(vec![zero_cell(1, 2)?], vec![1.0f32, 1.0], 0.1)?;
        assert!(!model.has_input_skip());
        let mut model = model.with_input_skip(true);
        assert!(model.has_input_skip());
        for sample in [0.5f32, -0.25, 1.0] {
            assert!((model.process_sample(sample) - (sample + 0.1)).abs() < 1e-6);
        }
        Ok(())
    }

    // ── WaveNet model wrapper ────────────────────────────────────────────────

    /// A silent WaveNet emits `head_scale · head_bias`.
    #[test]
    fn silent_wavenet_emits_scaled_head_bias() -> Result<(), ModelError> {
        let array = WaveNetLayerArray::new(
            1,
            vec![0.0; 4],
            vec![zero_layer(4)?],
            1,
            vec![0.0; 4],
            Some(vec![0.5]),
        )?;
        let mut prepared = PreparedModel::WaveNet(WaveNetModel::new(vec![array], 0.5)?);
        for step in 0..8 {
            let output = prepared.process_sample(step as f32);
            assert!((output - 0.25).abs() < 1e-6);
        }
        Ok(())
    }

    /// One single-channel layer, computed by hand.
    ///
    /// ```text
    /// frame = r·x;  z = w_c·frame + b_c + m·x;  a = tanh(z)
    /// y     = s · (w_h·a + b_h)
    /// ```
    #[test]
    fn single_layer_wavenet_matches_hand_computation() -> Result<(), ModelError> {
        let (rechannel, conv_weight, conv_bias, mixin) = (0.5f32, 0.8f32, 0.1f32, 0.3f32);
        let (head_weight, head_bias, head_scale) = (2.0f32, -0.05f32, 0.7f32);
        let layer = WaveNetLayer::new(
            uniform_conv(1, 1, conv_weight, conv_bias)?,
            vec![mixin],
            Dense::new(vec![1.0], vec![0.0], 1, 1)?,
            Activation::Tanh,
            false,
        )?;
        let array = WaveNetLayerArray::new(
            1,
            vec![rechannel],
            vec![layer],
            1,
            vec![head_weight],
            Some(vec![head_bias]),
        )?;
        let mut model = WaveNetModel::new(vec![array], head_scale)?;
        for input in [0.4f32, -0.9, 0.0, 1.5] {
            let activation = (conv_weight * rechannel * input + conv_bias + mixin * input).tanh();
            let expected = head_scale * (head_weight * activation + head_bias);
            let output = model.process_sample(input);
            assert!(
                (output - expected).abs() < 1e-3,
                "x={input}: got {output}, expected {expected}"
            );
        }
        Ok(())
    }

    /// Gated layer: `a = tanh(z_top) · σ(z_bottom)`.
    #[test]
    fn gated_layer_multiplies_by_sigmoid_gate() -> Result<(), ModelError> {
        // Conv rows: signal = 1.0·frame, gate = 0 · frame + 2.0 (bias).
        let conv = Conv1d::new(vec![1.0, 0.0], vec![0.0, 2.0], 1, 2, 1, 1)?;
        let layer = WaveNetLayer::new(
            conv,
            vec![0.0, 0.0],
            Dense::new(vec![0.0], vec![0.0], 1, 1)?,
            Activation::Tanh,
            true,
        )?;
        let array = WaveNetLayerArray::new(1, vec![1.0], vec![layer], 1, vec![1.0], None)?;
        let mut model = WaveNetModel::new(vec![array], 1.0)?;
        let input = 0.6f32;
        let gate = 1.0 / (1.0 + (-2.0f32).exp());
        let expected = input.tanh() * gate;
        assert!((model.process_sample(input) - expected).abs() < 1e-3);
        Ok(())
    }

    /// Two arrays: array 1 reads array 0's residual output *and* its head
    /// output.  ReLU on positive values is the identity, so the chain is
    /// linear and can be checked by hand.
    ///
    /// ```text
    /// array 0: f = x;  a₀ = 1·f + 0 + 1·x = 2x;  head₀ = 2x
    ///          residual f' = f + 0.5·a₀ = 2x;    head_out₀ = 3·head₀ = 6x
    /// array 1: f = 1·(2x);  a₁ = f + 0 + 1·x = 3x
    ///          head₁ = head_out₀ + a₁ = 9x;      y = 0.1 · (1·9x) = 0.9x
    /// ```
    #[test]
    fn layer_arrays_chain_residual_and_head() -> Result<(), ModelError> {
        let layer = |projection: f32| -> Result<WaveNetLayer, ModelError> {
            WaveNetLayer::new(
                uniform_conv(1, 1, 1.0, 0.0)?,
                vec![1.0],
                Dense::new(vec![projection], vec![0.0], 1, 1)?,
                Activation::Relu,
                false,
            )
        };
        let first = WaveNetLayerArray::new(1, vec![1.0], vec![layer(0.5)?], 1, vec![3.0], None)?;
        let second = WaveNetLayerArray::new(1, vec![1.0], vec![layer(0.0)?], 1, vec![1.0], None)?;
        let mut model = WaveNetModel::new(vec![first, second], 0.1)?;
        for input in [0.2f32, 0.5, 1.0] {
            let output = model.process_sample(input);
            assert!(
                (output - 0.9 * input).abs() < 1e-5,
                "x={input}: got {output}, expected {}",
                0.9 * input
            );
        }
        Ok(())
    }

    /// Parameter counts sum weights + biases across every stored layer.
    #[test]
    fn parameter_count_matches_manual_sum() -> Result<(), ModelError> {
        // LSTM: 1 layer, hidden=4, input=1.
        // W_ih  = 4·4·1 = 16 weights, fused bias = 4·4 = 16.
        // W_hh  = 4·4·4 = 64 weights (its zero bias is not a parameter).
        // Head weights = 4, head bias = 1.
        // Total = 16 + 16 + 64 + 4 + 1 = 101.
        let hidden_size = 4;
        let lstm = PreparedModel::Lstm(LstmModel::new(
            vec![zero_cell(1, hidden_size)?],
            vec![0.0f32; hidden_size],
            0.0,
        )?);
        assert_eq!(lstm.parameter_count(), 101);
        assert_eq!(lstm.architecture_name(), "LSTM");

        // WaveNet: one array, input 1 → channels 3, one layer, head 3 → 1
        // without bias.
        // Rechannel = 3 (no bias).
        // Layer: conv 3·1·3 + 3 = 12, mixin 3, 1×1 9 + 3 = 12 → 27.
        // Head = 3 (no bias).  head_scale = 1.
        // Total = 3 + 27 + 3 + 1 = 34.
        let wavenet = PreparedModel::WaveNet(WaveNetModel::new(vec![zero_array(1, 3, 1)?], 1.0)?);
        assert_eq!(wavenet.parameter_count(), 34);
        assert_eq!(wavenet.architecture_name(), "WaveNet");

        // A head bias adds its length.
        let with_bias = WaveNetLayerArray::new(
            1,
            vec![0.0; 3],
            vec![zero_layer(3)?],
            1,
            vec![0.0; 3],
            Some(vec![0.0]),
        )?;
        assert_eq!(with_bias.parameter_count(), 34);
        Ok(())
    }

    /// Attaching metadata via `with_metadata` and reading it back through
    /// the enum accessor round-trips cleanly.
    #[test]
    fn metadata_round_trips_through_prepared_model() -> Result<(), ModelError> {
        let meta = ModelMetadata {
            source_gear_name: Some("Fender Twin".into()),
            training_sample_rate: Some(48_000),
            training_input_level_dbfs: Some(-20.0),
            format_name: Some("NAM".into()),
        };
        let lstm = LstmModel::new(vec![zero_cell(1, 2)?], vec![0.0f32; 2], 0.0)?
            .with_metadata(meta.clone());
        let prepared = PreparedModel::Lstm(lstm);

        let read = prepared.metadata();
        assert_eq!(read.source_gear_name.as_deref(), Some("Fender Twin"));
        assert_eq!(read.training_sample_rate, Some(48_000));
        assert!((read.sweet_spot_dbfs() - (-20.0)).abs() < f32::EPSILON);
        assert_eq!(read.format_name.as_deref(), Some("NAM"));

        let wavenet = PreparedModel::WaveNet(
            WaveNetModel::new(vec![zero_array(1, 2, 1)?], 1.0)?.with_metadata(meta.clone()),
        );
        assert_eq!(wavenet.metadata(), &meta);
        Ok(())
    }

    /// `reset` on the enum dispatches correctly to each variant.
    #[test]
    fn reset_dispatches_to_variant() -> Result<(), ModelError> {
        // LSTM: warm up, reset, verify state cleared.
        let hidden_size = 2;
        let cell = LstmCell::new(
            vec![0.5f32; 4 * hidden_size],
            vec![0.5f32; 4 * hidden_size * hidden_size],
            vec![0.0f32; 4 * hidden_size],
            1,
            hidden_size,
        )?;
        let mut prepared = PreparedModel::Lstm(LstmModel::new(vec![cell], vec![1.0f32, 1.0], 0.0)?);
        for step in 0..8 {
            let _ = prepared.process_sample(step as f32);
        }
        prepared.reset();
        // After reset, output for input=0 must equal head_bias (0 here).
        assert!(prepared.process_sample(0.0).abs() < 1e-6);

        // WaveNet: a kernel-2 conv remembers the previous frame; after a
        // reset the history is zero again.
        let conv = Conv1d::new(vec![1.0, 0.0], vec![0.0], 1, 1, 2, 1)?;
        let layer = WaveNetLayer::new(
            conv,
            vec![0.0],
            Dense::new(vec![0.0], vec![0.0], 1, 1)?,
            Activation::Relu,
            false,
        )?;
        let array = WaveNetLayerArray::new(1, vec![1.0], vec![layer], 1, vec![1.0], None)?;
        let mut prepared = PreparedModel::WaveNet(WaveNetModel::new(vec![array], 1.0)?);
        // Output is the *previous* sample (oldest tap weight 1).
        assert_eq!(prepared.process_sample(0.75), 0.0);
        assert_eq!(prepared.process_sample(0.0), 0.75);
        let _ = prepared.process_sample(0.5);
        prepared.reset();
        assert_eq!(prepared.process_sample(0.0), 0.0);
        Ok(())
    }

    /// A clone is a fully independent model: running one leaves the other
    /// in its initial state.
    #[test]
    fn clone_has_independent_state() -> Result<(), ModelError> {
        let conv = Conv1d::new(vec![1.0, 0.0], vec![0.0], 1, 1, 2, 1)?;
        let layer = WaveNetLayer::new(
            conv,
            vec![0.0],
            Dense::new(vec![0.0], vec![0.0], 1, 1)?,
            Activation::Relu,
            false,
        )?;
        let array = WaveNetLayerArray::new(1, vec![1.0], vec![layer], 1, vec![1.0], None)?;
        let mut original = PreparedModel::WaveNet(WaveNetModel::new(vec![array], 1.0)?);
        let mut copy = original.clone();
        let _ = original.process_sample(0.9);
        // The copy never saw 0.9.
        assert_eq!(copy.process_sample(0.0), 0.0);
        assert_eq!(original.process_sample(0.0), 0.9);
        Ok(())
    }
}
