//! Loader / validation errors for `rt-neural-core`.
//!
//! Every failure that can occur off the real-time thread returns a
//! [`ModelError`].  Nothing on the render path (`process_sample`, `reset`)
//! can produce these — they are surfaced strictly at load time.

use thiserror::Error;

/// Failures that can occur while constructing or validating a model.
#[derive(Debug, Error)]
pub enum ModelError {
    /// The chosen architecture requires a hidden size ≥ 1.
    #[error("hidden size must be ≥ 1 (got {size})")]
    ZeroHiddenSize {
        /// The invalid hidden size that was requested.
        size: usize,
    },

    /// The layer received a weight matrix whose shape does not match the
    /// declared layer dimensions.
    #[error(
        "weight-shape mismatch: expected [{expected_rows}, {expected_cols}], got [{got_rows}, {got_cols}]"
    )]
    WeightShapeMismatch {
        /// Rows the layer expected.
        expected_rows: usize,
        /// Columns the layer expected.
        expected_cols: usize,
        /// Rows in the tensor supplied by the caller.
        got_rows: usize,
        /// Columns in the tensor supplied by the caller.
        got_cols: usize,
    },

    /// A bias vector length disagreed with the layer's output size.
    #[error("bias length mismatch: expected {expected}, got {got}")]
    BiasLengthMismatch {
        /// Output size the layer expected.
        expected: usize,
        /// Length of the bias vector supplied by the caller.
        got: usize,
    },

    /// A model was assembled without any layers / blocks.
    #[error("{architecture} model needs at least one layer")]
    NoLayers {
        /// The architecture being assembled (`"LSTM"`, `"WaveNet"`).
        architecture: &'static str,
    },

    /// A layer in a stack does not accept the width the previous stage
    /// produces (the raw sample for the first LSTM layer, the previous
    /// layer's hidden size, or the shared WaveNet channel count).
    #[error("layer {layer}: expected input width {expected}, got {got}")]
    LayerWidthMismatch {
        /// Position of the offending layer / block in its stack.
        layer: usize,
        /// Width the previous stage produces.
        expected: usize,
        /// Width the layer was built for.
        got: usize,
    },

    /// A vector connecting two stages (head, lift-in, project-out, or a
    /// block's conv) has the wrong length.
    #[error("{what}: expected length {expected}, got {got}")]
    WidthMismatch {
        /// Which tensor is wrong.
        what: &'static str,
        /// Length the surrounding stages require.
        expected: usize,
        /// Length supplied.
        got: usize,
    },

    /// A conv1d layer was configured with a non-positive kernel size or
    /// dilation, or a receptive field above
    /// [`MAX_RECEPTIVE_FIELD`](crate::conv1d::MAX_RECEPTIVE_FIELD).
    #[error("conv1d configuration invalid: kernel_size={kernel_size}, dilation={dilation}")]
    InvalidConv1dConfig {
        /// The kernel size that was requested.
        kernel_size: usize,
        /// The dilation factor that was requested.
        dilation: usize,
    },

    /// A conv1d layer was configured with zero input or output channels.
    #[error("conv1d needs at least one channel: in={in_channels}, out={out_channels}")]
    ZeroChannels {
        /// Input channels requested.
        in_channels: usize,
        /// Output channels requested.
        out_channels: usize,
    },
}
