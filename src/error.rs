/// Errors that can occur while loading or resampling an impulse response.
#[derive(Debug)]
pub enum LoadError {
    /// Underlying I/O error (file not found, permissions, …).
    Io(std::io::Error),
    /// WAV parsing or encoding error from the `hound` crate.
    Hound(hound::Error),
    /// Failed to construct the resampler (bad rate pair, zero channels, …).
    Resample(rubato::ResamplerConstructionError),
    /// Runtime resampling error (buffer-size mismatch, …).
    ResampleProcess(rubato::ResampleError),
    /// The WAV file uses a bit depth or encoding that this loader does not
    /// support (e.g., 64-bit float PCM).
    UnsupportedFormat(String),
    /// A float sample is `NaN` or infinite.  One such value would poison every
    /// FFT frame it enters, so the whole IR is rejected.
    NonFiniteSample {
        /// Frame (sample index per channel) of the first offending value.
        frame: usize,
        /// Channel of the first offending value.
        channel: usize,
    },
    /// The IR is longer than the caller's limit (e.g. a song dropped in as an
    /// IR), which would take ages to partition and overload the audio thread.
    TooLong {
        /// Length declared by the file, in frames at `sample_rate`.
        frames: u64,
        /// The file's own sample rate.
        sample_rate: u32,
        /// The limit that was exceeded.
        max_duration: std::time::Duration,
    },
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "I/O error: {e}"),
            LoadError::Hound(e) => write!(f, "WAV error: {e}"),
            LoadError::Resample(e) => write!(f, "resampler construction error: {e}"),
            LoadError::ResampleProcess(e) => write!(f, "resampling error: {e}"),
            LoadError::UnsupportedFormat(s) => write!(f, "unsupported WAV format: {s}"),
            LoadError::NonFiniteSample { frame, channel } => {
                write!(f, "non-finite sample at frame {frame}, channel {channel}")
            }
            LoadError::TooLong {
                frames,
                sample_rate,
                max_duration,
            } => write!(
                f,
                "IR too long: {:.1} s (limit {:.1} s)",
                *frames as f64 / f64::from((*sample_rate).max(1)),
                max_duration.as_secs_f64()
            ),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(e) => Some(e),
            LoadError::Hound(e) => Some(e),
            // rubato's error types do not expose a cause chain we can forward
            LoadError::Resample(_) | LoadError::ResampleProcess(_) => None,
            LoadError::UnsupportedFormat(_)
            | LoadError::NonFiniteSample { .. }
            | LoadError::TooLong { .. } => None,
        }
    }
}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}

impl From<hound::Error> for LoadError {
    fn from(e: hound::Error) -> Self {
        LoadError::Hound(e)
    }
}
