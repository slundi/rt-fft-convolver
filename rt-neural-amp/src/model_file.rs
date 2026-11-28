//! Opening model files — the plugin-side half of model loading.
//!
//! `rt-neural-core` parses bytes and never touches the filesystem; this
//! module reads the file a user dropped on a slot (or a path restored from
//! the plugin state) and hands the bytes to
//! [`rt_neural_core::load_model`], which recognises NAM `.nam` and
//! Proteus / GuitarML `.json` by content, not by extension.
//!
//! **Not** real-time safe — reads a file and allocates.  Call it from the
//! background task executor or plugin initialisation, never `process()`.

use std::path::{Path, PathBuf};

use rt_neural_core::{LoaderError, PreparedModel, load_model};

/// Why a model file could not be loaded.
#[derive(Debug, thiserror::Error)]
pub enum ModelFileError {
    /// The file could not be read.
    #[error("cannot read {}: {source}", path.display())]
    Io {
        /// The file that failed.
        path: PathBuf,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// The file was read but is not a runnable model.
    #[error("cannot load {}: {source}", path.display())]
    Loader {
        /// The file that failed.
        path: PathBuf,
        /// Why the loader rejected it.
        source: LoaderError,
    },
}

/// Read and parse the model file at `path`.
///
/// Formats without provenance (Proteus files carry none) get the file
/// stem as their source name, so the editor shows something meaningful
/// instead of "unknown".
///
/// # Errors
///
/// [`ModelFileError::Io`] if the file cannot be read,
/// [`ModelFileError::Loader`] if its content is not a supported model.
pub fn load_model_file(path: &Path) -> Result<PreparedModel, ModelFileError> {
    let bytes = std::fs::read(path).map_err(|source| ModelFileError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let model = load_model(&bytes).map_err(|source| ModelFileError::Loader {
        path: path.to_path_buf(),
        source,
    })?;
    if model.metadata().source_gear_name.is_some() {
        return Ok(model);
    }
    let Some(stem) = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
    else {
        return Ok(model);
    };
    let mut metadata = model.metadata().clone();
    metadata.source_gear_name = Some(stem);
    Ok(match model {
        PreparedModel::Lstm(lstm) => PreparedModel::Lstm(lstm.with_metadata(metadata)),
        PreparedModel::WaveNet(wavenet) => PreparedModel::WaveNet(wavenet.with_metadata(metadata)),
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The core crate's reference fixtures.
    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../rt-neural-core/tests/fixtures")
            .join(name)
    }

    #[test]
    fn loads_nam_and_keeps_its_own_gear_name() -> Result<(), ModelFileError> {
        let model = load_model_file(&fixture("tiny_lstm.nam"))?;
        assert_eq!(model.architecture_name(), "LSTM");
        assert_eq!(
            model.metadata().source_gear_name.as_deref(),
            Some("Fixture LSTM-3")
        );
        Ok(())
    }

    /// Proteus files have no provenance: the file stem fills in.
    #[test]
    fn proteus_falls_back_to_the_file_stem() -> Result<(), ModelFileError> {
        let model = load_model_file(&fixture("tiny_proteus.json"))?;
        assert_eq!(
            model.metadata().source_gear_name.as_deref(),
            Some("tiny_proteus")
        );
        assert_eq!(model.metadata().format_name.as_deref(), Some("Proteus"));
        Ok(())
    }

    #[test]
    fn missing_file_is_an_io_error() {
        let path = fixture("does-not-exist.nam");
        let error = load_model_file(&path).err();
        assert!(matches!(error, Some(ModelFileError::Io { .. })));
        let message = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(message.contains("does-not-exist.nam"), "{message}");
    }

    /// A readable file that is not a model reports the loader's reason.
    #[test]
    fn non_model_file_is_a_loader_error() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(matches!(
            load_model_file(&path),
            Err(ModelFileError::Loader {
                source: LoaderError::ParseError { .. },
                ..
            })
        ));
    }
}
