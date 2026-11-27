# Roadmap: `rt-neural-amp` (Neural Amp Modeling Plugin)

> **⚠️ Status: `rt-neural-amp` cannot load model files yet.**  The NAM /
> Proteus loader ([Phase 1.5](#phase-15-model-file-loader)) is a stub that
> returns `LoaderError::NotImplemented`.  The plugin builds, runs and passes
> audio through dry, but dropping a `.nam` / `.json` file on a slot does not
> load it.  Everything downstream of the loader (inference, slot bank,
> crossfade, MIDI, editor) is implemented and tested with programmatically
> built models.

Real-time neural amp / pedal modelling plugin.  Runs a pre-trained
inference graph over each audio sample to emulate a specific piece of
gear (amp head, preamp, distortion pedal).

**Target model formats to support** — [decision]:
- NAM (`.nam` JSON, Steven Atkinson).
- Proteus / GuitarML (`.json` from Aida/GuitarML training).
- ONNX subset (for internal / third-party models).

**Reference implementations**: NAM, Proteus (GuitarML), Neural DSP
Nano Cortex, Tonex, Line 6 Helix Native, Kemper Profiler.

Plugin format target: **LV2 + CLAP + VST3** via
[`nih-plug`](https://github.com/robbert-vdh/nih-plug).

## Design principles

- **RT-safe inference**: no allocations, no locks, no dynamic
  reshaping on the audio thread.  All buffers sized at model load.
- **Sample-by-sample latency = 0**: no lookahead, no framing.  Some
  architectures (WaveNet) buffer internally — this is state, not
  lookahead.
- **Model hot-swap** off the audio thread, with click-free crossfade
  (like `CrossfadingConvolver`).
- **8 model slots**, same UX as `rt-ir-cab` / `rt-ir-reverb`
  (see [Roadmap-lv2.md](Roadmap-lv2.md)).  MIDI PC + CC + parameter
  automation all switch slots.
- **SIMD kernels** for dense matmul, conv1d, and activation
  functions via [`pulp`](https://github.com/sarah-quinones/pulp) —
  automatic runtime dispatch across SSE/AVX2/AVX-512/NEON on stable
  Rust (see Phase 0).
- **This plugin does NOT include cab simulation** — it pairs
  naturally with `rt-ir-cab` in the user's signal chain.

## Prerequisites in `rt-fft-convolver` ✅

None strictly required.  Optional reuse:
- `DenormalGuard` from `utils/denormals.rs` — every inference tick
  must run with FTZ/DAZ set, since ReLU + saturation activations can
  produce denormals when the signal decays.
- `CrossfadingConvolver` design pattern — reuse for model swap
  (`from_model → to_model` linear crossfade over N samples).
- `rt_ir_plugin_core::BufferedBlockAdapter` — the plugin's `MonoBlockAdapter`
  is this shared host-buffer adapter (via a `BlockProcessor` impl on
  `NeuralAmpProcessor`), not a private copy.

## Phase 0: Algorithm & format decisions ✅

- **Decide primary model architecture(s)** — [decided]:
  - LSTM (small, ~1 % CPU, NAM/Proteus).
  - WaveNet-style dilated conv1d (larger, higher fidelity).
  - ~~Temporal Convolutional Network (TCN).~~
  - Multiple, with a runtime dispatcher.

  **→ Decision:** LSTM + WaveNet, with a runtime dispatcher.  LSTM
  covers the majority of community models (NAM, Proteus, GuitarML)
  at ~1 % CPU; WaveNet is added for higher-fidelity high-gain
  captures.  TCN is deferred — few pre-trained models exist in the
  wild today.
- **Decide inference backend** — [decided]:
  - ~~Hand-rolled Rust + `std::simd`~~ (nightly-only).
  - ~~[`candle`](https://github.com/huggingface/candle)~~ (batched
    tensor ops, allocates freely — wrong shape for streaming RT).
  - ~~[`tract`](https://github.com/sonos/tract)~~ (graph dispatch
    overhead dominates for tiny per-sample models).
  - ~~`ndarray` + `matrixmultiply`~~ (dispatch overhead at 16×16
    matmul; also no f16 story).

  **→ Decision:** [`pulp`](https://github.com/sarah-quinones/pulp)
  as the SIMD abstraction, with hand-written matmul, dilated
  conv1d, and activation kernels on top.  Stable Rust, automatic
  runtime dispatch across SSE/AVX2/AVX-512/NEON in a single binary,
  BLAS-competitive performance (used by `faer`).  All scratch
  buffers are pre-allocated at model load so the audio thread stays
  allocation-free.
- **Decide precision** — [decided]:
  - f32 only (safest).
  - ~~f16 / bf16 for smaller CPU footprint on ARM.~~

  **→ Decision:** f32 only.  Matches training precision, keeps
  bit-exact reference tests against Python feasible, and avoids the
  ARMv8.2+ / Sapphire-Rapids-only hardware split where f16 compute
  is actually faster than convert-through-f32.  Revisit fp16 if
  profiling on a specific ARM target proves memory-bound.
- **Model file loader** (off-RT):
  - Parse chosen format(s) to an internal `PreparedModel` struct
    with pre-transposed weight matrices and layer descriptors.

  **→ Decision:** Support NAM (`.nam` JSON) + Proteus / GuitarML
  (`.json`).  ONNX deferred.  Loader lives in `rt-neural-core` and
  produces a `PreparedModel` enum with two variants:
  - `PreparedModel::Lstm` — per-layer pre-transposed `w_ih`
    (shape `[4·H, I]`, gate-major) and `w_hh` (shape `[4·H, H]`),
    plus fused biases; ready for the `pulp` matmul kernel.
  - `PreparedModel::WaveNet` — per-block dilation, channel count,
    and packed dilated conv1d kernels in `[out, in, k]` layout
    ready for the SIMD kernel.

  Parsing, transposition, and packing all happen off the audio
  thread.

## Phase 1: `rt-neural-core` (engine crate) ✅

Internal crate, not published to crates.io initially.

- **Workspace layout**:
  - `rt-neural-core` — inference engine.
  - `rt-neural-amp` — plugin.
- **Layer primitives**, all `#[inline]` and allocation-free:
  - Dense (matmul + bias).
  - Conv1D (causal, dilated).
  - LSTM cell.
  - Activations: tanh, sigmoid, ReLU, GELU (LUT-based fast paths).
- **`PreparedModel`**:
  - Owns weight tensors in cache-friendly layout.
  - `process_sample(&mut self, x: f32) -> f32` — the RT entry point.
  - `reset()` — zeroes internal state (LSTM h/c, conv1d ring buffers).
- **SIMD kernels** (per Phase 0 decision):
  - `pulp`-based kernels with automatic runtime dispatch
    (SSE/AVX2/AVX-512/NEON) — stable Rust, one binary.
  - Scalar baseline kept as reference implementation for tests.
  - Benchmarked against the scalar baseline via `criterion`.
- **Slot bank** analogous to `IrSlotBank`:
  - 8 `Option<PreparedModel>` slots.
  - Off-RT load via `nih-plug` background task.
  - Lock-free swap via `arc-swap` or `triple_buffer`.

## Phase 1.5: Model file loader

**Not started — blocks real-world use.**  `rt_neural_core::loader::load_nam`
and `load_proteus` are stubs returning `LoaderError::NotImplemented`, so no
model file can be loaded and the plugin only passes audio through dry.

- [ ] **NAM** (`.nam` JSON) parser → `PreparedModel` (LSTM + WaveNet).
- [ ] **Proteus / GuitarML** (`.json`) parser → `PreparedModel::Lstm`.
- [ ] Weight transposition into the gate-major / channel-major layouts
  (see the Phase 0 loader decision); shapes validated by the
  `Result`-returning model constructors.
- [ ] Wire the plugin's `NeuralAmpTask::Load` (drag-and-drop, restored
  `Model File N` paths) to the parsers, and populate `ModelMetadata`.
- [ ] Integration tests against reference model files.
- [ ] Remove the "cannot load model files yet" notices: this roadmap's
  status banner, the README, the editor notice, and the crate docs.
  (`rt-neural-core`'s loader tests fail until the docs match the loader.)

## Phase 2: `rt-neural-amp` plugin ✅ (except model loading — Phase 1.5)

- **I/O**:
  - Mono in → mono out (models are inherently mono).
  - Second instance for stereo (host places two on L/R).
- **Slot controls** (× 8):
  - `Model File N` (persisted state) — file loader itself is stubbed
    with `LoaderError::NotImplemented` (Phase 1.5 follow-up).
  - `Slot Enabled N` (bool).
- **Global controls**:
  - `Current Slot` (int 0–7, automatable).
  - `Crossfade Time` (5–200 ms).
  - `Input Gain` (−24 … +24 dB) — critical: neural models are
    trained at a specific input level.
  - `Output Gain` (−24 … +24 dB).
  - `Mix` (0–100 %).
  - `Model Level Trim` (−12 … +12 dB, per-slot, non-automatable).
  - `Bypass`.
- **MIDI learn**: PC / CC routing via `MidiRouter` from
  `rt-ir-plugin-core`; right-click UI is Phase 3.
- **CPU meter**: read-only property reporting inference time as
  a % of the audio block deadline (last-block sample count exposed
  via `AtomicU32`; final display widget is Phase 3).

Notes:
- The **NAM / Proteus JSON loader** is a stub in
  `rt_neural_core::loader` and returns `LoaderError::NotImplemented`.
  Wiring the parsers is the next focused chunk (Phase 1.5) before
  Phase 3.  Everything downstream of the loader — slot bank, hand-off,
  crossfade, MIDI, CPU meter — is fully functional and exercised by
  unit tests using programmatically-built models.

## Phase 3: UI ✅ (drag-and-drop waits on the Phase 1.5 loader)

- **`nih-plug-egui`** — [decided]: matches the `rt-ir-cab` choice.
  Editor is feature-gated behind `--features gui` so the default
  build stays offline.  Violet accent (`accent.neural = #7c5cff`,
  added to `docs/UI-lv2.md`).
- **Slot rack**: 8 pads with `Empty` / `Filled` / `Active` /
  `Disabled` visual states (reuses `pad_state` from
  `rt-ir-plugin-core`).  Drag-and-drop dispatches
  `NeuralAmpTask::Load` (the loader is still stubbed under Phase 1.5,
  but the drag-drop plumbing is fully wired end-to-end so it starts
  working the moment the loader lands).  Until then the editor shows a
  notice that model files cannot be loaded, and the task logs an error.
- **Input meter** with a "sweet spot" indicator.  The band
  defaults to −18 dBFS ±3 dB (community-standard NAM training level)
  and is overridden per-slot by
  `ModelMetadata::training_input_level_dbfs` when present.  Peak
  level is written to an `AtomicU32<f32-bits>` by the audio thread
  and polled by the editor at frame rate.
- **Model metadata display**: architecture, parameter count,
  training sample rate, source gear name, format.  Backed by a new
  `ModelMetadata` struct in `rt-neural-core` and populated by
  programmatic constructors today (loader will fill in Phase 1.5).
- **MIDI activity indicator**: LED in the header, green on
  recognised events, red on unrecognised, gray idle.  Reuses
  `MidiActivity` from `rt-ir-plugin-core`.  Right-click on any slot
  pad arms MIDI-learn on `Current Slot`; the next incoming CC binds,
  or `Esc` cancels.

Notes:
- The `--features gui` build requires system X11 + OpenGL headers
  (via `flake.nix` on nixOS or `libx11-dev` / `libgl-dev` on
  Debian-family).  The default and `--features nih` builds stay
  offline / library-only and are exercised by CI + `cargo test`.

## Phase 4: Testing

- [ ] **Unit tests** (`rt-neural-core`):
  - Layer primitives match a reference NumPy / PyTorch computation
    to within 1e-6.
  - Slot bank loads, swaps, releases without leaks.
  - Model hot-swap is bit-identical to a static load when
    `crossfade_ms == 0` and slots hold the same model.
- [ ] **Integration tests**:
  - Load a known NAM model, run a unit impulse, compare against a
    Python reference output (bit or near-bit exact per the
    reference implementation's tolerance).
- [ ] **RT-safety audit**:
  - Allocator hook in tests to assert zero allocations in
    `process()`.
  - Denormal guard active in every callback.
- [ ] **Host validation**:
  - `lv2lint`, `clap-validator`, `pluginval`.

## Phase 5: Packaging & release

- [ ] **CI**: Linux (x86_64 + aarch64), macOS universal, Windows
  x86_64.  Same matrix as `rt-ir-cab`.
- [ ] **Bundling**: `.lv2`, `.clap`, `.vst3`.
- [ ] **Installers**: Debian `.deb`, macOS signed `.pkg`, Windows
  `.exe`.
- [ ] **Sample models** — [decision]:
  - Ship a small pack of CC-licensed community models (ToneHunt has
    a permissive subset), or ship none and link to sources.
- [ ] **Documentation**: manual under `docs/`, input-level guide,
  known-good model index.

## Out of scope (future work)

- Cab simulation — use `rt-ir-cab` after this plugin.
- Training / capture workflow — out of scope for the plugin;
  reference NAM Trainer or Proteus Trainer.
- Non-guitar sources (bass has different training data; may work
  by chance but not a supported use case).
- GPU inference — audio latency requirements make CPU the right
  choice for real-time.
