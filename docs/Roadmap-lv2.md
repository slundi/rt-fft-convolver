# Roadmap: LV2 Plugins (`rt-ir-cab` & `rt-ir-reverb`)

This roadmap describes two audio plugins built on top of the
`rt-fft-convolver` crate.  Both plugins live in a separate workspace
and depend on this crate as a library.

- **`rt-ir-cab`** — Guitar / bass cabinet simulator using zero-latency
  hybrid convolution.  Optimised for short IRs (< 500 ms).
- **`rt-ir-reverb`** — Convolution reverb using partitioned FFT
  convolution.  Optimised for long true-stereo IRs (0.5 – 10 s).

Both plugins target **LV2 + CLAP + VST3** via
[`nih-plug`](https://github.com/robbert-vdh/nih-plug), so a single
Rust codebase produces every format.

## Design principles

- **8 IR slots per plugin**, all pre-loaded at startup or when the
  user assigns / changes a file.  No lazy-load-on-CC: the first
  press must never dropout on stage.
- **Slot selection sources**: automation parameter, MIDI Program
  Change, MIDI CC (all live simultaneously).
- **RT-safe swap**: file I/O + resample + partitioning happen on an
  LV2 worker (or `nih-plug` background task).  The audio thread only
  ever swaps a prepared IR pointer under a lock-free handoff.
- **Crossfade between any two slots** (not just A→B).  Duration is a
  user-controllable parameter.
- **Empty slots pass audio through dry** — never panic, never
  silence when the guitarist hits an unassigned patch button.

## Prerequisites in `rt-fft-convolver`

These roadmap items must land in the core library before the plugins
can ship a stable release:

- [x] **HybridConvolver** (Phase 5 of the core roadmap):
  - Needed by `rt-ir-cab` for true 0-sample latency.
  - Wraps `DirectConvolver` + delayed `UniformPartitionEngine` so
    head + tail don't double-count taps.
- [x] **Cross-fading IR switch** (Phase 4 of the core roadmap):
  - Both plugins depend on it.  Design the API as
    `(from_slot, to_slot, duration_samples)` from day one — not a
    fixed A↔B toggle — so N-slot switching works with the same
    primitive.

## Phase 0: Shared foundation (`rt-ir-plugin-core`)

Internal crate reused by both plugins.  Not published to crates.io.

> **Status (done):** the crate is deliberately **framework-agnostic** — it has
> no `nih-plug` dependency.  It provides the reusable, RT-safe primitives and
> unit-tests them in isolation; the `nih-plug` wiring (background-task loading,
> `Plugin` impls) is a thin layer added in the plugin crates (Phase 1/2).

- [x] **Workspace layout**:
  - `rt-ir-plugin-core` — shared logic.
  - `rt-ir-cab` — cab plugin (placeholder until Phase 1).
  - `rt-ir-reverb` — reverb plugin (placeholder until Phase 2).
- [x] **`IrSlotBank<T, const N: usize = 8>`**:
  - Owns `N` `Option<T>` slots (`T` = a built convolver or `PreparedIr`).
  - `PreparedIr::load(reader, rate)` decodes any `Read` and resamples off-RT;
    the plugin's `nih-plug` background task opens the file, calls it, and
    `IrSlotBank::load(index, …)`.
  - `request_activation(index)` records intent; `take_pending()` performs the
    RT-safe swap on the next block.  Empty slots stay activatable (dry).
- [x] **Lock-free RT handoff**:
  - `triple_buffer`-backed `IrPublisher` / `IrConsumer` between worker and
    audio thread.  Wait-free, allocation-free read; the retired convolver is
    dropped on the producer, never on the audio thread.
- [x] **MIDI routing**:
  - `program_to_slot` (Program Change → slot index, out-of-range ignored).
  - `cc_to_slot` (assignable CC → slot index, `value / 16`, clamped).
  - `MidiRouter` unifies both; host-UI parameter changes route through the
    same `IrSlotBank::request_activation()` path.
- [x] **Parametric slot crossfader**:
  - `SlotCrossfader<T: MonoConvolver>` with a **per-fade** duration
    (`ms_to_samples` maps the `crossfade_ms` param, 5 – 200 ms).
  - Equal-power blend via a rotation recurrence (no per-sample `sin`/`cos`,
    no table).  Runs two convolvers in parallel during the transition and
    hands the retired one back for off-RT disposal.
- [x] **Host-buffer adapters** (`block` module, shared by cab, reverb and
  `rt-neural-amp` instead of three per-plugin copies):
  - `BlockProcessor` trait (`block_size`, `num_outputs`, `process_block`, with
    an associated `Params` type for processors that take per-call params).
  - `DirectBlockAdapter<P>` — chunks host buffers to `≤ block_size`, **zero
    latency** (cab).  `BufferedBlockAdapter<P>` — whole `block_size` blocks,
    `block_size` latency (reverb, neural amp).  Both in place,
    allocation-free, mono fan-out for missing host inputs.

## Phase 1: `rt-ir-cab` plugin

Guitar / bass cabinet simulator.

> **Status:** DSP + parameter model + `nih-plug` wrapper are done and tested.
> The wrapper is behind the crate's `nih` feature
> (`cargo build -p rt-ir-cab --features nih` → CLAP + VST3); `cargo test` runs
> the framework-agnostic core.  Items needing a GUI (file drag-and-drop, the
> MIDI-learn gesture, the CPU-meter readout) are wired in the engine but their
> UI surface lands in **Phase 3**; host validation is **Phase 4**.

- [x] **I/O**:
  - Mono in → stereo out (default), stereo in → stereo out — two
    `AudioIOLayout`s; `StereoBlockAdapter` (= the shared
    `DirectBlockAdapter<CabProcessor>`) cuts variable host buffers into
    `≤ block_size` chunks rendered by `HybridConvolver::process_any`, which
    splits at partition boundaries — **0 samples** of reported latency.
  - Uses `HybridConvolver` per output channel (via `SlotCrossfader`).
- [x] **Slot controls** (× 8):
  - `IR File N` — persisted per-slot path, restored on load and (re)built off
    the audio thread; the drag-and-drop assignment UI is Phase 3.
  - `Slot Enabled N` (bool) — a disabled slot plays dry without unloading.
- [x] **Global controls**:
  - `Current Slot` (int 0–7, automatable).
  - `Crossfade Time` (5–200 ms).
  - `Input Gain` (−24 … +24 dB).
  - `Output Gain` (−24 … +24 dB).
  - `Mix` (0–100 %, defaults to 100 %).
  - `Low Cut` (20–500 Hz, 12 dB/oct, pre-convolution) — Butterworth biquad.
  - `High Cut` (2–20 kHz, 12 dB/oct, post-convolution) — Butterworth biquad.
  - `IR Normalize` (bool, uses the `Mixer` L2-norm gain).
  - `Bypass`.
- [x] **MIDI routing** (learn UI in Phase 3):
  - Program Change → slot, assignable CC → slot, routed off-thread through the
    `MidiRouter`.  `MidiConfig::MidiCCs` enabled.
- [x] **CPU meter** (host readout in Phase 3):
  - `CabProcessor::cpu_estimate()` = tail partitions × block size.
- [x] **Presets**:
  - `Flat` / `Bright` / `Dark` / `Scooped`, EQ-only (never touch the IR,
    gains, or mix).

## Phase 2: `rt-ir-reverb` plugin

Convolution reverb with true-stereo support.

> **Status:** DSP + parameter model + `nih-plug` wrapper are done and tested
> (`cargo build -p rt-ir-reverb --features nih` → CLAP + VST3).  Same structure
> as the cab; GUI-bound items are Phase 3, host validation + the bundled room-IR
> pack are Phase 4/5.

- [x] **I/O**:
  - Stereo in → stereo out; `StereoBlockAdapter` (= the shared
    `BufferedBlockAdapter<ReverbProcessor>`) bridges variable host buffers
    to the fixed convolver block (reports `block_size` latency).
  - `TrueStereoConvolver` for 4-channel IRs (L→L, L→R, R→L, R→R),
    `StereoConvolver` for 1/2/3-channel IRs — chosen per IR in the controller.
- [x] **Slot controls** (× 8):
  - `IR File N` — persisted per-slot path, restored + built off-thread; the
    drag-and-drop UI is Phase 3.
  - `Slot Enabled N` (bool) — disabled plays dry without unloading.
- [x] **Global controls**:
  - `Current Slot` (int 0–7, automatable).
  - `Crossfade Time` (5–500 ms) — via the stereo equal-power crossfader.
  - `Pre-Delay` (0–500 ms) — per-channel circular delay line.
  - `Dry` (−∞ … +6 dB) / `Wet` (−∞ … +6 dB) — independent faders (`fader_gain`).
  - `Stereo Width` (0–200 %, wet only) — mid/side scale.
  - `Low Cut` (20–500 Hz) / `High Cut` (2–20 kHz), wet only — Butterworth.
  - `IR Reverse` (bool) — build-time.
  - `IR Length` (1–100 %) — build-time tail truncation (fewer partitions).
  - `Bypass`.
- [x] **MIDI routing** (learn UI in Phase 3): PC / assignable-CC → slot.
- [x] **CPU meter** (host readout in Phase 3):
  - `ReverbProcessor::cpu_estimate()` = tail partitions × block size.
- [x] **Presets** (param shaping; IR pack in Phase 5):
  - Small Room / Large Room / Hall / Plate / Spring set pre-delay, width, EQ,
    and tail length; the matching room IR loads into a slot separately.

## Phase 3: UI

Designed at `docs/UI-lv2.md`

> **Status:** editors implemented on **`nih-plug-egui`** (chosen over iced:
> immediate-mode painting makes a background image + freely-placed knobs and the
> waveform/LED trivial, and it's the best-supported nih-plug GUI).  The
> framework-agnostic UI *logic* (pad state, waveform peak summary, MIDI-activity
> blink, IR info) lives in `rt-ir-plugin-core::ui` and is unit-tested; the egui
> rendering is behind each plugin's **`gui`** feature (`cargo build -p rt-ir-cab
> --features gui`).  `gui` links an X11 + OpenGL stack, so it builds in a desktop
> environment (compile-verified here via a Nix shell providing those libs); the
> default/`nih` build stays headless and needs no system libraries.

- [x] **`nih-plug-egui`** frontend; shared logic in `rt-ir-plugin-core::ui`
  (`PadState`, `compute_waveform`, `MidiActivity`), per-plugin egui layout with
  the plugin's accent (amber / teal).
- [x] **Slot rack**: 8 pads; left-click activates; drag-and-drop a file onto a
  pad loads it (off-thread) and persists the path.  Active pad shows the accent
  fill, empty pads greyed, disabled dimmed (via `ui::pad_state`).
- [x] **IR waveform preview**: min/max envelope of the active slot, normalised
  to the IR peak, **pre-computed off-thread** on load and cached for the editor.
  (Per-channel 4-trace true-stereo view from the design doc is a refinement;
  channel 0 is drawn today.)
- [x] **MIDI activity indicator**: header LED driven by a shared event counter
  bumped on each PC/CC, blinking via `ui::MidiActivity` (green = recognised).
  (The right-click "MIDI learn" *gesture* from the design doc is a follow-up;
  routing + indicator are done.)
- [x] **Global bypass with LED**: bypass `ParamSlider` in the header.

## Phase 4: Testing

- [ ] **Unit tests** in `rt-ir-plugin-core`:
  - Slot bank loads, swaps, and releases without leaks.
  - Crossfader produces bit-identical output when
    `from_slot == to_slot`.
- [ ] **Integration tests**:
  - Load a known IR, feed a unit impulse, compare output against
    the raw IR (both plugins).
  - MIDI Program Change on channel 1 switches slots.
- [ ] **Host validation**:
  - `lv2lint` + `lv2ls` for LV2 conformance.
  - `clap-validator` for CLAP.
  - `pluginval` for VST3.
- [ ] **RT-safety audit**:
  - `no_std` allocator hook in tests to catch any allocation in
    `process()`.
  - Denormal guard active in every callback (via
    `DenormalGuard` from the core crate).

## Phase 5: Packaging & release

> **Status:** bundling, CI, `just` recipes, Debian packaging, and per-plugin
> manuals are in place; the bundler is verified end-to-end (CLAP + VST3
> produced, staged into a `dist/` archive + `SHA256SUMS`).  macOS/Windows
> installers are ready as scripts/templates but need their own OS + signing
> identities to run; screenshots/video are a manual step; **LV2** is not emitted
> (NIH-plug exports CLAP + VST3 only — see note below).

- [x] **CI** (`.github/workflows/`, also read by Codeberg's Forgejo Actions):
  - `ci.yaml` — fmt + clippy + tests (headless), plus a `gui` build/clippy
    matrix on Ubuntu / macOS / Windows (Linux installs the X11/GL dev libs).
  - `release.yaml` — per-OS bundle + package on tag, artifacts attached to the
    release.  aarch64 Linux via `just bundle-cross` (needs a `cross` image with
    the X11/GL libs).
- [x] **CI runnable with `just`**: `just ci` (core gate), `just ci-gui`
  (editor build), `just ci-local` (through the Nix devshell).
- [x] **Bundling** (`cargo xtask bundle …` / `just bundle-all`):
  - `.clap` single-file and `.vst3` bundle — verified.
  - `.lv2` — **not produced**; NIH-plug has no LV2 exporter.  Needs a CLAP→LV2
    bridge; the installers reserve `/usr/lib/lv2` for when one lands.
- [x] **Installers** (`packaging/`):
  - Debian `.deb` — [`build-deb.sh`](../packaging/build-deb.sh), CLAP+VST3 into
    `/usr/lib/{clap,vst3}` (runs in Linux CI).
  - macOS `.pkg` — [`macos/build-pkg.sh`](../packaging/macos/build-pkg.sh),
    signing + notarisation commands documented inline.
  - Windows `.exe` — Inno Setup
    [`windows/rt-ir-plugins.iss`](../packaging/windows/rt-ir-plugins.iss).
- [x] **Documentation**:
  - Per-plugin manuals: [`manual-cab.md`](manual-cab.md),
    [`manual-reverb.md`](manual-reverb.md).
  - Screenshots + video: manual step once the editor runs in a host.
- [x] **Release channels**:
  - Codeberg release tags with checksums: `just tag` + `just release` (Forgejo
    API upload) and the `release.yaml` workflow; `SHA256SUMS` via
    [`checksums.sh`](../packaging/checksums.sh).
  - KVR / linux-audio announcements: manual, optional.
- [ ] LV2 export in addition to CLAP?

## Out of scope (future work)

- Per-slot EQ (would 8× the parameter count — do it globally instead).
- IR editor / trimmer built into the plugin (users have DAWs).
- Non-linear cab modelling (this crate is linear-only by design).
- Snapshots / patch morphing beyond the 8-slot crossfade.
