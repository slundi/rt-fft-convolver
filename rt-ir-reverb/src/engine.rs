//! The reverb processing engine, split across the two plugin threads.
//!
//! ```text
//! control thread              lock-free handoff          audio thread
//! ─────────────────           ─────────────────          ─────────────────
//! ReverbController               IrHandoff                ReverbProcessor
//!   IrSlotBank<PreparedIr>  ── publish(PreparedReverb) ──►  StereoSlotCrossfader
//!   build Stereo/TrueStereo                                 PreDelay ×2
//!   reverse + length trim                                   wet EQ + width
//!                                                           dry/wet faders
//! ```
//!
//! # Wet signal chain (stereo)
//!
//! ```text
//! pd       = predelay(in)                     pre-delay the reverb input
//! wet      = convolve(pd)                      stereo / true-stereo IR
//! wet      = high_cut(low_cut(wet))            wet-only EQ
//! wet      = width(wet)                        stereo-width (M/S)
//! mix      = dry_gain·in + wet_gain·wet        independent faders
//! out      = (1−b)·mix + b·in                  b: 1 = host bypass
//! ```
//!
//! An empty / disabled slot crossfades to a **silent** convolver, so the wet
//! path fades out over the slot crossfade time and settles on
//! `out = dry_gain·in`.  Bypass `b` is a [`LinearRamp`] over
//! [`BYPASS_FADE_MS`]; settled, it copies the input through untouched.  The
//! wet chain keeps running in every state, so its history is never stale.

use std::fs::File;
use std::path::Path;

use rt_fft_convolver::{
    LoadError, NonUniformPartitionEngine, StereoConvolver, TrueStereoConvolver,
};
use rt_ir_plugin_core::{
    BUTTERWORTH_Q, BYPASS_FADE_MS, Biquad, IrConsumer, IrPublisher, IrSlotBank, LinearRamp,
    MidiRouter, PreparedIr, SlotError, SlotEvent, ir_handoff, ms_to_samples,
};

use crate::convolver::{ReverbConvolver, StereoSlotCrossfader};
use crate::dsp::{PreDelay, apply_width, fader_gain};
use crate::params::{MAX_IR_DURATION, NUM_SLOTS, PREDELAY_MS_RANGE, ReverbParams};

/// A slot's IR built into a ready-to-run stereo convolver.
pub struct PreparedReverb {
    /// The built convolver — a silent one for an empty / disabled slot, so
    /// the wet path fades out through the crossfader instead of cutting.  On
    /// arrival the processor swaps it into the crossfader and puts the retired
    /// convolver (if any) back here for the controller to drop.
    conv: Option<ReverbConvolver>,
    /// Source slot index (for read-only reporting).
    slot: usize,
    /// Average per-block cost in small-partition units (for the CPU meter).
    partitions: usize,
}

/// Control-thread side: owns the loaded IRs and builds reverbs to hand off.
pub struct ReverbController {
    bank: IrSlotBank<PreparedIr, NUM_SLOTS>,
    slot_enabled: [bool; NUM_SLOTS],
    publisher: IrPublisher<PreparedReverb>,
    block_size: usize,
    sample_rate: u32,
    reverse: bool,
    length_frac: f32,
    router: MidiRouter,
}

impl ReverbController {
    /// Build a controller and its paired [`ReverbProcessor`] (stereo I/O).
    ///
    /// **Allocates** — call during plugin initialisation, off the audio thread.
    pub fn new(
        block_size: usize,
        sample_rate: u32,
        params: &ReverbParams,
    ) -> (Self, ReverbProcessor) {
        assert!(block_size > 0, "block_size must be > 0");
        let (publisher, consumer) = ir_handoff::<PreparedReverb>();
        let controller = Self {
            bank: IrSlotBank::new(),
            slot_enabled: params.slot_enabled,
            publisher,
            block_size,
            sample_rate,
            reverse: params.ir_reverse,
            length_frac: params.ir_length,
            router: MidiRouter::new(NUM_SLOTS),
        };
        let processor = ReverbProcessor::new(consumer, block_size, sample_rate, params);
        (controller, processor)
    }

    /// Store a prepared (resampled) IR in `index`.
    pub fn load_slot(&mut self, index: usize, ir: PreparedIr) -> Result<(), SlotError> {
        self.bank.load(index, ir).map(|_| ())
    }

    /// Load and resample a WAV file into `index` (at the host sample rate).
    ///
    /// **Does file I/O and allocates** — off the audio thread.
    ///
    /// # Errors
    ///
    /// Returns [`LoadError`] if the file cannot be read, decoded, or resampled,
    /// is longer than [`MAX_IR_DURATION`], or holds a non-finite sample — the
    /// slot is left unchanged.
    pub fn load_slot_from_path(
        &mut self,
        index: usize,
        path: impl AsRef<Path>,
    ) -> Result<(), LoadError> {
        // The plugin crate owns file I/O; the core loader only sees a reader.
        let ir = PreparedIr::load(File::open(path)?, self.sample_rate, MAX_IR_DURATION)?;
        let _ = self.load_slot(index, ir);
        Ok(())
    }

    /// Empty `index`.
    pub fn clear_slot(&mut self, index: usize) -> Result<(), SlotError> {
        self.bank.clear(index).map(|_| ())
    }

    /// Enable/disable a slot (disabled plays dry even when loaded).
    pub fn set_slot_enabled(&mut self, index: usize, enabled: bool) {
        if index < NUM_SLOTS {
            self.slot_enabled[index] = enabled;
        }
    }

    /// Set IR reversal for subsequently-activated slots.
    pub fn set_reverse(&mut self, reverse: bool) {
        self.reverse = reverse;
    }

    /// Set the IR length fraction (`0.01..=1.0`) for subsequent activations.
    pub fn set_length(&mut self, length_frac: f32) {
        self.length_frac = length_frac.clamp(0.01, 1.0);
    }

    /// Bind (or clear) the MIDI CC used for slot selection.
    pub fn set_midi_cc(&mut self, cc: Option<u8>) {
        self.router.set_cc(cc);
    }

    /// Host sample rate this controller loads IRs at.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether slot `index` holds an IR.
    #[inline]
    pub fn is_loaded(&self, index: usize) -> bool {
        self.bank.is_loaded(index)
    }

    /// Down-sampled waveform preview of slot `index`'s IR (channel 0), or
    /// `None` if the slot is empty.  For the editor; **allocates** (off-RT).
    pub fn waveform(
        &self,
        index: usize,
        buckets: usize,
    ) -> Option<rt_ir_plugin_core::WaveformSummary> {
        let ir = self.bank.get(index)?;
        let ch = ir.channel(0)?;
        Some(rt_ir_plugin_core::compute_waveform(ch, buckets))
    }

    /// Route a MIDI event and activate the resulting slot, if any.
    pub fn handle_midi(&mut self, event: SlotEvent) -> Option<usize> {
        let slot = self.router.route(event)?;
        self.activate(slot);
        Some(slot)
    }

    /// Build the reverb for `slot` and publish it to the audio thread.
    ///
    /// **Allocates** — off the audio thread.
    pub fn activate(&mut self, slot: usize) {
        let slot = slot.min(NUM_SLOTS - 1);
        let prepared = self.build(slot);
        self.publisher.publish(prepared);
    }

    /// Build a [`PreparedReverb`] from the given slot.
    fn build(&self, slot: usize) -> PreparedReverb {
        let usable = self.slot_enabled[slot]
            && self
                .bank
                .get(slot)
                .is_some_and(|ir| !ir.is_empty() && ir.num_channels() > 0);

        if !usable {
            // A silent convolver (built here, off the audio thread): fading to
            // it fades the wet path out, and leaves nothing to ring later.
            let silent = StereoConvolver::new(&[], &[], self.block_size);
            return PreparedReverb {
                conv: Some(ReverbConvolver::Stereo(silent)),
                slot,
                partitions: 0,
            };
        }

        let ir = self.bank.get(slot).expect("checked usable");
        let (conv, tail_len) = self.build_convolver(ir);
        // The stereo convolvers partition non-uniformly: report their average
        // cost, in small-partition units, rather than `ceil(len / block)`.
        let partitions = NonUniformPartitionEngine::cost_in_partitions(tail_len, self.block_size);
        PreparedReverb {
            conv: Some(conv),
            slot,
            partitions,
        }
    }

    /// Build the stereo/true-stereo convolver, applying reverse + length trim.
    /// Returns the convolver and the (post-trim) IR length in samples.
    fn build_convolver(&self, ir: &PreparedIr) -> (ReverbConvolver, usize) {
        let ch = |i: usize| self.transform(ir.channel(i).unwrap_or(&[]));
        match ir.num_channels() {
            // Mono IR → duplicated to both channels (preserves the input field).
            1 => {
                let c0 = ch(0);
                let len = c0.len();
                (
                    ReverbConvolver::Stereo(StereoConvolver::new_mono_ir(&c0, self.block_size)),
                    len,
                )
            }
            // 4+ channels → true stereo (L→L, L→R, R→L, R→R).
            n if n >= 4 => {
                let (ll, lr, rl, rr) = (ch(0), ch(1), ch(2), ch(3));
                let len = ll.len();
                (
                    ReverbConvolver::True(TrueStereoConvolver::new(
                        &ll,
                        &lr,
                        &rl,
                        &rr,
                        self.block_size,
                    )),
                    len,
                )
            }
            // 2 or 3 channels → plain stereo (independent L/R IRs).
            _ => {
                let (l, r) = (ch(0), ch(1));
                let len = l.len();
                (
                    ReverbConvolver::Stereo(StereoConvolver::new(&l, &r, self.block_size)),
                    len,
                )
            }
        }
    }

    /// Apply the IR-length trim and optional reversal to one channel.
    fn transform(&self, src: &[f32]) -> Vec<f32> {
        if src.is_empty() {
            return Vec::new();
        }
        let keep = ((src.len() as f32) * self.length_frac).round() as usize;
        let keep = keep.clamp(1, src.len());
        let mut out = src[..keep].to_vec();
        if self.reverse {
            out.reverse();
        }
        out
    }
}

/// Audio-thread side: renders the reverb and consumes activations.
pub struct ReverbProcessor {
    consumer: IrConsumer<PreparedReverb>,
    crossfader: StereoSlotCrossfader<ReverbConvolver>,
    block_size: usize,
    sample_rate: u32,

    predelay_l: PreDelay,
    predelay_r: PreDelay,
    low_cut_l: Biquad,
    low_cut_r: Biquad,
    high_cut_l: Biquad,
    high_cut_r: Biquad,

    // Cached global parameter values.
    dry_gain: f32,
    wet_gain: f32,
    width: f32,
    crossfade_samples: usize,

    /// Bypass amount: `0` = processed, `1` = input copied through.  Ramps
    /// over [`BYPASS_FADE_MS`] so toggling bypass never clicks.
    bypass: LinearRamp,
    /// Bypass fade length in samples.
    bypass_fade_samples: usize,

    // Scratch (all `block_size`).
    pd_l: Vec<f32>,
    pd_r: Vec<f32>,
    wet_l: Vec<f32>,
    wet_r: Vec<f32>,

    // Reporting.
    active_slot: usize,
    num_partitions: usize,
}

impl ReverbProcessor {
    fn new(
        consumer: IrConsumer<PreparedReverb>,
        block_size: usize,
        sample_rate: u32,
        params: &ReverbParams,
    ) -> Self {
        let max_predelay = ms_to_samples(PREDELAY_MS_RANGE.1, sample_rate);
        let mut me =
            Self {
                consumer,
                // Start on a silent stereo convolver; the first activation fades in.
                crossfader: StereoSlotCrossfader::new(ReverbConvolver::Stereo(
                    StereoConvolver::new(&[], &[], block_size),
                )),
                block_size,
                sample_rate,
                predelay_l: PreDelay::new(max_predelay),
                predelay_r: PreDelay::new(max_predelay),
                low_cut_l: Biquad::high_pass(sample_rate, params.low_cut_hz, BUTTERWORTH_Q),
                low_cut_r: Biquad::high_pass(sample_rate, params.low_cut_hz, BUTTERWORTH_Q),
                high_cut_l: Biquad::low_pass(sample_rate, params.high_cut_hz, BUTTERWORTH_Q),
                high_cut_r: Biquad::low_pass(sample_rate, params.high_cut_hz, BUTTERWORTH_Q),
                dry_gain: 1.0,
                wet_gain: 1.0,
                width: params.width,
                crossfade_samples: 0,
                // Start settled in the configured state: no fade at construction.
                bypass: LinearRamp::new(if params.bypass { 1.0 } else { 0.0 }),
                bypass_fade_samples: ms_to_samples(BYPASS_FADE_MS, sample_rate),
                pd_l: vec![0.0; block_size],
                pd_r: vec![0.0; block_size],
                wet_l: vec![0.0; block_size],
                wet_r: vec![0.0; block_size],
                active_slot: params.current_slot,
                num_partitions: 0,
            };
        me.apply_params(params);
        me
    }

    /// Fixed render block size.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Slot index currently rendering.
    #[inline]
    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    /// Whether the crossfader is mid-fade.
    #[inline]
    pub fn is_crossfading(&self) -> bool {
        self.crossfader.is_fading()
    }

    /// CPU-load proxy: tail partitions × block size (roadmap CPU meter).
    #[inline]
    pub fn cpu_estimate(&self) -> usize {
        self.num_partitions * self.block_size
    }

    /// Update cached globals and per-channel filters/pre-delay.
    ///
    /// **Real-time safe** — no allocation.
    pub fn apply_params(&mut self, params: &ReverbParams) {
        self.dry_gain = fader_gain(params.dry_db);
        self.wet_gain = fader_gain(params.wet_db);
        self.width = params.width.clamp(0.0, 2.0);
        let bypass_target = if params.bypass { 1.0 } else { 0.0 };
        self.bypass
            .set_target(bypass_target, self.bypass_fade_samples);
        self.crossfade_samples = ms_to_samples(params.crossfade_ms, self.sample_rate);

        let pd = ms_to_samples(params.predelay_ms, self.sample_rate);
        self.predelay_l.set_delay(pd);
        self.predelay_r.set_delay(pd);

        self.low_cut_l
            .set_high_pass(self.sample_rate, params.low_cut_hz, BUTTERWORTH_Q);
        self.low_cut_r
            .set_high_pass(self.sample_rate, params.low_cut_hz, BUTTERWORTH_Q);
        self.high_cut_l
            .set_low_pass(self.sample_rate, params.high_cut_hz, BUTTERWORTH_Q);
        self.high_cut_r
            .set_low_pass(self.sample_rate, params.high_cut_hz, BUTTERWORTH_Q);
    }

    /// Render one stereo block.  All four slices must be `block_size` long.
    ///
    /// The whole wet chain runs on every call — also while bypassed or on an
    /// empty slot (whose silent convolver costs next to nothing) — so the
    /// pre-delay, convolver and filters always describe the recent input:
    /// leaving bypass or loading a slot never replays a stale tail.
    ///
    /// **Real-time safe** — no allocation, no locking.
    pub fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        self.poll_activation();

        let n = self.block_size;
        // Pre-delay the wet input (dry uses the original signal).
        for i in 0..n {
            self.pd_l[i] = self.predelay_l.process_sample(in_l[i]);
            self.pd_r[i] = self.predelay_r.process_sample(in_r[i]);
        }

        let (dry_gain, wet_gain, width) = (self.dry_gain, self.wet_gain, self.width);

        // Wet path: convolve → EQ → width.
        self.crossfader
            .process(&self.pd_l, &self.pd_r, &mut self.wet_l, &mut self.wet_r);
        self.low_cut_l.process_block(&mut self.wet_l);
        self.high_cut_l.process_block(&mut self.wet_l);
        self.low_cut_r.process_block(&mut self.wet_r);
        self.high_cut_r.process_block(&mut self.wet_r);
        apply_width(&mut self.wet_l, &mut self.wet_r, width);

        // Independent dry + wet faders, then the bypass blend.  Settled at
        // `b = 1` the `0·mix` term vanishes: the input comes out bit for bit.
        for i in 0..n {
            let bypass = self.bypass.next_value();
            let mix_l = dry_gain * in_l[i] + wet_gain * self.wet_l[i];
            let mix_r = dry_gain * in_r[i] + wet_gain * self.wet_r[i];
            out_l[i] = (1.0 - bypass) * mix_l + bypass * in_l[i];
            out_r[i] = (1.0 - bypass) * mix_r + bypass * in_r[i];
        }
    }

    /// Pull a freshly-built reverb (if any) and crossfade to it.
    ///
    /// The retired convolver is swapped back into the payload's `conv` slot.
    /// The payload stays in the handoff, which recycles it to the controller:
    /// its next publishes overwrite — and drop — it there.  So nothing is
    /// pushed, freed, or accumulated on the audio thread.
    fn poll_activation(&mut self) {
        let (payload, changed) = self.consumer.poll_changed();
        let Some(prepared) = payload.filter(|_| changed) else {
            return;
        };
        self.active_slot = prepared.slot;
        self.num_partitions = prepared.partitions;

        // Empty / disabled slots arrive as a silent convolver, so this one
        // crossfade also handles "IR → dry" and "dry → IR" smoothly.
        if let Some(conv) = prepared.conv.take() {
            prepared.conv = self.crossfader.start_fade(conv, self.crossfade_samples);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 64;
    const SR: u32 = 48_000;

    /// Stereo impulse IR that scales L by `gl` and R by `gr`.
    fn stereo_impulse(gl: f32, gr: f32) -> PreparedIr {
        let mut l = vec![0.0f32; BLOCK];
        l[0] = gl;
        let mut r = vec![0.0f32; BLOCK];
        r[0] = gr;
        PreparedIr::from_channels(vec![l, r], SR)
    }

    /// Neutral params: instant switch, EQ wide open, width 1, dry 0 / wet 0 dB.
    fn flat_params() -> ReverbParams {
        ReverbParams {
            crossfade_ms: 0.0,
            low_cut_hz: 20.0,
            high_cut_hz: 20_000.0,
            ..ReverbParams::default()
        }
    }

    fn run(proc: &mut ReverbProcessor, in_l: &[f32], in_r: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut out_l = vec![0.0; BLOCK];
        let mut out_r = vec![0.0; BLOCK];
        proc.process(in_l, in_r, &mut out_l, &mut out_r);
        (out_l, out_r)
    }

    /// A missing file surfaces as `LoadError::Io` and leaves the slot empty.
    #[test]
    fn load_slot_from_missing_path_is_io_error() {
        let (mut controller, _proc) = ReverbController::new(BLOCK, SR, &flat_params());
        let missing = std::env::temp_dir().join("rt-ir-reverb-definitely-missing.wav");
        let err = controller.load_slot_from_path(0, &missing).unwrap_err();
        assert!(matches!(err, LoadError::Io(_)), "got {err:?}");
        assert!(!controller.is_loaded(0));
    }

    /// A file longer than [`MAX_IR_DURATION`] (here a header declaring 61 s,
    /// with no sample data behind it) is refused and leaves the slot empty.
    #[test]
    fn load_slot_from_path_rejects_overlong_ir() {
        let (mut controller, _proc) = ReverbController::new(BLOCK, SR, &flat_params());
        let declared_frames = 61 * SR;
        let path =
            std::env::temp_dir().join(format!("rt-ir-reverb-overlong-{}.wav", std::process::id()));
        std::fs::write(&path, header_only_wav(SR, declared_frames)).unwrap();

        let err = controller.load_slot_from_path(0, &path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(err, LoadError::TooLong { max_duration, .. } if max_duration == MAX_IR_DURATION),
            "got {err:?}"
        );
        assert!(!controller.is_loaded(0));
    }

    /// A 44-byte mono 16-bit PCM WAV header declaring `frames` frames of data
    /// that is not actually present.
    fn header_only_wav(sample_rate: u32, frames: u32) -> Vec<u8> {
        let data_len = frames * 2;
        let mut bytes = Vec::with_capacity(44);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
        bytes.extend_from_slice(&2u16.to_le_bytes()); // block align
        bytes.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        bytes
    }

    #[test]
    fn empty_slot_is_dry_not_silent() {
        let params = flat_params();
        let (_c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        let mut in_l = vec![0.0; BLOCK];
        in_l[0] = 0.5;
        let mut in_r = vec![0.0; BLOCK];
        in_r[0] = -0.25;
        let (l, r) = run(&mut proc, &in_l, &in_r);
        // dry 0 dB, wet disabled → out == in.
        assert!((l[0] - 0.5).abs() < 1e-6);
        assert!((r[0] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn bypass_copies_input() {
        let params = ReverbParams {
            bypass: true,
            wet_db: 0.0,
            ..flat_params()
        };
        let (_c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        let mut in_l = vec![0.0; BLOCK];
        in_l[3] = 0.8;
        let (l, _) = run(&mut proc, &in_l, &vec![0.0; BLOCK]);
        assert_eq!(l[3], 0.8);
    }

    #[test]
    fn wet_scales_linearly_with_ir_gain() {
        // Two setups differing only in IR gain (×1 vs ×2): the linear chain
        // makes the louder reverb's output exactly 2× the other's.
        let params = ReverbParams {
            dry_db: -60.0, // mute dry so we measure only the wet path
            ..flat_params()
        };

        let (mut c1, mut p1) = ReverbController::new(BLOCK, SR, &params);
        c1.load_slot(0, stereo_impulse(1.0, 1.0)).unwrap();
        c1.activate(0);

        let (mut c2, mut p2) = ReverbController::new(BLOCK, SR, &params);
        c2.load_slot(0, stereo_impulse(2.0, 2.0)).unwrap();
        c2.activate(0);

        let mut input = vec![0.0; BLOCK];
        input[0] = 0.5;
        let (a, _) = run(&mut p1, &input, &input);
        let (b, _) = run(&mut p2, &input, &input);

        assert!(a.iter().any(|&s| s.abs() > 1e-4), "wet path was silent");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((y - 2.0 * x).abs() < 1e-4, "sample {i}: {y} != 2·{x}");
        }
    }

    #[test]
    fn dry_muted_wet_unity_passes_reverb_only() {
        let params = ReverbParams {
            dry_db: -60.0,
            wet_db: 0.0,
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        // Unit stereo impulse → wet == input (through the wide-open EQ).
        c.load_slot(0, stereo_impulse(1.0, 1.0)).unwrap();
        c.activate(0);

        let mut input = vec![0.0; BLOCK];
        input[0] = 0.4;
        let (l, _) = run(&mut proc, &input, &input);
        assert_eq!(proc.active_slot(), 0);
        assert!(l.iter().any(|&s| s.abs() > 1e-4));
    }

    #[test]
    fn true_stereo_ir_uses_cross_feed() {
        // 4-channel IR with only the L→R path non-zero: a left-only input must
        // produce output on the right.
        let params = ReverbParams {
            dry_db: -60.0,
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        let z = || vec![0.0f32; BLOCK];
        let mut lr = z();
        lr[0] = 1.0; // L→R impulse
        c.load_slot(0, PreparedIr::from_channels(vec![z(), lr, z(), z()], SR))
            .unwrap();
        c.activate(0);

        let mut in_l = z();
        in_l[0] = 0.5;
        let (out_l, out_r) = run(&mut proc, &in_l, &z());
        // L→L, R→L, R→R are silent → left output ~0; L→R carries the signal.
        assert!(
            out_l.iter().all(|&s| s.abs() < 1e-4),
            "left should be silent"
        );
        assert!(
            out_r.iter().any(|&s| s.abs() > 1e-4),
            "right should have cross-feed"
        );
    }

    #[test]
    fn predelay_shifts_the_wet_onset() {
        let params = ReverbParams {
            dry_db: -60.0,
            predelay_ms: 1.0, // 48 samples at 48 kHz
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(0, stereo_impulse(1.0, 1.0)).unwrap();
        c.activate(0);

        let mut input = vec![0.0; BLOCK];
        input[0] = 1.0;
        let (l, _) = run(&mut proc, &input, &input);
        // With 48-sample pre-delay the impulse response starts ~sample 48.
        assert!(
            l[..48].iter().all(|&s| s.abs() < 1e-4),
            "onset before pre-delay"
        );
        assert!(l[48].abs() > 1e-4, "expected onset at the pre-delay point");
    }

    #[test]
    fn midi_program_change_switches_slot() {
        let params = flat_params();
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(3, stereo_impulse(1.0, 1.0)).unwrap();
        assert_eq!(c.handle_midi(SlotEvent::ProgramChange(3)), Some(3));
        run(&mut proc, &vec![0.0; BLOCK], &vec![0.0; BLOCK]);
        assert_eq!(proc.active_slot(), 3);
    }

    /// A retired convolver goes back into the handoff payload (to
    /// be dropped by the controller), not into a growing processor-side list.
    #[test]
    fn switch_returns_retired_convolver_through_handoff() {
        let params = ReverbParams {
            crossfade_ms: 5.0, // real fade so both engines coexist
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(0, stereo_impulse(1.0, 1.0)).unwrap();
        c.load_slot(1, stereo_impulse(2.0, 2.0)).unwrap();
        let silence = vec![0.0f32; BLOCK];

        // First activation: the crossfader's `back` was empty → nothing retired.
        c.activate(0);
        run(&mut proc, &silence, &silence);
        assert!(proc.consumer.current().expect("payload").conv.is_none());

        // Second activation mid-fade: queued behind the running fade (never
        // cut), so nothing is retired yet.
        c.activate(1);
        run(&mut proc, &silence, &silence);
        assert!(proc.is_crossfading());
        assert!(proc.crossfader.has_pending());
        assert_eq!(proc.active_slot(), 1);
        assert!(proc.consumer.current().expect("payload").conv.is_none());

        // The queued fade starts and parks the initial convolver; the next
        // activation hands it back.
        while proc.crossfader.has_pending() {
            run(&mut proc, &silence, &silence);
        }
        c.activate(0);
        run(&mut proc, &silence, &silence);
        assert!(proc.consumer.current().expect("payload").conv.is_some());
    }

    // ── Click-free state changes ─────────────────────────────────────────────

    /// Blocks rendered before the switch under test; the switch lands on the
    /// sample `SWITCH_BLOCK * BLOCK`.
    const SWITCH_BLOCK: usize = 10;

    /// 100 Hz sine (amplitude 0.5) phased so the switch sample is a crest,
    /// where a hard cut between two levels is largest.
    fn tone(total: usize) -> Vec<f32> {
        use std::f32::consts::{FRAC_PI_2, TAU};
        let omega = TAU * 100.0 / SR as f32;
        let phase = FRAC_PI_2 - omega * (SWITCH_BLOCK * BLOCK) as f32;
        (0..total)
            .map(|n| 0.5 * (omega * n as f32 + phase).sin())
            .collect()
    }

    /// Largest sample-to-sample jump from `start` on.  The tone alone moves
    /// at most ≈ 2π·100/48000 ≈ 0.013 per sample (×3 through dry + 2× wet).
    fn max_step(signal: &[f32], start: usize) -> f32 {
        signal[start..]
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0, f32::max)
    }

    /// Render `input` (fed to both channels) block by block, calling
    /// `before_block` first; returns the left output.
    fn render(
        proc: &mut ReverbProcessor,
        input: &[f32],
        mut before_block: impl FnMut(usize, &mut ReverbProcessor),
    ) -> Vec<f32> {
        let mut output = Vec::with_capacity(input.len());
        for (index, block) in input.chunks(BLOCK).enumerate() {
            before_block(index, proc);
            let (left, _) = run(proc, block, block);
            output.extend_from_slice(&left);
        }
        output
    }

    /// A decaying multi-partition stereo IR (a tail that outlives a block).
    fn long_ir() -> PreparedIr {
        let channel: Vec<f32> = (0..BLOCK * 6)
            .map(|k| 0.97f32.powi(k as i32) * if k % 3 == 0 { 1.0 } else { -0.4 })
            .collect();
        PreparedIr::from_channels(vec![channel.clone(), channel], SR)
    }

    /// Toggling bypass fades over a few ms instead of jumping, and once the
    /// fade has settled the output is the input, bit for bit.
    #[test]
    fn bypass_toggle_is_click_free_and_exact_once_settled() {
        let params = flat_params();
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(0, stereo_impulse(2.0, 2.0)).unwrap();
        c.activate(0);

        let input = tone(BLOCK * 30);
        let output = render(&mut proc, &input, |index, proc| {
            if index == SWITCH_BLOCK {
                proc.apply_params(&ReverbParams {
                    bypass: true,
                    ..flat_params()
                });
            }
        });

        let step = max_step(&output, BLOCK);
        assert!(step < 0.06, "bypass click: max step {step}");
        let tail = BLOCK * 29..;
        assert!(
            output[tail.clone()] == input[tail],
            "settled bypass not exact"
        );
    }

    /// The reverb keeps running while bypassed, so leaving bypass resumes
    /// exactly where a never-bypassed reverb would be — no burst of the tail
    /// that was ringing when bypass engaged.
    #[test]
    fn leaving_bypass_resumes_without_stale_tail() {
        let params = flat_params();
        let build = || {
            let (mut c, proc) = ReverbController::new(BLOCK, SR, &params);
            c.load_slot(0, long_ir()).unwrap();
            c.activate(0);
            (c, proc)
        };
        let input: Vec<f32> = (0..BLOCK * 40)
            .map(|n| ((n * 7919) % 101) as f32 / 101.0 - 0.5)
            .collect();

        let (_c1, mut reference) = build();
        let expected = render(&mut reference, &input, |_, _| {});

        let (_c2, mut toggled) = build();
        let got = render(&mut toggled, &input, |index, proc| {
            proc.apply_params(&ReverbParams {
                bypass: (5..15).contains(&index),
                ..flat_params()
            });
        });

        // Bypass fade (10 ms = 480 samples) has long settled by block 30.
        let settled = BLOCK * 30..;
        assert!(
            got[settled.clone()] == expected[settled],
            "stale state after bypass"
        );
    }

    /// Switching to an empty slot fades the wet path out (dry stays) instead
    /// of cutting it, and settles on the exact dry signal.
    #[test]
    fn switch_to_empty_slot_fades_out_the_wet_path() {
        let params = ReverbParams {
            crossfade_ms: 5.0, // 240 samples
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(0, stereo_impulse(2.0, 2.0)).unwrap();
        c.activate(0);

        let input = tone(BLOCK * 80);
        let output = render(&mut proc, &input, |index, _| {
            if index == SWITCH_BLOCK {
                c.activate(1); // empty slot → dry
            }
        });

        let step = max_step(&output, BLOCK * 6);
        assert!(step < 0.06, "empty-slot click: max step {step}");

        // Dry fader at 0 dB and the convolver silent, so out → in.  The wet EQ
        // (a 20 Hz high-pass, τ ≈ 11 ms) still rings out after its input
        // stops: the residual must be small and keep decaying — a smooth
        // ring-out, not a stale or frozen tail.
        let residual = |block: usize| {
            let range = BLOCK * block..BLOCK * (block + 1);
            output[range.clone()]
                .iter()
                .zip(&input[range])
                .fold(0.0f32, |m, (out, inp)| m.max((out - inp).abs()))
        };
        let (early, late) = (residual(29), residual(79));
        assert!(early < 0.05, "wet path still loud after the fade: {early}");
        assert!(
            late < early / 10.0,
            "wet residual not decaying: {early} → {late}"
        );
    }

    /// After a stretch on an empty slot, loading an IR again must not replay
    /// the tail the previous IR was ringing with when the slot emptied.
    #[test]
    fn reactivation_after_empty_slot_has_no_stale_tail() {
        let params = ReverbParams {
            crossfade_ms: 5.0,
            ..flat_params()
        };
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        c.load_slot(0, long_ir()).unwrap();
        c.load_slot(2, stereo_impulse(1.0, 1.0)).unwrap();
        c.activate(0);

        // Excite the long IR, then empty the slot while it is still ringing.
        let mut impulse = vec![0.0f32; BLOCK];
        impulse[0] = 1.0;
        let silence = vec![0.0f32; BLOCK];
        run(&mut proc, &impulse, &impulse);
        c.activate(1);
        for _ in 0..20 {
            run(&mut proc, &silence, &silence);
        }

        // Silence in ever since: a fresh IR has nothing to ring with.  Only
        // the wet EQ's own decay (≈ −78 dB by now) may remain; the stale
        // long-IR tail this guards against came back at ≈ −20 dB.
        c.activate(2);
        for block in 0..10 {
            let (left, right) = run(&mut proc, &silence, &silence);
            let peak = left
                .iter()
                .chain(&right)
                .fold(0.0f32, |m, s| m.max(s.abs()));
            assert!(peak < 1e-3, "block {block}: stale tail burst, peak {peak}");
        }
    }

    /// The CPU meter reflects the non-uniform engine's real cost: a 40-block
    /// IR is 16 small + 2 large partitions, not 40.
    #[test]
    fn cpu_estimate_uses_non_uniform_cost() {
        let params = flat_params();
        let (mut c, mut proc) = ReverbController::new(BLOCK, SR, &params);
        let channel: Vec<f32> = (0..BLOCK * 40).map(|k| 1.0 / (k + 1) as f32).collect();
        c.load_slot(
            0,
            PreparedIr::from_channels(vec![channel.clone(), channel], SR),
        )
        .unwrap();
        c.activate(0);
        run(&mut proc, &[0.0; BLOCK], &[0.0; BLOCK]);
        assert_eq!(proc.cpu_estimate(), (16 + 2) * BLOCK);
    }
}
