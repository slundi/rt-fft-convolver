//! The cabinet processing engine, split across the two plugin threads.
//!
//! ```text
//! control thread            lock-free handoff            audio thread
//! ─────────────────         ─────────────────            ─────────────────
//! CabController                 IrHandoff                 CabProcessor
//!   IrSlotBank<PreparedIr>  ── publish(PreparedCab) ──►     SlotCrossfader × 2
//!   build HybridConvolvers                                  Biquad low/high cut
//!   (resample already done)                                 gain · mix · bypass
//! ```
//!
//! - [`CabController`] lives off the audio thread.  It owns the loaded IRs and,
//!   on activation, builds the (allocating) [`HybridConvolver`]s for the slot
//!   and publishes them as a [`PreparedCab`].
//! - [`CabProcessor`] lives on the audio thread.  Each block it polls the
//!   handoff, crossfades to any freshly-built cab, and renders the signal
//!   chain.  It never allocates or frees: the incoming convolvers were built
//!   by the controller, and each retired one is moved back into the payload
//!   slot its replacement came from.  The triple buffer carries it back to the
//!   controller, whose next publishes drop it — never on the audio thread.
//!
//! # Signal chain (per output channel)
//!
//! ```text
//! xg   = in · input_gain                 (dry reference)
//! hp   = low_cut(xg)                      high-pass, pre-convolution
//! wet  = high_cut( convolve(hp) )         cab + low-pass, post-convolution
//! m    = mix · w                          w: 1 = cab active, 0 = empty slot
//! proc = ((1−m)·xg + m·wet) · output_gain
//! out  = (1−b)·proc + b·in                b: 1 = host bypass
//! ```
//!
//! `w` and `b` are [`LinearRamp`]s, so state changes fade instead of cutting:
//! `w` over the slot crossfade time, `b` over [`BYPASS_FADE_MS`].  The
//! continuous controls (`input_gain`, `mix`, `output_gain`) ramp too, over
//! [`PARAM_SMOOTH_MS`], so host automation never steps them.  Settled, an
//! empty / disabled slot passes `in · input_gain · output_gain` — **dry, never
//! silent** — and full bypass copies the input through untouched.  The chain
//! keeps running in both states so its history is never stale.

use std::fs::File;
use std::path::Path;

use rt_fft_convolver::{HybridConvolver, LoadError, normalization_gain};
use rt_ir_plugin_core::{
    BUTTERWORTH_Q, BYPASS_FADE_MS, Biquad, IrConsumer, IrPublisher, IrSlotBank, LinearRamp,
    MidiRouter, PreparedIr, SlotError, SlotEvent, db_to_gain, ir_handoff, ms_to_samples,
};

use crate::params::{CabParams, MAX_IR_DURATION, NUM_SLOTS};

/// Ramp time for gain and mix changes, in milliseconds.  The host hands the
/// plugin one value per block; jumping to it at the block edge is "zipper
/// noise" under automation, so the processor glides there instead.
pub const PARAM_SMOOTH_MS: f32 = 10.0;

/// A slot's IRs built into ready-to-run convolvers, one per output channel.
///
/// Produced off the audio thread by [`CabController`] and handed to
/// [`CabProcessor`] through the lock-free handoff.
pub struct PreparedCab {
    /// One convolver per output channel.  On arrival the processor swaps each
    /// into its crossfader and puts the retired convolver (if any) back in the
    /// same slot, so this `Vec` is never resized or freed on the audio thread.
    channels: Vec<Option<HybridConvolver>>,
    /// `true` when the source slot was empty or disabled → render dry.
    dry: bool,
    /// Source slot index (for the processor's read-only reporting).
    slot: usize,
}

/// Control-thread side: owns the loaded IRs and builds cabs to hand off.
pub struct CabController {
    bank: IrSlotBank<PreparedIr, NUM_SLOTS>,
    slot_enabled: [bool; NUM_SLOTS],
    publisher: IrPublisher<PreparedCab>,
    block_size: usize,
    sample_rate: u32,
    num_channels: usize,
    normalize: bool,
    /// Maps MIDI Program Change / CC to a slot index.
    router: MidiRouter,
}

impl CabController {
    /// Build a controller and its paired [`CabProcessor`].
    ///
    /// - `block_size` — the fixed render block size the convolvers use.
    /// - `sample_rate` — host sample rate (for crossfade-time conversion).
    /// - `num_channels` — number of **output** channels (2 for the cab).
    ///
    /// **Allocates** — call during plugin initialisation, off the audio thread.
    pub fn new(
        block_size: usize,
        sample_rate: u32,
        num_channels: usize,
        params: &CabParams,
    ) -> (Self, CabProcessor) {
        assert!(block_size > 0, "block_size must be > 0");
        assert!(num_channels > 0, "num_channels must be > 0");

        let (publisher, consumer) = ir_handoff::<PreparedCab>();
        let controller = Self {
            bank: IrSlotBank::new(),
            slot_enabled: params.slot_enabled,
            publisher,
            block_size,
            sample_rate,
            num_channels,
            normalize: params.ir_normalize,
            router: MidiRouter::new(NUM_SLOTS),
        };
        let processor = CabProcessor::new(consumer, block_size, sample_rate, num_channels, params);
        (controller, processor)
    }

    /// Store a prepared (resampled) IR in `index`.
    ///
    /// # Errors
    ///
    /// [`SlotError::IndexOutOfRange`] if `index >= NUM_SLOTS`.
    pub fn load_slot(&mut self, index: usize, ir: PreparedIr) -> Result<(), SlotError> {
        self.bank.load(index, ir).map(|_| ())
    }

    /// Load and resample a WAV file into `index` (at the host sample rate).
    ///
    /// Out-of-range indices are ignored.  **Does file I/O and allocates** —
    /// off the audio thread (e.g. a `nice-plug` background task).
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
        let _ = self.load_slot(index, ir); // range already implied by the caller
        Ok(())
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
    /// `None` if empty.  For the editor; **allocates** (off-RT).
    pub fn waveform(
        &self,
        index: usize,
        buckets: usize,
    ) -> Option<rt_ir_plugin_core::WaveformSummary> {
        let ir = self.bank.get(index)?;
        let ch = ir.channel(0)?;
        Some(rt_ir_plugin_core::compute_waveform(ch, buckets))
    }

    /// Empty `index` (does not change what is currently playing).
    ///
    /// # Errors
    ///
    /// [`SlotError::IndexOutOfRange`] if `index >= NUM_SLOTS`.
    pub fn clear_slot(&mut self, index: usize) -> Result<(), SlotError> {
        self.bank.clear(index).map(|_| ())
    }

    /// Enable or disable a slot.  A disabled slot plays dry even when loaded.
    pub fn set_slot_enabled(&mut self, index: usize, enabled: bool) {
        if index < NUM_SLOTS {
            self.slot_enabled[index] = enabled;
        }
    }

    /// Toggle IR normalisation for **subsequently** activated slots.
    pub fn set_normalize(&mut self, normalize: bool) {
        self.normalize = normalize;
    }

    /// Bind (or clear) the MIDI CC used for slot selection.
    pub fn set_midi_cc(&mut self, cc: Option<u8>) {
        self.router.set_cc(cc);
    }

    /// Route a MIDI event to a slot and, if it selects one, activate it.
    ///
    /// Returns the activated slot index, or `None` if the event maps nowhere.
    pub fn handle_midi(&mut self, event: SlotEvent) -> Option<usize> {
        let slot = self.router.route(event)?;
        self.activate(slot);
        Some(slot)
    }

    /// Build the cab for `slot` and publish it to the audio thread.
    ///
    /// An empty or disabled slot publishes a "dry" activation so the audio
    /// thread stops the wet path without silence.  The crossfade *duration* is
    /// applied processor-side (from the cached `crossfade_ms` parameter).
    ///
    /// **Allocates** (builds the convolvers) — off the audio thread.
    pub fn activate(&mut self, slot: usize) {
        let slot = slot.min(NUM_SLOTS - 1);
        let prepared = self.build(slot);
        self.publisher.publish(prepared);
    }

    /// Build a [`PreparedCab`] from the given slot.
    fn build(&self, slot: usize) -> PreparedCab {
        let usable = self.slot_enabled[slot]
            && self
                .bank
                .get(slot)
                .is_some_and(|ir| !ir.is_empty() && ir.num_channels() > 0);

        let mut channels: Vec<Option<HybridConvolver>> = Vec::with_capacity(self.num_channels);
        if usable {
            let ir = self.bank.get(slot).expect("checked usable");
            let ir_channels = ir.num_channels();
            // One gain for every channel, so normalisation keeps the IR's L/R
            // balance.  Computed over the IR channels that reach an output
            // (output c plays IR channel c % ir_channels → channels 0..used).
            let gain = if self.normalize {
                let used = ir_channels.min(self.num_channels);
                normalization_gain((0..used).filter_map(|index| ir.channel(index)))
            } else {
                1.0
            };
            for c in 0..self.num_channels {
                // Mono IR → same response on every output; multi-channel IR →
                // map output channel c onto IR channel c (wrapping).  A
                // wrapped channel reuses the convolver already built for that
                // IR channel: shared coefficients and spectra (no second set
                // of IR FFTs), its own state.
                let conv = match channels.get(c % ir_channels) {
                    Some(Some(built)) if c >= ir_channels => built.share_ir(),
                    _ => {
                        let src = ir
                            .channel(c % ir_channels)
                            .expect("channel index wrapped in range");
                        self.build_convolver(src, gain)
                    }
                };
                channels.push(Some(conv));
            }
            PreparedCab {
                channels,
                dry: false,
                slot,
            }
        } else {
            // Silence convolvers keep block sizes consistent; `dry` tells the
            // processor to ignore them and pass audio through.
            for _ in 0..self.num_channels {
                channels.push(Some(HybridConvolver::new(&[], self.block_size)));
            }
            PreparedCab {
                channels,
                dry: true,
                slot,
            }
        }
    }

    /// Build one channel's convolver, pre-scaling the IR by the slot's shared
    /// normalisation `gain` (`1.0` = normalisation off).
    fn build_convolver(&self, ir: &[f32], gain: f32) -> HybridConvolver {
        if gain == 1.0 {
            return HybridConvolver::new(ir, self.block_size);
        }
        let scaled: Vec<f32> = ir.iter().map(|&x| x * gain).collect();
        HybridConvolver::new(&scaled, self.block_size)
    }
}

/// One output channel's audio-thread state and scratch buffers.
struct CabChannel {
    xfade: rt_ir_plugin_core::SlotCrossfader<HybridConvolver>,
    low_cut: Biquad,
    high_cut: Biquad,
    /// `input · input_gain` (dry reference).
    xg: Vec<f32>,
    /// High-passed input feeding the convolver.
    hp: Vec<f32>,
    /// Convolver output, then high-cut filtered.
    wet: Vec<f32>,
}

impl CabChannel {
    fn new(block_size: usize, sample_rate: u32, params: &CabParams) -> Self {
        Self {
            // Start on a silent convolver; the first activation fades in.
            xfade: rt_ir_plugin_core::SlotCrossfader::new(HybridConvolver::new(&[], block_size)),
            low_cut: Biquad::high_pass(sample_rate, params.low_cut_hz, BUTTERWORTH_Q),
            high_cut: Biquad::low_pass(sample_rate, params.high_cut_hz, BUTTERWORTH_Q),
            xg: vec![0.0; block_size],
            hp: vec![0.0; block_size],
            wet: vec![0.0; block_size],
        }
    }
}

/// Audio-thread side: renders the cab and consumes activations.
pub struct CabProcessor {
    consumer: IrConsumer<PreparedCab>,
    channels: Vec<CabChannel>,
    block_size: usize,
    sample_rate: u32,

    // Audio-thread copies of the global parameters.  Gains and mix ramp
    // over `smooth_samples` towards the latest host value.
    input_gain: LinearRamp,
    output_gain: LinearRamp,
    mix: LinearRamp,
    smooth_samples: usize,
    crossfade_samples: usize,
    /// Cutoffs the biquads are tuned to, so coefficients (`sin`/`cos`) are
    /// only recomputed when a frequency actually moves.
    low_cut_hz: f32,
    high_cut_hz: f32,

    /// Bypass amount: `0` = processed, `1` = input copied through.  Ramps
    /// over [`BYPASS_FADE_MS`] so toggling bypass never clicks.
    bypass: LinearRamp,
    /// Bypass fade length in samples.
    bypass_fade_samples: usize,
    /// Wet-path amount scaling `mix`: `1` = cab active, `0` = empty or
    /// disabled slot (dry).  Ramps over the slot crossfade so switching to
    /// or from an empty slot is a fade, not a cut.
    wet: LinearRamp,

    // Read-only reporting.
    active_slot: usize,
    /// Tail partition count of the active cab (for the CPU meter).
    num_partitions: usize,
}

impl CabProcessor {
    fn new(
        consumer: IrConsumer<PreparedCab>,
        block_size: usize,
        sample_rate: u32,
        num_channels: usize,
        params: &CabParams,
    ) -> Self {
        let channels = (0..num_channels)
            .map(|_| CabChannel::new(block_size, sample_rate, params))
            .collect();
        let mut me = Self {
            consumer,
            channels,
            block_size,
            sample_rate,
            // Start settled on the initial values: no ramp at construction.
            input_gain: LinearRamp::new(db_to_gain(params.input_gain_db)),
            output_gain: LinearRamp::new(db_to_gain(params.output_gain_db)),
            mix: LinearRamp::new(params.mix.clamp(0.0, 1.0)),
            smooth_samples: ms_to_samples(PARAM_SMOOTH_MS, sample_rate),
            crossfade_samples: ms_to_samples(params.crossfade_ms, sample_rate),
            // The channels' biquads were built at these cutoffs.
            low_cut_hz: params.low_cut_hz,
            high_cut_hz: params.high_cut_hz,
            // Start settled in the configured state: no fade at construction.
            bypass: LinearRamp::new(if params.bypass { 1.0 } else { 0.0 }),
            bypass_fade_samples: ms_to_samples(BYPASS_FADE_MS, sample_rate),
            // No cab until the first activation fades one in.
            wet: LinearRamp::new(0.0),
            active_slot: params.current_slot,
            num_partitions: 0,
        };
        me.apply_params(params);
        me
    }

    /// Update the global parameters and per-channel filter cutoffs.
    ///
    /// Meant to be called every block with the latest host values: gains and
    /// mix become ramp targets (an unchanged value leaves a running ramp
    /// alone), and biquad coefficients are recomputed in place
    /// (state-preserving) only when a cutoff differs from the current one.
    /// **Real-time safe** — no allocation.
    pub fn apply_params(&mut self, params: &CabParams) {
        let smooth = self.smooth_samples;
        self.input_gain
            .set_target(db_to_gain(params.input_gain_db), smooth);
        self.output_gain
            .set_target(db_to_gain(params.output_gain_db), smooth);
        self.mix.set_target(params.mix.clamp(0.0, 1.0), smooth);
        let bypass_target = if params.bypass { 1.0 } else { 0.0 };
        self.bypass
            .set_target(bypass_target, self.bypass_fade_samples);
        self.crossfade_samples = ms_to_samples(params.crossfade_ms, self.sample_rate);

        if params.low_cut_hz != self.low_cut_hz {
            self.low_cut_hz = params.low_cut_hz;
            for ch in &mut self.channels {
                ch.low_cut
                    .set_high_pass(self.sample_rate, self.low_cut_hz, BUTTERWORTH_Q);
            }
        }
        if params.high_cut_hz != self.high_cut_hz {
            self.high_cut_hz = params.high_cut_hz;
            for ch in &mut self.channels {
                ch.high_cut
                    .set_low_pass(self.sample_rate, self.high_cut_hz, BUTTERWORTH_Q);
            }
        }
    }

    /// Partition size of the convolvers, and the longest block
    /// [`process`](Self::process) accepts in one call.
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of output channels the processor renders.
    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Slot index the processor is currently rendering.
    #[inline]
    pub fn active_slot(&self) -> usize {
        self.active_slot
    }

    /// Whether any channel is mid-crossfade.
    #[inline]
    pub fn is_crossfading(&self) -> bool {
        self.channels.iter().any(|c| c.xfade.is_fading())
    }

    /// Rough CPU-load proxy: tail partitions × block size (roadmap CPU meter).
    #[inline]
    pub fn cpu_estimate(&self) -> usize {
        self.num_partitions * self.block_size
    }

    /// Render one block.
    ///
    /// - `inputs` — one slice per input channel (mono = 1, stereo = 2).
    /// - `outputs` — one mutable slice per output channel.
    ///
    /// Every slice must share one length of **at most** `block_size`; it may
    /// change from call to call.  The convolvers split it at partition
    /// boundaries internally, so the output has **zero latency**.
    ///
    /// The whole chain runs on every call — also while bypassed or on an
    /// empty slot — so convolver and filter state always describe the recent
    /// input: un-bypassing or loading a slot never replays a stale tail.
    /// Bypass and empty-slot changes are gain ramps, never hard cuts.
    ///
    /// **Real-time safe** — no allocation, no locking.
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
        debug_assert!(!inputs.is_empty(), "need at least one input channel");

        // Consume a freshly-built cab if one arrived since the last block.
        self.poll_activation();

        let n = outputs
            .iter()
            .map(|out| out.len())
            .chain(inputs.iter().map(|input| input.len()))
            .min()
            .unwrap_or(0);
        debug_assert!(n <= self.block_size, "block exceeds block_size");
        let n = n.min(self.block_size);

        for (c, out) in outputs.iter_mut().enumerate() {
            let out = &mut out[..n];
            // Mono input feeds every output; stereo input maps 1:1.
            let input = &inputs[c.min(inputs.len() - 1)][..n];

            let ch = &mut self.channels[c];
            let (xg, hp, wet) = (&mut ch.xg[..n], &mut ch.hp[..n], &mut ch.wet[..n]);

            // Every channel replays the same ramp trajectories from copies;
            // the processor's ramps advance once, after the loop.
            let mut input_gain = self.input_gain;
            let (mut mix_ramp, mut output_gain) = (self.mix, self.output_gain);
            let (mut bypass_ramp, mut wet_ramp) = (self.bypass, self.wet);

            // Input trim → dry reference.
            for (x, &i) in xg.iter_mut().zip(input.iter()) {
                *x = i * input_gain.next_value();
            }

            // hp = low-cut(dry); wet = high-cut(convolve(hp)).
            hp.copy_from_slice(xg);
            ch.low_cut.process_block(hp);
            ch.xfade.process(hp, wet);
            ch.high_cut.process_block(wet);

            for (((o, &dry), &wet), &raw) in
                out.iter_mut().zip(xg.iter()).zip(wet.iter()).zip(input)
            {
                // Dry/wet blend (mix scaled by the slot's wet amount), then
                // output trim, then the bypass blend.  At settled ramp ends
                // the `0·x` terms vanish, so a dry slot is exactly `xg·og` and
                // full bypass is exactly the input.
                let wet_mix = mix_ramp.next_value() * wet_ramp.next_value();
                let processed = ((1.0 - wet_mix) * dry + wet_mix * wet) * output_gain.next_value();
                let bypass = bypass_ramp.next_value();
                *o = (1.0 - bypass) * processed + bypass * raw;
            }
        }
        for ramp in [
            &mut self.input_gain,
            &mut self.mix,
            &mut self.output_gain,
            &mut self.bypass,
            &mut self.wet,
        ] {
            ramp.advance(n);
        }
    }

    /// Pull a new [`PreparedCab`] from the handoff (if any) and crossfade to it.
    ///
    /// Each retired convolver is swapped back into the payload slot its
    /// replacement came from.  The payload stays in the handoff, which
    /// recycles it to the controller: its next publishes overwrite — and
    /// drop — it there.  So nothing is pushed, freed, or accumulated here,
    /// and at most a couple of retired cabs are alive at any time.
    fn poll_activation(&mut self) {
        let (payload, changed) = self.consumer.poll_changed();
        let Some(prepared) = payload.filter(|_| changed) else {
            return;
        };

        self.active_slot = prepared.slot;
        // Report the incoming cab's tail size before the convolvers move.
        self.num_partitions = prepared
            .channels
            .first()
            .and_then(Option::as_ref)
            .map_or(0, HybridConvolver::num_partitions);

        let cross = self.crossfade_samples;
        for (slot, ch) in prepared.channels.iter_mut().zip(self.channels.iter_mut()) {
            if let Some(conv) = slot.take() {
                *slot = ch.xfade.start_fade(conv, cross);
            }
        }
        // A dry payload carries silent convolvers, so the crossfader fades the
        // old IR out; the wet amount ramps over the same span so the output
        // lands on the dry signal (an empty slot never goes silent).
        let wet_target = if prepared.dry { 0.0 } else { 1.0 };
        self.wet.set_target(wet_target, cross);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 64;
    const SR: u32 = 48_000;

    /// A cab IR that is a scaled unit impulse: convolving with it just scales
    /// the input by `gain` (a clean way to assert the signal chain).
    fn impulse_ir(gain: f32) -> PreparedIr {
        let mut ir = vec![0.0f32; BLOCK];
        ir[0] = gain;
        PreparedIr::from_channels(vec![ir], SR)
    }

    /// Neutral params: no EQ effect, unity gains, instant switch, full wet.
    fn flat_params() -> CabParams {
        CabParams {
            crossfade_ms: 0.0, // instant switch → deterministic single block
            low_cut_hz: 20.0,
            high_cut_hz: 20_000.0,
            ..CabParams::default()
        }
    }

    fn run_block(proc: &mut CabProcessor, input: &[f32]) -> Vec<f32> {
        let mut out_l = vec![0.0f32; BLOCK];
        let mut out_r = vec![0.0f32; BLOCK];
        {
            let ins: [&[f32]; 1] = [input];
            let mut outs: [&mut [f32]; 2] = [&mut out_l, &mut out_r];
            proc.process(&ins, &mut outs);
        }
        out_l
    }

    /// A missing file surfaces as `LoadError::Io` and leaves the slot empty.
    #[test]
    fn load_slot_from_missing_path_is_io_error() {
        let (mut controller, _proc) = CabController::new(BLOCK, SR, 2, &flat_params());
        let missing = std::env::temp_dir().join("rt-ir-cab-definitely-missing.wav");
        let err = controller.load_slot_from_path(0, &missing).unwrap_err();
        assert!(matches!(err, LoadError::Io(_)), "got {err:?}");
        assert!(!controller.is_loaded(0));
    }

    /// A file longer than [`MAX_IR_DURATION`] (here a header declaring 11 s,
    /// with no sample data behind it) is refused and leaves the slot empty.
    #[test]
    fn load_slot_from_path_rejects_overlong_ir() {
        let (mut controller, _proc) = CabController::new(BLOCK, SR, 2, &flat_params());
        let declared_frames = 11 * SR;
        let path =
            std::env::temp_dir().join(format!("rt-ir-cab-overlong-{}.wav", std::process::id()));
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
    fn empty_slot_passes_dry_not_silent() {
        let params = flat_params();
        let (_controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);

        // No slot ever loaded/activated → wet path disabled → dry passthrough.
        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;
        input[1] = -0.25;
        let out = run_block(&mut proc, &input);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], -0.25);
    }

    #[test]
    fn bypass_copies_input_untouched() {
        let params = CabParams {
            bypass: true,
            input_gain_db: 12.0, // would change the signal if not bypassed
            ..flat_params()
        };
        let (_controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        let mut input = vec![0.0f32; BLOCK];
        input[3] = 0.8;
        let out = run_block(&mut proc, &input);
        assert_eq!(out[3], 0.8);
    }

    #[test]
    fn wet_output_scales_linearly_with_ir_gain() {
        // Two setups identical but for IR gain (×1 vs ×2).  The whole chain is
        // linear, so the louder cab's output must be exactly 2× the other's,
        // sample-for-sample — independent of the (always-on) EQ filters.  This
        // is the robust way to prove the wet convolution path really runs and
        // the IR gain propagates.
        let params = flat_params();

        let (mut c1, mut p1) = CabController::new(BLOCK, SR, 2, &params);
        c1.load_slot(0, impulse_ir(1.0)).unwrap();
        c1.activate(0);

        let (mut c2, mut p2) = CabController::new(BLOCK, SR, 2, &params);
        c2.load_slot(0, impulse_ir(2.0)).unwrap();
        c2.activate(0);

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;
        let a = run_block(&mut p1, &input);
        let b = run_block(&mut p2, &input);

        assert_eq!(p1.active_slot(), 0);
        // Output is non-trivial (the wet path actually produced signal).
        assert!(a.iter().any(|&s| s.abs() > 1e-4), "wet output was silent");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((y - 2.0 * x).abs() < 1e-4, "sample {i}: {y} != 2·{x}");
        }
    }

    #[test]
    fn mix_zero_is_fully_dry() {
        let params = CabParams {
            mix: 0.0,
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(10.0)).unwrap(); // loud cab
        controller.activate(0);

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.3;
        let out = run_block(&mut proc, &input);
        // mix = 0 → wet ignored → pure dry (== input at unity gain).
        assert!((out[0] - 0.3).abs() < 1e-4, "out[0] = {}", out[0]);
    }

    #[test]
    fn output_gain_scales_dry_passthrough() {
        let params = CabParams {
            output_gain_db: 6.0206, // ×2
            ..flat_params()
        };
        let (_controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.25;
        let out = run_block(&mut proc, &input);
        assert!((out[0] - 0.5).abs() < 1e-3, "out[0] = {}", out[0]);
    }

    #[test]
    fn disabled_slot_plays_dry_even_when_loaded() {
        let params = flat_params();
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(4.0)).unwrap();
        controller.set_slot_enabled(0, false);
        controller.activate(0);

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;
        let out = run_block(&mut proc, &input);
        // Disabled → dry, so the loud cab is not applied.
        assert!((out[0] - 0.5).abs() < 1e-4, "out[0] = {}", out[0]);
    }

    #[test]
    fn midi_program_change_switches_slot() {
        let params = flat_params();
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(2, impulse_ir(1.0)).unwrap();

        let slot = controller.handle_midi(SlotEvent::ProgramChange(2));
        assert_eq!(slot, Some(2));

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;
        let _ = run_block(&mut proc, &input);
        assert_eq!(proc.active_slot(), 2);
    }

    #[test]
    fn stereo_ir_maps_channels_independently() {
        let params = flat_params();
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        // 2-channel IR: left scales ×1, right scales ×3.
        let mut l = vec![0.0f32; BLOCK];
        l[0] = 1.0;
        let mut r = vec![0.0f32; BLOCK];
        r[0] = 3.0;
        controller
            .load_slot(0, PreparedIr::from_channels(vec![l, r], SR))
            .unwrap();
        controller.activate(0);

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;
        let mut out_l = vec![0.0f32; BLOCK];
        let mut out_r = vec![0.0f32; BLOCK];
        {
            let ins: [&[f32]; 1] = [&input];
            let mut outs: [&mut [f32]; 2] = [&mut out_l, &mut out_r];
            proc.process(&ins, &mut outs);
        }
        // Same input + same filters on both channels, IRs differ by ×3, so the
        // right output is 3× the left sample-for-sample.
        assert!(out_l.iter().any(|&s| s.abs() > 1e-4), "left was silent");
        for (i, (&l, &r)) in out_l.iter().zip(out_r.iter()).enumerate() {
            assert!((r - 3.0 * l).abs() < 1e-4, "sample {i}: R {r} != 3·L {l}");
        }
    }

    /// A retired convolver goes back into the handoff payload (to
    /// be dropped by the controller), not into a growing processor-side list.
    #[test]
    fn crossfade_switch_returns_retired_convolver_through_handoff() {
        let params = CabParams {
            crossfade_ms: 5.0, // real fade so both engines coexist
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(1.0)).unwrap();
        controller.load_slot(1, impulse_ir(2.0)).unwrap();

        let mut input = vec![0.0f32; BLOCK];
        input[0] = 0.5;

        // First activation: the crossfaders' `back` was empty, so nothing is
        // retired and the payload slots are left empty.
        controller.activate(0);
        let _ = run_block(&mut proc, &input);
        let payload = proc.consumer.current().expect("payload");
        assert!(payload.channels.iter().all(Option::is_none));

        // Second activation mid-fade: queued behind the running fade, which is
        // never cut, so nothing is retired yet.
        controller.activate(1);
        let _ = run_block(&mut proc, &input);
        assert!(proc.is_crossfading());
        assert_eq!(proc.active_slot(), 1);
        assert!(proc.channels.iter().all(|ch| ch.xfade.has_pending()));
        let payload = proc.consumer.current().expect("payload");
        assert!(payload.channels.iter().all(Option::is_none));

        // The first fade ends and the queued one starts, parking the initial
        // silent convolver.  The next activation hands it back in every
        // channel's slot.
        while proc.channels[0].xfade.has_pending() {
            let _ = run_block(&mut proc, &input);
        }
        assert!(proc.is_crossfading());
        controller.activate(0);
        let _ = run_block(&mut proc, &input);
        let payload = proc.consumer.current().expect("payload");
        assert_eq!(payload.channels.len(), 2);
        assert!(payload.channels.iter().all(Option::is_some));
    }

    /// Program Changes faster than the crossfade never jump: each switch
    /// waits for the running fade, so the output stays as smooth as the tone.
    #[test]
    fn rapid_slot_switches_are_click_free() {
        let params = CabParams {
            crossfade_ms: 5.0, // 240 samples ≈ 3.75 blocks
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(2.0)).unwrap();
        controller.load_slot(1, impulse_ir(-2.0)).unwrap();
        controller.activate(0);

        let input = tone(BLOCK * 40);
        let output = render(&mut proc, &input, |index, _| {
            // Flip slots every two blocks, i.e. twice per crossfade.
            if (SWITCH_BLOCK..SWITCH_BLOCK + 12).contains(&index) && index % 2 == 0 {
                controller.activate((index / 2) % 2);
            }
        });

        // A collapsed fade between ×2 and ×−2 at the tone crest jumps ≈ 2.
        let step = max_step(&output, BLOCK * 6);
        assert!(step < 0.1, "slot-switch click: max step {step}");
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
    /// at most ≈ 2π·100/48000 ≈ 0.013 per sample (×2 through the IR).
    fn max_step(signal: &[f32], start: usize) -> f32 {
        signal[start..]
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .fold(0.0, f32::max)
    }

    /// Render `blocks` blocks of `input`, calling `before_block` first.
    fn render(
        proc: &mut CabProcessor,
        input: &[f32],
        mut before_block: impl FnMut(usize, &mut CabProcessor),
    ) -> Vec<f32> {
        let mut output = Vec::with_capacity(input.len());
        for (index, block) in input.chunks(BLOCK).enumerate() {
            before_block(index, proc);
            output.extend_from_slice(&run_block(proc, block));
        }
        output
    }

    /// Toggling bypass fades over a few ms instead of jumping, and once the
    /// fade has settled the output is the input, bit for bit.
    #[test]
    fn bypass_toggle_is_click_free_and_exact_once_settled() {
        let params = flat_params();
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(2.0)).unwrap();
        controller.activate(0);

        let input = tone(BLOCK * 30);
        let output = render(&mut proc, &input, |index, proc| {
            if index == SWITCH_BLOCK {
                proc.apply_params(&CabParams {
                    bypass: true,
                    ..flat_params()
                });
            }
        });

        let step = max_step(&output, BLOCK);
        assert!(step < 0.04, "bypass click: max step {step}");
        let tail = BLOCK * 29..;
        assert!(
            output[tail.clone()] == input[tail],
            "settled bypass not exact"
        );
    }

    /// The convolver keeps running while bypassed, so leaving bypass resumes
    /// exactly where a never-bypassed cab would be — no stale tail from
    /// before the bypass.
    #[test]
    fn leaving_bypass_resumes_without_stale_tail() {
        let params = flat_params();
        let ir: Vec<f32> = (0..BLOCK * 6)
            .map(|k| 0.97f32.powi(k as i32) * if k % 3 == 0 { 1.0 } else { -0.4 })
            .collect();
        let build = || {
            let (mut controller, proc) = CabController::new(BLOCK, SR, 2, &params);
            controller
                .load_slot(0, PreparedIr::from_channels(vec![ir.clone()], SR))
                .unwrap();
            controller.activate(0);
            (controller, proc)
        };
        let input: Vec<f32> = (0..BLOCK * 40)
            .map(|n| ((n * 7919) % 101) as f32 / 101.0 - 0.5)
            .collect();

        let (_c1, mut reference) = build();
        let expected = render(&mut reference, &input, |_, _| {});

        let (_c2, mut toggled) = build();
        let got = render(&mut toggled, &input, |index, proc| {
            let bypass = (5..15).contains(&index);
            proc.apply_params(&CabParams {
                bypass,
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

    /// Switching from an IR to an empty slot crossfades to the dry signal
    /// instead of cutting the wet path at the start of the fade.
    #[test]
    fn switch_to_empty_slot_fades_to_dry() {
        let params = CabParams {
            crossfade_ms: 5.0, // 240 samples
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, impulse_ir(2.0)).unwrap();
        controller.activate(0);

        let input = tone(BLOCK * 30);
        let output = render(&mut proc, &input, |index, _| {
            if index == SWITCH_BLOCK {
                controller.activate(1); // empty slot → dry
            }
        });

        let step = max_step(&output, BLOCK * 6);
        assert!(step < 0.04, "empty-slot click: max step {step}");
        // Settled: pure dry passthrough at unity gains.
        let tail = BLOCK * 29..;
        assert!(output[tail.clone()] == input[tail], "empty slot not dry");
    }

    /// Render a dry-slot tone whose params switch from `flat_params()` to
    /// `after` at `SWITCH_BLOCK`, re-applying them every block like the host.
    fn render_param_switch(after: CabParams, load_ir: bool) -> (Vec<f32>, Vec<f32>) {
        let params = flat_params();
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        if load_ir {
            controller.load_slot(0, impulse_ir(2.0)).unwrap();
            controller.activate(0);
        }
        let input = tone(BLOCK * 30);
        let output = render(&mut proc, &input, |index, proc| {
            proc.apply_params(if index >= SWITCH_BLOCK {
                &after
            } else {
                &params
            });
        });
        (input, output)
    }

    /// A +12 dB output-gain jump glides over `PARAM_SMOOTH_MS` instead of
    /// stepping at the block edge, then lands exactly on the new gain.
    #[test]
    fn output_gain_change_is_smoothed() {
        let after = CabParams {
            output_gain_db: 12.0,
            ..flat_params()
        };
        let (input, output) = render_param_switch(after, false);

        // Unsmoothed, the crest would jump by 0.5·(3.98 − 1) ≈ 1.5.
        let step = max_step(&output, BLOCK);
        assert!(step < 0.04, "output-gain zipper: max step {step}");
        let gain = db_to_gain(12.0);
        let tail = BLOCK * 29..;
        for (got, &raw) in output[tail.clone()].iter().zip(&input[tail]) {
            assert_eq!(*got, raw * gain);
        }
    }

    /// The input trim ramps too (it feeds both the dry reference and the
    /// convolver), and settles on the exact target.
    #[test]
    fn input_gain_change_is_smoothed() {
        let after = CabParams {
            input_gain_db: 12.0,
            ..flat_params()
        };
        let (input, output) = render_param_switch(after, false);

        let step = max_step(&output, BLOCK);
        assert!(step < 0.04, "input-gain zipper: max step {step}");
        let gain = db_to_gain(12.0);
        let tail = BLOCK * 29..;
        for (got, &raw) in output[tail.clone()].iter().zip(&input[tail]) {
            assert_eq!(*got, raw * gain);
        }
    }

    /// Pulling mix from fully wet (cab ×2) to fully dry is a fade.
    #[test]
    fn mix_change_is_smoothed() {
        let after = CabParams {
            mix: 0.0,
            ..flat_params()
        };
        let (input, output) = render_param_switch(after, true);

        // Unsmoothed, the crest would drop from ≈ 1.0 to 0.5 in one sample.
        let step = max_step(&output, BLOCK * 6);
        assert!(step < 0.04, "mix zipper: max step {step}");
        let tail = BLOCK * 29..;
        assert!(output[tail.clone()] == input[tail], "mix 0 not dry");
    }

    /// The smoothing ramp is the documented length: halfway through it the
    /// gain is halfway between the two values.
    #[test]
    fn gain_ramp_spans_param_smooth_time() {
        let params = flat_params();
        let (_controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        let ramp = ms_to_samples(PARAM_SMOOTH_MS, SR);
        let target = db_to_gain(6.0);
        proc.apply_params(&CabParams {
            output_gain_db: 6.0,
            ..params
        });

        // Whole blocks only: `render` emits `BLOCK` samples per chunk.
        let length = ramp.div_ceil(BLOCK) * BLOCK + BLOCK;
        let output = render(&mut proc, &vec![1.0f32; length], |_, _| {});
        let expected_mid = 1.0 + (target - 1.0) * 0.5;
        assert!((output[ramp / 2] - expected_mid).abs() < 1e-4);
        assert!(output[..ramp].iter().all(|&s| s < target));
        assert!(output[ramp..].iter().all(|&s| s == target));
    }

    /// Cutoffs are cached to skip redundant coefficient updates; a real
    /// change must still retune both filters.
    #[test]
    fn cutoff_change_retunes_filters() {
        let tuned = CabParams {
            low_cut_hz: 400.0,
            high_cut_hz: 3_000.0,
            ..flat_params()
        };
        let build = |params: &CabParams| {
            let (mut controller, proc) = CabController::new(BLOCK, SR, 2, params);
            controller.load_slot(0, impulse_ir(1.0)).unwrap();
            controller.activate(0);
            (controller, proc)
        };
        let input: Vec<f32> = (0..BLOCK * 8)
            .map(|n| ((n * 7919) % 101) as f32 / 101.0 - 0.5)
            .collect();

        let (_c1, mut reference) = build(&tuned);
        let expected = render(&mut reference, &input, |_, _| {});

        let (_c2, mut retuned) = build(&flat_params());
        retuned.apply_params(&tuned);
        let got = render(&mut retuned, &input, |_, proc| proc.apply_params(&tuned));

        assert!(got == expected, "cutoff change not applied");
    }

    // ── IR normalisation ─────────────────────────────────────────────────────

    /// One IR channel: a unit impulse scaled by `gain`.
    fn impulse_channel(gain: f32) -> Vec<f32> {
        let mut ir = vec![0.0f32; BLOCK];
        ir[0] = gain;
        ir
    }

    /// Render four blocks of a fixed broadband input through slot 0 holding
    /// `ir`, returning both output channels.
    fn render_normalized(ir: PreparedIr, normalize: bool) -> (Vec<f32>, Vec<f32>) {
        let params = CabParams {
            ir_normalize: normalize,
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        controller.load_slot(0, ir).unwrap();
        controller.activate(0);
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for block in 0..4 {
            let input: Vec<f32> = (0..BLOCK)
                .map(|n| (((block * BLOCK + n) * 7919) % 101) as f32 / 101.0 - 0.5)
                .collect();
            let mut out_l = vec![0.0f32; BLOCK];
            let mut out_r = vec![0.0f32; BLOCK];
            let ins: [&[f32]; 1] = [&input];
            let mut outs: [&mut [f32]; 2] = [&mut out_l, &mut out_r];
            proc.process(&ins, &mut outs);
            left.extend_from_slice(&out_l);
            right.extend_from_slice(&out_r);
        }
        (left, right)
    }

    /// Normalising a stereo IR keeps its L/R balance: a right channel 3×
    /// louder than the left stays 3× louder.  Per-channel normalisation
    /// flattened both to unity.
    #[test]
    fn normalization_keeps_stereo_balance() {
        let ir = PreparedIr::from_channels(vec![impulse_channel(1.0), impulse_channel(3.0)], SR);
        let (left, right) = render_normalized(ir, true);
        assert!(left.iter().any(|&s| s.abs() > 1e-4), "left was silent");
        for (index, (&l, &r)) in left.iter().zip(&right).enumerate() {
            assert!(
                (r - 3.0 * l).abs() < 1e-4,
                "sample {index}: R {r} != 3·L {l}"
            );
        }
    }

    /// Both channels get the one shared gain `1/sqrt(mean energy)` — here
    /// `1/√((1² + 3²)/2) = 1/√5` — relative to the un-normalised render.
    #[test]
    fn normalization_applies_one_mean_energy_gain() {
        let make =
            || PreparedIr::from_channels(vec![impulse_channel(1.0), impulse_channel(3.0)], SR);
        let (raw_left, raw_right) = render_normalized(make(), false);
        let (left, right) = render_normalized(make(), true);
        let gain = 1.0 / 5.0f32.sqrt();
        for (raw, normalized) in [(&raw_left, &left), (&raw_right, &right)] {
            for (index, (&r, &n)) in raw.iter().zip(normalized.iter()).enumerate() {
                assert!(
                    (n - gain * r).abs() < 1e-4,
                    "sample {index}: {n} != {gain}·{r}"
                );
            }
        }
    }

    /// A mono IR keeps the mono gain `1/‖ir‖₂` on both outputs: a ×4
    /// impulse normalises to the same output as a ×1 impulse un-normalised.
    #[test]
    fn mono_ir_normalization_is_unchanged() {
        let (loud_l, loud_r) = render_normalized(
            PreparedIr::from_channels(vec![impulse_channel(4.0)], SR),
            true,
        );
        let (unit_l, unit_r) = render_normalized(
            PreparedIr::from_channels(vec![impulse_channel(1.0)], SR),
            false,
        );
        for (got, want) in [(&loud_l, &unit_l), (&loud_r, &unit_r)] {
            for (index, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!((g - w).abs() < 1e-5, "sample {index}: {g} != {w}");
            }
        }
    }

    /// A stereo IR whose channels are identical normalises exactly like the
    /// mono IR (mean, not summed, channel energy).
    #[test]
    fn identical_stereo_channels_normalize_like_mono() {
        let channel: Vec<f32> = (0..BLOCK * 2).map(|k| 0.8f32.powi(k as i32)).collect();
        let (mono_l, _) =
            render_normalized(PreparedIr::from_channels(vec![channel.clone()], SR), true);
        let (stereo_l, stereo_r) = render_normalized(
            PreparedIr::from_channels(vec![channel.clone(), channel], SR),
            true,
        );
        for (index, ((&m, &l), &r)) in mono_l.iter().zip(&stereo_l).zip(&stereo_r).enumerate() {
            assert!(
                (m - l).abs() < 1e-5 && (m - r).abs() < 1e-5,
                "sample {index}"
            );
        }
    }

    // ── Shared IR data ───────────────────────────────────────────────────────

    /// The two convolvers of an activation, unwrapped.
    fn built_pair(controller: &CabController, slot: usize) -> (HybridConvolver, HybridConvolver) {
        let mut channels = controller.build(slot).channels.into_iter().flatten();
        (channels.next().unwrap(), channels.next().unwrap())
    }

    /// A mono IR on the stereo output is transformed once: both channels
    /// share its coefficients and spectra.  A stereo IR keeps two sets.
    #[test]
    fn mono_ir_channels_share_one_ir() {
        let (mut controller, _proc) = CabController::new(BLOCK, SR, 2, &flat_params());
        let long: Vec<f32> = (0..BLOCK * 8).map(|k| 1.0 / (k + 1) as f32).collect();
        controller
            .load_slot(0, PreparedIr::from_channels(vec![long.clone()], SR))
            .unwrap();
        controller
            .load_slot(1, PreparedIr::from_channels(vec![long.clone(), long], SR))
            .unwrap();

        let (left, right) = built_pair(&controller, 0);
        assert!(left.shares_ir_with(&right), "mono IR built twice");
        let (left, right) = built_pair(&controller, 1);
        assert!(!left.shares_ir_with(&right), "stereo IR channels merged");
    }

    /// Sharing changes nothing audible: with normalisation on, a mono IR
    /// gives identical left and right outputs, as before.
    #[test]
    fn shared_mono_ir_renders_identically_on_both_channels() {
        let params = CabParams {
            ir_normalize: true,
            ..flat_params()
        };
        let (mut controller, mut proc) = CabController::new(BLOCK, SR, 2, &params);
        let ir: Vec<f32> = (0..BLOCK * 3).map(|k| 0.9f32.powi(k as i32)).collect();
        controller
            .load_slot(0, PreparedIr::from_channels(vec![ir], SR))
            .unwrap();
        controller.activate(0);

        let input: Vec<f32> = (0..BLOCK).map(|n| (n as f32 * 0.2).sin()).collect();
        for _ in 0..6 {
            let mut out_l = vec![0.0f32; BLOCK];
            let mut out_r = vec![0.0f32; BLOCK];
            let ins: [&[f32]; 1] = [&input];
            let mut outs: [&mut [f32]; 2] = [&mut out_l, &mut out_r];
            proc.process(&ins, &mut outs);
            assert_eq!(out_l, out_r);
        }
    }
}
