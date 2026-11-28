//! Allocation audit for `NeuralAmpProcessor` across model activations.
//!
//! The plugin calls `poll_activation()` then `process()` on **every** block.
//! Neither may touch the heap — no `alloc`, no `realloc`, and no `dealloc`:
//! a retired model must be handed back to the control thread, never dropped
//! on the audio thread — however many activations happen and however often
//! the handoff is polled in between.
//!
//! The counting allocator is gated **per thread** by an "RT section" flag, so
//! only the audio-thread calls are audited while `load_slot()` / `activate()`
//! (which legitimately allocate) run unmeasured between blocks.
//!
//! Slot 0 holds a hand-built LSTM, slot 1 a WaveNet loaded from a real
//! `.nam` file, slot 7 stays empty (dry).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

use rt_neural_amp::{NeuralAmpController, NeuralAmpParams, NeuralAmpProcessor, load_model_file};
use rt_neural_core::PreparedModel;
use rt_neural_core::lstm::LstmCell;
use rt_neural_core::prepared::LstmModel;

thread_local! {
    /// `true` while the current thread is inside a measured audio-thread call.
    static RT_SECTION: Cell<bool> = const { Cell::new(false) };
    /// Heap events (alloc / realloc / dealloc) seen inside the RT section.
    static RT_HEAP_EVENTS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn record() {
        // `try_with`: the allocator may run during thread teardown.
        let _ = RT_SECTION.try_with(|section| {
            if section.get() {
                RT_HEAP_EVENTS.with(|events| events.set(events.get() + 1));
            }
        });
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::record();
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const BLOCK: usize = 64;
const SR: u32 = 48_000;
const ACTIVATIONS: usize = 50;
/// Blocks rendered after each activation: the handoff is polled every block.
const BLOCKS_PER_ACTIVATION: usize = 8;

/// Small LSTM with non-zero weights so inference does real work.
fn lstm_model() -> PreparedModel {
    let hidden_size = 8;
    let input_size = 1;
    let weights = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|index| ((index as f32) * 0.618).sin() * 0.1)
            .collect()
    };
    let cell = LstmCell::new(
        weights(4 * hidden_size * input_size),
        weights(4 * hidden_size * hidden_size),
        weights(4 * hidden_size),
        input_size,
        hidden_size,
    )
    .expect("LstmCell::new");
    PreparedModel::Lstm(
        LstmModel::new(vec![cell], weights(hidden_size), 0.0).expect("LstmModel::new"),
    )
}

/// One audio-thread block — poll then render, exactly like the plugin —
/// inside the measured RT section.
fn render_measured(
    processor: &mut NeuralAmpProcessor,
    input: &[f32],
    output: &mut [f32],
    params: &NeuralAmpParams,
) -> Option<usize> {
    RT_SECTION.with(|section| section.set(true));
    let activated = processor.poll_activation();
    processor.process(input, output, params);
    RT_SECTION.with(|section| section.set(false));
    activated
}

#[test]
fn repeated_polls_and_activations_never_touch_the_heap() {
    let params = NeuralAmpParams::default();
    let (mut controller, mut processor) = NeuralAmpController::new(BLOCK, SR, &params);
    let input: Vec<f32> = (0..BLOCK).map(|n| 0.5 * (n as f32 * 0.1).sin()).collect();
    let mut output = vec![0.0f32; BLOCK];

    let wavenet_file = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rt-neural-core/tests/fixtures/tiny_wavenet.nam");
    controller.load_slot(0, lstm_model()).expect("load LSTM");
    controller
        .load_slot(1, load_model_file(&wavenet_file).expect("fixture loads"))
        .expect("load WaveNet");

    for index in 0..ACTIVATIONS {
        // Alternate faded and instant switches: both retire a wrapper.
        processor.set_crossfade_ms(if index % 3 == 0 { 0.0 } else { 0.5 });
        // Off the RT section: activation clones the slot's model for the
        // audio thread; every fourth activation targets the empty slot.
        let slot = if index % 4 == 3 { 7 } else { index % 2 };
        controller.activate(slot).expect("activate");

        for block in 0..BLOCKS_PER_ACTIVATION {
            let activated = render_measured(&mut processor, &input, &mut output, &params);
            let expected = if block == 0 { Some(slot) } else { None };
            assert_eq!(activated, expected, "activation {index}, block {block}");
        }
    }

    let events = RT_HEAP_EVENTS.with(Cell::get);
    assert_eq!(
        events, 0,
        "poll_activation()/process() touched the heap {events} time(s)"
    );
}
