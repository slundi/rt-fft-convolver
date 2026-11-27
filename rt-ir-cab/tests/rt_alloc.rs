//! Allocation audit for `CabProcessor::process` across slot activations.
//!
//! Every activation retires the previous convolver of each channel.  The
//! processor must hand it back to the control thread without touching the
//! heap — no `alloc`, no `realloc`, and no `dealloc` (dropping a convolver on
//! the audio thread is as bad as allocating one) — and the memory held by
//! retired convolvers must stay bounded however many activations happen.
//!
//! The counting allocator is gated **per thread** by an "RT section" flag, so
//! only work done inside `process()` is audited while `activate()` (which
//! legitimately allocates) runs unmeasured between blocks.  Byte tracking is
//! thread-local too, so the tests in this binary can run in parallel.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rt_ir_cab::core::PreparedIr;
use rt_ir_cab::{CabController, CabParams, CabProcessor};

thread_local! {
    /// `true` while the current thread is inside a measured `process()` call.
    static RT_SECTION: Cell<bool> = const { Cell::new(false) };
    /// Heap events (alloc / realloc / dealloc) seen inside the RT section.
    static RT_HEAP_EVENTS: Cell<usize> = const { Cell::new(0) };
    /// Net bytes currently allocated by this thread.
    static LIVE_BYTES: Cell<isize> = const { Cell::new(0) };
    /// Gross bytes ever allocated by this thread.
    static GROSS_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn record(delta: isize) {
        // `try_with`: the allocator may run during thread teardown.
        let _ = RT_SECTION.try_with(|section| {
            if section.get() {
                RT_HEAP_EVENTS.with(|events| events.set(events.get() + 1));
            }
        });
        let _ = LIVE_BYTES.try_with(|live| live.set(live.get() + delta));
        if delta > 0 {
            let _ = GROSS_BYTES.try_with(|gross| gross.set(gross.get() + delta.unsigned_abs()));
        }
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::record(-(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record(new_size as isize - layout.size() as isize);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const BLOCK: usize = 64;
const SR: u32 = 48_000;
/// Well past the old `retired` capacity (`num_channels * 4` = 8).
const ACTIVATIONS: usize = 100;
/// Long enough (64 tail partitions) that a leaked convolver is unmistakable.
const IR_LEN: usize = 64 * BLOCK;

/// Decaying-noise-ish IR so every partition holds real data.
fn long_ir(gain: f32) -> PreparedIr {
    let ir = (0..IR_LEN)
        .map(|n| gain * (n as f32 * 0.37).sin() * (-(n as f32) / IR_LEN as f32).exp())
        .collect();
    PreparedIr::from_channels(vec![ir], SR)
}

fn params() -> CabParams {
    CabParams {
        crossfade_ms: 2.0, // 96 samples → each fade spans two blocks
        ..CabParams::default()
    }
}

/// Controller + processor with slots 0/1 loaded and slot 2 left empty.
fn setup() -> (CabController, CabProcessor) {
    let (mut controller, processor) = CabController::new(BLOCK, SR, 2, &params());
    controller.load_slot(0, long_ir(1.0)).unwrap();
    controller.load_slot(1, long_ir(0.5)).unwrap();
    (controller, processor)
}

/// Slot for activation `index`: alternate the two IRs, with an empty
/// (dry) slot every fifth activation.
fn slot_for(index: usize) -> usize {
    if index % 5 == 4 { 2 } else { index % 2 }
}

/// Render one block inside the measured RT section.
fn render_measured(
    processor: &mut CabProcessor,
    input: &[f32],
    out_l: &mut [f32],
    out_r: &mut [f32],
) {
    let ins: [&[f32]; 1] = [input];
    let mut outs: [&mut [f32]; 2] = [out_l, out_r];
    RT_SECTION.with(|section| section.set(true));
    processor.process(&ins, &mut outs);
    RT_SECTION.with(|section| section.set(false));
}

#[test]
fn many_activations_never_touch_the_heap_in_process() {
    let (mut controller, mut processor) = setup();
    let input: Vec<f32> = (0..BLOCK).map(|n| (n as f32 * 0.1).sin()).collect();
    let mut out_l = vec![0.0f32; BLOCK];
    let mut out_r = vec![0.0f32; BLOCK];

    for index in 0..ACTIVATIONS {
        // Alternate faded and instant switches: both retire a convolver.
        let crossfade_ms = if index % 3 == 0 { 0.0 } else { 2.0 };
        processor.apply_params(&CabParams {
            crossfade_ms,
            ..params()
        });
        controller.activate(slot_for(index)); // allocates — off the RT section
        // Host-sized pieces that straddle partition boundaries, so the
        // zero-latency path splits and completes partitions mid-call.
        for len in [BLOCK, 13, BLOCK - 13, 1, 50] {
            let len = len.min(BLOCK);
            render_measured(
                &mut processor,
                &input[..len],
                &mut out_l[..len],
                &mut out_r[..len],
            );
        }
    }

    let events = RT_HEAP_EVENTS.with(Cell::get);
    assert_eq!(
        events, 0,
        "process() touched the heap {events} time(s) across {ACTIVATIONS} activations"
    );
}

#[test]
fn retired_convolvers_do_not_accumulate() {
    let (mut controller, mut processor) = setup();
    let input = vec![0.25f32; BLOCK];
    let mut out_l = vec![0.0f32; BLOCK];
    let mut out_r = vec![0.0f32; BLOCK];

    let mut run = |controller: &mut CabController, processor: &mut CabProcessor, index| {
        controller.activate(index % 2);
        for _ in 0..3 {
            render_measured(processor, &input, &mut out_l, &mut out_r);
        }
    };

    // Warm up until the handoff and crossfaders hold their steady-state set.
    for index in 0..8 {
        run(&mut controller, &mut processor, index);
    }

    // Footprint of one activation's convolvers (gross bytes `build` allocates).
    let gross_before = GROSS_BYTES.with(Cell::get);
    run(&mut controller, &mut processor, 8);
    let per_activation = GROSS_BYTES.with(Cell::get) - gross_before;

    let live_before = LIVE_BYTES.with(Cell::get);
    for index in 9..(9 + ACTIVATIONS) {
        run(&mut controller, &mut processor, index);
    }
    let growth = LIVE_BYTES.with(Cell::get) - live_before;

    // A leak grows by ~`per_activation` per switch (≈ 100× here); a bounded
    // scheme stays within a couple of activations' worth.
    assert!(
        growth < 2 * per_activation as isize,
        "live memory grew by {growth} B over {ACTIVATIONS} activations \
         (one activation ≈ {per_activation} B)"
    );
}
