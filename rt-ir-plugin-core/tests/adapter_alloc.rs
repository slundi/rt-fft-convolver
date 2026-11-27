//! Zero-allocation audit for the shared host-buffer adapters.
//!
//! Own test binary: installs a counting global allocator, gated per thread to
//! the measured `process_buffer` calls, counting allocations **and** frees.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rt_ir_plugin_core::{BlockProcessor, BufferedBlockAdapter, DirectBlockAdapter};

thread_local! {
    static MEASURING: Cell<bool> = const { Cell::new(false) };
    static HEAP_EVENTS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn record() {
        let _ = MEASURING.try_with(|measuring| {
            if measuring.get() {
                HEAP_EVENTS.with(|events| events.set(events.get() + 1));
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

/// Allocation-free test processor: a gain per output channel.
struct Gain {
    block_size: usize,
    outputs: usize,
}

impl BlockProcessor for Gain {
    type Params = f32;

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn num_outputs(&self) -> usize {
        self.outputs
    }

    fn process_block(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]], gain: &f32) {
        for (index, output) in outputs.iter_mut().enumerate() {
            let input = inputs[index.min(inputs.len() - 1)];
            for (sample, &value) in output.iter_mut().zip(input) {
                *sample = value * gain;
            }
        }
    }
}

/// Uneven host buffers: shorter, equal to and longer than the block, so both
/// adapters split, stage, drain and render across block boundaries.
const CHUNKS: [usize; 6] = [1, 7, 64, 100, 33, 256];

fn measure(mut process: impl FnMut(&mut [&mut [f32]])) -> usize {
    let mut left = vec![0.5f32; 256];
    let mut right = vec![-0.5f32; 256];
    HEAP_EVENTS.with(|events| events.set(0));
    for _ in 0..20 {
        for chunk in CHUNKS {
            let mut channels: [&mut [f32]; 2] = [&mut left[..chunk], &mut right[..chunk]];
            MEASURING.with(|measuring| measuring.set(true));
            process(&mut channels);
            MEASURING.with(|measuring| measuring.set(false));
        }
    }
    HEAP_EVENTS.with(Cell::get)
}

#[test]
fn direct_adapter_never_touches_the_heap() {
    let mut adapter = DirectBlockAdapter::new(
        Gain {
            block_size: 64,
            outputs: 2,
        },
        2,
    );
    let events = measure(|channels| adapter.process_buffer(channels, &0.9));
    assert_eq!(
        events, 0,
        "DirectBlockAdapter touched the heap {events} time(s)"
    );
}

#[test]
fn buffered_adapter_never_touches_the_heap() {
    let mut adapter = BufferedBlockAdapter::new(
        Gain {
            block_size: 64,
            outputs: 2,
        },
        2,
    );
    let events = measure(|channels| adapter.process_buffer(channels, &0.9));
    assert_eq!(
        events, 0,
        "BufferedBlockAdapter touched the heap {events} time(s)"
    );
}
