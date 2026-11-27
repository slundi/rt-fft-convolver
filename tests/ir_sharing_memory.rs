//! Memory effect of sharing IR spectra between channels.
//!
//! Lives in its own test binary because it installs a counting global
//! allocator.  Counting is per thread and tracks **live** bytes, so the
//! measurement is what a convolver keeps after construction.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rt_fft_convolver::{HybridConvolver, StereoConvolver};

thread_local! {
    /// Net bytes currently allocated by this thread.
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn record(delta: isize) {
        let _ = LIVE.try_with(|live| live.set(live.get() + delta));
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

const BLOCK_SIZE: usize = 512;

/// Live bytes kept by whatever `build` returns.
fn retained<T>(build: impl FnOnce() -> T) -> (isize, T) {
    let before = LIVE.with(Cell::get);
    let built = build();
    (LIVE.with(Cell::get) - before, built)
}

fn reverb_ir(len: usize) -> Vec<f32> {
    (0..len)
        .map(|k| (k as f32 * 0.013).sin() * (-(k as f32) / (len as f32 * 0.3)).exp())
        .collect()
}

/// A mono IR on a stereo reverb stores one copy of the spectra instead of
/// two.  Each channel keeps its own delay line (as large as the spectra),
/// so the total drops from ≈ 4 to ≈ 3 spectrum-sized buffers.
#[test]
fn mono_ir_stereo_reverb_keeps_one_spectrum_copy() {
    let ir = reverb_ir(3 * 48_000);
    // Warm the process-wide FFT plan cache so it is not counted below.
    drop(StereoConvolver::new_mono_ir(&ir, BLOCK_SIZE));

    let (separate, _keep_separate) = retained(|| StereoConvolver::new(&ir, &ir, BLOCK_SIZE));
    let (shared, _keep_shared) = retained(|| StereoConvolver::new_mono_ir(&ir, BLOCK_SIZE));
    assert!(
        (shared as f64) < 0.8 * separate as f64,
        "shared {shared} B vs separate {separate} B"
    );
}

/// Same for the cab's hybrid convolver: the twin keeps state only.
#[test]
fn hybrid_twin_keeps_state_only() {
    let ir = reverb_ir(24_000);
    let (first, original) = retained(|| HybridConvolver::new(&ir, BLOCK_SIZE));
    let (second, _twin) = retained(|| original.share_ir());
    assert!(
        (second as f64) < 0.6 * first as f64,
        "twin {second} B vs original {first} B"
    );
}
