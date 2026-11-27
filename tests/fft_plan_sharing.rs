//! Memory effect of the process-wide FFT plan cache.
//!
//! Lives in its own test binary because it installs a counting global
//! allocator.  Counting is per thread, so the measurement only sees the
//! allocations of the handler being built.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rt_fft_convolver::FftHandler;

thread_local! {
    /// Gross bytes allocated by this thread.
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATED.try_with(|bytes| bytes.set(bytes.get() + layout.size()));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let grown = new_size.saturating_sub(layout.size());
        let _ = ALLOCATED.try_with(|bytes| bytes.set(bytes.get() + grown));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Bytes allocated while building one handler of `size`.
fn bytes_to_build(size: usize) -> (usize, FftHandler) {
    let before = ALLOCATED.with(Cell::get);
    let handler = FftHandler::new(size);
    (ALLOCATED.with(Cell::get) - before, handler)
}

/// The first handler of a size pays for the plans (twiddle tables, inner
/// complex FFT); later ones only allocate their own scratch and input
/// buffers — so a stereo / true-stereo convolver no longer stores 2–4
/// copies of identical tables.
#[test]
fn later_handlers_of_a_size_skip_the_plan_tables() {
    // A size no other test in this binary uses, so the first build really
    // does the planning.
    let size = 24_576;
    let (first, _keep_first) = bytes_to_build(size);
    let (second, _keep_second) = bytes_to_build(size);
    let (third, _keep_third) = bytes_to_build(size);

    // Per-handler buffers: one `size`-sample input copy plus scratch.
    let input_buffer = size * std::mem::size_of::<f32>();
    assert!(second >= input_buffer, "second build: {second} B");
    assert!(
        second * 2 < first,
        "plans not shared: first {first} B, second {second} B"
    );
    assert_eq!(second, third, "every later build costs the same");
}
