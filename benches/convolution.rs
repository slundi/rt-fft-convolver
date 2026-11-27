//! Criterion benchmark harness for the partitioned-convolution hot path.
//!
//! The frequency-domain multiply-accumulate (complex-MAC) over all IR
//! partitions dominates the per-block cost of [`UniformPartitionEngine`], so
//! this harness measures it two ways:
//!
//! * `partition_process` — the full end-to-end block: overlap-save slide,
//!   forward FFT, FDL push, complex-MAC, inverse FFT.  This is what the audio
//!   render thread actually calls.
//! * `fdl_accumulate` — the complex-MAC in isolation (the step the
//!   split-real/imag storage optimisation targets), so a change to the kernel
//!   is visible without the FFT cost dominating the measurement.
//! * `direct_head` — `DirectConvolver::process`, the zero-latency head of
//!   `HybridConvolver`: one `head_len`-tap dot product per output sample.
//! * `reverb_period` — multi-second reverb IRs, uniform vs non-uniform
//!   partitioning, over one full level-1 period of blocks.
//!
//! Run with `cargo bench`.  The IR / block sizes below mirror a typical guitar
//! cabinet IR (a few thousand taps) processed at common audio block sizes.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rustfft::num_complex::Complex;

use rt_fft_convolver::{
    DirectConvolver, FftHandler, FreqDomainDelayLine, LEVEL_RATIO, NonUniformPartitionEngine,
    SplitSpectrum, StereoConvolver, TrueStereoConvolver, UniformPartitionEngine,
};

/// Deterministic pseudo-random-ish IR tail of `len` taps (a decaying,
/// oscillating signal — no `rand` dependency, and stable across runs).
fn make_ir(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32;
            (t * 0.017).sin() * (-t / (len as f32 * 0.4)).exp()
        })
        .collect()
}

/// A block of `n` deterministic input samples.
fn make_block(n: usize) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.03).sin() * 0.5).collect()
}

/// End-to-end `process()` cost for a range of block sizes at a fixed IR length.
fn bench_partition_process(c: &mut Criterion) {
    const IR_LEN: usize = 8_192; // ~170 ms tail at 48 kHz

    let mut group = c.benchmark_group("partition_process");
    for &block_size in &[64usize, 128, 256, 512] {
        let ir = make_ir(IR_LEN);
        let input = make_block(block_size);
        let mut engine = UniformPartitionEngine::new(&ir, block_size);
        let mut output = vec![0.0f32; block_size];

        group.throughput(Throughput::Elements(block_size as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(block_size),
            &block_size,
            |b, _| {
                b.iter(|| {
                    output.fill(0.0);
                    engine.process(black_box(&input), black_box(&mut output));
                });
            },
        );
    }
    group.finish();
}

/// Isolated complex-MAC (`FreqDomainDelayLine::accumulate`) — the step the
/// split re/im storage optimises — across a range of partition counts.
fn bench_fdl_accumulate(c: &mut Criterion) {
    const BLOCK_SIZE: usize = 256;
    let spectrum_size = BLOCK_SIZE + 1;

    let mut group = c.benchmark_group("fdl_accumulate");
    for &num_partitions in &[8usize, 32, 128] {
        // Prime the FDL with `num_partitions` deterministic spectra.
        let mut fdl = FreqDomainDelayLine::new(num_partitions, spectrum_size);
        for k in 0..num_partitions {
            let spec: Vec<Complex<f32>> = (0..spectrum_size)
                .map(|i| Complex::new((i + k) as f32 * 0.1, (i * 2 + k) as f32 * 0.05))
                .collect();
            fdl.push(&spec);
        }

        // IR partitions in split layout.
        let ir: Vec<SplitSpectrum> = (0..num_partitions)
            .map(|k| {
                let spec: Vec<Complex<f32>> = (0..spectrum_size)
                    .map(|i| Complex::new(0.2 - i as f32 * 0.001, 0.1 + k as f32 * 0.01))
                    .collect();
                SplitSpectrum::from_complex(&spec)
            })
            .collect();

        let mut acc = SplitSpectrum::zeros(spectrum_size);

        group.throughput(Throughput::Elements(
            (num_partitions * spectrum_size) as u64,
        ));
        group.bench_with_input(
            BenchmarkId::from_parameter(num_partitions),
            &num_partitions,
            |b, _| {
                b.iter(|| {
                    acc.fill_zero();
                    fdl.accumulate(black_box(&ir), black_box(&mut acc));
                });
            },
        );
    }
    group.finish();
}

/// Direct-head convolution (`DirectConvolver::process`) — one `head_len`-tap
/// dot product per output sample, the per-sample cost of `HybridConvolver`'s
/// zero-latency head.  At `head_len = 512` (the cab's partition size) this is
/// 512 MACs per sample per channel, so the dot-product kernel dominates.
fn bench_direct_head(c: &mut Criterion) {
    const BLOCK_SIZE: usize = 512;

    let mut group = c.benchmark_group("direct_head");
    for &head_len in &[64usize, 128, 256, 512] {
        let ir = make_ir(head_len);
        let input = make_block(BLOCK_SIZE);
        let mut direct = DirectConvolver::new(&ir);
        let mut output = vec![0.0f32; BLOCK_SIZE];

        group.throughput(Throughput::Elements((BLOCK_SIZE * head_len) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(head_len), &head_len, |b, _| {
            b.iter(|| direct.process(black_box(&input), black_box(&mut output)));
        });
    }
    group.finish();
}

/// Long reverb IR, uniform vs two-level non-uniform partitioning.  Each
/// iteration renders one full level-1 period (`LEVEL_RATIO` blocks), so the
/// non-uniform engine's large-block work is included exactly once.
fn bench_reverb_partitioning(c: &mut Criterion) {
    const BLOCK_SIZE: usize = 512;
    const SAMPLE_RATE: usize = 48_000;

    let mut group = c.benchmark_group("reverb_period");
    for seconds in [2usize, 6] {
        let ir = make_ir(seconds * SAMPLE_RATE);
        let input = make_block(BLOCK_SIZE);
        let mut output = vec![0.0f32; BLOCK_SIZE];
        group.throughput(Throughput::Elements((BLOCK_SIZE * LEVEL_RATIO) as u64));

        let mut uniform = UniformPartitionEngine::new(&ir, BLOCK_SIZE);
        group.bench_with_input(BenchmarkId::new("uniform", seconds), &seconds, |b, _| {
            b.iter(|| {
                for _ in 0..LEVEL_RATIO {
                    uniform.process(black_box(&input), black_box(&mut output));
                }
            });
        });

        let mut non_uniform = NonUniformPartitionEngine::new(&ir, BLOCK_SIZE);
        group.bench_with_input(
            BenchmarkId::new("non_uniform", seconds),
            &seconds,
            |b, _| {
                b.iter(|| {
                    for _ in 0..LEVEL_RATIO {
                        non_uniform.process(black_box(&input), black_box(&mut output));
                    }
                });
            },
        );
    }
    group.finish();
}

/// Off-RT construction cost: what a slot activation pays before the audio
/// thread can switch.  A true-stereo reverb builds four engines whose FFT
/// sizes are identical, so plan sharing shows up here.
fn bench_construction(c: &mut Criterion) {
    const BLOCK_SIZE: usize = 512;

    let mut group = c.benchmark_group("construct");
    let ir = make_ir(2 * 48_000);
    group.bench_function("true_stereo_2s", |b| {
        b.iter(|| TrueStereoConvolver::new(&ir, &ir, &ir, &ir, black_box(BLOCK_SIZE)));
    });
    group.bench_function("fft_handler_16384", |b| {
        b.iter(|| FftHandler::new(black_box(16_384)));
    });
    // A mono IR on a stereo reverb: built once and shared, vs. built twice.
    group.bench_function("stereo_mono_ir_shared_2s", |b| {
        b.iter(|| StereoConvolver::new_mono_ir(&ir, black_box(BLOCK_SIZE)));
    });
    group.bench_function("stereo_mono_ir_separate_2s", |b| {
        b.iter(|| StereoConvolver::new(&ir, &ir, black_box(BLOCK_SIZE)));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_partition_process,
    bench_fdl_accumulate,
    bench_direct_head,
    bench_reverb_partitioning,
    bench_construction
);
criterion_main!(benches);
