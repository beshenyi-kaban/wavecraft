# wavecraft

A pragmatic digital signal processing toolkit for Rust. `wavecraft` aims to
sit between the bare numerics offered by the standard library and the heavy
weight of a full-blown DSP framework. It is deliberately scoped to the
operations that recur over and over again in real-time audio, instrumentation
and offline analysis pipelines.

## What's in the box

| Module       | Purpose                                                          |
|--------------|------------------------------------------------------------------|
| `window`     | Windowing functions (rectangular, Hann, Hamming, Blackman, Kaiser, Bartlett) |
| `fir`        | FIR filter design (windowed sinc) and streaming application      |
| `iir`        | RBJ-cookbook biquads (LP, HP, BP, notch, peaking, shelving) and cascaded SOS |
| `fft`        | Iterative radix-2 Cooley–Tukey FFT plus real-input helpers        |
| `convolve`   | Linear convolution and cross-correlation, in `full`/`same`/`valid` modes |
| `resample`   | Polyphase decimation and interpolation                           |
| `level`      | RMS, peak, dBFS, crest factor, A-weighting                        |

## Design goals

1. **Predictable allocation.** Streaming primitives reuse caller-supplied
   buffers wherever possible; allocation is restricted to the construction
   path.
2. **Numerical hygiene.** Coefficients are computed in double precision and
   only narrowed to `f32` at the very last step (when the user opts in).
3. **No transitive dependencies.** The crate has no runtime dependencies.
   Only the `std` feature gates allocation-friendly conveniences such as
   `Vec` returning helpers.
4. **Documented conventions.** Every module fixes its angle/frequency
   conventions up front; we never silently switch between cycles, radians
   per sample and Hz.

## Quick start

```rust
use wavecraft::{iir::Biquad, level};

// Design a 1 kHz lowpass biquad for a 48 kHz sample rate, Q = 0.707.
let mut filter = Biquad::lowpass(1_000.0, 48_000.0, 0.707).unwrap();

let input = vec![0.0_f64; 1024];
let mut output = vec![0.0_f64; 1024];
filter.process(&input, &mut output);

let dbfs = level::peak_dbfs(&output);
println!("peak after filter: {dbfs:.2} dBFS");
```

## Status

`wavecraft` is used in production to drive a small number of measurement
tools and audio plugins. The public API is considered stable across patch
releases; minor releases may extend modules but will not break existing
signatures without a deprecation cycle.

## License

Apache-2.0
