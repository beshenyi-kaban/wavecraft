//! Smoke tests covering the most heavily used entry points.
//!
//! The goal of this file is not to exhaustively characterise the
//! numerical behaviour of every function — it is to flag obvious
//! regressions when refactoring. Property-based and reference-comparison
//! tests live alongside the production code that owns them.

use wavecraft::convolve::{self, Mode};
use wavecraft::fft;
use wavecraft::fir;
use wavecraft::iir::Biquad;
use wavecraft::level;
use wavecraft::window;
use wavecraft::window::Kind;

#[test]
fn rectangular_window_is_unity() {
    let w = window::rectangular(16);
    assert_eq!(w.len(), 16);
    for v in w {
        assert!((v - 1.0).abs() < 1e-12);
    }
}

#[test]
fn hann_window_starts_at_zero_and_peaks_at_centre() {
    let w = window::hann(64);
    assert!(w[0].abs() < 1e-9);
    let mid = w[w.len() / 2];
    assert!(mid > 0.99);
}

#[test]
fn convolve_with_unit_impulse_is_identity() {
    let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let kernel = vec![1.0];
    let out = convolve::convolve(&signal, &kernel, Mode::Same).unwrap();
    assert_eq!(out, signal);
}

#[test]
fn fft_forward_then_inverse_recovers_signal() {
    let mut buf: Vec<fft::Complex> = (0..16)
        .map(|i| fft::Complex::new((i as f64).sin(), 0.0))
        .collect();
    let original = buf.clone();
    fft::fft_inplace(&mut buf).unwrap();
    fft::ifft_inplace(&mut buf).unwrap();
    for (a, b) in original.iter().zip(buf.iter()) {
        assert!((a.re - b.re).abs() < 1e-9);
        assert!((a.im - b.im).abs() < 1e-9);
    }
}

#[test]
fn lowpass_biquad_attenuates_high_frequencies() {
    let fs = 48_000.0;
    let mut lp = Biquad::lowpass(1_000.0, fs, 0.707).unwrap();
    let f_test = 10_000.0;
    let n = 4_096;
    let mut input = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / fs;
        input.push((2.0 * std::f64::consts::PI * f_test * t).sin());
    }
    let mut output = vec![0.0; n];
    lp.process(&input, &mut output);
    let in_rms = level::rms(&input);
    let out_rms = level::rms(&output[n / 2..]);
    assert!(out_rms < in_rms * 0.1);
}

#[test]
fn fir_lowpass_passes_dc() {
    let taps =
        fir::design_lowpass(63, 1_000.0, 48_000.0, Kind::Hamming, 0.0).unwrap();
    let dc: f64 = taps.iter().sum();
    assert!((dc - 1.0).abs() < 1e-6);
}
