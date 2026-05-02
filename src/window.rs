//! Windowing functions.
//!
//! Each constructor returns the `N`-tap symmetric window as a freshly
//! allocated `Vec<f64>`. Symmetric windows are appropriate for FIR filter
//! design; if you need the **periodic** (DFT-even) form for spectrum
//! analysis, sample one extra tap and drop the last value yourself.
//!
//! A streaming [`apply`] helper multiplies a window into a signal block
//! sample-by-sample; the operation is in place and never allocates.

use crate::Sample;

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// Built-in windowing kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
    Bartlett,
    /// Kaiser window with the supplied `beta` shape parameter.
    Kaiser,
}

/// Generate the rectangular (boxcar) window.
#[cfg(feature = "std")]
pub fn rectangular(n: usize) -> Vec<Sample> {
    vec![1.0; n]
}

/// Generate the symmetric Hann window.
///
/// The Hann window is defined by
///
/// ```text
///     w[k] = 0.5 * (1 - cos(2π k / (N - 1)))
/// ```
///
/// for `k = 0..N` and is symmetric about its midpoint, which makes it
/// suitable as the design window for linear-phase FIR filters.
#[cfg(feature = "std")]
pub fn hann(n: usize) -> Vec<Sample> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let denom = n as f64;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let arg = (2.0 * core::f64::consts::PI * k as f64) / denom;
        out.push(0.5 * (1.0 - arg.cos()));
    }
    out
}

/// Generate the symmetric Hamming window.
#[cfg(feature = "std")]
pub fn hamming(n: usize) -> Vec<Sample> {
    const ALPHA: f64 = 0.54;
    const BETA: f64 = 1.0 - ALPHA;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let denom = (n - 1) as f64;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let arg = (2.0 * core::f64::consts::PI * k as f64) / denom;
        out.push(ALPHA - BETA * arg.cos());
    }
    out
}

/// Generate the symmetric Blackman window (classical 0.42 / 0.5 / 0.08
/// coefficients).
#[cfg(feature = "std")]
pub fn blackman(n: usize) -> Vec<Sample> {
    const A0: f64 = 0.42;
    const A1: f64 = 0.5;
    const A2: f64 = 0.08;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let denom = (n - 1) as f64;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let phase = (2.0 * core::f64::consts::PI * k as f64) / denom;
        out.push(A0 - A1 * phase.cos() + A2 * (2.0 * phase).cos());
    }
    out
}

/// Generate the Bartlett (triangular) window.
///
/// The window peaks at the centre tap and tapers linearly to zero at both
/// endpoints, in line with the symmetric definition used by, e.g., NumPy.
#[cfg(feature = "std")]
pub fn bartlett(n: usize) -> Vec<Sample> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let mid = (n - 1) as f64 / 2.0;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let dist = (k as f64 - mid).abs();
        out.push(1.0 - dist / (n as f64 / 2.0));
    }
    out
}

/// Generate the Kaiser window with the supplied `beta` shape parameter.
///
/// Common values are `beta = 0` (rectangular), `beta ≈ 5` (Hamming-like),
/// `beta ≈ 8.6` (Blackman-like) and `beta ≈ 14` for high-attenuation
/// designs.
#[cfg(feature = "std")]
pub fn kaiser(n: usize, beta: f64) -> Vec<Sample> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    let denom = (n - 1) as f64;
    let i0_beta = bessel_i0(beta);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let x = 2.0 * (k as f64) / denom - 1.0;
        let arg = beta * (1.0 - x * x).max(0.0).sqrt();
        out.push(bessel_i0(arg) / i0_beta);
    }
    out
}

/// Apply a precomputed window to a block of samples in place.
///
/// `window.len()` must equal `signal.len()`; the function panics
/// otherwise, matching the convention used elsewhere in the crate for
/// invariants the caller is expected to uphold.
pub fn apply(window: &[Sample], signal: &mut [Sample]) {
    assert_eq!(window.len(), signal.len(), "window and signal have different lengths");
    for (s, w) in signal.iter_mut().zip(window.iter()) {
        *s *= *w;
    }
}

/// Convenience: pick the kernel by [`Kind`].
///
/// `param` is interpreted as `beta` for [`Kind::Kaiser`] and is ignored by
/// every other kernel.
#[cfg(feature = "std")]
pub fn build(kind: Kind, n: usize, param: f64) -> Vec<Sample> {
    match kind {
        Kind::Rectangular => rectangular(n),
        Kind::Hann => hann(n),
        Kind::Hamming => hamming(n),
        Kind::Blackman => blackman(n),
        Kind::Bartlett => bartlett(n),
        Kind::Kaiser => kaiser(n, param),
    }
}

/// Suggested `beta` for a target stop-band attenuation, after Kaiser &
/// Schafer.
pub fn kaiser_beta_for_attenuation_db(attenuation_db: f64) -> f64 {
    let a = attenuation_db.abs();
    if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a >= 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    }
}

/// Modified Bessel function of the first kind, order 0.
///
/// Implemented via the standard series
///
/// ```text
///     I0(x) = Σ_{k=0..∞} ((x/2)^k / k!)^2
/// ```
///
/// truncated when subsequent terms fall below machine epsilon.
fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..64 {
        term *= half * half / (k as f64 * k as f64);
        sum += term;
        if term < 1e-12 {
            break;
        }
    }
    sum
}
