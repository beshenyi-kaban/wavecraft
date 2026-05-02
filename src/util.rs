//! Small helpers used across the crate.

#[cfg(feature = "std")]
extern crate alloc;

/// `true` if `n` is a power of two.
#[inline]
pub fn is_power_of_two(n: usize) -> bool {
    (n & n.wrapping_sub(1)) == 0
}

/// Smallest power of two greater than or equal to `n`. For `n = 0` returns
/// `1`.
pub fn next_power_of_two(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

/// Convert an `f32` audio buffer to the crate's canonical `f64` sample
/// type.
#[cfg(feature = "std")]
pub fn f32_to_f64(input: &[f32]) -> alloc::vec::Vec<f64> {
    use alloc::vec::Vec;
    let mut out = Vec::with_capacity(input.len());
    for &x in input {
        out.push(x as f64);
    }
    out
}

/// Convert an `f64` working buffer to `f32` for output to an audio
/// device. Values are clamped to `[-1.0, 1.0]` as a guard against soft
/// clipping artefacts at the device boundary.
#[cfg(feature = "std")]
pub fn f64_to_f32_clamped(input: &[f64]) -> alloc::vec::Vec<f32> {
    use alloc::vec::Vec;
    let mut out = Vec::with_capacity(input.len());
    for &x in input {
        let clamped = if x > 1.0 {
            1.0
        } else if x < -1.0 {
            -1.0
        } else {
            x
        };
        out.push(clamped as f32);
    }
    out
}

/// Linear interpolation between two samples. `t` is the fractional
/// position in `[0, 1]`.
#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
