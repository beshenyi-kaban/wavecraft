//! Radix-2 Cooley–Tukey FFT.
//!
//! The crate intentionally restricts itself to power-of-two transform
//! lengths in order to keep the implementation small and dependency-free.
//! Real-input convenience helpers are layered on top of the complex core
//! and return `N / 2 + 1` non-negative frequency bins.

use crate::error::Error;
use crate::util::is_power_of_two;
use crate::Result;

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// Minimal complex number type. Only the operations we need internally are
/// implemented; we deliberately avoid pulling in a complex-number crate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(magnitude: f64, phase: f64) -> Self {
        Self {
            re: magnitude * phase.cos(),
            im: magnitude * phase.sin(),
        }
    }

    #[inline]
    pub fn norm(self) -> f64 {
        (self.re * self.re + self.im * self.im).sqrt()
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline]
    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline]
    pub fn scale(self, k: f64) -> Self {
        Self {
            re: self.re * k,
            im: self.im * k,
        }
    }
}

fn bit_reverse_permutation(buf: &mut [Complex]) {
    let n = buf.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
}

/// Forward DFT, in place. Length must be a power of two.
pub fn fft_inplace(buf: &mut [Complex]) -> Result<()> {
    let n = buf.len();
    if !is_power_of_two(n) {
        return Err(Error::NotPowerOfTwo(n));
    }
    bit_reverse_permutation(buf);

    let mut m = 2;
    while m <= n {
        let half = m / 2;
        let theta = -2.0 * core::f64::consts::PI / m as f64;
        let omega_m = Complex::from_polar(1.0, theta);
        let mut k = 0;
        while k < n {
            let mut omega = Complex::new(1.0, 0.0);
            for j in 0..half {
                let t = omega.mul(buf[k + j + half]);
                let u = buf[k + j];
                buf[k + j] = u.add(t);
                buf[k + j + half] = u.sub(t);
                omega = omega.mul(omega_m);
            }
            k += m;
        }
        m <<= 1;
    }
    Ok(())
}

/// Inverse DFT, in place. Length must be a power of two; the result is
/// scaled by `1/N`.
pub fn ifft_inplace(buf: &mut [Complex]) -> Result<()> {
    let n = buf.len();
    if !is_power_of_two(n) {
        return Err(Error::NotPowerOfTwo(n));
    }
    for x in buf.iter_mut() {
        *x = x.conj();
    }
    fft_inplace(buf)?;
    let scale = 1.0 / n as f64;
    for x in buf.iter_mut() {
        *x = x.conj().scale(scale);
    }
    Ok(())
}

/// Real-input FFT. Returns the non-negative frequency bins (`N / 2 + 1`
/// values, where bin 0 is DC and bin `N/2` is the Nyquist component).
#[cfg(feature = "std")]
pub fn rfft(real: &[f64]) -> Result<Vec<Complex>> {
    let n = real.len();
    if !is_power_of_two(n) {
        return Err(Error::NotPowerOfTwo(n));
    }
    let mut buf: Vec<Complex> = real.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fft_inplace(&mut buf)?;
    let half = n / 2;
    let mut out = Vec::with_capacity(half);
    for k in 0..half {
        out.push(buf[k]);
    }
    Ok(out)
}

/// Inverse real-input FFT. Takes the non-negative frequency bins and
/// reconstructs the time-domain real signal of length `n`.
#[cfg(feature = "std")]
pub fn irfft(spectrum: &[Complex], n: usize) -> Result<Vec<f64>> {
    if !is_power_of_two(n) {
        return Err(Error::NotPowerOfTwo(n));
    }
    let half = n / 2;
    if spectrum.len() < half + 1 {
        return Err(Error::BufferTooSmall {
            expected: half + 1,
            actual: spectrum.len(),
        });
    }
    let mut buf = vec![Complex::ZERO; n];
    buf[..=half].copy_from_slice(&spectrum[..=half]);
    for k in 1..half {
        buf[n - k] = spectrum[k].conj();
    }
    ifft_inplace(&mut buf)?;
    Ok(buf.iter().map(|c| c.re).collect())
}

/// Frequency in Hz of the `k`-th bin of an `n`-point FFT taken at sample
/// rate `sample_rate`.
pub fn frequency_for_bin(bin: usize, sample_rate: f64, n: usize) -> f64 {
    bin as f64 * sample_rate / n as f64
}
