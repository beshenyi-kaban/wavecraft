//! Linear convolution and cross-correlation.
//!
//! All free-standing helpers in this module follow NumPy's convention for
//! the three modes:
//!
//! * [`Mode::Full`] — output length `len(a) + len(b) - 1`.
//! * [`Mode::Same`] — output length `max(len(a), len(b))`, centred.
//! * [`Mode::Valid`] — output length `max(len(a), len(b)) - min(len(a), len(b)) + 1`,
//!   no boundary effects.
//!
//! Convolutions are direct (time-domain) and `O(N·M)`. For long kernels,
//! prefer the FFT-accelerated path in [`crate::fft`] together with
//! [`overlap_add`].

use crate::error::Error;
use crate::{Result, Sample};

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// Output length convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Full,
    Same,
    Valid,
}

/// Linear convolution `signal * kernel`.
#[cfg(feature = "std")]
pub fn convolve(signal: &[Sample], kernel: &[Sample], mode: Mode) -> Result<Vec<Sample>> {
    if signal.is_empty() || kernel.is_empty() {
        return Err(Error::EmptyInput);
    }
    let full_len = signal.len() + kernel.len() - 1;
    let mut out = vec![0.0; full_len];
    for (i, &s) in signal.iter().enumerate() {
        for (j, &k) in kernel.iter().enumerate() {
            out[i + j] += s * k;
        }
    }
    Ok(match mode {
        Mode::Full => out,
        Mode::Same => {
            let target = signal.len().max(kernel.len());
            let trim = (kernel.len() - 1) / 2;
            out[trim..trim + target].to_vec()
        }
        Mode::Valid => {
            let big = signal.len().max(kernel.len());
            let small = signal.len().min(kernel.len());
            let valid_len = big - small + 1;
            let trim = small - 1;
            out[trim..trim + valid_len].to_vec()
        }
    })
}

/// Cross-correlation `corr[k] = Σ signal[n] * kernel[n - k]`.
///
/// The result is computed via [`convolve`] of `signal` with the reversed
/// kernel. This is the unbiased, deterministic form: no normalisation by
/// the overlap length is applied.
#[cfg(feature = "std")]
pub fn cross_correlate(signal: &[Sample], kernel: &[Sample], mode: Mode) -> Result<Vec<Sample>> {
    let mut reversed = Vec::with_capacity(kernel.len());
    for &x in kernel.iter().rev() {
        reversed.push(x);
    }
    convolve(signal, &reversed, mode)
}

/// Auto-correlation of a real signal.
#[cfg(feature = "std")]
pub fn auto_correlate(signal: &[Sample], mode: Mode) -> Result<Vec<Sample>> {
    cross_correlate(signal, signal, mode)
}

/// Block-based overlap-add convolution.
///
/// `block_size` is the size of the chunks consumed from `signal`; the
/// returned output is `signal.len() + kernel.len() - 1` samples long. The
/// allocator is invoked exactly once for the output and once for the
/// per-block scratch buffer.
#[cfg(feature = "std")]
pub fn overlap_add(
    signal: &[Sample],
    kernel: &[Sample],
    block_size: usize,
) -> Result<Vec<Sample>> {
    if signal.is_empty() || kernel.is_empty() {
        return Err(Error::EmptyInput);
    }
    if block_size == 0 {
        return Err(Error::EmptyInput);
    }
    let m = kernel.len();
    let total = signal.len() + m - 1;
    let mut out = vec![0.0; total];
    let mut scratch = vec![0.0; block_size + m - 1];

    let mut start = 0;
    while start < signal.len() {
        let end = (start + block_size).min(signal.len());
        let block = &signal[start..end];
        for s in scratch.iter_mut() {
            *s = 0.0;
        }
        for (i, &x) in block.iter().enumerate() {
            for (j, &k) in kernel.iter().enumerate() {
                scratch[i + j] += x * k;
            }
        }
        let take = block.len() + m - 1;
        for (i, v) in scratch.iter().take(take).enumerate() {
            out[start + i] += *v;
        }
        start = end;
    }
    Ok(out)
}
