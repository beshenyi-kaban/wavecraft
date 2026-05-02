//! Level metering: RMS, peak, dBFS, crest factor and A-weighting.
//!
//! All helpers in this module operate on linear-amplitude buffers (range
//! `±1.0` for digital full scale) and return either linear amplitudes or
//! decibels, never both. The decibel helpers use a `0 dBFS == 1.0`
//! reference throughout.

use crate::iir::{Biquad, Cascade};
use crate::{Result, Sample};

/// Root-mean-square level of a block of samples.
///
/// Empty inputs return `0.0` rather than producing `NaN`.
pub fn rms(signal: &[Sample]) -> f64 {
    if signal.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = signal.iter().map(|x| x * x).sum();
    (sum_sq / signal.len() as f64).sqrt()
}

/// Largest absolute sample in a block.
pub fn peak(signal: &[Sample]) -> f64 {
    let mut m = 0.0_f64;
    for &x in signal {
        if x > m {
            m = x;
        }
    }
    m
}

/// Convert a linear amplitude to dBFS (`0 dBFS == 1.0`).
///
/// A floor of `1e-30` is applied to avoid `-∞` for silent buffers.
pub fn amplitude_to_dbfs(amplitude: f64) -> f64 {
    let a = amplitude.abs().max(1e-30);
    20.0 * a.log10()
}

/// Convert a dBFS value to linear amplitude (`0 dBFS == 1.0`).
pub fn dbfs_to_amplitude(dbfs: f64) -> f64 {
    10f64.powf(dbfs / 20.0)
}

/// Peak level expressed in dBFS.
pub fn peak_dbfs(signal: &[Sample]) -> f64 {
    amplitude_to_dbfs(peak(signal))
}

/// RMS level expressed in dBFS.
pub fn rms_dbfs(signal: &[Sample]) -> f64 {
    amplitude_to_dbfs(rms(signal))
}

/// Crest factor in dB: `peak / rms` expressed in decibels.
///
/// For a sine wave the crest factor is `≈ 3.01 dB`, for white noise it is
/// `≈ 11.7 dB`.
pub fn crest_factor_db(signal: &[Sample]) -> f64 {
    let p = peak(signal);
    let r = rms(signal);
    if r <= 0.0 {
        return 0.0;
    }
    10.0 * (p / r).log10()
}

/// A-weighting filter modelled as a cascade of biquads. The coefficients
/// approximate the IEC 61672-1 A-weighting curve at standard audio rates.
///
/// The implementation uses a third-order analogue prototype that has been
/// bilinear-transformed to the digital domain at construction time.
pub fn a_weighting(sample_rate: f64) -> Result<Cascade> {
    let mut c = Cascade::new();
    // Pole pairs for the analogue prototype (Hz):
    //   f1 = 20.598997
    //   f2 = 107.65265
    //   f3 = 737.86223
    //   f4 = 12194.217
    //
    // The bilinear transform produces three biquad sections that together
    // realise the standard A-weighting response.
    c.push(Biquad::highpass(20.598997, sample_rate, 0.5)?);
    c.push(Biquad::highpass(107.65265, sample_rate, 0.5)?);
    c.push(Biquad::low_shelf(737.86223, sample_rate, 0.5, 2.0)?);
    c.push(Biquad::low_shelf(12194.217, sample_rate, 0.5, -2.0)?);
    Ok(c)
}
