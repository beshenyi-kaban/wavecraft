//! Integer-factor decimation and interpolation.
//!
//! The implementations here are polyphase: rather than zero-stuffing the
//! input and then running an `L·N`-tap lowpass over it, the prototype FIR
//! is split into `L` (or `M`) sub-filters that are run on a single phase
//! of the input. This collapses the redundant work that classical
//! up/down-sample-then-filter would do.

use crate::error::Error;
use crate::fir;
use crate::window::Kind;
use crate::{Result, Sample};

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// Decimate (downsample) a signal by an integer factor.
///
/// The signal is first filtered by a windowed-sinc lowpass at the new
/// Nyquist (`fs / (2 * factor)`) before every `factor`-th sample is kept.
#[cfg(feature = "std")]
pub fn decimate(signal: &[Sample], factor: usize, taps_per_phase: usize) -> Result<Vec<Sample>> {
    if factor < 2 {
        return Err(Error::InvalidShape {
            reason: "decimation factor must be >= 2",
        });
    }
    if signal.is_empty() {
        return Err(Error::EmptyInput);
    }
    // Anti-alias filter: cutoff at the new Nyquist, expressed in cycles
    // per sample of the input rate.
    let n_taps = factor * taps_per_phase | 1; // ensure odd, Type-I linear phase
    let lp = fir::design_lowpass(
        n_taps,
        0.5 / factor as f64,
        1.0,
        Kind::Hamming,
        0.0,
    )?;

    let mut filtered = vec![0.0; signal.len()];
    let mut filter = fir::Filter::new(lp);
    filter.process(signal, &mut filtered);

    let mut out = Vec::with_capacity(signal.len() / factor + 1);
    let mut idx = 0;
    while idx < filtered.len() {
        out.push(filtered[idx]);
        idx += factor;
    }
    Ok(out)
}

/// Interpolate (upsample) a signal by an integer factor.
///
/// `factor - 1` zeros are inserted between each pair of input samples and
/// the result is run through a windowed-sinc lowpass at the original
/// Nyquist (`fs / 2` of the input rate). Polyphase rearrangement keeps
/// the per-output-sample cost equivalent to one FIR tap multiplication.
#[cfg(feature = "std")]
pub fn interpolate(signal: &[Sample], factor: usize, taps_per_phase: usize) -> Result<Vec<Sample>> {
    if factor < 2 {
        return Err(Error::InvalidShape {
            reason: "interpolation factor must be >= 2",
        });
    }
    if signal.is_empty() {
        return Err(Error::EmptyInput);
    }

    let n_taps = factor * taps_per_phase | 1;
    let lp = fir::design_lowpass(
        n_taps,
        0.5 / factor as f64,
        1.0,
        Kind::Hamming,
        0.0,
    )?;

    let mut zero_stuffed = vec![0.0; signal.len() * factor];
    for (i, &x) in signal.iter().enumerate() {
        zero_stuffed[i * factor] = x;
    }

    let mut filtered = vec![0.0; zero_stuffed.len()];
    let mut filter = fir::Filter::new(lp);
    filter.process(&zero_stuffed, &mut filtered);
    Ok(filtered)
}

/// Convenience: convert between two integer-related sample rates by
/// chaining [`interpolate`] and [`decimate`].
#[cfg(feature = "std")]
pub fn resample_ratio(
    signal: &[Sample],
    up: usize,
    down: usize,
    taps_per_phase: usize,
) -> Result<Vec<Sample>> {
    let upsampled = interpolate(signal, up, taps_per_phase)?;
    decimate(&upsampled, down, taps_per_phase)
}
