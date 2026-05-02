//! Finite Impulse Response filters.
//!
//! Two layers are exposed:
//!
//! 1. Free-standing design helpers that return the impulse response of a
//!    linear-phase FIR filter as a `Vec<f64>`.
//! 2. A [`Filter`] struct that wraps a tap vector and convolves it with
//!    incoming audio, maintaining the inter-block state in a ring buffer.
//!
//! Frequencies passed to the design helpers are always in **Hz**, with the
//! convention that the cutoff of a lowpass is the −6 dB point of the
//! ideal brickwall before windowing.

use crate::error::Error;
use crate::window::{self, Kind};
use crate::{Result, Sample};

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// Design a linear-phase lowpass FIR by the windowed-sinc method.
///
/// `n_taps` should be odd to obtain a Type-I linear-phase response.
#[cfg(feature = "std")]
pub fn design_lowpass(
    n_taps: usize,
    cutoff_hz: f64,
    sample_rate: f64,
    win: Kind,
    win_param: f64,
) -> Result<Vec<Sample>> {
    if n_taps == 0 {
        return Err(Error::EmptyInput);
    }
    if !(cutoff_hz > 0.0 && cutoff_hz < sample_rate / 2.0) {
        return Err(Error::InvalidFrequency {
            freq_hz: cutoff_hz,
            sample_rate,
        });
    }

    let omega_c = 2.0 * core::f64::consts::PI * cutoff_hz / sample_rate;
    let m = (n_taps - 1) / 2;
    let mut taps = Vec::with_capacity(n_taps);

    for k in 0..n_taps {
        let i = k as f64 - m as f64;
        let v = if i.abs() < 1e-12 {
            // Limit of the ideal lowpass impulse response at n = M:
            //     h[M] = cutoff_hz / sample_rate
            cutoff_hz / sample_rate
        } else {
            (omega_c * i).sin() / (core::f64::consts::PI * i)
        };
        taps.push(v);
    }

    let w = window::build(win, n_taps, win_param);
    for (t, ww) in taps.iter_mut().zip(w.iter()) {
        *t *= *ww;
    }

    // Normalise to unit DC gain. For a symmetric impulse response the DC
    // gain is the sum of taps.
    let dc: f64 = taps.iter().sum();
    if dc.abs() > f64::EPSILON {
        for t in taps.iter_mut() {
            *t /= dc;
        }
    }

    Ok(taps)
}

/// Design a linear-phase highpass FIR by spectral inversion of the matching
/// lowpass.
#[cfg(feature = "std")]
pub fn design_highpass(
    n_taps: usize,
    cutoff_hz: f64,
    sample_rate: f64,
    win: Kind,
    win_param: f64,
) -> Result<Vec<Sample>> {
    let mut taps = design_lowpass(n_taps, cutoff_hz, sample_rate, win, win_param)?;
    let m = n_taps / 2;
    for t in taps.iter_mut() {
        *t = -*t;
    }
    taps[m] += 1.0;
    Ok(taps)
}

/// Design a linear-phase bandpass FIR by sinusoidal modulation of a lowpass
/// prototype.
///
/// The prototype is a lowpass at `(high - low) / 2`, which is then shifted
/// to the centre frequency `(high + low) / 2`.
#[cfg(feature = "std")]
pub fn design_bandpass(
    n_taps: usize,
    low_hz: f64,
    high_hz: f64,
    sample_rate: f64,
    win: Kind,
    win_param: f64,
) -> Result<Vec<Sample>> {
    if !(low_hz > 0.0 && high_hz > low_hz && high_hz < sample_rate / 2.0) {
        return Err(Error::InvalidFrequency {
            freq_hz: high_hz,
            sample_rate,
        });
    }
    let half_bw = (high_hz - low_hz) / 2.0;
    let centre = (high_hz + low_hz) / 2.0;
    let prototype = design_lowpass(n_taps, half_bw, sample_rate, win, win_param)?;
    let omega_0 = 2.0 * core::f64::consts::PI * centre / sample_rate;
    let m = (n_taps - 1) / 2;

    let mut taps = Vec::with_capacity(n_taps);
    for (k, &p) in prototype.iter().enumerate() {
        let i = k as f64 - m as f64;
        taps.push(2.0 * p * (omega_0 * i).cos());
    }
    Ok(taps)
}

/// A streaming linear-phase FIR filter.
///
/// The filter owns its tap vector and a ring buffer of past samples. Calls
/// to [`Filter::process`] append the supplied input to the ring buffer and
/// produce one output sample per input sample. State persists between calls
/// so that successive blocks form a single contiguous convolution.
#[derive(Debug, Clone)]
pub struct Filter {
    taps: Vec<Sample>,
    state: Vec<Sample>,
    /// Index of the slot in `state` that the next incoming sample will be
    /// written to.
    idx: usize,
}

impl Filter {
    /// Build a filter from a precomputed tap vector.
    ///
    /// The vector is assumed to be in time-domain order: `taps[0]` is the
    /// coefficient applied to the most recent sample.
    pub fn new(taps: Vec<Sample>) -> Self {
        let n = taps.len();
        Self {
            taps,
            state: vec![0.0; n],
            idx: 0,
        }
    }

    /// Number of taps.
    pub fn len(&self) -> usize {
        self.taps.len()
    }

    /// `true` when the filter has no taps.
    pub fn is_empty(&self) -> bool {
        self.taps.is_empty()
    }

    /// Read-only access to the tap vector.
    pub fn taps(&self) -> &[Sample] {
        &self.taps
    }

    /// Group delay of a linear-phase FIR is `(N - 1) / 2` samples.
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps.len() as f64 - 1.0) / 2.0
    }

    /// Reset the internal state to zero. Tap vector is preserved.
    pub fn reset(&mut self) {
        for s in self.state.iter_mut() {
            *s = 0.0;
        }
        self.idx = 0;
    }

    /// Process a block of samples.
    ///
    /// `output.len()` must be at least `input.len()`. The implementation
    /// uses a ring-buffer convolution and never allocates.
    pub fn process(&mut self, input: &[Sample], output: &mut [Sample]) {
        assert!(
            output.len() >= input.len(),
            "output buffer must be at least as long as input"
        );
        let n = self.taps.len();
        if n == 0 {
            for (o, x) in output.iter_mut().zip(input.iter()) {
                *o = *x;
            }
            return;
        }
        for (i, &x) in input.iter().enumerate() {
            self.state[self.idx] = x;
            let mut acc = 0.0;
            // Walk the taps in order while reading samples from newest to
            // oldest, wrapping around the ring buffer.
            for k in 0..n {
                let pos = (self.idx + n - k) % n;
                acc += self.taps[k] * self.state[pos];
            }
            self.idx = (self.idx + 1) % n;
            output[i] = acc;
        }
    }
}
