//! Infinite Impulse Response filters built on the RBJ audio cookbook.
//!
//! Every filter in this module is a [`Biquad`] (a single second-order
//! section). Higher-order responses are obtained by chaining biquads in a
//! [`Cascade`]; this is numerically robust at double precision because each
//! section has a small spread of pole magnitudes.
//!
//! Coefficients follow the convention
//!
//! ```text
//!     y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]
//! ```
//!
//! with `a0` already normalised to `1` at construction time.

use crate::error::Error;
use crate::{Result, Sample};

#[cfg(feature = "std")]
extern crate alloc;
#[cfg(feature = "std")]
use alloc::vec::Vec;

/// A single Direct-Form-I biquad section.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn validate(freq_hz: f64, sample_rate: f64, q: f64) -> Result<()> {
        if !(freq_hz > 0.0 && freq_hz < sample_rate / 2.0) {
            return Err(Error::InvalidFrequency {
                freq_hz,
                sample_rate,
            });
        }
        if !(q > 0.0) {
            return Err(Error::InvalidShape { reason: "Q must be > 0" });
        }
        Ok(())
    }

    fn from_unnormalised(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// Build a lowpass biquad.
    pub fn lowpass(freq_hz: f64, sample_rate: f64, q: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = (1.0 - cos_w) / 2.0;
        let b1 = 1.0 - cos_w;
        let b2 = (1.0 - cos_w) / 2.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a highpass biquad.
    pub fn highpass(freq_hz: f64, sample_rate: f64, q: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = (1.0 + cos_w) / 2.0;
        let b1 = -(1.0 + cos_w);
        let b2 = (1.0 + cos_w) / 2.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a constant-0-dB bandpass biquad.
    pub fn bandpass(freq_hz: f64, sample_rate: f64, q: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a notch (band-reject) biquad.
    pub fn notch(freq_hz: f64, sample_rate: f64, q: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = 1.0;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build an allpass biquad with unit magnitude at every frequency and a
    /// phase response controlled by `q`.
    pub fn allpass(freq_hz: f64, sample_rate: f64, q: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = 1.0 - alpha;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 + alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a peaking EQ biquad with the requested centre frequency, Q
    /// and `gain_db` peak gain.
    pub fn peaking(freq_hz: f64, sample_rate: f64, q: f64, gain_db: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let a = (10f64).powf(gain_db / 20.0);
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha / a;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a low-shelf biquad.
    pub fn low_shelf(freq_hz: f64, sample_rate: f64, q: f64, gain_db: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let a = (10f64).powf(gain_db / 40.0);
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Build a high-shelf biquad.
    pub fn high_shelf(freq_hz: f64, sample_rate: f64, q: f64, gain_db: f64) -> Result<Self> {
        Self::validate(freq_hz, sample_rate, q)?;
        let a = (10f64).powf(gain_db / 40.0);
        let omega = 2.0 * core::f64::consts::PI * freq_hz / sample_rate;
        let cos_w = omega.cos();
        let alpha = omega.sin() / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha;
        Ok(Self::from_unnormalised(b0, b1, b2, a0, a1, a2))
    }

    /// Process a single sample, advancing the internal state by one tick.
    #[inline]
    pub fn process_sample(&mut self, x: Sample) -> Sample {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Process a block of samples in place into a separate output buffer.
    pub fn process(&mut self, input: &[Sample], output: &mut [Sample]) {
        assert!(
            output.len() >= input.len(),
            "output buffer must be at least as long as input"
        );
        for (i, &x) in input.iter().enumerate() {
            output[i] = self.process_sample(x);
        }
    }

    /// Reset the filter state.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Numerator coefficients `(b0, b1, b2)`.
    pub fn numerator(&self) -> (f64, f64, f64) {
        (self.b0, self.b1, self.b2)
    }

    /// Denominator coefficients `(1, a1, a2)` — `a0` is always 1.
    pub fn denominator(&self) -> (f64, f64, f64) {
        (1.0, self.a1, self.a2)
    }
}

/// A series cascade of biquad sections.
///
/// Sections are applied in the order they were appended. State is owned
/// independently by each section, so the cascade can be reset, cloned and
/// processed without disturbing the input filters.
#[derive(Debug, Clone, Default)]
pub struct Cascade {
    sections: Vec<Biquad>,
}

impl Cascade {
    /// Create an empty cascade.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one more section to the end of the cascade.
    pub fn push(&mut self, section: Biquad) {
        self.sections.push(section);
    }

    /// Number of sections currently in the cascade.
    pub fn len(&self) -> usize {
        self.sections.len()
    }

    /// `true` if no sections have been pushed.
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }

    /// Reset every section's state.
    pub fn reset(&mut self) {
        for s in self.sections.iter_mut() {
            s.reset();
        }
    }

    /// Process one sample through every section in turn.
    #[inline]
    pub fn process_sample(&mut self, x: Sample) -> Sample {
        let mut y = x;
        for s in self.sections.iter_mut() {
            y = s.process_sample(y);
        }
        y
    }

    /// Process a block of samples in place into a separate output buffer.
    pub fn process(&mut self, input: &[Sample], output: &mut [Sample]) {
        assert!(
            output.len() >= input.len(),
            "output buffer must be at least as long as input"
        );
        for (i, &x) in input.iter().enumerate() {
            output[i] = self.process_sample(x);
        }
    }
}
