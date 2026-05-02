//! Error type used across the crate.

use core::fmt;

/// All public fallible operations return [`crate::Result`], whose error
/// variant is one of the values below. The variants are intentionally
/// coarse: `wavecraft` is a numerical library and does not attempt to
/// recover from invalid parameters — callers are expected to validate their
/// inputs and propagate the error.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A length argument was zero where a positive length was required.
    EmptyInput,
    /// A frequency argument was outside the valid range, typically
    /// `(0, fs/2)`.
    InvalidFrequency { freq_hz: f64, sample_rate: f64 },
    /// A quality factor or similar shape parameter was non-positive.
    InvalidShape { reason: &'static str },
    /// The supplied output buffer was smaller than the operation required.
    BufferTooSmall { expected: usize, actual: usize },
    /// An FFT was requested for a non-power-of-two length.
    NotPowerOfTwo(usize),
    /// Two operands had incompatible lengths.
    LengthMismatch { left: usize, right: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyInput => write!(f, "input must contain at least one sample"),
            Error::InvalidFrequency { freq_hz, sample_rate } => write!(
                f,
                "frequency {freq_hz} Hz is outside (0, fs/2) for fs={sample_rate} Hz",
            ),
            Error::InvalidShape { reason } => write!(f, "invalid shape parameter: {reason}"),
            Error::BufferTooSmall { expected, actual } => write!(
                f,
                "output buffer too small: expected {expected} samples, got {actual}",
            ),
            Error::NotPowerOfTwo(n) => write!(f, "FFT length {n} is not a power of two"),
            Error::LengthMismatch { left, right } => {
                write!(f, "length mismatch: {left} vs {right}")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
