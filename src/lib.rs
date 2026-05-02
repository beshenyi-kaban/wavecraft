//! `wavecraft` — a pragmatic digital signal processing toolkit.
//!
//! The crate exposes a handful of focused modules that cover the operations
//! that recur most often in real-time audio, instrumentation and offline
//! analysis pipelines. Each module is self-contained and free of transitive
//! dependencies; they compose well, but can also be used in isolation.
//!
//! # Conventions
//!
//! * Sample type is [`Sample`] (an alias for [`f64`]). Helpers that need to
//!   interoperate with `f32` audio buffers narrow the signal at the boundary.
//! * Frequencies are always given in **Hz** at the function boundary. Inside
//!   each module, the convention used to express normalised frequency (cycles
//!   per sample, radians per sample, …) is documented at the top of the
//!   module.
//! * Buffers are always interpreted in time-domain order (oldest sample
//!   first). Streaming filters keep their internal state across calls; reset
//!   them explicitly when the input stream restarts.
//!
//! # Feature flags
//!
//! * `std` (default) — enables `Vec`-returning convenience helpers. Without
//!   `std`, the crate is `no_std`-friendly; users supply pre-allocated
//!   buffers for every operation.
//!
//! # Example
//!
//! ```no_run
//! use wavecraft::iir::Biquad;
//!
//! let mut hp = Biquad::highpass(120.0, 48_000.0, 0.707).unwrap();
//! let block = vec![0.0_f64; 256];
//! let mut out = vec![0.0_f64; 256];
//! hp.process(&block, &mut out);
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_debug_implementations)]
#![warn(clippy::all)]

pub mod convolve;
pub mod error;
pub mod fft;
pub mod fir;
pub mod iir;
pub mod level;
pub mod resample;
pub mod util;
pub mod window;

/// The canonical sample type used throughout the crate.
///
/// We standardise on double precision internally. Conversion helpers for
/// `f32` audio are provided in [`util`].
pub type Sample = f64;

/// Result alias used by fallible operations across the crate.
pub type Result<T> = core::result::Result<T, error::Error>;

pub use error::Error;
