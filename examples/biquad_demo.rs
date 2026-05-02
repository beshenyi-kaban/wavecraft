//! Run a swept sine through a few biquad sections and print level
//! statistics. Build with `cargo run --example biquad_demo --release`.

use wavecraft::iir::{Biquad, Cascade};
use wavecraft::level;

fn main() {
    let sample_rate = 48_000.0;
    let duration_s = 1.0;
    let total = (sample_rate * duration_s) as usize;

    // Generate a logarithmic chirp from 20 Hz to 20 kHz.
    let f0 = 20.0_f64;
    let f1 = 20_000.0_f64;
    let k = (f1 / f0).ln() / duration_s;
    let mut input = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f64 / sample_rate;
        let phase = 2.0 * std::f64::consts::PI * f0 * ((k * t).exp() - 1.0) / k;
        input.push(0.5 * phase.sin());
    }

    let mut chain = Cascade::new();
    chain.push(Biquad::highpass(80.0, sample_rate, 0.707).unwrap());
    chain.push(Biquad::peaking(1_000.0, sample_rate, 1.4, 6.0).unwrap());
    chain.push(Biquad::low_shelf(200.0, sample_rate, 0.7, 3.0).unwrap());

    let mut output = vec![0.0; input.len()];
    chain.process(&input, &mut output);

    println!("input   peak {:6.2} dBFS  rms {:6.2} dBFS", level::peak_dbfs(&input), level::rms_dbfs(&input));
    println!("output  peak {:6.2} dBFS  rms {:6.2} dBFS", level::peak_dbfs(&output), level::rms_dbfs(&output));
    println!("crest factor in:  {:5.2} dB", level::crest_factor_db(&input));
    println!("crest factor out: {:5.2} dB", level::crest_factor_db(&output));
}
