use ras::{
    Darwin, GIB, Sampler,
    monitor::{Monitor, Topic},
};
use std::{hint::black_box, time::Instant};

fn main() {
    let mut sampler = Sampler::new(Darwin::new().unwrap());
    black_box(sampler.sample(3 * GIB).unwrap());
    // Burst overhead only: XNU may return cached statistics at this cadence.
    let start = Instant::now();
    for _ in 0..100 {
        black_box(sampler.sample(3 * GIB).unwrap());
    }
    println!(
        "mean burst sample (no rendering): {:?}",
        start.elapsed() / 100
    );
    for (label, topic) in [("overview", Topic::Overview), ("full", Topic::Full)] {
        let mut monitor = Monitor::new(topic, 3 * GIB).unwrap();
        black_box(monitor.sample().unwrap());
        let start = Instant::now();
        for _ in 0..10 {
            black_box(monitor.sample().unwrap());
        }
        println!("{label} mean burst sample: {:?}", start.elapsed() / 10);
    }
}
