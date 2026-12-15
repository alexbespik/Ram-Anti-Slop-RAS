//! Shared read-only sampling engine. Views consume one frame, never poll the OS.
mod accounting;
pub mod battery;
mod budget;
pub mod cpu;
pub mod disk;
pub mod llm;
mod metrics;
pub mod monitor;
#[cfg(target_os = "macos")]
mod native;
pub mod network;
pub mod process;
mod sampling;
pub mod sensors;
pub mod silicon;

pub use accounting::{Memory, Pages};
pub use budget::{Budget, Forecast, Level, Pressure};
pub use metrics::{Metric, Reading};
#[cfg(target_os = "macos")]
pub use native::Darwin;
pub use sampling::{Activity, Collector, Frame, Observation, Sampler, Swap};

pub const GIB: u64 = 1 << 30;
