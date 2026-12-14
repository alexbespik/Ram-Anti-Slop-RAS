//! System GPU gauges and interval-based Apple Silicon counters.
mod registry;
mod report;

pub use registry::clients::Activity;
use serde::Serialize;

pub const CLIENT_GUIDE: &str = "silicon.clients: private IOAccelerator child AppUsage (accumulatedGPUTime, interpreted as ns) via public IOKit. Derived GPU ms/s by creator PID: sum nonnegative per-queue differences for matching client IDs, PID and queue count / 1e6 / monotonic interval_s. Concurrent queues can overlap; not device utilization or an energy share. Excludes missing, changed, new or reset clients. Queue replacements of the same size can escape detection. Short-lived tasks can be missed. Names from IOUserClientCreator may be truncated. Missing baseline, invalid walk or no readable clients: unavailable.";

pub const GUIDE: &str = "GPU: public IOKit, private Apple IOAccelerator PerformanceStatistics. busy_pct, renderer_pct and tiler_pct are driver gauges (%) over an unspecified driver window, not additive. driver_allocated_bytes and driver_in_use_bytes are the accelerator's ‘Alloc system memory’ and ‘In use system memory’ gauges, overlapping unified memory, not dedicated VRAM, per-process Metal allocations, or amounts to subtract from available RAM. metal_bytes is public Metal MTLDevice.recommendedMaxWorkingSetSize at collector creation when requested: Apple's performance guideline for resources and heaps, not free memory or a hard cap.\nPrivate IOReport, first sample unavailable: interval_s is elapsed monotonic seconds between samples. cpu_w, gpu_w and ane_w are estimates from Energy Model CPU Energy, GPU Energy and ANE counter differences (J / interval_s), not measured rails or total system draw. CPU and ANE Energy Model counters can freeze on macOS 27, so those sources are disabled from 27 onward. No reliable ANE utilization counter identified; energy is not utilization.\nFrequencies are derived active-time averages, not instantaneous clocks. For CPU Stats / CPU Complex Performance States ECPU and PCPU (driver complex names, not marketing names) and GPU Stats / GPU Performance States GPUPH, weight pmgr voltage-states frequencies by matching state residency deltas; exclude IDLE, DOWN and OFF. gpu_active_pct is non-OFF residency / all GPU residency × 100, distinct from driver busy. Missing, ambiguous or unrecognized counters and clocks with no active samples are unavailable.";

#[derive(Default, Serialize)]
pub struct Sample {
    pub clients: Option<Activity>,
    pub busy_pct: Option<f64>,
    pub renderer_pct: Option<f64>,
    pub tiler_pct: Option<f64>,
    pub driver_allocated_bytes: Option<u64>,
    pub driver_in_use_bytes: Option<u64>,
    pub metal_bytes: Option<u64>,
    pub interval_s: Option<f64>,
    pub cpu_w: Option<f64>,
    pub gpu_w: Option<f64>,
    pub gpu_energy_j: Option<f64>,
    pub ane_w: Option<f64>,
    pub ane_busy_pct: Option<f64>,
    pub gpu_active_pct: Option<f64>,
    pub gpu_mhz: Option<f64>,
    pub ecpu_mhz: Option<f64>,
    pub pcpu_mhz: Option<f64>,
}

pub struct Collector {
    gpu: Option<registry::Accelerator>,
    metal_bytes: Option<u64>,
    reports: Option<report::Reports>,
    clients: Option<registry::clients::History>,
}

impl Default for Collector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector {
    pub fn new() -> Self {
        Self {
            reports: report::Reports::open(),
            ..Self::overview()
        }
    }

    pub fn with_metal() -> Self {
        Self {
            metal_bytes: registry::working_set(),
            clients: Some(Default::default()),
            ..Self::new()
        }
    }

    /// A single snapshot cannot provide deltas. Avoid expensive channel discovery.
    pub fn overview() -> Self {
        Self {
            gpu: registry::Accelerator::open(),
            metal_bytes: None,
            reports: None,
            clients: None,
        }
    }

    pub(crate) fn processes() -> Self {
        Self {
            clients: Some(Default::default()),
            ..Self::overview()
        }
    }

    pub fn memory() -> Self {
        Self {
            metal_bytes: registry::working_set(),
            ..Self::overview()
        }
    }

    /// Metal working set plus per-process GPU time, without IOReport channels.
    pub fn llm() -> Self {
        Self {
            clients: Some(Default::default()),
            ..Self::memory()
        }
    }

    pub fn sample(&mut self) -> Sample {
        let mut sample = Sample {
            metal_bytes: self.metal_bytes,
            ..Sample::default()
        };
        if let Some(gpu) = &self.gpu {
            gpu.read(&mut sample);
            sample.clients = self.clients.as_mut().and_then(|history| history.read(gpu));
        }
        if let Some(reports) = &mut self.reports {
            reports.read(&mut sample);
        }
        sample.gpu_energy_j = sample.interval_s.zip(sample.gpu_w).map(|(s, w)| s * w);
        sample
    }
}

fn value(number: Option<f64>, precision: usize, unit: &str) -> String {
    number.map_or_else(|| "n/a".into(), |n| format!("{n:.precision$}{unit}"))
}

fn gib(bytes: Option<u64>) -> String {
    value(bytes.map(|b| b as f64 / 1073741824.), 2, " GiB")
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!(
                "GPU busy {}   renderer {}   tiler {}",
                value(self.busy_pct, 0, "%"),
                value(self.renderer_pct, 0, "%"),
                value(self.tiler_pct, 0, "%")
            ),
            format!(
                "Active clock {}   residency {}",
                value(self.gpu_mhz, 0, " MHz"),
                value(self.gpu_active_pct, 1, "%")
            ),
            format!(
                "Driver allocated {}   in use {}",
                gib(self.driver_allocated_bytes),
                gib(self.driver_in_use_bytes)
            ),
            format!("Metal working-set guideline {}", gib(self.metal_bytes)),
            "Unified driver gauges, not dedicated VRAM.".into(),
            format!(
                "GPU power {}   ANE {}   ANE busy {}",
                value(self.gpu_w, 2, " W"),
                value(self.ane_w, 2, " W"),
                value(self.ane_busy_pct, 1, "%")
            ),
        ]
    }

    pub fn cpu_lines(&self) -> Vec<String> {
        vec![format!(
            "Active clocks   ECPU {}   PCPU {}",
            value(self.ecpu_mhz, 0, " MHz"),
            value(self.pcpu_mhz, 0, " MHz")
        )]
    }

    pub fn power_lines(&self) -> Vec<String> {
        let mut lines = vec![format!(
            "Model   GPU {}   ANE {}",
            value(self.gpu_w, 2, " W"),
            value(self.ane_w, 2, " W")
        )];
        if let Some((joules, seconds)) = self.gpu_energy_j.zip(self.interval_s) {
            lines.push(format!(
                "GPU model energy {joules:.4} J over {seconds:.3} s"
            ));
        }
        if let Some(watts) = self.cpu_w {
            lines.push(format!("CPU Energy Model {watts:.2} W"));
        }
        lines
    }
}
