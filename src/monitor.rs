//! A snapshot owns the readings for one refresh. Disabled groups aren't polled.
use crate::{Darwin, Frame, Sampler, battery, cpu, disk, llm, network, process, sensors, silicon};
use serde::{Serialize, Serializer};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
pub enum Topic {
    Overview,
    Mem,
    Cpu,
    Gpu,
    Sensors,
    Power,
    Battery,
    Disk,
    Net,
    Proc,
    Llm,
    Full,
}

pub const SOURCES: [(&str, &str); 10] = [
    ("silicon.clients", silicon::CLIENT_GUIDE),
    (
        "silicon.gpu_energy_j",
        "Device GPU energy estimate (J) over interval_s: gpu_w × interval_s from private IOReport Energy Model. Not wall energy.",
    ),
    ("cpu", cpu::GUIDE),
    ("silicon", silicon::GUIDE),
    ("sensors", sensors::GUIDE),
    ("battery", battery::GUIDE),
    ("disk", disk::GUIDE),
    ("network", network::GUIDE),
    ("process", process::GUIDE),
    ("llm", llm::GUIDE),
];

fn metrics<S: Serializer>(frame: &Frame, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_map(frame.metrics().map(|m| (m.key, m)))
}

#[derive(Serialize)]
pub struct Snapshot {
    pub timestamp_ms: u64,
    pub interval_s: Option<f64>,
    #[serde(rename = "metrics", serialize_with = "metrics")]
    pub vm: Frame,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<cpu::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silicon: Option<silicon::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sensors: Option<sensors::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub battery: Option<battery::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk: Option<disk::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub network: Option<network::Sample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub process: Option<process::Sample>,
}

pub struct Monitor {
    vm: Sampler<Darwin>,
    reserve: u64,
    last: Option<Instant>,
    cpu: Option<cpu::Collector>,
    silicon: Option<silicon::Collector>,
    sensors: Option<sensors::Collector>,
    battery: Option<battery::Collector>,
    disk: Option<disk::Collector>,
    network: Option<network::Collector>,
    process: Option<process::Collector>,
}

impl Monitor {
    pub fn new(topic: Topic, reserve: u64) -> Result<Self, &'static str> {
        use Topic::*;
        Ok(Self {
            vm: Sampler::new(Darwin::new()?),
            reserve,
            last: None,
            cpu: matches!(topic, Cpu | Power | Full | Overview).then(cpu::Collector::new),
            silicon: match topic {
                Overview => Some(silicon::Collector::overview()),
                Mem => Some(silicon::Collector::memory()),
                Llm => Some(silicon::Collector::llm()),
                Proc => Some(silicon::Collector::processes()),
                Cpu | Power => Some(silicon::Collector::new()),
                Full | Gpu => Some(silicon::Collector::with_metal()),
                _ => None,
            },
            sensors: matches!(
                topic,
                Full | Overview | Cpu | Gpu | Power | Battery | Sensors
            )
            .then(sensors::Collector::new),
            battery: matches!(topic, Full | Overview | Battery | Power)
                .then(battery::Collector::new),
            disk: matches!(topic, Full | Disk).then(disk::Collector::new),
            network: matches!(topic, Full | Net).then(network::Collector::new),
            process: matches!(topic, Full | Proc | Llm).then(process::Collector::new),
        })
    }

    pub fn sample(&mut self) -> Result<Snapshot, &'static str> {
        self.sample_if(|_| true)
    }

    /// Filter a configured monitor further when only compact indicators are visible.
    pub fn sample_if(&mut self, wants: impl Fn(Topic) -> bool) -> Result<Snapshot, &'static str> {
        let now = Instant::now();
        let vm = self.vm.sample(self.reserve)?;
        let mut frame = Snapshot {
            timestamp_ms: vm.timestamp_ms,
            interval_s: self
                .last
                .replace(now)
                .map(|t| now.duration_since(t).as_secs_f64()),
            vm,
            sensors: None,
            battery: None,
            cpu: None,
            silicon: None,
            disk: None,
            network: None,
            process: None,
        };
        self.populate(&mut frame, wants);
        Ok(frame)
    }

    /// On a popover opening between ticks, read only missing groups. Each
    /// interval collector measures elapsed time since its own last read.
    pub fn populate(&mut self, frame: &mut Snapshot, wants: impl Fn(Topic) -> bool) {
        macro_rules! collect {
            ($field:ident, $group:ident) => {
                if frame.$field.is_none() && wants(Topic::$group) {
                    frame.$field = self.$field.as_mut().map(|c| c.sample());
                }
            };
        }
        collect!(cpu, Cpu);
        collect!(silicon, Gpu);
        collect!(sensors, Sensors);
        collect!(battery, Battery);
        collect!(disk, Disk);
        collect!(network, Net);
        collect!(process, Proc);
        if let (Some(b), Some(c)) = (
            &mut frame.battery,
            frame.sensors.as_ref().and_then(|s| s.battery_c),
        ) {
            b.temperature_c = Some(c);
        }
    }
}
