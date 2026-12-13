//! Read-only Apple Silicon SMC sensors. Probe known keys once, not the thousands
//! of unrelated entries in the SMC directory. Never cache the readings themselves.

mod smc;

use serde::Serialize;
use smc::{Connection, Key};
use std::fmt::Write;

pub const GUIDE: &str = "Measured: private AppleSMCKeysEndpoint keys via public IOKit, read-only. \
Values are firmware snapshots, not synchronized; polling time is not sensor update time. \
Temperatures (°C) use an allowlist of M5 keys. CPU (Te/Tp/Ts die channels) and GPU (Tg) \
groupings are inferred from community mappings, not Apple-defined core assignments. \
Derived: cpu_c/gpu_c are arithmetic means of available channels, peaks are the highest \
readings in this sample, not historical maxima. Ignore nonpositive or >150 °C readings. \
Battery TB0T and SSD/NAND TH0x are firmware readings, not averages of battery TB1T/TB2T \
or drive TH0A/TH0B. TW0P is wireless proximity. Fan list from FNum (null if unknown, \
empty if none); FnAc actual RPM, FnMn/Mx reported limits, not observed extrema. \
Fans can stop below minimum. PSTR is whole-system W (may lag), not wall or SoC power. \
PDTR (W), VD0R (V), ID0R (A) are DC input, not additive or necessarily simultaneous. \
Unsupported key types, failed reads and nonpositive system power are unavailable.";

// Case-sensitive sensor IDs present on Mac17,2. These are channel families, not
// topology: macmon's temperature groups include more than Stats' M5 subset.
// In particular, Ts1P and TsOP are not die readings.
const CPU: &[&str] = &[
    "Te04", "Te08", "Te0C", "Te0R", "Tp00", "Tp04", "Tp0C", "Tp0G", "Tp0O", "Tp0R", "Tp0X", "Tp0a",
    "Tp0p", "Tp0u", "Tp0y", "Tp12", "Tp16", "Tp1E", "Ts00", "Ts04", "Ts08", "Ts0C", "Ts0G", "Ts0K",
    "Ts0O", "Ts0R",
];
const GPU: &[&str] = &[
    "Tg04", "Tg0C", "Tg0G", "Tg0K", "Tg0O", "Tg0R", "Tg0U", "Tg0X", "Tg0d", "Tg0g", "Tg0j", "Tg0m",
    "Tg0p", "Tg12", "Tg16", "Tg1A", "Tg1I", "Tg1M", "Tg1Y", "Tg1c", "Tg1g", "Tg1o", "Tg1s",
];

#[derive(Serialize)]
pub struct Temperature {
    pub key: &'static str,
    pub c: Option<f64>,
}

#[derive(Serialize)]
pub struct Fan {
    pub index: u8,
    pub rpm: Option<f64>,
    pub min_rpm: Option<f64>,
    pub max_rpm: Option<f64>,
}

#[derive(Default, Serialize)]
pub struct Sample {
    pub cpu_c: Option<f64>,
    pub cpu_peak_c: Option<f64>,
    pub gpu_c: Option<f64>,
    pub gpu_peak_c: Option<f64>,
    pub battery_c: Option<f64>,
    pub ssd_c: Option<f64>,
    pub wireless_proximity_c: Option<f64>,
    pub fans: Option<Vec<Fan>>,
    pub system_w: Option<f64>,
    pub dc_in_w: Option<f64>,
    pub dc_in_v: Option<f64>,
    pub dc_in_a: Option<f64>,
    pub cpu_sensors: Option<Vec<Temperature>>,
    pub gpu_sensors: Option<Vec<Temperature>>,
    pub battery_sensors: Option<Vec<Temperature>>,
    pub ssd_sensors: Option<Vec<Temperature>>,
}

struct Channels(Vec<(&'static str, Key)>);

impl Channels {
    fn probe(smc: &Connection, names: &[&'static str]) -> Self {
        Self(
            names
                .iter()
                .filter_map(|&name| {
                    let key = smc.float_key(name.as_bytes().try_into().ok()?)?;
                    Some((name, key))
                })
                .collect(),
        )
    }

    fn read(&self, smc: &Connection) -> Option<Vec<Temperature>> {
        (!self.0.is_empty()).then(|| {
            self.0
                .iter()
                .map(|&(key, channel)| Temperature {
                    key,
                    c: temperature(smc, Some(channel)),
                })
                .collect()
        })
    }
}

fn temperature(smc: &Connection, key: Option<Key>) -> Option<f64> {
    smc.value(key?).filter(|&c| c > 0.0 && c <= 150.0)
}

fn summary(channels: Option<&[Temperature]>) -> (Option<f64>, Option<f64>) {
    let mut valid = channels.unwrap_or_default().iter().filter_map(|t| t.c);
    let Some(first) = valid.next() else {
        return (None, None);
    };
    let mut total = first;
    let mut peak = first;
    let mut count = 1;
    for c in valid {
        total += c;
        peak = peak.max(c);
        count += 1;
    }
    (Some(total / f64::from(count)), Some(peak))
}

struct FanKeys {
    index: u8,
    actual: Option<Key>,
    min: Option<Key>,
    max: Option<Key>,
}

struct Sensors {
    smc: Connection,
    cpu: Channels,
    gpu: Channels,
    battery: Channels,
    ssd: Channels,
    pack: Option<Key>,
    nand: Option<Key>,
    wireless: Option<Key>,
    fans: Option<Vec<FanKeys>>,
    system: Option<Key>,
    input_power: Option<Key>,
    voltage: Option<Key>,
    current: Option<Key>,
}

pub struct Collector(Option<Sensors>);

impl Default for Collector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector {
    pub fn new() -> Self {
        Self(Connection::open().map(|smc| Sensors {
            cpu: Channels::probe(&smc, CPU),
            gpu: Channels::probe(&smc, GPU),
            battery: Channels::probe(&smc, &["TB1T", "TB2T"]),
            ssd: Channels::probe(&smc, &["TH0A", "TH0B"]),
            pack: smc.float_key(*b"TB0T"),
            nand: smc.float_key(*b"TH0x"),
            wireless: smc.float_key(*b"TW0P"),
            fans: smc.fan_count().map(|count| {
                (0..count)
                    .map(|index| {
                        let id = b'0' + index;
                        FanKeys {
                            index,
                            actual: smc.float_key([b'F', id, b'A', b'c']),
                            min: smc.float_key([b'F', id, b'M', b'n']),
                            max: smc.float_key([b'F', id, b'M', b'x']),
                        }
                    })
                    .collect()
            }),
            system: smc.float_key(*b"PSTR"),
            input_power: smc.float_key(*b"PDTR"),
            voltage: smc.float_key(*b"VD0R"),
            current: smc.float_key(*b"ID0R"),
            smc,
        }))
    }

    pub fn sample(&mut self) -> Sample {
        let Some(s) = &self.0 else {
            return Sample::default();
        };
        let smc = &s.smc;
        let read = |key: Option<Key>| smc.value(key?);
        let rpm = |key| read(key).filter(|&v| v >= 0.0);
        let cpu_sensors = s.cpu.read(smc);
        let gpu_sensors = s.gpu.read(smc);
        let (cpu_c, cpu_peak_c) = summary(cpu_sensors.as_deref());
        let (gpu_c, gpu_peak_c) = summary(gpu_sensors.as_deref());
        Sample {
            cpu_c,
            cpu_peak_c,
            gpu_c,
            gpu_peak_c,
            cpu_sensors,
            gpu_sensors,
            battery_c: temperature(smc, s.pack),
            ssd_c: temperature(smc, s.nand),
            wireless_proximity_c: temperature(smc, s.wireless),
            battery_sensors: s.battery.read(smc),
            ssd_sensors: s.ssd.read(smc),
            fans: s.fans.as_ref().map(|fans| {
                fans.iter()
                    .map(|fan| Fan {
                        index: fan.index,
                        rpm: rpm(fan.actual),
                        min_rpm: rpm(fan.min),
                        max_rpm: rpm(fan.max).filter(|&v| v > 0.0),
                    })
                    .collect()
            }),
            system_w: read(s.system).filter(|&w| w > 0.0),
            dc_in_w: read(s.input_power),
            dc_in_v: read(s.voltage),
            dc_in_a: read(s.current),
        }
    }
}

fn number(value: Option<f64>, precision: usize) -> String {
    value.map_or_else(|| "n/a".into(), |v| format!("{v:.precision$}"))
}

impl Sample {
    pub fn power_lines(&self) -> Vec<String> {
        vec![
            format!("System (PSTR)  {} W", number(self.system_w, 2)),
            format!(
                "DC input       {} W   {} V   {} A",
                number(self.dc_in_w, 2),
                number(self.dc_in_v, 2),
                number(self.dc_in_a, 3)
            ),
        ]
    }

    pub fn lines(&self) -> Vec<String> {
        let c = |v| number(v, 1);
        let mut lines = vec![
            format!(
                "CPU  mean {} °C   hottest {} °C",
                c(self.cpu_c),
                c(self.cpu_peak_c)
            ),
            format!(
                "GPU  mean {} °C   hottest {} °C",
                c(self.gpu_c),
                c(self.gpu_peak_c)
            ),
            format!(
                "Battery {} °C   SSD {} °C   Wi-Fi prox. {} °C",
                c(self.battery_c),
                c(self.ssd_c),
                c(self.wireless_proximity_c)
            ),
        ];
        match self.fans.as_deref() {
            None => lines.push("Fans  n/a".into()),
            Some([]) => lines.push("Fans  none reported".into()),
            Some(fans) => lines.extend(fans.iter().map(|fan| {
                format!(
                    "Fan {}  {} RPM   min {}   max {}",
                    fan.index,
                    number(fan.rpm, 0),
                    number(fan.min_rpm, 0),
                    number(fan.max_rpm, 0)
                )
            })),
        }
        lines.extend(self.power_lines());
        for (label, sensors) in [
            ("Battery", &self.battery_sensors),
            ("SSD", &self.ssd_sensors),
            ("CPU", &self.cpu_sensors),
            ("GPU", &self.gpu_sensors),
        ] {
            for group in sensors.as_deref().unwrap_or_default().chunks(4) {
                let mut line = format!("{label} °C");
                for sensor in group {
                    let _ = write!(line, "  {} {}", sensor.key, c(sensor.c));
                }
                lines.push(line);
            }
        }
        lines
    }
}
