use mach2::{
    mach_host::host_processor_info, mach_init::mach_host_self, mach_port::mach_port_deallocate,
    port::mach_port_t, traps::mach_task_self, vm::mach_vm_deallocate,
};
use serde::Serialize;
use std::{
    ffi::{CStr, CString},
    ptr, slice,
    time::Instant,
};

use mach2::processor_info::{PROCESSOR_CPU_COUNTERS_INFO, processor_cpu_counters_info as Native};

pub const GUIDE: &str = "CPU: public Mach host_processor_info. Prefer PROCESSOR_CPU_COUNTERS_INFO (Mach absolute ticks); fall back to PROCESSOR_CPU_LOAD_INFO (XNU: 10 ms ticks, individually wrapping 32-bit counters). Measured ticks are current sums by mode. User includes nice where separately counted. Derived interval percentages divide state tick changes by all changed ticks, summed before division for the machine. Busy = user + system. Cores are busy percentages in Mach reply order, not mapped to performance levels. No baseline, discontinuity or no advancing ticks: n/a. Short intervals are quantized. interval_s is elapsed monotonic seconds. cpu_mw is estimated average CPU power: sum of per-core energy changes (nJ) / interval_s / 1e6, only if all cores report nonzero cumulative energy. Not additive to IOReport or device power. Public getloadavg: system load averages over 1/5/15 minutes, not percentages. Topology at initialization: public sysctl hw.{physicalcpu_max,logicalcpu_max,nperflevels} and hw.perflevelN maximum counts this boot; optional undocumented .name labels read as reported. Deprecated hw.cpufrequency is not a live clock and is not used.";

type Counters = [u64; 4];

#[derive(Clone, Copy)]
struct Reading {
    ticks: Counters,
    energy_nj: Option<u64>,
}

impl From<Native> for Reading {
    fn from(v: Native) -> Self {
        Self {
            ticks: [v.user_time_mach, v.system_time_mach, v.idle_time_mach, 0],
            energy_nj: (v.energy_nj != 0).then_some(v.energy_nj),
        }
    }
}

impl From<[u32; 4]> for Reading {
    fn from(v: [u32; 4]) -> Self {
        Self {
            ticks: v.map(u64::from),
            energy_nj: None,
        }
    }
}

#[derive(Default, Serialize)]
pub struct Ticks {
    pub user: u64,
    pub system: u64,
    pub idle: u64,
    pub nice: Option<u64>,
}

impl Ticks {
    // mach/machine.h: USER, SYSTEM, IDLE, NICE.
    fn add(&mut self, [user, system, idle, nice]: Counters) {
        self.user += user;
        self.system += system;
        self.idle += idle;
        *self.nice.get_or_insert(0) += nice;
    }

    fn percentages(&self) -> Option<(f64, f64, f64)> {
        let user = self.user + self.nice.unwrap_or_default();
        let busy = user + self.system;
        let total = busy + self.idle;
        let pct = |n| 100.0 * n as f64 / total as f64;
        (total != 0).then(|| (pct(busy), pct(user), pct(self.system)))
    }
}

#[derive(Clone, Serialize)]
pub struct Level {
    pub name: Option<String>,
    pub physical_max: Option<u32>,
    pub logical_max: Option<u32>,
}

#[derive(Serialize)]
pub struct Sample {
    pub cpu_mw: Option<f64>,
    pub tick_unit: Option<&'static str>,
    pub busy_pct: Option<f64>,
    pub user_pct: Option<f64>,
    pub system_pct: Option<f64>,
    pub interval_s: Option<f64>,
    pub cores: Vec<Option<f64>>,
    pub ticks: Option<Ticks>,
    pub load: Option<[f64; 3]>,
    pub physical_max: Option<u32>,
    pub logical_max: Option<u32>,
    pub levels: Option<Vec<Level>>,
}

fn read_key(key: &CStr, buf: &mut [u8]) -> Option<usize> {
    let mut len = buf.len();
    // SAFETY: sized writable output and no input, so the operation is read-only.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len <= buf.len()).then_some(len)
}

fn count(key: &CStr) -> Option<u32> {
    let mut bytes = [0; 4];
    (read_key(key, &mut bytes)? == bytes.len()).then(|| u32::from_ne_bytes(bytes))
}

fn level(index: u32) -> Level {
    let key = |field: &str| CString::new(format!("hw.perflevel{index}.{field}")).unwrap();
    let mut bytes = [0; 128];
    let name = read_key(&key("name"), &mut bytes)
        .and_then(|n| CStr::from_bytes_until_nul(&bytes[..n]).ok())
        .and_then(|s| s.to_str().ok())
        .filter(|s| !s.is_empty() && !s.contains(char::is_control))
        .map(str::to_owned);
    Level {
        name,
        physical_max: count(&key("physicalcpu_max")),
        logical_max: count(&key("logicalcpu_max")),
    }
}

fn load() -> Option<[f64; 3]> {
    let mut averages = [0.0; 3];
    // SAFETY: storage for all three requested doubles.
    let n = unsafe { libc::getloadavg(averages.as_mut_ptr(), 3) };
    (n == 3).then_some(averages)
}

fn delta(now: Counters, old: Counters, legacy: bool) -> Option<Counters> {
    let mut result = [0; 4];
    for i in 0..4 {
        result[i] = if legacy {
            // A small wrap is possible after long uptime; reject apparent backwards jumps.
            let n = (now[i] as u32).wrapping_sub(old[i] as u32);
            if n > i32::MAX as u32 {
                return None;
            }
            n as u64
        } else {
            now[i].checked_sub(old[i])?
        };
    }
    Some(result)
}

pub struct Collector {
    host: mach_port_t,
    physical_max: Option<u32>,
    logical_max: Option<u32>,
    levels: Option<Vec<Level>>,
    legacy: bool,
    previous: Vec<Reading>,
    last: Option<Instant>,
}

impl Default for Collector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector {
    pub fn new() -> Self {
        Self {
            // SAFETY: one send right retained until drop.
            host: unsafe { mach_host_self() },
            physical_max: count(c"hw.physicalcpu_max"),
            logical_max: count(c"hw.logicalcpu_max"),
            levels: count(c"hw.nperflevels").map(|n| (0..n).map(level).collect()),
            previous: Vec::new(),
            last: None,
            legacy: false,
        }
    }

    pub fn sample(&mut self) -> Sample {
        let mut sample = Sample {
            busy_pct: None,
            user_pct: None,
            system_pct: None,
            interval_s: None,
            tick_unit: None,
            cpu_mw: None,
            cores: Vec::new(),
            ticks: None,
            load: load(),
            physical_max: self.physical_max,
            logical_max: self.logical_max,
            levels: self.levels.clone(),
        };
        if !self.legacy && !self.read(&mut sample) {
            self.legacy = true;
            self.previous.clear();
            self.last = None;
        }
        if self.legacy && !self.read(&mut sample) {
            self.previous.clear();
            self.last = None;
        }
        sample
    }

    fn read(&mut self, sample: &mut Sample) -> bool {
        let mut data = ptr::null_mut();
        let (mut n, mut words) = (0, 0);
        let flavor = if self.legacy {
            libc::PROCESSOR_CPU_LOAD_INFO
        } else {
            PROCESSOR_CPU_COUNTERS_INFO
        };
        // SAFETY: valid host right and output locations; Mach supplies an out-of-line mapping.
        let rc = unsafe { host_processor_info(self.host, flavor, &mut n, &mut data, &mut words) };
        if rc != 0 || data.is_null() {
            return false;
        }
        let bytes = u64::from(words) * size_of::<i32>() as u64;
        let n = n as usize;
        let stride = if self.legacy {
            size_of::<[u32; 4]>()
        } else {
            size_of::<Native>()
        };
        if n > 0 && bytes == (n * stride) as u64 {
            // SAFETY: page-aligned mapping with exactly n records of the requested flavor.
            // Both borrowed slices expire before deallocation.
            if self.legacy {
                let counters = unsafe { slice::from_raw_parts(data.cast::<[u32; 4]>(), n) };
                self.update(sample, counters);
            } else {
                let counters = unsafe { slice::from_raw_parts(data.cast::<Native>(), n) };
                self.update(sample, counters);
            }
        }
        // SAFETY: release only the returned VM mapping, with the count converted to bytes.
        unsafe { mach_vm_deallocate(mach_task_self(), data as u64, bytes) };
        sample.ticks.is_some()
    }

    fn update<T: Copy + Into<Reading>>(&mut self, sample: &mut Sample, counters: &[T]) {
        let now = Instant::now();
        let mut raw = Ticks::default();
        let mut total = Ticks::default();
        let mut energy = Some(0u64);
        let same_size = self.previous.len() == counters.len();
        let mut valid = same_size;
        if !same_size {
            self.previous.clear();
        }
        sample.cores.reserve(counters.len());
        for (i, &current) in counters.iter().enumerate() {
            let current = current.into();
            raw.add(current.ticks);
            if !same_size {
                self.previous.push(current);
                sample.cores.push(None);
                continue;
            }
            let old = std::mem::replace(&mut self.previous[i], current);
            energy = energy
                .and_then(|sum| sum.checked_add(current.energy_nj?.checked_sub(old.energy_nj?)?));
            let changes = delta(current.ticks, old.ticks, self.legacy);
            valid &= changes.is_some();
            sample.cores.push(changes.and_then(|changes| {
                total.add(changes);
                let mut core = Ticks::default();
                core.add(changes);
                core.percentages().map(|p| p.0)
            }));
        }
        if valid {
            sample.interval_s = self
                .last
                .map(|last| now.duration_since(last).as_secs_f64())
                .filter(|v| *v > 0.0);
            sample.cpu_mw = sample
                .interval_s
                .and_then(|s| Some(energy? as f64 / s / 1e6));
            if let Some((busy, user, system)) = total.percentages() {
                sample.busy_pct = Some(busy);
                sample.user_pct = Some(user);
                sample.system_pct = Some(system);
            }
        } else {
            sample.cores.fill(None);
        }
        sample.tick_unit = Some(if self.legacy { "10ms" } else { "mach_absolute" });
        if !self.legacy {
            raw.nice = None;
        }
        sample.ticks = Some(raw);
        self.last = Some(now);
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        // SAFETY: balances mach_host_self, not the cached task port.
        unsafe { mach_port_deallocate(mach_task_self(), self.host) };
    }
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        let pct = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |v| format!("{v:.1}%"));
        let num = |v: Option<u32>| v.map_or_else(|| "n/a".into(), |v| v.to_string());
        let mut out = vec![
            format!(
                "Busy {}   User {}   System {}",
                pct(self.busy_pct),
                pct(self.user_pct),
                pct(self.system_pct)
            ),
            self.load.map_or_else(
                || "Load: n/a".into(),
                |[a, b, c]| format!("Load 1/5/15 min: {a:.2}  {b:.2}  {c:.2}"),
            ),
            format!(
                "Boot maximum: {} physical, {} logical",
                num(self.physical_max),
                num(self.logical_max)
            ),
        ];
        if let Some(levels) = &self.levels {
            for (i, l) in levels.iter().enumerate() {
                out.push(format!(
                    "Level {i} {}: {} physical, {} logical",
                    l.name.as_deref().unwrap_or("n/a"),
                    num(l.physical_max),
                    num(l.logical_max)
                ));
            }
        } else {
            out.push("Performance levels: n/a".into());
        }
        for (i, group) in self.cores.chunks(5).enumerate() {
            let mut line = format!("CPU {:2}-{:2}", i * 5, i * 5 + group.len() - 1);
            for &core in group {
                line.push_str(&format!(" {:>6}", pct(core)));
            }
            out.push(line);
        }
        if let Some(mw) = self.cpu_mw {
            out.push(format!("CPU energy rate (Mach): {:.3} W", mw / 1000.0));
        }
        if let Some(t) = &self.ticks {
            out.push(format!(
                "Ticks ({}): user {}",
                self.tick_unit.unwrap_or("n/a"),
                t.user
            ));
            out.push(format!("System {}  idle {}", t.system, t.idle));
            if let Some(nice) = t.nice {
                out.push(format!("Nice {nice}"));
            }
        } else {
            out.push("Logical CPUs and ticks: n/a".into());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_wrap_is_not_a_reset() {
        let current = [1, 7, 10, 2];
        assert_eq!(
            delta(current, [u32::MAX as u64, 6, 9, 2], true),
            Some([2, 1, 1, 0])
        );
        assert_eq!(delta(current, [5, 6, 9, 2], true), None);
        assert_eq!(delta(current, [u32::MAX as u64, 6, 9, 2], false), None);
    }

    #[test]
    fn machine_load_weights_ticks_not_core_percentages() {
        let mut ticks = Ticks::default();
        assert_eq!(ticks.percentages(), None);
        ticks.add([1, 2, 0, 1]);
        ticks.add([0, 0, 6, 0]);
        assert_eq!(ticks.percentages(), Some((40.0, 20.0, 20.0)));
    }
}
