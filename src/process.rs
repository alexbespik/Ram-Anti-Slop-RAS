use mach2::mach_time::{mach_absolute_time, mach_timebase_info};
use serde::Serialize;
use std::{cmp::Reverse, collections::HashMap, mem::MaybeUninit};

pub const GUIDE: &str = "Processes: private SDK libproc (proc_listallpids, proc_pid_rusage, proc_name) supplies per-PID accounting without task ports. proc_pidpath is read only for processes named node, to recognise LM Studio's bundled MLX engine; arguments and environments are never read. Probe rusage v6 on self, otherwise v0. Rows are live, readable tasks; skipped counts enumerated PIDs denied, exited or missing a name. A failed enumeration has skipped=null. The list and names are not atomic; OS names may be truncated, controls replaced. Measured footprint = ri_phys_footprint (task ledger charge including compressed memory), rss = ri_resident_size (resident bytes, can include shared mappings), both bytes. Neither sums to host RAM. CPU % = 100 × change in user + system Mach ticks divided by elapsed mach_absolute_time ticks for that PID, excluding children; 100% is one core. First observation, PID reuse (start time changed), reset or missing interval: n/a. interval_s uses the public Mach timebase. energy_nj is XNU's estimated cumulative CPU energy attributed to the task (v6, not device power); zero is ambiguous on unsupported kernels and omitted. Average mW = change in nJ / interval_s / 1e6. Human table: up to 15 largest footprints; JSON: all readable rows.";

#[derive(Serialize)]
pub struct Process {
    pub pid: i32,
    pub name: String,
    pub cpu_pct: Option<f64>,
    pub interval_s: Option<f64>,
    pub footprint: u64,
    pub rss: u64,
    pub energy_nj: Option<u64>,
    pub cpu_mw: Option<f64>,
    /// Inference runtime recognised from the executable path when the name is
    /// generic (LM Studio runs its MLX engine in its own bundled `node`).
    pub engine: Option<&'static str>,
}

/// Executable path of a `node` process, read only to recognise LM Studio's MLX
/// engine (`~/.lmstudio/.internal/utils/node`). Arguments are never read.
fn engine(pid: i32, name: &str) -> Option<&'static str> {
    if name != "node" {
        return None;
    }
    let mut path = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the advertised capacity is exactly the writable array size.
    let len = unsafe { libc::proc_pidpath(pid, path.as_mut_ptr().cast(), path.len() as u32) };
    let path = path.get(..usize::try_from(len).ok()?)?;
    path.windows(b"/.lmstudio/".len())
        .any(|w| w == b"/.lmstudio/")
        .then_some("LM Studio MLX engine")
}

#[derive(Default, Serialize)]
pub struct Sample {
    pub rows: Vec<Process>,
    pub skipped: Option<usize>,
}

// SDK sys/resource.h. libc currently stops at v4. v6 preserves its entire prefix;
// the tail after energy includes penergy, later metrics and reserved words.
const RUSAGE_INFO_V6: i32 = 6;
#[repr(C)]
struct Usage {
    base: libc::rusage_info_v4,
    flags: u64,
    perf: [u64; 4],
    energy_nj: u64,
    tail: [u64; 15],
}
const _: () = assert!(size_of::<Usage>() == 464);

fn usage(pid: i32, v6: bool) -> Option<Usage> {
    let flavor = if v6 {
        RUSAGE_INFO_V6
    } else {
        libc::RUSAGE_INFO_V0
    };
    let mut result = MaybeUninit::<Usage>::zeroed();
    // SAFETY: libproc takes a pointer to the record despite its void** prototype.
    // Both supported flavors fit; zero the remaining integer fields for v0.
    let rc = unsafe { libc::proc_pid_rusage(pid, flavor, result.as_mut_ptr().cast()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: all fields have integer representations and were initialized above.
    let usage = unsafe { result.assume_init() };
    (usage.base.ri_proc_exit_abstime == 0).then_some(usage)
}

pub(crate) fn safe_name(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).chars().map(|c| {
        if c.is_control() || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}') { '?' } else { c }
    }).collect()
}

fn name(pid: i32) -> Option<String> {
    let mut bytes = [0; 2 * libc::MAXCOMLEN + 1];
    // SAFETY: the advertised capacity is exactly the writable array size.
    let len = unsafe { libc::proc_name(pid, bytes.as_mut_ptr().cast(), bytes.len() as u32) };
    let bytes = bytes.get(..usize::try_from(len).ok()?)?;
    (!bytes.is_empty()).then(|| safe_name(bytes))
}

fn list(buffer: &mut Vec<i32>) -> Option<&[i32]> {
    loop {
        let bytes = i32::try_from(size_of_val(buffer.as_slice())).ok()?;
        // SAFETY: buffer has room for `bytes`; proc_listallpids returns a PID count, not bytes.
        let n = unsafe { libc::proc_listallpids(buffer.as_mut_ptr().cast(), bytes) };
        if n <= 0 {
            return None;
        }
        if (n as usize) < buffer.len() {
            return Some(&buffer[..n as usize]);
        }
        // A full reply can be truncated. The kernel's process limit bounds the table.
        buffer.resize(buffer.len() * 2, 0);
    }
}

struct Counters {
    start: u64,
    at: u64,
    user: u64,
    system: u64,
    energy_nj: Option<u64>,
}

impl Counters {
    fn elapsed(&self, old: &Self) -> Option<u64> {
        if self.start == 0 || self.start != old.start || self.at <= old.at {
            return None;
        }
        Some(self.at - old.at)
    }

    fn cpu_pct(&self, old: &Self, elapsed: u64) -> Option<f64> {
        let user = self.user.checked_sub(old.user)?;
        let system = self.system.checked_sub(old.system)?;
        Some(100.0 * (user as f64 + system as f64) / elapsed as f64)
    }
}

pub struct Collector {
    v6: bool,
    seconds_per_tick: Option<f64>,
    pids: Vec<i32>,
    previous: HashMap<i32, Counters>,
    current: HashMap<i32, Counters>,
}

impl Default for Collector {
    fn default() -> Self {
        Self::new()
    }
}

impl Collector {
    pub fn new() -> Self {
        let mut tb = mach_timebase_info::default();
        // SAFETY: one valid timebase output. CPU percentages need no conversion.
        let rc = unsafe { mach_timebase_info(&mut tb) };
        Self {
            v6: usage(std::process::id() as i32, true).is_some(),
            seconds_per_tick: (rc == 0 && tb.numer > 0 && tb.denom > 0)
                .then(|| f64::from(tb.numer) / f64::from(tb.denom) * 1e-9),
            pids: vec![0; 1024],
            previous: HashMap::new(),
            current: HashMap::new(),
        }
    }

    pub fn sample(&mut self) -> Sample {
        let Some(pids) = list(&mut self.pids) else {
            self.previous.clear();
            return Sample::default();
        };
        let mut rows = Vec::with_capacity(self.previous.len());
        for &pid in pids {
            let Some(usage) = usage(pid, self.v6) else {
                continue;
            };
            let base = &usage.base;
            let now = Counters {
                start: base.ri_proc_start_abstime,
                // SAFETY: public read-only clock, same units as ri_{user,system}_time.
                at: unsafe { mach_absolute_time() },
                user: base.ri_user_time,
                system: base.ri_system_time,
                energy_nj: (self.v6 && usage.energy_nj > 0).then_some(usage.energy_nj),
            };
            let Some(name) = name(pid) else {
                continue;
            };
            let interval = self
                .previous
                .get(&pid)
                .and_then(|old| Some((old, now.elapsed(old)?)));
            let cpu_pct = interval.and_then(|(old, dt)| now.cpu_pct(old, dt));
            let interval_s = interval.and_then(|(_, dt)| Some(dt as f64 * self.seconds_per_tick?));
            let cpu_mw = interval.and_then(|(old, _)| {
                let nj = now.energy_nj?.checked_sub(old.energy_nj?)?;
                Some(nj as f64 / interval_s? / 1e6)
            });
            rows.push(Process {
                pid,
                engine: engine(pid, &name),
                name,
                cpu_pct,
                interval_s,
                footprint: base.ri_phys_footprint,
                rss: base.ri_resident_size,
                energy_nj: now.energy_nj,
                cpu_mw,
            });
            self.current.insert(pid, now);
        }
        self.previous.clear();
        std::mem::swap(&mut self.previous, &mut self.current);
        Sample {
            skipped: Some(pids.len() - rows.len()),
            rows,
        }
    }
}

impl Sample {
    pub fn lines(&self) -> Vec<String> {
        let Some(skipped) = self.skipped else {
            return vec!["Process list: n/a".into()];
        };
        let mut out = vec![format!(
            "{} readable, {skipped} skipped; largest footprints",
            self.rows.len()
        )];
        let mut top: Vec<_> = self.rows.iter().collect();
        let key = |row: &&Process| (Reverse(row.footprint), row.pid);
        if top.len() > 15 {
            top.select_nth_unstable_by_key(15, key);
            top.truncate(15);
        }
        top.sort_unstable_by_key(key);
        out.push("  PID   CPU% Foot MiB  RSS MiB  CPU mW  Name".into());
        let value = |v: Option<f64>| v.map_or_else(|| "n/a".into(), |v| format!("{v:.1}"));
        for p in top {
            out.push(format!(
                "{:5} {:>6} {:8.1} {:8.1} {:>7}  {:.20}",
                p.pid,
                value(p.cpu_pct),
                p.footprint as f64 / 1048576.0,
                p.rss as f64 / 1048576.0,
                value(p.cpu_mw),
                p.name
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_and_resets_do_not_create_process_spikes() {
        let old = Counters {
            start: 7,
            at: 100,
            user: 60,
            system: 20,
            energy_nj: None,
        };
        let mut now = Counters {
            start: 8,
            at: 200,
            user: 210,
            system: 70,
            energy_nj: None,
        };
        assert_eq!(now.elapsed(&old), None);
        now.start = old.start;
        assert_eq!(now.cpu_pct(&old, now.elapsed(&old).unwrap()), Some(200.0));
        now.system = 0;
        assert_eq!(now.cpu_pct(&old, now.elapsed(&old).unwrap()), None);
    }

    #[test]
    fn names_cannot_emit_terminal_commands() {
        assert_eq!(safe_name(b"abc\x1b[2J\r\n\xc2\x9b"), "abc?[2J???");
        assert_eq!(safe_name("a\0b\u{202e}c".as_bytes()), "a?b?c");
    }
}
