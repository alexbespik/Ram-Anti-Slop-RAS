use ras::{
    GIB,
    monitor::{SOURCES, Snapshot, Topic},
};
use serde::{Serialize, Serializer};
use std::io::{self, Write};

pub fn gib(bytes: impl Into<i128>) -> String {
    let value = bytes.into() as f64 / GIB as f64;
    if value != 0.0 && value.abs() < 0.005 {
        return if value < 0.0 { ">-0.01" } else { "<0.01" }.into();
    }
    format!("{value:.2}")
}

fn optional(bytes: Option<u64>) -> String {
    bytes.map(gib).unwrap_or_else(|| "n/a".into())
}

pub fn number(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".into(), |v| format!("{v:.1}"))
}

pub fn speed(value: Option<f64>) -> String {
    let Some(mut v) = value else {
        return "n/a".into();
    };
    for unit in ["B", "KiB", "MiB", "GiB"] {
        if v < 1024. || unit == "GiB" {
            return format!("{v:.1} {unit}/s");
        }
        v /= 1024.;
    }
    unreachable!()
}

fn memory(s: &Snapshot) -> Vec<String> {
    let f = &s.vm;
    let (m, b, r) = (&f.memory, &f.budget, &f.rates);
    let mut lines = vec![
        format!(
            "RAM {} GiB   pressure {}   swap {} / {} GiB",
            gib(m.physical),
            f.pressure.unwrap_or("n/a"),
            optional(f.swap.map(|x| x.used)),
            optional(f.swap.map(|x| x.total))
        ),
        format!(
            "Occupied {} GiB incl. files {}   free {} GiB",
            gib(m.occupied),
            gib(m.file),
            gib(m.strictly_free)
        ),
        format!(
            "Anonymous {}   wired {}   compressor {} GiB",
            gib(m.anonymous),
            gib(m.wired),
            gib(m.compressor)
        ),
        format!(
            "Compressed contents {} GiB logical",
            gib(m.logical_compressed)
        ),
        String::new(),
        format!(
            "CPU pageable estimate   {} GiB after {} GiB reserve",
            gib(b.pageable),
            gib(b.reserve)
        ),
        format!(
            "No eviction {} GiB   estimated reclaim {} GiB",
            gib(b.strict),
            gib(b.reclaimable)
        ),
        format!("Observed file displacement {} GiB", optional(b.observed)),
    ];
    lines.push(
        if matches!(f.pressure, Some("warning" | "critical")) || r.swapouts.is_some_and(|v| v > 0.)
        {
            "Pressure or swap-outs: defer large allocations."
        } else if b.pageable == 0 {
            "No margin under this policy. More would need new evidence."
        } else {
            "Replay scenario only; responsiveness is not guaranteed."
        }
        .into(),
    );
    lines.extend([
        format!(
            "Metal working set {} GiB recommended, not free",
            optional(s.silicon.as_ref().and_then(|x| x.metal_bytes))
        ),
        "Additional wired / GPU limit: unavailable".into(),
        String::new(),
        format!("Overlapping views · GiB · {} bytes/page", m.page_size),
        format!(
            "Mach free {} incl. speculative {}",
            gib(m.mach_free),
            gib(m.speculative)
        ),
        format!(
            "Active {}   inactive {}   purgeable {}",
            gib(m.active),
            gib(m.inactive),
            gib(m.purgeable)
        ),
        format!(
            "Inactive files {}   signed residual {}",
            optional(m.inactive_file),
            gib(m.residual)
        ),
        "Activity · pages/s · n/a = unavailable".into(),
        format!(
            "Page in/out {} / {}   swap in/out {} / {}",
            number(r.pageins),
            number(r.pageouts),
            number(r.swapins),
            number(r.swapouts)
        ),
        format!(
            "Compress/decompress {} / {}",
            number(r.compressions),
            number(r.decompressions)
        ),
    ]);
    lines
}

fn gpu_processes(s: &Snapshot, lines: &mut Vec<String>) {
    let Some(activity) = s.silicon.as_ref().and_then(|x| x.clients.as_ref()) else {
        lines.push("GPU client time: n/a".into());
        return;
    };
    let mut rows: Vec<_> = activity.by_pid.iter().collect();
    rows.sort_unstable_by(|a, b| b.1.gpu_ms_per_s.total_cmp(&a.1.gpu_ms_per_s));
    lines.push(format!(
        "\nGPU client time · ms/s · {} matched PIDs",
        rows.len()
    ));
    for (pid, client) in rows.into_iter().take(8) {
        lines.push(format!(
            "{:>8.2}  {:>6}  {}",
            client.gpu_ms_per_s, pid, client.name
        ));
    }
}

pub fn lines(s: &Snapshot, topic: Topic) -> Vec<String> {
    use Topic::*;
    match topic {
        Mem => memory(s),
        Cpu => {
            let mut lines = s.cpu.as_ref().unwrap().lines();
            lines.extend(s.silicon.as_ref().unwrap().cpu_lines());
            lines.push(format!(
                "CPU mean {} °C",
                number(s.sensors.as_ref().unwrap().cpu_c)
            ));
            lines
        }
        Gpu => {
            let mut lines = s.silicon.as_ref().unwrap().lines();
            lines.push(format!(
                "GPU mean {} °C",
                number(s.sensors.as_ref().unwrap().gpu_c)
            ));
            gpu_processes(s, &mut lines);
            lines
        }
        Sensors => s.sensors.as_ref().unwrap().lines(),
        Power => {
            let mut lines = s.sensors.as_ref().unwrap().power_lines();
            lines.push(format!(
                "CPU (Mach)     {} mW",
                number(s.cpu.as_ref().unwrap().cpu_mw)
            ));
            lines.extend(s.silicon.as_ref().unwrap().power_lines());
            lines
        }
        Battery => s.battery.as_ref().unwrap().lines(),
        Net => s.network.as_ref().unwrap().lines(),
        Disk => s.disk.as_ref().unwrap().lines(),
        Proc => {
            let mut lines = s.process.as_ref().unwrap().lines();
            gpu_processes(s, &mut lines);
            lines
        }
        Overview | Full => {
            let f = &s.vm;
            let m = &f.memory;
            let cpu = s.cpu.as_ref().unwrap();
            let sensors = s.sensors.as_ref().unwrap();
            let gpu = s.silicon.as_ref().unwrap();
            let load = cpu.load.map_or_else(
                || "n/a".into(),
                |[a, b, c]| format!("{a:.2}  {b:.2}  {c:.2}"),
            );
            let busy = cpu
                .busy_pct
                .map_or_else(String::new, |x| format!("{x:.1}%   "));
            vec![
                format!(
                    "RAM    {} / {} GiB occupied ({} files)   {} free",
                    gib(m.occupied),
                    gib(m.physical),
                    gib(m.file),
                    gib(m.strictly_free)
                ),
                format!(
                    "VM     {} pressure   {} GiB swap   {} GiB compressed physical",
                    f.pressure.unwrap_or("n/a"),
                    optional(f.swap.map(|x| x.used)),
                    gib(m.compressor)
                ),
                format!("CPU    {busy}load {load}   {} °C", number(sensors.cpu_c)),
                format!(
                    "GPU    {}%   {} °C",
                    number(gpu.busy_pct),
                    number(sensors.gpu_c)
                ),
                format!(
                    "Power  {} W system   {}% battery",
                    number(sensors.system_w),
                    number(s.battery.as_ref().unwrap().percent)
                ),
            ]
        }
    }
}

pub fn human(out: &mut impl Write, s: &Snapshot, topic: Topic, explain: bool) -> io::Result<()> {
    for line in lines(s, topic) {
        writeln!(out, "{line}")?;
    }
    if explain {
        writeln!(
            out,
            "\nSources and methods · {} ms Unix · rates need two samples",
            s.timestamp_ms
        )?;
        for m in s.vm.metrics() {
            writeln!(
                out,
                "  {} ({}, {}, {}): {} — {}. {}",
                m.key, m.quality, m.access, m.unit, m.source, m.method, m.limitations
            )?;
        }
        for (name, guide) in SOURCES {
            writeln!(out, "\n{name}: {guide}")?;
        }
    }
    Ok(())
}

struct Sources;
impl Serialize for Sources {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(SOURCES)
    }
}

#[derive(Serialize)]
struct Json<'a> {
    #[serde(flatten)]
    sample: &'a Snapshot,
    sources: Sources,
}

pub fn json(out: &mut impl Write, sample: &Snapshot) -> io::Result<()> {
    serde_json::to_writer(
        &mut *out,
        &Json {
            sample,
            sources: Sources,
        },
    )?;
    writeln!(out)
}
