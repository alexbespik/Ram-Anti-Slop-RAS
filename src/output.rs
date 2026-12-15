use ras::{
    GIB,
    llm::{self, Assessment, Capacity, KvType, Library, Model},
    monitor::{SOURCES, Snapshot, Topic},
    process::Process,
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

/// One-line health verdict shared by the CLI, TUI and native detail view.
pub fn verdict(f: &ras::Frame) -> &'static str {
    let b = &f.budget;
    if matches!(f.pressure, Some("critical")) {
        "Critical pressure: close apps before allocating more."
    } else if matches!(f.pressure, Some("warning")) || f.rates.swapouts.is_some_and(|v| v > 0.) {
        "Pressure or swap-outs: defer large allocations."
    } else if b.headroom > 0 {
        "Headroom is reclaimable without swap; cache eviction costs re-reads."
    } else if b.stretch.is_some_and(|n| n > 0) {
        "Beyond the reserve: more needs compressing idle apps."
    } else {
        "No margin above the reserve: close apps before large allocations."
    }
}

fn memory(s: &Snapshot) -> Vec<String> {
    let f = &s.vm;
    let (m, b, r) = (&f.memory, &f.budget, &f.rates);
    let onsets = m.pressure(b).forecast(m.physical, 0);
    vec![
        format!(
            "RAM {} GiB   pressure {}   swap {} / {} GiB",
            gib(m.physical),
            f.pressure.unwrap_or("n/a"),
            optional(f.swap.map(|x| x.used)),
            optional(f.swap.map(|x| x.total))
        ),
        String::new(),
        format!(
            "Available   {:>6} GiB  = free {} + file cache {} + purgeable {}",
            gib(b.available),
            gib(b.free),
            gib(b.file_cache),
            gib(b.purgeable)
        ),
        format!(
            "  cold      {:>6} GiB  free + inactive files {} + purgeable",
            optional(b.cold),
            optional(m.inactive_file)
        ),
        format!(
            "  compress  {:>6} GiB  est. from idle anonymous {} GiB at {} : 1",
            optional(b.compressible),
            optional(b.compressible_source),
            b.ratio.map_or_else(|| "n/a".into(), |r| format!("{r:.2}"))
        ),
        format!(
            "Headroom    {:>6} GiB  available − {} GiB reserve   stretch {} GiB",
            gib(b.headroom),
            gib(b.reserve),
            optional(b.stretch)
        ),
        format!(
            "Load before {:>6} GiB  compression · pressure {} · swap {} (GPU/wired memory, XNU thresholds)",
            optional(onsets.compression_at),
            optional(onsets.warning_at),
            optional(onsets.swap_at)
        ),
        format!(
            "Used        {:>6} GiB  total − available = apps {} + wired {} + compressor {} + other {}",
            gib(b.in_use),
            gib(m.anonymous.saturating_sub(b.purgeable)),
            gib(m.wired),
            gib(m.compressor),
            gib(m.residual)
        ),
        verdict(f).into(),
        format!(
            "Metal working set {} GiB recommended (GPU guidance, not free memory)",
            optional(s.silicon.as_ref().and_then(|x| x.metal_bytes))
        ),
        String::new(),
        format!("Overlapping views · GiB · {} bytes/page", m.page_size),
        format!(
            "Mach free {} incl. speculative {}   strictly free {}",
            gib(m.mach_free),
            gib(m.speculative),
            gib(m.strictly_free)
        ),
        format!(
            "Anonymous {}   file-backed {}   compressed contents {} logical",
            gib(m.anonymous),
            gib(m.file),
            gib(m.logical_compressed)
        ),
        format!(
            "Active {}   inactive {}   purgeable {}",
            gib(m.active),
            gib(m.inactive),
            gib(m.purgeable)
        ),
        format!(
            "Kernel pressure input {} GiB ({:.0}%: active + inactive + free)",
            gib(b.pressure_input),
            b.pressure_input as f64 * 100. / m.physical as f64
        ),
        format!(
            "Occupied {}   signed residual {}",
            gib(m.occupied),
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
    ]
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
        Llm => running_lines(s),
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
            let b = &f.budget;
            vec![
                format!(
                    "RAM    {} GiB available of {}   free {} · file cache {} · purgeable {}",
                    gib(b.available),
                    gib(m.physical),
                    gib(b.free),
                    gib(b.file_cache),
                    gib(b.purgeable)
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

pub fn growth(bytes: u64) -> String {
    if bytes == 0 { "—".into() } else { gib(bytes) }
}

/// Compact token counts: 8192 → 8k.
pub fn tokens(n: Option<u64>) -> String {
    match n {
        None => "—".into(),
        Some(n) if n >= 1024 => format!("{}k", n / 1024),
        Some(n) => n.to_string(),
    }
}

pub struct LlmView {
    pub library: Library,
    /// One context for every model; None: each runtime's default.
    pub context: Option<u64>,
    pub kv: KvType,
}

impl LlmView {
    pub fn capacity(s: &Snapshot) -> Capacity {
        Capacity::new(
            &s.vm.memory,
            &s.vm.budget,
            s.silicon.as_ref().and_then(|x| x.metal_bytes),
        )
    }

    /// The context a model is assessed at and where it came from.
    pub fn context(&self, m: &Model, metal: Option<u64>) -> (u64, &'static str) {
        match self.context {
            Some(n) => (n, "--ctx"),
            None => m
                .runtime_context(metal)
                .unwrap_or((llm::FALLBACK_CONTEXT, "not known: RAS default")),
        }
    }

    /// Models sorted by weights, each assessed against this snapshot.
    pub fn rows(&self, s: &Snapshot) -> Vec<(&Model, Assessment)> {
        let capacity = Self::capacity(s);
        let mut rows: Vec<_> = self
            .library
            .models
            .iter()
            .map(|m| {
                let (context, _) = self.context(m, capacity.gpu);
                (m, m.assess(&capacity, context, self.kv))
            })
            .collect();
        rows.sort_by(|a, b| a.0.weights.cmp(&b.0.weights).then(a.0.name.cmp(&b.0.name)));
        rows
    }
}

/// Inference processes holding a model or using the GPU (by name, or LM Studio's
/// MLX engine by path), largest footprint first. Idle launchers and helpers,
/// under 512 MiB and without GPU time (LM Studio's app: 0.27 GiB), are left out.
pub fn running(s: &Snapshot) -> Vec<(&Process, Option<f64>)> {
    let Some(p) = &s.process else {
        return Vec::new();
    };
    let gpu = s.silicon.as_ref().and_then(|x| x.clients.as_ref());
    let mut rows: Vec<_> = p
        .rows
        .iter()
        .filter(|p| p.engine.is_some() || llm::is_inference(&p.name))
        .map(|p| {
            (
                p,
                gpu.and_then(|g| g.by_pid.get(&p.pid))
                    .map(|c| c.gpu_ms_per_s),
            )
        })
        .filter(|(p, gpu)| p.footprint >= 512 << 20 || gpu.is_some_and(|ms| ms > 1.0))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.0.footprint));
    rows
}

fn running_lines(s: &Snapshot) -> Vec<String> {
    let rows = running(s);
    let mut lines = vec![format!(
        "Running inference processes holding memory: {}",
        if rows.is_empty() { "none" } else { "" }
    )];
    for (p, gpu) in rows {
        lines.push(format!(
            "  {:>6}  {:<24.24} footprint {:>6} GiB   GPU {:>7} ms/s   CPU {:>6}%",
            p.pid,
            p.engine.unwrap_or(&p.name),
            gib(p.footprint),
            number(gpu),
            number(p.cpu_pct)
        ));
    }
    lines
}

pub fn llm_lines(s: &Snapshot, view: &LlmView) -> Vec<String> {
    let c = LlmView::capacity(s);
    let b = &s.vm.budget;
    // Where each assessed context came from, once per distinct setting.
    let mut contexts: Vec<(&str, u64)> = Vec::new();
    for m in &view.library.models {
        let (n, source) = view.context(m, c.gpu);
        if !contexts.contains(&(source, n)) {
            contexts.push((source, n));
        }
    }
    let contexts = contexts
        .iter()
        .map(|(source, n)| format!("{} {source}", tokens(Some(*n))))
        .collect::<Vec<_>>()
        .join(", ");
    let mut lines = vec![
        format!(
            "Local models · KV {} · pressure {} · context: {}",
            view.kv.name(),
            s.vm.pressure.unwrap_or("n/a"),
            if contexts.is_empty() {
                "none"
            } else {
                &contexts
            }
        ),
        format!(
            "Load GiB before: compression {} · pressure {} · swap {} · apps closed {} (− {} GiB reserve) · Metal working set {}",
            optional(c.onsets.compression_at),
            optional(c.onsets.warning_at),
            optional(c.onsets.swap_at),
            gib(c.machine),
            gib(b.reserve),
            optional(c.gpu)
        ),
        String::new(),
        format!(
            "{:<34} {:<5} {:<6} {:>5} {:>8} {:>6} {:>11} {:>6}  {:<11} {:>6} {:>6}",
            "Model",
            "Store",
            "Quant",
            "Ctx",
            "Weights",
            "KV",
            "Need GiB",
            "+grow",
            "If loaded",
            "ctx now",
            "best"
        ),
    ];
    let rows = view.rows(s);
    if rows.is_empty() {
        lines.push("No models found in LM Studio, Ollama or Hugging Face stores.".into());
    }
    let mut notes: Vec<&str> = Vec::new();
    for (m, a) in rows {
        let mut marks = String::new();
        for note in m
            .notes
            .iter()
            .copied()
            .chain(m.layers.as_ref().err().copied())
        {
            let index = notes.iter().position(|n| *n == note).unwrap_or_else(|| {
                notes.push(note);
                notes.len() - 1
            });
            marks.push_str(&format!("[{}]", index + 1));
        }
        let source = match m.source {
            "lmstudio" => "lms",
            "huggingface" => "hf",
            other => other,
        };
        lines.push(format!(
            "{:<34.34} {:<5} {:<6.6} {:>5} {:>8} {:>6} {:>11} {:>6}  {:<11} {:>6} {:>6} {marks}",
            m.name,
            source,
            m.quant.as_deref().unwrap_or("?"),
            tokens(Some(a.need.context)),
            gib(m.weights),
            a.need.kv.map_or_else(|| "?".into(), gib),
            format!("{}–{}", gib(a.need.low), gib(a.need.high)),
            growth(a.need.growth),
            a.outcome(),
            tokens(a.max_context_now),
            tokens(a.max_context_best),
        ));
    }
    for (i, note) in notes.iter().enumerate() {
        lines.push(format!("[{}] {note}", i + 1));
    }
    if !view.library.skipped.is_empty() {
        lines.push(format!(
            "{} candidate(s) skipped as unreadable or unsupported; see --json.",
            view.library.skipped.len()
        ));
    }
    lines.push(String::new());
    lines.extend(running_lines(s));
    lines.push(
        "Ctx = the context each runtime loads the model with unless you change it (LM Studio's default context setting; Ollama's default for this Mac's GPU memory or a Modelfile num_ctx; 8k when unknown); --ctx sets one for all. Need = weights + KV + overhead right after filling the context. +grow = what the runtime adds over later turns and conversations (prompt caches, checkpoints). If loaded = macOS's response to need high + grow now, from its own compressor thresholds: fits now (free memory and file cache), compresses (idle apps, normal pressure), pressure (warning), swaps N GiB (close apps first). ctx now = largest context that keeps pressure normal without swap; best = with other apps closed. Running models are already in use. Estimates, not guarantees."
            .into(),
    );
    lines
}

#[derive(Serialize)]
struct LlmModel<'a> {
    #[serde(flatten)]
    model: &'a Model,
    kv_layout: Option<&'static str>,
    context_source: &'static str,
    #[serde(flatten)]
    assessment: Assessment,
}

#[derive(Serialize)]
struct RunningJson<'a> {
    pid: i32,
    name: &'a str,
    footprint: u64,
    rss: u64,
    cpu_pct: Option<f64>,
    gpu_ms_per_s: Option<f64>,
}

#[derive(Serialize)]
struct LlmJson<'a> {
    timestamp_ms: u64,
    /// The `--ctx` override; null: each model's runtime default (`need.context`).
    context: Option<u64>,
    kv_type: KvType,
    capacity: Capacity,
    available: u64,
    reserve: u64,
    pressure: Option<&'static str>,
    models: Vec<LlmModel<'a>>,
    skipped: &'a [(std::path::PathBuf, String)],
    running: Vec<RunningJson<'a>>,
    method: &'static str,
}

pub fn llm_json(out: &mut impl Write, s: &Snapshot, view: &LlmView) -> io::Result<()> {
    let b = &s.vm.budget;
    serde_json::to_writer(
        &mut *out,
        &LlmJson {
            timestamp_ms: s.timestamp_ms,
            context: view.context,
            kv_type: view.kv,
            capacity: LlmView::capacity(s),
            available: b.available,
            reserve: b.reserve,
            pressure: s.vm.pressure,
            models: view
                .rows(s)
                .into_iter()
                .map(|(model, assessment)| LlmModel {
                    model,
                    kv_layout: model.layers.as_ref().err().copied(),
                    context_source: view
                        .context(model, s.silicon.as_ref().and_then(|x| x.metal_bytes))
                        .1,
                    assessment,
                })
                .collect(),
            skipped: &view.library.skipped,
            running: running(s)
                .into_iter()
                .map(|(p, gpu)| RunningJson {
                    pid: p.pid,
                    name: &p.name,
                    footprint: p.footprint,
                    rss: p.rss,
                    cpu_pct: p.cpu_pct,
                    gpu_ms_per_s: gpu,
                })
                .collect(),
            method: llm::GUIDE,
        },
    )?;
    writeln!(out)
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
