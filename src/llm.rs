//! Local LLM memory estimates. Reads GGUF headers, model configs and file
//! sizes only: never loads, downloads, runs or contacts a model server.
mod gguf;

use crate::{Budget, GIB, Memory};
use serde::Serialize;
use serde_json::Value as Json;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const GUIDE: &str = "llm: weights = model file bytes (GGUF tensor data incl. header; MLX/safetensors shard sizes; vision projectors added when found beside a GGUF or in an Ollama manifest). KV cache = Σ over attention layers of kv_heads × (key_len + value_len) × cells × element bytes, from GGUF metadata or config.json. Cells = context padded to 256; sliding-window layers hold min(context, window), plus a 1024-token micro-batch for GGUF (Ollama's -ub 1024; llama.cpp's default 512 is smaller). Recurrent or convolution layers hold no KV; their small state is not counted. MLA (latent attention) KV is not modeled: shown unavailable. Element bytes: f16 2, q8_0 34/32, q4_0 18/32. Overhead is a range fitted to filled-context load tests: low 0.10 GiB; high for GGUF 0.35 GiB + vocab × 2 KiB + 8 KiB per context token (llama.cpp compute buffers grew 4–9 KiB/token), for MLX 0.7 GiB + vocab × 8 KiB (f32 logits of a 2048-token prefill chunk) + the KV size again (LM Studio's MLX engine held ~2× KV once filled). A GGUF vision projector adds 360 MiB of encoder compute. Ollama models add their manifest's draft (speculative) model with its KV and compute (vocab × 1 KiB + 4 KiB per context token), and growth up to 8 GiB: llama-server keeps the previous conversation's state in a RAM prompt cache whenever a new one starts (default --cache-ram 8192 MiB). sustained = high + growth. fit compares sustained with headroom (available − reserve: fits now), then available + estimated compression with no reserve (tight: expect pressure), then the low end with the machine limit (physical − wired − reserve: close apps), all capped by Metal's recommended working set for full GPU offload (over GPU). Running models are already counted as in use. Process matches use names only.";

/// Element storage per 32 values, in bytes.
#[derive(Clone, Copy, PartialEq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvType {
    F16,
    Q8_0,
    Q4_0,
}

impl KvType {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "f16" | "bf16" => Self::F16,
            "q8_0" | "q8" | "8bit" => Self::Q8_0,
            "q4_0" | "q4" | "4bit" => Self::Q4_0,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
    fn bytes_per_32(self) -> u64 {
        match self {
            Self::F16 => 64,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
        }
    }
}

/// One attention layer's cache shape. `window` = cells kept by a sliding layer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Layer {
    pub kv_heads: u64,
    pub key_len: u64,
    pub value_len: u64,
    pub window: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Gguf,
    Mlx,
    Safetensors,
}

#[derive(Debug, Serialize)]
pub struct Model {
    pub name: String,
    pub source: &'static str,
    pub format: Format,
    pub path: PathBuf,
    pub quant: Option<String>,
    pub weights: u64,
    pub context_length: Option<u64>,
    pub vocab: Option<u64>,
    #[serde(skip)]
    pub layers: Result<Vec<Layer>, &'static str>,
    pub notes: Vec<&'static str>,
    /// Host memory the runtime may add as conversations change (saved prompt
    /// states), up to this cap. Known for Ollama's llama-server only.
    pub prompt_cache: Option<u64>,
    /// Extra runtime buffers outside the main model's compute graph: a draft
    /// model's compute (bytes, bytes per context token) and vision encoders.
    #[serde(skip)]
    pub extra_overhead: (u64, u64),
}

/// llama.cpp micro-batch that sliding-window caches add to their window.
/// Ollama 0.31 runs llama-server with `-ub 1024`; the default 512 is smaller.
const UBATCH: u64 = 1024;
/// llama-server's own worst-case estimate for Gemma 4's vision/audio projector
/// compute was 359 MiB.
const PROJECTOR_OVERHEAD: u64 = 360 << 20;

/// llama-server's default `--cache-ram` (MiB), which Ollama 0.31 does not override.
/// Measured: +0.8 GiB per new 15k-token conversation with a 16k context.
pub const LLAMA_SERVER_PROMPT_CACHE: u64 = 8 * GIB;

fn pad(context: u64) -> u64 {
    context.div_ceil(256) * 256
}

impl Model {
    pub fn kv_bytes(&self, context: u64, kv: KvType) -> Option<u64> {
        let layers = self.layers.as_ref().ok()?;
        let context = pad(context);
        let elements: u64 = layers
            .iter()
            .map(|l| {
                let cells = l.window.map_or(context, |w| w.min(context));
                l.kv_heads * (l.key_len + l.value_len) * cells
            })
            .sum();
        Some((elements * kv.bytes_per_32()).div_ceil(32))
    }

    /// Runtime overhead range beyond weights and KV.
    /// GGUF (llama.cpp): f32 logits for a micro-batch, 2 KiB per vocabulary entry.
    /// MLX: f32 logits for a 2048-token prefill chunk, 8 KiB per vocabulary entry,
    /// plus 0.7 GiB; fitted to filled-context peaks in LM Studio (see VALIDATION.md).
    pub fn overhead(&self) -> (u64, u64) {
        let (base, per_token) = match self.format {
            Format::Gguf => (35 * GIB / 100, 2048),
            _ => (7 * GIB / 10, 8192),
        };
        let high = self
            .vocab
            .map_or(2 * GIB, |v| base + v.saturating_mul(per_token));
        (GIB / 10, high)
    }

    pub fn need(&self, context: u64, kv: KvType) -> Need {
        let (low, high) = self.overhead();
        let cache = self.kv_bytes(context, kv);
        let base = self.weights + cache.unwrap_or(0);
        let (fixed, per_token) = self.extra_overhead;
        let growing = match self.format {
            // llama.cpp compute buffers grew ~4–9 KiB per context token in its logs.
            Format::Gguf => pad(context) * 8192,
            // MLX in LM Studio held about twice the KV size once a context was filled
            // (cache growth by reallocation; buffers retained). Measured, cause unproven.
            _ => cache.unwrap_or(0),
        };
        let high = base + high + fixed + growing + pad(context) * per_token;
        let growth = self.prompt_cache.unwrap_or(0);
        Need {
            context,
            kv: cache,
            low: base + low,
            high,
            growth,
            sustained: high + growth,
        }
    }

    /// Largest context (multiple of 256, at most the trained length) whose
    /// high estimate fits `cap`. None: KV unknown or the weights alone exceed it.
    pub fn max_context(&self, cap: u64, kv: KvType) -> Option<u64> {
        let limit = self.context_length?.max(256);
        self.kv_bytes(256, kv)?;
        let fits = |c| self.need(c, kv).sustained <= cap;
        if !fits(256) {
            return None;
        }
        let (mut lo, mut hi) = (1, limit.div_ceil(256));
        if fits(hi * 256) {
            return Some(limit);
        }
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if fits(mid * 256) { lo = mid } else { hi = mid }
        }
        Some(lo * 256)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Need {
    pub context: u64,
    pub kv: Option<u64>,
    /// Right after loading and filling the context.
    pub low: u64,
    pub high: u64,
    /// Further growth the runtime may accumulate over many conversations.
    pub growth: u64,
    /// high + growth: what verdicts and max context use.
    pub sustained: u64,
}

/// Limits a full-GPU load is compared against, in bytes.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Capacity {
    pub headroom: u64,
    /// available + estimated compression, ignoring the reserve.
    pub tight: u64,
    pub machine: u64,
    pub gpu: Option<u64>,
}

impl Capacity {
    pub fn new(memory: &Memory, budget: &Budget, metal: Option<u64>) -> Self {
        Self {
            headroom: budget.headroom,
            tight: budget.available + budget.compressible.unwrap_or(0),
            machine: memory
                .physical
                .saturating_sub(memory.wired)
                .saturating_sub(budget.reserve),
            gpu: metal,
        }
    }

    fn cap(&self, n: u64) -> u64 {
        self.gpu.map_or(n, |g| g.min(n))
    }
    pub fn now(&self) -> u64 {
        self.cap(self.headroom)
    }
    pub fn best(&self) -> u64 {
        self.cap(self.machine)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// High estimate fits the current headroom.
    Fits,
    /// Only fits by using the reserve or compressing idle apps.
    Tight,
    /// Needs closing apps first.
    CloseApps,
    /// Fits RAM but exceeds Metal's recommended working set.
    OverGpu,
    /// Exceeds what this Mac can hold even when idle.
    TooBig,
}

impl Verdict {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fits => "fits now",
            Self::Tight => "tight",
            Self::CloseApps => "close apps",
            Self::OverGpu => "over GPU",
            Self::TooBig => "too big",
        }
    }
}

impl Need {
    pub fn verdict(&self, c: &Capacity) -> Verdict {
        let gpu = c.gpu.unwrap_or(u64::MAX);
        let low = self.low + self.growth;
        if self.sustained <= c.now() {
            Verdict::Fits
        } else if self.sustained <= c.cap(c.tight) {
            Verdict::Tight
        } else if low <= c.best() {
            Verdict::CloseApps
        } else if low <= c.machine && self.low > gpu {
            Verdict::OverGpu
        } else {
            Verdict::TooBig
        }
    }
}

/// One model against the current capacity.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Assessment {
    pub need: Need,
    pub verdict: Verdict,
    /// Largest context fitting the current headroom (and GPU guidance).
    pub max_context_now: Option<u64>,
    /// Largest context fitting this Mac with other apps closed.
    pub max_context_best: Option<u64>,
}

impl Model {
    pub fn assess(&self, c: &Capacity, context: u64, kv: KvType) -> Assessment {
        let need = self.need(context, kv);
        Assessment {
            need,
            verdict: need.verdict(c),
            max_context_now: self.max_context(c.now(), kv),
            max_context_best: self.max_context(c.best(), kv),
        }
    }
}

/// Inference runtimes recognised by process name (no arguments are read).
pub fn is_inference(name: &str) -> bool {
    const PREFIXES: [&str; 11] = [
        "ollama",
        "llama-",
        "llama.cpp",
        "llamafile",
        "LM Studio",
        "llmster",
        "lms",
        "koboldcpp",
        "mlx_lm",
        "mlx-lm",
        "GPT4All",
    ];
    PREFIXES.iter().any(|p| name.starts_with(p)) || name == "llama" || name == "Jan"
}

// ── Model metadata ─────────────────────────────────────────────────────────

fn from_gguf(path: &Path, name: String, source: &'static str, extra: u64) -> Result<Model, String> {
    gguf_model(path, name, source, extra, false)
}

/// `draft`: speculative-decoding draft models keep KV for every layer even when
/// they declare shared KV layers (matched llama.cpp's logged cache sizes).
fn gguf_model(
    path: &Path,
    name: String,
    source: &'static str,
    extra: u64,
    draft: bool,
) -> Result<Model, String> {
    use gguf::Value;
    let header = gguf::read(path).map_err(|e| e.to_string())?;
    let kv = &header.kv;
    let text = |k: &str| match kv.get(k) {
        Some(Value::Text(s)) => Some(s.as_str()),
        _ => None,
    };
    if text("general.type") == Some("mmproj") || text("general.architecture") == Some("clip") {
        return Err("vision projector, not a model".into());
    }
    let arch = text("general.architecture").ok_or("missing general.architecture")?;
    let get = |k: &str| kv.get(&format!("{arch}.{k}"));
    let int = |k: &str| get(k).and_then(Value::int);
    let per_layer = |k: &str, i: usize| match get(k)? {
        Value::Ints(v) => v.get(i).and_then(|n| u64::try_from(*n).ok()),
        other => other.int(),
    };
    let mut notes = Vec::new();
    let weights = split_size(path)? + extra;
    let vocab = int("vocab_size").or(match kv.get("tokenizer.ggml.tokens") {
        Some(Value::Len(n)) => Some(*n),
        _ => None,
    });
    let layers = (|| {
        if get("attention.kv_lora_rank").is_some() {
            return Err("latent-attention (MLA) KV cache not modeled");
        }
        let count = int("block_count").ok_or("missing block_count")? as usize;
        let embd = int("embedding_length").ok_or("missing embedding_length")?;
        let window = int("attention.sliding_window").filter(|&w| w > 0);
        let pattern: Option<Vec<bool>> = match get("attention.sliding_window_pattern") {
            Some(Value::Bools(v)) => Some(v.clone()),
            Some(Value::Int(n)) if *n > 0 => {
                let n = *n as usize;
                Some((0..count).map(|i| i % n < n - 1).collect())
            }
            _ => None,
        };
        if window.is_some() && pattern.is_none() {
            notes.push("sliding-window layout not in metadata: KV is an upper bound");
        }
        if get("ssm.state_size").is_some() {
            notes.push("recurrent state not counted");
        }
        let shared = if draft {
            0
        } else {
            int("attention.shared_kv_layers").unwrap_or(0) as usize
        };
        let mut layers = Vec::with_capacity(count);
        for i in 0..count.saturating_sub(shared) {
            let heads = per_layer("attention.head_count", i).ok_or("missing head_count")?;
            let kv_heads = per_layer("attention.head_count_kv", i).unwrap_or(heads);
            if kv_heads == 0 {
                continue;
            }
            let sliding =
                window.is_some() && pattern.as_ref().is_some_and(|p| p.get(i) == Some(&true));
            let default = embd.checked_div(heads).ok_or("zero head_count")?;
            let full_k = int("attention.key_length").unwrap_or(default);
            let full_v = int("attention.value_length").unwrap_or(full_k);
            let (key_len, value_len) = if sliding {
                (
                    int("attention.key_length_swa").unwrap_or(full_k),
                    int("attention.value_length_swa").unwrap_or(full_v),
                )
            } else {
                (full_k, full_v)
            };
            layers.push(Layer {
                kv_heads,
                key_len,
                value_len,
                window: sliding.then(|| window.unwrap_or(0) + UBATCH),
            });
        }
        Ok(layers)
    })();
    Ok(Model {
        name,
        source,
        format: Format::Gguf,
        path: path.to_owned(),
        quant: kv
            .get("general.file_type")
            .and_then(Value::int)
            .map(|t| gguf::file_type(t).map_or_else(|| format!("type {t}"), str::to_owned)),
        weights,
        context_length: int("context_length"),
        vocab,
        layers,
        notes,
        prompt_cache: None,
        extra_overhead: (if extra > 0 { PROJECTOR_OVERHEAD } else { 0 }, 0),
    })
}

/// Sum all `-0000N-of-0000M.gguf` parts when given the first one.
fn split_size(path: &Path) -> Result<u64, String> {
    let size = |p: &Path| fs::metadata(p).map(|m| m.len()).map_err(|e| e.to_string());
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(stem) = name.strip_suffix(".gguf") else {
        return size(path);
    };
    let parts: Vec<&str> = stem.rsplitn(3, '-').collect();
    if let [total, "of", rest] = parts[..]
        && let Some(base) = rest.strip_suffix("-00001")
        && let Ok(n) = total.parse::<u32>()
    {
        let mut sum = 0;
        for i in 1..=n {
            sum += size(&path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf")))?;
        }
        return Ok(sum);
    }
    size(path)
}

fn is_split_tail(name: &str) -> bool {
    name.strip_suffix(".gguf")
        .and_then(|s| s.rsplit_once("-of-"))
        .and_then(|(head, _)| head.rsplit_once('-'))
        .is_some_and(|(_, part)| {
            part.len() == 5 && part != "00001" && part.bytes().all(|b| b.is_ascii_digit())
        })
}

fn from_config(dir: &Path, name: String, source: &'static str) -> Result<Model, String> {
    let file = dir.join("config.json");
    if fs::metadata(&file).map_err(|e| e.to_string())?.len() > 4 << 20 {
        return Err("config.json too large".into());
    }
    let root: Json = serde_json::from_slice(&fs::read(&file).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let causal = root["architectures"].as_array().is_some_and(|a| {
        a.iter()
            .filter_map(Json::as_str)
            .any(|s| s.ends_with("ForCausalLM") || s.ends_with("ForConditionalGeneration"))
    });
    let text = root.get("text_config").filter(|t| t.is_object());
    let get = |k: &str| {
        text.and_then(|t| t.get(k))
            .filter(|v| !v.is_null())
            .or_else(|| root.get(k).filter(|v| !v.is_null()))
    };
    let int = |k: &str| get(k).and_then(Json::as_u64);
    let count = int("num_hidden_layers")
        .filter(|_| causal)
        .ok_or("not a causal language model config")? as usize;
    let mut weights = 0;
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .ends_with(".safetensors")
        {
            weights += fs::metadata(entry.path()).map(|m| m.len()).unwrap_or(0);
        }
    }
    if weights == 0 {
        return Err("no safetensors weights".into());
    }
    let mut notes = Vec::new();
    let layers = (|| {
        if int("kv_lora_rank").is_some() {
            return Err("latent-attention (MLA) KV cache not modeled");
        }
        let heads = int("num_attention_heads").ok_or("missing num_attention_heads")?;
        let kv_heads = int("num_key_value_heads").unwrap_or(heads);
        let head_dim = match int("head_dim") {
            Some(d) => d,
            None => int("hidden_size")
                .ok_or("missing hidden_size")?
                .checked_div(heads)
                .ok_or("zero heads")?,
        };
        let global_heads = int("num_global_key_value_heads").unwrap_or(kv_heads);
        let global_dim = int("global_head_dim").unwrap_or(head_dim);
        let window = int("sliding_window")
            .filter(|&w| w > 0 && get("use_sliding_window") != Some(&Json::Bool(false)));
        let types: Option<Vec<Option<bool>>> = if let Some(t) =
            get("layer_types").and_then(Json::as_array)
        {
            Some(
                t.iter()
                    .map(|v| match v.as_str().unwrap_or("") {
                        s if s.contains("sliding") || s.contains("chunked") || s == "local" => {
                            Some(true)
                        }
                        s if s.contains("full") || s == "attention" || s == "global" => Some(false),
                        _ => None,
                    })
                    .collect(),
            )
        } else {
            int("sliding_window_pattern")
                .filter(|&n| n > 0)
                .map(|n| (0..count as u64).map(|i| Some((i + 1) % n != 0)).collect())
        };
        if window.is_some() && types.is_none() {
            notes.push("sliding-window layout not in config: KV is an upper bound");
        }
        if types
            .as_ref()
            .is_some_and(|t| t.iter().any(Option::is_none))
        {
            notes.push("recurrent/convolution state not counted");
        }
        let shared = int("num_kv_shared_layers").unwrap_or(0) as usize;
        Ok((0..count.saturating_sub(shared))
            .filter_map(|i| {
                let kind = types
                    .as_ref()
                    .map_or(Some(false), |t| t.get(i).copied().flatten());
                let sliding = kind? && window.is_some();
                Some(if sliding {
                    Layer {
                        kv_heads,
                        key_len: head_dim,
                        value_len: head_dim,
                        window,
                    }
                } else {
                    Layer {
                        kv_heads: global_heads,
                        key_len: global_dim,
                        value_len: global_dim,
                        window: None,
                    }
                })
            })
            .collect())
    })();
    let quant = root.get("quantization").and_then(|q| {
        let bits = q.get("bits")?.as_u64()?;
        Some(match q.get("mode").and_then(Json::as_str) {
            Some(m) if m != "affine" => m.to_owned(),
            _ => format!("{bits}-bit"),
        })
    });
    let format = if source == "lmstudio" || quant.is_some() {
        Format::Mlx
    } else {
        Format::Safetensors
    };
    Ok(Model {
        name,
        source,
        format,
        path: dir.to_owned(),
        quant: quant.or_else(|| {
            get("torch_dtype")
                .or(get("dtype"))
                .and_then(Json::as_str)
                .map(str::to_owned)
        }),
        weights,
        context_length: int("max_position_embeddings"),
        vocab: int("vocab_size"),
        layers,
        notes,
        prompt_cache: None,
        extra_overhead: (0, 0),
    })
}

// ── Discovery ──────────────────────────────────────────────────────────────

#[derive(Default, Serialize)]
pub struct Library {
    pub models: Vec<Model>,
    /// Unreadable or unsupported candidates: (path, reason).
    pub skipped: Vec<(PathBuf, String)>,
}

impl Library {
    fn add(&mut self, path: &Path, model: Result<Model, String>) {
        use crate::process::safe_name;
        match model {
            // File, directory and config strings reach terminals: strip controls.
            Ok(mut m) => {
                m.name = safe_name(m.name.as_bytes());
                m.quant = m.quant.map(|q| safe_name(q.as_bytes()));
                self.models.push(m)
            }
            Err(e) => self.skipped.push((path.to_owned(), e)),
        }
    }

    /// A GGUF file, a model directory, or a directory of model directories.
    pub fn add_path(&mut self, path: &Path) {
        if path.is_dir() {
            if path.join("config.json").is_file() && !has_gguf(path) {
                let model = from_config(path, base(path), "path");
                return self.add(path, model);
            }
            self.scan(path, "path", 3);
        } else {
            let model = from_gguf(path, stem(path), "path", 0);
            self.add(path, model);
        }
    }

    /// Model directories laid out as `publisher/model/files` (LM Studio, plain folders).
    fn scan(&mut self, root: &Path, source: &'static str, depth: u8) {
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        let ggufs: Vec<&PathBuf> = entries
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "gguf") && p.is_file())
            .collect();
        let projector: u64 = ggufs
            .iter()
            .filter(|p| file_name(p).starts_with("mmproj"))
            .filter_map(|p| fs::metadata(p).ok())
            .map(|m| m.len())
            .max()
            .unwrap_or(0);
        for path in &ggufs {
            let name = file_name(path);
            if name.starts_with("mmproj") || is_split_tail(&name) {
                continue;
            }
            let model = from_gguf(path, stem(path), source, projector);
            if !matches!(&model, Err(e) if e.starts_with("vision projector")) {
                self.add(path, model);
            }
        }
        if ggufs.is_empty() && root.join("config.json").is_file() {
            let model = from_config(root, base(root), source);
            if !matches!(&model, Err(e) if e.starts_with("not a causal")) {
                self.add(root, model);
            }
            return;
        }
        if depth > 0 {
            for dir in entries
                .iter()
                .filter(|p| p.is_dir() && !file_name(p).starts_with('.'))
            {
                self.scan(dir, source, depth - 1);
            }
        }
    }

    fn ollama(&mut self, root: &Path) {
        let manifests = root.join("manifests");
        let mut stack = vec![(manifests.clone(), 0)];
        while let Some((dir, depth)) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for path in entries.flatten().map(|e| e.path()) {
                if path.is_dir() && depth < 4 {
                    stack.push((path, depth + 1));
                } else if path.is_file() && depth == 3 {
                    let model = ollama_model(root, &manifests, &path);
                    self.add(&path, model);
                }
            }
        }
    }

    /// Default local stores. Missing stores are silently absent.
    pub fn discover() -> Self {
        let mut library = Self::default();
        let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
            return library;
        };
        let lmstudio = fs::read(home.join(".lmstudio/settings.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Json>(&b).ok())
            .and_then(|v| v["downloadsFolder"].as_str().map(PathBuf::from))
            .unwrap_or_else(|| home.join(".lmstudio/models"));
        library.scan(&lmstudio, "lmstudio", 2);
        let legacy = home.join(".cache/lm-studio/models");
        if legacy != lmstudio {
            library.scan(&legacy, "lmstudio", 2);
        }
        let ollama = std::env::var_os("OLLAMA_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".ollama/models"));
        library.ollama(&ollama);
        let hub = std::env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
            .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
        library.huggingface(&hub);
        library
    }

    fn huggingface(&mut self, hub: &Path) {
        let Ok(entries) = fs::read_dir(hub) else {
            return;
        };
        let mut repos: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        repos.sort();
        for repo in repos {
            let Some(id) = file_name(&repo)
                .strip_prefix("models--")
                .map(|s| crate::process::safe_name(s.replacen("--", "/", 1).as_bytes()))
            else {
                continue;
            };
            let revision = fs::read_to_string(repo.join("refs/main")).ok();
            let snapshot = match revision {
                Some(r) => repo.join("snapshots").join(r.trim()),
                None => match fs::read_dir(repo.join("snapshots"))
                    .ok()
                    .and_then(|mut d| d.next())
                {
                    Some(Ok(e)) => e.path(),
                    _ => continue,
                },
            };
            let before = self.models.len();
            self.scan(&snapshot, "huggingface", 0);
            for m in &mut self.models[before..] {
                if m.format != Format::Gguf {
                    m.name = id.clone();
                }
            }
        }
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}
fn stem(p: &Path) -> String {
    let name = file_name(p);
    name.strip_suffix(".gguf")
        .map(str::to_owned)
        .unwrap_or(name)
}
fn base(p: &Path) -> String {
    file_name(p)
}
fn has_gguf(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|d| {
        d.flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "gguf"))
    })
}

fn ollama_model(root: &Path, manifests: &Path, manifest: &Path) -> Result<Model, String> {
    if fs::metadata(manifest).map_err(|e| e.to_string())?.len() > 1 << 20 {
        return Err("manifest too large".into());
    }
    let json: Json = serde_json::from_slice(&fs::read(manifest).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let layers = json["layers"].as_array().ok_or("manifest without layers")?;
    let blob = |media: &str| {
        layers
            .iter()
            .find(|l| l["mediaType"] == media)
            .and_then(|l| {
                let digest = l["digest"].as_str()?.replacen(':', "-", 1);
                // Digests are hex; reject anything that could leave the blob directory.
                digest
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                    .then(|| root.join("blobs").join(digest))
            })
    };
    let model = blob("application/vnd.ollama.image.model").ok_or("manifest without model layer")?;
    let projector = blob("application/vnd.ollama.image.projector")
        .and_then(|p| fs::metadata(p).ok())
        .map_or(0, |m| m.len());
    let parts: Vec<String> = manifest
        .strip_prefix(manifests)
        .map_err(|_| "manifest outside store")?
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let name = match &parts[..] {
        [registry, ns, model, tag] if registry == "registry.ollama.ai" && ns == "library" => {
            format!("{model}:{tag}")
        }
        [_, ns, model, tag] => format!("{ns}/{model}:{tag}"),
        _ => file_name(manifest),
    };
    let mut main = from_gguf(&model, name, "ollama", projector)?;
    // Ollama loads a manifest's draft (MTP assistant) model alongside, with its own KV.
    if let Some(path) = blob("application/vnd.ollama.image.draft") {
        let draft = gguf_model(&path, String::new(), "ollama", 0, true)?;
        main.weights += draft.weights;
        // Its own compute graph: logged 0.23–0.32 GiB for Gemma 4's assistant.
        main.extra_overhead.0 += draft.vocab.unwrap_or(1 << 18) * 1024;
        main.extra_overhead.1 += 4096;
        match (&mut main.layers, draft.layers) {
            (Ok(layers), Ok(extra)) => layers.extend(extra),
            (layers, Err(e)) => *layers = Err(e),
            _ => {}
        }
        main.notes.push("includes Ollama's speculative draft model");
    }
    main.prompt_cache = Some(LLAMA_SERVER_PROMPT_CACHE);
    Ok(main)
}

#[cfg(test)]
mod tests;
