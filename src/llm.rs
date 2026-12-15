//! Local LLM memory estimates. Reads GGUF headers, model configs and file
//! sizes only: never loads, downloads, runs or contacts a model server.
mod gguf;

use crate::{Budget, Forecast, GIB, Level, Memory, Pressure};
use serde::Serialize;
use serde_json::Value as Json;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const GUIDE: &str = "llm: weights = model file bytes (GGUF tensor data incl. header; MLX/safetensors shard sizes; vision projectors added when found beside a GGUF or in an Ollama manifest). KV cache = Σ over attention layers of kv_heads × (key_len + value_len) × cells × element bytes, from GGUF metadata or config.json. Cells = context padded to 256 (one unified cache shared by llama-server's slots); sliding-window layers hold min(context, window × slots + micro-batch) in llama-server (LM Studio and plain llama-server: 4 slots, -ub 512; Ollama: 1 slot, -ub 1024) and min(context, window) in MLX. Recurrent or convolution layers hold no KV; their small state is not counted. MLA (latent attention) KV is not modeled: shown unavailable. Element bytes: f16 2, q8_0 34/32, q4_0 18/32. low = weights + KV + 0.1 GiB. high, fitted to filled-context load tests: GGUF (llama-server) adds 0.35 GiB + vocab × 2 KiB + 8 KiB per context token of compute, 360 MiB for a vision projector, an Ollama draft model's KV and compute, and two context checkpoints (copies of one slot's sliding-window cache, window cells); LM Studio's batched MLX engine (vision models and pure-attention models) adds 2.41 GiB plus the prefill attention scores, query heads × 8 B × 2048-token chunk × context, capped where LM Studio shrinks its chunks (Metal working set − 3 GiB + 2.41 GiB), 1/4 B instead of 8 B for gpt-oss (fused attention); sequential MLX (hybrid models, other MLX servers) adds the KV again (a deep-copied snapshot), 1.1 GiB and vocab × 8 KiB. +grow = what later turns and conversations add: llama-server's RAM prompt cache (--cache-ram 8 GiB) plus up to 30 more checkpoints, in host memory; batched MLX 2 × KV; sequential MLX up to 8 more KV snapshots. sustained = high + grow. If loaded forecasts macOS's response to sustained from XNU's compressor thresholds (see mem): fits now (free memory and file cache), compresses (idle apps, normal pressure), pressure (warning), close apps (would swap; shown as swaps N GiB), outgrows (loads, but growth exceeds this Mac with apps closed: physical − wired − reserve), over GPU (beyond Metal's recommended working set), too big. ctx now keeps pressure normal without swap; best fits with apps closed. Running models are already counted as in use. Process matches use names only.";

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

/// One attention layer's cache shape. `window` = the sliding layer's attention window.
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

/// How LM Studio's MLX engine (mlx-engine with mlx-lm/mlx-vlm) runs a model at
/// its default 4 concurrent predictions.
#[derive(Clone, Copy, PartialEq, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MlxPath {
    /// Continuous batching (vision models, and text models whose caches are all
    /// plain KV): prefill chunks of up to 2048 tokens with batch masks; prompt
    /// caches on disk.
    Batched,
    /// Sequential generation (hybrid recurrent/convolution models): a RAM history
    /// of up to 10 deep-copied prompt caches.
    Sequential,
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
    /// states), up to this cap: llama-server's `--cache-ram` (Ollama, LM Studio's
    /// GGUF engine). Not known for other runtimes.
    pub prompt_cache: Option<u64>,
    /// Extra runtime buffers outside the main model's compute graph: a draft
    /// model's compute (bytes, bytes per context token) and vision encoders.
    #[serde(skip)]
    pub extra_overhead: (u64, u64),
    /// llama-server micro-batch (`-ub`): sliding-window caches keep window × slots + ubatch cells.
    pub ubatch: u64,
    /// llama-server parallel slots sharing one unified KV cache (`-np`).
    pub slots: u64,
    /// Query attention heads (MLX configs).
    pub query_heads: Option<u64>,
    /// MLX engine path; None outside MLX.
    pub mlx_path: Option<MlxPath>,
    /// Prefill attention runs in a fused kernel without materialising scores
    /// (LM Studio's own rule: gpt-oss with head_dim 64).
    pub fused_attention: bool,
    /// Context the runtime loads this model with by default, and where that
    /// setting came from. Ollama's GPU-memory default is resolved per Mac.
    #[serde(skip)]
    pub default_context: Option<(u64, &'static str)>,
}

/// Context used when neither `--ctx` nor a runtime default is known.
pub const FALLBACK_CONTEXT: u64 = 8192;

/// Ollama's default context by GPU memory (docs.ollama.com/context-length;
/// the server logs "vram-based default context"): 4k below 24 GiB, 32k below
/// 48 GiB, 256k above. On Apple silicon its "VRAM" is Metal's working set.
fn ollama_default_context(metal: u64) -> u64 {
    match metal {
        m if m < 24 * GIB => 4096,
        m if m < 48 * GIB => 32768,
        _ => 262_144,
    }
}

/// LM Studio's MLX engine: memory beyond weights and KV that its own context fit
/// leaves to a 3 GiB reserve ("largest 2.41 GiB unexplained experimental peak");
/// the edge tests measured 2.4 GiB for DeepSeek-R1-Qwen3 8B after an 8k prefill.
const MLX_RESIDUAL: u64 = 2410 << 20;
/// It sizes prefill chunks (2048, then 1024 or 512 tokens) so that its own memory
/// stays under Metal's recommended working set minus this reserve.
const MLX_RESERVE: u64 = 3 * GIB;
const MLX_PREFILL: u64 = 2048;
const MLX_MIN_PREFILL: u64 = 512;
/// Prefill attention scores per query head, per chunk token and context token:
/// f32 scores plus the softmax output (8 bytes). Fitted to the transients of 8k and
/// 16k prefills (+3.4 and +6.0 GiB for 32 heads); LM Studio's own estimate uses 2 bytes.
const SCORE_BYTES: u64 = 8;
/// With fused attention a smaller context-dependent transient remains: 1/4 byte
/// per head, chunk token and context token (gpt-oss-20b peaked 1.0 GiB higher at
/// 32k than at 8k).
const FUSED_SCORE_DIVISOR: u64 = 4;
/// mlx-engine's sequential prompt-cache history holds up to 10 deep copies.
const MLX_HISTORY: u64 = 10;

/// llama-server defaults (llama.cpp b12973, LM Studio's engine 2.86): `-ub 512`,
/// 4 slots with a unified KV cache. Ollama 0.31 runs `-ub 1024 -np 1`.
const LLAMA_UBATCH: u64 = 512;
const LLAMA_SLOTS: u64 = 4;
const OLLAMA_UBATCH: u64 = 1024;
/// `--ctx-checkpoints`: llama-server keeps up to 32 copies of a slot's sliding-window
/// cache, two near the end of every prompt (n − 4 − ubatch and n − 4), and keeps
/// them across the turns of a conversation (logged on the validation Mac).
const CTX_CHECKPOINTS: u64 = 32;
const CHECKPOINTS_PER_PROMPT: u64 = 2;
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
                let cells = l
                    .window
                    .map_or(context, |w| (w * self.slots + self.ubatch).min(context));
                l.kv_heads * (l.key_len + l.value_len) * cells
            })
            .sum();
        Some((elements * kv.bytes_per_32()).div_ceil(32))
    }

    /// One llama-server context checkpoint: a copy of one slot's sliding-window
    /// cache (window cells per sliding layer). Zero without sliding layers or
    /// outside llama.cpp. Gemma 4 12B: 320 MiB, matching the server log.
    pub fn checkpoint_bytes(&self, context: u64, kv: KvType) -> u64 {
        let Ok(layers) = &self.layers else { return 0 };
        if self.format != Format::Gguf {
            return 0;
        }
        let elements: u64 = layers
            .iter()
            .filter_map(|l| {
                let w = l.window?.min(pad(context));
                Some(l.kv_heads * (l.key_len + l.value_len) * w)
            })
            .sum();
        (elements * kv.bytes_per_32()).div_ceil(32)
    }

    /// The context this model loads with when the user changes nothing, capped
    /// at its trained length, and the setting it comes from.
    pub fn runtime_context(&self, metal: Option<u64>) -> Option<(u64, &'static str)> {
        let (n, source) = match self.default_context {
            Some(setting) => setting,
            None if self.source == "ollama" => (
                ollama_default_context(metal?),
                "Ollama's default for this GPU memory",
            ),
            None => return None,
        };
        Some((self.context_length.map_or(n, |max| n.min(max)), source))
    }

    /// Prefill attention scores for one chunk against `context` cached tokens.
    fn scores(&self, chunk: u64, context: u64) -> u64 {
        let elements = self.query_heads.unwrap_or(32) * chunk * context;
        if self.fused_attention {
            elements / FUSED_SCORE_DIVISOR
        } else {
            elements * SCORE_BYTES
        }
    }

    /// Memory right after loading and filling `context` tokens, and what later
    /// conversations can add. `metal`: Metal's recommended working set, which
    /// LM Studio's MLX engine sizes its prefill against.
    pub fn need(&self, context: u64, kv: KvType, metal: Option<u64>) -> Need {
        let cache = self.kv_bytes(context, kv);
        let kv_size = cache.unwrap_or(0);
        let base = self.weights + kv_size;
        let ctx = pad(context);
        let vocab = self.vocab.unwrap_or(1 << 18);
        let (high, growth, host) = match (self.format, self.mlx_path) {
            (Format::Gguf, _) => {
                // f32 logits for a micro-batch (2 KiB per vocabulary entry), compute
                // buffers growing 4–9 KiB per context token in llama.cpp's logs, a
                // draft model's compute, and two sliding-window checkpoints.
                let (fixed, per_token) = self.extra_overhead;
                let checkpoint = self.checkpoint_bytes(context, kv);
                let high = base
                    + 35 * GIB / 100
                    + vocab * 2048
                    + ctx * (8192 + per_token)
                    + fixed
                    + CHECKPOINTS_PER_PROMPT * checkpoint;
                // Later turns add checkpoints up to the per-slot limit; new
                // conversations move old states into the RAM prompt cache. Both
                // live in llama-server's own (host) memory.
                let growth = self.prompt_cache.unwrap_or(0)
                    + (CTX_CHECKPOINTS - CHECKPOINTS_PER_PROMPT) * checkpoint;
                (high, growth, growth)
            }
            (_, Some(MlxPath::Batched)) => {
                // Steady state plus the prefill transient, which LM Studio shrinks
                // (smaller chunks) only once its own total would pass Metal's
                // working set minus 3 GiB.
                let steady = base + MLX_RESIDUAL;
                let full = steady + self.scores(MLX_PREFILL, ctx);
                let high = match metal {
                    Some(ws) => full.min(
                        (ws.saturating_sub(MLX_RESERVE) + MLX_RESIDUAL)
                            .max(steady + self.scores(MLX_MIN_PREFILL, ctx)),
                    ),
                    None => full,
                };
                // Steady memory rose 1.7× KV over four 8k conversations.
                (high, 2 * kv_size, 0)
            }
            _ => {
                // Sequential mlx-engine: live KV plus a deep-copied snapshot of it,
                // f32 logits of a 2048-token chunk, 1.1 GiB fitted (LFM2.5 at 16k
                // and 32k). Each new conversation leaves another snapshot (+1.3 GiB
                // per 8k conversation measured), up to 10.
                let high = base + kv_size + 11 * GIB / 10 + vocab * 8192;
                (high, (MLX_HISTORY - 2) * kv_size, 0)
            }
        };
        Need {
            context,
            kv: cache,
            low: base + GIB / 10,
            high,
            growth,
            host,
            sustained: high + growth,
        }
    }

    /// Largest context (multiple of 256, at most the trained length) whose need
    /// passes `fits`. None: KV unknown or not even 256 tokens fit.
    pub fn max_context(
        &self,
        kv: KvType,
        metal: Option<u64>,
        fits: impl Fn(&Need) -> bool,
    ) -> Option<u64> {
        let limit = self.context_length?.max(256);
        self.kv_bytes(256, kv)?;
        let fits = |c| fits(&self.need(c, kv, metal));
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
    /// The part of `sustained` held in the runtime's own (anonymous, host) memory
    /// rather than wired Metal buffers: llama-server's prompt cache and checkpoints.
    pub host: u64,
    /// high + growth: what verdicts and max context use.
    pub sustained: u64,
}

/// What this Mac can give a full-GPU load right now, in bytes.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Capacity {
    /// VM state for forecasting cache eviction, compression, pressure and swap.
    pub pressure: Pressure,
    /// Physical − wired − reserve: the most a load can get with other apps closed.
    pub machine: u64,
    pub gpu: Option<u64>,
    /// Forecast for wired demand alone: the onsets shown as capacity.
    pub onsets: Forecast,
}

impl Capacity {
    pub fn new(memory: &Memory, budget: &Budget, metal: Option<u64>) -> Self {
        let pressure = memory.pressure(budget);
        Self {
            pressure,
            machine: memory
                .physical
                .saturating_sub(memory.wired)
                .saturating_sub(budget.reserve),
            gpu: metal,
            onsets: pressure.forecast(memory.physical, 0),
        }
    }

    pub fn best(&self) -> u64 {
        self.gpu.map_or(self.machine, |g| g.min(self.machine))
    }

    /// What loading this need does to the Mac now, after later conversations.
    pub fn forecast(&self, need: &Need) -> Forecast {
        self.pressure
            .forecast(need.sustained - need.host, need.host)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Served by free memory and file cache.
    Fits,
    /// Compresses idle app memory; pressure stays normal.
    Compresses,
    /// Pushes macOS into memory pressure (warning) without swapping.
    Pressure,
    /// Would swap now; fits once other apps close.
    CloseApps,
    /// Loads (with apps closed), but what later conversations add would not fit.
    Outgrows,
    /// Fits RAM but exceeds Metal's recommended working set.
    OverGpu,
    /// Exceeds what this Mac can hold even when idle.
    TooBig,
}

impl Verdict {
    pub const ALL: [Self; 7] = [
        Self::Fits,
        Self::Compresses,
        Self::Pressure,
        Self::CloseApps,
        Self::Outgrows,
        Self::OverGpu,
        Self::TooBig,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Fits => "fits now",
            Self::Compresses => "compresses",
            Self::Pressure => "pressure",
            Self::CloseApps => "close apps",
            Self::Outgrows => "outgrows",
            Self::OverGpu => "over GPU",
            Self::TooBig => "too big",
        }
    }
}

impl Need {
    pub fn verdict(&self, c: &Capacity) -> Verdict {
        let gpu = c.gpu.unwrap_or(u64::MAX);
        if self.high <= gpu {
            match c.forecast(self).level {
                Level::CacheOnly => return Verdict::Fits,
                Level::Compresses => return Verdict::Compresses,
                Level::Warning => return Verdict::Pressure,
                Level::Swaps => {}
            }
        }
        if self.low + self.growth <= c.best() {
            Verdict::CloseApps
        } else if self.low <= c.best() {
            Verdict::Outgrows
        } else if self.low <= c.machine && self.low > gpu {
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
    /// What loading it does now: cache eviction, compression, pressure, swap.
    pub forecast: Forecast,
    /// Largest context that keeps macOS at normal pressure without swap now
    /// (cache eviction and compressing idle apps allowed).
    pub max_context_now: Option<u64>,
    /// Largest context fitting this Mac with other apps closed.
    pub max_context_best: Option<u64>,
}

impl Assessment {
    /// The verdict, with the forecast swap when loading now would swap.
    pub fn outcome(&self) -> String {
        match self.verdict {
            // Rounded up: any forecast swap shows as at least 0.1 GiB.
            Verdict::CloseApps if self.forecast.swap > 0 => {
                format!(
                    "swaps {:.1}",
                    (self.forecast.swap as f64 / GIB as f64 * 10.0).ceil() / 10.0
                )
            }
            v => v.label().into(),
        }
    }
}

impl Model {
    pub fn assess(&self, c: &Capacity, context: u64, kv: KvType) -> Assessment {
        let need = self.need(context, kv, c.gpu);
        let gpu = c.gpu.unwrap_or(u64::MAX);
        Assessment {
            need,
            verdict: need.verdict(c),
            forecast: c.forecast(&need),
            max_context_now: self.max_context(kv, c.gpu, |n| {
                n.high <= gpu && c.forecast(n).level <= Level::Compresses
            }),
            max_context_best: self.max_context(kv, c.gpu, |n| n.sustained <= c.best()),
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
                window: sliding.then(|| window.unwrap_or(0)),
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
        // Every GGUF is assumed to run in llama-server, which keeps a RAM prompt cache.
        prompt_cache: Some(LLAMA_SERVER_PROMPT_CACHE),
        extra_overhead: (if extra > 0 { PROJECTOR_OVERHEAD } else { 0 }, 0),
        ubatch: LLAMA_UBATCH,
        slots: LLAMA_SLOTS,
        query_heads: None,
        mlx_path: None,
        fused_attention: false,
        default_context: None,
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
    let mut hybrid = false;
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
            hybrid = true;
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
    // LM Studio batches models whose caches can merge (plain and rotating KV) and
    // every vision model; hybrid models and other MLX servers (mlx_lm.server keeps
    // the same snapshot history) generate sequentially.
    let batched = source == "lmstudio" && (root.get("vision_config").is_some() || !hybrid);
    let model_type = get("model_type").and_then(Json::as_str).unwrap_or("");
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
        ubatch: 0,
        slots: 1,
        query_heads: int("num_attention_heads"),
        mlx_path: Some(if batched {
            MlxPath::Batched
        } else {
            MlxPath::Sequential
        }),
        fused_attention: model_type.starts_with("gpt_oss") && int("head_dim") == Some(64),
        default_context: None,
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
        // Only the two keys below are read; the file also holds account tokens.
        let settings = fs::read(home.join(".lmstudio/settings.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Json>(&b).ok());
        let lmstudio = settings
            .as_ref()
            .and_then(|v| v["downloadsFolder"].as_str().map(PathBuf::from))
            .unwrap_or_else(|| home.join(".lmstudio/models"));
        // "Default context length" in LM Studio's settings, when set to a value.
        let context = settings.as_ref().and_then(|v| {
            let c = &v["defaultContextLength"];
            (c["type"] == "custom")
                .then(|| c["value"].as_u64())
                .flatten()
                .filter(|&n| n > 0)
        });
        let before = library.models.len();
        library.scan(&lmstudio, "lmstudio", 2);
        let legacy = home.join(".cache/lm-studio/models");
        if legacy != lmstudio {
            library.scan(&legacy, "lmstudio", 2);
        }
        if let Some(n) = context {
            for m in &mut library.models[before..] {
                m.default_context = Some((n, "LM Studio's default context setting"));
            }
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
    main.ubatch = OLLAMA_UBATCH;
    main.slots = 1;
    // A Modelfile's PARAMETER num_ctx overrides Ollama's default.
    main.default_context = blob("application/vnd.ollama.image.params")
        .filter(|p| fs::metadata(p).is_ok_and(|m| m.len() <= 64 << 10))
        .and_then(|p| fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<Json>(&b).ok())
        .and_then(|v| v["num_ctx"].as_u64())
        .filter(|&n| n > 0)
        .map(|n| (n, "Modelfile num_ctx"));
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
    Ok(main)
}

#[cfg(test)]
mod tests;
