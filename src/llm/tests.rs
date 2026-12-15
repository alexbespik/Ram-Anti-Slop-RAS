use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

const MIB: u64 = 1 << 20;

enum V<'a> {
    U32(u32),
    Str(&'a str),
    U32s(&'a [u32]),
    Bools(&'a [bool]),
    Strs(usize),
}

fn gguf(kv: &[(&str, V)]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    let string = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    for (key, value) in kv {
        string(&mut b, key);
        match value {
            V::U32(n) => {
                b.extend(4u32.to_le_bytes());
                b.extend(n.to_le_bytes());
            }
            V::Str(s) => {
                b.extend(8u32.to_le_bytes());
                string(&mut b, s);
            }
            V::U32s(v) => {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|n| b.extend(n.to_le_bytes()));
            }
            V::Bools(v) => {
                b.extend(9u32.to_le_bytes());
                b.extend(7u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|&x| b.push(x as u8));
            }
            V::Strs(n) => {
                b.extend(9u32.to_le_bytes());
                b.extend(8u32.to_le_bytes());
                b.extend((*n as u64).to_le_bytes());
                (0..*n).for_each(|i| string(&mut b, &format!("tok{i}")));
            }
        }
    }
    b
}

fn scratch() -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "ras-llm-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn llama(arch: &str, layers: u32, kv_heads: u32) -> Vec<u8> {
    let key = |k: &str| format!("{arch}.{k}");
    let keys = [
        key("block_count"),
        key("embedding_length"),
        key("attention.head_count"),
        key("attention.head_count_kv"),
        key("context_length"),
    ];
    gguf(&[
        ("general.architecture", V::Str(arch)),
        ("general.file_type", V::U32(15)),
        (&keys[0], V::U32(layers)),
        (&keys[1], V::U32(4096 * kv_heads / 8 * 8 / kv_heads)),
        (&keys[2], V::U32(32)),
        (&keys[3], V::U32(kv_heads)),
        (&keys[4], V::U32(131072)),
        ("tokenizer.ggml.tokens", V::Strs(3)),
    ])
}

fn model(bytes: &[u8]) -> Model {
    let dir = scratch();
    let path = dir.join("m.gguf");
    fs::write(&path, bytes).unwrap();
    from_gguf(&path, "m".into(), "path", 0).unwrap()
}

#[test]
fn kv_cache_matches_llama_cpp_logged_sizes() {
    // Ollama logs on the validation Mac: Llama 3.1 8B at n_ctx 8192 → 1024 MiB,
    // Qwen2.5 7B (28 layers, 4 KV heads × 128) at 4096 → 224 MiB.
    let m = model(&llama("llama", 32, 8));
    assert_eq!(m.kv_bytes(8192, KvType::F16), Some(1024 * MIB));
    assert_eq!(m.quant.as_deref(), Some("Q4_K_M"));
    assert_eq!(m.vocab, Some(3));
    let qwen = model(&gguf(&[
        ("general.architecture", V::Str("qwen2")),
        ("qwen2.block_count", V::U32(28)),
        ("qwen2.embedding_length", V::U32(3584)),
        ("qwen2.attention.head_count", V::U32(28)),
        ("qwen2.attention.head_count_kv", V::U32(4)),
    ]));
    assert_eq!(qwen.kv_bytes(4096, KvType::F16), Some(224 * MIB));
    assert_eq!(qwen.kv_bytes(4096, KvType::Q8_0), Some(119 * MIB));
}

#[test]
fn per_layer_heads_and_sliding_windows_follow_gguf_metadata() {
    // Gemma 4 12B layout, against llama-server's logged KV buffers.
    let heads: Vec<u32> = (0..48).map(|i| if i % 6 == 5 { 1 } else { 8 }).collect();
    let pattern: Vec<bool> = (0..48).map(|i| i % 6 != 5).collect();
    let m = model(&gguf(&[
        ("general.architecture", V::Str("gemma4")),
        ("gemma4.block_count", V::U32(48)),
        ("gemma4.embedding_length", V::U32(3840)),
        ("gemma4.attention.head_count", V::U32(16)),
        ("gemma4.attention.head_count_kv", V::U32s(&heads)),
        ("gemma4.attention.key_length", V::U32(512)),
        ("gemma4.attention.value_length", V::U32(512)),
        ("gemma4.attention.key_length_swa", V::U32(256)),
        ("gemma4.attention.value_length_swa", V::U32(256)),
        ("gemma4.attention.sliding_window", V::U32(1024)),
        (
            "gemma4.attention.sliding_window_pattern",
            V::Bools(&pattern),
        ),
    ]));
    assert!(m.notes.is_empty());
    // LM Studio defaults (4 slots, -ub 512) at 32768: 512 MiB global + 1440 MiB
    // SWA (4608 cells). Sliding layers stop growing past window × slots + ubatch.
    assert_eq!(m.kv_bytes(32768, KvType::F16), Some((512 + 1440) * MIB));
    let long = m.kv_bytes(65536, KvType::F16).unwrap() - m.kv_bytes(32768, KvType::F16).unwrap();
    assert_eq!(long, 8 * 2 * 512 * 32768 * 2);
    // One slot, -ub 512 at 8192: 128 + 480 MiB (1536 SWA cells).
    let one = Model { slots: 1, ..m };
    assert_eq!(one.kv_bytes(8192, KvType::F16), Some((128 + 480) * MIB));
    // Ollama 0.31 (1 slot, -ub 1024) at 4096: 64 + 640 MiB (2048 cells).
    let ollama = Model {
        ubatch: 1024,
        ..one
    };
    assert_eq!(ollama.kv_bytes(4096, KvType::F16), Some(704 * MIB));
    // A context checkpoint copies one slot's window: logged 320.013 MiB.
    assert_eq!(ollama.checkpoint_bytes(8192, KvType::F16), 320 * MIB);
    let need = ollama.need(8192, KvType::F16, None);
    assert_eq!(
        need.growth,
        LLAMA_SERVER_PROMPT_CACHE + 30 * 320 * MIB,
        "prompt cache plus 30 more checkpoints"
    );
    assert_eq!(need.host, need.growth);
}

#[test]
fn unmodeled_attention_is_unavailable_not_zero() {
    let m = model(&gguf(&[
        ("general.architecture", V::Str("deepseek2")),
        ("deepseek2.block_count", V::U32(4)),
        ("deepseek2.attention.kv_lora_rank", V::U32(512)),
    ]));
    assert_eq!(m.kv_bytes(4096, KvType::F16), None);
    assert_eq!(m.need(4096, KvType::F16, None).kv, None);
    assert_eq!(m.max_context(KvType::F16, None, |_| true), None);
    let swa = model(&gguf(&[
        ("general.architecture", V::Str("gpt-oss")),
        ("gpt-oss.block_count", V::U32(2)),
        ("gpt-oss.embedding_length", V::U32(64)),
        ("gpt-oss.attention.head_count", V::U32(1)),
        ("gpt-oss.attention.sliding_window", V::U32(128)),
    ]));
    assert_eq!(
        swa.notes,
        ["sliding-window layout not in metadata: KV is an upper bound"]
    );
    assert_eq!(swa.kv_bytes(1024, KvType::F16), Some(2 * 128 * 1024 * 2));
}

#[test]
fn malformed_headers_fail_without_panicking() {
    let good = llama("llama", 32, 8);
    for bad in [
        b"GGUF".to_vec(),
        b"FUGG\x03\0\0\0".to_vec(),
        good[..good.len() - 7].to_vec(),
        [&b"GGUF\x03\0\0\0"[..], &[0; 8], &u64::MAX.to_le_bytes()].concat(),
        [&b"GGUF\x01\0\0\0"[..], &[0; 16]].concat(),
    ] {
        let dir = scratch();
        let path = dir.join("bad.gguf");
        fs::write(&path, bad).unwrap();
        assert!(from_gguf(&path, "x".into(), "path", 0).is_err());
    }
}

#[test]
fn scan_adds_projectors_and_skips_split_tails() {
    let dir = scratch();
    let model_dir = dir.join("pub/model-GGUF");
    fs::create_dir_all(&model_dir).unwrap();
    let body = llama("llama", 32, 8);
    fs::write(model_dir.join("m-00001-of-00002.gguf"), &body).unwrap();
    fs::write(model_dir.join("m-00002-of-00002.gguf"), [0; 100]).unwrap();
    let projector = gguf(&[
        ("general.architecture", V::Str("clip")),
        ("general.type", V::Str("mmproj")),
    ]);
    fs::write(model_dir.join("mmproj-m-f16.gguf"), &projector).unwrap();
    let mut lib = Library::default();
    lib.scan(&dir, "lmstudio", 2);
    assert_eq!(lib.models.len(), 1, "{:?}", lib.skipped);
    assert_eq!(lib.models[0].name, "m-00001-of-00002");
    assert_eq!(
        lib.models[0].weights,
        (body.len() + 100 + projector.len()) as u64
    );
    assert!(lib.skipped.is_empty());
}

#[test]
fn mlx_configs_count_only_attention_layers() {
    let dir = scratch();
    let write = |name: &str, config: &str| {
        let d = dir.join(name);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("config.json"), config).unwrap();
        fs::write(d.join("model.safetensors"), [0; 1000]).unwrap();
        d
    };
    // gpt-oss: alternating sliding (128) and full layers, 8 KV heads × 64.
    let oss = write(
        "oss",
        r#"{"architectures":["GptOssForCausalLM"],"model_type":"gpt_oss","num_hidden_layers":4,"num_attention_heads":64,
        "num_key_value_heads":8,"head_dim":64,"sliding_window":128,"vocab_size":1000,"max_position_embeddings":131072,
        "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],
        "quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#,
    );
    let m = from_config(&oss, "oss".into(), "lmstudio").unwrap();
    // LM Studio's own rule: gpt-oss with 64-wide heads runs fused prefill attention.
    assert!(m.fused_attention);
    assert_eq!(m.mlx_path, Some(MlxPath::Batched));
    assert_eq!(
        (m.format, m.quant.as_deref(), m.weights),
        (Format::Mlx, Some("mxfp4"), 1000)
    );
    let per_cell = 8 * 2 * 64 * 2;
    assert_eq!(
        m.kv_bytes(4096, KvType::F16),
        Some(2 * per_cell * 4096 + 2 * per_cell * 128)
    );
    // LFM2-style hybrid: convolution layers hold no KV; nested text_config wins.
    let lfm = write(
        "lfm",
        r#"{"architectures":["Lfm2ForConditionalGeneration"],"num_hidden_layers":99,
        "text_config":{"num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"hidden_size":256,
        "layer_types":["conv","full_attention","conv"]}}"#,
    );
    let m = from_config(&lfm, "lfm".into(), "path").unwrap();
    assert_eq!(m.kv_bytes(256, KvType::F16), Some(2 * 2 * 64 * 256 * 2));
    assert_eq!(m.notes, ["recurrent/convolution state not counted"]);
    // Hybrid models generate sequentially in LM Studio; pure attention batches.
    let lms = from_config(&lfm, "lfm".into(), "lmstudio").unwrap();
    assert_eq!(lms.mlx_path, Some(MlxPath::Sequential));
    let kv = lms.kv_bytes(8192, KvType::F16).unwrap();
    let need = lms.need(8192, KvType::F16, None);
    assert_eq!(need.growth, 8 * kv, "up to 10 snapshots, 2 already in high");
    assert_eq!(need.host, 0, "MLX buffers are wired Metal memory");
    let qwen = write(
        "qwen",
        r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","num_hidden_layers":36,
        "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"hidden_size":4096,"vocab_size":151936}"#,
    );
    let q = from_config(&qwen, "q".into(), "lmstudio").unwrap();
    assert_eq!(q.mlx_path, Some(MlxPath::Batched));
    // DeepSeek-R1-Qwen3 8B at 8k: 8k prefill scores (32 heads × 8 B × 2048 × 8192 = 4 GiB).
    let n = q.need(8192, KvType::F16, None);
    assert_eq!(n.high - n.low, 2410 * MIB - GIB / 10 + 4 * GIB);
    // At 32k LM Studio shrinks its prefill chunks to stay under the working set − 3 GiB.
    let ws = 17 * GIB;
    assert_eq!(
        q.need(32768, KvType::F16, Some(ws)).high,
        ws - 3 * GIB + 2410 * MIB
    );
    let bert = write(
        "bert",
        r#"{"architectures":["BertModel"],"num_hidden_layers":6}"#,
    );
    assert!(from_config(&bert, "bert".into(), "path").is_err());
}

#[test]
fn ollama_digests_cannot_escape_the_blob_store() {
    let root = scratch();
    let manifests = root.join("manifests");
    let path = manifests.join("registry.ollama.ai/library/evil/latest");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:../../etc/passwd"}]}"#).unwrap();
    assert_eq!(
        ollama_model(&root, &manifests, &path).unwrap_err(),
        "manifest without model layer"
    );
    fs::create_dir_all(root.join("blobs")).unwrap();
    fs::write(root.join("blobs/sha256-ab12"), llama("llama", 32, 8)).unwrap();
    fs::write(
        &path,
        r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:ab12"}]}"#,
    )
    .unwrap();
    assert_eq!(
        ollama_model(&root, &manifests, &path).unwrap().name,
        "evil:latest"
    );
    // A draft layer is loaded alongside: its weights and KV count, and so does
    // llama-server's prompt cache.
    let draft = llama("llama", 2, 8);
    fs::write(root.join("blobs/sha256-cd34"), &draft).unwrap();
    fs::write(
        &path,
        r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:ab12"},
        {"mediaType":"application/vnd.ollama.image.draft","digest":"sha256:cd34"}]}"#,
    )
    .unwrap();
    let m = ollama_model(&root, &manifests, &path).unwrap();
    assert_eq!(
        m.weights,
        (llama("llama", 32, 8).len() + draft.len()) as u64
    );
    assert_eq!(m.kv_bytes(8192, KvType::F16), Some(34 * 32 * MIB));
    let need = m.need(8192, KvType::F16, None);
    assert_eq!(
        (need.growth, need.sustained),
        (
            LLAMA_SERVER_PROMPT_CACHE,
            need.high + LLAMA_SERVER_PROMPT_CACHE
        )
    );
}

#[test]
fn runtime_default_contexts_follow_each_runtimes_settings() {
    let root = scratch();
    let manifests = root.join("manifests");
    let path = manifests.join("registry.ollama.ai/library/m/latest");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::create_dir_all(root.join("blobs")).unwrap();
    fs::write(root.join("blobs/sha256-ab12"), llama("llama", 32, 8)).unwrap();
    let layers = r#"{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:ab12"}"#;
    fs::write(&path, format!(r#"{{"layers":[{layers}]}}"#)).unwrap();
    let m = ollama_model(&root, &manifests, &path).unwrap();
    // Ollama's GPU-memory default: 4k below 24 GiB of Metal working set, then 32k, 256k.
    assert_eq!(m.runtime_context(Some(17 * GIB)).unwrap().0, 4096);
    assert_eq!(m.runtime_context(Some(30 * GIB)).unwrap().0, 32768);
    // 256k exceeds the model's trained 131072 tokens.
    assert_eq!(m.runtime_context(Some(64 * GIB)).unwrap().0, 131072);
    assert_eq!(m.runtime_context(None), None);
    // A Modelfile num_ctx wins.
    fs::write(
        root.join("blobs/sha256-cd34"),
        r#"{"num_ctx":16384,"temperature":1}"#,
    )
    .unwrap();
    fs::write(
        &path,
        format!(
            r#"{{"layers":[{layers},{{"mediaType":"application/vnd.ollama.image.params","digest":"sha256:cd34"}}]}}"#
        ),
    )
    .unwrap();
    let m = ollama_model(&root, &manifests, &path).unwrap();
    assert_eq!(
        m.runtime_context(Some(17 * GIB)),
        Some((16384, "Modelfile num_ctx"))
    );
    // Other stores have no default of their own.
    assert_eq!(
        model(&llama("llama", 32, 8)).runtime_context(Some(GIB)),
        None
    );
}

/// A Mac with plenty of free memory: `free` GiB free, nothing else reclaimable.
fn capacity(free: u64, machine: u64, gpu: Option<u64>) -> Capacity {
    let pressure = Pressure {
        free: free * GIB,
        purgeable: 0,
        file_cache: 0,
        pressure_input: free * GIB + 4 * GIB,
        compressor: 0,
        idle: 0,
        ratio: 1.0,
    };
    Capacity {
        pressure,
        machine,
        gpu,
        onsets: pressure.forecast(64 * GIB, 0),
    }
}

#[test]
fn prompt_cache_growth_decides_the_verdict() {
    let need = Need {
        context: 8192,
        kv: Some(GIB),
        low: 5 * GIB,
        high: 6 * GIB,
        growth: 8 * GIB,
        host: 8 * GIB,
        sustained: 14 * GIB,
    };
    let c = capacity(10, 18 * GIB, Some(17 * GIB));
    // Loading alone fits in free memory; a day of conversations would swap.
    assert_eq!(need.verdict(&c), Verdict::CloseApps);
    assert!(c.forecast(&need).swap > 0);
    let short = Need {
        growth: 0,
        host: 0,
        sustained: 6 * GIB,
        ..need
    };
    assert_eq!(short.verdict(&c), Verdict::Fits);
    // Growth beyond what the Mac holds even with apps closed.
    assert_eq!(
        Need {
            growth: 20 * GIB,
            host: 20 * GIB,
            sustained: 26 * GIB,
            ..need
        }
        .verdict(&c),
        Verdict::Outgrows
    );
}

#[test]
fn verdicts_degrade_in_order_and_context_search_is_exact() {
    let m = model(&llama("llama", 32, 8));
    let need = Need {
        growth: 0,
        host: 0,
        sustained: m.need(8192, KvType::F16, None).high,
        ..m.need(8192, KvType::F16, None)
    };
    let h = need.high;
    let roomy = h.div_ceil(GIB) + 1;
    assert_eq!(need.verdict(&capacity(roomy, h, Some(h))), Verdict::Fits);
    assert_eq!(need.verdict(&capacity(0, h, Some(h))), Verdict::CloseApps);
    assert_eq!(
        need.verdict(&capacity(0, h, Some(need.low - 1))),
        Verdict::OverGpu
    );
    assert_eq!(
        need.verdict(&capacity(0, need.low - 1, None)),
        Verdict::TooBig
    );
    let limit = m.need(10000, KvType::F16, None).high;
    let best = m
        .max_context(KvType::F16, None, |n| n.high <= limit)
        .unwrap();
    // 10000 pads to 10240 cells, the largest multiple of 256 within the limit.
    assert_eq!(best, 10240);
    assert!(m.need(best + 256, KvType::F16, None).high > limit);
    assert_eq!(m.max_context(KvType::F16, None, |_| true), Some(131072));
    assert_eq!(
        m.max_context(KvType::F16, None, |n| n.high <= m.weights),
        None
    );
}

#[test]
fn inference_processes_match_by_name_only() {
    for name in ["ollama", "llama-server", "LM Studio Helper", "llmster"] {
        assert!(is_inference(name), "{name}");
    }
    for name in ["Safari", "python3.12", "llamasoft", "zsh"] {
        assert!(!is_inference(name), "{name}");
    }
}
