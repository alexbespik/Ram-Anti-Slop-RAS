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
    // Gemma 4 12B layout. Ollama 0.31 (-ub 1024) logged 2048 SWA cells: 64 MiB
    // global + 640 MiB SWA at n_ctx 4096 (older runs at -ub 512: 480 MiB).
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
    assert_eq!(m.kv_bytes(4096, KvType::F16), Some(704 * MIB));
    assert!(m.notes.is_empty());
    // Sliding layers stop growing past window + micro-batch.
    let long = m.kv_bytes(65536, KvType::F16).unwrap() - m.kv_bytes(32768, KvType::F16).unwrap();
    assert_eq!(long, 8 * 2 * 512 * 32768 * 2);
}

#[test]
fn unmodeled_attention_is_unavailable_not_zero() {
    let m = model(&gguf(&[
        ("general.architecture", V::Str("deepseek2")),
        ("deepseek2.block_count", V::U32(4)),
        ("deepseek2.attention.kv_lora_rank", V::U32(512)),
    ]));
    assert_eq!(m.kv_bytes(4096, KvType::F16), None);
    assert_eq!(m.need(4096, KvType::F16).kv, None);
    assert_eq!(m.max_context(u64::MAX, KvType::F16), None);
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
        r#"{"architectures":["GptOssForCausalLM"],"num_hidden_layers":4,"num_attention_heads":64,
        "num_key_value_heads":8,"head_dim":64,"sliding_window":128,"vocab_size":1000,"max_position_embeddings":131072,
        "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],
        "quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#,
    );
    let m = from_config(&oss, "oss".into(), "lmstudio").unwrap();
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
    let need = m.need(8192, KvType::F16);
    assert_eq!(
        (need.growth, need.sustained),
        (
            LLAMA_SERVER_PROMPT_CACHE,
            need.high + LLAMA_SERVER_PROMPT_CACHE
        )
    );
}

#[test]
fn prompt_cache_growth_decides_the_verdict() {
    let need = Need {
        context: 8192,
        kv: Some(GIB),
        low: 5 * GIB,
        high: 6 * GIB,
        growth: 8 * GIB,
        sustained: 14 * GIB,
    };
    let c = Capacity {
        headroom: 10 * GIB,
        tight: 12 * GIB,
        machine: 18 * GIB,
        gpu: Some(17 * GIB),
    };
    // Loading alone fits the headroom; a day of conversations would not.
    assert_eq!(need.verdict(&c), Verdict::CloseApps);
    assert_eq!(
        Need {
            growth: 0,
            sustained: 6 * GIB,
            ..need
        }
        .verdict(&c),
        Verdict::Fits
    );
}

#[test]
fn verdicts_degrade_in_order_and_context_search_is_exact() {
    let m = model(&llama("llama", 32, 8));
    let need = m.need(8192, KvType::F16);
    let cap = |headroom, tight, machine, gpu| Capacity {
        headroom,
        tight,
        machine,
        gpu,
    };
    let h = need.high;
    assert_eq!(need.verdict(&cap(h, h, h, Some(h))), Verdict::Fits);
    assert_eq!(need.verdict(&cap(h - 1, h, h, None)), Verdict::Tight);
    assert_eq!(need.verdict(&cap(0, 0, h, Some(h))), Verdict::CloseApps);
    assert_eq!(
        need.verdict(&cap(0, 0, h, Some(need.low - 1))),
        Verdict::OverGpu
    );
    assert_eq!(
        need.verdict(&cap(0, 0, need.low - 1, None)),
        Verdict::TooBig
    );
    let limit = m.need(10000, KvType::F16).high;
    let best = m.max_context(limit, KvType::F16).unwrap();
    // 10000 pads to 10240 cells, the largest multiple of 256 within the limit.
    assert_eq!(best, 10240);
    assert!(m.need(best + 256, KvType::F16).high > limit);
    assert_eq!(m.max_context(u64::MAX, KvType::F16), Some(131072));
    assert_eq!(m.max_context(m.weights, KvType::F16), None);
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
