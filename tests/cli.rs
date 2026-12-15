use serde_json::Value;
use std::process::Command;

fn ras(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_ras"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn invalid_arguments_fail_without_emitting_a_snapshot() {
    for args in [
        &["--watch", "0"][..],
        &["--watch", "NaN"],
        &["--reserve", "-1"],
        &["--reserve", "inf"],
        &["--reserve", "17179869184"],
        &["--json", "--details"],
        &["--count", "2"],
        &["--watch", "1", "--count", "0"],
        &["--reserve"],
        &["--unknown"],
        &["cpu", "gpu"],
        &["--indicators", "cpu"],
        &["menu", "--indicators", "ram,invalid"],
        &["top", "--json"],
        &["--ctx", "4096"],
        &["mem", "--kv", "q8_0"],
        &["llm", "--kv", "f32"],
        &["llm", "--ctx", "0"],
        &["llm", "--ctx", "many"],
    ] {
        let output = ras(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
}

#[test]
fn invalid_arguments_cannot_control_the_terminal() {
    let input = "bad\x1b[2J\r\n\u{202e}name";
    for args in [&[input][..], &["menu", "--indicators", input]] {
        let output = ras(args);
        assert_eq!(output.status.code(), Some(2));
        let message = std::str::from_utf8(&output.stderr).unwrap();
        assert!(message.contains("bad"));
        assert!(
            !message
                .trim_end()
                .contains(['\x1b', '\r', '\n', '\u{202e}'])
        );
    }
}

#[test]
fn llm_reports_explicit_model_files_without_discovery() {
    // Minimal GGUF: Llama 3.1 8B attention shape (32 layers, 8 KV heads × 128).
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend(0u64.to_le_bytes());
    let kv: [(&str, u32); 5] = [
        ("llama.block_count", 32),
        ("llama.embedding_length", 4096),
        ("llama.attention.head_count", 32),
        ("llama.attention.head_count_kv", 8),
        ("llama.context_length", 131072),
    ];
    gguf.extend((kv.len() as u64 + 1).to_le_bytes());
    let string = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    string(&mut gguf, "general.architecture");
    gguf.extend(8u32.to_le_bytes());
    string(&mut gguf, "llama");
    for (key, value) in kv {
        string(&mut gguf, key);
        gguf.extend(4u32.to_le_bytes());
        gguf.extend(value.to_le_bytes());
    }
    let path = std::env::temp_dir().join(format!("ras-cli-{}.gguf", std::process::id()));
    std::fs::write(&path, &gguf).unwrap();
    let output = ras(&["llm", path.to_str().unwrap(), "--ctx", "8192", "--json"]);
    std::fs::remove_file(&path).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let model = &report["models"][0];
    assert_eq!(report["models"].as_array().unwrap().len(), 1);
    assert_eq!(model["weights"], gguf.len() as u64);
    assert_eq!(model["need"]["kv"], 1u64 << 30);
    assert_eq!(model["max_context_best"].as_u64().map(|n| n % 256), Some(0));
    assert!(report["capacity"]["machine"].is_u64());
    assert!(report["capacity"]["onsets"]["level"].is_string());
    assert!(model["verdict"].is_string());
    assert!(model["forecast"]["level"].is_string());
}

#[test]
fn watch_produces_independent_json_lines_and_real_rate_history() {
    let output = ras(&[
        "--json",
        "--watch",
        "0.1",
        "--count",
        "2",
        "--reserve",
        "1.5",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines: Vec<Value> = std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    let first = &lines[0]["metrics"];
    assert_eq!(first["reserve"]["value"], 1_610_612_736);
    assert_eq!(first["pageins"]["quality"], "unavailable");
    assert!(first["pageins"]["value"].is_null());
    assert!(lines[1]["metrics"]["pageins"]["value"].is_number());
    let timestamp = first["physical"]["timestamp_ms"].as_u64().unwrap();
    for (key, metric) in first.as_object().unwrap() {
        assert_eq!(metric["timestamp_ms"], timestamp);
        for field in [
            "scope",
            "unit",
            "quality",
            "source",
            "access",
            "method",
            "limitations",
        ] {
            assert!(!metric[field].as_str().unwrap().is_empty(), "{key}.{field}");
        }
        assert_eq!(
            metric["value"].is_null(),
            metric["quality"] == "unavailable"
        );
    }
}
