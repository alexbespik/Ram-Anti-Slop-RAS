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
