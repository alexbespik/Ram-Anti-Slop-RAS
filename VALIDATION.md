# RAS release validation

## 2026-12-14 (evening): real model loads with full contexts

The earlier check compared estimates with llama.cpp's *logged* buffers. That misses memory a runtime takes later: the case where a model loaded fine and then grew until the Mac ran out. This round loaded real models, filled the context, and measured what the machine actually lost. The user authorized loading models and filling contexts for this test. Mac: M5, 24 GiB, macOS 27.0.1, about 14 GiB available before each test, ordinary apps left open.

### Method

The harness is [`validation/llm_fit.py`](validation/llm_fit.py), development-only. It uses RAS for both planning and measurement:

1. **Predict.** `ras llm --json --ctx N` gives need low/high/sustained for the exact model. The test runs only if *high* ≤ what RAS says is obtainable without swap (available + compressible). Ollama's 8 GiB prompt-cache growth can't build up in a single test, so it is checked separately (step 6).
2. **Meter.** `ras proc --json --watch 0.5` streams in-use, available, wired, file cache, compressor, pressure, swap and every process's footprint for the whole run.
3. **Baseline.** Median of 4 s of samples before loading.
4. **Load and fill.**
   - Ollama 0.31: `/api/generate` with `num_ctx = N`, one slot, f16 KV, flash attention auto; Ollama starts llama-server with `-ub 1024`.
   - LM Studio: `lms load -c N --gpu max --parallel 1`, then `/v1/completions`.
   - A short probe measures characters per token, then a raw prompt fills ≈92% of N (the token count reported by the server is recorded), followed by 16 generated tokens.
   - A watchdog unloads the model if pressure leaves *normal* or swap grows 512 MiB. Neither happened.
5. **Measure.**
   - *Demand* = rise in RAS *in use* while loaded, relative to the mean of the before and after baselines, so background drift cancels.
   - Plus GGUF file pages that Metal doesn't map. They stay resident but count as file cache: per model, max(0, file size − MTL0_Mapped buffer), from llama.cpp's log.
   - *Peak* = the highest in-use sample from load to the end of generation.
   - For llama-server, the RAM prompt cache it reports holding is subtracted before comparing with *high*, and counted against *sustained*.
6. **Growth test.** Four unrelated ≈15k-token prompts in a row at 16k context, measuring in-use after each one.
7. **Unload.** Wait, re-measure baseline, and report drift; the largest drift was 0.2 GiB.

Pass = peak ≤ predicted high (and ≤ sustained). Estimates were revised after the first round exposed three under-predictions, so the MLX formula is **fitted to the same runs it is checked against**. It still needs out-of-sample confirmation.

### Results (GiB, peak during fill and generation)

| Runtime · model · context (tokens filled) | Predicted low–high | Measured peak | |
|---|---:|---:|---|
| Ollama · qwen2.5-coder 7B Q4_K_M · 4k (3,669) | 4.68–5.25 | 4.85 | ok |
| Ollama · qwen2.5-coder 7B · 16k (15,432) | 5.34–6.00 | 5.79 | ok |
| Ollama · qwen2.5-coder 7B · 32k (31,619)¹ | –7.00 | 6.78 | ok |
| Ollama · llama3.1 8B Q4_K_M · 8k (7,825) | 5.68–6.24 | 5.95 | ok |
| Ollama · llama3.1 8B · 32k (31,225)¹ | –9.43 | 8.81 | ok |
| Ollama · gemma4 12B + draft + projector · 8k (8,027) | 8.38–9.83 | 9.52 | ok |
| Ollama · gemma4 12B · 32k (31,880) | 8.81–10.53 | 10.41 + 0.45 prompt cache | ok, 0.12 margin |
| LM Studio MLX · DeepSeek-R1-Qwen3 8B 4-bit · 4k (3,669) | 4.95–7.28 | 6.69 | ok² |
| LM Studio MLX · same · 8k (7,823) | 5.52–8.40 | 7.34 | ok² |
| LM Studio MLX · same · 16k (15,432) | 6.64–10.65 | 9.77 | ok² |
| LM Studio MLX · LFM2.5 1.2B 8-bit · 32k (30,306) | 1.63–3.11 | 3.07 | ok², 0.04 margin |
| LM Studio MLX · gemma-4-E4B 4-bit · 16k (15,851) | 6.73–9.60 | 9.41 | ok² |

¹ Measured before the final GGUF revision and not re-run since. ² In-sample: the MLX overhead was fitted to these runs.

**Growth test** (Ollama qwen2.5-coder, 16k context): peak in-use rose 5.36 → 6.36 → 7.20 → 8.00 GiB over four unrelated prompts, while the load-time estimate's high end was 5.88. llama-server logged its RAM prompt cache growing to 2,546 MiB after four saves, against a configured limit of 8,192 MiB. This is the "grows as you use it" failure.

### What the loads showed, and what changed in RAS

- **GGUF weights stay out of "available".** llama.cpp's Metal mapping wires the mmap'd weights (+4.4 GiB wired for qwen). Only the CPU-mapped remainder stays as file cache. RAS's *in use* rose by weights + KV + compute, as the availability model expects.
- **Ollama prompt cache grows with use (fixed).** llama-server keeps the previous conversation's KV state in RAM each time a new one starts, up to `--cache-ram 8192` MiB, and Ollama doesn't lower it. Ollama models now carry **+grow 8 GiB**. Verdicts and max context use *sustained = high + grow*, so "fits now" means it still fits after many conversations.
- **Ollama loads extra models (fixed).** Gemma 4's manifest adds a draft (speculative MTP) model with its own KV and compute, plus a vision projector. RAS now counts the draft's weights, its KV (all layers), its compute, and 360 MiB of projector compute. Before the fix it under-predicted Gemma 4 by up to 2.3 GiB.
- **Ollama uses `-ub 1024` (fixed).** Sliding-window caches held window + 1024 cells (2,048 for Gemma 4), not + 512.
- **MLX held about twice the KV (fixed, empirically).** The LM Studio MLX engine's footprint after a filled context was weights + ~2× KV + logits scratch: 9.77 GiB at 16k for an 8B model RAS had put at 7.60. MLX high is now weights + 2 × KV + 0.7 GiB + vocabulary × 8 KiB, the last term being f32 logits for a 2048-token prefill chunk, as with Gemma's 262k vocabulary. Possible causes: KV reallocation in 256-token steps with freed buffers kept by MLX's allocator, or LM Studio keeping a prompt-cache copy. Neither is established.
- **Compute grows with context (fixed).** llama.cpp compute buffers grew 4–9 KiB per token (qwen 147 → 406 MiB from 4k to 32k); high adds 8 KiB per token.
- **No pressure or swap in any run.** Every load stayed at *normal* pressure and the swap watchdog never fired.

### Not covered yet

- LM Studio's GGUF (llama.cpp) engine.
- KV quantization (q8_0/q4_0) and flash attention off.
- Multiple parallel slots.
- Larger models: gpt-oss-20b, gemma-4-26B.
- Contexts above 32k.
- MLX conversation growth.
- Out-of-sample MLX models.
- Runs under memory pressure.
- Other Macs.
- `lms load --estimate-only` comparison: the harness didn't capture its output (LM Studio printed 6.02 GiB for DeepSeek 8B at 8k when run by hand; measured peak 7.34).

## 2026-12-14: available memory, local LLM fit, btop-style dashboard

Same Mac (Apple M5, 24 GiB, macOS 27.0.1 26A434, Rust 1.100.1), ordinary desktop load (browser, Telegram, terminal, Stats), no inference runtime running. No model was loaded, no memory pressure was induced.

- `cargo fmt --all --check`, `cargo clippy --locked --all-targets -- -D warnings`: clean. `cargo test --locked --release`: 31 passed (18 library, 4 CLI, 9 memory accounting).
- **Availability.** Run back to back, the 860e1ec build printed `CPU pageable estimate 0.00 GiB` (0.73 GiB strictly free, normal pressure, no swap) and this build printed Available 6.53 GiB = free 0.82 + file cache 5.51 + purgeable 0.19, headroom 3.53 GiB after the 3 GiB reserve, and 1.25 GiB compressible at the observed 1.75:1 ratio. The derived kernel pressure input read 69.5% of RAM while `sysctl kern.memorystatus_level` read 71% moments later (the kernel excludes secluded pages and updates asynchronously). The XNU formulas were checked in `osfmk/vm/vm_page.h` (`VM_CHECK_MEMORYSTATUS`, `AVAILABLE_NON_COMPRESSED_MEMORY`), `osfmk/vm/vm_pageout.c` (`memorystatus_level`) and `osfmk/vm/vm_resident.c` (purgeable counts only unwired volatile pages; speculative pages also count as pageable external). The Telegram/Discord scenario was not re-run.
- **LLM estimates vs llama.cpp.** Ollama's own server logs from earlier ordinary use record llama.cpp buffer sizes. Estimates below come from `ras llm --ctx N --json` on the same GGUF blobs (MiB):

| Model, context | Logged model buffers | File (RAS weights) | Logged KV | RAS KV | Logged compute | Logged sum | RAS need low–high |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama3.1 8B Q4_K_M, 4096 | 4685 | 4692 | 512 | 512 | 124 | 5321 | 5307–5813 |
| llama3.1 8B Q4_K_M, 8192 | 4685 | 4692 | 1024 | 1024 | 264 | 5973 | 5819–6325 |
| dolphin-llama3 8B Q4_0, 8192 | 4438 | 4445 | 1024 | 1024 | 264 | 5726 | 5571–6078 |
| qwen2.5-coder 7B Q4_K_M, 4096 | 4460 | 4466 | 224 | 224 | 147 | 4831 | 4792–5345 |
| qwen2.5-coder 7B Q4_K_M, 8192 | 4460 | 4466 | 448 | 448 | 310 | 5218 | 5016–5569 |
| qwen2.5-coder 7B Q4_K_M, 16384 | 4460 | 4466 | 896 | 896 | 342 | 5698 | 5464–6017 |
| gemma4 12B Q4_K_M + projector, 4096 | 7812 | 7206 | 544 | 544 | 132 | 8488 | 7852–8620 |

KV matched exactly in every logged case, including Gemma 4's interleaved sliding-window layers (64 MiB global + 480 MiB SWA). Weights matched within 0.2% except Gemma 4, whose CPU + Metal *mapped* buffers exceed the file by 11%; whether those mappings overlap physically is unresolved. Logged sums omit the runner's own process memory, so they bound real use from below. MLX estimates have no logged ground truth here.
- **Superseded LLM overhead.** The overhead range in the table above predates the load tests; the current model is in the section above.
- **Dashboard.** Rendered `ras top` in a PTY through a VT100 emulator (pyte) at 80×24, 100×32, 120×40, 130×44 and 200×56: borders, braille graphs, per-core meters, memory, GPU, sys, LLM and process panels laid out without overlap. Exercised footprint sort, `/` filter, context doubling and KV switching; `q` left the alternate screen and restored the cursor every time.
- **Cost.** 20 s steady-state window after startup, 120×40 PTY: `ras top --watch 2` 0.65% of one core, identical to the 860e1ec dashboard measured the same way minutes apart; `--watch 1` 1.40%. Footprint 6.5 MiB (peak 8.8 MiB). `ras llm` with 12 local models: 0.32 s wall, 5.3 MiB peak footprint. `ras` overview: 2.0 MiB peak footprint. `ras menu --watch 0.5 --count 3` exited cleanly; the native panels were not visually re-inspected.

## 2026-12-12 release
Local Apple M5, 24 GiB, arm64 macOS 27.0.1 (26A434), Rust 1.100.1. Results describe this run, not guarantees. See [SPEC.md](SPEC.md) for commands and accounting. The earlier memory-only run below is retained for historical context.

## Correctness and packaging

`cargo fmt --all --check`, `cargo clippy --locked --all-targets -- -D warnings`, `./package.sh`, `cargo test --locked --release --lib --test cli --test memory` (20 passed), `codesign --verify --strict target/release/RAS.app`, plist lint and ZIP integrity passed. Local ad-hoc signature; not notarized. No installer, launch agent or privileged helper. Use `target/release/ras` for terminal commands or open `target/release/RAS.app` for monitoring.

- CLI: exercised every resource command, JSON, explanation, reserve zero and 24 GiB. Reported 25,769,803,776 physical bytes; Metal recommended 19,069,665,280 bytes. Compressor 3.00 GiB physical, 5.23 GiB contents versus `vm_stat` 196,935 and 342,612 pages at 16 KiB. File-backed 6.02 GiB versus 394,857 pages. `vm.swapusage` zero. Samples aren't simultaneous: free memory moved between calls.
- Load 1.79, 1.87, 1.93 matched `uptime`. Ten logical CPUs. en0 RX 2,133,601,508 bytes matched `netstat -ibn`. Stats RSS 93,257,728 bytes matched `ps` 91,072 KiB. Data 924.4 GiB total, 506.5 available matched `df -k`. `pmset -g batt`: 80%, AC, not charging. These are spot checks, not independent calibration of thermals, energy or GPU clocks.
- `ras gpu`: 13 PIDs with paired queue counters, including WindowServer. Private client time can overlap and isn't utilization. Only 487 processes readable vs 316 skipped in a separate `ras proc` run. CPU and ANE energy channels disabled on this OS; hardware CPU power, ANE utilization and additional GPU allocation limit unavailable. No stress test or cache purge. The passive budget is an observed scenario, not a validated prediction of application latency.
- Terminal: ran in a 108×32 PTY; observed in-place updates, pause, footprint/RSS/CPU sorts, scroll input, resume and clean `q` restoration. Packaged desktop: observed live graphs, all seven indicator buttons and their AppKit detail views, then clean timed exit. Menu-only mode sampled without an open popover. The OS can hide status items; settings interaction was not independently confirmed.

## Short release measurements

25 warm spawns through exit: median 15.07 ms, p95 18.75 ms, max 19.76 ms. `/usr/bin/time -l` overview peak physical footprint 2.05 MiB, peak RSS 8.09 MiB. `cargo bench --locked --bench sample`: mean burst VM 2.40 µs, overview 11.66 ms, full 13.03 ms without rendering. Burst reads can hit caches.

For live processes, sample `proc_pid_rusage(RUSAGE_INFO_V6)` after startup and again after the window. Footprint and RSS are distinct; CPU is the user + system time delta after timebase conversion divided by elapsed monotonic time (one core = 100%). Energy is the change in `ri_energy_nj`, not battery drain or Activity Monitor's Energy Impact score. Wakeups are interrupt wakeups. No changes to running peers.

| Process / refresh | Window s | Footprint start → end MiB | RSS end MiB | CPU % | Energy mJ | Wakeups |
|---|---:|---:|---:|---:|---:|---:|
| ras top / 2 s | 6 | 6.16 → 6.25 | 18.05 | 0.47 | 11.02 | 4 |
| btop 1.4.8 / 2 s | 6 | 6.02 → 6.44 | 12.94 | 0.76 | 35.93 | 6 |
| ras menu, default indicators / 2 s | 6 | 19.56 → 19.91 | 61.27 | 0.40 | 5.75 | 16 |
| ras menu, temperature / 2 s | 6 | 17.97 → 18.02 | 59.33 | 0.18 | 7.27 | 15 |
| TG Pro 2.105 / 2 s | 6 | 54.50 → 54.50 | 75.78 | 2.02 | 19.85 | 23 |
| ras menu, RAM/CPU/GPU/temperature / 5 s | 10 | 21.95 → 22.47 | 63.67 | 0.40 | 20.07 | 23 |
| Stats 3.1.2 / RAM 5 s | 10 | 71.49 → 71.61 | 89.22 | 5.06 | 112.51 | 78 |

Matched PTY sizes, refresh and CPU/memory/network/process panels for btop (disk, battery and temperature enabled); implementations still collect different metrics. GUI peers were already running. Stats had the same four module families enabled but only its RAM interval was confirmed. TG Pro has additional functionality. These short windows include scheduling noise and different process ages, not equivalent work or a long-term memory growth test. No superiority claim. With all seven desktop indicators at 1 s after exercising popovers, RAS reached **64.94 MiB footprint and 129.34 MiB RSS** in a spot sample, well above the menu-only budget. Measure again over sustained use before treating this as a low-overhead replacement.

---

# Historical: Rust Phase 1 validation (superseded interface)

Apple M5, 24 GiB, arm64 macOS 27.0.1 (26A434). Swift reference and its tests and research are in `archive/swift/`. No Rust executable was on PATH initially. A checksum-verified official rustup installer provisioned Rust/Cargo 1.100.1 with rustfmt and Clippy under ignored `.tools/`, without altering shell startup files. Run the release binary directly; Rust isn't needed to use it.

```sh
./target/release/ras
./target/release/ras --watch 1
./target/release/ras --details --watch 1 --count 3
./target/release/ras --json
```

For development with this checkout's local toolchain (skip the exports with an existing Rust installation):

```sh
export CARGO_HOME="$PWD/.tools/cargo" RUSTUP_HOME="$PWD/.tools/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --release
cargo build --locked --release
cargo bench --locked --bench sample
```

Format and Clippy passed. All 12 tests passed, including real CLI/JSON watch, missing capabilities, short Mach replies, signed residuals, 4/16 KiB pages, queue skew, extreme reserves, invalid inputs, reset and first-sample behavior. Built a native arm64 executable. After dependency fetch the checks, build and benchmark ran offline. Checked release summary, details, help, explanation, watch, JSON and reserve values 0, 4 and 24 GiB. JSON carried provenance for 32 readings. `--watch` used the same single sampler and emitted a rate only after the baseline.

## Counter comparison

Bracketed the second of three 250 ms JSON samples with `vm_stat`. Values in pages, JSON sample timestamp 1797111438993 ms Unix. Times are close, not atomic.

| Counter | vm_stat before | RAS | vm_stat after |
| --- | ---: | ---: | ---: |
| Strictly free | 69,983 | 70,061 | 69,980 |
| Speculative | 1,746 | 1,746 | 1,746 |
| Active | 558,093 | 558,026 | 558,098 |
| Inactive | 555,508 | 555,507 | 555,507 |
| Wired | 145,663 | 145,653 | 145,663 |
| Purgeable | 9,271 | 9,271 | 9,271 |
| File-backed | 410,836 | 410,835 | 410,836 |
| Anonymous | 704,511 | 704,444 | 704,515 |
| Compressor occupied | 187,710 | 187,710 | 187,709 |

`sysctl hw.memsize` matched 25,769,803,776 bytes, `hw.pagesize` matched 16,384 bytes, and `vm.swapusage` agreed on zero total/used/available. Nonzero swap was not observed. The optional pressure level read 1 (normal). Largest difference from the later `vm_stat` was 81 pages (1.27 MiB). Changes in free were accompanied by changes in active, anonymous and wired pages. The sampling tools themselves run at different times; there is no evidence for a constant offset. No adjustment was made.

The same JSON sample gave occupied 22.931 GiB, non-file occupancy 16.662 GiB, and **15.694 GiB** when independently applying the published Stats 3.1.2 formula. This last value is a calculation, not a synchronized screenshot of Stats. The gap was 6.269 GiB external + 0.141 GiB purgeable + 0.826 GiB queue remainder, allowing for rounding. Here backing and queue totals agreed. The remainder is not assigned to a process or added to a budget. The original 23.76 vs 16.33 comparison is explained in [PRIOR_ART.md](PRIOR_ART.md); it cannot be reconstructed exactly. Independently checked the occupied identity, speculative overlap, capped reclaim policy and ordering of the three scenarios against raw JSON. This validates the arithmetic, not a promise of responsiveness.

## Measured costs

- `/usr/bin/time -l ./target/release/ras > /dev/null`: **1,261,952 bytes (1.20 MiB) peak physical footprint**, 1,933,312 bytes peak resident set. These are distinct measures.
- 25 warm starts, monotonic parent timing including spawn, summary formatting to `/dev/null` and exit: median **2.69 ms**, nearest-rank p95 **3.83 ms**, maximum 6.81 ms. Not a cold-start measurement.
- `cargo bench --bench sample`: **2.252 µs** mean wall time for 100 successive reads plus accounting/rates after warmup, no rendering. This burst can hit XNU's cache; it does not measure 100 independent kernel refreshes.

Read `proc_pid_rusage(RUSAGE_INFO_V6)` for the running main processes using the local SDK layout. Footprint and RSS are end readings. One-core CPU = change in user + system Mach ticks × 41.6667 ns/tick divided by monotonic wall time × 100. Energy = delta of `ri_energy_nj` over the window, not total system energy, wall power or the Activity Monitor Energy Impact score. Wakeups are deltas of `ri_interrupt_wkups`. RAS was measured after the first row with bounded `--watch` output to a pipe, excluding startup. No target processes were stopped or reconfigured.

| Main process | Interval | Window | Footprint MiB | RSS MiB | One-core CPU | Task energy mJ | Wakeups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAS memory | 5 s | 5.004 s | 1.16 | 1.83 | 0.0010% | 0.014 | 1 |
| Stats 3.1.2 | RAM 5 s | 5.004 s | 70.27 | 89.70 | 5.12% | 57.738 | 35 |
| RAS memory | 2 s | 4.006 s | 1.16 | 1.83 | 0.0040% | 0.019 | 2 |
| TG Pro 2.105 | 2 s | 4.006 s | 54.53 | 78.44 | 1.35% | 14.696 | 14 |

**Not equivalent workloads.** The configured intervals match within each pair, but Stats also had CPU, GPU and sensors enabled. TG Pro monitors hardware sensors, not a memory-only view. No companion processes or terminal rendering costs are included. These short, simultaneous observations cannot establish a speedup, battery-life improvement or sustained background CPU. A matched-module comparison requires the later collectors and comparable enabled views. TUI and menu-bar budgets are unmeasured. No hardware controls, privileged helpers, stress loads or model operations were used.
