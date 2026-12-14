# RAS: Apple Silicon system monitor

Build `cargo build --locked --release`; run `./target/release/ras`. Requires macOS and Apple Command Line Tools to build. No daemon, privileges, hardware control, process management or runtime network access.

| Command | Result |
| --- | --- |
| `ras` | Fast overview: current memory, CPU load averages, GPU, temperatures, power and battery |
| `ras mem` / `ras mem --explain` | Available memory (free + file cache + purgeable), headroom after the reserve, compression estimate, backing, queues, rates, formulas and sources |
| `ras cpu` / `ras gpu` | Core load, topology and device telemetry |
| `ras sensors` / `ras power` / `ras battery` | Read-only thermal, electrical, energy and charge measurements |
| `ras disk` / `ras net` | Capacity and activity, interface counters and rates |
| `ras proc` | Largest readable processes by physical footprint and GPU clients by reported queue time |
| `ras llm [PATH...]` | Local models (LM Studio, Ollama, Hugging Face cache, or the given GGUF files/model folders): weights, KV cache, need range, fit verdict and largest context that fits now / with apps closed. `--ctx 32768 --kv q8_0` change the scenario. Reads headers and configs only. |
| `ras top` | btop-style dashboard: CPU graph and per-core meters, memory availability, GPU, network/disk/power, local LLM fit and processes, in the terminal's own 16-colour palette; pressure shows green/yellow/red. c/m/r/g sort CPU/footprint/RSS/GPU, `/` filter, arrows/PgUp/PgDn scroll, `+`/`-` context, `k` KV type, `l` LLM panel, space pause, q quit. Needs 80×24. |
| `ras menu` / `ras desktop` | Native menu bar with optional desktop panel. Click for detail, secondary click for settings and Quit. |
| `ras menu --indicators ram,cpu,gpu,temp,power,battery,net` | Select compact indicators at startup |
| `ras --json` | Full structured snapshot; prefix with a resource command for a focused snapshot |
| `ras mem --reserve 1.5 --watch 2 --count 3` | Policy margin in GiB (default 3); sample every two seconds, stop after three frames |
| `ras --help` | Usage without collection |

Use `--watch` for a selectable interval (0.1–86400 seconds). Streams start immediately with unavailable deltas. One-shot rate commands collect a short baseline; the default overview avoids this delay. Text and JSON streams are for scripts; `top` updates in place.

**Privacy:** `ras --json` includes process names, PIDs, GPU clients, interface names and device measurements; `ras llm --json` adds local model paths (including your home directory) and inference process names. Prefer `ras mem --json` for memory reports. Inspect logs before sharing. See [AUDIT.md](AUDIT.md) for private API and distribution limits.

## How to read it

All capacities are integer bytes; the terminal uses GiB (2^30 bytes). Let P be `hw.memsize`. Convert VM counts with `hw.pagesize` at runtime. Use `host_statistics64(HOST_VM_INFO64)` through at least revision 1. A missing required reading fails the command with a diagnostic rather than displaying an empty machine. Optional missing values are explicitly unavailable.

- F = Mach free, S = speculative, E = external file-backed pages, A = internal anonymous pages. Strictly free U = F − S; occupied O = P − U. S belongs to both F and E. Physical occupancy includes cached data. Non-file occupancy O − E is not a minimum working set.
- Pageable = A + E. Do not add active/inactive queues or purgeable again. Wired W is XNU's reported wired bucket. C = physical compressor storage, not logical uncompressed bytes. Signed residual = O − (A + E + W + C). Positive means not classified here; negative indicates skew or overlap. Do not clamp, redistribute or treat this difference as free RAM.
- `vm.swapusage` reports current used/available/total disk swap. Pressure is optional private `kern.memorystatus_vm_pressure_level`: normal/warning/critical, never an input to capacity. No GPU pool is added to RAM. See [PRIOR_ART.md](PRIOR_ART.md) for the Stats comparison.
- Watch shows per-second deltas of cumulative VM pages compressed, decompressed, paged in/out and swapped in/out, using monotonic elapsed time. First sample, reset or zero duration: corresponding rate unavailable. These are pages/s, **not** physical disk throughput. Snapshots can be cached and aren't atomic across sources. Rates use one prior observation.

## Available memory: the macOS MemAvailable

Strictly free memory is not what a new app can get: the kernel hands out file cache and volatile purgeable pages before it compresses or swaps anything. RAS reports what is obtainable **without swap or compression**:

- **Available** = F + (E − S) + V, where V = purgeable (unwired pages of volatile purgeable objects, `vm_page_purgeable_count`; internal, so disjoint from F and E). This is XNU's own jetsam definition of available pages, free + pageable external (`VM_CHECK_MEMORYSTATUS`, [osfmk/vm/vm_page.h](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_page.h)), plus V, which the kernel purges instead of compressing. Activity Monitor's *Cached Files* is the same idea. Clean file pages are dropped; dirty ones are written back to their own files, never to swap. Re-reading an evicted file costs I/O. No percentage discount is applied.
- **Cold** = F + min(inactive external, E − S) + V: the part the pageout daemon takes first. Needs the newer VM reply; otherwise unavailable.
- **In use** = P − Available = anonymous − V + wired + compressor + signed residual.
- **Compressible** (estimate) = (inactive − inactive external − V) × (1 − 1/r), r = logical / physical compressor bytes. Idle app memory could be squeezed this much if it compresses like today's contents. Costs CPU and latency on access; never counted as available. Unavailable while the compressor is empty.
- **Headroom** = max(0, Available − reserve); **stretch** = max(0, Available + Compressible − reserve). No memory is reserved; the reserve keeps cache and responsiveness for the desktop.
- **Kernel pressure input** = active + inactive + F, macOS XNU's `AVAILABLE_NON_COMPRESSED_MEMORY`, which drives pressure levels (`memory_pressure`'s "free percentage"). It counts compressible anonymous pages, so it is shown for context, not used as capacity.

Under warning/critical pressure or swap-outs, defer large allocations regardless of headroom. Metal's recommended working set is performance guidance for one device's resources, not free memory.

## Local LLM fit

`ras llm` and the `top` LLM panel estimate each model's memory at a chosen context and compare it with live capacity. Need = weights + KV + overhead (low–high) right after the context is filled; **+grow** is memory the runtime can add later; **sustained** = high + grow. Calibrated against real filled-context loads ([VALIDATION.md](VALIDATION.md)):

- **Weights**: file bytes (all GGUF split parts; MLX/safetensors shards; a vision projector beside the GGUF or in the Ollama manifest). On the validation Mac, llama.cpp's logged model buffers matched the GGUF file within 0.2% for three of four models; Gemma 4's CPU + Metal mapped buffers sum to 11% more than its file, unresolved (see [VALIDATION.md](VALIDATION.md)).
- **KV cache**: Σ over attention layers of kv_heads × (key_len + value_len) × cells × element bytes, from GGUF metadata (per-layer head counts, `sliding_window` + pattern, `*_swa` lengths, shared KV layers) or `config.json` (`layer_types`, `sliding_window_pattern`, global head counts/dims, `text_config`). Cells = context padded to 256; sliding layers keep min(context, window), plus a 1024-token micro-batch for GGUF (Ollama runs llama-server with `-ub 1024`). Convolution/recurrent layers keep no KV (state not counted, flagged). Latent attention (MLA) is unavailable, never zero. Sliding windows without a layout are counted as full layers and flagged as an upper bound. Element bytes: f16 2, q8_0 34/32, q4_0 18/32.
- **Overhead**: low 0.10 GiB. High for GGUF: 0.35 GiB + vocabulary × 2 KiB + 8 KiB per context token (llama.cpp compute grew 4–9 KiB/token). High for MLX: 0.7 GiB + vocabulary × 8 KiB (f32 logits of a 2048-token prefill chunk) + the KV size again (LM Studio's MLX engine held ~2× KV once filled; cause unproven). A GGUF vision projector adds 360 MiB. Fitted to measurements, not derived.
- **Extra Ollama models**: a manifest's draft (speculative) layer adds its weights, KV (every layer) and compute (vocabulary × 1 KiB + 4 KiB per token).
- **+grow**: Ollama's llama-server saves the previous conversation's state to a RAM prompt cache whenever a new one starts, up to its default `--cache-ram` 8 GiB (measured +0.8 GiB per new 15k-token conversation). Other runtimes: none known; not yet measured for LM Studio.

Verdicts use *sustained* (low end + grow for the last two), capped by Metal's recommended working set (full GPU offload): **fits now** ≤ headroom; **tight** ≤ Available + Compressible ignoring the reserve (expect pressure); **close apps** ≤ P − wired − reserve; **over GPU** fits RAM but not the Metal working set (partial offload only); **too big** otherwise. Max context = largest multiple of 256 up to the trained length whose sustained estimate fits now / with apps closed. A model that is already loaded is already in use, so its own row understates what remains. Running runtimes (Ollama, llama.cpp servers, LM Studio, llmster, koboldcpp, …) are matched by process name only: Python-hosted MLX servers are not recognised.

## Data contract

JSON `metrics` keys each carry `value`, `unit`, `scope`, `timestamp_ms` (Unix sampling time), `source`, `access` (public, private or local), `quality` (measured, derived, estimated or unavailable), `method` and `limitations`. A null value is unavailable, not zero. The reserve is a local policy input, not a kernel measurement. Use timestamps for correlation and monotonic intervals for rates. Measurements describe the host unless explicitly marked as policy. Source failures never turn into apparently healthy values.

`timestamp_ms` timestamps the start of collection; `interval_s` is the monotonic interval between frames. CPU, silicon, sensors, battery, disk, network and process groups have named fields with a `sources` guide per group, not a duplicated description per PID or channel. Absent group = not requested. A source's own interval or battery update time takes precedence. The sample time is not necessarily the firmware update time. Rate counters do not imply synchronized snapshots. `ras proc` CPU uses one core as 100%, unlike whole-host CPU. Network summary follows the busiest non-loopback up interface and can switch links. Temperature means describe firmware channel families, not individual cores. Power sources overlap; never sum them.

The menu defaults to RAM and CPU. RAM here is **in use / physical capacity** (P − Available), not pressure. `top` graphs the same in-use share. Changes from the secondary-click menu last for this run. `desktop` opens the same monitor with a movable panel; closing the panel leaves the status items active. Graphs show the last 60 readings (`top`: as many as fit, two per braille cell); missing readings leave gaps. Desktop buttons also open detail. Hidden groups aren't polled; opening a popover fills in missing groups, and process rates may need another tick. Select Quit RAS from the indicator menu to stop the monitor.

Run `./package.sh` for a locally ad-hoc signed `target/release/RAS.app` and `RAS.zip`, including license notices. The bundled executable defaults to the menu; the standalone `ras` defaults to the CLI. No installation, login item, Developer ID or notarization. Keep corresponding source with any distribution.
