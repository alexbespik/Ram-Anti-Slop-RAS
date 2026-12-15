# RAS: Apple Silicon system monitor

Build `cargo build --locked --release`; run `./target/release/ras`. Requires macOS and Apple Command Line Tools to build. No daemon, privileges, hardware control, process management or runtime network access.

| Command | Result |
| --- | --- |
| `ras` | Fast overview: current memory, CPU load averages, GPU, temperatures, power and battery |
| `ras mem` / `ras mem --explain` | Used and Available as Linux defines them (used = total − available), headroom after the reserve, compression estimate, how much more can be loaded before macOS compresses, raises pressure or swaps, backing, queues, rates, formulas and sources |
| `ras cpu` / `ras gpu` | Core load, topology and device telemetry |
| `ras sensors` / `ras power` / `ras battery` | Read-only thermal, electrical, energy and charge measurements |
| `ras disk` / `ras net` | Capacity and activity, interface counters and rates |
| `ras proc` | Largest readable processes by physical footprint and GPU clients by reported queue time |
| `ras llm [PATH...]` | Local models (LM Studio, Ollama, Hugging Face cache, or the given GGUF files/model folders): weights, KV cache, need range, growth, what macOS would do if the model were loaded now, and largest context that keeps pressure normal / fits with apps closed. Each model is assessed at the context its runtime loads it with by default; `--ctx 32768` sets one context for all, `--kv q8_0` the cache type (`top`: `+`/`-` context, `0` back to defaults, `k` KV). Reads headers and configs only. |
| `ras top` | btop-style dashboard: CPU graph and per-core meters, memory availability, GPU, network/disk/power, local LLM fit and processes, in the terminal's own 16-colour palette; pressure shows green/yellow/red. c/m/r/g sort CPU/footprint/RSS/GPU, `/` filter, arrows/PgUp/PgDn scroll, `+`/`-` context, `0` runtime default contexts, `k` KV type, `l` LLM panel, space pause, q quit. Needs 80×24. |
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
- **Used** = P − Available = anonymous − V + wired + compressor + signed residual: Linux's `MemTotal − MemAvailable`, the figure `top`, the menu and the CLI show as used.
- **Compressible** (estimate) = (inactive − inactive external − V) × (1 − 1/r), r = logical / physical compressor bytes. Idle app memory could be squeezed this much if it compresses like today's contents. Costs CPU and latency on access; never counted as available. Unavailable while the compressor is empty.
- **Headroom** = max(0, Available − reserve); **stretch** = max(0, Available + Compressible − reserve). No memory is reserved; the reserve keeps cache and responsiveness for the desktop.
- **Kernel pressure input** = active + inactive + F, macOS XNU's `AVAILABLE_NON_COMPRESSED_MEMORY`, which drives pressure levels (`memory_pressure`'s "free percentage"). It counts compressible anonymous pages, so it is shown for context, not used as capacity.

Under warning/critical pressure or swap-outs, defer large allocations regardless of headroom. Metal's recommended working set is performance guidance for one device's resources, not free memory.

## What loading more memory does: compression, pressure and swap

macOS decides with fixed thresholds on two counters RAS already reads: ANC = active + inactive + F (`AVAILABLE_NON_COMPRESSED_MEMORY`) and C = compressor pages. For Macs with more than 3 GiB ([vm_compressor.c](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_compressor.c), [vm_compressor_xnu.h](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_compressor_xnu.h), [vm_pageout.c](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_pageout.c)):

- **pressure warning** when ANC < C (minor-compaction divisor 20: ANC < (ANC + C) / 2);
- **swap** when ANC < 0.4 × (ANC + C) (major-compaction divisor 25);
- the pageout daemon may compress anonymous memory once the file cache falls below `vm_page_filecache_min` = ANC × 10/27.

In the edge tests both thresholds held to the sample, and the order of reclaim was: free and purgeable pages, file cache down to about 2 GiB (in-use executables and the shared cache), then idle app memory compressed at the current ratio. Model memory written moments earlier (KV caches, saved prompt states) compressed about 1.1 : 1, so once idle memory runs out the kernel goes straight to warning and swap.

The **forecast** walks a demand through that order. Wired demand (Metal buffers, locked weights) leaves ANC one for one; anonymous host demand (llama-server's prompt cache and checkpoints) stays in ANC until compressed. Compressing x idle bytes adds x/r to C. It returns the level reached (fits in cache, compresses, pressure, swaps), the demand at which each starts and the forecast swap. `ras mem` shows **Load before** compression / pressure / swap for wired demand; the compression figure is an early bound (the kernel kept evicting cache past `vm_page_filecache_min` in every test). Limits: one Mac and OS build; idle memory is assumed to compress like today's contents; other apps' allocations during the load are not foreseen.

## Local LLM fit

`ras llm` and the `top` LLM panel estimate each model's memory at a chosen context and forecast what loading it now would do. Need = weights + KV + overhead (low–high) right after the context is filled; **+grow** is memory the runtime adds over later turns and conversations; **sustained** = high + grow. Calibrated against real filled-context loads and runtime logs ([VALIDATION.md](VALIDATION.md)). Runtime defaults assumed: GGUF runs in llama-server (LM Studio's engine and plain llama-server: 4 slots sharing one KV cache, `-ub 512`, 32 context checkpoints, `--cache-ram` 8 GiB; Ollama: 1 slot, `-ub 1024`). MLX runs in LM Studio's engine at its default 4 concurrent predictions.

- **Context**: what the runtime uses unless told otherwise. LM Studio: its *Default context length* setting (`defaultContextLength` in `~/.lmstudio/settings.json`; only that key and `downloadsFolder` are read, since the file also holds account tokens). Ollama: a Modelfile `num_ctx`, else its default by GPU memory, 4k below 24 GiB of Metal working set, 32k below 48 GiB, 256k above ([docs](https://docs.ollama.com/context-length); its log shows `vram-based default context`). `OLLAMA_CONTEXT_LENGTH` and the Ollama app's context slider override it but live in the server's environment and the app's database, which RAS does not read. Unknown: 8k. Always capped at the trained length.
- **Weights**: file bytes (all GGUF split parts; MLX/safetensors shards; a vision projector beside the GGUF or in the Ollama manifest). On the validation Mac, llama.cpp's logged model buffers matched the GGUF file within 0.2% for three of four models. Gemma 4's CPU + Metal mapped buffers sum to 11% more than its file because its tied token embedding (787.5 MiB) is mapped twice, for CPU row lookups and for the Metal output layer: two mappings of the same file pages, counted once.
- **KV cache**: Σ over attention layers of kv_heads × (key_len + value_len) × cells × element bytes, from GGUF metadata (per-layer head counts, `sliding_window` + pattern, `*_swa` lengths, shared KV layers) or `config.json` (`layer_types`, `sliding_window_pattern`, global head counts/dims, `text_config`). Cells = context padded to 256 (one unified cache for all slots); llama-server's sliding layers keep min(context, window × slots + micro-batch) cells (logged: 1536 at 1 slot/`-ub 512`, 2048 at Ollama's 1 slot/`-ub 1024`, 4608 at LM Studio's 4 slots), MLX's min(context, window). Convolution/recurrent layers keep no KV (state not counted, flagged). Latent attention (MLA) is unavailable, never zero. Sliding windows without a layout are counted as full layers and flagged as an upper bound. Element bytes: f16 2, q8_0 34/32, q4_0 18/32.
- **Overhead**, low 0.10 GiB. High:
  - *GGUF (llama-server)*: 0.35 GiB + vocabulary × 2 KiB + 8 KiB per context token (compute grew 4–9 KiB/token in llama.cpp's logs), 360 MiB for a vision projector, and two **context checkpoints**: for models with sliding-window layers llama-server copies one slot's window cache (window cells per sliding layer; Gemma 4 12B 320 MiB, matching its log) 4 + ubatch and 4 tokens before the end of every prompt.
  - *MLX, batched* (LM Studio's default for vision models and pure-attention models): 2.41 GiB (the largest unexplained residual LM Studio's own context fit reserves for; measured 2.4 GiB) plus the prefill attention scores, query heads × 8 B × 2048-token chunk × context (8k and 16k prefills showed +3.4 and +6.0 GiB transients; LM Studio's estimate uses 2 B). LM Studio shrinks its chunks once its own memory would pass Metal's working set − 3 GiB, so the high end is capped at working set − 3 GiB + 2.41 GiB (a 32k DeepSeek prefill peaked at 17.0 GiB wired against a 17.2 GiB cap). gpt-oss with 64-wide heads runs fused attention; a smaller transient remains, fitted as 1/4 B per head × chunk × context (gpt-oss-20b: +1.0 GiB from 8k to 32k).
  - *MLX, sequential* (hybrid recurrent/convolution models; other MLX servers): the KV again (mlx-engine deep-copies the cache as a prompt snapshot), 1.1 GiB, vocabulary × 8 KiB (fitted to LFM2.5 1.2B at 16k and 32k).
- **Extra Ollama models**: a manifest's draft (speculative) layer adds its weights, KV (every layer) and compute (vocabulary × 1 KiB + 4 KiB per token).
- **+grow**:
  - llama-server (Ollama, LM Studio GGUF): the RAM prompt cache, which saves the previous conversation's state whenever a new one starts, up to `--cache-ram` 8 GiB (measured +0.8 GiB per 15k-token conversation for Qwen 7B, +2.1 and +1.4 GiB for Llama 8B in LM Studio), plus 30 more checkpoints: two per turn stay with the conversation's slot up to 32 (logged 6 after three requests). Host (anonymous) memory.
  - Batched MLX: 2 × KV (steady memory rose 1.7 × KV over four 8k conversations; prompt caches go to disk).
  - Sequential MLX: up to 8 more KV snapshots (mlx-engine keeps 10 deep copies, no byte limit; measured +1.3 GiB per 8k conversation).

**If loaded** is the forecast for sustained: **fits now** (free memory and file cache), **compresses** (idle apps, normal pressure), **pressure** (warning, no swap), **swaps N GiB** (verdict *close apps*: low + grow fits P − wired − reserve), **outgrows** (loads with apps closed, but growth would not fit), **over GPU** (beyond Metal's recommended working set: partial offload only), **too big**. **ctx now** = largest multiple of 256 up to the trained length that keeps pressure normal without swap; **best** = largest that fits with apps closed. A model that is already loaded is already in use, so its own row understates what remains. Running runtimes (Ollama, llama.cpp servers, LM Studio, llmster, koboldcpp, …) are matched by process name; LM Studio's MLX engine, a bundled `node`, by its executable path (never arguments). Only processes holding at least 512 MiB or using the GPU are listed, so idle launchers and helpers drop out. A llama-server's footprint leaves out its locked, file-mapped weights. Python-hosted MLX servers are not recognised.

## Data contract

JSON `metrics` keys each carry `value`, `unit`, `scope`, `timestamp_ms` (Unix sampling time), `source`, `access` (public, private or local), `quality` (measured, derived, estimated or unavailable), `method` and `limitations`. A null value is unavailable, not zero. The reserve is a local policy input, not a kernel measurement. Use timestamps for correlation and monotonic intervals for rates. Measurements describe the host unless explicitly marked as policy. Source failures never turn into apparently healthy values.

`timestamp_ms` timestamps the start of collection; `interval_s` is the monotonic interval between frames. CPU, silicon, sensors, battery, disk, network and process groups have named fields with a `sources` guide per group, not a duplicated description per PID or channel. Absent group = not requested. A source's own interval or battery update time takes precedence. The sample time is not necessarily the firmware update time. Rate counters do not imply synchronized snapshots. `ras proc` CPU uses one core as 100%, unlike whole-host CPU. Network summary follows the busiest non-loopback up interface and can switch links. Temperature means describe firmware channel families, not individual cores. Power sources overlap; never sum them.

The menu defaults to RAM and CPU. RAM here is **used / physical capacity** (P − Available, as on Linux), not pressure. `top` graphs the same in-use share. Changes from the secondary-click menu last for this run. `desktop` opens the same monitor with a movable panel; closing the panel leaves the status items active. Graphs show the last 60 readings (`top`: as many as fit, two per braille cell); missing readings leave gaps. Desktop buttons also open detail. Hidden groups aren't polled; opening a popover fills in missing groups, and process rates may need another tick. Select Quit RAS from the indicator menu to stop the monitor.

Run `./package.sh` for a locally ad-hoc signed `target/release/RAS.app` and `RAS.zip`, including license notices. The bundled executable defaults to the menu; the standalone `ras` defaults to the CLI. No installation, login item, Developer ID or notarization. Keep corresponding source with any distribution.
