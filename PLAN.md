# RAM Anti-Slop

Read-only, local resource monitoring for Apple Silicon. One collection pipeline, multiple presentations. No fan control, hardware writes, process termination, cache purging, OS tuning, service changes, elevated helpers, security bypasses, telemetry or runtime network requests. Budgets advise; they do not enforce limits.

## Design and scope

The primary job is system monitoring, not model sizing. [SPEC.md](SPEC.md) is the interface and accounting reference. The starting tree had an unborn branch, a license-only fetched initial commit, uncommitted Rust sources and an archived Swift implementation. Preserve the archive. Keep Mach reply-size checks, signed residuals, reset-aware rates and measured/unavailable distinctions. Retire fixed cache percentages and the scrolling log as an interactive interface. Since 2026-12-14 the headline is Available = free + file cache + volatile purgeable, the set XNU's own jetsam treats as available, shown beside its cold subset and a reserve. It replaced a displacement-replay budget that reported zero on a Mac with gigabytes of reclaimable cache.

- One Rust sampler per running monitor. Collect native measurements once per tick, derive rates against monotonic baselines, render the same snapshot in every active view. Opening the desktop panel from the menu shares the sampler. Independent invocations are independent clients: sharing across processes would require access control for process data and lifecycle/version negotiation. No daemon or socket by default.
- Use an in-place terminal dashboard and AppKit status items, popovers and a modeless panel. Bounded in-memory history only. No WebView, server, WidgetKit refresh assumptions or embedded browser.
- Treat private telemetry as optional, never as permission to change settings. Preserve hardware-specific names and capability gaps. Revalidate on each SoC and OS revision. Process RSS isn't physical attribution; device working set isn't free VRAM.
- Budget only from explicitly stated scenarios. The monitor observes ordinary activity: it never loads models, creates pressure, tunes memory or runs profiling workloads. Load tests that fill real contexts live in `validation/` and run only when explicitly requested. Optional LLM-specific sizing belongs above the general monitor, not in the collectors.

## Status and next steps (2026-12-14)

Done on branch `btop-llm`: Available memory (free + file cache + purgeable), `ras llm` fit estimates, btop-style `ras top` in the terminal's palette with colour-coded pressure, and the first filled-context load tests ([VALIDATION.md](VALIDATION.md)). Those tests found and fixed Ollama's prompt-cache growth, draft models, the micro-batch size and MLX's ~2× KV footprint.

Next, in order:

1. **Out-of-sample MLX checks.** gpt-oss-20b, gemma-4-26B and Qwen3 at 32k+, plus several conversations in a row. The MLX formula is fitted to the runs it was checked on.
2. **LM Studio's GGUF engine.** Run the same tests, and check whether it keeps a prompt cache like llama-server.
3. **KV quantization and settings.** q8_0/q4_0 KV, flash attention off, multiple parallel slots and contexts above 32k. Detect each runtime's actual settings (Ollama `num_ctx`/`OLLAMA_CONTEXT_LENGTH`, LM Studio per-model config) instead of assuming the defaults.
4. **Running-model awareness.** Show the loaded model's measured footprint next to its estimate. Only list inference processes that hold real memory (idle LM Studio helpers show today). Recognise Python-hosted MLX servers without reading arguments.
5. **Edge cases under pressure.** Load beyond headroom with the watchdog armed, swap onset, and recovery after unload.
6. **Other Macs.** 8/16/36+ GiB machines, other M-series chips and older macOS versions, for both availability and fit.
7. **Integration.** Merge `btop-llm` into `main` (blocked in the shared checkout; fast-forward by hand) and re-check the menu-bar and desktop panels visually.

## Measurement gates

For each phase test synthetic inputs, compare nearby live samples, and record methodology and gaps. Targets, not promises: under 10 MiB CLI, 20 MiB TUI, 30 MiB menu-bar physical footprint; background CPU under 0.5% of one core; startup under 30 ms. Measure CPU, wakeups, energy and per-sample overhead, and compare only matched module sets and intervals. Never change another application's settings to manufacture equivalence. No recurring subprocesses in the sampling loop.
