# RAM Anti-Slop

Read-only, local resource monitoring for Apple Silicon. One collection pipeline, multiple presentations. No fan control, hardware writes, process termination, cache purging, OS tuning, service changes, elevated helpers, security bypasses, telemetry or runtime network requests. Budgets advise; they do not enforce limits.

## Design and scope

The primary job is system monitoring, not model sizing. [SPEC.md](SPEC.md) is the interface and accounting reference. The starting tree had an unborn branch, a license-only fetched initial commit, uncommitted Rust sources and an archived Swift implementation. Preserve the archive. Keep Mach reply-size checks, signed residuals, reset-aware rates and measured/unavailable distinctions. Retire fixed cache percentages and the scrolling log as an interactive interface. Since 2026-12-14 the headline is Available = free + file cache + volatile purgeable, the set XNU's own jetsam treats as available, shown beside its cold subset and a reserve. It replaced a displacement-replay budget that reported zero on a Mac with gigabytes of reclaimable cache.

- One Rust sampler per running monitor. Collect native measurements once per tick, derive rates against monotonic baselines, render the same snapshot in every active view. Opening the desktop panel from the menu shares the sampler. Independent invocations are independent clients: sharing across processes would require access control for process data and lifecycle/version negotiation. No daemon or socket by default.
- Use an in-place terminal dashboard and AppKit status items, popovers and a modeless panel. Bounded in-memory history only. No WebView, server, WidgetKit refresh assumptions or embedded browser.
- Treat private telemetry as optional, never as permission to change settings. Preserve hardware-specific names and capability gaps. Revalidate on each SoC and OS revision. Process RSS isn't physical attribution; device working set isn't free VRAM.
- Budget only from explicitly stated scenarios. The monitor observes ordinary activity: it never loads models, creates pressure, tunes memory or runs profiling workloads. Load tests that fill real contexts live in `validation/` and run only when explicitly requested. Optional LLM-specific sizing belongs above the general monitor, not in the collectors.

## Status and next steps (2026-12-14)

Done on branch `btop-llm`: Available memory (free + file cache + purgeable) and Linux-style Used (total − Available), `ras llm` fit estimates, btop-style `ras top`, filled-context load tests, and edge tests that drove the Mac into compression, warning pressure and swap ([VALIDATION.md](VALIDATION.md)). RAS now forecasts what a load does from XNU's own thresholds (cache only, compresses, pressure, swaps) and models LM Studio's engines: llama-server slots, checkpoints and prompt cache; MLX's batched and sequential paths.

Since then: q8_0 KV matched llama.cpp to the MiB; models are assessed at their runtime's default context (LM Studio's setting, Ollama's GPU-memory default or a Modelfile `num_ctx`); `ras llm` lists only inference processes holding memory and recognises LM Studio's MLX engine. `btop-llm` is pushed and `origin/main` fast-forwarded to it.

Next, in order:

1. **Remaining settings.** LM Studio per-model load settings (context, KV quantization, parallel slots) once a saved example exists; q4_0 KV, flash attention off, GGUF contexts above 32k.
2. **Clean-baseline edge runs.** Repeat the threshold runs after a reboot or once swap is empty, and a wired ramp with idle apps to compress (the compression-at-2:1 stage is modelled but not yet observed in isolation).
3. **Running-model match.** Pair a running engine with the model it serves (without reading arguments) to show measured memory next to the estimate; recognise Python-hosted MLX servers.
4. **Other Macs.** 8/16/36+ GiB machines, other M-series chips and older macOS versions, for availability, the 2 GiB cache floor and fit.
5. **Local checkout.** `~/Ram-Anti-Slop` still has `main` at 860e1ec (merges are blocked in the shared checkout): `git pull --ff-only` there. Re-check the menu-bar and desktop panels visually.

## Measurement gates

For each phase test synthetic inputs, compare nearby live samples, and record methodology and gaps. Targets, not promises: under 10 MiB CLI, 20 MiB TUI, 30 MiB menu-bar physical footprint; background CPU under 0.5% of one core; startup under 30 ms. Measure CPU, wakeups, energy and per-sample overhead, and compare only matched module sets and intervals. Never change another application's settings to manufacture equivalence. No recurring subprocesses in the sampling loop.
