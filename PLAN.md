# RAM Anti-Slop

Read-only, local resource monitoring for Apple Silicon. One collection pipeline, multiple presentations. No fan control, hardware writes, process termination, cache purging, OS tuning, service changes, elevated helpers, security bypasses, telemetry or runtime network requests. Budgets advise; they do not enforce limits.

## Design and scope

The primary job is system monitoring, not model sizing. [SPEC.md](SPEC.md) is the interface and accounting reference. The starting tree had an unborn branch, a license-only fetched initial commit, uncommitted Rust sources and an archived Swift implementation. Preserve the archive. Keep Mach reply-size checks, signed residuals, reset-aware rates and measured/unavailable distinctions. Retire fixed cache percentages and the scrolling log as an interactive interface. Since 2026-12-14 the headline is Available = free + file cache + volatile purgeable, the set XNU's own jetsam treats as available, shown beside its cold subset and a reserve. It replaced a displacement-replay budget that reported zero on a Mac with gigabytes of reclaimable cache.

- One Rust sampler per running monitor. Collect native measurements once per tick, derive rates against monotonic baselines, render the same snapshot in every active view. Opening the desktop panel from the menu shares the sampler. Independent invocations are independent clients: sharing across processes would require access control for process data and lifecycle/version negotiation. No daemon or socket by default.
- Use an in-place terminal dashboard and AppKit status items, popovers and a modeless panel. Bounded in-memory history only. No WebView, server, WidgetKit refresh assumptions or embedded browser.
- Treat private telemetry as optional, never as permission to change settings. Preserve hardware-specific names and capability gaps. Revalidate on each SoC and OS revision. Process RSS isn't physical attribution; device working set isn't free VRAM.
- Budget only from explicitly stated scenarios. Observe ordinary activity; no model loads, artificial pressure, memory tuning or profiling workloads. Optional LLM-specific sizing belongs above the general monitor, not in the collectors.

## Measurement gates

For each phase test synthetic inputs, compare nearby live samples, and record methodology and gaps. Targets, not promises: under 10 MiB CLI, 20 MiB TUI, 30 MiB menu-bar physical footprint; background CPU under 0.5% of one core; startup under 30 ms. Measure CPU, wakeups, energy and per-sample overhead, and compare only matched module sets and intervals. Never change another application's settings to manufacture equivalence. No recurring subprocesses in the sampling loop.
