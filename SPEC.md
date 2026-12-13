# RAS: Apple Silicon system monitor

Build `cargo build --locked --release`; run `./target/release/ras`. Requires macOS and Apple Command Line Tools to build. No daemon, privileges, hardware control, process management or runtime network access.

| Command | Result |
| --- | --- |
| `ras` | Fast overview: current memory, CPU load averages, GPU, temperatures, power and battery |
| `ras mem` / `ras mem --explain` | Physical backing, overlapping queues, rates, reserve, formulas and sources |
| `ras cpu` / `ras gpu` | Core load, topology and device telemetry |
| `ras sensors` / `ras power` / `ras battery` | Read-only thermal, electrical, energy and charge measurements |
| `ras disk` / `ras net` | Capacity and activity, interface counters and rates |
| `ras proc` | Largest readable processes by physical footprint and GPU clients by reported queue time |
| `ras top` | Live terminal dashboard; c/m/r sort CPU/footprint/RSS, arrows scroll, space pauses, q quits |
| `ras menu` / `ras desktop` | Native menu bar with optional desktop panel. Click for detail, secondary click for settings and Quit. |
| `ras menu --indicators ram,cpu,gpu,temp,power,battery,net` | Select compact indicators at startup |
| `ras --json` | Full structured snapshot; prefix with a resource command for a focused snapshot |
| `ras mem --reserve 1.5 --watch 2 --count 3` | Policy margin in GiB (default 3); sample every two seconds, stop after three frames |
| `ras --help` | Usage without collection |

Use `--watch` for a selectable interval (0.1–86400 seconds). Streams start immediately with unavailable deltas. One-shot rate commands collect a short baseline; the default overview avoids this delay. Text and JSON streams are for scripts; `top` updates in place.

**Privacy:** `ras --json` includes process names, PIDs, GPU clients, interface names and device measurements. Prefer `ras mem --json` for memory reports. Inspect logs before sharing. See [AUDIT.md](AUDIT.md) for private API and distribution limits.

## How to read it

All capacities are integer bytes; the terminal uses GiB (2^30 bytes). Let P be `hw.memsize`. Convert VM counts with `hw.pagesize` at runtime. Use `host_statistics64(HOST_VM_INFO64)` through at least revision 1. A missing required reading fails the command with a diagnostic rather than displaying an empty machine. Optional missing values are explicitly unavailable.

- F = Mach free, S = speculative, E = external file-backed pages, A = internal anonymous pages. Strictly free U = F − S; occupied O = P − U. S belongs to both F and E. Physical occupancy includes cached data. Non-file occupancy O − E is not a minimum working set.
- Pageable = A + E. Do not add active/inactive queues or purgeable again. Wired W is XNU's reported wired bucket. C = physical compressor storage, not logical uncompressed bytes. Signed residual = O − (A + E + W + C). Positive means not classified here; negative indicates skew or overlap. Do not clamp, redistribute or treat this difference as free RAM.
- `vm.swapusage` reports current used/available/total disk swap. Pressure is optional private `kern.memorystatus_vm_pressure_level`: normal/warning/critical, never an input to capacity. No GPU pool is added to RAM. See [PRIOR_ART.md](PRIOR_ART.md) for the Stats comparison.
- Watch shows per-second deltas of cumulative VM pages compressed, decompressed, paged in/out and swapped in/out, using monotonic elapsed time. First sample, reset or zero duration: corresponding rate unavailable. These are pages/s, **not** physical disk throughput. Snapshots can be cached and aren't atomic across sources. Rates use one prior observation.

## Planning policy, not a prediction of success

For CPU-pageable requests, strict = max(0, U − reserve). The replay estimate = max(0, F + credit − reserve). F includes speculative pages once. No memory is actually reserved. Zero means no positive margin under these assumptions, not an allocation failure. Under elevated pressure or swap-out activity defer large requests. No conversion from pressure to GiB, no discount factor applied to all file cache, no credit for future compression or swap.

During monitoring, retain up to 60 prior endpoints in a continuous run of normal pressure with zero increments in compressions and swap-outs. Missing or reset counters break the run. For each prior endpoint compare today's non-file increase with the decrease in non-speculative files (E − S). Take the smaller positive change, or zero, then the maximum across endpoints. This is observed displacement, **not** proof of cause, clean pages or acceptable latency. Bound replay credit by that displacement, inactive file pages, inactive pages and E − S. With missing evidence or intersection, credit no extra files. Estimated reclaimable = S + credit. This scenario asks what would fit if the observed change repeated; workload shifts invalidate it. No history is persisted.

Metal's recommended working set is independent performance guidance for total device resources, not additional available space. Wired and GPU allocations have separate constraints; no safe incremental limit is inferred for either.

## Data contract

JSON `metrics` keys each carry `value`, `unit`, `scope`, `timestamp_ms` (Unix sampling time), `source`, `access` (public, private or local), `quality` (measured, derived, estimated or unavailable), `method` and `limitations`. A null value is unavailable, not zero. The reserve is a local policy input, not a kernel measurement. Use timestamps for correlation and monotonic intervals for rates. Measurements describe the host unless explicitly marked as policy. Source failures never turn into apparently healthy values.

`timestamp_ms` timestamps the start of collection; `interval_s` is the monotonic interval between frames. CPU, silicon, sensors, battery, disk, network and process groups have named fields with a `sources` guide per group, not a duplicated description per PID or channel. Absent group = not requested. A source's own interval or battery update time takes precedence. The sample time is not necessarily the firmware update time. Rate counters do not imply synchronized snapshots. `ras proc` CPU uses one core as 100%, unlike whole-host CPU. Network summary follows the busiest non-loopback up interface and can switch links. Temperature means describe firmware channel families, not individual cores. Power sources overlap; never sum them.

The menu defaults to RAM and CPU. RAM here is **non-file occupancy / physical capacity**, not pressure or the fraction that cannot be reclaimed. `top` graphs total occupancy including files. Changes from the secondary-click menu last for this run. `desktop` opens the same monitor with a movable panel; closing the panel leaves the status items active. Graphs show the last 60 readings (90 in `top`); missing readings leave gaps. Desktop buttons also open detail. Hidden groups aren't polled; opening a popover fills in missing groups, and process rates may need another tick. Select Quit RAS from the indicator menu to stop the monitor.

Run `./package.sh` for a locally ad-hoc signed `target/release/RAS.app` and `RAS.zip`, including license notices. The bundled executable defaults to the menu; the standalone `ras` defaults to the CLI. No installation, login item, Developer ID or notarization. Keep corresponding source with any distribution.
