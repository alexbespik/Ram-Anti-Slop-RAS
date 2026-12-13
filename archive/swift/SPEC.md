# RAM Anti-Slop — Phase 1 contract

Build with `swift build -c release` (Swift 6, macOS 27 SDK for the newest VM fields, macOS 14 deployment target). Run `.build/release/ras`. No installation or elevated privileges required.

| Invocation | Output |
| --- | --- |
| `ras` | Physical occupancy, strictly free RAM, swap, allocation estimates and Metal guidance |
| `ras -h` | Detailed human accounting, including overlapping views |
| `ras --reserve 4` | Leave 4 GiB of additional headroom; default 3 GiB, zero allowed |
| `ras --watch 1` | Sample immediately, then repeat at the given interval in seconds until interrupted |
| `ras --json` | One JSON object per sample, including in watch mode |
| `ras --explain` | Detailed accounting with formulas and limitations |
| `ras --help` | Usage without sampling |

Numbers are finite decimals. Reserve is converted to whole bytes, rounding up. Intervals range from 0.1 to 4,294,967,295 seconds. JSON is always detailed; human-only flags cannot be mixed with JSON. A missing required reading or invalid snapshot fails with a diagnostic and nonzero status. Optional metrics use `unavailable` or JSON `null`, distinct from a measured zero. Human GiB values are rounded; 1 GiB = 1,073,741,824 bytes. JSON memory values are integer bytes. `timestamp` is the Unix time of the sample in seconds.

Run `swift test -c release` with Xcode. The standalone Swift 6.4 Command Line Tools lack XCTest, and SwiftPM does not discover their bundled Swift Testing macros automatically. Run the same cases there with:

```sh
swift test -c release --disable-xctest \
  -Xswiftc -plugin-path -Xswiftc "$(xcode-select -p)/usr/lib/swift/host/plugins/testing"
```

## Sources and overlap

`sysctlbyname("hw.memsize")` supplies installed physical bytes P. `host_page_size` supplies bytes per page. Multiply each page count below from `host_statistics64(HOST_VM_INFO64)` by that size. Require a response through VM revision 1; never interpret a short reply's unfilled fields as zero.

| Metric | Field or formula | Interpretation |
| --- | --- | --- |
| Mach free F | `free_count` | Includes speculative pages S |
| Speculative S | `speculative_count` | Prefetched file data, also included in file-backed E |
| Strictly free U | F − S | No speculative contents |
| Occupied | P − U | Everything not strictly free, including cache and reserved memory; not Activity Monitor's Memory Used |
| Wired | `wire_count` | Kernel-reported wired bucket, including XNU adjustments; not a per-process total |
| Compressor | `compressor_page_count` | RAM occupied by compressed storage, not the logical size before compression |
| Anonymous A | `internal_page_count` | Internal pageable memory |
| File-backed E | `external_page_count` | External pageable memory, not necessarily clean or disposable |
| Active / inactive I | `active_count` / `inactive_count` | Queue state, not extra memory on top of A and E |
| Inactive file-backed D | `inactive_external_count` when returned | Inactive external queue, separate from speculative. Not all inactive pages are file-backed. |
| Purgeable | `purgeable_count` | Overlaps other categories; never an independent credit |
| Swap | `sysctlbyname("vm.swapusage")`, `xsu_used`, `xsu_total`, `xsu_avail` | Disk-backed capacity at sample time; can grow. Never add to RAM. |
| Metal recommendation | Default `MTLDevice.recommendedMaxWorkingSetSize` | Approximate performance guidance for GPU resources and heaps. Not free RAM, a hard limit, or global usage. No process-local allocation counter. |

Counters are not an exhaustive partition or an atomic system snapshot. XNU may cache reads. Do not sum the displayed rows. No pressure score is used to infer capacity.

Evidence: XNU [VM field definitions](https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/mach/vm_statistics.h#L155-L176), [vm_stats](https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/kern/host.c#L801-L882) and [vm_page_speculate](https://github.com/apple-oss-distributions/xnu/blob/f6217f891ac0bb64f3d375211650a4c1ff8ca1ea/osfmk/vm/vm_resident.c#L5853-L5940). The public revision predates the local SDK's inactive external field; its definition and revision boundary come from `mach/vm_statistics.h` and `mach/host_info.h`. See also [Metal](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) and [Activity Monitor](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

## Allocation estimates, not promises

Let R be additional headroom and `net(x) = max(0, x − R)`. R is a policy, not memory actually reserved. No budget predicts future demand, latency or a successful allocation.

- **Strict** = `net(U)`: no reclamation.
- **Conservative** = `net(F + credit)`: count speculative once and credit only inactive file-backed candidates. Use `credit = min(D, E − S, I)`. If D is unavailable, label the proxy `min(max(0, I − A), E − S)`: even if every anonymous page were inactive, the remaining inactive pages are likely file-backed. This deliberately misses some cache. Neither method knows dirty or hot pages.
- **Optimistic** = `net(U + E)`: assume even active file-backed data can be reclaimed. This can disrupt applications and cause writeback and refaults. Never use `F + E`.

Reject underflowing overlaps or file-backed plus strictly free exceeding P, rather than inventing capacity. No credit for possible future compression, anonymous eviction, purgeable pages as a separate pool, swap or Metal. A zero budget means this policy leaves no room, not that macOS cannot allocate.
