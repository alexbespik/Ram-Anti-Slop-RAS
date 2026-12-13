# Phase 1 validation

## Environment and reproducibility

Apple M5, arm64, macOS 27.0.1 (26A434), Darwin 27.0.0, Swift 6.4, macOS 27 SDK. Neither `ras` nor `rasl` resolved on the original PATH. Chose `ras`. No global install or system changes.

- `swift build -c release` succeeded. `file .build/release/ras` reported a Mach-O 64-bit arm64 executable.
- Standalone Command Line Tools lack XCTest and the `xctest` runner. The first `swift test -c release` could not resolve XCTest. The default SwiftPM engine also missed the bundled TestingMacros plugin, and the deprecated native engine could not import Testing. With the plugin path in [SPEC.md](SPEC.md), **all 10 tests in 2 suites passed** using Swift Testing. The same cases are set up for XCTest under full Xcode; that runner was not available to verify here. The linker warned about two absent `CommandLineTools/Developer` search paths; both the executable and test products linked and ran.
- Synthetic checks covered 4 and 16 KiB pages, overlapping counters, credit caps, missing and measured-zero metrics, invalid inputs, arithmetic bounds, reserve saturation, JSON and human output.
- Ran the summary, `-h`, `--reserve 4`, `--explain`, `--help`, `--watch 1`, `--json` and `--watch 1 --json`. Two JSON samples arrived 1.005 seconds apart; SIGINT stopped the watcher. Independently recomputed occupancy, all budgets and their ordering from JSON at reserves of 0, 3, 4, 24 and 100 GiB. Negative and NaN reserves, a zero watch interval, incompatible modes and an unknown argument all returned status 1 with stderr and no stdout.

## Live cross-check

Compared the second JSON watch sample (Unix time 1797109941.495) with `vm_stat` immediately before and after it. Divided `ras` byte counts by the reported page size. The samples were sequential, not simultaneous.

| Pages | vm_stat before | ras | vm_stat after |
| --- | ---: | ---: | ---: |
| Free excluding speculative | 71,784 | 71,872 | 71,776 |
| Speculative | 2,386 | 2,386 | 2,386 |
| Active | 560,639 | 560,577 | 560,664 |
| Inactive | 557,864 | 557,848 | 557,846 |
| Wired | 173,008 | 172,998 | 173,009 |
| Purgeable | 11,163 | 11,152 | 11,152 |
| File-backed | 446,543 | 446,542 | 446,543 |
| Anonymous | 674,346 | 674,269 | 674,353 |
| Occupied by compressor | 153,022 | 153,022 | 153,022 |

- `sysctl hw.memsize` and `ras`: 25,769,803,776 bytes (24 GiB). `host_page_size` and `vm_stat`: 16,384 bytes. `sysctl vm.swapusage` matched `ras`: total, used and available were all zero. A nonzero swap reading was not observed.
- Mach free was 74,258 pages, not the number labeled free by `vm_stat`. Apple's [vm_stat source](https://github.com/apple-oss-distributions/system_cmds/blob/408bba7453608006b89772db185defbac8fe2fd0/vm_stat/vm_stat.c#L132-L147) subtracts 2,386 speculative pages in this example, giving 71,872. It also separates **stored** pages (289,011 logical pages in the later reading) from **occupied** pages (153,022 physical). Only the latter measures compressor RAM.
- The largest difference from the later reading was 96 pages (1.5 MiB) in strictly free. The two external readings also changed. Sampling at different instants, including the lifetime of the sampling processes, is consistent with these small differences; exact attribution is unknown. No matching offset was applied. A second internal check: active + inactive + speculative = anonymous + file-backed = 1,120,811 pages in this sample. This equality is not enforced across asynchronous counter reads.
- The running kernel identified itself as XNU 13432.1.9. The [public XNU revision used for formulas](SPEC.md#sources-and-overlap) is not assumed to match this build. This Mac returned the newer inactive external counter (4,625,137,664 bytes); `vm_stat` does not independently expose that intersection. The older-kernel proxy was exercised synthetically only.

## What the estimates establish

With a 3 GiB planning reserve, this sample yielded 0 GiB strict, 2.44 GiB conservative and 4.91 GiB optimistic. The device's 19,069,665,280-byte (17.76 GiB) Metal recommendation is separate from all three. The conservative scenario credits inactive file-backed pages, not all inactive pages; the optimistic scenario assumes even active files can be reclaimed. Neither measures how much is clean or how soon it will be needed again.

This validates counter interpretation and arithmetic, not responsiveness under allocation. No stress testing, model loading, telemetry, memory management or kernel changes were performed. Model sizing and automatic actions remain out of scope pending review.
