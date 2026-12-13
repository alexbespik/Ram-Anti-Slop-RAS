# RAM Anti-Slop (`ras`)

Know your memory. Don't guess.

## Phase 1 — accounting and budgeting

1. Check the local command name, architecture, Swift toolchain and SDK. Trace the overlap between Mach free, speculative and file-backed pages in XNU before choosing formulas.
2. Build one SwiftPM executable with no third-party dependencies. Separate read-only native sampling, pure accounting, and CLI formatting. Keep the byte counts in JSON independently auditable.
3. Add a short summary, detailed snapshot, calculations, configurable headroom, and repeated snapshots. Test synthetic inputs rather than creating memory pressure.
4. Build a release binary, run XCTest, exercise every command and compare nearby live samples to `vm_stat`, `sysctl hw.memsize` and `sysctl vm.swapusage`. Record limitations and any differences in VALIDATION.md.

No privileged access, system changes, telemetry, memory probes, downloads or model loading. Review SPEC.md and the validation evidence before extending the tool.

## Deferred until review

- Phase 2: time-series deltas, swap rates, peaks, and comparisons with Activity Monitor. Phase 1 `--watch` just repeats a snapshot.
- Phase 3: local model inventory and fit estimates. Prefer LM Studio's official `--estimate-only`; investigate Ollama and MLX separately. Report unknown when metadata or confidence is insufficient. Never invent a maximum context.
- Phase 4: opt-in inference preflight and warnings. Unloading would require explicit authorization; userspace cannot enforce a kernel memory limit.
- Phase 5: release documentation, benchmarks, license decision (MIT proposed), publication and Homebrew packaging.
