import Foundation

extension Snapshot {
    func jsonLine() throws -> Data {
        let m = memory, e = estimates
        let object: [String: Any] = [
            "timestamp": timestamp,
            "memory": [
                "physical": m.physical, "pageSize": m.pageSize, "occupied": m.occupied,
                "machFree": m.machFree, "strictlyFree": m.strictlyFree, "speculative": m.speculative,
                "wired": m.wired, "compressor": m.compressor, "anonymous": m.anonymous,
                "fileBacked": m.fileBacked, "active": m.active, "inactive": m.inactive,
                "inactiveFileBacked": m.inactiveFile as Any, "purgeable": m.purgeable,
            ] as [String: Any],
            "estimates": [
                "reserve": e.reserve, "inactiveFileCredit": e.inactiveFileCredit,
                "creditSource": m.inactiveFile == nil ? "inactiveMinusAnonymousProxy" : "inactiveFileBacked",
                "strict": e.strict, "conservative": e.conservative, "optimistic": e.optimistic,
            ] as [String: Any],
            "swap": swap.map { ["used": $0.used, "total": $0.total, "available": $0.available] } as Any,
            "metalRecommendedMaxWorkingSetSize": metalRecommendation as Any,
        ]
        var data = try JSONSerialization.data(withJSONObject: object, options: .sortedKeys)
        data.append(0x0A)
        return data
    }

    func human(_ options: Options) -> String {
        func size(_ bytes: UInt64?) -> String {
            guard let bytes else { return "unavailable" }
            if bytes > 0 && bytes < gib / 100 { return "<0.01 GiB" }
            return String(format: "%.2f GiB", Double(bytes) / Double(gib))
        }
        let m = memory, e = estimates
        let proxy = m.inactiveFile == nil
        var lines: [String] = []
        if options.interval != nil {
            lines.append(Date(timeIntervalSince1970: timestamp).ISO8601Format())
        }
        lines.append("RAM       \(size(m.occupied)) occupied of \(size(m.physical))  ·  \(size(m.strictlyFree)) strictly free")
        lines.append("          Wired \(size(m.wired))  ·  Compressor \(size(m.compressor))")
        lines.append("          Anonymous \(size(m.anonymous))  ·  File-backed \(size(m.fileBacked))")
        if options.detailed {
            lines += [
                "",
                "Overlapping VM counters (do not sum)  ·  \(m.pageSize) bytes/page",
                "Mach free        \(size(m.machFree)) including \(size(m.speculative)) speculative",
                "Active           \(size(m.active))",
                "Inactive         \(size(m.inactive))  ·  File-backed subset: \(size(m.inactiveFile))",
                "Purgeable        \(size(m.purgeable))",
                "",
            ]
        }
        if let swap {
            lines.append("Swap      \(size(swap.used)) used of \(size(swap.total))  ·  \(size(swap.available)) available")
        } else {
            lines.append("Swap      unavailable")
        }
        lines += [
            "Metal     \(size(metalRecommendation)) recommended working set (not free RAM)",
            "",
            "Allocation estimates after \(size(e.reserve)) reserve (not guaranteed)",
            "Strict           \(size(e.strict))",
            "Conservative     \(size(e.conservative))" + (proxy ? "  (inactive-file proxy)" : ""),
            "Optimistic       \(size(e.optimistic))",
        ]
        if options.explain {
            lines += [
                "",
                "RAM = hw.memsize. Mach VM page counts × host page size give bytes.",
                "Strictly free = Mach free − speculative. Occupied = RAM − strictly free, including cache.",
                "Speculative pages are also file-backed. Active/inactive describe queue state;",
                "anonymous/file-backed describe backing. Purgeable overlaps; it adds no extra credit.",
                "Wired is the kernel's wired count. Compressor is physical storage, not logical size.",
                "Swap = vm.swapusage (disk). Metal is device performance guidance, not GPU usage.",
                "Neither adds RAM. Reserve is a planning margin, not a system reservation.",
                "",
                "Subtract the reserve once from each scenario, flooring the result at zero:",
                "  Strict: strictly free only.",
                "  Conservative: Mach free + \(size(e.inactiveFileCredit)) inactive file credit.",
                proxy ? "    Inactive file count unavailable; proxy = max(0, inactive − anonymous)."
                      : "    Use the reported inactive file-backed count.",
                "    Cap credit at both inactive and file-backed minus speculative.",
                "  Optimistic: strictly free + all file-backed, including speculative once.",
                "Even inactive files can be dirty or needed again. Reclamation can cause stalls.",
            ]
        }
        return lines.joined(separator: "\n") + "\n"
    }
}
