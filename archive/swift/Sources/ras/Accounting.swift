let gib: UInt64 = 1 << 30

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

struct PageCounts {
    var free, speculative, wired, compressor, anonymous, fileBacked: UInt64
    var active, inactive, purgeable: UInt64
    var inactiveFile: UInt64?
}

struct Swap {
    let used, total, available: UInt64
}

struct Snapshot {
    let timestamp: Double
    let memory: Memory
    let estimates: Estimates
    let swap: Swap?
    let metalRecommendation: UInt64?
}

struct Estimates {
    let reserve, inactiveFileCredit, strict, conservative, optimistic: UInt64
}

struct Memory {
    let physical, pageSize, machFree, speculative, wired, compressor: UInt64
    let anonymous, fileBacked, active, inactive, purgeable: UInt64
    let inactiveFile: UInt64?
    var strictlyFree: UInt64 { machFree - speculative }
    var occupied: UInt64 { physical - strictlyFree }

    init(physical: UInt64, pageSize: UInt64, pages: PageCounts) throws {
        guard physical > 0, pageSize > 0, physical % pageSize == 0 else {
            throw Failure("invalid physical memory or page size")
        }
        func bytes(_ count: UInt64) throws -> UInt64 {
            guard count <= physical / pageSize else {
                throw Failure("VM page count exceeds physical memory")
            }
            return count * pageSize
        }
        self.physical = physical
        self.pageSize = pageSize
        machFree = try bytes(pages.free)
        speculative = try bytes(pages.speculative)
        wired = try bytes(pages.wired)
        compressor = try bytes(pages.compressor)
        anonymous = try bytes(pages.anonymous)
        fileBacked = try bytes(pages.fileBacked)
        active = try bytes(pages.active)
        inactive = try bytes(pages.inactive)
        purgeable = try bytes(pages.purgeable)
        inactiveFile = try pages.inactiveFile.map(bytes)
        guard speculative <= machFree, speculative <= fileBacked, fileBacked <= occupied else {
            throw Failure("inconsistent free, speculative and file-backed counters")
        }
    }

    func estimates(reserve: UInt64) -> Estimates {
        func net(_ bytes: UInt64) -> UInt64 { bytes > reserve ? bytes - reserve : 0 }
        // Older kernels lack the inactive/file-backed intersection. Assume all
        // anonymous pages could be inactive before crediting any remaining pages.
        let candidates = inactiveFile ?? (inactive > anonymous ? inactive - anonymous : 0)
        let credit = min(candidates, inactive, fileBacked - speculative)
        return Estimates(reserve: reserve, inactiveFileCredit: credit,
                         strict: net(strictlyFree), conservative: net(machFree + credit),
                         optimistic: net(strictlyFree + fileBacked))
    }
}
