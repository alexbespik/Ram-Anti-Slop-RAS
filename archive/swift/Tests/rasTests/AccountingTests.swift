@testable import ras

#if canImport(XCTest)
import XCTest
final class AccountingTests: XCTestCase {}
#else
import Testing
struct AccountingTests {}
#endif

extension AccountingTests {
    private var pages: PageCounts {
        PageCounts(free: 12, speculative: 4, wired: 16, compressor: 8, anonymous: 36,
                   fileBacked: 32, active: 40, inactive: 24, purgeable: 10, inactiveFile: 15)
    }

    private func memory(_ input: PageCounts, pageSize: UInt64 = 4096) throws -> Memory {
        try Memory(physical: 100 * pageSize, pageSize: pageSize, pages: input)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testPageSizesAndOverlappingCounters() throws {
        for size: UInt64 in [4096, 16384] {
            let m = try memory(pages, pageSize: size)
            expectEqual(m.strictlyFree, 8 * size)
            expectEqual(m.occupied, 92 * size)
            expectEqual(m.wired, 16 * size)
            expectEqual(m.compressor, 8 * size)
            expectEqual(m.anonymous, 36 * size)
            expectEqual(m.active, 40 * size)
            expectEqual(m.purgeable, 10 * size)
            let e = m.estimates(reserve: 3 * size)
            expectEqual(e.strict, 5 * size)
            expectEqual(e.conservative, 24 * size)
            expectEqual(e.optimistic, 37 * size) // Not (Mach free + file-backed) − reserve.
        }
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testReserveSaturatesIndependentlyAndPreservesSubpageBytes() throws {
        let m = try memory(pages)
        let e = m.estimates(reserve: m.strictlyFree + 1)
        expectEqual(e.strict, 0)
        expectEqual(e.conservative, 19 * 4096 - 1)
        expectEqual(e.optimistic, 32 * 4096 - 1)
        expectEqual(m.estimates(reserve: 40 * 4096).optimistic, 0)
        expectEqual(m.estimates(reserve: .max).conservative, 0)
        expectEqual(m.estimates(reserve: .max).optimistic, 0)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testSpeculativeCanBeAllOfFreeAndAllOfFileCache() throws {
        var input = pages
        input.speculative = input.free
        input.fileBacked = input.free
        input.inactiveFile = 0
        let e = try memory(input).estimates(reserve: 0)
        expectEqual(e.strict, 0)
        expectEqual(e.conservative, 12 * 4096)
        expectEqual(e.optimistic, e.conservative)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testCreditBoundedByBothQueuesDespiteCounterSkew() throws {
        var input = pages
        input.inactiveFile = 30
        expectEqual(try memory(input).estimates(reserve: 0).inactiveFileCredit, 24 * 4096)
        input.fileBacked = 11
        expectEqual(try memory(input).estimates(reserve: 0).inactiveFileCredit, 7 * 4096)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testMissingIntersectionUsesOnlyInactiveExcessOverAnonymous() throws {
        var input = pages
        input.inactiveFile = nil
        expectEqual(try memory(input).estimates(reserve: 0).conservative, 12 * 4096)
        input.anonymous = 10
        expectEqual(try memory(input).estimates(reserve: 0).conservative, 26 * 4096)
        input.inactiveFile = 0
        expectEqual(try memory(input).estimates(reserve: 0).conservative, 12 * 4096)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testInvalidSnapshotsFailRatherThanWrapOrInventFreeBytes() {
        expectRejected(try memory(pages, pageSize: 0))
        expectRejected(try Memory(physical: 409601, pageSize: 4096, pages: pages))
        var input = pages
        input.free = 3
        expectRejected(try memory(input))
        input = pages
        input.fileBacked = 3
        expectRejected(try memory(input))
        input.fileBacked = 93
        expectRejected(try memory(input))
        input = pages
        input.compressor = .max
        expectRejected(try memory(input))
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testFullyFreeAndFullyOccupiedBounds() throws {
        var input = PageCounts(free: 100, speculative: 0, wired: 0, compressor: 0, anonymous: 0,
                               fileBacked: 0, active: 0, inactive: 0, purgeable: 0, inactiveFile: 0)
        let free = try memory(input)
        expectEqual(free.occupied, 0)
        expectEqual(free.estimates(reserve: 0).optimistic, free.physical)
        input.free = 0
        input.wired = 100
        let full = try memory(input)
        expectEqual(full.occupied, full.physical)
        expectEqual(full.estimates(reserve: 0).optimistic, 0)
    }
}
