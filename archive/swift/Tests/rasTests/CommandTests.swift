import Foundation
@testable import ras

#if canImport(XCTest)
import XCTest
final class CommandTests: XCTestCase {}
#else
import Testing
struct CommandTests {}
#endif

extension CommandTests {
    #if !canImport(XCTest)
    @Test
    #endif
    func testReserveAndWatchUnits() throws {
        expectEqual(try Options([]).reserve, 3 * gib)
        expectEqual(try Options(["--reserve", "4"]).reserve, 4 * gib)
        expectEqual(try Options(["--reserve", "0"]).reserve, 0)
        expectEqual(try Options(["--reserve", "0.0000000001"]).reserve, 1)
        let options = try Options(["--json", "--watch", "0.1", "--reserve", "1.5"])
        expectEqual(options.json, true)
        expectEqual(options.reserve, 3 * gib / 2)
        expectEqual(options.interval, 0.1)
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testRejectsAmbiguousModesAndBadNumbers() {
        for args in [["--json", "-h"], ["--explain", "--json"], ["--unknown"], ["--reserve"],
                     ["--watch"], ["--watch", "0"], ["--watch", "0.01"], ["--watch", "inf"],
                     ["--reserve", "-1"], ["--reserve", "nan"], ["--reserve", "17179869184"],
                     ["--reserve", "1GiB"], ["--reserve", ""], ["--watch", "4294967296"]] {
            expectRejected(try Options(args), "\(args)")
        }
    }

    #if !canImport(XCTest)
    @Test
    #endif
    func testUnavailableReadingsAreNotReportedAsZero() throws {
        let counts = PageCounts(free: 4, speculative: 2, wired: 4, compressor: 0, anonymous: 4,
                                fileBacked: 6, active: 2, inactive: 6, purgeable: 0, inactiveFile: nil)
        let m = try Memory(physical: 16 * 16384, pageSize: 16384, pages: counts)
        let snapshot = Snapshot(timestamp: 123, memory: m, estimates: m.estimates(reserve: 0),
                                swap: nil, metalRecommendation: nil)
        let data = try snapshot.jsonLine()
        guard let result = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let vm = result["memory"] as? [String: Any],
              let estimates = result["estimates"] as? [String: Any] else {
            throw Failure("missing memory or estimates in JSON")
        }
        expectEqual(result["swap"] is NSNull, true)
        expectEqual(result["metalRecommendedMaxWorkingSetSize"] is NSNull, true)
        expectEqual(vm["inactiveFileBacked"] is NSNull, true)
        expectEqual(vm["compressor"] as? UInt64, 0)
        expectEqual(vm["strictlyFree"] as? UInt64, 32768)
        expectEqual(estimates["conservative"] as? UInt64, 98304)
        expectEqual(estimates["creditSource"] as? String, "inactiveMinusAnonymousProxy")
        let text = try snapshot.human(Options(["--explain"]))
        expectEqual(text.contains("Swap      unavailable"), true)
        expectEqual(text.contains("Metal     unavailable"), true)
        expectEqual(text.contains("proxy = max(0, inactive − anonymous)"), true)
    }
}
