import Darwin
import Foundation
import Metal

struct Collector {
    private let physical: UInt64
    private let pageSize: UInt64
    private let device = MTLCreateSystemDefaultDevice()

    init() throws {
        var bytes: UInt64 = 0
        var size = MemoryLayout.size(ofValue: bytes)
        guard sysctlbyname("hw.memsize", &bytes, &size, nil, 0) == 0,
              size == MemoryLayout<UInt64>.size, bytes > 0 else {
            throw Failure("hw.memsize unavailable")
        }
        physical = bytes

        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var page: vm_size_t = 0
        guard host_page_size(host, &page) == KERN_SUCCESS, page > 0 else {
            throw Failure("host_page_size unavailable")
        }
        pageSize = UInt64(page)
    }

    func sample(reserve: UInt64) throws -> Snapshot {
        let timestamp = Date().timeIntervalSince1970
        let memory = try Memory(physical: physical, pageSize: pageSize, pages: readPages())
        return Snapshot(timestamp: timestamp, memory: memory, estimates: memory.estimates(reserve: reserve),
                        swap: readSwap(), metalRecommendation: device?.recommendedMaxWorkingSetSize)
    }

    private func readPages() throws -> PageCounts {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        typealias VM = vm_statistics64_data_t
        let wordSize = MemoryLayout<integer_t>.size
        let capacity = MemoryLayout<VM>.size / wordSize
        var count = mach_msg_type_number_t(capacity)
        var vm = VM()
        let status = withUnsafeMutablePointer(to: &vm) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else {
            throw Failure("host_statistics64 failed (Mach status \(status))")
        }
        // XNU returns a count in integer_t words. swapped_count starts revision 2.
        let returned = Int(count) * wordSize
        guard returned >= MemoryLayout<VM>.offset(of: \.swapped_count)! else {
            throw Failure("host_statistics64 did not return the required revision 1 fields")
        }
        let inactiveEnd = MemoryLayout<VM>.offset(of: \.inactive_external_count)! + MemoryLayout<UInt64>.size
        return PageCounts(
            free: UInt64(vm.free_count), speculative: UInt64(vm.speculative_count),
            wired: UInt64(vm.wire_count), compressor: UInt64(vm.compressor_page_count),
            anonymous: UInt64(vm.internal_page_count), fileBacked: UInt64(vm.external_page_count),
            active: UInt64(vm.active_count), inactive: UInt64(vm.inactive_count),
            purgeable: UInt64(vm.purgeable_count),
            inactiveFile: returned >= inactiveEnd ? vm.inactive_external_count : nil
        )
    }

    private func readSwap() -> Swap? {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0,
              size == MemoryLayout<xsw_usage>.size else { return nil }
        return Swap(used: usage.xsu_used, total: usage.xsu_total, available: usage.xsu_avail)
    }
}
