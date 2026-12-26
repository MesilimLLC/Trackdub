import Foundation
import Darwin

enum SystemTelemetry {
    static func osVersionString() -> String {
        let v = ProcessInfo.processInfo.operatingSystemVersion
        return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
    }

    static func sysctlString(_ name: String) -> String? {
        var size: Int = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return nil
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        return String(cString: buffer).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func osBuild() -> String {
        sysctlString("kern.osversion") ?? "unknown"
    }

    static func chipModel() -> String {
        sysctlString("machdep.cpu.brand_string")
            ?? sysctlString("hw.model")
            ?? "Apple Silicon"
    }

    static func totalPhysicalMemoryBytes() -> UInt64 {
        ProcessInfo.processInfo.physicalMemory
    }

    static func captureMemorySnapshot(includeXpcUnavailable: Bool = true) -> WorkerMemorySnapshot {
        let (rssBytes, footprintBytes) = readProcessMemory()
        let (availableBytes, wiredBytes, activeBytes) = readVmStatistics()
        let unavailable = includeXpcUnavailable ? [AppleWorkerConstants.xpcServiceName] : []
        return WorkerMemorySnapshot(
            clientRssBytes: rssBytes,
            clientPhysicalFootprintBytes: footprintBytes,
            systemUmaTotalBytes: totalPhysicalMemoryBytes(),
            systemUmaAvailableBytes: availableBytes,
            systemUmaWiredBytes: wiredBytes,
            systemUmaActiveBytes: activeBytes,
            measurementScope: includeXpcUnavailable ? "worker_process_and_system_uma_excluding_xpc" : "worker_process_and_system_uma",
            samplingIntervalMs: nil,
            unavailableTelemetry: unavailable
        )
    }

    private static func readProcessMemory() -> (rss: UInt64?, footprint: UInt64?) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
        let result: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }

        var rss: UInt64?
        var usage = rusage()
        if getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0 {
            rss = UInt64(usage.ru_maxrss)
        }

        if result == KERN_SUCCESS {
            let footprint = UInt64(info.phys_footprint)
            if rss == nil {
                rss = UInt64(info.resident_size)
            }
            return (rss, footprint)
        }

        return (rss, nil)
    }

    private static func readVmStatistics() -> (available: UInt64?, wired: UInt64?, active: UInt64?) {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let hostPort = mach_host_self()
        let kr: kern_return_t = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(hostPort, HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else {
            return (nil, nil, nil)
        }
        let pageSize = UInt64(sysconf(_SC_PAGESIZE))
        let freeBytes = UInt64(stats.free_count) * pageSize
        let inactiveBytes = UInt64(stats.inactive_count) * pageSize
        let purgeableBytes = UInt64(stats.purgeable_count) * pageSize
        let wiredBytes = UInt64(stats.wire_count) * pageSize
        let activeBytes = UInt64(stats.active_count) * pageSize
        return (freeBytes + inactiveBytes + purgeableBytes, wiredBytes, activeBytes)
    }
}
