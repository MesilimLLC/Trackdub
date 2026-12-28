import Foundation
import Darwin
#if canImport(CoreML)
@preconcurrency import CoreML
#endif
#if canImport(CryptoKit)
import CryptoKit
#endif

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
        var buffer = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else {
            return nil
        }
        let end = buffer.firstIndex(of: 0) ?? buffer.count
        return String(decoding: buffer[..<end], as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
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

    static func captureMemorySnapshot(
        includeXpcUnavailable: Bool = true,
        includeAnedUnavailable: Bool = false,
        modelFolderBytes: UInt64? = nil,
        mlxPeakMemoryBytes: UInt64? = nil,
        metalAllocatedBytes: UInt64? = nil
    ) -> WorkerMemorySnapshot {
        let (rssBytes, footprintBytes) = readProcessMemory()
        let (availableBytes, wiredBytes, activeBytes) = readVmStatistics()
        var unavailable: [String] = []
        if includeXpcUnavailable {
            unavailable.append(AppleWorkerConstants.xpcServiceName)
        }
        if includeAnedUnavailable {
            unavailable.append(AppleWorkerConstants.anedServiceName)
        }
        let scope: String
        if includeXpcUnavailable {
            scope = "worker_process_and_system_uma_excluding_xpc"
        } else if includeAnedUnavailable {
            scope = "worker_process_and_system_uma_excluding_aned"
        } else if mlxPeakMemoryBytes != nil || metalAllocatedBytes != nil {
            scope = "worker_process_metal_and_system_uma"
        } else {
            scope = "worker_process_and_system_uma"
        }
        return WorkerMemorySnapshot(
            clientRssBytes: rssBytes,
            clientPhysicalFootprintBytes: footprintBytes,
            modelFolderBytes: modelFolderBytes,
            mlxPeakMemoryBytes: mlxPeakMemoryBytes,
            metalAllocatedBytes: metalAllocatedBytes,
            systemUmaTotalBytes: totalPhysicalMemoryBytes(),
            systemUmaAvailableBytes: availableBytes,
            systemUmaWiredBytes: wiredBytes,
            systemUmaActiveBytes: activeBytes,
            measurementScope: scope,
            samplingIntervalMs: nil,
            unavailableTelemetry: unavailable
        )
    }

    static func directorySizeBytes(_ root: URL) -> UInt64 {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  vals.isRegularFile == true else {
                continue
            }
            total += UInt64(max(0, vals.fileSize ?? 0))
        }
        return total
    }

    static func findCoreMlBundlePaths(in root: URL, excludedTokens: [String] = []) -> [String] {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey]
        ) else {
            return []
        }
        var bundles: Set<String> = []
        for case let item as URL in enumerator {
            let path = item.path
            let lower = path.lowercased()
            if excludedTokens.contains(where: { lower.contains($0) }) {
                continue
            }
            if path.hasSuffix(".mlmodelc") {
                bundles.insert(path)
                enumerator.skipDescendants()
            }
        }
        return bundles.sorted()
    }

    static func inspectBundle(at bundleURL: URL, includeFileSha256: Bool = true) -> FluidAudioModelBundlePayload {
        var files: [FluidAudioBundleFilePayload] = []
        var totalBytes: UInt64 = 0
        if let enumerator = FileManager.default.enumerator(
            at: bundleURL,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]
        ) {
            for case let fileURL as URL in enumerator {
                guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      vals.isRegularFile == true else {
                    continue
                }
                let size = UInt64(max(0, vals.fileSize ?? 0))
                totalBytes += size
                files.append(FluidAudioBundleFilePayload(
                    path: fileURL.lastPathComponent,
                    sizeBytes: size,
                    sha256: includeFileSha256 ? sha256Hex(ofFileAt: fileURL) : nil
                ))
            }
        }
        files.sort { $0.path < $1.path }
        return FluidAudioModelBundlePayload(
            bundleName: bundleURL.lastPathComponent,
            bundlePath: bundleURL.lastPathComponent,
            totalBytes: totalBytes,
            fileCount: files.count,
            files: files
        )
    }

    static func sha256Hex(ofFileAt url: URL) -> String? {
        #if canImport(CryptoKit)
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 256 * 1024
        while true {
            let chunk: Data
            do {
                chunk = try handle.read(upToCount: chunkSize) ?? Data()
            } catch {
                // A read failure must not publish a digest of the bytes read so far:
                // callers treat the returned hash as the complete file checksum.
                return nil
            }
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    static func makeModelConfiguration(requestedAcceleration: String) -> MLModelConfiguration {
        let config = MLModelConfiguration()
        switch requestedAcceleration.lowercased() {
        case "ane", "npu":
            config.computeUnits = .cpuAndNeuralEngine
        case "gpu":
            config.computeUnits = .cpuAndGPU
        case "cpu":
            config.computeUnits = .cpuOnly
        default:
            config.computeUnits = .all
        }
        config.allowLowPrecisionAccumulationOnGPU = true
        return config
    }

    static func inspectCoreMlComputePlan(
        bundlePaths: [String],
        requestedAcceleration: String
    ) async -> WorkerAccelerationEvidence {
        guard !bundlePaths.isEmpty else {
            return WorkerAccelerationEvidence(
                requested: requestedAcceleration,
                planned: nil,
                verified: nil,
                verificationLevel: "Unverified",
                detail: "No CoreML bundles present to inspect MLComputePlan."
            )
        }

        if #available(macOS 14.4, *) {
            var hasAne = false
            var hasGpu = false
            var hasCpu = false
            for path in bundlePaths {
                let url = URL(fileURLWithPath: path, isDirectory: true)
                let loopConfig = makeModelConfiguration(requestedAcceleration: requestedAcceleration)
                if let plan = try? await MLComputePlan.load(contentsOf: url, configuration: loopConfig) {
                    if case .program(let program) = plan.modelStructure {
                        for fn in program.functions.values {
                            for op in fn.block.operations {
                                if let usage = plan.deviceUsage(for: op) {
                                    for dev in usage.supported {
                                        switch dev {
                                        case .neuralEngine: hasAne = true
                                        case .gpu: hasGpu = true
                                        case .cpu: hasCpu = true
                                        @unknown default: break
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            var parts: [String] = []
            if hasAne { parts.append("ane") }
            if hasGpu { parts.append("gpu") }
            if hasCpu { parts.append("cpu") }
            let planned = parts.isEmpty ? nil : parts.joined(separator: "+")
            return WorkerAccelerationEvidence(
                requested: requestedAcceleration,
                planned: planned,
                verified: nil,
                verificationLevel: planned == nil ? "Unverified" : "CompilePlanOnly",
                detail: planned == nil
                    ? "MLComputePlan inspection returned no device usage; runtime execution is unverified."
                    : "MLComputePlan reported supported devices (\(planned ?? "unknown")); runtime execution dispatch is unverified."
            )
        }

        return WorkerAccelerationEvidence(
            requested: requestedAcceleration,
            planned: nil,
            verified: nil,
            verificationLevel: "Unverified",
            detail: "MLComputePlan requires macOS 14.4+; runtime execution is unverified."
        )
    }
    #endif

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
