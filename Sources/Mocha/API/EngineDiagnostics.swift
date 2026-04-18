import Foundation

public struct PlacementOpCounts: Sendable, Codable, Equatable {
    public let totalOps: Int
    public let aneOps: Int
    public let gpuOps: Int
    public let cpuOps: Int
    public let virtualOrConstexprOps: Int

    public init(
        totalOps: Int,
        aneOps: Int,
        gpuOps: Int,
        cpuOps: Int,
        virtualOrConstexprOps: Int
    ) {
        self.totalOps = totalOps
        self.aneOps = aneOps
        self.gpuOps = gpuOps
        self.cpuOps = cpuOps
        self.virtualOrConstexprOps = virtualOrConstexprOps
    }

    public var dispatchedOps: Int {
        aneOps + gpuOps + cpuOps
    }

    public var aneDispatchedPercent: Double {
        guard dispatchedOps > 0 else { return 0 }
        return Double(aneOps) / Double(dispatchedOps) * 100.0
    }
}

public struct PlacementArtifactDiagnostics: Sendable, Codable, Equatable {
    public let label: String
    public let url: URL
    public let counts: PlacementOpCounts?
    public let error: String?
    public let elapsedSeconds: Double?
    public let timedOut: Bool

    public init(
        label: String,
        url: URL,
        counts: PlacementOpCounts?,
        error: String?,
        elapsedSeconds: Double? = nil,
        timedOut: Bool = false
    ) {
        self.label = label
        self.url = url
        self.counts = counts
        self.error = error
        self.elapsedSeconds = elapsedSeconds
        self.timedOut = timedOut
    }
}

public struct PlacementDiagnostics: Sendable, Codable, Equatable {
    public let modelName: String
    public let runtimeMode: String
    public let artifacts: [PlacementArtifactDiagnostics]
    public let totals: PlacementOpCounts

    public init(
        modelName: String,
        runtimeMode: String,
        artifacts: [PlacementArtifactDiagnostics],
        totals: PlacementOpCounts
    ) {
        self.modelName = modelName
        self.runtimeMode = runtimeMode
        self.artifacts = artifacts
        self.totals = totals
    }
}

public struct MemoryDiagnostics: Sendable, Codable, Equatable {
    public let physFootprintBytes: UInt64
    public let residentBytes: UInt64
    public let compressedBytes: UInt64
    public let availableBytes: UInt64?

    public init(
        physFootprintBytes: UInt64,
        residentBytes: UInt64,
        compressedBytes: UInt64,
        availableBytes: UInt64?
    ) {
        self.physFootprintBytes = physFootprintBytes
        self.residentBytes = residentBytes
        self.compressedBytes = compressedBytes
        self.availableBytes = availableBytes
    }
}

public struct ResourceDiagnostics: Sendable, Codable, Equatable {
    public let batteryLevelPercent: Int?
    public let batteryState: String
    public let thermalState: String
    public let memory: MemoryDiagnostics?

    public init(
        batteryLevelPercent: Int?,
        batteryState: String,
        thermalState: String,
        memory: MemoryDiagnostics?
    ) {
        self.batteryLevelPercent = batteryLevelPercent
        self.batteryState = batteryState
        self.thermalState = thermalState
        self.memory = memory
    }
}

public extension PlacementDiagnostics {
    /// Flatten this diagnostic into `[String: String]` notes that match the
    /// `runtime.*` key/value shape used elsewhere in `RuntimeDiagnostics`.
    ///
    /// Returns an empty dictionary when `artifacts.isEmpty`.
    func runtimeNotes() -> [String: String] {
        guard !artifacts.isEmpty else { return [:] }

        var notes: [String: String] = [:]

        let withCounts = artifacts
            .compactMap { artifact -> (label: String, percent: Double)? in
                guard let counts = artifact.counts else { return nil }
                return (artifact.label, counts.aneDispatchedPercent)
            }
            .sorted { $0.label < $1.label }

        if !withCounts.isEmpty {
            let perChunk = withCounts
                .map { String(format: "%@=%.2f", $0.label as NSString, $0.percent) }
                .joined(separator: ",")
            notes["runtime.placement.ane_dispatched_percent_per_chunk"] = perChunk

            let average = withCounts.map(\.percent).reduce(0, +) / Double(withCounts.count)
            notes["runtime.placement.ane_dispatched_percent_average"] = String(format: "%.2f", average)
        }

        notes["runtime.placement.ane_ops_total"] = "\(totals.aneOps)"
        notes["runtime.placement.gpu_ops_total"] = "\(totals.gpuOps)"
        notes["runtime.placement.cpu_ops_total"] = "\(totals.cpuOps)"
        notes["runtime.placement.dispatched_ops_total"] = "\(totals.dispatchedOps)"
        notes["runtime.placement.artifact_count"] = "\(artifacts.count)"
        notes["runtime.placement.skipped_artifact_count"] = "\(artifacts.count - withCounts.count)"

        return notes
    }
}
