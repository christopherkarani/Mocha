import Foundation

public enum ChunkTimingStage: String, Sendable, Codable, Equatable {
    case decode
    case prefill
    case verify
}

public struct ChunkTimingStat: Sendable, Codable, Equatable {
    public let stage: ChunkTimingStage
    public let artifact: String
    public internal(set) var calls: Int
    public internal(set) var totalDurationSeconds: Double
    public internal(set) var minDurationSeconds: Double
    public internal(set) var maxDurationSeconds: Double
    public internal(set) var lastDurationSeconds: Double

    public init(
        stage: ChunkTimingStage,
        artifact: String,
        calls: Int = 0,
        totalDurationSeconds: Double = 0,
        minDurationSeconds: Double = .greatestFiniteMagnitude,
        maxDurationSeconds: Double = 0,
        lastDurationSeconds: Double = 0
    ) {
        self.stage = stage
        self.artifact = artifact
        self.calls = calls
        self.totalDurationSeconds = totalDurationSeconds
        self.minDurationSeconds = minDurationSeconds
        self.maxDurationSeconds = maxDurationSeconds
        self.lastDurationSeconds = lastDurationSeconds
    }

    public var averageDurationSeconds: Double {
        guard calls > 0 else { return 0 }
        return totalDurationSeconds / Double(calls)
    }
}

public struct OutputBackingStat: Sendable, Codable, Equatable {
    public let featureName: String
    public internal(set) var requests: Int
    public internal(set) var hits: Int
    public internal(set) var fallbacks: Int

    public init(featureName: String, requests: Int = 0, hits: Int = 0, fallbacks: Int = 0) {
        self.featureName = featureName
        self.requests = requests
        self.hits = hits
        self.fallbacks = fallbacks
    }
}

public struct RuntimeDiagnostics: Sendable, Codable, Equatable {
    public internal(set) var notes: [String: String]
    public internal(set) var outputBackingStats: [String: OutputBackingStat]
    public internal(set) var chunkTimings: [String: ChunkTimingStat]

    public init(
        notes: [String: String] = [:],
        outputBackingStats: [String: OutputBackingStat] = [:],
        chunkTimings: [String: ChunkTimingStat] = [:]
    ) {
        self.notes = notes
        self.outputBackingStats = outputBackingStats
        self.chunkTimings = chunkTimings
    }

    public var totalRequests: Int {
        outputBackingStats.values.reduce(0) { $0 + $1.requests }
    }

    public var totalHits: Int {
        outputBackingStats.values.reduce(0) { $0 + $1.hits }
    }

    public var totalFallbacks: Int {
        outputBackingStats.values.reduce(0) { $0 + $1.fallbacks }
    }

    public var overallHitRate: Double? {
        guard totalRequests > 0 else { return nil }
        return Double(totalHits) / Double(totalRequests)
    }

    public func hitRate(for featureName: String) -> Double? {
        guard let stat = outputBackingStats[featureName], stat.requests > 0 else {
            return nil
        }
        return Double(stat.hits) / Double(stat.requests)
    }

    mutating func recordOutputBacking(featureName: String, usedBacking: Bool) {
        var stat = outputBackingStats[featureName] ?? OutputBackingStat(featureName: featureName)
        stat.requests += 1
        if usedBacking {
            stat.hits += 1
        } else {
            stat.fallbacks += 1
        }
        outputBackingStats[featureName] = stat
    }

    mutating func setNote(_ key: String, value: String) {
        notes[key] = value
    }

    mutating func recordChunkTiming(
        stage: ChunkTimingStage,
        artifact: String,
        durationSeconds: Double
    ) {
        let key = "\(stage.rawValue):\(artifact)"
        var stat = chunkTimings[key] ?? ChunkTimingStat(stage: stage, artifact: artifact)
        stat.calls += 1
        stat.totalDurationSeconds += durationSeconds
        stat.lastDurationSeconds = durationSeconds
        stat.minDurationSeconds = min(stat.minDurationSeconds, durationSeconds)
        stat.maxDurationSeconds = max(stat.maxDurationSeconds, durationSeconds)
        chunkTimings[key] = stat
    }
}
