import Foundation

public struct BenchmarkSnapshot: Sendable, Codable, Equatable {
    public let modelName: String
    public let runtimeMode: String
    public let startPhase: BenchmarkStartPhase
    public let promptTokens: Int
    public let generatedTokens: Int
    public let tokensPerSecond: Double
    public let timeToFirstTokenSeconds: Double?
    public let endToEndTokensPerSecond: Double
    public let totalDurationSeconds: Double
    public let peakMemoryBytes: UInt64?
    public let promptSHA256: String?
    public let requestedMaxTokens: Int?
    public let timestamp: Date

    public init(
        modelName: String,
        runtimeMode: String,
        startPhase: BenchmarkStartPhase = .cold,
        promptTokens: Int,
        generatedTokens: Int,
        tokensPerSecond: Double,
        timeToFirstTokenSeconds: Double?,
        endToEndTokensPerSecond: Double = 0,
        totalDurationSeconds: Double = 0,
        peakMemoryBytes: UInt64?,
        promptSHA256: String? = nil,
        requestedMaxTokens: Int? = nil,
        timestamp: Date = Date()
    ) {
        self.modelName = modelName
        self.runtimeMode = runtimeMode
        self.startPhase = startPhase
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.tokensPerSecond = tokensPerSecond
        self.timeToFirstTokenSeconds = timeToFirstTokenSeconds
        self.endToEndTokensPerSecond = endToEndTokensPerSecond
        self.totalDurationSeconds = totalDurationSeconds
        self.peakMemoryBytes = peakMemoryBytes
        self.promptSHA256 = promptSHA256
        self.requestedMaxTokens = requestedMaxTokens
        self.timestamp = timestamp
    }

    public var decodeTokensPerSecond: Double {
        tokensPerSecond
    }
}
