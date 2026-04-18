import Foundation

public enum BenchmarkStartPhase: String, Sendable, Codable, Equatable {
    case cold
    case warm
}

public struct GenerationReport: Sendable, Codable, Equatable {
    public let generationIndex: Int
    public let startPhase: BenchmarkStartPhase
    public let promptTokens: Int
    public let generatedTokens: Int
    public let timeToFirstTokenSeconds: Double?
    public let decodeTokensPerSecond: Double
    public let endToEndTokensPerSecond: Double
    public let totalDurationSeconds: Double
    public let runtimeDiagnostics: RuntimeDiagnostics
    public let timestamp: Date

    public init(
        generationIndex: Int,
        startPhase: BenchmarkStartPhase,
        promptTokens: Int,
        generatedTokens: Int,
        timeToFirstTokenSeconds: Double?,
        decodeTokensPerSecond: Double,
        endToEndTokensPerSecond: Double,
        totalDurationSeconds: Double,
        runtimeDiagnostics: RuntimeDiagnostics,
        timestamp: Date = Date()
    ) {
        self.generationIndex = generationIndex
        self.startPhase = startPhase
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.timeToFirstTokenSeconds = timeToFirstTokenSeconds
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.endToEndTokensPerSecond = endToEndTokensPerSecond
        self.totalDurationSeconds = totalDurationSeconds
        self.runtimeDiagnostics = runtimeDiagnostics
        self.timestamp = timestamp
    }
}
