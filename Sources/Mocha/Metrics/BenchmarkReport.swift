import Foundation

public struct BenchmarkAggregate: Sendable, Codable {
    public let modelName: String
    public let runtimeMode: String
    public let prompt: String
    public let maxTokens: Int
    public let rounds: Int
    public let averageTokensPerSecond: Double
    public let bestTokensPerSecond: Double
    public let worstTokensPerSecond: Double
    public let averageTimeToFirstTokenSeconds: Double?
    public let worstTimeToFirstTokenSeconds: Double?
    public let coldStartTTFTSeconds: Double?
    public let averageWarmTTFTSeconds: Double?
    public let averageWarmDecodeTokensPerSecond: Double?
    public let averageWarmEndToEndTokensPerSecond: Double?
    public let totalGeneratedTokens: Int
    public let snapshots: [BenchmarkSnapshot]
    public let turboQuantProfile: TurboQuantProfile?
    public let speculativeProfile: SpeculativeProfile?
    public let placement: PlacementDiagnostics?
    public let diagnostics: RuntimeDiagnostics?
    public let timestamp: Date

    public init(
        modelName: String,
        runtimeMode: String,
        prompt: String,
        maxTokens: Int,
        rounds: Int,
        averageTokensPerSecond: Double,
        bestTokensPerSecond: Double,
        worstTokensPerSecond: Double,
        averageTimeToFirstTokenSeconds: Double?,
        worstTimeToFirstTokenSeconds: Double?,
        coldStartTTFTSeconds: Double?,
        averageWarmTTFTSeconds: Double?,
        averageWarmDecodeTokensPerSecond: Double?,
        averageWarmEndToEndTokensPerSecond: Double?,
        totalGeneratedTokens: Int,
        snapshots: [BenchmarkSnapshot],
        turboQuantProfile: TurboQuantProfile? = nil,
        speculativeProfile: SpeculativeProfile? = nil,
        placement: PlacementDiagnostics? = nil,
        diagnostics: RuntimeDiagnostics?,
        timestamp: Date = Date()
    ) {
        self.modelName = modelName
        self.runtimeMode = runtimeMode
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.rounds = rounds
        self.averageTokensPerSecond = averageTokensPerSecond
        self.bestTokensPerSecond = bestTokensPerSecond
        self.worstTokensPerSecond = worstTokensPerSecond
        self.averageTimeToFirstTokenSeconds = averageTimeToFirstTokenSeconds
        self.worstTimeToFirstTokenSeconds = worstTimeToFirstTokenSeconds
        self.coldStartTTFTSeconds = coldStartTTFTSeconds
        self.averageWarmTTFTSeconds = averageWarmTTFTSeconds
        self.averageWarmDecodeTokensPerSecond = averageWarmDecodeTokensPerSecond
        self.averageWarmEndToEndTokensPerSecond = averageWarmEndToEndTokensPerSecond
        self.totalGeneratedTokens = totalGeneratedTokens
        self.snapshots = snapshots
        self.turboQuantProfile = turboQuantProfile
        self.speculativeProfile = speculativeProfile
        self.placement = placement
        self.diagnostics = diagnostics
        self.timestamp = timestamp
    }
}

public struct BenchmarkThresholds: Sendable, Codable {
    public let minAverageTokensPerSecond: Double?
    public let maxAverageTimeToFirstTokenSeconds: Double?
    public let maxOutputBackingFallbacks: Int?
    public let minAverageThroughputRatioVsBaseline: Double?
    public let maxAverageTTFTRatioVsBaseline: Double?
    public let requiredSpeculativeStatus: SpeculativeAssessment.Status?
    public let minSpeculativeAcceptanceRate: Double?
    public let minSpeculativeVerifyMaskDeltaRate: Double?
    public let maxAneDropPercentPoints: Double?

    public init(
        minAverageTokensPerSecond: Double? = nil,
        maxAverageTimeToFirstTokenSeconds: Double? = nil,
        maxOutputBackingFallbacks: Int? = nil,
        minAverageThroughputRatioVsBaseline: Double? = nil,
        maxAverageTTFTRatioVsBaseline: Double? = nil,
        requiredSpeculativeStatus: SpeculativeAssessment.Status? = nil,
        minSpeculativeAcceptanceRate: Double? = nil,
        minSpeculativeVerifyMaskDeltaRate: Double? = nil,
        maxAneDropPercentPoints: Double? = nil
    ) {
        self.minAverageTokensPerSecond = minAverageTokensPerSecond
        self.maxAverageTimeToFirstTokenSeconds = maxAverageTimeToFirstTokenSeconds
        self.maxOutputBackingFallbacks = maxOutputBackingFallbacks
        self.minAverageThroughputRatioVsBaseline = minAverageThroughputRatioVsBaseline
        self.maxAverageTTFTRatioVsBaseline = maxAverageTTFTRatioVsBaseline
        self.requiredSpeculativeStatus = requiredSpeculativeStatus
        self.minSpeculativeAcceptanceRate = minSpeculativeAcceptanceRate
        self.minSpeculativeVerifyMaskDeltaRate = minSpeculativeVerifyMaskDeltaRate
        self.maxAneDropPercentPoints = maxAneDropPercentPoints
    }
}

public enum BenchmarkEvaluator {
    public static func aggregate(
        prompt: String,
        maxTokens: Int,
        snapshots: [BenchmarkSnapshot],
        diagnostics: RuntimeDiagnostics?,
        placement: PlacementDiagnostics? = nil
    ) -> BenchmarkAggregate? {
        guard let first = snapshots.first else { return nil }

        let throughputs = snapshots.map(\.tokensPerSecond)
        let averageThroughput = throughputs.reduce(0, +) / Double(throughputs.count)
        let bestThroughput = throughputs.max() ?? 0
        let worstThroughput = throughputs.min() ?? 0

        let ttfts = snapshots.compactMap(\.timeToFirstTokenSeconds)
        let averageTTFT = ttfts.isEmpty ? nil : ttfts.reduce(0, +) / Double(ttfts.count)
        let worstTTFT = ttfts.max()

        let coldSnapshot = snapshots.first(where: { $0.startPhase == .cold })
        let warmSnapshots = snapshots.filter { $0.startPhase == .warm }
        let warmTTFT = warmSnapshots.compactMap(\.timeToFirstTokenSeconds)
        let averageWarmTTFT = warmTTFT.isEmpty
            ? nil
            : warmTTFT.reduce(0, +) / Double(warmTTFT.count)
        let averageWarmDecodeThroughput = warmSnapshots.isEmpty
            ? nil
            : warmSnapshots.map(\.tokensPerSecond).reduce(0, +) / Double(warmSnapshots.count)
        let averageWarmEndToEndThroughput = warmSnapshots.isEmpty
            ? nil
            : warmSnapshots.map(\.endToEndTokensPerSecond).reduce(0, +) / Double(warmSnapshots.count)

        return BenchmarkAggregate(
            modelName: first.modelName,
            runtimeMode: first.runtimeMode,
            prompt: prompt,
            maxTokens: maxTokens,
            rounds: snapshots.count,
            averageTokensPerSecond: averageThroughput,
            bestTokensPerSecond: bestThroughput,
            worstTokensPerSecond: worstThroughput,
            averageTimeToFirstTokenSeconds: averageTTFT,
            worstTimeToFirstTokenSeconds: worstTTFT,
            coldStartTTFTSeconds: coldSnapshot?.timeToFirstTokenSeconds,
            averageWarmTTFTSeconds: averageWarmTTFT,
            averageWarmDecodeTokensPerSecond: averageWarmDecodeThroughput,
            averageWarmEndToEndTokensPerSecond: averageWarmEndToEndThroughput,
            totalGeneratedTokens: snapshots.map(\.generatedTokens).reduce(0, +),
            snapshots: snapshots,
            turboQuantProfile: diagnostics.flatMap { TurboQuantProfile(diagnostics: $0) },
            speculativeProfile: diagnostics.flatMap { SpeculativeProfile(diagnostics: $0) },
            placement: placement,
            diagnostics: diagnostics
        )
    }

    public static func evaluate(
        aggregate: BenchmarkAggregate,
        thresholds: BenchmarkThresholds,
        baseline: BenchmarkAggregate? = nil
    ) -> [String] {
        var failures: [String] = []

        let measuredThroughput = aggregate.averageWarmDecodeTokensPerSecond
            ?? aggregate.averageTokensPerSecond
        if let minimum = thresholds.minAverageTokensPerSecond,
           measuredThroughput < minimum {
            failures.append(
                "average tok/s \(format(measuredThroughput)) below minimum \(format(minimum))"
            )
        }

        let measuredTTFT = aggregate.averageWarmTTFTSeconds ?? aggregate.averageTimeToFirstTokenSeconds
        if let maximum = thresholds.maxAverageTimeToFirstTokenSeconds,
           let averageTTFT = measuredTTFT,
           averageTTFT > maximum {
            failures.append(
                "average TTFT \(format(averageTTFT))s above maximum \(format(maximum))s"
            )
        }

        if let maxFallbacks = thresholds.maxOutputBackingFallbacks {
            let fallbacks = aggregate.diagnostics?.outputBackingStats.values.reduce(0) { $0 + $1.fallbacks } ?? 0
            if fallbacks > maxFallbacks {
                failures.append("output backing fallbacks \(fallbacks) above maximum \(maxFallbacks)")
            }
        }

        if let baseline,
           let minimumRatio = thresholds.minAverageThroughputRatioVsBaseline {
            let baselineThroughput = baseline.averageWarmDecodeTokensPerSecond ?? baseline.averageTokensPerSecond
            let ratio = baselineThroughput == 0
                ? 0
                : measuredThroughput / baselineThroughput
            if ratio < minimumRatio {
                failures.append(
                    "average tok/s ratio vs baseline \(format(ratio)) below minimum \(format(minimumRatio))"
                )
            }
        }

        if let baseline,
           let maximumRatio = thresholds.maxAverageTTFTRatioVsBaseline,
           let averageTTFT = measuredTTFT,
           let baselineTTFT = baseline.averageWarmTTFTSeconds ?? baseline.averageTimeToFirstTokenSeconds {
            let ratio = baselineTTFT == 0 ? .infinity : averageTTFT / baselineTTFT
            if ratio > maximumRatio {
                failures.append(
                    "average TTFT ratio vs baseline \(format(ratio)) above maximum \(format(maximumRatio))"
                )
            }
        }

        let speculativeProfile = aggregate.speculativeProfile
        let requiresSpeculativeProfile =
            thresholds.requiredSpeculativeStatus != nil ||
            thresholds.minSpeculativeAcceptanceRate != nil ||
            thresholds.minSpeculativeVerifyMaskDeltaRate != nil
        if requiresSpeculativeProfile, speculativeProfile == nil {
            failures.append("speculative profile unavailable for requested thresholds")
        }

        if let requiredStatus = thresholds.requiredSpeculativeStatus,
           let speculativeProfile,
           speculativeProfile.assessment.status != requiredStatus {
            failures.append(
                "speculative status \(speculativeProfile.assessment.status.rawValue) did not match required \(requiredStatus.rawValue)"
            )
        }

        if let minimumAcceptanceRate = thresholds.minSpeculativeAcceptanceRate,
           let speculativeProfile {
            if let acceptanceRate = speculativeProfile.acceptanceRate {
                if acceptanceRate < minimumAcceptanceRate {
                    failures.append(
                        "speculative acceptance rate \(format(acceptanceRate)) below minimum \(format(minimumAcceptanceRate))"
                    )
                }
            } else {
                failures.append("speculative acceptance rate unavailable")
            }
        }

        if let minimumVerifyMaskDeltaRate = thresholds.minSpeculativeVerifyMaskDeltaRate,
           let speculativeProfile {
            if let verifyMaskDeltaRate = speculativeProfile.verifyMaskDeltaRate {
                if verifyMaskDeltaRate < minimumVerifyMaskDeltaRate {
                    failures.append(
                        "speculative verify-mask delta rate \(format(verifyMaskDeltaRate)) below minimum \(format(minimumVerifyMaskDeltaRate))"
                    )
                }
            } else {
                failures.append("speculative verify-mask delta rate unavailable")
            }
        }

        if let maxDrop = thresholds.maxAneDropPercentPoints,
           let baseline,
           let baselinePlacement = baseline.placement,
           let currentPlacement = aggregate.placement {
            let baselinePerChunk = Dictionary(
                uniqueKeysWithValues: baselinePlacement.artifacts.compactMap { artifact -> (String, Double)? in
                    guard let counts = artifact.counts else { return nil }
                    return (artifact.label, counts.aneDispatchedPercent)
                }
            )
            let currentPerChunk = Dictionary(
                uniqueKeysWithValues: currentPlacement.artifacts.compactMap { artifact -> (String, Double)? in
                    guard let counts = artifact.counts else { return nil }
                    return (artifact.label, counts.aneDispatchedPercent)
                }
            )
            for (chunkLabel, baselinePercent) in baselinePerChunk.sorted(by: { $0.key < $1.key }) {
                guard let currentPercent = currentPerChunk[chunkLabel] else {
                    failures.append(
                        "ANE placement chunk \(chunkLabel) missing from current placement (baseline=\(format(baselinePercent))%)"
                    )
                    continue
                }
                let drop = baselinePercent - currentPercent
                if drop > maxDrop {
                    failures.append(
                        "ANE placement chunk \(chunkLabel) dropped \(format(drop)) points (baseline=\(format(baselinePercent))% current=\(format(currentPercent))% max=\(format(maxDrop)))"
                    )
                }
            }
        }

        return failures
    }

    private static func format(_ value: Double) -> String {
        String(format: "%.4f", value)
    }
}
