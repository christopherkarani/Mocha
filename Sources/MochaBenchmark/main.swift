import CoreML
import Foundation
import Mocha

actor CollectingMetricsSink: MetricsSink {
    private var snapshots: [BenchmarkSnapshot] = []

    func record(_ snapshot: BenchmarkSnapshot) async {
        snapshots.append(snapshot)
    }

    func allSnapshots() -> [BenchmarkSnapshot] {
        snapshots
    }
}

@main
struct MochaBenchmarkCLI {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count >= 2 else {
            fputs("usage: mocha-benchmark <bundle-directory> <prompt> [maxTokens] [rounds] [--json-out path] [--baseline path] [--ane-baseline path] [--min-avg-tok-per-sec value] [--max-avg-ttft value] [--max-output-backing-fallbacks value] [--min-baseline-throughput-ratio value] [--max-baseline-ttft-ratio value] [--require-speculative-status unavailable|inactive|overheadLikely|productive] [--min-speculative-acceptance-rate value] [--min-speculative-verify-mask-delta-rate value] [--max-ane-drop-percent value]\n", stderr)
            Foundation.exit(2)
        }

        let bundleDirectory = URL(fileURLWithPath: arguments[0], isDirectory: true)
        let prompt = arguments[1]
        var remaining = Array(arguments.dropFirst(2))
        let maxTokens = parseLeadingInt(from: &remaining, default: 64)
        let rounds = parseLeadingInt(from: &remaining, default: 3)
        let options = try parseOptions(remaining)

        let engine = try await MochaEngine.load(
            from: bundleDirectory,
            computeUnits: .cpuAndNeuralEngine
        )

        print("model=\(engine.capabilities.modelName)")
        print("runtime_mode=\(engine.capabilities.runtimeMode)")
        print("supports_vision=\(engine.capabilities.supportsVision)")
        print("rounds=\(rounds)")
        print("max_tokens=\(maxTokens)")
        print(engine.resourceReport())

        var placement: PlacementDiagnostics? = nil
        if #available(iOS 17.0, macOS 14.0, *) {
            let timeoutSeconds: TimeInterval
            if let envValue = ProcessInfo.processInfo.environment["MOCHA_PLACEMENT_TIMEOUT_SECONDS"],
               let parsed = TimeInterval(envValue), parsed > 0 {
                timeoutSeconds = parsed
            } else {
                timeoutSeconds = 90.0
            }
            placement = await engine.placementDiagnostics(perArtifactTimeoutSeconds: timeoutSeconds)
            print("placement_collected_artifacts=\(placement?.artifacts.count ?? 0)")
            let skipped = placement?.artifacts.filter { $0.counts == nil }.count ?? 0
            if skipped > 0 {
                fputs("placement_skipped_artifacts=\(skipped)\n", stderr)
            }
        }

        var diagnostics: RuntimeDiagnostics?
        let sink = CollectingMetricsSink()
        let session = engine.makeSession(metricsSink: sink)

        for round in 1...rounds {
            let request = GenerationRequest(prompt: prompt, maxTokens: maxTokens)
            let start = ContinuousClock.now
            do {
                let text = try await session.generate(request)
                let elapsed = start.duration(to: .now)
                diagnostics = await session.runtimeDiagnostics()
                print(
                    "round=\(round) generated_chars=\(text.count) elapsed_seconds=\(format(seconds: elapsed.components.seconds, attoseconds: elapsed.components.attoseconds))"
                )
            } catch {
                diagnostics = await session.runtimeDiagnostics()
                fputs("round=\(round) generation_failed=\(error)\n", stderr)
                Foundation.exit(1)
            }
        }

        let snapshots = await sink.allSnapshots()
        if snapshots.isEmpty {
            print("benchmarks=none")
            Foundation.exit(1)
        } else {
            let aggregate = BenchmarkEvaluator.aggregate(
                prompt: prompt,
                maxTokens: maxTokens,
                snapshots: snapshots,
                diagnostics: diagnostics,
                placement: placement
            )
            guard let aggregate else {
                print("benchmarks=none")
                Foundation.exit(1)
            }

            printAggregate(aggregate)
            try writeAggregateIfRequested(aggregate, outputPath: options.jsonOut)
            try assertThresholdsIfRequested(aggregate, options: options)
        }

        if let diagnostics {
            printDiagnostics(diagnostics, placement: placement)
        }
    }

    private static func format(seconds: Int64, attoseconds: Int64) -> String {
        let value = Double(seconds) + (Double(attoseconds) / 1_000_000_000_000_000_000)
        return String(format: "%.4f", value)
    }

    private static func printAggregate(_ aggregate: BenchmarkAggregate) {
        print("avg_tok_per_sec=\(String(format: "%.2f", aggregate.averageTokensPerSecond))")
        print("best_tok_per_sec=\(String(format: "%.2f", aggregate.bestTokensPerSecond))")
        print("worst_tok_per_sec=\(String(format: "%.2f", aggregate.worstTokensPerSecond))")
        print("total_generated_tokens=\(aggregate.totalGeneratedTokens)")
        if let ttft = aggregate.averageTimeToFirstTokenSeconds {
            print("avg_ttft=\(String(format: "%.4f", ttft))")
        }
        if let ttft = aggregate.worstTimeToFirstTokenSeconds {
            print("worst_ttft=\(String(format: "%.4f", ttft))")
        }
        if let ttft = aggregate.coldStartTTFTSeconds {
            print("cold_ttft=\(String(format: "%.4f", ttft))")
        }
        if let ttft = aggregate.averageWarmTTFTSeconds {
            print("warm_avg_ttft=\(String(format: "%.4f", ttft))")
        }
        if let tok = aggregate.averageWarmDecodeTokensPerSecond {
            print("warm_avg_decode_tok_per_sec=\(String(format: "%.2f", tok))")
        }
        if let tok = aggregate.averageWarmEndToEndTokensPerSecond {
            print("warm_avg_end_to_end_tok_per_sec=\(String(format: "%.2f", tok))")
        }
        if let profile = aggregate.turboQuantProfile {
            TurboQuantProfileFormatter.lines(for: profile).forEach { print($0) }
        }
        if let profile = aggregate.speculativeProfile {
            SpeculativeProfileFormatter.lines(for: profile).forEach { print($0) }
        }

        for (index, snapshot) in aggregate.snapshots.enumerated() {
            let ttft = snapshot.timeToFirstTokenSeconds.map { String(format: "%.4f", $0) } ?? "n/a"
            print(
                "snapshot round=\(index + 1) phase=\(snapshot.startPhase.rawValue) prompt_tokens=\(snapshot.promptTokens) generated_tokens=\(snapshot.generatedTokens) decode_tok_per_sec=\(String(format: "%.2f", snapshot.tokensPerSecond)) end_to_end_tok_per_sec=\(String(format: "%.2f", snapshot.endToEndTokensPerSecond)) duration=\(String(format: "%.4f", snapshot.totalDurationSeconds)) ttft=\(ttft)"
            )
        }
    }

    private static func printDiagnostics(_ diagnostics: RuntimeDiagnostics, placement: PlacementDiagnostics?) {
        var combined = diagnostics.notes
        if let placement {
            for (key, value) in placement.runtimeNotes() {
                combined[key] = value
            }
        }
        let notes = combined.sorted { $0.key < $1.key }
        for (key, value) in notes {
            print("runtime_note \(key)=\(value)")
        }

        if diagnostics.outputBackingStats.isEmpty {
            print("output_backings=none")
            return
        }

        let rows = diagnostics.outputBackingStats.values.sorted { $0.featureName < $1.featureName }
        for row in rows {
            print("output_backing feature=\(row.featureName) requests=\(row.requests) hits=\(row.hits) fallbacks=\(row.fallbacks)")
        }

        let timings = diagnostics.chunkTimings.values.sorted {
            ($0.stage.rawValue, $0.artifact) < ($1.stage.rawValue, $1.artifact)
        }
        if timings.isEmpty {
            print("chunk_timings=none")
        } else {
            for timing in timings {
                print(
                    "chunk_timing stage=\(timing.stage.rawValue) artifact=\(timing.artifact) calls=\(timing.calls) avg_ms=\(String(format: "%.3f", timing.averageDurationSeconds * 1000.0)) min_ms=\(String(format: "%.3f", timing.minDurationSeconds * 1000.0)) max_ms=\(String(format: "%.3f", timing.maxDurationSeconds * 1000.0)) last_ms=\(String(format: "%.3f", timing.lastDurationSeconds * 1000.0))"
                )
            }
        }
    }

    private struct CLIOptions {
        var jsonOut: String?
        var baselinePath: String?
        var aneBaselinePath: String?
        var thresholds = BenchmarkThresholds()
    }

    private static func parseLeadingInt(from arguments: inout [String], default defaultValue: Int) -> Int {
        guard let first = arguments.first, !first.hasPrefix("--"), let value = Int(first) else {
            return defaultValue
        }
        arguments.removeFirst()
        return value
    }

    private static func parseOptions<S: Sequence>(_ args: S) throws -> CLIOptions where S.Element == String {
        var options = CLIOptions()
        var iterator = Array(args).makeIterator()
        while let argument = iterator.next() {
            switch argument {
            case "--json-out":
                options.jsonOut = try nextValue(after: argument, from: &iterator)
            case "--baseline":
                options.baselinePath = try nextValue(after: argument, from: &iterator)
            case "--ane-baseline":
                options.aneBaselinePath = try nextValue(after: argument, from: &iterator)
            case "--min-avg-tok-per-sec":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: try nextDouble(after: argument, from: &iterator),
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--max-avg-ttft":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: try nextDouble(after: argument, from: &iterator),
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--max-output-backing-fallbacks":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: try nextInt(after: argument, from: &iterator),
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--min-baseline-throughput-ratio":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: try nextDouble(after: argument, from: &iterator),
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--max-baseline-ttft-ratio":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: try nextDouble(after: argument, from: &iterator),
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--require-speculative-status":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: try nextSpeculativeStatus(after: argument, from: &iterator),
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--min-speculative-acceptance-rate":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: try nextDouble(after: argument, from: &iterator),
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--min-speculative-verify-mask-delta-rate":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: try nextDouble(after: argument, from: &iterator),
                    maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
                )
            case "--max-ane-drop-percent":
                options.thresholds = BenchmarkThresholds(
                    minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
                    maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
                    maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
                    minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
                    maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
                    requiredSpeculativeStatus: options.thresholds.requiredSpeculativeStatus,
                    minSpeculativeAcceptanceRate: options.thresholds.minSpeculativeAcceptanceRate,
                    minSpeculativeVerifyMaskDeltaRate: options.thresholds.minSpeculativeVerifyMaskDeltaRate,
                    maxAneDropPercentPoints: try nextDouble(after: argument, from: &iterator)
                )
            default:
                throw CLIError.unknownOption(argument)
            }
        }
        return options
    }

    private static func nextValue<I: IteratorProtocol>(
        after option: String,
        from iterator: inout I
    ) throws -> String where I.Element == String {
        guard let value = iterator.next() else {
            throw CLIError.missingValue(option)
        }
        return value
    }

    private static func nextInt<I: IteratorProtocol>(
        after option: String,
        from iterator: inout I
    ) throws -> Int where I.Element == String {
        let raw = try nextValue(after: option, from: &iterator)
        guard let value = Int(raw) else {
            throw CLIError.invalidNumber(option, raw)
        }
        return value
    }

    private static func nextDouble<I: IteratorProtocol>(
        after option: String,
        from iterator: inout I
    ) throws -> Double where I.Element == String {
        let raw = try nextValue(after: option, from: &iterator)
        guard let value = Double(raw) else {
            throw CLIError.invalidNumber(option, raw)
        }
        return value
    }

    private static func nextSpeculativeStatus<I: IteratorProtocol>(
        after option: String,
        from iterator: inout I
    ) throws -> SpeculativeAssessment.Status where I.Element == String {
        let raw = try nextValue(after: option, from: &iterator)
        guard let value = SpeculativeAssessment.Status(rawValue: raw) else {
            throw CLIError.invalidSpeculativeStatus(option, raw)
        }
        return value
    }

    private static func writeAggregateIfRequested(_ aggregate: BenchmarkAggregate, outputPath: String?) throws {
        guard let outputPath else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(aggregate)
        try data.write(to: URL(fileURLWithPath: outputPath), options: .atomic)
        print("json_report=\(outputPath)")
    }

    private static func assertThresholdsIfRequested(
        _ aggregate: BenchmarkAggregate,
        options: CLIOptions
    ) throws {
        let hasThresholds =
            options.thresholds.minAverageTokensPerSecond != nil ||
            options.thresholds.maxAverageTimeToFirstTokenSeconds != nil ||
            options.thresholds.maxOutputBackingFallbacks != nil ||
            options.thresholds.minAverageThroughputRatioVsBaseline != nil ||
            options.thresholds.maxAverageTTFTRatioVsBaseline != nil ||
            options.thresholds.requiredSpeculativeStatus != nil ||
            options.thresholds.minSpeculativeAcceptanceRate != nil ||
            options.thresholds.minSpeculativeVerifyMaskDeltaRate != nil ||
            options.thresholds.maxAneDropPercentPoints != nil
        guard hasThresholds || options.baselinePath != nil || options.aneBaselinePath != nil else { return }

        let throughputBaseline = try options.baselinePath.map(loadAggregate(from:))
        let aneBaselineSource: BenchmarkAggregate?
        if let aneBaselinePath = options.aneBaselinePath {
            aneBaselineSource = try loadAggregate(from: aneBaselinePath)
        } else {
            aneBaselineSource = throughputBaseline
        }
        let baselineForEvaluator: BenchmarkAggregate?
        if let throughputBaseline, let aneBaselineSource, throughputBaseline.placement == nil, aneBaselineSource.placement != nil {
            baselineForEvaluator = BenchmarkAggregate(
                modelName: throughputBaseline.modelName,
                runtimeMode: throughputBaseline.runtimeMode,
                prompt: throughputBaseline.prompt,
                maxTokens: throughputBaseline.maxTokens,
                rounds: throughputBaseline.rounds,
                averageTokensPerSecond: throughputBaseline.averageTokensPerSecond,
                bestTokensPerSecond: throughputBaseline.bestTokensPerSecond,
                worstTokensPerSecond: throughputBaseline.worstTokensPerSecond,
                averageTimeToFirstTokenSeconds: throughputBaseline.averageTimeToFirstTokenSeconds,
                worstTimeToFirstTokenSeconds: throughputBaseline.worstTimeToFirstTokenSeconds,
                coldStartTTFTSeconds: throughputBaseline.coldStartTTFTSeconds,
                averageWarmTTFTSeconds: throughputBaseline.averageWarmTTFTSeconds,
                averageWarmDecodeTokensPerSecond: throughputBaseline.averageWarmDecodeTokensPerSecond,
                averageWarmEndToEndTokensPerSecond: throughputBaseline.averageWarmEndToEndTokensPerSecond,
                totalGeneratedTokens: throughputBaseline.totalGeneratedTokens,
                snapshots: throughputBaseline.snapshots,
                turboQuantProfile: throughputBaseline.turboQuantProfile,
                speculativeProfile: throughputBaseline.speculativeProfile,
                placement: aneBaselineSource.placement,
                diagnostics: throughputBaseline.diagnostics,
                timestamp: throughputBaseline.timestamp
            )
        } else {
            baselineForEvaluator = throughputBaseline ?? aneBaselineSource
        }

        let failures = BenchmarkEvaluator.evaluate(
            aggregate: aggregate,
            thresholds: options.thresholds,
            baseline: baselineForEvaluator
        )
        if failures.isEmpty {
            print("benchmark_assertions=passed")
            return
        }

        for failure in failures {
            fputs("benchmark_assertion_failed=\(failure)\n", stderr)
        }
        Foundation.exit(1)
    }

    private static func loadAggregate(from path: String) throws -> BenchmarkAggregate {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(BenchmarkAggregate.self, from: data)
    }

    private enum CLIError: LocalizedError {
        case missingValue(String)
        case invalidNumber(String, String)
        case invalidSpeculativeStatus(String, String)
        case unknownOption(String)

        var errorDescription: String? {
            switch self {
            case .missingValue(let option):
                return "Missing value for \(option)"
            case .invalidNumber(let option, let value):
                return "Invalid numeric value \(value) for \(option)"
            case .invalidSpeculativeStatus(let option, let value):
                return "Invalid speculative status \(value) for \(option). Expected one of: unavailable, inactive, overheadLikely, productive"
            case .unknownOption(let option):
                return "Unknown option \(option)"
            }
        }
    }
}
