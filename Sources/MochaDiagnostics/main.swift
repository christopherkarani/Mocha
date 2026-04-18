import CoreML
import Foundation
import Mocha

@main
struct MochaDiagnosticsCLI {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count >= 2 else {
            fputs("usage: mocha-diagnostics <bundle-directory> <prompt> [maxTokens]\n", stderr)
            Foundation.exit(2)
        }

        let bundleDirectory = URL(fileURLWithPath: arguments[0], isDirectory: true)
        let prompt = arguments[1]
        let maxTokens = arguments.count >= 3 ? Int(arguments[2]) ?? 8 : 8
        let placementTimeoutSeconds = ProcessInfo.processInfo.environment["MOCHA_PLACEMENT_TIMEOUT_SECONDS"]
            .flatMap(Double.init) ?? 90.0

        let engine = try await MochaEngine.load(
            from: bundleDirectory,
            computeUnits: .cpuAndNeuralEngine
        )
        print("model=\(engine.capabilities.modelName)")
        print("runtime_mode=\(engine.capabilities.runtimeMode)")
        print("supports_vision=\(engine.capabilities.supportsVision)")
        print("runtime_contract supports_dynamic_context=\(engine.capabilities.runtimeContract.supportsDynamicContext) decode_step_tokens=\(engine.capabilities.runtimeContract.decodeStepTokens) context_length=\(engine.capabilities.runtimeContract.contextLength) kv_cache_mode=\(engine.capabilities.runtimeContract.kvCacheMode.rawValue)")

        if #available(iOS 17.0, macOS 14.0, *) {
            let placement = await engine.placementDiagnostics(
                perArtifactTimeoutSeconds: placementTimeoutSeconds
            )
            print(
                "placement_totals total_ops=\(placement.totals.totalOps) dispatched=\(placement.totals.dispatchedOps) ane=\(placement.totals.aneOps) gpu=\(placement.totals.gpuOps) cpu=\(placement.totals.cpuOps) virtual_or_constexpr=\(placement.totals.virtualOrConstexprOps)"
            )
            for artifact in placement.artifacts {
                if let counts = artifact.counts {
                    print(
                        "placement_artifact label=\(artifact.label) total_ops=\(counts.totalOps) dispatched=\(counts.dispatchedOps) ane=\(counts.aneOps) gpu=\(counts.gpuOps) cpu=\(counts.cpuOps) virtual_or_constexpr=\(counts.virtualOrConstexprOps) elapsed=\(artifact.elapsedSeconds.map { String(format: "%.3f", $0) } ?? "n/a") timed_out=\(artifact.timedOut)"
                    )
                } else {
                    print(
                        "placement_artifact label=\(artifact.label) error=\(artifact.error ?? "unknown") elapsed=\(artifact.elapsedSeconds.map { String(format: "%.3f", $0) } ?? "n/a") timed_out=\(artifact.timedOut)"
                    )
                }
            }
            print(MochaEngine.formatPlacementReport(placement))
        }
        let resources = engine.resourceDiagnostics()
        if let memory = resources.memory {
            print(
                "resource_memory phys_footprint=\(memory.physFootprintBytes) resident=\(memory.residentBytes) compressed=\(memory.compressedBytes) available=\(memory.availableBytes.map(String.init) ?? "n/a")"
            )
        }
        print(engine.resourceReport())

        let session = engine.makeSession()
        let request = GenerationRequest(prompt: prompt, maxTokens: maxTokens)

        do {
            let text = try await session.generate(request)
            let diagnostics = await session.runtimeDiagnostics()
            print("generated_text=\(text)")
            printDiagnostics(diagnostics)
        } catch {
            let diagnostics = await session.runtimeDiagnostics()
            fputs("generation_failed=\(error)\n", stderr)
            printDiagnostics(diagnostics)
            Foundation.exit(1)
        }
    }

    private static func printDiagnostics(_ diagnostics: RuntimeDiagnostics) {
        let notes = diagnostics.notes.sorted { $0.key < $1.key }
        for (key, value) in notes {
            print("runtime_note \(key)=\(value)")
        }

        if let profile = TurboQuantProfile(diagnostics: diagnostics) {
            TurboQuantProfileFormatter.lines(for: profile).forEach { print($0) }
        }
        if let profile = SpeculativeProfile(diagnostics: diagnostics) {
            SpeculativeProfileFormatter.lines(for: profile).forEach { print($0) }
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

}
