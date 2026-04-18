import CoreML
import Foundation
#if canImport(UIKit)
import UIKit
#endif

/// Fresh rewrite entrypoint.
///
/// `MochaEngine` intentionally starts small: it loads immutable assets and
/// creates isolated inference sessions. Decode and prefill execution will be
/// added behind this surface rather than copied from `CoreMLLLM`.
public final class MochaEngine: Sendable {
    private typealias DiagnosticArtifactEntry = (label: String, url: URL, prefersGPU: Bool)

    private final class PrimedSessionStore: @unchecked Sendable {
        private let lock = NSLock()
        private var session: InferenceSession?

        func install(_ session: InferenceSession) {
            lock.lock()
            self.session = session
            lock.unlock()
        }

        func take() -> InferenceSession? {
            lock.lock()
            defer { lock.unlock() }
            let current = session
            session = nil
            return current
        }

        func clear() {
            lock.lock()
            session = nil
            lock.unlock()
        }
    }

    public let bundle: ModelBundle
    private let primedSessionStore = PrimedSessionStore()

    public var supportsVision: Bool {
        bundle.supportsVision
    }

    public var capabilities: MochaCapabilities {
        bundle.capabilities
    }

    private init(bundle: ModelBundle) {
        self.bundle = bundle
    }

    public static func load(
        from directory: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) async throws -> MochaEngine {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [MochaEngine.load] +%.2fs %@", elapsed, message))
        }

        log("begin dir=\(directory.lastPathComponent)")
        let bundle = try await ModelBundle.load(from: directory, computeUnits: computeUnits)
        log("bundle loaded mode=\(bundle.runtimeMode.rawValue)")
        let engine = MochaEngine(bundle: bundle)
        log("engine created")
        try await engine.primeRuntimeIfNeeded()
        log("primeRuntimeIfNeeded complete")
        return engine
    }

    public func makeSession(
        metricsSink: any MetricsSink = NullMetricsSink()
    ) -> InferenceSession {
        if metricsSink is NullMetricsSink, let primedSession = primedSessionStore.take() {
            return primedSession
        }
        return bundle.makeSession(metricsSink: metricsSink)
    }

    private func primeRuntimeIfNeeded() async throws {
        guard bundle.runtimeMode != .monolithic else { return }
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [primeRuntimeIfNeeded] +%.2fs %@", elapsed, message))
        }

        log("begin runtime_mode=\(bundle.runtimeMode.rawValue)")
        let session = bundle.makeSession()
        primedSessionStore.install(session)
        log("session created")
        do {
            try await session.primeRuntimeIfNeeded()
        } catch {
            primedSessionStore.clear()
            throw error
        }
        log("session prime complete")
    }

    @available(iOS 17.0, macOS 14.0, *)
    public func placementDiagnostics(
        perArtifactTimeoutSeconds: TimeInterval = 90.0
    ) async -> PlacementDiagnostics {
        let neuralConfiguration = MLModelConfiguration()
        neuralConfiguration.computeUnits = .cpuAndNeuralEngine
        let visionConfiguration = MLModelConfiguration()
        visionConfiguration.computeUnits = .cpuAndGPU

        let entries = bundle.diagnosticArtifactURLs()
        var artifacts: [PlacementArtifactDiagnostics] = []
        var total = PlacementOpCounts(totalOps: 0, aneOps: 0, gpuOps: 0, cpuOps: 0, virtualOrConstexprOps: 0)
        var timedOut = false

        for entry in entries {
            if timedOut {
                artifacts.append(
                    PlacementArtifactDiagnostics(
                        label: entry.label,
                        url: entry.url,
                        counts: nil,
                        error: "skipped after previous placement timeout",
                        elapsedSeconds: nil,
                        timedOut: false
                    )
                )
                continue
            }

            let artifact = await Self.collectPlacementArtifact(
                entry: entry,
                neuralConfiguration: neuralConfiguration,
                visionConfiguration: visionConfiguration,
                timeoutSeconds: perArtifactTimeoutSeconds
            )
            if artifact.timedOut {
                timedOut = true
            }
            if let counts = artifact.counts {
                total = PlacementOpCounts(
                    totalOps: total.totalOps + counts.totalOps,
                    aneOps: total.aneOps + counts.aneOps,
                    gpuOps: total.gpuOps + counts.gpuOps,
                    cpuOps: total.cpuOps + counts.cpuOps,
                    virtualOrConstexprOps: total.virtualOrConstexprOps + counts.virtualOrConstexprOps
                )
            }
            artifacts.append(artifact)
        }

        return PlacementDiagnostics(
            modelName: bundle.descriptor.modelName,
            runtimeMode: bundle.runtimeMode.rawValue,
            artifacts: artifacts,
            totals: total
        )
    }

    @available(iOS 17.0, macOS 14.0, *)
    private static func collectPlacementArtifact(
        entry: DiagnosticArtifactEntry,
        neuralConfiguration: MLModelConfiguration,
        visionConfiguration: MLModelConfiguration,
        timeoutSeconds: TimeInterval
    ) async -> PlacementArtifactDiagnostics {
        let configuration = entry.prefersGPU ? visionConfiguration : neuralConfiguration
        let startedAt = CFAbsoluteTimeGetCurrent()

        if !timeoutSeconds.isFinite || timeoutSeconds <= 0 {
            do {
                let plan = try await MLComputePlan.load(contentsOf: entry.url, configuration: configuration)
                let counts = Self.countOps(plan: plan)
                return PlacementArtifactDiagnostics(
                    label: entry.label,
                    url: entry.url,
                    counts: counts,
                    error: nil,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - startedAt,
                    timedOut: false
                )
            } catch {
                return PlacementArtifactDiagnostics(
                    label: entry.label,
                    url: entry.url,
                    counts: nil,
                    error: error.localizedDescription,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - startedAt,
                    timedOut: false
                )
            }
        }

        let resultBox = PlacementPlanResultBox()
        Task.detached(priority: .utility) {
            do {
                let plan = try await MLComputePlan.load(contentsOf: entry.url, configuration: configuration)
                let counts = Self.countOps(plan: plan)
                await resultBox.store(.success(counts))
            } catch {
                await resultBox.store(.failure(error.localizedDescription))
            }
        }

        let deadline = CFAbsoluteTimeGetCurrent() + timeoutSeconds
        while CFAbsoluteTimeGetCurrent() < deadline {
            if let result = await resultBox.load() {
                let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
                switch result {
                case .success(let counts):
                    return PlacementArtifactDiagnostics(
                        label: entry.label,
                        url: entry.url,
                        counts: counts,
                        error: nil,
                        elapsedSeconds: elapsed,
                        timedOut: false
                    )
                case .failure(let message):
                    return PlacementArtifactDiagnostics(
                        label: entry.label,
                        url: entry.url,
                        counts: nil,
                        error: message,
                        elapsedSeconds: elapsed,
                        timedOut: false
                    )
                }
            }
            try? await Task.sleep(for: .milliseconds(100))
        }

        return PlacementArtifactDiagnostics(
            label: entry.label,
            url: entry.url,
            counts: nil,
            error: "timed out after \(Int(timeoutSeconds))s while loading MLComputePlan",
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startedAt,
            timedOut: true
        )
    }

    public func resourceDiagnostics() -> ResourceDiagnostics {
        #if canImport(UIKit)
        UIDevice.current.isBatteryMonitoringEnabled = true
        let level = UIDevice.current.batteryLevel
        let batteryState = UIDevice.current.batteryState
        let batteryStateString =
            batteryState == .charging ? "charging" :
            batteryState == .full ? "full" :
            "unplugged"
        let batteryLevelPercent = level >= 0 ? Int(level * 100) : nil
        #else
        let batteryStateString = "unavailable"
        let batteryLevelPercent: Int? = nil
        #endif

        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }

        let memory: MemoryDiagnostics?
        if result == KERN_SUCCESS {
            #if os(iOS) || os(tvOS) || os(watchOS)
            let available = UInt64(max(0, os_proc_available_memory()))
            #else
            let available: UInt64? = nil
            #endif
            memory = MemoryDiagnostics(
                physFootprintBytes: info.phys_footprint,
                residentBytes: info.resident_size,
                compressedBytes: info.compressed,
                availableBytes: available
            )
        } else {
            memory = nil
        }

        return ResourceDiagnostics(
            batteryLevelPercent: batteryLevelPercent,
            batteryState: batteryStateString,
            thermalState: Self.thermalString(ProcessInfo.processInfo.thermalState),
            memory: memory
        )
    }

    @available(iOS 17.0, macOS 14.0, *)
    public func placementReport(
        perArtifactTimeoutSeconds: TimeInterval = 90.0
    ) async -> String {
        let diagnostics = await placementDiagnostics(
            perArtifactTimeoutSeconds: perArtifactTimeoutSeconds
        )
        return Self.formatPlacementReport(diagnostics)
    }

    @available(iOS 17.0, macOS 14.0, *)
    public static func formatPlacementReport(_ diagnostics: PlacementDiagnostics) -> String {
        if diagnostics.artifacts.isEmpty {
            return "No runtime artifacts found."
        }

        var lines: [String] = []
        lines.append("MLComputePlan placement (dispatched ops only;")
        lines.append("virtual/constexpr ops excluded from %):")

        for artifact in diagnostics.artifacts {
            if let counts = artifact.counts {
                let dispatched = counts.dispatchedOps
                let percent = Int(counts.aneDispatchedPercent.rounded())
                let label = artifact.label.padding(toLength: 16, withPad: " ", startingAt: 0)
                let elapsedSuffix: String
                if let elapsed = artifact.elapsedSeconds {
                    elapsedSuffix = String(format: "  [%.2fs]", elapsed)
                } else {
                    elapsedSuffix = ""
                }
                lines.append(
                    "  \(label) \(counts.aneOps)/\(dispatched) ANE (\(percent)%)  GPU=\(counts.gpuOps) CPU=\(counts.cpuOps)  [\(counts.totalOps) total ops, \(counts.virtualOrConstexprOps) virtual/constexpr]\(elapsedSuffix)"
                )
            } else {
                let suffix: String
                if let elapsed = artifact.elapsedSeconds {
                    suffix = String(format: " [%.2fs]", elapsed)
                } else {
                    suffix = ""
                }
                lines.append("  \(artifact.label): failed — \(artifact.error ?? "unknown error")\(suffix)")
            }
        }

        let totalCounts = diagnostics.totals
        let dispatchedTotal = totalCounts.dispatchedOps
        let totalPercent = dispatchedTotal > 0
            ? Int(totalCounts.aneDispatchedPercent.rounded())
            : 0
        lines.append("  ----")
        lines.append(
            "  TOTAL            \(totalCounts.aneOps)/\(dispatchedTotal) ANE (\(totalPercent)%)  GPU=\(totalCounts.gpuOps) CPU=\(totalCounts.cpuOps)  [\(totalCounts.totalOps) total ops, \(totalCounts.virtualOrConstexprOps) virtual/constexpr]"
        )
        return lines.joined(separator: "\n")
    }

    public func resourceReport() -> String {
        let diagnostics = resourceDiagnostics()
        let levelString = diagnostics.batteryLevelPercent.map { "\($0)%" } ?? "unknown"

        var lines = ["Battery:"]
        lines.append("  level: \(levelString)")
        lines.append("  state: \(diagnostics.batteryState)")
        lines.append("  thermal: \(diagnostics.thermalState)")

        lines.append("")
        lines.append("Memory (task_vm_info):")

        if let memory = diagnostics.memory {
            let phys = Double(memory.physFootprintBytes) / 1024 / 1024
            let resident = Double(memory.residentBytes) / 1024 / 1024
            let compressed = Double(memory.compressedBytes) / 1024 / 1024
            let physString = String(format: "%.1f", phys)
            let residentString = String(format: "%.1f", resident)
            let compressedString = String(format: "%.1f", compressed)
            lines.append("  phys_footprint : \(physString) MB  (jetsam basis)")
            lines.append("  resident_size  : \(residentString) MB")
            lines.append("  compressed     : \(compressedString) MB")
            if let available = memory.availableBytes {
                lines.append("  os_proc_available: \(available / 1024 / 1024) MB")
            }
        } else {
            lines.append("  unavailable")
        }
        return lines.joined(separator: "\n")
    }

    public static func thermalString(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    @available(iOS 17.0, macOS 14.0, *)
    private static func countOps(plan: MLComputePlan) -> PlacementOpCounts {
        guard case let .program(program) = plan.modelStructure else {
            return PlacementOpCounts(totalOps: 0, aneOps: 0, gpuOps: 0, cpuOps: 0, virtualOrConstexprOps: 0)
        }

        let constOps: Set<String> = [
            "const",
            "constexpr_lut_to_dense",
            "constexpr_affine_dequantize",
            "constexpr_blockwise_shift_scale",
            "constexpr_sparse_to_dense",
            "constexpr_cast",
        ]
        var total = PlacementOpCounts(totalOps: 0, aneOps: 0, gpuOps: 0, cpuOps: 0, virtualOrConstexprOps: 0)

        func walk(_ block: MLModelStructure.Program.Block) {
            for operation in block.operations {
                if constOps.contains(operation.operatorName) {
                    total = PlacementOpCounts(
                        totalOps: total.totalOps + 1,
                        aneOps: total.aneOps,
                        gpuOps: total.gpuOps,
                        cpuOps: total.cpuOps,
                        virtualOrConstexprOps: total.virtualOrConstexprOps + 1
                    )
                } else {
                    total = PlacementOpCounts(
                        totalOps: total.totalOps + 1,
                        aneOps: total.aneOps,
                        gpuOps: total.gpuOps,
                        cpuOps: total.cpuOps,
                        virtualOrConstexprOps: total.virtualOrConstexprOps
                    )
                    if let usage = plan.deviceUsage(for: operation) {
                        switch usage.preferred {
                        case .neuralEngine:
                            total = PlacementOpCounts(
                                totalOps: total.totalOps,
                                aneOps: total.aneOps + 1,
                                gpuOps: total.gpuOps,
                                cpuOps: total.cpuOps,
                                virtualOrConstexprOps: total.virtualOrConstexprOps
                            )
                        case .gpu:
                            total = PlacementOpCounts(
                                totalOps: total.totalOps,
                                aneOps: total.aneOps,
                                gpuOps: total.gpuOps + 1,
                                cpuOps: total.cpuOps,
                                virtualOrConstexprOps: total.virtualOrConstexprOps
                            )
                        case .cpu:
                            total = PlacementOpCounts(
                                totalOps: total.totalOps,
                                aneOps: total.aneOps,
                                gpuOps: total.gpuOps,
                                cpuOps: total.cpuOps + 1,
                                virtualOrConstexprOps: total.virtualOrConstexprOps
                            )
                        default:
                            break
                        }
                    } else {
                        total = PlacementOpCounts(
                            totalOps: total.totalOps,
                            aneOps: total.aneOps,
                            gpuOps: total.gpuOps,
                            cpuOps: total.cpuOps,
                            virtualOrConstexprOps: total.virtualOrConstexprOps + 1
                        )
                    }
                }

                for nested in operation.blocks {
                    walk(nested)
                }
            }
        }

        for function in program.functions.values {
            walk(function.block)
        }
        return total
    }
}

// MARK: - Warmup API

public extension MochaEngine {

    /// Progress snapshot emitted during warmup. Each `.mlmodelc` artifact
    /// triggers one event while the prediction is running; a final event
    /// (with `currentArtifact == nil`) is emitted when all artifacts are done.
    struct WarmupProgress: Sendable, Equatable {
        public let completedArtifacts: Int
        public let totalArtifacts: Int
        /// File name (e.g. `"chunk2.mlmodelc"`) of the artifact currently being
        /// compiled, or `nil` on the final completion event.
        public let currentArtifact: String?

        /// Normalised progress in [0, 1]. Returns 1.0 when `totalArtifacts == 0`.
        public var fraction: Double {
            guard totalArtifacts > 0 else { return 1.0 }
            return Double(completedArtifacts) / Double(totalArtifacts)
        }

        /// `true` when `completedArtifacts == totalArtifacts` and
        /// `currentArtifact == nil`.
        public var isFinished: Bool {
            completedArtifacts == totalArtifacts && currentArtifact == nil
        }
    }

    /// Load a bundle and run one throwaway prediction per chunk artifact to
    /// force ANE kernel compilation up-front.
    ///
    /// Core ML stores compiled ANE kernels in
    /// `Caches/com.apple.e5rt.e5bundlecache`, which persists across launches.
    /// Calling this at app-launch time (e.g. behind a "Preparing…" indicator)
    /// means the first real `makeSession().generate(…)` call will hit the warm
    /// kernel cache and incur no JIT delay.
    ///
    /// The returned `ModelBundle` is the one that was loaded during warmup. You
    /// may use it to construct a `MochaEngine` directly, or discard it — the ANE
    /// cache is populated regardless.
    ///
    /// - Parameters:
    ///   - bundleURL: Directory URL of the `.mlmodelc`-containing bundle.
    ///   - computeUnits: Compute units to use when loading each artifact.
    ///     Defaults to `.cpuAndNeuralEngine` (the architectural default for text).
    ///   - progress: Optional closure called once per artifact (during compilation)
    ///     and once more on completion (`WarmupProgress.isFinished == true`).
    /// - Returns: The loaded `ModelBundle`.
    /// - Throws: Any error from bundle loading or from a throwaway prediction.
    @discardableResult
    func warmup(
        bundleURL: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        progress: (@Sendable (WarmupProgress) -> Void)? = nil
    ) async throws -> ModelBundle {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [warmup] +%.2fs %@", elapsed, message))
        }

        log("begin dir=\(bundleURL.lastPathComponent)")
        let warmupBundle = try await ModelBundle.load(from: bundleURL, computeUnits: computeUnits)
        log("bundle loaded mode=\(warmupBundle.runtimeMode.rawValue)")

        // Count artifacts the same way the driver will: decode chunks +
        // prefill chunks (when present and not stateful).
        let decodeChunks = warmupBundle.manifest.decode?.chunks ?? []
        let prefillChunks = warmupBundle.manifest.prefill?.chunks ?? []
        let isStateful = warmupBundle.manifest.statefulKV == true
        let prefillCount = isStateful ? 0 : prefillChunks.count
        let totalArtifacts = decodeChunks.count + prefillCount

        // Fast path for monolithic bundles: there are no chunked artifacts to warm.
        guard warmupBundle.runtimeMode != .monolithic else {
            progress?(WarmupProgress(completedArtifacts: 0, totalArtifacts: 0, currentArtifact: nil))
            log("monolithic fast path complete")
            return warmupBundle
        }

        // Build a throw-away driver using the async factory so all chunks load
        // concurrently (decode + prefill fire in parallel via withThrowingTaskGroup).
        // Construction triggers `MLModel(contentsOf:)` for each chunk (the first
        // major compilation barrier); warmupChunks() then fires one prediction per
        // chunk (the second barrier).
        let driver: any ChunkedTextSessionDriving
        switch warmupBundle.runtimeMode {
        case .chunkedText:
            log("loading dense chunked driver")
            driver = try await DenseChunkedModelSessionDriver.load(bundle: warmupBundle)
        default:
            log("loading chunked driver")
            driver = try await ChunkedModelSessionDriver.load(bundle: warmupBundle)
        }
        log("driver loaded")

        // The driver emits one progress event per chunk (with `currentArtifact`
        // set) and a final completion event (`currentArtifact == nil`). Translate
        // driver-internal `WarmupChunkProgress` to the public `WarmupProgress`,
        // pinning `totalArtifacts` to our manifest-derived count so callers see
        // a consistent denominator throughout (the driver counts identically).
        try driver.warmupChunks { [progress, totalArtifacts] chunkProgress in
            guard let progress else { return }
            progress(WarmupProgress(
                completedArtifacts: chunkProgress.completedArtifacts,
                totalArtifacts: totalArtifacts,
                currentArtifact: chunkProgress.currentArtifact
            ))
        }
        log("warmupChunks complete")

        return warmupBundle
    }
}

@available(iOS 17.0, macOS 14.0, *)
private enum PlacementPlanResult: Sendable {
    case success(PlacementOpCounts)
    case failure(String)
}

extension MochaEngine {
    static func testing(bundle: ModelBundle, primedSession: InferenceSession? = nil) -> MochaEngine {
        let engine = MochaEngine(bundle: bundle)
        if let primedSession {
            engine.primedSessionStore.install(primedSession)
        }
        return engine
    }
}

@available(iOS 17.0, macOS 14.0, *)
private actor PlacementPlanResultBox {
    private var result: PlacementPlanResult?

    func store(_ value: PlacementPlanResult) {
        if result == nil {
            result = value
        }
    }

    func load() -> PlacementPlanResult? {
        result
    }
}
