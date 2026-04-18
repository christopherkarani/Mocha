import CoreML
import Foundation
@preconcurrency import Tokenizers

/// Immutable runtime assets shared across inference sessions.
///
/// `Mocha` is the isolated rewrite package. The long-term intent is for all new
/// runtime ownership to start here rather than inside `CoreMLLLM`.
public struct ModelBundle: Sendable {
    public let directory: URL
    public let descriptor: ModelDescriptor
    public let manifest: RuntimeManifest
    public let tokenizer: any Tokenizer
    public let defaultComputeUnits: MLComputeUnits
    public let ropeTables: RopeTableStore?
    public let embeddingService: EmbeddingService?
    let visionArtifact: VisionArtifact?

    public var runtimeMode: RuntimeManifest.RuntimeMode {
        manifest.runtimeMode
    }

    public var supportsVision: Bool {
        visionArtifact != nil
    }

    public var capabilities: MochaCapabilities {
        MochaCapabilities(bundle: self)
    }

    public var runtimeContract: RuntimeContract {
        let decodeReferences = manifest.decode?.chunks ?? []
        let prefillReferences = manifest.prefill?.chunks ?? []
        let kvMode: KVCacheContractMode = manifest.statefulKV == true ? .stateful : .explicitIO

        return RuntimeContract(
            runtimeMode: runtimeMode.rawValue,
            supportsDynamicContext: false,
            decodeStepTokens: 1,
            contextLength: descriptor.contextLength,
            prefillSequenceLength: manifest.prefill?.sequenceLength,
            slidingWindow: manifest.slidingWindow,
            kvCacheMode: kvMode,
            decodeArtifacts: decodeReferences.enumerated().map {
                RuntimeArtifactContract(label: "chunk\($0.offset + 1)", reference: $0.element)
            },
            prefillArtifacts: prefillReferences.enumerated().map {
                RuntimeArtifactContract(label: "prefill_chunk\($0.offset + 1)", reference: $0.element)
            }
        )
    }

    private init(
        directory: URL,
        descriptor: ModelDescriptor,
        manifest: RuntimeManifest,
        tokenizer: any Tokenizer,
        defaultComputeUnits: MLComputeUnits,
        ropeTables: RopeTableStore?,
        embeddingService: EmbeddingService?,
        visionArtifact: VisionArtifact?
    ) {
        self.directory = directory
        self.descriptor = descriptor
        self.manifest = manifest
        self.tokenizer = tokenizer
        self.defaultComputeUnits = defaultComputeUnits
        self.ropeTables = ropeTables
        self.embeddingService = embeddingService
        self.visionArtifact = visionArtifact
    }

    public static func load(
        from directory: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) async throws -> ModelBundle {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [ModelBundle.load] +%.2fs %@", elapsed, message))
        }

        log("begin dir=\(directory.lastPathComponent) compute_units=\(String(describing: computeUnits))")
        let manifest = try RuntimeManifest.load(from: directory)
        log("runtime_manifest loaded mode=\(manifest.runtimeMode.rawValue)")
        let descriptor = try ModelDescriptor.load(from: directory, manifest: manifest)
        log("model_descriptor loaded architecture=\(descriptor.architecture) context=\(descriptor.contextLength)")
        let tokenizer = try await AutoTokenizer.from(
            modelFolder: directory.appendingPathComponent(manifest.tokenizer.path)
        )
        log("tokenizer loaded path=\(manifest.tokenizer.path)")
        let ropeTables = try manifest.rope.map { _ in
            try RopeTableStore(directory: directory, manifest: manifest)
        }
        if ropeTables != nil {
            log("rope tables loaded")
        }
        let embeddingService = try manifest.embeddings.map { _ in
            try EmbeddingService(directory: directory, descriptor: descriptor, manifest: manifest)
        }
        if embeddingService != nil {
            log("embedding service loaded")
        }
        let visionArtifact = resolveVisionArtifact(directory: directory, manifest: manifest)
        if visionArtifact != nil {
            log("vision artifact resolved")
        }

        let bundle = ModelBundle(
            directory: directory,
            descriptor: descriptor,
            manifest: manifest,
            tokenizer: tokenizer,
            defaultComputeUnits: computeUnits,
            ropeTables: ropeTables,
            embeddingService: embeddingService,
            visionArtifact: visionArtifact
        )
        try RuntimeValidator.validate(bundle: bundle)
        log("runtime validator passed")
        return bundle
    }

    public func makeSession(
        metricsSink: any MetricsSink = NullMetricsSink()
    ) -> InferenceSession {
        InferenceSession(
            bundle: self,
            cacheArena: KVCacheArena(
                layout: .init(
                    contextLength: descriptor.contextLength,
                    slidingWindow: max(descriptor.slidingWindow, 1)
                )
            ),
            metricsSink: metricsSink
        )
    }

    private static func resolveVisionArtifact(
        directory: URL,
        manifest: RuntimeManifest
    ) -> VisionArtifact? {
        guard manifest.vision?.enabled == true,
              let reference = manifest.vision?.model,
              let modelURL = artifactURL(named: reference, in: directory) else {
            return nil
        }
        return VisionArtifact(
            reference: reference,
            modelURL: modelURL,
            computeUnits: .cpuAndGPU
        )
    }

    static func artifactURL(named artifact: String, in directory: URL) -> URL? {
        let candidate = directory.appendingPathComponent(artifact)
        if FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }

        let baseName = candidate.deletingPathExtension().lastPathComponent
        let compiled = directory.appendingPathComponent("\(baseName).mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return compiled
        }

        let package = directory.appendingPathComponent("\(baseName).mlpackage")
        if FileManager.default.fileExists(atPath: package.path) {
            return package
        }

        return nil
    }

    func diagnosticArtifactURLs() -> [(label: String, url: URL, prefersGPU: Bool)] {
        var entries: [(String, URL, Bool)] = []

        if let monolithic = manifest.monolithic?.model,
           let url = Self.artifactURL(named: monolithic, in: directory) {
            entries.append(("model", url, false))
        }

        let decodeChunks = manifest.decode?.chunks ?? []
        if runtimeMode != .monolithic {
            for (index, reference) in decodeChunks.enumerated() {
                if let url = Self.artifactURL(named: reference, in: directory) {
                    entries.append(("chunk\(index + 1)", url, false))
                }
            }
        }

        if runtimeMode != .monolithic, let prefillChunks = manifest.prefill?.chunks {
            for (index, reference) in prefillChunks.enumerated() {
                if let url = Self.artifactURL(named: reference, in: directory) {
                    entries.append(("prefill_chunk\(index + 1)", url, false))
                }
            }
        }

        if let visionArtifact {
            entries.append(("vision", visionArtifact.modelURL, true))
        }

        return entries
    }
}

extension ModelBundle {
    static func testing(
        directory: URL = URL(fileURLWithPath: NSTemporaryDirectory()),
        descriptor: ModelDescriptor,
        manifest: RuntimeManifest,
        tokenizer: any Tokenizer,
        embeddingService: EmbeddingService? = nil
    ) -> ModelBundle {
        ModelBundle(
            directory: directory,
            descriptor: descriptor,
            manifest: manifest,
            tokenizer: tokenizer,
            defaultComputeUnits: .cpuAndNeuralEngine,
            ropeTables: nil,
            embeddingService: embeddingService,
            visionArtifact: nil
        )
    }
}
