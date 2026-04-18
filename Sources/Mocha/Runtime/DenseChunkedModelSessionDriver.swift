import Accelerate
import CoreML
import CoreVideo
import CryptoKit
import Foundation

/// Session-local Core ML driver for dense four-way text chunks.
///
/// This is used by the Qwen/Bonsai chunked text lane. Unlike the Gemma SWA
/// path, every chunk owns a contiguous layer range with explicit full-context
/// K/V cache tensors and no prefill contract.
final class DenseChunkedModelSessionDriver: ChunkedTextSessionDriving {
    private final class MutableFeatureProvider: MLFeatureProvider {
        private var storage: [String: MLFeatureValue]

        init(storage: [String: MLFeatureValue]) {
            self.storage = storage
        }

        var featureNames: Set<String> {
            Set(storage.keys)
        }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            storage[featureName]
        }

        func set(_ featureName: String, value: MLFeatureValue) {
            storage[featureName] = value
        }
    }

    private struct BinaryRopeTable {
        let data: Data
        let rowWidth: Int

        init(url: URL, rowWidth: Int) throws {
            self.data = try Data(contentsOf: url, options: .mappedIfSafe)
            self.rowWidth = rowWidth
        }

        func copyRow(at position: Int, into destination: UnsafeMutableRawBufferPointer) {
            let rowBytes = rowWidth * MemoryLayout<UInt16>.stride
            let offset = position * rowBytes
            precondition(destination.count >= rowBytes)
            precondition(offset + rowBytes <= data.count)
            _ = data.withUnsafeBytes { raw in
                memcpy(destination.baseAddress!, raw.baseAddress!.advanced(by: offset), rowBytes)
            }
        }
    }

    struct TurboQuantPrefillProfile {
        let sampleTokenCount: Int
        let profiledHeadCount: Int
        let headDimension: Int
        let averageVectorNorm: Double
        let averageOutlierRatio: Double
        let maxOutlierRatio: Double
        let outlierThresholdMultiplier: Double
    }

    private let chunks: [MLModel]
    private var prefillChunks: [MLModel]?
    private let contextLength: Int
    private let embeddingService: EmbeddingService?

    private var _prefillSequenceLength: Int
    var prefillSequenceLength: Int { _prefillSequenceLength }

    private let hiddenIn: MLMultiArray
    private let hiddenIntermediates: [MLMultiArray]
    private let causalMask: MLMultiArray
    private let updateMask: MLMultiArray
    /// Memory-mapped RoPE tables (one row per position). Preserved on the
    /// driver so per-step decode / per-token prefill can memcpy directly into
    /// `cosDecode` / `sinDecode` (decode) or into per-sequence prefill tensors.
    private let cosTable: BinaryRopeTable
    private let sinTable: BinaryRopeTable
    private let ropeRowWidth: Int
    /// Stable single-row RoPE tensors used by every decode step. At 4k the
    /// old per-position `[MLMultiArray]` bank cost ~48 MB and allocated an
    /// `MLFeatureValue` per chunk per step; these arrays retire both.
    private let cosDecode: MLMultiArray
    private let sinDecode: MLMultiArray
    private let kCaches: [MLMultiArray]
    private let vCaches: [MLMultiArray]
    private let inputProviders: [MutableFeatureProvider]
    private let options: [MLPredictionOptions]
    private var diagnostics = RuntimeDiagnostics()

    private var compressedKCaches: [CompressedKVCache]?
    private var compressedVCaches: [CompressedKVCache]?
    private var turboQuantEnabled: Bool
    private var turboQuantKeyProfile: TurboQuantPrefillProfile?
    private var turboQuantValueProfile: TurboQuantPrefillProfile?

    /// Shared scratch buffers for TQ decode. Sized to one chunk's K/V shape.
    /// When TQ is enabled these replace per-chunk persistent K/V caches,
    /// saving (numChunks - 1) * cacheSize bytes of resident memory.
    private var tqScratchK: MLMultiArray?
    private var tqScratchV: MLMultiArray?
    private var tqPredictionOptions: [MLPredictionOptions]?

    /// Reusable flat `[Float]` buffers for `extractVectorsAtPosition` on the
    /// decode hot path. Sized once at TQ init to `layers * kvHeads * headDim`
    /// so the first step's resize is the only allocation; subsequent steps
    /// reuse the capacity. Holding them as stored properties keeps the Swift
    /// Array buffer alive across the decode() scope.
    private var tqKVectorScratch: [Float] = []
    private var tqVVectorScratch: [Float] = []

    /// When `true`, the KV cache is managed internally by Core ML via `MLState`.
    /// No K_in/V_in inputs or K_out/V_out outputs are needed; instead,
    /// `prediction(from:using:)` is called with per-chunk state objects.
    /// Stateful models accept a scalar `position` (int32) instead of `update_mask`.
    private var statefulMode: Bool
    /// Per-chunk `MLState` objects. Non-nil only when `statefulMode` is `true`.
    private var chunkStates: [MLState]?
    /// Cached state buffer names for each chunk model. Core ML has no native
    /// MLState clone/rollback, so shadow speculation copies buffers by name.
    private var stateBufferNamesByChunk: [[String]] = []
    /// Scalar position array for stateful scatter-based KV cache writes.
    /// Non-nil only when `statefulMode` is `true`.
    private var positionArray: MLMultiArray?

    // MARK: - Hybrid sliding-window / full-attention

    /// When `true`, the model uses hybrid attention: some layers have full
    /// context and others use a sliding window. The runtime provides
    /// `window_mask` and `window_position` inputs alongside the full-context
    /// `causal_mask` and `position`.
    private var hybridMode: Bool
    /// Sliding window size for window-attention layers. Non-nil when `hybridMode`.
    private var windowSize: Int?
    /// Window mask array ``(1, 1, 1, W)`` for window-attention layers.
    private var windowMask: MLMultiArray?
    /// Scalar window position array (= position % windowSize).
    private var windowPositionArray: MLMultiArray?

    /// Most recent decode position whose mask tensors were applied to
    /// `causalMask` / `updateMask`. `nil` after reset, forcing a full rebuild
    /// next step. When this equals `snapshot.position - 1`, drivers advance
    /// each mask with ≤2 pointer writes instead of O(contextLength).
    private var lastAppliedMaskPosition: Int? = nil
    /// Same semantics as `lastAppliedMaskPosition`, but scoped to the hybrid
    /// `windowMask` buffer which has its own independent length (`W`).
    private var lastAppliedWindowMaskPosition: Int? = nil

    /// Hot-path counters mirrored from `ChunkedModelSessionDriver`. Surfaced
    /// via `runtimeDiagnostics()` as `runtime.decode.*` notes so benchmarks
    /// can gate regressions on mask delta hit rate.
    private var decodeMaskDeltaHits: Int = 0
    private var decodeMaskRebuilds: Int = 0
    private var decodeWindowMaskDeltaHits: Int = 0
    private var decodeWindowMaskRebuilds: Int = 0

    /// Cached raw UInt16 pointer + length for every hot-path input tensor.
    /// Populated lazily once, after all MLMultiArrays have been allocated.
    /// Access is gated by `hotPathCacheInitialized` so the cost is paid on
    /// the first decode and never again. Each avoided `dataPointer` /
    /// `count` lookup is an Obj-C message send.
    private var causalMaskPointer: UnsafeMutablePointer<UInt16>!
    private var causalMaskLength: Int = 0
    private var updateMaskPointer: UnsafeMutablePointer<UInt16>!
    private var updateMaskLength: Int = 0
    private var cosDecodeRawPointer: UnsafeMutableRawPointer!
    private var cosDecodeRowBytes: Int = 0
    private var sinDecodeRawPointer: UnsafeMutableRawPointer!
    private var sinDecodeRowBytes: Int = 0
    private var hotPathCacheInitialized = false

    // MARK: - Speculative decoding (Medusa + verify)

    /// N=4 verify chunks that share MLState with the decode chunks.
    private var verifyChunks: [MLModel]?
    /// Per-verify-chunk input providers (reused across speculation rounds).
    private var verifyInputProviders: [MutableFeatureProvider]?
    /// Reusable hidden-state staging buffer for the first verify chunk.
    private var verifyInputHidden: MLMultiArray?
    /// Reusable verify staging tensors cached directly on the driver to avoid
    /// provider lookups and per-round allocations.
    private var verifyPositions: MLMultiArray?
    private var verifyCausalMask: MLMultiArray?
    private var verifyCos: MLMultiArray?
    private var verifySin: MLMultiArray?
    /// Per-verify-chunk output backings.
    private var verifyHiddenIntermediates: [MLMultiArray]?
    /// Per-verify-chunk prediction options.
    private var verifyOptions: [MLPredictionOptions]?
    /// Medusa model (3 draft heads).
    private var medusaModel: MLModel?
    /// Number of verify tokens per round (default 4).
    private var nVerify: Int
    /// Number of Medusa draft heads (default 3).
    private var medusaHeadCount: Int
    /// Most recent base decode position whose speculative verify mask has been
    /// applied. Used to incrementally extend the verify causal mask when decode
    /// positions move forward across speculative rounds.
    private var lastVerifyBasePosition: Int? = nil
    private var speculativeVerifyMaskDeltaHits: Int = 0
    private var speculativeVerifyMaskRebuilds: Int = 0

    struct SpeculativeShadowCommitPlan: Equatable {
        let emittedTokenCount: Int
        let consumedTokenCount: Int
        let draftedTokenCount: Int
        let acceptedDraftTokenCount: Int
    }

    private struct StatefulDecodeStepResult {
        let tokenID: Int32
        let finalHiddenStates: MLMultiArray
    }

    private struct SpeculativeVerificationResult {
        let draftTokenIDs: [Int32]
        let draftedTokenCount: Int
        let acceptedDraftTokenCount: Int
    }

    // MARK: - Pre-loaded models container

    /// Models loaded before `init` runs, either serially or concurrently via
    /// `DenseChunkedModelSessionDriver.load(bundle:)`. Passing this to the
    /// designated `init` skips the inline `loadModel` calls so the async factory
    /// can drive concurrent loading via `withThrowingTaskGroup`.
    private struct PreloadedModels {
        let decodeChunks: [MLModel]
        let prefillChunks: [MLModel]?
        let verifyChunks: [MLModel]?
        let medusaModel: MLModel?
    }

    enum LoadArtifactKind {
        case decodeChunk
        case prefillChunk
        case verifyChunk
        case medusa
    }

    private struct LoadPolicyCache: Codable {
        var formatVersion: Int = 2
        var artifacts: [String: Int]
    }

    private struct LoadPolicyFingerprint {
        let modelName: String
        let architecture: String
        let runtimeMode: String
        let contextLength: Int
        let slidingWindow: Int
        let hiddenSize: Int
        let numLayers: Int
        let perLayerDim: Int
        let statefulKV: Bool
        let monolithicModel: String
        let decodeChunks: [String]
        let prefillChunks: [String]
        let verifyChunks: [String]
        let medusaModel: String
        let tokenizerPath: String
        let visionModel: String
        let validationPromptSHA256: String
        let validationFirstToken: Int
        let chunkTopologySignature: String

        init(manifest: RuntimeManifest) {
            self.modelName = manifest.modelName
            self.architecture = manifest.architecture ?? "unknown"
            self.runtimeMode = manifest.runtimeMode.rawValue
            self.contextLength = manifest.contextLength
            self.slidingWindow = manifest.slidingWindow ?? 0
            self.hiddenSize = manifest.hiddenSize ?? 0
            self.numLayers = manifest.numLayers ?? 0
            self.perLayerDim = manifest.perLayerDim ?? 0
            self.statefulKV = manifest.statefulKV ?? false
            self.monolithicModel = manifest.monolithic?.model ?? ""
            self.decodeChunks = manifest.decode?.chunks ?? []
            self.prefillChunks = manifest.prefill?.chunks ?? []
            self.verifyChunks = manifest.speculative?.verifyChunks ?? []
            self.medusaModel = manifest.speculative?.medusaModel ?? ""
            self.tokenizerPath = manifest.tokenizer.path
            self.visionModel = manifest.vision?.model ?? ""
            self.validationPromptSHA256 = manifest.validation?.goldenPromptSHA256 ?? ""
            self.validationFirstToken = manifest.validation?.goldenFirstToken ?? -1
            if let topology = manifest.chunkTopology {
                self.chunkTopologySignature = topology.chunks.map {
                    "\($0.name):s=\($0.slidingLayers.map(String.init).joined(separator: ",")):g=\($0.globalLayers.map(String.init).joined(separator: ","))"
                }.joined(separator: "|")
            } else {
                self.chunkTopologySignature = ""
            }
        }

        var signature: String {
            [
                "model_name=\(modelName)",
                "architecture=\(architecture)",
                "runtime_mode=\(runtimeMode)",
                "context_length=\(contextLength)",
                "sliding_window=\(slidingWindow)",
                "hidden_size=\(hiddenSize)",
                "num_layers=\(numLayers)",
                "per_layer_dim=\(perLayerDim)",
                "stateful_kv=\(statefulKV)",
                "monolithic=\(monolithicModel)",
                "decode=\(decodeChunks.joined(separator: ","))",
                "prefill=\(prefillChunks.joined(separator: ","))",
                "verify=\(verifyChunks.joined(separator: ","))",
                "medusa=\(medusaModel)",
                "tokenizer=\(tokenizerPath)",
                "vision=\(visionModel)",
                "validation_prompt_sha256=\(validationPromptSHA256)",
                "validation_first_token=\(validationFirstToken)",
                "chunk_topology=\(chunkTopologySignature)",
            ].joined(separator: "\n")
        }
    }

    private static let loadPolicyLock = NSLock()

    // MARK: - Shared URL resolution (used by both serial init and async factory)

    private static func findModelURL(reference: String, in directory: URL) -> URL? {
        let direct = directory.appendingPathComponent(reference)
        if FileManager.default.fileExists(atPath: direct.path) { return direct }

        let baseName = direct.deletingPathExtension().lastPathComponent
        let compiled = directory.appendingPathComponent("\(baseName).mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) { return compiled }

        let package = directory.appendingPathComponent("\(baseName).mlpackage")
        if FileManager.default.fileExists(atPath: package.path) { return package }
        return nil
    }

    private static func loadModelURL(reference: String, in directory: URL, configuration: MLModelConfiguration) throws -> MLModel {
        guard let url = findModelURL(reference: reference, in: directory) else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }
        return try MLModel(contentsOf: url, configuration: configuration)
    }

    private static func loadPolicyCacheDirectory() -> URL {
        let root = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return root.appendingPathComponent("MochaLoadPolicy", isDirectory: true)
    }

    private static func loadPolicyLegacyCacheKey(for directory: URL) -> String {
        let path = directory.standardizedFileURL.resolvingSymlinksInPath().path
        let digest = SHA256.hash(data: Data(path.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func loadPolicyStableCacheKey(
        for directory: URL,
        manifest: RuntimeManifest?
    ) -> String? {
        let resolvedManifest: RuntimeManifest
        if let manifest {
            resolvedManifest = manifest
        } else if let loadedManifest = try? RuntimeManifest.load(from: directory) {
            resolvedManifest = loadedManifest
        } else {
            return nil
        }

        let fingerprint = LoadPolicyFingerprint(manifest: resolvedManifest)
        let digest = SHA256.hash(data: Data(fingerprint.signature.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func loadPolicyLegacyCacheURL(in directory: URL) -> URL {
        let cacheDirectory = loadPolicyCacheDirectory()
        try? FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        let cacheKey = loadPolicyLegacyCacheKey(for: directory)
        return cacheDirectory.appendingPathComponent("\(cacheKey).json")
    }

    static func loadPolicyCacheURL(
        in directory: URL,
        manifest: RuntimeManifest? = nil
    ) -> URL {
        let cacheDirectory = loadPolicyCacheDirectory()
        try? FileManager.default.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        let cacheKey = loadPolicyStableCacheKey(for: directory, manifest: manifest)
            ?? loadPolicyLegacyCacheKey(for: directory)
        return cacheDirectory.appendingPathComponent("\(cacheKey).json")
    }

    static func cachedComputeUnits(
        reference: String,
        in directory: URL,
        manifest: RuntimeManifest? = nil
    ) -> MLComputeUnits? {
        loadPolicyLock.lock()
        defer { loadPolicyLock.unlock() }

        let primaryURL = loadPolicyCacheURL(in: directory, manifest: manifest)
        let legacyURL = loadPolicyLegacyCacheURL(in: directory)
        for url in [primaryURL, legacyURL] {
            guard
                let data = try? Data(contentsOf: url),
                let cache = try? JSONDecoder().decode(LoadPolicyCache.self, from: data),
                let rawValue = cache.artifacts[reference],
                let computeUnits = MLComputeUnits(rawValue: rawValue)
            else {
                continue
            }

            if url != primaryURL {
                var promoted = cache
                promoted.artifacts[reference] = computeUnits.rawValue
                if let encoded = try? JSONEncoder().encode(promoted) {
                    try? encoded.write(to: primaryURL, options: .atomic)
                }
            }
            return computeUnits
        }
        return nil
    }

    static func persistComputeUnits(
        _ computeUnits: MLComputeUnits,
        for reference: String,
        in directory: URL,
        manifest: RuntimeManifest? = nil
    ) {
        loadPolicyLock.lock()
        defer { loadPolicyLock.unlock() }

        let url = loadPolicyCacheURL(in: directory, manifest: manifest)
        var cache: LoadPolicyCache
        if
            let data = try? Data(contentsOf: url),
            let decoded = try? JSONDecoder().decode(LoadPolicyCache.self, from: data)
        {
            cache = decoded
        } else {
            cache = LoadPolicyCache(artifacts: [:])
        }
        cache.artifacts[reference] = computeUnits.rawValue
        guard let encoded = try? JSONEncoder().encode(cache) else {
            return
        }
        try? encoded.write(to: url, options: .atomic)
        let legacyURL = loadPolicyLegacyCacheURL(in: directory)
        if legacyURL != url {
            try? FileManager.default.removeItem(at: legacyURL)
        }
    }

    static func removeCachedComputeUnits(
        reference: String,
        in directory: URL,
        manifest: RuntimeManifest? = nil
    ) {
        loadPolicyLock.lock()
        defer { loadPolicyLock.unlock() }

        let urls = [loadPolicyCacheURL(in: directory, manifest: manifest), loadPolicyLegacyCacheURL(in: directory)]
        for url in urls {
            guard
                let data = try? Data(contentsOf: url),
                var cache = try? JSONDecoder().decode(LoadPolicyCache.self, from: data)
            else {
                continue
            }
            cache.artifacts.removeValue(forKey: reference)
            if cache.artifacts.isEmpty {
                try? FileManager.default.removeItem(at: url)
                continue
            }
            guard let encoded = try? JSONEncoder().encode(cache) else {
                continue
            }
            try? encoded.write(to: url, options: .atomic)
        }
    }

    static func fallbackComputeUnitsForLoadFailure(
        architecture: String,
        runtimeMode: RuntimeManifest.RuntimeMode,
        statefulKV: Bool,
        artifactKind: LoadArtifactKind,
        attemptedComputeUnits: MLComputeUnits
    ) -> MLComputeUnits? {
        guard attemptedComputeUnits == .cpuAndNeuralEngine else {
            return nil
        }
        guard runtimeMode == .chunkedText, statefulKV, architecture.hasPrefix("lfm2") else {
            return nil
        }
        guard artifactKind == .decodeChunk else {
            return nil
        }
        return .cpuAndGPU
    }

    private static func makeModelConfiguration(computeUnits: MLComputeUnits) -> MLModelConfiguration {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return configuration
    }

    private static func loadModelWithPolicy(
        reference: String,
        label: String,
        artifactKind: LoadArtifactKind,
        bundle: ModelBundle,
        log: (String) -> Void
    ) throws -> MLModel {
        let primaryUnits = bundle.defaultComputeUnits
        let cachedUnits = cachedComputeUnits(
            reference: reference,
            in: bundle.directory,
            manifest: bundle.manifest
        )

        if let cachedUnits, cachedUnits != primaryUnits {
            do {
                let model = try loadModelURL(
                    reference: reference,
                    in: bundle.directory,
                    configuration: makeModelConfiguration(computeUnits: cachedUnits)
                )
                persistComputeUnits(cachedUnits, for: reference, in: bundle.directory, manifest: bundle.manifest)
                log("loaded label=\(label) using cached compute_units=\(String(describing: cachedUnits))")
                return model
            } catch {
                log(
                    "cached load failed label=\(label) compute_units=\(String(describing: cachedUnits)) error=\(error.localizedDescription)"
                )
                removeCachedComputeUnits(reference: reference, in: bundle.directory, manifest: bundle.manifest)
            }
        }
        do {
            let model = try loadModelURL(
                reference: reference,
                in: bundle.directory,
                configuration: makeModelConfiguration(computeUnits: primaryUnits)
            )
            persistComputeUnits(primaryUnits, for: reference, in: bundle.directory, manifest: bundle.manifest)
            return model
        } catch {
            guard let fallbackUnits = fallbackComputeUnitsForLoadFailure(
                architecture: bundle.descriptor.architecture,
                runtimeMode: bundle.runtimeMode,
                statefulKV: bundle.manifest.statefulKV == true,
                artifactKind: artifactKind,
                attemptedComputeUnits: primaryUnits
            ) else {
                throw error
            }
            log(
                "load failed label=\(label) compute_units=\(String(describing: primaryUnits)) error=\(error.localizedDescription)"
            )
            log("retrying label=\(label) compute_units=\(String(describing: fallbackUnits))")
            let model = try loadModelURL(
                reference: reference,
                in: bundle.directory,
                configuration: makeModelConfiguration(computeUnits: fallbackUnits)
            )
            persistComputeUnits(fallbackUnits, for: reference, in: bundle.directory, manifest: bundle.manifest)
            log("loaded label=\(label) with fallback compute_units=\(String(describing: fallbackUnits))")
            return model
        }
    }

    // MARK: - Async concurrent factory

    /// Load all chunk artifacts concurrently, then construct the driver.
    ///
    /// `MLModel(contentsOf:configuration:)` is safe to call from multiple threads
    /// simultaneously. Graph parsing and weight loading run in parallel on CPU;
    /// only the ANE kernel-compile backend internally serialises. In practice this
    /// yields ~20-30% wall-time reduction for bundles with 4+ chunks because CPU
    /// graph-parsing is the dominant cost on the first cold load.
    static func load(bundle: ModelBundle) async throws -> DenseChunkedModelSessionDriver {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [DenseChunkedModelSessionDriver.load] +%.2fs %@", elapsed, message))
        }

        let useConcurrentLoad = shouldUseConcurrentModelLoad(
            architecture: bundle.descriptor.architecture,
            runtimeMode: bundle.runtimeMode,
            statefulKV: bundle.manifest.statefulKV == true
        )
        log(
            "begin architecture=\(bundle.descriptor.architecture) runtime_mode=\(bundle.runtimeMode.rawValue) concurrent=\(useConcurrentLoad)"
        )
        let preloaded = useConcurrentLoad
            ? try await Self.concurrentLoadModels(bundle: bundle)
            : try Self.serialLoadModels(bundle: bundle)
        log("models loaded")
        return try DenseChunkedModelSessionDriver(bundle: bundle, preloaded: preloaded)
    }

    static func shouldUseConcurrentModelLoad(
        architecture: String,
        runtimeMode: RuntimeManifest.RuntimeMode,
        statefulKV: Bool
    ) -> Bool {
        if runtimeMode == .chunkedText, statefulKV, architecture.hasPrefix("lfm2") {
            return false
        }
        return true
    }

    private static func concurrentLoadModels(bundle: ModelBundle) async throws -> PreloadedModels {
        let decodeChunkNames = bundle.manifest.decode?.chunks ?? []
        guard decodeChunkNames.count == 4 else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        let isStateful = bundle.manifest.statefulKV == true

        // Determine which chunk lists to load so we can fire all requests at once.
        let prefillChunkNames: [String]?
        if !isStateful {
            let names = bundle.manifest.prefill?.chunks ?? []
            prefillChunkNames = names.count == 4 ? names : nil
        } else {
            prefillChunkNames = nil
        }

        let verifyChunkNames: [String]?
        let medusaModelName: String?
        if isStateful, let specConfig = bundle.manifest.speculative {
            verifyChunkNames = specConfig.verifyChunks
            medusaModelName = specConfig.medusaModel
        } else {
            verifyChunkNames = nil
            medusaModelName = nil
        }

        // Build a flat list of (tag, reference) pairs so one TaskGroup fires all loads.
        // TaggedModel is @unchecked Sendable because MLModel may not conform to Sendable
        // in all SDK versions. The struct is only produced inside tasks and consumed
        // after the group completes — access is strictly sequential.
        enum LoadTag: Sendable {
            case decode(Int)
            case prefill(Int)
            case verify(Int)
            case medusa
        }
        struct TaggedModel: @unchecked Sendable {
            let tag: LoadTag
            let model: MLModel
        }

        let loaded: [TaggedModel] = try await withThrowingTaskGroup(of: TaggedModel.self) { group in
            for (i, name) in decodeChunkNames.enumerated() {
                group.addTask {
                    print("[Mocha] [DenseChunkedModelSessionDriver.load] loading decode chunk\(i + 1) ref=\(name)")
                    let model = try Self.loadModelWithPolicy(
                        reference: name,
                        label: "decode chunk\(i + 1)",
                        artifactKind: .decodeChunk,
                        bundle: bundle,
                        log: { print("[Mocha] [DenseChunkedModelSessionDriver.load] \($0)") }
                    )
                    print("[Mocha] [DenseChunkedModelSessionDriver.load] loaded decode chunk\(i + 1) ref=\(name)")
                    return TaggedModel(tag: .decode(i), model: model)
                }
            }
            if let prefillNames = prefillChunkNames {
                for (i, name) in prefillNames.enumerated() {
                    group.addTask {
                        print("[Mocha] [DenseChunkedModelSessionDriver.load] loading prefill chunk\(i + 1) ref=\(name)")
                        let model = try Self.loadModelWithPolicy(
                            reference: name,
                            label: "prefill chunk\(i + 1)",
                            artifactKind: .prefillChunk,
                            bundle: bundle,
                            log: { print("[Mocha] [DenseChunkedModelSessionDriver.load] \($0)") }
                        )
                        print("[Mocha] [DenseChunkedModelSessionDriver.load] loaded prefill chunk\(i + 1) ref=\(name)")
                        return TaggedModel(tag: .prefill(i), model: model)
                    }
                }
            }
            if let verifyNames = verifyChunkNames {
                for (i, name) in verifyNames.enumerated() {
                    group.addTask {
                        print("[Mocha] [DenseChunkedModelSessionDriver.load] loading verify chunk\(i + 1) ref=\(name)")
                        let model = try Self.loadModelWithPolicy(
                            reference: name,
                            label: "verify chunk\(i + 1)",
                            artifactKind: .verifyChunk,
                            bundle: bundle,
                            log: { print("[Mocha] [DenseChunkedModelSessionDriver.load] \($0)") }
                        )
                        print("[Mocha] [DenseChunkedModelSessionDriver.load] loaded verify chunk\(i + 1) ref=\(name)")
                        return TaggedModel(tag: .verify(i), model: model)
                    }
                }
            }
            if let medusaName = medusaModelName {
                group.addTask {
                    print("[Mocha] [DenseChunkedModelSessionDriver.load] loading medusa ref=\(medusaName)")
                    let model = try Self.loadModelWithPolicy(
                        reference: medusaName,
                        label: "medusa",
                        artifactKind: .medusa,
                        bundle: bundle,
                        log: { print("[Mocha] [DenseChunkedModelSessionDriver.load] \($0)") }
                    )
                    print("[Mocha] [DenseChunkedModelSessionDriver.load] loaded medusa ref=\(medusaName)")
                    return TaggedModel(tag: .medusa, model: model)
                }
            }

            var results: [TaggedModel] = []
            for try await item in group {
                results.append(item)
            }
            return results
        }

        // Reassemble ordered arrays from the unordered task-group output.
        var decodeArr = Array<MLModel?>(repeating: nil, count: decodeChunkNames.count)
        var prefillArr: [MLModel?]? = prefillChunkNames.map { Array<MLModel?>(repeating: nil, count: $0.count) }
        var verifyArr: [MLModel?]? = verifyChunkNames.map { Array<MLModel?>(repeating: nil, count: $0.count) }
        var medusaResult: MLModel?

        for item in loaded {
            switch item.tag {
            case .decode(let i):
                decodeArr[i] = item.model
            case .prefill(let i):
                if prefillArr != nil { prefillArr![i] = item.model }
            case .verify(let i):
                if verifyArr != nil { verifyArr![i] = item.model }
            case .medusa:
                medusaResult = item.model
            }
        }

        let decodeChunks = decodeArr.compactMap { $0 }
        let prefillChunks: [MLModel]? = prefillArr.map { $0.compactMap { $0 } }
        let verifyChunks: [MLModel]? = verifyArr.map { $0.compactMap { $0 } }

        return PreloadedModels(
            decodeChunks: decodeChunks,
            prefillChunks: prefillChunks,
            verifyChunks: verifyChunks,
            medusaModel: medusaResult
        )
    }

    private static func serialLoadModels(bundle: ModelBundle) throws -> PreloadedModels {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [DenseChunkedModelSessionDriver.load] +%.2fs %@", elapsed, message))
        }

        let decodeChunkNames = bundle.manifest.decode?.chunks ?? []
        guard decodeChunkNames.count == 4 else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        let isStateful = bundle.manifest.statefulKV == true

        let prefillChunkNames: [String]?
        if !isStateful {
            let names = bundle.manifest.prefill?.chunks ?? []
            prefillChunkNames = names.count == 4 ? names : nil
        } else {
            prefillChunkNames = nil
        }

        let verifyChunkNames: [String]?
        let medusaModelName: String?
        if isStateful, let specConfig = bundle.manifest.speculative {
            verifyChunkNames = specConfig.verifyChunks
            medusaModelName = specConfig.medusaModel
        } else {
            verifyChunkNames = nil
            medusaModelName = nil
        }

        func loadModel(reference: String, label: String, artifactKind: LoadArtifactKind) throws -> MLModel {
            try Self.loadModelWithPolicy(
                reference: reference,
                label: label,
                artifactKind: artifactKind,
                bundle: bundle,
                log: log
            )
        }

        var decodeChunks: [MLModel] = []
        decodeChunks.reserveCapacity(decodeChunkNames.count)
        for (index, name) in decodeChunkNames.enumerated() {
            log("loading decode chunk\(index + 1) ref=\(name)")
            decodeChunks.append(
                try loadModel(
                    reference: name,
                    label: "decode chunk\(index + 1)",
                    artifactKind: .decodeChunk
                )
            )
            log("loaded decode chunk\(index + 1) ref=\(name)")
        }

        let prefillChunks = try prefillChunkNames?.enumerated().map { index, name in
            log("loading prefill chunk\(index + 1) ref=\(name)")
            let model = try loadModel(
                reference: name,
                label: "prefill chunk\(index + 1)",
                artifactKind: .prefillChunk
            )
            log("loaded prefill chunk\(index + 1) ref=\(name)")
            return model
        }

        let verifyChunks = try verifyChunkNames?.enumerated().map { index, name in
            log("loading verify chunk\(index + 1) ref=\(name)")
            let model = try loadModel(
                reference: name,
                label: "verify chunk\(index + 1)",
                artifactKind: .verifyChunk
            )
            log("loaded verify chunk\(index + 1) ref=\(name)")
            return model
        }

        let medusaModel: MLModel?
        if let medusaModelName {
            log("loading medusa ref=\(medusaModelName)")
            medusaModel = try loadModel(
                reference: medusaModelName,
                label: "medusa",
                artifactKind: .medusa
            )
            log("loaded medusa ref=\(medusaModelName)")
        } else {
            medusaModel = nil
        }

        return PreloadedModels(
            decodeChunks: decodeChunks,
            prefillChunks: prefillChunks,
            verifyChunks: verifyChunks,
            medusaModel: medusaModel
        )
    }

    // MARK: - Designated init

    /// Designated init. Pass `preloaded` from the async factory to skip inline
    /// serial model loads; omit (or pass `nil`) to load serially (used in tests
    /// and any context where an async call is not available).
    private init(bundle: ModelBundle, preloaded: PreloadedModels? = nil) throws {
        self.prefillChunks = nil
        self._prefillSequenceLength = 0
        self.turboQuantEnabled = false
        self.compressedKCaches = nil
        self.compressedVCaches = nil
        self.turboQuantKeyProfile = nil
        self.turboQuantValueProfile = nil
        self.tqScratchK = nil
        self.tqScratchV = nil
        self.tqPredictionOptions = nil
        self.statefulMode = false
        self.chunkStates = nil
        self.positionArray = nil
        self.hybridMode = false
        self.windowSize = nil
        self.windowMask = nil
        self.windowPositionArray = nil
        self.verifyChunks = nil
        self.verifyInputProviders = nil
        self.verifyInputHidden = nil
        self.verifyPositions = nil
        self.verifyCausalMask = nil
        self.verifyCos = nil
        self.verifySin = nil
        self.verifyHiddenIntermediates = nil
        self.verifyOptions = nil
        self.medusaModel = nil
        self.nVerify = 4
        self.medusaHeadCount = 3

        let decodeChunkNames = bundle.manifest.decode?.chunks ?? []
        guard decodeChunkNames.count == 4 else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        let directory = bundle.directory

        // If preloaded models were supplied (async factory path), use them directly.
        // Otherwise fall back to the serial load path for backward compatibility.
        func findModelURL(_ reference: String) -> URL? {
            Self.findModelURL(reference: reference, in: directory)
        }

        func loadModel(reference: String, label: String, artifactKind: LoadArtifactKind) throws -> MLModel {
            try Self.loadModelWithPolicy(
                reference: reference,
                label: label,
                artifactKind: artifactKind,
                bundle: bundle,
                log: { _ in }
            )
        }

        func validateDecodeTokenStep(_ model: MLModel, label: String) throws {
            guard
                let constraint = model.modelDescription.inputDescriptionsByName["hidden_states"]?.multiArrayConstraint,
                constraint.shape.count >= 3,
                constraint.shape[1].intValue == 1
            else {
                throw MochaRuntimeError.invalidModelDescription("\(label).hidden_states[1]")
            }
        }

        func requiredShape(model: MLModel, input name: String) throws -> [NSNumber] {
            guard let constraint = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint else {
                throw MochaRuntimeError.chunkedModelsNotFound
            }
            return constraint.shape
        }

        func makeArray(model: MLModel, input name: String) throws -> MLMultiArray {
            guard let constraint = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint else {
                throw MochaRuntimeError.chunkedModelsNotFound
            }
            return try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
        }

        func makeOutputBacking(model: MLModel, featureName: String, fallbackShape: [NSNumber]) throws -> MLMultiArray {
            if let constraint = model.modelDescription.outputDescriptionsByName[featureName]?.multiArrayConstraint {
                return try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            }
            return try MLMultiArray(shape: fallbackShape, dataType: .float16)
        }

        /// Create an IOSurface-backed MLMultiArray for zero-copy ANE transfer.
        /// Falls back to standard allocation if IOSurface creation fails.
        ///
        /// `MLMultiArray(pixelBuffer:shape:)` requires the pixel buffer's width
        /// to equal the last dimension of the shape. The height is the product
        /// of all remaining dimensions.
        func makeIOSurfaceArray(shape: [NSNumber], dataType: MLMultiArrayDataType) throws -> MLMultiArray {
            let totalElements = shape.reduce(1) { $0 * $1.intValue }
            guard totalElements > 0, shape.count >= 2 else {
                return try MLMultiArray(shape: shape, dataType: dataType)
            }

            // width must equal shape's last dimension; height = product of the rest.
            let width = shape[shape.count - 1].intValue
            let height = totalElements / width

            var pixelBuffer: CVPixelBuffer?
            let status = CVPixelBufferCreate(
                kCFAllocatorDefault,
                width, height,
                kCVPixelFormatType_OneComponent16Half,
                [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                 kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary,
                &pixelBuffer
            )
            guard status == kCVReturnSuccess, let pb = pixelBuffer else {
                // Fallback to standard allocation if IOSurface fails
                return try MLMultiArray(shape: shape, dataType: dataType)
            }
            return try MLMultiArray(pixelBuffer: pb, shape: shape)
        }

        /// IOSurface-backed output backing for large reused tensors.
        func makeIOSurfaceOutputBacking(model: MLModel, featureName: String, fallbackShape: [NSNumber]) throws -> MLMultiArray {
            if let constraint = model.modelDescription.outputDescriptionsByName[featureName]?.multiArrayConstraint {
                return try makeIOSurfaceArray(shape: constraint.shape, dataType: constraint.dataType)
            }
            return try makeIOSurfaceArray(shape: fallbackShape, dataType: .float16)
        }

        let loadedChunks: [MLModel]
        if let preloaded {
            guard preloaded.decodeChunks.count == decodeChunkNames.count else {
                throw MochaRuntimeError.chunkedModelsNotFound
            }
            loadedChunks = preloaded.decodeChunks
        } else {
            loadedChunks = try decodeChunkNames.enumerated().map { index, name in
                try loadModel(
                    reference: name,
                    label: "decode chunk\(index + 1)",
                    artifactKind: .decodeChunk
                )
            }
        }
        self.chunks = loadedChunks
        self.contextLength = bundle.descriptor.contextLength
        self.embeddingService = bundle.embeddingService
        for (index, chunk) in loadedChunks.enumerated() {
            try validateDecodeTokenStep(chunk, label: "chunk\(index + 1)")
        }

        self.hiddenIn = try makeArray(model: loadedChunks[0], input: "hidden_states")
        self.causalMask = try makeArray(model: loadedChunks[0], input: "causal_mask")

        // Scatter-based stateful models use "position" instead of "update_mask".
        // Create updateMask only if the model expects it; otherwise allocate a
        // dummy so the stored property is satisfied.
        if let constraint = loadedChunks[0].modelDescription.inputDescriptionsByName["update_mask"]?.multiArrayConstraint {
            self.updateMask = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
        } else {
            self.updateMask = try MLMultiArray(shape: [1, 1, NSNumber(value: bundle.descriptor.contextLength), 1], dataType: .float16)
        }

        let cosShape = try requiredShape(model: loadedChunks[0], input: "cos")
        let rowWidth = cosShape.last?.intValue ?? 0
        guard rowWidth > 0,
              let rope = bundle.manifest.rope,
              let cosName = rope.fullCos,
              let sinName = rope.fullSin else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        let cosTable = try BinaryRopeTable(
            url: directory.appendingPathComponent(cosName),
            rowWidth: rowWidth
        )
        let sinTable = try BinaryRopeTable(
            url: directory.appendingPathComponent(sinName),
            rowWidth: rowWidth
        )
        self.cosTable = cosTable
        self.sinTable = sinTable
        self.ropeRowWidth = rowWidth

        // Single-row stable RoPE tensors — one memcpy per step refreshes them.
        self.cosDecode = try MLMultiArray(shape: cosShape, dataType: .float16)
        self.sinDecode = try MLMultiArray(shape: cosShape, dataType: .float16)
        memset(
            cosDecode.dataPointer,
            0,
            cosDecode.count * MemoryLayout<UInt16>.stride
        )
        memset(
            sinDecode.dataPointer,
            0,
            sinDecode.count * MemoryLayout<UInt16>.stride
        )

        // Detect stateful mode: manifest flag takes priority, otherwise probe the
        // first chunk's input description for the absence of "K_in".
        let isStateful = bundle.manifest.statefulKV == true
            || loadedChunks[0].modelDescription.inputDescriptionsByName["K_in"] == nil

        // Determine TQ mode early so the per-chunk loop can branch.
        // TurboQuant is mutually exclusive with stateful mode (stateful models
        // have no explicit K/V tensors to compress).
        let tqEnabled = !isStateful && bundle.manifest.turboQuant?.enabled == true

        var hiddenBuffers: [MLMultiArray] = []
        var nextHidden = hiddenIn
        var providers: [MutableFeatureProvider] = []
        var predictionOptions: [MLPredictionOptions] = []
        var kCacheArrays: [MLMultiArray] = []
        var vCacheArrays: [MLMultiArray] = []

        if isStateful {
            // --- Stateful path: Core ML manages KV cache internally via MLState ---
            self.statefulMode = true
            self.chunkStates = loadedChunks.map { $0.makeState() }
            self.stateBufferNamesByChunk = loadedChunks.map {
                Array($0.modelDescription.stateDescriptionsByName.keys).sorted()
            }

            // Scalar int32 array for scatter-based position index
            let posArray = try MLMultiArray(shape: [1], dataType: .int32)
            posArray[0] = 0
            self.positionArray = posArray

            // Detect hybrid mode: manifest carries window_size and full_attention_layers.
            // Also probe the first chunk for a "window_mask" input as a fallback.
            let isHybrid = bundle.manifest.hybridAttention != nil
                || loadedChunks[0].modelDescription.inputDescriptionsByName["window_mask"] != nil

            if isHybrid, let hybridConfig = bundle.manifest.hybridAttention {
                self.hybridMode = true
                self.windowSize = hybridConfig.windowSize

                let W = hybridConfig.windowSize
                let winMask = try MLMultiArray(
                    shape: [1, 1, 1, NSNumber(value: W)],
                    dataType: .float16
                )
                memset(winMask.dataPointer, 0, winMask.count * MemoryLayout<UInt16>.stride)
                self.windowMask = winMask

                let winPosArray = try MLMultiArray(shape: [1], dataType: .int32)
                winPosArray[0] = 0
                self.windowPositionArray = winPosArray
            }

            for (index, chunk) in loadedChunks.enumerated() {
                // Stateful models attach `MLState`, which appears to prevent
                // Core ML from writing directly into an IOSurface-backed
                // output (every resolve came back with `produced !== backing`
                // causing a fallback memcpy). Plain `makeOutputBacking`
                // output arrays get honored 1:1. Measured on
                // `bonsai-stateful-int4-gs16-ctx2048` — 360/360 fallbacks
                // before, 0/360 after.
                let hiddenOut = try makeOutputBacking(
                    model: chunk,
                    featureName: "hidden_states_out",
                    fallbackShape: hiddenIn.shape
                )
                hiddenBuffers.append(hiddenOut)

                // Input provider omits K_in/V_in — state handles KV cache.
                // Uses scalar `position` instead of `update_mask` for O(1) scatter writes.
                var storage: [String: MLFeatureValue] = [
                    "hidden_states": MLFeatureValue(multiArray: nextHidden),
                    "causal_mask": MLFeatureValue(multiArray: causalMask),
                    "position": MLFeatureValue(multiArray: posArray),
                    "cos": MLFeatureValue(multiArray: cosDecode),
                    "sin": MLFeatureValue(multiArray: sinDecode),
                ]

                // Some stateful bundles still declare `update_mask` on the
                // input schema even though KV writes are scatter-based. Bind
                // it opportunistically so the prediction call does not fail
                // with "Feature update_mask is required but not specified".
                if chunk.modelDescription.inputDescriptionsByName["update_mask"] != nil {
                    storage["update_mask"] = MLFeatureValue(multiArray: updateMask)
                }

                // Hybrid mode: add window_mask and window_position inputs.
                if let winMask = self.windowMask, let winPos = self.windowPositionArray {
                    storage["window_mask"] = MLFeatureValue(multiArray: winMask)
                    storage["window_position"] = MLFeatureValue(multiArray: winPos)
                }

                let provider = MutableFeatureProvider(storage: storage)
                providers.append(provider)

                // Output backings omit K_out/V_out — only back hidden_states_out.
                let chunkOptions = MLPredictionOptions()
                chunkOptions.outputBackings = [
                    "hidden_states_out": hiddenOut,
                ]
                predictionOptions.append(chunkOptions)

                if index < loadedChunks.count - 1 {
                    nextHidden = hiddenOut
                }
            }
        } else if tqEnabled {
            // --- TurboQuant path: shared scratch replaces per-chunk K/V caches ---
            // Allocate ONE shared scratch buffer pair, sized to any chunk's K/V shape
            // (all chunks share the same [layers, heads, ctx, dim] for K/V).
            let scratchK = try makeArray(model: loadedChunks[0], input: "K_in")
            let scratchV = try makeArray(model: loadedChunks[0], input: "V_in")
            memset(scratchK.dataPointer, 0, scratchK.count * MemoryLayout<UInt16>.stride)
            memset(scratchV.dataPointer, 0, scratchV.count * MemoryLayout<UInt16>.stride)
            self.tqScratchK = scratchK
            self.tqScratchV = scratchV

            // Pre-size decode-step vector scratch. Shape is [layers, heads,
            // ctx, dim] — `extractVectorsAtPosition` writes layers*heads*dim
            // floats. Sizing here means the first decode step does not need
            // to resize (the old code started each step with an empty
            // `[Float]` local, allocating fresh capacity every token).
            let scratchShape = scratchK.shape.map(\.intValue)
            if scratchShape.count == 4 {
                let vectorCount = scratchShape[0] * scratchShape[1] * scratchShape[3]
                self.tqKVectorScratch = [Float](repeating: 0, count: vectorCount)
                self.tqVVectorScratch = [Float](repeating: 0, count: vectorCount)
            }

            // Derive per-chunk layer geometry from the model input constraints
            // so we can build compressed caches without allocating per-chunk FP16 arrays.
            let numLayers = bundle.descriptor.numLayers
            let tqConfig = bundle.manifest.turboQuant!
            let keyBits = tqConfig.resolvedKeyBits ?? 4
            let valueBits = tqConfig.resolvedValueBits ?? 4
            let skipLayers = Set(tqConfig.skipLayers ?? [0, numLayers - 1])
            let keyStorageMode: CompressedKVCache.StorageMode
            if let keyOutlierBits = tqConfig.keyOutlierBits,
               let keyOutlierThreshold = tqConfig.keyOutlierThreshold
            {
                keyStorageMode = .mixed(
                    lowBits: keyBits,
                    outlierBits: keyOutlierBits,
                    threshold: keyOutlierThreshold,
                    maxOutlierRatio: tqConfig.keyMaxOutlierRatio ?? 0.20
                )
            } else {
                keyStorageMode = .uniform(bits: keyBits)
            }
            let valueStorageMode = CompressedKVCache.StorageMode.uniform(bits: valueBits)
            var compK = [CompressedKVCache]()
            var compV = [CompressedKVCache]()
            var layerStart = 0

            var tqOpts = [MLPredictionOptions]()

            for (index, chunk) in loadedChunks.enumerated() {
                // Query the K_in constraint to learn this chunk's layer geometry.
                let kShape = try requiredShape(model: chunk, input: "K_in")
                let chunkLayers = kShape[0].intValue
                let kvHeads = kShape[1].intValue
                let headDim = kShape[3].intValue

                let localSkip = Set((0..<chunkLayers).filter { skipLayers.contains($0 + layerStart) })
                compK.append(CompressedKVCache(
                    layerCount: chunkLayers, kvHeads: kvHeads,
                    contextLength: contextLength, headDim: headDim,
                    storageMode: keyStorageMode,
                    skipLayerIndices: localSkip
                ))
                compV.append(CompressedKVCache(
                    layerCount: chunkLayers, kvHeads: kvHeads,
                    contextLength: contextLength, headDim: headDim,
                    storageMode: valueStorageMode,
                    skipLayerIndices: localSkip
                ))
                layerStart += chunkLayers

                let hiddenOut = try makeIOSurfaceOutputBacking(
                    model: chunk,
                    featureName: "hidden_states_out",
                    fallbackShape: hiddenIn.shape
                )
                hiddenBuffers.append(hiddenOut)

                // Input providers reference the shared scratch; decode() will
                // fill them from compressed cache before each chunk's prediction.
                let provider = MutableFeatureProvider(storage: [
                    "hidden_states": MLFeatureValue(multiArray: nextHidden),
                    "causal_mask": MLFeatureValue(multiArray: causalMask),
                    "update_mask": MLFeatureValue(multiArray: updateMask),
                    "cos": MLFeatureValue(multiArray: cosDecode),
                    "sin": MLFeatureValue(multiArray: sinDecode),
                    "K_in": MLFeatureValue(multiArray: scratchK),
                    "V_in": MLFeatureValue(multiArray: scratchV),
                ])
                providers.append(provider)

                // TQ prediction options: K_out/V_out back to shared scratch,
                // hidden_states_out to per-chunk hidden buffer.
                let opts = MLPredictionOptions()
                opts.outputBackings = [
                    "hidden_states_out": hiddenOut,
                    "K_out": scratchK,
                    "V_out": scratchV,
                ]
                tqOpts.append(opts)

                // Non-TQ options left empty (unused when TQ is active).
                predictionOptions.append(MLPredictionOptions())

                if index < loadedChunks.count - 1 {
                    nextHidden = hiddenOut
                }
            }

            self.turboQuantEnabled = true
            self.compressedKCaches = compK
            self.compressedVCaches = compV
            self.tqPredictionOptions = tqOpts
            diagnostics.setNote("runtime.turbo_quant.enabled", value: "true")
            diagnostics.setNote("runtime.turbo_quant.key_bits", value: "\(keyBits)")
            diagnostics.setNote("runtime.turbo_quant.value_bits", value: "\(valueBits)")
            diagnostics.setNote(
                "runtime.turbo_quant.key_outlier_bits",
                value: tqConfig.keyOutlierBits.map(String.init) ?? "none"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.key_outlier_threshold",
                value: tqConfig.keyOutlierThreshold.map { String(describing: $0) } ?? "none"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.key_max_outlier_ratio",
                value: tqConfig.keyMaxOutlierRatio.map { String(describing: $0) } ?? "none"
            )
            let scratchBytes = (scratchK.count + scratchV.count) * MemoryLayout<UInt16>.stride
            diagnostics.setNote("runtime.turbo_quant.scratch_bytes", value: "\(scratchBytes)")
        } else {
            // --- Standard path: per-chunk persistent K/V caches ---
            // Use IOSurface-backed arrays for KV caches and hidden output backings
            // to enable zero-copy ANE transfer.
            for (index, chunk) in loadedChunks.enumerated() {
                // KV caches serve as both input (K_in/V_in) and output backing
                // (K_out/V_out), so IOSurface cannot be used — setting an
                // IOSurface-backed array as an input locks the pixel buffer,
                // preventing its reuse as an output backing.
                let kCache = try makeArray(model: chunk, input: "K_in")
                let vCache = try makeArray(model: chunk, input: "V_in")
                memset(kCache.dataPointer, 0, kCache.count * MemoryLayout<UInt16>.stride)
                memset(vCache.dataPointer, 0, vCache.count * MemoryLayout<UInt16>.stride)
                kCacheArrays.append(kCache)
                vCacheArrays.append(vCache)

                let hiddenOut = try makeIOSurfaceOutputBacking(
                    model: chunk,
                    featureName: "hidden_states_out",
                    fallbackShape: hiddenIn.shape
                )
                hiddenBuffers.append(hiddenOut)

                let provider = MutableFeatureProvider(storage: [
                    "hidden_states": MLFeatureValue(multiArray: nextHidden),
                    "causal_mask": MLFeatureValue(multiArray: causalMask),
                    "update_mask": MLFeatureValue(multiArray: updateMask),
                    "cos": MLFeatureValue(multiArray: cosDecode),
                    "sin": MLFeatureValue(multiArray: sinDecode),
                    "K_in": MLFeatureValue(multiArray: kCache),
                    "V_in": MLFeatureValue(multiArray: vCache),
                ])
                providers.append(provider)

                let chunkOptions = MLPredictionOptions()
                chunkOptions.outputBackings = [
                    "hidden_states_out": hiddenOut,
                    "K_out": kCache,
                    "V_out": vCache,
                ]
                predictionOptions.append(chunkOptions)

                if index < loadedChunks.count - 1 {
                    nextHidden = hiddenOut
                }
            }
        }

        self.hiddenIntermediates = hiddenBuffers
        self.inputProviders = providers
        self.options = predictionOptions
        self.kCaches = kCacheArrays
        self.vCaches = vCacheArrays

        // Stateful models have no K_out/V_out from prefill chunks, so skip loading them.
        if !isStateful {
            let prefillChunkNames = bundle.manifest.prefill?.chunks ?? []
            if prefillChunkNames.count == 4 {
                if let preloaded, let preloadedPrefill = preloaded.prefillChunks {
                    self.prefillChunks = preloadedPrefill
                } else {
                    self.prefillChunks = try prefillChunkNames.enumerated().map { index, name in
                        try loadModel(
                            reference: name,
                            label: "prefill chunk\(index + 1)",
                            artifactKind: .prefillChunk
                        )
                    }
                }
                self._prefillSequenceLength = bundle.manifest.prefill?.sequenceLength ?? 0
                if let firstPrefill = self.prefillChunks?.first,
                   let constraint = firstPrefill.modelDescription
                    .inputDescriptionsByName["hidden_states"]?.multiArrayConstraint,
                   constraint.shape.count >= 3,
                   constraint.shape[1].intValue != self._prefillSequenceLength {
                    throw MochaRuntimeError.invalidModelDescription("prefill.hidden_states[1]")
                }
            }
        }

        // Speculative decoding: load verify chunks + Medusa model (stateful only).
        if isStateful, let specConfig = bundle.manifest.speculative {
            self.nVerify = specConfig.nVerify
            self.medusaHeadCount = specConfig.medusaHeads

            let loadedVerify: [MLModel]
            let loadedMedusa: MLModel
            if let preloaded, let preloadedVerify = preloaded.verifyChunks, let preloadedMedusa = preloaded.medusaModel {
                loadedVerify = preloadedVerify
                loadedMedusa = preloadedMedusa
            } else {
                loadedVerify = try specConfig.verifyChunks.enumerated().map { index, name in
                    try loadModel(
                        reference: name,
                        label: "verify chunk\(index + 1)",
                        artifactKind: .verifyChunk
                    )
                }
                loadedMedusa = try loadModel(
                    reference: specConfig.medusaModel,
                    label: "medusa",
                    artifactKind: .medusa
                )
            }
            self.verifyChunks = loadedVerify

            // Medusa model
            self.medusaModel = loadedMedusa

            // Build verify input providers + output backings.
            // Verify chunks use the SAME chunkStates as decode chunks.
            let verifyHiddenShape = loadedVerify[0].modelDescription
                .outputDescriptionsByName["hidden_states_out"]?
                .multiArrayConstraint?.shape ?? [1, NSNumber(value: specConfig.nVerify), NSNumber(value: bundle.descriptor.hiddenSize)]
            var vProviders = [MutableFeatureProvider]()
            var vHiddens = [MLMultiArray]()
            var vOpts = [MLPredictionOptions]()
            let verifyInputHidden = try MLMultiArray(shape: verifyHiddenShape, dataType: .float16)
            self.verifyInputHidden = verifyInputHidden
            var vNextHidden = verifyInputHidden

            let positionsArray = try MLMultiArray(shape: [NSNumber(value: specConfig.nVerify)], dataType: .int32)
            let verifyCausalMask = try MLMultiArray(
                shape: [1, 1, NSNumber(value: specConfig.nVerify), NSNumber(value: bundle.descriptor.contextLength)],
                dataType: .float16
            )
            let verifyHeadDim = cosShape.last?.intValue ?? 0
            let verifyCos = try MLMultiArray(
                shape: [1, 1, NSNumber(value: specConfig.nVerify), NSNumber(value: verifyHeadDim)],
                dataType: .float16
            )
            let verifySin = try MLMultiArray(
                shape: [1, 1, NSNumber(value: specConfig.nVerify), NSNumber(value: verifyHeadDim)],
                dataType: .float16
            )
            self.verifyPositions = positionsArray
            self.verifyCausalMask = verifyCausalMask
            self.verifyCos = verifyCos
            self.verifySin = verifySin

            for (index, _) in loadedVerify.enumerated() {
                let hiddenOut = try MLMultiArray(shape: verifyHiddenShape, dataType: .float16)
                vHiddens.append(hiddenOut)

                let provider = MutableFeatureProvider(storage: [
                    "hidden_states": MLFeatureValue(multiArray: vNextHidden),
                    "causal_mask": MLFeatureValue(multiArray: verifyCausalMask),
                    "positions": MLFeatureValue(multiArray: positionsArray),
                    "cos": MLFeatureValue(multiArray: verifyCos),
                    "sin": MLFeatureValue(multiArray: verifySin),
                ])
                vProviders.append(provider)

                let opts = MLPredictionOptions()
                opts.outputBackings = ["hidden_states_out": hiddenOut]
                vOpts.append(opts)

                if index < loadedVerify.count - 1 {
                    vNextHidden = hiddenOut
                }
            }
            self.verifyInputProviders = vProviders
            self.verifyHiddenIntermediates = vHiddens
            self.verifyOptions = vOpts
        }

        diagnostics.setNote("runtime.contract.runtime_mode", value: bundle.runtimeMode.rawValue)
        diagnostics.setNote("runtime.contract.supports_dynamic_context", value: "false")
        diagnostics.setNote("runtime.contract.decode_step_tokens", value: "1")
        diagnostics.setNote("runtime.contract.context_length", value: "\(bundle.descriptor.contextLength)")
        diagnostics.setNote("runtime.contract.kv_cache_mode", value: statefulMode ? "stateful" : "explicit_io")
        diagnostics.setNote("runtime.contract.prefill_sequence_length", value: "\(prefillSequenceLength)")
        diagnostics.setNote("runtime.speculative.available", value: "\(hasSpeculative)")
        if hasSpeculative {
            diagnostics.setNote("runtime.speculative.n_verify", value: "\(nVerify)")
            diagnostics.setNote("runtime.speculative.medusa_heads", value: "\(medusaHeadCount)")
        }
    }

    var hasPrefill: Bool {
        !statefulMode && prefillChunks != nil
    }

    func runtimeDiagnostics() -> RuntimeDiagnostics {
        flushHotPathCounters()
        return diagnostics
    }

    private func flushHotPathCounters() {
        let maskSteps = decodeMaskDeltaHits + decodeMaskRebuilds
        guard maskSteps > 0 else { return }
        diagnostics.setNote("runtime.decode.mask_delta_hits", value: "\(decodeMaskDeltaHits)")
        diagnostics.setNote("runtime.decode.mask_rebuilds", value: "\(decodeMaskRebuilds)")
        if hasSpeculative {
            diagnostics.setNote(
                "runtime.speculative.verify_mask_delta_hits",
                value: "\(speculativeVerifyMaskDeltaHits)"
            )
            diagnostics.setNote(
                "runtime.speculative.verify_mask_rebuilds",
                value: "\(speculativeVerifyMaskRebuilds)"
            )
        }
        if hybridMode {
            diagnostics.setNote(
                "runtime.decode.window_mask_delta_hits",
                value: "\(decodeWindowMaskDeltaHits)"
            )
            diagnostics.setNote(
                "runtime.decode.window_mask_rebuilds",
                value: "\(decodeWindowMaskRebuilds)"
            )
        }
    }

    /// Populate the hot-path metadata cache on first decode. Called at the
    /// top of `decode(snapshot:workspace:)` once; subsequent calls take a
    /// plain field-load fast path. The cache is only safe to populate after
    /// `decode()` begins because in stateful mode `causalMask` may be a
    /// dummy allocation without meaningful contents.
    private func ensureHotPathCache() {
        guard !hotPathCacheInitialized else { return }
        causalMaskLength = causalMask.count
        causalMaskPointer = causalMask.dataPointer.bindMemory(
            to: UInt16.self, capacity: causalMaskLength
        )
        let updateShape = updateMask.shape
        updateMaskLength = updateShape.count >= 3 ? updateShape[2].intValue : updateMask.count
        updateMaskPointer = updateMask.dataPointer.bindMemory(
            to: UInt16.self, capacity: updateMaskLength
        )
        cosDecodeRowBytes = cosDecode.count * MemoryLayout<UInt16>.stride
        sinDecodeRowBytes = sinDecode.count * MemoryLayout<UInt16>.stride
        cosDecodeRawPointer = cosDecode.dataPointer
        sinDecodeRawPointer = sinDecode.dataPointer
        hotPathCacheInitialized = true
    }

    func reset() {
        turboQuantKeyProfile = nil
        turboQuantValueProfile = nil
        lastAppliedMaskPosition = nil
        lastAppliedWindowMaskPosition = nil
        decodeMaskDeltaHits = 0
        decodeMaskRebuilds = 0
        decodeWindowMaskDeltaHits = 0
        decodeWindowMaskRebuilds = 0
        lastVerifyBasePosition = nil
        speculativeVerifyMaskDeltaHits = 0
        speculativeVerifyMaskRebuilds = 0
        if statefulMode {
            // Re-create per-chunk state objects — a fresh MLState zeroes the KV cache.
            chunkStates = chunks.map { $0.makeState() }
        } else if turboQuantEnabled {
            // Compressed caches are the authoritative store; scratch is transient.
            if let k = tqScratchK { memset(k.dataPointer, 0, k.count * MemoryLayout<UInt16>.stride) }
            if let v = tqScratchV { memset(v.dataPointer, 0, v.count * MemoryLayout<UInt16>.stride) }
            compressedKCaches?.forEach { $0.reset() }
            compressedVCaches?.forEach { $0.reset() }
        } else {
            for cache in kCaches + vCaches {
                memset(cache.dataPointer, 0, cache.count * MemoryLayout<UInt16>.stride)
            }
        }
    }

    // MARK: - Warmup

    /// Run one throwaway prediction per decode chunk and per prefill chunk to
    /// force ANE kernel compilation. Inputs are the already-bound, zero-filled
    /// `MLMultiArray`s; no KV-cache writeback is performed so persistent state
    /// is left unchanged. A fresh set of `MLState` objects is used for the
    /// stateful path so the real chunk states are never touched.
    func warmupChunks(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {
        let prefillCount = (prefillChunks?.count ?? 0)
        let totalArtifacts = chunks.count + prefillCount
        var completed = 0

        // --- Decode chunks ---
        if statefulMode, chunkStates != nil {
            // Create a separate ephemeral set of states so the real per-session
            // MLState objects are untouched. The real `chunkStates` are not
            // passed to these throwaway predictions.
            let warmupStates = chunks.map { $0.makeState() }
            for (index, chunk) in chunks.enumerated() {
                let label = "chunk\(index + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
                _ = try chunk.prediction(from: inputProviders[index], using: warmupStates[index], options: options[index])
                completed += 1
            }
        } else if turboQuantEnabled, let tqOpts = tqPredictionOptions {
            for (index, chunk) in chunks.enumerated() {
                let label = "chunk\(index + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
                _ = try chunk.prediction(from: inputProviders[index], options: tqOpts[index])
                completed += 1
            }
        } else {
            for (index, chunk) in chunks.enumerated() {
                let label = "chunk\(index + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
                _ = try chunk.prediction(from: inputProviders[index], options: options[index])
                completed += 1
            }
        }

        // --- Prefill chunks (explicit-IO mode only; stateful has no prefill) ---
        if !statefulMode, let warmupPrefillChunks = prefillChunks {
            let N = _prefillSequenceLength
            let hiddenSize = hiddenIn.shape.last?.intValue ?? 0

            guard N > 0, hiddenSize > 0 else {
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: nil))
                return
            }

            // Build minimal zero-filled prefill inputs. Shape is [1, N, hiddenSize].
            let prefillHidden = try MLMultiArray(
                shape: [1, NSNumber(value: N), NSNumber(value: hiddenSize)],
                dataType: .float16
            )
            memset(prefillHidden.dataPointer, 0, prefillHidden.count * MemoryLayout<UInt16>.stride)

            let prefillCausal = try MLMultiArray(
                shape: [1, 1, NSNumber(value: N), NSNumber(value: N)],
                dataType: .float16
            )
            memset(prefillCausal.dataPointer, 0, prefillCausal.count * MemoryLayout<UInt16>.stride)

            let headDim = ropeRowWidth
            let prefillCos = try MLMultiArray(
                shape: [1, 1, NSNumber(value: N), NSNumber(value: headDim)],
                dataType: .float16
            )
            memset(prefillCos.dataPointer, 0, prefillCos.count * MemoryLayout<UInt16>.stride)
            let prefillSin = try MLMultiArray(
                shape: [1, 1, NSNumber(value: N), NSNumber(value: headDim)],
                dataType: .float16
            )
            memset(prefillSin.dataPointer, 0, prefillSin.count * MemoryLayout<UInt16>.stride)

            let lastMask = try MLMultiArray(
                shape: [1, NSNumber(value: N), 1],
                dataType: .float16
            )
            memset(lastMask.dataPointer, 0, lastMask.count * MemoryLayout<UInt16>.stride)

            var currentHidden = prefillHidden

            for (index, chunk) in warmupPrefillChunks.enumerated() {
                let label = "prefill_chunk\(index + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))

                var inputDict: [String: MLFeatureValue] = [
                    "hidden_states": MLFeatureValue(multiArray: currentHidden),
                    "causal_mask": MLFeatureValue(multiArray: prefillCausal),
                    "cos": MLFeatureValue(multiArray: prefillCos),
                    "sin": MLFeatureValue(multiArray: prefillSin),
                ]
                if index == warmupPrefillChunks.count - 1 {
                    inputDict["last_position_mask"] = MLFeatureValue(multiArray: lastMask)
                }

                let provider = MutableFeatureProvider(storage: inputDict)
                let output = try chunk.prediction(from: provider)

                // Advance hidden state chain without wiring KV writeback.
                if index < warmupPrefillChunks.count - 1,
                   let hiddenOut = output.featureValue(for: "hidden_states_out")?.multiArrayValue {
                    currentHidden = hiddenOut
                }

                completed += 1
            }
        }

        progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: nil))
    }

    func prefill(tokenCount: Int, workspace: PrefillWorkspace) throws -> Int32 {
        // Stateful models manage KV cache internally via MLState — there are no
        // K_out/V_out outputs to capture from prefill, so prefill is unsupported.
        if statefulMode {
            throw MochaRuntimeError.prefillNotAvailable
        }
        guard let prefillChunks else {
            throw MochaRuntimeError.prefillNotAvailable
        }

        reset()

        let N = _prefillSequenceLength
        let hiddenSize = hiddenIn.shape.last!.intValue

        let prefillHidden = try MLMultiArray(
            shape: [1, N as NSNumber, hiddenSize as NSNumber],
            dataType: .float16
        )
        updateUInt16Array(prefillHidden, from: workspace.hiddenStates)

        let prefillCausal = try MLMultiArray(
            shape: [1, 1, N as NSNumber, N as NSNumber],
            dataType: .float16
        )
        updateUInt16Array(prefillCausal, from: workspace.causalMask)

        let headDim = ropeRowWidth
        let prefillCos = try MLMultiArray(
            shape: [1, 1, N as NSNumber, headDim as NSNumber],
            dataType: .float16
        )
        let prefillSin = try MLMultiArray(
            shape: [1, 1, N as NSNumber, headDim as NSNumber],
            dataType: .float16
        )

        let cosPtr = prefillCos.dataPointer.bindMemory(
            to: UInt8.self,
            capacity: prefillCos.count * MemoryLayout<UInt16>.stride
        )
        let sinPtr = prefillSin.dataPointer.bindMemory(
            to: UInt8.self,
            capacity: prefillSin.count * MemoryLayout<UInt16>.stride
        )
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        for pos in 0..<min(tokenCount, N) {
            let cosDst = UnsafeMutableRawBufferPointer(
                start: cosPtr.advanced(by: pos * rowBytes),
                count: rowBytes
            )
            let sinDst = UnsafeMutableRawBufferPointer(
                start: sinPtr.advanced(by: pos * rowBytes),
                count: rowBytes
            )
            cosTable.copyRow(at: pos, into: cosDst)
            sinTable.copyRow(at: pos, into: sinDst)
        }

        let lastMask = try MLMultiArray(
            shape: [1, N as NSNumber, 1],
            dataType: .float16
        )
        memset(lastMask.dataPointer, 0, lastMask.count * MemoryLayout<UInt16>.stride)
        updateUInt16Array(lastMask, from: workspace.lastPositionMask)

        var currentHidden = prefillHidden
        var lastOutput: MLFeatureProvider?

        for (index, chunk) in prefillChunks.enumerated() {
            let output = try measureChunk(stage: .prefill, artifact: "prefill_chunk\(index + 1)") {
                var inputDict: [String: MLFeatureValue] = [
                    "hidden_states": MLFeatureValue(multiArray: currentHidden),
                    "causal_mask": MLFeatureValue(multiArray: prefillCausal),
                    "cos": MLFeatureValue(multiArray: prefillCos),
                    "sin": MLFeatureValue(multiArray: prefillSin),
                ]
                if index == prefillChunks.count - 1 {
                    inputDict["last_position_mask"] = MLFeatureValue(multiArray: lastMask)
                }

                let provider = MutableFeatureProvider(storage: inputDict)
                let output = try chunk.prediction(from: provider)

                let kOut = output.featureValue(for: "K_out")!.multiArrayValue!
                let vOut = output.featureValue(for: "V_out")!.multiArrayValue!

                let layerCount = kOut.shape[0].intValue
                let kvHeads = kOut.shape[1].intValue
                let headDimOut = kOut.shape[3].intValue

                if turboQuantEnabled,
                   let compK = compressedKCaches, let compV = compressedVCaches
                {
                    // Compress prefill KV output directly into TQ caches.
                    let keyProfile = Self.compressKVFromPrefill(
                        source: kOut, into: compK[index],
                        tokenCount: tokenCount, layerCount: layerCount,
                        kvHeads: kvHeads, contextLength: contextLength,
                        headDim: headDimOut
                    )
                    turboQuantKeyProfile = Self.mergeTurboQuantProfiles(
                        turboQuantKeyProfile,
                        with: keyProfile
                    )

                    let valueProfile = Self.compressKVFromPrefill(
                        source: vOut, into: compV[index],
                        tokenCount: tokenCount, layerCount: layerCount,
                        kvHeads: kvHeads, contextLength: contextLength,
                        headDim: headDimOut
                    )
                    turboQuantValueProfile = Self.mergeTurboQuantProfiles(
                        turboQuantValueProfile,
                        with: valueProfile
                    )
                } else {
                    Self.writeKVFromPrefill(
                        source: kOut,
                        destination: kCaches[index],
                        tokenCount: tokenCount,
                        layerCount: layerCount,
                        kvHeads: kvHeads,
                        contextLength: contextLength,
                        headDim: headDimOut
                    )
                    Self.writeKVFromPrefill(
                        source: vOut,
                        destination: vCaches[index],
                        tokenCount: tokenCount,
                        layerCount: layerCount,
                        kvHeads: kvHeads,
                        contextLength: contextLength,
                        headDim: headDimOut
                    )
                }
                return output
            }
            lastOutput = output
            if index < prefillChunks.count - 1 {
                currentHidden = output.featureValue(for: "hidden_states_out")!.multiArrayValue!
            }
        }

        if turboQuantEnabled {
            // Explicitly freeze the outlier mask on every head so later
            // decode steps never fall into the per-vector auto-freeze
            // branch. Heads that already took `prepareMixedLayouts` above
            // are no-ops.
            var fallbackHeadCount = 0
            compressedKCaches?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
            compressedVCaches?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
            diagnostics.setNote(
                "runtime.turbo_quant.outlier_mask.frozen",
                value: "true"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.outlier_mask.fallback_heads",
                value: "\(fallbackHeadCount)"
            )
            updateTurboQuantDiagnostics()
        }
        return Int32(lastOutput!.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
    }

    func decode(snapshot: DecodeWorkspace.Snapshot, workspace: DecodeWorkspace) throws -> Int32 {
        prepareDecodeInputs(snapshot: snapshot, workspace: workspace)

        if statefulMode {
            return try decodeStatefulStep(position: snapshot.position).tokenID
        }

        if turboQuantEnabled,
           let compK = compressedKCaches, let compV = compressedVCaches,
           let scratchK = tqScratchK, let scratchV = tqScratchV,
           let tqOpts = tqPredictionOptions
        {
            // --- TurboQuant path: compressed cache is authoritative storage ---
            // The shared scratch buffers are filled per-chunk, used for one
            // prediction, then the new token is compressed back. Between chunks
            // the scratch contents are overwritten — no persistent FP16 state.
            //
            // Reuse the driver-scoped vector scratch instead of allocating
            // `[Float]` locals each step; `extractVectorsAtPosition` will
            // only resize on a shape mismatch (should never happen at steady
            // state because shapes are fixed).
            for index in chunks.indices {
                // 1. Fill shared scratch from this chunk's compressed cache.
                dequantizeCompressedCache(compK[index], into: scratchK, tokenCount: snapshot.position)
                dequantizeCompressedCache(compV[index], into: scratchV, tokenCount: snapshot.position)

                // cos/sin are already bound to `cosDecode`/`sinDecode` at
                // init and refreshed by `applyDecodeRope` above.

                // 3. Run prediction. Output backings direct K_out/V_out back
                //    to the shared scratch so Core ML writes in-place.
                let token: Int32? = try measureChunk(stage: .decode, artifact: "chunk\(index + 1)") {
                    let output = try chunks[index].prediction(
                        from: inputProviders[index], options: tqOpts[index]
                    )
                    _ = resolveOutputArray(output, "hidden_states_out", backing: hiddenIntermediates[index])
                    let kOut = resolveOutputArray(output, "K_out", backing: scratchK)
                    let vOut = resolveOutputArray(output, "V_out", backing: scratchV)

                    // 4. Extract the single new token's KV vectors and compress.
                    Self.extractVectorsAtPosition(from: kOut, position: snapshot.position, into: &tqKVectorScratch)
                    Self.extractVectorsAtPosition(from: vOut, position: snapshot.position, into: &tqVVectorScratch)
                    tqKVectorScratch.withUnsafeBufferPointer { flatK in
                        compK[index].quantizeToken(flatVectors: flatK, position: snapshot.position)
                    }
                    tqVVectorScratch.withUnsafeBufferPointer { flatV in
                        compV[index].quantizeToken(flatVectors: flatV, position: snapshot.position)
                    }

                    if index == chunks.count - 1 {
                        self.updateTurboQuantDiagnostics()
                        return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
                    }
                    return nil
                }
                if let token {
                    return token
                }
            }
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        // --- Standard path: per-chunk persistent K/V caches ---
        // cos/sin are already bound once at init; `applyDecodeRope` refreshed them.
        for index in chunks.indices {
            let token: Int32? = try measureChunk(stage: .decode, artifact: "chunk\(index + 1)") {
                let output = try chunks[index].prediction(from: inputProviders[index], options: options[index])
                _ = resolveOutputArray(output, "hidden_states_out", backing: hiddenIntermediates[index])
                _ = resolveOutputArray(output, "K_out", backing: kCaches[index])
                _ = resolveOutputArray(output, "V_out", backing: vCaches[index])

                if index == chunks.count - 1 {
                    return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
                }
                return nil
            }
            if let token {
                return token
            }
        }

        throw MochaRuntimeError.chunkedModelsNotFound
    }

    func decodeRound(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace,
        maxOutputTokens: Int
    ) throws -> ChunkDecodeRound {
        precondition(maxOutputTokens > 0, "decodeRound requires a positive token budget")
        guard statefulMode, hasSpeculative, maxOutputTokens > 1 else {
            return .single(try decode(snapshot: snapshot, workspace: workspace))
        }
        return try speculativeDecodeRound(
            snapshot: snapshot,
            workspace: workspace,
            maxOutputTokens: maxOutputTokens
        )
    }

    func speculativeDecodeRound(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace,
        maxOutputTokens: Int
    ) throws -> ChunkDecodeRound {
        precondition(maxOutputTokens > 0, "speculativeDecodeRound requires a positive token budget")
        precondition(statefulMode, "speculativeDecodeRound only supports the stateful dense path")

        prepareDecodeInputs(snapshot: snapshot, workspace: workspace)
        let liveDecode = try decodeStatefulStep(position: snapshot.position)

        guard maxOutputTokens > 1,
              hasSpeculative,
              let liveStates = chunkStates
        else {
            return .single(liveDecode.tokenID)
        }

        let shadowStates = cloneStates(from: liveStates)
        let verification = try speculativeVerify(
            decodedTokenID: liveDecode.tokenID,
            hiddenStatesOut: liveDecode.finalHiddenStates,
            basePosition: snapshot.position,
            states: shadowStates
        )

        guard let plan = Self.makeShadowCommitPlan(
            maxOutputTokens: maxOutputTokens,
            draftedTokenCount: verification.draftedTokenCount,
            acceptedDraftTokenCount: verification.acceptedDraftTokenCount,
            nVerify: nVerify
        ) else {
            return .single(liveDecode.tokenID)
        }

        copyStates(from: shadowStates, into: liveStates)

        let tokenIDs = [liveDecode.tokenID] + verification.draftTokenIDs.prefix(plan.acceptedDraftTokenCount)
        return ChunkDecodeRound(
            tokenIDs: Array(tokenIDs),
            consumedTokenCount: plan.consumedTokenCount,
            draftedTokenCount: plan.draftedTokenCount,
            acceptedDraftTokenCount: plan.acceptedDraftTokenCount,
            usedSpeculative: true
        )
    }

    static func makeShadowCommitPlan(
        maxOutputTokens: Int,
        draftedTokenCount: Int,
        acceptedDraftTokenCount: Int,
        nVerify: Int
    ) -> SpeculativeShadowCommitPlan? {
        guard draftedTokenCount > 0 else { return nil }
        guard draftedTokenCount == acceptedDraftTokenCount else { return nil }
        guard draftedTokenCount == nVerify - 1 else { return nil }

        let emittedTokenCount = 1 + acceptedDraftTokenCount
        guard emittedTokenCount <= maxOutputTokens else { return nil }

        return SpeculativeShadowCommitPlan(
            emittedTokenCount: emittedTokenCount,
            consumedTokenCount: emittedTokenCount,
            draftedTokenCount: draftedTokenCount,
            acceptedDraftTokenCount: acceptedDraftTokenCount
        )
    }

    @discardableResult
    static func updateVerifyCausalMask(
        pointer: UnsafeMutablePointer<UInt16>,
        contextLength: Int,
        nVerify: Int,
        basePosition: Int,
        previousBasePosition: Int?
    ) -> Bool {
        if let previousBasePosition, basePosition >= previousBasePosition {
            for row in 0..<nVerify {
                let previousMax = min(previousBasePosition + 1 + row, contextLength - 1)
                let newMax = min(basePosition + 1 + row, contextLength - 1)
                guard newMax > previousMax else { continue }
                let rowStart = row * contextLength
                for column in (previousMax + 1)...newMax {
                    pointer[rowStart + column] = 0
                }
            }
            return true
        }

        for row in 0..<nVerify {
            let rowMax = min(basePosition + 1 + row, contextLength - 1)
            let rowStart = row * contextLength
            for column in 0..<contextLength {
                pointer[rowStart + column] = column <= rowMax ? 0 : 0xFC00
            }
        }
        return false
    }

    static func writeKVFromPrefill(
        source: MLMultiArray,
        destination: MLMultiArray,
        tokenCount: Int,
        layerCount: Int,
        kvHeads: Int,
        contextLength: Int,
        headDim: Int
    ) {
        // Source layout:      [layerCount, kvHeads, sourceSeqLen, headDim]
        //                     where sourceSeqLen = prefill sequence length.
        // Destination layout: [layerCount, kvHeads, contextLength, headDim]
        //
        // Previously this computed both offsets using `contextLength`, which
        // was correct only when prefill_seq_length == context_length. For
        // bundles where those differ (e.g. prefill=512, ctx=2048), source
        // reads went OOB and segfaulted on layer > 0. Derive the source
        // sequence length from the source tensor shape.
        let sourceShape = source.shape
        let sourceSeqLen: Int
        if sourceShape.count >= 3 {
            sourceSeqLen = sourceShape[2].intValue
        } else {
            sourceSeqLen = tokenCount
        }
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        let src = source.dataPointer.bindMemory(
            to: UInt8.self,
            capacity: source.count * MemoryLayout<UInt16>.stride
        )
        let dst = destination.dataPointer.bindMemory(
            to: UInt8.self,
            capacity: destination.count * MemoryLayout<UInt16>.stride
        )
        let headStride = MemoryLayout<UInt16>.stride * headDim

        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                let srcHeadBase = ((layer * kvHeads) + head) * sourceSeqLen * headStride
                let dstHeadBase = ((layer * kvHeads) + head) * contextLength * headStride
                for pos in 0..<tokenCount {
                    memcpy(
                        dst.advanced(by: dstHeadBase + pos * headStride),
                        src.advanced(by: srcHeadBase + pos * headStride),
                        rowBytes
                    )
                }
            }
        }
    }

    /// Compress prefill K/V output directly into a ``CompressedKVCache``.
    ///
    /// Reads the FP16 prefill output tensor ([layers, heads, ctx, dim]) and
    /// quantizes each position into the compressed cache, avoiding the need
    /// for a full-size persistent FP16 destination array.
    @discardableResult
    static func compressKVFromPrefill(
        source: MLMultiArray,
        into cache: CompressedKVCache,
        tokenCount: Int,
        layerCount: Int,
        kvHeads: Int,
        contextLength: Int,
        headDim: Int
    ) -> TurboQuantPrefillProfile {
        let mixedLayoutProfile: (averageOutlierRatio: Double, maxOutlierRatio: Double, thresholdMultiplier: Double)
        if case .mixed = cache.storageMode {
            mixedLayoutProfile = prepareMixedLayoutsFromPrefill(
                source: source,
                into: cache,
                tokenCount: tokenCount,
                layerCount: layerCount,
                kvHeads: kvHeads,
                contextLength: contextLength,
                headDim: headDim
            )
        } else {
            mixedLayoutProfile = (0, 0, 0)
        }

        var flatVectors = [Float](repeating: 0, count: layerCount * kvHeads * headDim)
        var totalVectorNorm: Double = 0
        let profiledHeadCount = layerCount * kvHeads

        for pos in 0..<tokenCount {
            extractVectorsAtPosition(from: source, position: pos, into: &flatVectors)
            totalVectorNorm += summedVectorNorms(in: flatVectors, headDim: headDim)
            flatVectors.withUnsafeBufferPointer { src in
                cache.quantizeToken(flatVectors: src, position: pos)
            }
        }

        let totalVectorCount = max(profiledHeadCount * max(tokenCount, 1), 1)
        return TurboQuantPrefillProfile(
            sampleTokenCount: tokenCount,
            profiledHeadCount: profiledHeadCount,
            headDimension: headDim,
            averageVectorNorm: totalVectorNorm / Double(totalVectorCount),
            averageOutlierRatio: mixedLayoutProfile.averageOutlierRatio,
            maxOutlierRatio: mixedLayoutProfile.maxOutlierRatio,
            outlierThresholdMultiplier: mixedLayoutProfile.thresholdMultiplier
        )
    }

    private func updateUInt16Array(_ array: MLMultiArray, from source: [UInt16]) {
        let capacity = array.count
        let copyCount = Swift.min(capacity, source.count)
        let destination = array.dataPointer.bindMemory(to: UInt16.self, capacity: capacity)

        if copyCount > 0 {
            _ = source.withUnsafeBufferPointer { src in
                memcpy(
                    destination,
                    src.baseAddress!,
                    copyCount * MemoryLayout<UInt16>.stride
                )
            }
        }
        if copyCount < capacity {
            let tailOffset = copyCount
            let tailCount = capacity - copyCount
            memset(
                destination.advanced(by: tailOffset),
                0,
                tailCount * MemoryLayout<UInt16>.stride
            )
        }
    }

    private func prepareDecodeInputs(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace
    ) {
        ensureHotPathCache()
        updateUInt16Array(hiddenIn, from: workspace.tokenEmbedding)
        // Always populate masks. Stateful models may still declare an
        // `update_mask` input even though they use a scalar `position` —
        // the gated-on-statefulMode version of this call caused
        // "Feature update_mask is required but not specified" on bundles
        // that detect as stateful via absent `K_in` but still expect the
        // mask tensor in the feature provider.
        applyDecodeMasks(position: snapshot.position)
        applyDecodeRope(position: snapshot.position)
    }

    private func decodeStatefulStep(position: Int) throws -> StatefulDecodeStepResult {
        guard let states = chunkStates, let posArray = positionArray else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        posArray[0] = NSNumber(value: position)

        if hybridMode, let W = windowSize, let winMask = windowMask, let winPos = windowPositionArray {
            let windowPos = position % W
            winPos[0] = NSNumber(value: windowPos)
            applyWindowMask(buffer: winMask, windowSize: W, position: position)
        }

        for index in chunks.indices {
            inputProviders[index].set("position", value: MLFeatureValue(multiArray: posArray))

            let result: StatefulDecodeStepResult? = try measureChunk(stage: .decode, artifact: "chunk\(index + 1)") {
                let output = try chunks[index].prediction(
                    from: inputProviders[index],
                    using: states[index],
                    options: options[index]
                )
                let hiddenOut = resolveOutputArray(
                    output,
                    "hidden_states_out",
                    backing: hiddenIntermediates[index]
                )

                if index == chunks.count - 1 {
                    return StatefulDecodeStepResult(
                        tokenID: Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue),
                        finalHiddenStates: hiddenOut
                    )
                }
                return nil
            }
            if let result {
                return result
            }
        }

        throw MochaRuntimeError.chunkedModelsNotFound
    }

    private func cloneStates(from sourceStates: [MLState]) -> [MLState] {
        zip(chunks.indices, sourceStates).map { index, sourceState in
            let clonedState = chunks[index].makeState()
            copyStateBuffers(
                from: sourceState,
                to: clonedState,
                stateNames: stateBufferNamesByChunk[index]
            )
            return clonedState
        }
    }

    private func copyStates(from sourceStates: [MLState], into destinationStates: [MLState]) {
        for index in chunks.indices {
            copyStateBuffers(
                from: sourceStates[index],
                to: destinationStates[index],
                stateNames: stateBufferNamesByChunk[index]
            )
        }
    }

    private func copyStateBuffers(
        from sourceState: MLState,
        to destinationState: MLState,
        stateNames: [String]
    ) {
        for stateName in stateNames {
            sourceState.withMultiArray(for: stateName) { sourceBuffer in
                destinationState.withMultiArray(for: stateName) { destinationBuffer in
                    sourceBuffer.transfer(to: destinationBuffer)
                }
            }
        }
    }

    /// Copy the RoPE row for `position` directly into the stable single-row
    /// `cosDecode` / `sinDecode` tensors bound once in every chunk provider.
    ///
    /// Uses pre-cached raw pointers + row byte counts set by
    /// `ensureHotPathCache()`; no per-step Obj-C property access.
    private func applyDecodeRope(position: Int) {
        let cosRaw = UnsafeMutableRawBufferPointer(
            start: cosDecodeRawPointer,
            count: cosDecodeRowBytes
        )
        let sinRaw = UnsafeMutableRawBufferPointer(
            start: sinDecodeRawPointer,
            count: sinDecodeRowBytes
        )
        cosTable.copyRow(at: position, into: cosRaw)
        sinTable.copyRow(at: position, into: sinRaw)
    }

    /// Apply causal + update masks to the stable per-step MLMultiArrays.
    ///
    /// When the new position is exactly one past the last applied position,
    /// each mask receives ≤2 pointer writes. Otherwise (cold start, reset,
    /// or non-adjacent jump) the full O(contextLength) rebuild is used.
    private func applyDecodeMasks(position: Int) {
        if let last = lastAppliedMaskPosition, last + 1 == position {
            IncrementalMaskUpdater.applyCausalFullDelta(
                pointer: causalMaskPointer, length: causalMaskLength, position: position
            )
            IncrementalMaskUpdater.applyUpdateMaskDelta(
                pointer: updateMaskPointer, length: updateMaskLength,
                position: position, previousPosition: last
            )
            decodeMaskDeltaHits += 1
        } else {
            IncrementalMaskUpdater.rebuildCausalFull(
                pointer: causalMaskPointer, length: causalMaskLength, position: position
            )
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: updateMaskPointer, length: updateMaskLength, position: position
            )
            decodeMaskRebuilds += 1
        }

        lastAppliedMaskPosition = position
    }

    /// Hybrid sliding-window mask: unmask positions [0, min(position+1, W)).
    /// The circular buffer overwrites old entries, so after W tokens all
    /// positions are valid; before that only the first (position+1) are.
    ///
    /// Sequential advance flips exactly one slot per step until saturation.
    private func applyWindowMask(buffer: MLMultiArray, windowSize W: Int, position: Int) {
        let ptr = buffer.dataPointer.bindMemory(to: UInt16.self, capacity: W)

        if let last = lastAppliedWindowMaskPosition, last + 1 == position {
            // Already saturated: no-op.
            guard last + 1 < W else {
                lastAppliedWindowMaskPosition = position
                decodeWindowMaskDeltaHits += 1
                return
            }
            ptr[position] = 0x0000
            decodeWindowMaskDeltaHits += 1
        } else {
            let filledSlots = min(position + 1, W)
            for i in 0..<W {
                ptr[i] = i < filledSlots ? 0x0000 : 0xFC00
            }
            decodeWindowMaskRebuilds += 1
        }

        lastAppliedWindowMaskPosition = position
    }

    @discardableResult
    private func resolveOutputArray(
        _ output: MLFeatureProvider,
        _ name: String,
        backing: MLMultiArray
    ) -> MLMultiArray {
        let produced = output.featureValue(for: name)!.multiArrayValue!
        if produced === backing {
            diagnostics.recordOutputBacking(featureName: name, usedBacking: true)
            return backing
        }
        diagnostics.recordOutputBacking(featureName: name, usedBacking: false)
        memcpy(backing.dataPointer, produced.dataPointer, backing.count * MemoryLayout<UInt16>.stride)
        return backing
    }

    private func measureChunk<T>(
        stage: ChunkTimingStage,
        artifact: String,
        _ body: () throws -> T
    ) throws -> T {
        let started = CFAbsoluteTimeGetCurrent()
        do {
            let value = try body()
            diagnostics.recordChunkTiming(
                stage: stage,
                artifact: artifact,
                durationSeconds: CFAbsoluteTimeGetCurrent() - started
            )
            return value
        } catch {
            diagnostics.recordChunkTiming(
                stage: stage,
                artifact: artifact,
                durationSeconds: CFAbsoluteTimeGetCurrent() - started
            )
            throw error
        }
    }

    // MARK: - Speculative Decoding

    /// Whether speculative decoding is available (verify chunks + Medusa loaded).
    var hasSpeculative: Bool {
        verifyChunks != nil && medusaModel != nil && statefulMode
    }

    /// Run Medusa + verify on shadow states and report only how much of the
    /// drafted prefix matched. The caller decides whether those shadow states
    /// are safe to commit back into the live decode state.
    private func speculativeVerify(
        decodedTokenID: Int32,
        hiddenStatesOut: MLMultiArray,
        basePosition: Int,
        states: [MLState]
    ) throws -> SpeculativeVerificationResult {
        guard let verifyChunks,
              let medusa = medusaModel,
              let vProviders = verifyInputProviders,
              let verifyInputHidden,
              let verifyPositions,
              let verifyCausalMask,
              let verifyCos,
              let verifySin,
              let vHiddens = verifyHiddenIntermediates,
              let verifyOptions,
              let embeddingService
        else {
            return SpeculativeVerificationResult(
                draftTokenIDs: [],
                draftedTokenCount: 0,
                acceptedDraftTokenCount: 0
            )
        }

        let N = nVerify

        // Step 1: Run Medusa heads on hidden state to get draft tokens.
        let medusaInput = try MLDictionaryFeatureProvider(dictionary: [
            "hidden_states": MLFeatureValue(multiArray: hiddenStatesOut),
        ])
        let medusaOutput = try medusa.prediction(from: medusaInput)

        var draftTokens = [Int32]()
        for k in 0..<medusaHeadCount {
            let tid = medusaOutput.featureValue(for: "draft_token_\(k)")!.multiArrayValue![0].int32Value
            draftTokens.append(tid)
        }
        let draftedTokenCount = min(draftTokens.count, N - 1)

        // Step 2: Build verify input.
        // Token sequence to verify: [decodedTokenID, draft_t1, draft_t2, ...]
        // Padded to N tokens.
        var verifyTokenIDs = [decodedTokenID]
        for k in 0..<draftedTokenCount {
            verifyTokenIDs.append(draftTokens[k])
        }
        while verifyTokenIDs.count < N {
            verifyTokenIDs.append(0)
        }

        // Build hidden_states (1, N, hidden) by embedding each verify token.
        let hidden = hiddenStatesOut.shape.last!.intValue
        let dstPtr = verifyInputHidden.dataPointer.bindMemory(to: UInt16.self, capacity: N * hidden)
        for i in 0..<N {
            embeddingService.writeTokenEmbeddingFP16(
                tokenID: Int(verifyTokenIDs[i]),
                into: UnsafeMutableBufferPointer(
                    start: dstPtr.advanced(by: i * hidden),
                    count: hidden
                )
            )
        }
        vProviders[0].set("hidden_states", value: MLFeatureValue(multiArray: verifyInputHidden))

        // Build positions array: [P+1, P+2, ..., P+N]
        for i in 0..<N {
            verifyPositions[i] = NSNumber(value: basePosition + 1 + i)
        }

        // Build causal mask: (1, 1, N, ctx)
        // Each verify position i attends to positions [0..basePosition+1+i]
        let ctx = contextLength
        let maskPtr = verifyCausalMask.dataPointer.bindMemory(to: UInt16.self, capacity: N * ctx)
        let usedDelta = Self.updateVerifyCausalMask(
            pointer: maskPtr,
            contextLength: ctx,
            nVerify: N,
            basePosition: basePosition,
            previousBasePosition: lastVerifyBasePosition
        )
        if usedDelta {
            speculativeVerifyMaskDeltaHits += 1
        } else {
            speculativeVerifyMaskRebuilds += 1
        }
        lastVerifyBasePosition = basePosition

        // Build RoPE cos/sin: (1, 1, N, head_dim)
        let headDim = verifyCos.shape.last!.intValue
        let cosPtr = verifyCos.dataPointer.bindMemory(to: UInt16.self, capacity: N * headDim)
        let sinPtr = verifySin.dataPointer.bindMemory(to: UInt16.self, capacity: N * headDim)
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        for i in 0..<N {
            let pos = basePosition + 1 + i
            cosTable.copyRow(
                at: pos,
                into: UnsafeMutableRawBufferPointer(
                    start: UnsafeMutableRawPointer(cosPtr.advanced(by: i * headDim)),
                    count: rowBytes
                )
            )
            sinTable.copyRow(
                at: pos,
                into: UnsafeMutableRawBufferPointer(
                    start: UnsafeMutableRawPointer(sinPtr.advanced(by: i * headDim)),
                    count: rowBytes
                )
            )
        }

        // Step 3: Run verify chunks through the SAME chunkStates as decode.
        var nextHidden = verifyInputHidden
        var verifyTokenIDsOut: MLMultiArray?

        for (index, vChunk) in verifyChunks.enumerated() {
            vProviders[index].set("hidden_states", value: MLFeatureValue(multiArray: nextHidden))
            vProviders[index].set("positions", value: MLFeatureValue(multiArray: verifyPositions))
            vProviders[index].set("causal_mask", value: MLFeatureValue(multiArray: verifyCausalMask))
            vProviders[index].set("cos", value: MLFeatureValue(multiArray: verifyCos))
            vProviders[index].set("sin", value: MLFeatureValue(multiArray: verifySin))

            let output = try vChunk.prediction(
                from: vProviders[index],
                using: states[index],
                options: verifyOptions[index]
            )
            _ = resolveOutputArray(output, "hidden_states_out", backing: vHiddens[index])

            if index == verifyChunks.count - 1 {
                verifyTokenIDsOut = output.featureValue(for: "token_ids")?.multiArrayValue
            }

            if index < verifyChunks.count - 1 {
                nextHidden = vHiddens[index]
            }
        }

        // Step 4: Accept longest matching prefix.
        // verify_token_ids: (1, N) -- the token predicted at each verify position.
        // verify_t0 is what the model predicts at position P+1 given token decodedTokenID.
        // If verify_t0 == draft_t1, then draft_t1 is accepted; check verify_t1 == draft_t2, etc.
        guard let verifyIDs = verifyTokenIDsOut else {
            return SpeculativeVerificationResult(
                draftTokenIDs: draftTokens,
                draftedTokenCount: draftedTokenCount,
                acceptedDraftTokenCount: 0
            )
        }

        var acceptedDraftTokenCount = 0
        for k in 0..<draftedTokenCount {
            let verifiedToken = verifyIDs[[0, k] as [NSNumber]].int32Value
            let draftToken = draftTokens[k]

            if verifiedToken == draftToken {
                acceptedDraftTokenCount += 1
            } else {
                break
            }
        }

        return SpeculativeVerificationResult(
            draftTokenIDs: draftTokens,
            draftedTokenCount: draftedTokenCount,
            acceptedDraftTokenCount: acceptedDraftTokenCount
        )
    }

    // MARK: - TurboQuant Helpers

    private func dequantizeCompressedCache(_ compressed: CompressedKVCache, into array: MLMultiArray, tokenCount: Int) {
        let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
        let shape = array.shape.map(\.intValue)
        let contextStride = shape[2]
        compressed.dequantizeIntoFP16(ptr, tokenCount: tokenCount, contextStride: contextStride)
    }

    private static func prepareMixedLayoutsFromPrefill(
        source: MLMultiArray,
        into cache: CompressedKVCache,
        tokenCount: Int,
        layerCount: Int,
        kvHeads: Int,
        contextLength: Int,
        headDim: Int
    ) -> (averageOutlierRatio: Double, maxOutlierRatio: Double, thresholdMultiplier: Double) {
        var sumSquares = [Float](repeating: 0, count: layerCount * kvHeads * headDim)
        var flatVectors = [Float](repeating: 0, count: layerCount * kvHeads * headDim)

        for pos in 0..<tokenCount {
            extractVectorsAtPosition(from: source, position: pos, into: &flatVectors)
            for index in 0..<flatVectors.count {
                sumSquares[index] += flatVectors[index] * flatVectors[index]
            }
        }

        let denom = max(Float(tokenCount), 1)
        var channelRMSByVector = [[Float]]()
        channelRMSByVector.reserveCapacity(layerCount * kvHeads)
        for vectorIndex in 0..<(layerCount * kvHeads) {
            let start = vectorIndex * headDim
            let values = (0..<headDim).map { channel in
                sqrt(sumSquares[start + channel] / denom)
            }
            channelRMSByVector.append(values)
        }

        cache.prepareMixedLayouts(channelRMSByVector: channelRMSByVector)

        var totalOutlierRatio: Double = 0
        var maxOutlierRatio: Double = 0
        let profiledHeadCount = max(layerCount * kvHeads, 1)
        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                let outlierCount = cache.debugOutlierIndices(layer: layer, head: head).count
                let ratio = Double(outlierCount) / Double(max(headDim, 1))
                totalOutlierRatio += ratio
                maxOutlierRatio = max(maxOutlierRatio, ratio)
            }
        }

        let thresholdMultiplier: Double
        if case let .mixed(_, _, threshold, _) = cache.storageMode {
            thresholdMultiplier = Double(threshold)
        } else {
            thresholdMultiplier = 0
        }

        return (
            averageOutlierRatio: totalOutlierRatio / Double(profiledHeadCount),
            maxOutlierRatio: maxOutlierRatio,
            thresholdMultiplier: thresholdMultiplier
        )
    }

    private static func extractVectorsAtPosition(from array: MLMultiArray, position: Int, into flatBuffer: inout [Float]) {
        let shape = array.shape.map(\.intValue)
        let layers = shape[0]
        let heads = shape[1]
        let ctx = shape[2]
        let dim = shape[3]

        let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
        let vecCount = layers * heads
        let requiredCount = vecCount * dim
        if flatBuffer.count != requiredCount {
            flatBuffer = [Float](repeating: 0, count: requiredCount)
        }

        // Reuse a single flat buffer for Float16->Float conversion via vImage
        for layer in 0..<layers {
            for head in 0..<heads {
                let offset = ((layer * heads + head) * ctx + position) * dim
                let srcPtr = ptr.advanced(by: offset)
                let flatOffset = (layer * heads + head) * dim

                // Convert Float16 (UInt16 bit patterns) -> Float using vImage
                flatBuffer.withUnsafeMutableBufferPointer { dstBuf in
                    var srcVImage = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: srcPtr),
                        height: 1,
                        width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<UInt16>.stride
                    )
                    var dstVImage = vImage_Buffer(
                        data: UnsafeMutableRawPointer(dstBuf.baseAddress!.advanced(by: flatOffset)),
                        height: 1,
                        width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<Float>.stride
                    )
                    vImageConvert_Planar16FtoPlanarF(&srcVImage, &dstVImage, vImage_Flags(kvImageNoFlags))
                }
            }
        }
    }

    private static func summedVectorNorms(in flatVectors: [Float], headDim: Int) -> Double {
        guard headDim > 0 else { return 0 }

        return flatVectors.withUnsafeBufferPointer { buffer in
            guard var current = buffer.baseAddress else { return 0 }
            let vectorCount = buffer.count / headDim
            var total: Double = 0
            for _ in 0..<vectorCount {
                var normSquare: Float = 0
                for channel in 0..<headDim {
                    let value = current[channel]
                    normSquare += value * value
                }
                total += Double(sqrtf(normSquare))
                current = current.advanced(by: headDim)
            }
            return total
        }
    }

    private static func mergeTurboQuantProfiles(
        _ existing: TurboQuantPrefillProfile?,
        with next: TurboQuantPrefillProfile
    ) -> TurboQuantPrefillProfile {
        guard let existing else { return next }

        let existingVectorCount = max(existing.sampleTokenCount * existing.profiledHeadCount, 1)
        let nextVectorCount = max(next.sampleTokenCount * next.profiledHeadCount, 1)
        let totalVectorCount = existingVectorCount + nextVectorCount

        let mergedAverageNorm = (
            existing.averageVectorNorm * Double(existingVectorCount)
                + next.averageVectorNorm * Double(nextVectorCount)
        ) / Double(totalVectorCount)

        let totalHeadCount = max(existing.profiledHeadCount + next.profiledHeadCount, 1)
        let mergedAverageOutlierRatio = (
            existing.averageOutlierRatio * Double(existing.profiledHeadCount)
                + next.averageOutlierRatio * Double(next.profiledHeadCount)
        ) / Double(totalHeadCount)

        return TurboQuantPrefillProfile(
            sampleTokenCount: max(existing.sampleTokenCount, next.sampleTokenCount),
            profiledHeadCount: existing.profiledHeadCount + next.profiledHeadCount,
            headDimension: max(existing.headDimension, next.headDimension),
            averageVectorNorm: mergedAverageNorm,
            averageOutlierRatio: mergedAverageOutlierRatio,
            maxOutlierRatio: max(existing.maxOutlierRatio, next.maxOutlierRatio),
            outlierThresholdMultiplier: max(
                existing.outlierThresholdMultiplier,
                next.outlierThresholdMultiplier
            )
        )
    }

    private func updateTurboQuantDiagnostics() {
        guard let compressedKCaches, let compressedVCaches else { return }

        func aggregate(_ stats: [CompressedKVCache.StorageStats]) -> CompressedKVCache.StorageStats {
            let packedBytes = stats.reduce(0) { $0 + $1.packedBytes }
            let normBytes = stats.reduce(0) { $0 + $1.normBytes }
            let maskBytes = stats.reduce(0) { $0 + $1.maskBytes }
            let rawFallbackBytes = stats.reduce(0) { $0 + $1.rawFallbackBytes }
            let totalCompressedBytes = stats.reduce(0) { $0 + $1.totalCompressedBytes }
            let baselineFP16Bytes = stats.reduce(0) { $0 + $1.baselineFP16Bytes }
            let effectiveAverageBits = stats.isEmpty ? 0 : Float(totalCompressedBytes * 8) / Float(max(baselineFP16Bytes / 2, 1))
            return CompressedKVCache.StorageStats(
                packedBytes: packedBytes,
                normBytes: normBytes,
                maskBytes: maskBytes,
                rawFallbackBytes: rawFallbackBytes,
                totalCompressedBytes: totalCompressedBytes,
                baselineFP16Bytes: baselineFP16Bytes,
                effectiveAverageBits: effectiveAverageBits
            )
        }

        let keyStats = aggregate(compressedKCaches.map { $0.storageStats() })
        let valueStats = aggregate(compressedVCaches.map { $0.storageStats() })

        diagnostics.setNote("runtime.turbo_quant.key_packed_bytes", value: "\(keyStats.packedBytes)")
        diagnostics.setNote("runtime.turbo_quant.key_norm_bytes", value: "\(keyStats.normBytes)")
        diagnostics.setNote("runtime.turbo_quant.key_mask_bytes", value: "\(keyStats.maskBytes)")
        diagnostics.setNote("runtime.turbo_quant.key_raw_fallback_bytes", value: "\(keyStats.rawFallbackBytes)")
        diagnostics.setNote("runtime.turbo_quant.key_total_bytes", value: "\(keyStats.totalCompressedBytes)")
        diagnostics.setNote(
            "runtime.turbo_quant.key_effective_avg_bits",
            value: String(format: "%.3f", keyStats.effectiveAverageBits)
        )

        diagnostics.setNote("runtime.turbo_quant.value_packed_bytes", value: "\(valueStats.packedBytes)")
        diagnostics.setNote("runtime.turbo_quant.value_norm_bytes", value: "\(valueStats.normBytes)")
        diagnostics.setNote("runtime.turbo_quant.value_mask_bytes", value: "\(valueStats.maskBytes)")
        diagnostics.setNote("runtime.turbo_quant.value_raw_fallback_bytes", value: "\(valueStats.rawFallbackBytes)")
        diagnostics.setNote("runtime.turbo_quant.value_total_bytes", value: "\(valueStats.totalCompressedBytes)")
        diagnostics.setNote(
            "runtime.turbo_quant.value_effective_avg_bits",
            value: String(format: "%.3f", valueStats.effectiveAverageBits)
        )

        let totalCompressed = keyStats.totalCompressedBytes + valueStats.totalCompressedBytes
        let totalBaseline = keyStats.baselineFP16Bytes + valueStats.baselineFP16Bytes
        if totalCompressed > 0 {
            diagnostics.setNote(
                "runtime.turbo_quant.compression_ratio",
                value: String(format: "%.3f", Double(totalBaseline) / Double(totalCompressed))
            )
        }

        if let keyProfile = turboQuantKeyProfile, let valueProfile = turboQuantValueProfile {
            let kvNormRatio = valueProfile.averageVectorNorm > 0
                ? keyProfile.averageVectorNorm / valueProfile.averageVectorNorm
                : .infinity
            diagnostics.setNote(
                "runtime.turbo_quant.profile.sample_token_count",
                value: "\(keyProfile.sampleTokenCount)"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.profiled_head_count",
                value: "\(keyProfile.profiledHeadCount)"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.head_dimension",
                value: "\(keyProfile.headDimension)"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.key_average_norm",
                value: String(format: "%.6f", keyProfile.averageVectorNorm)
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.value_average_norm",
                value: String(format: "%.6f", valueProfile.averageVectorNorm)
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.kv_norm_ratio",
                value: String(format: "%.6f", kvNormRatio)
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.key_average_outlier_ratio",
                value: String(format: "%.6f", keyProfile.averageOutlierRatio)
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.key_max_outlier_ratio",
                value: String(format: "%.6f", keyProfile.maxOutlierRatio)
            )
            diagnostics.setNote(
                "runtime.turbo_quant.profile.key_outlier_threshold_multiplier",
                value: String(format: "%.3f", keyProfile.outlierThresholdMultiplier)
            )
        }
    }
}
