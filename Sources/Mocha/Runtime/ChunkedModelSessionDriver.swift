import Accelerate
import CoreML
import Foundation

/// Session-local CoreML driver for chunked SWA inference.
///
/// This is the first executable path inside `Mocha`. It intentionally supports
/// only text generation for the chunked runtime mode.
final class ChunkedModelSessionDriver: ChunkedTextSessionDriving {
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

    struct TurboQuantFeatureProfile {
        let vectorCount: Int
        let headDimension: Int
        let averageVectorNorm: Double
        let outlierRatio: Double
        let outlierThresholdMultiplier: Double
    }

    private struct TurboQuantProfileAccumulator {
        let sampleTokenCount: Int
        var profiledHeadCount: Int = 0
        var headDimension: Int = 0
        var keyNormSum: Double = 0
        var keyVectorCount: Int = 0
        var valueNormSum: Double = 0
        var valueVectorCount: Int = 0
        var keyOutlierRatioSum: Double = 0
        var keyOutlierHeadCount: Int = 0
        var keyMaxOutlierRatio: Double = 0
        var outlierThresholdMultiplier: Double = TurboQuantProfile.defaultOutlierThresholdMultiplier

        mutating func observeKey(_ profile: TurboQuantFeatureProfile) {
            headDimension = max(headDimension, profile.headDimension)
            profiledHeadCount += 1
            keyNormSum += profile.averageVectorNorm * Double(max(profile.vectorCount, 1))
            keyVectorCount += profile.vectorCount
            keyOutlierRatioSum += profile.outlierRatio
            keyOutlierHeadCount += 1
            keyMaxOutlierRatio = max(keyMaxOutlierRatio, profile.outlierRatio)
            outlierThresholdMultiplier = profile.outlierThresholdMultiplier
        }

        mutating func observeValue(_ profile: TurboQuantFeatureProfile) {
            headDimension = max(headDimension, profile.headDimension)
            valueNormSum += profile.averageVectorNorm * Double(max(profile.vectorCount, 1))
            valueVectorCount += profile.vectorCount
        }

        var averageKeyNorm: Double? {
            guard keyVectorCount > 0 else { return nil }
            return keyNormSum / Double(keyVectorCount)
        }

        var averageValueNorm: Double? {
            guard valueVectorCount > 0 else { return nil }
            return valueNormSum / Double(valueVectorCount)
        }

        var averageKeyOutlierRatio: Double? {
            guard keyOutlierHeadCount > 0 else { return nil }
            return keyOutlierRatioSum / Double(keyOutlierHeadCount)
        }
    }

    // MARK: - Generic chunk model arrays (Task 6: named properties removed)
    private let chunks: [MLModel]
    private let prefillChunks: [MLModel]?
    private let descriptor: ModelDescriptor

    private let decodeContextLength: Int
    private let fullKVLength: Int
    private let chunk4ContextLength: Int
    private let slidingWindow: Int
    let prefillSequenceLength: Int
    private let ropeTables: RopeTableStore?

    // MARK: - Generic per-chunk K/V buffer arrays (Task 6: named kSliding1/kSliding2 etc. removed)
    // chunkSlidingK[i] / chunkSlidingV[i]: sliding-window K/V for chunk i.
    // chunkFullK[i] / chunkFullV[i]: full-attention K/V for chunk i (zero-slot placeholder when no global layers).
    private var chunkSlidingK: [MLMultiArray]
    private var chunkSlidingV: [MLMultiArray]
    private var chunkFullK: [MLMultiArray]
    private var chunkFullV: [MLMultiArray]

    private let decodeHiddenIn: MLMultiArray
    private let decodePerLayerRaw: MLMultiArray
    private let decodeMaskFull: MLMultiArray
    private let decodeMaskSliding: MLMultiArray
    private let decodeUpdateMask: MLMultiArray
    private let decodeChunk4MaskFull: MLMultiArray
    private let decodeChunk4UpdateMask: MLMultiArray
    private let decodeCosS: MLMultiArray
    private let decodeSinS: MLMultiArray
    private let decodeCosF: MLMultiArray
    private let decodeSinF: MLMultiArray

    /// Precomputed raw UInt16 pointer + element count for every hot-path
    /// MLMultiArray. Computing `array.dataPointer` and `array.count` on each
    /// decode step is a pair of Obj-C message sends; caching them at init
    /// turns the per-step access into plain field loads. The backing
    /// MLMultiArray retains stable storage for the lifetime of the driver,
    /// so the pointer does not need re-binding between predictions.
    private let decodeMaskFullPointer: UnsafeMutablePointer<UInt16>
    private let decodeMaskFullLength: Int
    private let decodeMaskSlidingPointer: UnsafeMutablePointer<UInt16>
    private let decodeMaskSlidingLength: Int
    private let decodeUpdateMaskPointer: UnsafeMutablePointer<UInt16>
    private let decodeUpdateMaskLength: Int
    private let decodeChunk4MaskFullPointer: UnsafeMutablePointer<UInt16>
    private let decodeChunk4MaskFullLength: Int
    private let decodeChunk4UpdateMaskPointer: UnsafeMutablePointer<UInt16>
    private let decodeChunk4UpdateMaskLength: Int
    private let decodeCosSRowBytes: Int
    private let decodeSinSRowBytes: Int
    private let decodeCosFRowBytes: Int
    private let decodeSinFRowBytes: Int
    private let decodeCosSRawPointer: UnsafeMutableRawPointer
    private let decodeSinSRawPointer: UnsafeMutableRawPointer
    private let decodeCosFRawPointer: UnsafeMutableRawPointer
    private let decodeSinFRawPointer: UnsafeMutableRawPointer

    // BUG 6 fix: cache chunkFullK/V raw pointers and counts at init so
    // dequantizeGlobalCache avoids per-call bindMemory (Obj-C bridge) on the hot path.
    private var chunkFullKPointers: [UnsafeMutablePointer<UInt16>] = []
    private var chunkFullKLengths: [Int] = []
    private var chunkFullVPointers: [UnsafeMutablePointer<UInt16>] = []
    private var chunkFullVLengths: [Int] = []

    private let prefillHiddenIn: MLMultiArray
    private let prefillPerLayerRaw: MLMultiArray
    private let prefillCausalMask: MLMultiArray
    private let prefillLastPositionMask: MLMultiArray
    private let prefillCosS: MLMultiArray
    private let prefillSinS: MLMultiArray
    private let prefillCosF: MLMultiArray
    private let prefillSinF: MLMultiArray

    // MARK: - Generic decode/prefill dispatch (Task 6: named chunk inputs/options removed)
    private let usesChunkTopology: Bool
    /// Per-chunk input feature providers for decode.
    /// Indexed 0..<chunks.count. For legacy bundles (no chunkTopology) these mirror
    /// what the named decodeChunk1–4Inputs held.
    private let decodeChunkInputs: [MutableFeatureProvider]
    /// Per-chunk prediction options for decode. Last element is nil
    /// (last chunk returns the token; no output-backing options needed).
    private let decodeChunkOptions: [MLPredictionOptions?]
    /// Per-chunk global (full-attention) layer counts, captured from manifest at init.
    /// Zero for sliding-only chunks.
    private let chunkGlobalLayerCounts: [Int]

    /// Per-chunk input feature providers for prefill. nil when no prefill models present.
    private let prefillChunkInputs: [MutableFeatureProvider]?
    /// Per-chunk prediction options for prefill. Last element is nil.
    private let prefillChunkOptions: [MLPredictionOptions?]?

    /// Most recent decode position whose mask tensors were applied to the
    /// per-chunk MLMultiArrays. `nil` after `reset()` (cold session or new
    /// sequence), forcing the next decode step to fully rebuild. When this
    /// equals `snapshot.position - 1`, driver masks can be advanced with a
    /// few byte writes instead of an O(contextLength) rebuild.
    private var lastAppliedMaskPosition: Int? = nil

    /// Most recent decode position whose KV14 row was copied into chunk4's
    /// KV14 input from chunk2's output. Chunk4 attends to the first
    /// `chunk4ContextLength` tokens only; once `position >= chunk4ContextLength`
    /// the destination buffer is frozen and no further copy is needed. For
    /// sequential advance with `position < chunk4ContextLength` we copy
    /// exactly one row (≈ `headDim × slots × 2` bytes) instead of the full
    /// prefix (≈ `chunk4ContextLength × headDim × slots × 2` bytes) per
    /// decode step.
    private var lastAppliedChunk4PrefixPosition: Int? = nil

    /// Hot-path decode counters exposed via `RuntimeDiagnostics` notes when
    /// generation finishes. A healthy 4k run should have `delta` hits for
    /// the overwhelming majority of steps; significant `rebuild` counts
    /// indicate a regression (or a non-sequential decode pattern).
    private var decodeMaskDeltaHits: Int = 0
    private var decodeMaskRebuilds: Int = 0
    private var decodeChunk4PrefixDeltaHits: Int = 0
    private var decodeChunk4PrefixRebuilds: Int = 0
    private var decodeChunk4PrefixSkips: Int = 0

    private let decodeHiddenOut1: MLMultiArray
    private let decodePerLayerCombined: MLMultiArray
    private let decodeHiddenOut2: MLMultiArray
    private let decodeKV13K: MLMultiArray
    private let decodeKV13V: MLMultiArray
    private let decodeKV14K: MLMultiArray
    private let decodeKV14V: MLMultiArray
    private let decodeChunk4KV14K: MLMultiArray
    private let decodeChunk4KV14V: MLMultiArray
    private let decodeHiddenOut3: MLMultiArray

    // MARK: - Intermediate hidden-state arrays for the generic N-chunk path (Task 4)
    // decodeIntermediateHiddenStates[i] is the output of chunk i and the input of
    // chunk i+1. Length = chunks.count - 1. Empty for legacy bundles (no chunkTopology).
    private let decodeIntermediateHiddenStates: [MLMultiArray]
    // Same pattern for prefill. Length = prefillChunks.count - 1 (or 0 when not applicable).
    private let prefillIntermediateHiddenStates: [MLMultiArray]
    // Shared per_layer_combined accumulator for the topology-driven prefill path.
    // Chunk 0 emits per_layer_combined_out into this buffer; chunks 1..N-1 read it.
    // nil for legacy bundles (they use prefillPerLayerCombined from the named-property path).
    private let prefillTopoPerLayerCombined: MLMultiArray?

    private let prefillHiddenOut1: MLMultiArray?
    private let prefillPerLayerCombined: MLMultiArray?
    private let prefillHiddenOut2: MLMultiArray?
    private let prefillKV13K: MLMultiArray?
    private let prefillKV13V: MLMultiArray?
    private let prefillKV14K: MLMultiArray?
    private let prefillKV14V: MLMultiArray?
    private let prefillHiddenOut3: MLMultiArray?
    private var diagnostics = RuntimeDiagnostics()

    // MARK: - TurboQuant global-layer compressed caches (Phase 2 — Plan 10)
    // One entry per chunk in `chunks`. Non-nil only when `manifest.turboQuant?.enabled == true`.
    // Each entry holds K/V for that chunk's global layers only; skipLayerIndices is always
    // empty (every layer in these caches IS a global layer). Chunks with zero global
    // layers get a placeholder entry sized layerCount=0.
    private var compressedGlobalK: [CompressedKVCache]?
    private var compressedGlobalV: [CompressedKVCache]?
    // Reusable vector scratch for per-step extract/compress.
    private var tqGlobalKVectorScratch: [Float] = []
    private var tqGlobalVVectorScratch: [Float] = []
    // Hot-path counters (microseconds + bytes), surfaced via runtime.turbo_quant.* notes.
    private var globalDequantMicrosAccum: Int64 = 0
    private var globalQuantMicrosAccum: Int64 = 0
    private var globalDequantBytesAccum: Int = 0
    // BUG 3 fix: cache the compressed/sliding byte totals at init — they are constant
    // post-init (packed buffer sizes are pre-allocated). Reading them from storageStats()
    // on every decode step was O(layers × heads) Obj-C work per step.
    // BUG 7 fix: removed dead `globalCompressedBytesAccum` (declared but never read).
    private var globalCompressedBytesTotalCached: Int = 0
    private var slidingKVBytesTotalCached: Int = 0

    // Cached KV head/dim dimensions for the extract helper. Stored once at init
    // to avoid Obj-C message sends per decode step.
    private var kvHeadsCached: Int = 0
    private var headDimCached: Int = 0

    // MARK: - Pre-loaded models container

    /// Models loaded before `init` runs, either serially or concurrently via
    /// `ChunkedModelSessionDriver.load(bundle:)`.
    // MARK: - Pre-loaded models container (Task 6: simplified to array-only)
    private struct PreloadedModels {
        let chunks: [MLModel]
        let prefillChunks: [MLModel]?
    }

    // MARK: - Shared URL resolution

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

    // MARK: - Async concurrent factory

    /// Load all chunk artifacts concurrently, then construct the driver.
    ///
    /// `MLModel(contentsOf:configuration:)` is safe to call from multiple threads.
    /// CPU graph-parsing runs in parallel; the ANE kernel-compile backend
    /// serialises internally. Expected ~20-30% wall-time reduction for 8-chunk
    /// bundles (4 decode + 4 prefill).
    static func load(bundle: ModelBundle) async throws -> ChunkedModelSessionDriver {
        let startedAt = CFAbsoluteTimeGetCurrent()
        func log(_ message: String) {
            let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
            print(String(format: "[Mocha] [ChunkedModelSessionDriver.load] +%.2fs %@", elapsed, message))
        }

        log("begin")
        let preloaded = try await Self.concurrentLoadModels(bundle: bundle)
        log("concurrent model load complete")
        let driver = try ChunkedModelSessionDriver(bundle: bundle, preloaded: preloaded)
        log("driver initialized")
        try driver.warmupChunks(progress: nil)
        log("warmupChunks complete")
        try driver.prewarmDecodePath()
        log("prewarmDecodePath complete")
        return driver
    }

    private static func concurrentLoadModels(bundle: ModelBundle) async throws -> PreloadedModels {
        let decodeChunkNames = bundle.manifest.decode?.chunks ?? []
        guard !decodeChunkNames.isEmpty else { throw MochaRuntimeError.chunkedModelsNotFound }

        let prefillChunkNames = bundle.manifest.prefill?.chunks

        let directory = bundle.directory
        // Capture computeUnits (Sendable enum) rather than the MLModelConfiguration
        // reference so that each task constructs its own configuration object and
        // avoids a non-Sendable capture warning in strict-concurrency contexts.
        let computeUnits = bundle.defaultComputeUnits

        // TaggedModel is @unchecked Sendable because MLModel may not conform to Sendable
        // in all SDK versions. The struct is only produced inside tasks and consumed
        // after the group completes — access is strictly sequential.
        enum LoadTag: Sendable {
            case decode(Int)
            case prefill(Int)
        }
        struct TaggedModel: @unchecked Sendable {
            let tag: LoadTag
            let model: MLModel
        }

        let loaded: [TaggedModel] = try await withThrowingTaskGroup(of: TaggedModel.self) { group in
            for (i, name) in decodeChunkNames.enumerated() {
                group.addTask {
                    let cfg = MLModelConfiguration()
                    cfg.computeUnits = computeUnits
                    let model = try Self.loadModelURL(reference: name, in: directory, configuration: cfg)
                    return TaggedModel(tag: .decode(i), model: model)
                }
            }
            if let prefillNames = prefillChunkNames {
                for (i, name) in prefillNames.enumerated() {
                    group.addTask {
                        let cfg = MLModelConfiguration()
                        cfg.computeUnits = computeUnits
                        let model = try Self.loadModelURL(reference: name, in: directory, configuration: cfg)
                        return TaggedModel(tag: .prefill(i), model: model)
                    }
                }
            }
            var results: [TaggedModel] = []
            for try await item in group {
                results.append(item)
            }
            return results
        }

        var decodeArr = Array<MLModel?>(repeating: nil, count: decodeChunkNames.count)
        var prefillArr = Array<MLModel?>(repeating: nil, count: prefillChunkNames?.count ?? 0)

        for item in loaded {
            switch item.tag {
            case .decode(let i): decodeArr[i] = item.model
            case .prefill(let i): prefillArr[i] = item.model
            }
        }

        let loadedDecodeChunks = decodeArr.compactMap { $0 }
        guard loadedDecodeChunks.count == decodeChunkNames.count else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }

        return PreloadedModels(
            chunks: loadedDecodeChunks,
            prefillChunks: prefillChunkNames != nil
                ? prefillArr.compactMap { $0 }
                : nil
        )
    }

    // MARK: - Designated init

    /// Designated init. Pass `preloaded` from the async factory to skip inline
    /// serial model loads; omit (or pass `nil`) to load serially.
    private init(bundle: ModelBundle, preloaded: PreloadedModels? = nil) throws {
        self.descriptor = bundle.descriptor
        let directory = bundle.directory
        let config = MLModelConfiguration()
        config.computeUnits = bundle.defaultComputeUnits

        func findModelURL(_ reference: String) -> URL? {
            Self.findModelURL(reference: reference, in: directory)
        }

        func loadModel(reference: String) throws -> MLModel {
            try Self.loadModelURL(reference: reference, in: directory, configuration: config)
        }

        func inferSequenceLength(
            model: MLModel,
            inputName: String,
            axis: Int,
            fallback: Int
        ) -> Int {
            guard
                let desc = model.modelDescription.inputDescriptionsByName[inputName],
                let constraint = desc.multiArrayConstraint
            else {
                return fallback
            }
            let shape = constraint.shape
            guard axis < shape.count else { return fallback }
            let value = shape[axis].intValue
            return value > 0 ? value : fallback
        }

        /// Reads the actual RoPE trailing-dim from a model input description.
        /// Returns `manifestDim` when the input is absent or has no shape
        /// constraint — the manifest value is used as the allocation hint and
        /// the model is assumed to accept whatever we pass.
        ///
        /// Throws `MochaRuntimeError.invalidModelDescription` when the model
        /// exposes a concrete shape AND that shape disagrees with `manifestDim`.
        /// This catches bundle/manifest mismatches at load time rather than at
        /// the first predict call.
        func inferRopeDim(
            model: MLModel,
            inputName: String,
            manifestDim: Int,
            label: String
        ) throws -> Int {
            guard
                let desc = model.modelDescription.inputDescriptionsByName[inputName],
                let constraint = desc.multiArrayConstraint
            else {
                return manifestDim
            }
            let shape = constraint.shape
            guard shape.count >= 4 else { return manifestDim }
            let modelDim = shape[3].intValue
            guard modelDim > 0 else { return manifestDim }
            guard modelDim == manifestDim else {
                throw MochaRuntimeError.invalidModelDescription(
                    "\(label): manifest derivedRopeDim=\(manifestDim) but model '\(inputName)' axis 3 = \(modelDim)"
                )
            }
            return modelDim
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

        func fillRopeArray(_ array: MLMultiArray, table: RopeTableStore.Table?, rowWidth: Int, sequenceLength: Int) {
            let destination = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
            memset(destination, 0, array.count * MemoryLayout<UInt16>.stride)

            guard let table else { return }
            let rowBytes = rowWidth * MemoryLayout<UInt16>.stride
            for position in 0..<sequenceLength {
                let offset = position * rowWidth
                let raw = UnsafeMutableRawBufferPointer(
                    start: destination.advanced(by: offset),
                    count: rowBytes
                )
                table.copyRow(at: position, into: raw)
            }
        }

        func makeDecodeRopeBank(
            table: RopeTableStore.Table?,
            rowWidth: Int,
            contextLength: Int
        ) throws -> [MLMultiArray] {
            try (0..<contextLength).map { position in
                let array = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: rowWidth)], dataType: .float16)
                let destination = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
                memset(destination, 0, array.count * MemoryLayout<UInt16>.stride)
                guard let table else { return array }
                let raw = UnsafeMutableRawBufferPointer(
                    start: destination,
                    count: rowWidth * MemoryLayout<UInt16>.stride
                )
                table.copyRow(at: position, into: raw)
                return array
            }
        }

        func makeOutputBacking(
            model: MLModel,
            featureName: String,
            fallbackShape: [NSNumber],
            fallbackDataType: MLMultiArrayDataType = .float16,
            preferIOSurface: Bool = false
        ) throws -> MLMultiArray {
            if let description = model.modelDescription.outputDescriptionsByName[featureName],
               let constraint = description.multiArrayConstraint {
                if preferIOSurface {
                    return try makeIOSurfaceArray(
                        shape: constraint.shape,
                        dataType: constraint.dataType
                    )
                }
                return try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            }
            if preferIOSurface {
                return try makeIOSurfaceArray(
                    shape: fallbackShape,
                    dataType: fallbackDataType
                )
            }
            return try MLMultiArray(shape: fallbackShape, dataType: fallbackDataType)
        }

        /// Create an IOSurface-backed MLMultiArray for zero-copy CPU↔ANE
        /// transfer on float16 tensors. Falls back to standard allocation for
        /// zero-sized shapes, non-float16 tensors, or IOSurface creation
        /// failure.
        func makeIOSurfaceArray(
            shape: [NSNumber],
            dataType: MLMultiArrayDataType,
            zeroInitialize: Bool = false
        ) throws -> MLMultiArray {
            let totalElements = shape.reduce(1) { $0 * $1.intValue }
            guard dataType == .float16, totalElements > 0, shape.count >= 2 else {
                let array = try MLMultiArray(shape: shape, dataType: dataType)
                if zeroInitialize {
                    memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
                }
                return array
            }

            let width = shape[shape.count - 1].intValue
            let height = totalElements / max(width, 1)

            var pixelBuffer: CVPixelBuffer?
            let attrs: [String: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as CFDictionary,
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            let status = CVPixelBufferCreate(
                kCFAllocatorDefault,
                width,
                height,
                kCVPixelFormatType_OneComponent16Half,
                attrs as CFDictionary,
                &pixelBuffer
            )
            guard status == kCVReturnSuccess, let pb = pixelBuffer else {
                let array = try MLMultiArray(shape: shape, dataType: dataType)
                if zeroInitialize {
                    memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
                }
                return array
            }

            if zeroInitialize {
                CVPixelBufferLockBaseAddress(pb, [])
                memset(CVPixelBufferGetBaseAddress(pb)!, 0, CVPixelBufferGetDataSize(pb))
                CVPixelBufferUnlockBaseAddress(pb, [])
            }
            return try MLMultiArray(pixelBuffer: pb, shape: shape)
        }

        let decodeChunkNames = bundle.manifest.decode?.chunks ?? []
        guard !decodeChunkNames.isEmpty else { throw MochaRuntimeError.chunkedModelsNotFound }
        let prefillChunkNames = bundle.manifest.prefill?.chunks

        // Assign chunk arrays — from preloaded factory or serial inline load.
        if let preloaded {
            self.chunks = preloaded.chunks
            self.prefillChunks = preloaded.prefillChunks
        } else {
            self.chunks = try decodeChunkNames.map { name in
                try loadModel(reference: name)
            }
            if let prefillChunkNames {
                self.prefillChunks = try prefillChunkNames.map { name in
                    try loadModel(reference: name)
                }
            } else {
                self.prefillChunks = nil
            }
        }

        // chunks[0] is the first decode chunk; used for shape inference.
        // For legacy 4-chunk bundles: chunks[0]=chunk1, chunks[3]=chunk4 (same semantics).
        let chunk0 = chunks[0]
        let chunkLast = chunks[chunks.count - 1]

        let longContextLength = inferSequenceLength(
            model: chunk0,
            inputName: "causal_mask_full",
            axis: 3,
            fallback: bundle.descriptor.contextLength
        )
        let fullKVLength = inferSequenceLength(
            model: chunk0,
            inputName: "K_full_in",
            axis: 2,
            fallback: longContextLength
        )
        let chunk4ContextLength = inferSequenceLength(
            model: chunkLast,
            inputName: "causal_mask_full",
            axis: 3,
            fallback: bundle.descriptor.contextLength
        )
        let slidingWindow = inferSequenceLength(
            model: chunk0,
            inputName: "K_sliding_in",
            axis: 2,
            fallback: max(bundle.descriptor.slidingWindow, 1)
        )

        // Verify manifest-derived RoPE dims against actual chunk0 input shapes.
        // inferRopeDim returns the manifest value when the model has no concrete
        // shape constraint, and throws if the model has a different concrete shape.
        let verifiedRopeDimSliding = try inferRopeDim(
            model: chunk0,
            inputName: "cos_sliding",
            manifestDim: bundle.manifest.derivedRopeDimSliding,
            label: "chunk1"
        )
        let verifiedRopeDimFull = try inferRopeDim(
            model: chunk0,
            inputName: "cos_full",
            manifestDim: bundle.manifest.derivedRopeDimFull,
            label: "chunk1"
        )

        self.decodeContextLength = chunk4ContextLength
        self.fullKVLength = fullKVLength
        self.chunk4ContextLength = chunk4ContextLength
        self.slidingWindow = max(slidingWindow, 1)
        self.ropeTables = bundle.ropeTables

        for (i, chunk) in chunks.enumerated() {
            try validateDecodeTokenStep(chunk, label: "chunk\(i + 1)")
        }

        if let prefillFirst = prefillChunks?.first,
           let constraint = prefillFirst.modelDescription
            .inputDescriptionsByName["hidden_states"]?.multiArrayConstraint,
           constraint.shape.count >= 3 {
            let modelPrefillLength = constraint.shape[1].intValue
            if let manifestPrefillLength = bundle.manifest.prefill?.sequenceLength,
               modelPrefillLength != manifestPrefillLength {
                throw MochaRuntimeError.invalidModelDescription("prefill.hidden_states[1]")
            }
        }

        if let manifestPrefillLength = bundle.manifest.prefill?.sequenceLength {
            self.prefillSequenceLength = manifestPrefillLength
        } else {
            self.prefillSequenceLength = 0
        }

        let trailingDim = ChunkedModelSessionDriver.kvTrailingDim(for: bundle.manifest)
        func zeros(slots: Int, sequenceLength: Int) throws -> MLMultiArray {
            try makeIOSurfaceArray(
                shape: [
                    NSNumber(value: slots),
                    1,
                    NSNumber(value: sequenceLength),
                    NSNumber(value: trailingDim)
                ],
                dataType: .float16,
                zeroInitialize: true
            )
        }

        // Per-chunk K/V buffer arrays. Slot counts are manifest-driven.
        // For gemma4-e2b (no chunk_topology in manifest), the helpers fall back to:
        //   chunk 0: slidingLayerCount=7, globalLayerCount=1
        //   chunk 1: slidingLayerCount=5, globalLayerCount=2
        //   chunks 2-3: same as chunk 1 (5 sliding, 2 global)
        // Each chunk gets independent MLMultiArray instances — the kv14 cross-chunk
        // sharing in gemma4-e2b is handled via applyChunk4Prefix + decodeChunk4KV14K/V,
        // NOT by sharing chunkFullK/chunkSlidingK instances.
        let manifest = bundle.manifest
        let chunkCount = chunks.count
        var slidingKArrays: [MLMultiArray] = []
        var slidingVArrays: [MLMultiArray] = []
        var fullKArrays: [MLMultiArray] = []
        var fullVArrays: [MLMultiArray] = []
        for i in 0..<chunkCount {
            let slidingSlots = manifest.slidingLayerCount(forChunkIndex: i)
            let globalSlots = manifest.globalLayerCount(forChunkIndex: i)
            slidingKArrays.append(try zeros(slots: slidingSlots, sequenceLength: self.slidingWindow))
            slidingVArrays.append(try zeros(slots: slidingSlots, sequenceLength: self.slidingWindow))
            if globalSlots > 0 {
                fullKArrays.append(try zeros(slots: globalSlots, sequenceLength: self.fullKVLength))
                fullVArrays.append(try zeros(slots: globalSlots, sequenceLength: self.fullKVLength))
            } else {
                // Placeholder zero-slot array — never fed to Core ML.
                fullKArrays.append(try zeros(slots: 0, sequenceLength: 0))
                fullVArrays.append(try zeros(slots: 0, sequenceLength: 0))
            }
        }
        self.chunkSlidingK = slidingKArrays
        self.chunkSlidingV = slidingVArrays
        self.chunkFullK = fullKArrays
        self.chunkFullV = fullVArrays

        self.decodeHiddenIn = try MLMultiArray(
            shape: [1, 1, NSNumber(value: bundle.descriptor.hiddenSize)],
            dataType: .float16
        )
        self.decodePerLayerRaw = try MLMultiArray(
            shape: [1, 1, NSNumber(value: max(bundle.descriptor.perLayerDim * bundle.descriptor.numLayers, 0))],
            dataType: .float16
        )
        self.decodeMaskFull = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: self.fullKVLength)],
            dataType: .float16
        )
        self.decodeMaskSliding = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: self.slidingWindow)],
            dataType: .float16
        )
        self.decodeUpdateMask = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.fullKVLength), 1],
            dataType: .float16
        )
        self.decodeChunk4MaskFull = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: self.chunk4ContextLength)],
            dataType: .float16
        )
        self.decodeChunk4UpdateMask = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.chunk4ContextLength), 1],
            dataType: .float16
        )
        let ropeDimSliding = NSNumber(value: verifiedRopeDimSliding)
        let ropeDimFull    = NSNumber(value: verifiedRopeDimFull)
        self.decodeCosS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
        self.decodeSinS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
        self.decodeCosF = try MLMultiArray(shape: [1, 1, 1, ropeDimFull], dataType: .float16)
        self.decodeSinF = try MLMultiArray(shape: [1, 1, 1, ropeDimFull], dataType: .float16)

        self.prefillHiddenIn = try MLMultiArray(
            shape: [1, NSNumber(value: self.prefillSequenceLength), NSNumber(value: bundle.descriptor.hiddenSize)],
            dataType: .float16
        )
        self.prefillPerLayerRaw = try MLMultiArray(
            shape: [1, NSNumber(value: self.prefillSequenceLength), NSNumber(value: max(bundle.descriptor.perLayerDim * bundle.descriptor.numLayers, 0))],
            dataType: .float16
        )
        self.prefillCausalMask = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.prefillSequenceLength), NSNumber(value: self.prefillSequenceLength)],
            dataType: .float16
        )
        self.prefillLastPositionMask = try MLMultiArray(
            shape: [1, NSNumber(value: self.prefillSequenceLength), 1],
            dataType: .float16
        )
        self.prefillCosS = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimSliding],
            dataType: .float16
        )
        self.prefillSinS = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimSliding],
            dataType: .float16
        )
        self.prefillCosF = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimFull],
            dataType: .float16
        )
        self.prefillSinF = try MLMultiArray(
            shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimFull],
            dataType: .float16
        )

        self.decodeHiddenOut1 = try makeOutputBacking(
            model: chunks[0],
            featureName: "hidden_states_out",
            fallbackShape: self.decodeHiddenIn.shape
        )
        self.decodePerLayerCombined = try makeOutputBacking(
            model: chunks[0],
            featureName: "per_layer_combined_out",
            fallbackShape: self.decodePerLayerRaw.shape
        )
        self.decodeHiddenOut2 = try makeOutputBacking(
            model: chunks[chunks.count >= 2 ? 1 : 0],
            featureName: "hidden_states_out",
            fallbackShape: self.decodeHiddenIn.shape
        )
        self.decodeKV13K = try makeOutputBacking(
            model: chunks[chunks.count >= 2 ? 1 : 0],
            featureName: "kv13_k",
            fallbackShape: [1, 1, 1, 256]
        )
        self.decodeKV13V = try makeOutputBacking(
            model: chunks[chunks.count >= 2 ? 1 : 0],
            featureName: "kv13_v",
            fallbackShape: [1, 1, 1, 256]
        )
        self.decodeKV14K = try makeOutputBacking(
            model: chunks[chunks.count >= 2 ? 1 : 0],
            featureName: "kv14_k",
            fallbackShape: [1, 1, 1, 512]
        )
        self.decodeKV14V = try makeOutputBacking(
            model: chunks[chunks.count >= 2 ? 1 : 0],
            featureName: "kv14_v",
            fallbackShape: [1, 1, 1, 512]
        )
        self.decodeChunk4KV14K = try makeOutputBacking(
            model: chunks[chunks.count - 1],
            featureName: "kv14_k",
            fallbackShape: [1, 1, NSNumber(value: self.chunk4ContextLength), 512]
        )
        self.decodeChunk4KV14V = try makeOutputBacking(
            model: chunks[chunks.count - 1],
            featureName: "kv14_v",
            fallbackShape: [1, 1, NSNumber(value: self.chunk4ContextLength), 512]
        )
        self.decodeHiddenOut3 = try makeOutputBacking(
            model: chunks[chunks.count >= 3 ? 2 : 0],
            featureName: "hidden_states_out",
            fallbackShape: self.decodeHiddenIn.shape
        )

        fillRopeArray(self.prefillCosS, table: ropeTables?.slidingCos, rowWidth: verifiedRopeDimSliding, sequenceLength: self.prefillSequenceLength)
        fillRopeArray(self.prefillSinS, table: ropeTables?.slidingSin, rowWidth: verifiedRopeDimSliding, sequenceLength: self.prefillSequenceLength)
        fillRopeArray(self.prefillCosF, table: ropeTables?.fullCos, rowWidth: verifiedRopeDimFull, sequenceLength: self.prefillSequenceLength)
        fillRopeArray(self.prefillSinF, table: ropeTables?.fullSin, rowWidth: verifiedRopeDimFull, sequenceLength: self.prefillSequenceLength)

        let decodeStaticInputs: [String: MLFeatureValue] = [
            "causal_mask_full": MLFeatureValue(multiArray: decodeMaskFull),
            "causal_mask_sliding": MLFeatureValue(multiArray: decodeMaskSliding),
            "update_mask": MLFeatureValue(multiArray: decodeUpdateMask),
            "cos_s": MLFeatureValue(multiArray: decodeCosS),
            "sin_s": MLFeatureValue(multiArray: decodeSinS),
            "cos_f": MLFeatureValue(multiArray: decodeCosF),
            "sin_f": MLFeatureValue(multiArray: decodeSinF),
        ]

        self.usesChunkTopology = bundle.manifest.chunkTopology != nil

        // Per-chunk global layer counts captured for use in decodeWithChunkArray.
        self.chunkGlobalLayerCounts = (0..<chunkCount).map {
            bundle.manifest.globalLayerCount(forChunkIndex: $0)
        }

        // --- Intermediate hidden-state arrays for the generic N-chunk path (Task 4) ---
        // Allocated only for topology-bearing bundles. For legacy bundles the arrays
        // are empty and never accessed (the legacy path does not use intermediate hidden states).
        if bundle.manifest.chunkTopology != nil {
            let hiddenShape: [NSNumber] = [1, 1, NSNumber(value: bundle.descriptor.hiddenSize)]
            let decodeIntermediateCount = max(chunkCount - 1, 0)
            self.decodeIntermediateHiddenStates = try (0..<decodeIntermediateCount).map { _ in
                let arr = try MLMultiArray(shape: hiddenShape, dataType: .float16)
                memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
                return arr
            }
            let prefillCount = bundle.manifest.prefill?.chunks.count ?? 0
            let prefillIntermediateCount = max(prefillCount - 1, 0)
            if prefillIntermediateCount > 0 && self.prefillSequenceLength > 0 {
                let prefillShape: [NSNumber] = [1, NSNumber(value: self.prefillSequenceLength), NSNumber(value: bundle.descriptor.hiddenSize)]
                self.prefillIntermediateHiddenStates = try (0..<prefillIntermediateCount).map { _ in
                    let arr = try MLMultiArray(shape: prefillShape, dataType: .float16)
                    memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
                    return arr
                }
                // Shared per_layer_combined accumulator for topology-driven prefill.
                // Shape mirrors prefillPerLayerRaw: [1, prefillSeqLen, numLayers * perLayerDim].
                let perLayerCombinedShape = prefillPerLayerRaw.shape
                let prefillTopo = try MLMultiArray(shape: perLayerCombinedShape, dataType: .float16)
                memset(prefillTopo.dataPointer, 0, prefillTopo.count * MemoryLayout<UInt16>.stride)
                self.prefillTopoPerLayerCombined = prefillTopo
            } else {
                self.prefillIntermediateHiddenStates = []
                self.prefillTopoPerLayerCombined = nil
            }
        } else {
            self.decodeIntermediateHiddenStates = []
            self.prefillIntermediateHiddenStates = []
            self.prefillTopoPerLayerCombined = nil
        }

        // Build the generic input/option arrays used by decodeWithChunkArray.
        // For topology bundles: each chunk gets causal masks + its own K/V arrays.
        // For legacy bundles (no chunkTopology): mirror the named-property inputs/options.
        if bundle.manifest.chunkTopology != nil {
            // Topology-driven path: K/V buffers come from chunkSlidingK/V and chunkFullK/V.
            // The kv14 cross-chunk sharing pattern does NOT apply here.
            // Task 4: intermediate hidden_states are now wired via decodeIntermediateHiddenStates.
            // Chunk 0: hidden_states = decodeHiddenIn, per_layer_raw = decodePerLayerRaw.
            // Chunk i (i > 0): hidden_states = decodeIntermediateHiddenStates[i-1], per_layer_combined = decodePerLayerCombined.
            // Output backing: chunk i (i < lastIndex): hidden_states_out = decodeIntermediateHiddenStates[i].
            // Output backing: chunk 0: per_layer_combined_out = decodePerLayerCombined (shared accumulator).
            var inputsArray: [MutableFeatureProvider] = []
            var optionsArray: [MLPredictionOptions?] = []
            let chunkCountTopology = chunks.count
            let lastChunkIdx = chunkCountTopology - 1
            for i in 0..<chunkCountTopology {
                let isFirst = (i == 0)
                let isLast = (i == lastChunkIdx)
                var storage = decodeStaticInputs
                if isFirst {
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeHiddenIn)
                    storage["per_layer_raw"] = MLFeatureValue(multiArray: decodePerLayerRaw)
                } else {
                    // Chain: this chunk's hidden_states come from the previous chunk's output.
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeIntermediateHiddenStates[i - 1])
                    storage["per_layer_combined"] = MLFeatureValue(multiArray: decodePerLayerCombined)
                }
                storage["K_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingK[i])
                storage["V_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingV[i])
                if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                    storage["K_full_in"] = MLFeatureValue(multiArray: chunkFullK[i])
                    storage["V_full_in"] = MLFeatureValue(multiArray: chunkFullV[i])
                }
                inputsArray.append(MutableFeatureProvider(storage: storage))
                if !isLast {
                    let opts = MLPredictionOptions()
                    // Wire hidden_states_out → the intermediate buffer for the next chunk.
                    opts.outputBackings["hidden_states_out"] = decodeIntermediateHiddenStates[i]
                    // First chunk also emits per_layer_combined_out → the shared accumulator.
                    if isFirst {
                        opts.outputBackings["per_layer_combined_out"] = decodePerLayerCombined
                    }
                    optionsArray.append(opts)
                } else {
                    optionsArray.append(nil)
                }
            }
            self.decodeChunkInputs = inputsArray
            self.decodeChunkOptions = optionsArray
        } else {
            // Legacy path (no topology): build inputs/options from arrays, preserving
            // exact gemma4-e2b 4-chunk kv13/kv14 wiring.
            // chunk0: hidden_states=decodeHiddenIn, K/V sliding/full from chunkSlidingK[0]/chunkFullK[0]
            // chunk1: hidden_states=decodeHiddenOut1, K/V sliding/full from chunkSlidingK[1]/chunkFullK[1]
            // chunk2 (kv13/kv14 consumer): no K_sliding_in/K_full_in; reads passthrough kv13/kv14 tensors
            // chunk3 (last): uses decodeChunk4MaskFull + decodeChunk4KV14K/V (filled by applyChunk4Prefix)
            let chunk0Inputs = MutableFeatureProvider(storage: decodeStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: decodeHiddenIn),
                "per_layer_raw": MLFeatureValue(multiArray: decodePerLayerRaw),
                "K_sliding_in": MLFeatureValue(multiArray: chunkSlidingK[0]),
                "V_sliding_in": MLFeatureValue(multiArray: chunkSlidingV[0]),
                "K_full_in": MLFeatureValue(multiArray: chunkFullK[0]),
                "V_full_in": MLFeatureValue(multiArray: chunkFullV[0]),
            ]) { _, new in new })
            let chunk1Inputs = MutableFeatureProvider(storage: decodeStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: decodeHiddenOut1),
                "per_layer_combined": MLFeatureValue(multiArray: decodePerLayerCombined),
                "K_sliding_in": MLFeatureValue(multiArray: chunkSlidingK[1]),
                "V_sliding_in": MLFeatureValue(multiArray: chunkSlidingV[1]),
                "K_full_in": MLFeatureValue(multiArray: chunkFullK[1]),
                "V_full_in": MLFeatureValue(multiArray: chunkFullV[1]),
            ]) { _, new in new })
            let chunk2Inputs = MutableFeatureProvider(storage: decodeStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: decodeHiddenOut2),
                "per_layer_combined": MLFeatureValue(multiArray: decodePerLayerCombined),
                "kv13_k": MLFeatureValue(multiArray: decodeKV13K),
                "kv13_v": MLFeatureValue(multiArray: decodeKV13V),
                "kv14_k": MLFeatureValue(multiArray: decodeKV14K),
                "kv14_v": MLFeatureValue(multiArray: decodeKV14V),
            ]) { _, new in new })
            let chunk4StaticInputs: [String: MLFeatureValue] = [
                "causal_mask_full": MLFeatureValue(multiArray: decodeChunk4MaskFull),
                "causal_mask_sliding": MLFeatureValue(multiArray: decodeMaskSliding),
                "update_mask": MLFeatureValue(multiArray: decodeChunk4UpdateMask),
                "cos_s": MLFeatureValue(multiArray: decodeCosS),
                "sin_s": MLFeatureValue(multiArray: decodeSinS),
                "cos_f": MLFeatureValue(multiArray: decodeCosF),
                "sin_f": MLFeatureValue(multiArray: decodeSinF),
            ]
            let chunk3Inputs = MutableFeatureProvider(storage: chunk4StaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: decodeHiddenOut3),
                "per_layer_combined": MLFeatureValue(multiArray: decodePerLayerCombined),
                "kv13_k": MLFeatureValue(multiArray: decodeKV13K),
                "kv13_v": MLFeatureValue(multiArray: decodeKV13V),
                "kv14_k": MLFeatureValue(multiArray: decodeChunk4KV14K),
                "kv14_v": MLFeatureValue(multiArray: decodeChunk4KV14V),
            ]) { _, new in new })
            let chunk0Options = MLPredictionOptions()
            chunk0Options.outputBackings = [
                "hidden_states_out": decodeHiddenOut1,
                "per_layer_combined_out": decodePerLayerCombined,
            ]
            let chunk1Options = MLPredictionOptions()
            chunk1Options.outputBackings = [
                "hidden_states_out": decodeHiddenOut2,
                "kv13_k": decodeKV13K,
                "kv13_v": decodeKV13V,
                "kv14_k": decodeKV14K,
                "kv14_v": decodeKV14V,
            ]
            let chunk2Options = MLPredictionOptions()
            chunk2Options.outputBackings = [
                "hidden_states_out": decodeHiddenOut3,
            ]
            self.decodeChunkInputs = [chunk0Inputs, chunk1Inputs, chunk2Inputs, chunk3Inputs]
            self.decodeChunkOptions = [chunk0Options, chunk1Options, chunk2Options, nil]
        }

        let prefillStaticInputs: [String: MLFeatureValue] = [
            "causal_mask": MLFeatureValue(multiArray: prefillCausalMask),
            "cos_s": MLFeatureValue(multiArray: prefillCosS),
            "sin_s": MLFeatureValue(multiArray: prefillSinS),
            "cos_f": MLFeatureValue(multiArray: prefillCosF),
            "sin_f": MLFeatureValue(multiArray: prefillSinF),
        ]

        // Build legacy prefill optional backing arrays (used only when !usesChunkTopology).
        let hasAllPrefillModels = prefillChunks?.isEmpty == false
        if hasAllPrefillModels, let prefillModelsArr = prefillChunks {
            let pc0 = prefillModelsArr[0]
            let pc1 = prefillModelsArr.count >= 2 ? prefillModelsArr[1] : pc0
            let pc2 = prefillModelsArr.count >= 3 ? prefillModelsArr[2] : pc0
            let hiddenOut1 = try makeOutputBacking(
                model: pc0,
                featureName: "hidden_states_out",
                fallbackShape: self.prefillHiddenIn.shape
            )
            let perLayerCombined = try makeOutputBacking(
                model: pc0,
                featureName: "per_layer_combined_out",
                fallbackShape: self.prefillPerLayerRaw.shape
            )
            let hiddenOut2 = try makeOutputBacking(
                model: pc1,
                featureName: "hidden_states_out",
                fallbackShape: self.prefillHiddenIn.shape
            )
            let kv13K = try makeOutputBacking(
                model: pc1,
                featureName: "kv13_k",
                fallbackShape: [1, NSNumber(value: self.prefillSequenceLength), 256]
            )
            let kv13V = try makeOutputBacking(
                model: pc1,
                featureName: "kv13_v",
                fallbackShape: [1, NSNumber(value: self.prefillSequenceLength), 256]
            )
            let kv14K = try makeOutputBacking(
                model: pc1,
                featureName: "kv14_k",
                fallbackShape: [1, NSNumber(value: self.prefillSequenceLength), 512]
            )
            let kv14V = try makeOutputBacking(
                model: pc1,
                featureName: "kv14_v",
                fallbackShape: [1, NSNumber(value: self.prefillSequenceLength), 512]
            )
            let hiddenOut3 = try makeOutputBacking(
                model: pc2,
                featureName: "hidden_states_out",
                fallbackShape: self.prefillHiddenIn.shape
            )

            self.prefillHiddenOut1 = hiddenOut1
            self.prefillPerLayerCombined = perLayerCombined
            self.prefillHiddenOut2 = hiddenOut2
            self.prefillKV13K = kv13K
            self.prefillKV13V = kv13V
            self.prefillKV14K = kv14K
            self.prefillKV14V = kv14V
            self.prefillHiddenOut3 = hiddenOut3
        } else {
            self.prefillHiddenOut1 = nil
            self.prefillPerLayerCombined = nil
            self.prefillHiddenOut2 = nil
            self.prefillKV13K = nil
            self.prefillKV13V = nil
            self.prefillKV14K = nil
            self.prefillKV14V = nil
            self.prefillHiddenOut3 = nil
        }

        // Build prefill chunk inputs/options arrays.
        // For topology bundles: generic array path, K/V buffers from chunkSlidingK/V, chunkFullK/V.
        // For legacy bundles (no chunkTopology): named kv13/kv14 wiring exactly preserved.
        if bundle.manifest.chunkTopology != nil, let prefillModels = self.prefillChunks {
            // Topology-driven prefill: K/V buffers write directly into chunkSlidingK/V and
            // chunkFullK/V so decode can read them on the first decode step.
            // Task 4: intermediate hidden_states are now wired via prefillIntermediateHiddenStates.
            // Chunk 0: hidden_states = prefillHiddenIn, per_layer_raw = prefillPerLayerRaw.
            // Chunk i (i > 0): hidden_states = prefillIntermediateHiddenStates[i-1], per_layer_combined.
            // Output backing: chunk i (i < lastIndex): hidden_states_out = prefillIntermediateHiddenStates[i].
            // Output backing: chunk 0: per_layer_combined_out = prefillTopoPerLayerCombined.
            let prefillCount = prefillModels.count
            var prefillInputsArray: [MutableFeatureProvider] = []
            var prefillOptionsArray: [MLPredictionOptions?] = []
            let prefillLastIdx = prefillCount - 1
            // Use the prefill-specific per_layer_combined accumulator if available,
            // otherwise fall back to the decode-path accumulator (same shape for 4-chunk bundles).
            let prefillPerLayerCombinedBuf: MLMultiArray = prefillTopoPerLayerCombined ?? decodePerLayerCombined
            for i in 0..<prefillCount {
                let isFirst = (i == 0)
                let isLast = (i == prefillLastIdx)
                var storage = prefillStaticInputs
                if isFirst {
                    storage["hidden_states"] = MLFeatureValue(multiArray: prefillHiddenIn)
                    storage["per_layer_raw"] = MLFeatureValue(multiArray: prefillPerLayerRaw)
                } else {
                    // Chain: this chunk's hidden_states come from the previous chunk's output.
                    storage["hidden_states"] = MLFeatureValue(multiArray: prefillIntermediateHiddenStates[i - 1])
                    storage["per_layer_combined"] = MLFeatureValue(multiArray: prefillPerLayerCombinedBuf)
                }
                // Each chunk reads its own sliding K/V cache.
                if i < chunkSlidingK.count {
                    storage["K_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingK[i])
                    storage["V_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingV[i])
                }
                // Full-attention K/V for chunks that have global layers.
                let globalSlots = i < chunkGlobalLayerCounts.count ? chunkGlobalLayerCounts[i] : 0
                if globalSlots > 0, i < chunkFullK.count {
                    storage["K_full_in"] = MLFeatureValue(multiArray: chunkFullK[i])
                    storage["V_full_in"] = MLFeatureValue(multiArray: chunkFullV[i])
                }
                // Last chunk needs last_position_mask for logit extraction.
                if isLast {
                    storage["last_position_mask"] = MLFeatureValue(multiArray: prefillLastPositionMask)
                }
                prefillInputsArray.append(MutableFeatureProvider(storage: storage))
                if !isLast {
                    // Non-final chunks: wire hidden_states_out and K/V outputs.
                    let opts = MLPredictionOptions()
                    // Wire hidden_states_out → intermediate buffer for the next chunk.
                    opts.outputBackings["hidden_states_out"] = prefillIntermediateHiddenStates[i]
                    // First chunk emits per_layer_combined_out → shared accumulator.
                    if isFirst {
                        opts.outputBackings["per_layer_combined_out"] = prefillPerLayerCombinedBuf
                    }
                    prefillOptionsArray.append(opts)
                } else {
                    prefillOptionsArray.append(nil)
                }
            }
            self.prefillChunkInputs = prefillInputsArray
            self.prefillChunkOptions = prefillOptionsArray
        } else if !usesChunkTopology,
                  let prefillModelsArr = prefillChunks,
                  prefillModelsArr.count == 4,
                  let ho1 = prefillHiddenOut1,
                  let plc = prefillPerLayerCombined,
                  let ho2 = prefillHiddenOut2,
                  let k13k = prefillKV13K, let k13v = prefillKV13V,
                  let k14k = prefillKV14K, let k14v = prefillKV14V,
                  let ho3 = prefillHiddenOut3 {
            // Legacy 4-chunk prefill path: build inputs/options that mirror the old
            // named prefillChunk1–4Inputs / prefillChunk1–3Options exactly.
            let p0i = MutableFeatureProvider(storage: prefillStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: prefillHiddenIn),
                "per_layer_raw": MLFeatureValue(multiArray: prefillPerLayerRaw),
            ]) { _, new in new })
            let p1i = MutableFeatureProvider(storage: prefillStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: ho1),
                "per_layer_combined": MLFeatureValue(multiArray: plc),
            ]) { _, new in new })
            let p2i = MutableFeatureProvider(storage: prefillStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: ho2),
                "per_layer_combined": MLFeatureValue(multiArray: plc),
                "kv13_k": MLFeatureValue(multiArray: k13k),
                "kv13_v": MLFeatureValue(multiArray: k13v),
                "kv14_k": MLFeatureValue(multiArray: k14k),
                "kv14_v": MLFeatureValue(multiArray: k14v),
            ]) { _, new in new })
            let p3i = MutableFeatureProvider(storage: prefillStaticInputs.merging([
                "hidden_states": MLFeatureValue(multiArray: ho3),
                "per_layer_combined": MLFeatureValue(multiArray: plc),
                "last_position_mask": MLFeatureValue(multiArray: prefillLastPositionMask),
                "kv13_k": MLFeatureValue(multiArray: k13k),
                "kv13_v": MLFeatureValue(multiArray: k13v),
                "kv14_k": MLFeatureValue(multiArray: k14k),
                "kv14_v": MLFeatureValue(multiArray: k14v),
            ]) { _, new in new })
            let p0o = MLPredictionOptions()
            p0o.outputBackings = ["hidden_states_out": ho1, "per_layer_combined_out": plc]
            let p1o = MLPredictionOptions()
            p1o.outputBackings = [
                "hidden_states_out": ho2,
                "kv13_k": k13k, "kv13_v": k13v,
                "kv14_k": k14k, "kv14_v": k14v,
            ]
            let p2o = MLPredictionOptions()
            p2o.outputBackings = ["hidden_states_out": ho3]
            self.prefillChunkInputs = [p0i, p1i, p2i, p3i]
            self.prefillChunkOptions = [p0o, p1o, p2o, nil]
        } else {
            self.prefillChunkInputs = nil
            self.prefillChunkOptions = nil
        }

        // Cache raw pointers + lengths for every hot-path MLMultiArray so
        // the decode step avoids repeated Obj-C message sends. MLMultiArrays
        // hold their storage for the lifetime of the driver — the pointer
        // is stable across predictions.
        self.decodeMaskFullLength = decodeMaskFull.count
        self.decodeMaskFullPointer = decodeMaskFull.dataPointer.bindMemory(
            to: UInt16.self, capacity: decodeMaskFullLength
        )
        self.decodeMaskSlidingLength = decodeMaskSliding.count
        self.decodeMaskSlidingPointer = decodeMaskSliding.dataPointer.bindMemory(
            to: UInt16.self, capacity: decodeMaskSlidingLength
        )
        self.decodeUpdateMaskLength = decodeUpdateMask.shape[2].intValue
        self.decodeUpdateMaskPointer = decodeUpdateMask.dataPointer.bindMemory(
            to: UInt16.self, capacity: decodeUpdateMaskLength
        )
        self.decodeChunk4MaskFullLength = decodeChunk4MaskFull.count
        self.decodeChunk4MaskFullPointer = decodeChunk4MaskFull.dataPointer.bindMemory(
            to: UInt16.self, capacity: decodeChunk4MaskFullLength
        )
        self.decodeChunk4UpdateMaskLength = decodeChunk4UpdateMask.shape[2].intValue
        self.decodeChunk4UpdateMaskPointer = decodeChunk4UpdateMask.dataPointer.bindMemory(
            to: UInt16.self, capacity: decodeChunk4UpdateMaskLength
        )
        self.decodeCosSRowBytes = decodeCosS.count * MemoryLayout<UInt16>.stride
        self.decodeSinSRowBytes = decodeSinS.count * MemoryLayout<UInt16>.stride
        self.decodeCosFRowBytes = decodeCosF.count * MemoryLayout<UInt16>.stride
        self.decodeSinFRowBytes = decodeSinF.count * MemoryLayout<UInt16>.stride
        self.decodeCosSRawPointer = decodeCosS.dataPointer
        self.decodeSinSRawPointer = decodeSinS.dataPointer
        self.decodeCosFRawPointer = decodeCosF.dataPointer
        self.decodeSinFRawPointer = decodeSinF.dataPointer

        // BUG 6 fix: cache chunkFullK/V raw pointers and counts. Only valid for topology
        // bundles that use these arrays — for legacy bundles they are zero-slot placeholders
        // so binding is harmless (capacity 0). Pointers remain stable for the driver lifetime.
        if usesChunkTopology {
            var kPointers: [UnsafeMutablePointer<UInt16>] = []
            var kLengths: [Int] = []
            var vPointers: [UnsafeMutablePointer<UInt16>] = []
            var vLengths: [Int] = []
            for i in 0..<fullKArrays.count {
                let kArr = fullKArrays[i]
                let vArr = fullVArrays[i]
                kPointers.append(kArr.count > 0
                    ? kArr.dataPointer.bindMemory(to: UInt16.self, capacity: kArr.count)
                    : UnsafeMutablePointer<UInt16>.allocate(capacity: 0))
                kLengths.append(kArr.count)
                vPointers.append(vArr.count > 0
                    ? vArr.dataPointer.bindMemory(to: UInt16.self, capacity: vArr.count)
                    : UnsafeMutablePointer<UInt16>.allocate(capacity: 0))
                vLengths.append(vArr.count)
            }
            self.chunkFullKPointers = kPointers
            self.chunkFullKLengths = kLengths
            self.chunkFullVPointers = vPointers
            self.chunkFullVLengths = vLengths
        }

        diagnostics.setNote("runtime.contract.runtime_mode", value: bundle.runtimeMode.rawValue)
        diagnostics.setNote("runtime.contract.supports_dynamic_context", value: "false")
        diagnostics.setNote("runtime.contract.decode_step_tokens", value: "1")
        diagnostics.setNote("runtime.contract.context_length", value: "\(bundle.descriptor.contextLength)")
        diagnostics.setNote("runtime.contract.kv_cache_mode", value: "explicit_io")
        diagnostics.setNote("runtime.contract.sliding_window", value: "\(self.slidingWindow)")
        diagnostics.setNote("runtime.contract.prefill_sequence_length", value: "\(self.prefillSequenceLength)")

        // Cache KV dimensions for extract helper — avoids per-step manifest lookups.
        self.kvHeadsCached = bundle.manifest.derivedNumKVHeads
        self.headDimCached = bundle.manifest.derivedHeadDim

        // MARK: - TQ global-layer cache init (Phase 2 — Plan 10 Task 1)
        // Activated only when the manifest declares turbo_quant.enabled=true AND
        // chunkTopology is present (we need per-chunk global layer counts to
        // size the caches correctly).
        if let tqConfig = bundle.manifest.turboQuant,
           tqConfig.enabled == true,
           let topology = bundle.manifest.chunkTopology
        {
            let keyBits = tqConfig.resolvedKeyBits ?? 4
            let valueBits = tqConfig.resolvedValueBits ?? 4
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

            let kvHeads = bundle.manifest.derivedNumKVHeads
            let headDim = bundle.manifest.derivedHeadDim

            var globalK = [CompressedKVCache]()
            var globalV = [CompressedKVCache]()
            var maxGlobalLayersPerChunk = 0
            var totalGlobalLayers = 0
            for chunkEntry in topology.chunks {
                let n = chunkEntry.globalLayers.count
                maxGlobalLayersPerChunk = max(maxGlobalLayersPerChunk, n)
                totalGlobalLayers += n
                globalK.append(CompressedKVCache(
                    layerCount: n,
                    kvHeads: kvHeads,
                    contextLength: bundle.descriptor.contextLength,
                    headDim: headDim,
                    storageMode: keyStorageMode,
                    skipLayerIndices: []
                ))
                globalV.append(CompressedKVCache(
                    layerCount: n,
                    kvHeads: kvHeads,
                    contextLength: bundle.descriptor.contextLength,
                    headDim: headDim,
                    storageMode: valueStorageMode,
                    skipLayerIndices: []
                ))
            }

            self.compressedGlobalK = globalK
            self.compressedGlobalV = globalV

            // BUG 3: cache the compressed/sliding totals at init so decode steps read
            // pre-computed constants instead of calling storageStats() per token.
            self.globalCompressedBytesTotalCached =
                globalK.reduce(0) { $0 + $1.storageStats().totalCompressedBytes }
                + globalV.reduce(0) { $0 + $1.storageStats().totalCompressedBytes }
            // chunkSlidingK/V are already assigned from slidingKArrays/slidingVArrays earlier in init.
            self.slidingKVBytesTotalCached =
                slidingKArrays.reduce(0) { $0 + $1.count * MemoryLayout<UInt16>.stride }
                + slidingVArrays.reduce(0) { $0 + $1.count * MemoryLayout<UInt16>.stride }

            let scratchSize = maxGlobalLayersPerChunk * kvHeads * headDim
            self.tqGlobalKVectorScratch = [Float](repeating: 0, count: scratchSize)
            self.tqGlobalVVectorScratch = [Float](repeating: 0, count: scratchSize)

            diagnostics.setNote("runtime.turbo_quant.enabled", value: "true")
            diagnostics.setNote("runtime.turbo_quant.global_layer_count", value: "\(totalGlobalLayers)")
            diagnostics.setNote("runtime.turbo_quant.global_chunks_with_layers",
                                value: "\(globalK.filter { $0.layerCount > 0 }.count)")
            diagnostics.setNote("runtime.turbo_quant.key_bits", value: "\(keyBits)")
            diagnostics.setNote("runtime.turbo_quant.value_bits", value: "\(valueBits)")

            // BUG 2 guard: decodeWithChunkArray's TQ loop bound is 0..<lastIndex, so the
            // last chunk's global layers are never dequantized or requantized. This is benign
            // for the current Gemma 3 4B topology (last chunk has 0 global layers), but emit
            // a diagnostic warning when a future topology places global layers in the last chunk.
            if let lastChunkGlobalCount = chunkGlobalLayerCounts.last,
               lastChunkGlobalCount > 0 {
                diagnostics.setNote(
                    "runtime.turbo_quant.warning",
                    value: "last chunk has \(lastChunkGlobalCount) global layer(s); current implementation does not requantize them. See ChunkedModelSessionDriver.decodeWithChunkArray loop bound."
                )
            }
        }
    }

    // MARK: - Manifest-derived shape helpers

    /// Returns the K/V tensor trailing dimension for a given manifest.
    ///
    /// This is `manifest.derivedHeadDim * manifest.derivedNumKVHeads`. For
    /// `gemma4-e2b` (no explicit `head_dim`/`num_kv_heads` in manifest) this
    /// resolves to `512 * 1 = 512`, identical to the previous hardcoded value.
    /// For Gemma 3 4B (`head_dim=256`, `num_kv_heads=4`) it returns `1024`.
    static func kvTrailingDim(for manifest: RuntimeManifest) -> Int {
        manifest.derivedHeadDim * manifest.derivedNumKVHeads
    }

    /// Returns the manifest-derived RoPE trailing dimensions for sliding-window
    /// and full-attention tables. This is a static helper so tests can call it
    /// with a synthetic manifest without instantiating any MLModel or
    /// MLMultiArray.
    ///
    /// - Parameter manifest: the bundle's `RuntimeManifest`.
    /// - Returns: `(sliding: Int, full: Int)` where each value is the width
    ///   (number of Float16 elements) of one RoPE row for that attention pattern.
    static func deriveRopeDimensions(from manifest: RuntimeManifest) -> (sliding: Int, full: Int) {
        return (sliding: manifest.derivedRopeDimSliding, full: manifest.derivedRopeDimFull)
    }

    var hasPrefill: Bool {
        return prefillChunks?.isEmpty == false
    }

    func runtimeDiagnostics() -> RuntimeDiagnostics {
        flushHotPathCounters()
        return diagnostics
    }

    func reset() {
        // Zero all per-chunk K/V buffers.
        for arr in chunkSlidingK + chunkSlidingV + chunkFullK + chunkFullV {
            if arr.count > 0 {
                memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
            }
        }
        // Legacy 4-chunk path also resets the kv14 prefix buffers.
        if !usesChunkTopology {
            memset(decodeChunk4KV14K.dataPointer, 0, decodeChunk4KV14K.count * MemoryLayout<UInt16>.stride)
            memset(decodeChunk4KV14V.dataPointer, 0, decodeChunk4KV14V.count * MemoryLayout<UInt16>.stride)
        }
        // Reset compressed global K/V caches so stale quantized data from a
        // previous sequence is never fed into the first dequant of the next turn.
        compressedGlobalK?.forEach { $0.reset() }
        compressedGlobalV?.forEach { $0.reset() }
        // Also reset hot-path counters so each session starts fresh.
        globalDequantMicrosAccum = 0
        globalQuantMicrosAccum = 0
        globalDequantBytesAccum = 0
        lastAppliedMaskPosition = nil
        lastAppliedChunk4PrefixPosition = nil
        decodeMaskDeltaHits = 0
        decodeMaskRebuilds = 0
        decodeChunk4PrefixDeltaHits = 0
        decodeChunk4PrefixRebuilds = 0
        decodeChunk4PrefixSkips = 0
    }

    /// Run a handful of true decode steps at driver-load time so the first
    /// user-visible token does not pay the full steady-state decode setup cost.
    /// Diagnostics are restored afterwards so benchmark stats describe only the
    /// real generation run.
    private func prewarmDecodePath(stepCount: Int = 4) throws {
        let warmupSteps = min(stepCount, decodeContextLength)
        guard warmupSteps > 0 else { return }

        let savedDiagnostics = diagnostics
        var workspace = DecodeWorkspace(descriptor: descriptor)

        reset()
        defer {
            reset()
            diagnostics = savedDiagnostics
        }

        for position in 0..<warmupSteps {
            let snapshot = workspace.snapshot(position: position, tokenID: 0)
            _ = try decodeWithChunkArray(snapshot: snapshot, workspace: workspace)
        }
    }

    // MARK: - Warmup

    /// Run one throwaway prediction per decode chunk and per prefill chunk to
    /// force ANE kernel compilation. Uses already-bound, zero-filled
    /// `MutableFeatureProvider` inputs; does not write back KV cache outputs
    /// so the session's persistent sliding-window / full-attention arrays are
    /// left unmodified.
    func warmupChunks(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {
        try warmupChunksGeneric(progress: progress)
    }

    /// Topology-path warmup: iterates `chunks` and `prefillChunks` arrays.
    /// Used only when `usesChunkTopology == true`.
    private func warmupChunksGeneric(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {
        let prefillCount = prefillChunks?.count ?? 0
        let totalArtifacts = chunks.count + prefillCount
        var completed = 0

        for (i, chunk) in chunks.enumerated() {
            let label = "chunk\(i + 1)"
            progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
            let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
            _ = try chunk.prediction(from: decodeChunkInputs[i], options: opts)
            completed += 1
        }

        if let prefillChunks, let prefillChunkInputs, let prefillChunkOptions {
            for (i, chunk) in prefillChunks.enumerated() {
                let label = "prefill_chunk\(i + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
                let opts = prefillChunkOptions[i] ?? MLPredictionOptions()
                _ = try chunk.prediction(from: prefillChunkInputs[i], options: opts)
                completed += 1
            }
        }
        progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: nil))
    }

    // MARK: - Generic chunk-array decode path (Task 2)

    /// Returns the number of full-attention (global) layers for chunk at `index`.
    /// Returns 0 when `index` is out of range. This is a safe read of the
    /// `chunkGlobalLayerCounts` array captured at init.
    private func globalLayerCount(forChunk index: Int) -> Int {
        index < chunkGlobalLayerCounts.count ? chunkGlobalLayerCounts[index] : 0
    }

    // MARK: - TurboQuant Helpers (Plan 10 Tasks 2-3)

    /// Fill an FP16 MLMultiArray from a per-chunk compressed global-layer cache.
    ///
    /// `array` is the global-layer K_full_in or V_full_in staging buffer that Core ML
    /// reads from. Shape: [global_layers, kvHeads, contextLength, headDim].
    /// `tokenCount` is `snapshot.position` — the number of filled positions so far.
    /// Positions [tokenCount, contextLength) are zero-filled by the dequantizer.
    ///
    /// BUG 6 fix: the caller passes a pre-bound pointer + length captured at init
    /// instead of calling `array.dataPointer.bindMemory(...)` per step (Obj-C bridge).
    ///
    /// Sliding K/V arrays are never passed here — only global-layer staging buffers.
    private func dequantizeGlobalCache(
        _ compressed: CompressedKVCache,
        ptr: UnsafeMutablePointer<UInt16>,
        contextStride: Int,
        tokenCount: Int
    ) {
        compressed.dequantizeIntoFP16(ptr, tokenCount: tokenCount, contextStride: contextStride)
    }

    // MARK: - TurboQuant Diagnostics (Plan 10 Task 4)

    /// Emit cumulative global-TQ hot-path counters into RuntimeDiagnostics.
    /// Called once per decode step (at the end of the chunk loop) when TQ is enabled.
    /// Matches `DenseChunkedModelSessionDriver.updateTurboQuantDiagnostics()` pattern.
    private func updateGlobalTurboQuantDiagnostics() {
        diagnostics.setNote(
            "runtime.turbo_quant.global_dequant_micros",
            value: "\(globalDequantMicrosAccum)"
        )
        diagnostics.setNote(
            "runtime.turbo_quant.global_quant_micros",
            value: "\(globalQuantMicrosAccum)"
        )
        diagnostics.setNote(
            "runtime.turbo_quant.global_dequant_bytes",
            value: "\(globalDequantBytesAccum)"
        )
        // BUG 3 fix: use cached totals (constant post-init) instead of recomputing
        // storageStats() on every decode step.
        if compressedGlobalK != nil {
            diagnostics.setNote(
                "runtime.turbo_quant.global_compressed_bytes",
                value: "\(globalCompressedBytesTotalCached)"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.sliding_kv_bytes",
                value: "\(slidingKVBytesTotalCached)"
            )
        }
    }

    /// Extract the row at `position` from a Core ML global K or V output array
    /// (shape [global_layers, kvHeads, contextLength, headDim]) and quantize it
    /// into the per-chunk global compressed cache.
    ///
    /// `source` is `chunkFullK[i]` or `chunkFullV[i]` after Core ML wrote into it.
    /// `compressed` is `compressedGlobalK[i]` or `compressedGlobalV[i]`.
    /// `scratchBuffer` is a pre-allocated [Float] reused per step to avoid allocation.
    /// Internal (not private) so `@testable import Mocha` tests can reach it.
    static func extractAndRequantGlobalRow(
        from source: MLMultiArray,
        into compressed: CompressedKVCache,
        at position: Int,
        scratch: inout [Float]
    ) {
        let shape = source.shape.map(\.intValue)
        let layers = shape[0]
        let heads = shape[1]
        let ctx = shape[2]
        let dim = shape[3]
        let requiredCount = layers * heads * dim
        if scratch.count != requiredCount {
            scratch = [Float](repeating: 0, count: requiredCount)
        }
        let ptr = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
        for layer in 0..<layers {
            for head in 0..<heads {
                let srcOffset = ((layer * heads + head) * ctx + position) * dim
                let dstOffset = (layer * heads + head) * dim
                scratch.withUnsafeMutableBufferPointer { dstBuf in
                    var srcVImage = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: ptr.advanced(by: srcOffset)),
                        height: 1,
                        width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<UInt16>.stride
                    )
                    var dstVImage = vImage_Buffer(
                        data: UnsafeMutableRawPointer(dstBuf.baseAddress!.advanced(by: dstOffset)),
                        height: 1,
                        width: vImagePixelCount(dim),
                        rowBytes: dim * MemoryLayout<Float>.stride
                    )
                    vImageConvert_Planar16FtoPlanarF(&srcVImage, &dstVImage, vImage_Flags(kvImageNoFlags))
                }
            }
        }
        scratch.withUnsafeBufferPointer { flatVec in
            compressed.quantizeToken(flatVectors: flatVec, position: position)
        }
    }

    /// Decode loop that iterates the `chunks` array. Used only when
    /// `usesChunkTopology == true` (topology-bearing bundles, e.g. Gemma 3 4B).
    ///
    /// Key input names per chunk:
    ///   `hidden_states`, `per_layer_raw`/`per_layer_combined`,
    ///   `causal_mask_full`, `causal_mask_sliding`, `update_mask`,
    ///   `cos_s`, `sin_s`, `cos_f`, `sin_f`,
    ///   `K_sliding_in`, `V_sliding_in`,
    ///   `K_full_in`, `V_full_in` (when globalLayerCount > 0)
    ///
    /// Key output backing names per non-final chunk:
    ///   `K_sliding_out`, `V_sliding_out`,
    ///   `K_full_out`, `V_full_out` (when globalLayerCount > 0)
    ///
    /// Final chunk output: `token_id` (Int32 scalar).
    ///
    /// Intermediate hidden-state chaining is now wired via `decodeIntermediateHiddenStates`
    /// (Task 4). Chunk i (0 ≤ i < lastIndex) writes `hidden_states_out` into
    /// `decodeIntermediateHiddenStates[i]`, which chunk i+1 reads as `hidden_states`.
    /// Chunk 0 also writes `per_layer_combined_out` into the shared `decodePerLayerCombined`
    /// accumulator that all subsequent chunks read as `per_layer_combined`.
    private func decodeWithChunkArray(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace
    ) throws -> Int32 {
        // MARK: Task 4 — reset per-step TQ accumulators before the chunk loop.
        globalDequantMicrosAccum = 0
        globalQuantMicrosAccum = 0
        globalDequantBytesAccum = 0

        updatePackedArray(decodeHiddenIn, from: workspace.tokenEmbedding)
        updatePackedArray(decodePerLayerRaw, from: workspace.perLayerEmbedding)
        applyDecodeMasks(position: snapshot.position)
        applyDecodeRope(position: snapshot.position)

        let lastIndex = chunks.count - 1
        // NOTE (BUG 2): This loop covers 0..<lastIndex — the final chunk is handled separately
        // below with no TQ dequant/requant wrapper. If a future topology places global layers
        // in the last chunk, TQ will silently skip them. A diagnostic warning is emitted at
        // init time when that condition is detected. Extending the loop to include the last
        // chunk requires careful handling of the prediction-output path (no output backings,
        // token_id extraction), and is deferred to a future design decision.
        for i in 0..<lastIndex {
            // MARK: Task 2 — dequant global K/V from compressed storage into FP16 staging buffers
            // before Core ML reads them. Guard: only when TQ is enabled AND this chunk has
            // global-attention layers. The legacy path (compressedGlobalK == nil) is unchanged.
            if let compressedGlobalK, let compressedGlobalV,
               chunkGlobalLayerCounts[i] > 0
            {
                // BUG 4 fix: one timestamp pair per dequant block (was 2 per direction = 4 total).
                // BUG 6 fix: use cached raw pointers instead of per-call bindMemory.
                let dequantStart = DispatchTime.now().uptimeNanoseconds
                let contextStride = chunkFullK[i].shape[2].intValue
                dequantizeGlobalCache(
                    compressedGlobalK[i],
                    ptr: chunkFullKPointers[i],
                    contextStride: contextStride,
                    tokenCount: snapshot.position
                )
                dequantizeGlobalCache(
                    compressedGlobalV[i],
                    ptr: chunkFullVPointers[i],
                    contextStride: contextStride,
                    tokenCount: snapshot.position
                )
                globalDequantMicrosAccum += Int64((DispatchTime.now().uptimeNanoseconds - dequantStart) / 1000)
                // Track bytes dequanted this step (FP16 output: layers × heads × contextLength × headDim × 2).
                let chunkGlobalLayerCount = chunkGlobalLayerCounts[i]
                globalDequantBytesAccum += chunkGlobalLayerCount * kvHeadsCached * contextStride * headDimCached * 2
            }

            let chunkLabel = "chunk\(i + 1)"
            _ = try measureChunk(stage: .decode, artifact: chunkLabel) {
                let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
                let output = try chunks[i].prediction(from: decodeChunkInputs[i], options: opts)
                if usesChunkTopology {
                    // Topology path: wire intermediate hidden states and K/V sliding/full outputs.
                    resolveOutputArray(output, "hidden_states_out", backing: decodeIntermediateHiddenStates[i])
                    if i == 0 {
                        resolveOutputArray(output, "per_layer_combined_out", backing: decodePerLayerCombined)
                    }
                    resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[i])
                    resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[i])
                    if chunkGlobalLayerCounts[i] > 0 {
                        resolveOutputArray(output, "K_full_out", backing: chunkFullK[i])
                        resolveOutputArray(output, "V_full_out", backing: chunkFullV[i])
                    }
                } else {
                    // Legacy path: wire named output backings exactly as before.
                    switch i {
                    case 0:
                        _ = resolveOutputArray(output, "hidden_states_out", backing: decodeHiddenOut1)
                        _ = resolveOutputArray(output, "per_layer_combined_out", backing: decodePerLayerCombined)
                        resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[0])
                        resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[0])
                        resolveOutputArray(output, "K_full_out", backing: chunkFullK[0])
                        resolveOutputArray(output, "V_full_out", backing: chunkFullV[0])
                    case 1:
                        _ = resolveOutputArray(output, "hidden_states_out", backing: decodeHiddenOut2)
                        resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[1])
                        resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[1])
                        resolveOutputArray(output, "K_full_out", backing: chunkFullK[1])
                        resolveOutputArray(output, "V_full_out", backing: chunkFullV[1])
                        _ = resolveOutputArray(output, "kv13_k", backing: decodeKV13K)
                        _ = resolveOutputArray(output, "kv13_v", backing: decodeKV13V)
                        _ = resolveOutputArray(output, "kv14_k", backing: decodeKV14K)
                        _ = resolveOutputArray(output, "kv14_v", backing: decodeKV14V)
                    case 2:
                        _ = resolveOutputArray(output, "hidden_states_out", backing: decodeHiddenOut3)
                    default:
                        break
                    }
                }

                // MARK: Task 3 — requant new global K/V row into compressed storage.
                // Must happen after resolveOutputArray has ensured chunkFullK[i]/chunkFullV[i]
                // contain the updated row at snapshot.position written by Core ML.
                // Guard: only when TQ is enabled AND this chunk has global-attention layers.
                if let compressedGlobalK, let compressedGlobalV,
                   chunkGlobalLayerCounts[i] > 0
                {
                    // BUG 4 fix: one timestamp pair for the full requant block (was 2 = 4 total per chunk).
                    let quantStart = DispatchTime.now().uptimeNanoseconds
                    Self.extractAndRequantGlobalRow(
                        from: chunkFullK[i],
                        into: compressedGlobalK[i],
                        at: snapshot.position,
                        scratch: &tqGlobalKVectorScratch
                    )
                    Self.extractAndRequantGlobalRow(
                        from: chunkFullV[i],
                        into: compressedGlobalV[i],
                        at: snapshot.position,
                        scratch: &tqGlobalVVectorScratch
                    )
                    globalQuantMicrosAccum += Int64((DispatchTime.now().uptimeNanoseconds - quantStart) / 1000)
                }

                return output
            }
        }

        // Legacy kv14 prefix copy (gemma4-e2b: chunk4 attends to kv14 outputs from chunk2).
        if !usesChunkTopology {
            applyChunk4Prefix(position: snapshot.position)
        }

        let token = try measureChunk(stage: .decode, artifact: "chunk\(chunks.count)") {
            let output = try chunks[lastIndex].prediction(from: decodeChunkInputs[lastIndex])
            return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }

        // MARK: Task 4 — emit TQ diagnostics once per step, after all chunks complete.
        if compressedGlobalK != nil {
            updateGlobalTurboQuantDiagnostics()
        }

        return token
    }

    // MARK: - Decode entry point

    func decode(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace
    ) throws -> Int32 {
        return try decodeWithChunkArray(snapshot: snapshot, workspace: workspace)
    }

    /// Prefill loop that iterates the `prefillChunks` array. Used only when
    /// `usesChunkTopology == true` AND `prefillChunks != nil` (topology-bearing bundles,
    /// e.g. Gemma 3 4B).
    ///
    /// Key input names per chunk:
    ///   `hidden_states`, `per_layer_raw` (chunk 0) / `per_layer_combined` (non-first),
    ///   `causal_mask`, `cos_s`, `sin_s`, `cos_f`, `sin_f`,
    ///   `K_sliding_in`, `V_sliding_in`,
    ///   `K_full_in`, `V_full_in` (when globalLayerCount > 0),
    ///   `last_position_mask` (last chunk only)
    ///
    /// Key output backing names per non-final chunk:
    ///   `K_sliding_out`, `V_sliding_out`,
    ///   `K_full_out`, `V_full_out` (when globalLayerCount > 0)
    ///
    /// Final chunk output: `token_id` (Int32 scalar).
    ///
    /// Intermediate hidden-state chaining is now wired via `prefillIntermediateHiddenStates`
    /// (Task 4). Chunk i (0 ≤ i < lastIndex) writes `hidden_states_out` into
    /// `prefillIntermediateHiddenStates[i]`, which chunk i+1 reads as `hidden_states`.
    /// Chunk 0 also writes `per_layer_combined_out` into the prefill per_layer_combined
    /// accumulator that all subsequent chunks read as `per_layer_combined`.
    private func prefillWithChunkArray(
        tokenCount: Int,
        workspace: PrefillWorkspace
    ) throws -> Int32 {
        guard let prefillModels = prefillChunks,
              let inputs = prefillChunkInputs,
              let options = prefillChunkOptions else {
            throw MochaRuntimeError.prefillNotAvailable
        }

        reset()

        updatePackedArray(prefillHiddenIn, from: workspace.hiddenStates)
        updatePackedArray(prefillPerLayerRaw, from: workspace.perLayerRaw)
        updateUInt16Array(prefillCausalMask, from: workspace.causalMask)
        updateUInt16Array(prefillLastPositionMask, from: workspace.lastPositionMask)

        // The per_layer_combined accumulator used by this path.
        let prefillCombinedBuf: MLMultiArray = prefillTopoPerLayerCombined ?? decodePerLayerCombined

        let lastIndex = prefillModels.count - 1
        for i in 0..<lastIndex {
            let chunkLabel = "prefill_chunk\(i + 1)"
            _ = try measureChunk(stage: .prefill, artifact: chunkLabel) {
                let opts = options[i] ?? MLPredictionOptions()
                let output = try prefillModels[i].prediction(from: inputs[i], options: opts)
                // Wire intermediate hidden states (output → next chunk's input buffer).
                resolveOutputArray(output, "hidden_states_out", backing: prefillIntermediateHiddenStates[i])
                // First chunk: wire per_layer_combined_out → shared accumulator.
                if i == 0 {
                    resolveOutputArray(output, "per_layer_combined_out", backing: prefillCombinedBuf)
                }
                // Wire K/V sliding outputs back into the per-chunk KV arrays.
                resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[i])
                resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[i])
                if chunkGlobalLayerCounts[i] > 0 {
                    resolveOutputArray(output, "K_full_out", backing: chunkFullK[i])
                    resolveOutputArray(output, "V_full_out", backing: chunkFullV[i])
                }

                // MARK: Task 5 — bulk-compress global K/V from prefill output into compressed caches.
                // Must happen after resolveOutputArray has written chunkFullK[i]/chunkFullV[i].
                // Guard: only when TQ is enabled AND this chunk has global-attention layers.
                if let compressedGlobalK, let compressedGlobalV,
                   chunkGlobalLayerCounts[i] > 0
                {
                    let layers = chunkFullK[i].shape[0].intValue
                    let heads = chunkFullK[i].shape[1].intValue
                    let headDimOut = chunkFullK[i].shape[3].intValue
                    DenseChunkedModelSessionDriver.compressKVFromPrefill(
                        source: chunkFullK[i],
                        into: compressedGlobalK[i],
                        tokenCount: tokenCount,
                        layerCount: layers,
                        kvHeads: heads,
                        contextLength: fullKVLength,
                        headDim: headDimOut
                    )
                    DenseChunkedModelSessionDriver.compressKVFromPrefill(
                        source: chunkFullV[i],
                        into: compressedGlobalV[i],
                        tokenCount: tokenCount,
                        layerCount: layers,
                        kvHeads: heads,
                        contextLength: fullKVLength,
                        headDim: headDimOut
                    )
                }

                return output
            }
        }

        let token = try measureChunk(stage: .prefill, artifact: "prefill_chunk\(prefillModels.count)") {
            let output = try prefillModels[lastIndex].prediction(from: inputs[lastIndex])
            return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }

        // MARK: Task 5 — freeze outlier mask after all prefill chunks complete.
        // Safe to call on uniform caches too (freezeOutlierMask is a no-op for .uniform).
        // Emits diagnostic notes so benchmark JSON captures the mask state.
        if compressedGlobalK != nil {
            var fallbackHeadCount = 0
            compressedGlobalK?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
            compressedGlobalV?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
            diagnostics.setNote(
                "runtime.turbo_quant.outlier_mask.frozen_global_only",
                value: "true"
            )
            diagnostics.setNote(
                "runtime.turbo_quant.outlier_mask.global_fallback_heads",
                value: "\(fallbackHeadCount)"
            )
        }

        return token
    }

    // MARK: - Prefill entry point

    func prefill(
        tokenCount: Int,
        workspace: PrefillWorkspace
    ) throws -> Int32 {
        if usesChunkTopology {
            return try prefillWithChunkArray(tokenCount: tokenCount, workspace: workspace)
        }
        // Legacy path (no chunk topology) — kv13/kv14 TurboQuant profiling + cache writes preserved.
        guard let prefillModels = prefillChunks, prefillModels.count == 4,
              let inputs = prefillChunkInputs, inputs.count == 4,
              let options = prefillChunkOptions, options.count == 4,
              let ho1 = prefillHiddenOut1,
              let plc = prefillPerLayerCombined,
              let ho2 = prefillHiddenOut2,
              let k13k = prefillKV13K, let k13v = prefillKV13V,
              let k14k = prefillKV14K, let k14v = prefillKV14V,
              let ho3 = prefillHiddenOut3 else {
            throw MochaRuntimeError.prefillNotAvailable
        }

        reset()

        updatePackedArray(prefillHiddenIn, from: workspace.hiddenStates)
        updatePackedArray(prefillPerLayerRaw, from: workspace.perLayerRaw)
        updateUInt16Array(prefillCausalMask, from: workspace.causalMask)
        updateUInt16Array(prefillLastPositionMask, from: workspace.lastPositionMask)
        var turboQuantProfile = TurboQuantProfileAccumulator(sampleTokenCount: tokenCount)

        let out1 = try measureChunk(stage: .prefill, artifact: "prefill_chunk1") {
            let opts = options[0] ?? MLPredictionOptions()
            let output = try prefillModels[0].prediction(from: inputs[0], options: opts)
            _ = resolveOutputArray(output, "hidden_states_out", backing: ho1)
            _ = resolveOutputArray(output, "per_layer_combined_out", backing: plc)

            Self.observeTurboQuantProfiles(
                from: output,
                tokenCount: tokenCount,
                keyNames: Self.uniqueFeatureNames(
                    from: kvMapChunk1Sliding() + kvMapChunk1Full(),
                    where: Self.isKeyFeatureName
                ),
                valueNames: Self.uniqueFeatureNames(
                    from: kvMapChunk1Sliding() + kvMapChunk1Full(),
                    where: Self.isValueFeatureName
                ),
                accumulator: &turboQuantProfile
            )

            for (name, slot, cache, hd) in kvMapChunk1Sliding() {
                try writeSlidingFromPrefill(src: output, name: name, cache: cache, slot: slot, realLen: tokenCount, hd: hd)
            }
            for (name, slot, cache, hd) in kvMapChunk1Full() {
                try writeFullFromPrefill(src: output, name: name, cache: cache, slot: slot, realLen: tokenCount, hd: hd)
            }
            return output
        }

        let out2 = try measureChunk(stage: .prefill, artifact: "prefill_chunk2") {
            let opts = options[1] ?? MLPredictionOptions()
            let output = try prefillModels[1].prediction(from: inputs[1], options: opts)
            _ = resolveOutputArray(output, "hidden_states_out", backing: ho2)

            Self.observeTurboQuantProfiles(
                from: output,
                tokenCount: tokenCount,
                keyNames: Self.uniqueFeatureNames(
                    from: kvMapChunk2Sliding() + kvMapChunk2Full(),
                    where: Self.isKeyFeatureName
                ),
                valueNames: Self.uniqueFeatureNames(
                    from: kvMapChunk2Sliding() + kvMapChunk2Full(),
                    where: Self.isValueFeatureName
                ),
                accumulator: &turboQuantProfile
            )

            for (name, slot, cache, hd) in kvMapChunk2Sliding() {
                try writeSlidingFromPrefill(src: output, name: name, cache: cache, slot: slot, realLen: tokenCount, hd: hd)
            }
            for (name, slot, cache, hd) in kvMapChunk2Full() {
                try writeFullFromPrefill(src: output, name: name, cache: cache, slot: slot, realLen: tokenCount, hd: hd)
            }

            _ = resolveOutputArray(output, "kv13_k", backing: k13k)
            _ = resolveOutputArray(output, "kv13_v", backing: k13v)
            _ = resolveOutputArray(output, "kv14_k", backing: k14k)
            _ = resolveOutputArray(output, "kv14_v", backing: k14v)
            return output
        }

        _ = out1
        _ = out2

        let out3 = try measureChunk(stage: .prefill, artifact: "prefill_chunk3") {
            let opts = options[2] ?? MLPredictionOptions()
            let output = try prefillModels[2].prediction(from: inputs[2], options: opts)
            _ = resolveOutputArray(output, "hidden_states_out", backing: ho3)
            return output
        }

        _ = out3

        let token = try measureChunk(stage: .prefill, artifact: "prefill_chunk4") {
            let out4 = try prefillModels[3].prediction(from: inputs[3])
            return Int32(out4.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }
        updateTurboQuantProfileDiagnostics(turboQuantProfile)
        return token
    }

    static func observePrefillFeature(
        _ array: MLMultiArray,
        tokenCount: Int,
        thresholdMultiplier: Float = Float(TurboQuantProfile.defaultOutlierThresholdMultiplier)
    ) -> TurboQuantFeatureProfile {
        let shape = array.shape.map(\.intValue)
        guard let headDimension = shape.last, headDimension > 0 else {
            return TurboQuantFeatureProfile(
                vectorCount: 0,
                headDimension: 0,
                averageVectorNorm: 0,
                outlierRatio: 0,
                outlierThresholdMultiplier: Double(thresholdMultiplier)
            )
        }

        let sequenceLength = array.count / headDimension
        let observedTokenCount = min(tokenCount, sequenceLength)
        guard observedTokenCount > 0, headDimension > 0 else {
            return TurboQuantFeatureProfile(
                vectorCount: 0,
                headDimension: headDimension,
                averageVectorNorm: 0,
                outlierRatio: 0,
                outlierThresholdMultiplier: Double(thresholdMultiplier)
            )
        }

        let source = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
        var totalNorm: Double = 0
        var channelSumSquares = [Double](repeating: 0, count: headDimension)

        for position in 0..<observedTokenCount {
            let rowOffset = position * headDimension
            var normSquare: Double = 0
            for channel in 0..<headDimension {
                let value = Double(Float(Float16(bitPattern: source[rowOffset + channel])))
                normSquare += value * value
                channelSumSquares[channel] += value * value
            }
            totalNorm += sqrt(normSquare)
        }

        let channelRMS = channelSumSquares.map {
            sqrt($0 / Double(observedTokenCount))
        }
        let sortedRMS = channelRMS.sorted()
        let medianRMS: Double
        if sortedRMS.count.isMultiple(of: 2) {
            let upper = sortedRMS[sortedRMS.count / 2]
            let lower = sortedRMS[(sortedRMS.count / 2) - 1]
            medianRMS = (lower + upper) * 0.5
        } else {
            medianRMS = sortedRMS[sortedRMS.count / 2]
        }
        let threshold = medianRMS * Double(thresholdMultiplier)
        let outlierCount = channelRMS.reduce(into: 0) { partial, rms in
            if rms > threshold {
                partial += 1
            }
        }

        return TurboQuantFeatureProfile(
            vectorCount: observedTokenCount,
            headDimension: headDimension,
            averageVectorNorm: totalNorm / Double(observedTokenCount),
            outlierRatio: Double(outlierCount) / Double(headDimension),
            outlierThresholdMultiplier: Double(thresholdMultiplier)
        )
    }

    private func updatePackedArray(_ array: MLMultiArray, from source: [UInt16]) {
        Self.copyUInt16Buffer(into: array, from: source)
    }

    private func updateUInt16Array(_ array: MLMultiArray, from source: [UInt16]) {
        Self.copyUInt16Buffer(into: array, from: source)
    }

    /// Copy `source` into the `MLMultiArray`'s backing buffer via `memcpy`,
    /// zero-filling any tail that `source` does not cover. The original
    /// per-element loop performed `array.count` Swift-level comparisons and
    /// writes; the `memcpy` is a single call that the kernel vectorizes.
    @inlinable
    static func copyUInt16Buffer(into array: MLMultiArray, from source: [UInt16]) {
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

    /// Copy the RoPE rows for `position` directly into the stable decode
    /// MLMultiArrays bound in the chunk providers at init time.
    ///
    /// This replaces the old per-position `MLMultiArray` banks (one per
    /// context slot × four tables) — at 4k context that was ~48 MB of idle
    /// memory and an `MLFeatureValue(multiArray:)` allocation per chunk per
    /// step. Now: four memcpys, no per-step Obj-C bridging.
    private func applyDecodeRope(position: Int) {
        // Cached rawPointer + rowBytes avoid four `dataPointer` / `count`
        // Obj-C message sends per decode step. Each table.copyRow is a
        // single memcpy into the stable MLMultiArray backing.
        func copy(
            _ table: RopeTableStore.Table?,
            into raw: UnsafeMutableRawPointer,
            rowBytes: Int
        ) {
            guard let table else { return }
            let destination = UnsafeMutableRawBufferPointer(
                start: raw, count: rowBytes
            )
            table.copyRow(at: position, into: destination)
        }

        copy(ropeTables?.slidingCos, into: decodeCosSRawPointer, rowBytes: decodeCosSRowBytes)
        copy(ropeTables?.slidingSin, into: decodeSinSRawPointer, rowBytes: decodeSinSRowBytes)
        copy(ropeTables?.fullCos, into: decodeCosFRawPointer, rowBytes: decodeCosFRowBytes)
        copy(ropeTables?.fullSin, into: decodeSinFRawPointer, rowBytes: decodeSinFRowBytes)
    }

    /// Apply causal/sliding/update mask state to the per-chunk MLMultiArrays.
    ///
    /// When the new position is exactly one past the last applied position,
    /// each mask receives ≤2 pointer writes. Otherwise (cold start, reset,
    /// or non-adjacent jump) the full O(contextLength) rebuild is used.
    private func applyDecodeMasks(position: Int) {
        let chunk4Position = min(position, chunk4ContextLength - 1)
        let previousChunk4Position = lastAppliedMaskPosition.map { min($0, chunk4ContextLength - 1) }

        if let last = lastAppliedMaskPosition, last + 1 == position {
            IncrementalMaskUpdater.applyCausalFullDelta(
                pointer: decodeMaskFullPointer, length: decodeMaskFullLength, position: position
            )
            IncrementalMaskUpdater.applySlidingCausalDelta(
                pointer: decodeMaskSlidingPointer, length: decodeMaskSlidingLength, position: position
            )
            IncrementalMaskUpdater.applyUpdateMaskDelta(
                pointer: decodeUpdateMaskPointer, length: decodeUpdateMaskLength,
                position: position, previousPosition: last
            )
            IncrementalMaskUpdater.applyCausalFullDelta(
                pointer: decodeChunk4MaskFullPointer, length: decodeChunk4MaskFullLength, position: chunk4Position
            )
            IncrementalMaskUpdater.applyUpdateMaskDelta(
                pointer: decodeChunk4UpdateMaskPointer, length: decodeChunk4UpdateMaskLength,
                position: chunk4Position,
                previousPosition: previousChunk4Position ?? chunk4Position
            )
            decodeMaskDeltaHits += 1
        } else {
            IncrementalMaskUpdater.rebuildCausalFull(
                pointer: decodeMaskFullPointer, length: decodeMaskFullLength, position: position
            )
            IncrementalMaskUpdater.rebuildSlidingCausal(
                pointer: decodeMaskSlidingPointer, length: decodeMaskSlidingLength, position: position
            )
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: decodeUpdateMaskPointer, length: decodeUpdateMaskLength, position: position
            )
            IncrementalMaskUpdater.rebuildCausalFull(
                pointer: decodeChunk4MaskFullPointer, length: decodeChunk4MaskFullLength, position: chunk4Position
            )
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: decodeChunk4UpdateMaskPointer, length: decodeChunk4UpdateMaskLength, position: chunk4Position
            )
            decodeMaskRebuilds += 1
        }

        lastAppliedMaskPosition = position
    }

    /// Emit the accumulated hot-path counters as `runtime.decode.*` notes.
    /// Called by `InferenceSession.finish()` / benchmark teardown via the
    /// `runtimeDiagnostics()` accessor (see `runtimeDiagnostics` overload).
    private func flushHotPathCounters() {
        let totalSteps = decodeMaskDeltaHits + decodeMaskRebuilds
        guard totalSteps > 0 else { return }
        diagnostics.setNote("runtime.decode.mask_delta_hits", value: "\(decodeMaskDeltaHits)")
        diagnostics.setNote("runtime.decode.mask_rebuilds", value: "\(decodeMaskRebuilds)")
        diagnostics.setNote("runtime.decode.chunk4_prefix_delta_hits", value: "\(decodeChunk4PrefixDeltaHits)")
        diagnostics.setNote("runtime.decode.chunk4_prefix_rebuilds", value: "\(decodeChunk4PrefixRebuilds)")
        diagnostics.setNote("runtime.decode.chunk4_prefix_skips", value: "\(decodeChunk4PrefixSkips)")
    }

    private func rebuildCausalMask(_ array: MLMultiArray, position: Int) {
        let length = array.count
        let pointer = array.dataPointer.bindMemory(to: UInt16.self, capacity: length)
        for index in 0..<length {
            pointer[index] = index <= position ? 0 : 0xFC00
        }
    }

    private func rebuildSlidingCausalMask(_ array: MLMultiArray, position: Int) {
        let length = array.count
        let pointer = array.dataPointer.bindMemory(to: UInt16.self, capacity: length)
        let valid = min(position + 1, length)
        let start = length - valid
        for index in 0..<length {
            pointer[index] = index >= start ? 0 : 0xFC00
        }
    }

    private func rebuildUpdateMask(_ array: MLMultiArray, position: Int) {
        let length = array.shape[2].intValue
        let pointer = array.dataPointer.bindMemory(to: UInt16.self, capacity: length)
        memset(pointer, 0, length * MemoryLayout<UInt16>.stride)
        pointer[min(position, length - 1)] = 0x3C00
    }

    /// Synchronize `decodeChunk4KV14K`/`decodeChunk4KV14V` with `decodeKV14K`/
    /// `decodeKV14V` for the current decode `position`.
    ///
    /// Chunk4 attends only to the first `chunk4ContextLength` tokens, so:
    ///
    /// - `position >= chunk4ContextLength`: skip entirely — the destination
    ///   holds positions `[0, chunk4ContextLength)` from prior steps and is
    ///   frozen for the remainder of the sequence.
    /// - sequential advance (`position == lastAppliedChunk4PrefixPosition + 1`
    ///   and `position < chunk4ContextLength`): memcpy a single row per slot
    ///   for both K and V.
    /// - cold start / non-adjacent / position-0 after reset: fall back to
    ///   the legacy `copyFullContextPrefix` which memsets and rewrites the
    ///   whole prefix.
    ///
    /// At 4k this replaces two ~2 MB memcpys per decode step with two
    /// single-row memcpys once the steady state is reached.
    private func applyChunk4Prefix(position: Int) {
        if position >= chunk4ContextLength {
            decodeChunk4PrefixSkips += 1
            lastAppliedChunk4PrefixPosition = position
            return
        }

        if let last = lastAppliedChunk4PrefixPosition,
           last + 1 == position,
           last < chunk4ContextLength - 1 {
            copyChunk4PrefixRow(
                from: decodeKV14K,
                into: decodeChunk4KV14K,
                position: position
            )
            copyChunk4PrefixRow(
                from: decodeKV14V,
                into: decodeChunk4KV14V,
                position: position
            )
            decodeChunk4PrefixDeltaHits += 1
        } else {
            copyFullContextPrefix(
                from: decodeKV14K,
                into: decodeChunk4KV14K,
                sequenceLength: chunk4ContextLength
            )
            copyFullContextPrefix(
                from: decodeKV14V,
                into: decodeChunk4KV14V,
                sequenceLength: chunk4ContextLength
            )
            decodeChunk4PrefixRebuilds += 1
        }

        lastAppliedChunk4PrefixPosition = position
    }

    /// Copy exactly one row (`[slot][head][position][:headDim]`) from source
    /// to destination. Both tensors must share the rank-4 layout
    /// `[slots, heads, seqLen, headDim]`; only `seqLen` may differ.
    private func copyChunk4PrefixRow(
        from source: MLMultiArray,
        into destination: MLMultiArray,
        position: Int
    ) {
        let sourceShape = source.shape
        let destinationShape = destination.shape
        guard sourceShape.count == 4, destinationShape.count == 4 else { return }

        let slots = min(sourceShape[0].intValue, destinationShape[0].intValue)
        let heads = min(sourceShape[1].intValue, destinationShape[1].intValue)
        let sourceSeqLen = sourceShape[2].intValue
        let destinationSeqLen = destinationShape[2].intValue
        let sourceDim = sourceShape[3].intValue
        let destinationDim = destinationShape[3].intValue
        let headDim = min(sourceDim, destinationDim)

        guard position >= 0,
              position < sourceSeqLen,
              position < destinationSeqLen else { return }

        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        let sourcePointer = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
        let destinationPointer = destination.dataPointer.bindMemory(to: UInt16.self, capacity: destination.count)

        for slot in 0..<slots {
            for head in 0..<heads {
                let srcOffset = ((slot * sourceShape[1].intValue + head) * sourceSeqLen + position) * sourceDim
                let dstOffset = ((slot * destinationShape[1].intValue + head) * destinationSeqLen + position) * destinationDim
                memcpy(
                    destinationPointer.advanced(by: dstOffset),
                    sourcePointer.advanced(by: srcOffset),
                    rowBytes
                )
            }
        }
    }

    private func copyFullContextPrefix(
        from source: MLMultiArray,
        into destination: MLMultiArray,
        sequenceLength: Int
    ) {
        let sourceShape = source.shape.map(\.intValue)
        let destinationShape = destination.shape.map(\.intValue)
        guard sourceShape.count == 4, destinationShape.count == 4 else {
            return
        }

        let slots = min(sourceShape[0], destinationShape[0])
        let sourceSequenceLength = sourceShape[2]
        let destinationSequenceLength = destinationShape[2]
        let headDim = min(sourceShape[3], destinationShape[3])
        let rowsToCopy = min(sequenceLength, sourceSequenceLength, destinationSequenceLength)
        let sourceSlotStride = sourceSequenceLength * sourceShape[3]
        let destinationSlotStride = destinationSequenceLength * destinationShape[3]
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        let sourcePointer = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
        let destinationPointer = destination.dataPointer.bindMemory(to: UInt16.self, capacity: destination.count)

        memset(destinationPointer, 0, destination.count * MemoryLayout<UInt16>.stride)
        for slot in 0..<slots {
            for position in 0..<rowsToCopy {
                memcpy(
                    destinationPointer.advanced(by: slot * destinationSlotStride + position * destinationShape[3]),
                    sourcePointer.advanced(by: slot * sourceSlotStride + position * sourceShape[3]),
                    rowBytes
                )
            }
        }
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

    private func writeSlidingFromPrefill(
        src: MLFeatureProvider,
        name: String,
        cache: MLMultiArray,
        slot: Int,
        realLen: Int,
        hd: Int
    ) throws {
        guard let source = src.featureValue(for: name)?.multiArrayValue else {
            throw MochaRuntimeError.prefillNotAvailable
        }
        let shape = cache.shape.map(\.intValue)
        let maxHd = shape[3]
        let slotStride = slidingWindow * maxHd
        let startCachePosition = slidingWindow - realLen
        let destination = cache.dataPointer.bindMemory(to: UInt16.self, capacity: cache.count)
        let sourcePointer = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
        for position in 0..<realLen {
            let sourceOffset = position * hd
            let destinationOffset = slot * slotStride + (startCachePosition + position) * maxHd
            memcpy(
                destination.advanced(by: destinationOffset),
                sourcePointer.advanced(by: sourceOffset),
                hd * MemoryLayout<UInt16>.stride
            )
        }
    }

    private func writeFullFromPrefill(
        src: MLFeatureProvider,
        name: String,
        cache: MLMultiArray,
        slot: Int,
        realLen: Int,
        hd: Int
    ) throws {
        guard let source = src.featureValue(for: name)?.multiArrayValue else {
            throw MochaRuntimeError.prefillNotAvailable
        }
        let shape = cache.shape.map(\.intValue)
        let maxHd = shape[3]
        let slotStride = fullKVLength * maxHd
        let destination = cache.dataPointer.bindMemory(to: UInt16.self, capacity: cache.count)
        let sourcePointer = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
        for position in 0..<realLen {
            let sourceOffset = position * hd
            let destinationOffset = slot * slotStride + position * maxHd
            memcpy(
                destination.advanced(by: destinationOffset),
                sourcePointer.advanced(by: sourceOffset),
                hd * MemoryLayout<UInt16>.stride
            )
        }
    }

    private func kvMapChunk1Sliding() -> [(String, Int, MLMultiArray, Int)] {
        [("K0", 0, chunkSlidingK[0], 256), ("V0", 0, chunkSlidingV[0], 256),
         ("K1", 1, chunkSlidingK[0], 256), ("V1", 1, chunkSlidingV[0], 256),
         ("K2", 2, chunkSlidingK[0], 256), ("V2", 2, chunkSlidingV[0], 256),
         ("K3", 3, chunkSlidingK[0], 256), ("V3", 3, chunkSlidingV[0], 256),
         ("K5", 4, chunkSlidingK[0], 256), ("V5", 4, chunkSlidingV[0], 256),
         ("K6", 5, chunkSlidingK[0], 256), ("V6", 5, chunkSlidingV[0], 256),
         ("K7", 6, chunkSlidingK[0], 256), ("V7", 6, chunkSlidingV[0], 256)]
    }

    private func kvMapChunk1Full() -> [(String, Int, MLMultiArray, Int)] {
        [("K4", 0, chunkFullK[0], 512), ("V4", 0, chunkFullV[0], 512)]
    }

    private func kvMapChunk2Sliding() -> [(String, Int, MLMultiArray, Int)] {
        [("K0", 0, chunkSlidingK[1], 256), ("V0", 0, chunkSlidingV[1], 256),
         ("K2", 1, chunkSlidingK[1], 256), ("V2", 1, chunkSlidingV[1], 256),
         ("K3", 2, chunkSlidingK[1], 256), ("V3", 2, chunkSlidingV[1], 256),
         ("K4", 3, chunkSlidingK[1], 256), ("V4", 3, chunkSlidingV[1], 256),
         ("kv13_k", 4, chunkSlidingK[1], 256), ("kv13_v", 4, chunkSlidingV[1], 256)]
    }

    private func kvMapChunk2Full() -> [(String, Int, MLMultiArray, Int)] {
        [("K1", 0, chunkFullK[1], 512), ("V1", 0, chunkFullV[1], 512),
         ("kv14_k", 1, chunkFullK[1], 512), ("kv14_v", 1, chunkFullV[1], 512)]
    }

    private static func isKeyFeatureName(_ name: String) -> Bool {
        name.hasPrefix("K") || name.hasSuffix("_k")
    }

    private static func isValueFeatureName(_ name: String) -> Bool {
        name.hasPrefix("V") || name.hasSuffix("_v")
    }

    private static func uniqueFeatureNames(
        from entries: [(String, Int, MLMultiArray, Int)],
        where predicate: (String) -> Bool
    ) -> [String] {
        Array(Set(entries.map(\.0).filter(predicate))).sorted()
    }

    private static func observeTurboQuantProfiles(
        from output: MLFeatureProvider,
        tokenCount: Int,
        keyNames: [String],
        valueNames: [String],
        accumulator: inout TurboQuantProfileAccumulator
    ) {
        for name in keyNames {
            guard let array = output.featureValue(for: name)?.multiArrayValue else { continue }
            accumulator.observeKey(observePrefillFeature(array, tokenCount: tokenCount))
        }

        for name in valueNames {
            guard let array = output.featureValue(for: name)?.multiArrayValue else { continue }
            accumulator.observeValue(observePrefillFeature(array, tokenCount: tokenCount))
        }
    }

    private func updateTurboQuantProfileDiagnostics(_ profile: TurboQuantProfileAccumulator) {
        guard let averageKeyNorm = profile.averageKeyNorm,
              let averageValueNorm = profile.averageValueNorm,
              let averageKeyOutlierRatio = profile.averageKeyOutlierRatio
        else {
            return
        }

        let keyValueNormRatio = averageValueNorm > 0 ? averageKeyNorm / averageValueNorm : .infinity
        diagnostics.setNote("runtime.turbo_quant.profile.sample_token_count", value: "\(profile.sampleTokenCount)")
        diagnostics.setNote("runtime.turbo_quant.profile.profiled_head_count", value: "\(profile.profiledHeadCount)")
        diagnostics.setNote("runtime.turbo_quant.profile.head_dimension", value: "\(profile.headDimension)")
        diagnostics.setNote(
            "runtime.turbo_quant.profile.key_average_norm",
            value: String(format: "%.6f", averageKeyNorm)
        )
        diagnostics.setNote(
            "runtime.turbo_quant.profile.value_average_norm",
            value: String(format: "%.6f", averageValueNorm)
        )
        diagnostics.setNote(
            "runtime.turbo_quant.profile.kv_norm_ratio",
            value: String(format: "%.6f", keyValueNormRatio)
        )
        diagnostics.setNote(
            "runtime.turbo_quant.profile.key_average_outlier_ratio",
            value: String(format: "%.6f", averageKeyOutlierRatio)
        )
        diagnostics.setNote(
            "runtime.turbo_quant.profile.key_max_outlier_ratio",
            value: String(format: "%.6f", profile.keyMaxOutlierRatio)
        )
        diagnostics.setNote(
            "runtime.turbo_quant.profile.key_outlier_threshold_multiplier",
            value: String(format: "%.3f", profile.outlierThresholdMultiplier)
        )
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
}
