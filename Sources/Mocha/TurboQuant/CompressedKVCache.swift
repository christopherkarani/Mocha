import Accelerate
import Foundation

/// Compressed storage for one set of K or V cache tensors using TurboQuant.
///
/// The cache supports two modes:
/// - uniform: full-vector TurboQuant at one bit width
/// - mixed: low-bit full-vector TurboQuant for the normal component plus a
///   higher-precision sparse outlier component with a frozen channel mask
final class CompressedKVCache {
    enum StorageMode: Sendable, Equatable {
        case uniform(bits: Int)
        case mixed(lowBits: Int, outlierBits: Int, threshold: Float, maxOutlierRatio: Float)
    }

    struct StorageStats: Sendable, Equatable {
        let packedBytes: Int
        let normBytes: Int
        let maskBytes: Int
        let rawFallbackBytes: Int
        let totalCompressedBytes: Int
        let baselineFP16Bytes: Int
        let effectiveAverageBits: Float
    }

    let layerCount: Int
    let kvHeads: Int
    let contextLength: Int
    let headDim: Int
    let storageMode: StorageMode
    let skipLayerIndices: Set<Int>

    private final class HeadStorage {
        struct MixedLayout {
            let outlierIndices: [Int]
            let maskByteCount: Int
        }

        let headDim: Int
        let slotCount: Int
        let storageMode: StorageMode
        let isSkipLayer: Bool

        private(set) var lowCoder: TurboQuantCoder?
        private(set) var lowPacked: [UInt8]
        private(set) var lowNorms: [Float]
        private(set) var rawHead: [Float]

        private(set) var mixedLayout: MixedLayout?
        private(set) var outlierCoder: TurboQuantCoder?
        private(set) var outlierPacked: [UInt8]
        private(set) var outlierNorms: [Float]
        private(set) var rawOutliers: [Float]
        private var normalComponentScratch: [Float]
        private var outlierScratch: [Float]
        private let seed: UInt64

        init(
            headDim: Int,
            slotCount: Int,
            storageMode: StorageMode,
            isSkipLayer: Bool,
            seed: UInt64
        ) {
            self.headDim = headDim
            self.slotCount = slotCount
            self.storageMode = storageMode
            self.isSkipLayer = isSkipLayer
            self.seed = seed
            self.lowPacked = []
            self.lowNorms = []
            self.rawHead = []
            self.outlierPacked = []
            self.outlierNorms = []
            self.rawOutliers = []
            self.normalComponentScratch = [Float](repeating: 0, count: headDim)
            self.outlierScratch = []

            if isSkipLayer {
                self.rawHead = [Float](repeating: 0, count: slotCount * headDim)
                self.lowCoder = nil
                return
            }

            switch storageMode {
            case .uniform(let bits):
                let coder = TurboQuantCoder(dim: headDim, bits: bits, seed: seed)
                self.lowCoder = coder
                self.lowPacked = [UInt8](repeating: 0, count: slotCount * coder.packedByteCount)
                self.lowNorms = [Float](repeating: 0, count: slotCount)

            case .mixed(let lowBits, _, _, _):
                let coder = TurboQuantCoder(dim: headDim, bits: lowBits, seed: seed)
                self.lowCoder = coder
                self.lowPacked = [UInt8](repeating: 0, count: slotCount * coder.packedByteCount)
                self.lowNorms = [Float](repeating: 0, count: slotCount)
            }
        }

        func prepareMixedLayout(channelRMS: [Float]) {
            guard !isSkipLayer else { return }
            guard case let .mixed(_, outlierBits, threshold, maxOutlierRatio) = storageMode else { return }
            guard mixedLayout == nil else { return }
            precondition(channelRMS.count == headDim)

            let outlierIndices = Self.detectOutlierIndices(
                channelRMS: channelRMS,
                threshold: threshold,
                maxOutlierRatio: maxOutlierRatio
            )
            let layout = MixedLayout(
                outlierIndices: outlierIndices,
                maskByteCount: outlierIndices.isEmpty ? 0 : (headDim + 7) / 8
            )
            mixedLayout = layout

            guard !outlierIndices.isEmpty else { return }

            outlierScratch = [Float](repeating: 0, count: outlierIndices.count)
            if outlierIndices.count >= 3 {
                let coder = TurboQuantCoder(dim: outlierIndices.count, bits: outlierBits, seed: seed &+ 0x9E37_79B9)
                outlierCoder = coder
                outlierPacked = [UInt8](repeating: 0, count: slotCount * coder.packedByteCount)
                outlierNorms = [Float](repeating: 0, count: slotCount)
            } else {
                rawOutliers = [Float](repeating: 0, count: slotCount * outlierIndices.count)
            }
        }

        /// Finalize the mixed-precision outlier mask with a best-effort empty
        /// layout. Called once at the end of prefill (or before the first
        /// decode step) for `.mixed` storage: if `prepareMixedLayout` was
        /// already invoked with real channel statistics, this is a no-op; if
        /// not (no prefill ran, or bundle expects zero outliers), we freeze
        /// an empty outlier set so subsequent `encode` calls never trigger
        /// the per-token auto-freeze fallback with a single vector's stats.
        func freezeOutlierMaskIfNeeded() -> Bool {
            guard !isSkipLayer else { return false }
            guard case .mixed = storageMode else { return false }
            guard mixedLayout == nil else { return false }
            prepareMixedLayout(channelRMS: [Float](repeating: 0, count: headDim))
            return true
        }

        var hasFrozenMixedLayout: Bool {
            mixedLayout != nil
        }

        func debugOutlierIndices() -> [Int] {
            mixedLayout?.outlierIndices ?? []
        }

        func encode(vector: UnsafeBufferPointer<Float>, position: Int) {
            precondition(vector.count >= headDim)
            precondition(position < slotCount)

            if isSkipLayer {
                rawHead.withUnsafeMutableBufferPointer { dst in
                    memcpy(
                        dst.baseAddress!.advanced(by: position * headDim),
                        vector.baseAddress!,
                        headDim * MemoryLayout<Float>.stride
                    )
                }
                return
            }

            guard var lowCoder else {
                return
            }

            switch storageMode {
            case .uniform:
                let packedOffset = position * lowCoder.packedByteCount
                lowPacked.withUnsafeMutableBufferPointer { dst in
                    let packedSlice = UnsafeMutableBufferPointer(
                        start: dst.baseAddress!.advanced(by: packedOffset),
                        count: lowCoder.packedByteCount
                    )
                    lowNorms[position] = lowCoder.encode(input: vector, packed: packedSlice)
                }
                self.lowCoder = lowCoder

            case .mixed:
                if mixedLayout == nil {
                    prepareMixedLayout(channelRMS: Array(vector).map(abs))
                }

                normalComponentScratch.withUnsafeMutableBufferPointer { scratch in
                    memcpy(
                        scratch.baseAddress!,
                        vector.baseAddress!,
                        headDim * MemoryLayout<Float>.stride
                    )
                    if let outlierIndices = mixedLayout?.outlierIndices {
                        for index in outlierIndices {
                            scratch[index] = 0
                        }
                    }

                    let packedOffset = position * lowCoder.packedByteCount
                    lowPacked.withUnsafeMutableBufferPointer { dst in
                        let packedSlice = UnsafeMutableBufferPointer(
                            start: dst.baseAddress!.advanced(by: packedOffset),
                            count: lowCoder.packedByteCount
                        )
                        let scratchInput = UnsafeBufferPointer(
                            start: scratch.baseAddress,
                            count: scratch.count
                        )
                        lowNorms[position] = lowCoder.encode(
                            input: scratchInput,
                            packed: packedSlice
                        )
                    }
                }
                self.lowCoder = lowCoder

                guard let layout = mixedLayout, !layout.outlierIndices.isEmpty else {
                    return
                }

                for (index, channel) in layout.outlierIndices.enumerated() {
                    outlierScratch[index] = vector[channel]
                }

                if var outlierCoder {
                    let packedOffset = position * outlierCoder.packedByteCount
                    outlierPacked.withUnsafeMutableBufferPointer { dst in
                        let packedSlice = UnsafeMutableBufferPointer(
                            start: dst.baseAddress!.advanced(by: packedOffset),
                            count: outlierCoder.packedByteCount
                        )
                        outlierScratch.withUnsafeBufferPointer { src in
                            outlierNorms[position] = outlierCoder.encode(input: src, packed: packedSlice)
                        }
                    }
                    self.outlierCoder = outlierCoder
                } else {
                    let rawOffset = position * layout.outlierIndices.count
                    rawOutliers.withUnsafeMutableBufferPointer { dst in
                        outlierScratch.withUnsafeBufferPointer { src in
                            memcpy(
                                dst.baseAddress!.advanced(by: rawOffset),
                                src.baseAddress!,
                                layout.outlierIndices.count * MemoryLayout<Float>.stride
                            )
                        }
                    }
                }
            }
        }

        func decode(position: Int, into output: UnsafeMutableBufferPointer<Float>) {
            precondition(output.count >= headDim)
            precondition(position < slotCount)

            if isSkipLayer {
                rawHead.withUnsafeBufferPointer { src in
                    memcpy(
                        output.baseAddress!,
                        src.baseAddress!.advanced(by: position * headDim),
                        headDim * MemoryLayout<Float>.stride
                    )
                }
                return
            }

            guard var lowCoder else {
                return
            }

            let packedOffset = position * lowCoder.packedByteCount
            lowPacked.withUnsafeBufferPointer { src in
                let packedSlice = UnsafeBufferPointer(
                    start: src.baseAddress!.advanced(by: packedOffset),
                    count: lowCoder.packedByteCount
                )
                lowCoder.decode(packed: packedSlice, norm: lowNorms[position], output: output)
            }
            self.lowCoder = lowCoder

            guard case .mixed = storageMode, let layout = mixedLayout, !layout.outlierIndices.isEmpty else {
                return
            }

            if var outlierCoder {
                let packedOffset = position * outlierCoder.packedByteCount
                outlierPacked.withUnsafeBufferPointer { src in
                    let packedSlice = UnsafeBufferPointer(
                        start: src.baseAddress!.advanced(by: packedOffset),
                        count: outlierCoder.packedByteCount
                    )
                    outlierScratch.withUnsafeMutableBufferPointer { scratch in
                        outlierCoder.decode(packed: packedSlice, norm: outlierNorms[position], output: scratch)
                    }
                }
                self.outlierCoder = outlierCoder
                for (index, channel) in layout.outlierIndices.enumerated() {
                    output[channel] = outlierScratch[index]
                }
            } else {
                let rawOffset = position * layout.outlierIndices.count
                rawOutliers.withUnsafeBufferPointer { src in
                    for (index, channel) in layout.outlierIndices.enumerated() {
                        output[channel] = src[rawOffset + index]
                    }
                }
            }
        }

        func reset() {
            if !lowPacked.isEmpty {
                lowPacked.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if !lowNorms.isEmpty {
                lowNorms.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if !rawHead.isEmpty {
                rawHead.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if !outlierPacked.isEmpty {
                outlierPacked.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if !outlierNorms.isEmpty {
                outlierNorms.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if !rawOutliers.isEmpty {
                rawOutliers.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
        }

        func storageStats() -> StorageStats {
            let packedBytes = lowPacked.count + outlierPacked.count
            let normBytes = lowNorms.count * MemoryLayout<Float>.stride
                + outlierNorms.count * MemoryLayout<Float>.stride
            let maskBytes = mixedLayout?.maskByteCount ?? 0
            let rawBytes = rawHead.count * MemoryLayout<Float>.stride
                + rawOutliers.count * MemoryLayout<Float>.stride
            let total = packedBytes + normBytes + maskBytes + rawBytes
            let baseline = slotCount * headDim * MemoryLayout<UInt16>.stride
            let avgBits = Float(total * 8) / Float(max(slotCount * headDim, 1))
            return StorageStats(
                packedBytes: packedBytes,
                normBytes: normBytes,
                maskBytes: maskBytes,
                rawFallbackBytes: rawBytes,
                totalCompressedBytes: total,
                baselineFP16Bytes: baseline,
                effectiveAverageBits: avgBits
            )
        }

        private static func detectOutlierIndices(
            channelRMS: [Float],
            threshold: Float,
            maxOutlierRatio: Float
        ) -> [Int] {
            let sorted = channelRMS.sorted()
            let median = sorted[sorted.count / 2]
            guard median > 1e-8 else { return [] }

            var candidates = channelRMS.enumerated()
                .filter { $0.element > threshold * median }
                .sorted { $0.element > $1.element }
                .map(\.offset)

            let maxOutliers = max(0, Int(Float(channelRMS.count) * maxOutlierRatio))
            if candidates.count > maxOutliers, maxOutliers > 0 {
                candidates = Array(candidates.prefix(maxOutliers))
            } else if maxOutliers == 0 {
                candidates = []
            }

            return candidates.sorted()
        }
    }

    private let headStorages: [HeadStorage]
    private var decodeScratch: [Float]

    init(
        layerCount: Int,
        kvHeads: Int,
        contextLength: Int,
        headDim: Int,
        storageMode: StorageMode = .uniform(bits: 4),
        skipLayerIndices: Set<Int>,
        perLayerSlotCounts: [Int]? = nil
    ) {
        self.layerCount = layerCount
        self.kvHeads = kvHeads
        self.contextLength = contextLength
        self.headDim = headDim
        self.storageMode = storageMode
        self.skipLayerIndices = skipLayerIndices
        self.decodeScratch = [Float](repeating: 0, count: headDim)

        if let perLayerSlotCounts {
            precondition(
                perLayerSlotCounts.count == layerCount,
                "perLayerSlotCounts.count (\(perLayerSlotCounts.count)) must equal layerCount (\(layerCount))"
            )
            precondition(
                perLayerSlotCounts.allSatisfy { $0 > 0 && $0 <= contextLength },
                "every per-layer slot count must be in (0, \(contextLength)]"
            )
        }

        self.headStorages = (0..<(layerCount * kvHeads)).map { index in
            let layer = index / kvHeads
            let seed = UInt64(index) &* 2_654_435_761 &+ 1
            let resolvedSlotCount = perLayerSlotCounts?[layer] ?? contextLength
            return HeadStorage(
                headDim: headDim,
                slotCount: resolvedSlotCount,
                storageMode: storageMode,
                isSkipLayer: skipLayerIndices.contains(layer),
                seed: seed
            )
        }
    }

    func prepareMixedLayouts(channelRMSByVector: [[Float]]) {
        precondition(channelRMSByVector.count == headStorages.count)
        for (index, channelRMS) in channelRMSByVector.enumerated() {
            headStorages[index].prepareMixedLayout(channelRMS: channelRMS)
        }
    }

    /// Freeze the mixed-precision outlier mask on every head that does not
    /// yet have one. Returns the number of heads that took the fallback
    /// (empty-mask) path — non-zero means prefill was skipped for those
    /// heads, and decode will run without any outlier-bucket quantization.
    ///
    /// Safe to call at end of prefill: heads with real channel statistics
    /// from `prepareMixedLayouts` are already frozen and left untouched.
    @discardableResult
    func freezeOutlierMask() -> Int {
        guard case .mixed = storageMode else { return 0 }
        var fallbackCount = 0
        for storage in headStorages where storage.freezeOutlierMaskIfNeeded() {
            fallbackCount += 1
        }
        return fallbackCount
    }

    /// Number of heads whose mixed-precision outlier mask has been frozen.
    /// Equals `layerCount * kvHeads` after a correctly-run prefill; lower
    /// means some heads will use the per-vector auto-freeze fallback.
    var frozenMixedLayoutCount: Int {
        headStorages.reduce(0) { $0 + ($1.hasFrozenMixedLayout ? 1 : 0) }
    }

    func debugOutlierIndices(layer: Int, head: Int) -> [Int] {
        headStorages[layer * kvHeads + head].debugOutlierIndices()
    }

    /// Quantize one token's K/V vectors at the given position.
    /// - Parameter vectors: [layers * heads] vectors, each [dim] Floats
    func quantizeToken(vectors: [[Float]], position: Int) {
        precondition(vectors.count == headStorages.count)
        for (index, vector) in vectors.enumerated() {
            vector.withUnsafeBufferPointer { src in
                headStorages[index].encode(vector: src, position: position)
            }
        }
    }

    /// Quantize one token from a flat buffer laid out as [layer*head][dim].
    func quantizeToken(flatVectors: UnsafeBufferPointer<Float>, position: Int) {
        precondition(flatVectors.count >= headStorages.count * headDim)
        for index in 0..<headStorages.count {
            let offset = index * headDim
            let slice = UnsafeBufferPointer(
                start: flatVectors.baseAddress!.advanced(by: offset),
                count: headDim
            )
            headStorages[index].encode(vector: slice, position: position)
        }
    }

    /// Dequantize all positions into a flat Float buffer.
    /// Output layout: [layers, heads, contextLength, dim] as contiguous Floats.
    func dequantizeAll(into dest: inout [Float], tokenCount: Int) {
        dest.withUnsafeMutableBufferPointer { destBuf in
            for index in 0..<headStorages.count {
                let storage = headStorages[index]
                let headBaseOffset = index * contextLength * headDim
                let decodeUpper = min(tokenCount, storage.slotCount)
                for pos in 0..<decodeUpper {
                    let destOffset = headBaseOffset + pos * headDim
                    let outSlice = UnsafeMutableBufferPointer(
                        start: destBuf.baseAddress!.advanced(by: destOffset),
                        count: headDim
                    )
                    storage.decode(position: pos, into: outSlice)
                }
                let zeroStart = headBaseOffset + decodeUpper * headDim
                let zeroCount = (contextLength - decodeUpper) * headDim
                if zeroCount > 0 {
                    memset(
                        destBuf.baseAddress!.advanced(by: zeroStart),
                        0,
                        zeroCount * MemoryLayout<Float>.stride
                    )
                }
            }
        }
    }

    /// Dequantize all positions directly into Float16 bit patterns (UInt16).
    func dequantizeIntoFP16(_ dest: UnsafeMutablePointer<UInt16>, tokenCount: Int, contextStride: Int) {
        for index in 0..<headStorages.count {
            let storage = headStorages[index]
            let headBaseOffset = index * contextStride * headDim
            let decodeUpper = min(tokenCount, storage.slotCount)
            for pos in 0..<decodeUpper {
                let destOffset = headBaseOffset + pos * headDim
                decodeScratch.withUnsafeMutableBufferPointer { scratch in
                    storage.decode(position: pos, into: scratch)
                    convertFloatToFloat16(
                        src: scratch.baseAddress!,
                        dst: dest.advanced(by: destOffset),
                        count: headDim
                    )
                }
            }
            let zeroStart = headBaseOffset + decodeUpper * headDim
            let zeroCount = (contextStride - decodeUpper) * headDim
            if zeroCount > 0 {
                memset(dest.advanced(by: zeroStart), 0, zeroCount * MemoryLayout<UInt16>.stride)
            }
        }
    }

    func reset() {
        headStorages.forEach { $0.reset() }
    }

    func storageStats() -> StorageStats {
        let partials = headStorages.map { $0.storageStats() }
        let packedBytes = partials.reduce(0) { $0 + $1.packedBytes }
        let normBytes = partials.reduce(0) { $0 + $1.normBytes }
        let maskBytes = partials.reduce(0) { $0 + $1.maskBytes }
        let rawBytes = partials.reduce(0) { $0 + $1.rawFallbackBytes }
        let total = partials.reduce(0) { $0 + $1.totalCompressedBytes }
        let baseline = partials.reduce(0) { $0 + $1.baselineFP16Bytes }
        let avgBits = Float(total * 8) / Float(max(layerCount * kvHeads * contextLength * headDim, 1))
        return StorageStats(
            packedBytes: packedBytes,
            normBytes: normBytes,
            maskBytes: maskBytes,
            rawFallbackBytes: rawBytes,
            totalCompressedBytes: total,
            baselineFP16Bytes: baseline,
            effectiveAverageBits: avgBits
        )
    }

    private func convertFloatToFloat16(src: UnsafePointer<Float>, dst: UnsafeMutablePointer<UInt16>, count: Int) {
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: src),
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride
        )
        var dstBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(dst),
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<UInt16>.stride
        )
        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, vImage_Flags(kvImageNoFlags))
    }
}
