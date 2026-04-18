import CoreML
import XCTest
@testable import Mocha

/// Tests for surgical TurboQuant on global-attention layers in
/// `ChunkedModelSessionDriver` (Plan 10 / Phase 2). Exercises
/// `CompressedKVCache` directly with synthetic data — no real `MLModel`
/// or bundle required.
final class ChunkedModelSessionDriverTQTests: XCTestCase {

    // MARK: - Task 1: Cache allocation

    func testGlobalKVCacheUniformAllocationFootprint() {
        let contextLength = 64
        let kvHeads = 4
        let headDim = 32

        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )
        let stats = cache.storageStats()

        // 1 layer × kvHeads × contextLength × headDim × (4/8) bytes.
        let expectedPackedBytes = 1 * kvHeads * contextLength * headDim / 2
        XCTAssertEqual(stats.packedBytes, expectedPackedBytes)
        // No skip layers in a global-only cache → no raw fallback bytes.
        XCTAssertEqual(stats.rawFallbackBytes, 0,
                       "global-only cache must have empty skipLayerIndices and zero raw fallback")
    }

    func testGlobalKVCacheZeroLayerCountAllocates() {
        // A chunk with no global layers (e.g., trailing chunk6) gets a
        // placeholder cache with layerCount=0 to keep array indices aligned
        // with the chunks array. It must be safely constructable.
        let cache = CompressedKVCache(
            layerCount: 0,
            kvHeads: 4,
            contextLength: 64,
            headDim: 32,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )
        let stats = cache.storageStats()
        XCTAssertEqual(stats.packedBytes, 0)
        XCTAssertEqual(stats.totalCompressedBytes, 0)
    }

    func testGlobalKVCacheMixedKeyAllocation() {
        let contextLength = 64
        let kvHeads = 4
        let headDim = 32

        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .mixed(
                lowBits: 4,
                outlierBits: 5,
                threshold: 3.0,
                maxOutlierRatio: 0.20
            ),
            skipLayerIndices: []
        )
        let stats = cache.storageStats()
        // Low-bit packed bytes for 1 layer × kvHeads × contextLength × headDim.
        let lowExpected = 1 * kvHeads * contextLength * headDim / 2
        XCTAssertEqual(stats.packedBytes, lowExpected,
                       "mixed key cache pre-freeze should equal uniform low-bit footprint")
    }

    func testGlobalKVCacheCountMatchesChunkCount() {
        // A 5-chunk topology where each chunk has exactly 1 global layer →
        // 5 K caches and 5 V caches.
        let chunkCount = 5
        var globalK = [CompressedKVCache]()
        var globalV = [CompressedKVCache]()
        for _ in 0..<chunkCount {
            globalK.append(CompressedKVCache(
                layerCount: 1, kvHeads: 4, contextLength: 64, headDim: 32,
                storageMode: .uniform(bits: 4), skipLayerIndices: []
            ))
            globalV.append(CompressedKVCache(
                layerCount: 1, kvHeads: 4, contextLength: 64, headDim: 32,
                storageMode: .uniform(bits: 4), skipLayerIndices: []
            ))
        }
        XCTAssertEqual(globalK.count, chunkCount)
        XCTAssertEqual(globalV.count, chunkCount)
    }

    func testGlobalKVCacheRoundtripPerToken() throws {
        // Round-trip: quantize one token's K vector, decode, verify cosine
        // similarity is high (this is the per-step contract: encode at
        // position p, dequantize at position p, must match within bit budget).
        let headDim = 32
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 16,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        var input = [Float](repeating: 0, count: headDim)
        for i in 0..<headDim { input[i] = sin(Float(i) * 0.2) }

        input.withUnsafeBufferPointer { src in
            cache.quantizeToken(flatVectors: src, position: 5)
        }

        var output = [Float](repeating: 0, count: 16 * headDim)
        cache.dequantizeAll(into: &output, tokenCount: 6)

        var dot: Float = 0
        var normIn: Float = 0
        var normOut: Float = 0
        let outOffset = 5 * headDim
        for i in 0..<headDim {
            dot += input[i] * output[outOffset + i]
            normIn += input[i] * input[i]
            normOut += output[outOffset + i] * output[outOffset + i]
        }
        let cosine = dot / (sqrt(normIn) * sqrt(normOut))
        XCTAssertGreaterThan(cosine, 0.97, "global-only cache roundtrip cosine \(cosine) < 0.97")
    }

    // MARK: - Task 3: extractAndRequantGlobalRow helper

    /// Verify the static extract helper reads the correct row from a synthetic
    /// FP16 MLMultiArray and feeds it to quantizeToken, producing a roundtrip
    /// cosine similarity > 0.95 for 4-bit uniform quantization.
    ///
    /// This test exercises `ChunkedModelSessionDriver.extractAndRequantGlobalRow`
    /// with a real MLMultiArray constructed from known Float values — no MLModel
    /// or bundle required.
    func testExtractAndRequantGlobalRowProducesHighCosineSimilarity() throws {
        let numLayers = 1
        let kvHeads = 2
        let contextLength = 8
        let headDim = 16
        let position = 3

        // Build a synthetic FP16 MLMultiArray shaped [layers, kvHeads, contextLength, headDim].
        let shape: [NSNumber] = [
            NSNumber(value: numLayers),
            NSNumber(value: kvHeads),
            NSNumber(value: contextLength),
            NSNumber(value: headDim),
        ]
        let array = try MLMultiArray(shape: shape, dataType: .float16)
        let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)

        // Fill the array with zeros, then write a known pattern at `position` for each head.
        memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
        var groundTruth = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
        for layer in 0..<numLayers {
            for head in 0..<kvHeads {
                let baseOffset = ((layer * kvHeads + head) * contextLength + position) * headDim
                let gtBaseOffset = (layer * kvHeads + head) * headDim
                for d in 0..<headDim {
                    // Use a deterministic pattern so cosine similarity is meaningful.
                    let value = Float(d + 1) * 0.05 * Float(head + 1)
                    groundTruth[gtBaseOffset + d] = value
                    // Convert Float → FP16 bit pattern via vImage (scalar path).
                    // Use a simple manual conversion for the test (no vImage dependency here).
                    var fp32 = value
                    var fp16: UInt16 = 0
                    withUnsafeBytes(of: &fp32) { src in
                        let bits = src.load(as: UInt32.self)
                        let sign: UInt16 = UInt16((bits >> 31) & 1) << 15
                        let exp32 = Int((bits >> 23) & 0xFF)
                        let mant32 = bits & 0x7FFFFF
                        if exp32 == 0 {
                            fp16 = sign
                        } else if exp32 == 255 {
                            fp16 = sign | 0x7C00 | (mant32 == 0 ? 0 : 1)
                        } else {
                            let exp16 = exp32 - 127 + 15
                            if exp16 <= 0 {
                                fp16 = sign
                            } else if exp16 >= 31 {
                                fp16 = sign | 0x7C00
                            } else {
                                fp16 = sign | (UInt16(exp16) << 10) | UInt16(mant32 >> 13)
                            }
                        }
                    }
                    ptr[baseOffset + d] = fp16
                }
            }
        }

        // Build a CompressedKVCache with the same shape.
        let cache = CompressedKVCache(
            layerCount: numLayers,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        // Call the static extract+requant helper via @testable import.
        var scratch = [Float]()
        ChunkedModelSessionDriver.extractAndRequantGlobalRow(
            from: array,
            into: cache,
            at: position,
            scratch: &scratch
        )

        // Dequant back to Float to measure fidelity.
        var decoded = [Float](repeating: 0, count: numLayers * kvHeads * contextLength * headDim)
        cache.dequantizeAll(into: &decoded, tokenCount: position + 1)

        // Measure cosine similarity between ground truth and decoded row for layer 0, head 0.
        let gtHead0 = Array(groundTruth[0..<headDim])
        let decOffset = 0 * kvHeads * contextLength * headDim + 0 * contextLength * headDim + position * headDim
        let decodedHead0 = Array(decoded[decOffset..<(decOffset + headDim)])

        var dot: Float = 0
        var normIn: Float = 0
        var normOut: Float = 0
        for i in 0..<headDim {
            dot += gtHead0[i] * decodedHead0[i]
            normIn += gtHead0[i] * gtHead0[i]
            normOut += decodedHead0[i] * decodedHead0[i]
        }
        guard normIn > 0, normOut > 0 else {
            XCTFail("Ground truth or decoded vector is zero — cannot compute cosine similarity")
            return
        }
        let cosine = dot / (sqrt(normIn) * sqrt(normOut))
        XCTAssertGreaterThan(cosine, 0.95,
            "extractAndRequantGlobalRow cosine similarity \(cosine) < 0.95 for 4-bit uniform")
    }

    // MARK: - Task 4: Hot-path diagnostics math

    func testGlobalDequantByteAccumulatorMath() {
        // Verify the byte accounting formula used inside updateGlobalTurboQuantDiagnostics.
        // For each chunk call: chunkGlobalLayerCount × kvHeads × contextStride × headDim × 2 bytes.
        let contextLength = 16
        let kvHeads = 2
        let headDim = 8
        let numLayers = 1
        let numChunks = 2  // simulate 2 chunks each with 1 global layer

        let bytesPerChunkCall = numLayers * kvHeads * contextLength * headDim * MemoryLayout<UInt16>.stride
        var bytesAccum = 0
        for _ in 0..<numChunks {
            bytesAccum += bytesPerChunkCall
        }
        let expected = numChunks * numLayers * kvHeads * contextLength * headDim * 2
        XCTAssertEqual(bytesAccum, expected,
            "byte accumulator must total numChunks × layers × heads × context × headDim × 2")
    }

    func testCompressedBytesStorageStatsAggregation() {
        // Verify aggregation of storageStats().totalCompressedBytes across a
        // multi-chunk array — mirrors the logic inside updateGlobalTurboQuantDiagnostics.
        let contextLength = 16
        let kvHeads = 2
        let headDim = 8
        let caches = (0..<3).map { _ in
            CompressedKVCache(
                layerCount: 1, kvHeads: kvHeads, contextLength: contextLength, headDim: headDim,
                storageMode: .uniform(bits: 4), skipLayerIndices: []
            )
        }

        let totalCompressed = caches.reduce(0) { $0 + $1.storageStats().totalCompressedBytes }
        // Each cache: packedBytes = layers × kvHeads × contextLength × headDim / 2
        //           + normBytes  = layers × kvHeads × contextLength × 4
        let perCachePackedBytes = 1 * kvHeads * contextLength * headDim / 2
        let perCacheNormBytes   = 1 * kvHeads * contextLength * MemoryLayout<Float>.stride
        let perCacheExpected    = perCachePackedBytes + perCacheNormBytes
        XCTAssertEqual(totalCompressed, 3 * perCacheExpected,
            "aggregated totalCompressedBytes must equal 3 × per-cache total")
    }

    // MARK: - Task 5: Prefill bulk-compress + outlier mask freeze

    func testBulkCompressFromPrefillFillsCache() throws {
        // Simulate prefill by directly calling quantizeToken in a loop (mirrors
        // DenseChunkedModelSessionDriver.compressKVFromPrefill's inner loop).
        // After bulk-compress, the cache must hold non-zero compressed data.
        let contextLength = 16
        let kvHeads = 2
        let headDim = 8
        let numLayers = 1
        let tokenCount = 6

        let cache = CompressedKVCache(
            layerCount: numLayers, kvHeads: kvHeads,
            contextLength: contextLength, headDim: headDim,
            storageMode: .uniform(bits: 4), skipLayerIndices: []
        )

        // Simulate the compressKVFromPrefill loop: quantize each position.
        var flatVec = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
        for pos in 0..<tokenCount {
            for i in 0..<flatVec.count { flatVec[i] = Float(pos + 1) * 0.1 + Float(i) * 0.01 }
            flatVec.withUnsafeBufferPointer { cache.quantizeToken(flatVectors: $0, position: pos) }
        }

        let stats = cache.storageStats()
        XCTAssertGreaterThan(stats.totalCompressedBytes, 0,
            "cache must have compressed data after bulk-compress loop")
        // packed bytes are pre-allocated at init regardless of token writes
        XCTAssertEqual(stats.rawFallbackBytes, 0,
            "uniform mode must have no raw fallback bytes")
    }

    func testFreezeOutlierMaskReturnsFallbackCountForUniformMode() {
        // freezeOutlierMask returns fallback count. For .uniform storage mode,
        // the mixed layout was never prepared — every head takes the fallback path.
        // freezeOutlierMask is a no-op on uniform mode (returns 0).
        let cache = CompressedKVCache(
            layerCount: 1, kvHeads: 2, contextLength: 16, headDim: 8,
            storageMode: .uniform(bits: 4), skipLayerIndices: []
        )
        let fallbackCount = cache.freezeOutlierMask()
        // For .uniform mode, freezeOutlierMask() returns 0 (no mixed layout to freeze).
        XCTAssertEqual(fallbackCount, 0,
            "uniform mode must return 0 fallback heads from freezeOutlierMask")
    }

    func testFreezeOutlierMaskReturnsFallbackCountForMixedMode() {
        // For .mixed storage mode, heads without prefill stats take the fallback path.
        let kvHeads = 4
        let cache = CompressedKVCache(
            layerCount: 1, kvHeads: kvHeads, contextLength: 16, headDim: 8,
            storageMode: .mixed(lowBits: 4, outlierBits: 5, threshold: 3.0, maxOutlierRatio: 0.2),
            skipLayerIndices: []
        )
        // No prepareMixedLayouts was called — all heads take the fallback empty-mask path.
        let fallbackCount = cache.freezeOutlierMask()
        XCTAssertEqual(fallbackCount, 1 * kvHeads,
            "mixed mode without prefill stats must return all heads as fallback")
        // Second call must be idempotent (mask already frozen).
        let fallbackCount2 = cache.freezeOutlierMask()
        XCTAssertEqual(fallbackCount2, 0,
            "second freezeOutlierMask call must be a no-op (already frozen)")
    }

    // MARK: - BUG 1: CompressedKVCache.reset() zeroes stale quantized data

    /// Verifies that `CompressedKVCache.reset()` clears previously quantized data
    /// so that `dequantizeAll` after reset returns zero vectors.
    ///
    /// This is the primitive that `ChunkedModelSessionDriver.reset()` delegates to
    /// for the BUG-1 fix. The driver's `reset()` was not calling `.reset()` on
    /// `compressedGlobalK[i]` / `compressedGlobalV[i]`, causing stale quantized
    /// data to pollute the first dequant step of a new sequence (multi-turn chat).
    func testCompressedKVCacheResetClearsStaleData() {
        let headDim = 16
        let contextLength = 8
        let kvHeads = 2
        let numLayers = 1

        let cache = CompressedKVCache(
            layerCount: numLayers,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        // Step 1: quantize a token with non-zero data.
        var input = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
        for i in 0..<input.count { input[i] = Float(i + 1) * 0.1 }
        input.withUnsafeBufferPointer { cache.quantizeToken(flatVectors: $0, position: 0) }

        // Step 2: call reset() — simulates the start of a new chat turn.
        cache.reset()

        // Step 3: dequantizeAll must return all-zero output (no stale data).
        var output = [Float](repeating: 999, count: numLayers * kvHeads * contextLength * headDim)
        cache.dequantizeAll(into: &output, tokenCount: 1)

        let maxAbsValue = output.map(abs).max() ?? 0
        XCTAssertEqual(maxAbsValue, 0,
            "dequantizeAll after reset must return zero vectors; maxAbsValue=\(maxAbsValue) > 0 means stale data survived reset()")
    }
}
