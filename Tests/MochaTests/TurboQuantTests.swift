import Accelerate
import CoreML
import XCTest
@testable import Mocha

final class TurboQuantTests: XCTestCase {

    // MARK: - LloydMaxCodebook

    func testCodebookHas16SymmetricCentroids() {
        let c = LloydMaxCodebook.centroids
        XCTAssertEqual(c.count, 16)
        for i in 0..<8 {
            XCTAssertEqual(c[i] + c[15 - i], 0.0, accuracy: 0.001,
                           "Centroid symmetry failed at index \(i)")
        }
    }

    func testCodebookQuantizesZeroToMiddleIndices() {
        let idx = LloydMaxCodebook.quantize(0.0)
        XCTAssertTrue(idx == 7 || idx == 8,
                      "Expected index 7 or 8 for zero, got \(idx)")
    }

    func testCodebookQuantizeDequantizeRoundtrip() {
        let testValues: [Float] = [-2.5, -1.0, -0.3, 0.0, 0.3, 1.0, 2.5]
        for val in testValues {
            let idx = LloydMaxCodebook.quantize(val)
            let reconstructed = LloydMaxCodebook.dequantize(idx)
            XCTAssertEqual(reconstructed, val, accuracy: 0.5,
                           "Roundtrip failed for value \(val): got \(reconstructed)")
        }
    }

    // MARK: - WalshHadamardTransform

    func testWHTForwardInverseRoundtrip() {
        let dim = 128
        var wht = WalshHadamardTransform(dim: dim, seed: 42)
        var input = [Float](repeating: 0, count: dim)
        for i in 0..<dim { input[i] = Float(i) / Float(dim) }

        var forward = [Float](repeating: 0, count: dim)
        var recovered = [Float](repeating: 0, count: dim)

        input.withUnsafeBufferPointer { inp in
            forward.withUnsafeMutableBufferPointer { fwd in
                wht.forward(inp, output: fwd)
            }
        }
        forward.withUnsafeBufferPointer { fwd in
            recovered.withUnsafeMutableBufferPointer { rec in
                wht.inverse(fwd, output: rec)
            }
        }

        for i in 0..<dim {
            XCTAssertEqual(recovered[i], input[i], accuracy: 0.01,
                           "Position \(i): expected \(input[i]), got \(recovered[i])")
        }
    }

    // MARK: - TurboQuantCoder

    func testTurboQuantRoundtripCosineSimilarity() throws {
        let dim = 128
        var coder = TurboQuantCoder(dim: dim, bits: 4, seed: 42)

        var input = [Float](repeating: 0, count: dim)
        for i in 0..<dim { input[i] = sin(Float(i) * 0.1) }

        var packed = [UInt8](repeating: 0, count: dim / 2)
        var norm: Float = 0
        input.withUnsafeBufferPointer { inp in
            packed.withUnsafeMutableBufferPointer { p in
                norm = coder.encode(input: inp, packed: p)
            }
        }

        XCTAssertGreaterThan(norm, 0)

        var output = [Float](repeating: 0, count: dim)
        packed.withUnsafeBufferPointer { p in
            output.withUnsafeMutableBufferPointer { out in
                coder.decode(packed: p, norm: norm, output: out)
            }
        }

        var dot: Float = 0, normA: Float = 0, normB: Float = 0
        for i in 0..<dim {
            dot += input[i] * output[i]
            normA += input[i] * input[i]
            normB += output[i] * output[i]
        }
        let cosSim = dot / (sqrt(normA) * sqrt(normB))
        XCTAssertGreaterThan(cosSim, 0.95, "Cosine similarity \(cosSim) too low")
    }

    func testTurboQuantPackedSize() throws {
        let dim = 128
        var coder = TurboQuantCoder(dim: dim, bits: 4, seed: 0)
        let input = [Float](repeating: 1.0 / sqrt(Float(dim)), count: dim)
        var packed = [UInt8](repeating: 0, count: coder.packedByteCount)
        input.withUnsafeBufferPointer { inp in
            packed.withUnsafeMutableBufferPointer { p in
                _ = coder.encode(input: inp, packed: p)
            }
        }
        XCTAssertTrue(packed.contains(where: { $0 != 0 }))
    }

    func testBitPackerRoundtrip3Bit() {
        let source: [UInt8] = [0, 1, 2, 3, 4, 5, 6, 7, 3, 1, 6]
        var packed = [UInt8](repeating: 0, count: BitPacker.packedByteCount(valueCount: source.count, bits: 3))
        var unpacked = [UInt8](repeating: 0, count: source.count)

        source.withUnsafeBufferPointer { src in
            packed.withUnsafeMutableBufferPointer { dst in
                BitPacker.pack(indices: src, bits: 3, into: dst)
            }
        }
        packed.withUnsafeBufferPointer { src in
            unpacked.withUnsafeMutableBufferPointer { dst in
                BitPacker.unpack(packed: src, bits: 3, into: dst)
            }
        }

        XCTAssertEqual(unpacked, source)
    }

    func testHigherBitWidthReducesTurboQuantError() throws {
        let dim = 128
        let input = (0..<dim).map { sin(Float($0) * 0.09) + cos(Float($0) * 0.03) * 0.2 }

        var lowBitCoder = TurboQuantCoder(dim: dim, bits: 3, seed: 42)
        var highBitCoder = TurboQuantCoder(dim: dim, bits: 6, seed: 42)
        var lowPacked = [UInt8](repeating: 0, count: lowBitCoder.packedByteCount)
        var highPacked = [UInt8](repeating: 0, count: highBitCoder.packedByteCount)
        var lowNorm: Float = 0
        var highNorm: Float = 0

        input.withUnsafeBufferPointer { inp in
            lowPacked.withUnsafeMutableBufferPointer { dst in
                lowNorm = lowBitCoder.encode(input: inp, packed: dst)
            }
            highPacked.withUnsafeMutableBufferPointer { dst in
                highNorm = highBitCoder.encode(input: inp, packed: dst)
            }
        }

        var lowOutput = [Float](repeating: 0, count: dim)
        var highOutput = [Float](repeating: 0, count: dim)
        lowPacked.withUnsafeBufferPointer { src in
            lowOutput.withUnsafeMutableBufferPointer { dst in
                lowBitCoder.decode(packed: src, norm: lowNorm, output: dst)
            }
        }
        highPacked.withUnsafeBufferPointer { src in
            highOutput.withUnsafeMutableBufferPointer { dst in
                highBitCoder.decode(packed: src, norm: highNorm, output: dst)
            }
        }

        let lowMSE = zip(input, lowOutput).reduce(Float.zero) { partial, pair in
            let diff = pair.0 - pair.1
            return partial + diff * diff
        } / Float(dim)
        let highMSE = zip(input, highOutput).reduce(Float.zero) { partial, pair in
            let diff = pair.0 - pair.1
            return partial + diff * diff
        } / Float(dim)

        XCTAssertLessThanOrEqual(highMSE, lowMSE)
    }

    // MARK: - CompressedKVCache

    func testCompressedCacheRoundtrip() throws {
        let layers = 2
        let heads = 2
        let context = 8
        let dim = 128
        let tokenCount = 3

        let cache = CompressedKVCache(
            layerCount: layers,
            kvHeads: heads,
            contextLength: context,
            headDim: dim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        let vecCount = layers * heads
        var sourceVectors = [[Float]](repeating: [Float](repeating: 0, count: dim), count: vecCount)
        for v in 0..<vecCount {
            for d in 0..<dim {
                sourceVectors[v][d] = sin(Float(v * dim + d) * 0.05)
            }
        }

        for pos in 0..<tokenCount {
            cache.quantizeToken(vectors: sourceVectors, position: pos)
        }

        let totalElements = layers * heads * context * dim
        var dest = [Float](repeating: 0, count: totalElements)
        cache.dequantizeAll(into: &dest, tokenCount: tokenCount)

        for layer in 0..<layers {
            for head in 0..<heads {
                for pos in 0..<tokenCount {
                    let offset = ((layer * heads + head) * context + pos) * dim
                    let slice = Array(dest[offset..<(offset + dim)])
                    let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
                    XCTAssertGreaterThan(norm, 0.01, "Expected non-zero at layer=\(layer) head=\(head) pos=\(pos)")
                }
                // Positions beyond tokenCount should be zero
                for pos in tokenCount..<context {
                    let offset = ((layer * heads + head) * context + pos) * dim
                    let slice = Array(dest[offset..<(offset + dim)])
                    let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
                    XCTAssertEqual(norm, 0, accuracy: 0.001)
                }
            }
        }
    }

    func testCompressedCacheMemoryRatio() {
        let layers = 28
        let heads = 8
        let context = 2048
        let dim = 128

        let fp16Bytes = layers * heads * context * dim * 2
        let tq4Bytes = layers * heads * context * (dim / 2 + 4)  // packed + float norm
        let ratio = Float(fp16Bytes) / Float(tq4Bytes)
        XCTAssertGreaterThan(ratio, 3.5, "Expected > 3.5x compression, got \(ratio)x")
    }

    // MARK: - Shared Scratch Memory Savings

    func testSharedScratchMemorySavingsAtCtx2048() {
        // 28-layer model, 4 equal chunks of 7 layers, 8 KV heads, dim=128
        let chunks = 4
        let layersPerChunk = 7
        let heads = 8
        let ctx = 2048
        let dim = 128
        let fp16BytesPer = layersPerChunk * heads * ctx * dim * 2 // one chunk's K or V

        // Old: 4 K caches + 4 V caches (persistent) + 4 compressed K + 4 compressed V
        let oldFP16 = chunks * 2 * fp16BytesPer  // 232 MB
        let tq4BytesPer = layersPerChunk * heads * ctx * (dim / 2 + 4)
        let oldTQ = chunks * 2 * tq4BytesPer
        let oldTotal = oldFP16 + oldTQ

        // New: 1 shared K scratch + 1 shared V scratch + 4 compressed K + 4 compressed V
        let newScratch = 2 * fp16BytesPer  // 58 MB (1 K + 1 V)
        let newTQ = chunks * 2 * tq4BytesPer
        let newTotal = newScratch + newTQ

        let savingMB = Float(oldTotal - newTotal) / (1024 * 1024)
        XCTAssertGreaterThan(savingMB, 150,
            "Expected > 150 MB savings at ctx2048, got \(savingMB) MB")
    }

    func testSharedScratchMemorySavingsAtCtx8192() {
        let chunks = 4
        let layersPerChunk = 7
        let heads = 8
        let ctx = 8192
        let dim = 128
        let fp16BytesPer = layersPerChunk * heads * ctx * dim * 2

        let oldFP16 = chunks * 2 * fp16BytesPer
        let tq4BytesPer = layersPerChunk * heads * ctx * (dim / 2 + 4)
        let oldTQ = chunks * 2 * tq4BytesPer
        let oldTotal = oldFP16 + oldTQ

        let newScratch = 2 * fp16BytesPer
        let newTQ = chunks * 2 * tq4BytesPer
        let newTotal = newScratch + newTQ

        let savingMB = Float(oldTotal - newTotal) / (1024 * 1024)
        XCTAssertGreaterThan(savingMB, 600,
            "Expected > 600 MB savings at ctx8192, got \(savingMB) MB")
    }

    // MARK: - compressKVFromPrefill

    func testCompressKVFromPrefillRoundtrip() throws {
        let layers = 2
        let heads = 2
        let context = 8
        let dim = 128
        let tokenCount = 3

        // Build a fake FP16 prefill output tensor [layers, heads, context, dim].
        let shape: [NSNumber] = [
            NSNumber(value: layers),
            NSNumber(value: heads),
            NSNumber(value: context),
            NSNumber(value: dim),
        ]
        let source = try MLMultiArray(shape: shape, dataType: .float16)
        let totalElements = layers * heads * context * dim
        let srcPtr = source.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)

        // Fill active positions with recognisable Float16 values (small positive floats).
        // Float16 bit patterns: 0x3C00 = 1.0, 0x4000 = 2.0, etc.
        // Use a simpler approach: convert known Floats to Float16.
        var floatScratch = [Float](repeating: 0, count: dim)
        for layer in 0..<layers {
            for head in 0..<heads {
                for pos in 0..<tokenCount {
                    let base = ((layer * heads + head) * context + pos) * dim
                    for d in 0..<dim {
                        floatScratch[d] = sin(Float(layer * 1000 + head * 100 + pos * 10 + d) * 0.05)
                    }
                    // Convert Float -> Float16 using Accelerate
                    floatScratch.withUnsafeBufferPointer { srcBuf in
                        var srcVImage = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: srcBuf.baseAddress!),
                            height: 1,
                            width: vImagePixelCount(dim),
                            rowBytes: dim * MemoryLayout<Float>.stride
                        )
                        var dstVImage = vImage_Buffer(
                            data: UnsafeMutableRawPointer(srcPtr.advanced(by: base)),
                            height: 1,
                            width: vImagePixelCount(dim),
                            rowBytes: dim * MemoryLayout<UInt16>.stride
                        )
                        vImageConvert_PlanarFtoPlanar16F(&srcVImage, &dstVImage, vImage_Flags(kvImageNoFlags))
                    }
                }
            }
        }

        // Compress via compressKVFromPrefill
        let cache = CompressedKVCache(
            layerCount: layers,
            kvHeads: heads,
            contextLength: context,
            headDim: dim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        DenseChunkedModelSessionDriver.compressKVFromPrefill(
            source: source,
            into: cache,
            tokenCount: tokenCount,
            layerCount: layers,
            kvHeads: heads,
            contextLength: context,
            headDim: dim
        )

        // Dequantize and verify non-zero active positions.
        let outElements = layers * heads * context * dim
        var dest = [Float](repeating: 0, count: outElements)
        cache.dequantizeAll(into: &dest, tokenCount: tokenCount)

        for layer in 0..<layers {
            for head in 0..<heads {
                for pos in 0..<tokenCount {
                    let offset = ((layer * heads + head) * context + pos) * dim
                    let slice = Array(dest[offset..<(offset + dim)])
                    let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
                    XCTAssertGreaterThan(norm, 0.01,
                        "Expected non-zero at layer=\(layer) head=\(head) pos=\(pos)")
                }
                // Positions beyond tokenCount should be zero.
                for pos in tokenCount..<context {
                    let offset = ((layer * heads + head) * context + pos) * dim
                    let slice = Array(dest[offset..<(offset + dim)])
                    let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
                    XCTAssertEqual(norm, 0, accuracy: 0.001)
                }
            }
        }
    }

    func testMixedPrecisionLayoutsFreezeAfterPrefillPreparation() {
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 4,
            headDim: 16,
            storageMode: .mixed(
                lowBits: 3,
                outlierBits: 8,
                threshold: 2.0,
                maxOutlierRatio: 0.25
            ),
            skipLayerIndices: []
        )

        var channelRMS = [Float](repeating: 0.2, count: 16)
        channelRMS[3] = 5.0
        channelRMS[11] = 4.0
        cache.prepareMixedLayouts(channelRMSByVector: [channelRMS])
        XCTAssertEqual(cache.debugOutlierIndices(layer: 0, head: 0), [3, 11])

        var token0 = [Float](repeating: 0, count: 16)
        token0[3] = 9
        token0[11] = -7
        cache.quantizeToken(vectors: [token0], position: 0)

        var token1 = [Float](repeating: 0, count: 16)
        token1[7] = 12
        cache.quantizeToken(vectors: [token1], position: 1)

        XCTAssertEqual(cache.debugOutlierIndices(layer: 0, head: 0), [3, 11])
    }

    func testFreezeOutlierMaskIsIdempotentAfterPrefill() {
        let cache = CompressedKVCache(
            layerCount: 2,
            kvHeads: 3,
            contextLength: 4,
            headDim: 16,
            storageMode: .mixed(
                lowBits: 3,
                outlierBits: 8,
                threshold: 2.0,
                maxOutlierRatio: 0.25
            ),
            skipLayerIndices: []
        )

        var channelRMS = [Float](repeating: 0.2, count: 16)
        channelRMS[3] = 5.0
        channelRMS[11] = 4.0
        let allHeadCount = 2 * 3
        cache.prepareMixedLayouts(
            channelRMSByVector: Array(repeating: channelRMS, count: allHeadCount)
        )
        XCTAssertEqual(cache.frozenMixedLayoutCount, allHeadCount)

        // Already frozen → zero fallback heads, layout unchanged.
        let fallback = cache.freezeOutlierMask()
        XCTAssertEqual(fallback, 0)
        XCTAssertEqual(cache.debugOutlierIndices(layer: 0, head: 0), [3, 11])
        XCTAssertEqual(cache.debugOutlierIndices(layer: 1, head: 2), [3, 11])
    }

    func testFreezeOutlierMaskCountsFallbackHeadsWhenPrefillSkipped() {
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 2,
            contextLength: 4,
            headDim: 8,
            storageMode: .mixed(
                lowBits: 3,
                outlierBits: 8,
                threshold: 2.0,
                maxOutlierRatio: 0.25
            ),
            skipLayerIndices: []
        )

        XCTAssertEqual(cache.frozenMixedLayoutCount, 0)
        let fallback = cache.freezeOutlierMask()
        XCTAssertEqual(fallback, 2)
        XCTAssertEqual(cache.frozenMixedLayoutCount, 2)
        // Fallback layout has no outlier channels.
        XCTAssertTrue(cache.debugOutlierIndices(layer: 0, head: 0).isEmpty)
        XCTAssertTrue(cache.debugOutlierIndices(layer: 0, head: 1).isEmpty)
    }

    func testFreezeOutlierMaskIgnoresUniformStorageAndSkipLayers() {
        let uniform = CompressedKVCache(
            layerCount: 2,
            kvHeads: 1,
            contextLength: 4,
            headDim: 8,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: [0]
        )
        XCTAssertEqual(uniform.freezeOutlierMask(), 0)

        let mixedWithSkip = CompressedKVCache(
            layerCount: 2,
            kvHeads: 1,
            contextLength: 4,
            headDim: 8,
            storageMode: .mixed(
                lowBits: 3,
                outlierBits: 8,
                threshold: 2.0,
                maxOutlierRatio: 0.25
            ),
            skipLayerIndices: [0]
        )
        // Only layer 1 is mixed-mode; layer 0 is skip (FP32 rawHead).
        let fallback = mixedWithSkip.freezeOutlierMask()
        XCTAssertEqual(fallback, 1)
    }

    func testMixedPrecisionStatsIncludeMaskBytes() {
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 2,
            headDim: 16,
            storageMode: .mixed(
                lowBits: 3,
                outlierBits: 8,
                threshold: 2.0,
                maxOutlierRatio: 0.25
            ),
            skipLayerIndices: []
        )

        var channelRMS = [Float](repeating: 0.25, count: 16)
        channelRMS[1] = 3.5
        channelRMS[5] = 3.0
        channelRMS[9] = 2.8
        channelRMS[13] = 2.7
        cache.prepareMixedLayouts(channelRMSByVector: [channelRMS])

        var token = [Float](repeating: 0, count: 16)
        token[1] = 4.5
        token[5] = -4.0
        token[9] = 3.0
        token[13] = -2.5
        cache.quantizeToken(vectors: [token], position: 0)

        let stats = cache.storageStats()
        XCTAssertGreaterThan(stats.maskBytes, 0)
        XCTAssertGreaterThan(stats.packedBytes, 0)
        XCTAssertGreaterThan(stats.totalCompressedBytes, 0)
        XCTAssertLessThan(stats.totalCompressedBytes, stats.baselineFP16Bytes)
    }

    // MARK: - Per-layer slot count

    func testCompressedKVCacheDefaultSlotCountMatchesContextLength() {
        let cache = CompressedKVCache(
            layerCount: 2,
            kvHeads: 1,
            contextLength: 64,
            headDim: 32,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []
        )

        let stats = cache.storageStats()
        XCTAssertEqual(stats.packedBytes, 2 * 1 * 64 * 32 / 2)
    }

    func testCompressedKVCacheRespectsPerLayerSlotCounts() {
        let cache = CompressedKVCache(
            layerCount: 3,
            kvHeads: 1,
            contextLength: 64,
            headDim: 32,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: [],
            perLayerSlotCounts: [16, 64, 16]
        )

        let stats = cache.storageStats()
        XCTAssertEqual(stats.packedBytes, 256 + 1024 + 256)
    }

    func testCompressedKVCacheRoundtripAtSmallSlotCount() throws {
        let headDim = 32
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 64,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: [],
            perLayerSlotCounts: [16]
        )

        var input = [Float](repeating: 0, count: headDim)
        for i in 0..<headDim { input[i] = sin(Float(i) * 0.2) }

        input.withUnsafeBufferPointer { src in
            cache.quantizeToken(flatVectors: src, position: 7)
        }

        var output = [Float](repeating: 0, count: 64 * headDim)
        cache.dequantizeAll(into: &output, tokenCount: 8)

        var dot: Float = 0
        var normIn: Float = 0
        var normOut: Float = 0
        let outOffset = 7 * headDim
        for i in 0..<headDim {
            dot += input[i] * output[outOffset + i]
            normIn += input[i] * input[i]
            normOut += output[outOffset + i] * output[outOffset + i]
        }
        let cosine = dot / (sqrt(normIn) * sqrt(normOut))
        XCTAssertGreaterThan(cosine, 0.97, "small-slot roundtrip cosine \(cosine) < 0.97")
    }

    func testDequantizeAllZeroFillsBeyondPerLayerSlotCount() throws {
        let headDim = 16
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 64,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: [],
            perLayerSlotCounts: [8]
        )

        var input = [Float](repeating: 0, count: headDim)
        for i in 0..<headDim { input[i] = Float(i) * 0.1 }
        input.withUnsafeBufferPointer { src in
            for pos in 0..<8 {
                cache.quantizeToken(flatVectors: src, position: pos)
            }
        }

        var output = [Float](repeating: 0.5, count: 64 * headDim)
        cache.dequantizeAll(into: &output, tokenCount: 12)

        for pos in 0..<8 {
            let offset = pos * headDim
            let nonZero = output[offset..<(offset + headDim)].contains { abs($0) > 0.001 }
            XCTAssertTrue(nonZero, "expected non-zero decoded output at position \(pos)")
        }
        for pos in 8..<64 {
            let offset = pos * headDim
            for i in 0..<headDim {
                XCTAssertEqual(output[offset + i], 0.0,
                               "expected zero at position \(pos) coord \(i), got \(output[offset + i])")
            }
        }
    }

    func testDequantizeIntoFP16ZeroFillsBeyondPerLayerSlotCount() throws {
        let headDim = 16
        let cache = CompressedKVCache(
            layerCount: 1,
            kvHeads: 1,
            contextLength: 64,
            headDim: headDim,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: [],
            perLayerSlotCounts: [8]
        )

        var input = [Float](repeating: 0, count: headDim)
        for i in 0..<headDim { input[i] = Float(i) * 0.1 }
        input.withUnsafeBufferPointer { src in
            for pos in 0..<8 {
                cache.quantizeToken(flatVectors: src, position: pos)
            }
        }

        let stride = 64
        let destSize = stride * headDim
        let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: destSize)
        defer { dest.deallocate() }
        for i in 0..<destSize { dest[i] = 0xBEEF }

        cache.dequantizeIntoFP16(dest, tokenCount: 12, contextStride: stride)

        for pos in 0..<8 {
            let offset = pos * headDim
            var anyOverwritten = false
            for i in 0..<headDim where dest[offset + i] != 0xBEEF {
                anyOverwritten = true
                break
            }
            XCTAssertTrue(anyOverwritten, "decoded data did not overwrite sentinel at position \(pos)")
        }
        for pos in 8..<stride {
            let offset = pos * headDim
            for i in 0..<headDim {
                XCTAssertEqual(dest[offset + i], 0,
                               "expected zero at position \(pos) coord \(i), got 0x\(String(dest[offset + i], radix: 16))")
            }
        }
    }
}
