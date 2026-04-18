import CoreML
import XCTest
@testable import Mocha

final class DensePrefillTests: XCTestCase {

    // MARK: - writeKVFromPrefill copies only positions 0..<tokenCount

    func testWriteKVFromPrefillCopiesExpectedPositions() throws {
        // Dimensions: 2 layers, 2 KV heads, contextLength=8, headDim=4
        let layerCount = 2
        let kvHeads = 2
        let contextLength = 8
        let headDim = 4
        let tokenCount = 3

        let totalElements = layerCount * kvHeads * contextLength * headDim
        let shape: [NSNumber] = [
            NSNumber(value: layerCount),
            NSNumber(value: kvHeads),
            NSNumber(value: contextLength),
            NSNumber(value: headDim),
        ]

        let source = try MLMultiArray(shape: shape, dataType: .float16)
        let destination = try MLMultiArray(shape: shape, dataType: .float16)

        // Fill source with a recognisable pattern (position + 1 in every element).
        let srcPtr = source.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        for i in 0..<totalElements {
            srcPtr[i] = UInt16(i + 1)
        }

        // Zero the destination.
        let dstPtr = destination.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        memset(dstPtr, 0, totalElements * MemoryLayout<UInt16>.stride)

        DenseChunkedModelSessionDriver.writeKVFromPrefill(
            source: source,
            destination: destination,
            tokenCount: tokenCount,
            layerCount: layerCount,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim
        )

        // Verify: for each (layer, head), positions 0..<tokenCount must match source,
        // positions tokenCount..<contextLength must remain zero.
        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                for pos in 0..<contextLength {
                    let base = ((layer * kvHeads + head) * contextLength + pos) * headDim
                    for d in 0..<headDim {
                        let idx = base + d
                        if pos < tokenCount {
                            XCTAssertEqual(
                                dstPtr[idx], srcPtr[idx],
                                "Mismatch at layer=\(layer) head=\(head) pos=\(pos) dim=\(d)"
                            )
                        } else {
                            XCTAssertEqual(
                                dstPtr[idx], 0,
                                "Expected zero at layer=\(layer) head=\(head) pos=\(pos) dim=\(d)"
                            )
                        }
                    }
                }
            }
        }
    }

    // MARK: - Zero tokenCount copies nothing

    func testWriteKVFromPrefillZeroTokenCountCopiesNothing() throws {
        let layerCount = 1
        let kvHeads = 1
        let contextLength = 4
        let headDim = 2

        let totalElements = layerCount * kvHeads * contextLength * headDim
        let shape: [NSNumber] = [
            NSNumber(value: layerCount),
            NSNumber(value: kvHeads),
            NSNumber(value: contextLength),
            NSNumber(value: headDim),
        ]

        let source = try MLMultiArray(shape: shape, dataType: .float16)
        let destination = try MLMultiArray(shape: shape, dataType: .float16)

        let srcPtr = source.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        for i in 0..<totalElements { srcPtr[i] = UInt16(42) }

        let dstPtr = destination.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        memset(dstPtr, 0, totalElements * MemoryLayout<UInt16>.stride)

        DenseChunkedModelSessionDriver.writeKVFromPrefill(
            source: source,
            destination: destination,
            tokenCount: 0,
            layerCount: layerCount,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim
        )

        for i in 0..<totalElements {
            XCTAssertEqual(dstPtr[i], 0, "Expected all zeros when tokenCount is 0, index \(i)")
        }
    }

    // MARK: - Full copy when tokenCount == contextLength

    func testWriteKVFromPrefillFullCopy() throws {
        let layerCount = 1
        let kvHeads = 2
        let contextLength = 4
        let headDim = 3

        let totalElements = layerCount * kvHeads * contextLength * headDim
        let shape: [NSNumber] = [
            NSNumber(value: layerCount),
            NSNumber(value: kvHeads),
            NSNumber(value: contextLength),
            NSNumber(value: headDim),
        ]

        let source = try MLMultiArray(shape: shape, dataType: .float16)
        let destination = try MLMultiArray(shape: shape, dataType: .float16)

        let srcPtr = source.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        for i in 0..<totalElements { srcPtr[i] = UInt16(i + 100) }

        let dstPtr = destination.dataPointer.bindMemory(to: UInt16.self, capacity: totalElements)
        memset(dstPtr, 0, totalElements * MemoryLayout<UInt16>.stride)

        DenseChunkedModelSessionDriver.writeKVFromPrefill(
            source: source,
            destination: destination,
            tokenCount: contextLength,
            layerCount: layerCount,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim
        )

        for i in 0..<totalElements {
            XCTAssertEqual(dstPtr[i], srcPtr[i], "Full-copy mismatch at index \(i)")
        }
    }

    func testChunkedPrefillFeatureProfilingCapturesNormAndOutlierRatio() throws {
        let shape: [NSNumber] = [1, 2, 4]
        let array = try MLMultiArray(shape: shape, dataType: .float16)
        let source = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)

        let values: [Float16] = [
            4, 0, 0, 0,
            4, 0, 0, 0,
        ]
        for (index, value) in values.enumerated() {
            source[index] = value.bitPattern
        }

        let profile = ChunkedModelSessionDriver.observePrefillFeature(array, tokenCount: 2)

        XCTAssertEqual(profile.vectorCount, 2)
        XCTAssertEqual(profile.headDimension, 4)
        XCTAssertEqual(profile.averageVectorNorm, 4.0, accuracy: 0.0001)
        XCTAssertEqual(profile.outlierRatio, 0.25, accuracy: 0.0001)
        XCTAssertEqual(profile.outlierThresholdMultiplier, 3.0, accuracy: 0.0001)
    }
}
