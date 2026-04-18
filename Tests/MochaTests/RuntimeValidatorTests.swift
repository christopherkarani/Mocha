import Foundation
import XCTest
@testable import Mocha

final class RuntimeValidatorTests: XCTestCase {
    func testValidatorRejectsTopologyChunkCountMismatch() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: (0..<6).map { i in
                .init(name: "chunk\(i + 1)", slidingLayers: [i], globalLayers: [])
            }
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 4,
            numLayers: 6
        )

        XCTAssertNotNil(result)
        XCTAssertTrue(result!.contains("chunk count"), "got \(result ?? "nil")")
        XCTAssertTrue(result!.contains("6"))
        XCTAssertTrue(result!.contains("4"))
    }

    func testValidatorRejectsLayerOutOfRange() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2], globalLayers: [3]),
                .init(name: "chunk2", slidingLayers: [4, 5], globalLayers: [99]),
            ]
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 2,
            numLayers: 6
        )

        XCTAssertNotNil(result)
        XCTAssertTrue(result!.contains("99"), "got \(result ?? "nil")")
        XCTAssertTrue(result!.contains("range"))
    }

    func testValidatorRejectsDuplicateLayer() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2], globalLayers: [3]),
                .init(name: "chunk2", slidingLayers: [3, 4], globalLayers: [5]),
            ]
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 2,
            numLayers: 6
        )

        XCTAssertNotNil(result)
        XCTAssertTrue(result!.contains("duplicate"), "got \(result ?? "nil")")
        XCTAssertTrue(result!.contains("3"))
    }

    func testValidatorRejectsMissingLayer() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2], globalLayers: [3]),
                .init(name: "chunk2", slidingLayers: [4], globalLayers: []),
            ]
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 2,
            numLayers: 6
        )

        XCTAssertNotNil(result)
        XCTAssertTrue(result!.contains("missing"), "got \(result ?? "nil")")
        XCTAssertTrue(result!.contains("5"))
    }

    func testValidatorRejectsLayerInBothSlidingAndGlobalWithinChunk() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2, 5], globalLayers: [5]),
                .init(name: "chunk2", slidingLayers: [3, 4], globalLayers: []),
            ]
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 2,
            numLayers: 6
        )

        XCTAssertNotNil(result)
        XCTAssertTrue(result!.contains("5"), "got \(result ?? "nil")")
        XCTAssertTrue(result!.contains("duplicate"))
    }

    func testValidatorAcceptsValidGemma3Topology() {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2, 3, 4], globalLayers: [5]),
                .init(name: "chunk2", slidingLayers: [6, 7, 8, 9, 10], globalLayers: [11]),
                .init(name: "chunk3", slidingLayers: [12, 13, 14, 15, 16], globalLayers: [17]),
                .init(name: "chunk4", slidingLayers: [18, 19, 20, 21, 22], globalLayers: [23]),
                .init(name: "chunk5", slidingLayers: [24, 25, 26, 27, 28], globalLayers: [29]),
                .init(name: "chunk6", slidingLayers: [30, 31, 32, 33], globalLayers: []),
            ]
        )

        let result = RuntimeValidator.validateChunkTopologyConsistency(
            topology: topology,
            decodeChunkCount: 6,
            numLayers: 34
        )

        XCTAssertNil(result)
    }
}
