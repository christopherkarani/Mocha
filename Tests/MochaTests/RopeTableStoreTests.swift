import Foundation
import XCTest
@testable import Mocha

final class RopeTableStoreTests: XCTestCase {
    func testLoadsRawBinaryRopeTablesFromManifestPaths() throws {
        let directory = try makeTemporaryDirectory()
        let slidingCos = directory.appendingPathComponent("rope/sliding_cos.bin")
        let slidingSin = directory.appendingPathComponent("rope/sliding_sin.bin")
        let fullCos = directory.appendingPathComponent("rope/full_cos.bin")
        let fullSin = directory.appendingPathComponent("rope/full_sin.bin")
        try FileManager.default.createDirectory(at: slidingCos.deletingLastPathComponent(), withIntermediateDirectories: true)

        try writeHalfRows(width: 256, rows: 2, to: slidingCos, seed: 1)
        try writeHalfRows(width: 256, rows: 2, to: slidingSin, seed: 1000)
        try writeHalfRows(width: 512, rows: 2, to: fullCos, seed: 2000)
        try writeHalfRows(width: 512, rows: 2, to: fullSin, seed: 4000)

        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "MochaTest",
            architecture: "gemma4",
            runtimeMode: .chunkedSWA,
            contextLength: 2048,
            slidingWindow: 512,
            hiddenSize: 1536,
            numLayers: 35,
            perLayerDim: 256,
            vocabSize: 32000,
            bosTokenID: 2,
            eosTokenID: 1,
            tokenizer: .init(path: "hf_model"),
            decode: nil,
            prefill: nil,
            embeddings: nil,
            rope: .init(
                slidingCos: "rope/sliding_cos.bin",
                slidingSin: "rope/sliding_sin.bin",
                fullCos: "rope/full_cos.bin",
                fullSin: "rope/full_sin.bin"
            ),
            vision: nil,
            validation: nil
        )

        let store = try RopeTableStore(directory: directory, manifest: manifest)
        var buffer = [UInt16](repeating: 0, count: 256)
        buffer.withUnsafeMutableBytes { rawBuffer in
            store.slidingCos?.copyRow(at: 1, into: rawBuffer)
        }

        XCTAssertEqual(buffer[0], 257)
        XCTAssertEqual(buffer[1], 258)
        XCTAssertEqual(buffer[255], 512)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func writeHalfRows(width: Int, rows: Int, to url: URL, seed: UInt16) throws {
        var values = [UInt16]()
        values.reserveCapacity(width * rows)
        for row in 0..<rows {
            for column in 0..<width {
                values.append(seed + UInt16(row * width + column))
            }
        }
        let data = values.withUnsafeBufferPointer {
            Data(buffer: $0)
        }
        try data.write(to: url)
    }
}
