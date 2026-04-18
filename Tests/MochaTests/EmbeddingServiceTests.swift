import Foundation
import XCTest
@testable import Mocha

final class EmbeddingServiceTests: XCTestCase {
    func testUsesManifestEmbeddingPaths() throws {
        let directory = try makeTemporaryDirectory()
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("assets"),
            withIntermediateDirectories: true
        )

        let tokenTableURL = directory.appendingPathComponent("assets/tok_q8.bin")
        let tokenScalesURL = directory.appendingPathComponent("assets/tok_scales.bin")
        let perLayerTableURL = directory.appendingPathComponent("assets/pl_q8.bin")
        let perLayerScalesURL = directory.appendingPathComponent("assets/pl_scales.bin")

        try Data([127, 0, 1, 2]).write(to: tokenTableURL)
        try Data([0x00, 0x3C, 0x00, 0x3C]).write(to: tokenScalesURL)
        try Data([10, 11, 12, 13, 14, 15, 16, 17]).write(to: perLayerTableURL)
        try Data([0x00, 0x3C, 0x00, 0x3C]).write(to: perLayerScalesURL)

        let descriptor = ModelDescriptor(
            modelName: "Test",
            architecture: "gemma4",
            hiddenSize: 2,
            contextLength: 32,
            vocabSize: 2,
            bosTokenID: 2,
            eosTokenID: 1,
            perLayerDim: 2,
            numLayers: 2,
            slidingWindow: 8
        )
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "Test",
            architecture: "gemma4",
            runtimeMode: .chunkedSWA,
            contextLength: 32,
            slidingWindow: 8,
            hiddenSize: 2,
            numLayers: 2,
            perLayerDim: 2,
            vocabSize: 2,
            bosTokenID: 2,
            eosTokenID: 1,
            tokenizer: .init(path: "hf_model"),
            decode: nil,
            prefill: nil,
            embeddings: .init(
                tokenTable: "assets/tok_q8.bin",
                tokenScales: "assets/tok_scales.bin",
                perLayerTable: "assets/pl_q8.bin",
                perLayerScales: "assets/pl_scales.bin",
                tokenScale: nil,
                perLayerScale: nil
            ),
            rope: nil,
            vision: nil,
            validation: nil
        )

        let service = try EmbeddingService(directory: directory, descriptor: descriptor, manifest: manifest)
        var token = [UInt16](repeating: 0, count: 2)
        var perLayer = [UInt16](repeating: 0, count: 4)
        token.withUnsafeMutableBufferPointer {
            service.writeTokenEmbeddingFP16(tokenID: 0, into: $0)
        }
        perLayer.withUnsafeMutableBufferPointer {
            service.writePerLayerEmbeddingFP16(tokenID: 1, into: $0)
        }

        XCTAssertNotEqual(token, [0, 0])
        XCTAssertNotEqual(perLayer, [0, 0, 0, 0])
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}
