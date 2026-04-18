import XCTest
@testable import Mocha

final class ModelDescriptorTests: XCTestCase {
    func testLoadPrefersManifestMetadataWithoutLegacyConfig() throws {
        let directory = try makeTemporaryDirectory()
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
            rope: nil,
            vision: nil,
            validation: nil
        )

        let descriptor = try ModelDescriptor.load(from: directory, manifest: manifest)

        XCTAssertEqual(descriptor.modelName, "MochaTest")
        XCTAssertEqual(descriptor.architecture, "gemma4")
        XCTAssertEqual(descriptor.hiddenSize, 1536)
        XCTAssertEqual(descriptor.contextLength, 2048)
        XCTAssertEqual(descriptor.vocabSize, 32000)
        XCTAssertEqual(descriptor.bosTokenID, 2)
        XCTAssertEqual(descriptor.eosTokenID, 1)
        XCTAssertEqual(descriptor.perLayerDim, 256)
        XCTAssertEqual(descriptor.numLayers, 35)
        XCTAssertEqual(descriptor.slidingWindow, 512)
    }

    func testLoadAcceptsMonolithicManifestMetadata() throws {
        let directory = try makeTemporaryDirectory()
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "QwenTest",
            architecture: "qwen2",
            runtimeMode: .monolithic,
            contextLength: 4096,
            slidingWindow: 0,
            hiddenSize: 896,
            numLayers: 24,
            perLayerDim: 0,
            vocabSize: 151936,
            bosTokenID: 151643,
            eosTokenID: 151645,
            tokenizer: .init(path: "hf_model"),
            monolithic: .init(
                model: "model.mlmodelc",
                inputs: ["input_ids", "position_ids", "causal_mask", "update_mask"],
                outputs: ["token_id", "token_logit"],
                states: ["kv_cache_0"]
            )
        )

        let descriptor = try ModelDescriptor.load(from: directory, manifest: manifest)

        XCTAssertEqual(descriptor.modelName, "QwenTest")
        XCTAssertEqual(descriptor.architecture, "qwen2")
        XCTAssertEqual(descriptor.contextLength, 4096)
        XCTAssertEqual(descriptor.hiddenSize, 896)
        XCTAssertEqual(descriptor.numLayers, 24)
        XCTAssertEqual(descriptor.perLayerDim, 0)
        XCTAssertEqual(descriptor.slidingWindow, 0)
    }

    func testLoadAcceptsChunkedTextManifestMetadata() throws {
        let directory = try makeTemporaryDirectory()
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "BonsaiChunked",
            architecture: "qwen3",
            runtimeMode: .chunkedText,
            contextLength: 128,
            slidingWindow: 0,
            hiddenSize: 2048,
            numLayers: 28,
            perLayerDim: 0,
            vocabSize: 151669,
            bosTokenID: 151645,
            eosTokenID: 151645,
            tokenizer: .init(path: "hf_model"),
            decode: .init(chunks: ["chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc", "chunk4.mlmodelc"], sequenceLength: nil),
            prefill: nil,
            embeddings: nil,
            rope: nil,
            vision: nil,
            validation: nil
        )

        let descriptor = try ModelDescriptor.load(from: directory, manifest: manifest)

        XCTAssertEqual(descriptor.modelName, "BonsaiChunked")
        XCTAssertEqual(descriptor.architecture, "qwen3")
        XCTAssertEqual(descriptor.contextLength, 128)
        XCTAssertEqual(descriptor.numLayers, 28)
        XCTAssertEqual(descriptor.perLayerDim, 0)
        XCTAssertEqual(descriptor.slidingWindow, 0)
    }

    func testLoadRejectsManifestMissingRequiredNumericMetadata() throws {
        let directory = try makeTemporaryDirectory()
        let manifest = RuntimeManifest(
            formatVersion: 1,
            modelName: "Broken",
            architecture: "gemma4",
            runtimeMode: .chunkedSWA,
            contextLength: 2048,
            slidingWindow: 512,
            hiddenSize: nil,
            numLayers: 35,
            perLayerDim: 256,
            vocabSize: 32000,
            bosTokenID: 2,
            eosTokenID: 1,
            tokenizer: .init(path: "hf_model")
        )

        XCTAssertThrowsError(try ModelDescriptor.load(from: directory, manifest: manifest))
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}
