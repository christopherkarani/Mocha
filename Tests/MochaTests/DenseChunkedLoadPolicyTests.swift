import XCTest
import CoreML
@testable import Mocha

final class DenseChunkedLoadPolicyTests: XCTestCase {
    private func writeRuntimeManifest(
        at directory: URL,
        modelName: String = "lfm2-test-model"
    ) throws {
        let manifestURL = directory.appendingPathComponent("runtime_manifest.json")
        let json = """
        {
          "format_version": 1,
          "model_name": "\(modelName)",
          "architecture": "lfm2",
          "runtime_mode": "chunked_text",
          "context_length": 4096,
          "hidden_size": 1024,
          "num_layers": 24,
          "per_layer_dim": 512,
          "vocab_size": 32000,
          "eos_token_id": 2,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc", "chunk4.mlmodelc"] },
          "stateful_kv": true,
          "validation": { "golden_prompt_sha256": "abc123", "golden_first_token": 521 }
        }
        """
        try json.write(to: manifestURL, atomically: true, encoding: .utf8)
    }

    func testLoadPolicyCacheRoundTripsComputeUnits() throws {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeRuntimeManifest(at: directory)
        let cacheURL = DenseChunkedModelSessionDriver.loadPolicyCacheURL(in: directory)
        defer { try? FileManager.default.removeItem(at: cacheURL) }

        DenseChunkedModelSessionDriver.persistComputeUnits(.cpuAndGPU, for: "chunk3.mlmodelc", in: directory)

        let cached = DenseChunkedModelSessionDriver.cachedComputeUnits(
            reference: "chunk3.mlmodelc",
            in: directory
        )

        XCTAssertEqual(cached, .cpuAndGPU)
        XCTAssertEqual(cacheURL.deletingLastPathComponent().lastPathComponent, "MochaLoadPolicy")
        XCTAssertFalse(cacheURL.path.hasPrefix(directory.path + "/"))
    }

    func testLoadPolicyCacheURLIsStableAcrossDirectoriesForSameManifest() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString, isDirectory: true)
        let first = root.appendingPathComponent("first", isDirectory: true)
        let second = root.appendingPathComponent("second", isDirectory: true)
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        try writeRuntimeManifest(at: first, modelName: "stable-model")
        try writeRuntimeManifest(at: second, modelName: "stable-model")

        let firstURL = DenseChunkedModelSessionDriver.loadPolicyCacheURL(in: first)
        let secondURL = DenseChunkedModelSessionDriver.loadPolicyCacheURL(in: second)

        XCTAssertEqual(firstURL, secondURL)
    }

    func testLFM2StatefulChunkedTextUsesSerialLoadPolicy() {
        let useConcurrent = DenseChunkedModelSessionDriver.shouldUseConcurrentModelLoad(
            architecture: "lfm2",
            runtimeMode: .chunkedText,
            statefulKV: true
        )

        XCTAssertFalse(useConcurrent)
    }

    func testQwen3StatefulChunkedTextKeepsConcurrentLoadPolicy() {
        let useConcurrent = DenseChunkedModelSessionDriver.shouldUseConcurrentModelLoad(
            architecture: "qwen3",
            runtimeMode: .chunkedText,
            statefulKV: true
        )

        XCTAssertTrue(useConcurrent)
    }

    func testNonStatefulChunkedTextKeepsConcurrentLoadPolicy() {
        let useConcurrent = DenseChunkedModelSessionDriver.shouldUseConcurrentModelLoad(
            architecture: "lfm2",
            runtimeMode: .chunkedText,
            statefulKV: false
        )

        XCTAssertTrue(useConcurrent)
    }

    func testLFM2StatefulDecodeChunkLoadFailureFallsBackToCPUAndGPU() {
        let fallback = DenseChunkedModelSessionDriver.fallbackComputeUnitsForLoadFailure(
            architecture: "lfm2",
            runtimeMode: .chunkedText,
            statefulKV: true,
            artifactKind: .decodeChunk,
            attemptedComputeUnits: .cpuAndNeuralEngine
        )

        XCTAssertEqual(fallback, .cpuAndGPU)
    }

    func testFallbackDoesNotApplyToNonDecodeArtifacts() {
        let fallback = DenseChunkedModelSessionDriver.fallbackComputeUnitsForLoadFailure(
            architecture: "lfm2",
            runtimeMode: .chunkedText,
            statefulKV: true,
            artifactKind: .verifyChunk,
            attemptedComputeUnits: .cpuAndNeuralEngine
        )

        XCTAssertNil(fallback)
    }

    func testFallbackDoesNotApplyOutsideLFM2StatefulChunkedText() {
        let fallback = DenseChunkedModelSessionDriver.fallbackComputeUnitsForLoadFailure(
            architecture: "qwen3",
            runtimeMode: .chunkedText,
            statefulKV: true,
            artifactKind: .decodeChunk,
            attemptedComputeUnits: .cpuAndNeuralEngine
        )

        XCTAssertNil(fallback)
    }
}
