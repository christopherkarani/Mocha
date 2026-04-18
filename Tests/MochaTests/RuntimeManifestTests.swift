import Foundation
import XCTest
@testable import Mocha

final class RuntimeManifestTests: XCTestCase {
    func testTurboQuantManifestDecodesLegacyBitsConfig() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "bonsai",
              "runtime_mode": "chunked_text",
              "context_length": 128,
              "hidden_size": 512,
              "num_layers": 8,
              "per_layer_dim": 64,
              "vocab_size": 32000,
              "bos_token_id": 1,
              "eos_token_id": 2,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["chunk1.mlmodelc"] },
              "turbo_quant": {
                "enabled": true,
                "bits": 4,
                "skip_layers": [0, 7],
                "rotation": "wht"
              }
            }
            """
        )

        XCTAssertTrue(manifest.turboQuant?.enabled == true)
        XCTAssertEqual(manifest.turboQuant?.bits, 4)
        XCTAssertEqual(manifest.turboQuant?.resolvedKeyBits, 4)
        XCTAssertEqual(manifest.turboQuant?.resolvedValueBits, 4)
        XCTAssertEqual(manifest.turboQuant?.skipLayers ?? [], [0, 7])
        XCTAssertEqual(manifest.turboQuant?.rotation, "wht")
    }

    func testTurboQuantManifestDecodesAsymmetricMixedKeyConfig() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "bonsai",
              "runtime_mode": "chunked_text",
              "context_length": 128,
              "hidden_size": 512,
              "num_layers": 8,
              "per_layer_dim": 64,
              "vocab_size": 32000,
              "bos_token_id": 1,
              "eos_token_id": 2,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["chunk1.mlmodelc"] },
              "turbo_quant": {
                "enabled": true,
                "key_bits": 3,
                "value_bits": 4,
                "key_outlier_bits": 8,
                "key_outlier_threshold": 3.0,
                "key_max_outlier_ratio": 0.2,
                "skip_layers": [0, 7],
                "rotation": "wht"
              }
            }
            """
        )

        XCTAssertEqual(manifest.turboQuant?.resolvedKeyBits, 3)
        XCTAssertEqual(manifest.turboQuant?.resolvedValueBits, 4)
        XCTAssertEqual(manifest.turboQuant?.keyOutlierBits, 8)
        XCTAssertEqual(manifest.turboQuant?.keyOutlierThreshold ?? 0, 3.0, accuracy: 0.0001)
        XCTAssertEqual(manifest.turboQuant?.keyMaxOutlierRatio ?? 0, 0.2, accuracy: 0.0001)
    }

    func testManifestDecodesLegacyBundleWithoutShapeFields() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma4-e2b-swa-2k",
              "architecture": "gemma4",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 1536,
              "num_layers": 35,
              "per_layer_dim": 256,
              "vocab_size": 262144,
              "bos_token_id": 2,
              "eos_token_id": 1,
              "tokenizer": { "path": "hf_model" },
              "decode": {
                "chunks": ["chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc", "chunk4.mlmodelc"]
              }
            }
            """
        )

        XCTAssertNil(manifest.headDim)
        XCTAssertNil(manifest.numKVHeads)
        XCTAssertNil(manifest.ropeDim)
        XCTAssertEqual(manifest.modelName, "gemma4-e2b-swa-2k")
        XCTAssertEqual(manifest.contextLength, 2048)
        XCTAssertEqual(manifest.numLayers, 35)
    }

    func testManifestDecodesGemma3ShapeFields() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma3-4b-16k",
              "architecture": "gemma3",
              "runtime_mode": "chunked_swa",
              "context_length": 16384,
              "sliding_window": 1024,
              "hidden_size": 2560,
              "num_layers": 34,
              "head_dim": 256,
              "num_kv_heads": 4,
              "rope_dim": 256,
              "per_layer_dim": 0,
              "vocab_size": 262144,
              "bos_token_id": 2,
              "eos_token_id": 1,
              "tokenizer": { "path": "hf_model" },
              "decode": {
                "chunks": ["chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc", "chunk4.mlmodelc"]
              }
            }
            """
        )

        XCTAssertEqual(manifest.headDim, 256)
        XCTAssertEqual(manifest.numKVHeads, 4)
        XCTAssertEqual(manifest.ropeDim, 256)
    }

    func testManifestDecodesChunkTopology() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma3-4b-16k",
              "runtime_mode": "chunked_swa",
              "context_length": 16384,
              "sliding_window": 1024,
              "hidden_size": 2560,
              "num_layers": 34,
              "head_dim": 256,
              "num_kv_heads": 4,
              "tokenizer": { "path": "hf_model" },
              "decode": {
                "chunks": ["chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc", "chunk4.mlmodelc", "chunk5.mlmodelc", "chunk6.mlmodelc"]
              },
              "chunk_topology": {
                "format_version": 1,
                "chunks": [
                  { "name": "chunk1", "sliding_layers": [0, 1, 2, 3, 4], "global_layers": [5] },
                  { "name": "chunk2", "sliding_layers": [6, 7, 8, 9, 10], "global_layers": [11] },
                  { "name": "chunk3", "sliding_layers": [12, 13, 14, 15, 16], "global_layers": [17] },
                  { "name": "chunk4", "sliding_layers": [18, 19, 20, 21, 22], "global_layers": [23] },
                  { "name": "chunk5", "sliding_layers": [24, 25, 26, 27, 28], "global_layers": [29] },
                  { "name": "chunk6", "sliding_layers": [30, 31, 32, 33], "global_layers": [] }
                ]
              }
            }
            """
        )

        let topology = try XCTUnwrap(manifest.chunkTopology)
        XCTAssertEqual(topology.formatVersion, 1)
        XCTAssertEqual(topology.chunks.count, 6)
        XCTAssertEqual(topology.chunks[0].name, "chunk1")
        XCTAssertEqual(topology.chunks[0].slidingLayers, [0, 1, 2, 3, 4])
        XCTAssertEqual(topology.chunks[0].globalLayers, [5])
        XCTAssertEqual(topology.chunks[5].slidingLayers, [30, 31, 32, 33])
        XCTAssertEqual(topology.chunks[5].globalLayers, [])
    }

    func testManifestDecodesWithoutChunkTopology() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma4-e2b-swa-2k",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 1536,
              "num_layers": 35,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc"] }
            }
            """
        )

        XCTAssertNil(manifest.chunkTopology)
    }

    func testChunkTopologyComputesAllLayerIndices() throws {
        let topology = RuntimeManifest.ChunkTopology(
            formatVersion: 1,
            chunks: [
                .init(name: "chunk1", slidingLayers: [0, 1, 2], globalLayers: [3]),
                .init(name: "chunk2", slidingLayers: [4, 5], globalLayers: []),
            ]
        )

        XCTAssertEqual(topology.allLayerIndices.sorted(), [0, 1, 2, 3, 4, 5])
        XCTAssertEqual(topology.allGlobalLayerIndices.sorted(), [3])
        XCTAssertEqual(topology.allSlidingLayerIndices.sorted(), [0, 1, 2, 4, 5])
    }

    // MARK: - Task 1: Derived shape properties

    func testDerivedShapeFallsBackToGemma4E2BValues() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma4-e2b-swa-2k",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 1536,
              "num_layers": 35,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc"] }
            }
            """
        )

        XCTAssertEqual(manifest.derivedHeadDim, 512)
        XCTAssertEqual(manifest.derivedNumKVHeads, 1)
        XCTAssertEqual(manifest.derivedRopeDimFull, 512)
        XCTAssertEqual(manifest.derivedRopeDimSliding, 256)
    }

    func testDerivedShapeUsesExplicitFieldsWhenPresent() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma3-4b-16k",
              "runtime_mode": "chunked_swa",
              "context_length": 16384,
              "sliding_window": 1024,
              "hidden_size": 2560,
              "num_layers": 34,
              "head_dim": 256,
              "num_kv_heads": 4,
              "rope_dim": 256,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc", "c5.mlmodelc", "c6.mlmodelc"] }
            }
            """
        )

        XCTAssertEqual(manifest.derivedHeadDim, 256)
        XCTAssertEqual(manifest.derivedNumKVHeads, 4)
        XCTAssertEqual(manifest.derivedRopeDimFull, 256)
        XCTAssertEqual(manifest.derivedRopeDimSliding, 256)
    }

    func testDerivedRopeDimFallsBackToHeadDimWhenRopeDimAbsent() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "test",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 2048,
              "num_layers": 16,
              "head_dim": 128,
              "num_kv_heads": 2,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc"] }
            }
            """
        )

        XCTAssertEqual(manifest.derivedHeadDim, 128)
        XCTAssertEqual(manifest.derivedNumKVHeads, 2)
        XCTAssertEqual(manifest.derivedRopeDimFull, 128)
        XCTAssertEqual(manifest.derivedRopeDimSliding, 128)
    }

    // MARK: - Task 2: Per-chunk slot count helpers

    func testSlidingLayerCountFallsBackToGemma4E2BValues() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma4-e2b-swa-2k",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 1536,
              "num_layers": 35,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc"] }
            }
            """
        )

        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 7)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 0), 1)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 1), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 1), 2)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 2), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 2), 2)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 3), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 3), 2)
    }

    func testSlidingLayerCountReadsFromChunkTopologyWhenPresent() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma3-4b-16k",
              "runtime_mode": "chunked_swa",
              "context_length": 16384,
              "sliding_window": 1024,
              "hidden_size": 2560,
              "num_layers": 34,
              "head_dim": 256,
              "num_kv_heads": 4,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc", "c5.mlmodelc", "c6.mlmodelc"] },
              "chunk_topology": {
                "format_version": 1,
                "chunks": [
                  { "name": "chunk1", "sliding_layers": [0, 1, 2, 3, 4], "global_layers": [5] },
                  { "name": "chunk2", "sliding_layers": [6, 7, 8, 9, 10], "global_layers": [11] },
                  { "name": "chunk3", "sliding_layers": [12, 13, 14, 15, 16], "global_layers": [17] },
                  { "name": "chunk4", "sliding_layers": [18, 19, 20, 21, 22], "global_layers": [23] },
                  { "name": "chunk5", "sliding_layers": [24, 25, 26, 27, 28], "global_layers": [29] },
                  { "name": "chunk6", "sliding_layers": [30, 31, 32, 33], "global_layers": [] }
                ]
              }
            }
            """
        )

        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 0), 1)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 4), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 4), 1)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 5), 4)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 5), 0)
    }

    func testSlidingLayerCountReturnsZeroForOutOfRangeChunkIndex() throws {
        let manifest = try decodeManifest(
            """
            {
              "format_version": 1,
              "model_name": "gemma4-e2b-swa-2k",
              "runtime_mode": "chunked_swa",
              "context_length": 2048,
              "sliding_window": 512,
              "hidden_size": 1536,
              "num_layers": 35,
              "tokenizer": { "path": "hf_model" },
              "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc", "c4.mlmodelc"] }
            }
            """
        )

        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 99), 0)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 99), 0)
    }

    private func decodeManifest(_ json: String) throws -> RuntimeManifest {
        try JSONDecoder().decode(RuntimeManifest.self, from: Data(json.utf8))
    }
}
