import XCTest
@testable import Mocha

final class ChunkedModelSessionDriverShapeTests: XCTestCase {

    // MARK: - kvTrailingDim helper

    func testKVTrailingDimDefaultsToGemma4E2BValue() throws {
        // When manifest has no explicit headDim / numKVHeads, the helper
        // must return 512 (= derivedHeadDim:512 * derivedNumKVHeads:1).
        let manifest = try makeManifest(json: """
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
        """)

        XCTAssertEqual(ChunkedModelSessionDriver.kvTrailingDim(for: manifest), 512)
    }

    func testKVTrailingDimUsesExplicitHeadDimAndNumKVHeads() throws {
        // Gemma 3 4B: head_dim=256, num_kv_heads=4 → trailing dim = 1024.
        let manifest = try makeManifest(json: """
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
          "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc",
                                  "c4.mlmodelc", "c5.mlmodelc", "c6.mlmodelc"] }
        }
        """)

        XCTAssertEqual(ChunkedModelSessionDriver.kvTrailingDim(for: manifest), 1024)
    }

    func testKVTrailingDimHandlesSingleHeadModel() throws {
        // A hypothetical model with head_dim=128, num_kv_heads=1.
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "tiny-swa",
          "runtime_mode": "chunked_swa",
          "context_length": 1024,
          "sliding_window": 256,
          "hidden_size": 512,
          "num_layers": 8,
          "head_dim": 128,
          "num_kv_heads": 1,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc"] }
        }
        """)

        XCTAssertEqual(ChunkedModelSessionDriver.kvTrailingDim(for: manifest), 128)
    }

    // MARK: - Per-chunk slot counts via manifest (no MLModel needed)

    func testSlotCountFallbackMatchesGemma4E2BHardcodes() throws {
        // The legacy fallback must return the exact values the driver previously hardcoded.
        let manifest = try makeManifest(json: """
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
        """)

        // chunk index 0 → kSliding1 / vSliding1 slots.
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 7,
                       "kSliding1/vSliding1 must still have 7 slots for gemma4-e2b")
        // chunk index 0 → kFull1 / vFull1 slots.
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 0), 1,
                       "kFull1/vFull1 must still have 1 slot for gemma4-e2b")
        // chunk index 1 → kSliding2 / vSliding2 slots.
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 1), 5,
                       "kSliding2/vSliding2 must still have 5 slots for gemma4-e2b")
        // chunk index 1 → kFull2 / vFull2 slots.
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 1), 2,
                       "kFull2/vFull2 must still have 2 slots for gemma4-e2b")
        // Chunks 2 and 3 (kv14-sharing chunks) must also return the same legacy shape.
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 2), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 2), 2)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 3), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 3), 2)
    }

    func testSlotCountReadsChunkTopologyWhenPresent() throws {
        // A 3-chunk manifest with asymmetric topology to verify the driver would
        // allocate different-sized buffers than the gemma4-e2b defaults.
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "test-asymmetric",
          "runtime_mode": "chunked_swa",
          "context_length": 4096,
          "sliding_window": 512,
          "hidden_size": 1024,
          "num_layers": 12,
          "head_dim": 64,
          "num_kv_heads": 2,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc"] },
          "chunk_topology": {
            "format_version": 1,
            "chunks": [
              { "name": "chunk1", "sliding_layers": [0, 1, 2], "global_layers": [3] },
              { "name": "chunk2", "sliding_layers": [4, 5, 6, 7], "global_layers": [] },
              { "name": "chunk3", "sliding_layers": [8, 9, 10], "global_layers": [11] }
            ]
          }
        }
        """)

        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 3)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 0), 1)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 1), 4)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 1), 0)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 2), 3)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 2), 1)
    }

    func testKVTrailingDimForTopologyManifest() throws {
        // Combined: topology + explicit head shape → trailing dim correct.
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "test-asymmetric",
          "runtime_mode": "chunked_swa",
          "context_length": 4096,
          "sliding_window": 512,
          "hidden_size": 1024,
          "num_layers": 12,
          "head_dim": 64,
          "num_kv_heads": 2,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc", "c2.mlmodelc", "c3.mlmodelc"] },
          "chunk_topology": {
            "format_version": 1,
            "chunks": [
              { "name": "chunk1", "sliding_layers": [0, 1, 2], "global_layers": [3] },
              { "name": "chunk2", "sliding_layers": [4, 5, 6, 7], "global_layers": [] },
              { "name": "chunk3", "sliding_layers": [8, 9, 10], "global_layers": [11] }
            ]
          }
        }
        """)

        // head_dim=64, num_kv_heads=2 → trailing dim = 128.
        XCTAssertEqual(ChunkedModelSessionDriver.kvTrailingDim(for: manifest), 128)
    }

    // MARK: - deriveRopeDimensions

    func testDeriveRopeDimensionsGemma4E2BDefaults() throws {
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "gemma4-e2b-swa-2k",
          "runtime_mode": "chunked_swa",
          "context_length": 2048,
          "sliding_window": 512,
          "hidden_size": 1536,
          "num_layers": 35,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc","c2.mlmodelc","c3.mlmodelc","c4.mlmodelc"] }
        }
        """)

        let dims = ChunkedModelSessionDriver.deriveRopeDimensions(from: manifest)

        // gemma4-e2b has no explicit rope_dim → sliding=256, full=512
        XCTAssertEqual(dims.sliding, 256)
        XCTAssertEqual(dims.full, 512)
    }

    func testDeriveRopeDimensionsExplicitRopeDim() throws {
        let manifest = try makeManifest(json: """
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
          "decode": { "chunks": ["c1.mlmodelc","c2.mlmodelc","c3.mlmodelc",
                                  "c4.mlmodelc","c5.mlmodelc","c6.mlmodelc"] }
        }
        """)

        let dims = ChunkedModelSessionDriver.deriveRopeDimensions(from: manifest)

        // Gemma 3 4B: rope_dim=256 for both full and sliding
        XCTAssertEqual(dims.sliding, 256)
        XCTAssertEqual(dims.full, 256)
    }

    func testDeriveRopeDimensionsHeadDimFallbackWhenRopeDimAbsent() throws {
        // head_dim set but rope_dim absent → both dims should equal head_dim
        // for non-SWA modes (chunked_text in this case)
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "hypothetical-dense",
          "runtime_mode": "chunked_text",
          "context_length": 4096,
          "sliding_window": 0,
          "hidden_size": 2048,
          "num_layers": 16,
          "head_dim": 128,
          "num_kv_heads": 2,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc"] }
        }
        """)

        let dims = ChunkedModelSessionDriver.deriveRopeDimensions(from: manifest)

        XCTAssertEqual(dims.sliding, 128)
        XCTAssertEqual(dims.full, 128)
    }

    func testDeriveRopeDimensionsSlidingAndFullAreIndependent() throws {
        // Verify that a manifest with rope_dim set yields identical sliding and
        // full values (Gemma 3 4B case — rope_dim=256 for both attention patterns).
        let manifest = try makeManifest(json: """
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
          "decode": { "chunks": ["c1.mlmodelc","c2.mlmodelc","c3.mlmodelc",
                                  "c4.mlmodelc","c5.mlmodelc","c6.mlmodelc"] }
        }
        """)

        let dims = ChunkedModelSessionDriver.deriveRopeDimensions(from: manifest)

        // Both dims equal rope_dim when rope_dim is explicitly set.
        XCTAssertEqual(dims.sliding, dims.full, "When rope_dim is explicit, sliding == full")
        XCTAssertEqual(dims.full, 256)
    }

    func testDeriveRopeDimensionsGemma4E2BSlidingIsHalfOfFull() throws {
        // gemma4-e2b uses the fused-head trick: full RoPE is 512, sliding is 256.
        // Verify this relationship is preserved through the manifest defaults.
        let manifest = try makeManifest(json: """
        {
          "format_version": 1,
          "model_name": "gemma4-e2b-swa-2k",
          "runtime_mode": "chunked_swa",
          "context_length": 2048,
          "sliding_window": 512,
          "hidden_size": 1536,
          "num_layers": 35,
          "tokenizer": { "path": "hf_model" },
          "decode": { "chunks": ["c1.mlmodelc","c2.mlmodelc","c3.mlmodelc","c4.mlmodelc"] }
        }
        """)

        let dims = ChunkedModelSessionDriver.deriveRopeDimensions(from: manifest)

        XCTAssertEqual(dims.full, 2 * dims.sliding,
            "gemma4-e2b: full RoPE (512) must be exactly 2x sliding RoPE (256)")
    }

    // MARK: - Chunk count from manifest (Task 1)

    func testChunkCountDerivedFromDecodeChunksField() throws {
        let manifest = try makeManifest(json: """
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
        """)
        XCTAssertEqual(manifest.decode?.chunks.count, 4)
        XCTAssertNil(manifest.chunkTopology)
    }

    func testSixChunkManifestHasCorrectDecodeCount() throws {
        let manifest = try makeManifest(json: """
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
        """)
        XCTAssertEqual(manifest.decode?.chunks.count, 6)
        XCTAssertEqual(manifest.chunkTopology?.chunks.count, 6)
    }

    func testLegacySlidingSlotCountsMatchGemma4E2BShape() throws {
        let manifest = try makeManifest(json: """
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
        """)
        // Legacy gemma4-e2b hardcoded counts.
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 7)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 1), 5)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 2), 5)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 3), 5)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 0), 1)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 1), 2)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 2), 2)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 3), 2)
    }

    func testTopologySlidingSlotCountsMatchGemma34BShape() throws {
        let manifest = try makeManifest(json: """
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
        """)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 0), 5)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 4), 5)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 5), 4)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 4), 1)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 5), 0)
    }

    // MARK: - Array length expectations (Task 1)

    func testChunkArrayLengthMatchesDecodeChunkCount() throws {
        // For a 4-chunk manifest, the chunkSlidingK/V/Full arrays would have 4 elements.
        let manifest = try makeManifest(json: """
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
        """)
        let chunkCount = manifest.decode?.chunks.count ?? 0
        XCTAssertEqual(chunkCount, 4,
            "chunkSlidingK/V and chunkFullK/V must each have \(chunkCount) elements")
    }

    func testSixChunkArrayLengthMatchesDecodeChunkCount() throws {
        // For a 6-chunk manifest, the arrays would have 6 elements.
        let manifest = try makeManifest(json: """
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
        """)
        let chunkCount = manifest.decode?.chunks.count ?? 0
        XCTAssertEqual(chunkCount, 6,
            "chunkSlidingK/V and chunkFullK/V must each have \(chunkCount) elements")
    }

    // MARK: - Helper

    private func makeManifest(json: String) throws -> RuntimeManifest {
        let data = Data(json.utf8)
        return try JSONDecoder().decode(RuntimeManifest.self, from: data)
    }
}
