# Manifest Schema Additions for Gemma 3 — Implementation Plan (Phase 1.1a)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add manifest fields (`head_dim`, `num_kv_heads`, `rope_dim`, `chunk_topology`) to `RuntimeManifest` so the upcoming `ChunkedModelSessionDriver` generalization can read shape parameters from the manifest instead of from gemma4-e2b-specific hardcoded constants. Extend `RuntimeValidator` to enforce topology consistency when present. **No driver changes in this plan.**

**Architecture:** All additions are optional with `decodeIfPresent`, so existing `gemma4-e2b` and Bonsai bundles keep loading unchanged. New Gemma 3 bundles populate `chunk_topology.chunks[].sliding_layers` and `[].global_layers` to cover `[0, num_layers)` exactly once. The validator relaxes its hardcoded `decode.chunks.count == 4` check to `== chunkTopology.chunks.count` when topology is present, and enforces the layer-coverage invariant.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode, XCTest. No new external dependencies. No conversion-side changes (those land in a later plan when the conversion family is built).

**Repo conventions:**
- Git is not used in this project. Replace any commit steps with the "Checkpoint" pattern: run `swift test` and ensure green before moving on.
- Match existing `RuntimeManifestTests.swift` style: in-line JSON literal + `decodeManifest(...)` helper, XCTest assertions.
- Match the existing manifest field naming: snake_case in JSON via `CodingKeys`, camelCase in Swift.
- Backwards compatibility is non-negotiable: every existing test (`swift test`) must stay green. The `gemma4-e2b` and Bonsai manifests as currently shaped MUST continue to decode and validate.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/RuntimeManifest.swift` | Modify | Add `headDim`, `numKVHeads`, `ropeDim` optional Int fields; add `ChunkTopology` nested struct + `chunkTopology` field |
| `Sources/Mocha/Validation/RuntimeValidator.swift` | Modify | Use `chunkTopology.chunks.count` instead of hardcoded `4` when present; validate layer coverage invariant |
| `Tests/MochaTests/RuntimeManifestTests.swift` | Modify | Add tests for legacy decode (back-compat), new-field decode, topology decode |
| `Tests/MochaTests/RuntimeValidatorTests.swift` | Create | Add tests for chunk-count-from-topology and layer-coverage validation |

No new Swift source files. The validator test file is new because there isn't an existing `RuntimeValidatorTests.swift`.

---

## Task 1: Add `headDim`, `numKVHeads`, `ropeDim` optional fields

**Files:**
- Modify: `Sources/Mocha/RuntimeManifest.swift`
- Test: `Tests/MochaTests/RuntimeManifestTests.swift`

**Why:** The driver needs to know the model's head dimension, KV head count, and RoPE table width to allocate K/V buffers and bind RoPE inputs. Today these are hardcoded constants (head_dim=512, etc.) baked into `ChunkedModelSessionDriver` for gemma4-e2b's fused-head trick. Gemma 3 4B has head_dim=256 with no fused-head trick, and its RoPE width matches head_dim (no separate `rope_dim`). All three fields are optional so existing manifests decode unchanged; the driver will derive defaults via `MLModel` shape inference when they're absent.

- [ ] **Step 1.1: Write the failing tests**

Add to `Tests/MochaTests/RuntimeManifestTests.swift` inside the existing `RuntimeManifestTests` class (between the existing tests and the `decodeManifest` helper):

```swift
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
```

- [ ] **Step 1.2: Run the tests to confirm they fail**

```bash
swift test --filter RuntimeManifestTests/testManifestDecodesLegacyBundleWithoutShapeFields
```
Expected: build error — `Value of type 'RuntimeManifest' has no member 'headDim'`.

- [ ] **Step 1.3: Add the three fields to `RuntimeManifest`**

Edit `Sources/Mocha/RuntimeManifest.swift`. Locate the public stored-property block (currently around lines 162-186). Add the three new optional Int fields immediately AFTER `perLayerDim` and BEFORE `vocabSize`:

```swift
public let perLayerDim: Int?
public let headDim: Int?
public let numKVHeads: Int?
public let ropeDim: Int?
public let vocabSize: Int?
```

Add the matching `CodingKeys` cases (snake_case) inside the `enum CodingKeys: String, CodingKey` block, alongside the others:

```swift
case perLayerDim = "per_layer_dim"
case headDim = "head_dim"
case numKVHeads = "num_kv_heads"
case ropeDim = "rope_dim"
case vocabSize = "vocab_size"
```

Update the public `init(...)` parameter list to take the three new fields (with `nil` defaults so existing call sites compile unchanged). Place them next to `perLayerDim`:

```swift
perLayerDim: Int?,
headDim: Int? = nil,
numKVHeads: Int? = nil,
ropeDim: Int? = nil,
vocabSize: Int?,
```

Add the matching assignments in the init body:

```swift
self.perLayerDim = perLayerDim
self.headDim = headDim
self.numKVHeads = numKVHeads
self.ropeDim = ropeDim
self.vocabSize = vocabSize
```

The `Decodable` conformance is auto-synthesized; the optional + `decodeIfPresent` behavior is the default for `Optional<T>` properties, so no manual `init(from decoder:)` is required.

- [ ] **Step 1.4: Run the tests to confirm they pass**

```bash
swift test --filter RuntimeManifestTests
```
Expected: PASS — both new tests + every pre-existing manifest test.

- [ ] **Step 1.5: Checkpoint — full suite green**

```bash
swift test
```
Expected: 104+ tests pass, 0 failures.

---

## Task 2: Add `ChunkTopology` struct + `chunkTopology` field

**Files:**
- Modify: `Sources/Mocha/RuntimeManifest.swift`
- Test: `Tests/MochaTests/RuntimeManifestTests.swift`

**Why:** The current driver hardcodes a 4-chunk topology with specific per-chunk slot counts (kSliding1 has 7 layer slots, kSliding2 has 5, etc.) that match gemma4-e2b's layer decomposition. Gemma 3 4B has 34 layers with no KV-sharing and likely wants 5-6 chunks. The manifest needs to declare the per-chunk layer assignment so the driver can size buffers correctly. Each chunk lists which layer indices it owns, separated by attention pattern (sliding vs global) so the driver can route compressed vs FP16 storage in Phase 2.

The schema:
```json
"chunk_topology": {
  "format_version": 1,
  "chunks": [
    { "name": "chunk1", "sliding_layers": [0,1,2,3,4],   "global_layers": [5]  },
    { "name": "chunk2", "sliding_layers": [6,7,8,9,10],  "global_layers": [11] },
    ...
  ]
}
```

- [ ] **Step 2.1: Write the failing tests**

Add to `Tests/MochaTests/RuntimeManifestTests.swift`:

```swift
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
```

- [ ] **Step 2.2: Run the tests to confirm they fail**

```bash
swift test --filter RuntimeManifestTests/testManifestDecodesChunkTopology
```
Expected: build error — `'RuntimeManifest' has no member 'ChunkTopology'`.

- [ ] **Step 2.3: Add the `ChunkTopology` nested struct**

Edit `Sources/Mocha/RuntimeManifest.swift`. Add this nested struct declaration inside the `public struct RuntimeManifest` body, immediately AFTER the existing `HybridAttentionConfig` struct (around line 152-160):

```swift
public struct ChunkTopology: Decodable, Sendable, Equatable {
    public struct ChunkSpec: Decodable, Sendable, Equatable {
        public let name: String
        public let slidingLayers: [Int]
        public let globalLayers: [Int]

        public init(name: String, slidingLayers: [Int], globalLayers: [Int]) {
            self.name = name
            self.slidingLayers = slidingLayers
            self.globalLayers = globalLayers
        }

        enum CodingKeys: String, CodingKey {
            case name
            case slidingLayers = "sliding_layers"
            case globalLayers = "global_layers"
        }
    }

    public let formatVersion: Int
    public let chunks: [ChunkSpec]

    public init(formatVersion: Int, chunks: [ChunkSpec]) {
        self.formatVersion = formatVersion
        self.chunks = chunks
    }

    public var allLayerIndices: [Int] {
        chunks.flatMap { $0.slidingLayers + $0.globalLayers }
    }

    public var allGlobalLayerIndices: [Int] {
        chunks.flatMap(\.globalLayers)
    }

    public var allSlidingLayerIndices: [Int] {
        chunks.flatMap(\.slidingLayers)
    }

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case chunks
    }
}
```

- [ ] **Step 2.4: Add the `chunkTopology` field to `RuntimeManifest`**

Add the new optional stored property AFTER `hybridAttention` (around line 185-186) and BEFORE the `enum CodingKeys`:

```swift
public let hybridAttention: HybridAttentionConfig?
public let chunkTopology: ChunkTopology?
```

Add to `CodingKeys`:

```swift
case hybridAttention = "hybrid_attention"
case chunkTopology = "chunk_topology"
```

Add to the public `init(...)` parameter list (with `nil` default):

```swift
hybridAttention: HybridAttentionConfig? = nil,
chunkTopology: ChunkTopology? = nil
```

Add the assignment in the init body:

```swift
self.hybridAttention = hybridAttention
self.chunkTopology = chunkTopology
```

- [ ] **Step 2.5: Run the tests to confirm they pass**

```bash
swift test --filter RuntimeManifestTests
```
Expected: PASS — three new tests + all pre-existing manifest tests.

- [ ] **Step 2.6: Checkpoint — full suite**

```bash
swift test
```
Expected: green.

---

## Task 3: Validator topology consistency

**Files:**
- Modify: `Sources/Mocha/Validation/RuntimeValidator.swift`
- Create: `Tests/MochaTests/RuntimeValidatorTests.swift`

**Why:** The validator currently hardcodes `decode.chunks.count == 4` (`RuntimeValidator.swift:51`). Once `chunkTopology` is present, the chunk count must equal `chunkTopology.chunks.count` (which may be 5, 6, or any other value). It also must enforce the layer-coverage invariant: every layer index in `[0, num_layers)` must appear in exactly one chunk's `slidingLayers ∪ globalLayers`, with no duplicates and no overlap between sliding and global within a chunk.

This catches three classes of conversion-side bugs early: (a) the build emitted N decode artifacts but the topology declares M ≠ N chunks; (b) some layer is dropped from the topology by accident; (c) a layer is misclassified as both sliding and global.

- [ ] **Step 3.1: Write the failing tests**

Create `Tests/MochaTests/RuntimeValidatorTests.swift`:

```swift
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
                .init(name: "chunk2", slidingLayers: [4, 5], globalLayers: [99]),  // 99 out of range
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
                .init(name: "chunk2", slidingLayers: [3, 4], globalLayers: [5]),  // 3 duplicated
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
                .init(name: "chunk2", slidingLayers: [4], globalLayers: []),  // 5 missing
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
                .init(name: "chunk1", slidingLayers: [0, 1, 2, 5], globalLayers: [5]),  // 5 in both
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
        // Reported as a duplicate (since 5 appears twice in the merged list).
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
```

- [ ] **Step 3.2: Run the tests to confirm they fail**

```bash
swift test --filter RuntimeValidatorTests
```
Expected: build error — `Type 'RuntimeValidator' has no member 'validateChunkTopologyConsistency'`.

- [ ] **Step 3.3: Add the validation helper**

Edit `Sources/Mocha/Validation/RuntimeValidator.swift`. Add a new static method INSIDE the `public enum RuntimeValidator { ... }` body. Place it AFTER the existing `validateChunkedManifest(...)` method:

```swift
/// Validate that a `ChunkTopology` is internally consistent and matches the
/// declared decode chunk count + total layer count.
///
/// Returns `nil` when valid, or a single human-readable description of the
/// first inconsistency found (chunk count mismatch, out-of-range index,
/// duplicate, missing). Designed to be called from `validateChunkedManifest`
/// when `manifest.chunkTopology` is present.
///
/// Made `internal` (not `private`) so tests can exercise it without a real
/// `ModelBundle` on disk.
static func validateChunkTopologyConsistency(
    topology: RuntimeManifest.ChunkTopology,
    decodeChunkCount: Int,
    numLayers: Int
) -> String? {
    if topology.chunks.count != decodeChunkCount {
        return "chunk_topology declares \(topology.chunks.count) chunk(s) but decode.chunks lists \(decodeChunkCount)"
    }

    var seen: Set<Int> = []
    for chunk in topology.chunks {
        for layer in chunk.slidingLayers + chunk.globalLayers {
            if layer < 0 || layer >= numLayers {
                return "chunk_topology layer index \(layer) in '\(chunk.name)' is out of range [0, \(numLayers))"
            }
            if !seen.insert(layer).inserted {
                return "chunk_topology layer index \(layer) in '\(chunk.name)' is duplicate"
            }
        }
    }

    if seen.count != numLayers {
        let missing = (0..<numLayers).filter { !seen.contains($0) }.sorted()
        return "chunk_topology is missing layer index/indices \(missing)"
    }

    return nil
}
```

- [ ] **Step 3.4: Run the validator tests to confirm they pass**

```bash
swift test --filter RuntimeValidatorTests
```
Expected: PASS — six new tests.

- [ ] **Step 3.5: Wire the helper into `validateChunkedManifest`**

In `Sources/Mocha/Validation/RuntimeValidator.swift`, modify `validateChunkedManifest(...)`. Replace the existing hardcoded check at lines 51-53:

```swift
guard decode.chunks.count == 4 else {
    throw RuntimeValidationError.invalidDecodeChunkCount(actual: decode.chunks.count)
}
```

with this new logic that defers to topology when present:

```swift
let expectedChunkCount: Int
if let topology = manifest.chunkTopology {
    expectedChunkCount = topology.chunks.count
} else {
    expectedChunkCount = 4
}
guard decode.chunks.count == expectedChunkCount else {
    throw RuntimeValidationError.invalidDecodeChunkCount(actual: decode.chunks.count)
}

if let topology = manifest.chunkTopology, let numLayers = manifest.numLayers {
    if let issue = validateChunkTopologyConsistency(
        topology: topology,
        decodeChunkCount: decode.chunks.count,
        numLayers: numLayers
    ) {
        throw RuntimeValidationError.invalidChunkTopology(issue)
    }
}
```

Apply the same pattern to the prefill chunk count check at lines 56-58:

```swift
guard prefill.chunks.count == 4 else {
    throw RuntimeValidationError.invalidPrefillChunkCount(actual: prefill.chunks.count)
}
```

becomes:

```swift
guard prefill.chunks.count == expectedChunkCount else {
    throw RuntimeValidationError.invalidPrefillChunkCount(actual: prefill.chunks.count)
}
```

(Reuses `expectedChunkCount` from above.)

- [ ] **Step 3.6: Add the new error case**

Add to the `public enum RuntimeValidationError` at the top of the file:

```swift
public enum RuntimeValidationError: Error {
    case missingManifest(URL)
    case tokenizerMissing(URL)
    case decodeArtifactsMissing
    case requiredArtifactMissing(URL)
    case unsupportedRuntimeMode(RuntimeManifest.RuntimeMode)
    case invalidDecodeChunkCount(actual: Int)
    case invalidPrefillChunkCount(actual: Int)
    case invalidPrefillSequenceLength
    case invalidMonolithicContract
    case invalidChunkTopology(String)
}
```

- [ ] **Step 3.7: Run validator + manifest tests + full suite**

```bash
swift test --filter RuntimeValidatorTests
swift test --filter RuntimeManifestTests
swift test
```
Expected: each command green. The `RuntimeValidatorTests` file contributes 6 new tests; total should be 110+ tests passing.

---

## Task 4: Verify back-compat against real bundles

**Files:** None modified. This is a verification step that proves the additions don't break existing on-disk bundles.

**Why:** The whole reason these fields are optional is back-compat. Before declaring this plan done, prove that every bundle currently sitting in `models/` and `conversion/output/` still loads.

- [ ] **Step 4.1: Verify `gemma4-e2b` still validates**

```bash
swift build -c release 2>&1 | tail -3
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello" 2 2>&1 | grep -E "validation|model=|runtime_mode=|generation_failed" | head -10
```
Expected: `model=gemma4-e2b-swa-2k`, `runtime_mode=chunked_swa`, no `generation_failed=` line, no validator throw.

- [ ] **Step 4.2: Verify a Bonsai bundle still loads**

```bash
ls ../conversion/output/ | head -5
.build/release/mocha-diagnostics ../conversion/output/bonsai-chunked-text-int4-gs16-ctx128 "Hello" 2 2>&1 | grep -E "model=|runtime_mode=|generation_failed" | head -5
```
Expected: model name printed, no failure line.

If either bundle fails to load, the additions broke back-compat — STOP and investigate before proceeding.

- [ ] **Step 4.3: Record results in `tasks/todo.md`**

Append to `Mocha/tasks/todo.md`:

```markdown
---

# Phase 1.1a — Manifest Schema Additions for Gemma 3

## Plan

- [x] Add `head_dim`, `num_kv_heads`, `rope_dim` optional fields to `RuntimeManifest`.
- [x] Add `ChunkTopology` nested struct with per-chunk `sliding_layers` and `global_layers`.
- [x] Extend `RuntimeValidator` to use `chunk_topology.chunks.count` instead of hardcoded `4` when present, and to enforce the layer-coverage invariant.
- [x] New `RuntimeValidatorTests.swift` covers chunk-count mismatch, out-of-range indices, duplicates, missing layers, and a known-good Gemma 3 topology.
- [x] Verified `gemma4-e2b` and Bonsai bundles still load unchanged.

## Review

- All new manifest fields decode via `decodeIfPresent`; legacy bundles continue to load with `nil` for the new fields.
- `RuntimeValidator.validateChunkedManifest` now defers to `chunkTopology.chunks.count` when present, falling back to the legacy `== 4` check.
- New `RuntimeValidationError.invalidChunkTopology(String)` carries a human-readable description of the inconsistency.
- 110+ tests passing, 0 failures. Build green.
- No driver changes; this is foundation-only work for Phase 1.1b (`ChunkedModelSessionDriver` parameterization).

## Follow-ons (separate plans)
- Phase 1.1b: parameterize `ChunkedModelSessionDriver`'s K/V buffer allocation, RoPE shapes, and chunk topology against the new manifest fields (with MLModel shape-inference fallback when fields absent).
- Phase 1.2: per-layer slot-count fix in `CompressedKVCache`.
- Phase 1.3: `conversion/models/gemma3*.py` family.
```

---

## Self-Review Checklist (run after writing the plan, before handoff)

- **Spec coverage:** This plan implements section 5 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` — specifically the manifest schema additions for `head_dim`, `num_kv_heads`, `rope_dim`, `chunk_topology`. The validator extensions cover the layer-coverage invariant called out in §4.1. Driver parameterization (which depends on these fields) is the next plan.
- **Placeholder scan:** No `TBD`, no `add appropriate error handling`, no "similar to Task N". Every step has the exact code, the exact command, the exact expected output.
- **Type consistency:** `headDim`, `numKVHeads`, `ropeDim` are all `Int?`. `ChunkTopology.ChunkSpec.slidingLayers` and `.globalLayers` are both `[Int]`. `validateChunkTopologyConsistency` returns `String?` (nil = valid).
- **Code matches the codebase:** Test framework (XCTest) matches every other file under `Tests/MochaTests/`. Manifest test pattern (in-line JSON literal + `decodeManifest` helper) matches the existing `RuntimeManifestTests.swift`. Validator tests are in a new file — first of its kind, but follows the same import/class/`@testable import Mocha` shape as the manifest tests.
- **No git assumed:** All "checkpoint" steps are `swift test` runs.
- **Decoding compatibility:** All new fields are `Optional`, so `JSONDecoder` synthesizes `decodeIfPresent` automatically — legacy JSON bundles decode unchanged.
- **Validator side effects:** `expectedChunkCount` is computed once at the top of `validateChunkedManifest` and reused for both decode and prefill chunk count checks. No double-evaluation.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-manifest-schema-gemma3.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints for review.
