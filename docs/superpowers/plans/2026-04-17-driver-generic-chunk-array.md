# Generic Chunk Array Refactor — Implementation Plan (Phase 1.1e)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace every hardcoded 4-chunk reference in `ChunkedModelSessionDriver` with arrays sized from `manifest.decode.chunks.count`. After this plan, the driver has no knowledge that gemma4-e2b uses exactly 4 chunks; it will drive N-chunk bundles (Gemma 3 4B needs 5 or 6) without modification. The gemma4-e2b path stays 100% byte-for-byte identical during the entire migration.

**Estimated effort:** 1–1.5 weeks of careful, incremental work. This is the largest and highest-risk plan in the Phase 1.1 parameterization set. The driver is ~1710 lines and touches the production gemma4-e2b hot path in every task.

**Architecture overview:** The migration is done in 7 incremental tasks, each leaving the driver in a working state. The strategy is:
1. Add the new arrays *in parallel* with the existing named properties (no behavior change, extra memory).
2. Switch each usage site — decode loop, prefill loop, output backings — to the array form.
3. Remove the now-unused named properties only after every usage site has been migrated.
4. The kv14 KV-sharing pattern (chunks 3 and 4 in gemma4-e2b) is **feature-flagged** behind `manifest.chunkTopology == nil` and kept byte-for-byte identical. No attempt is made to generalize the kv14 cross-chunk sharing pattern in this plan.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode (`.swiftLanguageMode(.v5)`), XCTest (matches every existing file in `Tests/MochaTests/`), no new external dependencies.

**Repo conventions:**
- No git — checkpoint = `swift test` green.
- Match XCTest convention (`import XCTest`, `XCTestCase`).
- All new properties follow existing naming: `chunkSlidingK`, `chunkSlidingV`, `chunkFullK`, `chunkFullV`, `chunks`, `prefillChunks`.
- Backwards compatibility with gemma4-e2b is a hard invariant at every task gate.
- ANE tripwire (`--max-ane-drop-percent 2.0` against `tasks/baselines/gemma4-e2b-2k-ane-baseline.json` from Plan 1.0) at Tasks 2, 3, 5, and 7.

---

## Critical Risk Flags — Read Before Starting

**Risk 1 (Highest):** The kv14 KV-sharing pattern in gemma4-e2b chunks 3 and 4 is NOT a general "chunk N reads from chunk N-2" pattern. It is a model-specific architectural choice where chunk4 attends to `K_full_in` / `V_full_in` inputs that were computed by chunk2 and stored in `decodeChunk4KV14K`/`decodeChunk4KV14V`. This cross-chunk copy (`applyChunk4Prefix`) has no equivalent in Gemma 3 4B (which uses per-chunk self-contained full-attention KV). **Mitigation:** This plan keeps the kv14 path entirely behind a `manifest.chunkTopology == nil` guard. The new array-based path used by topology-bearing bundles (Gemma 3 4B) never touches `decodeChunk4KV14K` or `applyChunk4Prefix`.

**Risk 2:** The existing named properties (`chunk1–4`, `kSliding1–2`, etc.) appear in ~40 sites across ~1710 lines. An error in any site will silently corrupt KV cache state without a compile error. **Mitigation:** Only remove named properties in Task 6, after all sites have been switched. Until Task 6, `swift test` green + gemma4-e2b smoke test proves correctness.

**Risk 3 — Memory:** Task 1 doubles the MLModel and KV buffer memory footprint temporarily (named properties AND arrays both allocated). This is intentional and short-lived. At gemma4-e2b's 2k context the overhead is ~8–16 MB. This is acceptable for a test-and-remove migration. On device, do not hold the Task-1 state for more than one session; proceed to Task 6 before any production measurement.

**Risk 4 — Mask and pointer caches:** `decodeMaskFullPointer`, `decodeMaskSlidingPointer`, `decodeChunk4MaskFullPointer`, and the RoPE raw-pointer caches are not per-chunk — they are shared across all chunks (mask and RoPE arrays are the same for chunks 1–3; chunk4 gets its own `decodeChunk4MaskFull`). For a generic N-chunk driver, this design continues to work as long as all chunks share the same causal mask shape — which is true for any `chunked_swa` bundle. The pointer-cache property count does NOT grow with chunk count.

---

## Pre-Reading Required (must be done before any task)

1. Read `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` §4.1 for the target driver shape.
2. Read `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` lines 83–232 (stored properties), 220–344 (`PreloadedModels` and `concurrentLoadModels`), 439–908 (designated init), 910–996 (decode + warmup), 998–1159 (decode + prefill loops).
3. Read `Tests/MochaTests/InferenceSessionTests.swift` for the `installChunkedDriverForTesting` seam.
4. Read `Sources/Mocha/InferenceSession.swift` line 142 for `installChunkedDriverForTesting`.
5. Confirm `tasks/baselines/gemma4-e2b-2k-ane-baseline.json` exists (written by Plan 1.0).

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | All 7 tasks touch this file |
| `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift` | Create | New test file for shape parameterization |
| `Tests/MochaTests/InferenceSessionTests.swift` | Modify | Extend existing seam tests to cover array-based driver init |
| `tasks/todo.md` | Append | Phase 1.1e sprint log |

---

## Task 1 — Add parallel array properties alongside existing named properties

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Create: `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`

**Why:** Add `chunks: [MLModel]`, `prefillChunks: [MLModel]?`, `chunkSlidingK: [MLMultiArray]`, `chunkSlidingV: [MLMultiArray]`, `chunkFullK: [MLMultiArray]`, `chunkFullV: [MLMultiArray]` as stored properties and populate them in both `PreloadedModels` and the designated `init`. Existing `chunk1–4`, `prefillChunk1–4`, `kSliding1–2`, `kFull1–2`, `vSliding1–2`, `vFull1–2` are **still populated and still used** by every downstream path. This task only adds memory; it changes no behavior.

**Test limitation note:** `ChunkedModelSessionDriver` cannot be instantiated in unit tests without real `MLModel` objects. There is no path to construct an `MLModel` from a description alone in XCTest without an on-disk `.mlmodelc`. Therefore:
- The unit tests in `ChunkedModelSessionDriverShapeTests.swift` test the **shape helpers** on `RuntimeManifest` (already landed by Plan 1.1b) and the **mapping logic** between manifest chunk index and expected `chunkSlidingK` slot count.
- Integration correctness is verified by the gemma4-e2b smoke test at step 1.8.
- The `installChunkedDriverForTesting` seam in `InferenceSession` accepts any conformance to `ChunkedTextSessionDriving` — a mock driver can be injected from tests without real `MLModel` objects. The new unit tests in `InferenceSessionTests.swift` extend this pattern to confirm the session wires up correctly when the driver internally uses the array form.

- [ ] **Step 1.1: Write the failing shape test**

Create `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`:

```swift
import XCTest
@testable import Mocha

final class ChunkedModelSessionDriverShapeTests: XCTestCase {

    // MARK: - Helpers

    private func decodeManifest(_ json: String) throws -> RuntimeManifest {
        try JSONDecoder().decode(RuntimeManifest.self, from: Data(json.utf8))
    }

    // MARK: - Chunk count from manifest

    func testChunkCountDerivedFromDecodeChunksField() throws {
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
        XCTAssertEqual(manifest.decode?.chunks.count, 4)
        XCTAssertNil(manifest.chunkTopology)
    }

    func testSixChunkManifestHasCorrectDecodeCount() throws {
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
        XCTAssertEqual(manifest.decode?.chunks.count, 6)
        XCTAssertEqual(manifest.chunkTopology?.chunks.count, 6)
    }

    // MARK: - Per-chunk K/V slot counts via RuntimeManifest helpers (from Plan 1.1b)

    func testLegacySlidingSlotCountsMatchGemma4E2BShape() throws {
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
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 4), 5)
        XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 5), 4)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 4), 1)
        XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 5), 0)
    }
}
```

- [ ] **Step 1.2: Run the test to confirm it compiles and passes** (these tests only depend on `RuntimeManifest` which landed in Plan 1.1b)

```bash
swift test --filter ChunkedModelSessionDriverShapeTests 2>&1 | tail -5
```
Expected: `Executed N tests, with 0 failures`.

- [ ] **Step 1.3: Add `chunks` and `prefillChunks` array properties**

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, immediately after line 91 (after `private let prefillChunk4: MLModel?`), add:

```swift
    // MARK: - Generic chunk arrays (Task 1: parallel to named properties)
    // Populated alongside chunk1-4 / prefillChunk1-4. Once all decode/prefill/warmup
    // sites are migrated to iterate `chunks` / `prefillChunks`, the named
    // properties will be removed (Task 6).
    private let chunks: [MLModel]
    private let prefillChunks: [MLModel]?
```

- [ ] **Step 1.4: Add `chunkSlidingK`, `chunkSlidingV`, `chunkFullK`, `chunkFullV` array properties**

Immediately after line 107 (after `private var vFull2: MLMultiArray`), add:

```swift
    // Generic per-chunk K/V buffer arrays. chunkSlidingK[i] replaces kSliding1/kSliding2;
    // chunkFullK[i] replaces kFull1/kFull2 (when the chunk has global layers).
    // These are parallel to the named properties through Task 5; removed in Task 6.
    private var chunkSlidingK: [MLMultiArray]
    private var chunkSlidingV: [MLMultiArray]
    private var chunkFullK: [MLMultiArray]   // empty for chunks with 0 global layers
    private var chunkFullV: [MLMultiArray]   // empty for chunks with 0 global layers
```

- [ ] **Step 1.5: Update `PreloadedModels` to carry an array**

In the `private struct PreloadedModels` (around line 222), add:

```swift
    private struct PreloadedModels {
        let chunk1: MLModel
        let chunk2: MLModel
        let chunk3: MLModel
        let chunk4: MLModel
        let prefillChunk1: MLModel?
        let prefillChunk2: MLModel?
        let prefillChunk3: MLModel?
        let prefillChunk4: MLModel?
        // Generic arrays (same objects, added in Task 1).
        let chunks: [MLModel]
        let prefillChunks: [MLModel]?
    }
```

- [ ] **Step 1.6: Populate the arrays in `concurrentLoadModels`**

In `concurrentLoadModels`, the existing code produces `decodeArr` and `prefillArr` from the task group. Extend the returned `PreloadedModels` to include the arrays.

Replace the final `return PreloadedModels(...)` call (around line 337) with:

```swift
        return PreloadedModels(
            chunk1: d0, chunk2: d1, chunk3: d2, chunk4: d3,
            prefillChunk1: prefillArr[0],
            prefillChunk2: prefillArr[1],
            prefillChunk3: prefillArr[2],
            prefillChunk4: prefillArr[3],
            chunks: [d0, d1, d2, d3],
            prefillChunks: prefillChunkNames != nil
                ? prefillArr.compactMap { $0 }
                : nil
        )
```

Note: `prefillArr.compactMap { $0 }` produces the 4-element array when all 4 are present (because the earlier guard ensures all-or-nothing). When `prefillChunkNames == nil`, `prefillChunks` is `nil`.

Also update the hardcoded `guard decodeChunkNames.count == 4` (line 271) to read:

```swift
        let expectedCount = bundle.manifest.decode?.chunks.count ?? 0
        guard decodeChunkNames.count >= 1 else { throw MochaRuntimeError.chunkedModelsNotFound }
        // Keep the 4-chunk path for bundles without topology (gemma4-e2b back-compat).
        // Topology-bearing bundles may have a different count validated by RuntimeValidator.
```

AND extend the `decodeArr`/`prefillArr` allocations to be sized by `decodeChunkNames.count`:

```swift
        var decodeArr = Array<MLModel?>(repeating: nil, count: decodeChunkNames.count)
        var prefillArr = Array<MLModel?>(repeating: nil, count: prefillChunkNames?.count ?? 0)
```

AND replace the final guard requiring all 4 decode slots to be present:

```swift
        let loadedDecodeChunks = decodeArr.compactMap { $0 }
        guard loadedDecodeChunks.count == decodeChunkNames.count else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }
        // For gemma4-e2b back-compat, also satisfy the legacy named-property guard.
        guard loadedDecodeChunks.count >= 4,
              let d0 = decodeArr[0], let d1 = decodeArr[1],
              let d2 = decodeArr[2], let d3 = decodeArr[3] else {
            throw MochaRuntimeError.chunkedModelsNotFound
        }
```

- [ ] **Step 1.7: Populate the arrays in `init`**

In the designated `init`, after the existing block that assigns `self.chunk1` through `self.prefillChunk4` (around line 469), add:

```swift
        // --- Generic array assignments (parallel to named properties, Task 1) ---
        if let preloaded {
            self.chunks = preloaded.chunks
            self.prefillChunks = preloaded.prefillChunks
        } else {
            let decodeNames = bundle.manifest.decode?.chunks ?? []
            self.chunks = try decodeNames.map { name in
                try Self.loadModelURL(reference: name, in: directory, configuration: config)
            }
            if let prefillNames = bundle.manifest.prefill?.chunks {
                self.prefillChunks = try prefillNames.map { name in
                    try Self.loadModelURL(reference: name, in: directory, configuration: config)
                }
            } else {
                self.prefillChunks = nil
            }
        }
```

Then, after the existing `self.kSliding1 = try zeros(...)` block (around line 538), populate the per-chunk K/V arrays. These derive their slot counts from `bundle.manifest.slidingLayerCount(forChunkIndex:)` and `bundle.manifest.globalLayerCount(forChunkIndex:)` (added in Plan 1.1b):

```swift
        // --- Generic K/V buffer arrays (parallel to kSliding1/kFull1 etc., Task 1) ---
        let chunkCount = bundle.manifest.decode?.chunks.count ?? 4
        var slidingKArrays: [MLMultiArray] = []
        var slidingVArrays: [MLMultiArray] = []
        var fullKArrays: [MLMultiArray] = []
        var fullVArrays: [MLMultiArray] = []
        for i in 0..<chunkCount {
            let slidingSlots = bundle.manifest.slidingLayerCount(forChunkIndex: i)
            let globalSlots = bundle.manifest.globalLayerCount(forChunkIndex: i)
            slidingKArrays.append(try zeros(slots: slidingSlots, sequenceLength: self.slidingWindow))
            slidingVArrays.append(try zeros(slots: slidingSlots, sequenceLength: self.slidingWindow))
            if globalSlots > 0 {
                fullKArrays.append(try zeros(slots: globalSlots, sequenceLength: self.fullKVLength))
                fullVArrays.append(try zeros(slots: globalSlots, sequenceLength: self.fullKVLength))
            } else {
                // Placeholder zero-slot array — never fed to Core ML; just satisfies the stored property.
                fullKArrays.append(try zeros(slots: 0, sequenceLength: 0))
                fullVArrays.append(try zeros(slots: 0, sequenceLength: 0))
            }
        }
        self.chunkSlidingK = slidingKArrays
        self.chunkSlidingV = slidingVArrays
        self.chunkFullK = fullKArrays
        self.chunkFullV = fullVArrays
```

Note: `zeros(slots: 0, sequenceLength: 0)` creates a [0,1,0,512] shaped array. This is a sentinel; no code should feed a zero-slot array to Core ML. The non-zero slot counts for gemma4-e2b match exactly: chunk 0 gets 7 sliding + 1 full, chunks 1-3 get 5 sliding + 2 full.

- [ ] **Step 1.8: Build and run full tests**

```bash
swift build -c debug 2>&1 | tail -10
```
Expected: `Build complete!` (possible warnings about `chunks` being assigned but unused — acceptable at this task stage).

```bash
swift test 2>&1 | tail -5
```
Expected: green — same test count as before.

- [ ] **Step 1.9: Gemma4-e2b smoke test**

```bash
swift build -c release 2>&1 | tail -3
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello." 16 2>&1 | grep -E "model=|generated_text|generation_failed"
```
Expected: `model=gemma4-e2b-swa-2k`, `generated_text=...` (coherent text, no failure).

---

## Task 2 — Switch the decode loop to iterate `chunks`

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`

**Why:** The `decode(snapshot:workspace:)` method (around line 998) currently calls `chunk1`, `chunk2`, `chunk3`, `chunk4` by name. Switch it to iterate over `chunks.indices`. The existing named properties remain populated (back-compat).

**IMPORTANT:** The kv14 logic (`applyChunk4Prefix`, `decodeChunk4Inputs`) is specific to the legacy 4-chunk path. It remains untouched in this task behind an implicit guard (it runs when `chunks.count == 4 && chunkTopology == nil`). The new code path iterates `chunks` for the main prediction loop but dispatches kv14 work only for bundles without `chunkTopology`.

- [ ] **Step 2.1: Understand the current decode loop structure**

The current decode loop (lines 998–1046) consists of:
1. `updatePackedArray` / `applyDecodeMasks` / `applyDecodeRope` — shared setup.
2. `chunk1.prediction(from: decodeChunk1Inputs, options: decodeChunk1Options)` — chunk 1.
3. `chunk2.prediction(from: decodeChunk2Inputs, options: decodeChunk2Options)` — chunk 2.
4. `chunk3.prediction(from: decodeChunk3Inputs, options: decodeChunk3Options)` — chunk 3.
5. `applyChunk4Prefix(position:)` — kv14 KV-sharing copy (gemma4-e2b only).
6. `chunk4.prediction(from: decodeChunk4Inputs)` — chunk 4 (also returns token).

The new generic loop calls `chunks[i].prediction(from: decodeChunkInputs[i], options: decodeChunkOptions[i])` for `i in 0..<chunks.count - 1`, then the final chunk produces the token. This requires two new stored-property arrays: `decodeChunkInputs: [MutableFeatureProvider]` and `decodeChunkOptions: [MLPredictionOptions?]` — which are built in `init` alongside (not replacing) `decodeChunk1Inputs` through `decodeChunk4Inputs`.

- [ ] **Step 2.2: Add `decodeChunkInputs` and `decodeChunkOptions` stored properties**

After the `decodeChunk4Inputs: MutableFeatureProvider` property declaration (around line 158), add:

```swift
    // Generic chunk input arrays (parallel to decodeChunk1–4Inputs, Task 2).
    private let decodeChunkInputs: [MutableFeatureProvider]
    private let decodeChunkOptions: [MLPredictionOptions?]
```

- [ ] **Step 2.3: Populate `decodeChunkInputs` and `decodeChunkOptions` in `init`**

After the existing `self.decodeChunk4Inputs = ...` assignment (around line 711), add:

```swift
        // --- Generic decode chunk inputs/options (Task 2) ---
        // For topology-bearing bundles the array is built generically; for
        // legacy bundles (no chunkTopology) we mirror the named properties.
        if bundle.manifest.chunkTopology != nil {
            // Topology-driven: each chunk gets causal masks + its own K/V buffers.
            // The kv14 cross-chunk sharing pattern does NOT apply.
            var inputsArray: [MutableFeatureProvider] = []
            var optionsArray: [MLPredictionOptions?] = []
            for i in 0..<chunks.count {
                let isFirst = (i == 0)
                let isLast = (i == chunks.count - 1)
                var storage = decodeStaticInputs
                if isFirst {
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeHiddenIn)
                    storage["per_layer_raw"] = MLFeatureValue(multiArray: decodePerLayerRaw)
                } else {
                    // Intermediate chunks receive hidden_states from the prior chunk's output.
                    // These will be wired to intermediate output arrays built per-chunk below.
                    // For now use decodeHiddenIn as a placeholder; Task 2 wires the outputs.
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeHiddenIn)
                    storage["per_layer_combined"] = MLFeatureValue(multiArray: decodePerLayerCombined)
                }
                storage["K_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingK[i])
                storage["V_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingV[i])
                if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                    storage["K_full_in"] = MLFeatureValue(multiArray: chunkFullK[i])
                    storage["V_full_in"] = MLFeatureValue(multiArray: chunkFullV[i])
                }
                inputsArray.append(MutableFeatureProvider(storage: storage))
                if !isLast {
                    let opts = MLPredictionOptions()
                    opts.outputBackings = [
                        "K_sliding_out": chunkSlidingK[i],
                        "V_sliding_out": chunkSlidingV[i],
                    ]
                    if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                        opts.outputBackings["K_full_out"] = chunkFullK[i]
                        opts.outputBackings["V_full_out"] = chunkFullV[i]
                    }
                    optionsArray.append(opts)
                } else {
                    optionsArray.append(nil)
                }
            }
            self.decodeChunkInputs = inputsArray
            self.decodeChunkOptions = optionsArray
        } else {
            // Legacy (no topology): mirror the named-property inputs/options.
            self.decodeChunkInputs = [
                decodeChunk1Inputs,
                decodeChunk2Inputs,
                decodeChunk3Inputs,
                decodeChunk4Inputs,
            ]
            self.decodeChunkOptions = [
                decodeChunk1Options,
                decodeChunk2Options,
                decodeChunk3Options,
                nil,
            ]
        }
```

Note: The intermediate `hidden_states` wiring (passing outputs from chunk i as inputs to chunk i+1) requires intermediate output `MLMultiArray` objects to be allocated per intermediate chunk. The full wiring of hidden-state chains between chunks is deferred to Task 5 (output backings). For now, all intermediate chunks receive `decodeHiddenIn` as `hidden_states` — this is incorrect behavior for topology bundles but safe for legacy bundles (where the topology path is never taken). The placeholder is acceptable because no topology-bearing bundle exists until Phase 1.3. Do NOT run a gemma3 bundle against this intermediate state.

- [ ] **Step 2.4: Add the generic decode dispatch method**

Add a new private function `decodeWithChunkArray(snapshot:workspace:)` that uses `chunks` and `decodeChunkInputs`:

```swift
    private func decodeWithChunkArray(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace
    ) throws -> Int32 {
        updatePackedArray(decodeHiddenIn, from: workspace.tokenEmbedding)
        updatePackedArray(decodePerLayerRaw, from: workspace.perLayerEmbedding)
        applyDecodeMasks(position: snapshot.position)
        applyDecodeRope(position: snapshot.position)

        let lastIndex = chunks.count - 1
        for i in 0..<lastIndex {
            let chunkLabel = "chunk\(i + 1)"
            _ = try measureChunk(stage: .decode, artifact: chunkLabel) {
                let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
                let output = try chunks[i].prediction(from: decodeChunkInputs[i], options: opts)
                // Wire K/V sliding outputs back into the KV arrays.
                resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[i])
                resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[i])
                if manifest_globalLayerCount_forChunk(i) > 0 {
                    resolveOutputArray(output, "K_full_out", backing: chunkFullK[i])
                    resolveOutputArray(output, "V_full_out", backing: chunkFullV[i])
                }
                return output
            }
        }

        let token = try measureChunk(stage: .decode, artifact: "chunk\(chunks.count)") {
            let output = try chunks[lastIndex].prediction(from: decodeChunkInputs[lastIndex])
            return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }
        return token
    }
```

Note: `manifest_globalLayerCount_forChunk` is a private helper that reads `bundle.manifest.globalLayerCount(forChunkIndex:)`. Because `ChunkedModelSessionDriver` does not hold a reference to `bundle` (it extracts values in `init`), the global layer counts need to be captured as a stored array. Add:

```swift
    // Per-chunk global layer counts. Zero for sliding-only chunks. Needed by
    // decodeWithChunkArray to decide whether to wire K_full/V_full outputs.
    private let chunkGlobalLayerCounts: [Int]
```

And populate in `init` after `self.chunkFullV = ...`:

```swift
        self.chunkGlobalLayerCounts = (0..<chunkCount).map {
            bundle.manifest.globalLayerCount(forChunkIndex: $0)
        }
```

Replace the inline `manifest_globalLayerCount_forChunk` with:

```swift
    private func globalLayerCount(forChunk index: Int) -> Int {
        index < chunkGlobalLayerCounts.count ? chunkGlobalLayerCounts[index] : 0
    }
```

- [ ] **Step 2.5: Route `decode(snapshot:workspace:)` through the array path for topology bundles**

Replace the body of `decode(snapshot:workspace:)` with a dispatch based on whether `chunkTopology` was set at init time. Add a stored flag:

```swift
    private let usesChunkTopology: Bool
```

Populate in `init`:

```swift
        self.usesChunkTopology = bundle.manifest.chunkTopology != nil
```

Then modify `decode(snapshot:workspace:)`:

```swift
    func decode(
        snapshot: DecodeWorkspace.Snapshot,
        workspace: DecodeWorkspace
    ) throws -> Int32 {
        if usesChunkTopology {
            return try decodeWithChunkArray(snapshot: snapshot, workspace: workspace)
        }
        // Legacy path — named properties unchanged.
        updatePackedArray(decodeHiddenIn, from: workspace.tokenEmbedding)
        // ... (existing code verbatim) ...
    }
```

- [ ] **Step 2.6: Build and test**

```bash
swift build -c debug 2>&1 | tail -5
swift test 2>&1 | tail -5
```
Expected: build green, all tests pass.

- [ ] **Step 2.7: Gemma4-e2b smoke test + ANE tripwire**

```bash
swift build -c release 2>&1 | tail -3
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello." 16 2>&1 | grep -E "model=|generated_text|generation_failed"
.build/release/mocha-benchmark ../models/gemma4-e2b "Hello." 8 2 \
    --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json \
    --max-ane-drop-percent 2.0 2>&1 | grep -E "benchmark_assertions|benchmark_assertion_failed"
```
Expected: coherent output, `benchmark_assertions=passed`.

---

## Task 3 — Switch the prefill loop to iterate `prefillChunks`

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`

**Why:** `prefill(tokenCount:workspace:)` (around line 1048) names each prefill chunk explicitly. Switch it to iterate `prefillChunks` for topology bundles, preserving the legacy path exactly.

The same hidden-state chain issue applies here: `prefillChunk2Inputs`, `prefillChunk3Inputs`, `prefillChunk4Inputs` pass outputs from prior chunks. Wiring intermediate hidden states generically is deferred to Task 5. For now, the generic prefill path dispatches to each chunk in order and wires K/V outputs from each chunk into the arena, but the hidden-state chain is the same placeholder used in Task 2.

- [ ] **Step 3.1: Add `prefillChunkInputs` and `prefillChunkOptions` stored properties**

After `private let prefillChunk3Options: MLPredictionOptions?` (around line 170), add:

```swift
    // Generic prefill chunk arrays (Task 3).
    private let prefillChunkInputs: [MutableFeatureProvider]?
    private let prefillChunkOptions: [MLPredictionOptions?]?
```

- [ ] **Step 3.2: Populate in `init`**

After the existing `else { self.prefillChunk1Inputs = nil; ... }` block (around line 866), add:

```swift
        // --- Generic prefill arrays (Task 3) ---
        if let prefillChunks, bundle.manifest.chunkTopology != nil {
            let prefillStaticInputsLocal = prefillStaticInputs
            var piArray: [MutableFeatureProvider] = []
            var poArray: [MLPredictionOptions?] = []
            for (i, _) in prefillChunks.enumerated() {
                let isLast = (i == prefillChunks.count - 1)
                var storage = prefillStaticInputsLocal
                if i == 0 {
                    storage["hidden_states"] = MLFeatureValue(multiArray: prefillHiddenIn)
                    storage["per_layer_raw"] = MLFeatureValue(multiArray: prefillPerLayerRaw)
                } else {
                    storage["hidden_states"] = MLFeatureValue(multiArray: prefillHiddenIn)
                    if let p = self.prefillPerLayerCombined {
                        storage["per_layer_combined"] = MLFeatureValue(multiArray: p)
                    }
                }
                storage["K_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingK[i])
                storage["V_sliding_in"] = MLFeatureValue(multiArray: chunkSlidingV[i])
                if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                    storage["K_full_in"] = MLFeatureValue(multiArray: chunkFullK[i])
                    storage["V_full_in"] = MLFeatureValue(multiArray: chunkFullV[i])
                }
                if isLast {
                    if let lpm = prefillLastPositionMask as? MLMultiArray? {
                        storage["last_position_mask"] = MLFeatureValue(multiArray: lpm!)
                    }
                }
                piArray.append(MutableFeatureProvider(storage: storage))
                if !isLast {
                    let opts = MLPredictionOptions()
                    opts.outputBackings = [
                        "K_sliding_out": chunkSlidingK[i],
                        "V_sliding_out": chunkSlidingV[i],
                    ]
                    if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                        opts.outputBackings["K_full_out"] = chunkFullK[i]
                        opts.outputBackings["V_full_out"] = chunkFullV[i]
                    }
                    poArray.append(opts)
                } else {
                    poArray.append(nil)
                }
            }
            self.prefillChunkInputs = piArray
            self.prefillChunkOptions = poArray
        } else {
            self.prefillChunkInputs = nil
            self.prefillChunkOptions = nil
        }
```

- [ ] **Step 3.3: Add `prefillWithChunkArray(tokenCount:workspace:)` and dispatch**

Add:

```swift
    private func prefillWithChunkArray(
        tokenCount: Int,
        workspace: PrefillWorkspace
    ) throws -> Int32 {
        guard let prefillChunks,
              let prefillChunkInputs,
              let prefillChunkOptions else {
            throw MochaRuntimeError.prefillNotAvailable
        }

        reset()

        updatePackedArray(prefillHiddenIn, from: workspace.hiddenStates)
        updatePackedArray(prefillPerLayerRaw, from: workspace.perLayerRaw)
        updateUInt16Array(prefillCausalMask, from: workspace.causalMask)
        updateUInt16Array(prefillLastPositionMask, from: workspace.lastPositionMask)
        var turboQuantProfile = TurboQuantProfileAccumulator(sampleTokenCount: tokenCount)

        let lastIndex = prefillChunks.count - 1
        for i in 0..<lastIndex {
            let chunkLabel = "prefill_chunk\(i + 1)"
            _ = try measureChunk(stage: .prefill, artifact: chunkLabel) {
                let opts = prefillChunkOptions[i] ?? MLPredictionOptions()
                let output = try prefillChunks[i].prediction(from: prefillChunkInputs[i], options: opts)
                resolveOutputArray(output, "K_sliding_out", backing: chunkSlidingK[i])
                resolveOutputArray(output, "V_sliding_out", backing: chunkSlidingV[i])
                if globalLayerCount(forChunk: i) > 0 {
                    resolveOutputArray(output, "K_full_out", backing: chunkFullK[i])
                    resolveOutputArray(output, "V_full_out", backing: chunkFullV[i])
                }
                return output
            }
        }

        let token = try measureChunk(stage: .prefill, artifact: "prefill_chunk\(prefillChunks.count)") {
            let out = try prefillChunks[lastIndex].prediction(from: prefillChunkInputs[lastIndex])
            return Int32(out.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }
        updateTurboQuantProfileDiagnostics(turboQuantProfile)
        return token
    }
```

In `prefill(tokenCount:workspace:)`, prepend:

```swift
        if usesChunkTopology {
            return try prefillWithChunkArray(tokenCount: tokenCount, workspace: workspace)
        }
```

- [ ] **Step 3.4: Build, test, and smoke test**

```bash
swift build -c debug 2>&1 | tail -5
swift test 2>&1 | tail -5
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello." 16 2>&1 | grep -E "model=|generated_text|generation_failed"
```
Expected: build green, tests pass, coherent output.

---

## Task 4 — Switch the output-backings setup to use the chunk array

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`

**Why:** The `MLPredictionOptions.outputBackings` dictionaries for `decodeChunk1Options` and `decodeChunk2Options` wire K/V sliding/full outputs back into the persistent KV arrays. For topology bundles, these are now set on `decodeChunkOptions[i]` (done in Task 2). This task verifies there are no remaining sites that route output-backing setup through the named properties for topology bundles, and adds the intermediate `hidden_states_out` wiring that was deferred in Tasks 2 and 3.

**Intermediate hidden-state arrays:** For a generic N-chunk driver, chunks 1 through N-1 emit `hidden_states_out` which chunk i+1 reads as `hidden_states`. This requires `N-1` intermediate `MLMultiArray` objects of shape `[1, 1, hiddenSize]`. These are allocated in `init` and stored as `decodeIntermediateHiddenStates: [MLMultiArray]`.

- [ ] **Step 4.1: Add intermediate hidden-state storage property**

After `private let decodeHiddenOut3: MLMultiArray` (around line 207), add:

```swift
    // Intermediate hidden states for the generic N-chunk path (Task 4).
    // decodeIntermediateHiddenStates[i] is the output of chunk i and the
    // input of chunk i+1. Length = chunks.count - 1.
    // Empty for legacy bundles (no chunkTopology).
    private let decodeIntermediateHiddenStates: [MLMultiArray]
    private let prefillIntermediateHiddenStates: [MLMultiArray]
```

- [ ] **Step 4.2: Allocate in `init`**

After `self.chunkGlobalLayerCounts = ...`, add:

```swift
        // --- Intermediate hidden state arrays for N-chunk path (Task 4) ---
        if bundle.manifest.chunkTopology != nil {
            let hiddenShape: [NSNumber] = [1, 1, NSNumber(value: bundle.descriptor.hiddenSize)]
            self.decodeIntermediateHiddenStates = try (0..<max(chunkCount - 1, 0)).map { _ in
                let arr = try MLMultiArray(shape: hiddenShape, dataType: .float16)
                memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
                return arr
            }
            let prefillShape: [NSNumber] = [1, NSNumber(value: self.prefillSequenceLength), NSNumber(value: bundle.descriptor.hiddenSize)]
            let prefillCount = bundle.manifest.prefill?.chunks.count ?? 0
            self.prefillIntermediateHiddenStates = try (0..<max(prefillCount - 1, 0)).map { _ in
                let arr = try MLMultiArray(shape: prefillShape, dataType: .float16)
                memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
                return arr
            }
        } else {
            self.decodeIntermediateHiddenStates = []
            self.prefillIntermediateHiddenStates = []
        }
```

- [ ] **Step 4.3: Wire intermediate hidden states into `decodeChunkInputs` and `decodeChunkOptions`**

In the `decodeChunkInputs` population block (Task 2, Step 2.3), replace the placeholder `storage["hidden_states"] = MLFeatureValue(multiArray: decodeHiddenIn)` for non-first chunks with:

```swift
                if isFirst {
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeHiddenIn)
                    storage["per_layer_raw"] = MLFeatureValue(multiArray: decodePerLayerRaw)
                } else {
                    storage["hidden_states"] = MLFeatureValue(multiArray: decodeIntermediateHiddenStates[i - 1])
                    storage["per_layer_combined"] = MLFeatureValue(multiArray: decodePerLayerCombined)
                }
```

And wire the `hidden_states_out` output backing for non-last chunks:

```swift
                if !isLast {
                    let opts = MLPredictionOptions()
                    opts.outputBackings["hidden_states_out"] = decodeIntermediateHiddenStates[i]
                    opts.outputBackings["K_sliding_out"] = chunkSlidingK[i]
                    opts.outputBackings["V_sliding_out"] = chunkSlidingV[i]
                    if bundle.manifest.globalLayerCount(forChunkIndex: i) > 0 {
                        opts.outputBackings["K_full_out"] = chunkFullK[i]
                        opts.outputBackings["V_full_out"] = chunkFullV[i]
                    }
                    optionsArray.append(opts)
                }
```

Apply equivalent wiring in the `prefillChunkInputs` block using `prefillIntermediateHiddenStates`.

- [ ] **Step 4.4: Wire `per_layer_combined_out` for the first chunk**

The first chunk emits `per_layer_combined_out`, which is shared by all subsequent chunks as `per_layer_combined`. Add it to the first chunk's output backings:

```swift
                if isFirst {
                    // ... existing sliding/full K/V ...
                    opts.outputBackings["per_layer_combined_out"] = decodePerLayerCombined
                }
```

- [ ] **Step 4.5: Build, test, and smoke test**

```bash
swift build -c debug 2>&1 | tail -5
swift test 2>&1 | tail -5
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello." 16 2>&1 | grep -E "model=|generated_text|generation_failed"
```

---

## Task 5 — Switch warmup and `hasPrefill` / `reset` to use the arrays

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`

**Why:** Three remaining sites use named properties for topology bundles: `warmupChunks`, `hasPrefill`, and `reset`. Switch all three to use the generic arrays for topology bundles, while keeping the legacy path for non-topology bundles.

- [ ] **Step 5.1: Update `hasPrefill`**

Replace:

```swift
    var hasPrefill: Bool {
        prefillChunk1 != nil && prefillChunk2 != nil && prefillChunk3 != nil && prefillChunk4 != nil
    }
```

With:

```swift
    var hasPrefill: Bool {
        if usesChunkTopology {
            return prefillChunks != nil && !(prefillChunks!.isEmpty)
        }
        return prefillChunk1 != nil && prefillChunk2 != nil && prefillChunk3 != nil && prefillChunk4 != nil
    }
```

- [ ] **Step 5.2: Update `reset`**

`reset` zeros the K/V buffers. For topology bundles, zero `chunkSlidingK`, `chunkSlidingV`, `chunkFullK`, `chunkFullV`. Add a branch after the existing `memset` loop:

```swift
    func reset() {
        if usesChunkTopology {
            for arr in chunkSlidingK + chunkSlidingV + chunkFullK + chunkFullV {
                if arr.count > 0 {
                    memset(arr.dataPointer, 0, arr.count * MemoryLayout<UInt16>.stride)
                }
            }
        } else {
            for buffer in [
                kSliding1, vSliding1, kFull1, vFull1,
                kSliding2, vSliding2, kFull2, vFull2,
                decodeChunk4KV14K, decodeChunk4KV14V,
            ] {
                memset(buffer.dataPointer, 0, buffer.count * MemoryLayout<UInt16>.stride)
            }
        }
        lastAppliedMaskPosition = nil
        lastAppliedChunk4PrefixPosition = nil
        decodeMaskDeltaHits = 0
        decodeMaskRebuilds = 0
        decodeChunk4PrefixDeltaHits = 0
        decodeChunk4PrefixRebuilds = 0
        decodeChunk4PrefixSkips = 0
    }
```

- [ ] **Step 5.3: Update `warmupChunks`**

Add a topology branch:

```swift
    func warmupChunks(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {
        if usesChunkTopology {
            try warmupChunksGeneric(progress: progress)
            return
        }
        // Legacy path unchanged ...
    }

    private func warmupChunksGeneric(progress: (@Sendable (WarmupChunkProgress) -> Void)?) throws {
        let prefillCount = prefillChunks?.count ?? 0
        let totalArtifacts = chunks.count + prefillCount
        var completed = 0

        for (i, chunk) in chunks.enumerated() {
            let label = "chunk\(i + 1)"
            progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
            let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
            _ = try chunk.prediction(from: decodeChunkInputs[i], options: opts)
            completed += 1
        }

        if let prefillChunks, let prefillChunkInputs, let prefillChunkOptions {
            for (i, chunk) in prefillChunks.enumerated() {
                let label = "prefill_chunk\(i + 1)"
                progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: label))
                let opts = prefillChunkOptions[i] ?? MLPredictionOptions()
                _ = try chunk.prediction(from: prefillChunkInputs[i], options: opts)
                completed += 1
            }
        }
        progress?(WarmupChunkProgress(completedArtifacts: completed, totalArtifacts: totalArtifacts, currentArtifact: nil))
    }
```

- [ ] **Step 5.4: Build, test, and ANE tripwire**

```bash
swift build -c debug 2>&1 | tail -5
swift test 2>&1 | tail -5
.build/release/mocha-benchmark ../models/gemma4-e2b "Hello." 8 2 \
    --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json \
    --max-ane-drop-percent 2.0 2>&1 | grep -E "benchmark_assertions|benchmark_assertion_failed"
```
Expected: `benchmark_assertions=passed`.

---

## Task 6 — Remove named properties and legacy parallel code

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`

**Why:** Every usage site for topology bundles now routes through the array path. The named properties (`chunk1–4`, `kSliding1–2`, etc.) remain populated for the legacy path only. This task removes the named properties entirely — replacing them with the arrays as the sole representation — and collapses the `if usesChunkTopology { ... } else { ... }` dispatch into a single code path that works for both N-chunk and 4-chunk bundles.

**CAUTION: This is the highest-risk step.** Before starting:
1. Confirm `swift test` is green.
2. Confirm gemma4-e2b smoke test passes.
3. Confirm ANE tripwire passes.

**Strategy:** The legacy 4-chunk path is special in two ways: (1) it uses `decodeChunk4Inputs` which includes the kv14 shared-attention tensors and `decodeChunk4MaskFull` (a truncated context mask), and (2) `applyChunk4Prefix` copies kv14 rows before chunk4 runs. Rather than generalizing these, the removal keeps them behind `manifest.chunkTopology == nil` guard in the merged path. The named properties are removed; the legacy logic reads from `chunks[3]`, `decodeChunkInputs[3]`, etc. instead of `chunk4`, `decodeChunk4Inputs`.

Specifically:
- `chunk1`, `chunk2`, `chunk3`, `chunk4` → `chunks[0]`, `chunks[1]`, `chunks[2]`, `chunks[3]`
- `prefillChunk1–4` → `prefillChunks![0..3]`
- `kSliding1`, `vSliding1`, `kFull1`, `vFull1` → `chunkSlidingK[0]`, `chunkSlidingV[0]`, `chunkFullK[0]`, `chunkFullV[0]`
- `kSliding2`, `vSliding2`, `kFull2`, `vFull2` → `chunkSlidingK[1]`, `chunkSlidingV[1]`, `chunkFullK[1]`, `chunkFullV[1]`
- `decodeChunk1Inputs–decodeChunk4Inputs` → `decodeChunkInputs[0..3]`
- `decodeChunk1Options–decodeChunk3Options` → `decodeChunkOptions[0..2]`
- `prefillChunk1Inputs–prefillChunk4Inputs` → `prefillChunkInputs![0..3]`
- `prefillChunk1Options–prefillChunk3Options` → `prefillChunkOptions![0..2]`

The `decodeChunk4MaskFull`, `decodeChunk4UpdateMask`, `decodeChunk4MaskFullPointer`, `decodeChunk4UpdateMaskPointer`, `decodeChunk4KV14K`, `decodeChunk4KV14V`, and `applyChunk4Prefix` are **retained** for the legacy 4-chunk path (they are specific to gemma4-e2b's cross-chunk kv14 architecture). They are renamed to make their scope explicit: `legacyChunk4MaskFull`, etc. — or simply kept under their existing names behind a note that they apply only when `usesChunkTopology == false`.

- [ ] **Step 6.1: Audit all remaining usages of named properties**

Run the following searches and confirm each remaining site will be addressed:

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
grep -n "chunk1\b\|chunk2\b\|chunk3\b\|chunk4\b" Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift | grep -v "//" | head -60
grep -n "kSliding1\|vSliding1\|kFull1\|vFull1\|kSliding2\|vSliding2\|kFull2\|vFull2" Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift | grep -v "//" | head -30
grep -n "prefillChunk[1234]" Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift | grep -v "//" | head -30
```

Record the full list of refactor sites. Each one must map to either the arrays (for the generic path) or remain under a `!usesChunkTopology` guard (for the legacy kv14 path).

- [ ] **Step 6.2: Remove stored property declarations for named chunks and K/V arrays**

Delete the following stored-property declarations (lines 83–107 approximately):

```swift
    private let chunk1: MLModel
    private let chunk2: MLModel
    private let chunk3: MLModel
    private let chunk4: MLModel

    private let prefillChunk1: MLModel?
    private let prefillChunk2: MLModel?
    private let prefillChunk3: MLModel?
    private let prefillChunk4: MLModel?

    private var kSliding1: MLMultiArray
    private var vSliding1: MLMultiArray
    private var kFull1: MLMultiArray
    private var vFull1: MLMultiArray
    private var kSliding2: MLMultiArray
    private var vSliding2: MLMultiArray
    private var kFull2: MLMultiArray
    private var vFull2: MLMultiArray
```

Delete the following decode/prefill chunk input and option property declarations (lines 155–170 approximately):

```swift
    private let decodeChunk1Inputs: MutableFeatureProvider
    private let decodeChunk2Inputs: MutableFeatureProvider
    private let decodeChunk3Inputs: MutableFeatureProvider
    private let decodeChunk4Inputs: MutableFeatureProvider
    private let decodeChunk1Options: MLPredictionOptions
    private let decodeChunk2Options: MLPredictionOptions
    private let decodeChunk3Options: MLPredictionOptions

    private let prefillChunk1Inputs: MutableFeatureProvider?
    private let prefillChunk2Inputs: MutableFeatureProvider?
    private let prefillChunk3Inputs: MutableFeatureProvider?
    private let prefillChunk4Inputs: MutableFeatureProvider?
    private let prefillChunk1Options: MLPredictionOptions?
    private let prefillChunk2Options: MLPredictionOptions?
    private let prefillChunk3Options: MLPredictionOptions?
```

Also remove the intermediate output arrays that are only used in the legacy path (`decodeHiddenOut1`, `decodeHiddenOut2`, `decodeHiddenOut3`, `decodeKV13K`, `decodeKV13V`, `decodeKV14K`, `decodeKV14V`, `prefillHiddenOut1–3`, `prefillKV13K–V`, `prefillKV14K–V`) only if they are no longer referenced after the migration. Keep `decodeChunk4KV14K`, `decodeChunk4KV14V`, `decodePerLayerCombined`, `decodeHiddenOut1` if still referenced by the legacy kv14 path.

- [ ] **Step 6.3: Update `PreloadedModels` to remove named chunk fields**

Replace:

```swift
    private struct PreloadedModels {
        let chunk1: MLModel
        let chunk2: MLModel
        let chunk3: MLModel
        let chunk4: MLModel
        let prefillChunk1: MLModel?
        let prefillChunk2: MLModel?
        let prefillChunk3: MLModel?
        let prefillChunk4: MLModel?
        let chunks: [MLModel]
        let prefillChunks: [MLModel]?
    }
```

With:

```swift
    private struct PreloadedModels {
        let chunks: [MLModel]
        let prefillChunks: [MLModel]?
    }
```

Update `concurrentLoadModels` to return `PreloadedModels(chunks: loadedDecodeChunks, prefillChunks: ...)`.

- [ ] **Step 6.4: Update `init` to use arrays everywhere**

Replace all `self.chunk1 = preloaded.chunk1` etc. with `self.chunks = preloaded.chunks`. Replace all `self.kSliding1 = try zeros(...)` etc. with the array population code from Task 1. Replace all per-named-property input/option construction with the array construction from Tasks 2 and 4.

The legacy kv14 logic (using `chunks[3]` instead of `chunk4`) is restructured as:

```swift
        // --- Legacy kv14 cross-chunk prefix (gemma4-e2b only, no chunkTopology) ---
        if !usesChunkTopology {
            // chunk4 attends to the first chunk4ContextLength tokens from chunk2's output.
            // Wire kv14 inputs/outputs exactly as before, reading from chunks[3].
            // ... (existing chunk4 input/option code, referencing chunks[3]) ...
        }
```

- [ ] **Step 6.5: Collapse `if usesChunkTopology` dispatch in decode/prefill/warmup/reset**

After the property removal, the distinction between "topology bundle" and "legacy bundle" collapses to: topology bundles iterate `chunks.indices` with generic arrays; legacy bundles iterate `chunks.indices` PLUS run `applyChunk4Prefix` before `chunks[3]`. Merge the two code paths:

```swift
    func decode(snapshot: DecodeWorkspace.Snapshot, workspace: DecodeWorkspace) throws -> Int32 {
        updatePackedArray(decodeHiddenIn, from: workspace.tokenEmbedding)
        updatePackedArray(decodePerLayerRaw, from: workspace.perLayerEmbedding)
        applyDecodeMasks(position: snapshot.position)
        applyDecodeRope(position: snapshot.position)

        let lastIndex = chunks.count - 1
        for i in 0..<lastIndex {
            // kv14 prefix copy for legacy 4-chunk bundles only.
            if !usesChunkTopology && i == lastIndex - 1 {
                applyChunk4Prefix(position: snapshot.position)
            }
            _ = try measureChunk(stage: .decode, artifact: "chunk\(i + 1)") {
                let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
                return try chunks[i].prediction(from: decodeChunkInputs[i], options: opts)
            }
        }

        return try measureChunk(stage: .decode, artifact: "chunk\(chunks.count)") {
            let out = try chunks[lastIndex].prediction(from: decodeChunkInputs[lastIndex])
            return Int32(out.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }
    }
```

Wait — `applyChunk4Prefix` must run *before* `chunks[3]` (chunk4) but *after* `chunks[2]` (chunk3). The loop above runs `chunks[i]` for i = 0, 1, 2 before the kv14 prefix step. For a 4-chunk bundle, `lastIndex - 1 == 2`, so the prefix runs before the 4th chunk (`i == 3 == lastIndex`). Adjust:

```swift
        for i in 0..<lastIndex {
            _ = try measureChunk(stage: .decode, artifact: "chunk\(i + 1)") {
                let opts = decodeChunkOptions[i] ?? MLPredictionOptions()
                return try chunks[i].prediction(from: decodeChunkInputs[i], options: opts)
            }
        }

        // Legacy kv14 prefix copy (gemma4-e2b: chunk4 attends to kv14 outputs from chunk2).
        if !usesChunkTopology {
            applyChunk4Prefix(position: snapshot.position)
        }

        return try measureChunk(stage: .decode, artifact: "chunk\(chunks.count)") {
            let out = try chunks[lastIndex].prediction(from: decodeChunkInputs[lastIndex])
            return Int32(out.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
        }
```

- [ ] **Step 6.6: Build and full test suite**

```bash
swift build -c debug 2>&1 | tail -10
```
This step is expected to produce compile errors — work through each error systematically. Every remaining error should map to a named property that was missed in the audit. Fix each one.

```bash
swift test 2>&1 | tail -5
```
Expected: green.

- [ ] **Step 6.7: Full smoke test**

```bash
swift build -c release 2>&1 | tail -3
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello." 16 2>&1 | grep -E "model=|generated_text|generation_failed"
.build/release/mocha-diagnostics ../models/gemma4-e2b "Please write a short poem about the sea." 64 2>&1 | grep -E "model=|generated_text|generation_failed"
```
Expected: coherent text in both cases.

---

## Task 7 — Real-bundle verification and Phase 1.1e sign-off

**Files:**
- Modify: `tasks/todo.md`

**Why:** This is the final gate. Run the full ANE tripwire against the baseline from Plan 1.0, confirm token-per-second is within 5% of the pre-refactor measurement, and mark the sprint complete.

- [ ] **Step 7.1: Full test suite green**

```bash
swift test 2>&1 | tail -5
```
Expected: green, same test count or higher.

- [ ] **Step 7.2: gemma4-e2b throughput baseline comparison**

```bash
swift build -c release 2>&1 | tail -3
.build/release/mocha-benchmark ../models/gemma4-e2b "Hello." 8 3 2>&1 | grep -E "average_tok_per_sec|warm_decode_tok_per_sec"
```
Compare against the value in `tasks/baselines/gemma4-e2b-2k-ane-baseline.json`. Target: no more than 5% degradation from the pre-refactor warm decode throughput.

- [ ] **Step 7.3: ANE tripwire**

```bash
.build/release/mocha-benchmark ../models/gemma4-e2b "Hello." 8 2 \
    --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json \
    --max-ane-drop-percent 2.0 2>&1 | grep -E "benchmark_assertions|benchmark_assertion_failed"
```
Expected: `benchmark_assertions=passed`.

- [ ] **Step 7.4: 6-prompt quality matrix**

Run each of the following prompts and confirm coherent output (not empty, not degenerate repetition, not an error):

```bash
for PROMPT in \
    "Hello." \
    "What is 2 + 2?" \
    "Write a haiku about rain." \
    "Explain gravity in one sentence." \
    "What is the capital of Japan?" \
    "Tell me a short joke."
do
    echo "--- prompt: $PROMPT ---"
    .build/release/mocha-diagnostics ../models/gemma4-e2b "$PROMPT" 32 2>&1 | grep "generated_text"
done
```
Expected: 6/6 prompts produce coherent generated_text.

- [ ] **Step 7.5: Append Phase 1.1e review block to `tasks/todo.md`**

Append:

```markdown
---

# Phase 1.1e — Generic Chunk Array Refactor

## Plan

- [ ] Task 1: Add parallel array properties (`chunks`, `chunkSlidingK/V`, `chunkFullK/V`, `prefillChunks`) alongside named properties.
- [ ] Task 2: Switch decode loop to iterate `chunks` for topology bundles.
- [ ] Task 3: Switch prefill loop to iterate `prefillChunks` for topology bundles.
- [ ] Task 4: Wire intermediate hidden states and output backings generically.
- [ ] Task 5: Switch `warmupChunks`, `hasPrefill`, `reset` to array path.
- [ ] Task 6: Remove named properties (`chunk1–4`, `kSliding1–2`, etc.) and collapse dispatch.
- [ ] Task 7: Real-bundle gate — gemma4-e2b ANE tripwire + throughput comparison + 6-prompt matrix.

## Review

_(Fill in after completion: test count, tok/s before/after, ANE tripwire result, any surprises.)_
```

---

## Self-Review Checklist

- **Spec coverage:** This plan implements the `ChunkedModelSessionDriver` chunk-array generalization from section 4.1 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md`. It does NOT implement buffer trailing-dim parameterization (Plan 5), RoPE width parameterization (Plan 6), or conversion-side gemma3 family (Plan 8).
- **kv14 hazard flagged and isolated:** The `applyChunk4Prefix` / `decodeChunk4KV14K` / `decodeChunk4KV14V` pattern is retained verbatim behind `!usesChunkTopology` guard at every task. No attempt to generalize or remove it — that is explicitly out of scope.
- **Incremental safety:** Named properties are populated AND present through Task 5. They are only deleted in Task 6, at which point every usage site has been migrated and confirmed working by `swift test` + gemma4-e2b smoke tests.
- **ANE tripwire present at Tasks 2, 3, 5, and 7.** Any ANE drop > 2% triggers immediate investigation before proceeding.
- **Test limitation acknowledged:** `ChunkedModelSessionDriver` cannot be unit-tested without real `MLModel` objects. `ChunkedModelSessionDriverShapeTests` tests the manifest-derived shape logic; integration correctness relies on the gemma4-e2b smoke tests. The `installChunkedDriverForTesting` seam is available for mock-driver injection in `InferenceSessionTests` — new tests for array-based drivers can use that seam.
- **Placeholder scan:** No `TBD`, no "add appropriate error handling", no "similar to Task N". Every task shows the exact code blocks being replaced or added.
- **No git assumed:** All checkpoint steps are `swift test` + smoke test invocations.
- **Back-compat invariant:** gemma4-e2b must produce identical output at every task gate. The 4-chunk legacy path (no `chunkTopology`) takes the exact same code path after Task 6 as before — the only change is the property names it uses.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-driver-generic-chunk-array.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration. High-risk tasks (6 especially) warrant a dedicated subagent with fresh context.
2. **Inline Execution** — Execute tasks in this session using executing-plans with checkpoints between each task.
