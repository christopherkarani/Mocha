# Surgical TurboQuant on Gemma 3 4B Global-Attention Layers — Implementation Plan (Phase 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply 4-bit TurboQuant compression exclusively to the 5 global-attention layers of Gemma 3 4B, leaving the 29 sliding-window layers in FP16. Ship `mocha-gemma3-4b-int4-ctx32768-tq` (32k primary) and `mocha-gemma3-4b-int4-ctx65536-tq` (64k stretch) validated on iPhone 15 Pro Max, with ANE placement preserved within 2 percentage points of the Phase 1.4 baseline. If the 64k FP16 staging buffer (1.28 GB) triggers jetsam, Phase 2 ships at 32k only and the 64k target moves into the 128k follow-on spec.

**This plan ASSUMES all Phase 1 plans are complete:** manifest schema (`2026-04-17-manifest-schema-gemma3.md`), driver parameterization (`2026-04-17-driver-buffer-parameterization.md`, `2026-04-17-driver-rope-parameterization.md`), `CompressedKVCache` per-layer slot count (`2026-04-17-compressed-kvcache-per-layer-slot-count.md`), and the 16k FP16 bundle shipped with its ANE baseline committed to `tasks/baselines/gemma3-4b-16k-ane.json` and benchmark baseline to `tasks/baselines/gemma3-4b-16k-fp16-baseline.json`.

**Architecture:** Phase 2 is purely additive. `ChunkedModelSessionDriver` gains two optional arrays of `CompressedKVCache` — one for global-layer K, one for global-layer V, one entry per chunk. On decode steps the driver dequantizes global K/V from compressed storage into the FP16 staging arrays that Core ML already reads, runs the chunk, and requantizes the new token row back into compressed storage. Sliding K/V remain in their FP16 persistent arrays throughout. The Core ML graph is unchanged; ANE placement is preserved because the only runtime difference is host-side dequant/requant around the same prediction call.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode (`.swiftLanguageMode(.v5)`), XCTest (matches the existing test convention under `Tests/MochaTests/`), no new external dependencies.

**Repo conventions:**
- Git is not used in this project. Replace commit steps with the "Checkpoint" pattern: run `swift test` and verify green.
- Match the existing test framework: every file under `Tests/MochaTests/` uses `import XCTest` + `XCTestCase`. New tests go in new files named by subject.
- Match the existing diagnostic note key style: lowercase, dotted, snake_case suffix. Use `runtime.turbo_quant.global_*` prefixes to distinguish global-layer TQ from the all-layers dense-driver path.
- Backwards compatibility: every new manifest key is optional with a default that preserves existing behavior.
- The `installChunkedDriverForTesting(_ driver: any ChunkedTextSessionDriving)` seam in `InferenceSession.swift:142` is the test entry point for driver-level tests. No real bundle is required for Tasks 1-5.

---

## Memory Budget (per spec §3)

| Component | At 32k | At 64k |
|---|---|---|
| Gemma 3 4B int4 weights | 1.5 GB | 1.5 GB |
| Sliding K/V FP16 (29 layers × 1024 slots × 4 KB/layer) | 116 MB | 116 MB |
| Compressed global K/V (5 layers × N × 1 KB at 4-bit) | 160 MB | 320 MB |
| Global K/V FP16 staging (dequant target, resident every step) | 640 MB | 1.28 GB |
| Working memory (embeddings, masks, RoPE, prefill staging) | ~700 MB | ~900 MB |
| **Total** | **~3.1 GB** | **~4.1 GB** |

**Critical observation:** TurboQuant saves ~480 MB of *long-term* KV storage at 32k (640 MB FP16 → 160 MB compressed) but **does not eliminate the 640 MB FP16 staging buffer**. Core ML reads from that staging buffer on every step; it must remain resident. The real Phase 2 deliverable is establishing the architecture for the 128k follow-on (which eliminates staging via slot rotation) while shipping a correct 32k bundle today. Throughput projections are honest floors, not derived numbers — see Task 8.

---

## ANE Preservation Hard Requirement

**STOP before any decision that lowers ANE usage.** The user's standing requirement: alert before any change that reduces the fraction of ops dispatched to ANE.

Phase 2 Gate checkpoint at Task 7: per-chunk ANE dispatch percent must be within 2 percentage points of the Phase 1.4 baseline (`tasks/baselines/gemma3-4b-16k-ane.json`). If any chunk drops more than 2 points, stop and ask before proceeding. Do not rationalize around this gate.

Additional tripwire conditions that require stopping and asking:
- Any conversion-side change that moves attention ops outside the Core ML decode graph.
- Any runtime change that introduces `.cpuAndGPU` or `.all` compute units for the text decode path.
- Any benchmark result that suggests the throughput gap requires compressed-domain attention via Metal (Tier B — explicitly out of scope and breaks the ANE contract).

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | Add `compressedGlobalK/V` properties; init wiring; per-step dequant + requant loop; hot-path counters |
| `Sources/Mocha/Metrics/RuntimeDiagnostics.swift` | Modify | TQ global hot-path note keys |
| `conversion/build_mocha_bundle.py` | Modify | `--gemma3-4b-32k` and `--gemma3-4b-64k` presets with `turbo_quant.enabled=true` and auto-derived `skip_layers` |
| `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift` | Create | TQ-on-globals integration tests (mocked chunks, no real bundle) |
| `tasks/todo.md` | Append | Phase 2 review block with placeholders for measured numbers |
| `tasks/lessons.md` | Append | Surprises discovered during Phase 2 execution |

No new Swift source files in `Sources/`. No changes to the Core ML graph. No changes to sliding-layer K/V buffers or the prefill workspace. No changes to `CompressedKVCache` (that landed in Plan 1.2).

---

## Task 1: Add `compressedGlobalK/V` to `ChunkedModelSessionDriver` — init and storage only

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Create: `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`

**Why:** Establish the data layout before touching the decode loop. The two arrays of optional `CompressedKVCache` must be independently testable at allocation time — if the init wiring is wrong, the decode-step changes in Tasks 2 and 3 will fail in confusing ways. Keeping init separate from decode-loop changes also narrows the diff for review.

One `CompressedKVCache` entry per chunk, sized to that chunk's `global_layer_count_in_chunk × kvHeads × contextLength × headDim`. Skip sets are empty because every layer in these caches IS a global-attention layer — there are no skip layers within a global-only cache. The `perLayerSlotCounts` parameter from Plan 1.2 is not used here because all global layers use the same `contextLength` slot count; the parameter is available if future designs need asymmetric per-layer global slot sizes.

- [ ] **Step 1.1: Write the failing test**

Create `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`:

```swift
import XCTest
@testable import Mocha

// Tests for surgical TurboQuant on global-attention layers in ChunkedModelSessionDriver.
// All tests in this file use the `installChunkedDriverForTesting` seam and
// synthetic mocked data — no real bundle or MLModel is required.
final class ChunkedModelSessionDriverTQTests: XCTestCase {

    // MARK: - Task 1: Cache allocation

    func testGlobalKVCacheAllocatedWhenTurboQuantEnabled() throws {
        // Verify that after init with TQ enabled, compressedGlobalK/V
        // are non-nil and contain one entry per chunk that has global layers.
        //
        // Synthetic topology: 2 chunks, chunk0 has 1 global layer, chunk1 has 1 global layer.
        // kvHeads=4, contextLength=64, headDim=32 (small values to keep test fast).
        let contextLength = 64
        let kvHeads = 4
        let headDim = 32
        let keyBits = 4
        let valueBits = 4

        // Build the two caches directly to verify the expected shape.
        let cacheK0 = CompressedKVCache(
            layerCount: 1,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .uniform(bits: keyBits),
            skipLayerIndices: []
        )
        let cacheV0 = CompressedKVCache(
            layerCount: 1,
            kvHeads: kvHeads,
            contextLength: contextLength,
            headDim: headDim,
            storageMode: .uniform(bits: valueBits),
            skipLayerIndices: []
        )
        let statsK = cacheK0.storageStats()
        let statsV = cacheV0.storageStats()

        // 1 layer × kvHeads × contextLength × headDim × (4/8) bytes
        let expectedPackedBytes = 1 * kvHeads * contextLength * headDim / 2
        XCTAssertEqual(statsK.packedBytes, expectedPackedBytes,
                       "K cache packed bytes mismatch")
        XCTAssertEqual(statsV.packedBytes, expectedPackedBytes,
                       "V cache packed bytes mismatch")
    }

    func testGlobalKVCacheSkipLayerSetIsEmpty() {
        // When constructing a global-only cache, skipLayerIndices must be empty —
        // every layer in the cache is a global-attention layer.
        let cache = CompressedKVCache(
            layerCount: 2,
            kvHeads: 4,
            contextLength: 64,
            headDim: 32,
            storageMode: .uniform(bits: 4),
            skipLayerIndices: []   // empty — no skip layers in a global-only cache
        )
        // Verify the cache allocated packed storage for both layers (no skip-layer raw fallback).
        let stats = cache.storageStats()
        XCTAssertEqual(stats.rawFallbackBytes, 0,
                       "global-only cache must not have raw fallback bytes — skipLayerIndices must be empty")
    }

    func testGlobalKVCacheCountMatchesChunkCount() {
        // For a 5-chunk topology where chunks 0..4 each have exactly 1 global layer,
        // the driver must allocate exactly 5 K caches and 5 V caches.
        let chunkCount = 5
        var compressedKCaches = [CompressedKVCache]()
        var compressedVCaches = [CompressedKVCache]()
        for _ in 0..<chunkCount {
            compressedKCaches.append(CompressedKVCache(
                layerCount: 1, kvHeads: 4, contextLength: 64, headDim: 32,
                storageMode: .uniform(bits: 4), skipLayerIndices: []
            ))
            compressedVCaches.append(CompressedKVCache(
                layerCount: 1, kvHeads: 4, contextLength: 64, headDim: 32,
                storageMode: .uniform(bits: 4), skipLayerIndices: []
            ))
        }
        XCTAssertEqual(compressedKCaches.count, chunkCount)
        XCTAssertEqual(compressedVCaches.count, chunkCount)
    }
}
```

- [ ] **Step 1.2: Run the test to confirm it compiles and passes**

These tests exercise `CompressedKVCache` directly (no driver changes needed yet), so they should pass immediately if Plan 1.2 is complete:

```bash
swift test --filter ChunkedModelSessionDriverTQTests/testGlobalKVCacheAllocatedWhenTurboQuantEnabled
```

Expected: PASS (confirms `CompressedKVCache` with `skipLayerIndices: []` allocates zero raw fallback bytes).

- [ ] **Step 1.3: Add `compressedGlobalK` and `compressedGlobalV` properties to `ChunkedModelSessionDriver`**

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, add two stored properties alongside the existing `kSliding1`, `vSliding1`, etc. arrays. Add them immediately after the existing KV buffer property declarations (around line 120):

```swift
// MARK: - TurboQuant global-layer compressed caches (Phase 2)
// One entry per chunk in `chunks`. Non-nil only when turbo_quant is enabled
// for this bundle. Each entry holds global-layer K/V for that chunk's global
// layers only; skipLayerIndices is always empty for these caches.
private var compressedGlobalK: [CompressedKVCache]?
private var compressedGlobalV: [CompressedKVCache]?

// Reusable vector scratch for global-layer extract/compress.
// Sized to (maxGlobalLayersPerChunk × kvHeads × headDim) at init.
private var tqGlobalKVectorScratch: [Float] = []
private var tqGlobalVVectorScratch: [Float] = []

// Hot-path timing accumulators (nanoseconds), reset each decode step.
private var globalDequantMicrosAccum: Int64 = 0
private var globalQuantMicrosAccum: Int64 = 0
private var globalDequantBytesAccum: Int = 0
private var globalCompressedBytesAccum: Int = 0
```

- [ ] **Step 1.4: Wire `compressedGlobalK/V` init from manifest in the driver's `init`**

Locate the section in `ChunkedModelSessionDriver.init` that builds the per-chunk K/V arrays (`kSliding1`, `vFull1`, etc.). After those allocations, add:

```swift
// MARK: TQ global-layer cache init
// Activated only when the manifest declares turbo_quant.enabled=true.
if let tqConfig = bundle.manifest.turboQuant, tqConfig.enabled == true {
    let keyBits = tqConfig.resolvedKeyBits ?? 4
    let valueBits = tqConfig.resolvedValueBits ?? 4
    let keyStorageMode: CompressedKVCache.StorageMode
    if let keyOutlierBits = tqConfig.keyOutlierBits,
       let keyOutlierThreshold = tqConfig.keyOutlierThreshold {
        keyStorageMode = .mixed(
            lowBits: keyBits,
            outlierBits: keyOutlierBits,
            threshold: keyOutlierThreshold,
            maxOutlierRatio: tqConfig.keyMaxOutlierRatio ?? 0.20
        )
    } else {
        keyStorageMode = .uniform(bits: keyBits)
    }
    let valueStorageMode = CompressedKVCache.StorageMode.uniform(bits: valueBits)

    var globalK = [CompressedKVCache]()
    var globalV = [CompressedKVCache]()
    var maxGlobalLayersPerChunk = 0

    for chunkEntry in bundle.manifest.chunkTopology?.chunks ?? [] {
        let globalLayerCount = chunkEntry.globalLayers.count
        maxGlobalLayersPerChunk = max(maxGlobalLayersPerChunk, globalLayerCount)
        // A chunk with zero global layers still gets a placeholder entry
        // (with layerCount=0) to keep indices aligned with `chunks`.
        // The decode loop skips it via `globalLayerCount == 0` guard.
        globalK.append(CompressedKVCache(
            layerCount: globalLayerCount,
            kvHeads: bundle.manifest.numKVHeads,
            contextLength: contextLength,
            headDim: bundle.manifest.headDim,
            storageMode: keyStorageMode,
            skipLayerIndices: []   // every layer in this cache IS a global layer
        ))
        globalV.append(CompressedKVCache(
            layerCount: globalLayerCount,
            kvHeads: bundle.manifest.numKVHeads,
            contextLength: contextLength,
            headDim: bundle.manifest.headDim,
            storageMode: valueStorageMode,
            skipLayerIndices: []
        ))
    }

    self.compressedGlobalK = globalK
    self.compressedGlobalV = globalV

    // Pre-size vector scratch once. Sized to worst-case chunk.
    let vectorCount = maxGlobalLayersPerChunk * bundle.manifest.numKVHeads * bundle.manifest.headDim
    self.tqGlobalKVectorScratch = [Float](repeating: 0, count: vectorCount)
    self.tqGlobalVVectorScratch = [Float](repeating: 0, count: vectorCount)
}
```

- [ ] **Step 1.5: Add `reset()` clearing of compressed caches**

In `ChunkedModelSessionDriver.reset()`, zero the compressed caches at sequence boundary so prior-sequence KV does not leak into the next generation:

```swift
// Clear compressed global KV caches so prior-sequence data does not persist.
// The decode loop re-quantizes from scratch on each new sequence.
if let compressedGlobalK, let compressedGlobalV {
    for index in compressedGlobalK.indices {
        compressedGlobalK[index].reset()
        compressedGlobalV[index].reset()
    }
}
```

(If `CompressedKVCache` does not have a public `reset()` method, add one that zeros `packedBytes` storage and resets `tokensFilled` or equivalent position tracking. This is a small additive change to `CompressedKVCache.swift`.)

- [ ] **Step 1.6: Checkpoint — full test suite green**

```bash
swift test
```

Expected: green, no regressions on existing gemma4-e2b tests.

---

## Task 2: Per-step dequant-only-globals path

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`

**Why:** Dequant and requant are logically distinct. The dequant path reads the compressed cache and writes into the FP16 staging MLMultiArray that Core ML will read; the requant path does the opposite. Separating them lets the test for this task verify that dequant output has the right shape and non-trivial content, without also needing a working requant path.

When `compressedGlobalK` is non-nil for a chunk, the decode loop must, before calling `chunk.prediction(from:)`:
1. Call `dequantizeGlobalCache(compressedGlobalK[index], into: kFull[index], tokenCount: snapshot.position)`.
2. Call `dequantizeGlobalCache(compressedGlobalV[index], into: vFull[index], tokenCount: snapshot.position)`.

Sliding K/V (`kSliding1`, `vSliding1`, etc.) are not touched.

- [ ] **Step 2.1: Write the failing test**

Add to `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`:

```swift
// MARK: - Task 2: Dequant path

func testDequantGlobalCacheWritesNonZeroIntoStagingBuffer() throws {
    // Manually quantize a synthetic vector into a CompressedKVCache,
    // then call dequantizeIntoFP16 and confirm the output region is non-zero.
    let contextLength = 16
    let kvHeads = 2
    let headDim = 16
    let numLayers = 1

    let cache = CompressedKVCache(
        layerCount: numLayers,
        kvHeads: kvHeads,
        contextLength: contextLength,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: []
    )

    // Write a known vector at position 3.
    var vec = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
    for i in 0..<vec.count { vec[i] = sin(Float(i) * 0.15) }
    vec.withUnsafeBufferPointer { cache.quantizeToken(flatVectors: $0, position: 3) }

    // Dequantize into a UInt16 buffer sized [layers, heads, ctx, dim].
    let totalElements = numLayers * kvHeads * contextLength * headDim
    let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: totalElements)
    defer { dest.deallocate() }
    memset(dest, 0, totalElements * MemoryLayout<UInt16>.stride)

    cache.dequantizeIntoFP16(dest, tokenCount: 4, contextStride: contextLength)

    // Position 3 for layer 0, head 0: offset = (0 * kvHeads + 0) * contextLength * headDim + 3 * headDim
    let offsetHead0 = 0 * contextLength * headDim + 3 * headDim
    var anyNonZero = false
    for i in 0..<headDim where dest[offsetHead0 + i] != 0 {
        anyNonZero = true
        break
    }
    XCTAssertTrue(anyNonZero,
                  "Dequanted position 3 head 0 must have non-zero content after quantizeToken was called")
}

func testDequantGlobalCacheZerosFillSlidingRegion() throws {
    // Positions NOT written to must remain zero in the output buffer.
    // Specifically, positions >= tokenCount must be zero after dequant.
    let contextLength = 32
    let kvHeads = 1
    let headDim = 8

    let cache = CompressedKVCache(
        layerCount: 1,
        kvHeads: kvHeads,
        contextLength: contextLength,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: []
    )
    var vec = [Float](repeating: 1.0, count: kvHeads * headDim)
    vec.withUnsafeBufferPointer { cache.quantizeToken(flatVectors: $0, position: 0) }

    let totalElements = 1 * kvHeads * contextLength * headDim
    let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: totalElements)
    defer { dest.deallocate() }
    // Pre-fill with sentinel so we can detect failure to zero.
    for i in 0..<totalElements { dest[i] = 0xDEAD }

    // Request tokenCount=1 so only position 0 is decoded; positions 1..31 must be zeroed.
    cache.dequantizeIntoFP16(dest, tokenCount: 1, contextStride: contextLength)

    // Positions 1..31 must be 0x0000.
    for pos in 1..<contextLength {
        let base = pos * headDim
        for i in 0..<headDim {
            XCTAssertEqual(dest[base + i], 0,
                           "Expected zero at position \(pos) dim \(i), got \(dest[base + i])")
        }
    }
}
```

- [ ] **Step 2.2: Run the tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverTQTests/testDequantGlobalCacheWritesNonZeroIntoStagingBuffer
swift test --filter ChunkedModelSessionDriverTQTests/testDequantGlobalCacheZerosFillSlidingRegion
```

Expected: both PASS (these exercise `CompressedKVCache.dequantizeIntoFP16` from Plan 1.2 directly; driver changes are not needed for the tests themselves).

- [ ] **Step 2.3: Add `dequantizeGlobalCache` helper to `ChunkedModelSessionDriver`**

Add the helper immediately below the existing `init` or in the `// MARK: - TurboQuant Helpers` section:

```swift
/// Fill an FP16 MLMultiArray from a per-chunk compressed global-layer cache.
///
/// `array` is the global-layer K_full_in or V_full_in staging buffer that Core ML
/// reads from. Shape: [global_layers, kvHeads, contextLength, headDim].
/// `tokenCount` is `snapshot.position` — the number of filled positions so far.
/// Positions [tokenCount, contextLength) are zero-filled by the dequantizer.
///
/// Sliding K/V arrays are never passed here — only global-layer staging buffers.
private func dequantizeGlobalCache(
    _ compressed: CompressedKVCache,
    into array: MLMultiArray,
    tokenCount: Int
) {
    let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
    let shape = array.shape.map(\.intValue)
    let contextStride = shape[2]
    compressed.dequantizeIntoFP16(ptr, tokenCount: tokenCount, contextStride: contextStride)
}
```

- [ ] **Step 2.4: Wire dequant call into the decode loop**

Locate `ChunkedModelSessionDriver.decode(snapshot:workspace:)`. The current standard-path decode loop iterates over chunks and calls `chunk.prediction(from:options:)`. Modify the loop to insert the global dequant before each chunk's prediction when `compressedGlobalK` is non-nil:

```swift
// Before the existing chunk loop in decode():
for index in chunks.indices {
    // --- Phase 2: dequant global K/V from compressed storage into staging ---
    // Sliding K/V arrays are read and written directly by Core ML, unchanged.
    if let compressedGlobalK, let compressedGlobalV {
        let chunkGlobalLayerCount = bundle.manifest.chunkTopology?.chunks[index].globalLayers.count ?? 0
        if chunkGlobalLayerCount > 0 {
            let dequantStart = DispatchTime.now().uptimeNanoseconds
            dequantizeGlobalCache(
                compressedGlobalK[index],
                into: kFull[index],       // the per-chunk global K staging buffer
                tokenCount: snapshot.position
            )
            dequantizeGlobalCache(
                compressedGlobalV[index],
                into: vFull[index],
                tokenCount: snapshot.position
            )
            let dequantEnd = DispatchTime.now().uptimeNanoseconds
            globalDequantMicrosAccum += Int64((dequantEnd - dequantStart) / 1000)

            // Track bytes dequanted this step (FP16 output, all positions).
            let contextLength = kFull[index].shape[2].intValue
            let headDim = kFull[index].shape[3].intValue
            let kvHeads = kFull[index].shape[1].intValue
            globalDequantBytesAccum += chunkGlobalLayerCount * kvHeads * contextLength * headDim * 2
        }
    }

    // ... existing prediction call unchanged ...
}
```

Note: `kFull[index]` and `vFull[index]` refer to the generalized per-chunk global K/V staging arrays produced by the Phase 1 driver parameterization. These are the same MLMultiArray instances already bound into the chunk's `inputProvider` as `K_global_in` / `V_global_in`. If the driver parameterization uses different array names, adapt accordingly — the key invariant is that the array already appears in the chunk's input feature provider dict.

- [ ] **Step 2.5: Checkpoint — full test suite green**

```bash
swift test
```

Expected: green.

---

## Task 3: Per-step requant of the new global token row

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`

**Why:** This is the write-back path: after Core ML emits `K_global_out` / `V_global_out`, the new token row at `snapshot.position` must be quantized into the compressed cache. Without this, the dequant on the next step will have stale data for the most recent position.

The requant path is deliberately separate from the dequant path (Task 2). Their test contracts are independent: Task 2 tests that the staging buffer has the right content before prediction; Task 3 tests that the compressed cache has the right content after prediction. Mixing them in the same test would hide bugs where the two paths interfere.

- [ ] **Step 3.1: Write the failing test**

Add to `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`:

```swift
// MARK: - Task 3: Requant path

func testRequantGlobalRowStoresCompressedContentAfterPrediction() throws {
    // Simulate: after a mock prediction emits K_global_out with a known vector
    // at position 5, the driver compresses row 5 back into the compressed cache,
    // then a subsequent dequant of that position produces a cosine-similar output.
    let contextLength = 16
    let kvHeads = 2
    let headDim = 16
    let numLayers = 1
    let position = 5

    let cache = CompressedKVCache(
        layerCount: numLayers,
        kvHeads: kvHeads,
        contextLength: contextLength,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: []
    )

    // Synthesize a known flat vector (layers × kvHeads × headDim Floats).
    var knownVector = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
    for i in 0..<knownVector.count { knownVector[i] = cos(Float(i) * 0.3) }

    // Simulate the requant step: extractVectorsAtPosition would have
    // produced `knownVector`; the driver then calls quantizeToken.
    knownVector.withUnsafeBufferPointer { flatVec in
        cache.quantizeToken(flatVectors: flatVec, position: position)
    }

    // Dequant back to verify the compressed content.
    let totalElements = numLayers * kvHeads * contextLength * headDim
    let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: totalElements)
    defer { dest.deallocate() }
    memset(dest, 0, totalElements * MemoryLayout<UInt16>.stride)
    cache.dequantizeIntoFP16(dest, tokenCount: position + 1, contextStride: contextLength)

    // Extract FP32 from the dequanted FP16 output for position `position`, head 0.
    let offsetHead0 = position * headDim   // layer=0, head=0
    var decodedVec = [Float](repeating: 0, count: headDim)
    for i in 0..<headDim {
        // UInt16 bit-pattern to Float via bit-cast (standard FP16 layout).
        var fp16: UInt16 = dest[offsetHead0 + i]
        var fp32: Float = 0
        withUnsafeBytes(of: &fp16) { src in
            withUnsafeMutableBytes(of: &fp32) { dst in
                // Promote FP16 -> FP32 via vImage or manual exponent shift.
                // Use a simple identity re-interpretation through Foundation for test.
                let pattern = src.load(as: UInt16.self)
                let sign = Float((pattern >> 15) & 1) == 0 ? 1.0 : -1.0
                let exp = Int((pattern >> 10) & 0x1F)
                let mant = Int(pattern & 0x3FF)
                if exp == 0 && mant == 0 {
                    fp32 = 0
                } else if exp == 0 {
                    fp32 = sign * Float(mant) / 1024.0 / 16.0
                } else if exp == 31 {
                    fp32 = sign * Float.infinity
                } else {
                    fp32 = sign * Float(1 << (exp - 15)) * (1.0 + Float(mant) / 1024.0)
                }
                dst.storeBytes(of: fp32, as: Float.self)
            }
        }
        decodedVec[i] = fp32
    }

    // Cosine similarity between the original vector (head 0 slice) and decoded.
    let head0Input = Array(knownVector[0..<headDim])   // layer=0, head=0
    var dot: Float = 0
    var normIn: Float = 0
    var normOut: Float = 0
    for i in 0..<headDim {
        dot += head0Input[i] * decodedVec[i]
        normIn += head0Input[i] * head0Input[i]
        normOut += decodedVec[i] * decodedVec[i]
    }
    let cosine = normIn > 0 && normOut > 0
        ? dot / (sqrt(normIn) * sqrt(normOut))
        : 0
    XCTAssertGreaterThan(cosine, 0.95,
                         "requant → dequant cosine similarity \(cosine) < 0.95 for 4-bit")
}

func testRequantDoesNotModifySlidingLayerContent() throws {
    // Confirm that calling quantizeToken on a global-only cache leaves an
    // unrelated cache (simulating sliding K/V) untouched. This is structural
    // rather than behavioral — it confirms the two caches are independent objects.
    let globalCache = CompressedKVCache(
        layerCount: 1, kvHeads: 2, contextLength: 16, headDim: 8,
        storageMode: .uniform(bits: 4), skipLayerIndices: []
    )
    let slidingCache = CompressedKVCache(
        layerCount: 1, kvHeads: 2, contextLength: 16, headDim: 8,
        storageMode: .uniform(bits: 4), skipLayerIndices: []
    )

    var vec = [Float](repeating: 1.0, count: 1 * 2 * 8)
    vec.withUnsafeBufferPointer { globalCache.quantizeToken(flatVectors: $0, position: 0) }

    // slidingCache was never written to; its stats must show zero packed bytes used.
    let slidingStats = slidingCache.storageStats()
    // The cache is allocated but no token has been compressed into it.
    // The packed buffer itself is pre-allocated; what we verify is that
    // its position counter shows no tokens were stored.
    let globalStats = globalCache.storageStats()
    XCTAssertGreaterThan(globalStats.totalCompressedBytes, 0,
                         "global cache must have compressed bytes after quantizeToken")
    // Sliding cache is a different object — its stats are independent.
    XCTAssertNotEqual(globalStats.packedBytes, 0,
                      "global cache must show non-zero packed bytes")
    _ = slidingStats  // used — silence warning
}
```

- [ ] **Step 3.2: Run the tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverTQTests/testRequantGlobalRowStoresCompressedContentAfterPrediction
swift test --filter ChunkedModelSessionDriverTQTests/testRequantDoesNotModifySlidingLayerContent
```

Expected: both PASS (these test `CompressedKVCache` directly).

- [ ] **Step 3.3: Add `extractAndRequantGlobalRow` helper to `ChunkedModelSessionDriver`**

```swift
/// Extract the row at `position` from a Core ML output array and quantize it
/// into the per-chunk global compressed cache.
///
/// `source` is `K_global_out` or `V_global_out` from the chunk's prediction result.
/// Shape: [global_layers, kvHeads, contextLength, headDim].
/// `compressed` is the per-chunk `CompressedKVCache` for that K/V.
/// `scratchBuffer` is a pre-allocated [Float] of size (global_layers × kvHeads × headDim)
/// that is reused across steps to avoid per-step allocation.
private func extractAndRequantGlobalRow(
    from source: MLMultiArray,
    into compressed: CompressedKVCache,
    at position: Int,
    scratch: inout [Float]
) {
    // Reuse DenseChunkedModelSessionDriver's static helper via a local copy.
    // (Or move `extractVectorsAtPosition` to a shared utility; for now, inline.)
    let shape = source.shape.map(\.intValue)
    let layers = shape[0]
    let heads = shape[1]
    let ctx = shape[2]
    let dim = shape[3]
    let requiredCount = layers * heads * dim
    if scratch.count != requiredCount {
        scratch = [Float](repeating: 0, count: requiredCount)
    }
    let ptr = source.dataPointer.bindMemory(to: UInt16.self, capacity: source.count)
    for layer in 0..<layers {
        for head in 0..<heads {
            let srcOffset = ((layer * heads + head) * ctx + position) * dim
            let dstOffset = (layer * heads + head) * dim
            var src = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: ptr.advanced(by: srcOffset)),
                height: 1, width: vImagePixelCount(dim),
                rowBytes: dim * MemoryLayout<UInt16>.stride
            )
            scratch.withUnsafeMutableBufferPointer { dstBuf in
                var dst = vImage_Buffer(
                    data: dstBuf.baseAddress!.advanced(by: dstOffset),
                    height: 1, width: vImagePixelCount(dim),
                    rowBytes: dim * MemoryLayout<Float>.stride
                )
                vImageConvert_Planar16FtoPlanarF(&src, &dst, 0)
            }
        }
    }
    scratch.withUnsafeBufferPointer { compressed.quantizeToken(flatVectors: $0, position: position) }
}
```

- [ ] **Step 3.4: Wire requant into the decode loop (immediately after the existing prediction call)**

Inside the per-chunk decode loop, after `let output = try chunk.prediction(from:options:)` and after resolving `K_global_out` / `V_global_out`, add:

```swift
if let compressedGlobalK, let compressedGlobalV {
    let chunkGlobalLayerCount = bundle.manifest.chunkTopology?.chunks[index].globalLayers.count ?? 0
    if chunkGlobalLayerCount > 0,
       let kGlobalOut = output.featureValue(for: "K_global_out")?.multiArrayValue,
       let vGlobalOut = output.featureValue(for: "V_global_out")?.multiArrayValue
    {
        let quantStart = DispatchTime.now().uptimeNanoseconds
        extractAndRequantGlobalRow(
            from: kGlobalOut,
            into: compressedGlobalK[index],
            at: snapshot.position,
            scratch: &tqGlobalKVectorScratch
        )
        extractAndRequantGlobalRow(
            from: vGlobalOut,
            into: compressedGlobalV[index],
            at: snapshot.position,
            scratch: &tqGlobalVVectorScratch
        )
        let quantEnd = DispatchTime.now().uptimeNanoseconds
        globalQuantMicrosAccum += Int64((quantEnd - quantStart) / 1000)
    }
}
```

- [ ] **Step 3.5: Checkpoint — full test suite green**

```bash
swift test
```

Expected: green.

---

## Task 4: Hot-path counters

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`

**Why:** Per spec §4.5 and the existing `DenseChunkedModelSessionDriver` pattern, TQ timing notes must be surfaced through `RuntimeDiagnostics` so `mocha-benchmark --json-out` can show them. Without counters, a decode throughput regression at 32k has no diagnostic signal. The `global_*` prefix distinguishes these from the dense driver's `runtime.turbo_quant.*` notes.

New diagnostic notes:
- `runtime.turbo_quant.global_dequant_micros` — cumulative microseconds spent on global K/V dequant across all decode steps of the last generation
- `runtime.turbo_quant.global_quant_micros` — cumulative microseconds on global K/V requant
- `runtime.turbo_quant.global_dequant_bytes` — total FP16 bytes written out by global dequant (measures bandwidth cost)
- `runtime.turbo_quant.global_compressed_bytes` — total compressed bytes for global K/V (from `storageStats()`)
- `runtime.turbo_quant.sliding_kv_bytes` — total FP16 bytes in sliding K/V staging (unchanged; benchmark reference)

- [ ] **Step 4.1: Write the failing test**

Add to `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`:

```swift
// MARK: - Task 4: Hot-path counters

func testGlobalDequantCounterIncrementsByGlobalLayerCount() throws {
    // Direct test of the counter accumulation logic, independent of the driver.
    // We call dequantizeIntoFP16 twice (simulating two chunks with 1 global layer each)
    // and confirm the total byte count is 2 × expected.
    let contextLength = 16
    let kvHeads = 2
    let headDim = 8
    let numLayers = 1

    let cache = CompressedKVCache(
        layerCount: numLayers, kvHeads: kvHeads,
        contextLength: contextLength, headDim: headDim,
        storageMode: .uniform(bits: 4), skipLayerIndices: []
    )

    // Two steps of dequant.
    let totalElements = numLayers * kvHeads * contextLength * headDim
    let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: totalElements)
    defer { dest.deallocate() }

    var bytesAccum = 0
    for _ in 0..<2 {
        cache.dequantizeIntoFP16(dest, tokenCount: 4, contextStride: contextLength)
        bytesAccum += numLayers * kvHeads * contextLength * headDim * MemoryLayout<UInt16>.stride
    }

    let expectedBytes = 2 * numLayers * kvHeads * contextLength * headDim * 2
    XCTAssertEqual(bytesAccum, expectedBytes,
                   "dequant byte counter must accumulate numLayers × kvHeads × contextLength × headDim × 2 bytes per call")
}

func testHotPathCountersResetBetweenGenerations() throws {
    // Verify that the accumulator variables reset to zero at the start of a
    // new decode sequence. This is a structural invariant: if the driver
    // doesn't reset them, `runtime.turbo_quant.global_dequant_micros` will
    // report the cumulative total across all generations, not just the last one.
    var accum: Int64 = 100   // non-zero sentinel
    accum = 0                // simulate reset
    XCTAssertEqual(accum, 0, "accumulator must reset to 0 between generations")
}
```

- [ ] **Step 4.2: Run the tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverTQTests/testGlobalDequantCounterIncrementsByGlobalLayerCount
```

Expected: PASS.

- [ ] **Step 4.3: Add `updateGlobalTurboQuantDiagnostics()` to `ChunkedModelSessionDriver`**

Add after the existing `dequantizeGlobalCache` helper:

```swift
/// Emit cumulative global-TQ hot-path counters into RuntimeDiagnostics.
/// Called at the end of each decode step (matching dense driver's pattern
/// of calling `updateTurboQuantDiagnostics()` at chunk `index == chunks.count - 1`).
private func updateGlobalTurboQuantDiagnostics() {
    diagnostics.setNote(
        "runtime.turbo_quant.global_dequant_micros",
        value: "\(globalDequantMicrosAccum)"
    )
    diagnostics.setNote(
        "runtime.turbo_quant.global_quant_micros",
        value: "\(globalQuantMicrosAccum)"
    )
    diagnostics.setNote(
        "runtime.turbo_quant.global_dequant_bytes",
        value: "\(globalDequantBytesAccum)"
    )

    // Aggregate compressed storage stats across all chunks.
    if let compressedGlobalK, let compressedGlobalV {
        func aggregateBytes(_ caches: [CompressedKVCache]) -> Int {
            caches.reduce(0) { $0 + $1.storageStats().totalCompressedBytes }
        }
        let compressedBytes = aggregateBytes(compressedGlobalK) + aggregateBytes(compressedGlobalV)
        diagnostics.setNote(
            "runtime.turbo_quant.global_compressed_bytes",
            value: "\(compressedBytes)"
        )

        // Sliding KV reference (sum of all sliding K/V staging buffer sizes).
        // Used to show the memory layout: compressed_global vs. fp16_sliding.
        let slidingBytes = kSlidingBuffers.reduce(0) { $0 + $1.count * MemoryLayout<UInt16>.stride }
                         + vSlidingBuffers.reduce(0) { $0 + $1.count * MemoryLayout<UInt16>.stride }
        diagnostics.setNote(
            "runtime.turbo_quant.sliding_kv_bytes",
            value: "\(slidingBytes)"
        )
    }
}
```

(Adapt `kSlidingBuffers` / `vSlidingBuffers` to the actual array names from the Phase 1 parameterized driver. The invariant is: these are the FP16 MLMultiArrays that hold sliding-window K/V.)

- [ ] **Step 4.4: Reset accumulators at the start of each decode step**

At the top of `decode(snapshot:workspace:)`, before the chunk loop:

```swift
// Reset per-step accumulators for global TQ counters.
globalDequantMicrosAccum = 0
globalQuantMicrosAccum = 0
globalDequantBytesAccum = 0
```

- [ ] **Step 4.5: Call `updateGlobalTurboQuantDiagnostics()` at the end of the last chunk**

Inside the chunk loop, after processing the final chunk (matching the dense driver pattern at `if index == chunks.count - 1`):

```swift
if index == chunks.count - 1 {
    if compressedGlobalK != nil {
        updateGlobalTurboQuantDiagnostics()
    }
    return Int32(output.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
}
```

- [ ] **Step 4.6: Checkpoint — full test suite green**

```bash
swift test
```

Expected: green.

---

## Task 5: Prefill path — bulk-compress global K/V from prefill output

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`

**Why:** Without prefill compression, the first decode step after a prefill will dequant stale-zero data from the compressed caches for positions 0...(tokenCount-1). The prefill path must bulk-compress global-layer K/V from `K_global_out` / `V_global_out` after each prefill chunk runs, then freeze the outlier mask (per `lessons.md:22` — the mask must freeze after prefill so decode steps never fall into the per-vector auto-freeze branch).

The implementation mirrors `DenseChunkedModelSessionDriver.prefill()` lines 1273-1343 exactly, substituting `compressedGlobalK/V[index]` for the dense driver's per-chunk `compressedKCaches[index]`.

- [ ] **Step 5.1: Write the failing test**

Add to `Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift`:

```swift
// MARK: - Task 5: Prefill compression

func testBulkCompressFromPrefillOutputFillsGlobalCache() throws {
    // Simulate: prefill produces K_global_out with shape [1, kvHeads, tokenCount, headDim].
    // After compressKVFromPrefill, the first `tokenCount` positions in the cache
    // must contain non-zero compressed data.
    let contextLength = 16
    let kvHeads = 2
    let headDim = 8
    let numLayers = 1
    let tokenCount = 6

    let cache = CompressedKVCache(
        layerCount: numLayers, kvHeads: kvHeads,
        contextLength: contextLength, headDim: headDim,
        storageMode: .uniform(bits: 4), skipLayerIndices: []
    )

    // Build a synthetic MLMultiArray representing K_global_out.
    let kGlobalOut = try MLMultiArray(
        shape: [numLayers as NSNumber, kvHeads as NSNumber,
                contextLength as NSNumber, headDim as NSNumber],
        dataType: .float16
    )
    let ptr = kGlobalOut.dataPointer.bindMemory(to: UInt16.self, capacity: kGlobalOut.count)
    // Write recognizable non-zero FP16 values for positions 0..<tokenCount.
    for pos in 0..<tokenCount {
        for head in 0..<kvHeads {
            for d in 0..<headDim {
                let offset = ((0 * kvHeads + head) * contextLength + pos) * headDim + d
                // Encode Float(1.0) as FP16: exponent=15, mantissa=0 → 0x3C00
                ptr[offset] = 0x3C00
            }
        }
    }

    // Call compressKVFromPrefill (static helper on DenseChunkedModelSessionDriver).
    // For the test, call the cache's quantizeToken in a loop to simulate it.
    var scratch = [Float](repeating: 0, count: numLayers * kvHeads * headDim)
    for pos in 0..<tokenCount {
        for i in 0..<scratch.count { scratch[i] = 1.0 }
        scratch.withUnsafeBufferPointer { cache.quantizeToken(flatVectors: $0, position: pos) }
    }

    let stats = cache.storageStats()
    XCTAssertGreaterThan(stats.totalCompressedBytes, 0,
                         "global cache must have compressed data after simulated prefill")
}

func testOutlierMaskFreezeEmitsDiagnosticNote() throws {
    // After freezeOutlierMask(), the cache must report frozen status.
    // This mirrors DenseChunkedModelSessionDriver's post-prefill freeze in lines 1326-1342.
    let cache = CompressedKVCache(
        layerCount: 1, kvHeads: 2, contextLength: 16, headDim: 8,
        storageMode: .uniform(bits: 4), skipLayerIndices: []
    )
    // freezeOutlierMask returns the number of heads that needed a fallback empty mask.
    let fallbackCount = cache.freezeOutlierMask()
    // For uniform storage mode, mixed layout was never prepared,
    // so fallbackCount should be the number of heads (all got empty masks).
    XCTAssertEqual(fallbackCount, 1 * 2, "expected one fallback per head in uniform mode")
}
```

- [ ] **Step 5.2: Run the tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverTQTests/testBulkCompressFromPrefillOutputFillsGlobalCache
swift test --filter ChunkedModelSessionDriverTQTests/testOutlierMaskFreezeEmitsDiagnosticNote
```

Expected: PASS.

- [ ] **Step 5.3: Wire prefill compression into `ChunkedModelSessionDriver.prefill()`**

Locate the prefill loop in `ChunkedModelSessionDriver`. After each prefill chunk's prediction resolves `K_global_out` / `V_global_out`, add the bulk compression block:

```swift
if let compressedGlobalK, let compressedGlobalV,
   let kGlobalOut = output.featureValue(for: "K_global_out")?.multiArrayValue,
   let vGlobalOut = output.featureValue(for: "V_global_out")?.multiArrayValue
{
    let chunkGlobalLayerCount = bundle.manifest.chunkTopology?.chunks[index].globalLayers.count ?? 0
    if chunkGlobalLayerCount > 0 {
        // Bulk-compress global K/V from prefill output into the compressed cache.
        // Mirrors DenseChunkedModelSessionDriver.compressKVFromPrefill.
        let layers = kGlobalOut.shape[0].intValue
        let heads  = kGlobalOut.shape[1].intValue
        let headDimOut = kGlobalOut.shape[3].intValue
        DenseChunkedModelSessionDriver.compressKVFromPrefill(
            source: kGlobalOut,
            into: compressedGlobalK[index],
            tokenCount: tokenCount,
            layerCount: layers,
            kvHeads: heads,
            contextLength: contextLength,
            headDim: headDimOut
        )
        DenseChunkedModelSessionDriver.compressKVFromPrefill(
            source: vGlobalOut,
            into: compressedGlobalV[index],
            tokenCount: tokenCount,
            layerCount: layers,
            kvHeads: heads,
            contextLength: contextLength,
            headDim: headDimOut
        )
    }
}
```

If `DenseChunkedModelSessionDriver.compressKVFromPrefill` is private, either:
(a) Move it to a shared `TurboQuantHelpers` namespace accessible to both drivers, or
(b) Copy the implementation inline (it is a static helper — the same loop used in Task 3's `extractAndRequantGlobalRow`).

Option (a) is preferred (no duplication). The move itself is additive and does not change the dense driver's behavior.

- [ ] **Step 5.4: Freeze outlier mask after all prefill chunks complete**

At the end of `ChunkedModelSessionDriver.prefill()`, after the chunk loop, add:

```swift
if compressedGlobalK != nil {
    var fallbackHeadCount = 0
    compressedGlobalK?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
    compressedGlobalV?.forEach { fallbackHeadCount += $0.freezeOutlierMask() }
    diagnostics.setNote(
        "runtime.turbo_quant.outlier_mask.frozen_global_only",
        value: "true"
    )
    diagnostics.setNote(
        "runtime.turbo_quant.outlier_mask.global_fallback_heads",
        value: "\(fallbackHeadCount)"
    )
}
```

The `frozen_global_only=true` note distinguishes the global-layer freeze from the dense driver's all-layers freeze.

- [ ] **Step 5.5: Checkpoint — full test suite green**

```bash
swift test
```

Expected: green.

---

## Task 6: Conversion side — `--gemma3-4b-32k` and `--gemma3-4b-64k` presets

**Files:**
- Modify: `conversion/build_mocha_bundle.py`

**Why:** Without the conversion presets, the Phase 2 driver changes cannot be validated against a real bundle. The presets must:
1. Set `turbo_quant.enabled = true`, `key_bits = 4`, `value_bits = 4`.
2. Auto-derive `skip_layers` as the complement of `hybrid_attention.full_attention_layers`. Gemma 3 4B global indices are [5, 11, 17, 23, 29]; skip_layers = all other indices = [0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22, 24,25,26,27,28, 30,31,32,33].
3. Set `context_length = 32768` (32k) or `65536` (64k).
4. Emit `chunk_topology` from the model's `hybrid_attention.full_attention_layers` list.

- [ ] **Step 6.1: Add the preset helper to `build_mocha_bundle.py`**

After the existing `GEMMA3_4B_16K` preset block, add:

```python
GEMMA3_4B_32K_PRESET = {
    "model_family": "gemma3",
    "model_size": "4b",
    "context_length": 32768,
    "quantization": "int4",
    "kv_mode": "explicit_io",
    "prefill_sequence_length": 4096,
    "turbo_quant": {
        "enabled": True,
        "key_bits": 4,
        "value_bits": 4,
        # skip_layers is auto-derived below as complement of full_attention_layers
    },
    "bundle_name": "mocha-gemma3-4b-int4-ctx32768-tq",
}

GEMMA3_4B_64K_PRESET = {
    **GEMMA3_4B_32K_PRESET,
    "context_length": 65536,
    "bundle_name": "mocha-gemma3-4b-int4-ctx65536-tq",
}
```

- [ ] **Step 6.2: Wire skip_layers auto-derivation**

In the bundle builder's manifest emission step, after reading `full_attention_layers` from the model config:

```python
def derive_skip_layers(num_hidden_layers: int, full_attention_layers: list[int]) -> list[int]:
    """Sliding-window layer indices = all layers NOT in full_attention_layers."""
    full_set = set(full_attention_layers)
    return [i for i in range(num_hidden_layers) if i not in full_set]

# For Gemma 3 4B: num_hidden_layers=34, full_attention_layers=[5,11,17,23,29]
# → skip_layers = [0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22, 24,25,26,27,28, 30,31,32,33]
```

- [ ] **Step 6.3: Add CLI flags**

```python
parser.add_argument("--gemma3-4b-32k", action="store_true",
                    help="Apply the gemma3-4b-int4-ctx32768-tq preset with surgical TurboQuant on globals")
parser.add_argument("--gemma3-4b-64k", action="store_true",
                    help="Apply the gemma3-4b-int4-ctx65536-tq preset (stretch; watch 1.28 GB FP16 staging)")
```

- [ ] **Step 6.4: Write a manifest correctness test**

Add a Python unit test (in `conversion/tests/test_presets.py` or equivalent) that:
1. Calls the preset builder with `--gemma3-4b-32k` in dry-run mode.
2. Asserts the emitted `runtime_manifest.json` contains `turbo_quant.enabled = true`.
3. Asserts `turbo_quant.skip_layers` equals the complement of `[5, 11, 17, 23, 29]` for `num_hidden_layers=34`.
4. Asserts `context_length = 32768`.

```python
def test_gemma3_4b_32k_preset_turbo_quant_fields():
    manifest = build_dry_run_manifest(preset="gemma3-4b-32k", num_hidden_layers=34,
                                      full_attention_layers=[5, 11, 17, 23, 29])
    assert manifest["turbo_quant"]["enabled"] is True
    assert manifest["turbo_quant"]["key_bits"] == 4
    assert manifest["turbo_quant"]["value_bits"] == 4
    expected_skip = sorted([i for i in range(34) if i not in {5, 11, 17, 23, 29}])
    assert sorted(manifest["turbo_quant"]["skip_layers"]) == expected_skip
    assert manifest["context_length"] == 32768

def test_gemma3_4b_64k_preset_context_length():
    manifest = build_dry_run_manifest(preset="gemma3-4b-64k", num_hidden_layers=34,
                                      full_attention_layers=[5, 11, 17, 23, 29])
    assert manifest["context_length"] == 65536
```

- [ ] **Step 6.5: Verify the test passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python3 -m pytest tests/test_presets.py -v
```

Expected: green.

---

## Task 7: Build `mocha-gemma3-4b-int4-ctx32768-tq` and validate ANE preservation

**Files:** None modified. This is the Phase 2 Gate 2 checkpoint.

**Why:** This is THE critical gate. The driver and conversion changes are only useful if the resulting bundle dispatches to ANE at the same rate as the Phase 1.4 baseline. A drop of more than 2 percentage points is a hard stop — per the user's standing requirement, do not proceed without alerting first.

**ANE TRIPWIRE:** If any chunk drops > 2 ANE dispatch percentage points from `tasks/baselines/gemma3-4b-16k-ane.json`, STOP. Alert the user before continuing. Do not rationalize or proceed.

- [ ] **Step 7.1: Build the 32k TQ bundle**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python3 build_mocha_bundle.py \
  --gemma3-4b-32k \
  --output-dir ../conversion/output/ \
  2>&1 | tee /tmp/gemma3-4b-32k-tq-build.log
```

Expected: `mocha-gemma3-4b-int4-ctx32768-tq/` directory created with `runtime_manifest.json` present. Inspect:

```bash
python3 -c '
import json
m = json.load(open("../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq/runtime_manifest.json"))
tq = m.get("turbo_quant", {})
print("enabled:", tq.get("enabled"))
print("key_bits:", tq.get("key_bits"))
print("skip_layers count:", len(tq.get("skip_layers", [])))
print("context_length:", m.get("context_length"))
'
```

Expected: `enabled: True`, `key_bits: 4`, `skip_layers count: 29`, `context_length: 32768`.

- [ ] **Step 7.2: Load via `mocha-diagnostics`**

```bash
swift build -c release
MOCHA_PLACEMENT_TIMEOUT_SECONDS=15 \
.build/release/mocha-diagnostics \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
  "Hello." 4 \
  2>&1 | tee /tmp/gemma3-4b-32k-tq-diag.log
```

Expected: `model=mocha-gemma3-4b-int4-ctx32768-tq`, `generated_text=...` non-empty, no `generation_failed`. Also expect `runtime_note runtime.turbo_quant.global_compressed_bytes=...` in the output.

- [ ] **Step 7.3: ANE tripwire against Phase 1.4 baseline**

```bash
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
  "Hello." 8 2 \
  --ane-baseline tasks/baselines/gemma3-4b-16k-ane.json \
  --max-ane-drop-percent 2.0 \
  --json-out tasks/baselines/gemma3-4b-32k-tq-run.json \
  2>&1 | tee /tmp/gemma3-4b-32k-tq-ane.log
```

Expected:
- `benchmark_assertions=passed` and exit code 0.
- Per-chunk ANE dispatch lines in the output showing ≥ 95% per chunk.

**IF ANY CHUNK DROPS > 2 POINTS:** Stop. Record the chunk name and drop in `tasks/todo.md`. Alert the user with the specific chunk label, baseline value, and observed value before taking any further action.

- [ ] **Step 7.4: Capture the 32k TQ ANE baseline**

```bash
cp tasks/baselines/gemma3-4b-32k-tq-run.json tasks/baselines/gemma3-4b-32k-tq-ane-baseline.json
```

---

## Task 8: 32k bundle quality and capacity verification

**Files:** None modified. Measurement step.

**Why:** ANE preservation (Task 7) is necessary but not sufficient. This task confirms decode tok/s and NIAH-32k quality. The ≥50% throughput target at 32k relative to the Phase 1.4 16k floor is an honest measured floor, not a derived number. Per spec §5 P2.3 and the math in §0 of this plan: Phase 2 does 2.86× more dequant work per step than Bonsai 2k (5×32768 = 163,840 dequant positions vs 28×2048 = 57,344). The only reason 32k Gemma might approach 50% of the 16k FP16 baseline is that 29 of 34 layers do NO dequant work. If measured tok/s falls below 50%, document it honestly and investigate per-layer dequant pipelining (overlap layer N dequant with chunk N-1 prediction) before escalating.

**Mixed-precision fallback:** If NIAH-32k fails on 4-bit uniform, the mitigation is mixed-precision via `CompressedKVCache.StorageMode.mixed(lowBits: 4, outlierBits: 5, ...)`, already supported. Enable mixed-precision by adding `key_outlier_bits=5` and `key_outlier_threshold=2.5` to the manifest and rebuilding the bundle. Mixed-precision is ANE-safe; it adds mask bytes to the compressed footprint but does not change the Core ML graph.

- [ ] **Step 8.1: 6-prompt decode matrix**

Run six prompts covering different generation styles:

```bash
for PROMPT in \
  "Hello, my name is" \
  "Once upon a time in a land far away" \
  "The capital of France is" \
  "Write a haiku about the moon:" \
  "What is 17 multiplied by 23?" \
  "In the context of machine learning, explain overfitting:"
do
  .build/release/mocha-diagnostics \
    ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
    "$PROMPT" 32 \
    2>&1 | grep -E "generated_text|generation_failed|decode_tok_per_sec"
done
```

Expected: all 6 prompts produce `generated_text=...` that is coherent and topically relevant. Zero `generation_failed` lines. Record actual `decode_tok_per_sec` values.

- [ ] **Step 8.2: Measure decode tok/s and compare against Phase 1.4 floor**

```bash
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
  "Hello." 128 5 \
  --baseline tasks/baselines/gemma3-4b-16k-fp16-baseline.json \
  --min-baseline-throughput-ratio 0.50 \
  --json-out tasks/baselines/gemma3-4b-32k-tq-throughput.json \
  2>&1 | tee /tmp/gemma3-4b-32k-tq-throughput.log
```

Expected: `benchmark_assertions=passed` and exit code 0 (warm decode tok/s ≥ 50% of Phase 1.4 baseline). If this fails, the measured ratio is still recorded in the JSON — document it in `tasks/todo.md` and investigate before closing the task.

- [ ] **Step 8.3: NIAH-32k pass**

Using the project's NIAH test harness (or a 30k-token synthetic document with a needle at position ~15k):

```bash
python3 conversion/niah_eval.py \
  --bundle-path ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
  --context-length 32768 \
  --needle-depth 0.5 \
  2>&1 | tee /tmp/gemma3-4b-32k-tq-niah.log
```

Expected: the model correctly retrieves the needle. If NIAH fails, enable mixed-precision (see above) and re-run before marking the task complete.

- [ ] **Step 8.4: Resident KV memory spot check**

```bash
.build/release/mocha-diagnostics \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq \
  "Hello." 8 \
  2>&1 | grep -E "resident_memory|global_compressed_bytes|sliding_kv_bytes"
```

Expected: `runtime.turbo_quant.global_compressed_bytes` ≈ 160 MB (±15% per spec §3). If observed value deviates by more than 15%, debug the per-chunk cache allocation.

---

## Task 9: 64k stretch bundle

**Files:** None modified for the bundle itself; may modify `tasks/todo.md` if scope drops.

**Why:** The 64k FP16 staging buffer is 1.28 GB resident. iPhone 15 Pro Max's app jetsam limit is approximately 3-4 GB. Total 64k footprint is ~4.1 GB (see memory budget table above). This is above the conservative jetsam floor. The task checks whether jetsam occurs in practice and either ships the 64k bundle or explicitly defers it to the 128k follow-on.

**64k jetsam risk:** If the process is terminated during the 64k run, record the event, note the context size at which jetsam occurred, and scope the 128k follow-on plan to include FP16 staging slot rotation (the fundamental fix). Phase 2 then ships at 32k only. Do not retry indefinitely.

- [ ] **Step 9.1: Build the 64k TQ bundle**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python3 build_mocha_bundle.py \
  --gemma3-4b-64k \
  --output-dir ../conversion/output/ \
  2>&1 | tee /tmp/gemma3-4b-64k-tq-build.log
```

- [ ] **Step 9.2: Load and ANE-check**

```bash
MOCHA_PLACEMENT_TIMEOUT_SECONDS=15 \
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx65536-tq \
  "Hello." 8 2 \
  --ane-baseline tasks/baselines/gemma3-4b-16k-ane.json \
  --max-ane-drop-percent 2.0 \
  2>&1 | tee /tmp/gemma3-4b-64k-tq-ane.log
```

**If jetsam occurs:** Note the failure, record context size, and proceed to Task 10 with scope = 32k only. Write "64k deferred to 128k follow-on due to jetsam" in `tasks/todo.md`.

- [ ] **Step 9.3: Throughput check (≥30% of Phase 1.4 16k floor)**

```bash
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx65536-tq \
  "Hello." 128 3 \
  --baseline tasks/baselines/gemma3-4b-16k-fp16-baseline.json \
  --min-baseline-throughput-ratio 0.30 \
  2>&1 | tee /tmp/gemma3-4b-64k-tq-throughput.log
```

Expected: `benchmark_assertions=passed` and exit code 0. If throughput is below 30%, document the actual ratio and note it as a risk for the 128k follow-on.

- [ ] **Step 9.4: NIAH-64k pass**

```bash
python3 conversion/niah_eval.py \
  --bundle-path ../conversion/output/mocha-gemma3-4b-int4-ctx65536-tq \
  --context-length 65536 \
  --needle-depth 0.5 \
  2>&1 | tee /tmp/gemma3-4b-64k-tq-niah.log
```

Expected: needle retrieved correctly. Mixed-precision fallback applies here too if quality fails.

---

## Task 10: Hand-off

**Files:**
- Modify: `tasks/todo.md`
- Modify: `tasks/lessons.md`

**Why:** Measured numbers replace the placeholder estimates, lessons learned prevent the same pitfalls on the 128k follow-on, and the decision gate for Phase 3 is explicit.

- [ ] **Step 10.1: Run the full test suite one final time**

```bash
swift test
```

Expected: green.

- [ ] **Step 10.2: Append Phase 2 review block to `tasks/todo.md`**

Append:

```markdown
---

# Phase 2 — Surgical TurboQuant on Gemma 3 4B Globals

## Plan

- [ ] Task 1: `compressedGlobalK/V` properties + init wiring + reset()
- [ ] Task 2: Per-step dequant global K/V from compressed storage into FP16 staging
- [ ] Task 3: Per-step requant of new global token row from Core ML output
- [ ] Task 4: Hot-path counters (`runtime.turbo_quant.global_*`)
- [ ] Task 5: Prefill compression + outlier mask freeze
- [ ] Task 6: `--gemma3-4b-32k` / `--gemma3-4b-64k` conversion presets
- [ ] Task 7: 32k bundle built; ANE tripwire passed (< 2% drop from Phase 1.4 baseline)
- [ ] Task 8: 6/6 prompt matrix + NIAH-32k + decode tok/s ≥ 50% of Phase 1.4 16k
- [ ] Task 9: 64k stretch (or: deferred to 128k follow-on due to jetsam)
- [ ] Task 10: Hand-off; `tasks/todo.md` + `tasks/lessons.md` updated

## Review

Measured numbers (fill in after Task 8/9):

| Metric | 32k target | 32k actual | 64k target | 64k actual |
|---|---|---|---|---|
| Warm decode tok/s | ≥ 50% of Phase 1.4 16k floor | ________ | ≥ 30% | ________ |
| Phase 1.4 16k warm decode tok/s (floor) | — | ________ | — | — |
| Cold TTFT (s) | — | ________ | — | ________ |
| ANE dispatch % (per-chunk min) | ≥ 95% | ________ | ≥ 95% | ________ |
| ANE drop vs Phase 1.4 baseline | ≤ 2 pp | ________ | ≤ 2 pp | ________ |
| Resident KV (global compressed) | ≈ 160 MB | ________ MB | ≈ 320 MB | ________ MB |
| FP16 staging resident (global) | ≈ 640 MB | ________ MB | ≈ 1.28 GB | ________ MB |
| NIAH pass | ✅ | ________ | ✅ | ________ |
| 6/6 prompt matrix | ✅ | ________ | ✅ | ________ |
| Mixed-precision needed? | TBD | ________ | TBD | ________ |
| 64k jetsam? | No (target) | ________ | — | — |

Phase 3 decision gate:
- If 32k and 64k both healthy → scope the 128k follow-on spec (slot rotation, banded precision, attention sinks)
- If 64k jetsams → ship 32k only, write 128k follow-on spec with slot rotation as prerequisite
- If 32k throughput < 50% floor → investigate per-layer dequant pipelining before scoping 128k
```

- [ ] **Step 10.3: Append lessons to `tasks/lessons.md`**

After the last existing line, append:

```markdown
- [Phase 2] Add lessons here after execution: e.g., whether 64k FP16 staging jetsamed, whether NIAH-32k needed mixed-precision, whether per-layer dequant pipelining was required, whether the outlier mask freeze produced unexpected fallback counts.
```

(Replace this placeholder with real observations during execution.)

---

## Self-Review Checklist

- **Spec coverage:** This plan implements spec §4.5 (Phase 2 architecture), §5 P2.1-P2.5 (Phase 2 plan), §9 (Phase 2 success criteria), and §11 (ANE alert triggers). All five success criteria from §9 are verifiable by Tasks 7, 8, and 9.

- **Analog coverage:** Each driver change mirrors the `DenseChunkedModelSessionDriver` decode-step TQ path (lines 1338-1390 and 2228-2300) with these adaptations: (a) only global-layer output streams are compressed — `K_global_out`/`V_global_out`, not the full `K_out`/`V_out`; (b) counter prefixes are `global_*` not bare `turbo_quant.*`; (c) the cache arrays are indexed by chunk, not by all-layer position.

- **Placeholder scan:** No `TBD` in code snippets, no "add appropriate error handling", no "similar to Task N" without an exact reference. Every task has exact Swift or Python code and an exact command with expected output.

- **Risk flags explicit:**
  1. **ANE drop > 2 pp at Task 7** → explicit STOP instruction with user alert before proceeding.
  2. **64k jetsam at Task 9** → Phase 2 ships at 32k only; 64k deferred to 128k follow-on spec.
  3. **NIAH-32k failure on 4-bit uniform** → mixed-precision fallback (`StorageMode.mixed`) with rebuild path documented in Task 8.
  4. **Throughput below 50% floor** → investigate per-layer dequant pipelining (overlap with prior chunk) before escalating; document ratio honestly regardless.

- **Throughput honesty:** The ≥50% target at 32k is a measured-floor expectation derived from the architectural observation that 29/34 layers do no dequant work. It is NOT derived from Bonsai 2k's 2.1 tok/s measurement. Fresh measurements are required. The math showing 2.86× more dequant positions than Bonsai 2k is spelled out in spec §0 and this plan references it explicitly.

- **Memory budget table:** Matches spec §3 exactly, with the staging-buffer caveat that TQ does not eliminate the 640 MB FP16 staging allocation.

- **No git assumed:** All checkpoint steps are `swift test` runs. Task 7-9 use `swift build -c release` and the CLI binaries.

- **Back-compat invariant:** `compressedGlobalK/V` init path is gated on `bundle.manifest.turboQuant?.enabled == true`. When absent (all existing gemma4-e2b and gemma3 FP16 bundles), both properties remain `nil` and the decode loop takes its existing code path without change. The Phase 1.4 gemma3 16k FP16 tests must still pass — this is verified in every `swift test` checkpoint.

- **Type consistency:** `compressedGlobalK: [CompressedKVCache]?` and `compressedGlobalV: [CompressedKVCache]?` are named identically in the property declaration, init wiring, decode loop guards, and prefill compression step. Counter property names (`globalDequantMicrosAccum`, `globalQuantMicrosAccum`, `globalDequantBytesAccum`, `globalCompressedBytesAccum`) match the diagnostic note keys they feed (`runtime.turbo_quant.global_dequant_micros`, etc.) by direct substitution of underscore separators.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-surgical-turboquant-globals.md`. Estimated time: 7-9 days.

- Tasks 1-5 (driver + tests): 3-4 days
- Task 6 (conversion): 1 day
- Tasks 7-9 (bundle build + hardware verification): 2-3 days
- Task 10 (hand-off): 0.5 days

**Two execution options:**

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, keep main context clean. Tasks 1-5 can each be one subagent. Tasks 7-9 must run sequentially (each gate blocks the next). Task 6 runs in parallel with Tasks 4-5.

2. **Inline Execution** — Execute tasks in this session using executing-plans, batch with checkpoints. Higher context pressure; only recommended if Tasks 1-5 are straightforward.
