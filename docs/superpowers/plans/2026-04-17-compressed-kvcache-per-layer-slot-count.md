# CompressedKVCache Per-Layer Slot Count — Implementation Plan (Phase 1.2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `CompressedKVCache` accept a per-layer slot count so a single cache instance can store layers with different KV lengths (e.g., sliding-window layers at W=1024 + global-attention layers at ctx=32k). Today every layer's storage is sized to `contextLength`, which would allocate ~7.6 GB of FP16 raw storage at 32k for 29 sliding-skip layers. This is the cache-side foundation for any future "one cache holds all layers" design and removes a real correctness/footprint risk before downstream Gemma 3 work.

**Architecture:** Add a `perLayerSlotCounts: [Int]?` parameter to `CompressedKVCache.init`. When `nil` (default), every layer uses `contextLength` and existing call sites compile + behave unchanged. When supplied, each `HeadStorage` is sized to its layer's slot count, bounds checks use `slotCount` instead of `contextLength`, `storageStats()` accounts for per-layer sizes, and the dequantizers handle the case where a layer's slot count is smaller than the destination buffer's stride (zero the gap).

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode, XCTest, no new external dependencies.

**Repo conventions:**
- Git is not used in this project. Replace any commit steps with the "Checkpoint" pattern: run `swift test` and ensure green before moving on.
- Match existing test framework (XCTest in `Tests/MochaTests/TurboQuantTests.swift`).
- All additions are optional with sensible defaults so the existing TurboQuant V2 test suite (37 tests in TurboQuantTests + the dense-driver TQ path) continues to pass without modification.
- Pre-existing constraint: `dequantizeIntoFP16(_:tokenCount:contextStride:)` writes into a flat FP16 buffer with shape `[layers, heads, contextStride, headDim]`. When per-layer slot count < `contextStride`, the area between `slotCount × headDim` and `contextStride × headDim` for that head must be zeroed.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/TurboQuant/CompressedKVCache.swift` | Modify | Add `perLayerSlotCounts: [Int]?` to `init`; teach `HeadStorage` about its own `slotCount`; replace `contextLength` bounds checks with `slotCount`; update `storageStats()` and dequantizers |
| `Tests/MochaTests/TurboQuantTests.swift` | Modify | Add tests for mixed slot counts: roundtrip at small slot count, allocation footprint, dequant zero-fill behavior, back-compat with all-uniform default |

No new Swift source files. No driver changes. No conversion-side changes.

---

## Task 1: Teach `HeadStorage` about a per-instance `slotCount`

**Files:**
- Modify: `Sources/Mocha/TurboQuant/CompressedKVCache.swift`
- Test: `Tests/MochaTests/TurboQuantTests.swift`

**Why:** Today every `HeadStorage` is sized to `contextLength` regardless of how many positions that layer actually uses. For mixed-slot-count caches we need each storage to remember its own slot count and use it for buffer sizing + bounds checks. Doing this first gives us a clean unit to test before touching the public `CompressedKVCache.init` API.

- [ ] **Step 1.1: Write the failing test**

Add to `Tests/MochaTests/TurboQuantTests.swift` inside the existing `TurboQuantTests` class. Use `@testable import Mocha` access to the internal `CompressedKVCache` (already imported at the top of the file).

```swift
// MARK: - Per-layer slot count

func testCompressedKVCacheDefaultSlotCountMatchesContextLength() {
    let cache = CompressedKVCache(
        layerCount: 2,
        kvHeads: 1,
        contextLength: 64,
        headDim: 32,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: []
    )

    let stats = cache.storageStats()
    // layerCount * kvHeads * contextLength * headDim * (4/8) = 2*1*64*32*0.5 = 2048 bytes packed.
    XCTAssertEqual(stats.packedBytes, 2 * 1 * 64 * 32 / 2)
}

func testCompressedKVCacheRespectsPerLayerSlotCounts() {
    let cache = CompressedKVCache(
        layerCount: 3,
        kvHeads: 1,
        contextLength: 64,
        headDim: 32,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: [],
        perLayerSlotCounts: [16, 64, 16]
    )

    let stats = cache.storageStats()
    // Layer 0: 16 * 32 / 2 = 256 packed bytes
    // Layer 1: 64 * 32 / 2 = 1024 packed bytes
    // Layer 2: 16 * 32 / 2 = 256 packed bytes
    XCTAssertEqual(stats.packedBytes, 256 + 1024 + 256)
}

func testCompressedKVCacheRoundtripAtSmallSlotCount() throws {
    let headDim = 32
    let cache = CompressedKVCache(
        layerCount: 1,
        kvHeads: 1,
        contextLength: 64,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: [],
        perLayerSlotCounts: [16]
    )

    var input = [Float](repeating: 0, count: headDim)
    for i in 0..<headDim { input[i] = sin(Float(i) * 0.2) }

    input.withUnsafeBufferPointer { src in
        cache.quantizeToken(flatVectors: src, position: 7)
    }

    var output = [Float](repeating: 0, count: 64 * headDim)
    cache.dequantizeAll(into: &output, tokenCount: 8)

    var dot: Float = 0
    var normIn: Float = 0
    var normOut: Float = 0
    let outOffset = 7 * headDim
    for i in 0..<headDim {
        dot += input[i] * output[outOffset + i]
        normIn += input[i] * input[i]
        normOut += output[outOffset + i] * output[outOffset + i]
    }
    let cosine = dot / (sqrt(normIn) * sqrt(normOut))
    XCTAssertGreaterThan(cosine, 0.97, "small-slot roundtrip cosine \(cosine) < 0.97")
}
```

- [ ] **Step 1.2: Run the test to confirm it fails**

```bash
swift test --filter TurboQuantTests/testCompressedKVCacheRespectsPerLayerSlotCounts
```
Expected: build error — `extra argument 'perLayerSlotCounts' in call`.

- [ ] **Step 1.3: Add `slotCount` to `HeadStorage`**

In `Sources/Mocha/TurboQuant/CompressedKVCache.swift`, modify the private `HeadStorage` class. Replace the existing `contextLength` stored property with `slotCount` and use it everywhere the class previously read `contextLength` for buffer sizing or bounds checks.

Specifically:
1. Rename `let contextLength: Int` to `let slotCount: Int` (this is the per-layer slot count, equal to `contextLength` in the default case).
2. In `init`, replace `self.contextLength = contextLength` with `self.slotCount = slotCount`.
3. Replace every use of `contextLength` inside `HeadStorage` body — buffer sizes, `precondition(position < contextLength)`, raw allocations — with `slotCount`. Specifically:
   - `self.rawHead = [Float](repeating: 0, count: slotCount * headDim)` (was `contextLength * headDim`)
   - `self.lowPacked = [UInt8](repeating: 0, count: slotCount * coder.packedByteCount)`
   - `self.lowNorms = [Float](repeating: 0, count: slotCount)`
   - `outlierPacked = [UInt8](repeating: 0, count: slotCount * coder.packedByteCount)`
   - `outlierNorms = [Float](repeating: 0, count: slotCount)`
   - `rawOutliers = [Float](repeating: 0, count: slotCount * outlierIndices.count)`
   - `precondition(position < slotCount)` in `encode(...)` and `decode(...)`
   - `storageStats()` baseline calculation: `slotCount * headDim * MemoryLayout<UInt16>.stride` (was `contextLength * ...`); `effectiveAverageBits` denominator `max(slotCount * headDim, 1)`.
4. Update `init` parameter name from `contextLength: Int` to `slotCount: Int`.

- [ ] **Step 1.4: Update the only call-site of `HeadStorage.init`**

In `CompressedKVCache.init`, the loop `(0..<(layerCount * kvHeads)).map { ... return HeadStorage(...) }` currently passes `contextLength: contextLength`. Add a new optional parameter `perLayerSlotCounts: [Int]? = nil` to `CompressedKVCache.init` (placed at the end of the parameter list so existing call sites compile). Compute the per-head slot count from it:

```swift
init(
    layerCount: Int,
    kvHeads: Int,
    contextLength: Int,
    headDim: Int,
    storageMode: StorageMode = .uniform(bits: 4),
    skipLayerIndices: Set<Int>,
    perLayerSlotCounts: [Int]? = nil
) {
    self.layerCount = layerCount
    self.kvHeads = kvHeads
    self.contextLength = contextLength
    self.headDim = headDim
    self.storageMode = storageMode
    self.skipLayerIndices = skipLayerIndices
    self.decodeScratch = [Float](repeating: 0, count: headDim)

    if let perLayerSlotCounts {
        precondition(
            perLayerSlotCounts.count == layerCount,
            "perLayerSlotCounts.count (\(perLayerSlotCounts.count)) must equal layerCount (\(layerCount))"
        )
        precondition(
            perLayerSlotCounts.allSatisfy { $0 > 0 && $0 <= contextLength },
            "every per-layer slot count must be in (0, \(contextLength)]"
        )
    }

    self.headStorages = (0..<(layerCount * kvHeads)).map { index in
        let layer = index / kvHeads
        let seed = UInt64(index) &* 2_654_435_761 &+ 1
        let resolvedSlotCount = perLayerSlotCounts?[layer] ?? contextLength
        return HeadStorage(
            headDim: headDim,
            slotCount: resolvedSlotCount,
            storageMode: storageMode,
            isSkipLayer: skipLayerIndices.contains(layer),
            seed: seed
        )
    }
}
```

- [ ] **Step 1.5: Run the new tests + the full TurboQuant suite**

```bash
swift test --filter TurboQuantTests
```
Expected: PASS — three new tests pass + every pre-existing TurboQuant test (~37 tests) still passes. If any pre-existing test fails, the rename of `contextLength` → `slotCount` inside `HeadStorage` missed a usage. Find and fix.

- [ ] **Step 1.6: Checkpoint — full suite green**

```bash
swift test
```
Expected: green.

---

## Task 2: Dequantizers handle per-layer slot count smaller than destination stride

**Files:**
- Modify: `Sources/Mocha/TurboQuant/CompressedKVCache.swift`
- Test: `Tests/MochaTests/TurboQuantTests.swift`

**Why:** `dequantizeAll(into:tokenCount:)` and `dequantizeIntoFP16(_:tokenCount:contextStride:)` walk every position from 0 to `tokenCount` and call `headStorages[index].decode(position:into:)`. With the new per-layer `slotCount`, calling `decode(position: 17, ...)` on a layer whose `slotCount == 16` would trip the precondition. The fix: clamp the per-layer iteration to `min(tokenCount, headStorage.slotCount)` and explicitly zero the destination region for positions `[headStorage.slotCount, tokenCount)`. This matches the contract the sliding-vs-global use case will need: the sliding layer's stored window only covers the most recent W positions, but the destination buffer Core ML reads from is sized to `contextStride` which is much larger.

This Task only touches dequant. Encode is naturally bounded because callers pass `position < slotCount` already.

- [ ] **Step 2.1: Write the failing tests**

Add to `Tests/MochaTests/TurboQuantTests.swift`:

```swift
func testDequantizeAllZeroFillsBeyondPerLayerSlotCount() throws {
    let headDim = 16
    let cache = CompressedKVCache(
        layerCount: 1,
        kvHeads: 1,
        contextLength: 64,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: [],
        perLayerSlotCounts: [8]
    )

    var input = [Float](repeating: 0, count: headDim)
    for i in 0..<headDim { input[i] = Float(i) * 0.1 }
    input.withUnsafeBufferPointer { src in
        for pos in 0..<8 {
            cache.quantizeToken(flatVectors: src, position: pos)
        }
    }

    // Caller asks for 12 tokens of dequant into a 64-stride buffer, but the
    // layer only holds 8 slots. Positions 8..11 must be zero in the output;
    // positions 12..63 must also be zero (existing tail behavior).
    var output = [Float](repeating: 0.5, count: 64 * headDim)  // pre-fill with sentinel
    cache.dequantizeAll(into: &output, tokenCount: 12)

    // Positions 0..7 should be non-zero (decoded values, close to input).
    for pos in 0..<8 {
        let offset = pos * headDim
        let nonZero = output[offset..<(offset + headDim)].contains { abs($0) > 0.001 }
        XCTAssertTrue(nonZero, "expected non-zero decoded output at position \(pos)")
    }
    // Positions 8..63 should be exactly zero (clamp + tail zero-fill).
    for pos in 8..<64 {
        let offset = pos * headDim
        for i in 0..<headDim {
            XCTAssertEqual(output[offset + i], 0.0,
                           "expected zero at position \(pos) coord \(i), got \(output[offset + i])")
        }
    }
}

func testDequantizeIntoFP16ZeroFillsBeyondPerLayerSlotCount() throws {
    let headDim = 16
    let cache = CompressedKVCache(
        layerCount: 1,
        kvHeads: 1,
        contextLength: 64,
        headDim: headDim,
        storageMode: .uniform(bits: 4),
        skipLayerIndices: [],
        perLayerSlotCounts: [8]
    )

    var input = [Float](repeating: 0, count: headDim)
    for i in 0..<headDim { input[i] = Float(i) * 0.1 }
    input.withUnsafeBufferPointer { src in
        for pos in 0..<8 {
            cache.quantizeToken(flatVectors: src, position: pos)
        }
    }

    let stride = 64
    let destSize = stride * headDim
    let dest = UnsafeMutablePointer<UInt16>.allocate(capacity: destSize)
    defer { dest.deallocate() }
    // Pre-fill with a sentinel pattern.
    for i in 0..<destSize { dest[i] = 0xBEEF }

    cache.dequantizeIntoFP16(dest, tokenCount: 12, contextStride: stride)

    // Positions 0..7 should not be 0xBEEF (decoded data wrote over them).
    for pos in 0..<8 {
        let offset = pos * headDim
        var anyOverwritten = false
        for i in 0..<headDim where dest[offset + i] != 0xBEEF {
            anyOverwritten = true
            break
        }
        XCTAssertTrue(anyOverwritten, "decoded data did not overwrite sentinel at position \(pos)")
    }
    // Positions 8..63 should be 0x0000 (zero-filled).
    for pos in 8..<stride {
        let offset = pos * headDim
        for i in 0..<headDim {
            XCTAssertEqual(dest[offset + i], 0,
                           "expected zero at position \(pos) coord \(i), got 0x\(String(dest[offset + i], radix: 16))")
        }
    }
}
```

- [ ] **Step 2.2: Run the tests to confirm they fail**

```bash
swift test --filter TurboQuantTests/testDequantizeAllZeroFillsBeyondPerLayerSlotCount
```
Expected: precondition failure (`position < slotCount`) when the dequantize loop hits position 8 on a slot-8 layer, OR a different test failure depending on how the loop currently behaves.

- [ ] **Step 2.3: Make `dequantizeAll(into:tokenCount:)` clamp per-layer**

In `Sources/Mocha/TurboQuant/CompressedKVCache.swift`, replace the body of `dequantizeAll(into:tokenCount:)` with:

```swift
func dequantizeAll(into dest: inout [Float], tokenCount: Int) {
    dest.withUnsafeMutableBufferPointer { destBuf in
        for index in 0..<headStorages.count {
            let storage = headStorages[index]
            let headBaseOffset = index * contextLength * headDim
            let decodeUpper = min(tokenCount, storage.slotCount)
            for pos in 0..<decodeUpper {
                let destOffset = headBaseOffset + pos * headDim
                let outSlice = UnsafeMutableBufferPointer(
                    start: destBuf.baseAddress!.advanced(by: destOffset),
                    count: headDim
                )
                storage.decode(position: pos, into: outSlice)
            }
            // Zero everything from `decodeUpper` to `contextLength` for this head.
            let zeroStart = headBaseOffset + decodeUpper * headDim
            let zeroCount = (contextLength - decodeUpper) * headDim
            if zeroCount > 0 {
                memset(
                    destBuf.baseAddress!.advanced(by: zeroStart),
                    0,
                    zeroCount * MemoryLayout<Float>.stride
                )
            }
        }
    }
}
```

The only behavioral change vs. before: the decode loop upper bound is `min(tokenCount, slotCount)` instead of `tokenCount`. The zero-fill region is computed from `decodeUpper` instead of `tokenCount`, so any positions the cache doesn't have are also zeroed.

- [ ] **Step 2.4: Make `dequantizeIntoFP16` apply the same clamp**

Replace the body of `dequantizeIntoFP16(_:tokenCount:contextStride:)` with:

```swift
func dequantizeIntoFP16(_ dest: UnsafeMutablePointer<UInt16>, tokenCount: Int, contextStride: Int) {
    for index in 0..<headStorages.count {
        let storage = headStorages[index]
        let headBaseOffset = index * contextStride * headDim
        let decodeUpper = min(tokenCount, storage.slotCount)
        for pos in 0..<decodeUpper {
            let destOffset = headBaseOffset + pos * headDim
            decodeScratch.withUnsafeMutableBufferPointer { scratch in
                storage.decode(position: pos, into: scratch)
                convertFloatToFloat16(
                    src: scratch.baseAddress!,
                    dst: dest.advanced(by: destOffset),
                    count: headDim
                )
            }
        }
        let zeroStart = headBaseOffset + decodeUpper * headDim
        let zeroCount = (contextStride - decodeUpper) * headDim
        if zeroCount > 0 {
            memset(dest.advanced(by: zeroStart), 0, zeroCount * MemoryLayout<UInt16>.stride)
        }
    }
}
```

- [ ] **Step 2.5: Run the tests to confirm they pass**

```bash
swift test --filter TurboQuantTests
```
Expected: PASS — both new dequant tests + every pre-existing TurboQuant test.

- [ ] **Step 2.6: Full suite checkpoint**

```bash
swift test
```
Expected: green.

---

## Task 3: Verify the existing dense TQ runtime path still works

**Files:** None modified. This is a verification step.

**Why:** `DenseChunkedModelSessionDriver` constructs a `CompressedKVCache` with the existing 6-parameter signature (no `perLayerSlotCounts`). The default-`nil` path must produce identical behavior to before this plan landed. Smoke-test against an existing TQ-enabled bundle to confirm.

- [ ] **Step 3.1: Build release**

```bash
swift build -c release 2>&1 | tail -3
```
Expected: `Build complete!`.

- [ ] **Step 3.2: Run mocha-diagnostics on a non-TQ bundle (sanity check the loader)**

```bash
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello" 2 2>&1 | grep -E "model=|generated_text|generation_failed" | head -3
```
Expected: `model=gemma4-e2b-swa-2k`, `generated_text=Hello!`, no `generation_failed`.

- [ ] **Step 3.3: Run mocha-diagnostics on a TQ-enabled bundle**

If a TQ-enabled bundle exists locally (check `ls ../conversion/output/ | grep -i tq`), run:

```bash
.build/release/mocha-diagnostics <tq-bundle-path> "Hello" 4 2>&1 | grep -E "model=|generated_text|runtime.turbo_quant.compression_ratio|generation_failed" | head -10
```
Expected: model name printed, `generated_text=...` non-empty, `runtime.turbo_quant.compression_ratio=...` present (proves the TQ path still runs end-to-end), no `generation_failed`.

If no TQ-enabled bundle exists locally, skip this step and note in `tasks/todo.md` that hardware verification of the TQ path is deferred until the next bundle build.

- [ ] **Step 3.4: Record results in `tasks/todo.md`**

Append:

```markdown
---

# Phase 1.2 — CompressedKVCache Per-Layer Slot Count

## Plan

- [x] `HeadStorage` stores its own `slotCount` (renamed from `contextLength`); buffer sizes + bounds checks use it.
- [x] `CompressedKVCache.init` accepts optional `perLayerSlotCounts: [Int]?` (default `nil` = uniform `contextLength`).
- [x] Dequantizers (`dequantizeAll`, `dequantizeIntoFP16`) clamp per-layer iteration to `min(tokenCount, slotCount)` and zero-fill the gap up to `contextStride`.
- [x] Three new tests cover default-uniform behavior, mixed slot allocation footprint, and small-slot roundtrip.
- [x] Two new tests cover dequantizer zero-fill behavior beyond per-layer slot count for both Float and FP16 variants.
- [x] Verified existing dense TQ path still works on `<bundle-name>` (or noted as deferred).

## Review

- All 5 new tests pass; existing TurboQuant suite (~37 tests) and full suite (~120 tests) green.
- Default-`nil` `perLayerSlotCounts` behaves identically to before — every layer sized to `contextLength`, no allocation footprint change for existing call sites.
- New per-layer-aware path enables future Phase 2 surgical TQ designs that mix sliding-window layers (W=1024) with full-context layers (ctx=32k) in a single cache instance, without paying the 7.6 GB raw-storage tax.
- No driver changes; this is foundation-only work.

## Follow-ons (separate plans)
- Phase 1.1b: parameterize `ChunkedModelSessionDriver` against new manifest fields (head_dim, num_kv_heads, rope_dim, chunk_topology).
- Phase 1.3: `conversion/models/gemma3*.py` family.
- Phase 1.4: ship `mocha-gemma3-4b-int4-ctx16384` FP16 baseline bundle.
- Phase 2: surgical TQ on globals using the new per-layer slot count + the generalized driver.
```

---

## Self-Review Checklist (run after writing the plan, before handoff)

- **Spec coverage:** This plan implements section 6.1 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` — the `CompressedKVCache` per-layer-slot-count fix called out as foundation for Phase 2's surgical TQ on globals. The driver-side use of this is a separate plan.
- **Placeholder scan:** No `TBD`, no `add appropriate error handling`, no "similar to Task N". Every step has the exact code, the exact command, and the expected output.
- **Type consistency:** `slotCount: Int` is the new property name on `HeadStorage`. `perLayerSlotCounts: [Int]?` is the public init parameter. The `contextLength: Int` parameter on `CompressedKVCache.init` is unchanged (still represents the worst-case stride for destination buffers).
- **Code matches the codebase:** XCTest framework matches the existing `TurboQuantTests.swift`. Storage stats accounting follows the same `packedBytes + normBytes + maskBytes + rawFallbackBytes` decomposition.
- **No git assumed:** All "checkpoint" steps are `swift test` runs.
- **Back-compat:** Every existing call site of `CompressedKVCache.init` passes neither `perLayerSlotCounts` nor any other new argument, so they all continue to compile and behave identically (every layer sized to `contextLength`, just like before).
- **Dequant zero-fill:** Both dequantizers compute their zero-fill region from `decodeUpper = min(tokenCount, slotCount)` instead of `tokenCount`. This means a layer with `slotCount < tokenCount` will have its tail explicitly zeroed in the output, instead of carrying stale or undefined data.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-compressed-kvcache-per-layer-slot-count.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints for review.
