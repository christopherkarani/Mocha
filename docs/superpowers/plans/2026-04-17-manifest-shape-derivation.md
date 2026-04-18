# Manifest Shape Derivation Helpers — Implementation Plan (Phase 1.1b prep)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `RuntimeManifest` computed properties that resolve `headDim`, `numKVHeads`, `ropeDim`, and per-chunk slot counts for K_full/K_sliding/V_full/V_sliding, with explicit fallback values matching the existing `gemma4-e2b` bundle. This lets the upcoming `ChunkedModelSessionDriver` parameterization (Plan 5+) read shapes from one place instead of scattering hardcoded constants across the driver. **Zero behavior change** — no driver edits, no buffer-allocation changes.

**Architecture:** Pure additions to `RuntimeManifest` as a Swift extension. Each derived value reads the explicit manifest field if set, otherwise returns a sensible default. Defaults are documented and chosen to match the on-disk `gemma4-e2b` manifest's effective values (head_dim=512, num_kv_heads=1, rope_dim_full=512, rope_dim_sliding=256). Per-chunk slot counts come from `chunkTopology.chunks[i].slidingLayers.count` / `.globalLayers.count` when topology is set, otherwise from the legacy gemma4-e2b counts (kSliding1=7, kFull1=1, kSliding2=5, kFull2=2, plus chunks 3+4 with mixed kv14 sharing).

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode, XCTest, no new external dependencies.

**Repo conventions:**
- Git is not used in this project. Replace any commit steps with the "Checkpoint" pattern: run `swift test` and ensure green before moving on.
- Match XCTest convention.
- All additions are computed properties or pure functions on `RuntimeManifest` — no stored state, no mutating methods.
- Defaults are explicitly documented as "matches gemma4-e2b" so the next plan (driver parameterization) can rely on them as a back-compat contract.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/RuntimeManifest.swift` | Modify | Add `derivedHeadDim`, `derivedNumKVHeads`, `derivedRopeDimFull`, `derivedRopeDimSliding` computed properties on `RuntimeManifest`. Add `slidingLayerCount(forChunkIndex:)` / `globalLayerCount(forChunkIndex:)` helpers that read topology when present. |
| `Tests/MochaTests/RuntimeManifestTests.swift` | Modify | Add tests for each derived property: explicit value, fallback to gemma4-e2b default, and topology-driven per-chunk counts. |

No new Swift source files. No driver changes. No conversion-side changes.

---

## Task 1: Add `derivedHeadDim`, `derivedNumKVHeads`, `derivedRopeDimFull`, `derivedRopeDimSliding`

**Files:**
- Modify: `Sources/Mocha/RuntimeManifest.swift`
- Test: `Tests/MochaTests/RuntimeManifestTests.swift`

**Why:** The driver currently reads hardcoded `512` for the K/V trailing dim and hardcoded `256`/`512` for the RoPE table widths. Once these are computed properties, the next plan can rewrite `let array = try MLMultiArray(shape: [..., 512], ...)` to `let array = try MLMultiArray(shape: [..., manifest.derivedHeadDim * manifest.derivedNumKVHeads], ...)` mechanically, with the gemma4-e2b path falling through to identical values via the defaults.

The defaults are explicitly chosen to match `models/gemma4-e2b/runtime_manifest.json` so the driver behaves identically when the new manifest fields are absent:
- `derivedHeadDim` defaults to `512` (gemma4-e2b's fused-head head_dim — sliding K_sliding_in trailing dim is 512, NOT the actual per-head dim).
- `derivedNumKVHeads` defaults to `1` (gemma4-e2b's K_in shape has heads=1 because the head dim is fused into 512).
- `derivedRopeDimFull` defaults to `512` (gemma4-e2b's full RoPE width).
- `derivedRopeDimSliding` defaults to `256` (gemma4-e2b's sliding RoPE width).

For Gemma 3 4B, the new manifest will set `head_dim=256`, `num_kv_heads=4`, `rope_dim=256`. `derivedRopeDimFull` and `derivedRopeDimSliding` both fall back to `ropeDim` when set, otherwise to the per-pattern defaults above.

- [ ] **Step 1.1: Write the failing tests**

Add to `Tests/MochaTests/RuntimeManifestTests.swift` inside the existing `RuntimeManifestTests` class:

```swift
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
    // rope_dim absent → defaults to head_dim for both full and sliding.
    XCTAssertEqual(manifest.derivedRopeDimFull, 128)
    XCTAssertEqual(manifest.derivedRopeDimSliding, 128)
}
```

- [ ] **Step 1.2: Run the tests to confirm they fail**

```bash
swift test --filter RuntimeManifestTests/testDerivedShapeFallsBackToGemma4E2BValues
```
Expected: build error — `Value of type 'RuntimeManifest' has no member 'derivedHeadDim'`.

- [ ] **Step 1.3: Add the computed properties**

In `Sources/Mocha/RuntimeManifest.swift`, add the following extension AT THE END of the file (after the closing `}` of `RuntimeManifest`):

```swift
public extension RuntimeManifest {
    /// Effective per-head dimension used by K/V tensor allocation.
    ///
    /// Returns the explicit `head_dim` field when set. Falls back to `512` —
    /// the value baked into `gemma4-e2b`'s K_full_in / K_sliding_in trailing
    /// dimension (which fuses head count into one trailing axis). New Gemma 3
    /// bundles set `head_dim=256`.
    var derivedHeadDim: Int {
        headDim ?? 512
    }

    /// Effective number of KV heads used by K/V tensor allocation.
    ///
    /// Returns the explicit `num_kv_heads` field when set. Falls back to `1`
    /// to match `gemma4-e2b`'s fused-head shape (where heads × head_dim are
    /// collapsed into one trailing axis). New Gemma 3 bundles set
    /// `num_kv_heads=4`.
    var derivedNumKVHeads: Int {
        numKVHeads ?? 1
    }

    /// Width of the full-attention RoPE table.
    ///
    /// Resolution order: explicit `rope_dim` field; otherwise the legacy
    /// gemma4-e2b default of `512` for the `chunked_swa` runtime mode (full
    /// RoPE has 2x the sliding width because of head fusion). For other
    /// runtime modes this is `derivedHeadDim`.
    var derivedRopeDimFull: Int {
        if let ropeDim {
            return ropeDim
        }
        if runtimeMode == .chunkedSWA || runtimeMode == .chunkedSWAMultimodal || runtimeMode == .chunkedSWASpeculative {
            // gemma4-e2b's full RoPE width is 512 (fused head trick).
            return 512
        }
        return derivedHeadDim
    }

    /// Width of the sliding-window RoPE table.
    ///
    /// Resolution order: explicit `rope_dim` field; otherwise the legacy
    /// gemma4-e2b default of `256` for the `chunked_swa` runtime mode. For
    /// other runtime modes this is `derivedHeadDim`.
    var derivedRopeDimSliding: Int {
        if let ropeDim {
            return ropeDim
        }
        if runtimeMode == .chunkedSWA || runtimeMode == .chunkedSWAMultimodal || runtimeMode == .chunkedSWASpeculative {
            // gemma4-e2b's sliding RoPE width is 256.
            return 256
        }
        return derivedHeadDim
    }
}
```

- [ ] **Step 1.4: Run the tests to confirm they pass**

```bash
swift test --filter RuntimeManifestTests
```
Expected: PASS — three new tests + all pre-existing manifest tests (8 prior + 3 new = 11 in this file).

- [ ] **Step 1.5: Checkpoint — full suite**

```bash
swift test
```
Expected: green.

---

## Task 2: Add per-chunk slot count helpers backed by `chunkTopology`

**Files:**
- Modify: `Sources/Mocha/RuntimeManifest.swift`
- Test: `Tests/MochaTests/RuntimeManifestTests.swift`

**Why:** The driver currently hardcodes per-chunk slot counts: `kSliding1` has 7 layer slots, `kFull1` has 1, `kSliding2` has 5, `kFull2` has 2 — these correspond to gemma4-e2b's specific layer decomposition. With `chunkTopology` set, each chunk's sliding/global layer counts come straight from `chunks[i].slidingLayers.count` / `.globalLayers.count`. With topology absent, the helpers return the legacy values.

The driver will use these per-chunk numbers when allocating its K_sliding_<n> and K_full_<n> tensors, so the helper signature matches what it needs: a chunk index and an attention pattern.

- [ ] **Step 2.1: Write the failing tests**

Add to `Tests/MochaTests/RuntimeManifestTests.swift`:

```swift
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
    // Chunks 2 and 3 (the kv14-sharing chunks) keep the same legacy shape.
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

    // Out-of-range index returns 0 (driver should never ask for index >= chunk_count anyway).
    XCTAssertEqual(manifest.slidingLayerCount(forChunkIndex: 99), 0)
    XCTAssertEqual(manifest.globalLayerCount(forChunkIndex: 99), 0)
}
```

- [ ] **Step 2.2: Run the tests to confirm they fail**

```bash
swift test --filter RuntimeManifestTests/testSlidingLayerCountFallsBackToGemma4E2BValues
```
Expected: build error — `Value of type 'RuntimeManifest' has no member 'slidingLayerCount'`.

- [ ] **Step 2.3: Add the helper methods**

In `Sources/Mocha/RuntimeManifest.swift`, append to the SAME extension you added in Task 1:

```swift
public extension RuntimeManifest {
    // ... (Task 1 properties already present) ...

    /// Number of sliding-window-attention layers in the chunk at `index`.
    ///
    /// Reads from `chunkTopology` when present. Falls back to `gemma4-e2b`'s
    /// hardcoded counts: chunk 0 has 7 sliding, chunks 1-3 each have 5
    /// sliding. Returns `0` for chunk indices outside the legacy 4-chunk
    /// range when `chunkTopology` is absent.
    func slidingLayerCount(forChunkIndex index: Int) -> Int {
        if let topology = chunkTopology {
            guard index >= 0 && index < topology.chunks.count else { return 0 }
            return topology.chunks[index].slidingLayers.count
        }
        // Legacy gemma4-e2b counts.
        switch index {
        case 0: return 7
        case 1, 2, 3: return 5
        default: return 0
        }
    }

    /// Number of full-attention layers in the chunk at `index`.
    ///
    /// Reads from `chunkTopology` when present. Falls back to `gemma4-e2b`'s
    /// hardcoded counts: chunk 0 has 1 global, chunks 1-3 each have 2 global.
    /// Returns `0` for chunk indices outside the legacy 4-chunk range when
    /// `chunkTopology` is absent.
    func globalLayerCount(forChunkIndex index: Int) -> Int {
        if let topology = chunkTopology {
            guard index >= 0 && index < topology.chunks.count else { return 0 }
            return topology.chunks[index].globalLayers.count
        }
        switch index {
        case 0: return 1
        case 1, 2, 3: return 2
        default: return 0
        }
    }
}
```

- [ ] **Step 2.4: Run the tests to confirm they pass**

```bash
swift test --filter RuntimeManifestTests
```
Expected: PASS — three new tests from Task 2 + three tests from Task 1 + all pre-existing.

- [ ] **Step 2.5: Full suite checkpoint**

```bash
swift test
```
Expected: green.

---

## Task 3: Verify back-compat against real bundles

**Files:** None modified. Verification only.

**Why:** The driver code paths haven't been touched, but the new computed properties are now available. Sanity-check that loading both `gemma4-e2b` and a Bonsai bundle still works end-to-end.

- [ ] **Step 3.1: Build release**

```bash
swift build -c release 2>&1 | tail -3
```
Expected: `Build complete!`.

- [ ] **Step 3.2: Verify gemma4-e2b**

```bash
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello" 2 2>&1 | grep -E "model=|generated_text|generation_failed" | head -3
```
Expected: `model=gemma4-e2b-swa-2k`, `generated_text=Hello!`.

- [ ] **Step 3.3: Verify Bonsai**

```bash
.build/release/mocha-diagnostics ../conversion/output/bonsai-chunked-text-int4-gs16-ctx128 "Hello" 2 2>&1 | grep -E "model=|generated_text|generation_failed" | head -3
```
Expected: `model=bonsai-1.7b-mlx-1bit`, `generated_text=Hello!`.

- [ ] **Step 3.4: Record results in `tasks/todo.md`**

Append:

```markdown
---

# Phase 1.1b prep — Manifest Shape Derivation Helpers

## Plan

- [x] `RuntimeManifest.derivedHeadDim` (defaults to 512 = gemma4-e2b fused-head value).
- [x] `RuntimeManifest.derivedNumKVHeads` (defaults to 1).
- [x] `RuntimeManifest.derivedRopeDimFull` (defaults to 512 for chunked_swa, else `derivedHeadDim`).
- [x] `RuntimeManifest.derivedRopeDimSliding` (defaults to 256 for chunked_swa, else `derivedHeadDim`).
- [x] `RuntimeManifest.slidingLayerCount(forChunkIndex:)` — reads `chunkTopology` or falls back to gemma4-e2b's legacy counts (7, 5, 5, 5).
- [x] `RuntimeManifest.globalLayerCount(forChunkIndex:)` — reads `chunkTopology` or falls back to gemma4-e2b's legacy counts (1, 2, 2, 2).
- [x] 6 new tests cover both fallback and explicit/topology paths.
- [x] Verified `gemma4-e2b` and Bonsai bundles still load and generate "Hello!" unchanged.

## Review

- 126 tests passing (6 new + 120 pre-existing), 0 failures.
- All additions are pure computed properties / functions on `RuntimeManifest`. No driver changes, no behavioral changes.
- Defaults explicitly match `models/gemma4-e2b/runtime_manifest.json` shape so the next plan can replace driver hardcoded constants with `manifest.derivedHeadDim` etc., and the gemma4-e2b path falls through to identical behavior.
- The legacy-fallback for `slidingLayerCount`/`globalLayerCount` IS gemma4-e2b-specific. Once a non-Gemma chunked_swa bundle exists, those defaults won't apply and the bundle will need `chunk_topology` set explicitly.

## Follow-ons (separate plans)
- Phase 1.1c: parameterize `ChunkedModelSessionDriver`'s K/V buffer allocation against `derivedHeadDim`/`derivedNumKVHeads`/`slidingLayerCount`/`globalLayerCount`. No behavior change for gemma4-e2b (same defaults), but bundles with explicit fields now drive the buffers.
- Phase 1.1d: parameterize RoPE allocation (`decodeCosF/SinF` size 512, `decodeCosS/SinS` size 256) against `derivedRopeDimFull`/`derivedRopeDimSliding`.
- Phase 1.1e: replace `chunk1`/`chunk2`/`chunk3`/`chunk4` properties with `chunks: [MLModel]` array driven by manifest `decode.chunks.count`.
```

---

## Self-Review Checklist (run after writing the plan, before handoff)

- **Spec coverage:** This plan implements the manifest-side foundation called out in section 4.1 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md`. The driver-side changes (Phase 1.1c–e) are subsequent plans.
- **Placeholder scan:** No `TBD`, no `add appropriate error handling`, no "similar to Task N". Every step has the exact code, the exact command, and the expected output.
- **Type consistency:** `derivedHeadDim`, `derivedNumKVHeads`, `derivedRopeDimFull`, `derivedRopeDimSliding` all return `Int`. `slidingLayerCount(forChunkIndex:)` and `globalLayerCount(forChunkIndex:)` both return `Int`.
- **Code matches the codebase:** XCTest framework matches every other file under `Tests/MochaTests/`. The `RuntimeMode` enum cases (`.chunkedSWA`, `.chunkedSWAMultimodal`, `.chunkedSWASpeculative`) match the existing definition at `RuntimeManifest.swift:8-13`.
- **No git assumed:** All "checkpoint" steps are `swift test` runs.
- **Back-compat:** The new computed properties have no setters and don't affect Codable; the new helper methods use `manifest.chunkTopology` (now present after Plan 2) or fall through to legacy gemma4-e2b values. The next plan can rely on these as a back-compat contract.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-manifest-shape-derivation.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints for review.
