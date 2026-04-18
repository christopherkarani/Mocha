# Driver Buffer Allocation Parameterization — Implementation Plan (Phase 1.1c)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace hardcoded buffer-dimension constants in `ChunkedModelSessionDriver.swift` with values derived from `RuntimeManifest`, so the driver works correctly for any model the manifest describes — not just `gemma4-e2b`.

**Architecture:** Two surgical edits inside `ChunkedModelSessionDriver.init`. First, the `zeros(slots:sequenceLength:)` local helper's hardcoded trailing dim `512` is replaced with a `trailingDim` parameter whose value comes from `manifest.derivedHeadDim * manifest.derivedNumKVHeads` (resolves to `512 * 1 = 512` for gemma4-e2b, unchanged). Second, the eight per-chunk slot literals (`kSliding1` slots=7, `vSliding1` slots=7, `kFull1` slots=1, `vFull1` slots=1, `kSliding2` slots=5, `vSliding2` slots=5, `kFull2` slots=2, `vFull2` slots=2) are replaced with calls to `manifest.slidingLayerCount(forChunkIndex:)` and `manifest.globalLayerCount(forChunkIndex:)` (which return exactly those same values for gemma4-e2b via the legacy fallback). No behavioral change for any existing bundle; the substitution is a pure algebraic identity on the gemma4-e2b path.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode (`.swiftLanguageMode(.v5)`), Swift Package Manager, XCTest (matches the existing convention in `Tests/MochaTests/`), Core ML, no new external dependencies.

**Repo conventions:**
- Git is not used in this project. Replace any `git commit` steps with the "Checkpoint" pattern: run `swift test` and confirm green before moving on.
- Match existing test framework: every file under `Tests/MochaTests/` uses `import XCTest` + `XCTestCase`. New tests go in a new file `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`.
- `RuntimeManifest` helpers (`derivedHeadDim`, `derivedNumKVHeads`, `slidingLayerCount(forChunkIndex:)`, `globalLayerCount(forChunkIndex:)`) are already implemented and tested as of Plan 1.1b. Do NOT re-implement them.
- ANE placement is a hard invariant: verify with `tasks/baselines/gemma4-e2b-2k-ane-baseline.json` before and after driver changes (see Risk 1 below).
- Existing gemma4-e2b tests must remain green — this is the load-bearing back-compat invariant called out in `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` section 5 (P1.1).

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | Replace trailing dim `512` literal with `trailingDim` param; replace 8 slot-count literals with manifest helpers |
| `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift` | Create | Unit tests for the new `kvTrailingDim(for:)` helper and per-chunk slot count paths; no real `MLModel` required |
| `tasks/todo.md` | Append | Phase 1.1c review block |

---

## Task 1: Expose a testable `kvTrailingDim(for:)` static helper and parameterize the `zeros` trailing dim

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Create: `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`

**Why:** The `zeros(slots:sequenceLength:)` helper inside `ChunkedModelSessionDriver.init` is a local function — it cannot be unit-tested without constructing a full driver (which needs real `MLModel` objects). The fix is to extract the trailing-dim computation into a `internal static func kvTrailingDim(for manifest: RuntimeManifest) -> Int` that can be tested directly with a synthetic manifest. The local `zeros` function then calls this helper for its shape argument. Because the helper is `internal` (not `private`), the test target can access it without needing `@testable import Mocha` tricks beyond what already exists.

- [ ] **Step 1.1: Write the failing test**

Create `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`:

```swift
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

    // MARK: - Helper

    private func makeManifest(json: String) throws -> RuntimeManifest {
        let data = Data(json.utf8)
        return try JSONDecoder().decode(RuntimeManifest.self, from: data)
    }
}
```

- [ ] **Step 1.2: Run the test to confirm it fails**

```bash
swift test --filter ChunkedModelSessionDriverShapeTests/testKVTrailingDimDefaultsToGemma4E2BValue 2>&1 | tail -5
```

Expected: build error — `Type 'ChunkedModelSessionDriver' has no member 'kvTrailingDim'`.

- [ ] **Step 1.3: Implement `kvTrailingDim(for:)` and update `zeros`**

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, make two changes.

**Change A — add the static helper** before or after the existing `init` (outside it, as a top-level member of the class/struct). The helper belongs in the same file so it is adjacent to the allocation code it drives:

```swift
// BEFORE (does not exist yet):
// (no kvTrailingDim member)

// AFTER — add this as an internal static method on ChunkedModelSessionDriver:
/// Returns the K/V tensor trailing dimension for a given manifest.
///
/// This is `manifest.derivedHeadDim * manifest.derivedNumKVHeads`. For
/// `gemma4-e2b` (no explicit `head_dim`/`num_kv_heads` in manifest) this
/// resolves to `512 * 1 = 512`, identical to the previous hardcoded value.
/// For Gemma 3 4B (`head_dim=256`, `num_kv_heads=4`) it returns `1024`.
static func kvTrailingDim(for manifest: RuntimeManifest) -> Int {
    manifest.derivedHeadDim * manifest.derivedNumKVHeads
}
```

**Change B — update the local `zeros` closure inside `init`**.

Current code at lines ~522-529:

```swift
func zeros(slots: Int, sequenceLength: Int) throws -> MLMultiArray {
    let array = try MLMultiArray(
        shape: [NSNumber(value: slots), 1, NSNumber(value: sequenceLength), 512],
        dataType: .float16
    )
    memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
    return array
}
```

Replace with:

```swift
let trailingDim = ChunkedModelSessionDriver.kvTrailingDim(for: bundle.manifest)
func zeros(slots: Int, sequenceLength: Int) throws -> MLMultiArray {
    let array = try MLMultiArray(
        shape: [
            NSNumber(value: slots),
            1,
            NSNumber(value: sequenceLength),
            NSNumber(value: trailingDim)
        ],
        dataType: .float16
    )
    memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
    return array
}
```

Note: `trailingDim` is a `let` constant captured by the local `zeros` closure. The closure captures it by value (Swift closure semantics for `let` captures), so this is zero-overhead — no heap allocation, no per-call recomputation.

- [ ] **Step 1.4: Run tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverShapeTests 2>&1 | tail -10
```

Expected: `Executed 3 tests, with 0 failures (0 unexpected) in ... seconds`.

- [ ] **Step 1.5: Checkpoint — full suite**

```bash
swift test 2>&1 | tail -5
```

Expected: green. If any pre-existing test fails for a reason unrelated to this change (e.g., requires a bundle on disk), record it in `tasks/todo.md` under "Phase 1.1c — pre-existing flake" and continue.

---

## Task 2: Replace per-chunk slot count literals with manifest helper calls

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`

**Why:** Lines ~531-538 allocate eight K/V buffers using hardcoded integer literals for slot counts. Those literals encode gemma4-e2b's specific layer decomposition (chunk0: 7 sliding + 1 global, chunk1: 5 sliding + 2 global, chunks 2/3: 5 sliding + 2 global each). Replacing them with `manifest.slidingLayerCount(forChunkIndex:)` and `manifest.globalLayerCount(forChunkIndex:)` makes the slot counts manifest-driven while preserving identical behavior for gemma4-e2b, whose manifest has no `chunk_topology` and therefore falls through to those exact legacy values.

A note on the `kv14`/chunk3+chunk4 sharing pattern in gemma4-e2b: chunks 2 and 3 (0-indexed) share the same `kFull2`/`vFull2` buffer (the "kv14 pattern" where chunk3 reads chunk1's K/V outputs). This plan parameterizes only the buffer *allocation* slot counts, not the sharing wiring itself. The sharing wiring (which chunk's buffer is passed as input to which chunk's prediction call) is OUT OF SCOPE and must not be touched. The slot counts for chunks 2 and 3 are the same as chunk 1 (both return 5 sliding + 2 global from the manifest fallback), so the allocation is correct as long as the sharing wiring is left intact.

The four allocation lines that use chunk2's slot counts (indices 1, 2, 3 via the manifest helpers) must each independently call the helper — there is no further simplification here because the driver's existing stored properties `kSliding1`, `vSliding1`, `kFull1`, `vFull1`, `kSliding2`, `vSliding2`, `kFull2`, `vFull2` each correspond to exactly one helper call.

- [ ] **Step 2.1: Write the failing tests**

Add to `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`, inside the existing `ChunkedModelSessionDriverShapeTests` class:

```swift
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
```

- [ ] **Step 2.2: Run the tests to confirm they pass (they use manifest helpers only)**

```bash
swift test --filter ChunkedModelSessionDriverShapeTests/testSlotCountFallbackMatchesGemma4E2BHardcodes 2>&1 | tail -5
```

Expected: `Executed 1 test, with 0 failures`. These tests exercise only manifest helpers and `kvTrailingDim` (already implemented), so they pass immediately. This is intentional: the tests are written to confirm what the manifest layer guarantees, before the driver wiring is changed.

- [ ] **Step 2.3: Implement — replace the 8 slot-count literals**

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, find the 8 buffer allocation lines (currently at ~531-538). Replace them as follows.

Current code:

```swift
self.kSliding1 = try zeros(slots: 7, sequenceLength: self.slidingWindow)
self.vSliding1 = try zeros(slots: 7, sequenceLength: self.slidingWindow)
self.kFull1 = try zeros(slots: 1, sequenceLength: self.fullKVLength)
self.vFull1 = try zeros(slots: 1, sequenceLength: self.fullKVLength)
self.kSliding2 = try zeros(slots: 5, sequenceLength: self.slidingWindow)
self.vSliding2 = try zeros(slots: 5, sequenceLength: self.slidingWindow)
self.kFull2 = try zeros(slots: 2, sequenceLength: self.fullKVLength)
self.vFull2 = try zeros(slots: 2, sequenceLength: self.fullKVLength)
```

Replace with:

```swift
// Slot counts are now manifest-driven. For gemma4-e2b (no chunk_topology in
// manifest), the helpers fall back to the same legacy values:
//   chunk 0: slidingLayerCount=7, globalLayerCount=1
//   chunk 1: slidingLayerCount=5, globalLayerCount=2
// Behavior is therefore identical for all existing bundles.
let manifest = bundle.manifest
self.kSliding1 = try zeros(slots: manifest.slidingLayerCount(forChunkIndex: 0),
                            sequenceLength: self.slidingWindow)
self.vSliding1 = try zeros(slots: manifest.slidingLayerCount(forChunkIndex: 0),
                            sequenceLength: self.slidingWindow)
self.kFull1    = try zeros(slots: manifest.globalLayerCount(forChunkIndex: 0),
                            sequenceLength: self.fullKVLength)
self.vFull1    = try zeros(slots: manifest.globalLayerCount(forChunkIndex: 0),
                            sequenceLength: self.fullKVLength)
self.kSliding2 = try zeros(slots: manifest.slidingLayerCount(forChunkIndex: 1),
                            sequenceLength: self.slidingWindow)
self.vSliding2 = try zeros(slots: manifest.slidingLayerCount(forChunkIndex: 1),
                            sequenceLength: self.slidingWindow)
self.kFull2    = try zeros(slots: manifest.globalLayerCount(forChunkIndex: 1),
                            sequenceLength: self.fullKVLength)
self.vFull2    = try zeros(slots: manifest.globalLayerCount(forChunkIndex: 1),
                            sequenceLength: self.fullKVLength)
```

Note: `let manifest = bundle.manifest` may already be bound earlier in `init`; if so, remove the re-binding and use the existing binding. Check the surrounding context before applying this change.

- [ ] **Step 2.4: Run tests to confirm they pass**

```bash
swift test --filter ChunkedModelSessionDriverShapeTests 2>&1 | tail -10
```

Expected: `Executed 6 tests, with 0 failures` (3 from Task 1 + 3 from Task 2).

- [ ] **Step 2.5: Checkpoint — full suite**

```bash
swift test 2>&1 | tail -5
```

Expected: green. A pre-existing test that constructs a real `ChunkedModelSessionDriver` against `gemma4-e2b` (if present) must also pass — its slot counts and buffer shapes are unchanged because the manifest fallback returns the identical legacy values.

---

## Task 3: Real-bundle smoke test and ANE tripwire verification

**Files:** None modified. This task is measurement only.

**Why:** Buffer allocation is a shape operation that feeds directly into `MLModel.prediction(from:)`. If the `MLMultiArray` shape changes (even subtly), Core ML will reject the input at prediction time. More critically, if the shape inference changes, Core ML may re-route some ops from the ANE to the CPU/GPU — the ANE preservation requirement is the user's explicit standing gate (documented in `../docs/REWRITE_SPEC.md` and `tasks/todo.md`). This task verifies the end-to-end path with the real `gemma4-e2b` bundle and asserts the ANE tripwire has not regressed.

**Prerequisite:** `tasks/baselines/gemma4-e2b-2k-ane-baseline.json` must exist (produced by Plan 1.0). If it does not, run Step 3.2 first (capture) before Step 3.3 (tripwire).

- [ ] **Step 3.1: Build release**

```bash
swift build -c release 2>&1 | tail -3
```

Expected: `Build complete!`.

- [ ] **Step 3.2: Verify generation is unchanged**

```bash
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello" 2 2>&1 \
    | grep -E "model=|generated_text|generation_failed" | head -3
```

Expected output (exact):
```
model=gemma4-e2b-swa-2k
generated_text=Hello!
```

If `generation_failed` appears, STOP and investigate before proceeding. A slot-count mismatch will surface here as a `CoreML prediction failed` error — it means the `slidingLayerCount`/`globalLayerCount` helper returned a different value than expected, or a `let manifest` re-binding shadowed the correct one.

- [ ] **Step 3.3: Verify the ANE tripwire passes**

```bash
.build/release/mocha-benchmark \
    ../models/gemma4-e2b "Hello." 8 2 \
    --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json \
    --max-ane-drop-percent 2.0 2>&1 \
    | grep -E "benchmark_assertions|benchmark_assertion_failed"
```

Expected: `benchmark_assertions=passed`. If `benchmark_assertion_failed` appears with an ANE drop for any chunk, STOP and record the specific chunk name, the baseline percent, and the current percent in `tasks/todo.md` before doing anything else. This is the ANE preservation hard gate (see Risk 1 below).

- [ ] **Step 3.4: Append Phase 1.1c review block to `tasks/todo.md`**

Append the following at the end of `tasks/todo.md`:

```markdown
---

# Phase 1.1c — Driver Buffer Allocation Parameterization

## Plan

- [x] Add `ChunkedModelSessionDriver.kvTrailingDim(for:)` static helper — returns `manifest.derivedHeadDim * manifest.derivedNumKVHeads` (resolves to 512 for gemma4-e2b).
- [x] Replace `zeros(slots:sequenceLength:)` trailing dim literal `512` with `trailingDim` from the new helper.
- [x] Replace 8 per-chunk slot-count literals with `manifest.slidingLayerCount(forChunkIndex:)` / `manifest.globalLayerCount(forChunkIndex:)`.
- [x] 6 unit tests in `ChunkedModelSessionDriverShapeTests` (no real `MLModel` required).
- [x] Real-bundle smoke test: `mocha-diagnostics ../models/gemma4-e2b "Hello" 2` → `generated_text=Hello!`.
- [x] ANE tripwire: `--ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json --max-ane-drop-percent 2.0` → `benchmark_assertions=passed`.

## Review

<!-- Fill in after execution: test count, measured trailingDim for gemma4-e2b, ANE baseline delta -->
- Tests: __ passing, 0 failures.
- `kvTrailingDim` for gemma4-e2b manifest: 512 (expected 512 ✓).
- ANE drop vs baseline: max __ points across all chunks (threshold 2.0).
- No regressions in existing suite.
```

---

## Risks

### Risk 1 — ANE op placement sensitive to `MLMultiArray` shape

**Description:** Core ML's compute-unit dispatch (ANE vs CPU vs GPU) is sensitive to tensor shapes. If `trailingDim` evaluates to anything other than `512` for a `gemma4-e2b` bundle, the `MLModel.prediction(from:)` call will fail immediately with a shape mismatch — this is caught at Step 3.2. However, a subtler risk exists: if a shape changes in a way Core ML accepts silently but reroutes to a different compute unit, the ANE percentage will drop.

**Mitigation:** The `kvTrailingDim` helper is a pure algebraic identity on the gemma4-e2b path (`512 * 1 = 512`). The `slidingLayerCount`/`globalLayerCount` helpers are tested to return the exact same integers as the previous literals. The ANE tripwire in Step 3.3 catches any silent rerouting with a 2-point tolerance. If the tripwire fires, do NOT proceed to subsequent plans; investigate the shape diff first.

### Risk 2 — `kv14`/chunk3+chunk4 sharing wiring must not be touched

**Description:** In gemma4-e2b, chunks 2 and 3 (0-indexed) share `kFull2`/`vFull2` buffers in the prediction call. This "kv14 pattern" is wired at the prediction call site, NOT at the buffer allocation site. This plan changes only allocation — the prediction wiring is unchanged and out of scope. Misreading the sharing pattern and accidentally changing prediction inputs is the most likely human error in this change.

**Mitigation:** Make ONLY the 8 allocation lines and the `zeros` helper changes described above. Do not touch any line that passes `kFull2`/`vFull2` as named arguments to `chunk3.prediction(from:)` or `chunk4.prediction(from:)`. If a diff review shows any prediction-call lines changed, revert those immediately.

### Risk 3 — `let manifest` double-binding

**Description:** The `init` body may already have a `let manifest = bundle.manifest` binding before the buffer allocation section. If Step 2.3's code adds a second `let manifest = bundle.manifest`, Swift will emit a "immutable value 'manifest' was never used" warning for one of them, or — worse — the inner binding silently shadows the outer one if they are at different scope depths.

**Mitigation:** Before applying Step 2.3, grep for `let manifest` inside `ChunkedModelSessionDriver.init`. If a binding already exists, remove the new binding from the patch and use the existing variable name.

---

## Self-Review Checklist

- **Spec coverage:** This plan implements the buffer-allocation portion of section 4.1 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md`. Specifically: "`zeros(slots:sequenceLength:)` helper ... becomes `func zeros(slots:Int, sequenceLength:Int, trailingDim:Int)`" and "per-chunk K/V buffer allocations ... slot counts read from `manifest.slidingLayerCount(forChunkIndex:)` and `manifest.globalLayerCount(forChunkIndex:)`". RoPE shape literals (256/512 at lines ~568-571) and the chunk1-4 property structure are out of scope (Plans 1.1d and 1.1e respectively).
- **Placeholder scan:** No `TBD`, no "add appropriate error handling", no "similar to Task N". Every step shows the exact before/after Swift snippet, the exact command, and the expected output.
- **Type consistency:** `kvTrailingDim(for:)` returns `Int`. The `NSNumber(value: trailingDim)` conversion is the same pattern used by every other shape axis in the `zeros` function. `slidingLayerCount(forChunkIndex:)` and `globalLayerCount(forChunkIndex:)` both return `Int`, matching the `slots:` parameter of `zeros`.
- **Code matches the codebase:** XCTest + `XCTestCase` matches all existing test files under `Tests/MochaTests/`. `@testable import Mocha` is consistent with other test files. The `internal static func` visibility is consistent with how other static helpers are exposed in the module for testing. The comment style (`// Slot counts are now manifest-driven.`) matches the existing driver source.
- **No git assumed:** All "checkpoint" steps are `swift test` or `swift build` runs. The final deliverable is confirmed by `benchmark_assertions=passed`.
- **Back-compat:** For every existing bundle (gemma4-e2b, Bonsai): `kvTrailingDim` returns 512 (manifest has no explicit fields → `512 * 1`); `slidingLayerCount(forChunkIndex:0)` returns 7, `globalLayerCount(forChunkIndex:0)` returns 1, `slidingLayerCount(forChunkIndex:1)` returns 5, `globalLayerCount(forChunkIndex:1)` returns 2 — matching the previous hardcoded values exactly. Zero behavioral change.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-driver-buffer-parameterization.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration. Task 1 and Task 2 are independent enough that Task 2 can be started by a second subagent once Task 1's static helper is in place and Task 1's tests are green.
2. **Inline Execution** — Execute tasks sequentially in this session using `superpowers:executing-plans`, with `swift test` checkpoints between tasks.
