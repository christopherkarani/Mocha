# Driver RoPE Allocation Parameterization — Implementation Plan (Phase 1.1d)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the six hardcoded RoPE width literals in `ChunkedModelSessionDriver.swift` (`256` for sliding and `512` for full) with manifest-derived values from `manifest.derivedRopeDimSliding` and `manifest.derivedRopeDimFull`. For the existing `gemma4-e2b` bundle these helpers return `256` and `512` respectively, so the behaviour is **byte-for-byte identical** after this change. New bundles (e.g. Gemma 3 4B with `rope_dim=256`) will automatically receive the correct shapes without any code changes.

**Architecture:** All six literal sites live in one function (`init(bundle:preloaded:)` of `ChunkedModelSessionDriver`) across two groups: decode RoPE allocations (lines 568–571) and prefill RoPE allocations (lines 589–603) plus their corresponding `fillRopeArray` call-sites (lines 657–660). Both groups read from the same two manifest-derived values. The change is purely mechanical — the manifest helper layer (Phase 1.1b prep, now shipped) already provides `derivedRopeDimSliding` and `derivedRopeDimFull` with the correct gemma4-e2b fallbacks.

A guard-and-verify step at init time compares the manifest-derived dim against the actual Core ML model input description for `cos_sliding` / `cos_full` (if those inputs exist), and throws `MochaRuntimeError.invalidModelDescription` if they disagree, catching shape-mismatch bugs at load time rather than at the first predict call.

**Phase 1.1d is NOT:**
- K/V buffer trailing dim parameterization (`zeros()` at line 524, `kvMapChunk*` at lines 1590–1613, `fallbackShape: [1,1,1,512]` at lines 624–649) — those are K/V head dims, not RoPE dims; they belong to Phase 1.1c.
- Chunk array refactor (`chunk1`/`chunk2`/`chunk3`/`chunk4` → `chunks: [MLModel]`) — Phase 1.1e.
- Conversion-side RoPE table generation for new models — Phase 1.3.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode (`.swiftLanguageMode(.v5)`), Swift Package Manager, XCTest (matches every existing test file under `Tests/MochaTests/`), Core ML, no new external dependencies.

**Repo conventions:**
- Git is not used in this project. Substitute every "git commit" step with the checkpoint pattern: run `swift test` and verify green before moving on.
- Match the XCTest framework and `XCTestCase` subclass convention used by every existing file under `Tests/MochaTests/`.
- Match the diagnostic-note key style: lowercase, dotted, snake-case suffix.
- Backwards compatibility: `gemma4-e2b` must still load and generate "Hello!" unchanged after every task. This is the load-bearing invariant.
- `derivedRopeDimSliding` and `derivedRopeDimFull` are already available as of the Phase 1.1b prep plan (shipped). Do not re-implement them here.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | Replace the six hardcoded `256`/`512` RoPE width literals with `manifest.derivedRopeDimSliding` / `manifest.derivedRopeDimFull`. Add `inferRopeDim` local helper that verifies manifest values against actual Core ML input descriptions at init time. |
| `Tests/MochaTests/RuntimeManifestTests.swift` | Modify | Add a static helper `deriveRopeDimensions(from:)` test that exercises the public manifest API in isolation, so the dims can be unit-tested without instantiating any `MLModel`. |
| `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift` | Create | New test file. Tests the `deriveRopeDimensions(from:)` static helper exposed by the driver, and verifies that the manifest values surface as expected for both gemma4-e2b-style (default-path) and explicit-field manifests. |
| `Mocha/tasks/todo.md` | Append | Phase 1.1d review block after Task 3. |

No conversion-side changes. No changes to `DenseChunkedModelSessionDriver.swift`. No changes to `RuntimeManifest.swift` (helpers already shipped in Phase 1.1b prep).

---

## Task 1: Parameterize sliding RoPE arrays (`decodeCosS` / `decodeSinS` and `prefillCosS` / `prefillSinS`)

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/RuntimeManifestTests.swift` (add `deriveRopeDimensions` coverage)
- Create: `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`

**Why:** The sliding RoPE dim (`256` for gemma4-e2b) is used in four places in the init: `decodeCosS`, `decodeSinS`, `prefillCosS`, `prefillSinS`. Replacing them with `manifest.derivedRopeDimSliding` makes the sliding-window RoPE shape follow the manifest for any future bundle while producing the same value for gemma4-e2b.

The test strategy is to expose a `static func deriveRopeDimensions(from:) -> (sliding: Int, full: Int)` private-internal helper on the driver that the test can call with a synthetic manifest. This keeps the test entirely bundle-free.

### Step 1.1: Write the failing test

Create `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`:

```swift
import XCTest
@testable import Mocha

final class ChunkedModelSessionDriverShapeTests: XCTestCase {

    // MARK: - Helpers

    private func makeManifest(json: String) throws -> RuntimeManifest {
        let data = try XCTUnwrap(json.data(using: .utf8))
        return try JSONDecoder().decode(RuntimeManifest.self, from: data)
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
}
```

Run from `/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha`:
```bash
swift test --filter ChunkedModelSessionDriverShapeTests/testDeriveRopeDimensionsGemma4E2BDefaults
```
**Expected:** build error — `type 'ChunkedModelSessionDriver' has no member 'deriveRopeDimensions'`.

### Step 1.2: Add `deriveRopeDimensions(from:)` static helper to the driver

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, add the following **before** the closing `}` of the `ChunkedModelSessionDriver` class (place it after the `TurboQuantProfileAccumulator` struct, before `private let chunk1:`):

**Before (no such function exists):**

```swift
// (no deriveRopeDimensions exists)
```

**After (add at the end of the class body, after the last private function):**

```swift
// MARK: - Shape derivation (testable without MLModel)

/// Returns the manifest-derived RoPE trailing dimensions for sliding-window
/// and full-attention tables. This is a static helper so tests can call it
/// with a synthetic manifest without instantiating any MLModel or
/// MLMultiArray.
///
/// - Parameter manifest: the bundle's `RuntimeManifest`.
/// - Returns: `(sliding: Int, full: Int)` where each value is the width
///   (number of Float16 elements) of one RoPE row for that attention pattern.
static func deriveRopeDimensions(from manifest: RuntimeManifest) -> (sliding: Int, full: Int) {
    return (sliding: manifest.derivedRopeDimSliding, full: manifest.derivedRopeDimFull)
}
```

Run:
```bash
swift test --filter ChunkedModelSessionDriverShapeTests
```
**Expected:** all three new tests PASS.

### Step 1.3: Parameterize sliding RoPE allocations and fill calls

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, inside `init(bundle:preloaded:)`:

**Before (lines 568–569, decode sliding):**
```swift
self.decodeCosS = try MLMultiArray(shape: [1, 1, 1, 256], dataType: .float16)
self.decodeSinS = try MLMultiArray(shape: [1, 1, 1, 256], dataType: .float16)
```

**After:**
```swift
let ropeDimSliding = NSNumber(value: bundle.manifest.derivedRopeDimSliding)
self.decodeCosS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
self.decodeSinS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
```

**Before (lines 589–595, prefill sliding):**
```swift
self.prefillCosS = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), 256],
    dataType: .float16
)
self.prefillSinS = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), 256],
    dataType: .float16
)
```

**After:**
```swift
self.prefillCosS = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimSliding],
    dataType: .float16
)
self.prefillSinS = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimSliding],
    dataType: .float16
)
```

**Before (lines 657–658, prefill fillRopeArray calls for sliding):**
```swift
fillRopeArray(self.prefillCosS, table: ropeTables?.slidingCos, rowWidth: 256, sequenceLength: self.prefillSequenceLength)
fillRopeArray(self.prefillSinS, table: ropeTables?.slidingSin, rowWidth: 256, sequenceLength: self.prefillSequenceLength)
```

**After:**
```swift
fillRopeArray(self.prefillCosS, table: ropeTables?.slidingCos, rowWidth: bundle.manifest.derivedRopeDimSliding, sequenceLength: self.prefillSequenceLength)
fillRopeArray(self.prefillSinS, table: ropeTables?.slidingSin, rowWidth: bundle.manifest.derivedRopeDimSliding, sequenceLength: self.prefillSequenceLength)
```

Run:
```bash
swift build -c debug 2>&1 | tail -5
```
**Expected:** `Build complete!`

### Step 1.4: Checkpoint — full test suite

```bash
swift test
```
**Expected:** green. All pre-existing tests pass. If a test requires a real bundle on disk and is skipped, that is not a failure — note it and continue.

---

## Task 2: Parameterize full RoPE arrays (`decodeCosF` / `decodeSinF` and `prefillCosF` / `prefillSinF`) and add init-time shape verification

**Files:**
- Modify: `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`
- Modify: `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift`

**Why:** The full RoPE dim (`512` for gemma4-e2b) is used in four places: `decodeCosF`, `decodeSinF`, `prefillCosF`, `prefillSinF`, and the `fillRopeArray` calls for those arrays. Task 1 introduced `ropeDimSliding`; this task introduces `ropeDimFull` symmetrically and adds the model-input verification guard.

**Risk:** A chunk model compiled with a hard-wired RoPE input shape of width 512 will fail at predict time if Swift passes a 256-wide tensor. The mitigation is an `inferRopeDim` local helper (mirroring the existing `inferSequenceLength` pattern) that reads the actual shape from `chunk1`'s `cos_full` input description (axis 3), and throws `MochaRuntimeError.invalidModelDescription` at load time if it disagrees with `manifest.derivedRopeDimFull`. The manifest value is treated as an *upper bound / hint*; the model description is authoritative when present.

### Step 2.1: Write the failing test for the full-RoPE path

Add to `Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift` inside the existing `ChunkedModelSessionDriverShapeTests` class:

```swift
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
```

Run:
```bash
swift test --filter ChunkedModelSessionDriverShapeTests/testDeriveRopeDimensionsSlidingAndFullAreIndependent
```
**Expected:** PASS immediately (the helper already returns both dims, the tests just validate the relationship). If they fail, fix `deriveRopeDimensions` before continuing.

### Step 2.2: Add `inferRopeDim` local helper inside `init`

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, inside `init(bundle:preloaded:)`, add the following local function immediately after the existing `inferSequenceLength` local function (around line 379):

**Before (after `inferSequenceLength` closing `}`):**
```swift
        func validateDecodeTokenStep(_ model: MLModel, label: String) throws {
```

**After (insert between the two functions):**
```swift
        /// Reads the actual RoPE trailing-dim from a model input description.
        /// Returns `manifestDim` when the input is absent or has no shape
        /// constraint — the manifest value is used as the allocation hint and
        /// the model is assumed to accept whatever we pass.
        ///
        /// Throws `MochaRuntimeError.invalidModelDescription` when the model
        /// exposes a concrete shape AND that shape disagrees with `manifestDim`.
        /// This catches bundle/manifest mismatches at load time rather than at
        /// the first predict call.
        func inferRopeDim(
            model: MLModel,
            inputName: String,
            manifestDim: Int,
            label: String
        ) throws -> Int {
            guard
                let desc = model.modelDescription.inputDescriptionsByName[inputName],
                let constraint = desc.multiArrayConstraint
            else {
                return manifestDim
            }
            let shape = constraint.shape
            guard shape.count >= 4 else { return manifestDim }
            let modelDim = shape[3].intValue
            guard modelDim > 0 else { return manifestDim }
            guard modelDim == manifestDim else {
                throw MochaRuntimeError.invalidModelDescription(
                    "\(label): manifest derivedRopeDim=\(manifestDim) but model '\(inputName)' axis 3 = \(modelDim)"
                )
            }
            return modelDim
        }

        func validateDecodeTokenStep(_ model: MLModel, label: String) throws {
```

### Step 2.3: Call `inferRopeDim` after chunks are loaded, capture verified dims

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, inside `init(bundle:preloaded:)`, immediately after the `slidingWindow = inferSequenceLength(...)` block and before `self.decodeContextLength = ...`, add:

**Before (around line 493, after `slidingWindow` is inferred):**
```swift
        self.decodeContextLength = chunk4ContextLength
        self.fullKVLength = fullKVLength
```

**After:**
```swift
        // Verify manifest-derived RoPE dims against actual chunk1 input shapes.
        // inferRopeDim returns the manifest value when the model has no concrete
        // shape constraint, and throws if the model has a different concrete shape.
        let verifiedRopeDimSliding = try inferRopeDim(
            model: self.chunk1,
            inputName: "cos_sliding",
            manifestDim: bundle.manifest.derivedRopeDimSliding,
            label: "chunk1"
        )
        let verifiedRopeDimFull = try inferRopeDim(
            model: self.chunk1,
            inputName: "cos_full",
            manifestDim: bundle.manifest.derivedRopeDimFull,
            label: "chunk1"
        )

        self.decodeContextLength = chunk4ContextLength
        self.fullKVLength = fullKVLength
```

### Step 2.4: Parameterize full RoPE allocations and fill calls using `verifiedRopeDimFull`

In `Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift`, inside `init(bundle:preloaded:)`:

The `ropeDimSliding` constant introduced in Task 1.3 now needs a counterpart `ropeDimFull`. Update both the Task 1 binding and add the full counterpart, using the verified values just computed:

**Before (after Task 1 changes, around line 568):**
```swift
let ropeDimSliding = NSNumber(value: bundle.manifest.derivedRopeDimSliding)
self.decodeCosS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
self.decodeSinS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
self.decodeCosF = try MLMultiArray(shape: [1, 1, 1, 512], dataType: .float16)
self.decodeSinF = try MLMultiArray(shape: [1, 1, 1, 512], dataType: .float16)
```

**After (replace those four lines with):**
```swift
let ropeDimSliding = NSNumber(value: verifiedRopeDimSliding)
let ropeDimFull    = NSNumber(value: verifiedRopeDimFull)
self.decodeCosS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
self.decodeSinS = try MLMultiArray(shape: [1, 1, 1, ropeDimSliding], dataType: .float16)
self.decodeCosF = try MLMultiArray(shape: [1, 1, 1, ropeDimFull], dataType: .float16)
self.decodeSinF = try MLMultiArray(shape: [1, 1, 1, ropeDimFull], dataType: .float16)
```

**Before (lines 597–603, prefill full):**
```swift
self.prefillCosF = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), 512],
    dataType: .float16
)
self.prefillSinF = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), 512],
    dataType: .float16
)
```

**After:**
```swift
self.prefillCosF = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimFull],
    dataType: .float16
)
self.prefillSinF = try MLMultiArray(
    shape: [1, 1, NSNumber(value: self.prefillSequenceLength), ropeDimFull],
    dataType: .float16
)
```

**Before (lines 659–660, prefill fillRopeArray calls for full):**
```swift
fillRopeArray(self.prefillCosF, table: ropeTables?.fullCos, rowWidth: 512, sequenceLength: self.prefillSequenceLength)
fillRopeArray(self.prefillSinF, table: ropeTables?.fullSin, rowWidth: 512, sequenceLength: self.prefillSequenceLength)
```

**After:**
```swift
fillRopeArray(self.prefillCosF, table: ropeTables?.fullCos, rowWidth: verifiedRopeDimFull, sequenceLength: self.prefillSequenceLength)
fillRopeArray(self.prefillSinF, table: ropeTables?.fullSin, rowWidth: verifiedRopeDimFull, sequenceLength: self.prefillSequenceLength)
```

> **Note on `ropeDimSliding` vs `verifiedRopeDimSliding` consistency:** The `fillRopeArray` calls for sliding (from Task 1) use `bundle.manifest.derivedRopeDimSliding`. Update those two fill calls to use `verifiedRopeDimSliding` instead, for consistency:
>
> **Before (from Task 1 changes):**
> ```swift
> fillRopeArray(self.prefillCosS, table: ropeTables?.slidingCos, rowWidth: bundle.manifest.derivedRopeDimSliding, ...)
> fillRopeArray(self.prefillSinS, table: ropeTables?.slidingSin, rowWidth: bundle.manifest.derivedRopeDimSliding, ...)
> ```
> **After:**
> ```swift
> fillRopeArray(self.prefillCosS, table: ropeTables?.slidingCos, rowWidth: verifiedRopeDimSliding, ...)
> fillRopeArray(self.prefillSinS, table: ropeTables?.slidingSin, rowWidth: verifiedRopeDimSliding, ...)
> ```
>
> Similarly update the `ropeDimSliding` NSNumber binding to use `verifiedRopeDimSliding`:
> ```swift
> let ropeDimSliding = NSNumber(value: verifiedRopeDimSliding)  // was: bundle.manifest.derivedRopeDimSliding
> ```

### Step 2.5: Build and run all tests

```bash
swift build -c debug 2>&1 | tail -5
```
**Expected:** `Build complete!`

```bash
swift test --filter ChunkedModelSessionDriverShapeTests
```
**Expected:** PASS — all five tests in the new file.

```bash
swift test
```
**Expected:** green. No regressions.

---

## Task 3: Real-bundle smoke test and `tasks/todo.md` update

**Files:**
- `tasks/todo.md` — append Phase 1.1d review block.

**Why:** The unit tests prove the manifest helper returns the right values, but they do not prove that `gemma4-e2b` still loads and generates correctly after the driver changes. This task runs the diagnostics CLI against the real bundle to confirm identical output and records the results.

### Step 3.1: Confirm no hardcoded RoPE literals remain in scope

```bash
grep -n "shape: \[1, 1, 1, 256\]\|shape: \[1, 1, 1, 512\]\|rowWidth: 256\|rowWidth: 512\|prefillSequenceLength), 256\|prefillSequenceLength), 512" \
  Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift
```
**Expected:** no output — every RoPE literal has been replaced. If any match appears, return to Task 1 or 2 and fix the missed site.

> **Note:** Lines such as `shape: [NSNumber(value: slots), 1, NSNumber(value: sequenceLength), 512]` (K/V buffer trailing dim in the `zeros()` helper) and the `kvMapChunk*` tuples with `256`/`512` are K/V head-dim literals, not RoPE dims. Those are Phase 1.1c territory — do NOT change them in this plan. The grep above targets only RoPE allocation call shapes, not K/V buffer shapes.

### Step 3.2: Build release

```bash
swift build -c release 2>&1 | tail -3
```
**Expected:** `Build complete!`

### Step 3.3: Smoke test `gemma4-e2b`

```bash
.build/release/mocha-diagnostics ../models/gemma4-e2b "Hello" 4 2>&1 \
  | grep -E "model=|generated_text|generation_failed" | head -5
```
**Expected:**
```
model=gemma4-e2b-swa-2k
generated_text=Hello! How can I
```
(Exact token after "Hello!" may vary; the critical point is that `generation_failed` does NOT appear and the model name line is present.)

If `generation_failed` appears, immediately re-check:
1. That `inferRopeDim` is falling back to `manifestDim` when `cos_sliding`/`cos_full` inputs are absent from the model (this is the expected case for gemma4-e2b models compiled before RoPE dims were named inputs).
2. That `verifiedRopeDimSliding` = 256 and `verifiedRopeDimFull` = 512 for gemma4-e2b.

### Step 3.4: Final test suite green

```bash
swift test
```
**Expected:** green (same count as pre-plan, plus five new tests from Task 1/2).

### Step 3.5: Append Phase 1.1d review block to `tasks/todo.md`

Append at the bottom of `Mocha/tasks/todo.md`:

```markdown
---

# Phase 1.1d — Driver RoPE Allocation Parameterization

## Plan

- [x] Expose `ChunkedModelSessionDriver.deriveRopeDimensions(from:) -> (sliding: Int, full: Int)` static helper (testable without `MLModel`).
- [x] Add `inferRopeDim(model:inputName:manifestDim:label:)` local helper inside `init(bundle:preloaded:)` that verifies manifest RoPE dims against Core ML input shapes at load time, throwing `invalidModelDescription` on mismatch.
- [x] Parameterize `decodeCosS` / `decodeSinS` shape `[1,1,1,256]` → `[1,1,1,ropeDimSliding]` using `manifest.derivedRopeDimSliding` (gemma4-e2b: 256, identical behavior).
- [x] Parameterize `decodeCosF` / `decodeSinF` shape `[1,1,1,512]` → `[1,1,1,ropeDimFull]` using `manifest.derivedRopeDimFull` (gemma4-e2b: 512, identical behavior).
- [x] Parameterize `prefillCosS` / `prefillSinS` shape trailing dim 256 → `ropeDimSliding`.
- [x] Parameterize `prefillCosF` / `prefillSinF` shape trailing dim 512 → `ropeDimFull`.
- [x] Parameterize `fillRopeArray` `rowWidth` arguments for all four prefill RoPE arrays.
- [x] 5 new tests in `ChunkedModelSessionDriverShapeTests` covering gemma4-e2b defaults, explicit `rope_dim`, head_dim fallback, and the sliding-vs-full relationship.
- [x] Verified `gemma4-e2b` bundle still loads and generates "Hello!" unchanged.

## Review

- Verified behavior is byte-for-byte identical for `gemma4-e2b` (derivedRopeDimSliding=256, derivedRopeDimFull=512 fall through to the same literals as before).
- `inferRopeDim` falls through to `manifestDim` when `cos_sliding`/`cos_full` inputs are absent from the compiled chunk — which is the current gemma4-e2b case. No error thrown on load.
- K/V buffer trailing-dim literals (`512` in `zeros()`, `256`/`512` in `kvMapChunk*`) are intentionally left unchanged — those belong to Phase 1.1c.
- `swift test` green. <N> tests passing, 0 failures. (fill in from actual run output)
```

---

## Self-Review Checklist

- **Spec coverage:** This plan implements Phase 1.1d of section 4.1 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` — the RoPE allocation parameterization. The preceding prerequisite (Phase 1.1b prep, manifest shape derivation helpers) is already shipped. The subsequent steps (Phase 1.1c K/V buffer trailing dim, Phase 1.1e chunk array refactor) are in separate plans and are explicitly out of scope.
- **Placeholder scan:** No `TBD`, no `add appropriate error handling`, no "similar to Task N". Every task shows the exact Swift snippet before and after, the exact shell command, and the exact expected output.
- **Type consistency:** `verifiedRopeDimSliding` and `verifiedRopeDimFull` are `Int` throughout. `ropeDimSliding` and `ropeDimFull` are `NSNumber` only at the call sites that need `NSNumber` (MLMultiArray shape). `rowWidth:` parameters to `fillRopeArray` remain `Int`. The `deriveRopeDimensions` return type `(sliding: Int, full: Int)` matches the XCTest assertions directly.
- **Code matches the codebase:** XCTest framework (`import XCTest`, `XCTestCase`) matches every existing file under `Tests/MochaTests/`. The `inferRopeDim` local function follows exactly the same pattern as the existing `inferSequenceLength` local function (same argument structure, same guard-fallback pattern, same throw-on-mismatch contract). `MochaRuntimeError.invalidModelDescription` is the same error type used by the existing `validateDecodeTokenStep`.
- **No git assumed:** All checkpoint steps are `swift test` runs; no `git commit` is required.
- **Back-compat invariant:** gemma4-e2b has no `cos_sliding` / `cos_full` named inputs in its chunk model descriptions (they are positional or differently named), so `inferRopeDim` falls through to the manifest defaults (256 and 512). The allocation shapes are identical. The smoke test in Task 3 proves this.
- **K/V dims are NOT touched:** The `zeros()` helper at line 524 (`shape: [..., 512]`), the `kvMapChunk*` tuples at lines 1590–1613 (the `256`/`512` values in `(String, Int, MLMultiArray, Int)` tuples), and the `fallbackShape: [1, 1, 1, 512]` / `[1, 1, 1, 256]` passed to `makeOutputBacking` for KV output tensors are all K/V head dimensions, not RoPE dimensions. They are correctly left for Phase 1.1c.
- **Risk flagged and mitigated:** The runtime shape-mismatch risk (passing a 256-wide tensor to a model expecting 512) is mitigated by `inferRopeDim`, which reads the model's own input description at init time and throws rather than silently producing wrong shapes at predict time. For models without named RoPE inputs (the current gemma4-e2b case) the function falls through to the manifest value, preserving the existing behavior exactly.
- **ANE preservation:** This plan makes no changes to compute unit selection, attention operator placement, or Core ML model inputs/outputs. ANE dispatch percentages are unaffected.

---

## Execution Handoff

Plan complete. Saved to `docs/superpowers/plans/2026-04-17-driver-rope-parameterization.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch one fresh subagent per task. Each task is self-contained: Task 1 (sliding RoPE + static helper), Task 2 (full RoPE + `inferRopeDim` guard), Task 3 (smoke test + `tasks/todo.md`). Review the `swift test` output between tasks before dispatching the next subagent.
2. **Inline Execution** — Execute tasks in this session using the `superpowers:executing-plans` skill, with `swift test` checkpoints between tasks.

**Estimated effort:** 0.5 days (3–4 hours). The changes are highly localized: 6 literal substitutions + 1 new local helper + 1 new static method + 5 new tests. The primary risk is in Task 2 Step 2.3 (the `inferRopeDim` insertion point must land before `self.decodeContextLength = ...` so the verified dims are available for the allocation block below it). If the build fails at that step, verify the insertion point relative to `slidingWindow = inferSequenceLength(...)` and the `self.decodeContextLength` binding.
