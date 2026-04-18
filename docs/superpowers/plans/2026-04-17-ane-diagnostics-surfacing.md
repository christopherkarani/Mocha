# ANE Diagnostics Surfacing — Implementation Plan (Phase 1.0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Surface per-chunk ANE dispatch percentages from `MochaEngine.placementDiagnostics()` into `BenchmarkAggregate` JSON output and `mocha-benchmark` CLI, plus add an `--ane-baseline` / `--max-ane-drop-percent` tripwire that fails the benchmark when ANE placement regresses beyond a tolerance.

**Architecture:** All work is additive (no breaking changes to existing JSON or CLI flags). `PlacementDiagnostics` gets a `runtimeNotes()` helper that flattens per-chunk percentages into the same `runtime.*` key/value shape that `RuntimeDiagnostics.notes` uses. `BenchmarkAggregate` gets an optional `placement` field. `BenchmarkEvaluator.evaluate` learns to compute per-chunk ANE drop versus a baseline. `MochaBenchmarkCLI.main` calls `placementDiagnostics()` once per run, embeds it in the aggregate, prints flattened notes alongside session `runtime_note` lines, and gates on the new threshold.

**Tech Stack:** Swift 6.0 toolchain, Swift 5 language mode (`.swiftLanguageMode(.v5)`), Swift Package Manager, XCTest (matches existing test convention in `Tests/MochaTests/`), Core ML, no new external dependencies.

**Repo conventions:**
- Git is not used in this project (`fatal: not a git repository` at parent and self). Replace any `git commit` steps with the "Checkpoint" pattern: run `swift test` and ensure green before moving on. Land changes in small staged edits.
- Match existing test framework: every existing file under `Tests/MochaTests/` uses `import XCTest` + `XCTestCase`. New tests go in those same files.
- Match existing diagnostic note key style: lowercase, dotted, snake-case suffix (`runtime.placement.ane_dispatched_percent_per_chunk`).
- Backwards compatibility: every JSON field added must be optional (`Decodable` with `decodeIfPresent`) so existing baseline JSONs decode unchanged.
- The `MochaEngine.placementDiagnostics(perArtifactTimeoutSeconds:)` call can take a long time (the existing CLI uses a 90 s default and skips remaining artifacts after a timeout). The benchmark CLI must be tolerant of partial placement output and never block on it.

---

## File Structure

This sprint touches one library module (`Mocha`), one executable (`MochaBenchmark`), and one test file. No new Swift files are required; all additions land in existing files alongside the closest related code.

| File | Change | Responsibility |
|---|---|---|
| `Sources/Mocha/API/EngineDiagnostics.swift` | Modify | Add `PlacementDiagnostics.runtimeNotes()` extension producing `[String: String]` flattened notes |
| `Sources/Mocha/Metrics/BenchmarkReport.swift` | Modify | Add optional `placement: PlacementDiagnostics?` to `BenchmarkAggregate`; add `maxAneDropPercentPoints: Double?` to `BenchmarkThresholds`; extend `BenchmarkEvaluator.evaluate` with per-chunk ANE-drop check |
| `Sources/MochaBenchmark/main.swift` | Modify | Parse `--ane-baseline` and `--max-ane-drop-percent`; call `engine.placementDiagnostics()` once; embed in aggregate; print flattened notes |
| `Tests/MochaTests/BenchmarkEvaluatorTests.swift` | Modify | Add `runtimeNotes` flattening test, ANE-drop pass/fail tests, baseline JSON encoding/decoding test |

No new files. No conversion-side changes. No runtime hot-path changes.

---

## Task 1: `PlacementDiagnostics.runtimeNotes()` helper

**Files:**
- Modify: `Sources/Mocha/API/EngineDiagnostics.swift` (append at end of file)
- Test: `Tests/MochaTests/BenchmarkEvaluatorTests.swift` (add test in existing class)

**Why:** The benchmark CLI needs a single, testable function that turns a `PlacementDiagnostics` value into the same `[String: String]` shape that `RuntimeDiagnostics.notes` uses, so per-chunk ANE percentages print as `runtime_note runtime.placement.<key>=<value>` lines. Keeping the function on `PlacementDiagnostics` means tests don't need a real `MLComputePlan`.

- [ ] **Step 1.1: Write the failing test**

Add to `Tests/MochaTests/BenchmarkEvaluatorTests.swift` inside the existing `BenchmarkEvaluatorTests` class:

```swift
func testPlacementDiagnosticsRuntimeNotesFlattensPerChunk() {
    let chunk1Counts = PlacementOpCounts(totalOps: 100, aneOps: 95, gpuOps: 3, cpuOps: 2, virtualOrConstexprOps: 0)
    let chunk2Counts = PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
    let chunk3Counts = PlacementOpCounts(totalOps: 80, aneOps: 70, gpuOps: 5, cpuOps: 5, virtualOrConstexprOps: 0)

    let diagnostics = PlacementDiagnostics(
        modelName: "TestModel",
        runtimeMode: "chunked_swa",
        artifacts: [
            PlacementArtifactDiagnostics(label: "chunk1", url: URL(fileURLWithPath: "/tmp/chunk1"), counts: chunk1Counts, error: nil),
            PlacementArtifactDiagnostics(label: "chunk2", url: URL(fileURLWithPath: "/tmp/chunk2"), counts: chunk2Counts, error: nil),
            PlacementArtifactDiagnostics(label: "chunk3", url: URL(fileURLWithPath: "/tmp/chunk3"), counts: chunk3Counts, error: nil),
        ],
        totals: PlacementOpCounts(totalOps: 230, aneOps: 214, gpuOps: 9, cpuOps: 7, virtualOrConstexprOps: 0)
    )

    let notes = diagnostics.runtimeNotes()

    // Sorted, comma-separated per-chunk listing.
    XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_per_chunk"], "chunk1=95.00,chunk2=98.00,chunk3=87.50")
    // Mean across chunks (95.00 + 98.00 + 87.50) / 3 = 93.50.
    XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_average"], "93.50")
    // Total counts.
    XCTAssertEqual(notes["runtime.placement.gpu_ops_total"], "9")
    XCTAssertEqual(notes["runtime.placement.cpu_ops_total"], "7")
    XCTAssertEqual(notes["runtime.placement.ane_ops_total"], "214")
    XCTAssertEqual(notes["runtime.placement.dispatched_ops_total"], "230")
    XCTAssertEqual(notes["runtime.placement.artifact_count"], "3")
    XCTAssertEqual(notes["runtime.placement.skipped_artifact_count"], "0")
}

func testPlacementDiagnosticsRuntimeNotesHandlesMissingCounts() {
    // Two artifacts with counts, one skipped after a timeout.
    let diagnostics = PlacementDiagnostics(
        modelName: "TestModel",
        runtimeMode: "chunked_swa",
        artifacts: [
            PlacementArtifactDiagnostics(
                label: "chunk1",
                url: URL(fileURLWithPath: "/tmp/chunk1"),
                counts: PlacementOpCounts(totalOps: 100, aneOps: 99, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                error: nil
            ),
            PlacementArtifactDiagnostics(
                label: "chunk2",
                url: URL(fileURLWithPath: "/tmp/chunk2"),
                counts: nil,
                error: "timed out after 90s while loading MLComputePlan",
                timedOut: true
            ),
            PlacementArtifactDiagnostics(
                label: "chunk3",
                url: URL(fileURLWithPath: "/tmp/chunk3"),
                counts: nil,
                error: "skipped after previous placement timeout"
            ),
        ],
        totals: PlacementOpCounts(totalOps: 100, aneOps: 99, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
    )

    let notes = diagnostics.runtimeNotes()

    // Only chunk1 contributes to per-chunk + average. chunk2/chunk3 contribute to skipped count.
    XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_per_chunk"], "chunk1=99.00")
    XCTAssertEqual(notes["runtime.placement.ane_dispatched_percent_average"], "99.00")
    XCTAssertEqual(notes["runtime.placement.artifact_count"], "3")
    XCTAssertEqual(notes["runtime.placement.skipped_artifact_count"], "2")
}

func testPlacementDiagnosticsRuntimeNotesEmptyArtifactsReturnsEmpty() {
    let diagnostics = PlacementDiagnostics(
        modelName: "Empty",
        runtimeMode: "monolithic",
        artifacts: [],
        totals: PlacementOpCounts(totalOps: 0, aneOps: 0, gpuOps: 0, cpuOps: 0, virtualOrConstexprOps: 0)
    )

    XCTAssertTrue(diagnostics.runtimeNotes().isEmpty)
}
```

- [ ] **Step 1.2: Run the test to verify it fails**

Run from `/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha`:
```bash
swift test --filter BenchmarkEvaluatorTests/testPlacementDiagnosticsRuntimeNotesFlattensPerChunk
```
Expected: build error or `value of type 'PlacementDiagnostics' has no member 'runtimeNotes'`.

- [ ] **Step 1.3: Implement the helper**

Append at the end of `Sources/Mocha/API/EngineDiagnostics.swift` (after the `ResourceDiagnostics` struct):

```swift
public extension PlacementDiagnostics {
    /// Flatten this diagnostic into `[String: String]` notes that match the
    /// `runtime.*` key/value shape used elsewhere in `RuntimeDiagnostics`.
    ///
    /// Returned keys (when at least one artifact has counts):
    /// - `runtime.placement.ane_dispatched_percent_per_chunk` —
    ///   sorted, comma-separated `<label>=<percent>` for each artifact with
    ///   counts, e.g. `chunk1=99.20,chunk2=98.70`. Percentages use two
    ///   decimals so a 0.5-point change is visible.
    /// - `runtime.placement.ane_dispatched_percent_average` —
    ///   mean of the per-chunk values (artifacts without counts excluded).
    /// - `runtime.placement.ane_ops_total`,
    ///   `runtime.placement.gpu_ops_total`,
    ///   `runtime.placement.cpu_ops_total`,
    ///   `runtime.placement.dispatched_ops_total` — totals across all
    ///   artifacts (sums from `self.totals`).
    /// - `runtime.placement.artifact_count` — total artifacts attempted
    ///   (including skipped/timed-out).
    /// - `runtime.placement.skipped_artifact_count` — artifacts whose
    ///   `counts` is `nil`.
    ///
    /// Returns an empty dictionary when `artifacts.isEmpty`.
    func runtimeNotes() -> [String: String] {
        guard !artifacts.isEmpty else { return [:] }

        var notes: [String: String] = [:]

        let withCounts = artifacts
            .compactMap { artifact -> (label: String, percent: Double)? in
                guard let counts = artifact.counts else { return nil }
                return (artifact.label, counts.aneDispatchedPercent)
            }
            .sorted { $0.label < $1.label }

        if !withCounts.isEmpty {
            let perChunk = withCounts
                .map { String(format: "%@=%.2f", $0.label as NSString, $0.percent) }
                .joined(separator: ",")
            notes["runtime.placement.ane_dispatched_percent_per_chunk"] = perChunk

            let average = withCounts.map(\.percent).reduce(0, +) / Double(withCounts.count)
            notes["runtime.placement.ane_dispatched_percent_average"] = String(format: "%.2f", average)
        }

        notes["runtime.placement.ane_ops_total"] = "\(totals.aneOps)"
        notes["runtime.placement.gpu_ops_total"] = "\(totals.gpuOps)"
        notes["runtime.placement.cpu_ops_total"] = "\(totals.cpuOps)"
        notes["runtime.placement.dispatched_ops_total"] = "\(totals.dispatchedOps)"
        notes["runtime.placement.artifact_count"] = "\(artifacts.count)"
        notes["runtime.placement.skipped_artifact_count"] = "\(artifacts.count - withCounts.count)"

        return notes
    }
}
```

- [ ] **Step 1.4: Run tests to verify they pass**

```bash
swift test --filter BenchmarkEvaluatorTests
```
Expected: PASS (all three new tests + all pre-existing tests in the file).

- [ ] **Step 1.5: Checkpoint — full test suite**

```bash
swift test
```
Expected: green (no regressions). If a pre-existing test fails for an unrelated reason (e.g. requires a bundle on disk), record it in `tasks/todo.md` under "Phase 1.0 — pre-existing flake" and continue.

---

## Task 2: Add optional `placement` to `BenchmarkAggregate`

**Files:**
- Modify: `Sources/Mocha/Metrics/BenchmarkReport.swift` (add stored property + decoding)
- Test: `Tests/MochaTests/BenchmarkEvaluatorTests.swift` (add roundtrip test)

**Why:** The CLI needs a single place to carry placement diagnostics into the JSON output and into the threshold evaluator. Adding it to the aggregate (rather than to `BenchmarkSnapshot`) matches how other run-level fields like `turboQuantProfile` and `diagnostics` are already shaped.

- [ ] **Step 2.1: Write the failing test**

Add to `Tests/MochaTests/BenchmarkEvaluatorTests.swift`:

```swift
func testBenchmarkAggregateEncodesAndDecodesPlacementOptionally() throws {
    let placement = PlacementDiagnostics(
        modelName: "TestModel",
        runtimeMode: "chunked_swa",
        artifacts: [
            PlacementArtifactDiagnostics(
                label: "chunk1",
                url: URL(fileURLWithPath: "/tmp/chunk1"),
                counts: PlacementOpCounts(totalOps: 10, aneOps: 9, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                error: nil
            ),
        ],
        totals: PlacementOpCounts(totalOps: 10, aneOps: 9, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
    )

    let aggregate = BenchmarkAggregate(
        modelName: "TestModel",
        runtimeMode: "chunked_swa",
        prompt: "Hello",
        maxTokens: 1,
        rounds: 1,
        averageTokensPerSecond: 5.0,
        bestTokensPerSecond: 5.0,
        worstTokensPerSecond: 5.0,
        averageTimeToFirstTokenSeconds: nil,
        worstTimeToFirstTokenSeconds: nil,
        coldStartTTFTSeconds: nil,
        averageWarmTTFTSeconds: nil,
        averageWarmDecodeTokensPerSecond: nil,
        averageWarmEndToEndTokensPerSecond: nil,
        totalGeneratedTokens: 1,
        snapshots: [],
        placement: placement,
        diagnostics: nil
    )

    let encoder = JSONEncoder()
    encoder.dateEncodingStrategy = .iso8601
    let encoded = try encoder.encode(aggregate)
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    let decoded = try decoder.decode(BenchmarkAggregate.self, from: encoded)

    XCTAssertEqual(decoded.placement?.artifacts.count, 1)
    XCTAssertEqual(decoded.placement?.artifacts.first?.label, "chunk1")
    XCTAssertEqual(decoded.placement?.totals.aneOps, 9)
}

func testBenchmarkAggregateDecodesLegacyJSONWithoutPlacement() throws {
    // Older baseline JSON (pre this sprint) does not carry the placement field.
    let legacy = """
    {
      "modelName": "Legacy",
      "runtimeMode": "monolithic",
      "prompt": "Hello",
      "maxTokens": 8,
      "rounds": 1,
      "averageTokensPerSecond": 12.5,
      "bestTokensPerSecond": 12.5,
      "worstTokensPerSecond": 12.5,
      "totalGeneratedTokens": 8,
      "snapshots": [],
      "timestamp": "2026-04-01T00:00:00Z"
    }
    """.data(using: .utf8)!

    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    let decoded = try decoder.decode(BenchmarkAggregate.self, from: legacy)

    XCTAssertNil(decoded.placement)
    XCTAssertEqual(decoded.modelName, "Legacy")
}
```

- [ ] **Step 2.2: Run the test to verify it fails**

```bash
swift test --filter BenchmarkEvaluatorTests/testBenchmarkAggregateEncodesAndDecodesPlacementOptionally
```
Expected: build error — `extra argument 'placement' in call`.

- [ ] **Step 2.3: Add the field**

Edit `Sources/Mocha/Metrics/BenchmarkReport.swift`. Modify `BenchmarkAggregate` so it gains an optional `placement` field. Replace the existing `BenchmarkAggregate` struct declaration and its `init` with:

```swift
public struct BenchmarkAggregate: Sendable, Codable {
    public let modelName: String
    public let runtimeMode: String
    public let prompt: String
    public let maxTokens: Int
    public let rounds: Int
    public let averageTokensPerSecond: Double
    public let bestTokensPerSecond: Double
    public let worstTokensPerSecond: Double
    public let averageTimeToFirstTokenSeconds: Double?
    public let worstTimeToFirstTokenSeconds: Double?
    public let coldStartTTFTSeconds: Double?
    public let averageWarmTTFTSeconds: Double?
    public let averageWarmDecodeTokensPerSecond: Double?
    public let averageWarmEndToEndTokensPerSecond: Double?
    public let totalGeneratedTokens: Int
    public let snapshots: [BenchmarkSnapshot]
    public let turboQuantProfile: TurboQuantProfile?
    public let placement: PlacementDiagnostics?
    public let diagnostics: RuntimeDiagnostics?
    public let timestamp: Date

    public init(
        modelName: String,
        runtimeMode: String,
        prompt: String,
        maxTokens: Int,
        rounds: Int,
        averageTokensPerSecond: Double,
        bestTokensPerSecond: Double,
        worstTokensPerSecond: Double,
        averageTimeToFirstTokenSeconds: Double?,
        worstTimeToFirstTokenSeconds: Double?,
        coldStartTTFTSeconds: Double?,
        averageWarmTTFTSeconds: Double?,
        averageWarmDecodeTokensPerSecond: Double?,
        averageWarmEndToEndTokensPerSecond: Double?,
        totalGeneratedTokens: Int,
        snapshots: [BenchmarkSnapshot],
        turboQuantProfile: TurboQuantProfile? = nil,
        placement: PlacementDiagnostics? = nil,
        diagnostics: RuntimeDiagnostics?,
        timestamp: Date = Date()
    ) {
        self.modelName = modelName
        self.runtimeMode = runtimeMode
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.rounds = rounds
        self.averageTokensPerSecond = averageTokensPerSecond
        self.bestTokensPerSecond = bestTokensPerSecond
        self.worstTokensPerSecond = worstTokensPerSecond
        self.averageTimeToFirstTokenSeconds = averageTimeToFirstTokenSeconds
        self.worstTimeToFirstTokenSeconds = worstTimeToFirstTokenSeconds
        self.coldStartTTFTSeconds = coldStartTTFTSeconds
        self.averageWarmTTFTSeconds = averageWarmTTFTSeconds
        self.averageWarmDecodeTokensPerSecond = averageWarmDecodeTokensPerSecond
        self.averageWarmEndToEndTokensPerSecond = averageWarmEndToEndTokensPerSecond
        self.totalGeneratedTokens = totalGeneratedTokens
        self.snapshots = snapshots
        self.turboQuantProfile = turboQuantProfile
        self.placement = placement
        self.diagnostics = diagnostics
        self.timestamp = timestamp
    }
}
```

`Codable` synthesis handles optional `placement` automatically. The existing test that constructs an aggregate without `placement` keeps compiling because `placement` defaults to `nil`. The legacy-JSON test confirms back-compat.

- [ ] **Step 2.4: Find and fix the one other call-site that passes positional args**

`BenchmarkEvaluator.aggregate(...)` constructs a `BenchmarkAggregate` near the top of the same file (`BenchmarkReport.swift:120-139`). The new `placement` parameter comes between `turboQuantProfile` and `diagnostics`, both of which are still by-name. Update the call to pass `placement: nil`:

```swift
return BenchmarkAggregate(
    modelName: first.modelName,
    runtimeMode: first.runtimeMode,
    prompt: prompt,
    maxTokens: maxTokens,
    rounds: snapshots.count,
    averageTokensPerSecond: averageThroughput,
    bestTokensPerSecond: bestThroughput,
    worstTokensPerSecond: worstThroughput,
    averageTimeToFirstTokenSeconds: averageTTFT,
    worstTimeToFirstTokenSeconds: worstTTFT,
    coldStartTTFTSeconds: coldSnapshot?.timeToFirstTokenSeconds,
    averageWarmTTFTSeconds: averageWarmTTFT,
    averageWarmDecodeTokensPerSecond: averageWarmDecodeThroughput,
    averageWarmEndToEndTokensPerSecond: averageWarmEndToEndThroughput,
    totalGeneratedTokens: snapshots.map(\.generatedTokens).reduce(0, +),
    snapshots: snapshots,
    turboQuantProfile: diagnostics.flatMap { TurboQuantProfile(diagnostics: $0) },
    placement: nil,
    diagnostics: diagnostics
)
```

- [ ] **Step 2.5: Run tests to verify they pass**

```bash
swift test --filter BenchmarkEvaluatorTests
```
Expected: PASS — all pre-existing tests, the two new placement-roundtrip tests, plus the ones from Task 1.

---

## Task 3: Extend `BenchmarkEvaluator.aggregate(...)` to accept placement

**Files:**
- Modify: `Sources/Mocha/Metrics/BenchmarkReport.swift`
- Test: `Tests/MochaTests/BenchmarkEvaluatorTests.swift`

**Why:** Today `BenchmarkEvaluator.aggregate(prompt:maxTokens:snapshots:diagnostics:)` is the only constructor the CLI uses. It must learn to forward an optional `placement` so the CLI doesn't have to bypass it. Keep the existing signature working as an overload so callers that don't care don't have to change.

- [ ] **Step 3.1: Write the failing test**

Add to `Tests/MochaTests/BenchmarkEvaluatorTests.swift`:

```swift
func testAggregateForwardsPlacement() throws {
    let snapshot = BenchmarkSnapshot(
        modelName: "Qwen",
        runtimeMode: "chunked_swa",
        promptTokens: 4,
        generatedTokens: 8,
        tokensPerSecond: 50,
        timeToFirstTokenSeconds: 1.0,
        peakMemoryBytes: nil
    )
    let placement = PlacementDiagnostics(
        modelName: "Qwen",
        runtimeMode: "chunked_swa",
        artifacts: [
            PlacementArtifactDiagnostics(
                label: "chunk1",
                url: URL(fileURLWithPath: "/tmp/chunk1"),
                counts: PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0),
                error: nil
            ),
        ],
        totals: PlacementOpCounts(totalOps: 50, aneOps: 49, gpuOps: 1, cpuOps: 0, virtualOrConstexprOps: 0)
    )

    let aggregate = try XCTUnwrap(
        BenchmarkEvaluator.aggregate(
            prompt: "Hello",
            maxTokens: 8,
            snapshots: [snapshot],
            diagnostics: nil,
            placement: placement
        )
    )

    XCTAssertEqual(aggregate.placement?.artifacts.count, 1)
    XCTAssertEqual(aggregate.placement?.artifacts.first?.label, "chunk1")
}
```

- [ ] **Step 3.2: Run the test to verify it fails**

```bash
swift test --filter BenchmarkEvaluatorTests/testAggregateForwardsPlacement
```
Expected: build error — `extra argument 'placement' in call`.

- [ ] **Step 3.3: Add the overload**

In `Sources/Mocha/Metrics/BenchmarkReport.swift`, replace the existing `aggregate(prompt:maxTokens:snapshots:diagnostics:)` static function with the new one that takes an optional `placement`. Keep the old call-site shape working by giving the new parameter a default value, so the original signature is preserved as an overload via defaulting:

```swift
public static func aggregate(
    prompt: String,
    maxTokens: Int,
    snapshots: [BenchmarkSnapshot],
    diagnostics: RuntimeDiagnostics?,
    placement: PlacementDiagnostics? = nil
) -> BenchmarkAggregate? {
    guard let first = snapshots.first else { return nil }

    let throughputs = snapshots.map(\.tokensPerSecond)
    let averageThroughput = throughputs.reduce(0, +) / Double(throughputs.count)
    let bestThroughput = throughputs.max() ?? 0
    let worstThroughput = throughputs.min() ?? 0

    let ttfts = snapshots.compactMap(\.timeToFirstTokenSeconds)
    let averageTTFT = ttfts.isEmpty ? nil : ttfts.reduce(0, +) / Double(ttfts.count)
    let worstTTFT = ttfts.max()

    let coldSnapshot = snapshots.first(where: { $0.startPhase == .cold })
    let warmSnapshots = snapshots.filter { $0.startPhase == .warm }
    let warmTTFT = warmSnapshots.compactMap(\.timeToFirstTokenSeconds)
    let averageWarmTTFT = warmTTFT.isEmpty
        ? nil
        : warmTTFT.reduce(0, +) / Double(warmTTFT.count)
    let averageWarmDecodeThroughput = warmSnapshots.isEmpty
        ? nil
        : warmSnapshots.map(\.tokensPerSecond).reduce(0, +) / Double(warmSnapshots.count)
    let averageWarmEndToEndThroughput = warmSnapshots.isEmpty
        ? nil
        : warmSnapshots.map(\.endToEndTokensPerSecond).reduce(0, +) / Double(warmSnapshots.count)

    return BenchmarkAggregate(
        modelName: first.modelName,
        runtimeMode: first.runtimeMode,
        prompt: prompt,
        maxTokens: maxTokens,
        rounds: snapshots.count,
        averageTokensPerSecond: averageThroughput,
        bestTokensPerSecond: bestThroughput,
        worstTokensPerSecond: worstThroughput,
        averageTimeToFirstTokenSeconds: averageTTFT,
        worstTimeToFirstTokenSeconds: worstTTFT,
        coldStartTTFTSeconds: coldSnapshot?.timeToFirstTokenSeconds,
        averageWarmTTFTSeconds: averageWarmTTFT,
        averageWarmDecodeTokensPerSecond: averageWarmDecodeThroughput,
        averageWarmEndToEndTokensPerSecond: averageWarmEndToEndThroughput,
        totalGeneratedTokens: snapshots.map(\.generatedTokens).reduce(0, +),
        snapshots: snapshots,
        turboQuantProfile: diagnostics.flatMap { TurboQuantProfile(diagnostics: $0) },
        placement: placement,
        diagnostics: diagnostics
    )
}
```

- [ ] **Step 3.4: Run tests to verify they pass**

```bash
swift test --filter BenchmarkEvaluatorTests
```
Expected: PASS — `testAggregateForwardsPlacement` plus all earlier tests.

---

## Task 4: Add `maxAneDropPercentPoints` threshold + per-chunk evaluator

**Files:**
- Modify: `Sources/Mocha/Metrics/BenchmarkReport.swift`
- Test: `Tests/MochaTests/BenchmarkEvaluatorTests.swift`

**Why:** This is the user's explicit ANE preservation tripwire. The check compares each artifact's `aneDispatchedPercent` in the current run against the same artifact in the baseline; any drop greater than `maxAneDropPercentPoints` adds a failure. Per-chunk granularity matters because gemma-style bundles can have one chunk degrade while the rest stay healthy — a totals-only check would hide that.

- [ ] **Step 4.1: Write the failing tests**

Add to `Tests/MochaTests/BenchmarkEvaluatorTests.swift`:

```swift
private func makeAggregate(
    label: String,
    perChunkAnePercent: [(label: String, percent: Double)]
) -> BenchmarkAggregate {
    let artifacts = perChunkAnePercent.map { entry -> PlacementArtifactDiagnostics in
        let aneOps = Int((entry.percent * 100.0).rounded())
        let gpuOps = max(0, 10000 - aneOps)
        let counts = PlacementOpCounts(
            totalOps: 10000,
            aneOps: aneOps,
            gpuOps: gpuOps,
            cpuOps: 0,
            virtualOrConstexprOps: 0
        )
        return PlacementArtifactDiagnostics(
            label: entry.label,
            url: URL(fileURLWithPath: "/tmp/\(entry.label)"),
            counts: counts,
            error: nil
        )
    }
    let totalsAne = artifacts.reduce(0) { $0 + ($1.counts?.aneOps ?? 0) }
    let totalsGpu = artifacts.reduce(0) { $0 + ($1.counts?.gpuOps ?? 0) }
    let totalsCpu = artifacts.reduce(0) { $0 + ($1.counts?.cpuOps ?? 0) }
    let totalsTotal = artifacts.reduce(0) { $0 + ($1.counts?.totalOps ?? 0) }
    let placement = PlacementDiagnostics(
        modelName: label,
        runtimeMode: "chunked_swa",
        artifacts: artifacts,
        totals: PlacementOpCounts(
            totalOps: totalsTotal,
            aneOps: totalsAne,
            gpuOps: totalsGpu,
            cpuOps: totalsCpu,
            virtualOrConstexprOps: 0
        )
    )
    return BenchmarkAggregate(
        modelName: label,
        runtimeMode: "chunked_swa",
        prompt: "Hello",
        maxTokens: 1,
        rounds: 1,
        averageTokensPerSecond: 10.0,
        bestTokensPerSecond: 10.0,
        worstTokensPerSecond: 10.0,
        averageTimeToFirstTokenSeconds: nil,
        worstTimeToFirstTokenSeconds: nil,
        coldStartTTFTSeconds: nil,
        averageWarmTTFTSeconds: nil,
        averageWarmDecodeTokensPerSecond: 10.0,
        averageWarmEndToEndTokensPerSecond: 10.0,
        totalGeneratedTokens: 1,
        snapshots: [],
        placement: placement,
        diagnostics: nil
    )
}

func testEvaluateFailsWhenAnyChunkAneDropsBeyondThreshold() {
    let baseline = makeAggregate(
        label: "baseline",
        perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 98.70), ("chunk3", 99.00)]
    )
    let current = makeAggregate(
        label: "current",
        perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 95.00), ("chunk3", 99.00)]
    )

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: current,
        thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
        baseline: baseline
    )

    XCTAssertEqual(failures.count, 1)
    XCTAssertTrue(failures.first?.contains("chunk2") == true, "expected chunk2-specific failure, got \(failures)")
    XCTAssertTrue(failures.first?.contains("ANE") == true, "expected ANE-named failure, got \(failures)")
}

func testEvaluatePassesWhenAneDropsAreWithinTolerance() {
    let baseline = makeAggregate(
        label: "baseline",
        perChunkAnePercent: [("chunk1", 99.20), ("chunk2", 98.70)]
    )
    let current = makeAggregate(
        label: "current",
        perChunkAnePercent: [("chunk1", 98.50), ("chunk2", 97.10)]
    )

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: current,
        thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
        baseline: baseline
    )

    XCTAssertEqual(failures, [])
}

func testEvaluateSkipsAneCheckWhenBaselineMissing() {
    let current = makeAggregate(
        label: "current",
        perChunkAnePercent: [("chunk1", 50.0)]
    )

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: current,
        thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
        baseline: nil
    )

    XCTAssertEqual(failures, [])
}

func testEvaluateSkipsAneCheckWhenChunkMissingFromCurrent() {
    let baseline = makeAggregate(
        label: "baseline",
        perChunkAnePercent: [("chunk1", 99.0), ("chunk2", 98.0), ("chunk3", 99.0)]
    )
    // current is missing chunk3 — only chunk1/chunk2 present (e.g., timed out).
    let current = makeAggregate(
        label: "current",
        perChunkAnePercent: [("chunk1", 99.0), ("chunk2", 98.0)]
    )

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: current,
        thresholds: BenchmarkThresholds(maxAneDropPercentPoints: 2.0),
        baseline: baseline
    )

    XCTAssertEqual(failures.count, 1, "missing chunk should produce one explicit failure, got \(failures)")
    XCTAssertTrue(failures.first?.contains("chunk3") == true)
    XCTAssertTrue(failures.first?.contains("missing") == true)
}

func testEvaluateAccumulatesAneFailureWithExistingThresholdFailures() {
    let baseline = makeAggregate(
        label: "baseline",
        perChunkAnePercent: [("chunk1", 99.0)]
    )
    let current = makeAggregate(
        label: "current",
        perChunkAnePercent: [("chunk1", 80.0)]
    )

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: current,
        thresholds: BenchmarkThresholds(
            minAverageTokensPerSecond: 50.0,    // current is 10.0 — fails
            maxAneDropPercentPoints: 2.0        // chunk1 drops 19 points — fails
        ),
        baseline: baseline
    )

    XCTAssertEqual(failures.count, 2)
    XCTAssertTrue(failures.contains { $0.contains("average tok/s") })
    XCTAssertTrue(failures.contains { $0.contains("chunk1") && $0.contains("ANE") })
}
```

- [ ] **Step 4.2: Run the tests to verify they fail**

```bash
swift test --filter BenchmarkEvaluatorTests/testEvaluateFailsWhenAnyChunkAneDropsBeyondThreshold
```
Expected: build error — `incorrect argument label 'maxAneDropPercentPoints'` and `extra argument 'maxAneDropPercentPoints' in call`.

- [ ] **Step 4.3: Add `maxAneDropPercentPoints` to `BenchmarkThresholds`**

In `Sources/Mocha/Metrics/BenchmarkReport.swift`, replace the entire `BenchmarkThresholds` declaration with:

```swift
public struct BenchmarkThresholds: Sendable, Codable {
    public let minAverageTokensPerSecond: Double?
    public let maxAverageTimeToFirstTokenSeconds: Double?
    public let maxOutputBackingFallbacks: Int?
    public let minAverageThroughputRatioVsBaseline: Double?
    public let maxAverageTTFTRatioVsBaseline: Double?
    public let maxAneDropPercentPoints: Double?

    public init(
        minAverageTokensPerSecond: Double? = nil,
        maxAverageTimeToFirstTokenSeconds: Double? = nil,
        maxOutputBackingFallbacks: Int? = nil,
        minAverageThroughputRatioVsBaseline: Double? = nil,
        maxAverageTTFTRatioVsBaseline: Double? = nil,
        maxAneDropPercentPoints: Double? = nil
    ) {
        self.minAverageTokensPerSecond = minAverageTokensPerSecond
        self.maxAverageTimeToFirstTokenSeconds = maxAverageTimeToFirstTokenSeconds
        self.maxOutputBackingFallbacks = maxOutputBackingFallbacks
        self.minAverageThroughputRatioVsBaseline = minAverageThroughputRatioVsBaseline
        self.maxAverageTTFTRatioVsBaseline = maxAverageTTFTRatioVsBaseline
        self.maxAneDropPercentPoints = maxAneDropPercentPoints
    }
}
```

`Codable` synthesis handles the new optional automatically.

- [ ] **Step 4.4: Extend `BenchmarkEvaluator.evaluate(...)` with the per-chunk ANE comparison**

In `Sources/Mocha/Metrics/BenchmarkReport.swift`, modify `BenchmarkEvaluator.evaluate(aggregate:thresholds:baseline:)`. Add this block immediately before `return failures` at the end of the function:

```swift
if let maxDrop = thresholds.maxAneDropPercentPoints,
   let baseline,
   let baselinePlacement = baseline.placement,
   let currentPlacement = aggregate.placement {
    let baselinePerChunk = Dictionary(
        uniqueKeysWithValues: baselinePlacement.artifacts.compactMap { artifact -> (String, Double)? in
            guard let counts = artifact.counts else { return nil }
            return (artifact.label, counts.aneDispatchedPercent)
        }
    )
    let currentPerChunk = Dictionary(
        uniqueKeysWithValues: currentPlacement.artifacts.compactMap { artifact -> (String, Double)? in
            guard let counts = artifact.counts else { return nil }
            return (artifact.label, counts.aneDispatchedPercent)
        }
    )
    for (chunkLabel, baselinePercent) in baselinePerChunk.sorted(by: { $0.key < $1.key }) {
        guard let currentPercent = currentPerChunk[chunkLabel] else {
            failures.append(
                "ANE placement chunk \(chunkLabel) missing from current placement (baseline=\(format(baselinePercent))%)"
            )
            continue
        }
        let drop = baselinePercent - currentPercent
        if drop > maxDrop {
            failures.append(
                "ANE placement chunk \(chunkLabel) dropped \(format(drop)) points (baseline=\(format(baselinePercent))% current=\(format(currentPercent))% max=\(format(maxDrop)))"
            )
        }
    }
}
```

- [ ] **Step 4.5: Run all tests**

```bash
swift test --filter BenchmarkEvaluatorTests
```
Expected: PASS — all five new ANE tests plus everything from Tasks 1–3.

- [ ] **Step 4.6: Run the full suite to confirm no regressions**

```bash
swift test
```
Expected: green.

---

## Task 5: Add `--ane-baseline` and `--max-ane-drop-percent` CLI flags

**Files:**
- Modify: `Sources/MochaBenchmark/main.swift`

**Why:** The CLI needs to accept the baseline path and tolerance from the command line and forward them to the evaluator. Match the existing flag-parsing style (no external argument library) and add usage text.

- [ ] **Step 5.1: Update the usage string**

Edit the `usage:` line near the top of `MochaBenchmarkCLI.main`:

```swift
fputs("usage: mocha-benchmark <bundle-directory> <prompt> [maxTokens] [rounds] [--json-out path] [--baseline path] [--ane-baseline path] [--min-avg-tok-per-sec value] [--max-avg-ttft value] [--max-output-backing-fallbacks value] [--min-baseline-throughput-ratio value] [--max-baseline-ttft-ratio value] [--max-ane-drop-percent value]\n", stderr)
```

- [ ] **Step 5.2: Add `aneBaselinePath` to `CLIOptions`**

Replace the existing `CLIOptions` struct in `Sources/MochaBenchmark/main.swift` with:

```swift
private struct CLIOptions {
    var jsonOut: String?
    var baselinePath: String?
    var aneBaselinePath: String?
    var thresholds = BenchmarkThresholds()
}
```

- [ ] **Step 5.3: Add the two new cases to `parseOptions`**

In `MochaBenchmarkCLI.parseOptions`, add the two new cases before the `default:` case. Note that the existing code rebuilds `BenchmarkThresholds` by hand for each flag because the threshold struct is immutable; follow the same pattern:

```swift
case "--ane-baseline":
    options.aneBaselinePath = try nextValue(after: argument, from: &iterator)
case "--max-ane-drop-percent":
    options.thresholds = BenchmarkThresholds(
        minAverageTokensPerSecond: options.thresholds.minAverageTokensPerSecond,
        maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
        maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
        minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
        maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
        maxAneDropPercentPoints: try nextDouble(after: argument, from: &iterator)
    )
```

- [ ] **Step 5.4: Update each existing threshold case to forward `maxAneDropPercentPoints`**

Each of the five existing threshold cases (`--min-avg-tok-per-sec`, `--max-avg-ttft`, `--max-output-backing-fallbacks`, `--min-baseline-throughput-ratio`, `--max-baseline-ttft-ratio`) constructs a fresh `BenchmarkThresholds` value and currently does not forward the new field. Add `maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints` to each of those constructions so the order they appear on the command line does not matter. Example for `--min-avg-tok-per-sec`:

```swift
case "--min-avg-tok-per-sec":
    options.thresholds = BenchmarkThresholds(
        minAverageTokensPerSecond: try nextDouble(after: argument, from: &iterator),
        maxAverageTimeToFirstTokenSeconds: options.thresholds.maxAverageTimeToFirstTokenSeconds,
        maxOutputBackingFallbacks: options.thresholds.maxOutputBackingFallbacks,
        minAverageThroughputRatioVsBaseline: options.thresholds.minAverageThroughputRatioVsBaseline,
        maxAverageTTFTRatioVsBaseline: options.thresholds.maxAverageTTFTRatioVsBaseline,
        maxAneDropPercentPoints: options.thresholds.maxAneDropPercentPoints
    )
```

Apply the same pattern to the four remaining cases.

- [ ] **Step 5.5: Update `assertThresholdsIfRequested` to load the ANE baseline**

In `MochaBenchmarkCLI.assertThresholdsIfRequested(...)`, the function currently loads `options.baselinePath` and ignores `aneBaselinePath`. The simplest correct shape:

```swift
private static func assertThresholdsIfRequested(
    _ aggregate: BenchmarkAggregate,
    options: CLIOptions
) throws {
    let hasThresholds =
        options.thresholds.minAverageTokensPerSecond != nil ||
        options.thresholds.maxAverageTimeToFirstTokenSeconds != nil ||
        options.thresholds.maxOutputBackingFallbacks != nil ||
        options.thresholds.minAverageThroughputRatioVsBaseline != nil ||
        options.thresholds.maxAverageTTFTRatioVsBaseline != nil ||
        options.thresholds.maxAneDropPercentPoints != nil
    guard hasThresholds || options.baselinePath != nil || options.aneBaselinePath != nil else { return }

    let throughputBaseline = try options.baselinePath.map(loadAggregate(from:))
    // The ANE baseline can be the same JSON as the throughput baseline
    // when both are written by the same prior run, but allow them to be
    // independent files so an FP16 reference run can supply ANE numbers
    // for a downstream TQ-on bundle of a different model size.
    let aneBaselineSource: BenchmarkAggregate?
    if let aneBaselinePath = options.aneBaselinePath {
        aneBaselineSource = try loadAggregate(from: aneBaselinePath)
    } else {
        aneBaselineSource = throughputBaseline
    }
    let baselineForEvaluator: BenchmarkAggregate?
    if let throughputBaseline, let aneBaselineSource, throughputBaseline.placement == nil {
        // Splice ANE placement onto the throughput baseline for the
        // evaluator. The evaluator only inspects `placement` for the ANE
        // check, so a lightweight constructed proxy is acceptable.
        baselineForEvaluator = BenchmarkAggregate(
            modelName: throughputBaseline.modelName,
            runtimeMode: throughputBaseline.runtimeMode,
            prompt: throughputBaseline.prompt,
            maxTokens: throughputBaseline.maxTokens,
            rounds: throughputBaseline.rounds,
            averageTokensPerSecond: throughputBaseline.averageTokensPerSecond,
            bestTokensPerSecond: throughputBaseline.bestTokensPerSecond,
            worstTokensPerSecond: throughputBaseline.worstTokensPerSecond,
            averageTimeToFirstTokenSeconds: throughputBaseline.averageTimeToFirstTokenSeconds,
            worstTimeToFirstTokenSeconds: throughputBaseline.worstTimeToFirstTokenSeconds,
            coldStartTTFTSeconds: throughputBaseline.coldStartTTFTSeconds,
            averageWarmTTFTSeconds: throughputBaseline.averageWarmTTFTSeconds,
            averageWarmDecodeTokensPerSecond: throughputBaseline.averageWarmDecodeTokensPerSecond,
            averageWarmEndToEndTokensPerSecond: throughputBaseline.averageWarmEndToEndTokensPerSecond,
            totalGeneratedTokens: throughputBaseline.totalGeneratedTokens,
            snapshots: throughputBaseline.snapshots,
            turboQuantProfile: throughputBaseline.turboQuantProfile,
            placement: aneBaselineSource.placement,
            diagnostics: throughputBaseline.diagnostics,
            timestamp: throughputBaseline.timestamp
        )
    } else {
        baselineForEvaluator = throughputBaseline ?? aneBaselineSource
    }

    let failures = BenchmarkEvaluator.evaluate(
        aggregate: aggregate,
        thresholds: options.thresholds,
        baseline: baselineForEvaluator
    )
    if failures.isEmpty {
        print("benchmark_assertions=passed")
        return
    }

    for failure in failures {
        fputs("benchmark_assertion_failed=\(failure)\n", stderr)
    }
    Foundation.exit(1)
}
```

- [ ] **Step 5.6: Build and check the CLI compiles**

```bash
swift build -c debug
```
Expected: green build.

- [ ] **Step 5.7: Smoke test argument parsing**

```bash
.build/debug/mocha-benchmark --help 2>&1 | head -3
```
Expected: usage line printed (the binary writes usage and exits 2 on too-few-args, so the `--help` itself is treated as too few — that's fine for now).

```bash
.build/debug/mocha-benchmark /nonexistent "Hello" 1 1 --ane-baseline /nonexistent.json --max-ane-drop-percent 2.5 2>&1 | head -3
```
Expected: failure to load bundle (a real error from `MochaEngine.load`), NOT an `Unknown option` error — meaning the new flags parsed successfully.

---

## Task 6: Capture placement once per run and embed in aggregate

**Files:**
- Modify: `Sources/MochaBenchmark/main.swift`

**Why:** With the data-shape work done, the CLI now needs to actually call `placementDiagnostics()` on the engine and pass the result into `BenchmarkEvaluator.aggregate`. Capture once before the round loop so cold-start TTFT measurements are not perturbed by the placement compile timings, and tolerate timeouts gracefully (the existing `placementDiagnostics` already returns partial data on timeout).

- [ ] **Step 6.1: Capture placement before the round loop**

In `MochaBenchmarkCLI.main`, immediately after `print(engine.resourceReport())` and before the `let sink = CollectingMetricsSink()` line, add:

```swift
var placement: PlacementDiagnostics? = nil
if #available(iOS 17.0, macOS 14.0, *) {
    let timeoutSeconds: TimeInterval
    if let envValue = ProcessInfo.processInfo.environment["MOCHA_PLACEMENT_TIMEOUT_SECONDS"],
       let parsed = TimeInterval(envValue), parsed > 0 {
        timeoutSeconds = parsed
    } else {
        timeoutSeconds = 90.0
    }
    placement = await engine.placementDiagnostics(perArtifactTimeoutSeconds: timeoutSeconds)
    print("placement_collected_artifacts=\(placement?.artifacts.count ?? 0)")
    let skipped = placement?.artifacts.filter { $0.counts == nil }.count ?? 0
    if skipped > 0 {
        fputs("placement_skipped_artifacts=\(skipped)\n", stderr)
    }
}
```

This honors the existing `MOCHA_PLACEMENT_TIMEOUT_SECONDS` env override mentioned in `CLAUDE.md` so device runs don't hang on a slow chunk.

- [ ] **Step 6.2: Forward `placement` into the aggregate constructor**

Replace the existing `BenchmarkEvaluator.aggregate(...)` call in `MochaBenchmarkCLI.main` with:

```swift
let aggregate = BenchmarkEvaluator.aggregate(
    prompt: prompt,
    maxTokens: maxTokens,
    snapshots: snapshots,
    diagnostics: diagnostics,
    placement: placement
)
```

- [ ] **Step 6.3: Print placement notes alongside session notes**

In `MochaBenchmarkCLI.printDiagnostics(_:)`, before the existing `let notes = diagnostics.notes.sorted ...` line, accept an extra placement parameter and merge its notes. Replace the function signature and body with:

```swift
private static func printDiagnostics(_ diagnostics: RuntimeDiagnostics, placement: PlacementDiagnostics?) {
    var combined = diagnostics.notes
    if let placement {
        for (key, value) in placement.runtimeNotes() {
            combined[key] = value
        }
    }
    let notes = combined.sorted { $0.key < $1.key }
    for (key, value) in notes {
        print("runtime_note \(key)=\(value)")
    }

    if diagnostics.outputBackingStats.isEmpty {
        print("output_backings=none")
        return
    }

    let rows = diagnostics.outputBackingStats.values.sorted { $0.featureName < $1.featureName }
    for row in rows {
        print("output_backing feature=\(row.featureName) requests=\(row.requests) hits=\(row.hits) fallbacks=\(row.fallbacks)")
    }

    let timings = diagnostics.chunkTimings.values.sorted {
        ($0.stage.rawValue, $0.artifact) < ($1.stage.rawValue, $1.artifact)
    }
    if timings.isEmpty {
        print("chunk_timings=none")
    } else {
        for timing in timings {
            print(
                "chunk_timing stage=\(timing.stage.rawValue) artifact=\(timing.artifact) calls=\(timing.calls) avg_ms=\(String(format: "%.3f", timing.averageDurationSeconds * 1000.0)) min_ms=\(String(format: "%.3f", timing.minDurationSeconds * 1000.0)) max_ms=\(String(format: "%.3f", timing.maxDurationSeconds * 1000.0)) last_ms=\(String(format: "%.3f", timing.lastDurationSeconds * 1000.0))"
            )
        }
    }
}
```

Update the only call-site at the end of `main`:

```swift
if let diagnostics {
    printDiagnostics(diagnostics, placement: placement)
}
```

- [ ] **Step 6.4: Build and confirm green**

```bash
swift build -c debug
```
Expected: green build.

- [ ] **Step 6.5: Run the test suite**

```bash
swift test
```
Expected: green.

---

## Task 7: Real-bundle verification on the existing `gemma4-e2b` bundle

**Files:** None modified. This is a measurement step that produces the first ANE baseline JSON.

**Why:** The plan claims the new flags work end-to-end. The only way to prove it is to run them against an existing real bundle, capture a baseline, re-run, and confirm the tripwire fires when forced. The artifacts produced here also become reference baselines for downstream Phase 1.4 work.

- [ ] **Step 7.1: Identify the bundle**

The repository has `models/gemma4-e2b` at the parent level. Verify it is present:

```bash
ls /Users/chriskarani/Downloads/CoreML-LLM-main/models/gemma4-e2b/runtime_manifest.json
```
Expected: file exists. If missing, this task is skipped (note in `tasks/todo.md`).

- [ ] **Step 7.2: Capture a baseline JSON**

```bash
swift build -c release
.build/release/mocha-benchmark \
  ../models/gemma4-e2b "Hello." 8 2 \
  --json-out tasks/baselines/gemma4-e2b-2k-ane-baseline.json
```
Expected: a JSON file is written. Inspect it:

```bash
python3 -c 'import json; d=json.load(open("tasks/baselines/gemma4-e2b-2k-ane-baseline.json")); a=d.get("placement",{}).get("artifacts",[]); print("artifacts:", len(a)); [print(x["label"], x.get("counts",{}).get("aneOps")) for x in a]'
```
Expected: prints an artifact list with non-nil `aneOps` values for chunks that completed within the timeout. If the entire artifact list is empty or all `null`, the placement step did not run on this hardware — note the issue and continue without ANE assertions for the moment.

- [ ] **Step 7.3: Re-run with ANE tripwire passing**

```bash
.build/release/mocha-benchmark \
  ../models/gemma4-e2b "Hello." 8 2 \
  --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json \
  --max-ane-drop-percent 2.0
```
Expected: a `benchmark_assertions=passed` line, exit code 0. (The same bundle compared against itself should never drop ANE placement.)

- [ ] **Step 7.4: Force a tripwire failure to confirm wiring**

Edit `tasks/baselines/gemma4-e2b-2k-ane-baseline.json` and bump one chunk's `aneOps` upward (e.g., add 1000 ops) so the current run looks like a regression:

```bash
python3 -c '
import json
path = "tasks/baselines/gemma4-e2b-2k-ane-baseline.json"
with open(path) as f: d = json.load(f)
for art in d["placement"]["artifacts"]:
    if art.get("counts"):
        art["counts"]["aneOps"] = art["counts"]["totalOps"]  # claim 100% ANE for the baseline
        break
with open(path + ".forced", "w") as f: json.dump(d, f, indent=2)
print("wrote", path + ".forced")
'
```

```bash
.build/release/mocha-benchmark \
  ../models/gemma4-e2b "Hello." 8 2 \
  --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json.forced \
  --max-ane-drop-percent 0.5
```
Expected: a `benchmark_assertion_failed=ANE placement chunk <name> dropped ...` line on stderr and exit code 1.

Clean up the forced file:

```bash
rm tasks/baselines/gemma4-e2b-2k-ane-baseline.json.forced
```

- [ ] **Step 7.5: Record the result in `tasks/todo.md`**

Append at the bottom of `Mocha/tasks/todo.md`:

```markdown
# Phase 1.0 — ANE Diagnostics Surfacing

## Plan
- [x] `PlacementDiagnostics.runtimeNotes()` helper + tests.
- [x] Optional `placement` field on `BenchmarkAggregate` with back-compat.
- [x] `maxAneDropPercentPoints` threshold + per-chunk evaluator failure messages.
- [x] `--ane-baseline` and `--max-ane-drop-percent` CLI flags.
- [x] Placement captured once per run and forwarded to the evaluator.
- [x] Verified against `gemma4-e2b`; baseline JSON committed under `tasks/baselines/`.

## Review
- New `runtime.placement.*` notes appear in benchmark `runtime_note` output.
- ANE-drop tripwire is honored (passing run + forced-failure smoke test).
- No regressions in existing tests (`swift test` green).
- `MOCHA_PLACEMENT_TIMEOUT_SECONDS` env var continues to bound placement collection.
```

- [ ] **Step 7.6: Final full-suite green**

```bash
swift test
```
Expected: green.

---

## Self-Review Checklist (run after writing the plan, before handoff)

- **Spec coverage:** This plan implements section 4.3 of `docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md` (the `runtime.placement.*` diagnostics surfacing and the `--ane-baseline` / `--max-ane-drop-percent` benchmark gating). Sections 4.1, 4.2, 4.4, 4.5 are in subsequent plans not written yet.
- **Placeholder scan:** No `TBD`, no `add appropriate error handling`, no "similar to Task N". Every task has the exact code, the exact command, and the expected output.
- **Type consistency:** `placement: PlacementDiagnostics?` is named identically across `BenchmarkAggregate.init`, `BenchmarkEvaluator.aggregate`, and the CLI. `maxAneDropPercentPoints` is named identically across `BenchmarkThresholds.init`, the evaluator's threshold lookup, and the CLI parser.
- **Code matches the codebase:** The framework choice (XCTest, not Swift Testing) matches every other test file under `Tests/MochaTests/`. The diagnostic-note key style (`runtime.placement.*`) matches the existing `runtime.turbo_quant.*` and `runtime.contract.*` keys. The flag-parsing convention (manual rebuild of an immutable `BenchmarkThresholds`) matches the existing `--min-avg-tok-per-sec` style.
- **No git assumed:** All "checkpoint" steps are `swift test` runs; no `git commit` is required.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-ane-diagnostics-surfacing.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints for review.
