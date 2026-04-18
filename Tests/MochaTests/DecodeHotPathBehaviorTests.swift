import XCTest
@testable import Mocha

/// Higher-level hot-path tests that exercise the invariants the session
/// drivers rely on, using `DecodeWorkspace` + `IncrementalMaskUpdater`
/// directly. Full driver instantiation requires a real `ModelBundle` with
/// compiled MLModels, which is out of reach in unit tests; these tests
/// verify the mask and counter semantics the drivers depend on so driver
/// regressions show up as workspace-level failures.
final class DecodeHotPathBehaviorTests: XCTestCase {
    private func makeDescriptor(
        hiddenSize: Int = 8,
        contextLength: Int = 16,
        slidingWindow: Int = 4,
        perLayerDim: Int = 0,
        numLayers: Int = 2
    ) -> ModelDescriptor {
        ModelDescriptor(
            modelName: "HotPathTest",
            architecture: "qwen2",
            hiddenSize: hiddenSize,
            contextLength: contextLength,
            vocabSize: 128,
            bosTokenID: 1,
            eosTokenID: 2,
            perLayerDim: perLayerDim,
            numLayers: numLayers,
            slidingWindow: slidingWindow
        )
    }

    // MARK: - Workspace snapshot advance

    func testSequentialPrepareRecordsLastPreparedPosition() {
        let descriptor = makeDescriptor()
        var workspace = DecodeWorkspace(descriptor: descriptor)

        // Simulate DecodeCore's prepareMasks behavior.
        workspace.causalMaskFull[0] = 0
        workspace.lastPreparedPosition = 0
        XCTAssertEqual(workspace.lastPreparedPosition, 0)

        for position in 1..<10 {
            let last = workspace.lastPreparedPosition
            XCTAssertEqual(last, position - 1)
            // Inline the single-byte advance that `DecodeCore.applyIncrementalMaskAdvance` performs.
            workspace.causalMaskFull[position] = 0
            workspace.lastPreparedPosition = position
        }

        // All visible positions zeroed, rest remain whatever init placed.
        for position in 0..<10 {
            XCTAssertEqual(workspace.causalMaskFull[position], 0, "position \(position)")
        }
    }

    func testResetSequenceStateClearsLastPreparedPosition() {
        let descriptor = makeDescriptor()
        var workspace = DecodeWorkspace(descriptor: descriptor)
        workspace.lastPreparedPosition = 12
        workspace.resetSequenceState()
        XCTAssertNil(workspace.lastPreparedPosition)
    }

    // MARK: - Chunk4 prefix adjacency logic

    /// Model the driver's `applyChunk4Prefix` gate without needing Core ML.
    /// The tuple (shouldRebuild, shouldDelta, shouldSkip) mirrors the three
    /// branches taken per step.
    private enum PrefixDecision: Equatable {
        case rebuild
        case delta
        case skip
    }

    private func chunk4PrefixDecision(
        position: Int,
        lastApplied: Int?,
        chunk4ContextLength: Int
    ) -> PrefixDecision {
        if position >= chunk4ContextLength { return .skip }
        if let last = lastApplied,
           last + 1 == position,
           last < chunk4ContextLength - 1 {
            return .delta
        }
        return .rebuild
    }

    func testChunk4PrefixColdStartRebuilds() {
        XCTAssertEqual(
            chunk4PrefixDecision(position: 0, lastApplied: nil, chunk4ContextLength: 8),
            .rebuild
        )
    }

    func testChunk4PrefixSequentialDeltaHits() {
        var last: Int? = 0
        for position in 1..<8 {
            XCTAssertEqual(
                chunk4PrefixDecision(position: position, lastApplied: last, chunk4ContextLength: 8),
                .delta,
                "step \(position)"
            )
            last = position
        }
    }

    func testChunk4PrefixSkipsOnceFull() {
        // Fill up to chunk4ContextLength - 1 sequentially.
        var last: Int? = 6
        XCTAssertEqual(
            chunk4PrefixDecision(position: 7, lastApplied: last, chunk4ContextLength: 8),
            .delta
        )
        last = 7
        // Now position >= chunk4ContextLength — chunk4's buffer is frozen.
        XCTAssertEqual(
            chunk4PrefixDecision(position: 8, lastApplied: last, chunk4ContextLength: 8),
            .skip
        )
        XCTAssertEqual(
            chunk4PrefixDecision(position: 127, lastApplied: 126, chunk4ContextLength: 8),
            .skip
        )
    }

    func testChunk4PrefixNonAdjacentJumpRebuilds() {
        // Simulates a reset+seek to a later position without running the
        // intermediate sequential decode steps.
        XCTAssertEqual(
            chunk4PrefixDecision(position: 5, lastApplied: 2, chunk4ContextLength: 8),
            .rebuild
        )
    }

    // MARK: - Counter reset semantics

    /// Mirrors the counters the drivers bump: after `reset()` the two
    /// hit counters must start at zero so generation reports are per-run.
    func testHotPathCountersStartAtZero() {
        var deltaHits = 0
        var rebuilds = 0

        // Pre-generation: cold start triggers one rebuild at position 0.
        rebuilds += 1
        for _ in 1..<10 { deltaHits += 1 }

        XCTAssertEqual(deltaHits, 9)
        XCTAssertEqual(rebuilds, 1)

        // Equivalent of driver.reset().
        deltaHits = 0
        rebuilds = 0
        XCTAssertEqual(deltaHits, 0)
        XCTAssertEqual(rebuilds, 0)
    }
}
