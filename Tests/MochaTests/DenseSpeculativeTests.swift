import XCTest
@testable import Mocha

final class DenseSpeculativeTests: XCTestCase {
    func testVerifyCausalMaskRebuildFillsVisiblePrefixPerRow() {
        let contextLength = 8
        let nVerify = 4
        var storage = [UInt16](repeating: 0xFFFF, count: contextLength * nVerify)

        let usedDelta = storage.withUnsafeMutableBufferPointer { buffer in
            DenseChunkedModelSessionDriver.updateVerifyCausalMask(
                pointer: buffer.baseAddress!,
                contextLength: contextLength,
                nVerify: nVerify,
                basePosition: 2,
                previousBasePosition: nil
            )
        }

        XCTAssertFalse(usedDelta)
        XCTAssertEqual(Array(storage[0..<8]), [0, 0, 0, 0, 0xFC00, 0xFC00, 0xFC00, 0xFC00])
        XCTAssertEqual(Array(storage[8..<16]), [0, 0, 0, 0, 0, 0xFC00, 0xFC00, 0xFC00])
        XCTAssertEqual(Array(storage[16..<24]), [0, 0, 0, 0, 0, 0, 0xFC00, 0xFC00])
        XCTAssertEqual(Array(storage[24..<32]), [0, 0, 0, 0, 0, 0, 0, 0xFC00])
    }

    func testVerifyCausalMaskDeltaUpdatesOnlyNewlyVisiblePositions() {
        let contextLength = 8
        let nVerify = 4
        var storage = [UInt16](repeating: 0, count: contextLength * nVerify)

        _ = storage.withUnsafeMutableBufferPointer { buffer in
            DenseChunkedModelSessionDriver.updateVerifyCausalMask(
                pointer: buffer.baseAddress!,
                contextLength: contextLength,
                nVerify: nVerify,
                basePosition: 1,
                previousBasePosition: nil
            )
        }

        let usedDelta = storage.withUnsafeMutableBufferPointer { buffer in
            DenseChunkedModelSessionDriver.updateVerifyCausalMask(
                pointer: buffer.baseAddress!,
                contextLength: contextLength,
                nVerify: nVerify,
                basePosition: 4,
                previousBasePosition: 1
            )
        }

        XCTAssertTrue(usedDelta)
        XCTAssertEqual(Array(storage[0..<8]), [0, 0, 0, 0, 0, 0, 0xFC00, 0xFC00])
        XCTAssertEqual(Array(storage[8..<16]), [0, 0, 0, 0, 0, 0, 0, 0xFC00])
        XCTAssertEqual(Array(storage[16..<24]), [0, 0, 0, 0, 0, 0, 0, 0])
        XCTAssertEqual(Array(storage[24..<32]), [0, 0, 0, 0, 0, 0, 0, 0])
    }

    func testVerifyCausalMaskBackwardJumpRebuilds() {
        let contextLength = 8
        let nVerify = 4
        var storage = [UInt16](repeating: 0, count: contextLength * nVerify)

        _ = storage.withUnsafeMutableBufferPointer { buffer in
            DenseChunkedModelSessionDriver.updateVerifyCausalMask(
                pointer: buffer.baseAddress!,
                contextLength: contextLength,
                nVerify: nVerify,
                basePosition: 4,
                previousBasePosition: nil
            )
        }

        let usedDelta = storage.withUnsafeMutableBufferPointer { buffer in
            DenseChunkedModelSessionDriver.updateVerifyCausalMask(
                pointer: buffer.baseAddress!,
                contextLength: contextLength,
                nVerify: nVerify,
                basePosition: 1,
                previousBasePosition: 4
            )
        }

        XCTAssertFalse(usedDelta)
        XCTAssertEqual(Array(storage[0..<8]), [0, 0, 0, 0xFC00, 0xFC00, 0xFC00, 0xFC00, 0xFC00])
        XCTAssertEqual(Array(storage[8..<16]), [0, 0, 0, 0, 0xFC00, 0xFC00, 0xFC00, 0xFC00])
    }

    func testShadowCommitPlanAllowsFullMatchWithoutPadding() {
        let plan = DenseChunkedModelSessionDriver.makeShadowCommitPlan(
            maxOutputTokens: 4,
            draftedTokenCount: 3,
            acceptedDraftTokenCount: 3,
            nVerify: 4
        )

        XCTAssertEqual(
            plan,
            DenseChunkedModelSessionDriver.SpeculativeShadowCommitPlan(
                emittedTokenCount: 4,
                consumedTokenCount: 4,
                draftedTokenCount: 3,
                acceptedDraftTokenCount: 3
            )
        )
    }

    func testShadowCommitPlanRejectsPaddedVerifyTail() {
        let plan = DenseChunkedModelSessionDriver.makeShadowCommitPlan(
            maxOutputTokens: 4,
            draftedTokenCount: 2,
            acceptedDraftTokenCount: 2,
            nVerify: 4
        )

        XCTAssertNil(plan)
    }

    func testShadowCommitPlanRejectsPartialAcceptance() {
        let plan = DenseChunkedModelSessionDriver.makeShadowCommitPlan(
            maxOutputTokens: 4,
            draftedTokenCount: 3,
            acceptedDraftTokenCount: 2,
            nVerify: 4
        )

        XCTAssertNil(plan)
    }

    func testShadowCommitPlanRejectsInsufficientTokenBudget() {
        let plan = DenseChunkedModelSessionDriver.makeShadowCommitPlan(
            maxOutputTokens: 3,
            draftedTokenCount: 3,
            acceptedDraftTokenCount: 3,
            nVerify: 4
        )

        XCTAssertNil(plan)
    }

    func testShadowCommitPlanRejectsZeroDraftTokens() {
        let plan = DenseChunkedModelSessionDriver.makeShadowCommitPlan(
            maxOutputTokens: 1,
            draftedTokenCount: 0,
            acceptedDraftTokenCount: 0,
            nVerify: 1
        )

        XCTAssertNil(plan)
    }
}
