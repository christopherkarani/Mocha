import XCTest
@testable import Mocha

final class IncrementalMaskUpdaterTests: XCTestCase {
    private func makeBuffer(_ length: Int, fill: UInt16 = 0xFC00) -> [UInt16] {
        Array(repeating: fill, count: length)
    }

    // MARK: - Causal full

    func testRebuildCausalFullMarksVisiblePositionsZero() {
        var buffer = makeBuffer(8)
        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildCausalFull(
                pointer: buf.baseAddress!,
                length: 8,
                position: 3
            )
        }

        XCTAssertEqual(buffer, [0, 0, 0, 0, 0xFC00, 0xFC00, 0xFC00, 0xFC00])
    }

    func testCausalFullDeltaFromSequentialAdvanceMatchesRebuild() {
        let length = 16

        for position in 0..<length {
            var delta = makeBuffer(length)
            var rebuilt = makeBuffer(length)

            // Start from a fresh rebuild at position 0, then delta to position.
            delta.withUnsafeMutableBufferPointer { buf in
                IncrementalMaskUpdater.rebuildCausalFull(
                    pointer: buf.baseAddress!,
                    length: length,
                    position: 0
                )
                if position > 0 {
                    for next in 1...position {
                        IncrementalMaskUpdater.applyCausalFullDelta(
                            pointer: buf.baseAddress!,
                            length: length,
                            position: next
                        )
                    }
                }
            }

            rebuilt.withUnsafeMutableBufferPointer { buf in
                IncrementalMaskUpdater.rebuildCausalFull(
                    pointer: buf.baseAddress!,
                    length: length,
                    position: position
                )
            }

            XCTAssertEqual(delta, rebuilt, "delta mismatch at position \(position)")
        }
    }

    func testCausalFullDeltaClampsToLength() {
        let length = 4
        var buffer = makeBuffer(length)

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildCausalFull(
                pointer: buf.baseAddress!,
                length: length,
                position: 0
            )
            // Past the end — must not crash or write OOB.
            IncrementalMaskUpdater.applyCausalFullDelta(
                pointer: buf.baseAddress!,
                length: length,
                position: length
            )
            IncrementalMaskUpdater.applyCausalFullDelta(
                pointer: buf.baseAddress!,
                length: length,
                position: length + 10
            )
        }

        // Only position 0 should be visible.
        XCTAssertEqual(buffer, [0, 0xFC00, 0xFC00, 0xFC00])
    }

    // MARK: - Sliding causal

    func testRebuildSlidingCausalWindowFillsFromTail() {
        let window = 4
        var buffer = makeBuffer(window, fill: 0xFC00)

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildSlidingCausal(
                pointer: buf.baseAddress!,
                length: window,
                position: 0
            )
        }
        XCTAssertEqual(buffer, [0xFC00, 0xFC00, 0xFC00, 0])

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildSlidingCausal(
                pointer: buf.baseAddress!,
                length: window,
                position: 2
            )
        }
        XCTAssertEqual(buffer, [0xFC00, 0, 0, 0])

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildSlidingCausal(
                pointer: buf.baseAddress!,
                length: window,
                position: 3
            )
        }
        XCTAssertEqual(buffer, [0, 0, 0, 0])

        // Saturated: past the window, all slots stay visible.
        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildSlidingCausal(
                pointer: buf.baseAddress!,
                length: window,
                position: 10
            )
        }
        XCTAssertEqual(buffer, [0, 0, 0, 0])
    }

    func testSlidingDeltaFromSequentialAdvanceMatchesRebuild() {
        let window = 8
        for position in 0..<(window * 2) {
            var delta = makeBuffer(window)
            var rebuilt = makeBuffer(window)

            delta.withUnsafeMutableBufferPointer { buf in
                IncrementalMaskUpdater.rebuildSlidingCausal(
                    pointer: buf.baseAddress!,
                    length: window,
                    position: 0
                )
                if position > 0 {
                    for next in 1...position {
                        IncrementalMaskUpdater.applySlidingCausalDelta(
                            pointer: buf.baseAddress!,
                            length: window,
                            position: next
                        )
                    }
                }
            }

            rebuilt.withUnsafeMutableBufferPointer { buf in
                IncrementalMaskUpdater.rebuildSlidingCausal(
                    pointer: buf.baseAddress!,
                    length: window,
                    position: position
                )
            }

            XCTAssertEqual(delta, rebuilt, "sliding delta mismatch at position \(position)")
        }
    }

    // MARK: - Update mask

    func testRebuildUpdateMaskIsSingleHot() {
        let length = 8
        var buffer = makeBuffer(length)

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: buf.baseAddress!,
                length: length,
                position: 3
            )
        }

        XCTAssertEqual(buffer, [0, 0, 0, 0x3C00, 0, 0, 0, 0])
    }

    func testUpdateMaskDeltaClearsPrevAndSetsCurrent() {
        let length = 8
        var buffer = makeBuffer(length)

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: buf.baseAddress!,
                length: length,
                position: 0
            )
            for next in 1...5 {
                IncrementalMaskUpdater.applyUpdateMaskDelta(
                    pointer: buf.baseAddress!,
                    length: length,
                    position: next,
                    previousPosition: next - 1
                )
            }
        }

        XCTAssertEqual(buffer, [0, 0, 0, 0, 0, 0x3C00, 0, 0])
    }

    func testUpdateMaskDeltaClampsAtBoundary() {
        let length = 4
        var buffer = makeBuffer(length)

        buffer.withUnsafeMutableBufferPointer { buf in
            IncrementalMaskUpdater.rebuildUpdateMask(
                pointer: buf.baseAddress!,
                length: length,
                position: length - 1
            )
            IncrementalMaskUpdater.applyUpdateMaskDelta(
                pointer: buf.baseAddress!,
                length: length,
                position: length + 2,
                previousPosition: length - 1
            )
        }
        // Clamped to last slot; prev and curr collapse to same index so single-hot preserved.
        XCTAssertEqual(buffer, [0, 0, 0, 0x3C00])
    }
}
