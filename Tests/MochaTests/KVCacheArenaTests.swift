import XCTest
@testable import Mocha

final class KVCacheArenaTests: XCTestCase {
    func testBeginSequenceResetsIndicesAndAdvancesSequenceID() async {
        let arena = KVCacheArena(layout: .init(contextLength: 16, slidingWindow: 4))

        await arena.append(count: 3)
        let initialSequenceID = await arena.sequenceID

        await arena.beginSequence()

        let logicalPosition = await arena.logicalPosition
        let slidingWriteIndex = await arena.slidingWriteIndex
        let nextSequenceID = await arena.sequenceID

        XCTAssertEqual(logicalPosition, 0)
        XCTAssertEqual(slidingWriteIndex, 0)
        XCTAssertEqual(nextSequenceID, initialSequenceID + 1)
    }

    func testAppendWrapsSlidingWriteIndexWithinSlidingWindow() async {
        let arena = KVCacheArena(layout: .init(contextLength: 32, slidingWindow: 4))

        await arena.beginSequence()
        await arena.append(count: 6)

        let logicalPosition = await arena.logicalPosition
        let slidingWriteIndex = await arena.slidingWriteIndex
        let directSlot = await arena.slidingSlot(for: 6)
        let withinContext = await arena.isContextExceeded(afterAppending: 26)
        let exceedsContext = await arena.isContextExceeded(afterAppending: 27)

        XCTAssertEqual(logicalPosition, 6)
        XCTAssertEqual(slidingWriteIndex, 2)
        XCTAssertEqual(directSlot, 2)
        XCTAssertFalse(withinContext)
        XCTAssertTrue(exceedsContext)
    }
}
