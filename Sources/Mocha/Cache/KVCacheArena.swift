import Foundation

/// Session-local logical ownership for KV cache state.
///
/// This type currently models indexing and reset semantics only. The next phase
/// will attach physical CoreML buffer ownership to the arena.
public actor KVCacheArena {
    public struct Layout: Sendable {
        public let contextLength: Int
        public let slidingWindow: Int

        public init(contextLength: Int, slidingWindow: Int) {
            self.contextLength = contextLength
            self.slidingWindow = slidingWindow
        }
    }

    public let layout: Layout

    private(set) var logicalPosition: Int = 0
    private(set) var slidingWriteIndex: Int = 0
    private(set) var sequenceID: UInt64 = 0

    public init(layout: Layout) {
        self.layout = layout
    }

    public func beginSequence() {
        logicalPosition = 0
        slidingWriteIndex = 0
        sequenceID &+= 1
    }

    public func advance() {
        logicalPosition += 1
        slidingWriteIndex = logicalPosition % max(layout.slidingWindow, 1)
    }

    public func append(count: Int) {
        guard count > 0 else { return }
        logicalPosition += count
        slidingWriteIndex = logicalPosition % max(layout.slidingWindow, 1)
    }

    public func slidingSlot(for logicalTokenIndex: Int) -> Int {
        logicalTokenIndex % max(layout.slidingWindow, 1)
    }

    public func isContextExceeded(afterAppending count: Int) -> Bool {
        logicalPosition + count > layout.contextLength
    }
}
