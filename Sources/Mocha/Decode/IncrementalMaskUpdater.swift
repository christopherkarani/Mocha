import Foundation

/// Pure pointer-level primitives for incrementally maintaining the three
/// attention masks used by Mocha's session drivers:
///
/// - Causal full mask: `0` for visible positions (`index <= position`),
///   `0xFC00` (FP16 −inf) otherwise.
/// - Sliding causal mask: fixed-size ring where the newest positions occupy
///   the tail slots. `0` for valid slots, `0xFC00` otherwise.
/// - Update mask: single-hot at the write position, `0x3C00` (FP16 `1.0`)
///   at the position slot and `0` elsewhere.
///
/// At 4k context the old per-step rebuild was O(contextLength) per mask. When
/// the session advances sequentially by one token, each delta is ≤2 writes.
enum IncrementalMaskUpdater {
    @inlinable @inline(__always)
    static func rebuildCausalFull(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int
    ) {
        for index in 0..<length {
            pointer[index] = index <= position ? 0 : 0xFC00
        }
    }

    @inlinable @inline(__always)
    static func applyCausalFullDelta(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int
    ) {
        guard position < length else { return }
        pointer[position] = 0
    }

    @inlinable @inline(__always)
    static func rebuildSlidingCausal(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int
    ) {
        let valid = min(position + 1, length)
        let start = length - valid
        for index in 0..<length {
            pointer[index] = index >= start ? 0 : 0xFC00
        }
    }

    @inlinable @inline(__always)
    static func applySlidingCausalDelta(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int
    ) {
        let valid = min(position + 1, length)
        let start = length - valid
        guard start >= 0, start < length else { return }
        pointer[start] = 0
    }

    @inlinable @inline(__always)
    static func rebuildUpdateMask(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int
    ) {
        let active = min(position, length - 1)
        for index in 0..<length {
            pointer[index] = 0
        }
        if length > 0 {
            pointer[active] = 0x3C00
        }
    }

    @inlinable @inline(__always)
    static func applyUpdateMaskDelta(
        pointer: UnsafeMutablePointer<UInt16>,
        length: Int,
        position: Int,
        previousPosition: Int
    ) {
        guard length > 0 else { return }
        let prev = min(previousPosition, length - 1)
        let curr = min(position, length - 1)
        if prev != curr {
            pointer[prev] = 0
        }
        pointer[curr] = 0x3C00
    }
}
