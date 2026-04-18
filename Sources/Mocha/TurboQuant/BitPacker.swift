import Foundation

enum BitPacker {
    static func packedByteCount(valueCount: Int, bits: Int) -> Int {
        precondition(valueCount >= 0)
        precondition((1...8).contains(bits))
        return (valueCount * bits + 7) / 8
    }

    static func pack(
        indices: UnsafeBufferPointer<UInt8>,
        bits: Int,
        into packed: UnsafeMutableBufferPointer<UInt8>
    ) {
        precondition((1...8).contains(bits))
        let requiredBytes = packedByteCount(valueCount: indices.count, bits: bits)
        precondition(packed.count >= requiredBytes)
        memset(packed.baseAddress!, 0, requiredBytes)

        let mask = UInt16((1 << bits) - 1)
        var bitOffset = 0
        for index in indices {
            let value = UInt16(index) & mask
            let byteOffset = bitOffset >> 3
            let shift = bitOffset & 7

            packed[byteOffset] |= UInt8((value << shift) & 0xFF)
            if shift + bits > 8 {
                packed[byteOffset + 1] |= UInt8(value >> (8 - shift))
            }

            bitOffset += bits
        }
    }

    static func unpack(
        packed: UnsafeBufferPointer<UInt8>,
        bits: Int,
        into indices: UnsafeMutableBufferPointer<UInt8>
    ) {
        precondition((1...8).contains(bits))
        let requiredBytes = packedByteCount(valueCount: indices.count, bits: bits)
        precondition(packed.count >= requiredBytes)

        let mask = UInt16((1 << bits) - 1)
        var bitOffset = 0
        for index in 0..<indices.count {
            let byteOffset = bitOffset >> 3
            let shift = bitOffset & 7

            var value = UInt16(packed[byteOffset]) >> shift
            if shift + bits > 8 {
                value |= UInt16(packed[byteOffset + 1]) << (8 - shift)
            }

            indices[index] = UInt8(value & mask)
            bitOffset += bits
        }
    }
}
