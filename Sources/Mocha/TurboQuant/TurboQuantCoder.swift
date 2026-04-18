import Accelerate
import Foundation

/// Encodes and decodes single vectors using TurboQuant.
///
/// Encode: extract norm -> normalize -> rotate -> quantize -> pack.
/// Decode: unpack -> dequantize -> inverse rotate -> scale by norm.
///
/// The coder accepts arbitrary logical dimensions. When the dimension is not a
/// power of two it zero-pads to the next power of two so the WHT path still
/// works for mixed-precision subvectors.
struct TurboQuantCoder {
    let dim: Int
    let bits: Int
    let transformDim: Int
    let packedByteCount: Int

    private let codebook: LloydMaxCodebook
    private var wht: WalshHadamardTransform
    private var scratchA: [Float]
    private var scratchB: [Float]
    private var scratchIndices: [UInt8]

    init(dim: Int, bits: Int, seed: UInt64) {
        precondition(dim > 0, "dim must be positive")
        precondition((1...8).contains(bits), "TurboQuant only supports 1...8 bits")

        self.dim = dim
        self.bits = bits
        self.transformDim = Self.nextPowerOfTwo(dim)
        self.packedByteCount = BitPacker.packedByteCount(valueCount: transformDim, bits: bits)
        self.codebook = LloydMaxCodebook(bits: bits)
        self.wht = WalshHadamardTransform(dim: transformDim, seed: seed)
        self.scratchA = [Float](repeating: 0, count: transformDim)
        self.scratchB = [Float](repeating: 0, count: transformDim)
        self.scratchIndices = [UInt8](repeating: 0, count: transformDim)
    }

    @discardableResult
    mutating func encode(input: UnsafeBufferPointer<Float>, packed: UnsafeMutableBufferPointer<UInt8>) -> Float {
        precondition(input.count >= dim)
        precondition(packed.count >= packedByteCount)

        var normSq: Float = 0
        vDSP_svesq(input.baseAddress!, 1, &normSq, vDSP_Length(dim))
        let norm = sqrtf(normSq)

        if norm <= 1e-10 {
            scratchIndices.withUnsafeMutableBufferPointer { indices in
                indices.initialize(repeating: codebook.zeroIndex)
                let readOnly = UnsafeBufferPointer(start: indices.baseAddress, count: indices.count)
                BitPacker.pack(indices: readOnly, bits: bits, into: packed)
            }
            return 0
        }

        var invNorm = 1.0 / norm
        scratchA.withUnsafeMutableBufferPointer { normalized in
            vDSP_vsmul(input.baseAddress!, 1, &invNorm, normalized.baseAddress!, 1, vDSP_Length(dim))
            if transformDim > dim {
                memset(
                    normalized.baseAddress!.advanced(by: dim),
                    0,
                    (transformDim - dim) * MemoryLayout<Float>.stride
                )
            }
        }

        scratchA.withUnsafeBufferPointer { normalized in
            scratchB.withUnsafeMutableBufferPointer { rotated in
                wht.forward(normalized, output: rotated)
            }
        }

        for index in 0..<transformDim {
            scratchIndices[index] = codebook.quantize(scratchB[index])
        }

        scratchIndices.withUnsafeBufferPointer { indices in
            BitPacker.pack(indices: indices, bits: bits, into: packed)
        }

        return norm
    }

    mutating func decode(packed: UnsafeBufferPointer<UInt8>, norm: Float, output: UnsafeMutableBufferPointer<Float>) {
        precondition(packed.count >= packedByteCount)
        precondition(output.count >= dim)

        scratchIndices.withUnsafeMutableBufferPointer { indices in
            BitPacker.unpack(packed: packed, bits: bits, into: indices)
        }

        for index in 0..<transformDim {
            scratchA[index] = codebook.dequantize(scratchIndices[index])
        }

        scratchA.withUnsafeBufferPointer { rotated in
            scratchB.withUnsafeMutableBufferPointer { reconstructed in
                wht.inverse(rotated, output: reconstructed)
            }
        }

        var scale = norm
        scratchB.withUnsafeBufferPointer { reconstructed in
            vDSP_vsmul(
                reconstructed.baseAddress!, 1,
                &scale,
                output.baseAddress!, 1,
                vDSP_Length(dim)
            )
        }
    }

    private static func nextPowerOfTwo(_ value: Int) -> Int {
        var result = 1
        while result < value {
            result <<= 1
        }
        return result
    }
}
