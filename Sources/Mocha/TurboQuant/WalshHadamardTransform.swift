import Accelerate
import Foundation

/// Randomized Walsh-Hadamard Transform for TurboQuant rotation.
///
/// Applies random sign flips followed by an unnormalized WHT butterfly.
/// For d=128, the transform uses 7 butterfly stages. The forward transform
/// Gaussianizes unit-sphere vectors: each output coordinate ≈ N(0, 1).
///
/// Uses Accelerate vDSP operations for vectorized butterfly stages.
struct WalshHadamardTransform {
    let dim: Int
    let signs: [Float]
    private var scratch: [Float]

    init(dim: Int, seed: UInt64) {
        precondition(dim > 0 && (dim & (dim - 1)) == 0, "dim must be a power of 2")
        self.dim = dim
        var rng = seed
        var s = [Float](repeating: 1.0, count: dim)
        for i in 0..<dim {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            s[i] = (rng >> 63) == 0 ? 1.0 : -1.0
        }
        self.signs = s
        self.scratch = [Float](repeating: 0, count: dim)
    }

    mutating func forward(_ input: UnsafeBufferPointer<Float>, output: UnsafeMutableBufferPointer<Float>) {
        precondition(input.count >= dim && output.count >= dim)

        // Apply signs: output = signs * input
        signs.withUnsafeBufferPointer { signsPtr in
            vDSP_vmul(
                input.baseAddress!, 1,
                signsPtr.baseAddress!, 1,
                output.baseAddress!, 1,
                vDSP_Length(dim)
            )
        }

        // Butterfly stages using vDSP
        butterflyInPlace(output)
    }

    mutating func inverse(_ input: UnsafeBufferPointer<Float>, output: UnsafeMutableBufferPointer<Float>) {
        precondition(input.count >= dim && output.count >= dim)

        // Copy input to output
        memcpy(output.baseAddress!, input.baseAddress!, dim * MemoryLayout<Float>.stride)

        // Butterfly stages (same as forward)
        butterflyInPlace(output)

        // Scale and apply signs: output = signs * output / dim
        var scale = 1.0 / Float(dim)
        scratch.withUnsafeMutableBufferPointer { scratchPtr in
            // output *= scale
            vDSP_vsmul(
                output.baseAddress!, 1,
                &scale,
                scratchPtr.baseAddress!, 1,
                vDSP_Length(dim)
            )
            // scratch * signs -> output
            signs.withUnsafeBufferPointer { signsPtr in
                vDSP_vmul(
                    scratchPtr.baseAddress!, 1,
                    signsPtr.baseAddress!, 1,
                    output.baseAddress!, 1,
                    vDSP_Length(dim)
                )
            }
        }
    }

    /// In-place butterfly stages using vDSP_vadd and vDSP_vsub.
    ///
    /// For each stage with block half-size `half`, processes pairs of sub-blocks:
    /// - a_new = a_old + b_old
    /// - b_new = a_old - b_old
    ///
    /// Uses scratch buffer to preserve a_old before overwriting.
    private mutating func butterflyInPlace(_ output: UnsafeMutableBufferPointer<Float>) {
        let n = dim
        var half = 1
        while half < n {
            let blockSize = half * 2
            var i = 0
            while i < n {
                let aPtr = output.baseAddress!.advanced(by: i)
                let bPtr = output.baseAddress!.advanced(by: i + half)
                let len = vDSP_Length(half)

                scratch.withUnsafeMutableBufferPointer { scratchPtr in
                    // 1. Copy a-half to scratch (preserve original a)
                    memcpy(scratchPtr.baseAddress!, aPtr, half * MemoryLayout<Float>.stride)

                    // 2. a_new = scratch(old_a) + b
                    vDSP_vadd(scratchPtr.baseAddress!, 1, bPtr, 1, aPtr, 1, len)

                    // 3. b_new = scratch(old_a) - b
                    // vDSP_vsub(B, sB, A, sA, C, sC, N) computes C[i] = A[i] - B[i]
                    vDSP_vsub(bPtr, 1, scratchPtr.baseAddress!, 1, bPtr, 1, len)
                }

                i += blockSize
            }
            half *= 2
        }
    }
}
