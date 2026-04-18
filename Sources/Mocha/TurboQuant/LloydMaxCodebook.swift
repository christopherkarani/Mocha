import Foundation

/// Standard-normal Lloyd-Max scalar quantizer used by TurboQuant.
///
/// The runtime keeps the historical 4-bit API for backwards compatibility,
/// but the implementation now supports 1...8 bits and caches codebooks by
/// bit width.
struct LloydMaxCodebook: Sendable {
    let bits: Int
    let centroids: [Float]
    let boundaries: [Float]
    let zeroIndex: UInt8

    private static let cacheLock = NSLock()
    private static var cache: [Int: LloydMaxCodebook] = [:]

    init(bits: Int) {
        self = Self.codebook(bits: bits)
    }

    private init(bits: Int, centroids: [Float], boundaries: [Float], zeroIndex: UInt8) {
        self.bits = bits
        self.centroids = centroids
        self.boundaries = boundaries
        self.zeroIndex = zeroIndex
    }

    static var centroids: [Float] {
        codebook(bits: 4).centroids
    }

    static var boundaries: [Float] {
        codebook(bits: 4).boundaries
    }

    static func quantize(_ value: Float) -> UInt8 {
        codebook(bits: 4).quantize(value)
    }

    static func dequantize(_ index: UInt8) -> Float {
        codebook(bits: 4).dequantize(index)
    }

    func quantize(_ value: Float) -> UInt8 {
        var low = 0
        var high = boundaries.count
        while low < high {
            let mid = (low + high) / 2
            if value > boundaries[mid] {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return UInt8(low)
    }

    func dequantize(_ index: UInt8) -> Float {
        centroids[min(Int(index), centroids.count - 1)]
    }

    static func codebook(bits: Int) -> LloydMaxCodebook {
        precondition((1...8).contains(bits), "TurboQuant only supports 1...8 bits")

        cacheLock.lock()
        if let cached = cache[bits] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        let levels = 1 << bits
        let epsilon: Float = 1e-5
        var centroids = (0..<levels).map { index in
            let p = (Float(index) + 0.5) / Float(levels)
            return inverseNormalCDF(min(max(p, epsilon), 1 - epsilon))
        }

        for _ in 0..<48 {
            var fullBoundaries = [Float](repeating: 0, count: levels + 1)
            fullBoundaries[0] = -.infinity
            fullBoundaries[levels] = .infinity
            if levels > 1 {
                for index in 0..<(levels - 1) {
                    fullBoundaries[index + 1] = (centroids[index] + centroids[index + 1]) * 0.5
                }
            }

            var updated = centroids
            for index in 0..<levels {
                updated[index] = conditionalMean(lower: fullBoundaries[index], upper: fullBoundaries[index + 1])
            }

            let shift = zip(updated, centroids).map { abs($0 - $1) }.max() ?? 0
            centroids = updated
            if shift < 1e-6 {
                break
            }
        }

        let boundaries = (0..<(levels - 1)).map { index in
            (centroids[index] + centroids[index + 1]) * 0.5
        }
        let zeroIndex = UInt8(
            centroids.enumerated().min(by: { abs($0.element) < abs($1.element) })?.offset ?? 0
        )
        let codebook = LloydMaxCodebook(bits: bits, centroids: centroids, boundaries: boundaries, zeroIndex: zeroIndex)

        cacheLock.lock()
        cache[bits] = codebook
        cacheLock.unlock()
        return codebook
    }

    private static func conditionalMean(lower: Float, upper: Float) -> Float {
        let denom = max(normalCDF(upper) - normalCDF(lower), 1e-12)
        let numerator = normalPDF(lower) - normalPDF(upper)
        return numerator / denom
    }

    private static func normalPDF(_ x: Float) -> Float {
        guard x.isFinite else { return 0 }
        let coefficient: Float = 0.398_942_3
        return coefficient * exp(-0.5 * x * x)
    }

    private static func normalCDF(_ x: Float) -> Float {
        if x == -.infinity { return 0 }
        if x == .infinity { return 1 }
        return 0.5 * erfcf(-x / sqrt(2))
    }

    private static func inverseNormalCDF(_ p: Float) -> Float {
        let a: [Float] = [
            -39.696_83,
            220.946_09,
            -275.928_5,
            138.357_76,
            -30.664_799,
            2.506_628_3,
        ]
        let b: [Float] = [
            -54.476_097,
            161.585_84,
            -155.698_97,
            66.801_315,
            -13.280_682,
        ]
        let c: [Float] = [
            -0.007_784_894,
            -0.322_396_46,
            -2.400_758_3,
            -2.549_732_7,
            4.374_664_3,
            2.938_164,
        ]
        let d: [Float] = [
            0.007_784_696,
            0.322_467_12,
            2.445_134_2,
            3.754_408_6,
        ]

        let plow: Float = 0.02425
        let phigh: Float = 1 - plow

        if p < plow {
            let q = sqrt(-2 * log(p))
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        }

        if p > phigh {
            let q = sqrt(-2 * log(1 - p))
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        }

        let q = p - 0.5
        let r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    }
}
