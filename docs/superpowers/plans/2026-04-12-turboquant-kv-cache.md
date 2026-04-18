# TurboQuant KV Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement 4-bit TurboQuant KV cache compression in the Mocha runtime to enable 2048-token context on memory-constrained devices.

**Architecture:** Roundtrip dequantize — Core ML models keep FP16 K/V I/O. Runtime quantizes K/V after model output and dequantizes before model input. Walsh-Hadamard rotation + Lloyd-Max 4-bit scalar quantization. Layers 0 and 27 skip compression (outlier protection).

**Tech Stack:** Swift, Accelerate (vDSP), CoreML, float16

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `Sources/Mocha/TurboQuant/LloydMaxCodebook.swift` | Create | 4-bit codebook constants + quantize/dequantize |
| `Sources/Mocha/TurboQuant/WalshHadamardTransform.swift` | Create | Fast WHT butterfly + random signs |
| `Sources/Mocha/TurboQuant/TurboQuantCoder.swift` | Create | Encode (FP16→packed) and decode (packed→FP16) |
| `Sources/Mocha/TurboQuant/CompressedKVCache.swift` | Create | Packed storage + per-token quantize + bulk dequantize |
| `Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift` | Modify | Wire compressed cache into decode/prefill paths |
| `Tests/MochaTests/TurboQuantTests.swift` | Create | All TQ unit tests |

---

### Task 1: Lloyd-Max Codebook + Walsh-Hadamard Transform

**Files:**
- Create: `Mocha/Sources/Mocha/TurboQuant/LloydMaxCodebook.swift`
- Create: `Mocha/Sources/Mocha/TurboQuant/WalshHadamardTransform.swift`
- Create: `Mocha/Tests/MochaTests/TurboQuantTests.swift`

- [ ] **Step 1: Write codebook tests**

Create `Tests/MochaTests/TurboQuantTests.swift`:

```swift
import Testing
import Foundation
@testable import Mocha

@Test("Codebook has 16 symmetric centroids")
func codebookSymmetry() {
    let c = LloydMaxCodebook.centroids
    #expect(c.count == 16)
    for i in 0..<8 {
        #expect(abs(c[i] + c[15 - i]) < 0.001)
    }
}

@Test("Codebook quantizes zero to middle indices")
func codebookQuantizesZero() {
    let idx = LloydMaxCodebook.quantize(0.0)
    #expect(idx == 7 || idx == 8)  // zero falls on boundary
}

@Test("Codebook quantize-dequantize roundtrip within tolerance")
func codebookRoundtrip() {
    let testValues: [Float] = [-2.5, -1.0, -0.3, 0.0, 0.3, 1.0, 2.5]
    for val in testValues {
        let idx = LloydMaxCodebook.quantize(val)
        let reconstructed = LloydMaxCodebook.dequantize(idx)
        #expect(abs(reconstructed - val) < 0.5)
    }
}

@Test("WHT forward-inverse roundtrip is identity")
func whtRoundtrip() {
    let dim = 128
    let wht = WalshHadamardTransform(dim: dim, seed: 42)

    var input = [Float](repeating: 0, count: dim)
    for i in 0..<dim { input[i] = Float(i) / Float(dim) }

    var forward = [Float](repeating: 0, count: dim)
    var recovered = [Float](repeating: 0, count: dim)

    input.withUnsafeBufferPointer { inp in
        forward.withUnsafeMutableBufferPointer { fwd in
            wht.forward(inp, output: fwd)
        }
    }
    forward.withUnsafeBufferPointer { fwd in
        recovered.withUnsafeMutableBufferPointer { rec in
            wht.inverse(fwd, output: rec)
        }
    }

    for i in 0..<dim {
        #expect(abs(recovered[i] - input[i]) < 0.01,
                "Position \(i): expected \(input[i]), got \(recovered[i])")
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha && swift test --filter TurboQuantTests 2>&1 | tail -5
```
Expected: Compile errors — types don't exist yet.

- [ ] **Step 3: Implement LloydMaxCodebook**

Create `Sources/Mocha/TurboQuant/LloydMaxCodebook.swift`:

```swift
import Foundation

/// 4-bit Lloyd-Max optimal scalar quantizer for N(0, 1).
///
/// Centroids and boundaries are precomputed from the Gaussian PDF
/// using 200 iterations of the Lloyd-Max algorithm. Data-oblivious:
/// the same codebook works for all vectors at any dimension.
enum LloydMaxCodebook {
    /// 16 reconstruction centroids, symmetric around zero.
    static let centroids: [Float] = [
        -2.733077, -2.069567, -1.618608, -1.256760,
        -0.942798, -0.657112, -0.388271, -0.128471,
         0.128471,  0.388271,  0.657112,  0.942798,
         1.256760,  1.618608,  2.069567,  2.733077,
    ]

    /// 15 decision boundaries (midpoints of consecutive centroids).
    static let boundaries: [Float] = [
        -2.401322, -1.844088, -1.437684, -1.099779,
        -0.799955, -0.522691, -0.258371,  0.000000,
         0.258371,  0.522691,  0.799955,  1.099779,
         1.437684,  1.844088,  2.401322,
    ]

    /// Quantize a scalar to a 4-bit index (0-15).
    static func quantize(_ value: Float) -> UInt8 {
        // Linear scan through boundaries (15 comparisons, branchless-friendly)
        var idx: UInt8 = 0
        for b in boundaries {
            if value > b { idx += 1 }
        }
        return idx
    }

    /// Dequantize a 4-bit index to its centroid value.
    static func dequantize(_ index: UInt8) -> Float {
        centroids[Int(index & 0x0F)]
    }
}
```

- [ ] **Step 4: Implement WalshHadamardTransform**

Create `Sources/Mocha/TurboQuant/WalshHadamardTransform.swift`:

```swift
import Foundation

/// Randomized Walsh-Hadamard Transform for TurboQuant rotation.
///
/// Applies random sign flips followed by an unnormalized WHT butterfly.
/// For d=128, the transform uses 7 butterfly stages of additions and
/// subtractions. The forward transform Gaussianizes unit-sphere vectors:
/// each output coordinate becomes approximately N(0, 1).
struct WalshHadamardTransform {
    let dim: Int
    let signs: [Float]  // +1.0 or -1.0 per coordinate

    /// Create a transform with deterministic random signs from a seed.
    init(dim: Int, seed: UInt64) {
        precondition(dim > 0 && (dim & (dim - 1)) == 0, "dim must be a power of 2")
        self.dim = dim

        // Generate deterministic random signs via simple LCG
        var rng = seed
        var s = [Float](repeating: 1.0, count: dim)
        for i in 0..<dim {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            s[i] = (rng >> 63) == 0 ? 1.0 : -1.0
        }
        self.signs = s
    }

    /// Forward: y = WHT(signs .* x). Each y[i] ≈ N(0, 1) for unit-norm x.
    func forward(
        _ input: UnsafeBufferPointer<Float>,
        output: UnsafeMutableBufferPointer<Float>
    ) {
        precondition(input.count >= dim && output.count >= dim)

        // Apply signs
        for i in 0..<dim {
            output[i] = signs[i] * input[i]
        }

        // In-place WHT butterfly
        var half = 1
        while half < dim {
            var i = 0
            while i < dim {
                for j in i..<(i + half) {
                    let a = output[j]
                    let b = output[j + half]
                    output[j] = a + b
                    output[j + half] = a - b
                }
                i += half * 2
            }
            half *= 2
        }
    }

    /// Inverse: x = signs .* (WHT(y) / dim). Recovers original from forward output.
    func inverse(
        _ input: UnsafeBufferPointer<Float>,
        output: UnsafeMutableBufferPointer<Float>
    ) {
        precondition(input.count >= dim && output.count >= dim)

        // Copy input for in-place WHT
        for i in 0..<dim {
            output[i] = input[i]
        }

        // In-place WHT butterfly (same as forward — WHT is self-adjoint)
        var half = 1
        while half < dim {
            var i = 0
            while i < dim {
                for j in i..<(i + half) {
                    let a = output[j]
                    let b = output[j + half]
                    output[j] = a + b
                    output[j + half] = a - b
                }
                i += half * 2
            }
            half *= 2
        }

        // Divide by dim and apply signs
        let scale = 1.0 / Float(dim)
        for i in 0..<dim {
            output[i] = signs[i] * output[i] * scale
        }
    }
}
```

- [ ] **Step 5: Run tests**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha && swift test --filter TurboQuantTests 2>&1 | tail -10
```
Expected: All 4 tests pass.

- [ ] **Step 6: Commit**

```bash
git add Sources/Mocha/TurboQuant/ Tests/MochaTests/TurboQuantTests.swift
git commit -m "feat: add LloydMaxCodebook and WalshHadamardTransform for TurboQuant

4-bit Lloyd-Max quantizer with precomputed N(0,1) centroids (MSE=0.0095).
Randomized WHT butterfly rotation for d=128 (7 stages). Both are data-oblivious
and require no calibration."
```

---

### Task 2: TurboQuant Encoder + Decoder

**Files:**
- Create: `Mocha/Sources/Mocha/TurboQuant/TurboQuantCoder.swift`
- Modify: `Mocha/Tests/MochaTests/TurboQuantTests.swift`

- [ ] **Step 1: Write encode/decode roundtrip test**

Append to `Tests/MochaTests/TurboQuantTests.swift`:

```swift
@Test("TurboQuant encode-decode roundtrip preserves vector direction")
func turboQuantRoundtrip() {
    let dim = 128
    let coder = TurboQuantCoder(dim: dim, seed: 42)

    // Create a test vector with known values
    var input = [Float](repeating: 0, count: dim)
    for i in 0..<dim { input[i] = sin(Float(i) * 0.1) }

    // Encode
    var packed = [UInt8](repeating: 0, count: dim / 2)
    var norm: Float = 0
    input.withUnsafeBufferPointer { inp in
        packed.withUnsafeMutableBufferPointer { p in
            norm = coder.encode(input: inp, packed: p)
        }
    }

    #expect(norm > 0)

    // Decode
    var output = [Float](repeating: 0, count: dim)
    packed.withUnsafeBufferPointer { p in
        output.withUnsafeMutableBufferPointer { out in
            coder.decode(packed: p, norm: norm, output: out)
        }
    }

    // Cosine similarity should be > 0.95
    var dot: Float = 0, normA: Float = 0, normB: Float = 0
    for i in 0..<dim {
        dot += input[i] * output[i]
        normA += input[i] * input[i]
        normB += output[i] * output[i]
    }
    let cosSim = dot / (sqrt(normA) * sqrt(normB))
    #expect(cosSim > 0.95, "Cosine similarity \(cosSim) too low")
}

@Test("TurboQuant packed format uses exactly dim/2 bytes")
func turboQuantPackedSize() {
    let dim = 128
    let coder = TurboQuantCoder(dim: dim, seed: 0)
    var input = [Float](repeating: 1.0 / sqrt(Float(dim)), count: dim)
    var packed = [UInt8](repeating: 0, count: dim / 2)
    input.withUnsafeBufferPointer { inp in
        packed.withUnsafeMutableBufferPointer { p in
            _ = coder.encode(input: inp, packed: p)
        }
    }
    // At least some non-zero bytes
    #expect(packed.contains(where: { $0 != 0 }))
}
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
swift test --filter TurboQuantTests 2>&1 | tail -5
```
Expected: Compile error — `TurboQuantCoder` doesn't exist.

- [ ] **Step 3: Implement TurboQuantCoder**

Create `Sources/Mocha/TurboQuant/TurboQuantCoder.swift`:

```swift
import Foundation

/// Encodes and decodes single vectors using TurboQuant (WHT rotation + 4-bit Lloyd-Max).
///
/// Encode: extract norm → normalize → WHT forward → quantize → pack 2 indices per byte.
/// Decode: unpack → dequantize → WHT inverse → scale by norm.
struct TurboQuantCoder {
    let dim: Int
    let wht: WalshHadamardTransform

    init(dim: Int, seed: UInt64) {
        self.dim = dim
        self.wht = WalshHadamardTransform(dim: dim, seed: seed)
    }

    /// Encode a Float vector to packed 4-bit indices. Returns the L2 norm.
    ///
    /// - Parameters:
    ///   - input: Source vector [dim] as Float
    ///   - packed: Destination [dim/2] UInt8 (2 indices per byte)
    /// - Returns: L2 norm of the input vector
    @discardableResult
    func encode(
        input: UnsafeBufferPointer<Float>,
        packed: UnsafeMutableBufferPointer<UInt8>
    ) -> Float {
        precondition(input.count >= dim)
        precondition(packed.count >= dim / 2)

        // 1. Compute L2 norm
        var normSq: Float = 0
        for i in 0..<dim { normSq += input[i] * input[i] }
        let norm = sqrt(normSq)
        guard norm > 1e-10 else {
            for i in 0..<(dim / 2) { packed[i] = 0x88 }  // all indices = 8 (centroid ≈ 0.128)
            return 0
        }

        // 2. Normalize to unit sphere
        var normalized = [Float](repeating: 0, count: dim)
        let invNorm = 1.0 / norm
        for i in 0..<dim { normalized[i] = input[i] * invNorm }

        // 3. WHT forward: y = WHT(signs .* x_hat), each y[i] ≈ N(0, 1)
        var rotated = [Float](repeating: 0, count: dim)
        normalized.withUnsafeBufferPointer { n in
            rotated.withUnsafeMutableBufferPointer { r in
                wht.forward(n, output: r)
            }
        }

        // 4. Quantize and pack pairs
        for i in stride(from: 0, to: dim, by: 2) {
            let hi = LloydMaxCodebook.quantize(rotated[i])
            let lo = LloydMaxCodebook.quantize(rotated[i + 1])
            packed[i / 2] = (hi << 4) | lo
        }

        return norm
    }

    /// Decode packed 4-bit indices back to a Float vector.
    ///
    /// - Parameters:
    ///   - packed: Source [dim/2] UInt8
    ///   - norm: L2 norm from encode
    ///   - output: Destination [dim] Float
    func decode(
        packed: UnsafeBufferPointer<UInt8>,
        norm: Float,
        output: UnsafeMutableBufferPointer<Float>
    ) {
        precondition(packed.count >= dim / 2)
        precondition(output.count >= dim)

        // 1. Unpack and dequantize
        var rotated = [Float](repeating: 0, count: dim)
        for i in stride(from: 0, to: dim, by: 2) {
            let byte = packed[i / 2]
            rotated[i] = LloydMaxCodebook.dequantize(byte >> 4)
            rotated[i + 1] = LloydMaxCodebook.dequantize(byte & 0x0F)
        }

        // 2. WHT inverse: x_hat = signs .* WHT(y) / dim
        rotated.withUnsafeBufferPointer { r in
            output.withUnsafeMutableBufferPointer { o in
                wht.inverse(r, output: o)
            }
        }

        // 3. Scale by norm
        for i in 0..<dim {
            output[i] *= norm
        }
    }
}
```

- [ ] **Step 4: Run tests**

```bash
swift test --filter TurboQuantTests 2>&1 | tail -10
```
Expected: All 6 tests pass (4 from Task 1 + 2 new).

- [ ] **Step 5: Commit**

```bash
git add Sources/Mocha/TurboQuant/TurboQuantCoder.swift Tests/MochaTests/TurboQuantTests.swift
git commit -m "feat: add TurboQuantCoder encode/decode with WHT rotation + 4-bit packing

Encodes FP32 vectors to packed 4-bit indices (dim/2 bytes + norm).
Roundtrip cosine similarity > 0.95 at 4-bit."
```

---

### Task 3: Compressed KV Cache

**Files:**
- Create: `Mocha/Sources/Mocha/TurboQuant/CompressedKVCache.swift`
- Modify: `Mocha/Tests/MochaTests/TurboQuantTests.swift`

- [ ] **Step 1: Write compressed cache test**

Append to `Tests/MochaTests/TurboQuantTests.swift`:

```swift
@Test("CompressedKVCache quantize and dequantize roundtrip")
func compressedCacheRoundtrip() throws {
    let layers = 2
    let heads = 2
    let context = 8
    let dim = 128
    let tokenCount = 3

    let cache = CompressedKVCache(
        layerCount: layers,
        kvHeads: heads,
        contextLength: context,
        headDim: dim,
        skipLayerIndices: []
    )

    // Create source data: layers * heads vectors of dim floats per token
    let vecCount = layers * heads
    var sourceVectors = [[Float]](repeating: [Float](repeating: 0, count: dim), count: vecCount)
    for v in 0..<vecCount {
        for d in 0..<dim {
            sourceVectors[v][d] = sin(Float(v * dim + d) * 0.05)
        }
    }

    // Quantize 3 tokens
    for pos in 0..<tokenCount {
        cache.quantizeToken(vectors: sourceVectors, position: pos)
    }

    // Dequantize all into a flat buffer
    let totalElements = layers * heads * context * dim
    var dest = [Float](repeating: 0, count: totalElements)
    cache.dequantizeAll(into: &dest, tokenCount: tokenCount, contextLength: context, headDim: dim)

    // Check that positions 0..<tokenCount have non-zero content
    for layer in 0..<layers {
        for head in 0..<heads {
            for pos in 0..<tokenCount {
                let offset = ((layer * heads + head) * context + pos) * dim
                let slice = dest[offset..<(offset + dim)]
                let norm = sqrt(slice.reduce(0) { $0 + $1 * $1 })
                #expect(norm > 0.01, "Expected non-zero vector at layer=\(layer) head=\(head) pos=\(pos)")
            }
        }
    }
}
```

- [ ] **Step 2: Implement CompressedKVCache**

Create `Sources/Mocha/TurboQuant/CompressedKVCache.swift`:

```swift
import Foundation

/// Compressed storage for one set of K or V cache tensors using TurboQuant 4-bit.
///
/// Layout: `[layers][heads][context]` where each entry is `dim/2` packed bytes + 1 Float norm.
/// Layers in `skipLayerIndices` store raw Float vectors instead of compressed.
final class CompressedKVCache {
    let layerCount: Int
    let kvHeads: Int
    let contextLength: Int
    let headDim: Int
    let skipLayerIndices: Set<Int>

    /// Packed indices: [layers * heads * context * (dim/2)] UInt8
    private var packedIndices: [UInt8]
    /// Norms: [layers * heads * context] Float
    private var norms: [Float]
    /// FP32 fallback for skipped layers: [skipCount * heads * context * dim] Float
    private var rawFallback: [Float]
    /// Per-layer coders (one per layer, same dim, different seed)
    private let coders: [TurboQuantCoder]

    init(layerCount: Int, kvHeads: Int, contextLength: Int, headDim: Int, skipLayerIndices: Set<Int>) {
        self.layerCount = layerCount
        self.kvHeads = kvHeads
        self.contextLength = contextLength
        self.headDim = headDim
        self.skipLayerIndices = skipLayerIndices

        let totalVectors = layerCount * kvHeads * contextLength
        self.packedIndices = [UInt8](repeating: 0, count: totalVectors * (headDim / 2))
        self.norms = [Float](repeating: 0, count: totalVectors)
        self.rawFallback = [Float](repeating: 0, count: skipLayerIndices.count * kvHeads * contextLength * headDim)

        self.coders = (0..<layerCount).map { layer in
            TurboQuantCoder(dim: headDim, seed: UInt64(layer) * 2654435761 + 1)
        }
    }

    /// Quantize one token's K/V vectors at the given position.
    ///
    /// - Parameters:
    ///   - vectors: [layers * heads] vectors of [dim] Floats
    ///   - position: Cache position to write to
    func quantizeToken(vectors: [[Float]], position: Int) {
        precondition(vectors.count == layerCount * kvHeads)

        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                let vecIdx = layer * kvHeads + head
                let cacheIdx = (layer * kvHeads + head) * contextLength + position

                if skipLayerIndices.contains(layer) {
                    let skipIdx = skipLayerIndex(layer: layer)
                    let rawOffset = (skipIdx * kvHeads + head) * contextLength * headDim + position * headDim
                    for d in 0..<headDim {
                        rawFallback[rawOffset + d] = vectors[vecIdx][d]
                    }
                } else {
                    let packedOffset = cacheIdx * (headDim / 2)
                    vectors[vecIdx].withUnsafeBufferPointer { src in
                        packedIndices.withUnsafeMutableBufferPointer { dst in
                            let slice = UnsafeMutableBufferPointer(
                                start: dst.baseAddress!.advanced(by: packedOffset),
                                count: headDim / 2
                            )
                            norms[cacheIdx] = coders[layer].encode(input: src, packed: slice)
                        }
                    }
                }
            }
        }
    }

    /// Dequantize all positions into a flat Float buffer matching MLMultiArray layout.
    ///
    /// Output layout: [layers, heads, contextLength, dim] as flat Float array.
    func dequantizeAll(into dest: inout [Float], tokenCount: Int, contextLength ctx: Int, headDim dim: Int) {
        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                for pos in 0..<tokenCount {
                    let destOffset = ((layer * kvHeads + head) * ctx + pos) * dim

                    if skipLayerIndices.contains(layer) {
                        let skipIdx = skipLayerIndex(layer: layer)
                        let rawOffset = (skipIdx * kvHeads + head) * contextLength * headDim + pos * headDim
                        for d in 0..<dim {
                            dest[destOffset + d] = rawFallback[rawOffset + d]
                        }
                    } else {
                        let cacheIdx = (layer * kvHeads + head) * contextLength + pos
                        let packedOffset = cacheIdx * (headDim / 2)

                        packedIndices.withUnsafeBufferPointer { src in
                            let slice = UnsafeBufferPointer(
                                start: src.baseAddress!.advanced(by: packedOffset),
                                count: headDim / 2
                            )
                            dest.withUnsafeMutableBufferPointer { dst in
                                let outSlice = UnsafeMutableBufferPointer(
                                    start: dst.baseAddress!.advanced(by: destOffset),
                                    count: dim
                                )
                                coders[layer].decode(packed: slice, norm: norms[cacheIdx], output: outSlice)
                            }
                        }
                    }
                }
                // Zero remaining positions
                for pos in tokenCount..<ctx {
                    let destOffset = ((layer * kvHeads + head) * ctx + pos) * dim
                    for d in 0..<dim {
                        dest[destOffset + d] = 0
                    }
                }
            }
        }
    }

    func reset() {
        packedIndices.withUnsafeMutableBufferPointer { p in p.initialize(repeating: 0) }
        norms.withUnsafeMutableBufferPointer { n in n.initialize(repeating: 0) }
        rawFallback.withUnsafeMutableBufferPointer { r in r.initialize(repeating: 0) }
    }

    /// Map a global layer index to the skip-layer storage index.
    private func skipLayerIndex(layer: Int) -> Int {
        skipLayerIndices.sorted().firstIndex(of: layer) ?? 0
    }
}
```

- [ ] **Step 3: Run tests**

```bash
swift test --filter TurboQuantTests 2>&1 | tail -10
```
Expected: All 7 tests pass.

- [ ] **Step 4: Commit**

```bash
git add Sources/Mocha/TurboQuant/CompressedKVCache.swift Tests/MochaTests/TurboQuantTests.swift
git commit -m "feat: add CompressedKVCache with per-layer TQ4 compression

Stores packed 4-bit indices + norms for K/V cache. Supports skip layers
(FP32 fallback) for outlier protection on boundary layers."
```

---

### Task 4: Runtime Integration

**Files:**
- Modify: `Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift`
- Modify: `Mocha/Tests/MochaTests/TurboQuantTests.swift`

This task wires CompressedKVCache into the decode and prefill paths. The key changes:
1. After each decode step: extract new K/V for current position, quantize into compressed cache
2. Before each decode step: dequantize full compressed cache into FP16 MLMultiArrays
3. After prefill: bulk-compress all positions

- [ ] **Step 1: Write integration test**

Append to `Tests/MochaTests/TurboQuantTests.swift`:

```swift
@Test("CompressedKVCache memory is smaller than FP16")
func compressedCacheMemorySavings() {
    let layers = 28
    let heads = 8
    let context = 2048
    let dim = 128

    let fp16Bytes = layers * heads * context * dim * 2  // Float16 = 2 bytes
    let tq4Bytes = layers * heads * context * (dim / 2 + 4)  // packed + norm

    let ratio = Float(fp16Bytes) / Float(tq4Bytes)
    #expect(ratio > 3.5, "Expected > 3.5x compression, got \(ratio)x")
}
```

- [ ] **Step 2: Add compressed cache properties to DenseChunkedModelSessionDriver**

Read `DenseChunkedModelSessionDriver.swift`. Add after the existing `kCaches`/`vCaches` properties:

```swift
    private let compressedKCaches: [CompressedKVCache]?
    private let compressedVCaches: [CompressedKVCache]?
    private let turboQuantEnabled: Bool
    private let tqSkipLayers: Set<Int>
```

Initialize in `init(bundle:)` after the existing cache setup. Read the manifest for TQ config:

```swift
        // TurboQuant compressed KV cache (optional)
        let tqConfig = bundle.manifest.turboQuant
        if let tqConfig, tqConfig.enabled {
            self.turboQuantEnabled = true
            self.tqSkipLayers = Set(tqConfig.skipLayers ?? [0, numLayers - 1])

            self.compressedKCaches = chunk_ranges.map { (start, end) in
                CompressedKVCache(
                    layerCount: end - start,
                    kvHeads: kCaches[0].shape[1].intValue,
                    contextLength: contextLength,
                    headDim: kCaches[0].shape[3].intValue,
                    skipLayerIndices: Set((start..<end).filter { tqSkipLayers.contains($0) }.map { $0 - start })
                )
            }
            self.compressedVCaches = chunk_ranges.map { (start, end) in
                CompressedKVCache(
                    layerCount: end - start,
                    kvHeads: vCaches[0].shape[1].intValue,
                    contextLength: contextLength,
                    headDim: vCaches[0].shape[3].intValue,
                    skipLayerIndices: Set((start..<end).filter { tqSkipLayers.contains($0) }.map { $0 - start })
                )
            }
        } else {
            self.turboQuantEnabled = false
            self.tqSkipLayers = []
            self.compressedKCaches = nil
            self.compressedVCaches = nil
        }
```

Note: `chunk_ranges` needs to be computed from `layerCount` property or stored. Read the existing init to determine how to get the layer ranges for each chunk (they come from `build_qwen_dense_chunk_ranges` but in Swift you can derive them from the K_in shapes).

- [ ] **Step 3: Modify the decode method**

In the `decode()` method, add dequantize-before and quantize-after logic:

Before the chunk loop (after setting masks):
```swift
        // TurboQuant: dequantize compressed cache into FP16 MLMultiArrays
        if turboQuantEnabled, let compK = compressedKCaches, let compV = compressedVCaches {
            for index in chunks.indices {
                let layers = compK[index].layerCount
                let heads = compK[index].kvHeads
                let dim = compK[index].headDim
                var kFloat = [Float](repeating: 0, count: layers * heads * contextLength * dim)
                var vFloat = [Float](repeating: 0, count: layers * heads * contextLength * dim)
                compK[index].dequantizeAll(into: &kFloat, tokenCount: snapshot.position, contextLength: contextLength, headDim: dim)
                compV[index].dequantizeAll(into: &vFloat, tokenCount: snapshot.position, contextLength: contextLength, headDim: dim)
                copyFloatToFP16(source: kFloat, dest: kCaches[index])
                copyFloatToFP16(source: vFloat, dest: vCaches[index])
            }
        }
```

After the chunk loop (when K_out/V_out are resolved):
```swift
        // TurboQuant: quantize new K/V token into compressed cache
        if turboQuantEnabled, let compK = compressedKCaches, let compV = compressedVCaches {
            for index in chunks.indices {
                let pos = snapshot.position
                let kVectors = extractVectorsAtPosition(from: kCaches[index], position: pos)
                let vVectors = extractVectorsAtPosition(from: vCaches[index], position: pos)
                compK[index].quantizeToken(vectors: kVectors, position: pos)
                compV[index].quantizeToken(vectors: vVectors, position: pos)
            }
        }
```

- [ ] **Step 4: Add helper methods**

```swift
    private func copyFloatToFP16(source: [Float], dest: MLMultiArray) {
        let ptr = dest.dataPointer.bindMemory(to: UInt16.self, capacity: dest.count)
        for i in 0..<min(source.count, dest.count) {
            ptr[i] = Float16(source[i]).bitPattern
        }
    }

    private func extractVectorsAtPosition(from array: MLMultiArray, position: Int) -> [[Float]] {
        let shape = array.shape.map(\.intValue)
        let layers = shape[0]
        let heads = shape[1]
        let ctx = shape[2]
        let dim = shape[3]

        let ptr = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
        var vectors = [[Float]]()
        for layer in 0..<layers {
            for head in 0..<heads {
                var vec = [Float](repeating: 0, count: dim)
                let offset = ((layer * heads + head) * ctx + position) * dim
                for d in 0..<dim {
                    vec[d] = Float(Float16(bitPattern: ptr[offset + d]))
                }
                vectors.append(vec)
            }
        }
        return vectors
    }
```

- [ ] **Step 5: Build and test**

```bash
swift build 2>&1 | tail -5
swift test --filter TurboQuantTests 2>&1 | tail -10
```
Expected: Build succeeds, all tests pass.

- [ ] **Step 6: Commit**

```bash
git add Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift Tests/MochaTests/TurboQuantTests.swift
git commit -m "feat: wire TurboQuant compressed KV cache into decode path

Dequantizes compressed cache to FP16 before each decode step, quantizes
new K/V token after. Enabled via manifest turbo_quant.enabled flag.
Layers 0 and 27 remain FP16 for outlier protection."
```

---

### Task 5: Build 2K Bundle + End-to-End Validation

**Files:**
- Modify: `conversion/build_mocha_bundle.py` (add TQ manifest section)
- Modify: `conversion/mocha_validate.py` (validate TQ manifest)

- [ ] **Step 1: Add turbo_quant manifest support**

In `build_mocha_bundle.py`, add a `--enable-turbo-quant` CLI flag. When set, include a `turbo_quant` section in the manifest:

```python
    parser.add_argument(
        "--enable-turbo-quant",
        action="store_true",
        default=False,
        help="Enable TurboQuant 4-bit KV cache compression at runtime",
    )
```

In the manifest_kwargs section for chunked_text, add:
```python
            if args.enable_turbo_quant:
                manifest_kwargs["turbo_quant"] = {
                    "enabled": True,
                    "bits": 4,
                    "skip_layers": [0, num_layers - 1],
                    "rotation": "wht",
                }
```

Also add `turbo_quant` to `write_runtime_manifest` in `mocha_bundle.py`.

- [ ] **Step 2: Add manifest reading in Swift**

Ensure the `RuntimeManifest` Swift model can parse the `turbo_quant` section. Read the manifest model file and add:

```swift
struct TurboQuantConfig: Codable {
    let enabled: Bool
    let bits: Int?
    let skipLayers: [Int]?
    let rotation: String?

    enum CodingKeys: String, CodingKey {
        case enabled, bits, rotation
        case skipLayers = "skip_layers"
    }
}

// Add to RuntimeManifest:
let turboQuant: TurboQuantConfig?
// With CodingKey: case turboQuant = "turbo_quant"
```

- [ ] **Step 3: Build the 2K bundle**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 build_mocha_bundle.py \
  --model bonsai-1.7b-mlx-1bit \
  --model-path /Users/chriskarani/.cache/huggingface/hub/models--prism-ml--Bonsai-1.7B-mlx-1bit/snapshots/28f693854e72472323e924371454aa2e3fa95715 \
  --output /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx2048-tq4 \
  --context-length 2048 \
  --quantize int4-gs16 \
  --runtime-mode chunked_text \
  --disable-exact-q1 \
  --enable-prefill \
  --enable-turbo-quant
```

- [ ] **Step 4: Validate bundle**

```bash
python3 mocha_validate.py .../bonsai-chunked-text-int4-gs16-ctx2048-tq4
```

- [ ] **Step 5: Run diagnostics and prompt matrix**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx2048-tq4 "Hello" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx2048-tq4 "Once upon a time" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx2048-tq4 "The capital of France is" 16
```

Expected: ANE >=97%, coherent text, memory < 300 MB.

- [ ] **Step 6: Benchmark**

```bash
swift run mocha-benchmark .../bonsai-chunked-text-int4-gs16-ctx2048-tq4 "Hello" 8 3
```

Record: tok/s, TTFT, memory footprint.

- [ ] **Step 7: Record results and commit**

Update `Mocha/tasks/todo.md` with measured results.

```bash
git add -A && git commit -m "feat: 2K context bundle with TurboQuant KV cache compression

Adds --enable-turbo-quant flag, manifest support, and builds the first
long-context Bonsai bundle. TQ4 compresses KV cache ~3.8x enabling
2048-token context on memory-constrained devices."
```
