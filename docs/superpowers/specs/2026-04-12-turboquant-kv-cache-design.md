# TurboQuant KV Cache Compression for Long-Context Bonsai

**Date:** 2026-04-12
**Status:** Approved
**Scope:** Implement 4-bit TurboQuant KV cache compression in the Mocha runtime to enable 2K context (first phase), with 4K/8K to follow.

## Context

The Bonsai 1.7B Core ML bundle at context 512 uses ~58 MB of FP16 KV cache. At 2K/4K/8K context, the FP16 cache grows to 232/464/928 MB — too large for mobile devices. TurboQuant (Google Research, ICLR 2026) compresses KV cache to 4-bit using rotation + optimal scalar quantization, reducing memory ~3.8x with minimal quality loss.

Architecture: roundtrip dequantize. Core ML models stay unchanged (FP16 K/V I/O). The runtime wraps the KV cache in a compress/decompress layer. Adds ~1-3ms overhead per decode step, acceptable at long context where model compute dominates.

## Model Reference

| Parameter | Value |
|-----------|-------|
| num_hidden_layers | 28 |
| num_kv_heads | 8 (GQA) |
| head_dim | 128 |
| Quantization bits | 4 (TurboQuant) |

## 1. TurboQuant Core Library

### New files in `Mocha/Sources/Mocha/TurboQuant/`

#### `WalshHadamardTransform.swift`

Fast structured rotation using randomized Walsh-Hadamard Transform:
- Random sign vector `s[i] = +1/-1` generated from layer-specific seed
- Transform: `y = WHT(diag(s) * x) / sqrt(d)`
- Inverse: `x = diag(s) * (WHT(y) / d)` (WHT is self-inverse: WHT(WHT(x)) = d * x)
- For d=128: 7 butterfly stages of vectorized add/subtract
- One sign vector per layer (28 total), generated at init from fixed seeds

```swift
struct WalshHadamardTransform {
    let dim: Int           // 128
    let signs: [Float16]   // random +1/-1, length dim

    init(dim: Int, seed: UInt64)
    func forward(_ input: UnsafeBufferPointer<Float16>, output: UnsafeMutableBufferPointer<Float16>)
    func inverse(_ input: UnsafeBufferPointer<Float16>, output: UnsafeMutableBufferPointer<Float16>)
}
```

#### `LloydMaxCodebook.swift`

Precomputed 4-bit (16 centroids) Lloyd-Max codebook for N(0, 1/sqrt(d)):
- Centroids and boundaries are constants computed from the Gaussian distribution
- Same codebook for all layers, all heads, all positions (data-oblivious)
- `quantize(value: Float16) -> UInt8` — find nearest centroid index (0-15)
- `dequantize(index: UInt8) -> Float16` — lookup centroid value

```swift
struct LloydMaxCodebook {
    static let centroids4bit: [Float16]    // 16 values
    static let boundaries4bit: [Float16]   // 15 decision boundaries

    static func quantize(_ value: Float16) -> UInt8
    static func dequantize(_ index: UInt8) -> Float16
}
```

#### `TurboQuantEncoder.swift`

Quantize a single FP16 K/V vector [dim] to packed 4-bit:

```
Input:  [128] Float16
Output: [64] UInt8 (packed 2 indices per byte) + 1 Float16 (norm)

Steps:
1. Compute L2 norm of input
2. Normalize to unit sphere: x_hat = x / norm
3. Apply WHT forward: y = WHT(diag(s) * x_hat) / sqrt(d)
4. Quantize each coordinate: idx[i] = codebook.quantize(y[i] * sqrt(d))
5. Pack pairs: packed[i] = (idx[2i] << 4) | idx[2i+1]
```

#### `TurboQuantDecoder.swift`

Dequantize packed 4-bit back to FP16 [dim]:

```
Input:  [64] UInt8 (packed) + 1 Float16 (norm)
Output: [128] Float16

Steps:
1. Unpack: idx[2i] = packed[i] >> 4, idx[2i+1] = packed[i] & 0xF
2. Lookup: y[i] = codebook.dequantize(idx[i]) / sqrt(d)
3. Inverse WHT: x_hat = diag(s) * WHT(y) * sqrt(d) / d
4. Scale by norm: x = x_hat * norm
```

#### `CompressedKVCache.swift`

Storage for one chunk's compressed K or V cache:

```swift
struct CompressedKVCache {
    let layerCount: Int
    let kvHeads: Int
    let contextLength: Int
    let headDim: Int

    var packedIndices: [UInt8]   // [layers * heads * context * (dim/2)]
    var norms: [Float16]         // [layers * heads * context]

    mutating func quantizeToken(
        source: UnsafePointer<UInt16>,  // FP16 K/V for one token, all layers+heads
        position: Int,
        encoder: TurboQuantEncoder
    )

    func dequantizeAll(
        into destination: MLMultiArray,   // [layers, heads, context, dim] FP16
        tokenCount: Int,
        decoder: TurboQuantDecoder
    )

    mutating func reset()
}
```

## 2. Runtime Integration

### Changes to `DenseChunkedModelSessionDriver`

#### New properties

```swift
private let compressedKCaches: [CompressedKVCache]?  // nil when TQ disabled
private let compressedVCaches: [CompressedKVCache]?
private let tqEncoders: [TurboQuantEncoder]          // one per layer
private let tqDecoders: [TurboQuantDecoder]
private let skipTQLayerIndices: Set<Int>              // layers 0, 27 stay FP16
```

#### Modified decode loop

```
Before decode step:
  1. If TQ enabled: dequantize compressed caches → FP16 MLMultiArrays
  2. Set FP16 arrays as model inputs (existing code)

After decode step:
  1. Extract K_out, V_out from model output (existing code)
  2. If TQ enabled: quantize new K/V token into compressed cache
  3. (FP16 MLMultiArrays are overwritten next step anyway)
```

#### Modified prefill transition

```
After prefill completes:
  1. K/V caches contain FP16 data for positions 0..tokenCount-1
  2. Bulk-compress: for each position, quantize into compressed cache
  3. Clear FP16 caches (they'll be filled by dequantize on first decode step)
```

#### Outlier layer protection

Layers 0 and 27 (first and last) skip TurboQuant and remain FP16. Research shows Qwen family has severe norm outliers in boundary layers. The `skipTQLayerIndices` set controls this.

### Manifest changes

Add optional `turbo_quant` section:

```json
{
  "turbo_quant": {
    "enabled": true,
    "bits": 4,
    "skip_layers": [0, 27],
    "rotation": "wht"
  }
}
```

When absent or `enabled: false`, runtime behaves identically to current FP16 cache.

## 3. 2K Bundle Building

### Decode chunks

Same `build_mocha_bundle.py` pipeline at `--context-length 2048`:
- 4 decode chunks: each has K_in/V_in shape `[7, 8, 2048, 128]`
- int4-gs16 weight quantization (same as proven ctx256 bundle)

### Prefill chunks

Reuse existing prefill infrastructure with `PREFILL_N=512`:
- Process prompt in segments of up to 512 tokens
- Multiple prefill passes for prompts > 512 tokens
- Runtime handles segmented prefill in `InferenceSession`

### Expected metrics

| Metric | ctx512 (no TQ) | ctx2048 (with TQ4) |
|--------|---------------|-------------------|
| KV cache memory | 58 MB | ~61 MB (compressed) |
| Decode throughput | 27 tok/s | ~20-25 tok/s (estimate) |
| Context window | 512 | 2048 |
| ANE placement | 100% | >=97% target |

## 4. Validation Plan

### Gate 1: TurboQuant unit tests
- Roundtrip encode→decode preserves vectors within 1% cosine similarity
- WHT forward→inverse is identity (within FP16 precision)
- Codebook centroids match expected N(0, 1/√128) values
- Packed storage format is correct

### Gate 2: Integration test at ctx256
- Build ctx256 bundle with TQ enabled
- Compare output quality against existing ctx256 FP16 bundle
- 6/6 prompt matrix must pass
- Memory reduction confirmed via diagnostics

### Gate 3: 2K bundle validation
- Build ctx2048 bundle
- ANE placement >=97%
- 6/6 prompt matrix coherent
- Long prompt test (500+ tokens) produces contextual output
- Memory stays under 300 MB total

## 5. Files to Create/Modify

| File | Action | Responsibility |
|------|--------|---------------|
| `Mocha/Sources/Mocha/TurboQuant/WalshHadamardTransform.swift` | Create | WHT rotation |
| `Mocha/Sources/Mocha/TurboQuant/LloydMaxCodebook.swift` | Create | 4-bit codebook |
| `Mocha/Sources/Mocha/TurboQuant/TurboQuantEncoder.swift` | Create | Quantize FP16 → packed 4-bit |
| `Mocha/Sources/Mocha/TurboQuant/TurboQuantDecoder.swift` | Create | Dequantize packed 4-bit → FP16 |
| `Mocha/Sources/Mocha/TurboQuant/CompressedKVCache.swift` | Create | Compressed cache storage |
| `Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift` | Modify | Wire TQ into decode/prefill |
| `Mocha/Tests/MochaTests/TurboQuantTests.swift` | Create | Unit tests for core + roundtrip |
| `conversion/build_mocha_bundle.py` | Modify | 2K context support + TQ manifest |
| `conversion/mocha_validate.py` | Modify | Validate TQ manifest section |

## 6. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| 4-bit TQ degrades quality on 1.7B model | Incoherent text | Skip outlier layers (0, 27); validate at ctx256 before 2K |
| ANE rejects 2K-sized K/V tensors | Falls to CPU | Test decode ANE at 2K early; reduce to 1K if needed |
| Dequantize overhead exceeds 3ms | Noticeable latency | Profile early; optimize with Accelerate vDSP if needed |
| Disk space for 2K bundle | Build fails | Clean old bundles; 2K decode chunks ~2x ctx512 size |
| Quantization stacking (int4 weights + TQ4 KV) | Compounded error | Keep 4-bit (not 3-bit); protect boundary layers |
