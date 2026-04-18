# Qwen3 Dense Prefill for Bonsai Core ML

**Date:** 2026-04-12
**Status:** Approved
**Scope:** Add batched prefill to the Qwen3/Bonsai dense chunked inference path + extend context from 128 to 512 tokens.

## Context

The current `bonsai-chunked-text-int4-gs16-ctx128` bundle processes prompts one token at a time through 4 sequential decode chunks. For a 100-token prompt, this means 400 Core ML inference calls just to consume the prompt before generation begins. This drives TTFT to ~10 seconds.

The Gemma chunked driver already has a working prefill implementation that processes the entire prompt in a single batched pass (4 calls total). This design ports that pattern to the Qwen3 dense chunk architecture, which is structurally simpler (no sliding window, uniform head_dim, no KV sharing between chunks).

## Goal

Produce a `bonsai-chunked-text-int4-gs16-ctx512` bundle with:
- Batched prefill processing the full prompt in 4 chunk calls
- Context extended from 128 to 512 tokens
- ANE placement >= 97% for both prefill and decode chunks
- Quality matching the validated int4-gs16 baseline (6/6 prompt matrix)
- Measurable TTFT improvement

## Model Architecture Reference

From `config.json` (Bonsai 1.7B / Qwen3):

| Parameter | Value |
|-----------|-------|
| hidden_size | 2048 |
| num_attention_heads | 16 |
| num_kv_heads | 8 (GQA) |
| head_dim | 128 |
| intermediate_size | 6144 |
| num_hidden_layers | 28 |
| vocab_size | 151669 |
| use_sliding_window | false |

Layer chunking: 28 layers / 4 chunks = 7 per chunk: [0-6], [7-13], [14-20], [21-27].

## 1. Prefill Chunk Models

### New file: `conversion/models/qwen3_dense_prefill_chunks.py`

Fixed prefill sequence length N = 512. Shorter prompts are zero-padded. Static shapes ensure reliable ANE compilation.

### QwenDensePrefillChunk (chunks 0-2, 7 layers each)

**Inputs:**

| Name | Shape | Description |
|------|-------|-------------|
| hidden_states | [1, 512, 2048] | Token embeddings, zero-padded to 512 |
| causal_mask | [1, 1, 512, 512] | Lower-triangular, -inf for padded positions |
| cos | [1, 1, 512, 128] | RoPE cosine for all 512 positions |
| sin | [1, 1, 512, 128] | RoPE sine for all 512 positions |

**Outputs:**

| Name | Shape | Description |
|------|-------|-------------|
| hidden_states_out | [1, 512, 2048] | Passed to next chunk |
| K_out | [7, 8, 512, 128] | Stacked K for all 7 layers in this chunk |
| V_out | [7, 8, 512, 128] | Stacked V for all 7 layers in this chunk |

### QwenDensePrefillFinalChunk (chunk 3, 7 layers + norm + lm_head)

**Additional Input:**

| Name | Shape | Description |
|------|-------|-------------|
| last_position_mask | [1, 512, 1] | 1.0 at real last token position, 0.0 elsewhere |

**Additional Outputs:**

| Name | Shape | Description |
|------|-------|-------------|
| token_id | scalar | Argmax token from real last position |
| token_logit | scalar | Logit value of selected token |

### Per-layer attention (prefill)

```python
def _run_qwen_prefill_layer(layer, hidden_states, causal_mask, cos, sin):
    # Q/K/V projections
    q = layer.q_proj(hidden_states)   # [1, 16, 512, 128]
    k = layer.k_proj(hidden_states)   # [1, 8, 512, 128]
    v = layer.v_proj(hidden_states)   # [1, 8, 512, 128]

    # RoPE
    q, k = apply_rope(q, k, cos, sin)

    # Within-batch attention (no cache read)
    k_expanded = repeat_kv_ane(k, num_attention_heads // num_kv_heads)
    v_expanded = repeat_kv_ane(v, num_attention_heads // num_kv_heads)
    attn_out = stable_attention(q, k_expanded, v_expanded, causal_mask)

    # MLP + residual (same as decode)
    hidden_states = residual + attn_out
    hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

    return hidden_states, k, v  # raw K/V for Swift to store
```

### Final chunk last-token selection

```python
# Select real last token via mask (handles padding)
last = (hidden_states * last_position_mask).sum(dim=1, keepdim=True)  # [1, 1, 2048]
last = self.norm(last)
logits = self.lm_head(last)
token_id, token_logit = self.argmax(logits)
```

### Key differences from decode chunks

| Aspect | Decode | Prefill |
|--------|--------|---------|
| Sequence dim | 1 (single token) | 512 (full prompt, padded) |
| K/V cache input | Yes (full context) | No (compute from scratch) |
| K/V cache update | In-graph mask-based blend | None (output raw K/V) |
| Causal mask shape | [1, 1, 1, context] | [1, 1, 512, 512] |
| Last token | `hidden[:, -1:, :]` | `(hidden * mask).sum(dim=1)` |

## 2. Swift Runtime Changes

### Existing infrastructure reused

- `PrefillWorkspace` — buffers for hiddenStates, causalMask, lastPositionMask
- `PrefillCore` — mask construction and embedding batch lookup
- `InferenceSession` — already checks `hasPrefill` and calls `driver.prefill()`

### Changes to `DenseChunkedModelSessionDriver`

1. **Load prefill models** from manifest `prefill.chunks` (4 optional MLModel references)
2. **`prefillSequenceLength`** = manifest `prefill.sequenceLength` (512) when prefill chunks exist, else 0
3. **`hasPrefill`** = true when all 4 prefill models loaded
4. **`prefill(tokenCount:workspace:)`** implementation:

```swift
func prefill(tokenCount: Int, workspace: PrefillWorkspace) throws -> Int {
    // 1. Construct prefill input tensors from workspace
    //    - hiddenStates [1, 512, 2048] (padded)
    //    - causalMask [1, 1, 512, 512] (lower-tri, masked at tokenCount)
    //    - cos/sin [1, 1, 512, 128] (positions 0..<512)
    //    - lastPositionMask [1, 512, 1] (1.0 at tokenCount-1)

    // 2. Run 4 prefill chunks sequentially
    for chunkIndex in 0..<4 {
        let output = try prefillChunks[chunkIndex].prediction(from: input)

        // 3. Extract K_out [7, 8, 512, 128] and V_out [7, 8, 512, 128]
        let kOut = output.featureValue(for: "K_out")!.multiArrayValue!
        let vOut = output.featureValue(for: "V_out")!.multiArrayValue!

        // 4. Copy positions 0..<tokenCount into decode K/V caches
        writeKVFromPrefill(
            source: kOut,
            destination: kCaches[chunkIndex],
            tokenCount: tokenCount,
            layerCount: 7,
            kvHeads: 8,
            headDim: 128
        )
        writeKVFromPrefill(
            source: vOut,
            destination: vCaches[chunkIndex],
            tokenCount: tokenCount,
            layerCount: 7,
            kvHeads: 8,
            headDim: 128
        )

        // 5. Pass hidden_states_out to next chunk
        updateHiddenStates(from: output)
    }

    // 6. Return token_id from final chunk
    return output.featureValue(for: "token_id")!.int
}
```

### K/V cache write (prefill -> decode cache)

```swift
func writeKVFromPrefill(
    source: MLMultiArray,       // [7, 8, 512, 128] from prefill
    destination: MLMultiArray,  // [7, 8, 512, 128] decode cache (context=512)
    tokenCount: Int,
    layerCount: Int,
    kvHeads: Int,
    headDim: Int
) {
    // For each layer and head, copy tokenCount rows of head_dim floats
    let rowBytes = headDim * MemoryLayout<UInt16>.size
    for layer in 0..<layerCount {
        for head in 0..<kvHeads {
            let baseOffset = (layer * kvHeads + head) * 512  // context stride
            for pos in 0..<tokenCount {
                let srcOffset = (baseOffset + pos) * headDim
                let dstOffset = (baseOffset + pos) * headDim
                memcpy(dst + dstOffset, src + srcOffset, rowBytes)
            }
        }
    }
}
```

Since the prefill output and decode cache have the same context dimension (512), and positions are left-aligned (0..N-1), this is a direct sub-range copy. No sliding window arithmetic needed (unlike Gemma).

## 3. Conversion Pipeline Changes

### Changes to `build_mocha_bundle.py`

1. **New function**: `build_qwen_dense_prefill_chunks()` — traces and converts 4 prefill chunk models
2. **Prefill chunk tracing**: uses sample inputs with shape [1, 512, ...] and `compute_units=CPU_AND_NE`
3. **Quantization**: apply int4-gs16 palettization to prefill chunks (same config as decode)
4. **Manifest update**: add `prefill` section with `sequenceLength` and `chunks` array
5. **Context length**: re-export decode chunks with `--context-length 512`

### Updated CLI

```bash
python3 build_mocha_bundle.py \
  --model bonsai-1.7b-mlx-1bit \
  --model-path <path> \
  --output bonsai-chunked-text-int4-gs16-ctx512 \
  --context-length 512 \
  --quantize int4-gs16 \
  --runtime-mode chunked_text \
  --enable-prefill
# --enable-prefill triggers building 4 additional prefill chunks
# Without it, only decode chunks are built (backward compatible)
```

### Manifest structure

```json
{
  "model_name": "bonsai-1.7b-mlx-1bit",
  "runtime_mode": "chunked_text",
  "context_length": 512,
  "decode": {
    "chunks": ["chunk0.mlmodelc", "chunk1.mlmodelc", "chunk2.mlmodelc", "chunk3.mlmodelc"]
  },
  "prefill": {
    "sequenceLength": 512,
    "chunks": ["prefill_chunk0.mlmodelc", "prefill_chunk1.mlmodelc",
               "prefill_chunk2.mlmodelc", "prefill_chunk3.mlmodelc"]
  },
  "embeddings": { ... },
  "rope": { ... }
}
```

### Changes to `mocha_validate.py`

Add validation for the `prefill` manifest section:
- Must have `sequenceLength` (integer, > 0)
- Must have `chunks` array with exactly 4 entries
- Each chunk artifact must exist

## 4. Validation Plan

### Gate 1: Bundle integrity
- `python3 mocha_validate.py` passes with prefill entries

### Gate 2: ANE placement
- `swift run mocha-diagnostics` reports >= 97% ANE for all 8 models (4 prefill + 4 decode)

### Gate 3: Quality preservation
- Run 6-prompt matrix with 16 tokens each
- All 6 prompts must produce coherent text matching the int4-gs16-ctx128 baseline

### Gate 4: TTFT improvement
- `swift run mocha-benchmark "Hello" 8 3` — warm TTFT must be measurably lower than baseline 9.71s
- Test with a longer prompt (~100 tokens) to exercise real prefill benefit

### Gate 5: Extended context
- Test with prompt > 128 tokens to verify context extension works
- Generated text after a long prompt should be contextually relevant

## 5. Files to Create/Modify

| File | Action | Description |
|------|--------|-------------|
| `conversion/models/qwen3_dense_prefill_chunks.py` | Create | Prefill chunk model definitions |
| `conversion/build_mocha_bundle.py` | Modify | Add prefill chunk building, manifest update |
| `conversion/mocha_validate.py` | Modify | Add prefill manifest validation |
| `Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift` | Modify | Add prefill model loading, prefill() implementation, K/V cache write |
| `Mocha/Sources/Mocha/Prefill/PrefillCore.swift` | Modify | Add Qwen3-specific prefill workspace preparation (no perLayerRaw) |
| `Mocha/Tests/MochaTests/DensePrefillTests.swift` | Create | Tests for prefill cache write logic |

## 6. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| ANE rejects 512x512 attention matrix | Prefill falls back to CPU, slow | Test early; fall back to smaller prefill batch (256) if needed |
| int4-gs16 quantization degrades prefill quality | Different quality at 512 context | Validate with same prompt matrix; compare first-token logits |
| Bundle size doubles (~3 GB for 8 models) | Disk pressure | Acceptable tradeoff for TTFT improvement; can offer prefill-free variant |
| Context extension to 512 affects decode ANE | Larger K/V caches may cause ANE fallback | Test decode ANE at 512 context before adding prefill |
