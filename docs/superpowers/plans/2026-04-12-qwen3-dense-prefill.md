# Qwen3 Dense Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add batched prefill to the Qwen3/Bonsai dense chunked inference path and extend context from 128 to 512 tokens, dramatically reducing TTFT.

**Architecture:** 4 new prefill chunk models (one per layer range) process the entire prompt in a single batched pass. Swift runtime writes raw K/V outputs into decode caches, then switches to existing decode chunks for token generation. Ports the proven Gemma prefill pattern, simplified for Qwen3's uniform full-attention architecture.

**Tech Stack:** Python (PyTorch + coremltools), Swift (CoreML framework), int4-gs16 palettization

---

## File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `conversion/models/qwen3_dense_prefill_chunks.py` | Create | Prefill chunk PyTorch modules |
| `conversion/build_mocha_bundle.py` | Modify | CLI flag, prefill chunk tracing/conversion |
| `conversion/mocha_validate.py` | Modify | Prefill manifest validation |
| `Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift` | Modify | Prefill model loading, prefill() impl, K/V write |
| `Mocha/Tests/MochaTests/DensePrefillTests.swift` | Create | Tests for prefill K/V write and mask logic |

---

### Task 1: Create Prefill Chunk PyTorch Modules

**Files:**
- Create: `conversion/models/qwen3_dense_prefill_chunks.py`

This is the Python-side prefill model definition. It mirrors `qwen3_dense_chunks.py` but with batched inputs [1, N, hidden] and no K/V cache inputs.

- [ ] **Step 1: Create the prefill layer function**

Create `conversion/models/qwen3_dense_prefill_chunks.py`:

```python
"""Qwen3/Bonsai dense chunked prefill wrappers.

Prefill chunks process the full prompt in a single batched pass. Unlike
decode chunks, they take no K/V cache input and output raw K/V tensors
for the Swift runtime to store into decode caches.

Fixed prefill sequence length (PREFILL_N) with zero-padding for shorter
prompts ensures static shapes for reliable ANE compilation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ane_ops import MODEL_DTYPE, apply_rotary_pos_emb, repeat_kv_ane, stable_attention

from .qwen3 import Qwen3Model
from .qwen3_dense_chunks import _remap_quantized_sources_for_chunk, build_qwen_dense_chunk_ranges

PREFILL_N = 512


def _run_qwen_prefill_layer(
    layer,
    hidden_states: torch.Tensor,
    causal_mask: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process one transformer layer on the full batched prompt.

    Args:
        hidden_states: [1, N, hidden]
        causal_mask:   [1, 1, N, N] lower-triangular with -inf for padding
        cos:           [1, 1, N, head_dim]
        sin:           [1, 1, N, head_dim]

    Returns:
        hidden_states: [1, N, hidden]
        k:             [1, num_kv_heads, N, head_dim]
        v:             [1, num_kv_heads, N, head_dim]
    """
    residual = hidden_states
    hidden_states = layer.input_layernorm(hidden_states)

    attn = layer.self_attn
    N = hidden_states.shape[1]

    x = hidden_states.permute(0, 2, 1).unsqueeze(2).to(MODEL_DTYPE)
    q = attn.q_proj(x).view(1, attn.num_heads, attn.head_dim, N).permute(0, 1, 3, 2).to(MODEL_DTYPE)
    k = attn.k_proj(x).view(1, attn.num_kv_heads, attn.head_dim, N).permute(0, 1, 3, 2).to(MODEL_DTYPE)
    v = attn.v_proj(x).view(1, attn.num_kv_heads, attn.head_dim, N).permute(0, 1, 3, 2).to(MODEL_DTYPE)
    q = attn.q_norm(q.reshape(1, attn.num_heads * N, attn.head_dim)).view(1, attn.num_heads, N, attn.head_dim)
    k = attn.k_norm(k.reshape(1, attn.num_kv_heads * N, attn.head_dim)).view(1, attn.num_kv_heads, N, attn.head_dim)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    k_expanded = repeat_kv_ane(
        k,
        attn.n_rep,
        attn.num_kv_heads,
        N,
        attn.head_dim,
    )
    v_expanded = repeat_kv_ane(
        v,
        attn.n_rep,
        attn.num_kv_heads,
        N,
        attn.head_dim,
    )

    attn_output = stable_attention(
        q,
        k_expanded,
        v_expanded,
        attn.scale,
        causal_mask,
    )
    attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(1, N, -1)
    attn_output = attn.o_proj(
        attn_output.permute(0, 2, 1).unsqueeze(2)
    ).squeeze(2).permute(0, 2, 1)
    hidden_states = residual + attn_output

    residual = hidden_states
    hidden_states = layer.post_attention_layernorm(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    hidden_states = residual + hidden_states

    return hidden_states, k, v


class QwenDensePrefillChunk(nn.Module):
    """Prefill chunk for layers [start_layer, end_layer)."""

    def __init__(self, model: Qwen3Model, start_layer: int, end_layer: int):
        super().__init__()
        if end_layer <= start_layer:
            raise ValueError(f"Invalid chunk range {start_layer}:{end_layer}")
        self.layers = nn.ModuleList(model.layers[start_layer:end_layer])
        self.quantized_weight_sources, self.exact_q1_weight_allowlist = _remap_quantized_sources_for_chunk(
            model,
            start_layer,
            end_layer,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_outputs: list[torch.Tensor] = []
        v_outputs: list[torch.Tensor] = []

        hidden_states = hidden_states.to(MODEL_DTYPE)
        causal_mask = causal_mask.to(torch.float32)
        cos = cos.to(MODEL_DTYPE)
        sin = sin.to(MODEL_DTYPE)

        for layer in self.layers:
            hidden_states, k, v = _run_qwen_prefill_layer(
                layer, hidden_states, causal_mask, cos, sin,
            )
            k_outputs.append(k)
            v_outputs.append(v)

        return hidden_states, torch.cat(k_outputs, dim=0), torch.cat(v_outputs, dim=0)


class QwenDensePrefillFinalChunk(QwenDensePrefillChunk):
    """Final prefill chunk: layers + norm + lm_head + argmax."""

    def __init__(self, model: Qwen3Model, start_layer: int, end_layer: int):
        nn.Module.__init__(self)
        if end_layer <= start_layer:
            raise ValueError(f"Invalid chunk range {start_layer}:{end_layer}")
        self.layers = nn.ModuleList(model.layers[start_layer:end_layer])
        self.norm = model.norm
        self.lm_head = model.lm_head
        self.argmax = model.argmax
        self.quantized_weight_sources, self.exact_q1_weight_allowlist = _remap_quantized_sources_for_chunk(
            model,
            start_layer,
            end_layer,
            include_lm_head_tie=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        last_position_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states, k_out, v_out = super().forward(
            hidden_states, causal_mask, cos, sin,
        )

        hidden_states_normed = self.norm(hidden_states)
        last = (hidden_states_normed * last_position_mask).sum(dim=1, keepdim=True)
        x = last.permute(0, 2, 1).unsqueeze(2).to(MODEL_DTYPE)
        logits = self.lm_head(x).squeeze(2).permute(0, 2, 1)
        token_id, token_logit = self.argmax(logits.squeeze(0))
        return token_id, token_logit, hidden_states, k_out, v_out
```

- [ ] **Step 2: Verify the module imports correctly**

Run:
```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 -c "
from models.qwen3_dense_prefill_chunks import (
    QwenDensePrefillChunk, QwenDensePrefillFinalChunk,
    PREFILL_N, _run_qwen_prefill_layer,
)
print('Import OK, PREFILL_N =', PREFILL_N)
"
```
Expected: `Import OK, PREFILL_N = 512`

- [ ] **Step 3: Commit**

```bash
git add conversion/models/qwen3_dense_prefill_chunks.py
git commit -m "feat: add Qwen3 dense prefill chunk modules

Batched prefill wrappers for Bonsai/Qwen3. Process the full prompt in
one pass per chunk with no K/V cache input. Outputs raw K/V tensors for
the Swift runtime to store into decode caches."
```

---

### Task 2: Add `--enable-prefill` to Build Pipeline

**Files:**
- Modify: `conversion/build_mocha_bundle.py`

Wire the new prefill chunks into the existing `build_qwen_chunked_text_bundle` function.

- [ ] **Step 1: Add the CLI argument**

In `build_mocha_bundle.py`, find the argparse section (around line 1034) and add after the `--disable-exact-q1` argument:

```python
    parser.add_argument(
        "--enable-prefill",
        action="store_true",
        default=False,
        help="Build prefill chunks for batched prompt processing (Qwen3 chunked_text only)",
    )
```

- [ ] **Step 2: Add the prefill building logic to `build_qwen_chunked_text_bundle`**

In `build_qwen_chunked_text_bundle`, after the decode chunk loop ends (after line 874 `decode_artifacts.append(...)`), add the prefill chunk building inside the same `tempfile.TemporaryDirectory` block. Add `enable_prefill: bool = False` to the function signature.

After the decode chunk loop (still inside the `with tempfile.TemporaryDirectory` block), add:

```python
        prefill_artifacts: list[str] = []
        prefill_sequence_length: int | None = None

        if enable_prefill:
            from models.qwen3_dense_prefill_chunks import (
                PREFILL_N,
                QwenDensePrefillChunk,
                QwenDensePrefillFinalChunk,
            )
            prefill_sequence_length = PREFILL_N

            for chunk_index, (start_layer, end_layer) in enumerate(chunk_ranges, start=1):
                layer_count = end_layer - start_layer
                if chunk_index < len(chunk_ranges):
                    pchunk = QwenDensePrefillChunk(model, start_layer=start_layer, end_layer=end_layer).eval()
                    p_output_names = ["hidden_states_out", "K_out", "V_out"]
                    p_sample = (
                        torch.zeros(1, PREFILL_N, hidden, dtype=torch.float16),
                        torch.zeros(1, 1, PREFILL_N, PREFILL_N, dtype=torch.float16),
                        torch.ones(1, 1, PREFILL_N, head_dim, dtype=torch.float16),
                        torch.zeros(1, 1, PREFILL_N, head_dim, dtype=torch.float16),
                    )
                    p_input_specs = [
                        ct.TensorType(name="hidden_states", shape=p_sample[0].shape, dtype=fp16),
                        ct.TensorType(name="causal_mask", shape=p_sample[1].shape, dtype=fp16),
                        ct.TensorType(name="cos", shape=p_sample[2].shape, dtype=fp16),
                        ct.TensorType(name="sin", shape=p_sample[3].shape, dtype=fp16),
                    ]
                else:
                    pchunk = QwenDensePrefillFinalChunk(model, start_layer=start_layer, end_layer=end_layer).eval()
                    p_output_names = ["token_id", "token_logit", "hidden_states_out", "K_out", "V_out"]
                    p_sample = (
                        torch.zeros(1, PREFILL_N, hidden, dtype=torch.float16),
                        torch.zeros(1, 1, PREFILL_N, PREFILL_N, dtype=torch.float16),
                        torch.ones(1, 1, PREFILL_N, head_dim, dtype=torch.float16),
                        torch.zeros(1, 1, PREFILL_N, head_dim, dtype=torch.float16),
                        torch.zeros(1, PREFILL_N, 1, dtype=torch.float16),
                    )
                    p_input_specs = [
                        ct.TensorType(name="hidden_states", shape=p_sample[0].shape, dtype=fp16),
                        ct.TensorType(name="causal_mask", shape=p_sample[1].shape, dtype=fp16),
                        ct.TensorType(name="cos", shape=p_sample[2].shape, dtype=fp16),
                        ct.TensorType(name="sin", shape=p_sample[3].shape, dtype=fp16),
                        ct.TensorType(name="last_position_mask", shape=p_sample[4].shape, dtype=fp16),
                    ]

                package = convert_torch_module(
                    pchunk,
                    p_sample,
                    p_input_specs,
                    p_output_names,
                    temp_root / f"prefill_chunk{chunk_index}.mlpackage",
                    quantize,
                )
                compile_mlpackage(package, output_dir)
                prefill_artifacts.append(f"prefill_chunk{chunk_index}.mlmodelc")
                if not keep_mlpackage:
                    shutil.rmtree(package)
```

- [ ] **Step 3: Update the return dict to include prefill artifacts**

Change the return statement in `build_qwen_chunked_text_bundle` from:

```python
    return {
        "metadata": metadata,
        "decode_artifacts": decode_artifacts,
        "prefill_artifacts": None,
        "prefill_sequence_length": None,
        "rope_files": rope_files,
        "validation": validation,
    }
```

to:

```python
    return {
        "metadata": metadata,
        "decode_artifacts": decode_artifacts,
        "prefill_artifacts": prefill_artifacts if prefill_artifacts else None,
        "prefill_sequence_length": prefill_sequence_length,
        "rope_files": rope_files,
        "validation": validation,
    }
```

- [ ] **Step 4: Wire the CLI arg through to the build function**

In the main block (around line 1132), pass the new flag:

```python
            build = build_qwen_chunked_text_bundle(
                args.model,
                registry_entry.architecture,
                model_path,
                output_dir,
                context_length,
                quantize,
                args.keep_mlpackage,
                enable_exact_q1=not args.disable_exact_q1,
                exact_q1_families=exact_q1_families,
                exact_q1_layers=exact_q1_layers,
                enable_prefill=args.enable_prefill,
            )
```

And in the manifest_kwargs section for qwen chunked_text (around line 1145), add:

```python
            manifest_kwargs["prefill_chunks"] = build["prefill_artifacts"]
            manifest_kwargs["prefill_sequence_length"] = build["prefill_sequence_length"]
```

- [ ] **Step 5: Verify the CLI arg parses correctly**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 build_mocha_bundle.py --help 2>&1 | grep -A1 "enable-prefill"
```
Expected: Shows `--enable-prefill` with help text.

- [ ] **Step 6: Commit**

```bash
git add conversion/build_mocha_bundle.py
git commit -m "feat: add --enable-prefill flag to build pipeline

Wires QwenDensePrefillChunk/FinalChunk into the chunked text bundle
builder. Traces, converts, quantizes, and compiles 4 additional prefill
models when the flag is set. Writes prefill entries to manifest."
```

---

### Task 3: Update Bundle Validator for Prefill

**Files:**
- Modify: `conversion/mocha_validate.py`

- [ ] **Step 1: Read the current validator**

Read `conversion/mocha_validate.py` to find where `chunked_text` runtime mode validation happens. Look for the section that checks `decode.chunks` exists with 4 entries.

- [ ] **Step 2: Add prefill validation**

After the decode chunk validation for `chunked_text` mode, add:

```python
    prefill = manifest.get("prefill")
    if prefill:
        seq_len = prefill.get("sequence_length")
        if not isinstance(seq_len, int) or seq_len <= 0:
            raise BundleValidationError(
                f"prefill.sequence_length must be a positive integer, got {seq_len}"
            )
        prefill_chunks = prefill.get("chunks", [])
        if len(prefill_chunks) != 4:
            raise BundleValidationError(
                f"Expected 4 prefill chunks, found {len(prefill_chunks)}"
            )
        for chunk_ref in prefill_chunks:
            _require_artifact(bundle_dir, chunk_ref)
```

- [ ] **Step 3: Verify existing validation still passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 mocha_validate.py /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx128
```
Expected: `Validated Mocha bundle: ...`

- [ ] **Step 4: Commit**

```bash
git add conversion/mocha_validate.py
git commit -m "feat: validate prefill manifest entries in mocha_validate"
```

---

### Task 4: Swift Prefill — K/V Cache Write and Model Loading

**Files:**
- Modify: `Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift`
- Create: `Mocha/Tests/MochaTests/DensePrefillTests.swift`

- [ ] **Step 1: Write tests for the K/V cache write logic**

Create `Mocha/Tests/MochaTests/DensePrefillTests.swift`:

```swift
import Testing
import CoreML
@testable import Mocha

@Test("writeKVFromPrefill copies correct positions")
func writeKVFromPrefillCopiesPositions() throws {
    let layers = 2
    let kvHeads = 2
    let context = 8
    let headDim = 4
    let tokenCount = 3

    let sourceCount = layers * kvHeads * context * headDim
    let source = try MLMultiArray(shape: [layers, kvHeads, context, headDim] as [NSNumber], dataType: .float16)
    let dest = try MLMultiArray(shape: [layers, kvHeads, context, headDim] as [NSNumber], dataType: .float16)

    // Fill source with known pattern: value = layer*1000 + head*100 + pos*10 + dim
    let srcPtr = source.dataPointer.bindMemory(to: UInt16.self, capacity: sourceCount)
    for l in 0..<layers {
        for h in 0..<kvHeads {
            for p in 0..<context {
                for d in 0..<headDim {
                    let idx = ((l * kvHeads + h) * context + p) * headDim + d
                    let val = Float16(l * 1000 + h * 100 + p * 10 + d)
                    srcPtr[idx] = val.bitPattern
                }
            }
        }
    }

    // Clear destination
    memset(dest.dataPointer, 0, sourceCount * MemoryLayout<UInt16>.stride)

    DenseChunkedModelSessionDriver.writeKVFromPrefill(
        source: source,
        destination: dest,
        tokenCount: tokenCount,
        layerCount: layers,
        kvHeads: kvHeads,
        contextLength: context,
        headDim: headDim
    )

    let dstPtr = dest.dataPointer.bindMemory(to: UInt16.self, capacity: sourceCount)

    // Positions 0..<tokenCount should match source
    for l in 0..<layers {
        for h in 0..<kvHeads {
            for p in 0..<tokenCount {
                for d in 0..<headDim {
                    let idx = ((l * kvHeads + h) * context + p) * headDim + d
                    #expect(dstPtr[idx] == srcPtr[idx])
                }
            }
            // Positions tokenCount..<context should remain zero
            for p in tokenCount..<context {
                for d in 0..<headDim {
                    let idx = ((l * kvHeads + h) * context + p) * headDim + d
                    #expect(dstPtr[idx] == 0)
                }
            }
        }
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
swift test --filter DensePrefillTests 2>&1 | tail -5
```
Expected: Compile error — `writeKVFromPrefill` does not exist yet.

- [ ] **Step 3: Add the static `writeKVFromPrefill` method**

In `DenseChunkedModelSessionDriver.swift`, add this static method:

```swift
    static func writeKVFromPrefill(
        source: MLMultiArray,
        destination: MLMultiArray,
        tokenCount: Int,
        layerCount: Int,
        kvHeads: Int,
        contextLength: Int,
        headDim: Int
    ) {
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        let src = source.dataPointer.bindMemory(to: UInt8.self, capacity: source.count * MemoryLayout<UInt16>.stride)
        let dst = destination.dataPointer.bindMemory(to: UInt8.self, capacity: destination.count * MemoryLayout<UInt16>.stride)

        for layer in 0..<layerCount {
            for head in 0..<kvHeads {
                for pos in 0..<tokenCount {
                    let offset = ((layer * kvHeads + head) * contextLength + pos) * headDim * MemoryLayout<UInt16>.stride
                    memcpy(dst.advanced(by: offset), src.advanced(by: offset), rowBytes)
                }
            }
        }
    }
```

- [ ] **Step 4: Run test to verify it passes**

```bash
swift test --filter DensePrefillTests 2>&1 | tail -5
```
Expected: PASS

- [ ] **Step 5: Add prefill model loading and `prefill()` implementation**

In `DenseChunkedModelSessionDriver`, make these changes:

1. Add prefill model storage as properties:

```swift
    private let prefillChunks: [MLModel]?
    private let _prefillSequenceLength: Int
```

2. Change the hardcoded `prefillSequenceLength` from `let prefillSequenceLength: Int = 0` to:

```swift
    var prefillSequenceLength: Int { _prefillSequenceLength }
```

3. In `init(bundle:)`, after loading decode chunks, add prefill chunk loading:

```swift
        let prefillChunkNames = bundle.manifest.prefill?.chunks ?? []
        if prefillChunkNames.count == 4 {
            self.prefillChunks = try prefillChunkNames.map(loadModel(reference:))
            self._prefillSequenceLength = bundle.manifest.prefill?.sequenceLength ?? 0
        } else {
            self.prefillChunks = nil
            self._prefillSequenceLength = 0
        }
```

4. Update `hasPrefill`:

```swift
    var hasPrefill: Bool {
        prefillChunks != nil
    }
```

5. Replace the throwing `prefill()` stub with the real implementation:

```swift
    func prefill(tokenCount: Int, workspace: PrefillWorkspace) throws -> Int32 {
        guard let prefillChunks else {
            throw MochaRuntimeError.prefillNotAvailable
        }

        let N = _prefillSequenceLength
        let hiddenSize = hiddenIn.shape.last!.intValue

        let prefillHidden = try MLMultiArray(shape: [1, N as NSNumber, hiddenSize as NSNumber], dataType: .float16)
        updateUInt16Array(prefillHidden, from: workspace.hiddenStates)

        let prefillCausal = try MLMultiArray(shape: [1, 1, N as NSNumber, N as NSNumber], dataType: .float16)
        updateUInt16Array(prefillCausal, from: workspace.causalMask)

        let headDim = cosByPosition[0].shape.last!.intValue
        let prefillCos = try MLMultiArray(shape: [1, 1, N as NSNumber, headDim as NSNumber], dataType: .float16)
        let prefillSin = try MLMultiArray(shape: [1, 1, N as NSNumber, headDim as NSNumber], dataType: .float16)

        let cosPtr = prefillCos.dataPointer.bindMemory(to: UInt8.self, capacity: prefillCos.count * 2)
        let sinPtr = prefillSin.dataPointer.bindMemory(to: UInt8.self, capacity: prefillSin.count * 2)
        let rowBytes = headDim * MemoryLayout<UInt16>.stride
        for pos in 0..<min(tokenCount, N) {
            let cosSrc = cosByPosition[pos].dataPointer.bindMemory(to: UInt8.self, capacity: rowBytes)
            let sinSrc = sinByPosition[pos].dataPointer.bindMemory(to: UInt8.self, capacity: rowBytes)
            memcpy(cosPtr.advanced(by: pos * rowBytes), cosSrc, rowBytes)
            memcpy(sinPtr.advanced(by: pos * rowBytes), sinSrc, rowBytes)
        }

        let lastMask = try MLMultiArray(shape: [1, N as NSNumber, 1], dataType: .float16)
        memset(lastMask.dataPointer, 0, lastMask.count * MemoryLayout<UInt16>.stride)
        updateUInt16Array(lastMask, from: workspace.lastPositionMask)

        var currentHidden = prefillHidden
        var lastOutput: MLFeatureProvider?

        for (index, chunk) in prefillChunks.enumerated() {
            var inputDict: [String: MLFeatureValue] = [
                "hidden_states": MLFeatureValue(multiArray: currentHidden),
                "causal_mask": MLFeatureValue(multiArray: prefillCausal),
                "cos": MLFeatureValue(multiArray: prefillCos),
                "sin": MLFeatureValue(multiArray: prefillSin),
            ]
            if index == prefillChunks.count - 1 {
                inputDict["last_position_mask"] = MLFeatureValue(multiArray: lastMask)
            }

            let provider = MutableFeatureProvider(storage: inputDict)
            let output = try chunk.prediction(from: provider)
            lastOutput = output

            let kOut = output.featureValue(for: "K_out")!.multiArrayValue!
            let vOut = output.featureValue(for: "V_out")!.multiArrayValue!

            let layerCount = kOut.shape[0].intValue
            let kvHeads = kOut.shape[1].intValue
            let headDimOut = kOut.shape[3].intValue

            Self.writeKVFromPrefill(
                source: kOut,
                destination: kCaches[index],
                tokenCount: tokenCount,
                layerCount: layerCount,
                kvHeads: kvHeads,
                contextLength: contextLength,
                headDim: headDimOut
            )
            Self.writeKVFromPrefill(
                source: vOut,
                destination: vCaches[index],
                tokenCount: tokenCount,
                layerCount: layerCount,
                kvHeads: kvHeads,
                contextLength: contextLength,
                headDim: headDimOut
            )

            if index < prefillChunks.count - 1 {
                currentHidden = output.featureValue(for: "hidden_states_out")!.multiArrayValue!
            }
        }

        return Int32(lastOutput!.featureValue(for: "token_id")!.multiArrayValue![0].intValue)
    }
```

- [ ] **Step 6: Build to verify compilation**

```bash
swift build 2>&1 | tail -5
```
Expected: Build succeeds.

- [ ] **Step 7: Run all tests**

```bash
swift test 2>&1 | tail -10
```
Expected: All tests pass including DensePrefillTests.

- [ ] **Step 8: Commit**

```bash
git add Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift Mocha/Tests/MochaTests/DensePrefillTests.swift
git commit -m "feat: implement prefill in DenseChunkedModelSessionDriver

Load prefill chunks from manifest, batch-process the prompt through 4
prefill chunks, write raw K/V outputs into decode caches via memcpy.
Includes unit tests for the K/V write logic."
```

---

### Task 5: Build and Validate the Prefill Bundle

**Files:** None (uses existing code from Tasks 1-4)

This task builds the real `bonsai-chunked-text-int4-gs16-ctx512` bundle with prefill enabled and runs all validation gates.

- [ ] **Step 1: Build the bundle**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 build_mocha_bundle.py \
  --model bonsai-1.7b-mlx-1bit \
  --model-path /Users/chriskarani/.cache/huggingface/hub/models--prism-ml--Bonsai-1.7B-mlx-1bit/snapshots/28f693854e72472323e924371454aa2e3fa95715 \
  --output /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx512 \
  --context-length 512 \
  --quantize int4-gs16 \
  --runtime-mode chunked_text \
  --disable-exact-q1 \
  --enable-prefill
```

Expected: Completes with "Built Mocha bundle at ..." showing 4 decode + 4 prefill chunks.

- [ ] **Step 2: Gate 1 — Validate bundle integrity**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion && python3 mocha_validate.py /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx512
```

Expected: `Validated Mocha bundle: ... runtime_mode: chunked_text`

- [ ] **Step 3: Gate 2 — Check ANE placement**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha && swift run mocha-diagnostics /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx512 "Hello" 8
```

Expected: ANE >= 97% for all chunks (both prefill and decode). Text should be coherent.

- [ ] **Step 4: Gate 3 — Quality preservation (6-prompt matrix)**

Run diagnostics for each prompt:
```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "Hello" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "The capital of France is" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "Once upon a time" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "1 + 1 =" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "The weather today is" 16
swift run mocha-diagnostics .../bonsai-chunked-text-int4-gs16-ctx512 "Write a poem about" 16
```

Expected: All 6 prompts produce coherent text. "Once upon a time" should NOT produce gibberish.

- [ ] **Step 5: Gate 4 — Benchmark TTFT improvement**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha && swift run mocha-benchmark /Users/chriskarani/Downloads/CoreML-LLM-main/conversion/output/bonsai-chunked-text-int4-gs16-ctx512 "Hello" 8 3
```

Expected: Warm TTFT measurably lower than the 9.71s baseline (ctx128 without prefill).

- [ ] **Step 6: Record all results in todo.md**

Update `Mocha/tasks/todo.md` with the measured results from gates 1-4.

- [ ] **Step 7: Commit results**

```bash
git add Mocha/tasks/todo.md
git commit -m "docs: record prefill bundle validation results"
```
