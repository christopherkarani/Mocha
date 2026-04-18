# Gemma 3 4B chunked_swa generalization (Phase 1) + Surgical TurboQuant on globals (Phase 2)

**Date:** 2026-04-17 (revised after architect review)
**Status:** Approved (design phase, scope split into two phases)
**Scope:** Two sequential sprints. **Phase 1** generalizes the existing gemma4-e2b-shaped `ChunkedModelSessionDriver` and ships a Gemma 3 4B FP16 KV bundle on the existing chunked_swa runtime. **Phase 2** layers surgical TurboQuant on top, applied only to global-attention layers.
**Hardware target:** iPhone 15 Pro Max (8 GB RAM).
**Context targets:** 16k primary (Phase 1 verified), 32k stretch (Phase 2 with TQ), 64k aspirational (Phase 2 stretch). 128k is a separate follow-on.

## 0. Why this spec replaces the previous draft

An earlier version of this spec proposed jumping directly to surgical TQ on Gemma 3 4B at 32k. An independent architect review found four blockers:

1. The current `ChunkedModelSessionDriver` is hardcoded to gemma4-e2b's shape (trailing dim **512** at `ChunkedModelSessionDriver.swift:524`, decode RoPE arrays `cosF`/`sinF` of length **512** at `:570-571`, fixed 4-chunk topology with KV-sharing in chunks 3/4). Gemma 3 4B has head_dim **256**, **34** layers, no fused-head trick, no KV-sharing pattern in HF config.
2. The Gemma 3 conversion model family does not exist (`conversion/models/` only has `gemma4_*` and `qwen*`).
3. Chunk graphs return `K_full_out` / `K_sliding_out` as `torch.stack`-ed tensors over the chunk's layers (`gemma4_swa_chunks.py:303-306`), forcing a **uniform shape across all layers in the chunk**. Mixing 1024-slot sliding rows with 32k-slot global rows in the same chunk requires either per-layer output streams (chunk graph rewrite) or padding sliding to 32k (defeats the point).
4. `tasks/lessons.md:21` explicitly records that prefill chunks don't accept `K_in`/`V_in` for prior context. With `prefill_sequence_length=512`, a 32k prompt cannot prefill correctly without conversion-side changes.

Plus a math correction: my original "6.8× dequant cost reduction" was inverted. **Bonsai 2k TQ does 28×2048 = 57 344 dequant-positions per step. Gemma 3 4B 32k does 5×32768 = 163 840 per step — 2.86× more, not less.** TurboQuant's win at 32k is memory, not throughput; throughput projections need fresh measurements.

The previous sprint (`tasks/todo.md:205`) explicitly deferred the Gemma chunked_swa TurboQuant port for these reasons. This spec resumes it the right way: generalize the driver and conversion family **first**, then add TQ on a known-good substrate.

## 1. Goals & Non-Goals

### Phase 1 goals (driver + conversion generalization)
- A `ChunkedModelSessionDriver` that drives Gemma-family bundles with **manifest-driven shape parameters**, no model-specific hardcoded constants.
- A `conversion/models/gemma3.py` + `gemma3_swa_chunks.py` + `gemma3_prefill_chunks.py` family that produces 16k chunks for Gemma 3 4B with the manifest contract this spec specifies.
- A shipped `mocha-gemma3-4b-int4-ctx16384` bundle (FP16 KV, no TQ) decoding correctly on iPhone 15 Pro Max with ANE placement comparable to the existing `gemma4-e2b` bundle.
- **`runtime.placement.ane_dispatched_percent_per_chunk`** notes wired into `RuntimeDiagnostics` (today the data lives in `PlacementDiagnostics.artifacts[].counts` and is CLI-only — see `MochaEngine.swift:251-289, 333-410`).

### Phase 2 goals (surgical TQ on globals)
- TurboQuant 4-bit applied only to global-attention layers (5 of 34 in Gemma 3 4B).
- Sliding-window layers stay FP16; their K/V flow is untouched.
- 32k context bundle with resident KV < 1 GB and decode tok/s within an honest measured factor of the FP16 16k baseline.
- 64k context bundle as stretch target (same recipe, larger context).
- ANE placement preserved within 2% of Phase 1 baseline.

### Explicit non-goals
- 128k context (separate follow-on; needs banded precision, FP16-staging slot rotation, possibly attention sinks, possibly compressed-domain attention via Metal which would break the ANE-only contract).
- Compressed-domain attention via Metal kernel (Tier B from investigation; out of scope — would break ANE).
- Speculative decode integration with TQ.
- TurboQuant on sliding-window layers (their FP16 footprint is bounded by W=1024 regardless of context).
- Routing Gemma through the `chunked_text` / dense driver (rejected — loses the sliding-window memory advantage).
- Touching the Bonsai 2k stateful fast lane.

## 2. Authoritative reference: Gemma 3 4B architecture

From `unsloth/gemma-3-4b-it-bnb-4bit/config.json` (verified):

| Field | Value |
|---|---|
| `num_hidden_layers` | 34 |
| `num_attention_heads` | 8 |
| `num_key_value_heads` | 4 |
| `head_dim` | 256 |
| `hidden_size` | 2560 |
| `intermediate_size` | 10240 |
| `sliding_window` | 1024 |
| `sliding_window_pattern` | 6 |
| `max_position_embeddings` | 131072 |
| `rope_theta` | 1 000 000 |
| `rope_local_base_freq` | 10 000 |
| `query_pre_attn_scalar` | 256 |

**Global-attention layer indices** (with `pattern=6`, every 6th layer is global, 1-indexed → indices [5, 11, 17, 23, 29] using 0-indexed): **5 global layers, 29 sliding layers.**

Per-token KV per layer (FP16): 4 KV heads × 256 head_dim × 2 (K+V) × 2 bytes = **4 KB/token/layer**.

## 3. Memory budget (corrected)

iPhone 15 Pro Max: 8 GB RAM, app jetsam ~3-4 GB.

### FP16 baseline (Phase 1 deliverable)

| Component | At 16k | At 32k | At 64k |
|---|---|---|---|
| Gemma 3 4B int4 weights | 1.5 GB | 1.5 GB | 1.5 GB |
| Sliding K/V (29 × 1024 × 4 KB) | 116 MB | 116 MB | 116 MB |
| Global K/V FP16 (5 × N × 4 KB) | 320 MB | 640 MB | 1.28 GB |
| Working memory (embeddings, masks, RoPE, intermediates, prefill staging) | ~600 MB | ~700 MB | ~900 MB |
| **Total** | **~2.5 GB** | **~3.0 GB** | **~3.8 GB** |

**Phase 1 ships at 16k** because that footprint has clean headroom. 32k FP16 is borderline (some prefill mask buffers grow O(N²) — see lessons.md:23).

### TurboQuant on globals (Phase 2 deliverable)

| Component | At 16k | At 32k | At 64k |
|---|---|---|---|
| Gemma 3 4B int4 weights | 1.5 GB | 1.5 GB | 1.5 GB |
| Sliding K/V (untouched FP16) | 116 MB | 116 MB | 116 MB |
| Compressed global K/V (5 × N × 1 KB at 4-bit) | 80 MB | 160 MB | 320 MB |
| Global K/V FP16 staging (still allocated, dequant target) | 320 MB | 640 MB | 1.28 GB |
| Working memory | ~600 MB | ~700 MB | ~900 MB |
| **Total** | **~2.6 GB** | **~3.1 GB** | **~4.1 GB** |

**The honest insight**: at 32k, TurboQuant on globals saves ~480 MB (640 MB FP16 → 160 MB compressed) of *long-term* storage but **does not eliminate the 640 MB FP16 staging buffer** the chunks need to read from. The staging buffer is still resident because Core ML graph reads it every step.

Real win is at 64k+: 1.28 GB FP16 staging starts being budget-tight; eventual follow-on (128k spec) replaces resident staging with rolling-window slot rotation, which is what actually unlocks long context.

For 32k Phase 2, the TQ budget benefit is modest (~480 MB savings); the *real* deliverable is **establishing the architecture for the 128k follow-on** while shipping a working 32k bundle.

## 4. Architecture

### 4.1 Phase 1: Manifest-driven chunked_swa driver

**Driver shape parameters move from hardcoded literals to manifest fields.**

New `RuntimeManifest` extensions (additive, back-compat with gemma4-e2b):

```jsonc
{
  "runtime_mode": "chunked_swa",
  "context_length": 16384,
  "sliding_window": 1024,
  "hidden_size": 2560,
  "num_layers": 34,
  "head_dim": 256,                                        // NEW
  "num_kv_heads": 4,                                      // NEW
  "rope_dim": 256,                                        // NEW (was assumed 512 for gemma4-e2b's fused-head trick)
  "hybrid_attention": {
    "window_size": 1024,
    "full_attention_layers": [5, 11, 17, 23, 29]
  },
  "chunk_topology": {                                      // NEW (replaces hardcoded slot counts)
    "format_version": 1,
    "chunks": [
      { "name": "chunk1", "sliding_layers": [0,1,2,3,4],          "global_layers": [5]    },
      { "name": "chunk2", "sliding_layers": [6,7,8,9,10],         "global_layers": [11]   },
      { "name": "chunk3", "sliding_layers": [12,13,14,15,16],     "global_layers": [17]   },
      { "name": "chunk4", "sliding_layers": [18,19,20,21,22,23?], "global_layers": [23]   },
      { "name": "chunk5", "sliding_layers": [24..29],             "global_layers": [29]   },
      { "name": "chunk6", "sliding_layers": [30..33],             "global_layers": []     }
    ]
  }
}
```

The exact chunk decomposition is determined empirically during Phase 1 conversion to balance ANE op count per chunk. `gemma4-e2b` uses 4 chunks; Gemma 3 4B may need 5 or 6.

**Driver becomes generic over chunk count and per-chunk slot counts.** Replace `chunk1`, `chunk2`, `chunk3`, `chunk4` properties (`ChunkedModelSessionDriver.swift:83-86`) with `chunks: [MLModel]` and per-chunk K/V buffers as parallel arrays. The hardcoded 4-chunk pattern goes away.

The `zeros(slots:sequenceLength:)` helper at `:522-529` becomes:
```swift
func zeros(slots: Int, sequenceLength: Int, trailingDim: Int) throws -> MLMultiArray {
    let array = try MLMultiArray(
        shape: [
            NSNumber(value: slots), 1,
            NSNumber(value: sequenceLength),
            NSNumber(value: trailingDim)
        ],
        dataType: .float16
    )
    memset(array.dataPointer, 0, array.count * MemoryLayout<UInt16>.stride)
    return array
}
```

`trailingDim` reads from `manifest.numKVHeads * manifest.headDim`. RoPE shapes (`cosF`/`sinF`) read from `manifest.ropeDim` (`= manifest.headDim` for non-fused models).

**Per-layer K/V output stream contract.** The chunk graph produces K/V outputs as **per-attention-pattern grouped tensors**, not stacked-over-layers tensors. Each chunk emits at most:
- `K_sliding_out` / `V_sliding_out`: `[sliding_layer_count_in_chunk, kvHeads, slidingWindow, headDim]`
- `K_global_out` / `V_global_out`: `[global_layer_count_in_chunk, kvHeads, contextLength, headDim]`

Either output may be absent if the chunk has zero layers of that type. This generalizes the gemma4-e2b stacking convention; sliding rows stay 1024-wide, global rows are contextLength-wide. **No per-layer-shape mixing within a single output tensor**, so `torch.stack` constraints are satisfied.

### 4.2 Phase 1: Conversion-side `gemma3` model family

New files under `conversion/models/`:
- `gemma3.py` — model loader, weight extraction, RoPE table generation (full base 1M, sliding base 10k).
- `gemma3_swa_chunks.py` — chunk decomposition obeying the topology in §4.1, emitting per-chunk modules with the per-pattern output stream contract.
- `gemma3_prefill_chunks.py` — prefill variants. **For long context this needs prior-KV inputs** (closes lessons.md:21 gap); see §4.4.
- `gemma3_decoder.py` — single-chunk verification model used for decoder-only smoke tests.

`build_mocha_bundle.py` adds:
- `--gemma3-4b-16k` preset (Phase 1 deliverable)
- `--gemma3-4b-32k` preset (Phase 2 deliverable)
- `--gemma3-4b-64k` preset (Phase 2 stretch)
- Auto-derives `chunk_topology` and emits to `runtime_manifest.json`.

### 4.3 Phase 1: ANE diagnostics surfacing

Today `aneDispatchedPercent` lives only in `PlacementDiagnostics.artifacts[].counts` (`MochaEngine.swift:257`) and is rendered by `placementReport` for CLI consumption. There is no `runtime.placement.*` note.

Phase 1 wires:
- `runtime.placement.ane_dispatched_percent_per_chunk` (sorted by chunk name) — comma-separated `chunk1=99.2,chunk2=98.7,...`
- `runtime.placement.ane_dispatched_percent_average` — mean across chunks
- `runtime.placement.gpu_ops_total` and `runtime.placement.cpu_ops_total` — for visibility on what falls back

`mocha-benchmark` adds:
- `--ane-baseline path/to/json` — load a baseline placement snapshot.
- `--max-ane-drop-percent N` (default 2.0) — fail the run if any chunk's ANE dispatch percentage drops by more than N points from the baseline.

Baseline JSON format (subset of existing `BenchmarkAggregate`):
```json
{
  "ane_baseline": {
    "chunk1": 99.2,
    "chunk2": 98.7,
    "chunk3": 99.0,
    "chunk4": 97.5,
    "chunk5": 98.1
  }
}
```

### 4.4 Phase 1: Long-context prefill (the conversion-side gap)

`tasks/lessons.md:21` documents that current prefill chunks don't accept `K_in`/`V_in` for prior context. Two paths:

**Option P1 — Increase prefill sequence length.** Prefill at `prefill_sequence_length = 4096` covers most chat prompts in one batch. Cost: prefill causal mask is O(N²) so 4k prefill = 32 MB mask (manageable). Gemma 3 4B at prefill=4096 should fit on iPhone 15 Pro Max during prefill.

**Option P2 — Add `K_prior_in` / `V_prior_in` inputs to prefill chunks.** Lets us window prefill across multiple batches with cross-window attention. Conversion-side change in `gemma3_prefill_chunks.py`. More work, more flexible.

**Phase 1 picks P1** (single-batch prefill at 4k). Phase 2 keeps P1 unless 32k+ prompts need to be fully prefilled in one shot. P2 stays in scope as a follow-on if real workloads need it.

### 4.5 Phase 2: Surgical TQ on globals (additive layer over Phase 1)

The Phase 1 driver already separates sliding K/V from global K/V output streams. Phase 2 adds:

- `compressedGlobalK: [CompressedKVCache]?` — one entry per chunk, sized to the chunk's `global_layer_count_in_chunk × kvHeads × contextLength × headDim`. Skip set is empty (every layer in this cache is a global layer the chunk owns).
- `compressedGlobalV: [CompressedKVCache]?` — same.
- Per decode step, **for each chunk that has global layers**:
  1. Dequant `compressedGlobalK[index]` → `globalKStaging[index]` (the existing FP16 staging buffer Core ML reads from).
  2. Dequant `compressedGlobalV[index]` → `globalVStaging[index]`.
  3. Run prediction. Sliding K/V flow unchanged.
  4. Extract the new global-layer row from `K_global_out` / `V_global_out` and `quantizeToken` into the compressed cache.

Sliding K/V never touch the compressed path. The Core ML graph is unchanged. ANE placement is preserved (Phase 1 baseline applies).

`CompressedKVCache` per-layer-slot-count fix from previous spec **moves into Phase 1** because the cache's existing `init` allocates `rawHead = [Float](repeating: 0, count: contextLength * headDim)` for skip layers (`CompressedKVCache.swift:80`). The fix is needed even before TQ lands so the cache can be dimensioned correctly when Phase 2 instantiates it for global-only layers.

## 5. Phase plan

### Phase 1 — Driver + conversion generalization (4-5 weeks)

**P1.0 — Verify ANE diagnostics path (2-3 days)**
- Add `runtime.placement.*` notes from `PlacementDiagnostics`. Cover them with tests in `MochaEngineTests`.
- Add `--ane-baseline` / `--max-ane-drop-percent` to `mocha-benchmark`.
- Verify against existing `gemma4-e2b` bundle: capture a baseline JSON, re-run, assert tripwire passes.

**P1.1 — Manifest-driven driver (1.5-2 weeks)**
- Add `headDim`, `numKVHeads`, `ropeDim`, `chunkTopology` to `RuntimeManifest` (back-compat: when absent, derive from existing gemma4-e2b values).
- Generalize `ChunkedModelSessionDriver` chunks/buffers/RoPE arrays to be parameterized.
- Replace hardcoded 4-chunk topology with `chunks: [MLModel]` + `perChunkBuffers`.
- Update `RuntimeValidator` to enforce manifest ↔ chunk shape consistency.
- All existing `gemma4-e2b` tests must still pass — this is a load-bearing back-compat invariant.

**P1.2 — `CompressedKVCache` per-layer slot-count (3-4 days)**
- Refactor `HeadStorage` to take `(layerSlotCount, isFullAttention, isSkipLayer)`.
- Add `init(layerCount:, kvHeads:, contextLength:, slidingWindow:, headDim:, perLayerStorage:, storageMode:)` overload.
- `storageStats()` accounts for per-layer sizes, not assumed-uniform.
- Tests in `CompressedKVCacheTests` for mixed-slot allocation correctness.
- Phase 1 doesn't *use* this for TQ, but the bug fix lands here so Phase 2 can build on it cleanly.

**P1.3 — Gemma 3 conversion family (2 weeks)**
- `conversion/models/gemma3.py` (loader + RoPE)
- `conversion/models/gemma3_swa_chunks.py` (chunk decomposition + per-pattern output streams)
- `conversion/models/gemma3_prefill_chunks.py` (single-batch P1 prefill at 4k)
- `build_mocha_bundle.py` `--gemma3-4b-16k` preset
- `mocha_validate.py` validates the new chunk shape contract

**P1.4 — Gate 1: bundle ships (1 week)**
- Build `mocha-gemma3-4b-int4-ctx16384` (FP16 KV).
- `mocha-diagnostics` runs successfully on iPhone 15 Pro Max.
- Capture baseline placement JSON → `tasks/baselines/gemma3-4b-16k-ane.json`.
- Capture baseline benchmark JSON → `tasks/baselines/gemma3-4b-16k-fp16.json`.
- 6-prompt quality matrix passes (per `lessons.md:9` — single prompt is insufficient).
- NIAH-12k passes (8k filler + 4k prompt headroom).
- ANE dispatch percent ≥ 95% per chunk (the existing gemma4-e2b ratio bar).

**Gate criteria for proceeding to Phase 2:**
- ✅ Phase 1 bundle decodes correctly on iPhone 15 Pro Max
- ✅ ANE dispatch ≥ 95% per chunk
- ✅ Memory footprint matches §3 prediction within 15%
- ✅ Decode tok/s warm ≥ 5 (this becomes the floor for Phase 2 comparison)
- ✅ 6/6 prompt matrix coherent
- ✅ NIAH-12k passes

**If Phase 1 fails any gate, STOP and re-scope before starting Phase 2.** The most likely failure modes are: (a) Gemma 3 4B chunks don't dispatch to ANE at large K/V tensor sizes, (b) memory footprint blows past 3.5 GB at 16k, (c) per-pattern output stream contract requires deeper conversion changes than scoped.

### Phase 2 — Surgical TQ on globals (1.5-2 weeks)

**P2.1 — Driver TQ integration (4-5 days)**
- Add `compressedGlobalK/V` paths to the now-generic driver.
- Per decode step: dequant globals → predict → requant new global row.
- Hot-path counters: `runtime.turbo_quant.global_dequant_micros`, `runtime.turbo_quant.global_quant_micros`, `runtime.turbo_quant.global_dequant_bytes`.
- Tests in `ChunkedModelSessionDriverTQTests` (mocked chunks, no real bundle).

**P2.2 — Conversion preset (1-2 days)**
- `--gemma3-4b-32k` preset emits `turbo_quant.enabled=true` with auto-derived skip set (= sliding layer indices).
- Optional: emit baked TQ profile from a calibration run (per-global-layer norms + outlier RMS).

**P2.3 — Gate 2: 32k TQ bundle ships (1 week)**
- Build `mocha-gemma3-4b-int4-ctx32768-tq`.
- ANE dispatch percent within 2 points of Phase 1 16k baseline (the user's explicit gate).
- Decode tok/s warm at 32k: target ≥ 50% of Phase 1 16k tok/s. **This is intentionally honest**: per-step dequant of 5×32k = 163 840 dequant-positions vs Bonsai 2k's 28×2k = 57 344. We're doing 2.86× more dequant work per step than Bonsai's measured 2.1 tok/s; the only reason 32k Gemma might be faster is bandwidth efficiency from Gemma's smaller `kvHeads × headDim` (1024 vs Bonsai's 1024) — equal — and from the fact that 29 of 34 layers do NO dequant work.
- Resident KV ≤ 350 MB (compressed global + sliding).
- 6/6 prompt matrix passes.
- NIAH-32k passes.

**P2.4 — 64k stretch (3-5 days)**
- Build `mocha-gemma3-4b-int4-ctx65536-tq`.
- Re-run gate criteria. Decode tok/s ≥ 30% of Phase 1 16k tok/s.
- Watch FP16 staging at 1.28 GB; if jetsam, scope drops to 48k.
- If jetsam at 48k → 64k goes into the 128k follow-on spec (slot rotation needed before either).

**P2.5 — Hand-off (1 day)**
- Update `tasks/todo.md` with measured numbers.
- Update `tasks/lessons.md` if any surprises (likely several).
- Write 128k follow-on spec scope based on what we learned.

## 6. Files

### Phase 1
| File | Action | Purpose |
|---|---|---|
| `Mocha/Sources/Mocha/RuntimeManifest.swift` | Modify | Add `headDim`, `numKVHeads`, `ropeDim`, `chunkTopology` |
| `Mocha/Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | Generic chunk count + per-chunk shape parameterization |
| `Mocha/Sources/Mocha/Validation/RuntimeValidator.swift` | Modify | Enforce manifest ↔ chunk shape consistency |
| `Mocha/Sources/Mocha/Metrics/RuntimeDiagnostics.swift` | Modify | Add `runtime.placement.*` notes |
| `Mocha/Sources/Mocha/API/MochaEngine.swift` | Modify | Surface placement counts as diagnostic notes |
| `Mocha/Sources/Mocha/TurboQuant/CompressedKVCache.swift` | Modify | Per-layer slot-count storage (foundation for Phase 2) |
| `Mocha/Sources/MochaBenchmark/main.swift` | Modify | `--ane-baseline` / `--max-ane-drop-percent` flags |
| `Mocha/Tests/MochaTests/RuntimeManifestTests.swift` | Modify | New manifest fields + back-compat |
| `Mocha/Tests/MochaTests/ChunkedModelSessionDriverShapeTests.swift` | Create | Shape parameterization with synthetic chunks |
| `Mocha/Tests/MochaTests/CompressedKVCacheTests.swift` | Modify | Per-layer slot-count tests |
| `Mocha/Tests/MochaTests/MochaEngineTests.swift` | Modify | Placement-as-diagnostics-notes coverage |
| `conversion/models/gemma3.py` | Create | Gemma 3 loader + RoPE |
| `conversion/models/gemma3_swa_chunks.py` | Create | Chunk decomposition + per-pattern output streams |
| `conversion/models/gemma3_prefill_chunks.py` | Create | Single-batch prefill at 4k |
| `conversion/build_mocha_bundle.py` | Modify | `--gemma3-4b-16k` preset |
| `conversion/mocha_validate.py` | Modify | Validate new chunk shape contract |
| `Mocha/tasks/todo.md` | Append | "Gemma 3 4B 16k Phase 1 Sprint" section |

### Phase 2 (additive on Phase 1)
| File | Action | Purpose |
|---|---|---|
| `Mocha/Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift` | Modify | TQ-on-globals integration |
| `Mocha/Sources/Mocha/Metrics/RuntimeDiagnostics.swift` | Modify | TQ hot-path notes |
| `Mocha/Tests/MochaTests/ChunkedModelSessionDriverTQTests.swift` | Create | TQ-on-globals integration test (mocked chunks) |
| `conversion/build_mocha_bundle.py` | Modify | `--gemma3-4b-32k` and `--gemma3-4b-64k` presets with `turbo_quant.enabled=true` |
| `Mocha/tasks/todo.md` | Append | "Gemma 3 4B 32k Phase 2 TQ Sprint" section |

## 7. Test strategy

Following `rules/swift/testing.md` — Swift Testing (`@Test`, `#expect`).

### Phase 1 unit tests
- `RuntimeManifestTests`:
  - Decoding `headDim`, `numKVHeads`, `ropeDim`, `chunkTopology`
  - Back-compat: gemma4-e2b manifest still decodes correctly with derived defaults
  - Validation: chunk topology covers `[0, num_layers)` exactly once per layer
- `ChunkedModelSessionDriverShapeTests`:
  - Synthetic 3-chunk bundle (no real `MLModel`) verifies buffer sizing follows manifest
  - 5-chunk bundle works (proves the gemma4-e2b 4-chunk hardcode is actually gone)
  - Mismatched chunk count vs topology fails at validation
- `CompressedKVCacheTests`:
  - Per-layer slot-count storage allocates correctly (sliding=1024, global=ctx)
  - Skip layers with mixed slot counts don't OOM
  - `storageStats()` accounts for each layer's actual slot count
  - 4-bit roundtrip on global slots within 1% cosine of input
- `MochaEngineTests`:
  - `runtime.placement.*` notes present after `placementDiagnostics`
  - Per-chunk values are non-zero for ANE-dispatched chunks
- `BenchmarkEvaluatorTests`:
  - `--ane-baseline` parses correctly
  - `--max-ane-drop-percent` triggers failure exit code on regression
  - Tolerance window honored

### Phase 1 integration tests (require bundle on disk)
- Skipped unless `MOCHA_GEMMA3_4B_16K_BUNDLE_PATH` env var set
- Decode roundtrip: 32-token generation matches reference token-for-token (use Python reference inference at fp16 weights for fixture)
- Memory snapshot at warm decode within budget

### Phase 2 unit tests
- `ChunkedModelSessionDriverTQTests`:
  - Mocked chunks produce expected `K_global_out` / `V_global_out` shapes
  - Driver compresses only global slot rows; sliding rows untouched
  - Dequant counter `runtime.turbo_quant.global_dequant_micros` increments
  - Outlier mask freezes after prefill; `runtime.turbo_quant.outlier_mask.frozen_global_only=true`
- `CompressedKVCacheTests` (additional):
  - Mixed-precision (4-bit + 5-bit outliers) on globals only

### Hardware verification (manual on iPhone 15 Pro Max)
- Phase 1 Gate 1: 6-prompt matrix + NIAH-12k
- Phase 2 Gate 2: 6-prompt matrix + NIAH-32k
- Phase 2 Gate 3: 64k stretch — 6-prompt matrix + NIAH-64k
- Thermal observation across 1000-token sustained generation at each gate

## 8. Risks (revised, ordered by likelihood × impact)

| # | Risk | Lik | Impact | Mitigation / detection |
|---|---|---|---|---|
| 1 | Phase 1.1 driver generalization breaks existing `gemma4-e2b` tests | High | High | Maintain back-compat shim that reads new fields with old defaults; gate every PR on `swift test --filter ChunkedModelSessionDriverTests` on the gemma4-e2b bundle |
| 2 | ANE dispatch drops at large K/V tensor sizes (causal_mask_full[1,1,1,16384] or larger forces fallback) | Med | High | Phase 1 Gate 1 catches it; if confirmed, drop to ctx=8192 first and incrementally raise |
| 3 | Per-pattern K/V output stream contract requires chunk graph rewrite that's bigger than scoped | Med | High | Phase 1.3 prototype on a single-layer chunk first; if torch.stack constraints can't be met cleanly, fall back to padding sliding to ctx (and admit the memory cost) |
| 4 | Conversion-side prefill at 4k (Option P1) doesn't fit in iPhone memory | Med | Med | Measure on Mac first; if 4k prefill OOMs, drop to 2k prefill + token-by-token tail (current `gemma4-e2b` pattern) |
| 5 | 4-bit TQ on globals fails NIAH-32k quality gate | Low | High | Mixed-precision (4-bit + 5-bit outliers) already in `CompressedKVCache`; bump bit budget if needed (still ANE-safe, just more memory) |
| 6 | Phase 2 decode tok/s at 32k drops below 50% of Phase 1 16k floor | Med | Med | Spec acknowledges 2.86× more dequant work per step than Bonsai 2k baseline; if measured tok/s is unacceptable, optimize per-layer dequant pipelining (overlap layer N dequant with chunk N-1 prediction) before considering compressed-domain attention |
| 7 | Quantization stacking (int4 weights + 4-bit TQ K/V) compounds error at 32k+ | Low | Med | Lessons.md:11 documented this; measure against int4-weights+FP16-KV baseline (not int8 baseline) |
| 8 | 64k FP16 staging (1.28 GB) hits jetsam | Med | High | Phase 2.4 measurement; if jetsam, 64k moves into 128k follow-on (which solves staging via slot rotation) |
| 9 | Thermal throttling on iPhone 15 Pro Max during sustained 32k+ decode | Med | Med | Capture in Phase 2 Gate 2; document throttle floor in published spec |
| 10 | The 4-week Phase 1 estimate is optimistic | High | Med | Treat 4-5 weeks as p50; reset on weekly checkpoints; if Phase 1.3 (conversion) overruns, that's the bellwether |

## 9. Success criteria (the bar to ship each phase)

### Phase 1 ships when:
- ✅ `swift test` green
- ✅ `mocha-gemma3-4b-int4-ctx16384` decodes on iPhone 15 Pro Max
- ✅ Per-chunk ANE dispatch ≥ 95%
- ✅ Resident memory at warm decode ≤ 2.8 GB
- ✅ Decode tok/s warm ≥ 5
- ✅ Prompt matrix 6/6
- ✅ NIAH-12k passes
- ✅ Existing `gemma4-e2b` bundle's tests still pass (back-compat invariant)
- ✅ ANE baseline JSON committed to `tasks/baselines/gemma3-4b-16k-ane.json`

### Phase 2 ships when (per bundle):
- ✅ Per-chunk ANE dispatch within 2 points of Phase 1 baseline
- ✅ Resident KV ≤ §3 prediction within 10%
- ✅ Decode tok/s warm ≥ 50% of Phase 1 16k tok/s (32k) or ≥ 30% (64k)
- ✅ Prompt matrix 6/6
- ✅ NIAH at the bundle's context size passes
- ✅ No regression on existing 16k bundle

## 10. Tracked for follow-on (explicit out-of-scope)

- **128k context spec**: requires (a) banded precision within global layers (recent W=4096 at 4-bit, ancient at 2-bit), (b) FP16 staging slot rotation (only some "live" range of global KV resident at any time), (c) optional attention sinks (first 4-8 tokens always FP16), (d) likely mmap-backed compressed spill. Will need its own architect review pass before implementation.
- **Compressed-domain attention via Metal**: would unlock 128k + restore decode throughput. Requires moving attention OUT of Core ML decode chunks. Breaks the ANE-only contract. Scoped only if (a) 128k follow-on can't hit throughput targets in pure ANE+TQ, and (b) the user explicitly opts into the ANE break.
- **Speculative decode + TQ**: deferred until both lanes individually stable.
- **Per-layer adaptive bit allocation**: profile each global layer's TQ recovery error; allocate higher bits to high-error layers. Optional refinement.
- **Long-context prefill via P2 (prior-KV inputs)**: needed if prompt sizes routinely exceed 4k. Scoped only if real workload demands it.
- **Gemma 3 27B variant**: same architecture pattern; could reuse runtime bits but conversion needs separate tuning. Memory budget is much tighter.
- **The 4B-class model alternatives (Phi-4, Qwen3-4B)**: each would need its own conversion family; the Phase 1 driver generalization should make adding them cheaper.

## 11. What I'll alert you on

The user's explicit standing requirement: **alert before any decision that lowers ANE usage**.

Trigger conditions for stopping and asking before proceeding:
- Phase 1 Gate 1: ANE dispatch < 95% per chunk on the FP16 16k bundle.
- Phase 2 Gate 2: ANE dispatch drops > 2 points from Phase 1 baseline on the TQ 32k bundle.
- Any conversion-side change that puts attention ops outside the Core ML decode graph.
- Any runtime change that introduces a `MLModelConfiguration.computeUnits = .all` or `.cpuAndGPU` for the text decode path.
- Any benchmark result that suggests TQ throughput requires moving attention to Metal (compressed-domain attention, Tier B).

Trigger conditions for stopping and asking before continuing scope expansion:
- Phase 1 estimate slips past 6 weeks at the weekly checkpoint.
- 4-bit TQ quality at 32k fails NIAH-32k → re-scope vs. bit budget bump vs. mixed-precision.
- 64k FP16 staging hits jetsam → 64k moves into 128k follow-on, Phase 2 ships at 32k only.
