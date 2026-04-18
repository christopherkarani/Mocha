# Hand-off: Phase 2 surgical TurboQuant — real bundle build + verification

**Date:** 2026-04-18
**Status:** Swift runtime complete; conversion preset + iPhone verification pending real weights
**Spec:** `Mocha/docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md`
**Plan:** `Mocha/docs/superpowers/plans/2026-04-17-surgical-turboquant-globals.md`
**Plan 8 (conversion family) hand-off:** `2026-04-18-gemma3-real-weights-conversion.md`

## What's already shipped (Plan 10 Tasks 1-5)

The Swift runtime side of surgical TurboQuant on Gemma 3 4B's global-attention layers is fully in place. All 166 tests pass; gemma4-e2b "Hello!" intact; ANE preserved at 99.76% (Phase 1.0 baseline tripwire passes).

| Task | Status | Verification |
|---|---|---|
| 1 — `compressedGlobalK/V` storage + init wiring | ✅ shipped | 5 cache-allocation tests pass |
| 2 — Per-step dequant of global slots into FP16 staging | ✅ shipped | gemma4-e2b smoke test (legacy path unchanged); compiles for topology bundles |
| 3 — Per-step requant of new global row | ✅ shipped | extract helper roundtrip cosine > 0.95 test passes |
| 4 — Hot-path counters + diagnostics emission | ✅ shipped | `runtime.turbo_quant.global_dequant_micros` + `global_quant_micros` + `global_dequant_bytes` + `global_compressed_bytes` + `sliding_kv_bytes` notes wired |
| 5 — Prefill bulk-compress + freeze outlier mask | ✅ shipped | `runtime.turbo_quant.outlier_mask.frozen_global_only=true` note + fallback head count |

All five Swift-side changes are guarded by `compressedGlobalK != nil`, so legacy bundles (gemma4-e2b, Bonsai, etc.) take the unchanged path.

## What needs the real weights + hardware (Plan 10 Tasks 6-9)

### Task 6 — `--gemma3-4b-32k` and `--gemma3-4b-64k` conversion presets

The Swift runtime is ready to consume any `chunked_swa` bundle whose manifest has both `chunkTopology` and `turboQuant.enabled=true`. The Python helper that builds such a manifest is already in place from Plan 8:

```python
# conversion/models/gemma3_manifest_builder.py (already exists)
from models.gemma3 import Gemma3Config
from models.gemma3_manifest_builder import (
    build_gemma3_manifest,
    build_gemma3_turbo_quant_config,
)

cfg = Gemma3Config(context_length=32768)  # or 65536 for 64k stretch
tq_cfg = build_gemma3_turbo_quant_config(cfg, key_bits=4, value_bits=4)
manifest = build_gemma3_manifest(
    model_name="gemma3-4b-32k-tq",
    config=cfg,
    context_length=32768,
    decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
    prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
    prefill_sequence_length=4096,
    turbo_quant=tq_cfg,  # auto-derived skip set: 29 sliding layers, 5 globals on TQ path
)
```

To wire this into `build_mocha_bundle.py` (which doesn't yet have `--gemma3-4b-32k`), add the same hooks described in `2026-04-18-gemma3-real-weights-conversion.md` plus:

```python
# conversion/build_mocha_bundle.py — additions

parser.add_argument("--gemma3-4b-32k-tq", action="store_true", ...)
parser.add_argument("--gemma3-4b-64k-tq", action="store_true", ...)
parser.add_argument("--turbo-quant-key-bits", type=int, default=4, ...)
parser.add_argument("--turbo-quant-value-bits", type=int, default=4, ...)

# In execute_request:
if args.gemma3_4b_32k_tq:
    build_gemma3_text_bundle(
        args, model_path, output_dir,
        context_length=32768,
        turbo_quant_key_bits=args.turbo_quant_key_bits,
        turbo_quant_value_bits=args.turbo_quant_value_bits,
    )
```

The `build_gemma3_text_bundle` helper (sketched in the Plan 8 hand-off) accepts the optional TQ args and forwards them to `build_gemma3_manifest` via `turbo_quant=build_gemma3_turbo_quant_config(...)`.

### Task 7 — Build the 32k TQ bundle (overnight)

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
huggingface-cli download google/gemma-3-4b-it
python3 build_mocha_bundle.py \
  --gemma3-4b-32k-tq \
  --model-path <hf_path> \
  --output ./output/mocha-gemma3-4b-int4-ctx32768-tq \
  --turbo-quant-key-bits 4 \
  --turbo-quant-value-bits 4
python3 mocha_validate.py ./output/mocha-gemma3-4b-int4-ctx32768-tq
```

Real conversion takes 1-3 hours per chunk × 12 chunks (decode + prefill) = ~12-24 hours overnight on M-series.

### Task 8 — 32k TQ bundle quality + capacity verification

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c release

# Capture baseline placement (5 rounds for stability over MLComputePlan.load flakiness).
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq "Hello." 8 5 \
  --json-out tasks/baselines/gemma3-4b-32k-tq-baseline.json

# ANE preservation gate (THE explicit user requirement) —
# 2-point drop limit vs the FP16 16k baseline from Plan 9.
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx32768-tq "Hello." 8 5 \
  --ane-baseline tasks/baselines/gemma3-4b-16k-fp16-baseline.json \
  --max-ane-drop-percent 2.0
```

**STOP and ask before proceeding** if any chunk's ANE dispatch drops more than 2 points from the Phase 1.4 baseline — this is the user's explicit standing requirement. Differentiate real ANE regression from `MLComputePlan.load` flakiness (Plan 1.0 lesson) by re-running 2-3 times.

Throughput floor (per spec §5 P2.3): **warm decode tok/s ≥ 50% of Phase 1.4 16k FP16 baseline** at 32k. NIAH-32k passes. 6-prompt matrix coherent.

Memory expectation at 32k:
- Gemma 3 4B int4 weights: ~1.5 GB
- Sliding K/V FP16 (29 × 1024 × 4 KB): 116 MB
- Compressed global K/V (5 × 32k × 1 KB at 4-bit): 160 MB
- FP16 staging (5 × 32k × 4 KB): 640 MB
- Working memory: ~700 MB
- **Total app footprint**: ~3.1 GB

### Task 9 — 64k stretch

Same recipe with `context_length=65536`. Memory expectation:
- Compressed global: 320 MB
- FP16 staging: 1.28 GB ← the budget pressure point
- **Total**: ~4.1 GB

If iPhone 15 Pro Max jetsams under that, 64k moves into the 128k follow-on spec (which solves staging via slot rotation). Phase 2 ships at 32k only.

Throughput floor at 64k: ≥30% of Phase 1.4 16k tok/s.

## Quick reference: what the Swift runtime emits at runtime

When `compressedGlobalK != nil` (i.e., bundle has TQ + topology), every benchmark JSON's `runtime.notes` will contain:

```
runtime.turbo_quant.enabled = true
runtime.turbo_quant.global_layer_count = 5            (sum across chunks)
runtime.turbo_quant.global_chunks_with_layers = 5     (chunks with ≥1 global layer)
runtime.turbo_quant.key_bits = 4
runtime.turbo_quant.value_bits = 4
runtime.turbo_quant.global_dequant_micros = <cumulative microseconds>
runtime.turbo_quant.global_quant_micros = <cumulative microseconds>
runtime.turbo_quant.global_dequant_bytes = <cumulative bytes>
runtime.turbo_quant.global_compressed_bytes = <packed + norm bytes>
runtime.turbo_quant.sliding_kv_bytes = <FP16 sliding K/V resident bytes>
runtime.turbo_quant.outlier_mask.frozen_global_only = true
runtime.turbo_quant.outlier_mask.global_fallback_heads = <count, 0 expected>
```

These notes drive the Phase 2 success-criteria evaluation directly — no app-side derivation needed.

## Decision gate after Phase 2 ships

Per spec §11 trigger conditions:
- Phase 2 Gate 2 (ANE drop > 2 pts): STOP and alert.
- Phase 2 Gate 2 (resident KV > 350 MB at 32k): scope re-evaluation.
- Phase 2 Gate 2 (decode tok/s < 50% of 16k baseline): scope re-evaluation.
- 64k jetsam → moves into 128k follow-on spec.

If 32k + 64k both ship cleanly, scope the 128k follow-on spec (which needs banded precision + FP16 staging slot rotation, possibly compressed-domain attention via Metal — and that latter would break the ANE-only contract requiring explicit user approval).
