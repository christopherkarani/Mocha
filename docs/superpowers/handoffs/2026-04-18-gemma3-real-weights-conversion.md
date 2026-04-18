# Hand-off: Gemma 3 4B real-weights conversion

**Date:** 2026-04-18
**Status:** Pending external resources (HF weights ~8 GB, multi-hour conversion)
**Spec:** `Mocha/docs/superpowers/specs/2026-04-17-mocha-tq-gemma-32k-design.md`
**Plan:** `Mocha/docs/superpowers/plans/2026-04-17-gemma3-conversion-family.md`

## What's already done (Plan 8 Tasks 1-6)

All Python scaffolding for Gemma 3 conversion is in place and verified by tests that DO NOT require HF weights:

| File | Purpose | Test |
|---|---|---|
| `conversion/models/gemma3.py` | `Gemma3Config`, `Gemma3DecoderLayer`, `Gemma3Model` (loader + RoPE caches + weight name mapping) | `tests/test_gemma3_config.py` (5 assertions) |
| `conversion/models/gemma3_swa_chunks.py` | `_run_layer_gemma3`, `Gemma3SWAChunk`, `make_all_chunks` (decode chunks with per-pattern output streams) | `tests/test_gemma3_swa_chunks.py` (3 assertions) |
| `conversion/models/gemma3_prefill_chunks.py` | `_run_layer_prefill_gemma3`, `Gemma3PrefillChunk`, `Gemma3PrefillFinalChunk`, `make_all_prefill_chunks` (PREFILL_N=4096) | `tests/test_gemma3_prefill_chunks.py` (2 assertions) |
| `conversion/models/gemma3_manifest_builder.py` | Pure-Python `build_gemma3_manifest`, `build_gemma3_turbo_quant_config` | `tests/test_gemma3_manifest_emission.py` (4 assertions) |
| `conversion/tests/test_gemma3_dry_run_e2e.py` | Mock bundle directory + manifest emission + layer-coverage check | runs end-to-end |

All 14 Python assertions pass on Python 3 + torch 2.10.0.

## What needs the real weights

To produce a deployable `mocha-gemma3-4b-int4-ctx16384` bundle, you need:

1. **`google/gemma-3-4b-it` HuggingFace weights** — `huggingface-cli download google/gemma-3-4b-it` (or via `transformers.AutoModel.from_pretrained`). Download size ~8 GB.
2. **PyTorch 2.7.0** (or close) — `coremltools` is not yet tested on torch 2.10. The dry-run tests work on 2.10 because they don't trace into coremltools.
3. **A few hours** of M-series Mac time for chunk-by-chunk Core ML compilation (12 chunks: 6 decode + 6 prefill).
4. **`build_mocha_bundle.py` integration** — the conversion preset is partially scaffolded but the actual compile path is not yet written. See **Pending wiring** below.

## Pending wiring in `build_mocha_bundle.py`

Plan 8 Task 4 calls for adding a `--gemma3-4b-16k` preset that drives the real conversion. This requires:

```python
# conversion/build_mocha_bundle.py — sketch only

from models.gemma3 import Gemma3Model
from models.gemma3_swa_chunks import make_all_chunks
from models.gemma3_prefill_chunks import make_all_prefill_chunks, PREFILL_N
from models.gemma3_manifest_builder import build_gemma3_manifest


def build_gemma3_text_bundle(
    args: argparse.Namespace,
    model_path: str,
    output_dir: str,
    context_length: int = 16384,
) -> None:
    """Build a Mocha bundle for Gemma 3 4B at the requested context length."""
    # 1. Load the HF model (Gemma3Model.from_pretrained handles weight loading).
    model = Gemma3Model.from_pretrained(model_path, context_length=context_length)

    # 2. Decode chunks: trace each Gemma3SWAChunk to Core ML.
    decode_chunks = make_all_chunks(model)
    decode_artifacts = []
    for i, chunk in enumerate(decode_chunks):
        # Use the existing trace_to_coreml() helper from build_mocha_bundle.py
        # with the input/output shapes from the chunk's forward signature.
        artifact_name = f"chunk{i + 1}.mlmodelc"
        trace_chunk_to_coreml(chunk, output_dir, artifact_name, ...)
        decode_artifacts.append(artifact_name)

    # 3. Prefill chunks: same pattern with PREFILL_N inputs.
    prefill_chunks = make_all_prefill_chunks(model, prefill_n=PREFILL_N)
    prefill_artifacts = []
    for i, chunk in enumerate(prefill_chunks):
        artifact_name = f"prefill_chunk{i + 1}.mlmodelc"
        trace_prefill_chunk_to_coreml(chunk, output_dir, artifact_name, ...)
        prefill_artifacts.append(artifact_name)

    # 4. Manifest emission.
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=model.config,
        context_length=context_length,
        decode_artifacts=decode_artifacts,
        prefill_artifacts=prefill_artifacts,
        prefill_sequence_length=PREFILL_N,
    )
    with open(os.path.join(output_dir, "runtime_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


# In build_parser():
parser.add_argument("--gemma3-4b-16k", action="store_true", ...)

# In execute_request():
if args.gemma3_4b_16k:
    build_gemma3_text_bundle(args, model_path, output_dir, context_length=16384)
```

The `trace_chunk_to_coreml` and `trace_prefill_chunk_to_coreml` helpers should mirror the existing `trace_swa_chunk_to_coreml` for `gemma4_swa_chunks.py` (in the same `build_mocha_bundle.py` file). Differences for Gemma 3:

- Per-pattern output streams (`K_sliding_out`, `K_full_out` separate, NOT one stacked tensor).
- Per-chunk output count varies: chunk6 has 0 global layers → no `K_full_out` / `V_full_out` to bind.
- All RoPE inputs use the same `head_dim=256` shape (no fused-head 512 trick).

## Verification commands once the bundle is built

```bash
# 1. Validate the manifest + chunk shapes
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c release
.build/release/mocha-diagnostics ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello" 4

# 2. Capture an ANE baseline JSON (Plan 9 Task 3)
.build/release/mocha-benchmark \
    ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello." 8 5 \
    --json-out tasks/baselines/gemma3-4b-16k-fp16-baseline.json

# 3. Verify ANE preservation (≥95% per chunk per Plan 9 Gate 2)
python3 -c "
import json
d = json.load(open('tasks/baselines/gemma3-4b-16k-fp16-baseline.json'))
for a in d['placement']['artifacts']:
    if a.get('counts'):
        c = a['counts']
        pct = c['aneOps'] / max(c['aneOps']+c['gpuOps']+c['cpuOps'], 1) * 100
        print(f'  {a[\"label\"]}: {pct:.2f}%')
"
```

## Decision gate after the bundle ships (per spec §9 Phase 1 success criteria)

The 16k FP16 bundle ships when:
- ✅ `mocha-diagnostics` decodes correctly on iPhone 15 Pro Max
- ✅ Per-chunk ANE dispatch ≥ 95%
- ✅ Resident memory at warm decode ≤ 2.8 GB
- ✅ Decode tok/s warm ≥ 5
- ✅ Prompt matrix 6/6 (factual / narrative / math / creative / conversational / long-context)
- ✅ NIAH-12k passes
- ✅ Existing `gemma4-e2b` bundle's tests still pass (back-compat)
- ✅ ANE baseline JSON committed to `tasks/baselines/gemma3-4b-16k-fp16-baseline.json`

Failure of any gate → STOP and re-scope before proceeding to Phase 2 (TurboQuant).

## Then: Phase 2 (Plan 10)

Once Phase 1.4 ships the 16k FP16 bundle, Plan 10 layers TurboQuant on the 5 global-attention layers and ships `mocha-gemma3-4b-int4-ctx32768-tq` (32k primary) and `mocha-gemma3-4b-int4-ctx65536-tq` (64k stretch). The Swift-side TQ runtime work is described in `Mocha/docs/superpowers/plans/2026-04-17-surgical-turboquant-globals.md`. For the conversion side, use:

```python
from models.gemma3_manifest_builder import build_gemma3_turbo_quant_config

tq_cfg = build_gemma3_turbo_quant_config(model.config, key_bits=4, value_bits=4)
manifest = build_gemma3_manifest(
    ..., turbo_quant=tq_cfg
)
```

The skip set is auto-derived as the complement of `[5, 11, 17, 23, 29]` (i.e., all 29 sliding layers), so TurboQuant runs only on the 5 global-attention layers — exactly as Phase 2 requires.
