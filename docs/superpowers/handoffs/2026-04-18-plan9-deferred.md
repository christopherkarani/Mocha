# Hand-off: Plan 9 (Ship 16k FP16 Gemma 3 4B bundle) — deferred

**Date:** 2026-04-18
**Status:** All Plan 9 tasks require external resources not available in this session
**Plan:** `Mocha/docs/superpowers/plans/2026-04-17-ship-gemma3-4b-16k-fp16.md`

## Why Plan 9 cannot execute in this session

Every task in Plan 9 has a hard dependency on either HuggingFace weights or iPhone 15 Pro Max physical hardware:

| Task | Resource needed | Why this session can't do it |
|---|---|---|
| 1 — Build the bundle from HF weights | `google/gemma-3-4b-it` (~8 GB) + multi-hour conversion | No weights downloaded; conversion takes 12-24 hours overnight |
| 2 — `mocha-diagnostics` on macOS | Real bundle from Task 1 | Bundle doesn't exist yet |
| 3 — Capture ANE baseline JSON | Real bundle | same |
| 4 — 6-prompt quality matrix | Real bundle | same |
| 5 — NIAH-12k | Real bundle | same |
| 6 — iPhone 15 Pro Max hardware verification | Physical device + Xcode signing | No device access from this CLI session |
| 7 — Commit baseline JSON + tasks/todo.md update | Output of Tasks 3-6 | No outputs yet |
| 8 — Decision gate | Output of Task 7 | n/a |

## What's ready for Plan 9

Everything Plan 9 builds on top of is in place:

1. **Conversion family** (Plan 8): Python modules for Gemma 3 4B chunk decomposition + manifest emission. See `2026-04-18-gemma3-real-weights-conversion.md`.
2. **Generic chunked_swa driver** (Plan 7): `ChunkedModelSessionDriver` handles N-chunk topology bundles; gemma4-e2b legacy path preserved.
3. **Manifest schema + helpers** (Plans 2, 4): `head_dim`, `num_kv_heads`, `rope_dim`, `chunk_topology`, `hybrid_attention.full_attention_layers` all decode + validate.
4. **ANE diagnostics surfacing** (Plan 1): `--ane-baseline` + `--max-ane-drop-percent` flags ready to capture/gate.
5. **`build_mocha_bundle.py` integration sketch**: see `2026-04-18-gemma3-real-weights-conversion.md` for the missing CLI preset wiring.

## Execution checklist when resources are available

Per `Mocha/docs/superpowers/plans/2026-04-17-ship-gemma3-4b-16k-fp16.md`:

```bash
# Prerequisites (out-of-session)
huggingface-cli download google/gemma-3-4b-it
# Add the --gemma3-4b-16k preset to build_mocha_bundle.py per the Plan 8 hand-off

# Task 1: build (overnight)
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python3 build_mocha_bundle.py \
  --gemma3-4b-16k \
  --model-path <hf_path> \
  --output ./output/mocha-gemma3-4b-int4-ctx16384

python3 mocha_validate.py ./output/mocha-gemma3-4b-int4-ctx16384

# Task 2: macOS smoke test
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c release
.build/release/mocha-diagnostics ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello" 4

# STOP if any chunk's ANE dispatch < 95%

# Task 3: Capture baseline (5 rounds for stability)
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello." 8 5 \
  --json-out tasks/baselines/gemma3-4b-16k-fp16-baseline.json

# Verify tripwire passes against itself
.build/release/mocha-benchmark \
  ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello." 8 5 \
  --ane-baseline tasks/baselines/gemma3-4b-16k-fp16-baseline.json \
  --max-ane-drop-percent 2.0

# Task 4: 6-prompt matrix
for prompt in "What is the capital of France?" "Once upon a time" "What is 2 + 2?" \
              "Write a haiku about coding" "Hello, how are you?" \
              "Summarize the key features of the Swift programming language"; do
  .build/release/mocha-diagnostics \
    ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "$prompt" 32 \
    | grep -E "model=|generated_text="
done

# Task 5: NIAH-12k (needs harness — see plan §Task 5 for exact script)
# Task 6: iPhone 15 Pro Max — manual via MochaChat or custom test app
# Task 7: append Phase 1.4 review block to tasks/todo.md
# Task 8: decision gate — proceed to Plan 10 Tasks 7-9 (real bundle TQ verification)
```

## Plan 9 success criteria (per spec §9)

The 16k FP16 bundle ships when ALL of these pass:
- `swift test` green
- gemma4-e2b smoke test still passes (back-compat)
- `mocha-diagnostics` on iPhone 15 Pro Max → "Hello!" decodes correctly
- Per-chunk ANE dispatch ≥ 95%
- Resident memory at warm decode ≤ 2.8 GB
- Decode tok/s warm ≥ 5
- 6-prompt matrix coherent for all 6 categories
- NIAH-12k passes
- ANE baseline JSON committed

If any criterion fails: STOP and re-scope before Phase 2 (TurboQuant) execution.
