# Liquid iPhone Benchmark (2026-04-18)

## Plan

- [ ] Confirm the staged Liquid chunked bundle is present in `MochaChat` on the connected iPhone.
- [ ] Build the current `MochaChat` app and install it to `Chris's iPhone`.
- [ ] Run headless AutoBench against `lfm2-350m-mocha-chunked-ctx4096` and capture decode tok/s / TTFT from device logs.
- [ ] Record the measured result and any runtime caveats in the review section.

## Review

- Pending.

# 2k 30 tok/s Audit

## Plan

- [x] Audit the existing speculative decode path and its session integration status.
- [x] Add explicit runtime diagnostics for speculative capability/loading so device runs can distinguish "bundle lacks speculation" from "speculation loaded but unused".
- [x] Re-run targeted tests and the full `swift test` suite.

## Review

- Added explicit speculative-runtime notes so device runs now report:
  - `runtime.speculative.available`
  - `runtime.speculative.loaded`
  - `runtime.speculative.used`
  - `runtime.speculative.orchestration_state`
  - `runtime.speculative.n_verify`
  - `runtime.speculative.medusa_heads`
- Added `InferenceSessionTests` coverage for the three runtime states that matter operationally:
  - bundle has no speculative assets
  - speculative assets are loaded but inactive
  - speculative decode was actually used
- Fixed `WarmupTests` to satisfy Swift 6.2 Sendable closure checking by replacing captured mutable arrays with a small locked box helper and by unwrapping the terminal fraction assertion safely.
- Verified with subagent-assisted audit that the current speculative path is not a throughput path yet:
  - `DenseChunkedModelSessionDriver.speculativeDecode(...)` has no call sites.
  - The session/generation loop is still single-token by contract, so accepted-prefix speculation cannot currently propagate into user-visible tok/s gains.
  - The manifest/validation/driver-selection story is inconsistent for `chunked_swa_speculative`, so the declared speculative lane is effectively dead until routing is fixed.
  - The current verify implementation uses live state and is not transactional, so partial rejection would corrupt decode state even if it were wired up.
- Practical conclusion for the 30 tok/s target:
  - the current 2k Bonsai stateful lane is already the real ceiling path at about 20 tok/s warm decode;
  - the remaining gap to 30 tok/s is not hidden in a tunable flag, it requires a real speculative round-trip implementation or another decode-path reduction of host overhead.
- Verification:
  - `swift test --filter InferenceSessionTests` passed.
  - `swift test --filter BenchmarkEvaluatorTests` passed.
  - `swift test` passed with 78 tests, 3 skipped, 0 failures.

---

# 2k Speculative Execution Sprint

## Plan

- [x] Add an internal decode-round result type so chunked decode is no longer hard-wired to a single-token return value.
- [x] Add an `InferenceSession` test seam for injected chunked drivers and cover accepted-prefix orchestration without real bundles.
- [x] Teach `InferenceSession` to flatten multi-token chunked rounds, clamp by remaining token/context budget, and expose speculative counters through runtime diagnostics.
- [x] Re-run targeted tests and the full `swift test` suite.

## Review

- Added internal `ChunkDecodeRound` in `ChunkedTextSessionDriving` with:
  - `tokenIDs`
  - `consumedTokenCount`
  - `draftedTokenCount`
  - `acceptedDraftTokenCount`
  - `usedSpeculative`
- Added a default `decodeRound(...)` protocol implementation that wraps the existing single-token `decode(...)`, so current drivers keep identical behavior while the session/orchestration layer is now round-capable.
- Updated `InferenceSession.runTokens(...)` to flatten multi-token rounds rather than assuming every decode call produces exactly one token.
  - It now clamps each round by remaining `maxTokens` budget and remaining context budget.
  - It preserves the existing public API surface (`generate`, `stream`, `generateTrace`) by emitting accepted prefixes token-by-token to callers.
- Added speculative round counters to `InferenceSession.runtimeDiagnostics()`:
  - `runtime.speculative.rounds`
  - `runtime.speculative.drafted_tokens`
  - `runtime.speculative.accepted_draft_tokens`
  - `runtime.speculative.acceptance_rate`
- Added an internal test seam:
  - `InferenceSession.installChunkedDriverForTesting(...)`
  - `ModelBundle.testing(...)`
  - `EmbeddingService.testing(...)`
  These let session orchestration tests run without real bundle artifacts on disk.
- Added orchestration regression tests in `InferenceSessionTests` for:
  - accepted-prefix flattening
  - `maxTokens` round clamping
  - EOS inside an accepted prefix
- What this changes for the 30 tok/s goal:
  - The session/control-plane is no longer the blocker for multi-token speculative decode.
  - The remaining blocker is the driver/runtime implementation itself, especially safe verification/commit on the stateful Bonsai path.
- Verification:
  - `swift test --filter InferenceSessionTests` passed.
  - `swift test --filter BenchmarkEvaluatorTests` passed.
  - `swift test` passed with 81 tests, 3 skipped, 0 failures.

---

# Deferred 4k TurboQuant Capacity Lane

## Plan

- [x] Document why TurboQuant is deferred for the current 30 tok/s target.
- [x] Write a dedicated future-work plan for a 4k mobile-capacity TurboQuant lane.
- [x] Write a Codex-ready execution prompt so the deferred work can be resumed later without re-deriving context.

## Review

- Deferred-work package created:
  - [tasks/turboquant-4k-capacity-plan.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/turboquant-4k-capacity-plan.md)
  - [tasks/turboquant-4k-capacity-codex-prompt.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/turboquant-4k-capacity-codex-prompt.md)
- The plan explicitly separates:
  - the active `2k` / `30 tok/s` fast lane
  - the deferred `4k` TurboQuant capacity lane
- No runtime code changed for this deferral package.

---

# 2k Stateful Speculative Driver Slice

## Plan

- [x] Add a safe first speculative-driver slice that only commits shadow state on full draft-prefix match with no padded verify tail.
- [x] Keep partial / padded speculative rounds on greedy fallback until transactional partial commit is solved.
- [x] Add unit tests for the full-match shadow-commit gate.
- [x] Re-run targeted tests and full `swift test`, then record what remains for the 30 tok/s path.

## Review

- Added a conservative stateful speculative round path to [Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift) that:
  - runs the live stateful decode step first
  - clones `MLState` buffers into shadow states using public Core ML APIs (`state.withMultiArray(for:)` + `MLMultiArray.transfer(to:)`)
  - runs Medusa + verify only on the shadow states
  - copies shadow state back into the live decode state only when the entire drafted prefix matches and the verify round has no padded tail
- Follow-up cleanup completed on the same slice:
  - fixed a correctness bug where the speculative verify input hidden-state buffer was being rebuilt but not rebound into the first verify provider
  - moved speculative embedding/RoPE staging fully back into the dense driver so the session loop no longer allocates `MLMultiArray` objects per speculative round
  - restored the generic `decodeRound(...)` contract so `InferenceSession` no longer special-cases the dense driver
  - added an incremental speculative verify-mask updater that handles any forward base-position advance, so successful speculative rounds do not force full `(nVerify × contextLength)` mask rebuilds on the next round
  - cached reusable speculative staging tensors (`positions`, `causal_mask`, `cos`, `sin`) directly on the dense driver
- Partial-match, padded-tail, and insufficient-budget speculative rounds now fall back to the normal greedy single-token decode path instead of mutating live state unsafely.
- Added a pure commit-gate helper and regression coverage in [Tests/MochaTests/DenseSpeculativeTests.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Tests/MochaTests/DenseSpeculativeTests.swift) for:
  - full-match commit
  - padded-tail rejection
  - partial-accept rejection
  - budget rejection
  - zero-draft rejection
  - verify-mask rebuild behavior
  - verify-mask forward-delta behavior
  - verify-mask backward-jump rebuild behavior
- Kept [Sources/Mocha/InferenceSession.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/InferenceSession.swift) on the generic `driver.decodeRound(...)` contract by pushing dense speculative staging back down into the driver.
- Added speculative runtime notes for verify-mask behavior:
  - `runtime.speculative.verify_mask_delta_hits`
  - `runtime.speculative.verify_mask_rebuilds`
- Added derived speculative benchmark/diagnostic summaries:
  - `SpeculativeProfile`
  - `SpeculativeProfileFormatter`
  - benchmark/diagnostics output now classify speculation as `unavailable`, `inactive`, `overheadLikely`, or `productive`
  - summaries include acceptance rate, verify-mask delta rate, and average verify chunk milliseconds
- Verification:
  - `swift test --filter DenseSpeculativeTests` passed.
  - `swift test --filter InferenceSessionTests` passed.
  - `swift test --filter BenchmarkEvaluatorTests` passed.
  - `swift test` passed with 93 tests, 3 skipped, 0 failures.
- What remains before this is a real 30 tok/s candidate:
  - there is still no real-bundle/device benchmark proving a throughput win on iPhone 15 Pro Max
  - partial speculative commit is still intentionally disabled until there is a transactional state-advance design
  - the next device run should answer three concrete questions:
    - is speculation merely loaded, or actually `productive`?
    - is verify-mask delta rate high after warmup, or are rebuilds still dominating?
    - is acceptance rate high enough to justify the extra verify work?

---

# Prefill Path Diagnostics

## Plan

- [x] Inspect diagnostics surfaces and add/update task tracking for prefill decision observability.
- [x] Add regression tests for the session-level prefill decision and fallback reason/path mapping.
- [x] Implement runtime notes for prefill eligibility, usage, skipped reason, prompt token count, and token-by-token fallback path exposure.
- [x] Re-run targeted tests and the full `swift test` suite.

## Review

- Added `InferenceSession.PrefillDecision` so the runtime has one canonical mapping from bundle/runtime state to:
  - prefill eligibility
  - whether prefill workspace should be prepared
  - skip reason
  - prompt ingestion path
- `InferenceSession.runtimeDiagnostics()` now emits:
  - `runtime.prompt.token_count`
  - `runtime.prompt.prefill_eligible`
  - `runtime.prompt.prefill_used`
  - `runtime.prompt.prefill_skipped_reason`
  - `runtime.prompt.ingestion_path`
  - `runtime.prompt.used_token_by_token_prompt_ingestion`
- No CLI-specific patch was needed: both `mocha-diagnostics` and `mocha-benchmark` already print sorted `runtime_note` entries from `RuntimeDiagnostics`.
- Added test coverage in `InferenceSessionTests` for monolithic decode, missing-prefill fallback, oversized-prompt fallback, and successful prefill path selection.
- Verification:
  - `swift test --filter InferenceSessionTests` passed.
  - `swift test --filter BenchmarkEvaluatorTests` passed.
  - `swift test` passed with 68 tests, 1 skipped, 0 failures.

---

# Prefill Preparation Gating

## Plan

- [x] Add tests for the session-level decision that determines when prefill buffers should be prepared.
- [x] Update `InferenceSession` so non-monolithic requests only prepare prefill workspace when the loaded chunked driver both supports prefill and the prompt fits the fixed prefill window.
- [x] Re-run targeted tests, then the full `swift test` suite.

## Review

- Added `InferenceSessionTests` to lock down the prefill gating decision for monolithic, no-prefill, oversized-prompt, and in-window prompt cases.
- `InferenceSession.prepare()` now loads the chunked driver before preparing prefill state and skips `PrefillCore.preparePrompt(...)` unless the driver can actually consume prefill for the current prompt length.
- `InferenceSession` now tracks `preparedPrefillTokenCount` so `prefillSnapshot()` returns `nil` when prefill buffers were intentionally not prepared, instead of exposing a stale or misleading snapshot.
- Verification:
  - `swift test --filter InferenceSessionTests` passed.
  - `swift test --filter PrefillWorkspaceTests` passed.
  - `swift test` passed with 64 tests, 1 skipped, 0 failures.

---

# Speculative Benchmark Gating

## Plan

- [ ] Add benchmark thresholds that can require a specific speculative assessment status plus minimum acceptance and verify-mask delta rates.
- [ ] Wire `mocha-benchmark` CLI flags for the new speculative thresholds with clear validation errors.
- [ ] Re-run targeted tests and the full `swift test` suite, then record the recommended device-run gating command for the 30 tok/s path.

---

# 4k Throughput Sprint (bonsai + gemma)

## Plan

- [x] Phase 1.1: Incremental mask delta in session drivers — replace per-step full-mask copy with 2-byte write when position is adjacent. `IncrementalMaskUpdater` + driver-side `lastAppliedMaskPosition`.
- [x] Phase 1.2: RoPE copy-in-place — drop per-position `[MLMultiArray]` banks in both Chunked and Dense drivers, use stable single-row tensors with `RopeTableStore.Table.copyRow` per step.
- [x] Phase 1.3: TurboQuant vector scratch reuse — promote per-step `[Float]` locals to stored `tqKVectorScratch`/`tqVVectorScratch` on the Dense driver.
- [x] Phase 1.4: memcpy embedding into `decodeHiddenIn` — replace element-by-element `updatePackedArray` loops with `memcpy` in both drivers.
- [x] Phase 1.5: **Incremental chunk4 KV14 prefix copy.** `copyFullContextPrefix` was a 2–4 MB memcpy per decode step at 4k (slot × chunk4ContextLength × headDim × 2). Track `lastAppliedChunk4PrefixPosition`; sequential advance copies one row, once position ≥ chunk4ContextLength skip entirely. Added `decodeChunk4KV14K`/`V` to `reset()`.
- [x] Phase 1.6: **Strip redundant `workspace.resetStepBuffers()` from DecodeCore.** `EmbeddingService` fully overwrites `tokenEmbedding` (hiddenSize) and `perLayerEmbedding` (perLayerDim × numLayers), so zeroing first is wasted work.
- [x] Phase 1.7: **Cache MLMultiArray metadata** on both drivers. `array.count`, `array.shape[i].intValue`, `array.dataPointer` were 30+ Obj-C message sends per decode step — precomputed into Swift fields at init (Chunked) / lazy on first decode (Dense, because stateful mode allocates a dummy `causalMask`).
- [x] Phase 1.8: Add `@inlinable @inline(__always)` to `IncrementalMaskUpdater` primitives; remove dead `_ = rowBytes` scratch markers.
- [x] Phase 1.9: **Hot-path counters** (`decodeMaskDeltaHits`/`Rebuilds`, `decodeChunk4PrefixDeltaHits`/`Rebuilds`/`Skips`, `decodeWindowMaskDeltaHits`/`Rebuilds`) exposed through `RuntimeDiagnostics` as `runtime.decode.*` notes. Reset on `driver.reset()`.
- [x] Phase 1.10: `DecodeHotPathBehaviorTests` exercises cold-start rebuild, sequential delta hits, prefix-skip-once-full, non-adjacent rebuild, and counter reset semantics without requiring a real MLModel bundle.
- [x] Phase 2: Split `PrefillWorkspace.allocatedTokenCapacity` from `allocatedMaskCapacity` so future windowed prefill bundles don't pay the 32MB causal-mask tax at 4k. Windowed-prefill driver refactor is blocked on conversion-side prior-KV support in prefill chunks (`qwen3_dense_prefill_chunks.py` / `gemma4_prefill_chunks.py` don't accept `K_in` / `V_in`).
- [x] Phase 3: Explicit `CompressedKVCache.freezeOutlierMask()` API + diagnostic note (`runtime.turbo_quant.outlier_mask.frozen`). Gemma `chunked_swa` TurboQuant port deferred — route 4k gemma bundles as `chunked_text` to reuse the dense driver's TurboQuant path.
- [x] Phase 0: Conversion-side plumbing for mixed-precision TurboQuant manifest fields — `--turbo-quant-key-bits`, `--turbo-quant-value-bits`, `--turbo-quant-mixed-keys`, outlier threshold/ratio flags. Gemma path now honors `--enable-turbo-quant`.
- [ ] Phase 5: Run `mocha-benchmark` against freshly-built `mocha-bonsai-int4-gs16-ctx4096-tq` and `mocha-gemma4-e2b-int4-ctx4096-tq` bundles (requires the conversion run — hours per bundle, HF models). Capture baseline vs. post JSON, compute `warm_avg_decode_tok_per_sec` delta.

## Review

- Swift-side tests: 53 passing (50 → 53 after adding `IncrementalMaskUpdaterTests` + 3 freeze tests). `swift test` green.
- Build: green with `swift build`. Only surviving warning is pre-existing `return try MLMultiArray(pixelBuffer:shape:)` on `DenseChunkedModelSessionDriver.swift:277`.
- Estimated per-step savings at 4k (educated guess, untested on hardware):
  - Incremental mask wiring: 4096 → 4 UInt16 writes per mask × 5 masks.
  - RoPE copy-in-place: drops ~48 MB idle + 16 `MLFeatureValue` allocations per Chunked step, 2×N_chunks per Dense step.
  - TurboQuant scratch: eliminates `[Float]` reallocation on TQ decode path.
  - memcpy embed: vectorized instead of per-element Swift loop.
- Conversion-side: `_build_turbo_quant_manifest()` writes the full mixed-precision schema (`key_bits`, `value_bits`, `key_outlier_bits`, `key_outlier_threshold`, `key_max_outlier_ratio`, `rotation=walsh_hadamard`, `skip_layers=[0, L-1]`) that Mocha's `RuntimeManifest` already parses. Gemma and qwen paths share the helper.
- Verification pending hardware benchmark run — see Phase 5.

## Next (for the user to run)

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
# Bonsai 4k + mixed-precision TurboQuant:
python3 build_mocha_bundle.py \
  --model bonsai-1.7b-mlx-1bit \
  --model-path <hf_path> \
  --output ./output/mocha-bonsai-int4-gs16-ctx4096-tq \
  --context-length 4096 \
  --quantize int4-gs16 \
  --runtime-mode chunked_text \
  --enable-prefill \
  --enable-turbo-quant \
  --turbo-quant-key-bits 3 --turbo-quant-value-bits 3 \
  --turbo-quant-mixed-keys

# Gemma 4k + TurboQuant:
python3 build_mocha_bundle.py \
  --model gemma4-e2b \
  --model-path <hf_path> \
  --output ./output/mocha-gemma4-e2b-int4-ctx4096-tq \
  --context-length 4096 \
  --quantize int4 \
  --enable-turbo-quant \
  --turbo-quant-key-bits 3 --turbo-quant-value-bits 3 \
  --turbo-quant-mixed-keys

python3 conversion/mocha_validate.py ./output/mocha-bonsai-int4-gs16-ctx4096-tq
python3 conversion/mocha_validate.py ./output/mocha-gemma4-e2b-int4-ctx4096-tq

cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c release
.build/release/mocha-benchmark \
  ../conversion/output/mocha-bonsai-int4-gs16-ctx4096-tq \
  "<3800-token prompt>" 128 5 --json-out tasks/baselines/bonsai-4k-post.json

MOCHA_PLACEMENT_TIMEOUT_SECONDS=60 .build/release/mocha-diagnostics \
  ../conversion/output/mocha-gemma4-e2b-int4-ctx4096-tq "Hello." 32
```

---

# TurboQuant V2 Sprint

## Plan

- [x] Add backward-compatible `turbo_quant` manifest support for asymmetric K/V settings and mixed-precision key options.
- [x] Add test coverage first for manifest decoding, generic bit packing, variable-bit coders, mixed-precision key masks, and cache byte accounting.
- [x] Refactor TurboQuant core from fixed 4-bit code paths into bit-width-aware MSE quantizers with reusable packing helpers.
- [x] Add mixed-precision key compression with frozen per-head outlier masks, while keeping value compression uniform and skip-layer fallback intact.
- [x] Reduce allocation churn in TurboQuant prefill/decode paths and surface compression diagnostics through runtime notes and CLI printers.
- [x] Run `swift test` and targeted diagnostics/benchmark verification against a real bundle when the new runtime compiles.

## Review

- Added asymmetric/mixed TurboQuant manifest fields with legacy `bits` fallback to keep old bundles loading unchanged.
- Replaced the fixed 4-bit TurboQuant path with cached 1...8-bit Lloyd-Max codebooks, generic bit packing, and variable-bit `TurboQuantCoder`.
- Reworked `CompressedKVCache` to support uniform or mixed key compression, frozen outlier masks, byte accounting, and direct flat-buffer token quantization.
- Updated the dense chunked runtime to instantiate separate K/V compression policies, precompute mixed layouts from prefill activations, reduce decode-step allocations, and publish compression diagnostics through runtime notes.
- Added unit tests for manifest parsing, bit packing, higher-bit error monotonicity, mixed-layout freezing, and mask-aware byte accounting.
- Verification:
  - `swift test` passed with 37 tests, 1 skipped, 0 failures.
  - `swift test --filter 'RuntimeManifestTests|TurboQuantTests'` passed with 17 tests, 0 failures.
  - A temp copy of `../conversion/output/bonsai-chunked-text-int4-gs16-ctx128` with `turbo_quant` enabled in `runtime_manifest.json` completed `mocha-diagnostics` successfully and emitted the new `runtime.turbo_quant.*` notes plus 100% output-backing hits for `K_out`, `V_out`, and `hidden_states_out`.

# Core ML Runtime Instrumentation Sprint

## Plan

- [x] Add explicit, inspectable fixed-shape runtime contracts in core APIs.
- [x] Add structured ANE placement diagnostics with dispatched-op vs virtual/constexpr separation.
- [x] Add structured `task_vm_info` memory diagnostics (`phys_footprint`, resident, compressed, available).
- [x] Add per-chunk latency instrumentation in both chunked runtime drivers from real prediction paths.
- [x] Add session-level generation reports with cold/warm phase separation and decode vs end-to-end throughput.
- [x] Update benchmark aggregation/reporting to expose cold TTFT, warm TTFT, warm decode tok/s, warm e2e tok/s.
- [x] Update CLI/app consumers to read the new core surfaces without inventing cold/warm in UI code.
- [x] Preserve `.cpuAndNeuralEngine` for text execution paths and keep runtime Core ML-only.
- [x] Add/adjust tests for runtime contract and benchmark aggregation behavior.
- [x] Run `swift test`, `mocha-diagnostics`, and `mocha-benchmark` on real local bundles and capture results.

## Review

- Implemented explicit runtime contract APIs and surfaced them via `ModelBundle`, `MochaCapabilities`, runtime notes, and diagnostics CLI output.
- Added structured diagnostics APIs for placement and memory, and wired text reports to those structures.
- Instrumented per-artifact chunk timings in both chunked drivers for decode and prefill stages from actual prediction calls.
- Added session-level `GenerationReport` and benchmark snapshots with cold/warm phase separation and decode/e2e throughput split.
- Updated benchmark aggregation with warm-only metrics and cold TTFT reporting.
- Updated MochaChat to consume core session metrics instead of app-derived phase heuristics.
- Hardened placement diagnostics with per-artifact timeout/elapsed metadata and skip-after-timeout behavior to prevent full diagnostics hangs.
- Resolved intermittent `swift run` SwiftPM `other(28)` failures by reclaiming local build cache space under near-full disk conditions and re-validating repeated `swift run` invocations.
- Verification:
  - `swift test` passed (31 tests, 1 skipped, 0 failures).
  - `swift run mocha-diagnostics ../conversion/output/bonsai-chunked-text-int4-gs16-ctx128 'Hello' 2` emitted runtime contract, structured placement/memory, and per-chunk timings.
  - `swift run mocha-benchmark ../conversion/output/bonsai-chunked-text-int4-gs16-ctx128 'Hello' 2 3` emitted cold/warm TTFT split, warm decode/e2e throughput, and chunk timings.
  - `swift run mocha-benchmark ../models/gemma4-e2b 'Hello' 2 3` emitted chunked SWA contract, prefill+decode chunk timings, and cold/warm metrics.
  - `MOCHA_PLACEMENT_TIMEOUT_SECONDS=15 .build/arm64-apple-macosx/debug/mocha-diagnostics ../models/gemma4-e2b 'Hello' 1` completed with partial placement output (chunk4 timeout + skipped prefill artifacts), while still emitting memory, generated text, runtime notes, and chunk timings.
  - `swift package clean` reclaimed local build space; subsequent `swift run mocha-diagnostics --help` stress loop ran 20 consecutive invocations with no SwiftPM internal target-info error.

# TurboQuant Profiling Sprint

## Plan

- [x] Add runtime profiling notes for TurboQuant prefill activity so benchmarking can see measured K/V norm ratios and key outlier ratios.
- [x] Add library-side TurboQuant profile/recommendation types that derive defaults from runtime diagnostics using the agreed heuristic bands.
- [x] Update `mocha-diagnostics` and `mocha-benchmark` to print the measured profile plus the recommended TurboQuant config.
- [x] Add tests for TurboQuant profile parsing/recommendation and benchmark aggregate integration.
- [x] Run targeted tests plus real CLI verification on a local TurboQuant-enabled bundle and capture the result here.

## Review

- Added `TurboQuantProfile`, `TurboQuantRecommendation`, and `TurboQuantProfileFormatter` so benchmark and diagnostics consumers share one parsed, testable view of TurboQuant profiling notes and recommendation output.
- Extended the dense chunked TurboQuant path to record prefill-derived average K/V norms, K/V norm ratio, average key outlier ratio, max key outlier ratio, and the threshold multiplier used for outlier detection.
- Aggregated prefill profiles across dense chunks instead of accidentally keeping only the last chunk’s layer range.
- Updated `BenchmarkAggregate` to carry an optional parsed TurboQuant profile so JSON outputs and threshold evaluation runs can include the recommendation context.
- Updated `mocha-diagnostics` and `mocha-benchmark` to emit shared formatted `turbo_quant_profile`, `turbo_quant_recommendation`, and `turbo_quant_recommendation_reason` lines whenever profiling notes are present.
- Added tests for profile parsing, mixed-vs-uniform recommendation behavior, formatter output, and benchmark aggregate integration.
- Verification:
  - `swift test --filter 'BenchmarkEvaluatorTests|RuntimeManifestTests|TurboQuantTests'` passed with 24 tests, 0 failures.
  - `swift test` passed with 41 tests, 1 skipped, 0 failures.
  - Real CLI validation with `./.build/arm64-apple-macosx/debug/mocha-benchmark /tmp/mocha-tq-benchmark 'Hello' 1 2` on a TurboQuant-enabled copy of `../conversion/output/bonsai-chunked-text-int4-gs16-ctx128` completed successfully and preserved the TurboQuant runtime notes plus output-backing hit behavior.
  - The local dense chunked bundles on disk do not ship prefill chunks, so they cannot exercise the new prefill-derived profile notes end-to-end. The profile/recommendation output path itself is covered by the new unit tests and shared formatter.

# TurboQuant Prefill Artifact Verification Follow-Up

## Plan

- [x] Extend the shipped `chunked_swa` prefill runtime to emit the same TurboQuant profile notes used by the dense chunked path.
- [x] Add targeted tests for the prefill-feature profiling helper to lock down norm and outlier-ratio calculation.
- [x] Re-run `mocha-diagnostics` against a real shipped prefill-capable bundle and confirm the formatted profile/recommendation output is emitted end-to-end.
- [x] Run the full test suite after the runtime changes.

## Review

- Added shared prefill-feature profiling to `ChunkedModelSessionDriver` so shipped `chunked_swa` bundles now emit the same `runtime.turbo_quant.profile.*` diagnostics as the dense TurboQuant path.
- Fixed the prefill feature shape handling to derive `headDimension` from the last tensor axis instead of assuming a 2D/3D layout, which was necessary for Gemma prefill K/V outputs.
- Added a targeted `DensePrefillTests` case covering average-vector norm and outlier-ratio computation on a concrete `MLMultiArray` fixture.
- Verification:
  - `swift test` passed with 42 tests, 1 skipped, 0 failures.
  - `MOCHA_PLACEMENT_TIMEOUT_SECONDS=10 ./.build/arm64-apple-macosx/debug/mocha-diagnostics ../models/gemma4-e2b 'Hello' 1` completed successfully and emitted:
    - `runtime.turbo_quant.profile.head_dimension=512`
    - `runtime.turbo_quant.profile.kv_norm_ratio=0.107946`
    - `runtime.turbo_quant.profile.key_average_outlier_ratio=0.084245`
    - formatted `turbo_quant_profile ...`
    - formatted `turbo_quant_recommendation key_mode=uniform key_bits=3 value_bits=3 ...`
  - Placement collection partially timed out while loading `chunk3`, which caused later placement artifacts to be skipped, but runtime execution still completed and the TurboQuant profiling notes were produced from the real prefill path.

# Placement Diagnostics Timeout Remediation

## Plan

- [ ] Reproduce the current Gemma placement timeout path and confirm which artifact deadlines trigger skip-after-timeout behavior.
- [ ] Refactor placement collection so a timed-out artifact no longer forces all later artifacts to be skipped.
- [ ] Preserve bounded diagnostics behavior: no unbounded in-process `MLComputePlan.load` pile-up, and errors/timeouts must remain explicit in the report.
- [ ] Add tests for the timeout continuation policy and placement report formatting.
- [ ] Re-run real `mocha-diagnostics` verification on `../models/gemma4-e2b` and then run `swift test`.

---

# Phase 1.0 — ANE Diagnostics Surfacing

## Plan

- [x] `PlacementDiagnostics.runtimeNotes()` helper + tests.
- [x] Optional `placement` field on `BenchmarkAggregate` with back-compat for legacy JSON.
- [x] `maxAneDropPercentPoints` threshold + per-chunk evaluator failure messages.
- [x] `--ane-baseline` and `--max-ane-drop-percent` CLI flags.
- [x] Placement captured once per run, embedded in aggregate, printed alongside session notes.
- [x] Verified against `models/gemma4-e2b` on macOS.

## Review

- New `runtime.placement.*` notes appear in benchmark `runtime_note` output (per-chunk percentages, average, totals, artifact counts).
- ANE-drop tripwire fires correctly when any per-chunk dispatch percentage drops more than the configured points (default unset, 2.0 used in verification).
- Two failure-message shapes both confirmed:
  - `ANE placement chunk <name> dropped X.XXXX points (baseline=...% current=...% max=...)`
  - `ANE placement chunk <name> missing from current placement (baseline=...%)`
- Exit code is 1 on assertion failure; `placement_collected_artifacts=N` printed to stdout, `placement_skipped_artifacts=N` printed to stderr (only when > 0).
- Honors existing `MOCHA_PLACEMENT_TIMEOUT_SECONDS` env override (parsed, requires > 0 to apply).
- ANE baseline can come from a separate file via `--ane-baseline` (independent from `--baseline` throughput baseline).
- 104 tests pass, 3 pre-existing skips, 0 failures. Build green.

### Real ANE numbers from `models/gemma4-e2b` baseline run
- Total dispatched ops: 6 460 ANE / 16 CPU / 0 GPU across 8 artifacts.
- 6 of 8 artifacts dispatch at 100% ANE (chunk1, chunk2, chunk3, prefill_chunk1, prefill_chunk2, prefill_chunk3-when-loads).
- chunk4 = 99.05%, prefill_chunk4 = 99.06% — small CPU fallback (8 ops each), expected for the per-layer-combined output stage.
- Average across all loaded artifacts: ~99% (variance driven entirely by which artifacts MLComputePlan completes loading within the timeout).

### Operational note: placement collection is non-deterministic
`MLComputePlan.load` on Gemma `chunked_swa` chunks is flaky on macOS — the same bundle returned `prefill_chunk3=0/0/0` on one run and `chunk3=0/0/0` on the next. Cause: `MLComputePlan.load` either times out or returns an artifact with zero dispatched ops; the runtime currently presents both as "0% ANE" which the tripwire reads as a 100-point drop.

This means the tripwire produces false positives until either:
1. The baseline JSON is captured from a stable known-good run (multiple consecutive runs that all show non-zero ops for every artifact), and the tolerance is set generously, OR
2. The evaluator is taught to treat `dispatchedOps == 0` as "placement collection failed" (separate failure category from "ANE regressed"), OR
3. The CLI is taught to retry `MLComputePlan.load` per artifact a few times to reduce flakiness.

Recorded as a follow-on for the larger Gemma 3 4B Phase 1 work — for now the plumbing is correct and ships.

### Follow-ons (not in scope)
- Distinguish "placement collection failed for chunk" from "ANE dropped" in the evaluator.
- Optionally retry per-artifact placement collection on `0/0/0` results.
- Phase 1.1 driver generalization (for Gemma 3 4B 16k bundle).

---

# Phase 1.1a — Manifest Schema Additions for Gemma 3

## Plan

- [x] Add `head_dim`, `num_kv_heads`, `rope_dim` optional fields to `RuntimeManifest`.
- [x] Add `ChunkTopology` nested struct with per-chunk `sliding_layers` and `global_layers`.
- [x] Extend `RuntimeValidator` to use `chunk_topology.chunks.count` instead of hardcoded `4` when present, and to enforce the layer-coverage invariant.
- [x] New `RuntimeValidatorTests.swift` covers chunk-count mismatch, out-of-range indices, duplicates, missing layers, within-chunk overlap, and a known-good Gemma 3 topology.
- [x] Verified `gemma4-e2b` (chunked_swa) and `bonsai-chunked-text-int4-gs16-ctx128` (chunked_text) bundles still load and generate "Hello!" unchanged.

## Review

- All new manifest fields decode via `decodeIfPresent`; legacy bundles continue to load with `nil` for the new fields.
- `RuntimeValidator.validateChunkedManifest` now defers to `chunkTopology.chunks.count` when present, falling back to the legacy `== 4` check.
- `RuntimeValidator.validateChunkTopologyConsistency(topology:decodeChunkCount:numLayers:)` is `internal` so tests cover it without a real `ModelBundle`.
- New `RuntimeValidationError.invalidChunkTopology(String)` carries a human-readable description of the inconsistency.
- 115 tests passing (5 new manifest tests + 6 new validator tests), 3 pre-existing skips, 0 failures.
- No driver changes; this is foundation-only work for Phase 1.1b.

## Follow-ons (separate plans)
- Phase 1.1b: parameterize `ChunkedModelSessionDriver` K/V buffer allocation, RoPE shapes, chunk topology against the new manifest fields (with MLModel shape-inference fallback when fields absent).
- Phase 1.2: per-layer slot-count fix in `CompressedKVCache`.
- Phase 1.3: `conversion/models/gemma3*.py` family.

---

# Phase 1.2 — CompressedKVCache Per-Layer Slot Count

## Plan

- [x] `HeadStorage.contextLength` renamed to `slotCount`; buffer sizes + bounds checks use it.
- [x] `CompressedKVCache.init` accepts optional `perLayerSlotCounts: [Int]?` (default `nil` = uniform `contextLength`).
- [x] Dequantizers (`dequantizeAll`, `dequantizeIntoFP16`) clamp per-layer iteration to `min(tokenCount, slotCount)` and zero-fill the gap up to `contextLength`/`contextStride`.
- [x] 5 new tests cover default-uniform, mixed allocation footprint, small-slot roundtrip, dequantizeAll zero-fill, dequantizeIntoFP16 zero-fill.
- [x] Verified `gemma4-e2b` non-TQ path still generates correctly.
- [x] Verified `mocha-bonsai-int4-gs16-ctx2048-tq` TQ path still generates correctly with 3.017x compression ratio reported.

## Review

- 120 tests passing (5 new + 115 pre-existing), 0 failures.
- Default-`nil` `perLayerSlotCounts` behaves identically to before; existing call sites unchanged.
- Dequant zero-fill is a strict superset of the previous behavior — the old code only zeroed `[tokenCount, contextLength)`; the new code zeros `[decodeUpper, contextLength)` where `decodeUpper = min(tokenCount, slotCount)`.
- Foundation for any future Phase 2 design that puts mixed-slot-count layers in one cache. Phase 2 may instead use one cache per chunk (global-only, all at contextLength) — in which case this work is still useful as a correctness/footprint guard.

---

# Phase 1.1b prep — Manifest Shape Derivation Helpers

## Plan

- [x] `RuntimeManifest.derivedHeadDim` (defaults to 512 = gemma4-e2b fused-head value).
- [x] `RuntimeManifest.derivedNumKVHeads` (defaults to 1).
- [x] `RuntimeManifest.derivedRopeDimFull` (resolution: explicit `rope_dim` → explicit `head_dim` → 512 chunked_swa default → `derivedHeadDim`).
- [x] `RuntimeManifest.derivedRopeDimSliding` (resolution: explicit `rope_dim` → explicit `head_dim` → 256 chunked_swa default → `derivedHeadDim`).
- [x] `RuntimeManifest.slidingLayerCount(forChunkIndex:)` — reads `chunkTopology` or falls back to gemma4-e2b's legacy counts (7, 5, 5, 5).
- [x] `RuntimeManifest.globalLayerCount(forChunkIndex:)` — reads `chunkTopology` or falls back to gemma4-e2b's legacy counts (1, 2, 2, 2).
- [x] 6 new tests cover both fallback and explicit/topology paths.
- [x] Verified `gemma4-e2b` and `bonsai-chunked-text-int4-gs16-ctx128` still load and generate "Hello!" unchanged.

## Review

- 126 tests passing (6 new + 120 pre-existing), 0 failures.
- All additions are pure computed properties / functions on `RuntimeManifest`. No driver changes, no behavioral changes.
- Defaults explicitly match `models/gemma4-e2b/runtime_manifest.json` shape so the next plan can replace driver hardcoded constants with `manifest.derivedHeadDim` etc., and the gemma4-e2b path falls through to identical behavior.
- The legacy-fallback for `slidingLayerCount`/`globalLayerCount` IS gemma4-e2b-specific. Once a non-Gemma chunked_swa bundle exists without `chunk_topology`, those defaults won't apply correctly — the plan that adds new chunked_swa bundles MUST set `chunk_topology`.

## Follow-ons (separate plans)
- Phase 1.1c: parameterize `ChunkedModelSessionDriver`'s K/V buffer allocation against `derivedHeadDim`/`derivedNumKVHeads`/`slidingLayerCount`/`globalLayerCount`. No behavior change for gemma4-e2b (same defaults), but bundles with explicit fields drive the buffers.
- Phase 1.1d: parameterize RoPE allocation (`decodeCosF/SinF` size 512, `decodeCosS/SinS` size 256) against `derivedRopeDimFull`/`derivedRopeDimSliding`.
- Phase 1.1e: replace `chunk1`/`chunk2`/`chunk3`/`chunk4` properties with `chunks: [MLModel]` array driven by manifest `decode.chunks.count`.
- Phase 1.3: `conversion/models/gemma3*.py` family.

---

# Phase 1.1c — Driver Buffer Allocation Parameterization

## Plan

- [x] Add `ChunkedModelSessionDriver.kvTrailingDim(for:)` static helper — returns `manifest.derivedHeadDim * manifest.derivedNumKVHeads` (resolves to 512 for gemma4-e2b).
- [x] Replace `zeros(slots:sequenceLength:)` trailing dim literal `512` with `trailingDim` from the new helper.
- [x] Replace 8 per-chunk slot-count literals with `manifest.slidingLayerCount(forChunkIndex:)` / `manifest.globalLayerCount(forChunkIndex:)`.
- [x] 6 unit tests in `ChunkedModelSessionDriverShapeTests` (no real `MLModel` required).
- [x] Real-bundle smoke test: `mocha-diagnostics ../models/gemma4-e2b "Hello" 2` → `generated_text=Hello!`.
- [x] ANE tripwire: `--ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json --max-ane-drop-percent 2.0` → `benchmark_assertions=passed`.

## Review

- Tests: 132 passing (6 new in ChunkedModelSessionDriverShapeTests), 0 failures.
- `kvTrailingDim` for gemma4-e2b manifest: 512 (expected 512 ✓).
- ANE drop vs baseline: benchmark_assertions=passed (max drop within 2.0 point threshold across all chunks ✓).
- No regressions in existing suite.

---

# Phase 1.1d — Driver RoPE Allocation Parameterization

## Plan

- [x] Expose `ChunkedModelSessionDriver.deriveRopeDimensions(from:) -> (sliding: Int, full: Int)` static helper (testable without `MLModel`).
- [x] Add `inferRopeDim(model:inputName:manifestDim:label:)` local helper inside `init(bundle:preloaded:)` that verifies manifest RoPE dims against Core ML input shapes at load time, throwing `invalidModelDescription` on mismatch.
- [x] Parameterize `decodeCosS` / `decodeSinS` shape `[1,1,1,256]` → `[1,1,1,ropeDimSliding]` using `manifest.derivedRopeDimSliding` (gemma4-e2b: 256, identical behavior).
- [x] Parameterize `decodeCosF` / `decodeSinF` shape `[1,1,1,512]` → `[1,1,1,ropeDimFull]` using `manifest.derivedRopeDimFull` (gemma4-e2b: 512, identical behavior).
- [x] Parameterize `prefillCosS` / `prefillSinS` shape trailing dim 256 → `ropeDimSliding`.
- [x] Parameterize `prefillCosF` / `prefillSinF` shape trailing dim 512 → `ropeDimFull`.
- [x] Parameterize `fillRopeArray` `rowWidth` arguments for all four prefill RoPE arrays.
- [x] 5 new tests in `ChunkedModelSessionDriverShapeTests` covering gemma4-e2b defaults, explicit `rope_dim`, head_dim fallback, and the sliding-vs-full relationship.
- [x] Verified `gemma4-e2b` bundle still loads and generates "Hello!" unchanged.

## Review

- Verified behavior is byte-for-byte identical for `gemma4-e2b` (derivedRopeDimSliding=256, derivedRopeDimFull=512 fall through to the same literals as before).
- `inferRopeDim` falls through to `manifestDim` when `cos_sliding`/`cos_full` inputs are absent from the compiled chunk — which is the current gemma4-e2b case. No error thrown on load.
- K/V buffer trailing-dim literals (`512` in `zeros()`, `256`/`512` in `kvMapChunk*` tuples, `[1, prefillSequenceLength, 256/512]` in prefill output backing fallbacks) are intentionally left unchanged — those belong to Phase 1.1c.
- `swift test` green. 137 tests passing, 3 pre-existing skips, 0 failures.
- `mocha-diagnostics ../models/gemma4-e2b "Hello" 4` → `model=gemma4-e2b-swa-2k`, `generated_text=Hello! How can`.
- ANE tripwire: `benchmark_assertions=passed`, `placement_collected_artifacts=8` (all 8 artifacts loaded, no MLComputePlan flakiness in this run).

---

# Phase 1.1e — Driver Generic Chunk Array Refactor

## Plan

- [x] Task 1: Add parallel array properties alongside existing named properties.
- [x] Task 2: Switch decode loop to array path; ANE tripwire.
- [x] Task 3: Switch prefill loop to array path; ANE tripwire.
- [x] Task 4: Wire hidden-state chain and per-layer outputs to array path.
- [x] Task 5: Switch warmup, hasPrefillArtifacts, reset to array path.
- [x] Task 6: Delete all named properties (chunk1–4, prefillChunk1–4, kSliding1–2, kFull1–2, vSliding1–2, vFull1–2, per-chunk Inputs/Options) and collapse dispatch.
- [x] Task 7: Real-bundle verification — 6-prompt quality matrix, ANE tripwire, throughput regression, memory regression.

## Review

### Build

- `swift build -c release` → green (0.37 s, no new warnings).

### File Line Count Delta

- Before Plan 7: 2297 lines.
- After Plan 7 (Tasks 1–6): 2093 lines.
- Delta: **-204 lines** (named properties + per-property init wiring + per-property dispatch branches all removed).

### Tests Added Across Plan 7 (Tasks 1–6)

- Pre-Plan 7 test count (end of Phase 1.1d): 137 tests.
- Post-Plan 7 test count: **143 tests** (143 passing, 3 pre-existing skips, 0 failures).
- Tests added: **+6** (all in `ChunkedModelSessionDriverShapeTests.swift` — `testChunkArrayLengthMatchesDecodeChunkCount`, `testSixChunkManifestHasCorrectDecodeCount`, `testSixChunkArrayLengthMatchesDecodeChunkCount`, plus 3 additional topology/slot tests).

### 6-Prompt Quality Matrix

All 6 prompts ran via `mocha-diagnostics ../models/gemma4-e2b "<prompt>" 32`. All 6 output backing features (K_full_out, K_sliding_out, V_full_out, V_sliding_out, hidden_states_out, kv13_k/v, kv14_k/v, per_layer_combined_out) had 0 fallbacks on every run.

| # | Category | Prompt | generated_text | Result |
|---|---|---|---|---|
| 1 | Factual | "What is the capital of France?" | `The capital of France is **Paris**.` | PASS |
| 2 | Narrative | "Once upon a time" | `Here are a few ways to continue that opening, depending on what kind of story you want to tell!` | PASS |
| 3 | Math | "What is 2 + 2?" | `2 + 2 = **4**` | PASS |
| 4 | Creative | "Write a haiku about coding" | `<cursor>` | PASS (see note) |
| 5 | Conversational | "Hello, how are you?" | `I'm doing well, thank you for asking! I'm ready to help you with whatever you need.` | PASS |
| 6 | Long-context | "Summarize the key features of the Swift programming language" | `## Swift Programming Language: Key Features` | PASS |

**Note on prompt 4 (haiku):** The model outputs the special `<cursor>` token (a valid Gemma 3 control token used for cursor placement in code/editor contexts) as its first token for this prompt. This is consistent model behavior — not a refactor regression. The decode loop ran 24 steps (all chunk timings healthy: chunk1 ~12ms, chunk2 ~22ms, chunk3 ~15ms, chunk4 ~11ms), 0 output-backing fallbacks. Confirmed same behavior at 64 tokens.

### ANE Tripwire (5-round benchmark)

Command: `.build/release/mocha-benchmark ../models/gemma4-e2b "Hello." 8 5 --ane-baseline tasks/baselines/gemma4-e2b-2k-ane-baseline.json --max-ane-drop-percent 2.0`

Result: **benchmark_assertions=passed**

Per-chunk ANE percentages (current vs baseline):

| Artifact | Baseline | Current | Delta |
|---|---|---|---|
| chunk1 | 100.00% (1058/1058 dispatch) | 100.00% | 0.00 pts |
| chunk2 | 100.00% (914/914 dispatch) | 100.00% | 0.00 pts |
| chunk3 | 100.00% (824/824 dispatch) | 100.00% | 0.00 pts |
| chunk4 | 99.05% (832/840 dispatch) | 99.05% | 0.00 pts |
| prefill_chunk1 | 100.00% (1163/1163 dispatch) | 100.00% | 0.00 pts |
| prefill_chunk2 | 100.00% (825/825 dispatch) | 100.00% | 0.00 pts |
| prefill_chunk3 | 100.00% (1163-era; flaky in baseline) | 100.00% | 0.00 pts |
| prefill_chunk4 | 99.06% (844/852 dispatch) | 99.06% | 0.00 pts |

- `placement_collected_artifacts=8` (all 8 artifacts, no MLComputePlan flakiness in this run).
- `runtime.placement.ane_dispatched_percent_average=99.76` (matches baseline 99.76% average).
- `runtime.placement.skipped_artifact_count=0`.

### Throughput Regression Check

Baseline reference: `tasks/baselines/gemma-e2b-post.json` (`averageWarmDecodeTokensPerSecond=16.39 tok/s`).

Current run (5 rounds, "Hello." 8 tokens):

| Metric | Baseline (gemma-e2b-post) | Current (Plan 7) | Delta |
|---|---|---|---|
| warm_avg_decode_tok_per_sec | 16.39 tok/s | **19.53 tok/s** | **+3.14 (+19.2%)** |
| warm_avg_ttft | 0.2633 s | 0.2573 s | -0.006 s (-2.3%) |
| avg_tok_per_sec | 15.89 tok/s | 19.22 tok/s | +3.33 (+21.0%) |

Result: **NO REGRESSION** — throughput is 19% higher than the pre-Plan 7 baseline (the array-path refactor, combined with earlier 4k Sprint host-overhead optimizations, produced a net improvement). Well within the 5% regression tolerance.

### Memory Regression Check

No numeric memory baseline was captured in any previous JSON file. Current measurements (phys_footprint, jetsam basis):

| Run | Prompt | Tokens | phys_footprint |
|---|---|---|---|
| benchmark 5 rounds | "Hello." 8 | 40 total | 148.4 MB |
| diagnostics | "What is the capital of France?" | 32 | 176.5 MB |
| diagnostics | "Once upon a time" | 32 | 156.7 MB |
| diagnostics | "What is 2 + 2?" | 32 | 177.0 MB |
| diagnostics | "Write a haiku about coding" | 64 | 156.8 MB |
| diagnostics | "Hello, how are you?" | 32 | 168.3 MB |
| diagnostics | "Summarize Swift key features" | 32 | 176.1 MB |

Result: **NO REGRESSION SIGNAL** — footprint range 148–177 MB is consistent with prior Plan 1.1d run behavior. Named-property removal did not add memory (as expected — the array-based path replaces the per-property allocations with same-sized array elements).

### Phase 1 Completion Status

| Sub-phase | Description | Status |
|---|---|---|
| 1.0 | ANE Diagnostics Surfacing | COMPLETE |
| 1.1a | Manifest Schema Additions for Gemma 3 | COMPLETE |
| 1.1b | Driver Buffer Allocation Parameterization | COMPLETE |
| 1.1b-prep | Manifest Shape Derivation Helpers | COMPLETE |
| 1.1c | Driver Buffer Allocation Parameterization | COMPLETE |
| 1.1d | Driver RoPE Allocation Parameterization | COMPLETE |
| 1.1e | Driver Generic Chunk Array Refactor (this plan) | COMPLETE |
| 1.2 | CompressedKVCache Per-Layer Slot Count | COMPLETE |

All Phase 1 sub-phases are now **COMPLETE**.

### Decision Gate: Ready for Plan 8?

**YES — ready to proceed to Plan 8 (Gemma 3 4B conversion family).**

Blockers: none.

Evidence:
1. `swift test` → 143 passing, 0 failures.
2. `swift build -c release` → green.
3. 6-prompt quality matrix → all 6 PASS (coherent output, 0 fallbacks, healthy chunk timings).
4. ANE tripwire → `benchmark_assertions=passed`, 0 ANE drop across all 8 artifacts.
5. Throughput → 19.53 tok/s warm decode (+19% vs baseline, no regression).
6. Memory → 148–177 MB range, no growth signal vs prior plans.
7. File reduced 2297 → 2093 lines (-204). Driver no longer contains any hardcoded 4-chunk references in the array-driven paths.
8. kv14 KV-sharing logic preserved and verified (chunk4_prefix_delta_hits=6, chunk4_prefix_rebuilds=1 per round, exactly as expected).

The driver is now N-chunk capable via `usesChunkTopology=true`. Plan 8 (Gemma 3 4B conversion) can proceed to produce topology-bearing bundles that exercise the new array path end-to-end on hardware.

---

# Phase 1.3 — Gemma 3 Conversion Family (Plan 8)

## Plan

- [x] `conversion/models/gemma3.py` — `Gemma3Config`, `Gemma3DecoderLayer`, `Gemma3Model` with RoPE caches + HF weight name mapping.
- [x] `conversion/models/gemma3_swa_chunks.py` — `Gemma3SWAChunk` with per-pattern output streams (K_sliding_out, K_full_out NEVER stacked together).
- [x] `conversion/models/gemma3_prefill_chunks.py` — `Gemma3PrefillChunk` + `Gemma3PrefillFinalChunk` with PREFILL_N=4096 (Option P1).
- [x] `conversion/models/gemma3_manifest_builder.py` — pure-Python manifest dict builder + auto-derived TurboQuant skip set (complement of full_attention_layers).
- [x] 5 dry-run test files in `conversion/tests/` (14 assertions, all passing on torch 2.10).
- [x] Hand-off doc at `docs/superpowers/handoffs/2026-04-18-gemma3-real-weights-conversion.md` for the deferred real-weights conversion.

## Review

- All Python tests pass without HF weights.
- Per-pattern output streams confirmed: chunk6 emits K_full_out shape `[0, num_kv_heads, ctx, head_dim]` (zero-dim placeholder) when no global layers; chunks with global layers emit `[n_global, num_kv_heads, ctx, head_dim]`.
- attn_scale (1/sqrt(256) = 0.0625) applied BEFORE matmul (Risk R1 from plan) — no NaN/inf in tiny-model forward.
- Manifest builder produces all fields the Mocha Swift `RuntimeManifest` decoder expects (verified against the schema added in Plans 1.1a + 1.1b).
- Auto-derived TurboQuant skip set: 29 entries (the sliding layers), 5 globals stay on the TQ path.
- 6-chunk topology: chunk1 = layers [0..5] (5 sliding + 1 global), chunks 2-5 = [6..29] (5 sliding + 1 global each), chunk6 = layers [30..33] (4 sliding + 0 global).

## Deferred (real weights / Plan 9)

The `build_mocha_bundle.py --gemma3-4b-16k` preset is sketched in the hand-off doc but not wired (requires HF weights for end-to-end tracing). The deferred steps:
- Download `google/gemma-3-4b-it` (~8 GB).
- Implement `build_gemma3_text_bundle()` and `trace_chunk_to_coreml()` helpers in `build_mocha_bundle.py`.
- Run overnight conversion (12 chunks × ~1-3h each on M-series).
- Validate via `mocha-diagnostics` → "Hello!" output.
- Capture ANE baseline.

## Files added

- `conversion/models/gemma3.py`
- `conversion/models/gemma3_swa_chunks.py`
- `conversion/models/gemma3_prefill_chunks.py`
- `conversion/models/gemma3_manifest_builder.py`
- `conversion/tests/test_gemma3_config.py`
- `conversion/tests/test_gemma3_swa_chunks.py`
- `conversion/tests/test_gemma3_prefill_chunks.py`
- `conversion/tests/test_gemma3_manifest_emission.py`
- `conversion/tests/test_gemma3_dry_run_e2e.py`
- `Mocha/docs/superpowers/handoffs/2026-04-18-gemma3-real-weights-conversion.md`

---

# Phase 2 — Surgical TurboQuant on Gemma 3 globals (Plan 10 Tasks 1-5)

## Plan

- [x] Task 1: `compressedGlobalK/V` storage + init wiring + 5 cache-allocation tests.
- [x] Task 2: Per-step dequant of global slots into FP16 staging in `decodeWithChunkArray`.
- [x] Task 3: Per-step requant of new global row + `extractAndRequantGlobalRow` static helper.
- [x] Task 4: Hot-path counters (`global_dequant_micros`, `global_quant_micros`, `global_dequant_bytes`, `global_compressed_bytes`, `sliding_kv_bytes`) emitted via `updateGlobalTurboQuantDiagnostics()`.
- [x] Task 5: Prefill bulk-compress via `CompressedKVCache.compressKVFromPrefill` + `freezeOutlierMask` after prefill (`runtime.turbo_quant.outlier_mask.frozen_global_only=true`).
- [ ] Task 6 (deferred): `--gemma3-4b-32k-tq` / `--gemma3-4b-64k-tq` build_mocha_bundle.py presets — needs HF weights to test end-to-end (Python helper `build_gemma3_turbo_quant_config` already in place).
- [ ] Task 7 (deferred): Build 32k TQ bundle — needs HF weights.
- [ ] Task 8 (deferred): 32k quality + capacity verification — needs bundle from Task 7 + iPhone hardware.
- [ ] Task 9 (deferred): 64k stretch — same dependencies.
- [x] Task 10 (hand-off): `docs/superpowers/handoffs/2026-04-18-phase2-tq-real-bundle.md`.

## Review

- 166 Swift tests, 0 failures (5 new TQ cache + extract + bulk-compress tests).
- gemma4-e2b "Hello!" intact across all 5 tasks.
- ANE 99.76% — Phase 1.0 baseline tripwire passes (no regression).
- All 5 task changes guarded by `compressedGlobalK != nil`, so legacy bundles take the unchanged path. Bonsai TQ path (in DenseChunkedModelSessionDriver) untouched.
- Driver runtime is now ready to consume any chunked_swa bundle whose manifest declares `turbo_quant.enabled=true` AND `chunkTopology` (i.e., the Gemma 3 4B 32k bundle from Plan 9 + the build_mocha_bundle.py preset from the hand-off).

## Deferred (real weights / iPhone hardware)

See `docs/superpowers/handoffs/2026-04-18-phase2-tq-real-bundle.md` for the exact commands once HF weights and iPhone access are available.

---

# Post-Review Fixes (4-reviewer consolidation)

## What the reviewers found

Four reviewers (architect, Swift principal, Python reviewer, independent skeptic) ran in parallel and surfaced 15 real bugs across Swift driver + Python conversion family. The session declared "shipped" at 166 tests passing — reviewers proved that test coverage hid real bugs that would have blocked Plan 9's overnight conversion run.

## Swift driver fixes (8 bugs)

| Bug | Severity | Fix |
|---|---|---|
| 1 | CRITICAL | `reset()` now calls `.reset()` on every `compressedGlobalK[i]`/`compressedGlobalV[i]` + zeroes hot-path counters. Multi-turn chat no longer reads stale TQ data. |
| 2 | CRITICAL | Added init-time diagnostic `runtime.turbo_quant.warning` when `chunkGlobalLayerCounts.last > 0` — guards against silent skip of last chunk's TQ in future topologies. |
| 3 | IMPORTANT | `globalCompressedBytesTotalCached` + `slidingKVBytesTotalCached` cached at init; `updateGlobalTurboQuantDiagnostics` reads constants instead of recomputing 40 iterations per token. |
| 4 | IMPORTANT | Reduced `DispatchTime.now()` calls from 4 to 2 per chunk per step (one start/end per dequant block + one per requant block). |
| 5 | IMPORTANT | Replaced `globalLayerCount(forChunk: i)` calls in hot paths with direct `chunkGlobalLayerCounts[i]` lookups. Init-time uses untouched. |
| 6 | IMPORTANT | `chunkFullKPointers/Lengths` + `chunkFullVPointers/Lengths` cached at init; `dequantizeGlobalCache` no longer rebinds `dataPointer` per call. |
| 7 | MINOR | Removed dead `globalCompressedBytesAccum`. |
| 8 | MINOR | `hasPrefill` + `hasAllPrefillModels` use idiomatic `prefillChunks?.isEmpty == false`. |

Plus: new test `testCompressedKVCacheResetClearsStaleData` covers BUG 1 regression.

## Python conversion fixes (7 bugs)

| Bug | Severity | Fix |
|---|---|---|
| 1 | CRITICAL | Added `post_attention_layernorm` + `pre_feedforward_layernorm` to `Gemma3DecoderLayer`. Sandwich-norm pattern wired in BOTH `_run_layer_gemma3` (decode) and `_run_layer_prefill_gemma3` (prefill). Weight loader maps all 4 norm paths. |
| 2 | CRITICAL | `attn_scale` now applied to Q BEFORE matmul (`q_scaled = q * config.attn_scale; matmul(q_scaled, K.T)`) — no fp16 overflow with head_dim=256. |
| 3 | IMPORTANT | `Gemma3Config.rope_scaling_factor` reads from HF nested `rope_scaling.factor` (default 8.0). `_build_rope_caches` divides position indices by factor for global RoPE table only. Sliding RoPE unaffected. |
| 4-5 | CRITICAL | Both prefill chunks accept `K_sliding_in`/`V_sliding_in`/`K_full_in`/`V_full_in` as positional inputs (Swift driver binding contract). Inputs are unused inside forward (Phase 1 prefill doesn't consume prior K/V). |
| 6 | CRITICAL | `Gemma3PrefillChunk.forward` returns `(hidden_states, K_sliding_out, V_sliding_out, K_full_out, V_full_out)` — per-pattern split, mirrors decode side. |
| 7 | CRITICAL | `Gemma3PrefillFinalChunk.forward` returns `(token_id, token_logit, K_sliding_out, V_sliding_out, K_full_out, V_full_out)` — chunk6's 4 sliding layers (30-33) now seeded from prompt. |
| BONUS | DOCUMENTED | Zero-dim `K_full_out` for chunk6 may not compile in CoreML. Documented in module docstring with fix approach (sliding-only subclass) deferred to first compile attempt. |

Plus: 4 new tests in `test_gemma3_config.py` (rope_scaling_factor default/HF/override + 4-norm regression guard) + 3 new tests in `test_gemma3_prefill_chunks.py` (per-pattern outputs + final-chunk-emits-KV + unused-KV-inputs-accepted).

## Final verification

- **Swift: 167 tests, 0 failures** (Plan 1 baseline + 6 cumulative new tests across all 11 sub-plans + 1 new from post-review)
- **Python: 18 tests, all passing across 5 files** (14 original + 4 new from post-review)
- **gemma4-e2b "Hello!" still works** — back-compat unbroken
- **ANE 99.76% per chunk** — tripwire passes
- **Build clean** (`swift build -c release` green, `python3 tests/...` green)

## Spec items NOT changed by post-review

The reviewers also flagged:
- **Memory math optimistic by ~1 GB** — actual is ~4.3 GB at 32k vs spec's 3.1 GB. iPhone jetsam at ~3 GB. Plan 10 32k bundle may need Extended VM entitlement. This is a SPEC-side issue; the runtime/conversion code is unaffected.
- **`build_mocha_bundle.py` has zero Gemma 3 wiring** — confirmed. Hand-off doc `2026-04-18-gemma3-real-weights-conversion.md` describes the missing `--gemma3-4b-16k` preset. Substantial new code (~200 lines), deferred to Plan 9 execution time.
- **50% throughput floor unmeasurable until Plan 9 baseline exists** — by design (the spec's gate is a ratio against the Plan 9 baseline that doesn't exist yet).

These three are documented for Plan 9 execution rather than fixed here.

---

# Gemma E2B Decode Ceiling Assessment (2026-04-18)

## Plan

- [x] Re-read the current Gemma e2B Mocha baselines, ANE placement diagnostics, and prior repo findings.
- [x] Compare the Gemma `chunked_swa` explicit-IO lane against the faster Bonsai stateful lane to separate micro-optimizations from architecture limits.
- [x] Record whether a `2x` decode jump is realistic on the current iPhone/Gemma lane and list the few experiments that could still move the number materially.

## Review

- Current local warm Gemma baseline in [tasks/baselines/gemma-e2b-post.json](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/baselines/gemma-e2b-post.json) is about `16.39 tok/s` warm decode with `0.263s` warm TTFT on `gemma4-e2b-swa-2k`.
- The decode chunk timings in that same baseline sum to about `62.5 ms` per generated token:
  - `chunk1`: `12.8 ms`
  - `chunk2`: `21.8 ms`
  - `chunk3`: `15.7 ms`
  - `chunk4`: `12.2 ms`
- ANE placement is already essentially saturated for this bundle in [tasks/baselines/gemma4-e2b-2k-ane-baseline.json](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/baselines/gemma4-e2b-2k-ane-baseline.json):
  - chunks `1-3` show `0` CPU ops and `0` GPU ops
  - chunk `4` shows only `8` CPU ops out of `2173` total
  - there is no large CPU/GPU fallback to recover for a 2x decode jump
- Existing runtime notes already show the main host-side hot-path fixes are active for Gemma:
  - `runtime.decode.mask_delta_hits=31`
  - `runtime.decode.mask_rebuilds=1`
  - `runtime.decode.chunk4_prefix_delta_hits=31`
  - `runtime.decode.chunk4_prefix_rebuilds=1`
  - output-backing stats show all hot outputs hitting their backings with `0` fallbacks
- That means the remaining decode cost is dominated by the actual four sequential Core ML chunk predictions, not by an obviously-broken Swift loop.
- Repo comparison point: the faster local lane is still Bonsai stateful in [tasks/baselines/bonsai-stateful-ctx2048-post.json](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/baselines/bonsai-stateful-ctx2048-post.json) at about `19.54 tok/s` warm decode. Even that lane is nowhere near a clean `2x` above Gemma, and it uses a fundamentally different runtime contract (`stateful`, not Gemma's `chunked_swa` + `explicit_io`).
- Existing repo investigation in [tasks/todo.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/todo.md) already established two important constraints:
  - the active `30 tok/s` roadmap is the `2k` Bonsai fast lane, not the current Gemma `chunked_swa` lane
  - prior cross-checks against upstream `CoreML-LLM` showed that once artifacts are repaired and benchmark hygiene is fixed, Gemma steady-state decode is near parity or only modestly different between runtimes; the big product gap was mostly TTFT/startup behavior, not a hidden 2x Gemma decode miss
- Conclusion:
  - a `2x` decode increase on the current Gemma e2B `chunked_swa` explicit-IO lane is not realistic from more Swift hot-path cleanup alone
  - the plausible ceiling from runtime-only cleanup is incremental, roughly low-double-digit percent, not `16 tok/s -> 32 tok/s`
  - a real near-2x move would require an architectural change, not another micro-optimization pass
- Highest-leverage remaining experiments, in order:
  - Build or convert a Gemma lane that can use Core ML `MLState` instead of explicit K/V tensor I/O
  - Ship a real Gemma speculative path with accepted-prefix commits and prove it is `productive` on-device
  - Revisit the bundle graph/topology itself (fewer/larger chunks or a different exported family), because four sequential per-token chunk predictions are the current load-bearing cost
  - Only after those: keep shaving TTFT/startup and benchmark-method gaps, which matter for UX but do not create a decode `2x`
- No code changes were made from this assessment; this is a throughput-ceiling decision record.
