# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`Mocha` is a throughput-first Swift package for ANE-oriented local LLM inference. It uses a manifest-driven artifact contract, actor-owned sessions, and an allocation-free steady-state decode loop. The detailed architecture lives in `../docs/REWRITE_SPEC.md`.

Package: Swift 6.0 toolchain, targets iOS 18+/macOS 15+, one external dep (`swift-transformers` for tokenizers). Sources build under Swift 5 language mode (`.swiftLanguageMode(.v5)`) despite the 6.0 tools version — strict-concurrency migration is incremental.

## Common Commands

All commands run from the `Mocha/` package root.

```bash
swift build                           # build library + two executables
swift test                            # run entire Swift Testing suite
swift test --filter TurboQuantTests   # run a single test file (matches symbol prefix)
swift test --enable-code-coverage     # coverage

# CLIs (produce a bundle first under ../conversion/output/ or ../models/)
swift run mocha-diagnostics <bundle-dir> "<prompt>" [maxTokens]
swift run mocha-benchmark   <bundle-dir> "<prompt>" [maxTokens] [rounds] \
    [--json-out path] [--baseline path] \
    [--min-avg-tok-per-sec N] [--max-avg-ttft N] \
    [--max-output-backing-fallbacks N] \
    [--min-baseline-throughput-ratio R] [--max-baseline-ttft-ratio R]

# Optional env:
MOCHA_PLACEMENT_TIMEOUT_SECONDS=15 swift run mocha-diagnostics ...   # cap MLComputePlan load per artifact
```

If SwiftPM fails with `malformed target-info JSON` / `error: other(28)`, treat as disk pressure first — run `swift package clean` to reclaim `.build/` space before debugging code (see `tasks/lessons.md`).

## Architecture

The module is organized by hot-path concern, not by file type. Read these in order to get the full picture:

### Ownership split (the core invariant)

- **`ModelBundle`** (`Sources/Mocha/ModelBundle.swift`) — immutable, `Sendable`, shareable. Owns loaded CoreML artifacts, tokenizer, `RopeTableStore`, `EmbeddingService`, optional `VisionArtifact`, and the `RuntimeManifest` + `ModelDescriptor`. One bundle per model; many sessions per bundle. Must never hold token position, KV cache, or generation state.
- **`InferenceSession`** (`Sources/Mocha/InferenceSession.swift`) — `actor` owning all per-request mutable state: `KVCacheArena`, `DecodeWorkspace`, `PrefillWorkspace`, position, metrics, optional `VisionFeatureBank`, and the lazily-created session driver. This is the unit of concurrency.
- **`MochaEngine`** (`Sources/Mocha/API/MochaEngine.swift`) — thin public entrypoint: `load(from:computeUnits:)` → `makeSession(metricsSink:)`. Also exposes `placementDiagnostics` (MLComputePlan op-counting across artifacts) and `resourceDiagnostics` (`task_vm_info`, thermal, battery).

### Runtime manifest is the contract

`RuntimeManifest` (`RuntimeManifest.swift`) is the single source of truth for how a bundle is loaded, validated, and executed. It selects a `RuntimeMode`:

- `monolithic` — one model file, stateful CoreML states (→ `MonolithicModelSessionDriver`)
- `chunked_swa` / `chunked_swa_multimodal` / `chunked_swa_speculative` — multi-chunk sliding-window (→ `ChunkedModelSessionDriver`)
- `chunked_text` — dense text chunks (→ `DenseChunkedModelSessionDriver`)

Session drivers conform to `ChunkedTextSessionDriving` and are chosen in `InferenceSession.ensureChunkedDriver()` / `ensureMonolithicDriver()`. `RuntimeValidator` (`Validation/`) runs at bundle load to enforce manifest ↔ artifact consistency.

`RuntimeContract` (`API/RuntimeContract.swift`) is the runtime-facing projection of the manifest — it's what CLIs and hosting apps inspect to learn decode step size, prefill seq length, KV cache mode (`stateful` vs `explicitIO`), sliding window, etc.

### Hot path (decode & prefill)

Decode and prefill split into **core** + **workspace**:

- `Decode/DecodeCore.swift` + `Decode/DecodeWorkspace.swift` — `DecodeCore` is stateless-ish logic that mutates a caller-provided `DecodeWorkspace` in place (preallocated `MLMultiArray`s, persistent `MLDictionaryFeatureProvider`, reusable cache write pointers). **Steady-state decode must not allocate** — no new RoPE tensors, masks, or provider dicts per token. Image-token steps route through `prepareImageStep` with a `VisionFeatureBank`.
- `Prefill/PrefillCore.swift` + `Prefill/PrefillWorkspace.swift` — batched prompt ingestion. Writes embeddings directly into reusable batch buffers; feeds KV back into the arena.
- `Cache/KVCacheArena.swift` — actor owning KV backing storage with logical-position vs physical-slot separation, sliding-window ring and full-attention append modes. Drivers and cores interact with it only through typed views.

### Assets (shared, immutable, memory-mapped)

- `Assets/EmbeddingService.swift` — batch-first, direct-writes token and per-layer embeddings into caller-owned memory. Never returns a fresh `MLMultiArray` per token.
- `Assets/RopeTableStore.swift` — precomputed `sliding_cos/sin` and `full_cos/sin` tables from manifest.
- `Assets/VisionService.swift` — optional vision encoder; fused only via `VisionFeatureBank`, never into decode ownership.

### TurboQuant (KV cache compression)

`TurboQuant/` is the KV-cache quantizer lane. Manifest-gated per bundle via `turbo_quant` keys. Key pieces:

- `LloydMaxCodebook` — cached 1…8-bit codebooks (MSE-optimal).
- `WalshHadamardTransform` + `TurboQuantCoder` — rotation → quantize → pack (zero-pads to next power of two for arbitrary logical dims).
- `BitPacker` — generic variable-bit pack/unpack.
- `CompressedKVCache` — uniform or **mixed-precision keys** (frozen per-head outlier masks), uniform values, skip-layer fallback, byte accounting.
- `TurboQuantProfiling.swift` — parses `runtime.turbo_quant.*` notes into a `TurboQuantProfile` that the diagnostics CLI prints.

When editing TurboQuant paths, prefer reusing the bit-width-aware helpers (`TurboQuantCoder`, `BitPacker`) over re-deriving 4-bit specifics — the fixed 4-bit path was removed.

### Metrics & reporting

- `Metrics/MetricsSink.swift` (`actor`-friendly protocol, `NullMetricsSink` default) collects `BenchmarkSnapshot`s from `InferenceSession.record(...)`.
- Cold vs warm is owned by the **core session** (`BenchmarkStartPhase.cold` on first generation, `.warm` after). UI layers **must not** re-derive this.
- `GenerationReport` surfaces TTFT, decode tok/s, end-to-end tok/s, and a `RuntimeDiagnostics` bag of stringly-typed runtime notes (e.g., `runtime.contract.*`, `runtime.turbo_quant.*`, per-chunk timings).
- `BenchmarkEvaluator` (used by the benchmark CLI) aggregates snapshots into cold TTFT / warm TTFT / warm decode / warm e2e and optionally diffs against a JSON baseline.

### Executables

- `Sources/MochaDiagnostics/main.swift` — loads a bundle, runs `placementDiagnostics` + `resourceDiagnostics` + one generation, prints structured key=value lines and a placement report. Respects `MOCHA_PLACEMENT_TIMEOUT_SECONDS`.
- `Sources/MochaBenchmark/main.swift` — runs N rounds against a bundle, aggregates via `BenchmarkEvaluator`, optional JSON out / baseline diff / threshold gating for CI.

### Tests

Uses **Swift Testing** (`import Testing`, `@Test`, `#expect`). Tests are under `Tests/MochaTests/*.swift`, one file per subject (`KVCacheArenaTests`, `TurboQuantTests`, `RuntimeManifestTests`, `GoldenBundleTests`, etc.). `GoldenBundleTests` compares against manifest `validation.golden_*` fields when a bundle is available.

## Project-Specific Conventions

- **Swift 5 language mode in the package target.** Don't flip to v6 casually — strict-concurrency migration has not landed across every driver. `Sendable`/`actor` boundaries are still being enforced manually. The `@preconcurrency import Tokenizers` in `ModelBundle.swift` is intentional.
- **Compute units are architectural, not a tuning knob.** Text paths run on `.cpuAndNeuralEngine`; vision runs on `.cpuAndGPU`. Do not change these without updating `REWRITE_SPEC.md` — the design is explicitly Core ML + ANE first.
- **No app-specific inference logic in `Mocha`.** Host apps must consume `GenerationReport`/`RuntimeContract`, not re-invent cold/warm or chunk timings.
- **Bundles live outside the package.** Real bundles are under `../conversion/output/` (int4/int8 variants) and `../models/` (e.g. `gemma4-e2b`). Tests and CLIs accept them via path — do not check bundles into the package.
- **Lessons live in `tasks/lessons.md`.** Read before starting a TurboQuant, quantization, or conversion-pipeline change — contains real landmines (group_size trade-offs, prefill vs decode-only bundle choice, single-prompt validation being insufficient, etc.). Append new lessons after corrections.
- **`tasks/todo.md` is the running sprint log** (TurboQuant V2 Sprint, Core ML Runtime Instrumentation Sprint, etc.) — each section has Plan + Review with concrete verification output.

## Related Paths

- `../docs/REWRITE_SPEC.md` — target architecture (read when changing ownership boundaries).
- `../docs/CONVERSION.md`, `../docs/ADDING_MODELS.md`, `../docs/DEPLOYMENT.md`, `../docs/MULTIMODAL.md` — the conversion side that produces bundles Mocha loads.
- `docs/superpowers/plans/` + `docs/superpowers/specs/` — design docs for in-flight lanes (qwen3 dense prefill, TurboQuant KV cache).
