# Deferred Plan: TurboQuant 4k Capacity Lane

## Purpose

This document captures the deferred TurboQuant work as a dedicated `4k` mobile-capacity lane.

It is intentionally **not** the main path for the current `30 tok/s` target. The fast-path objective remains the `2k` Bonsai stateful/speculative lane. TurboQuant should only be resumed when the priority shifts to:

- fitting `4k` context within mobile memory / thermal limits, or
- making a `4k` explicit-IO bundle viable on device when fp16 KV is too expensive.

## Current Decision

TurboQuant work is deferred for now because local evidence says it is the wrong optimization for the active KPI:

- At `<=2k`, TurboQuant is already a net decode-throughput loss on Bonsai.
- The current `30 tok/s` target is a fast interactive decode problem, not a memory-capacity problem.
- The main remaining performance opportunity is accepted-prefix speculative decode on the stateful fast lane, not more work on the current TurboQuant path.

Relevant evidence:

- [tasks/lessons.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/lessons.md): TurboQuant at `<=2k` is a throughput loss and only makes sense once KV memory is the limiter.
- [tasks/baselines/bonsai-prefill-ctx2048-long.json](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/baselines/bonsai-prefill-ctx2048-long.json): explicit-IO + prefill, no TurboQuant, reaches about `12.56 tok/s` warm decode at `ctx=2048`.
- [tasks/todo.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/todo.md): existing 4k sprint notes and TurboQuant V2 work.

## Goal

Design and ship a **separate** TurboQuant-backed `4k` lane for mobile phones that:

- preserves correctness at long context,
- reduces KV memory meaningfully enough to justify complexity,
- avoids the current host-side O(position) dequant/compress bottleneck,
- and is measured against `4k` capacity + end-to-end usability, not against the `2k` fast lane.

## Non-Goals

- Do not try to use TurboQuant to hit `30 tok/s` on the current `2k` stateful lane.
- Do not regress ANE placement on the main text decode chunks just to make TurboQuant work.
- Do not rebuild the current shared-scratch implementation incrementally and call it done without new 4k benchmarks.
- Do not assume a memory win is enough; this lane still needs acceptable end-to-end throughput and thermal behavior.

## Success Criteria

The deferred `4k` TurboQuant lane is only worth shipping if it clears all of these:

- Correctness:
  - prompt matrix quality is stable across factual, narrative, math, creative, and conversational prompts
  - no output-backing regressions
  - no hidden-state / KV corruption across long decode runs
- Capacity:
  - measurable reduction in peak footprint versus fp16 KV at the same `4k` context
  - enough memory headroom to run reliably on target phones
- Throughput:
  - warm decode throughput is competitive with the best non-TQ `4k` alternative
  - end-to-end throughput is acceptable for a mobile long-context lane
- Observability:
  - benchmark output clearly reports TQ-specific counters and cost centers
  - there is a clear go/no-go story from benchmark JSON alone

## Key Constraints From Existing Work

1. TurboQuant at `<=2k` is already known to be a throughput loss because the current design does host-side dequant/compress work every step.
2. The current dense TQ path uses shared scratch and host extraction / requantization in [DenseChunkedModelSessionDriver.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift).
3. The active fast lane is stateful, while TurboQuant currently aligns better with explicit-IO.
4. Stateful + prefill is not combinable today because `MLState` cannot be seeded externally from prefill outputs.
5. The 4k lane must be evaluated as a capacity architecture, not as a drop-in fast-path replacement.

## Recommended Architecture Direction

If this work resumes, prefer a clean `4k capacity lane` architecture over patching the current path further.

### Preferred lane shape

- `runtime_mode = chunked_text`
- explicit-IO KV, not stateful fast lane
- prefill enabled when conversion/runtime contract allows it
- TurboQuant only on the KV path
- ANE remains responsible for the main chunk model predictions
- any extra numeric work should move out of CPU if possible

### What likely needs redesign

- dequantize/use/requantize loop
- K/V extraction and host-side buffer walking
- scratch-buffer ownership and lifetime
- long-context benchmark instrumentation
- conversion/runtime alignment for the exact `4k` bundle family to ship

### What should probably stay unchanged

- text model chunk execution on `.cpuAndNeuralEngine`
- output-backing strategy where Core ML writes directly into reusable buffers
- the non-TQ `2k` fast lane

## Work Phases

### Phase 0: Re-baseline the problem at 4k

Produce clean `4k` baselines before changing code again.

Required comparisons:

- `4k` explicit-IO + prefill, no TurboQuant
- `4k` explicit-IO + prefill + current TurboQuant
- if available, `4k` stateful non-TQ as a reference even if TTFT is poor

Capture:

- warm decode tok/s
- warm e2e tok/s
- warm TTFT
- peak memory / footprint
- output-backing hit rates
- chunk timings
- thermal / resource diagnostics when run on device

Decision gate:

- if fp16 KV at `4k` is already acceptable on target phones, TurboQuant may not be worth resuming

### Phase 1: Identify the real TQ cost center

Profile the current TQ path and prove where time is spent.

Focus areas:

- `dequantizeCompressedCache(...)`
- `extractVectorsAtPosition(...)`
- `quantizeToken(...)`
- per-chunk scratch population and readback
- host-side memory movement proportional to `position`

Decision gate:

- do not rewrite blindly; first prove whether the dominant cost is CPU work, memory bandwidth, or synchronization

### Phase 2: Redesign the KV compression loop

Only resume if profiling confirms TQ is still needed.

Candidate directions:

- fuse dequant/use/requant more aggressively
- move the compression-side numeric work to Metal if it stays outside Core ML
- avoid materializing large temporary FP16 K/V views on CPU
- reduce per-step O(position) host work

Important caution:

- do not move the actual decode chunks off ANE just to make TurboQuant work

### Phase 3: Rebuild observability for TQ-specific tuning

Add measurements that make the lane tunable:

- TQ dequant time
- TQ quant time
- bytes touched per step
- per-step compressed/uncompressed KV working-set size
- output-backing hits/fallbacks under TQ
- prefill profile and chosen mixed-precision layout

### Phase 4: Quality and capacity evaluation

Run prompt matrix + device matrix at `4k`.

Must include:

- short prompt
- medium prompt
- long prompt near target prefill window
- multi-domain quality prompts

Acceptance criteria:

- no severe quality regressions versus fp16 KV reference
- no crashes / corruption over sustained decode

## Concrete Files To Revisit Later

Runtime / decode path:

- [DenseChunkedModelSessionDriver.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift)
- [ChunkedModelSessionDriver.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift)
- [InferenceSession.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/InferenceSession.swift)
- [RuntimeManifest.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/RuntimeManifest.swift)

Benchmarking / diagnostics:

- [BenchmarkReport.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Metrics/BenchmarkReport.swift)
- [BenchmarkSnapshot.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Metrics/BenchmarkSnapshot.swift)
- [MochaEngine.swift](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/API/MochaEngine.swift)

Conversion-side:

- `../conversion/build_mocha_bundle.py`
- conversion-side prefill / chunk generation scripts mentioned in [tasks/lessons.md](/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/lessons.md)

## Benchmark Matrix To Run When Resuming

### Bundles

- `../conversion/output/mocha-bonsai-int4-gs16-ctx4096`
- `../conversion/output/mocha-bonsai-int4-gs16-ctx4096-tq`
- any updated `4k` TurboQuant candidate bundles after redesign

### Commands

Use `mocha-benchmark` and `mocha-diagnostics` in release mode and keep JSON output for every run.

Required outputs:

- one baseline JSON per bundle
- one diagnostics capture per bundle
- one device-note file summarizing thermal / battery / placement observations

## Final Recommendation

Resume this work only if product goals explicitly require a `4k capacity lane` on phone.

If the active goal remains `30 tok/s`, stay on the fast-path roadmap and leave TurboQuant deferred.
