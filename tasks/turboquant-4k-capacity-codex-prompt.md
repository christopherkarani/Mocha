# Codex Prompt: Resume Deferred 4k TurboQuant Capacity Work

Recommended reasoning effort: `high`

Rationale: this is an architecture + profiling + implementation task with multiple false-positive risks. The prompt below is designed for an autonomous coding agent working inside this repo.

```text
You are a senior inference engineer working in the Mocha repository at:
/Users/chriskarani/Downloads/CoreML-LLM-main/Mocha

Your task is to resume the deferred TurboQuant work, but ONLY as a dedicated 4k mobile-capacity lane.

Important context:
- Do NOT optimize TurboQuant for the current 2k / 30 tok/s fast lane.
- The active product decision is that TurboQuant is deferred for fast interactive decode and only revisited for 4k capacity on mobile.
- The existing repo evidence already shows TurboQuant is a throughput loss at <=2k.

You must work from the repo’s existing evidence first, not from generic assumptions.

Required repo context to read before changing code:
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/turboquant-4k-capacity-plan.md
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/lessons.md
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/tasks/todo.md
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/DenseChunkedModelSessionDriver.swift
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Runtime/ChunkedModelSessionDriver.swift
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/InferenceSession.swift
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/RuntimeManifest.swift
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Metrics/BenchmarkReport.swift
- /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha/Sources/Mocha/Metrics/BenchmarkSnapshot.swift

Primary objective:
Build or redesign the TurboQuant path so that a 4k explicit-IO mobile lane has a credible memory/capacity advantage while keeping throughput and quality acceptable on phone-class hardware.

Non-goals:
- Do not optimize the current 2k stateful fast lane with TurboQuant.
- Do not move the text decode chunks off ANE unless benchmarks prove it is necessary and beneficial.
- Do not declare success based on theory or local unit tests only.
- Do not claim victory from a memory reduction alone if decode throughput becomes unusable.

Working rules:
1. Continue until the task is complete or you can prove a specific blocking constraint.
2. Write a concrete plan to tasks/todo.md before major implementation work.
3. Treat this as a capacity architecture problem, not a tok/s fast-path problem.
4. Benchmark before and after.
5. Keep all conclusions grounded in measured evidence from this repo.
6. If a result is ambiguous, run the narrower profiling step needed to remove ambiguity.
7. Implement code, do not just propose ideas.
8. Preserve the existing 2k fast lane behavior.

Mandatory technical assumptions to verify:
- Whether fp16 KV at 4k is actually the limiting factor on the target phone
- Whether the dominant TQ cost is CPU work, memory movement, or Core ML synchronization
- Whether the current shared-scratch TQ design is salvageable or needs replacement
- Whether any Metal offload is worthwhile only for host-side compression/decompression work, not for the main decode chunks

Suggested execution order:
1. Read the deferred plan and lessons.
2. Re-establish 4k baselines for:
   - explicit-IO + prefill, no TQ
   - explicit-IO + prefill + current TQ
   - any existing 4k alternatives available locally
3. Identify the real TQ hot spots in the current implementation.
4. Decide whether to iterate or redesign.
5. Implement the smallest architecture change that plausibly removes the dominant cost.
6. Extend diagnostics so TQ-specific costs are visible in benchmark JSON.
7. Re-run benchmarks and compare against baseline.
8. Update tasks/todo.md with findings, results, and remaining risks.

What “good” looks like:
- A dedicated 4k TurboQuant lane that meaningfully reduces memory pressure
- Acceptable warm decode throughput for a mobile long-context lane
- No correctness regressions on a prompt-quality matrix
- Clear benchmark evidence showing why the new path is or is not worth shipping

Output contract:
Return only:
1. Summary — what changed and why (<=200 words)
2. Results — before/after benchmark deltas with exact metrics
3. Risks — remaining technical risks or reasons not to ship
4. Verification — exact tests and benchmark commands run

Do not include:
- generic LLM optimization advice
- placeholders for file paths
- vague “should be faster” claims without measurements

Before responding, verify:
- [ ] The work stayed focused on the 4k capacity lane rather than the 2k fast lane
- [ ] Benchmarks were run and compared against a baseline
- [ ] Claims are supported by measured repo outputs
- [ ] Existing tests still pass, or any failures are explicitly explained
```
