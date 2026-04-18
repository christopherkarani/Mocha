# Mocha

`Mocha` is the rewrite package for CoreML-LLM.

It exists to keep the new throughput-first runtime isolated from the legacy `CoreMLLLM` package while the rewrite is in progress.

Initial scope:

- manifest-driven model loading
- immutable model bundle ownership
- actor-owned inference sessions

The detailed architecture lives in [`../docs/REWRITE_SPEC.md`](../docs/REWRITE_SPEC.md).
# Mocha
