# Gemma 3 Conversion Family — Implementation Plan (Phase 1.3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create the Python conversion model family for `google/gemma-3-4b-it` so that `build_mocha_bundle.py --gemma3-4b-16k` produces a Mocha-compatible bundle with the correct `runtime_manifest.json`. The bundle's manifest sets `head_dim`, `num_kv_heads`, `rope_dim`, `chunk_topology`, and `hybrid_attention` so the parameterized driver from Plans 1.1a through 1.1e can load it correctly. No actual weight conversion is performed in this plan; a real-weights conversion run is deferred to Plan 9.

**Architecture:** Five new or modified files under `conversion/`. The conversion graph follows gemma4-e2b's structural conventions (Conv2d for ANE, `apply_rotary_pos_emb`, manual softmax) while dropping every Gemma 4-specific complexity: no per-layer embeddings, no fused-head trick, no KV-sharing layers, no double-wide MLP, no `global_head_dim`. The per-pattern output stream contract replaces gemma4-e2b's `torch.stack`-over-all-layers convention: each chunk emits at most two separately-shaped stacked tensors — one for sliding layers (`K_sliding_out` / `V_sliding_out`) and one for global layers (`K_full_out` / `V_full_out`).

**Tech Stack:** Python 3.11+, PyTorch 2.x, coremltools 8.x, `transformers` library (HF config only — no weights needed for most tasks). No new external dependencies beyond what the existing conversion pipeline uses.

**Repo conventions:**
- Git is not used in this project. Replace any commit steps with the "Checkpoint" pattern: run the dry-run tests and confirm correct output before moving on.
- Match the existing conversion file naming: snake_case, module-level `ModelConfig`-style class, `from_pretrained` classmethod.
- All test assertions that require a tiny random model use `torch.manual_seed(42)` so results are reproducible.
- Per the spec (section 4.1), no behavior change to the existing `gemma4-e2b` path is permitted. Any modification to `build_mocha_bundle.py` is strictly additive.

---

## Authoritative Gemma 3 4B Reference

| Field | Value | Source |
|---|---|---|
| `num_hidden_layers` | 34 | `config.json` |
| `num_attention_heads` | 8 | `config.json` |
| `num_key_value_heads` | 4 | GQA |
| `head_dim` | 256 | `config.json` |
| `hidden_size` | 2560 | `config.json` |
| `intermediate_size` | 10240 | `config.json` |
| `sliding_window` | 1024 | `config.json` |
| `sliding_window_pattern` | 6 | `config.json` |
| `max_position_embeddings` | 131072 | `config.json` |
| `rope_theta` | 1 000 000 | global base (full-attention) |
| `rope_local_base_freq` | 10 000 | sliding-window base |
| `query_pre_attn_scalar` | 256 | explicit scale = head_dim |

**Global-attention layer indices** (0-indexed): every 6th layer is global (1-indexed `%6==0`), giving indices `[5, 11, 17, 23, 29]` in a 34-layer model. The final chunk contains only sliding layers `[30, 31, 32, 33]`.

**Chunk decomposition** (6 chunks):

| Chunk | Sliding layers | Global layers |
|---|---|---|
| chunk1 | 0, 1, 2, 3, 4 | 5 |
| chunk2 | 6, 7, 8, 9, 10 | 11 |
| chunk3 | 12, 13, 14, 15, 16 | 17 |
| chunk4 | 18, 19, 20, 21, 22 | 23 |
| chunk5 | 24, 25, 26, 27, 28 | 29 |
| chunk6 | 30, 31, 32, 33 | (none) |

**Per-pattern K/V output shape contract:**

- `K_sliding_out` / `V_sliding_out`: `[num_sliding_in_chunk, num_kv_heads, sliding_window, head_dim]` = `[5 or 4, 4, 1024, 256]`
- `K_full_out` / `V_full_out`: `[num_global_in_chunk, num_kv_heads, context_length, head_dim]` = `[1, 4, 16384, 256]` (absent for chunk6)

This is the key difference from gemma4-e2b's convention. In gemma4-e2b, `torch.stack` runs over all layers in the chunk with uniform shape because every layer's head_dim matches. In Gemma 3, sliding rows are 1024-wide and global rows are 16384-wide — they cannot share a single stacked tensor. Separate output streams solve this without padding.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `conversion/models/gemma3.py` | Create | Gemma 3 config, model loader, weight extraction, RoPE table generation |
| `conversion/models/gemma3_swa_chunks.py` | Create | 6-chunk decode graph with per-pattern output streams |
| `conversion/models/gemma3_prefill_chunks.py` | Create | 6-chunk prefill graph at `PREFILL_N=4096` |
| `conversion/build_mocha_bundle.py` | Modify | Add `--gemma3-4b-16k` preset (additive only) |
| `conversion/mocha_validate.py` | Modify | Extend to enforce per-pattern output stream contract |

---

## Task 1: Create `conversion/models/gemma3.py`

**File:** Create `conversion/models/gemma3.py`

**Why:** Gemma 3 4B shares the transformer skeleton with gemma4-e2b but has a strictly simpler architecture. Documenting the differences explicitly prevents future contributors from copying gemma4-specific complexity. Key differences from `gemma4.py`:

- No `global_head_dim` (not a fused-head model). All layers use `head_dim=256`.
- No `num_kv_shared_layers` / KV sharing. Every layer owns its own K/V.
- No `hidden_size_per_layer_input` / per-layer embeddings (`embed_tokens_per_layer`, `per_layer_model_projection`).
- No `final_logit_softcapping`.
- No `layer_scalar` learnable parameter per layer.
- Two separate RoPE bases: sliding base `rope_local_base_freq=10_000`, global base `rope_theta=1_000_000`.
- `query_pre_attn_scalar=256` means the effective attention scale is `1/sqrt(256)=0.0625`. The attention computation uses `attn_weights / query_pre_attn_scalar` before softmax (equivalently, `q * (1/sqrt(head_dim))` pre-scale).
- Uses SiLU (GeLU approximation is not used in Gemma 3).
- 2 RMSNorms per layer (input + post-attention), not 4 (Gemma 4's sandwich norm).

- [ ] **Step 1.1: Write the config dry-run test**

Create `conversion/tests/test_gemma3_config.py`:

```python
"""Test Gemma3Config shape derivation without loading weights."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.gemma3 import Gemma3Config


def test_global_layer_indices():
    cfg = Gemma3Config(num_hidden_layers=34, sliding_window_pattern=6)
    assert cfg.global_layer_indices == [5, 11, 17, 23, 29], (
        f"Expected [5,11,17,23,29], got {cfg.global_layer_indices}"
    )


def test_is_global_attention():
    cfg = Gemma3Config(num_hidden_layers=34, sliding_window_pattern=6)
    # Every 6th layer (1-indexed) is global → 0-indexed: 5,11,17,23,29
    for i in [5, 11, 17, 23, 29]:
        assert cfg.is_global_attention(i), f"Layer {i} should be global"
    for i in [0, 1, 2, 3, 4, 6, 7, 30, 33]:
        assert not cfg.is_global_attention(i), f"Layer {i} should be sliding"


def test_query_pre_attn_scalar():
    cfg = Gemma3Config()
    assert cfg.query_pre_attn_scalar == 256
    assert abs(cfg.attn_scale - (1.0 / 256.0 ** 0.5)) < 1e-6


def test_chunk_topology():
    cfg = Gemma3Config(num_hidden_layers=34, sliding_window_pattern=6)
    topology = cfg.derive_chunk_topology()
    assert len(topology) == 6, f"Expected 6 chunks, got {len(topology)}"
    # Verify all 34 layers covered exactly once
    all_layers = []
    for chunk in topology:
        all_layers.extend(chunk["sliding_layers"])
        all_layers.extend(chunk["global_layers"])
    assert sorted(all_layers) == list(range(34)), (
        f"Topology does not cover layers 0-33 exactly once: {sorted(all_layers)}"
    )
    # chunk1 should have 5 sliding + 1 global
    assert topology[0]["sliding_layers"] == [0, 1, 2, 3, 4]
    assert topology[0]["global_layers"] == [5]
    # chunk6 should have 4 sliding + 0 global
    assert topology[5]["sliding_layers"] == [30, 31, 32, 33]
    assert topology[5]["global_layers"] == []


def test_rope_table_shapes():
    """Verify derived RoPE table shapes without computing the actual values."""
    cfg = Gemma3Config(
        num_hidden_layers=34,
        head_dim=256,
        sliding_window_pattern=6,
        rope_theta=1_000_000,
        rope_local_base_freq=10_000,
    )
    context_length = 16384
    # sliding: (context_length, head_dim) using local base
    expected_sliding_shape = (context_length, cfg.head_dim)
    # full: (context_length, head_dim) using global base
    expected_full_shape = (context_length, cfg.head_dim)
    assert cfg.rope_table_shape(context_length, "sliding") == expected_sliding_shape
    assert cfg.rope_table_shape(context_length, "full") == expected_full_shape


if __name__ == "__main__":
    test_global_layer_indices()
    test_is_global_attention()
    test_query_pre_attn_scalar()
    test_chunk_topology()
    test_rope_table_shapes()
    print("test_gemma3_config: all assertions passed")
```

- [ ] **Step 1.2: Run the test to confirm it fails**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_config.py
```

Expected: `ModuleNotFoundError: No module named 'models.gemma3'`.

- [ ] **Step 1.3: Implement `conversion/models/gemma3.py`**

Create `/Users/chriskarani/Downloads/CoreML-LLM-main/conversion/models/gemma3.py`:

```python
"""Gemma 3 4B text decoder for CoreML-LLM.

Architecture vs gemma4.py differences:
- head_dim=256 for ALL layers (no fused-head / global_head_dim split).
- No KV sharing (every layer owns K/V).
- No per-layer embeddings (no embed_tokens_per_layer, per_layer_model_projection).
- No final_logit_softcapping.
- No layer_scalar.
- Two separate RoPE bases:
    sliding: rope_local_base_freq=10_000
    global:  rope_theta=1_000_000
- query_pre_attn_scalar=256 → attn_scale = 1/sqrt(256).
- SiLU activation (not GELU).
- 2 RMSNorms per layer (input, post_feedforward), not 4.
- GQA: num_attention_heads=8, num_key_value_heads=4, head_dim=256.
"""
from __future__ import annotations

import gc
import json
import math
import os

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ane_ops import MODEL_DTYPE, ANERMSNorm, InModelArgmax, apply_rotary_pos_emb


class Gemma3Config:
    """Gemma 3 4B text decoder configuration."""

    def __init__(self, **kwargs):
        self.hidden_size = kwargs.get("hidden_size", 2560)
        self.num_hidden_layers = kwargs.get("num_hidden_layers", 34)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", 256)
        self.intermediate_size = kwargs.get("intermediate_size", 10240)
        self.vocab_size = kwargs.get("vocab_size", 262144)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.attention_bias = kwargs.get("attention_bias", False)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.bos_token_id = kwargs.get("bos_token_id", 2)
        self.eos_token_id = kwargs.get("eos_token_id", 1)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 131072)
        self.sliding_window = kwargs.get("sliding_window", 1024)
        self.sliding_window_pattern = kwargs.get("sliding_window_pattern", 6)

        # RoPE: two separate bases
        self.rope_theta = kwargs.get("rope_theta", 1_000_000)           # global attention
        self.rope_local_base_freq = kwargs.get("rope_local_base_freq", 10_000)  # sliding

        # query_pre_attn_scalar: Gemma 3 uses this instead of 1/sqrt(head_dim).
        # The effective attention scale is 1/sqrt(query_pre_attn_scalar).
        self.query_pre_attn_scalar = kwargs.get("query_pre_attn_scalar", 256)

        # Derived
        self.attn_scale = 1.0 / math.sqrt(self.query_pre_attn_scalar)

        # Context length (for conversion; not from HF config)
        self.context_length = kwargs.get("context_length", 16384)

    @property
    def global_layer_indices(self) -> list[int]:
        """0-indexed layer indices that use full (global) attention.

        Rule: (layer_index + 1) % sliding_window_pattern == 0.
        For num_hidden_layers=34, sliding_window_pattern=6 → [5, 11, 17, 23, 29].
        """
        return [
            i for i in range(self.num_hidden_layers)
            if (i + 1) % self.sliding_window_pattern == 0
        ]

    def is_global_attention(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.sliding_window_pattern == 0

    def rope_table_shape(self, context_length: int, attn_type: str) -> tuple[int, int]:
        """Return (context_length, head_dim) for the named RoPE table."""
        if attn_type not in {"sliding", "full"}:
            raise ValueError(f"attn_type must be 'sliding' or 'full', got {attn_type!r}")
        return (context_length, self.head_dim)

    def derive_chunk_topology(self) -> list[dict]:
        """Compute chunk topology from sliding_window_pattern.

        Returns a list of dicts:
          [{"name": "chunk1", "sliding_layers": [...], "global_layers": [...]}, ...]

        Strategy: group layers such that each chunk contains at most one global
        layer. Global layers act as natural boundaries: the chunk boundary falls
        immediately after the global layer. The last chunk collects any trailing
        sliding layers.
        """
        chunks = []
        sliding_buf: list[int] = []
        chunk_idx = 1
        for i in range(self.num_hidden_layers):
            if self.is_global_attention(i):
                chunks.append({
                    "name": f"chunk{chunk_idx}",
                    "sliding_layers": list(sliding_buf),
                    "global_layers": [i],
                })
                sliding_buf = []
                chunk_idx += 1
            else:
                sliding_buf.append(i)
        if sliding_buf:
            chunks.append({
                "name": f"chunk{chunk_idx}",
                "sliding_layers": list(sliding_buf),
                "global_layers": [],
            })
        return chunks

    @classmethod
    def from_json(cls, path: str) -> "Gemma3Config":
        with open(path) as f:
            d = json.load(f)
        # HF may wrap in text_config
        if "text_config" in d:
            d = d["text_config"]
        return cls(**d)


class Gemma3DecoderLayer(nn.Module):
    """Single Gemma 3 decoder layer.

    Differences from Gemma4DecoderLayer:
    - head_dim is uniform (256) for all layers.
    - No layer_scalar.
    - No per-layer input gating (no per_layer_input_gate / per_layer_projection).
    - 2 RMSNorms (input_layernorm, post_feedforward_layernorm), not 4.
    - SiLU activation.
    - QK normalisation via ANERMSNorm on Q and K per-head.
    - No attention bias.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        eps: float,
    ):
        super().__init__()
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        # Projections (Conv2d for ANE efficiency)
        self.q_proj = nn.Conv2d(hidden_size, q_dim, 1, bias=False, dtype=MODEL_DTYPE)
        self.k_proj = nn.Conv2d(hidden_size, kv_dim, 1, bias=False, dtype=MODEL_DTYPE)
        self.v_proj = nn.Conv2d(hidden_size, kv_dim, 1, bias=False, dtype=MODEL_DTYPE)
        self.o_proj = nn.Conv2d(q_dim, hidden_size, 1, bias=False, dtype=MODEL_DTYPE)

        # QK norms
        self.q_norm = ANERMSNorm(head_dim, eps=eps)
        self.k_norm = ANERMSNorm(head_dim, eps=eps)

        # MLP (SiLU gate)
        self.gate_proj = nn.Conv2d(hidden_size, intermediate_size, 1, bias=False, dtype=MODEL_DTYPE)
        self.up_proj = nn.Conv2d(hidden_size, intermediate_size, 1, bias=False, dtype=MODEL_DTYPE)
        self.down_proj = nn.Conv2d(intermediate_size, hidden_size, 1, bias=False, dtype=MODEL_DTYPE)

        # Norms (2 per layer, not 4)
        self.input_layernorm = ANERMSNorm(hidden_size, eps=eps)
        self.post_feedforward_layernorm = ANERMSNorm(hidden_size, eps=eps)


class Gemma3Model(nn.Module):
    """Gemma 3 4B text decoder."""

    def __init__(self, config: Gemma3Config) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        self.layers = nn.ModuleList([
            Gemma3DecoderLayer(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                intermediate_size=config.intermediate_size,
                eps=config.rms_norm_eps,
            )
            for _ in range(config.num_hidden_layers)
        ])

        self.norm = ANERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Conv2d(
            config.hidden_size, config.vocab_size, 1, bias=False, dtype=MODEL_DTYPE
        )
        self.argmax = InModelArgmax()

        # Precompute RoPE tables
        self._build_rope_caches(config)

    def _build_rope_caches(self, config: Gemma3Config) -> None:
        """Build cos/sin tables for sliding and global attention.

        Both tables have shape (context_length, head_dim).
        Sliding uses rope_local_base_freq=10_000.
        Global uses rope_theta=1_000_000.
        """
        ctx = config.context_length
        hd = config.head_dim

        def _make_table(theta: float) -> tuple[torch.Tensor, torch.Tensor]:
            inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
            t = torch.arange(ctx).float()
            freqs = torch.einsum("i,j->ij", t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)  # (ctx, hd)
            return emb.cos().to(MODEL_DTYPE), emb.sin().to(MODEL_DTYPE)

        cos_s, sin_s = _make_table(config.rope_local_base_freq)
        cos_f, sin_f = _make_table(config.rope_theta)

        self.register_buffer("cos_sliding", cos_s)
        self.register_buffer("sin_sliding", sin_s)
        self.register_buffer("cos_full", cos_f)
        self.register_buffer("sin_full", sin_f)

    @classmethod
    def from_pretrained(cls, model_path: str, context_length: int = 16384) -> "Gemma3Model":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path) as f:
            config_dict = json.load(f)
        if "text_config" in config_dict:
            config_dict = config_dict["text_config"]
        config_dict["context_length"] = context_length
        config = Gemma3Config(**config_dict)
        model = cls(config)
        model.load_weights(model_path)
        return model

    def load_weights(self, model_path: str) -> None:
        """Load weights from HuggingFace safetensors.

        Gemma 3 4B stores weights directly (no model.language_model prefix).
        """
        st_files = sorted(f for f in os.listdir(model_path) if f.endswith(".safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_path}")

        loaded = 0
        for st_file in st_files:
            filepath = os.path.join(model_path, st_file)
            state_dict = safetensors.torch.load_file(filepath)

            for hf_name, tensor in state_dict.items():
                local_name = self._map_weight_name(hf_name)
                if local_name is None:
                    continue

                tensor = tensor.to(MODEL_DTYPE)
                try:
                    parts = local_name.split(".")
                    target = self
                    for p in parts[:-1]:
                        target = getattr(target, p)
                    param_name = parts[-1]
                    param = getattr(target, param_name)
                    if param.dim() == 4 and tensor.dim() == 2:
                        tensor = tensor.unsqueeze(-1).unsqueeze(-1)
                    if param.shape != tensor.shape:
                        print(f"  Skip {hf_name}: shape mismatch {param.shape} vs {tensor.shape}")
                        continue
                    with torch.no_grad():
                        param.copy_(tensor)
                    loaded += 1
                except (AttributeError, RuntimeError):
                    pass

            del state_dict
            gc.collect()

        if self.config.tie_word_embeddings:
            embed_w = self.embed_tokens.weight.data.to(MODEL_DTYPE)
            self.lm_head.weight.data = embed_w.unsqueeze(-1).unsqueeze(-1)
            print("Tied lm_head weights to embed_tokens")

        print(f"Loaded {loaded} weight tensors")

    def _map_weight_name(self, hf_name: str) -> str | None:
        """Map HuggingFace weight name to local parameter name.

        Gemma 3 4B HF layout (no model.language_model prefix):
          model.embed_tokens.weight
          model.layers.<i>.self_attn.{q,k,v,o}_proj.weight
          model.layers.<i>.self_attn.{q,k}_norm.weight
          model.layers.<i>.mlp.{gate,up,down}_proj.weight
          model.layers.<i>.input_layernorm.weight
          model.layers.<i>.post_feedforward_layernorm.weight
          model.norm.weight
          lm_head.weight
        """
        # Strip "model." prefix
        if hf_name.startswith("model."):
            name = hf_name[len("model."):]
        else:
            name = hf_name

        if name == "embed_tokens.weight":
            return "embed_tokens.weight"
        if name == "norm.weight":
            return "norm.weight"
        if hf_name == "lm_head.weight":
            return "lm_head.weight"

        if name.startswith("layers."):
            parts = name.split(".")
            layer_idx = int(parts[1])
            rest = ".".join(parts[2:])

            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                if rest == f"self_attn.{proj}.weight":
                    return f"layers.{layer_idx}.{proj}.weight"
            for norm_name in ["q_norm", "k_norm"]:
                if rest == f"self_attn.{norm_name}.weight":
                    return f"layers.{layer_idx}.{norm_name}.weight"
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                if rest == f"mlp.{proj}.weight":
                    return f"layers.{layer_idx}.{proj}.weight"
            if rest == "input_layernorm.weight":
                return f"layers.{layer_idx}.input_layernorm.weight"
            if rest == "post_feedforward_layernorm.weight":
                return f"layers.{layer_idx}.post_feedforward_layernorm.weight"

        return None
```

- [ ] **Step 1.4: Run the config dry-run test to confirm it passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_config.py
```

Expected output: `test_gemma3_config: all assertions passed`

- [ ] **Step 1.5: Run the export dry-run for RoPE shapes**

```python
# Inline verification (no weights needed):
# python -c "..."
python3 -c "
import sys; sys.path.insert(0, 'conversion')
from models.gemma3 import Gemma3Config
cfg = Gemma3Config(context_length=16384)
print('cos_sliding shape:', cfg.rope_table_shape(16384, 'sliding'))
print('cos_full shape:', cfg.rope_table_shape(16384, 'full'))
print('global_layers:', cfg.global_layer_indices)
print('chunk count:', len(cfg.derive_chunk_topology()))
for c in cfg.derive_chunk_topology():
    print(c['name'], 'sliding=', c['sliding_layers'], 'global=', c['global_layers'])
"
```

Expected output:
```
cos_sliding shape: (16384, 256)
cos_full shape: (16384, 256)
global_layers: [5, 11, 17, 23, 29]
chunk count: 6
chunk1 sliding= [0, 1, 2, 3, 4] global= [5]
chunk2 sliding= [6, 7, 8, 9, 10] global= [11]
chunk3 sliding= [12, 13, 14, 15, 16] global= [17]
chunk4 sliding= [18, 19, 20, 21, 22] global= [23]
chunk5 sliding= [24, 25, 26, 27, 28] global= [29]
chunk6 sliding= [30, 31, 32, 33] global= []
```

---

## Task 2: Create `conversion/models/gemma3_swa_chunks.py`

**File:** Create `conversion/models/gemma3_swa_chunks.py`

**Why:** This is the decode graph that runs per-token inference. Each of the 6 chunks processes its assigned layer range and emits updated K/V in two separately-shaped tensors — one for sliding layers, one for global layers. This is the critical departure from gemma4-e2b's `torch.stack`-over-all-layers convention.

**Output stream shape contract:**

For a chunk with `n_sliding` sliding layers and `n_global` global layers:
- `K_sliding_out`: `[n_sliding, num_kv_heads, sliding_window, head_dim]`
- `V_sliding_out`: `[n_sliding, num_kv_heads, sliding_window, head_dim]`
- `K_full_out`: `[n_global, num_kv_heads, context_length, head_dim]`
- `V_full_out`: `[n_global, num_kv_heads, context_length, head_dim]`

For chunk6 (n_global=0), `K_full_out` and `V_full_out` are zero-sized placeholders with shape `[0, num_kv_heads, context_length, head_dim]`. The Swift driver reads `globalLayerCount(forChunkIndex:)` from the manifest topology to know whether to bind these outputs.

**Attention computation:** Gemma 3 uses explicit scale `attn_scale = 1/sqrt(query_pre_attn_scalar)` — NOT `1/sqrt(head_dim)`. This must be applied as `attn_weights = torch.matmul(q, K_expanded.transpose(-1, -2)) * attn_scale` (or Q pre-scaled by `attn_scale**0.5`).

**Risk:** `query_pre_attn_scalar=256` in float16 produces `attn_scale=0.0625`. Coremltools may fold this constant differently from Gemma 4's approach. Verify against a randomly-initialized single-layer model before full conversion (Task 2 Step 5).

- [ ] **Step 2.1: Write the shape verification test**

Create `conversion/tests/test_gemma3_swa_chunks.py`:

```python
"""Shape verification for Gemma3 SWA decode chunks using a tiny random model."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from models.gemma3 import Gemma3Config, Gemma3Model
from models.gemma3_swa_chunks import (
    Gemma3SWAChunk,
    make_all_chunks,
)

# Use a tiny model to keep the test fast (4 layers, pattern=2 → globals at [1, 3])
TINY_CFG_KWARGS = dict(
    num_hidden_layers=4,
    sliding_window_pattern=2,
    hidden_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=256,
    context_length=8,
    sliding_window=4,
)


def make_tiny_model():
    torch.manual_seed(42)
    cfg = Gemma3Config(**TINY_CFG_KWARGS)
    model = Gemma3Model(cfg)
    model.eval()
    return model


def test_chunk_output_shapes():
    """Each chunk emits K_sliding_out/V_sliding_out and K_full_out/V_full_out
    with the correct per-pattern shapes (not mixed into one stacked tensor)."""
    model = make_tiny_model()
    cfg = model.config
    topology = cfg.derive_chunk_topology()
    # tiny topology: 2 chunks — chunk1=[0,1] (1 sliding+1 global), chunk2=[2,3] (1 sliding+1 global)

    hidden = cfg.hidden_size
    ctx = cfg.context_length
    W = cfg.sliding_window
    num_kv = cfg.num_key_value_heads
    hd = cfg.head_dim

    for chunk_idx, chunk_info in enumerate(topology):
        chunk = make_all_chunks(model)[chunk_idx]
        n_sliding = len(chunk_info["sliding_layers"])
        n_global = len(chunk_info["global_layers"])

        # Build dummy inputs
        cos_s = model.cos_sliding[:1].unsqueeze(0).unsqueeze(0)  # (1,1,1,hd)
        sin_s = model.sin_sliding[:1].unsqueeze(0).unsqueeze(0)
        cos_f = model.cos_full[:1].unsqueeze(0).unsqueeze(0)
        sin_f = model.sin_full[:1].unsqueeze(0).unsqueeze(0)

        K_sliding_in = torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16)
        V_sliding_in = torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16)
        K_full_in = torch.zeros(n_global, num_kv, ctx, hd, dtype=torch.float16)
        V_full_in = torch.zeros(n_global, num_kv, ctx, hd, dtype=torch.float16)

        causal_mask_full = torch.zeros(1, 1, 1, ctx, dtype=torch.float16)
        causal_mask_sliding = torch.zeros(1, 1, 1, W, dtype=torch.float16)
        update_mask = torch.zeros(1, 1, ctx, 1, dtype=torch.float16)
        hidden_states = torch.zeros(1, 1, hidden, dtype=torch.float16)

        with torch.no_grad():
            outputs = chunk(
                hidden_states,
                causal_mask_full,
                causal_mask_sliding,
                update_mask,
                cos_s, sin_s, cos_f, sin_f,
                K_sliding_in, V_sliding_in,
                K_full_in, V_full_in,
            )

        hidden_out, K_sliding_out, V_sliding_out, K_full_out, V_full_out = outputs

        assert hidden_out.shape == (1, 1, hidden), (
            f"chunk{chunk_idx+1} hidden_out shape {hidden_out.shape}"
        )
        assert K_sliding_out.shape == (n_sliding, num_kv, W, hd), (
            f"chunk{chunk_idx+1} K_sliding_out shape {K_sliding_out.shape}, "
            f"expected ({n_sliding}, {num_kv}, {W}, {hd})"
        )
        assert V_sliding_out.shape == (n_sliding, num_kv, W, hd), (
            f"chunk{chunk_idx+1} V_sliding_out shape {V_sliding_out.shape}"
        )
        assert K_full_out.shape == (n_global, num_kv, ctx, hd), (
            f"chunk{chunk_idx+1} K_full_out shape {K_full_out.shape}, "
            f"expected ({n_global}, {num_kv}, {ctx}, {hd})"
        )
        assert V_full_out.shape == (n_global, num_kv, ctx, hd), (
            f"chunk{chunk_idx+1} V_full_out shape {V_full_out.shape}"
        )

    print("test_chunk_output_shapes: passed")


def test_last_chunk_has_no_global_outputs():
    """chunk6 (trailing sliding-only) should emit K_full_out with shape [0, ...]."""
    model = make_tiny_model()
    cfg = model.config
    topology = cfg.derive_chunk_topology()

    # For tiny model with pattern=2, all chunks have 1 global layer.
    # Build a 5-layer model with pattern=6 to get a trailing sliding-only chunk.
    cfg2 = Gemma3Config(
        num_hidden_layers=7,
        sliding_window_pattern=6,
        hidden_size=64, num_attention_heads=4, num_kv_heads=2,
        head_dim=16, intermediate_size=128, vocab_size=256,
        context_length=8, sliding_window=4,
    )
    torch.manual_seed(42)
    model2 = Gemma3Model(cfg2)
    model2.eval()
    topology2 = cfg2.derive_chunk_topology()
    # chunk1: layers 0-5 (5 sliding + 1 global), chunk2: layers 6 (1 sliding, 0 global)
    last_chunk_info = topology2[-1]
    assert last_chunk_info["global_layers"] == [], (
        f"Expected no global layers in last chunk, got {last_chunk_info}"
    )
    last_chunk = make_all_chunks(model2)[-1]

    n_sliding = len(last_chunk_info["sliding_layers"])
    n_global = 0
    W = cfg2.sliding_window
    ctx = cfg2.context_length
    num_kv = cfg2.num_key_value_heads
    hd = cfg2.head_dim
    hidden = cfg2.hidden_size

    cos_s = model2.cos_sliding[:1].unsqueeze(0).unsqueeze(0)
    sin_s = model2.sin_sliding[:1].unsqueeze(0).unsqueeze(0)
    cos_f = model2.cos_full[:1].unsqueeze(0).unsqueeze(0)
    sin_f = model2.sin_full[:1].unsqueeze(0).unsqueeze(0)

    K_sliding_in = torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16)
    V_sliding_in = torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16)
    K_full_in = torch.zeros(0, num_kv, ctx, hd, dtype=torch.float16)
    V_full_in = torch.zeros(0, num_kv, ctx, hd, dtype=torch.float16)

    with torch.no_grad():
        _, _, _, K_full_out, V_full_out = last_chunk(
            torch.zeros(1, 1, hidden, dtype=torch.float16),
            torch.zeros(1, 1, 1, ctx, dtype=torch.float16),
            torch.zeros(1, 1, 1, W, dtype=torch.float16),
            torch.zeros(1, 1, ctx, 1, dtype=torch.float16),
            cos_s, sin_s, cos_f, sin_f,
            K_sliding_in, V_sliding_in,
            K_full_in, V_full_in,
        )
    assert K_full_out.shape[0] == 0, f"Expected 0 global outputs, got {K_full_out.shape}"
    print("test_last_chunk_has_no_global_outputs: passed")


if __name__ == "__main__":
    test_chunk_output_shapes()
    test_last_chunk_has_no_global_outputs()
    print("test_gemma3_swa_chunks: all assertions passed")
```

- [ ] **Step 2.2: Run the test to confirm it fails**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_swa_chunks.py
```

Expected: `ModuleNotFoundError: No module named 'models.gemma3_swa_chunks'`

- [ ] **Step 2.3: Implement `conversion/models/gemma3_swa_chunks.py`**

The key implementation points for `gemma3_swa_chunks.py`:

**`_run_layer_gemma3` function:**
- Takes layer, layer_idx, is_global_attention flag, hidden_states, cos_s/sin_s/cos_f/sin_f, causal_mask_full, causal_mask_sliding, update_mask, K_sliding_slot/V_sliding_slot (or None), K_full_slot/V_full_slot (or None), config.
- Q shape: `(1, num_heads, 1, head_dim)` — same for all layers (no head_dim branching).
- K/V shape: `(1, num_kv_heads, 1, head_dim)` before caching.
- After `q_norm` / `k_norm`: apply RoPE using `cos_s/sin_s` for sliding, `cos_f/sin_f` for global.
- Cache update (global layers): mask-based write into `(1, num_kv_heads, ctx, head_dim)`.
- Cache update (sliding layers): shift-based update: `torch.cat([K_sliding_slot[:, :, 1:, :], k_new], dim=2)`.
- GQA: `K_expanded = K_for_attn.repeat_interleave(n_rep, dim=1)` where `n_rep = num_heads // num_kv_heads`.
- Attention scale: `attn_weights = torch.matmul(q, K_expanded.transpose(-1, -2)) * config.attn_scale`.
- MLP: SiLU (`F.silu`) gate activation. No `approximate="tanh"`.
- Residual pattern: 2 residuals (attention block + MLP block). No sandwich norm.
- Returns: `(hidden_states, K_out_or_None, V_out_or_None, is_global_flag)`.

**`Gemma3SWAChunk` class:**
- `__init__(self, model, chunk_info)`: takes the chunk dict `{"name": ..., "sliding_layers": [...], "global_layers": [...]}`.
- `forward(hidden_states, causal_mask_full, causal_mask_sliding, update_mask, cos_s, sin_s, cos_f, sin_f, K_sliding_in, V_sliding_in, K_full_in, V_full_in)`.
- Internal loop over layers, routing each to `_run_layer_gemma3`.
- After the loop, `torch.stack(sliding_outs)` → `K_sliding_out` of shape `[n_sliding, num_kv_heads, W, head_dim]`.
- After the loop, `torch.stack(global_outs)` → `K_full_out` of shape `[n_global, num_kv_heads, ctx, head_dim]`.
- If `n_global == 0`, emit `torch.zeros(0, num_kv_heads, ctx, head_dim)` as placeholder.
- Returns `(hidden_states, K_sliding_out, V_sliding_out, K_full_out, V_full_out)`.

**`make_all_chunks(model)` factory:**
- Returns `[Gemma3SWAChunk(model, chunk_info) for chunk_info in model.config.derive_chunk_topology()]`.

The last chunk (chunk6) that has `global_layers=[]` still emits `K_full_out` and `V_full_out` as zero-dim tensors. The Swift driver reads `globalLayerCount(forChunkIndex: 5)` from the manifest (returns 0) and skips binding those outputs.

- [ ] **Step 2.4: Run the shape verification test to confirm it passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_swa_chunks.py
```

Expected output:
```
test_chunk_output_shapes: passed
test_last_chunk_has_no_global_outputs: passed
test_gemma3_swa_chunks: all assertions passed
```

- [ ] **Step 2.5: Verify `query_pre_attn_scalar` handling on tiny model**

```bash
python3 -c "
import torch, sys
sys.path.insert(0, 'conversion')
from models.gemma3 import Gemma3Config, Gemma3Model
from models.gemma3_swa_chunks import make_all_chunks

torch.manual_seed(42)
cfg = Gemma3Config(num_hidden_layers=2, sliding_window_pattern=2,
                   hidden_size=64, num_attention_heads=4, num_kv_heads=2,
                   head_dim=16, intermediate_size=128, vocab_size=256,
                   context_length=4, sliding_window=4)
model = Gemma3Model(cfg)
model.eval()
chunks = make_all_chunks(model)
hs = torch.zeros(1,1,64,dtype=torch.float16)
cm_f = torch.zeros(1,1,1,4,dtype=torch.float16)
cm_s = torch.zeros(1,1,1,4,dtype=torch.float16)
um = torch.zeros(1,1,4,1,dtype=torch.float16)
cos_s = model.cos_sliding[:1].unsqueeze(0).unsqueeze(0)
sin_s = model.sin_sliding[:1].unsqueeze(0).unsqueeze(0)
cos_f = model.cos_full[:1].unsqueeze(0).unsqueeze(0)
sin_f = model.sin_full[:1].unsqueeze(0).unsqueeze(0)
Ksi = torch.zeros(1,2,4,16,dtype=torch.float16)
Vsi = torch.zeros(1,2,4,16,dtype=torch.float16)
Kfi = torch.zeros(1,2,4,16,dtype=torch.float16)
Vfi = torch.zeros(1,2,4,16,dtype=torch.float16)
with torch.no_grad():
    out = chunks[0](hs, cm_f, cm_s, um, cos_s, sin_s, cos_f, sin_f, Ksi, Vsi, Kfi, Vfi)
print('forward pass OK, hidden_out shape:', out[0].shape)
print('K_sliding_out finite:', out[1].isfinite().all().item())
print('K_full_out finite:', out[3].isfinite().all().item())
"
```

Expected: `forward pass OK`, both `finite: True`. If NaN appears in K/V outputs, the `attn_scale` float16 overflow bug is present — revisit the scale application order (apply before `matmul`, not after).

---

## Task 3: Create `conversion/models/gemma3_prefill_chunks.py`

**File:** Create `conversion/models/gemma3_prefill_chunks.py`

**Why:** Prefill processes a batch of N tokens in one forward pass, producing K/V outputs that the Swift driver writes into the KV cache before starting token-by-token decode. Phase 1 uses `PREFILL_N=4096` (Option P1 from the spec §4.4). Prior-KV inputs (`K_prior_in` / `V_prior_in`) are NOT included in this plan; that's the deferred Option P2 (lessons.md:21).

**Key shape differences from decode:**
- `hidden_states`: `(1, PREFILL_N, hidden_size)` not `(1, 1, hidden_size)`.
- Q/K/V: `(1, num_heads, PREFILL_N, head_dim)` not `(1, num_heads, 1, head_dim)`.
- K/V outputs per layer: `(1, num_kv_heads, PREFILL_N, head_dim)` — Swift writes these into the arena.
- `cos_s / sin_s`: `(1, 1, PREFILL_N, head_dim)` — all N positions' RoPE.
- Causal mask: `(1, 1, PREFILL_N, PREFILL_N)` — within-batch triangular mask.
- The last chunk additionally outputs `token_id` / `token_logit` for the first generated token.

**PREFILL_N=4096 memory note:** The causal mask at 4096 is `4096 × 4096 × 2 bytes = 32 MB`. This matches the memory budget in spec §3 ("manageable") but should be confirmed at device time.

**Output per chunk**: each prefill chunk emits K/V for all its layers as individual tensors (one pair per layer). This matches gemma4-e2b's prefill convention and avoids `torch.stack` entirely — prefill K/V has shape `(1, num_kv_heads, PREFILL_N, head_dim)` uniformly across all layers (both sliding and global layers produce N-position K/V because the causal mask is within-batch only).

- [ ] **Step 3.1: Write the shape verification test**

Create `conversion/tests/test_gemma3_prefill_chunks.py`:

```python
"""Shape verification for Gemma 3 prefill chunks using a tiny random model."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from models.gemma3 import Gemma3Config, Gemma3Model
from models.gemma3_prefill_chunks import make_all_prefill_chunks, PREFILL_N

TINY_CFG = dict(
    num_hidden_layers=4,
    sliding_window_pattern=2,
    hidden_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=256,
    context_length=8,
    sliding_window=4,
)
TINY_PREFILL_N = 8  # overridden for tiny model via monkeypatch


def test_prefill_kv_output_shapes():
    """Each prefill chunk emits one K/V pair per layer with shape
    (1, num_kv_heads, PREFILL_N, head_dim), regardless of sliding vs global."""
    torch.manual_seed(42)
    cfg = Gemma3Config(**TINY_CFG)
    model = Gemma3Model(cfg)
    model.eval()
    topology = cfg.derive_chunk_topology()
    prefill_chunks = make_all_prefill_chunks(model, prefill_n=TINY_PREFILL_N)

    hidden = cfg.hidden_size
    num_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    N = TINY_PREFILL_N

    hidden_states = torch.zeros(1, N, hidden, dtype=torch.float16)
    causal_mask = torch.zeros(1, 1, N, N, dtype=torch.float16)
    cos_s = model.cos_sliding[:N].unsqueeze(0).unsqueeze(0)
    sin_s = model.sin_sliding[:N].unsqueeze(0).unsqueeze(0)
    cos_f = model.cos_full[:N].unsqueeze(0).unsqueeze(0)
    sin_f = model.sin_full[:N].unsqueeze(0).unsqueeze(0)

    for chunk_idx, (chunk_info, prefill_chunk) in enumerate(zip(topology, prefill_chunks)):
        total_layers = len(chunk_info["sliding_layers"]) + len(chunk_info["global_layers"])
        is_last = chunk_idx == len(topology) - 1

        if chunk_idx == 0:
            inputs = (hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f)
        elif is_last:
            last_pos_mask = torch.zeros(1, N, 1, dtype=torch.float16)
            last_pos_mask[:, N - 1, 0] = 1.0
            inputs = (hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f, last_pos_mask)
        else:
            inputs = (hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f)

        with torch.no_grad():
            outputs = prefill_chunk(*inputs)

        # Outputs: hidden_states_out, then pairs (K0, V0), (K1, V1), ...
        # For the last chunk: (token_id, token_logit) instead.
        if is_last:
            token_id, token_logit = outputs
            assert token_id.shape[0] == 1, f"token_id shape {token_id.shape}"
        else:
            hidden_out = outputs[0]
            kv_outputs = outputs[1:]  # 2*total_layers tensors
            assert len(kv_outputs) == 2 * total_layers, (
                f"chunk{chunk_idx+1} expected {2*total_layers} K/V outputs, got {len(kv_outputs)}"
            )
            for j in range(0, len(kv_outputs), 2):
                K_j = kv_outputs[j]
                V_j = kv_outputs[j + 1]
                assert K_j.shape == (1, num_kv, N, hd), (
                    f"chunk{chunk_idx+1} K{j//2} shape {K_j.shape}, "
                    f"expected (1, {num_kv}, {N}, {hd})"
                )
            # Update hidden_states for next chunk
            hidden_states = hidden_out

    print("test_prefill_kv_output_shapes: passed")


if __name__ == "__main__":
    test_prefill_kv_output_shapes()
    print("test_gemma3_prefill_chunks: all assertions passed")
```

- [ ] **Step 3.2: Run the test to confirm it fails**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_prefill_chunks.py
```

Expected: `ModuleNotFoundError: No module named 'models.gemma3_prefill_chunks'`

- [ ] **Step 3.3: Implement `conversion/models/gemma3_prefill_chunks.py`**

The module exposes:
- `PREFILL_N = 4096` module-level constant (overrideable via `make_all_prefill_chunks(model, prefill_n=...)` for tests).
- `_run_layer_prefill_gemma3(layer, layer_idx, hidden_states, cos_s, sin_s, cos_f, sin_f, causal_mask, config)` — runs one layer on batched input. Returns `(hidden_states, K_new, V_new)` where K/V have shape `(1, num_kv_heads, N, head_dim)`.
- `Gemma3PrefillChunk` — base class for non-final chunks: `forward(hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f)` returns `(hidden_states_out, K0, V0, K1, V1, ...)`.
- `Gemma3PrefillFinalChunk` — final chunk with `norm + lm_head + argmax`. `forward(hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f, last_position_mask)` returns `(token_id, token_logit)`.
- `make_all_prefill_chunks(model, prefill_n=PREFILL_N)` factory.

The `_run_layer_prefill_gemma3` function mirrors `_run_layer_gemma3` from the decode module but:
- Input shape `(1, N, hidden)`.
- Q/K/V projection output reshaped to `(1, num_heads, N, head_dim)`.
- Causal mask is `(1, 1, N, N)` — within-batch triangular.
- No cache state (no `K_in` / `K_out` update); outputs raw `K_new` for Swift to cache.
- `attn_scale = config.attn_scale`.
- QK norms applied per-token: reshape to `(N, num_heads, head_dim)`, apply `q_norm`, reshape back.

- [ ] **Step 3.4: Run the shape verification test to confirm it passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_prefill_chunks.py
```

Expected output:
```
test_prefill_kv_output_shapes: passed
test_gemma3_prefill_chunks: all assertions passed
```

---

## Task 4: Add `--gemma3-4b-16k` preset to `build_mocha_bundle.py`

**File:** Modify `conversion/build_mocha_bundle.py`

**Why:** The build script is the user-facing entry point. The `--gemma3-4b-16k` preset auto-derives `chunk_topology` and emits the complete `runtime_manifest.json` so the Mocha Swift driver can load the bundle. TurboQuant is disabled by default (Plan 10 adds the TQ preset).

**Changes (strictly additive):**
1. Add `build_gemma3_text_bundle(...)` function (analogous to `build_gemma4_text_bundle`).
2. Add `build_gemma3_validation(...)` function using the Gemma 3 prefill chunks.
3. Add `--gemma3-4b-16k` CLI argument.
4. Wire the preset into `main()`.

**No changes** to any existing gemma4/qwen code path.

- [ ] **Step 4.1: Write the dry-run manifest emission test**

Create `conversion/tests/test_gemma3_manifest_emission.py`:

```python
"""Verify that build_mocha_bundle.py --gemma3-4b-16k emits the correct manifest
without loading HF weights (dry-run using config-only mode)."""
import json
import sys, os
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.gemma3 import Gemma3Config
from models.gemma3_manifest_builder import build_gemma3_manifest


def test_manifest_fields():
    """The emitted manifest has all fields required by the Mocha Swift driver."""
    cfg = Gemma3Config(context_length=16384)
    topology = cfg.derive_chunk_topology()

    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )

    # Required top-level fields
    assert manifest["format_version"] == 1
    assert manifest["model_name"] == "gemma3-4b-16k"
    assert manifest["architecture"] == "gemma3"
    assert manifest["runtime_mode"] == "chunked_swa"
    assert manifest["context_length"] == 16384
    assert manifest["sliding_window"] == 1024
    assert manifest["hidden_size"] == 2560
    assert manifest["num_layers"] == 34
    assert manifest["head_dim"] == 256
    assert manifest["num_kv_heads"] == 4
    assert manifest["rope_dim"] == 256

    # hybrid_attention section
    ha = manifest["hybrid_attention"]
    assert ha["window_size"] == 1024
    assert ha["full_attention_layers"] == [5, 11, 17, 23, 29]

    # chunk_topology section
    ct = manifest["chunk_topology"]
    assert ct["format_version"] == 1
    assert len(ct["chunks"]) == 6
    chunk1 = ct["chunks"][0]
    assert chunk1["name"] == "chunk1"
    assert chunk1["sliding_layers"] == [0, 1, 2, 3, 4]
    assert chunk1["global_layers"] == [5]
    chunk6 = ct["chunks"][5]
    assert chunk6["sliding_layers"] == [30, 31, 32, 33]
    assert chunk6["global_layers"] == []

    # decode and prefill sections
    assert manifest["decode"]["chunks"] == [f"chunk{i}.mlmodelc" for i in range(1, 7)]
    assert manifest["prefill"]["chunks"] == [f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)]
    assert manifest["prefill"]["sequence_length"] == 4096

    # turbo_quant is absent by default
    assert "turbo_quant" not in manifest

    print("test_manifest_fields: passed")


def test_manifest_json_roundtrip():
    """The manifest JSON is valid and round-trips through json.loads."""
    cfg = Gemma3Config(context_length=16384)
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )
    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
        json.dump(manifest, f, indent=2)
        tmp_path = f.name
    try:
        with open(tmp_path) as f:
            loaded = json.load(f)
        assert loaded["model_name"] == "gemma3-4b-16k"
        print("test_manifest_json_roundtrip: passed")
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    test_manifest_fields()
    test_manifest_json_roundtrip()
    print("test_gemma3_manifest_emission: all assertions passed")
```

Note: this test imports a small helper `models/gemma3_manifest_builder.py` (a pure Python dict-builder, no torch) that `build_mocha_bundle.py` also calls. This separation keeps the manifest schema testable without a full model load.

- [ ] **Step 4.2: Run the test to confirm it fails**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_manifest_emission.py
```

Expected: `ModuleNotFoundError: No module named 'models.gemma3_manifest_builder'`

- [ ] **Step 4.3: Create `conversion/models/gemma3_manifest_builder.py`**

A pure-Python helper that takes a `Gemma3Config` and returns the manifest dict:

```python
"""Pure-Python manifest dict builder for Gemma 3 bundles.

No torch dependency — can be imported for dry-run tests and by
build_mocha_bundle.py without loading the model.
"""
from __future__ import annotations


def build_gemma3_manifest(
    *,
    model_name: str,
    config,  # Gemma3Config
    context_length: int,
    decode_artifacts: list[str],
    prefill_artifacts: list[str],
    prefill_sequence_length: int,
    tokenizer_path: str = "hf_model",
    validation: dict | None = None,
    turbo_quant: dict | None = None,
) -> dict:
    """Return the runtime_manifest.json dict for a Gemma 3 bundle."""
    topology = config.derive_chunk_topology()

    manifest: dict = {
        "format_version": 1,
        "model_name": model_name,
        "architecture": "gemma3",
        "runtime_mode": "chunked_swa",
        "context_length": context_length,
        "sliding_window": config.sliding_window,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_hidden_layers,
        "head_dim": config.head_dim,
        "num_kv_heads": config.num_key_value_heads,
        "rope_dim": config.head_dim,  # rope_dim == head_dim for Gemma 3 (no fused-head)
        "vocab_size": config.vocab_size,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "tokenizer": {"path": tokenizer_path},
        "hybrid_attention": {
            "window_size": config.sliding_window,
            "full_attention_layers": config.global_layer_indices,
        },
        "chunk_topology": {
            "format_version": 1,
            "chunks": [
                {
                    "name": chunk["name"],
                    "sliding_layers": chunk["sliding_layers"],
                    "global_layers": chunk["global_layers"],
                }
                for chunk in topology
            ],
        },
        "decode": {
            "chunks": decode_artifacts,
        },
        "prefill": {
            "chunks": prefill_artifacts,
            "sequence_length": prefill_sequence_length,
        },
    }

    if validation:
        manifest["validation"] = validation
    if turbo_quant:
        manifest["turbo_quant"] = turbo_quant

    return manifest
```

- [ ] **Step 4.4: Add `build_gemma3_text_bundle` to `build_mocha_bundle.py`**

After the closing brace of `build_gemma4_text_bundle`, insert:

```python
def build_gemma3_validation(model, model_path: Path, prefill_n: int = 4096, prompt: str = "Hello") -> dict:
    """Compute golden_first_token for a Gemma 3 bundle using prefill chunks.

    Requires HF weights to be loaded. When weights are unavailable, the caller
    should pass validation=None to skip this step.
    """
    from transformers import AutoTokenizer
    from models.gemma3_prefill_chunks import make_all_prefill_chunks

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    # Gemma 3 chat template: <start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n
    formatted = (
        f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    )
    token_ids = tokenizer.encode(formatted, add_special_tokens=False)
    if not token_ids:
        raise RuntimeError("Gemma 3 validation prompt produced no tokens")
    if len(token_ids) > prefill_n:
        raise RuntimeError(
            f"Gemma 3 validation prompt length {len(token_ids)} exceeds prefill window {prefill_n}"
        )

    import torch, hashlib
    model.eval()
    cfg = model.config
    N = prefill_n
    hidden_size = cfg.hidden_size
    topology = cfg.derive_chunk_topology()

    hidden_states = torch.zeros((1, N, hidden_size), dtype=torch.float16)
    input_tensor = torch.tensor([token_ids], dtype=torch.int32)
    with torch.no_grad():
        embedded = model.embed_tokens(input_tensor).to(torch.float16)
        embedded = embedded * (hidden_size ** 0.5)
        hidden_states[:, :len(token_ids), :] = embedded

    causal_mask = torch.full((1, 1, N, N), float("-inf"), dtype=torch.float16)
    causal_mask = torch.triu(causal_mask, diagonal=1)

    last_position_mask = torch.zeros((1, N, 1), dtype=torch.float16)
    last_position_mask[:, len(token_ids) - 1, 0] = 1.0

    cos_s = model.cos_sliding[:N].unsqueeze(0).unsqueeze(0)
    sin_s = model.sin_sliding[:N].unsqueeze(0).unsqueeze(0)
    cos_f = model.cos_full[:N].unsqueeze(0).unsqueeze(0)
    sin_f = model.sin_full[:N].unsqueeze(0).unsqueeze(0)

    prefill_chunks = make_all_prefill_chunks(model, prefill_n=N)
    final_chunk_idx = len(prefill_chunks) - 1

    with torch.no_grad():
        for idx, chunk in enumerate(prefill_chunks):
            is_last = idx == final_chunk_idx
            if is_last:
                first_token, _ = chunk(
                    hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f, last_position_mask
                )
            elif idx == 0:
                outputs = chunk(hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f)
                hidden_states = outputs[0]
            else:
                outputs = chunk(hidden_states, causal_mask, cos_s, sin_s, cos_f, sin_f)
                hidden_states = outputs[0]

    first_token_id = int(first_token[0].item())
    first_token_text = tokenizer.decode([first_token_id], skip_special_tokens=False)
    return {
        "golden_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "golden_first_token": first_token_id,
        "golden_text_prefix": first_token_text,
    }


def build_gemma3_text_bundle(
    model_name: str,
    model_path: Path,
    output_dir: Path,
    context_length: int,
    quantize: str,
    keep_mlpackage: bool,
):
    """Convert google/gemma-3-4b-it to a Mocha chunked_swa bundle.

    Requires HF weights on disk at model_path. For dry-run manifest testing
    (no weights), use the test in tests/test_gemma3_manifest_emission.py.
    """
    import coremltools as ct
    from models.gemma3 import Gemma3Model
    from models.gemma3_swa_chunks import make_all_chunks
    from models.gemma3_prefill_chunks import make_all_prefill_chunks, PREFILL_N
    from models.gemma3_manifest_builder import build_gemma3_manifest

    fp16 = ct.converters.mil.mil.types.fp16
    model = Gemma3Model.from_pretrained(str(model_path), context_length=context_length)
    model.eval()
    validation = build_gemma3_validation(model, model_path)

    cfg = model.config
    topology = cfg.derive_chunk_topology()
    hidden = cfg.hidden_size
    ctx = context_length
    W = cfg.sliding_window
    num_kv = cfg.num_key_value_heads
    hd = cfg.head_dim

    copy_tokenizer_assets(model_path, output_dir)
    export_q8_embedding_table(
        model.embed_tokens.weight,
        output_dir / "embed_tokens_q8.bin",
        output_dir / "embed_tokens_scales.bin",
    )
    # Export RoPE tables: sliding (base 10k) and full (base 1M)
    rope_files = export_gemma3_rope_tables(model, output_dir)

    decode_artifacts: list[str] = []
    prefill_artifacts: list[str] = []

    with tempfile.TemporaryDirectory(prefix="mocha-gemma3-") as temp_dir:
        temp_root = Path(temp_dir)
        decode_chunks = make_all_chunks(model)
        prefill_chunks_all = make_all_prefill_chunks(model, prefill_n=PREFILL_N)
        final_chunk_idx = len(decode_chunks) - 1

        for chunk_idx, (chunk_info, decode_chunk) in enumerate(zip(topology, decode_chunks)):
            n_sliding = len(chunk_info["sliding_layers"])
            n_global = len(chunk_info["global_layers"])
            is_final = chunk_idx == final_chunk_idx

            # --- Decode chunk ---
            sample = (
                torch.zeros(1, 1, hidden, dtype=torch.float16),
                torch.zeros(1, 1, 1, ctx, dtype=torch.float16),
                torch.zeros(1, 1, 1, W, dtype=torch.float16),
                torch.zeros(1, 1, ctx, 1, dtype=torch.float16),
                torch.zeros(1, 1, 1, hd, dtype=torch.float16),  # cos_s
                torch.zeros(1, 1, 1, hd, dtype=torch.float16),  # sin_s
                torch.zeros(1, 1, 1, hd, dtype=torch.float16),  # cos_f
                torch.zeros(1, 1, 1, hd, dtype=torch.float16),  # sin_f
                torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16),   # K_sliding_in
                torch.zeros(n_sliding, num_kv, W, hd, dtype=torch.float16),   # V_sliding_in
                torch.zeros(n_global, num_kv, ctx, hd, dtype=torch.float16),  # K_full_in
                torch.zeros(n_global, num_kv, ctx, hd, dtype=torch.float16),  # V_full_in
            )
            input_specs = [
                ct.TensorType(name="hidden_states", shape=sample[0].shape, dtype=fp16),
                ct.TensorType(name="causal_mask_full", shape=sample[1].shape, dtype=fp16),
                ct.TensorType(name="causal_mask_sliding", shape=sample[2].shape, dtype=fp16),
                ct.TensorType(name="update_mask", shape=sample[3].shape, dtype=fp16),
                ct.TensorType(name="cos_s", shape=sample[4].shape, dtype=fp16),
                ct.TensorType(name="sin_s", shape=sample[5].shape, dtype=fp16),
                ct.TensorType(name="cos_f", shape=sample[6].shape, dtype=fp16),
                ct.TensorType(name="sin_f", shape=sample[7].shape, dtype=fp16),
                ct.TensorType(name="K_sliding_in", shape=sample[8].shape, dtype=fp16),
                ct.TensorType(name="V_sliding_in", shape=sample[9].shape, dtype=fp16),
                ct.TensorType(name="K_full_in", shape=sample[10].shape, dtype=fp16),
                ct.TensorType(name="V_full_in", shape=sample[11].shape, dtype=fp16),
            ]
            chunk_name = chunk_info["name"]
            output_names_decode = (
                ["hidden_states_out", "K_sliding_out", "V_sliding_out", "K_full_out", "V_full_out"]
                if not is_final
                else ["token_id", "token_logit", "hidden_states_out", "K_sliding_out", "V_sliding_out", "K_full_out", "V_full_out"]
            )
            package = convert_torch_module(
                decode_chunk, sample, input_specs, output_names_decode,
                temp_root / f"{chunk_name}.mlpackage", quantize,
            )
            compile_mlpackage(package, output_dir)
            decode_artifacts.append(f"{chunk_name}.mlmodelc")
            if not keep_mlpackage:
                shutil.rmtree(package)

            # --- Prefill chunk ---
            prefill_chunk = prefill_chunks_all[chunk_idx]
            total_layers_in_chunk = n_sliding + n_global
            pf_sample = (
                torch.zeros(1, PREFILL_N, hidden, dtype=torch.float16),
                torch.zeros(1, 1, PREFILL_N, PREFILL_N, dtype=torch.float16),
                torch.zeros(1, 1, PREFILL_N, hd, dtype=torch.float16),  # cos_s
                torch.zeros(1, 1, PREFILL_N, hd, dtype=torch.float16),  # sin_s
                torch.zeros(1, 1, PREFILL_N, hd, dtype=torch.float16),  # cos_f
                torch.zeros(1, 1, PREFILL_N, hd, dtype=torch.float16),  # sin_f
            )
            pf_input_specs = [
                ct.TensorType(name="hidden_states", shape=pf_sample[0].shape, dtype=fp16),
                ct.TensorType(name="causal_mask", shape=pf_sample[1].shape, dtype=fp16),
                ct.TensorType(name="cos_s", shape=pf_sample[2].shape, dtype=fp16),
                ct.TensorType(name="sin_s", shape=pf_sample[3].shape, dtype=fp16),
                ct.TensorType(name="cos_f", shape=pf_sample[4].shape, dtype=fp16),
                ct.TensorType(name="sin_f", shape=pf_sample[5].shape, dtype=fp16),
            ]
            if is_final:
                pf_sample = pf_sample + (torch.zeros(1, PREFILL_N, 1, dtype=torch.float16),)
                pf_input_specs.append(
                    ct.TensorType(name="last_position_mask", shape=pf_sample[-1].shape, dtype=fp16)
                )
                pf_output_names = ["token_id", "token_logit"]
            else:
                kv_out_names = []
                for li in range(total_layers_in_chunk):
                    kv_out_names.extend([f"K{li}", f"V{li}"])
                pf_output_names = ["hidden_states_out"] + kv_out_names

            package = convert_torch_module(
                prefill_chunk, pf_sample, pf_input_specs, pf_output_names,
                temp_root / f"prefill_{chunk_name}.mlpackage", quantize,
            )
            compile_mlpackage(package, output_dir)
            prefill_artifacts.append(f"prefill_{chunk_name}.mlmodelc")
            if not keep_mlpackage:
                shutil.rmtree(package)

    manifest_dict = build_gemma3_manifest(
        model_name=model_name,
        config=cfg,
        context_length=context_length,
        decode_artifacts=decode_artifacts,
        prefill_artifacts=prefill_artifacts,
        prefill_sequence_length=PREFILL_N,
        validation=validation,
    )

    write_runtime_manifest(manifest_dict, output_dir)
    finalize_bundle(output_dir, model_name)

    return {
        "decode_artifacts": decode_artifacts,
        "prefill_artifacts": prefill_artifacts,
        "prefill_sequence_length": PREFILL_N,
        "rope_files": rope_files,
        "validation": validation,
    }


def export_gemma3_rope_tables(model, output_dir: Path) -> dict[str, str]:
    """Export sliding and full RoPE tables for Gemma 3.

    Gemma 3 has two separate RoPE bases (unlike Gemma 4's partial_rotary_factor).
    Both tables have shape (context_length, head_dim).
    """
    import numpy as np
    output_dir.mkdir(parents=True, exist_ok=True)
    ctx = model.config.context_length
    hd = model.config.head_dim

    cos_s = model.cos_sliding[:ctx].detach().cpu().numpy().astype("float16", copy=False)
    sin_s = model.sin_sliding[:ctx].detach().cpu().numpy().astype("float16", copy=False)
    cos_f = model.cos_full[:ctx].detach().cpu().numpy().astype("float16", copy=False)
    sin_f = model.sin_full[:ctx].detach().cpu().numpy().astype("float16", copy=False)

    (output_dir / "cos_sliding.bin").write_bytes(cos_s.tobytes(order="C"))
    (output_dir / "sin_sliding.bin").write_bytes(sin_s.tobytes(order="C"))
    (output_dir / "cos_full.bin").write_bytes(cos_f.tobytes(order="C"))
    (output_dir / "sin_full.bin").write_bytes(sin_f.tobytes(order="C"))

    return {
        "sliding_cos": "cos_sliding.bin",
        "sliding_sin": "sin_sliding.bin",
        "full_cos": "cos_full.bin",
        "full_sin": "sin_full.bin",
    }
```

- [ ] **Step 4.5: Add the CLI argument and wire into `main()`**

In `build_mocha_bundle.py`, in the `parse_args()` / argument parser section, add:

```python
parser.add_argument(
    "--gemma3-4b-16k",
    action="store_true",
    help="Convert google/gemma-3-4b-it to a 16k context chunked_swa bundle.",
)
```

In `main()`, add a branch that calls `build_gemma3_text_bundle` when `--gemma3-4b-16k` is set:

```python
if args.gemma3_4b_16k:
    model_path = resolve_model_path(args, "google/gemma-3-4b-it")
    build_gemma3_text_bundle(
        model_name="mocha-gemma3-4b-int4-ctx16384",
        model_path=model_path,
        output_dir=output_dir,
        context_length=16384,
        quantize=args.quantize or "int4",
        keep_mlpackage=args.keep_mlpackage,
    )
```

- [ ] **Step 4.6: Run the manifest emission test to confirm it passes**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_gemma3_manifest_emission.py
```

Expected output: `test_gemma3_manifest_emission: all assertions passed`

- [ ] **Step 4.7: Confirm the new CLI flag parses without error**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python build_mocha_bundle.py --help 2>&1 | grep gemma3
```

Expected: `--gemma3-4b-16k` appears in the help output.

---

## Task 5: Extend `mocha_validate.py` to enforce per-pattern output stream contract

**File:** Modify `conversion/mocha_validate.py`

**Why:** The existing validator checks chunk count and basic I/O names. The new per-pattern output stream contract adds invariants that the validator should enforce:
1. Chunks with `n_global > 0` must emit `K_full_out` / `V_full_out` with shape `[n_global, num_kv_heads, ctx, head_dim]`.
2. Chunks with `n_sliding > 0` must emit `K_sliding_out` / `V_sliding_out` with shape `[n_sliding, num_kv_heads, W, head_dim]`.
3. When `chunk_topology` is present in the manifest, chunk count must equal `topology.chunks.count`.
4. Layer coverage invariant: all `[0, num_layers)` layers covered exactly once across topology.

- [ ] **Step 5.1: Write the validator acceptance and rejection tests**

Create `conversion/tests/test_mocha_validate_gemma3.py`:

```python
"""Test that mocha_validate.py accepts/rejects Gemma 3 chunk-shape contracts."""
import json
import sys, os
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.gemma3 import Gemma3Config
from models.gemma3_manifest_builder import build_gemma3_manifest


def _write_manifest(tmp_dir: str, manifest: dict) -> Path:
    p = Path(tmp_dir) / "runtime_manifest.json"
    p.write_text(json.dumps(manifest, indent=2))
    return p


def test_validator_accepts_valid_gemma3_manifest():
    """A well-formed Gemma 3 manifest passes validation."""
    # Import here so we test the actual validator
    from mocha_validate import validate_manifest_schema

    cfg = Gemma3Config(context_length=16384)
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(tmp, manifest)
        errors = validate_manifest_schema(manifest_path)
    assert errors == [], f"Expected no errors, got: {errors}"
    print("test_validator_accepts_valid_gemma3_manifest: passed")


def test_validator_rejects_missing_chunk_topology():
    """A chunked_swa manifest for a new architecture must include chunk_topology."""
    from mocha_validate import validate_manifest_schema

    cfg = Gemma3Config(context_length=16384)
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )
    # Remove chunk_topology to simulate a bad manifest
    del manifest["chunk_topology"]
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(tmp, manifest)
        errors = validate_manifest_schema(manifest_path)
    assert any("chunk_topology" in e for e in errors), (
        f"Expected error about chunk_topology, got: {errors}"
    )
    print("test_validator_rejects_missing_chunk_topology: passed")


def test_validator_rejects_layer_coverage_gap():
    """A topology with a missing layer is rejected."""
    from mocha_validate import validate_manifest_schema

    cfg = Gemma3Config(context_length=16384)
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )
    # Remove layer 3 from chunk1 sliding_layers to create a gap
    manifest["chunk_topology"]["chunks"][0]["sliding_layers"].remove(3)
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(tmp, manifest)
        errors = validate_manifest_schema(manifest_path)
    assert any("layer" in e.lower() and "coverage" in e.lower() for e in errors), (
        f"Expected layer coverage error, got: {errors}"
    )
    print("test_validator_rejects_layer_coverage_gap: passed")


def test_validator_rejects_chunk_count_mismatch():
    """Decode artifact count != topology chunk count is rejected."""
    from mocha_validate import validate_manifest_schema

    cfg = Gemma3Config(context_length=16384)
    manifest = build_gemma3_manifest(
        model_name="gemma3-4b-16k",
        config=cfg,
        context_length=16384,
        decode_artifacts=[f"chunk{i}.mlmodelc" for i in range(1, 7)],  # 6 artifacts
        prefill_artifacts=[f"prefill_chunk{i}.mlmodelc" for i in range(1, 7)],
        prefill_sequence_length=4096,
    )
    # Add an extra artifact to create a mismatch
    manifest["decode"]["chunks"].append("chunk7.mlmodelc")
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path = _write_manifest(tmp, manifest)
        errors = validate_manifest_schema(manifest_path)
    assert any("chunk" in e.lower() and "count" in e.lower() for e in errors), (
        f"Expected chunk count mismatch error, got: {errors}"
    )
    print("test_validator_rejects_chunk_count_mismatch: passed")


if __name__ == "__main__":
    test_validator_accepts_valid_gemma3_manifest()
    test_validator_rejects_missing_chunk_topology()
    test_validator_rejects_layer_coverage_gap()
    test_validator_rejects_chunk_count_mismatch()
    print("test_mocha_validate_gemma3: all assertions passed")
```

- [ ] **Step 5.2: Run the test to confirm it fails (or the first acceptance test passes if validation was already lenient)**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_mocha_validate_gemma3.py
```

- [ ] **Step 5.3: Extend `mocha_validate.py`**

Add or update a `validate_manifest_schema(manifest_path)` function that:

1. Parses the JSON.
2. If `architecture == "gemma3"` (or more broadly: if `chunk_topology` is absent for a new non-gemma4 `runtime_mode=="chunked_swa"` bundle), emits an error.
3. When `chunk_topology` is present:
   - Verifies `decode.chunks.count == len(chunk_topology.chunks)`.
   - Verifies every layer in `[0, num_layers)` appears exactly once across all chunk `sliding_layers + global_layers`.
4. Verifies `head_dim`, `num_kv_heads`, `rope_dim` are present when `architecture != "gemma4"`.
5. Returns a list of error strings (empty = valid).

The back-compat rule: existing `gemma4` manifests without `chunk_topology` continue to pass. The check for `chunk_topology` is gated on `architecture != "gemma4"` OR when `chunk_topology` IS present (any architecture).

- [ ] **Step 5.4: Run the test to confirm all four cases pass**

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python tests/test_mocha_validate_gemma3.py
```

Expected output: `test_mocha_validate_gemma3: all assertions passed`

---

## Task 6: End-to-End Dry Run (no real weights)

**Files:** None modified. This task produces a mock bundle directory with a valid `runtime_manifest.json` and stub `*.mlmodelc` placeholders, then runs Mocha's Swift `RuntimeValidator` against it to confirm the new manifest fields load correctly.

**Why:** The Swift driver plans (Plans 1.1a, 1.1b, 1.1c) added `headDim`, `numKVHeads`, `ropeDim`, and `chunkTopology` to `RuntimeManifest`. This task proves the round-trip: a Python-emitted manifest is parseable by the Swift decoder and passes the topology-layer-coverage invariant in `RuntimeValidator`.

- [ ] **Step 6.1: Create the mock bundle directory**

```bash
python3 -c "
import json, os, pathlib, sys
sys.path.insert(0, 'conversion')
from models.gemma3 import Gemma3Config
from models.gemma3_manifest_builder import build_gemma3_manifest

cfg = Gemma3Config(context_length=16384)
manifest = build_gemma3_manifest(
    model_name='gemma3-4b-16k',
    config=cfg,
    context_length=16384,
    decode_artifacts=[f'chunk{i}.mlmodelc' for i in range(1, 7)],
    prefill_artifacts=[f'prefill_chunk{i}.mlmodelc' for i in range(1, 7)],
    prefill_sequence_length=4096,
)

bundle_dir = pathlib.Path('/tmp/mocha-gemma3-4b-16k-dryrun')
bundle_dir.mkdir(parents=True, exist_ok=True)
(bundle_dir / 'runtime_manifest.json').write_text(json.dumps(manifest, indent=2))

# Stub mlmodelc directories (RuntimeValidator checks for existence)
for name in manifest['decode']['chunks'] + manifest['prefill']['chunks']:
    stub = bundle_dir / name
    stub.mkdir(exist_ok=True)
    (stub / 'model.mil').write_text('// stub')

# Stub tokenizer
(bundle_dir / 'hf_model').mkdir(exist_ok=True)
(bundle_dir / 'hf_model' / 'tokenizer_config.json').write_text(json.dumps({'model_type': 'gemma3'}))

# Stub RoPE files (empty)
for fname in ['cos_sliding.bin', 'sin_sliding.bin', 'cos_full.bin', 'sin_full.bin']:
    (bundle_dir / fname).write_bytes(b'')

print('Bundle written to', bundle_dir)
print('Manifest summary:')
print('  runtime_mode:', manifest['runtime_mode'])
print('  head_dim:', manifest.get('head_dim'))
print('  num_kv_heads:', manifest.get('num_kv_heads'))
print('  rope_dim:', manifest.get('rope_dim'))
print('  chunk_topology.chunks:', len(manifest['chunk_topology']['chunks']))
print('  hybrid_attention.full_attention_layers:', manifest['hybrid_attention']['full_attention_layers'])
"
```

- [ ] **Step 6.2: Verify manifest parses in Swift**

Run Mocha's diagnostics CLI against the stub bundle (this exercises `RuntimeManifest` JSON decoding and the validator — but will not run actual inference since the mlmodelc stubs are empty):

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c debug 2>&1 | tail -5
.build/debug/mocha-diagnostics /tmp/mocha-gemma3-4b-16k-dryrun "Hello" 1 2>&1 | head -20
```

Expected: The CLI attempts to load the bundle, reads the manifest successfully (manifest-parsing log lines appear), then fails at the Core ML model load step (because the stubs are empty). The key assertion is that **no** `RuntimeManifest decoding failed` or `chunkTopology validation error` lines appear. Acceptable failure modes: `mlmodel load failed`, `tokenizer load failed`.

If `RuntimeManifest` decoding fails with a key error on `head_dim` or `chunk_topology`, that indicates the Swift manifest decoder does not yet have those fields (Plans 1.1a–1.1b not yet merged). Note the dependency in the Review section.

- [ ] **Step 6.3: Record dry-run findings**

Regardless of how the Swift load terminates, inspect and record:

```bash
# Print the manifest JSON for spot-check
python3 -c "import json; d=json.load(open('/tmp/mocha-gemma3-4b-16k-dryrun/runtime_manifest.json')); print(json.dumps(d, indent=2))"
```

Verify the output matches the expected structure from Task 4 Step 6 exactly: all 6 chunks in `chunk_topology`, `head_dim=256`, `num_kv_heads=4`, `rope_dim=256`, `full_attention_layers=[5,11,17,23,29]`, `prefill.sequence_length=4096`.

---

## Task 7: Hand-off — Real-Weights Conversion Command

**Files:** Append to `tasks/todo.md`

**Why:** The actual conversion requires `google/gemma-3-4b-it` weights (~8 GB download). This task documents the exact command for whenever weights are available, so Plan 9 (the bundle-ship plan) can execute it without re-deriving arguments.

- [ ] **Step 7.1: Append Phase 1.3 review block to `tasks/todo.md`**

```markdown
---

# Phase 1.3 — Gemma 3 Conversion Family

## Plan

- [ ] Task 1: `gemma3.py` — config, model loader, weight extraction, RoPE tables.
- [ ] Task 2: `gemma3_swa_chunks.py` — per-pattern output stream decode graph.
- [ ] Task 3: `gemma3_prefill_chunks.py` — single-batch prefill at PREFILL_N=4096.
- [ ] Task 4: `build_mocha_bundle.py --gemma3-4b-16k` preset + manifest emission.
- [ ] Task 5: `mocha_validate.py` extended to enforce topology + per-pattern contract.
- [ ] Task 6: End-to-end dry run (no weights) — mock bundle + Swift RuntimeValidator smoke test.
- [ ] Task 7: This hand-off block.

## Real-Weights Conversion Command (deferred to Plan 9)

When `google/gemma-3-4b-it` weights are available locally at `~/path/to/gemma-3-4b-it`:

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/conversion
python build_mocha_bundle.py \
    --gemma3-4b-16k \
    --model-path ~/path/to/gemma-3-4b-it \
    --output-dir ../conversion/output/mocha-gemma3-4b-int4-ctx16384 \
    --quantize int4 \
    2>&1 | tee ../tasks/logs/gemma3-4b-16k-conversion.log
```

Or to download from HuggingFace automatically:

```bash
python build_mocha_bundle.py \
    --gemma3-4b-16k \
    --output-dir ../conversion/output/mocha-gemma3-4b-int4-ctx16384 \
    --quantize int4
```

Expected outputs (Plan 9 gates):
- `../conversion/output/mocha-gemma3-4b-int4-ctx16384/runtime_manifest.json` — as designed in §4 above.
- 6 `chunk*.mlmodelc` + 6 `prefill_chunk*.mlmodelc` compiled artifacts.
- `cos_sliding.bin`, `sin_sliding.bin`, `cos_full.bin`, `sin_full.bin` RoPE tables.
- `embed_tokens_q8.bin` + `embed_tokens_scales.bin`.
- `validation.golden_first_token` in the manifest (requires weights).

Once the bundle is built, run Plan 9 gate tests:

```bash
cd /Users/chriskarani/Downloads/CoreML-LLM-main/Mocha
swift build -c release
.build/release/mocha-diagnostics \
    ../conversion/output/mocha-gemma3-4b-int4-ctx16384 "Hello" 8 \
    2>&1 | tee ../tasks/logs/gemma3-4b-16k-diagnostics.log
```

Check for:
- `generated_text` (not `generation_failed`)
- `runtime.placement.ane_dispatched_percent_average` >= 95%
- Memory within §3 budget (~2.5 GB at 16k warm decode)

## Notes

- Real conversion is **not** executed in this plan. Conversion takes ~2 hours on a Mac with 32 GB RAM and requires 8+ GB free disk for the HF download and intermediate .mlpackage files.
- The per-pattern K/V output stream contract (separate `K_sliding_out` / `K_full_out` per chunk) differs from `gemma4-e2b`'s stacked convention. The Swift driver (Plans 1.1c–1.1e) and this conversion plan must agree on the exact tensor names and dimension ordering before building a real bundle.
- `query_pre_attn_scalar=256` float16 arithmetic: verify no NaN/Inf in the tiny-model forward pass (Task 2 Step 5) before full conversion.

## Review

(Fill in after execution)
```

---

## Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | `query_pre_attn_scalar=256` causes float16 overflow in `attn_weights` before softmax | Medium | High | Apply scale to Q before `matmul` (pre-scale) rather than after; verify via Task 2 Step 5 tiny-model test |
| R2 | `torch.stack([], dim=0)` on chunk6 global outputs (empty list) raises a PyTorch error | Medium | Medium | Use `torch.zeros(0, num_kv, ctx, hd)` directly instead of stacking; test in Task 2 Step 4 |
| R3 | HF Gemma 3 weight layout differs from the `_map_weight_name` mapping (e.g., per-layer norm naming varies between versions) | Medium | Medium | Inspect one `.safetensors` shard with `safetensors.torch.load_file(...).keys()` before full conversion; `load_weights` prints skip messages |
| R4 | Swift driver (Plans 1.1a–1.1e) not yet merged when this plan executes | High | Medium | Task 6 dry-run is still meaningful for manifest validation; real bundle build waits for Plan 7 (driver buffer parameterization) |
| R5 | `coremltools` cannot handle 0-dim first axis `[0, 4, 16384, 256]` for chunk6's `K_full_out` | Medium | Medium | If coremltools rejects zero-dim tensors: emit `K_full_out` as shape `[1, 4, 16384, 256]` filled with zeros and have Swift driver ignore it based on `globalLayerCount==0`; document in manifest as `chunk_topology.chunks[5].global_layers: []` |
| R6 | `PREFILL_N=4096` causal mask (32 MB) causes OOM during conversion on a machine with <32 GB RAM | Low | Medium | Reduce to `PREFILL_N=2048` for initial conversion if OOM observed; update manifest `prefill.sequence_length` accordingly |
| R7 | ANE dispatch drops for chunks with large `K_full_in` tensor (16384 × 256 × float16 per global layer) | Medium | High | Per §9 of spec: if ANE < 95% per chunk, stop and alert before proceeding to Plan 9; do not proceed to 32k or TQ until 16k ANE gate passes |

---

## Dependencies on Preceding Plans

This plan (Phase 1.3) is purely Python-side conversion code. It can be implemented independently of the Swift-side driver plans. However, the following dependencies exist for the **end-to-end smoke test** (Task 6) and the **real-weights bundle build** (Plan 9):

| Dependency | Plan | Required For |
|---|---|---|
| `RuntimeManifest` fields `headDim`, `numKVHeads`, `ropeDim` | Plan 1.1a (manifest schema) | Task 6 Swift dry-run |
| `RuntimeManifest.chunkTopology` field | Plan 1.1a (manifest schema) | Task 6 Swift dry-run |
| `RuntimeManifest.derivedHeadDim` / `slidingLayerCount` helpers | Plan 1.1b (shape derivation) | Driver parameterization |
| `ChunkedModelSessionDriver` generic chunks + per-pattern K/V binding | Plans 1.1c, 1.1d, 1.1e (driver buffer parameterization) | Plan 9 real-weights bundle load |

If Plans 1.1a–1.1b are not merged before Task 6 is attempted, the Swift dry-run (Step 6.2) will fail at manifest decoding. This is expected; record the error and re-run after the prerequisite plans land.

---

## Self-Review Checklist

- **Spec coverage:** Tasks 1–7 implement spec section 4.2 ("Phase 1.3 — Gemma 3 conversion family") exactly. No TQ presets are included (spec §4.5 defers TQ to Plan 10).
- **Per-pattern output stream contract:** Explicitly designed in Tasks 2 and 3. `K_sliding_out` and `K_full_out` are separately shaped and separately stacked. Mixed-shape stacking is not present anywhere in this plan.
- **Placeholder scan:** No `TBD`, no "similar to above". Every task has exact Python code, exact test assertions, and exact command lines with expected outputs.
- **Back-compat:** No existing gemma4 or Qwen code paths are modified. All changes to `build_mocha_bundle.py` and `mocha_validate.py` are strictly additive.
- **Weights-not-required for most tasks:** Tasks 1, 4, 5, 6 complete without HF weights. Tasks 2 and 3 use randomly-initialized tiny models (seconds to create). Only Plan 9 requires real weights.
- **ANE preservation:** Conversion emits `compute_units=ct.ComputeUnit.CPU_AND_NE` for all chunks (matching the existing gemma4-e2b convention). No `GPU` or `ALL` units.
- **Lessons adherence:**
  - `lessons.md:9` — multi-prompt validation is deferred to Plan 9 (gate requires real weights; single-prompt golden is still emitted).
  - `lessons.md:11` — int4 is the default quantization, not int8.
  - `lessons.md:12` — 16k is chosen as the primary context (not larger) with explicit memory budget in spec §3.
  - `lessons.md:21` — no `K_prior_in` in prefill chunks (Phase 1 Option P1 only; deferred).
  - `lessons.md:28` — `prefill_sequence_length` is stored in manifest and read by Swift via `RuntimeContract`, not hardcoded in the driver.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-gemma3-conversion-family.md`. Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch one fresh subagent per task. Task 1 and Task 4 (manifest builder) can run in parallel; Tasks 2 and 3 depend on Task 1 completing. Task 5 depends on Task 4. Task 6 depends on Tasks 1–5 and on Plans 1.1a–1.1b being merged in Swift.
2. **Inline Execution** — Execute tasks sequentially in this session with checkpoints between tasks.
