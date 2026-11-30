# MIEU (`MIEU-M1-Mini`)

**MIEU-M1-Mini** is an Apache-2.0, sub-1B active-parameter bi-temporal agent memory system designed for local CPU and edge deployment.

## Architecture

MIEU-M1-Mini decouples memory admission from atomic state consolidation:

1. **Stage 1 — MIEU-M1-Nano (`MemGate-149M`)** (`Alibaba-NLP/gte-modernbert-base`, CLS pooling): Runs on every conversational turn (<15 ms on CPU in ONNX INT8) with Stage-1a salience gating, Stage-1.5 conflict reranking, and Stage-1b state-conditioned novelty gating.
2. **Stage 2 — `MemCore-600M`** (`Qwen/Qwen3-0.6B`, non-thinking mode): Triggered only on state-changing `WRITE` turns. Emits schema-constrained `ADD | UPDATE | DELETE | NOOP` operations in the canonical `E-R-V-T` schema.
3. **Storage — Embedded SQLite Hybrid Store**: Zero-dependency SQLite with Porter-stemmed FTS5 BM25 + dense cosine similarity fused via Reciprocal Rank Fusion (`k=60`) and soft bi-temporal invalidation (`t_invalid`).

## Installation

```bash
pip install -e ".[train,export,eval,dev]"
```

For lightweight CPU inference only (no PyTorch required when using ONNX/GGUF):

