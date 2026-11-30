# Model Card — MIEU-M1-Mini

## Model Details
- **Model Family**: MIEU
- **Model Variant**: MIEU-M1-Mini (0.75B total)
- **Gate Variant**: MIEU-M1-Nano (149M encoder)
- **Version**: 1.0.0
- **Backbones**: `Alibaba-NLP/gte-modernbert-base` (149M) + `Qwen/Qwen3-0.6B` (600M)
- **License**: Apache-2.0

## Intended Use
- Always-on conversational memory admission (`NOOP` filtering) and bi-temporal fact consolidation (`ADD`, `UPDATE`, `DELETE`) for local AI agents on consumer CPUs.

## Out-of-Scope Use
- Non-English conversations (v1.0 `MIEU-M1-Nano` gate is English-focused).
- Unstructured long-document streaming.
