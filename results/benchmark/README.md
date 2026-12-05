# Omni-Life Benchmark Evaluation Results

This archive contains the complete, sanitized model outputs and verification checksums needed to reproduce every quantitative table and figure in the Omni-Life technical report without human annotator data or private credentials.

## Contents

- `summary.csv` — Main Table 4 scores across all **11 real-time omnimodal models** (400 Streaming scenes + 800 ZH QA + 800 EN QA per model).
- `scenario-full-correct.csv` — Table 6 per-scenario intervention Full Correct breakdown across all 11 models.
- `streaming/<model>.jsonl.gz` — Per-scene Streaming verdicts, bases, scenario assignments, and sanitized raw delivery metadata (`11 × 400 = 4,400` records).
- `qa/<model>.jsonl.gz` — Per-question Chinese and English QA raw model text, v2-parsed choices, gold keys, and correctness (`11 × 1,600 = 17,600` records).
- `voice-reminder-sweep/<model>.jsonl.gz` & `voice-reminder-sweep.csv` — Table 14 and Figure 8 five-model native voice reminder frequency and structured-prompt sweep (`5 × 7 × 400 = 14,000` sessions). On 21/2,000 (1.05%) SeedRealtime periodic-reminder sessions, client-side reminder delivery and media capture passed all integrity checks while the server omitted one or more `session.updated` acknowledgments during active ASR or turn transitions; setting all 21 to failure shifts intervention Full Correct by at most 0.67 percentage points with zero change to Silence Success.
- `ablations/` — Table 11 Blind Text-Only vs. Audiovisual QA (`blind-qa-qwen38-flash.jsonl.gz`, 1,600 records) and Table 12 / Figure 7 Voice-vs-Text Onset Latency (`voice-text-latency-1119.json.gz`, 6 models, 1,119 replies; `voice-vs-text-streaming.csv`).
- `judge-sensitivity/` — Appendix A.4 multi-judge sensitivity archives (`DeepSeek V4 Flash`, `Kimi K3`, and `GPT-6 Astra`; 587 non-trivial replies and 1,600 scenes / 6,400 scoring slots).
- `manifest.sha256` — SHA-256 digests for every released artifact.

> **Privacy note:** Raw human annotator trajectories and item-level answers are intentionally excluded from public distribution; only aggregate `Human (Avg.)` baseline figures appear in the technical report.

## One-command verification

```sh
python3 -m evaluation.reproduce_benchmark --check
```
