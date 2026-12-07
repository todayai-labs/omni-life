# Omni-Life Benchmark Evaluation Results

This directory contains the complete, sanitized model outputs and SHA-256 verification manifest needed to reproduce every quantitative table and figure in the Omni-Life technical report.

## Contents

- `summary.csv` — Main Table 3 scores across all **11 real-time omnimodal models** (400 Streaming scenes + 800 ZH QA + 800 EN QA per model).
- `scenario-full-correct.csv` — Table 5 per-scenario intervention Full Correct breakdown across all 11 models.
- `streaming/<model>.jsonl.gz` — Per-scene Streaming verdicts, bases, scenario assignments, and sanitized delivery metadata (`11 × 400 = 4,400` records, Table 4 diagnostic decomposition and Table 6 task-regime / exclusive-win breakdown).
- `qa/<model>.jsonl.gz` — Per-question Chinese and English QA model outputs, parsed choices, gold keys, and correctness (`11 × 1,600 = 17,600` records).
- `voice-reminder-sweep/<model>.jsonl.gz` & `voice-reminder-sweep.csv` — Table 9 five-model native voice reminder frequency and structured-prompt sweep (400 videos per condition).
- `ablations/` — Table 7 Blind Text-Only vs. Audiovisual QA (`blind-qa-qwen38-flash.jsonl.gz`, 1,600 records), Table 8 Voice-vs-Text Onset Latency (`voice-text-latency-1119.json.gz`, 6 models, 1,119 replies), Table 10 Voice Tolerance & Scene Failure Split (`voice-tolerance-6model.csv`, recomputed from `evidence/reply-trace/`, 6 voice-capable models across 487 windowed events and 297 intervention scenes), and Figure 6 / Table 11 Internal Speak-Gate Probe (`speak-gate-minicpm-o-4.5.jsonl.gz`, `speak-gate-sage-interaction.jsonl.gz`, `speak-gate-probe-summary.csv`, `speak-gate-probe-metrics.json`, per-second `<|speak|>`/`<|listen|>` traces across all 400 videos, plus online closed-loop MiniCPM-o 4.5 $\tau=0.126$ validation in `speak-gate-online-tau0126-cases.jsonl.gz` and `speak-gate-online-tau0126-summary.csv`).
- `judge-sensitivity/` — Appendix A.4 multi-judge sensitivity archives (`DeepSeek V4 Flash`, `Kimi K3`, and `GPT-6 Astra`; 587 non-trivial replies and 1,600 scenes / 6,400 scoring slots).
- `evidence/` — per-scene evidence behind the scores: every recorded reply with onset time and text for all 11 models, the automatic-judge requests and responses kept for the main streaming scores, scene-level scoring basis, node-level status, and a list of known gaps. Start with [`evidence/README.md`](evidence/README.md).
- `manifest.sha256` — SHA-256 digests for every released artifact.

> **Note:** Aggregate `Human (Avg.)` baseline figures are reported in the technical report; raw human annotator records are excluded from public archives for participant privacy.

## One-command verification

```sh
python3 -m evaluation reproduce --check
```
