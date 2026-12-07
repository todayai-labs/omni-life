<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/hero-mobile.svg" />
    <img src="assets/readme/hero.svg" width="100%" alt="Omni-Life by Today. Benchmarking Omnimodal Real-Time AI Assistants in People's Daily Lives. 400 video episodes, 500 required interventions, and 103 silence-only episodes." />
  </picture>
</p>

<p align="center"><a href="https://mengzehong.com/omni-life">Project page</a> &nbsp;·&nbsp; <a href="https://mengzehong.com/omni-life/paper/omni-life.pdf">Technical Report (PDF)</a> &nbsp;·&nbsp; <a href="https://arxiv.org/abs/2611.02835">arXiv</a> &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/mengze-hong/omni-life">Hugging Face dataset</a> &nbsp;·&nbsp; <a href="results/README.md">Results</a></p>

<p align="center">
  <a href="https://mengzehong.com/omni-life/media/overview.mp4">
    <img src="assets/readme/overview-video-cover.svg" width="80%" alt="Play the 73-second Omni-Life overview video" />
  </a>
</p>
<p align="center"><a href="https://mengzehong.com/omni-life/media/overview.mp4">Watch the overview video</a></p>

## The benchmark

Omni-Life tests whether real-time omnimodal assistants can **provide useful help at the right moment and stay silent when help is unnecessary**. It spans **5 everyday scenarios and 12 service groups**, combining controlled synthetic videos and real-world footage under one temporal protocol.

<a href="assets/readme/benchmark-pipeline.png"><img src="assets/readme/benchmark-pipeline.png" width="100%" alt="Omni-Life construction pipeline from the paper: support needs guide scenario design; synthetic and real-world videos receive temporal annotations and paired content/timing QA." /></a>

## Dataset and evaluation

[Hugging Face dataset](https://huggingface.co/datasets/mengze-hong/omni-life) · [Raw output archive & summary](results/README.md) · [Technical Report PDF](https://mengzehong.com/omni-life/paper/omni-life.pdf)

- **Sources:** 400 videos (277 synthetic and 123 real-world; 370 with source audio tracks and 30 silent-video clips standardized with digital silence).
- **Streaming:** 297 assistance episodes contain 500 required interventions (487 event nodes and 13 final-count checks); 103 episodes require silence throughout, including 33 strictly contrastive positive/negative pairs.
- **Bilingual QA:** 800 unique turn-based QA items per language (400 Content and 400 Timing in Chinese and English; 1,600 bilingual evaluations total). Joint QA requires both answers for an episode to be correct.
- **Key diagnostic findings:** Proactive initiation, rather than comprehension, is the primary bottleneck — Qwen3.8 Flash reaches 89.23% Content QA on intervention videos yet only 4.71% voice-streaming Full Correct (5.3% conditioned on Content QA✓), four conservative systems solve 0/33 contrastive pairs, and internal `<|speak|>` gate probing across all 400 videos separates spoken-query threshold miscalibration (0.94 AUROC; online closed-loop MiniCPM-o 4.5 at $\tau=0.126$ lifts User-Asked timing from 6.45% to 80.65% and Full Correct from 12.90% at audio onset to 22.58% at chunk-level decision time) from visual trigger blindness (0.45–0.50 chunk AUROC; only 3/33 contrastive pairs solved live) and prompt-induced $t=1\text{s}$ startup reflexes.
- **Released raw model outputs (`results/`):** 76 SHA-256-verified files covering all 4,400 streaming trajectories, 17,600 QA predictions, five-model voice-reminder sweep sessions, 1,600 Blind QA records, 1,119 voice-vs-text latency replies across 6 models, 6,400 sealed multi-judge scoring slots, per-second `<|speak|>` gate traces across all 400 videos, online closed-loop threshold validation (`results/ablations/speak-gate-*`), and the full per-scene evidence archive (`results/evidence/`, including per-reply traces for all 11 models, 356 main-table + 34 Gander + 88 Sage-text judge request/response receipts, Gemini historical/supplement captures, scene-level scoring bases, and node-level reproducibility status). Raw human annotator records are excluded for participant privacy.

| Model | Family | Interv. FC (297) | Silence (103) | Overall FC (400) | ZH Content | ZH Timing | ZH Joint | EN Content | EN Timing | EN Joint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SeedRealtime | API-based | 26.26% | 81.55% | 40.50% | 76.25% | 30.00% | 24.50% | 77.25% | 27.50% | 21.25% |
| Gemini 3.8 Live | API-based | 5.05% | 97.09% | 28.75% | 86.50% | 47.25% | 43.00% | 88.00% | 49.00% | 45.25% |
| Qwen3.8 Flash | API-based | 4.71% | 89.32% | 26.50% | 85.00% | 56.50% | 50.00% | 83.50% | 56.50% | 49.00% |
| Sage-Interaction | Open-weight | 14.14% | 28.16% | 17.75% | 64.75% | 21.00% | 17.00% | 63.25% | 19.50% | 14.50% |
| MOSS-VL | Open-weight | 9.76% | 79.61% | 27.75% | 43.75% | 21.75% | 11.25% | 44.25% | 23.50% | 11.75% |
| MiniCPM-o 4.5 | Open-weight | 3.03% | 96.12% | 27.00% | 64.50% | 23.00% | 19.00% | 60.75% | 16.75% | 12.50% |
| Venus-Omni | Open-weight | 3.70% | 88.35% | 25.50% | 63.50% | 23.00% | 20.00% | 46.00% | 20.75% | 13.00% |
| Gander | Open-weight | 3.37% | 99.03% | 28.00% | 52.25% | 28.00% | 17.50% | 51.25% | 13.25% | 6.75% |
| DuplexOmni (S1) | Open-weight | 1.68% | 0.00% | 1.25% | 28.00% | 5.00% | 1.00% | 32.75% | 15.75% | 6.50% |
| AURA | Open-weight | 0.00% | 20.39% | 5.25% | 83.75% | 28.50% | 25.75% | 73.75% | 31.50% | 26.50% |
| JoyAI | Open-weight | 0.00% | 0.00% | 0.00% | 78.50% | 19.25% | 16.00% | 73.00% | 25.75% | 19.75% |

Browse the full [raw output archive](results/README.md) and summary CSVs ([main summary](results/summary.csv), [voice reminder sweep](results/voice-reminder-sweep.csv), [Blind QA](results/ablations/blind-qa-summary.csv), [voice-vs-text latency](results/ablations/voice-text-latency.csv), [speak-gate probe](results/ablations/speak-gate-probe-summary.csv)). Streaming uses scene-level **Full Correct** across 400 scenes: a scene passes when every required response is correct and on time, with no extra responses.

## Examples

<a href="assets/readme/dataset-examples.png?v=135e34de7abb">
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/dataset-examples-mobile.png?v=135e34de7abb" />
    <img src="assets/readme/dataset-examples.png?v=135e34de7abb" width="100%" alt="Five Omni-Life examples across daily living and services, health and caregiving, travel and mobility, education and work, and sports and leisure, with bilingual tasks and reference responses." />
  </picture>
</a>

## Quick start

Verify all paper tables, SHA-256 manifests, sanitized raw model outputs, voice-reminder sweep logs, ablations, and multi-judge sensitivity archives with a single command (Python 3.10+):

```sh
git clone https://github.com/todayai-labs/omni-life.git
cd omni-life
python3 -m evaluation reproduce --check
```

Optional: download the benchmark media and labels from Hugging Face (`mengze-hong/omni-life`):

```sh
python3 -m pip install huggingface_hub
hf download mengze-hong/omni-life --repo-type dataset \
  --include 'scenes.csv' --include 'qa/*' --include 'protocol/*' --include 'streaming-labels/*' \
  --local-dir ./omni-life-data
python3 -m evaluation validate-data --dataset ./omni-life-data
```

[Results & Raw Outputs](results/README.md) · [Evaluation guide](evaluation/README.md)

## Citation

Use the [paper's BibTeX entry](https://huggingface.co/datasets/mengze-hong/omni-life#citation) when citing Omni-Life.

## License

Evaluation code uses [Apache-2.0](LICENSE). The [Hugging Face dataset card](https://huggingface.co/datasets/mengze-hong/omni-life#access-privacy-and-rights) specifies the terms for data, media, and benchmark results.

<p align="center"><sub><a href="https://today.ai">Today</a> &nbsp;·&nbsp; Omni-Life</sub></p>
