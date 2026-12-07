# Omni-Life Evaluation Suite

Run from the repository root with Python 3.10+. Use the [Hugging Face dataset](https://huggingface.co/datasets/mengze-hong/omni-life) as the media and annotation source, and [results/](../results/README.md) for the released model outputs and summary tables.

## Reproduce all published paper tables

Verify the SHA-256 manifest, privacy/hygiene checks, and every main, ablation, voice-sweep, and multi-judge table directly from the sanitized raw model outputs in `results/`:

```sh
python3 -m evaluation reproduce --check
```

This runs offline with only the Python standard library. Re-running model inference requires the corresponding checkpoints or API endpoints and prepared media inputs. See [Quick start](../README.md#quick-start) for dataset download instructions.

## Score new submissions

| Command | Input | Output |
| --- | --- | --- |
| `reproduce --check` | Released artifacts in `results/` | Manifest, hygiene, and paper-table verification |
| `validate-data --dataset DIR` | Downloaded Hugging Face dataset files | Schema, label, QA key, and optional `media.zip` checks |
| `qa --dataset DIR --question ID` | Hugging Face files and a question ID | Prompt, response format, and media reference |
| `qa --dataset DIR --responses FILE` | CSV with `qa_id` and `raw_output` or `selected_choices` | Content, Timing, and Joint QA scores |
| `streaming PROTOCOL CAPTURES` | Scoring rules and adjudicated Streaming captures | Per-scene Full Correct decisions and coverage |
| `ablation --protocol PROTOCOL --baseline B0 --arm CONDITION=FILE` | Baseline and adjudicated ablation captures | Per-condition Full Correct and paired coverage |

```sh
python3 -m evaluation qa --dataset ./omni-life-data --question qa_c_syn_adult_bath
python3 -m evaluation streaming ./omni-life-data/protocol/streaming-scoring.json captures.json
```

For QA, pass `--lang en` for the English question bank. A single-choice response must select exactly one letter; a multiple-choice response must match the complete answer set. Mark a failed QA capture with `technical_success=false`.

Streaming captures are JSON maps keyed by case ID, each supplying `capture_complete`, `eof_opportunity`, `semantic_review_complete`, and an ordered `replies` list with `text`, semantic `verdict`, and timestamp (`phase: video` with `video_s`, or `phase: post_video` with `turn: 1`). Use the released [semantic criteria](https://huggingface.co/datasets/mengze-hong/omni-life/blob/main/protocol/semantic-judge.json) for content adjudication; set `semantic_review_complete: false` until all replies have been reviewed.

## Verify the dataset

```sh
hf download mengze-hong/omni-life --repo-type dataset \
  --include 'scenes.csv' --include 'qa/*' --include 'protocol/*' --include 'streaming-labels/*' \
  --local-dir ./omni-life-data
python3 -m evaluation validate-data --dataset ./omni-life-data
```

With `media.zip` and `media.zip.sha256` in the dataset folder, pass `--media-archive ./omni-life-data/media.zip` to verify the media archive and per-file SHA-256 checksums.

## Native inference & ablation drivers

The `native/` directory contains the model adapters and runtime drivers. Run `python3 -m evaluation --help` to list all commands:

| Command | Purpose |
| --- | --- |
| `native-run` / `api-run` | Verify or run baseline streaming evaluation |
| `native-ablation` / `api-ablation` | Verify or run structured/reminder ablation arms |
| `export-streaming` / `export-ablation` | Export local runs with source-aligned timestamps |

These drivers expect `OMNI_LIFE_HANDOFF` to point to a prepared-input bundle (`dataset/manifest.json` and `stream-runtime/prepared/`). Dry-run verification is enabled by default; pass `--execute` together with an output directory and model credentials to run live inference.
