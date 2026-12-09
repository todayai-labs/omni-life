# Evidence archive

This directory holds the per-scene evidence behind the numbers in `results/summary.csv` and the paper tables. It was assembled read-only from the experiment-run directory of the frozen 11-model release. No audio or video of model outputs, provider credentials, absolute paths, or human-annotator records are included.

## Contents

| Path | What it is | Scale |
| --- | --- | --- |
| `reply-trace/<model>.jsonl.gz` | Every recorded reply for every scene: onset time on the source-video clock, phase (`video` or `post_video`), provider-native text and/or ASR text of the received audio, and the kind of source the text came from. | 11 models x 400 scenes |
| `judge-receipts/<model>.jsonl.gz` | Every automatic-judge request kept for the main streaming scores: full request (system prompt, task, required events, replies), parsed verdicts, and the provider response with token usage. | 298 for the six main-table models, plus 34 (Gander) and 88 (Sage text variant) |
| `scene-basis.csv` | For each model and scene, the final Full Correct decision and the rule or review that settled it (for example `no_audio_in_mandatory_window`, `original_judge_received_speech`). | 4,400 rows |
| `node-status.csv`, `node-reproducibility.csv` | Node-level (500 required units) status per model, and how far node-level results can be rebuilt from the archived evidence. | 5,500 rows |
| `event-windows.csv` | The 487 required-event windows used to recompute Table 10 from the traces. | 487 rows |
| `table10-window-hits-from-trace.csv` | Table 10 window hits recomputed from `reply-trace/` for the six voice models. | 6 rows |
| `gemini/` | Gemini evidence: earlier raw replies for 400 scenes and 122 manual end-of-stream captures (audio payloads omitted). | 400 + 122 records |
| `model-registry.json` | Canonical model IDs, deployment type, and the text source used for judging. | 11 models |
| `coverage.csv` | Per-model counts of what the trace contains and what is missing (see below). | 11 rows |

## Judge configuration (as actually used)

All archived judge requests use `deepseek-v4-flash` with temperature 0, thinking disabled, and an 850-token output cap. The judge receives the task, the required events with accept and reject criteria, and the ordered replies of one scene, and returns a structured per-reply verdict (`grounded`, `optional`, `extraneous`, `pending`), the facts addressed, and a help flag. Timing is decided by the scorer, not by the judge. The provider echoes only the alias, so the upstream snapshot is not locked.

## How scenes were settled

Final scene results use a hybrid pipeline. A scene is first checked against timing rules (no audible reply inside a mandatory window, or an audible reply outside every allowed window), and only scenes that survive are sent to the semantic judge. Consequently, replies in scenes that already fail on timing were never judged. This is why node-level hit and miss counts can only be bounded for most models (`node-reproducibility.csv`, column `undetermined`), and why only Gander is exact at node level. Scene-level Full Correct reproduces 400/400 for all 11 models.

## Known gaps

- **No judge receipts archived** for AURA, JoyAI, and DuplexOmni (S1). Their scene outcomes rest on timing rules and review notes recorded in `scene-basis.csv`.
- **Gemini 3.8 Live** has no frozen-protocol judge requests either. Its evidence is in `gemini/`: `historical-raw-replies.jsonl.gz` (all 400 scenes of the earlier raw capture, with each reply's text, start time, and per-reference votes against the earlier reference wording) and `manual-eof-supplement.jsonl.gz` (122 manual end-of-stream captures with raw provider events, transport result, and the scorer output). By final scoring basis: 85 scenes rest on the original capture (58 with replies, 27 silent), 122 on the manual end-of-stream captures (all observed silence), and 193 on the label `supplement`. For these 193 scenes the release archive retains only the baseline capture, in which the model produced no reply.
- **Onset only, no text** for AURA, DuplexOmni (S1), and one Qwen3.8 Flash scene (`ask_hos_med`, whose verified 15.6067 s audio onset comes from `ablations/voice-text-latency-1119.json.gz`; `replies_with_text = 185/186`): `reply-trace/` has onset times without a transcript.
- **Qwen3.8 Flash judge receipts**: `judge-receipts/qwen3.8-omni-flash-realtime.jsonl.gz` retains strictly the 31 requests matched to Qwen3.8 Flash (excluding 58 non-benchmark Qwen3.5 Flash/Plus requests from the shared judge directory).
- **27 scenes without a trace**: 7 for Qwen3.8 Flash and 20 for DuplexOmni (S1) (`trace_status = trace_unavailable`).
- **`no_reply_recorded_inferred_from_absence`** (Sage, MOSS-VL, MiniCPM-o 4.5, Venus-Omni, Gander): the scene is absent from the received-speech index, which is taken to mean no audible reply. It is an inference, not a recorded silence.
- **Per-reply onsets for Gemini** come from historical raw captures (`supplement` and `original` evidence); final-count scenes with no reply are marked `no_reply_observed_silence`.
- Raw audio of model replies, model weights, and provider-side logs are not included.

## Note on Table 10

Table 10 uses every recorded audio onset in `reply-trace/` (summarized in `table10-window-hits-from-trace.csv` and `ablations/voice-tolerance-6model.csv`), whereas `ablations/voice-text-latency-1119.json.gz` covers only the 1,119 replies that also have a paired text timestamp. For SeedRealtime the two subsets differ by three events (`ask_cafe_menu`, `ask_park_bird`, `rc_tour_pass`); for the other five models the gap is larger (for example Venus-Omni 55 versus 36 events at 0 s).
