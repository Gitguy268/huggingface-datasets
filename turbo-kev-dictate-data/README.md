---
license: other
license_name: mixed-per-row
language:
- en
task_categories:
- automatic-speech-recognition
- text-generation
tags:
- dictation
- disfluency-removal
- asr-post-processing
---

# turbo-kev-dictate-data

The text side of the training and evaluation data of [Turbo-Kev-Dictate-1.4B](https://huggingface.co/Lucasgitguy-co/Turbo-Kev-Dictate-1.4B):
targets, the Whisper-large-v3-turbo teacher transcripts and every evaluation output. No audio is included; each audio
row names its source clip (`audio` = `<set>/<id>.flac`), which is downloadable from the source dataset.

| File | Rows |
|---|---:|
| `text/train.jsonl` | 6,414 |
| `audio/train.jsonl` | 23,449 |
| `text/valid.jsonl` | 494 |
| `audio/valid.jsonl` | 394 |
| `teacher/dis-test.jsonl` | 250 |
| `teacher/dis-train.jsonl` | 4,500 |
| `teacher/dis-val.jsonl` | 250 |
| `teacher/fleurs-en-test.jsonl` | 350 |
| `teacher/fleurs-en-train.jsonl` | 1,474 |
| `teacher/fleurs-multi.jsonl` | 238 |
| `teacher/long.jsonl` | 6 |
| `teacher/ls-clean-300.jsonl` | 300 |
| `teacher/ls-train.jsonl` | 12,000 |
| `teacher/say-test.jsonl` | 194 |
| `teacher/vox-en-train.jsonl` | 4,500 |
| `eval/eval-cascade-rows.jsonl` | 1,340 |
| `eval/eval-fused-rows.jsonl` | 1,338 |
| `eval/eval-fused-torch-subset-rows.jsonl` | 90 |
| `eval/eval-gguf-Q4_K_M-f16-rows.jsonl` | 1,094 |
| `eval/eval-gguf-Q5_K_M-f16-rows.jsonl` | 1,094 |
| `eval/eval-gguf-Q5_K_M-q8_0-rows.jsonl` | 1,094 |
| `eval/eval-gguf-Q6_K-f16-rows.jsonl` | 1,094 |
| `eval/eval-gguf-Q8_0-f16-rows.jsonl` | 1,094 |
| `eval/eval-whisper-rows.jsonl` | 1,338 |

- `text/*.jsonl`: stage-1 pairs, `input` (a transcript) → `target` (the clean text).
- `audio/*.jsonl`: stage-2 rows, `input` is the teacher transcript of the clip, `target` the clean text.
- `teacher/*.jsonl`: oxide-lab whisper.cpp q8_0 Whisper-large-v3-turbo transcripts (`hyp`), beam 5, English.
- `eval/*.jsonl`: the outputs behind every number on the model cards (raw Whisper, cascade, fused, each GGUF quant).

Every target can be reached from its input by deleting words; DisfluencySpeech targets are built from the teacher's
words, not copied from the human transcript (kept in `transcript_c` for scoring). Leak check: no training clip or
text is in any test set.

## Licences

Each row's `license` field names its source: DisfluencySpeech Apache-2.0 (utterance texts from Switchboard-1), FLEURS
CC-BY-4.0, VoxPopuli CC0-1.0, LibriSpeech CC-BY-4.0, OpenAssistant oasst2 Apache-2.0. Teacher transcripts were made
with OpenAI's Whisper-large-v3-turbo (MIT). Our additions are CC-BY-4.0 (`LICENSE-CC-BY-4.0.txt`).
