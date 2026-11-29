---
license: other
license_name: mixed-per-row
language:
- en
task_categories:
- text-generation
tags:
- dictation
- disfluency-removal
- asr-post-processing
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/valid.jsonl
  - split: test
    path: data/test.jsonl
---

# lvw-dictate-cleanup

Text pairs used to train [LvW-Dictate-1.5B](https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B): a speech transcript in, the same transcript with fillers, repeats, false starts and self-corrections removed out. No audio is included.

| Split | Rows | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| train | 14,958 | 4,488 | 4,500 | 3,970 | 2,000 |
| validation | 497 | 250 | 73 | 74 | 100 |
| test | 444 | 250 | – | – | 194 |

| Part | Source | `input` | `target` |
|---|---|---|---|
| A | [amaai-lab/DisfluencySpeech](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech) | Phonon-2.5's transcript of the recording | that transcript minus the words the human annotation marks as filler, discourse marker or restart |
| B | [google/fleurs](https://huggingface.co/datasets/google/fleurs) en, [facebook/voxpopuli](https://huggingface.co/datasets/facebook/voxpopuli) en | Phonon-2.5's transcript | the same text (bare uh/um removed) |
| C | the same transcripts as B | with rule-made fillers, repeats, restarts and self-corrections | the original transcript |
| D | [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) first-turn English prompts | the prompt, 65% with rule-made disfluencies | the original prompt (never an answer) |

Every target can be reached from its input by deleting words. Part A targets are built from Phonon's words, not copied from the human clean transcript, so a model trained on them never learns to write words the speech recognizer did not produce. The human transcript is kept in `transcript_c` for scoring.

Fields: `id`, `part`, `source`, `input`, `target`, `license`; part A rows also have `transcript_c` (DisfluencySpeech's clean transcript) and `dropped` (number of words removed).

- Transcripts made with [FermionResearch/Phonon-2.5](https://huggingface.co/FermionResearch/Phonon-2.5) through fermion-research 0.2.15 on a MacBook Air M4.
- Leak check: no training input or target equals any validation or test text, or any FLEURS/LibriSpeech evaluation reference.
- Test prompts whose typed original already contained a repeated word or a filler were left out, because their right answer is ambiguous.

## Licences

Each row's `license` field names its source licence: DisfluencySpeech Apache-2.0 (its utterance texts come from the Switchboard-1 corpus), FLEURS CC-BY-4.0, VoxPopuli CC0-1.0, OASST2 Apache-2.0. Phonon-2.5 (CC-BY-4.0, Fermion Research) produced the transcripts. The code that built this dataset is in the model repository.
