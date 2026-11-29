---
license: mit
language:
- en
- nl
task_categories:
- text-classification
tags:
- synthetic
- spot-snake
- system-one
- typed-decisions
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
  - split: challenge_validation
    path: challenge_validation.jsonl
  - split: challenge_test
    path: challenge_test.jsonl
---
# Spot Snake Decisions v0.2 for Laya

This dataset teaches a typed choice model to rank candidate moves in Spot’s Biscuit Snake. The teacher selects the move with the most reachable squares. It prefers the current direction among tied maxima and accepts all remaining tied maxima when none continues straight.

| Split | Rows | Scenarios | Inputs |
|---|---:|---:|---|
| Train | 6,000 | 6,000 | 2,000 sampled v0.1 cases and 4,000 challenge cases |
| Validation | 1,785 | 1,785 | Original v0.1, English |
| Test | 1,708 | 1,708 | Original v0.1, English |
| Challenge validation | 1,450 | 725 | Paired English and Dutch |
| Challenge test | 1,600 | 800 | Paired English and Dutch |

The challenge uses all immediately legal, non-reversing candidates from freshly seeded games. It uses the pinned game’s `roomAfter` for legality and reachable area. The ordinary v0.1 interface has additional room and food-progress filters. The challenge prompt explicitly asks for maximum room first. It measures the room-ranking skill on this broader candidate set.

Training includes 1,000 examples in each of four challenge groups. The heading loses, the heading is unavailable, the heading wins when room counts differ, or the room counts are equal and heading breaks the tie. Each challenge group has 500 English and 500 template-translated Dutch examples. Each training scenario appears in one language. Evaluation uses both languages on the same challenge boards. Counts and baseline results are in `provenance.json`.

Game episodes and observable English state and option sets are disjoint across training, validation and test. Different episodes can still produce similar positions. The legacy test retains its original candidate order. The heading baseline picks the heading when available and the first listed option otherwise. It scores 99.94% on the legacy test and 62.75% on the challenge test.

Rows include `state`, `questions`, and `gold` for Laya. `gold.move.probabilities` is uniform over the accepted winners. The `winners` list supports teacher agreement with ties. Option keys stay `up`, `down`, `left`, and `right` in both languages for game integration.

The board states are synthetic. Agreement measures how closely a model follows the heuristic. Gameplay score and win rate require a separate rollout benchmark. Language coverage for this task is English and Dutch.

Original data and game attribution are in `LICENSE` and `NOTICE`. [v0.1 dataset revision](https://huggingface.co/datasets/Lucasgitguy-co/spot-snake-decisions-v0.1/tree/7f8425c8bd3c91c0443c70ee1b03f0130308dc55) · [Pinned game source](https://github.com/Gitguy268/spot-snake/tree/5b24803abfca74e3690836a7695b1f175bb34b7b)
