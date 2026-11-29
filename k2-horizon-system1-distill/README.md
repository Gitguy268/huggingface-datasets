---
license: other
license_name: mixed-per-row
language:
- en
task_categories:
- text-generation
tags:
- distillation
- system-1
- k2-horizon
size_categories:
- n<1K
---

# k2-horizon-system1-distill

This is the training set for [K2-Horizon-0.9B-System1](https://huggingface.co/Lucasgitguy-co/K2-Horizon-0.9B-System1).

The answers come from [IFM/K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B) at `reasoning_effort="high"`, with up to 8K thinking tokens, on prompts from public train splits. Only answers that passed a verifier were kept:

- **Math:** `math-verify` against the ground truth.
- **Code:** the MBPP tests.
- **Instruction following:** the RLVR-IFeval constraint checkers.
- **Chat:** not degenerate.

| Column | Meaning |
| --- | --- |
| `id`, `source` | prompt id and origin |
| `mode` | `s1`: trained as prompt → empty think → `content`. `s2`: trained with the full `think` kept (thinking-mode fusion slice) |
| `prompt` | user prompt (math prompts end with the "put your final answer within \boxed{}" instruction) |
| `think` | teacher reasoning (only for `s2` rows) |
| `content` | teacher final answer, the System 1 target |
| `prompt_license` | licence of the prompt's source dataset |

Splits: train 134, validation 8.

## Licences

The generated text comes from an Apache-2.0 model. Each prompt keeps its source licence:

- GSM8K: MIT
- MATH (hendrycks_math): MIT
- MBPP: CC-BY-4.0
- RLVR-IFeval: ODC-BY
- OpenAssistant oasst2: Apache-2.0

When you reuse this data, credit those sources. The generation and filter code is in the model repo's `pipeline/` folder.
