# Spot Snake models v0.1

Experimental adaptations of three small models to a synthetic Spot's Biscuit
Snake teacher (maximise reachable room, then prefer going straight). Published
on Hugging Face only.

- Dataset and tooling: https://huggingface.co/datasets/Lucasgitguy-co/spot-snake-decisions-v0.1
- d1-3B: https://huggingface.co/Lucasgitguy-co/spot-snake-d1-3B-v0.1
- d1-2B: https://huggingface.co/Lucasgitguy-co/spot-snake-d1-2B-v0.1
- MiniMind-JEV: https://huggingface.co/Lucasgitguy-co/spot-snake-minimind-jev-v0.1

## Measured teacher agreement

| Model | Base, validation | Best epoch, validation | Held-out test (1,708) |
| --- | --- | --- | --- |
| d1-3B | 97.82% | 99.61% | 99.82% |
| d1-2B | 25.32% | 99.10% | 99.41% |
| MiniMind-JEV | 56.30% | 57.70% | 55.80% |

Validation has 1,785 rows. d1-3B already followed the teacher closely before
training, so its gain is small. MiniMind-JEV showed no clear gain and is
published for comparison. These numbers measure agreement with a heuristic
teacher, not game score, survival or latency, and probabilities are not
calibrated.

## Files

Each d1 repo holds full merged Safetensors, the small rank-8 adapter that was
trained, and F16 and Q4_K_M GGUFs. Both GGUFs of both models picked the same
move as Safetensors on all 32 tested decisions (a small parity check, not a
full-test GGUF evaluation). d1-2B also has an F16 vision projector; for d1-3B
the pinned llama.cpp cannot convert the projector, so use Liquid AI's
`mmproj-d1-3B-F16.gguf` from LiquidAI/d1-3B-GGUF. Training left both vision
towers unchanged, and vision is not tested. MiniMind-JEV holds the
trained ranking head and its frozen encoder; it has no GGUF because llama.cpp
has no converter for the custom head.

d1-3B was rebuilt from its saved adapter after the first full save ran out of
disk; it was not retrained (see `recovery.json` in its repo).

Licences: dataset, tooling and MiniMind-JEV are MIT. Both d1 models are
LvW-license-Snake-1.0: the LFM Open License v1.0 covers each model, and
Apache-2.0 covers the new contributions only. See LICENSING.md.
