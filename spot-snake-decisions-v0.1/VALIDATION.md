# Starter validation

- All Python files parsed successfully; shell and dataset JavaScript syntax checked.
- Original pinned game tests: 119,876 candidate moves, none fatal.
- Patched game JavaScript parsed successfully.
- Dataset audit: no repeated IDs, disjoint episode splits, labels match the room-then-straight teacher, every row has at least one losing candidate.
- Split counts: {"train": 14110, "validation": 1785, "test": 1708}.

## Follow-up checks, 2026-11-03

- User's MiniMind full run completed: best validation teacher agreement 0.5770308123 (1,785 rows), held-out test 0.5579625293 (1,708 rows), and saved-model reload succeeded.
- User's d1-2B eight-example smoke training reached export, then ran out of disk space. Its adapter survived. This is not a complete saved-model validation.
- Added and tested insufficient/sufficient disk-space branches before downloading/training/saving. GGUF export now also checks disk headroom.
- Added recovery from the saved adapter without retraining; it preserves the source folder and marks missing original metrics as unavailable.
- At this point no GGUF runtime verification or publishing had been performed, and full d1 training quality had not yet been measured; see subsequent checks below.

- Recovered d1-2B smoke checkpoint: four weight shards written; reloaded successfully on MPS; all 32 predicted moves were valid candidates. Teacher agreement was 0.375 before save and after reload. This is an eight-training-example smoke model, not a release-quality model.
- Fixed source tokenizer read-only permissions in exported copies; regression check preserved the source permissions while allowing output writes.
- Fixed Transformers rewriting the native LFM3 configuration entry point on save; regression check and real checkpoint reload passed.
- Original failed smoke folder and completed MiniMind output were preserved.

## Follow-up checks, 2026-11-04

- Full d1-2B completed two epochs: baseline validation teacher agreement 0.2532212885, final validation 0.9910364146 (1,785 rows), held-out test 0.9941451991 (1,708 rows). Saved-model reload passed with teacher agreement 1.0 on 32 rows. These measure agreement with the heuristic teacher, not game win rate.
- Initial GGUF export failed because installing llama.cpp requirements downgraded the training environment from Transformers 5.22.1 to 4.57.6, which cannot load `TokenizersBackend` metadata.
- Export now uses a dedicated `.venv-gguf`. The converter wrapper adapts tokenizer class and special-token metadata in a temporary symlink view, retaining original checkpoint bytes and avoiding copies of the large weights.
- Restored training versions: torch 2.15.0, torchvision 0.29.2, transformers 5.22.1, huggingface_hub 2.4.0, numpy 2.5.4. `pip check` reported no broken requirements.
- Tokenizer regression checks passed: complete vocabulary unchanged, matching token IDs for state/question/options in 32 held-out rows, original config/tokenizer SHA-256 hashes unchanged, staged weights are symlinks.
- d1-2B F16 and Q4_K_M GGUFs exported and tested on Metal with the pinned llama-server: both matched Safetensors on all 32 tested decisions and achieved teacher agreement 1.0 on those rows. This is a small text-choice parity check, not full-test GGUF evaluation.
- The F16 vision projector exported successfully; vision inference has not been tested. d1-3B and remote publication remain pending.

## Follow-up checks, 2026-11-05

- d1-3B full run (two epochs, from 2026-11-04): baseline validation teacher agreement 0.9781512605 (1,785 rows), best validation 0.9960784314, held-out test 0.9982435597 (1,708 rows). The base model already followed the teacher closely, so the gain is small.
- Its first full save ran out of disk. The weights were rebuilt with `recover_d1.py` from the saved adapter, without retraining: 7 Safetensors shards; the merged model matched the teacher on 32/32 test rows before saving, and the saved-model reload check also scored 1.0 on 32 rows.
- d1-3B F16 (5.4 GB) and Q4_K_M (1.67 GB) GGUFs exported with the pinned llama.cpp and tested on Metal: both matched Safetensors on all 32 tested decisions with teacher agreement 1.0. Same small parity check as d1-2B, not a full-test GGUF evaluation.
- The pinned llama.cpp has no projector converter for LFM2-based d1 checkpoints (d1-3B; `Model D1Model is not supported`). `export_gguf.sh` now skips that step for them, and the card points to Liquid AI's `mmproj-d1-3B-F16.gguf` in LiquidAI/d1-3B-GGUF, since the vision tower is unchanged. Vision is untested for both d1 models.
- Publishing moved to Hugging Face only; the GitHub repository and release steps were removed.
