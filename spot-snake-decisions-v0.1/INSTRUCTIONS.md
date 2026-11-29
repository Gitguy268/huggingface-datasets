# Spot Snake Models

Training and publishing starter for **MacBook Air M4, 16 GB unified memory**.
It adapts LiquidAI/d1-3B, LiquidAI/d1-2B, and cnfeichen/minimind-jev-v0.1 to
[Spot's Biscuit Snake](https://github.com/Gitguy268/spot-snake).

**Status:** all three models are trained and checked. Teacher agreement on the
1,708 held-out examples: d1-3B 99.82%, d1-2B 99.41%, MiniMind-JEV 55.80% (no
clear gain). Every saved model passed its reload check, and both d1 models'
GGUFs matched Safetensors on 32 test decisions. See VALIDATION.md and
RELEASE_NOTES.md. These are experimental custom trainers, not official Liquid AI
training commands. Published on Hugging Face only, under `Lucasgitguy-co`.

The d1 runs freeze the entire base and train rank-8 LoRA in the final language
block's feed-forward linears. This limits trainable memory and avoids propagating
gradients through the frozen attention stack. It is deliberately a small
adaptation, not full-model fine-tuning. MiniMind continues training its original
MLP head with its original frozen Chinese encoder. The models run sequentially.
Close memory-heavy applications. A 16 GB fit is a target, not a measured guarantee.
Do not disable PyTorch's MPS memory limit. If a smoke test runs out of memory,
use MiniMind locally and move the d1 runs to a larger machine. The fanless Air
may slow under sustained load. Start with small runs; no runtime estimate is claimed.

## 1. Setup on your Mac

Download the tooling and dataset, then open Terminal in that folder.
The following assumes Homebrew is installed. Skip any tools already installed.

```bash
brew install python@3.12 git node cmake
pip install -U huggingface_hub
hf download Lucasgitguy-co/spot-snake-decisions-v0.1 --repo-type dataset --local-dir spot-snake-models
cd spot-snake-models
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -c 'import torch; print("MPS:", torch.backends.mps.is_available())'

mkdir -p vendor
git clone https://github.com/Gitguy268/spot-snake.git vendor/spot-snake
git -C vendor/spot-snake checkout 5b24803abfca74e3690836a7695b1f175bb34b7b
node vendor/spot-snake/tests/logic.test.mjs
```

Allow substantial free disk space: upstream caches, full merged models, F16 and
quantized GGUFs and vision projectors coexist. Budget about
60 GB as planning headroom, not a measured storage requirement. Training downloads
the pinned model repositories and executes their custom Python code through
`trust_remote_code=True`. Model and tool revisions are recorded in sources.json.

## 2. Use or regenerate the new dataset

The included `data/` is ready to use: **14,110 train / 1,785 validation / 1,708 test**.
It uses 300 seeded episodes and no external HF data. Publish it as your new HF
dataset with the commands below. Regenerate the identical version with:

```bash
node scripts/dataset.mjs 300
```

To create a larger version, use `node scripts/dataset.mjs 1000`; this replaces
the JSONL splits and provenance. Do so before any training. Do not change the
dataset between training and verification. See data/README.md for the labeling
method and limitations. The teacher maximizes reachable room among the game's
already-filtered moves, then prefers continuing straight if tied. It is not an
optimal solver. States where all candidates are tied are omitted.

## 3. Short smoke tests

Run each command to completion before the next. Outputs are intentionally separate
from release names. Output directories must be new; choose a different suffix if
rerunning. Smoke output should not be published as a finished model.

```bash
python scripts/train_mini.py --out models/smoke-mini --epochs 1 --limit 32 --eval-limit 8
python scripts/serve.py --model models/smoke-mini --verify

python scripts/train_d1.py --model d1-2B --out models/smoke-d1-2B --epochs 1 --limit 8 --eval-limit 4
python scripts/serve.py --model models/smoke-d1-2B --verify

python scripts/train_d1.py --model d1-3B --out models/smoke-d1-3B --epochs 1 --limit 8 --eval-limit 4
python scripts/serve.py --model models/smoke-d1-3B --verify
```

The d1 trainer checks finite loss and nonzero finite adapter gradients. The saved
checkpoint verification reloads the full result and exercises candidate decisions.
An upstream API, dependency, or MPS error must be resolved before a long run;
do not interpret a downloaded base checkpoint as a trained result.

## 4. Train the release candidates

The d1 trainer checks free space before downloading, before training and before
exporting, allowing 8 GiB for OS/swap in addition to estimated output. This check
does not reserve space against other applications.

If a run failed during saving but produced both `adapter/adapter.safetensors`
and `adapter/config.json`, recover it without retraining:

```bash
python scripts/recover_d1.py --from-output models/smoke-d1-2B --out models/smoke-d1-2B-recovered --download-base
python scripts/serve.py --model models/smoke-d1-2B-recovered --verify
```

Use a new output path each time. The original folder is preserved. The optional
`--download-base` permits fetching the pinned upstream checkpoint if its cache
was removed; omit it for offline recovery. A recovered smoke checkpoint is still
a smoke checkpoint, not a full training run. Missing original training metrics
are marked unavailable rather than invented.

```bash
python scripts/train_mini.py --out models/spot-snake-minimind-jev-v0.1 --epochs 5
python scripts/serve.py --model models/spot-snake-minimind-jev-v0.1 --verify

python scripts/train_d1.py --model d1-2B --out models/spot-snake-d1-2B-v0.1 --epochs 2 --eval-limit 0
python scripts/serve.py --model models/spot-snake-d1-2B-v0.1 --verify

python scripts/train_d1.py --model d1-3B --out models/spot-snake-d1-3B-v0.1 --epochs 2 --eval-limit 0
python scripts/serve.py --model models/spot-snake-d1-3B-v0.1 --verify

python -m pip freeze > environment-tested.txt
```

For a shorter first experiment, add `--limit 1000 --eval-limit 128` and use an
experimental output name. These scripts do not resume interrupted optimizer
states. The best validation epoch is retained, and the held-out test is evaluated
after selection. Compare baseline and final teacher agreement in metrics.json;
there is no guaranteed improvement. The reload check uses 32 test examples only.
Actual episode score, survival, latency and memory still need measurement in the
game before describing the model as an improved player. No performance results
are fabricated in the generated model cards.

The d1 output contains full **sharded Safetensors**, tokenizer, custom runtime,
processor metadata, a small custom adapter checkpoint and its config, metrics,
training settings, and licenses. The adapter file is not PEFT format; use the
merged model for loading/export. MiniMind includes **head.safetensors** and a
complete frozen encoder directory. It is a ranker, not a generative MiniMind LLM.
Its source relevance temperature is reset; d1 calibration is also reset. New
probabilities are not claimed to be calibrated.

## 5. Export both d1 models to GGUF

The pinned llama.cpp revision has dedicated d1 LFM2 and d1 LFM3 converters.
The script produces F16, Q4_K_M and an F16 vision projector. The game uses text
states, so the projector is provided for completeness, not used by the game.
Conversion dependencies are installed in a separate `.venv-gguf` environment;
they must not be installed in the training `.venv`. A temporary metadata view
adapts Transformers 5 tokenizer names to the pinned Transformers 4 converter,
checks the vocabulary and sample token IDs, and preserves the saved checkpoint.

```bash
bash scripts/export_gguf.sh models/spot-snake-d1-2B-v0.1
python scripts/verify_gguf.py --model models/spot-snake-d1-2B-v0.1

bash scripts/export_gguf.sh models/spot-snake-d1-3B-v0.1
python scripts/verify_gguf.py --model models/spot-snake-d1-3B-v0.1
```

Verification starts a local llama-server for each file sequentially and calls
`/v1/systemone`. It records valid moves, agreement with Safetensors and teacher
agreement in gguf-check.json. Review differences before release; converting a
file alone does not establish inference parity or quality. This check covers text
choice questions only; the projector and other upstream modalities are untested.

**MiniMind-JEV has no verified stock GGUF converter for its custom MLP ranking
head.** Publish its Safetensors and encoder. Converting just BGE would omit the
trained head. No fake GGUF is created. A complete MiniMind GGUF needs a custom
converter and inference implementation; that work is outside this starter.

## 6. Play using a trained model

```bash
python scripts/patch_game.py
python scripts/serve.py --model models/spot-snake-minimind-jev-v0.1
# Open http://127.0.0.1:8000 and press AI plays.
```

Stop the server with Ctrl-C and substitute either d1 model directory to switch
models. The generated `vendor/spot-snake/local-model.html` retains the existing
move filter and sends its question to the local server. This runs on your Mac;
it does not make the models run inside ONNX Runtime Web or alter the published
spot-snake website. A GGUF file is not a drop-in ONNX model. The server binds to
localhost and serves the patched game from the same origin.

## 7. Publish the dataset and models on Hugging Face

Everything is published on Hugging Face under `Lucasgitguy-co`; there is no
GitHub repository or release. Log in with a write token through the interactive
prompt, never in a file. The repos are **public**, so review model outputs,
metrics, GGUF comparisons and the licence scope first.

```bash
hf auth login
python scripts/publish_hf.py --check   # runs every check, uploads nothing
python scripts/publish_hf.py           # add --namespace NAME to publish elsewhere
```

This publishes:

- `Lucasgitguy-co/spot-snake-decisions-v0.1` (dataset): the JSONL splits plus
  this toolkit (scripts, licences, sources.json, these instructions as
  INSTRUCTIONS.md), so downloading it gives everything needed to retrain
- `Lucasgitguy-co/spot-snake-d1-3B-v0.1`
- `Lucasgitguy-co/spot-snake-d1-2B-v0.1`
- `Lucasgitguy-co/spot-snake-minimind-jev-v0.1`
- a "Spot Snake models" collection holding all four

Nothing is uploaded unless every model has its card, LICENSE, NOTICE and
reload check, both d1 models have a GGUF check, and no text file contains a
personal path or email address. Model uploads are resumable: rerun the same
command after an interruption. These are smoke checks, not an automatic
quality acceptance decision.

## Licenses and verified references

The tooling, the dataset and MiniMind-JEV are MIT. Both d1 models are
**LvW-license-Snake-1.0**: the LFM Open License v1.0 covers each model as a
whole and Apache-2.0 covers only the new contributions. See LICENSING.md. Do
not label a complete Liquid-derived model as MIT or Apache-2.0 only.

- [d1-3B model and native decision API](https://huggingface.co/LiquidAI/d1-3B)
- [d1-2B model and native decision API](https://huggingface.co/LiquidAI/d1-2B)
- [MiniMind-JEV head, encoder and licensing](https://huggingface.co/cnfeichen/minimind-jev-v0.1)
- [llama.cpp LFM2/d1 converter](https://github.com/ggml-org/llama.cpp/blob/1b6935b227b9f9aa89deea8016c0e208f547446f/conversion/lfm2.py)
- [llama.cpp LFM3/d1 converter](https://github.com/ggml-org/llama.cpp/blob/1b6935b227b9f9aa89deea8016c0e208f547446f/conversion/lfm3.py)
- [HF upload API](https://huggingface.co/docs/huggingface_hub/guides/upload)
