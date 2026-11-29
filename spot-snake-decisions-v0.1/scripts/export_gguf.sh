#!/usr/bin/env bash
set -euo pipefail
model_dir=${1:?Usage: bash scripts/export_gguf.sh models/spot-snake-d1-3B-v0.1}
test -f "$model_dir/reload-check.json"
# Optional overrides keep tools outside a cloud-synced folder.
LLAMA_CPP=${LLAMA_CPP:-vendor/llama.cpp}
GGUF_PY=${GGUF_PY:-.venv-gguf/bin/python}
export LLAMA_CPP
python - "$model_dir" <<'PY'
import shutil,sys
from pathlib import Path
p=Path(sys.argv[1])
weights=sum(f.stat().st_size for f in p.glob('*.safetensors'))
if not weights: raise SystemExit('No merged Safetensors checkpoint found')
needed=2*weights+8*1024**3
free=shutil.disk_usage(p).free
if free<needed:
    raise SystemExit(f'GGUF export needs approximately {needed/1024**3:.1f} GiB free including build/swap headroom; only {free/1024**3:.1f} GiB available.')
PY
if [ ! -d "$LLAMA_CPP" ]; then
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
fi
revision=$(python -c 'import json; print(json.load(open("sources.json"))["llama_cpp"])')
git -C "$LLAMA_CPP" checkout "$revision"
if [ ! -x "$GGUF_PY" ]; then
  python -m venv .venv-gguf
fi
"$GGUF_PY" -m pip install -r "$LLAMA_CPP"/requirements/requirements-convert_hf_to_gguf.txt
cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP"/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build "$LLAMA_CPP"/build --config Release -j 4 --target llama-quantize llama-server
mkdir -p "$model_dir/gguf"
"$GGUF_PY" scripts/convert_gguf.py "$model_dir" --outfile "$model_dir/gguf/model-f16.gguf" --outtype f16
"$LLAMA_CPP"/build/bin/llama-quantize "$model_dir/gguf/model-f16.gguf" "$model_dir/gguf/model-Q4_K_M.gguf" Q4_K_M
# Keep the unmodified vision tower available as a separate projector artifact.
# The pinned llama.cpp only converts LFM3-based d1 projectors (d1-2B). For LFM2-based
# d1-3B, use mmproj-d1-3B-F16.gguf from LiquidAI/d1-3B-GGUF: the tower is untouched.
if python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]+"/config.json"))["model_type"]!="lfm3_vl")' "$model_dir"; then
  "$GGUF_PY" scripts/convert_gguf.py "$model_dir" --mmproj --outfile "$model_dir/gguf/mmproj-f16.gguf" --outtype f16
else
  echo 'No projector converter for this d1 variant at the pinned llama.cpp; see LiquidAI/d1-3B-GGUF.'
fi
git -C "$LLAMA_CPP" rev-parse HEAD > "$model_dir/gguf/llama-cpp-revision.txt"
echo 'Conversion completed. Test the /v1/systemone endpoint before publishing a GGUF quality claim.'
