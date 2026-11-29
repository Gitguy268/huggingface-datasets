"""SPDX-License-Identifier: MIT"""
import json
import re
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / 'sources.json').read_text())

def device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

def rows(split, limit=0):
    data = [json.loads(s) for s in (ROOT / 'data' / f'{split}.jsonl').read_text().splitlines() if s]
    return data[:limit] if limit else data

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def zh_text(row, option):
    # Same deterministic translation at training and inference; preserves numeric features.
    translations = [('Which way should Spot step next to reach the ', 'Spot下一步往哪里走才能到达'),
        (' without getting boxed in?', '且不被困住？'), ('Spot is ', 'Spot长'),
        (' squares long on a ', '格，场地'), (' by ', '乘'), (' lawn, heading ', '格，朝向'),
        ('The ', ''), (' is ', '在'), ('golden biscuit','金色饼干'), ('biscuit','饼干'),
        ('eats the ', '吃到'), ('goes toward the ', '靠近'), ('goes away from the ', '远离'),
        (', leaves ', '，留下'), (' open squares','个可达空格'), (' and ', '和'), ('here','这里')]
    s = row['state'] + '\n' + row['ask'] + '\n候选动作：' + option
    for a,b in translations:
        s=s.replace(a,b)
    for a,b in [('up','上'),('down','下'),('left','左'),('right','右')]:
        s=re.sub(r'\b'+a+r'\b',b,s)
    return s

def licenses(out, key):
    import shutil
    out=Path(out); (out/'licenses').mkdir(exist_ok=True)
    d1=key.startswith('d1')
    names=['Apache-2.0.txt', f'{key}-LFM-1.0.txt'] if d1 else ['minimind-MIT.txt','BGE-MIT.txt']
    stale=out/'licenses'/'Apache-2.0.txt'
    if not d1 and stale.exists(): stale.unlink()  # MiniMind is MIT throughout now
    for name in names:
        shutil.copy2(ROOT/'licenses'/name,out/'licenses'/name)
    if d1:
        (out/'LICENSE').write_text(f'''LvW-license-Snake-1.0

This model is a modified version of {SOURCES["models"][key][0]}. Two licences apply together:

1. LFM Open License v1.0 (licenses/{key}-LFM-1.0.txt) covers the model as a whole, because it is
   derived from Liquid AI weights. Its conditions carry over, including the commercial-use limit
   for organisations with annual revenue of USD 10 million or more (Section 5).
2. Apache-2.0 (licenses/Apache-2.0.txt) covers the new Spot Snake contributions: the trained adapter,
   training settings, metrics and model card. Copyright (c) 2026 Lucas Van De Weerd.

Apache-2.0 does not replace the LFM Open License for the Liquid AI weights. See NOTICE.
''')
    else:
        (out/'LICENSE').write_text('''MIT License

Copyright (c) 2026 Lucas Van De Weerd (Spot Snake training contributions)
Copyright (c) 2026 Chen Fei (vicfei) (MiniMind-JEV head, licenses/minimind-MIT.txt)
Copyright (c) 2022 staoxiao (BAAI/bge-small-zh-v1.5 encoder, licenses/BGE-MIT.txt)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
''')
    (out/'NOTICE').write_text(f'Modified checkpoint: post-trained for Spot Snake using the supplied synthetic room-teacher dataset.\n'
        f'Upstream model: {SOURCES["models"][key][0]} at {SOURCES["models"][key][1]}.\n'
        'Training modifies weights, regenerates saved metadata and resets calibration. Upstream runtime source is retained unchanged. No upstream benchmark or calibration claims carry over.\n')

HF_NAMESPACE = 'Lucasgitguy-co'
DATASET = f'{HF_NAMESPACE}/spot-snake-decisions-v0.1'
NAMES = {'d1-3B': 'spot-snake-d1-3B-v0.1', 'd1-2B': 'spot-snake-d1-2B-v0.1', 'minimind': 'spot-snake-minimind-jev-v0.1'}

def _pct(m):
    return f"{m['teacher_agreement']*100:.2f}% ({m['examples']:,} rows)"

def card(out,key,metrics):
    """Write the model card from the files saved next to it (reload and GGUF checks are optional)."""
    out=Path(out); base,revision=SOURCES['models'][key]
    d1=key.startswith('d1'); name=NAMES[key]
    scope=('**LvW-license-Snake-1.0**: the LFM Open License v1.0 covers the model as a whole (it is derived from '
           'Liquid AI weights, so its commercial-use limit still applies), and Apache-2.0 covers the new Spot Snake '
           'contributions. A plain MIT or Apache-2.0 licence is not possible for this model. These apply together' if d1
           else '**MIT**: the MiniMind-JEV head, the BGE encoder and the new Spot Snake training are all MIT')
    rows_=[]
    if 'baseline_validation' in metrics: rows_.append(('Base model, validation', _pct(metrics['baseline_validation'])))
    if metrics.get('epochs'):
        best=max(metrics['epochs'],key=lambda m:m['teacher_agreement'])
        rows_.append((f"Best of {len(metrics['epochs'])} epochs, validation", _pct(best)))
    if 'test' in metrics: rows_.append(('Selected checkpoint, held-out test', _pct(metrics['test'])))
    reload=out/'reload-check.json'
    if reload.exists():
        r=json.loads(reload.read_text()); rows_.append(('Saved files reloaded, test subset', _pct(r)))
    gguf=out/'gguf-check.json'
    if gguf.exists():
        for f,r in json.loads(gguf.read_text()).items():
            rows_.append((f'{f}, same move as Safetensors', f"{r['agreement_with_safetensors']*100:.2f}% ({r['examples']} rows)"))
    table='\n'.join(f'| {a} | {b} |' for a,b in rows_)
    note=''
    if metrics.get('epochs') and 'baseline_validation' in metrics:
        gain=max(m['teacher_agreement'] for m in metrics['epochs'])-metrics['baseline_validation']['teacher_agreement']
        if gain<0.01:
            note=('\n**Training gave no clear gain on this task.** The selected checkpoint is within one point '
                  'of the untrained model. It is published for completeness and comparison.\n')
    if (out/'recovery.json').exists():
        note+=('\nThe first full save ran out of disk, so these weights were rebuilt by merging the saved trained '
               'adapter into the pinned base. Nothing was retrained; `recovery.json` records how.\n')
    files=(['`model-0000N-of-0000M.safetensors`: full merged weights (bf16)',
            '`adapter/`: the small rank-8 adapter that was trained (custom format, not PEFT)']
           +(['`gguf/model-f16.gguf`, `gguf/model-Q4_K_M.gguf`: llama.cpp text model',
              ('`gguf/mmproj-f16.gguf`: unmodified vision projector (not tested)' if (out/'gguf/mmproj-f16.gguf').exists() else
               'vision projector: use `mmproj-d1-3B-F16.gguf` from [LiquidAI/d1-3B-GGUF](https://huggingface.co/LiquidAI/d1-3B-GGUF); '
               'training left the vision tower unchanged, and the pinned llama.cpp cannot convert this variant\'s projector (not tested)')]
             if (out/'gguf').exists() else [])
           +['upstream runtime code and tokenizer, unchanged'] if d1 else
           ['`head.safetensors`: trained ranking head', '`encoder/`: frozen BAAI/bge-small-zh-v1.5 encoder'])
    files+= ['`metrics.json`, `training.json`, `reload-check.json`: what was measured',
             '`LICENSE`, `NOTICE`, `licenses/`: licence texts']
    use=(f'''```bash
pip install "transformers>=5.22,<6" torch safetensors
hf download {HF_NAMESPACE}/{name} --local-dir models/{name}
# then, from the tooling (see below):
python scripts/serve.py --model models/{name}          # local game at http://127.0.0.1:8000
```

GGUF, with llama.cpp at revision `{SOURCES['llama_cpp'][:7]}` or later:

```bash
llama-server -m gguf/model-Q4_K_M.gguf --port 8099
# POST /v1/systemone with a state and a choice question (see scripts/verify_gguf.py)
```''' if d1 else f'''```bash
hf download {HF_NAMESPACE}/{name} --local-dir models/{name}
python scripts/serve.py --model models/{name}          # local game at http://127.0.0.1:8000
```

No GGUF: llama.cpp has no converter for the custom MiniMind ranking head.''')
    (out/'README.md').write_text(f'''---
{'license: other'+chr(10)+'license_name: lvw-license-snake-1.0'+chr(10)+'license_link: LICENSE' if d1 else 'license: mit'}
base_model: {base}
datasets:
- {DATASET}
tags:
- spot-snake
- decision-model
- game-ai{chr(10)+"- gguf" if (out/"gguf").exists() else ""}
---
# Spot Snake {'MiniMind-JEV' if key=='minimind' else key}

[{base}](https://huggingface.co/{base}) post-trained to pick moves in
[Spot's Biscuit Snake](https://github.com/Gitguy268/spot-snake). It learns from the
[Spot Snake Decisions](https://huggingface.co/datasets/{DATASET}) dataset: the game offers the safe moves and the
model ranks them, copying a simple teacher that keeps the most open room.

## Results

Teacher agreement: how often the model picks a move the teacher accepts. This is not
game score, win rate or speed; those have not been measured.

| Check | Teacher agreement |
|---|---|
{table}
{note}
## Files

{chr(10).join('- '+f for f in files)}

## Use

{use}

The scripts, dataset generator and step-by-step instructions are in the
[dataset repo](https://huggingface.co/datasets/{DATASET}) (`scripts/`, `INSTRUCTIONS.md`).
{'Loads with `AutoModel.from_pretrained(..., trust_remote_code=True)`; it runs the upstream d1 code shipped in this repo.' if d1 else 'The head is a ranker, not a text generator.'}

## Limits

- Ranks only the moves the game already marks as safe; keep the game's collision checks.
- The teacher is a heuristic, not an optimal player. Matching it is the whole goal here.
- Confidence scores are not calibrated after training.

## Licence

{scope}. See `LICENSE`, `NOTICE` and `licenses/`.
Base: `{base}` at `{revision[:10]}`.

<details><summary>Raw metrics</summary>

```json
{json.dumps(metrics,indent=2)}
```

</details>
''')
