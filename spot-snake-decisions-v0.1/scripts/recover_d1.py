"""SPDX-License-Identifier: MIT. Export a saved adapter after a failed full save.

No retraining and no optimizer resume. Source output is never modified.
"""
import argparse
import json
import shutil
from pathlib import Path
import torch
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from common import SOURCES,rows,write_json,licenses,card
from train_d1 import load,check_space,copy_runtime,save_merged,evaluate

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--from-output',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--eval-limit',type=int,default=32)
    ap.add_argument('--download-base',action='store_true',help='Allow fetching the pinned base if its cache was removed')
    args=ap.parse_args()
    source=Path(args.from_output);out=Path(args.out)
    if out.exists(): raise SystemExit('Use a new output directory; existing files are preserved.')
    cfg=json.loads((source/'adapter/config.json').read_text())
    if cfg.get('format')!='spot-snake-custom-lora-v1' or cfg.get('module')!='model.language_model.layers.-1.feed_forward':
        raise ValueError('Unsupported adapter format or target')
    key=next((k for k,v in SOURCES['models'].items() if k.startswith('d1-') and v==[cfg['base_model'],cfg['revision']]),None)
    if key is None: raise ValueError('Adapter base/revision does not match sources.json')
    estimate={'d1-2B':4_000_000_000,'d1-3B':6_400_000_000}[key]
    check_space(out,estimate*(2 if args.download_base else 1))
    # Reuse the pinned base when available; fetching a missing cache is explicit.
    print('Locating pinned base model...',flush=True)
    snapshot=snapshot_download(cfg['base_model'],revision=cfg['revision'],local_files_only=not args.download_base)
    print('Loading base model...',flush=True)
    model,engine,prompt=load(snapshot)
    model.requires_grad_(False)
    weights=load_file(str(source/'adapter/adapter.safetensors'))
    ff=model.model.language_model.layers[-1].feed_forward
    targets={name:m for name,m in ff.named_children() if isinstance(m,torch.nn.Linear)}
    expected={f'{name}.{part}' for name in targets for part in ('a','b')}
    if set(weights)!=expected: raise ValueError('Adapter tensors do not match the final feed-forward block')
    with torch.no_grad():
        for name,m in targets.items():
            a,b=weights[name+'.a'],weights[name+'.b']
            if list(a.shape)!=[cfg['rank'],m.in_features] or list(b.shape)!=[m.out_features,cfg['rank']]:
                raise ValueError('Adapter shape mismatch')
            if not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('Nonfinite adapter')
            # Compute on CPU to avoid extra temporary GPU allocations.
            m.weight.add_((b.float() @ a.float() * cfg['scale']).to(device=m.weight.device,dtype=m.weight.dtype))
    out.mkdir(parents=True)
    copy_runtime(snapshot,out);shutil.copytree(source/'adapter',out/'adapter')
    if (source/'metrics.json').exists():
        metrics=json.loads((source/'metrics.json').read_text())
    else:
        metrics={'original_training_metrics':'Unavailable: original save failed before metrics were written.'}
    print('Adapter merged; checking recovered predictions...',flush=True)
    metrics['recovery_test']=evaluate(model,engine,prompt,rows('test',args.eval_limit))
    write_json(out/'metrics.json',metrics)
    if (source/'training.json').exists():shutil.copy2(source/'training.json',out/'training.json')
    write_json(out/'recovery.json',{'source':str(source),'base_model':cfg['base_model'],
        'base_revision':cfg['revision'],'retrained':False,'eval_limit':args.eval_limit})
    licenses(out,key);card(out,key,metrics)
    print('Saving recovered full checkpoint...',flush=True)
    save_merged(model,engine,out,key)
    print('Recovered full checkpoint:',out,flush=True)

if __name__=='__main__':main()
