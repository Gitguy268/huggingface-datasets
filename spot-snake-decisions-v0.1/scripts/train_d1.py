"""SPDX-License-Identifier: MIT
Experimental native decision-loss trainer, pinned to sources.json.
Only final-block feed-forward LoRA is trained; the frozen prefix builds no graph.
"""
import argparse
import importlib
import json
import math
import random
import shutil
import stat
from pathlib import Path
import torch
from torch import nn
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoModel
from common import SOURCES, device, rows, write_json, licenses, card

def check_space(path, weight_bytes, reserve_bytes=8 * 1024**3):
    """Leave room for model output plus OS/swap; never delete existing files."""
    probe=Path(path).resolve()
    while not probe.exists(): probe=probe.parent
    free=shutil.disk_usage(probe).free
    needed=weight_bytes+reserve_bytes
    if free<needed:
        raise SystemExit(f'Insufficient disk space at {probe}: {free/1024**3:.1f} GiB free; '
                         f'need at least {needed/1024**3:.1f} GiB including an 8 GiB reserve. '
                         'Free space or select an output location on a larger disk. No files were deleted.')

def copy_runtime(snapshot,out):
    for f in Path(snapshot).iterdir():
        if f.is_file() and (f.suffix in {'.py','.json','.jinja','.txt','.model'} or f.name in {'LICENSE','NOTICE'}):
            if f.name not in {'calibration.json','model.safetensors.index.json'}:
                target=Path(out)/f.name
                shutil.copy2(f,target)
                # Hub blobs may be read-only; exported copies must remain writable
                # because save_pretrained regenerates tokenizer/config metadata.
                target.chmod(stat.S_IMODE(target.stat().st_mode)|stat.S_IWUSR)

def save_merged(model,engine,out,key):
    check_space(out,sum(p.numel()*p.element_size() for p in model.parameters()))
    runtime_map=dict(getattr(model.config,'auto_map',{}))
    model.save_pretrained(out,safe_serialization=True,max_shard_size='1GB')
    # Transformers may replace the native shim with configuration_lfm3_vl.
    # The native shim registers the nested lfm3 config; preserve its entry point.
    if runtime_map:
        config_path=Path(out)/'config.json'
        saved=json.loads(config_path.read_text())
        saved['auto_map']=runtime_map
        write_json(config_path,saved)
        model.config.auto_map=runtime_map
    engine.tokenizer.save_pretrained(out)
    if key=='d1-2B':
        write_json(Path(out)/'calibration.json',{'default':1.0,'temperatures':{},'tables':{},'counts':{}})

class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.scale = 2.0
        self.a = nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
    def forward(self,x):
        update = nn.functional.linear(nn.functional.linear(x.float(),self.a),self.b)
        return self.base(x)+(update*self.scale).to(x.dtype)
    def merge(self):
        with torch.no_grad():
            self.base.weight.add_((self.b @ self.a * self.scale).to(self.base.weight.dtype))
        return self.base

def load(path):
    dev=device()
    model=AutoModel.from_pretrained(path,trust_remote_code=True,
        dtype=torch.float32 if dev=='cpu' else torch.bfloat16).to(dev)
    # The upstream LFM3 engine fuses projections for inference only. Keep native
    # modules while training, as required by upstream lfm3.py.
    if hasattr(model,'fuse_projections'):
        model.fuse_projections=lambda: None
    engine=model.engine
    engine.calibration=None
    prompt=importlib.import_module(model.__class__.__module__.rsplit('.',1)[0]+'.prompt')
    return model,engine,prompt

def scores(model,engine,prompt,row,max_length=1024):
    q=prompt.Choice(row['ask'],dict(zip(row['moves'],row['options'])))
    if model.config.model_type=='lfm3_vl':
        seqs=engine._sequences([(row['state'],[q],[])],set_size=1)
        if len(seqs[0][2])>max_length: raise ValueError('Input exceeds max length; refusing silent truncation')
        slot=(0,(0,0),q,seqs[0][5][0][0])
        logz,_=engine._slot_logits(seqs,[0],[slot],None)
        z=logz[0]
    else:
        ids=engine.tokenizer.encode(engine.render(row['state'],q),add_special_tokens=False)
        if len(ids)>max_length: raise ValueError('Input exceeds max length; refusing silent truncation')
        z=model(input_ids=torch.tensor([ids],device=engine.device),use_cache=False,logits_to_keep=1).logits[0,-1].float()
    # Native choice readout max-pools the spelling aliases for each option.
    return torch.stack([z[group].max() for group in prompt.readout_ids(engine.tokenizer,q)])

def evaluate(model,engine,prompt,data):
    good=0
    with torch.no_grad():
        for row in data:
            idx=int(scores(model,engine,prompt,row).argmax())
            good+=row['moves'][idx] in row['winners']
    return {'teacher_agreement':good/len(data),'examples':len(data)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',choices=['d1-3B','d1-2B'],required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--eval-limit',type=int,default=256)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--rank',type=int,default=8)
    args=ap.parse_args()
    random.seed(42); torch.manual_seed(42)
    out=Path(args.out)
    if out.exists(): raise SystemExit('Choose a new output folder to avoid mixing checkpoints.')
    # Conservative early budget for a download plus a full bf16 checkpoint.
    estimate={'d1-2B':4_000_000_000,'d1-3B':6_400_000_000}[args.model]
    check_space(out,2*estimate)
    repo,revision=SOURCES['models'][args.model]
    snapshot=Path(snapshot_download(repo,revision=revision))
    model,engine,prompt=load(str(snapshot))
    check_space(out,sum(p.numel()*p.element_size() for p in model.parameters()))
    model.requires_grad_(False)
    # Stay in eval mode: no stochastic dropout; gradients are still enabled.
    ff=model.model.language_model.layers[-1].feed_forward
    adapted=[]
    for name,module in list(ff.named_children()):
        if isinstance(module,nn.Linear):
            wrapped=LoRALinear(module,args.rank)
            setattr(ff,name,wrapped); adapted.append((name,wrapped))
    if not adapted: raise RuntimeError('No expected final-block FFN linears found; upstream API changed.')
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=args.lr)
    train=rows('train',args.limit); val=rows('validation',args.eval_limit)
    if not train or not val: raise ValueError('Empty data split')
    metrics={'baseline_validation':evaluate(model,engine,prompt,val), 'epochs':[]}
    best=-1; best_weights=None
    for epoch in range(args.epochs):
        random.shuffle(train)
        for i,row in enumerate(train):
            optimizer.zero_grad(set_to_none=True)
            logits=scores(model,engine,prompt,row)
            target=torch.tensor([float(m in row['winners']) for m in row['moves']],device=logits.device)
            target=target/target.sum()
            loss=-(target*logits.log_softmax(-1)).sum()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward()
            if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in params):
                raise RuntimeError('No finite nonzero adapter gradient; stopping before a false training claim')
            torch.nn.utils.clip_grad_norm_(params,1.0)
            optimizer.step()
            if i%50==0: print(f'{args.model} epoch={epoch+1} row={i} loss={loss.detach().item():.5f}',flush=True)
        metric=evaluate(model,engine,prompt,val); metrics['epochs'].append(metric)
        if metric['teacher_agreement']>best:
            best=metric['teacher_agreement']
            best_weights=[p.detach().cpu().clone() for p in params]
    if best_weights is None: raise ValueError('epochs must be positive')
    with torch.no_grad():
        for p,v in zip(params,best_weights): p.copy_(v.to(p.device))
    metrics['test']=evaluate(model,engine,prompt,rows('test',args.eval_limit))
    out.mkdir(parents=True)
    # Retain complete upstream runtime/tokenizer/processor files; save new weights.
    copy_runtime(snapshot,out)
    adapters={}
    for name,m in adapted:
        adapters[name+'.a']=m.a.detach().cpu().contiguous()
        adapters[name+'.b']=m.b.detach().cpu().contiguous()
    (out/'adapter').mkdir()
    save_file(adapters,str(out/'adapter/adapter.safetensors'))
    write_json(out/'adapter/config.json',{'format':'spot-snake-custom-lora-v1','base_model':repo,
        'revision':revision,'module':'model.language_model.layers.-1.feed_forward','rank':args.rank,'scale':2.0})
    # Persist provenance alongside the small adapter before the large export.
    write_json(out/'metrics.json',metrics)
    write_json(out/'training.json',vars(args)|{'device':device(),'base_revision':revision,'seed':42,
        'calibration':'reset to identity; probabilities are uncalibrated after adaptation'})
    licenses(out,args.model); card(out,args.model,metrics)
    for name,m in adapted: setattr(ff,name,m.merge())
    save_merged(model,engine,out,args.model)
    print('Saved',out,'; reload verification is required before publishing.',flush=True)

if __name__=='__main__': main()
