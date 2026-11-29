"""SPDX-License-Identifier: MIT"""
import argparse
import shutil
from pathlib import Path
import torch
from torch import nn
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from common import SOURCES,device,rows,write_json,zh_text,licenses,card

class DecisionHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--eval-limit',type=int,default=0)
    args=ap.parse_args()
    out=Path(args.out)
    if out.exists(): raise SystemExit('Choose a new output folder')
    torch.manual_seed(42)
    dev=device(); repo,revision=SOURCES['models']['minimind']
    ckpt=torch.load(hf_hub_download(repo,'head.pt',revision=revision),map_location='cpu',weights_only=True)
    head=DecisionHead(ckpt['dim']).to(dev);head.load_state_dict(ckpt['state'])
    enc_id,enc_rev=SOURCES['models']['encoder']
    enc=SentenceTransformer(enc_id,revision=enc_rev,device=dev)
    enc.eval();enc.requires_grad_(False)
    def encode(data):
        texts=[zh_text(row,opt) for row in data for opt in row['options']]
        # No silently truncated candidates.
        if any(len(enc.tokenizer.encode(t))>enc.max_seq_length for t in texts):
            raise ValueError('Encoder input would be truncated')
        embeddings=enc.encode(texts,normalize_embeddings=True,convert_to_tensor=True,batch_size=16).float().cpu()
        if embeddings.shape[1]!=ckpt['dim']: raise ValueError('Encoder/head dimensions disagree')
        labels=torch.tensor([float(m in row['winners']) for row in data for m in row['moves']])
        return embeddings,labels
    train=rows('train',args.limit); val=rows('validation',args.eval_limit); test=rows('test',args.eval_limit)
    x,y=encode(train);vx,vy=encode(val)
    def evaluate(data,features):
        with torch.no_grad(): z=head(features.to(dev)).cpu()
        off=good=0
        for row in data:
            n=len(row['moves']); i=int(z[off:off+n].argmax());off+=n
            good+=row['moves'][i] in row['winners']
        return {'teacher_agreement':good/len(data),'examples':len(data)}
    metrics={'baseline_validation':evaluate(val,vx),'epochs':[]}
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3)
    best=-1;state=None
    for epoch in range(args.epochs):
        head.train()
        for idx in torch.randperm(len(x)).split(128):
            loss=nn.functional.binary_cross_entropy_with_logits(head(x[idx].to(dev)),y[idx].to(dev))
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();opt.step()
        head.eval();m=evaluate(val,vx);metrics['epochs'].append(m);print(epoch+1,m,flush=True)
        if m['teacher_agreement']>best:
            best=m['teacher_agreement'];state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    if state is None: raise ValueError('epochs must be positive')
    head.load_state_dict(state);tx,_=encode(test);metrics['test']=evaluate(test,tx)
    out.mkdir(parents=True)
    save_file(state,str(out/'head.safetensors'))
    enc.save(str(out/'encoder'),safe_serialization=True)
    # Preserve available source attribution even though SentenceTransformer writes a new card.
    original=hf_hub_download(enc_id,'README.md',revision=enc_rev)
    shutil.copy2(original,out/'encoder/UPSTREAM_README.md')
    write_json(out/'config.json',{'dim':ckpt['dim'],'encoder':'encoder','encoder_id':enc_id,
        'encoder_revision':enc_rev,'temperature':1.0,'calibrated':False,'task':'spot-snake-candidate-ranking'})
    write_json(out/'metrics.json',metrics);write_json(out/'training.json',vars(args)|{'seed':42,'device':dev,'base_revision':revision})
    licenses(out,'minimind');card(out,'minimind',metrics)
    print('Saved',out)

if __name__=='__main__':main()
