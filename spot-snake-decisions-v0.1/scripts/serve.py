"""SPDX-License-Identifier: MIT. Local inference and saved-checkpoint verification."""
import argparse
from pathlib import Path
import json
import threading
import torch
from safetensors.torch import load_file
from train_d1 import load,scores
from common import device,rows,zh_text,write_json

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--port',type=int,default=8000)
    args=ap.parse_args();folder=Path(args.model)
    if (folder/'head.safetensors').exists():
        from sentence_transformers import SentenceTransformer
        from train_mini import DecisionHead
        cfg=json.loads((folder/'config.json').read_text())
        head=DecisionHead(cfg['dim']).to(device()).eval()
        head.load_state_dict(load_file(str(folder/'head.safetensors')))
        enc=SentenceTransformer(str(folder/'encoder'),device=device())
        def choose(row):
            texts=[zh_text(row,o) for o in row['options']]
            emb=enc.encode(texts,normalize_embeddings=True,convert_to_tensor=True).float()
            with torch.no_grad(): idx=int(head(emb).argmax())
            return row['moves'][idx]
    else:
        model,engine,prompt=load(str(folder.resolve()))
        def choose(row):
            with torch.no_grad(): idx=int(scores(model,engine,prompt,row).argmax())
            return row['moves'][idx]
    if args.verify:
        data=rows('test',32)
        answers=[choose(r) for r in data]
        assert all(a in r['moves'] for a,r in zip(answers,data))
        result={'reloaded':True,'examples':len(data),'teacher_agreement':sum(a in r['winners'] for a,r in zip(answers,data))/len(data),
                'predictions':dict(zip([r['id'] for r in data],answers))}
        write_json(folder/'reload-check.json',result)
        print({k:v for k,v in result.items() if k!='predictions'})
        return
    from fastapi import FastAPI,HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    app=FastAPI();lock=threading.Lock()
    @app.get('/health')
    def health(): return {'ready':True,'model':folder.name}
    @app.post('/choose')
    def choose_route(row:dict):
        moves=row.get('moves',[])
        if not (1<=len(moves)<=4 and len(moves)==len(row.get('options',[])) and all(m in {'up','down','left','right'} for m in moves)):
            raise HTTPException(400,'Invalid candidate moves')
        if not isinstance(row.get('state'),str) or not isinstance(row.get('ask'),str):
            raise HTTPException(400,'Missing state or question')
        with lock: move=choose(row)
        if move not in moves: raise HTTPException(500,'Invalid prediction')
        return {'move':move}
    if Path('vendor/spot-snake/local-model.html').exists():
        @app.get('/')
        def game(): return FileResponse('vendor/spot-snake/local-model.html')
        app.mount('/docs-assets',StaticFiles(directory='vendor/spot-snake/docs'))
    uvicorn.run(app,host='127.0.0.1',port=args.port)

if __name__=='__main__':main()
