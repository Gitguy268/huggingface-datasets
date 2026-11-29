"""SPDX-License-Identifier: MIT. Test GGUFs sequentially, without loading PyTorch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);args=ap.parse_args()
folder=Path(args.model);base=json.loads((folder/'reload-check.json').read_text())
data=[json.loads(s) for s in Path('data/test.jsonl').read_text().splitlines() if s][:32]
results={}
for name in ['model-f16.gguf','model-Q4_K_M.gguf']:
    with (folder/'gguf'/f'{name}.server.log').open('w') as log:
        proc=subprocess.Popen([os.path.join(os.environ.get('LLAMA_CPP','vendor/llama.cpp'),'build/bin/llama-server'),'-m',str(folder/'gguf'/name),
            '-ngl','99','-c','2048','-b','2048','-ub','2048','--host','127.0.0.1','--port','8099'],stdout=log,stderr=log)
        try:
            ready=False
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError(f'Server exited; see {log.name}')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8099/health',timeout=2) as r:
                        ready=r.status==200
                except OSError: pass
                if ready: break
                time.sleep(1)
            if not ready: raise RuntimeError('Server did not become ready')
            agree=good=0
            for row in data:
                payload={'state':row['state'],'questions':{'move':{'type':'choice','instructions':row['ask'],
                    'criteria':dict(zip(row['moves'],row['options']))}}}
                req=urllib.request.Request('http://127.0.0.1:8099/v1/systemone',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=120) as r: answer=json.load(r)['answers']['move']['choice']
                if answer not in row['moves']: raise RuntimeError('GGUF returned an invalid move')
                agree+=answer==base['predictions'][row['id']];good+=answer in row['winners']
            results[name]={'examples':len(data),'agreement_with_safetensors':agree/len(data),'teacher_agreement':good/len(data)}
            print(name,results[name],flush=True)
        finally:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
(folder/'gguf-check.json').write_text(json.dumps(results,indent=2)+'\n')
