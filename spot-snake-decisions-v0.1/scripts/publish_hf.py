"""SPDX-License-Identifier: MIT. Publish the dataset, tooling and models on Hugging Face (public).

The dataset repo mirrors this folder's layout (data/, scripts/, licenses/), so cloning it gives
the full toolkit. Models upload with resumable uploads. Nothing is uploaded if a check fails.
"""
import argparse
import re
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
from common import HF_NAMESPACE, NAMES

ROOT = Path(__file__).resolve().parents[1]
MODELS = [ROOT / 'models' / n for n in NAMES.values()]
SKIP = ['__pycache__/*', '*.pyc', '.DS_Store', '*.server.log', '.cache/*']
PRIVATE = re.compile(r'/Users/|/home/[a-z]|@gmail\.com')

def dataset_files():
    """(path in repo, local path): dataset card at the root, everything else at its own path."""
    pairs = [('README.md', ROOT / 'data/README.md'), ('INSTRUCTIONS.md', ROOT / 'README.md')]
    for f in sorted((ROOT / 'data').iterdir()):
        if f.is_file() and f.name != 'README.md': pairs.append((f'data/{f.name}', f))
    for name in ['LICENSE', 'LICENSING.md', 'VALIDATION.md', 'RELEASE_NOTES.md', 'requirements.txt',
                 'sources.json', 'environment-tested.txt', '.gitignore']:
        if (ROOT / name).exists(): pairs.append((name, ROOT / name))
    for f in sorted((ROOT / 'scripts').iterdir()):
        if f.suffix in {'.py', '.sh', '.mjs'} and f.name != 'package_release.py': pairs.append((f'scripts/{f.name}', f))
    pairs += [(f'licenses/{f.name}', f) for f in sorted((ROOT / 'licenses').iterdir()) if f.is_file()]
    return pairs

def text_files(folder):
    return [p for p in folder.rglob('*') if p.is_file() and p.suffix in {'.md', '.json', '.txt', '.jinja'}
            and '.cache' not in p.parts and not p.name.endswith('.server.log') and p.name != 'tokenizer.json']

def preflight():
    problems = []
    for m in MODELS:
        for need in ['README.md', 'LICENSE', 'NOTICE', 'reload-check.json']:
            if not (m / need).exists(): problems.append(f'{m.name}: missing {need}')
        if 'd1-' in m.name and not (m / 'gguf-check.json').exists(): problems.append(f'{m.name}: run verify_gguf.py')
    scan = [p for _, p in dataset_files() if p.suffix in {'.md', '.json', '.txt'}] + [p for m in MODELS for p in text_files(m)]
    for p in scan:
        if PRIVATE.search(p.read_text(errors='ignore')): problems.append(f'personal path or email in {p.relative_to(ROOT)}')
    if problems: raise SystemExit('Not publishing:\n- ' + '\n- '.join(problems))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--namespace', default=HF_NAMESPACE)
    ap.add_argument('--check', action='store_true', help='Run the checks only; upload nothing')
    args = ap.parse_args()
    preflight()
    if args.check:
        print('Checks passed:', len(dataset_files()), 'dataset/tooling files and', len(MODELS), 'models'); return
    api = HfApi(); ns = args.namespace
    dataset = f'{ns}/spot-snake-decisions-v0.1'
    api.create_repo(dataset, repo_type='dataset', private=False, exist_ok=True)
    api.create_commit(dataset, repo_type='dataset', commit_message='Publish Spot Snake Decisions v0.1 and tooling',
                      operations=[CommitOperationAdd(r, str(p)) for r, p in dataset_files()])
    print(f'https://huggingface.co/datasets/{dataset}', flush=True)
    for m in MODELS:
        repo = f'{ns}/{m.name}'
        api.create_repo(repo, private=False, exist_ok=True)
        # huggingface_hub 2.x: upload_folder batches and resumes by itself (hf_xet); 1.x needs upload_large_folder.
        upload = getattr(api, 'upload_large_folder', None) or api.upload_folder
        upload(repo_id=repo, repo_type='model', folder_path=str(m), ignore_patterns=SKIP)
        print(f'https://huggingface.co/{repo}', flush=True)
    col = api.create_collection(title='Spot Snake models', namespace=ns, exists_ok=True,
                                description="Models and dataset that play Spot's Biscuit Snake.")
    for item, kind in [(dataset, 'dataset')] + [(f'{ns}/{m.name}', 'model') for m in MODELS]:
        api.add_collection_item(col.slug, item_id=item, item_type=kind, exists_ok=True)
    print(f'https://huggingface.co/collections/{col.slug}')

if __name__ == '__main__':
    main()
