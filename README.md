# Hugging Face datasets

Every public dataset from [huggingface.co/Lucasgitguy-co](https://huggingface.co/Lucasgitguy-co) in one repository:
10 of 10 datasets, 1.32 GB in total.
The models are in [huggingface-models](https://github.com/Gitguy268/huggingface-models).

Each folder holds the card and the small files. Large files are attached to a release named after the
dataset. `files.json` in each folder lists every file with its size, sha256 and location.

## Download

Python 3.8 or newer, no packages needed.

```bash
git clone --depth 1 https://github.com/Gitguy268/huggingface-datasets.git
cd huggingface-datasets
python3 download.py k2-horizon-system1-distill
```

The files land in `downloads/k2-horizon-system1-distill/`. Parts are joined and every file is checked against its sha256.

## Datasets

| Name | Size | Licence | Links |
| --- | --- | --- | --- |
| [fleet-clean-tags](fleet-clean-tags/) | 25.9 MB | cc-by-4.0 | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/fleet-clean-tags) |
| [k2-horizon-system1-distill](k2-horizon-system1-distill/) | 0.2 MB | mixed-per-row | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/k2-horizon-system1-distill) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/k2-horizon-system1-distill) |
| [LvW-bench](LvW-bench/) | 15.3 MB | mit | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/LvW-bench) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/LvW-bench) |
| [lvw-dictate-cleanup](lvw-dictate-cleanup/) | 7.2 MB | mixed-per-row | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/lvw-dictate-cleanup) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/lvw-dictate-cleanup) |
| [mermaid-diagram-text-images](mermaid-diagram-text-images/) | 182.8 MB | apache-2.0 | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/mermaid-diagram-text-images) · [large files](https://github.com/Gitguy268/huggingface-datasets/releases/tag/mermaid-diagram-text-images) |
| [mermaid-text-en-nl](mermaid-text-en-nl/) | 4.7 MB | apache-2.0 | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/mermaid-text-en-nl) |
| [spot-snake-decisions-v0.1](spot-snake-decisions-v0.1/) | 8.2 MB | mit | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/spot-snake-decisions-v0.1) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/spot-snake-decisions-v0.1) |
| [spot-snake-decisions-v0.2](spot-snake-decisions-v0.2/) | 9.5 MB | mit | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/spot-snake-decisions-v0.2) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/spot-snake-decisions-v0.2) |
| [turbo-kev-dictate-data](turbo-kev-dictate-data/) | 25.6 MB | mixed-per-row | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/turbo-kev-dictate-data) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/turbo-kev-dictate-data) |
| [wiki-model-facts](wiki-model-facts/) | 1.04 GB | cc-by-sa-4.0 | [Hugging Face](https://huggingface.co/datasets/Lucasgitguy-co/wiki-model-facts) · [ModelScope](https://modelscope.ai/datasets/Gitguy268/wiki-model-facts) · [large files](https://github.com/Gitguy268/huggingface-datasets/releases/tag/wiki-model-facts) |

## Licences

Each dataset keeps its own licence. Read the card and the licence file in its folder before using it.

## Updating

Python cache files are left out. `tools/mirror.py` made this copy. It records what is done, so running it again only copies what changed.
