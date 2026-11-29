---
language:
- en
- nl
tags:
- mermaid
- image-to-text
- code-generation
- synthetic
size_categories:
- 1K<n<10K
configs:
- config_name: text
  default: true
  data_files:
  - split: train
    path: text/train.parquet
  - split: validation
    path: text/validation.parquet
- config_name: image
  data_files:
  - split: train
    path: image/train.parquet
  - split: validation
    path: image/validation.parquet
pretty_name: Mermaid Diagrams - Text and Image Training Data
license: apache-2.0
---
# Mermaid Diagrams — Text and Image Training Data

A derived Mermaid training collection with two loadable configurations:

| Configuration | Train | Validation |
|---|---:|---:|
| `text` | 5,407 | 284 |
| `image` | 450 | 87 |

Text rows contain `prompt`, `code`, `type`, `id`, and `split`. Image rows additionally contain a decoded `image` and `image_source`. Images are embedded in Parquet so the dataset loads without local machine paths. Original image manifests and all 537 PNGs are also retained together in `source/`.

## Preparation and limitations

Derived from the 5,746-row MiniMind Mermaid text collection. The source pipeline removed 55 exact duplicate diagrams and assigned splits by diagram-content hashes. Each image stays in the same split as its corresponding text example. The upload checks that train and validation have no identical diagram strings and that all image references exist and belong to their declared split.

Images are synthetic Mermaid renders in classic and hand-drawn styles, not real human sketches. Semantic/topic overlap between splits remains possible. Image examples overlap their corresponding text examples. These datasets are not independent evaluation sets for each other or for the original collection.

`audit.json` preserves the source digest and counts with a portable source reference. The upstream MIT notice for locally sourced Dangit diagrams is retained in `LICENSE-upstream`. The publisher’s original contributions and compilation are now licensed under Apache 2.0; the retained MIT notice continues to cover the upstream diagrams.

## Loading

```python
from datasets import load_dataset
text = load_dataset("Lucasgitguy-co/mermaid-diagram-text-images", "text")
images = load_dataset("Lucasgitguy-co/mermaid-diagram-text-images", "image")
```

Prepared from local training outputs on 2026-11-01. Original text JSONL and PNGs are preserved byte-for-byte.

## License and attribution

The publisher’s original contributions and compilation are licensed under **Apache 2.0**, provided in [LICENSE](LICENSE). Third-party Dangit material remains under MIT; its full notice is preserved in [LICENSE-upstream](LICENSE-upstream). This license grant covers only rights held by the publisher and does not replace third-party terms.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)

Related dataset: [Mermaid Text-to-Code — English and Dutch](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl). These collections overlap; keep evaluation examples separate.
