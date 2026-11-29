---
language:
- en
- nl
tags:
- mermaid
- code-generation
- synthetic
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
pretty_name: Mermaid Text-to-Code - English and Dutch
license: apache-2.0
---
# Mermaid Text-to-Code — English and Dutch

5,746 prompt-to-Mermaid examples from the local MiniMind Mermaid training collection.

Each row has `prompt`, `code`, and `type`. The original JSONL is preserved byte-for-byte. This snapshot has one training split and no dedicated validation split.

The local assembly pipeline combines generated examples with prompts written for existing diagrams, filters using recorded Mermaid parsing/conversion checks, excludes topics near a separate evaluation set, and deduplicates prompts. These checks were performed by the source pipeline; this upload validates JSON structure and preserves its output.

## Provenance and licensing

Some diagrams derive from the locally stored Dangit collection. Its MIT copyright and license are retained in `LICENSE-upstream`. The publisher’s original contributions and compilation are now licensed under Apache 2.0. MIT-covered source diagrams retain their MIT terms and attribution in `LICENSE-upstream`. See the licensing section below.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("Lucasgitguy-co/mermaid-text-en-nl")
```

Uploaded from a local snapshot on 2026-11-01. This original collection overlaps the derived `Lucasgitguy-co/mermaid-diagram-text-images` dataset and should not be used as an independent evaluation set for that dataset.

## License and attribution

The publisher’s original contributions and compilation are licensed under **Apache 2.0**, provided in [LICENSE](LICENSE). Third-party Dangit material remains under MIT; its full notice is preserved in [LICENSE-upstream](LICENSE-upstream). This license grant covers only rights held by the publisher and does not replace third-party terms.

## Repository guide

- [File layout and artifact roles](docs/FILE_STRUCTURE.md)
- [Provenance and reproducibility](docs/PROVENANCE.md)
- [Release history](CHANGELOG.md)

Related dataset: [Mermaid Diagrams — Text and Image Training Data](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images). These collections overlap; keep evaluation examples separate.
