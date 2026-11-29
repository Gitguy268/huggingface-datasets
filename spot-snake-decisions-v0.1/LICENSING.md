# License boundaries

- Original repository tooling and documentation: MIT, in LICENSE.
- Newly generated dataset: MIT; game attribution retained in data/NOTICE.
- LiquidAI/d1-3B and LiquidAI/d1-2B: retain LFM Open License v1.0, including its
  commercial-use conditions. Training or quantization does not remove them.
- cnfeichen/minimind-jev-v0.1 head: retain its MIT notice.
- BAAI/bge-small-zh-v1.5 encoder: retain its MIT terms and upstream attribution.
- New Spot Snake model-training contributions: Apache-2.0 in the d1 repos, MIT in
  the MiniMind repo.

Model repos:

- **spot-snake-d1-3B-v0.1, spot-snake-d1-2B-v0.1: LvW-license-Snake-1.0.** This is
  the name for the combination, not a new set of terms: the LFM Open License v1.0
  covers each model as a whole, and Apache-2.0 covers only the new contributions
  (adapter, settings, metrics, card). Apache-2.0 is not an alternative licence for
  the Liquid AI weights, so a plain MIT or Apache-2.0 label is not possible. HF
  metadata uses `license: other`, `license_name: lvw-license-snake-1.0` (HF ids must be lowercase).
- **spot-snake-minimind-jev-v0.1: MIT.** Every part is MIT (head, encoder, new
  training), so the whole model is MIT, with all three copyright notices kept.

Each training output carries upstream license text, a LICENSE, and a NOTICE
identifying changed weights. Upstream
runtime code is copied unchanged. Third-party dependencies retain their own
licenses; the root MIT license does not override them.

Sources: https://huggingface.co/LiquidAI/d1-3B/blob/main/LICENSE,
https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE,
https://huggingface.co/cnfeichen/minimind-jev-v0.1,
https://huggingface.co/BAAI/bge-small-zh-v1.5.
