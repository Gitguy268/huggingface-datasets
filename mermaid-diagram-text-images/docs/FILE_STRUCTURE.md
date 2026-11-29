# File layout

Runtime-required filenames and existing repository IDs are stable. Documentation lives in `docs/`; licenses and release history live at the root.

| Path | Role |
| --- | --- |
| `.gitattributes` | Repository documentation or metadata |
| `LICENSE-upstream` | License and attribution |
| `README.md` | Repository documentation or metadata |
| `audit.json` | Dataset source digest and split counts |
| `image/train.parquet` | Loadable dataset split with embedded images where applicable |
| `image/validation.parquet` | Loadable dataset split with embedded images where applicable |
| `source/train-images.jsonl` | Original row data or image manifest |
| `source/validation-images.jsonl` | Original row data or image manifest |
| `text/train.jsonl` | Original row data or image manifest |
| `text/train.parquet` | Loadable dataset split with embedded images where applicable |
| `text/validation.jsonl` | Original row data or image manifest |
| `text/validation.parquet` | Loadable dataset split with embedded images where applicable |
| `source/images/*.png` | 537 original synthetic diagram renders |
| `docs/PROVENANCE.md` | Source relationships and known reproduction gaps |
| `CHANGELOG.md` | Versioned documentation/configuration changes |
| `LICENSE` / `NOTICE` | Governing terms and attribution |
