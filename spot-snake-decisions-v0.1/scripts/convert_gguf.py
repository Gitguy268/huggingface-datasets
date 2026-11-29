"""SPDX-License-Identifier: MIT. Adapt tokenizer metadata for the pinned converter.

Transformers 5 saves the generic fast tokenizer as TokenizersBackend; the
Transformers 4 converter calls that class PreTrainedTokenizerFast. Only change
this class name in a temporary view. Keep original files and weight bytes intact.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def prepare(source, staging):
    for item in source.iterdir():
        if item.is_file():
            (staging / item.name).symlink_to(item.resolve())
    config_path = staging / 'tokenizer_config.json'
    config = json.loads(config_path.read_text())
    if config.get('tokenizer_class') == 'TokenizersBackend':
        config_path.unlink()  # Remove only the staging symlink.
        config['tokenizer_class'] = 'PreTrainedTokenizerFast'
        # v5 split named model tokens from the list of extra special tokens;
        # v4 expects extra_special_tokens to be a name-to-token dictionary.
        extra = config.get('extra_special_tokens', {})
        if isinstance(extra, list):
            config['additional_special_tokens'] = config.get('additional_special_tokens', []) + extra
            config['extra_special_tokens'] = config.pop('model_specific_special_tokens', {})
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        backend = Tokenizer.from_file(str(source / 'tokenizer.json'))
        tokenizer = AutoTokenizer.from_pretrained(staging, local_files_only=True)
        probes = ['Hello world', '<|im_start|>user\nChoose left or right.<|im_end|>',
                  '<think></think>', '蛇向左走', 'UP DOWN LEFT RIGHT', ' 123\n\t café']
        for probe in probes:
            if tokenizer.encode(probe, add_special_tokens=False) != backend.encode(probe, add_special_tokens=False).ids:
                raise RuntimeError('Tokenizer compatibility check changed token IDs')
        if tokenizer.get_vocab() != backend.get_vocab():
            raise RuntimeError('Tokenizer compatibility check changed the vocabulary')
        print('Tokenizer compatibility verified; original checkpoint unchanged.', flush=True)


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: convert_gguf.py MODEL_DIR [converter options]')
    source = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix='spot-snake-gguf-') as temporary:
        staging = Path(temporary) / source.name
        staging.mkdir()
        prepare(source, staging)
        subprocess.run([sys.executable, os.path.join(os.environ.get('LLAMA_CPP', 'vendor/llama.cpp'), 'convert_hf_to_gguf.py'),
                        str(staging), *sys.argv[2:]], check=True)


if __name__ == '__main__':
    main()
