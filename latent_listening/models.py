"""Where the generator's weights live, and how to fetch them.

The weights are not part of this repository. They are Stability AI's Stable Audio 3 small, in the ONNX
exports of the official `stabilityai/stable-audio-3-optimized` repository, downloaded once under their own
licences (Stability AI Community License; the T5Gemma text encoder under the Gemma Terms of Use). See
THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = 'stabilityai/stable-audio-3-optimized'
REVISION = 'da6edc54ddba10bfd79a077102ded687f80e882b'   # the revision this code was tested with
COMMON = ['tokenizer.model', 'onnx/t5gemma/encoder.onnx', 'onnx/same-s/dec_bf16.onnx',
          'LICENSE.md', 'LICENSE_GEMMA.md', 'NOTICE']
KIND_FILES = {'sfx': ['onnx/sa3-sm-sfx/dit_fp16.onnx'], 'music': ['onnx/sa3-sm-music/dit_fp16.onnx']}
DEFAULT = Path.home()/'.cache'/'latent-listening'/'stable-audio-3-optimized'


def model_dir(path=None) -> Path:
    """The folder holding the weights: an explicit path, $LATENT_LISTENING_MODELS, or the default cache."""
    if path:
        return Path(path).expanduser()
    env = os.environ.get('LATENT_LISTENING_MODELS')
    return Path(env).expanduser() if env else DEFAULT


def needed(kinds=('sfx',)):
    files = list(COMMON)
    for k in kinds:
        files += KIND_FILES[k]
    return files


def missing(path=None, kinds=('sfx',)):
    root = model_dir(path)
    return [f for f in needed(kinds) if not (root/f).exists()]


def download(path=None, kinds=('sfx',)):
    """Fetch the ONNX weights (about 1.8 GB for one kind, 2.7 GB for both)."""
    from huggingface_hub import snapshot_download
    root = model_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, revision=REVISION, local_dir=str(root), allow_patterns=needed(kinds))
    left = missing(root, kinds)
    if left:
        raise RuntimeError(f'download incomplete, missing: {left}')
    return root


def require(path=None, kinds=('sfx',)):
    left = missing(path, kinds)
    if left:
        raise SystemExit(f'Model files missing in {model_dir(path)}: {left}\n'
                         f'Run:  python -m latent_listening download' + (' --kind music' if 'music' in kinds else ''))
    return model_dir(path)
