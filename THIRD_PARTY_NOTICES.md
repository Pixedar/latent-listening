# Third-party notices

## Stable Audio 3 small (the generator)

**Powered by Stability AI.**

This Stability AI Model is licensed under the Stability AI Community License, Copyright © Stability AI Ltd.
All Rights Reserved.

Latent Listening uses the ONNX exports in the official `stabilityai/stable-audio-3-optimized` repository
(revision `da6edc54ddba10bfd79a077102ded687f80e882b`). The weights are not part of this repository and are not
modified: `python -m latent_listening download` fetches them, together with their `LICENSE.md` (Stability AI
Community License), `LICENSE_GEMMA.md` and `NOTICE`, into a local folder. By downloading and using them you
accept those terms, including the Stability AI Acceptable Use Policy (https://stability.ai/use-policy). Free use
under the Community License covers research, non-commercial use, and commercial use by individuals or
organisations with less than US$1,000,000 in annual revenue; commercial users must register at
https://stability.ai/community-license. The full agreement is the `LICENSE.md` downloaded with the weights.

Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms (the T5Gemma
text encoder included in the same repository).

The meaning space (`meaning-<kind>.npz`) is computed on your computer from the text encoder's outputs and is not
distributed.

## Python packages

Installed separately from PyPI under their own licences: NumPy and SciPy (BSD-3-Clause), ONNX Runtime (MIT),
sentencepiece (Apache-2.0), soundfile (BSD-3-Clause; libsndfile LGPL-2.1), sounddevice (MIT; PortAudio MIT),
huggingface_hub (Apache-2.0), pylsl (MIT; liblsl MIT).
