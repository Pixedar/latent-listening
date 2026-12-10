"""The space the ship flies through: the natural directions in which a sound prompt's meaning varies.

The generator is conditioned on a text encoder's state (T5Gemma: 256 tokens x 768 numbers). A place in
the space is that state, moved away from a home prompt's state along a few directions. The directions are
not chosen by hand. The home prompt is varied many times by replacing 1-12 of its single-token words with
random words (same token layout, so the variants differ only in meaning), and the principal directions of
the variants' encoder states are kept: the ways in which this prompt's meaning actually varies. The words
only map the space; they are never destinations, and no place has a name.

Coordinates are in spreads: one spread along direction k is one standard deviation of the variants along
it. Near home (a few spreads) the sounds are variations of the home scene; further out they become other
places (dripping water, mud, sand, rustling, percussion...). Beyond about 18 spreads the sfx model starts
producing noise, static or silence, so the ship has a soft wall and a hard limit (see ship.py).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from . import models

PROMPTS = {
    'sfx': 'the sound of a vast cavern opening into a misty forest, water dripping into a still pool, soft wind, distant birds',
    'music': ('an immersive dream soundscape, slow ambient music with warm evolving drones, soft piano and gentle '
              'strings, a distant choir, spacious reverb, calm and mysterious, rich detailed production'),
}
# A long prompt full of anchors kept every place windy and reverberant; a minimal one fell into silence and
# static a fifth of the time; this one spreads widely and stays real.
WALLS = {'sfx': (10., 12.), 'music': (12.5, 15.)}   # soft wall and hard limit, spreads
VARIANTS = 1200
KEEP = 64
VOCABULARY = 8000      # the most frequent single-word pieces of the tokenizer (mostly common English words)
BLOCKLIST = Path(__file__).with_name('blocklist.txt')


def path(kind, root=None):
    return models.model_dir(root)/f'meaning-{kind}.npz'


def blocked():
    return {w.strip() for w in BLOCKLIST.read_text(encoding='utf8').splitlines() if w.strip() and not w.startswith('#')}


def vocabulary(sp, size=VOCABULARY):
    """Replacement words: the most frequent pieces that are whole lowercase words, minus the blocklist."""
    block = blocked()
    out = []
    for i in range(sp.GetPieceSize()):
        p = sp.IdToPiece(i)
        if re.fullmatch('▁[a-z]{3,12}', p):
            w = p[1:]
            if w not in block and not any(w.startswith(b) for b in block if len(b) >= 5):
                out.append((w, i))
                if len(out) >= size:
                    break
    return out


def build(kind='sfx', root=None, variants=VARIANTS, keep=KEEP, seed=20260926, encoder=None, progress=print):
    """Measure the space of one sound model and save it next to the weights (once; ~1 min on a GPU)."""
    from .stream import TextEncoder
    te = encoder or TextEncoder(root)
    sp = te.sp
    home_ids = te.tokens(PROMPTS[kind])
    pieces = [sp.IdToPiece(i) for i in home_ids]
    slots = [k for k, p in enumerate(pieces) if re.fullmatch('▁[a-z]{3,}', p)]
    ids = np.array([i for _, i in vocabulary(sp)])
    rng = np.random.default_rng(seed)
    n = len(home_ids)
    started = time.time()
    home, mask = te(tokens=home_ids)
    X = np.empty((variants, n*768), np.float32)
    for v in range(variants):
        toks = list(home_ids)
        for k in rng.choice(slots, int(rng.integers(1, 13)), replace=False):
            toks[k] = int(rng.choice(ids))
        h, _ = te(tokens=toks)
        X[v] = h[0, :n].reshape(-1)
        if progress and (v+1) % 200 == 0:
            progress(f'  {v+1}/{variants} variants ({time.time()-started:.0f} s)')
    mu = X.mean(0)
    _, S, Vt = np.linalg.svd(X-mu, full_matrices=False)
    sd = S/np.sqrt(len(X)-1)
    out = path(kind, root)
    np.savez_compressed(out, dirs=Vt[:keep].astype(np.float16), sd=sd[:keep].astype(np.float32),
                        home=home.astype(np.float32), mask=mask.astype(np.float32), tokens=np.array(home_ids),
                        prompt=np.array(PROMPTS[kind]), variants=np.array(variants), seed=np.array(seed))
    share = S**2/np.sum(S**2)
    if progress:
        progress(f'{kind}: {n} tokens, {len(slots)} replaceable words, {len(ids)} replacement words; '
                 f'8 directions hold {share[:8].sum():.2f} of the variance ({time.time()-started:.0f} s) -> {out}')
    return out


class MeaningSpace:
    """The home prompt's encoder state and the natural directions of its meaning."""

    def __init__(self, kind='sfx', root=None, file=None):
        self.kind = kind
        with np.load(file or path(kind, root)) as z:
            self.dirs = z['dirs'].astype(np.float32)
            self.sd = z['sd'].astype(np.float32)
            self.home = z['home'].astype(np.float32)
            self.mask = z['mask'].astype(np.float32)
        self.n = int(self.mask.sum())
        self.soft, self.hard = WALLS.get(kind, WALLS['sfx'])

    def hidden(self, c):
        """The encoder state at coordinates c (spreads, one per direction used)."""
        c = np.asarray(c, np.float32)
        h = self.home.copy()
        if len(c) and np.any(c):
            h[0, :self.n] += ((c*self.sd[:len(c)])@self.dirs[:len(c)]).reshape(self.n, 768)
        return h, self.mask


def ensure(kind='sfx', root=None, progress=print):
    """Load the space, building it first if this machine has not measured it yet."""
    if not path(kind, root).exists():
        if progress:
            progress(f'Measuring the {kind} meaning space once ({VARIANTS} prompt variants)...')
        build(kind, root, progress=progress)
    return MeaningSpace(kind, root)
