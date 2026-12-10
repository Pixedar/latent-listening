"""Stable Audio 3 small as an endless stream: every block of sound continues the sound before it.

The model. Stability AI's Stable Audio 3 small (May 2026), ONNX exports: a text encoder (T5Gemma, 256
tokens x 768), a diffusion transformer over a 256-channel latent at 44.1 kHz / 4096 = 10.77 latents per
second, sampled in 8 rectified-flow "pingpong" steps, and the SAME-S decoder to stereo audio. Two
diffusion models share the rest: `sfx` (sound effects, field recordings) and `music`.

Streaming by continuation. The model can inpaint: given latents it must keep (a mask plus those latents,
`local_add_cond`) it generates the rest so that it continues them. Each block generates a window
[context | new | margin]: the last CONTEXT latents already played are kept, NEW latents are new sound, and
MARGIN latents beyond are generated and thrown away, so the end of a window, where a generated clip tends
to close, is never heard. The sound never stops and never loops. The text conditioning of each block can
differ from the last (that is where the ship is), and the continuation carries the sound across smoothly.

Decoding. The decoder runs over the new latents plus DECODE_PAD latents on each side and only the middle
is kept, so block edges are decoded with context on both sides (decoding in 16-latent windows padded by 2
or 4 differs from one whole-sequence decode by at most 7e-4 against a peak of 0.19; padded by 1 it is 30x
worse).

Determinism. Block k's noise comes from (seed, k), so a stream is a function of its seed and the
conditioning of each block: bit-exact on a CPU. On a GPU, float rounding leaves about 1 % between two runs of
the same block, and a stream that continues itself can carry such differences forward.

Measured limits (one laptop RTX 3050 Ti, September 2026):
* 32 latents of context make the stream drift away from its meaning within 90 s (CLAP fidelity 0.81 ->
  0.71) or lock into one tone; 16 holds it (0.90 -> 0.90).
* A step costs almost the same for 48 or 64 latents, so 3 s of new sound per block halves the cost.
* The fp16 transformer overflows at some window lengths (sfx 18, 22, 30, 40; music 40, 56), so every
  window is 64 latents and every block is checked (HEALTHY_SD) and resampled if it blew up.
* Classifier-free guidance does not help this model in a stream and explodes at higher scales: cfg 1.
* Silence is a trap for a stream that continues itself: once a piece fades out, the next block continues
  the silence. After a near-silent block, or a quiet noise-like one, the next block starts afresh.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import models

SR = 44100
HOP = 4096                         # audio samples per latent
LATENT_RATE = SR/HOP               # 10.77 latents per second
STEPS = 8
CONTEXT, NEW, MARGIN = 16, 32, 16  # latents: 1.5 s kept, 3 s new per block, 1.5 s thrown away
BLOCK_SECONDS = NEW*HOP/SR         # 2.97 s of new sound per block
HEALTHY_SD = 3.                    # sampled latents have SD 0.5-1.3; an overflowing block reaches 20-300
FRESH_BELOW_LUFS = -50.
FRESH_NOISE = (-40., .03)          # quieter than -40 LUFS and flatter than 0.03
DECODE_PAD = 4


def k_weight(x, sr=SR):
    """ITU-R BS.1770 K-weighting (high shelf + high pass) for any sample rate (bilinear design)."""
    from scipy.signal import lfilter
    f0, G, Q = 1681.974450955533, 3.999843853973347, .7071752369554196
    K = math.tan(math.pi*f0/sr)
    Vh = 10**(G/20)
    Vb = Vh**.4996667741545416
    a0 = 1+K/Q+K*K
    b = [(Vh+Vb*K/Q+K*K)/a0, 2*(K*K-Vh)/a0, (Vh-Vb*K/Q+K*K)/a0]
    a = [1, 2*(K*K-1)/a0, (1-K/Q+K*K)/a0]
    y = lfilter(b, a, x, axis=0)
    f0, Q = 38.13547087602444, .5003270373238773
    K = math.tan(math.pi*f0/sr)
    a0 = 1+K/Q+K*K
    return lfilter([1, -2, 1], [1, 2*(K*K-1)/a0, (1-K/Q+K*K)/a0], y, axis=0)


def lufs(audio, sr=SR):
    """Integrated K-weighted loudness of a stereo block (LUFS, no gating)."""
    x = np.asarray(audio, float)
    if not len(x):
        return -120.
    return -.691+10*np.log10(max(float((k_weight(x, sr)**2).sum(1).mean()), 1e-12))


def flatness(audio, nfft=2048):
    """Median spectral flatness of a block (1 = white noise, near 0 = tones and structured sound)."""
    x = np.asarray(audio, float)
    mono = x.mean(1) if x.ndim > 1 else x
    if len(mono) < nfft:
        return 0.
    fr = np.lib.stride_tricks.sliding_window_view(mono, nfft)[::1024]*np.hanning(nfft)
    S = np.abs(np.fft.rfft(fr, axis=1))**2+1e-12
    return float(np.median(np.exp(np.log(S).mean(1))/S.mean(1)))


def acoustics(audio, sr=SR):
    """Plain measures of one block: loudness, brightness (spectral centroid), noisiness, onsets per second."""
    x = np.asarray(audio, float)
    mono = x.mean(1)
    nfft = 2048
    fr = np.lib.stride_tricks.sliding_window_view(mono, nfft)[::512]*np.hanning(nfft)
    S = np.abs(np.fft.rfft(fr, axis=1))**2+1e-12
    f = np.fft.rfftfreq(nfft, 1/sr)
    flux = np.maximum(np.diff(np.log(S), axis=0), 0).mean(1)
    th = np.median(flux)+2*np.std(flux)
    peaks = (flux[1:-1] > th) & (flux[1:-1] >= flux[:-2]) & (flux[1:-1] >= flux[2:])
    return {'lufs': round(lufs(x, sr), 2),
            'brightness_hz': round(float(np.median((S*f).sum(1)/S.sum(1))), 1),
            'flatness': round(float(np.median(np.exp(np.log(S).mean(1))/S.mean(1))), 4),
            'onsets_per_s': round(float(peaks.sum()/(len(mono)/sr)), 2)}


def schedule(steps=STEPS, sigma_max=1.):
    """The pingpong logSNR schedule of the reference pipeline."""
    t = np.linspace(1., 0., steps+1).astype(np.float32)
    logsnr = 2.-t*(2.+6.2)
    out = 1/(1+np.exp(logsnr))
    out = np.where(t <= 0, 0., out)
    out = np.where(t >= 1, 1., out)
    out = (out*sigma_max).astype(np.float32)
    out[0] = sigma_max
    return out


def _session(path, cuda=True):
    import onnxruntime as ort
    try:
        ort.preload_dlls()
    except Exception:
        pass
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = ['CPUExecutionProvider']
    if cuda and 'CUDAExecutionProvider' in ort.get_available_providers():
        prov = [('CUDAExecutionProvider', {'device_id': 0, 'arena_extend_strategy': 'kSameAsRequested'})]+prov
    return ort.InferenceSession(str(path), so, providers=prov)


class TextEncoder:
    """Tokenizer + T5Gemma: prompt -> (hidden [1,256,768], mask [1,256])."""

    def __init__(self, root=None, cuda=True):
        import sentencepiece as spm
        root = models.model_dir(root)
        self.sp = spm.SentencePieceProcessor()
        self.sp.LoadFromFile(str(root/'tokenizer.model'))
        self.session = _session(root/'onnx/t5gemma/encoder.onnx', cuda)

    def tokens(self, prompt):
        return self.sp.Encode(prompt)[:256]

    def __call__(self, prompt=None, tokens=None):
        toks = self.tokens(prompt) if tokens is None else list(tokens)[:256]
        ids = np.zeros((1, 256), np.int64)
        mask = np.zeros((1, 256), np.int64)
        ids[0, :len(toks)] = toks
        mask[0, :len(toks)] = 1
        h = self.session.run(None, {'input_ids': ids, 'attention_mask': mask})[0]
        return h.astype(np.float32), mask.astype(np.float32)


class SoundModel:
    """The diffusion transformer of one kind ('sfx' or 'music') and the shared decoder."""

    def __init__(self, kind='sfx', root=None, cuda=True):
        root = models.model_dir(root)
        self.kind = kind
        self.dit = _session(root/f'onnx/sa3-sm-{kind}/dit_fp16.onnx', cuda)
        self.dec = _session(root/'onnx/same-s/dec_bf16.onnx', cuda)
        self.providers = self.dit.get_providers()

    def sample(self, hidden, mask, x0, step_noise, known=None, keep=None):
        """Rectified-flow pingpong sampling. known/keep: latents to keep ([1,256,L], mask [1,1,L])."""
        sig = schedule()
        L = x0.shape[-1]
        lac = (np.zeros((1, 257, L), np.float32) if known is None
               else np.concatenate([keep, known*keep], 1).astype(np.float32))
        feeds = {'t5_hidden': hidden.astype(np.float32), 't5_mask': mask.astype(np.float32),
                 'seconds_total': np.array([L/LATENT_RATE], np.float32), 'local_add_cond': lac}
        x = x0.astype(np.float32).copy()
        for i in range(len(sig)-1):
            v = self.dit.run(None, dict(feeds, x=x, t=np.array([sig[i]], np.float32)))[0]
            d = x-sig[i]*v
            x = (1-sig[i+1])*d+sig[i+1]*step_noise[i] if sig[i+1] > 0 else d
            if known is not None:
                x = known*keep+x*(1-keep)
        return x

    def decode(self, latents):
        """Latents [1,256,L] -> float audio (L*4096, 2) in [-1, 1]."""
        L = latents.shape[-1]
        if L % 2:
            latents = np.concatenate([latents, latents[:, :, -1:]], 2)
        pcm = self.dec.run(None, {'latent': latents.astype(np.float32)})[0]
        return pcm[0, :L*HOP].astype(np.float32)/32768.


def block_noise(seed, index, L, steps=STEPS):
    rng = np.random.default_rng([int(seed), int(index)])
    return (rng.standard_normal((1, 256, L)).astype(np.float32),
            [rng.standard_normal((1, 256, L)).astype(np.float32) for _ in range(steps)])


class Stream:
    """An endless continuation stream. next(hidden, mask) -> (stereo audio of the new latents, info)."""

    def __init__(self, model, seed=0, context=CONTEXT, new=NEW, margin=MARGIN):
        self.model, self.seed = model, int(seed)
        self.context, self.new, self.margin = context, new, margin
        self.latents = None            # latents generated so far that will be heard, [1,256,T]
        self.index = 0
        self.emitted = 0               # latents already turned into audio
        self.fresh = False             # the last block was near-silent or quiet noise: start the next afresh

    def next(self, hidden, mask):
        first = self.latents is None
        fresh = self.fresh and not first
        self.fresh = False
        C = 0 if first or fresh else min(self.context, self.latents.shape[-1])
        N = self.new if not first else self.context+self.new      # the first block also makes the context
        L = C+N+self.margin
        retries = 0
        while True:
            x0, noise = block_noise(self.seed, self.index+1000003*retries, L)
            if C:
                known = np.zeros((1, 256, L), np.float32)
                known[:, :, :C] = self.latents[:, :, -C:]
                keep = np.zeros((1, 1, L), np.float32)
                keep[:, :, :C] = 1
                out = self.model.sample(hidden, mask, x0, noise, known, keep)
            else:
                out = self.model.sample(hidden, mask, x0, noise)
            if (np.isfinite(out).all() and out[:, :, C:].std() < HEALTHY_SD) or retries >= 3:
                break
            retries += 1
        new = out[:, :, C:C+N]
        self.latents = new if first else np.concatenate([self.latents, new], 2)
        self.index += 1
        # decode everything not yet heard except the last DECODE_PAD latents (they need right context)
        T = self.latents.shape[-1]
        stop = T-DECODE_PAD
        start = self.emitted
        lo = max(0, start-DECODE_PAD)
        audio = self.model.decode(np.concatenate([self.latents[:, :, lo:T], out[:, :, C+N:C+N+DECODE_PAD]], 2))
        audio = audio[(start-lo)*HOP:(stop-lo)*HOP]
        self.emitted = stop
        if self.latents.shape[-1] > 4*self.context:
            self.latents = self.latents[:, :, -2*self.context:]
            self.emitted -= T-self.latents.shape[-1]
        raw = lufs(audio)
        self.fresh = raw < FRESH_BELOW_LUFS or (raw < FRESH_NOISE[0] and flatness(audio) > FRESH_NOISE[1])
        return audio, {'block': self.index-1, 'context': C, 'new': N, 'retries': retries,
                       'fresh': bool(fresh), 'raw_lufs': round(raw, 2)}


# ------------------------------------------------------------------ what reaches the ears
TARGET_LUFS = -26.          # steady short-term loudness, a little under broadcast level for eyes-closed listening
MAX_BOOST_DB, MAX_CUT_DB = 24., 18.
NOISE_BOOST_DB = 6.         # the most a noise-like block is raised: turning up a quiet hiss makes static
NOISE_FLATNESS = (.01, .03)  # spectral flatness from which a block counts as noise-like
GAIN_SECONDS = 2.5          # the level follows the sound's own loudness this slowly: no pumping on single events
PEAK = .89                  # -1 dBFS sample peak ceiling
CEILING_LU = 12.            # a 50-ms moment may rise at most this far above the target
LIMIT_RELEASE = .08


class Leveler:
    """Keeps the sound present at a steady loudness without flattening it.

    The raw stream's short-term loudness drifts between about -52 and -17 LUFS at a fixed place and differs
    by tens of dB between places. A loudness change is the strongest thing a listener hears: it startles,
    draws attention and tenses the face, so it would swamp any response to what the sound is. Feed-forward,
    per block before it plays: the gain moves towards TARGET_LUFS minus the loudness of the last 3 s,
    within +24 / -18 dB (+6 for a noise-like block), smoothed over GAIN_SECONDS so events inside a sound
    keep their shape. A 50-ms loudness ceiling catches sudden bangs, and a peak limiter catches the rest.
    """

    def __init__(self, sr=SR, target=TARGET_LUFS):
        self.sr, self.target = sr, float(target)
        self.gain_db = None
        self.history = np.zeros((0, 2), np.float32)
        self.limit = 1.
        self.carry = np.zeros(0)
        self.reduction = 0.

    def __call__(self, audio):
        x = np.asarray(audio, np.float32)
        n = len(x)
        recent = np.concatenate([self.history, x])[-int(3*self.sr):]
        before = lufs(recent, self.sr)
        noise = float(np.clip((flatness(x)-NOISE_FLATNESS[0])/(NOISE_FLATNESS[1]-NOISE_FLATNESS[0]), 0, 1))
        boost = MAX_BOOST_DB-noise*(MAX_BOOST_DB-NOISE_BOOST_DB)
        want = float(np.clip(self.target-before, -MAX_CUT_DB, boost))
        start = want if self.gain_db is None else self.gain_db
        curve = want+(start-want)*np.exp(-(np.arange(1, n+1)/self.sr)/GAIN_SECONDS)
        self.gain_db = float(curve[-1])
        y = x*(10**(curve/20))[:, None]
        # loudness ceiling over 50 ms centred on each 5-ms point, released over 300 ms
        pw = (k_weight(y.astype(float), self.sr)**2).sum(1)
        step, half = int(.005*self.sr), int(.025*self.sr)
        before_n = len(self.carry)
        c = np.concatenate([self.carry, pw])
        cs = np.concatenate([[0.], np.cumsum(c)])
        idx = np.arange(before_n, len(c), step)
        lo, hi = np.maximum(idx-half, 0), np.minimum(idx+half, len(c))
        env = -.691+10*np.log10(np.maximum((cs[hi]-cs[lo])/np.maximum(hi-lo, 1), 1e-12))
        excess = np.maximum(0., env-(self.target+CEILING_LU))
        release = np.exp(-step/self.sr/.3)
        red = np.empty_like(excess)
        r_ = self.reduction
        for i in range(len(excess)):
            r_ = max(excess[i], r_*release)
            red[i] = r_
        self.reduction = float(red[-1]) if len(red) else self.reduction
        self.carry = c[-half:]
        if len(red):
            y = y*(10**(-np.interp(np.arange(n), idx-before_n, red)/20))[:, None].astype(np.float32)
        # peak limiter: instant attack, exponential release, on the louder channel
        peak = np.abs(y).max(1)
        need = np.minimum(1., PEAK/np.maximum(peak, 1e-9))
        g = np.empty(n, np.float32)
        r = np.exp(-1/(LIMIT_RELEASE*self.sr))
        lim = self.limit
        for i in range(n):
            lim = min(need[i], 1-(1-lim)*r) if need[i] < 1 or lim < 1 else 1.
            g[i] = lim
        self.limit = lim
        y = y*g[:, None]
        self.history = x[-int(3*self.sr):]
        return y.astype(np.float32), {'gain_db': round(float(curve.mean()), 2), 'noise_like': round(noise, 3)}


class Generator:
    """The sound model, the stream and the leveler together: hidden state in, levelled stereo audio out."""

    def __init__(self, kind='sfx', seed=0, root=None, cuda=True):
        self.model = SoundModel(kind, root, cuda)
        self.stream = Stream(self.model, seed)
        self.leveler = Leveler()

    def next(self, hidden, mask):
        audio, info = self.stream.next(hidden, mask)
        heard, level = self.leveler(audio)
        info.update(level)
        info.update(acoustics(heard))
        return heard, info
