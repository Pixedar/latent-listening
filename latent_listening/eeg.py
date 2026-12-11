"""EEG in, a few numbers out: sources, features, calibration and the mixtures that drive the ship.

This is the general, public input path. It works with any EEG that reaches the computer (a Lab Streaming
Layer stream from OpenMuse, muselsl, BrainFlow, OpenBCI...), a recording file (including Mind Monitor CSV),
or a synthetic signal for trying the system without a headset.

Every half second the last four seconds of each channel are described by their log power in five classic
bands. A calibration at the start (the ship stays home) measures each number's own median and spread, so
everything afterwards is in units of this session's own variability. The session's main patterns of
co-variation (principal components of the calibration) become the mixtures. Each mixture pushes the ship
along its own direction. A simple amplitude gate holds the ship while a window is dominated by blinks or
movement. The mixtures are averaged over the last eight seconds of accepted windows: slow changes of
state move the ship, single windows do not.

The research version of this project reads the EEG differently and in more detail. It is not part of
this repository.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np

BANDS = (('delta', 1., 4.), ('theta', 4., 8.), ('alpha', 8., 13.), ('beta', 13., 30.), ('gamma', 30., 45.))
WINDOW = 4.          # seconds of EEG behind each feature vector
HOP = .5             # a new vector every half second
SPAN = 8.            # the mixtures are averaged over this many seconds of accepted windows
GATE_MADS = 6.       # a window whose amplitude exceeds the calibration median by this many spreads is held


# ------------------------------------------------------------------ sources
class SyntheticEEG:
    """Four channels of EEG-like noise for trying the system without a headset. It is not a brain.

    1/f background, plus theta and alpha rhythms whose strength wanders over tens of seconds, plus an
    occasional blink-like deflection (250 µV) on the two forehead channels, so the gate has something to hold.
    """

    POLES_HZ = (1., 8., 40.)        # three one-pole filters of white noise approximate 1/f over 1-45 Hz
    POLE_GAINS = (30., 5., 1.)
    WANDER_SECONDS = 20.            # how long the rhythms' strength keeps its course

    def __init__(self, rate=256, seed=0, blinks=True):
        self.rate = float(rate)
        self.channels = ['TP9 (simulated)', 'AF7 (simulated)', 'AF8 (simulated)', 'TP10 (simulated)']
        self.rng = np.random.default_rng(seed)
        self.blinks = blinks
        self.n = 0
        self.poles = np.exp(-2*np.pi*np.array(self.POLES_HZ)/self.rate)
        self.pink_zi = np.zeros((3, 4))
        self.wander = np.exp(-1/(self.WANDER_SECONDS*self.rate))
        self.slow_zi = self.rng.normal(size=3)*self.wander
        self.phase = self.rng.uniform(0, 2*np.pi, size=(2, 4))
        self.blink_left = 0
        self.started = None
        self.description = 'synthetic EEG (not a brain)'

    def take(self, n):
        """The next n samples (microvolts), deterministic for a seed."""
        from scipy.signal import lfilter
        n = int(n)
        if n <= 0:
            return np.zeros((0, 4), np.float32)
        t = (self.n+np.arange(n))/self.rate
        w = self.rng.normal(size=(n, 4))
        pink = np.zeros((n, 4))
        for j, (p, g) in enumerate(zip(self.poles, self.POLE_GAINS)):
            y, self.pink_zi[j] = lfilter([(1-p)*g], [1, -p], w, axis=0, zi=self.pink_zi[j][None, :])
            pink += y
        a = self.wander
        envs = np.empty((n, 3))
        for j in range(3):            # slow wandering strength of theta, alpha and beta (tens of seconds)
            envs[:, j], zi = lfilter([np.sqrt(1-a*a)], [1, -a], self.rng.normal(size=n), zi=[self.slow_zi[j]])
            self.slow_zi[j] = zi[0]
        theta = 6.*(1+.6*np.tanh(envs[:, 0]))[:, None]*np.sin(2*np.pi*6.*t[:, None]+self.phase[0])
        alpha = 10.*(1+.8*np.tanh(envs[:, 1]))[:, None]*np.sin(2*np.pi*10.*t[:, None]+self.phase[1])
        alpha *= np.array([1., .4, .4, 1.])            # alpha strongest behind the ears
        beta = 2.*(1+.5*np.tanh(envs[:, 2]))[:, None]*self.rng.normal(size=(n, 4))
        x = 7.*pink+theta+alpha+beta
        if self.blinks:                                 # about one blink every 25 s on the forehead pair
            length = int(.4*self.rate)
            shape = 250.*np.sin(np.pi*np.arange(length)/length)**2
            starts = list(np.flatnonzero(self.rng.random(n) < 1/(25.*self.rate)))
            if self.blink_left:
                starts = [-(length-self.blink_left)]+starts
            self.blink_left = 0
            for s in starts:
                lo, hi = max(s, 0), min(s+length, n)
                x[lo:hi, 1:3] += shape[lo-s:hi-s, None]
                if s+length > n:
                    self.blink_left = s+length-n
        self.n += n
        return x.astype(np.float32)

    def read(self):
        """Live use: the samples that would have arrived since the last call."""
        now = time.monotonic()
        if self.started is None:
            self.started = now
            return np.zeros((0, 4), np.float32)
        due = int((now-self.started)*self.rate)-self.n
        return self.take(due) if due > 0 else np.zeros((0, 4), np.float32)

    def close(self):
        pass


class FileEEG:
    """Replays a recording: .npz with `eeg` (samples x channels, microvolts) and `rate`, or a CSV whose
    columns named RAW_* (Mind Monitor) or listed in `columns` hold the channels."""

    def __init__(self, path, rate=None, columns=None, loop=False):
        path = Path(path)
        if path.suffix == '.npz':
            with np.load(path) as z:
                self.data = np.asarray(z['eeg'], np.float32)
                self.rate = float(z['rate']) if 'rate' in z.files else float(rate or 256)
                self.channels = [str(c) for c in z['channels']] if 'channels' in z.files else [f'ch{i+1}' for i in range(self.data.shape[1])]
        else:
            import csv
            with open(path, newline='', encoding='utf8') as f:
                rows = list(csv.reader(f))
            header = rows[0]
            cols = columns or [c for c in header if c.upper().startswith('RAW_')]
            if not cols:
                raise SystemExit(f'{path}: no RAW_* columns; pass --columns')
            idx = [header.index(c) for c in cols]
            vals = []
            for r in rows[1:]:
                try:
                    vals.append([float(r[i]) for i in idx])
                except (ValueError, IndexError):
                    continue
            self.data = np.asarray(vals, np.float32)
            self.data = self.data[np.isfinite(self.data).all(1)]
            self.rate = float(rate or 256)
            self.channels = cols
        self.pos = 0
        self.loop = loop
        self.started = None
        self.description = f'recording {path.name}'

    def take(self, n):
        n = int(n)
        if self.loop and self.pos+n > len(self.data):
            self.pos = 0
        out = self.data[self.pos:self.pos+n]
        self.pos += len(out)
        return out

    def exhausted(self):
        return not self.loop and self.pos >= len(self.data)

    def read(self):
        now = time.monotonic()
        if self.started is None:
            self.started = now
            self.consumed = 0
            return self.data[:0]
        due = int((now-self.started)*self.rate)-self.consumed
        if due <= 0:
            return self.data[:0]
        self.consumed += due
        return self.take(due)

    def close(self):
        pass


MUSE_LABELS = (
    ('EEG_TP9', 'EEG_AF7', 'EEG_AF8', 'EEG_TP10'),     # OpenMuse (Muse S Athena)
    ('TP9', 'AF7', 'AF8', 'TP10'),                     # muselsl, Petal Metrics and others (Muse 2, Muse S)
)


def pick_channels(names, channels):
    """Indices of the channels to use. channels: None (all), 'muse' (the four scalp electrodes of a Muse,
    under any of the usual labels; the AUX inputs are left out), or a list of labels or indices."""
    names = list(names)
    if channels is None:
        return list(range(len(names)))
    if channels == 'muse':
        for labels in MUSE_LABELS:
            if all(c in names for c in labels):
                return [names.index(c) for c in labels]
        raise SystemExit(f'this stream does not look like a Muse (channels {names}); pass --channels instead')
    unknown = [c for c in channels if c not in names and not str(c).isdigit()]
    if unknown:
        raise SystemExit(f'channels {unknown} not in this stream; it has {names}')
    return [names.index(c) if c in names else int(c) for c in channels]


class LSLEEG:
    """A live Lab Streaming Layer EEG stream (pip install pylsl)."""

    def __init__(self, name=None, stype='EEG', channels=None, timeout=15.):
        try:
            import pylsl
        except ImportError as e:
            raise SystemExit('LSL input needs pylsl:  pip install pylsl') from e
        prop, value = ('name', name) if name else ('type', stype)
        found = pylsl.resolve_byprop(prop, value, timeout=timeout)
        if not found:
            raise SystemExit(f'No LSL stream with {prop}={value!r} found within {timeout:.0f} s. '
                             'Start your headset streamer (e.g. OpenMuse or muselsl) first.')
        self.inlet = pylsl.StreamInlet(found[0], max_buflen=30)
        info = self.inlet.info(timeout=timeout)         # the full description (channel labels) comes from the inlet
        self.rate = float(info.nominal_srate()) or 256.
        n = info.channel_count()
        names = []
        try:
            ch = info.desc().child('channels').child('channel')
            for _ in range(n):
                names.append(ch.child_value('label') or f'ch{len(names)+1}')
                ch = ch.next_sibling()
        except Exception:
            names = [f'ch{i+1}' for i in range(n)]
        self.pick = pick_channels(names, channels)
        self.channels = [names[i] for i in self.pick]
        self.description = f'LSL stream {info.name()} ({info.type()}, {self.rate:g} Hz)'

    def read(self):
        chunk, _ = self.inlet.pull_chunk(timeout=0., max_samples=4096)
        if not chunk:
            return np.zeros((0, len(self.pick)), np.float32)
        return np.asarray(chunk, np.float32)[:, self.pick]

    def close(self):
        try:
            self.inlet.close_stream()
        except Exception:
            pass


# ------------------------------------------------------------------ features
class Features:
    """Causal filtering and log band power of the last WINDOW seconds, every HOP seconds."""

    def __init__(self, rate, n_channels, mains=50.):
        from scipy.signal import butter, iirnotch, tf2sos, sosfilt_zi
        self.rate, self.c = float(rate), int(n_channels)
        sos = [butter(4, [1., min(45., .45*self.rate)], 'bandpass', fs=self.rate, output='sos')]
        for f in (mains, 2*mains):
            if f < .5*self.rate-1:
                sos.append(tf2sos(*iirnotch(f, 30., fs=self.rate)))
        self.sos = np.concatenate(sos)
        self.zi0 = sosfilt_zi(self.sos)[:, :, None]
        self.zi = None
        self.win = int(round(WINDOW*self.rate))
        self.hop = int(round(HOP*self.rate))
        self.settle = int(round(1.*self.rate))      # the filters' start-up transient never reaches a window
        self.buf = deque(maxlen=self.win)
        self.since = 0
        self.seen = 0
        self.names = [f'{b} {i+1}' for i in range(self.c) for b, _, _ in BANDS]

    def push(self, samples):
        """Feed raw samples; returns [(sample_index, log band powers, window amplitude per channel)]."""
        from scipy.signal import sosfilt, welch
        x = np.asarray(samples, float)
        if not len(x):
            return []
        if self.zi is None:
            self.zi = self.zi0*x[0][None, None, :]
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        out = []
        for row in y:
            self.seen += 1
            if self.seen <= self.settle:
                continue
            self.buf.append(row)
            self.since += 1
            if len(self.buf) == self.win and self.since >= self.hop:
                self.since = 0
                w = np.asarray(self.buf)
                f, P = welch(w, fs=self.rate, nperseg=min(self.win, int(2*self.rate)), axis=0)
                powers = [np.log10(np.maximum(P[(f >= lo) & (f < hi)].sum(0)*(f[1]-f[0]), 1e-12)) for _, lo, hi in BANDS]
                vec = np.stack(powers, 0).T.reshape(-1)          # channel-major: ch1 delta..gamma, ch2 ...
                amp = np.abs(w-np.median(w, 0)).max(0)
                out.append((self.seen, vec, amp))
        return out


class Calibration:
    """Units and mixtures from the first accepted seconds of the session."""

    def __init__(self, seconds=60., mixtures=8):
        self.need = int(round(seconds/HOP))
        self.k = int(mixtures)
        self.rows, self.amps = [], []
        self.ready = False

    def progress(self):
        return min(1., len(self.rows)/max(self.need, 1))

    def add(self, vec, amp):
        if self.ready:
            return
        self.rows.append(np.asarray(vec, float))
        self.amps.append(np.asarray(amp, float))
        if len(self.rows) >= self.need:
            self.fit()

    def fit(self):
        A = np.asarray(self.amps)
        amp_med = np.median(A, 0)
        amp_mad = 1.4826*np.median(np.abs(A-amp_med), 0)+1e-6
        self.gate = amp_med+GATE_MADS*amp_mad
        ok = (A <= self.gate).all(1)            # calibration windows that a blink or movement dominated are left out
        X = np.asarray(self.rows)[ok if ok.sum() >= 10 else slice(None)]
        self.center = np.median(X, 0)
        self.scale = 1.4826*np.median(np.abs(X-self.center), 0)+1e-6
        Z = (X-self.center)/self.scale
        Z = Z-Z.mean(0)
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        k = min(self.k, len(Vt))
        sd = S[:k]/np.sqrt(max(len(Z)-1, 1))
        self.components = Vt[:k]/np.maximum(sd, 1e-9)[:, None]     # each mixture: unit spread on calibration
        self.share = (S[:k]**2/np.sum(S**2)).tolist()
        self.ready = True

    def accept(self, amp):
        return bool((np.asarray(amp) <= self.gate).all()) if self.ready else True

    def mixtures(self, vec):
        z = (np.asarray(vec, float)-self.center)/self.scale
        return self.components@z


class Reader:
    """Everything between raw samples and the ship: features, calibration, gate, 8-second averaging."""

    def __init__(self, rate, n_channels, calibration_seconds=60., mixtures=8, mains=50.):
        self.features = Features(rate, n_channels, mains)
        self.calibration = Calibration(calibration_seconds, mixtures)
        self.rate = float(rate)
        self.recent = deque()
        self.last_accepted = None

    def push(self, samples, t_end=None):
        """Feed samples. Returns readings: dicts with t (s, by sample count), phase, mixtures (or None = held)."""
        out = []
        for index, vec, amp in self.features.push(samples):
            t = index/self.rate
            if not self.calibration.ready:
                self.calibration.add(vec, amp)
                out.append({'t': t, 'phase': 'calibration', 'progress': self.calibration.progress(), 'mixtures': None})
                continue
            if self.calibration.accept(amp):
                self.recent.append((t, self.calibration.mixtures(vec)))
                self.last_accepted = t
            while self.recent and self.recent[0][0] < t-SPAN:
                self.recent.popleft()
            fresh = self.last_accepted is not None and t-self.last_accepted <= WINDOW
            m = np.mean([v for _, v in self.recent], 0) if (self.recent and fresh) else None
            out.append({'t': t, 'phase': 'flight', 'mixtures': m, 'accepted': fresh})
        return out
