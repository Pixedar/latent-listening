"""A flight: EEG in, ship moving, endless sound out, everything logged.

Two ways to fly:
    live    the sound plays while the EEG arrives (needs a GPU fast enough to make 3 s of sound in about
            a second; an RTX 3050 Ti laptop GPU takes 0.35-1.1 s)
    render  offline, as fast as the computer allows, from a recording or synthetic EEG: the same flight
            written to audio.wav, so it runs on any machine

Both start with a calibration: the sound plays at home while the session's own EEG units and mixtures are
measured, then the ship is free to move. A block of sound is made from where the ship is at the moment it
is made, and heard a second or two later.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__
from .eeg import Reader, HOP as EEG_HOP, WINDOW, SPAN, BANDS
from .ship import Ship
from .space import ensure, PROMPTS
from .stream import Generator, SR, BLOCK_SECONDS

FORMAT = 'latent-listening-session/1'
FADE_IN, FADE_OUT = 4., 4.
MIN_LEAD = 1.


class SessionLog:
    """steps (one per EEG reading) and blocks (one per piece of sound), written as JSON at the end and as
    JSON lines while flying, so an interrupted flight still leaves its log."""

    def __init__(self, folder, meta):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.steps = {'t': [], 'q': [], 'mixtures': [], 'held': []}
        self.blocks = {'t': [], 'q': [], 'lufs': [], 'brightness_hz': [], 'flatness': [], 'fresh': []}
        self.events = []
        self.lock = threading.Lock()
        self.lines = open(self.folder/'log.jsonl', 'w', encoding='utf8')

    def _line(self, kind, **kw):
        self.lines.write(json.dumps({'kind': kind, **kw})+'\n')

    def step(self, t, q, mixtures, held):
        with self.lock:
            self.steps['t'].append(round(float(t), 3))
            self.steps['q'].append([round(float(v), 4) for v in q])
            self.steps['mixtures'].append(None if mixtures is None else [round(float(v), 3) for v in mixtures])
            self.steps['held'].append(bool(held))
            self._line('step', t=self.steps['t'][-1], q=self.steps['q'][-1], mixtures=self.steps['mixtures'][-1], held=bool(held))

    def block(self, t, q, info):
        with self.lock:
            self.blocks['t'].append(round(float(t), 3))
            self.blocks['q'].append([round(float(v), 4) for v in q])
            for k in ('lufs', 'brightness_hz', 'flatness'):
                self.blocks[k].append(info.get(k))
            self.blocks['fresh'].append(bool(info.get('fresh', False)))
            self._line('block', t=self.blocks['t'][-1], q=self.blocks['q'][-1], **info)

    def event(self, kind, **kw):
        with self.lock:
            self.events.append({'kind': kind, **kw})
            self._line(kind, **kw)

    def save(self, **extra):
        with self.lock:
            self.lines.flush()
            data = {'format': FORMAT, **self.meta, **extra, 'steps': self.steps, 'blocks': self.blocks, 'events': self.events}
            (self.folder/'session.json').write_text(json.dumps(data), encoding='utf8')
        return self.folder/'session.json'

    def close(self):
        self.lines.close()


def describe(kind, seed, source, reader, ship, calibration_seconds, current, title=None):
    return {'title': title or f'{kind} flight', 'software': f'latent-listening {__version__}', 'date': date.today().isoformat(),
            'kind': kind, 'prompt': PROMPTS[kind], 'seed': int(seed),
            'eeg': {'source': source.description, 'channels': list(source.channels), 'rate': source.rate,
                    'features': f'log power in {len(BANDS)} bands per channel, {WINDOW:g}-s windows every {EEG_HOP:g} s',
                    'mixtures': reader.calibration.k, 'averaged_seconds': SPAN, 'calibration_seconds': calibration_seconds},
            'ship': {'dims': ship.dims, 'soft': ship.soft, 'hard': ship.hard, 'cruise': ship.cruise,
                     'speed_limit': ship.speed_limit, 'current': current, 'wiring_seed': int(seed), 'units': 'spreads'},
            'audio': {'file': 'audio.wav', 'sample_rate': SR}}


# ------------------------------------------------------------------ offline
def render(source, folder, kind='sfx', minutes=3., calibration_seconds=60., mixtures=8, dims=8, seed=20260927,
           current=0., root=None, lead=2., mains=50., title=None, progress=print):
    """Fly offline from an EEG source with take(n). Writes audio.wav and session.json into folder."""
    import soundfile as sf
    space = ensure(kind, root, progress)
    gen = Generator(kind, seed, root)
    if progress:
        progress(f'generator on {gen.model.providers[0]}')
    reader = Reader(source.rate, len(source.channels), calibration_seconds, mixtures, mains)
    ship = Ship(dims, mixtures, seed, space.soft, space.hard, current=current)
    log = SessionLog(folder, describe(kind, seed, source, reader, ship, calibration_seconds, current, title))
    hop = int(round(EEG_HOP*source.rate))
    t_eeg, made, flight_start, last_t, last_print = 0., 0, None, None, 0.
    heard_q = deque()
    started = time.time()
    out = sf.SoundFile(str(Path(folder)/'audio.wav'), 'w', SR, 2, 'PCM_16')
    try:
        while True:
            t_audio = made/SR
            if t_audio-t_eeg < lead:
                q = ship.q.copy() if flight_start is not None else np.zeros(dims)
                audio, info = gen.next(*space.hidden(q))
                if made == 0:
                    audio = audio*np.minimum(1., np.arange(len(audio))/(FADE_IN*SR))[:, None]
                out.write(audio)
                log.block(t_audio, q, info)
                heard_q.append((t_audio, q))
                made += len(audio)
                continue
            x = source.take(hop)
            if not len(x):
                break
            t_eeg += len(x)/source.rate
            for r in reader.push(x):
                if r['phase'] == 'calibration':
                    continue
                if flight_start is None:
                    flight_start = r['t']
                    log.event('flight_started', t=round(r['t'], 3), mixture_variance_share=[round(s, 3) for s in reader.calibration.share])
                dt = EEG_HOP if last_t is None else min(r['t']-last_t, 1.)
                last_t = r['t']
                while len(heard_q) > 1 and heard_q[1][0] <= r['t']:
                    heard_q.popleft()
                ship.navigator.observe(r['t'], heard_q[0][1] if heard_q else ship.q, r['mixtures'])
                s = ship.step(r['t'], dt, r['mixtures'])
                log.step(r['t'], s['q'], r['mixtures'], s['held'])
            if flight_start is not None and t_eeg >= flight_start+minutes*60:
                break
            if progress and t_eeg-last_print >= 30:
                last_print = t_eeg
                phase = 'calibrating' if flight_start is None else f'flying, radius {ship.radius():.1f}'
                progress(f'  {t_eeg/60:4.1f} min of EEG, {made/SR/60:4.1f} min of sound, {phase} ({time.time()-started:.0f} s)')
        tail = np.zeros((int(FADE_OUT*SR), 2), np.float32)
        if made:
            audio, info = gen.next(*space.hidden(ship.q))
            n = min(len(audio), len(tail))
            tail[:n] = audio[:n]*np.linspace(1, 0, n)[:, None]
            out.write(tail[:n])
            made += n
    finally:
        out.close()
        log.save(flight_start=flight_start, duration=round(made/SR, 2), mode='render', audio_offset=0.)
        log.close()
    if progress:
        progress(f'done: {Path(folder)/"session.json"} ({time.time()-started:.0f} s)')
    return Path(folder)


# ------------------------------------------------------------------ live
class Player:
    """Plays queued blocks without gaps, records exactly what it played, and notes when each block began."""

    def __init__(self, folder, volume=.5):
        import soundfile as sf
        self.blocks = deque()
        self.pos = 0
        self.lock = threading.Lock()
        self.frames = 0
        self.volume = float(volume)
        self.gain, self.target, self.rate = 0., 1., 1/(FADE_IN*SR)
        self.began = queue.Queue()
        self.underruns = 0
        self.latency = .1
        self.capture = sf.SoundFile(str(Path(folder)/'audio.wav'), 'w', SR, 2, 'PCM_16')
        self.to_disk = queue.Queue()
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def _write(self):
        while True:
            x = self.to_disk.get()
            if x is None:
                return
            self.capture.write(x)

    def queued(self):
        with self.lock:
            return sum(len(b[1]) for b in self.blocks)/SR-self.pos/SR

    def push(self, block, audio):
        with self.lock:
            self.blocks.append((block, audio))

    def fade(self, target, seconds):
        self.target, self.rate = float(target), 1/(max(seconds, .01)*SR)

    def callback(self, outdata, frames, time_info, status):
        out = np.zeros((frames, 2), np.float32)
        filled = 0
        with self.lock:
            while filled < frames and self.blocks:
                block, audio = self.blocks[0]
                if self.pos == 0:
                    self.began.put((block, self.frames+filled))
                take = min(frames-filled, len(audio)-self.pos)
                out[filled:filled+take] = audio[self.pos:self.pos+take]
                filled += take
                self.pos += take
                if self.pos >= len(audio):
                    self.blocks.popleft()
                    self.pos = 0
        if filled < frames and self.frames > 0:
            self.underruns += 1
        n = np.arange(1, frames+1)
        g = np.clip(self.gain+np.sign(self.target-self.gain)*n*self.rate, min(self.gain, self.target), max(self.gain, self.target))
        self.gain = float(g[-1])
        outdata[:] = out*(g*self.volume)[:, None]
        self.to_disk.put(outdata.copy())
        self.frames += frames

    def close(self):
        self.to_disk.put(None)
        self.writer.join(timeout=10)
        self.capture.close()


def fly(source, folder, kind='sfx', minutes=8., calibration_seconds=60., mixtures=8, dims=8, seed=20260927,
        current=0., root=None, volume=.5, device=None, mains=50., title=None, progress=print):
    """Live flight with sound. Ctrl+C ends it early (the log is kept)."""
    import sounddevice as sd
    space = ensure(kind, root, progress)
    gen = Generator(kind, seed, root)
    provider = gen.model.providers[0]
    if progress:
        progress(f'generator on {provider}')
        if provider == 'CPUExecutionProvider':
            progress('  no CUDA GPU found: live sound will stutter. Use `render` to fly offline instead.')
    reader = Reader(source.rate, len(source.channels), calibration_seconds, mixtures, mains)
    ship = Ship(dims, mixtures, seed, space.soft, space.hard, current=current)
    log = SessionLog(folder, describe(kind, seed, source, reader, ship, calibration_seconds, current, title))
    player = Player(folder, volume)
    stop = threading.Event()
    state = {'flight_start': None, 'compute': deque(maxlen=8), 'block_q': {}, 'heard': deque(), 'error': None}
    t0 = time.monotonic()
    clock = lambda: time.monotonic()-t0

    def compose():
        block = 0
        try:
            while not stop.is_set():
                avg = np.mean(state['compute']) if state['compute'] else 1.5
                if player.queued() >= max(MIN_LEAD, 1.6*avg+.5):
                    time.sleep(.02)
                    continue
                q = ship.q.copy() if state['flight_start'] is not None else np.zeros(dims)
                began = time.perf_counter()
                audio, info = gen.next(*space.hidden(q))
                state['compute'].append(time.perf_counter()-began)
                info['compute_seconds'] = round(state['compute'][-1], 3)
                state['block_q'][block] = (q, info)
                player.push(block, audio)
                block += 1
        except Exception as e:      # surface generator failures instead of silently going quiet
            state['error'] = repr(e)
            stop.set()

    def heard():
        while True:
            try:
                block, frame = player.began.get_nowait()
            except queue.Empty:
                return
            q, info = state['block_q'].pop(block, (None, {}))
            if q is None:
                continue
            t = frame/SR+player.latency+t_audio0
            log.block(t, q, info)
            state['heard'].append((t, q))

    composer = threading.Thread(target=compose, daemon=True)
    composer.start()
    while player.queued() < 1. and not stop.is_set():          # first block (the model warms up)
        time.sleep(.05)
    stream = sd.OutputStream(samplerate=SR, channels=2, dtype='float32', callback=player.callback, latency='high', device=device)
    player.latency = float(stream.latency)
    t_audio0 = clock()
    stream.start()
    log.event('audio_started', t=round(t_audio0, 3), latency=round(player.latency, 3), device=str(sd.query_devices(stream.device)['name']))
    reader_t0 = None
    last_t, last_print, end_at = None, 0., None
    try:
        while not stop.is_set():
            x = source.read()
            now = clock()
            heard()
            if len(x):
                if reader_t0 is None:
                    reader_t0 = now-len(x)/source.rate
                for r in reader.push(x):
                    t = r['t']+reader_t0
                    if r['phase'] == 'calibration':
                        continue
                    if state['flight_start'] is None:
                        state['flight_start'] = t
                        end_at = t+minutes*60
                        log.event('flight_started', t=round(t, 3), mixture_variance_share=[round(s, 3) for s in reader.calibration.share])
                    dt = EEG_HOP if last_t is None else min(t-last_t, 1.)
                    last_t = t
                    while len(state['heard']) > 1 and state['heard'][1][0] <= t:
                        state['heard'].popleft()
                    ship.navigator.observe(t, state['heard'][0][1] if state['heard'] else ship.q, r['mixtures'])
                    s = ship.step(t, dt, r['mixtures'])
                    log.step(t, s['q'], r['mixtures'], s['held'])
            if progress and now-last_print > 2:
                last_print = now
                if state['flight_start'] is None:
                    msg = f'calibrating {100*reader.calibration.progress():3.0f}% (the ship stays home)'
                else:
                    held = log.steps['held'][-1] if log.steps['held'] else False
                    msg = (f'flying {(now-state["flight_start"])/60:4.1f}/{minutes:g} min  radius {ship.radius():4.1f}  '
                           f'{"HELD" if held else "    "}  sound queued {player.queued():3.1f} s')
                print('\r'+msg.ljust(78), end='', flush=True)
            if end_at is not None and now >= end_at:
                break
            if getattr(source, 'exhausted', lambda: False)():
                break
            time.sleep(.05)
    except KeyboardInterrupt:
        log.event('ended_early', t=round(clock(), 3))
    finally:
        print()
        player.fade(0., FADE_OUT)
        time.sleep(FADE_OUT+.2)
        stop.set()
        stream.stop()
        stream.close()
        heard()
        player.close()
        source.close()
        # audio.wav second s was heard at session time audio_offset + s
        log.save(flight_start=state['flight_start'], duration=round(player.frames/SR, 2), mode='live',
                 underruns=player.underruns, error=state['error'], audio_offset=round(t_audio0+player.latency, 3))
        log.close()
    if state['error'] and progress:
        progress(f'generator stopped: {state["error"]}')
    if progress:
        progress(f'saved {Path(folder)/"session.json"}')
    return Path(folder)
