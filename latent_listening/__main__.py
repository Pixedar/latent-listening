"""python -m latent_listening <command>

    download            fetch the generator's weights (once)
    space               measure the sound model's meaning space (once; also done on the first flight)
    fly                 live flight: your EEG moves the ship while the sound plays
    render              the same flight offline, written to a file (any computer, no GPU needed)
    view [SESSION]      replay a flight in the browser: its path, its EEG mixtures and its sound
    devices             list audio outputs
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent/'demo'


def source_from(a, offline):
    from .eeg import SyntheticEEG, FileEEG, LSLEEG
    spec = a.eeg
    if spec == 'synthetic':
        return SyntheticEEG(seed=a.seed)
    if spec.startswith('file:'):
        return FileEEG(spec[5:], rate=a.rate, columns=a.columns.split(',') if a.columns else None)
    if spec in ('lsl', 'muse'):
        if offline:
            raise SystemExit('render needs a recording or synthetic EEG, not a live stream')
        channels = a.channels.split(',') if a.channels else ('muse' if spec == 'muse' else None)
        return LSLEEG(name=a.lsl_name, channels=channels)
    raise SystemExit(f'unknown --eeg {spec!r}: synthetic, muse, lsl or file:PATH')


def flight_args(p):
    p.add_argument('--eeg', default='synthetic',
                   help='synthetic | muse (a Muse over LSL, e.g. from OpenMuse) | lsl (any LSL EEG stream) | '
                        'file:PATH (.npz or Mind Monitor .csv)')
    p.add_argument('--lsl-name', help='LSL stream name (default: the first stream of type EEG)')
    p.add_argument('--channels', help='comma-separated channel labels or indices to use')
    p.add_argument('--columns', help='CSV columns holding the channels (default: RAW_*)')
    p.add_argument('--rate', type=float, help='sample rate of a CSV recording (default 256)')
    p.add_argument('--kind', default='sfx', choices=('sfx', 'music'))
    p.add_argument('--minutes', type=float, default=8.)
    p.add_argument('--calibration', type=float, default=60., help='seconds of EEG measured before the ship may move')
    p.add_argument('--mixtures', type=int, default=8)
    p.add_argument('--dims', type=int, default=8, help='directions of the meaning space the ship can use')
    p.add_argument('--current', type=float, default=0., help='the ship\'s own slow random drift (0 = EEG only)')
    p.add_argument('--seed', type=int, default=20260927, help='sound and wiring seed')
    p.add_argument('--mains', type=float, default=50., help='mains frequency to notch (50 or 60 Hz)')
    p.add_argument('--out', help='session folder (default runs/<time>)')
    p.add_argument('--models', help='folder with the weights (default ~/.cache/latent-listening/...)')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m latent_listening', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('download')
    d.add_argument('--kind', default='sfx', choices=('sfx', 'music', 'both'))
    d.add_argument('--models')
    s = sub.add_parser('space')
    s.add_argument('--kind', default='sfx', choices=('sfx', 'music'))
    s.add_argument('--models')
    f = sub.add_parser('fly')
    flight_args(f)
    f.add_argument('--volume', type=float, default=.5)
    f.add_argument('--device', help='audio output name or index (see `devices`)')
    r = sub.add_parser('render')
    flight_args(r)
    v = sub.add_parser('view')
    v.add_argument('session', nargs='?', help='session folder (default: the demo flight)')
    v.add_argument('--port', type=int, default=8765)
    v.add_argument('--no-browser', action='store_true')
    sub.add_parser('devices')
    a = ap.parse_args(argv)

    if a.cmd == 'download':
        from .models import download
        kinds = ('sfx', 'music') if a.kind == 'both' else (a.kind,)
        print('Downloading Stable Audio 3 small (ONNX) under the Stability AI Community License and the Gemma '
              'Terms of Use. Powered by Stability AI.')
        print('done:', download(a.models, kinds))
    elif a.cmd == 'space':
        from .models import require
        from .space import build
        require(a.models, (a.kind,))
        build(a.kind, a.models)
    elif a.cmd in ('fly', 'render'):
        from .models import require
        from . import flight
        require(a.models, (a.kind,))
        out = Path(a.out or Path('runs')/datetime.now().strftime('%Y%m%d-%H%M%S'))
        src = source_from(a, a.cmd == 'render')
        kw = dict(kind=a.kind, minutes=a.minutes, calibration_seconds=a.calibration, mixtures=a.mixtures, dims=a.dims,
                  seed=a.seed, current=a.current, root=a.models, mains=a.mains)
        if a.cmd == 'fly':
            print(f'EEG: {src.description}. Close your eyes once the sound starts; it calibrates for '
                  f'{a.calibration:g} s, then flies for {a.minutes:g} min. Ctrl+C ends early.')
            flight.fly(src, out, volume=a.volume, device=a.device, **kw)
        else:
            if not hasattr(src, 'take'):
                raise SystemExit('this EEG source cannot be rendered offline')
            flight.render(src, out, **kw)
        print(f'view it:  python -m latent_listening view {out}')
    elif a.cmd == 'view':
        from .viewer import serve
        session = Path(a.session) if a.session else next((p for p in sorted(DEMO.iterdir()) if (p/'session.json').exists()), None)
        if session is None:
            raise SystemExit('no session given and no demo found')
        serve(session, a.port, not a.no_browser)
    elif a.cmd == 'devices':
        import sounddevice as sd
        print(sd.query_devices())


if __name__ == '__main__':
    main()
