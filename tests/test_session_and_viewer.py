import http.client
import json
import threading
from pathlib import Path

import numpy as np

from latent_listening.flight import SessionLog, FORMAT
from latent_listening.viewer import handler_for

ROOT = Path(__file__).resolve().parents[1]
DEMOS = [p for p in (ROOT/'demo').iterdir() if (p/'session.json').exists()]


def test_session_log_writes_the_documented_format(tmp_path):
    log = SessionLog(tmp_path, {'title': 't', 'kind': 'sfx'})
    log.step(1., np.zeros(8), np.ones(8), False)
    log.step(1.5, np.ones(8), None, True)
    log.block(.0, np.zeros(8), {'lufs': -26., 'brightness_hz': 900., 'flatness': .01, 'fresh': False})
    d = json.loads(log.save(flight_start=1., audio_offset=0.).read_text())
    log.close()
    assert d['format'] == FORMAT
    assert set(d['steps']) == {'t', 'q', 'mixtures', 'held'}
    assert d['steps']['mixtures'][1] is None and d['steps']['held'] == [False, True]
    assert (tmp_path/'log.jsonl').read_text().count('\n') == 3


def test_demo_flights_contain_only_the_published_format():
    """The privacy contract of a published flight: nothing beyond the documented fields."""
    assert DEMOS
    allowed_top = {'format', 'title', 'date', 'recorded_with', 'kind', 'prompt', 'eeg', 'ship', 'audio', 'audio_offset',
                   'flight_start', 'duration', 'mode', 'steps', 'blocks', 'events'}
    for demo in DEMOS:
        d = json.loads((demo/'session.json').read_text(encoding='utf8'))
        assert d['format'] == FORMAT
        assert set(d) <= allowed_top
        assert set(d['steps']) == {'t', 'q', 'mixtures', 'held'}
        assert set(d['blocks']) == {'t', 'q', 'lufs', 'brightness_hz', 'flatness', 'fresh'}
        assert d['events'] == []
        assert len(d['date']) <= 7                                     # a month, never a day or a time
        n = len(d['steps']['t'])
        assert all(len(v) == n for v in d['steps'].values())
        assert np.all(np.diff(d['steps']['t']) > 0)
        assert (demo/d['audio']['file']).exists()
        text = json.dumps(d)
        for private in ('body', 'witness', 'optical_', 'host_monotonic', 'calibration_center'):
            assert private not in text


def test_viewer_serves_the_page_the_session_and_audio_ranges(tmp_path):
    (tmp_path/'session.json').write_text('{"format": "x"}')
    (tmp_path/'audio.wav').write_bytes(bytes(range(256))*40)
    import http.server
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler_for(tmp_path))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]

        def get(path, headers=None):
            c = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            c.request('GET', path, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()
        status, _, body = get('/')
        assert status == 200 and b'flight replay' in body.lower()
        assert get('/session/session.json')[2] == b'{"format": "x"}'
        status, headers, body = get('/session/audio.wav', {'Range': 'bytes=100-199'})
        assert status == 206 and len(body) == 100 and headers['Content-Range'] == 'bytes 100-199/10240'
        assert body == (bytes(range(256))*40)[100:200]
        assert get('/session/../README.md')[0] == 404                  # nothing outside the two folders
    finally:
        server.shutdown()
