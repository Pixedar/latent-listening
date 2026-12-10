"""A tiny local web server for the path viewer: the viewer's files plus one session folder, nothing else.

It answers HTTP range requests, which browsers need to seek in the audio.
"""
from __future__ import annotations

import http.server
import mimetypes
import os
import re
import threading
import webbrowser
from pathlib import Path

STATIC = Path(__file__).resolve().parent/'viewer'
mimetypes.add_type('audio/ogg', '.ogg')
mimetypes.add_type('audio/wav', '.wav')
mimetypes.add_type('text/javascript', '.js')


def handler_for(session: Path):
    session = session.resolve()

    class Handler(http.server.SimpleHTTPRequestHandler):
        _left = None

        def translate_path(self, path):
            path = path.split('?', 1)[0].split('#', 1)[0]
            if path.startswith('/session/'):
                base, rel = session, path[len('/session/'):]
            else:
                base, rel = STATIC, (path.lstrip('/') or 'index.html')
            target = (base/rel).resolve()
            if base not in target.parents and target != base:
                return str(base/'__missing__')
            return str(target)

        def end_headers(self):
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

        def send_head(self):
            self._left = None
            path = self.translate_path(self.path)
            m = re.match(r'bytes=(\d*)-(\d*)$', self.headers.get('Range', ''))
            if not m or not os.path.isfile(path):
                return super().send_head()
            size = os.path.getsize(path)
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size-1) if m.group(2) else size-1
            else:
                start, end = max(0, size-int(m.group(2) or 0)), size-1
            if start >= size or start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return None
            f = open(path, 'rb')
            f.seek(start)
            self.send_response(206)
            self.send_header('Content-Type', self.guess_type(path))
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length', str(end-start+1))
            self.end_headers()
            self._left = end-start+1
            return f

        def copyfile(self, source, outputfile):
            if self._left is None:
                return super().copyfile(source, outputfile)
            left = self._left
            while left > 0:
                chunk = source.read(min(1 << 16, left))
                if not chunk:
                    break
                outputfile.write(chunk)
                left -= len(chunk)

        def handle(self):
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass                      # the browser dropped a media request it no longer needs

        def log_message(self, *args):
            pass

    return Handler


def serve(session, port=8765, open_browser=True):
    session = Path(session)
    if not (session/'session.json').exists():
        raise SystemExit(f'{session} has no session.json')
    server = http.server.ThreadingHTTPServer(('127.0.0.1', port), handler_for(session))
    url = f'http://127.0.0.1:{port}/'
    print(f'Viewing {session} at {url}  (Ctrl+C stops)', flush=True)
    if open_browser:
        threading.Timer(.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
