"""Show the scroll presentation on this computer.

    python docs/presentation/web/serve.py        then open http://localhost:8600

"Wanna try?" needs a Steam key and the 2026 model in data/app_live_2026 (or
STEAM_APP_LIVE_DIR). It asks for the key when STEAM_API_KEY is not set; typing is hidden. Without them the page still works, with a made-up test player.
It also starts the full app on http://localhost:8501 for the button on the last scene, unless
something already runs there.
Only this computer can open it. Accounts are never logged or saved, and the key never
leaves the server.
"""
import argparse
import getpass
import json
import os
import re
import socket
import subprocess
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]

from app import live_model
from app.settings import API_KEY_ENV, DATA_DIR_ENV, LIVE_DIR_ENV, live_dir, steam_api_key

PAGE_FILES = {'.html', '.js', '.css', '.woff2'}
APP_PORT = 8501


def find_model():
    """The live model: STEAM_APP_LIVE_DIR if set, else the 2026 package."""
    folder = live_dir() if os.environ.get(LIVE_DIR_ENV, '').strip() else ROOT / 'data/app_live_2026'
    model = live_model.load(folder)
    if model.settings.get('dataset') != '2026':
        raise ValueError(f'{folder} is not the 2026 model; the page needs data/app_live_2026')
    return model


def app_running(port=APP_PORT):
    try:
        with socket.create_connection(('localhost', port), timeout=0.5):
            return True
    except OSError:
        return False


def app_environment(environ, root=ROOT):
    """The app's settings: what the terminal already says, else the newest real export and the 2026 model."""
    env = dict(environ)
    for name, folders in [(DATA_DIR_ENV, ['app_export_insights', 'app_export']), (LIVE_DIR_ENV, ['app_live_2026'])]:
        found = [root / 'data' / f for f in folders if (root / 'data' / f).is_dir()]
        if not env.get(name, '').strip() and found:
            env[name] = str(found[0])
    return env


def start_app():
    """Start the Streamlit app in the background; None when one is already running."""
    if app_running():
        return None
    return subprocess.Popen(
        [sys.executable, '-m', 'streamlit', 'run', 'app/Home.py', '--server.address', 'localhost', '--server.port',
         str(APP_PORT), '--server.headless', 'true', '--browser.gatherUsageStats', 'false'],
        cwd=ROOT, env=app_environment(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ask_for_key(ask=getpass.getpass):
    """Ask until the answer looks like a Steam key, or is empty. Kept in this process only."""
    while True:
        key = ask('Paste your Steam key and press Enter (it stays hidden; Enter alone skips): ').strip().strip('"\'')
        if not key:
            return
        if re.fullmatch(r'[0-9A-Fa-f]{32}', key):
            os.environ[API_KEY_ENV] = key
            return
        print('That is not a Steam key: it should be 32 letters and numbers. Try again.')


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, model=None, problem=None, **kwargs):
        self.model, self.problem = model, problem
        super().__init__(*args, directory=str(HERE), **kwargs)

    def log_message(self, *args):
        pass   # requests can hold an account

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def reply(self, body, status=200):
        data = json.dumps(body, default=lambda v: v.item()).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/status':
            return self.reply({'ready': self.problem is None, 'problem': self.problem, 'app': app_running()})
        if path != '/' and Path(path).suffix not in PAGE_FILES:
            return self.send_error(404)
        super().do_GET()

    def do_POST(self):
        if self.path != '/api/play' or self.headers.get_content_type() != 'application/json':
            return self.send_error(404)
        if self.problem:
            return self.reply({'error': self.problem}, 503)
        from app import live
        from app.contract import anonymize_user_id
        from play import play
        try:
            size = min(int(self.headers.get('Content-Length') or 0), 2000)
            account = str(json.loads(self.rfile.read(size))['account'])[:200]
            steam_id, games = live.fetch_library(account, steam_api_key())
            if not games:
                return self.reply({'error': 'This library is empty or hidden. ' + live.PRIVATE}, 422)
            self.reply(play(self.model, anonymize_user_id(steam_id), games))
        except live.LiveError as error:
            self.reply({'error': str(error)}, 422)
        except Exception as error:   # never show details: they could hold the account
            print('Lookup failed:', type(error).__name__, file=sys.stderr)
            self.reply({'error': 'That did not work. Try again, or use the test player.'}, 500)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """One short line; a browser that left early is not worth mentioning."""
        error = sys.exc_info()[0]
        if not issubclass(error, ConnectionError):
            print('Request failed:', error.__name__, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=8600)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--no-app', action='store_true', help='do not start the full app')
    args = parser.parse_args()
    if app_running(args.port):   # Windows would happily start a second copy on the same port
        sys.exit(f'Already running: open http://localhost:{args.port}, or add --port {args.port + 10} for a second copy.')
    model = problem = None
    try:
        model = find_model()
    except (OSError, KeyError, ValueError) as error:
        problem = 'The 2026 model is not on this computer, so only the test player works.'
        print('Model not loaded:', error, file=sys.stderr)
    if model and not steam_api_key() and sys.stdin.isatty():
        ask_for_key()
    if model and not steam_api_key():
        problem = 'No Steam key, so only the test player works.'
    server = Server(('127.0.0.1', args.port), partial(Handler, model=model, problem=problem))
    url = f'http://localhost:{args.port}'
    app = None if args.no_app else start_app()
    print(f'Presentation: {url}   (Ctrl+C to stop)\nSteam lookup: {problem or "ready"}')
    if not args.no_app:
        print(f'Full app:     http://localhost:{APP_PORT}   ' + ('(starting)' if app else '(already running)'))
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if app:
            app.terminate()


if __name__ == '__main__':
    main()
