import http.server
import socketserver
import os
import sys
from pathlib import Path
import urllib.parse
import re
import re

SCRIPT_DIR = Path(__file__).parent.absolute()
DIRECTORY = os.path.join(SCRIPT_DIR, "../build-em/bin")
DIRECTORY = os.path.abspath(DIRECTORY)

# The context root we want for all applications
WORKER_FILE_RE = re.compile(r'^[A-Za-z0-9._-]+\.worker\.js$')
CONTEXT_ROOT = "/whisper.cpp"

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def _resolve_safe_worker_path(self, request_path):
        worker_file = os.path.basename(request_path)
        if worker_file != request_path.lstrip('/'):
            return None, None
        if not re.fullmatch(r'[A-Za-z0-9._-]+\.worker\.js', worker_file):
            return None, None

        base_dir_real = os.path.realpath(DIRECTORY)
        worker_path = os.path.realpath(os.path.join(base_dir_real, worker_file))

        if os.path.commonpath([base_dir_real, worker_path]) != base_dir_real:
            return None, None

        return worker_file, worker_path

    def do_GET(self):
        request_path = urllib.parse.urlparse(self.path).path

        # Redirect root to the context root
        if request_path == '/':
            self.send_response(302)
            self.send_header('Location', CONTEXT_ROOT + '/')
            self.end_headers()
            return

        # Handle requests under the context root
        if request_path.startswith(CONTEXT_ROOT):
            # Remove the context root prefix to get the actual path
            actual_path = request_path[len(CONTEXT_ROOT):]

            if not actual_path:
                self.send_response(302)
                self.send_header('Location', CONTEXT_ROOT + '/')
                self.end_headers()
                return

            if '.worker.js' in actual_path:
                worker_file, worker_path = self._resolve_safe_worker_path(actual_path)

                if worker_path and os.path.exists(worker_path):
                    print(f"Found worker file: {worker_path}")
                    self.path = '/' + worker_file
                elif worker_path:
                    print(f"Worker file not found: {worker_path}")

            elif actual_path == '/':
                self.path = '/whisper.wasm/index.html'
            elif any(actual_path.startswith(prefix) for prefix in (
                '/bench.wasm/',
                '/command.wasm/',
                '/stream.wasm/',
                '/wchess.wasm/'
            )):
            request_path = urllib.parse.urlparse(self.path).path
            if request_path.endswith('.worker.js'):
                worker_file = os.path.basename(request_path)
                if WORKER_FILE_RE.fullmatch(worker_file):
                    worker_path = os.path.abspath(os.path.join(DIRECTORY, worker_file))
                    if worker_path.startswith(DIRECTORY + os.sep) and os.path.exists(worker_path):
                        self.path = '/' + worker_file
            # For all other paths under the context root
                whisper_root = os.path.realpath(os.path.join(DIRECTORY, 'whisper.wasm'))
                potential_file = os.path.realpath(os.path.join(whisper_root, safe_actual_path.lstrip('/')))
                if os.path.commonpath([whisper_root, potential_file]) == whisper_root and os.path.exists(potential_file) and not os.path.isdir(potential_file):
                    self.path = '/whisper.wasm' + actual_path
                else:
                    # Try to resolve the file from the base directory
                    base_root = os.path.realpath(DIRECTORY)
                    potential_file = os.path.realpath(os.path.join(base_root, safe_actual_path.lstrip('/')))
                    if os.path.commonpath([base_root, potential_file]) == base_root and os.path.exists(potential_file):
                        self.path = actual_path

        # For direct requests to worker files (without context root as these
        # are in the build-em/bin directory
        elif '.worker.js' in request_path:
            worker_file, worker_path = self._resolve_safe_worker_path(request_path)

            if worker_path and os.path.exists(worker_path):
                self.path = '/' + worker_file

        # Handle coi-serviceworker.js separately
        if 'coi-serviceworker.js' in self.path:
            worker_file = "coi-serviceworker.js"
            worker_path = os.path.join(SCRIPT_DIR, worker_file)
            if os.path.exists(worker_path):
                self.send_response(200)
                self.send_header('Content-type', 'application/javascript')
                self.end_headers()
                with open(worker_path, 'rb') as file:
                    self.wfile.write(file.read())
                return
            else:
                print(f"Warning: Could not find {worker_path}")

        return super().do_GET()

    def end_headers(self):
        # Add required headers for SharedArrayBuffer
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

PORT = 8000

# Enable address reuse
class CustomServer(socketserver.TCPServer):
    allow_reuse_address = True

try:
    with CustomServer(("", PORT), CustomHTTPRequestHandler) as httpd:
        print(f"Serving directory '{DIRECTORY}' at http://localhost:{PORT}")
        print(f"Application context root: http://localhost:{PORT}{CONTEXT_ROOT}/")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
            # Force complete exit
            sys.exit(0)
except OSError as e:
    print(f"Error: {e}")
    sys.exit(1)
