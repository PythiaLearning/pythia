"""A pretend Hugging Face on this machine (HF_ENDPOINT=http://127.0.0.1:8971): it hands out a model folder, or
fetches the files once from the real one. It can go away in the middle of a file, and come back."""
import http.server, os, threading, urllib.request
state = {'up': True, 'cut': 3 << 20, 'folder': None, 'asked': []}; cache = {}
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass
    def none(self, code=404): self.send_response(code); self.send_header('Content-Length', '0'); self.end_headers()
    def do_GET(self):
        f = self.path.split('/')[-1]; state['asked'].append(self.path); eye = os.environ.get('PYTHIA_READER') # a folder that already has the reader of scans
        if 'PP-OCR' in self.path and eye: b = open(os.path.join(eye, 'lines.onnx' if '_det_' in self.path else 'words.onnx'), 'rb').read()
        elif state['folder'] and 'PP-OCR' not in self.path: p = os.path.join(state['folder'], f); b = open(p, 'rb').read() if os.path.exists(p) else None
        else:
            if self.path not in cache:
                try: cache[self.path] = urllib.request.urlopen('https://huggingface.co' + self.path, timeout=300).read()
                except urllib.error.HTTPError: cache[self.path] = None
            b = cache[self.path]
        big = b is not None and len(b) > 8 << 20
        if big and not state['up'] and state['cut'] <= 0: self.close_connection = True; self.connection.close(); return
        if b is None: return self.none()
        at = int((self.headers.get('Range') or 'bytes=0-').split('=')[1].split('-')[0]); part = b[at:]; self.send_response(206 if at else 200); self.send_header('Content-Length', str(len(part))); self.end_headers()
        if big and not state['up']: self.wfile.write(part[:state['cut']]); state['cut'] = 0; self.close_connection = True; self.connection.close(); return
        try: self.wfile.write(part)
        except OSError: pass
def start(port=8971, folder=None):
    state['folder'] = folder; s = http.server.ThreadingHTTPServer(('127.0.0.1', port), H); threading.Thread(target=s.serve_forever, daemon=True).start(); return state
