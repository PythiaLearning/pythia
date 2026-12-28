"""A pretend Pons, for the tests: it answers what https://docs.ponsfamily.com/launch-api/reference says Pons does.
The one good key is pons_live_good_key. `log` keeps what was asked."""
import base64, json, re, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log, coins = [], {}

class Pons(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def say(self, code, j):
        b = json.dumps(j).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def no(self, code, c, m='no'): self.say(code, {'error': {'code': c, 'message': m, 'retry_after': 5}})
    def key(self): return self.headers.get('Authorization') == 'Bearer pons_live_good_key'
    def do_GET(self):
        log.append(('GET', self.path))
        if self.path == '/status': return self.say(200, {'accepting_launches': True, 'keys_open': True})
        if not self.key(): return self.no(401, 'unauthorized')
        if self.path == '/account/limits': return self.say(200, {'wallet_launches_today': 0})
        c = coins.get(self.path.removeprefix('/launches/lch_'))
        if not c: return self.no(404, 'not_found')
        c['asked'] += 1; n = c['asked']
        self.say(200, {'status': 'queued'} if n == 1 else {'status': 'submitted', 'tx_hash': '0x' + '2' * 64} if n == 2 else {'status': 'confirmed', 'version': 'v3', 'token': '0x' + 'c0' * 20, 'tx_hash': '0x' + '2' * 64})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers['Content-Length']))); log.append(('POST', self.path, {k: v for k, v in b.items() if k != 'image_base64'}))
        if not self.key(): return self.no(401, 'unauthorized')
        extra = set(b) - {'name', 'symbol', 'image_base64', 'pair_token', 'creator_tax_bps', 'buyback_enabled', 'socials'}
        if extra or not re.fullmatch(r'[^\W_]+( [^\W_]+)*', b.get('name', '')) or len(b['name']) > 32 or not re.fullmatch(r'[A-Z0-9]{1,10}', b.get('symbol', '')): return self.no(400, 'invalid_params', f'bad fields {extra}')
        i = base64.b64decode(b['image_base64'], validate=True)
        if not (i.startswith(b'\x89PNG\r\n\x1a\n') or i.startswith(b'\xff\xd8\xff') or i[8:12] == b'WEBP'): return self.no(415, 'unsupported_image')
        self.server.image = i
        if b['symbol'] == 'SCAM': return self.no(422, 'name_blocked')
        if self.path == '/launches/preview': return self.say(200, {'predicted_token': '0x' + '1' * 40})
        k = self.headers['Idempotency-Key']
        if k in coins and coins[k]['body'] != b: return self.no(409, 'idempotency_conflict')
        coins.setdefault(k, {'body': b, 'asked': 0}); self.say(202, {'id': 'lch_' + k, 'status': 'queued', 'predicted_token': '0x' + 'c0' * 20, 'poll_after_ms': 2000})

def start(port=8962):
    s = ThreadingHTTPServer(('127.0.0.1', port), Pons); s.image = b''; threading.Thread(target=s.serve_forever, daemon=True).start(); return s
